# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : choice.py
Time     : 2026/12/04 10:00
Author   : gpc
Contact  : phone@163.com
Desc     : 组织文本单选任务的输入、模型、训练损失和预测。
Detail   : 四种头共享因果序列、有效候选掩码与版本化检查点。只对正文做截断。
"""
from dataclasses import dataclass
import math
import hashlib
import json
from pathlib import Path
import re
from typing import Optional

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase, set_seed

from evaluation import Prediction
from settings import Sample, Settings, write_json
from tasks.heads import Features, MarkerHead, build_head

# 模板或位置语义变更时必须更新版本，避免同形状权重被错误解释。
LEGACY = "choice-v1"
FORMAT = "choice-v2"


@dataclass
class Encoded:
    """一条序列及其问题和选项的文本区间。"""

    ids: list[int]
    spans: list[tuple[int, int]]
    truncated: bool


class ChoiceEncoder:
    """四种头共用同一份输入，真实答案始终不参与编码。"""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, cfg: Settings, encoding: str = FORMAT) -> None:
        """设置符号表和当前头的容量，验证词表读出所需的编号。"""
        if encoding not in (LEGACY, FORMAT):
            raise ValueError("不支持的文本编码版本")
        self.encoding = encoding
        self.tokenizer = tokenizer
        # Qwen 的 <think> 等附加标记不一定被列为 special。新编码保留它们的字面文本。
        self.literal_ids = {
            idx: token
            for token, idx in tokenizer.get_added_vocab().items()
            if token.startswith("<") and token.endswith(">")
        }
        self.max_length = cfg.runtime.max_length
        self.symbols = cfg.head.symbols
        self.limit = {"marker": len(self.symbols), "slot": cfg.slot.num_slots}.get(cfg.head.type, 255)
        self.symbol_ids = []
        needs_rows = cfg.head.type == "marker" or (
            cfg.head.type == "slot" and cfg.slot.init == "token_rows"
        )
        if needs_rows:
            if self.limit > len(self.symbols):
                raise ValueError("词表初始化要求符号数量不少于槽位数")
            for symbol in self.symbols[: self.limit]:
                ids = self.tokenize(symbol)
                if len(ids) != 1 or ids[0] in tokenizer.all_special_ids or ids[0] in self.symbol_ids:
                    raise ValueError(f"符号应编码成独立、唯一的普通 token：{symbol}")
                self.symbol_ids.append(ids[0])

    def tokenize(self, text: str) -> list[int]:
        """旧模型沿用原转义规则，新模型把已注册的尖括号标记拆成普通文本。"""
        if self.encoding == LEGACY:
            text = re.sub(r"<\|([A-Za-z0-9_]+)\|>", r"<¦\1¦>", text)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if self.encoding == FORMAT and "<" in text:
            plain = []
            for idx in ids:
                if idx in self.literal_ids:
                    token = self.literal_ids[idx]
                    plain.extend(self.tokenizer.encode("<", add_special_tokens=False))
                    plain.extend(self.tokenizer.encode(token[1:], add_special_tokens=False))
                else:
                    plain.append(idx)
            if any(idx in self.literal_ids for idx in plain):
                raise ValueError("分词器无法将保留标记编码为普通文本")
            ids = plain
        return ids

    def encode(self, row: Sample) -> Encoded:
        """拼接正文、问题、带编号的选项和答案前缀，保留各文本区间。"""
        if len(row.options) > self.limit:
            raise ValueError(f"{row.id} 有 {len(row.options)} 项，当前头最多支持 {self.limit} 项")
        tail = self.tokenize("\n问题：")
        spans = []
        for i, content in enumerate([row.question, *(row.criteria[key] for key in row.options)]):
            if i:
                # 无词表约束的头超出字母表后，继续使用带括号的位置编号。
                symbol = self.symbols[i - 1] if i <= len(self.symbols) else f"({i})"
                tail.extend(self.tokenize(f"\n{symbol}. "))
            start = len(tail)
            tail.extend(self.tokenize(content))
            if len(tail) == start:
                raise ValueError(f"{row.id} 的问题或选项未产生 token")
            spans.append((start, len(tail)))
        tail.extend(self.tokenize("\n答案："))
        prefix = self.tokenize("材料：")
        budget = self.max_length - len(prefix) - len(tail)
        if budget < 1:
            raise ValueError(f"{row.id} 的问题和选项过长，请增大 runtime.max_length")
        text = self.tokenize(row.text)
        prefix.extend(text[:budget])
        positions = [(a + len(prefix), b + len(prefix)) for a, b in spans]
        result = Encoded(prefix + tail, positions, len(text) > budget)
        return result


class ChoiceModel(nn.Module):
    """单次前向处理 B 条文本，每条包含自己的全部候选项。"""

    def __init__(self, backbone: PeftModel, encoder: ChoiceEncoder, cfg: Settings) -> None:
        """在同一底座和 LoRA 上创建指定决策头。"""
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.cfg = cfg
        self.head = build_head(cfg, encoder.symbol_ids, backbone.get_input_embeddings().weight)
        self.trained_max_options = 0

    def extract_features(self, batch: list[Encoded]) -> Features:
        """右侧填充序列和区间，并提取每条有效序列最后一个 token 的表示。"""
        device = self.backbone.device
        width = max(len(x.ids) for x in batch)
        count = max(len(x.spans) for x in batch)
        pad = self.encoder.tokenizer.pad_token_id or 0
        ids = torch.tensor([x.ids + [pad] * (width - len(x.ids)) for x in batch], device=device)
        lengths = torch.tensor([len(x.ids) for x in batch], device=device)
        spans = torch.tensor([x.spans + [(0, 0)] * (count - len(x.spans)) for x in batch], device=device)
        mask = torch.arange(width, device=device) < lengths[:, None]
        hidden = self.backbone(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        indices = torch.arange(len(batch), device=device)
        decision = hidden[indices, lengths - 1]
        features = Features(hidden, decision, spans, spans[:, 1:, 1] > 0)
        return features

    def forward(self, batch: list[Encoded]) -> Tensor:
        """统一返回 [批大小, 最大候选数] 分数，填充位置的概率恒为零。"""
        features = self.extract_features(batch)
        vocabulary = self.backbone.get_input_embeddings().weight
        scores = self.head(features, vocabulary)
        logits = scores.masked_fill(~features.valid, -torch.inf)
        return logits

    def compute_loss(self, encoded: list[Encoded], rows: list[Sample]) -> Tensor:
        """累加样本交叉熵，按打乱后的候选顺序重新定位标签。"""
        indices = [row.options.index(row.label) for row in rows]
        targets = torch.tensor(indices, device=self.backbone.device)
        if isinstance(self.head, MarkerHead) and self.cfg.marker.loss_scope == "full_vocab":
            # 只在每条样本的答案位置投影到整个词表。
            features = self.extract_features(encoded)
            vocabulary = self.backbone.get_input_embeddings().weight
            logits = F.linear(features.decision, vocabulary).float()
            targets = self.head.tokens[targets]
        else:
            logits = self(encoded)
        loss = F.cross_entropy(logits, targets, reduction="sum")
        return loss


def select_runtime(cfg: Settings) -> tuple[torch.device, torch.dtype]:
    """根据硬件选择运行位置及底座精度。

    Args:
        cfg: 当前实验配置。

    Returns:
        计算设备和底座权重精度。
    """
    device = cfg.runtime.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    supports_bf16 = device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if cfg.runtime.precision == "bf16" and not supports_bf16:
        raise ValueError("当前设备不满足配置的 CUDA BF16 条件，可改为 fp32")
    bf16 = cfg.runtime.precision == "bf16" or (cfg.runtime.precision == "auto" and supports_bf16)
    dtype = torch.bfloat16 if bf16 else torch.float32
    runtime = (torch.device(device), dtype)
    return runtime


def restore_settings(cfg: Settings, checkpoint: Path) -> tuple[Settings, Path, dict]:
    """从训练目录或单个检查点恢复结构。显式覆盖冲突时停止。"""
    path = checkpoint.resolve()
    if (path / "best.json").is_file():
        best = json.loads((path / "best.json").read_text(encoding="utf-8"))
        path = path / best["checkpoint"]
    meta = json.loads((path / "decision.json").read_text(encoding="utf-8"))
    if meta["format"] not in (LEGACY, FORMAT):
        raise ValueError("不支持的决策模板或检查点版本")
    # 只解析重建模型所需的字段，兼容旧文件中的完整训练配置。
    saved = meta["config"]
    identity = (saved["model"]["base_id"], saved["model"]["base_revision"])
    if identity != (cfg.model.base_id, cfg.model.base_revision):
        raise ValueError("检查点要求的底座或版本与当前配置不一致")
    fields = cfg.model_dump()
    kind = saved["head"]["type"]
    for group in ("head", "lora", kind):
        fields[group] = saved[group]
    fields["runtime"]["max_length"] = saved["runtime"]["max_length"]
    effective = Settings.model_validate(fields)
    effective.overrides = cfg.overrides
    for key in cfg.overrides:
        group, field = key.split(".")
        if getattr(getattr(cfg, group), field) != getattr(getattr(effective, group), field):
            raise ValueError(f"{key} 与检查点记录冲突")
    result = (effective, path, meta)
    return result


def hash_tokenizer(tokenizer: PreTrainedTokenizerBase) -> str:
    """校验重载所用分词器，避免每个小检查点复制整个词表。"""
    if not hasattr(tokenizer, "backend_tokenizer"):
        raise ValueError("当前检查点要求可序列化的 Fast 分词器")
    content = tokenizer.backend_tokenizer.to_str().encode("utf-8")
    digest = hashlib.sha256(content).hexdigest()
    return digest


def load_model(cfg: Settings, checkpoint: Optional[Path] = None, trainable: bool = False) -> ChoiceModel:
    """新建或重载统一单选模型。新建时先初始化 LoRA，再初始化决策头。"""
    if checkpoint is not None:
        cfg, checkpoint, meta = restore_settings(cfg, checkpoint)
    kind = cfg.head.type
    for key in cfg.overrides:
        group = key.split(".")[0]
        if group in {"marker", "slot", "pointer", "mlp"} and group != kind:
            raise ValueError(f"当前头为 {kind}，覆盖项 {key} 不生效")
    if trainable and kind == "marker" and cfg.training.head_learning_rate is not None:
        raise ValueError("Marker 没有独立训练参数，请将 head_learning_rate 留空")
    set_seed(cfg.training.seed)
    device, dtype = select_runtime(cfg)
    base = str(cfg.model.base_path or cfg.model.base_id)
    kwargs = {"local_files_only": True} if cfg.model.base_path else {"revision": cfg.model.base_revision}
    tokenizer = AutoTokenizer.from_pretrained(base, **kwargs)
    encoding = FORMAT
    if checkpoint:
        encoding = LEGACY if meta["format"] == LEGACY else meta["encoding"]
    encoder = ChoiceEncoder(tokenizer, cfg, encoding)
    if checkpoint and hash_tokenizer(tokenizer) != meta["tokenizer_sha256"]:
        raise ValueError("分词器与检查点不一致")
    backbone = AutoModel.from_pretrained(base, dtype=dtype, attn_implementation="sdpa", **kwargs)
    if cfg.runtime.max_length > backbone.config.max_position_embeddings:
        raise ValueError("配置的最大长度超过底座容量")
    if encoder.symbol_ids and not backbone.config.tie_word_embeddings:
        raise ValueError("当前词表读出要求输入、输出共享权重，请选用共享权重的底座或无需词表读出的头")
    if checkpoint:
        backbone = PeftModel.from_pretrained(backbone, str(checkpoint), is_trainable=trainable)
    else:
        params = cfg.lora
        adapter = LoraConfig(
            task_type="FEATURE_EXTRACTION",
            r=params.r,
            lora_alpha=params.alpha,
            lora_dropout=params.dropout,
            target_modules=params.target_modules,
        )
        backbone = get_peft_model(backbone, adapter)
    model = ChoiceModel(backbone, encoder, cfg)
    if checkpoint:
        model.head.load_state_dict(load_file(str(checkpoint / "head.safetensors")), strict=True)
        model.trained_max_options = meta["trained_max_options"]
    model.to(device)
    if trainable and cfg.training.gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train(trainable)
    return model


def save_model(model: ChoiceModel, path: Path) -> None:
    """保存 PEFT 适配器、独立打分权重及可恢复配置，不复制共享底座。"""
    path.mkdir(exist_ok=False)
    cfg = model.cfg
    # PEFT 的适配器配置与模型卡各自读取底座名称，统一记录公开编号。
    adapter = model.backbone.peft_config["default"]
    adapter.base_model_name_or_path = cfg.model.base_id
    adapter.revision = cfg.model.base_revision
    model.backbone.config.name_or_path = cfg.model.base_id
    model.backbone.base_model.name_or_path = cfg.model.base_id
    model.backbone.save_pretrained(str(path), save_embedding_layers=False)
    weights = {name: tensor.detach().cpu().contiguous() for name, tensor in model.head.state_dict().items()}
    save_file(weights, str(path / "head.safetensors"))
    meta = {
        "format": FORMAT,
        "encoding": model.encoder.encoding,
        "config": {
            "model": {"base_id": cfg.model.base_id, "base_revision": cfg.model.base_revision},
            "head": cfg.head.model_dump(),
            cfg.head.type: getattr(cfg, cfg.head.type).model_dump(),
            "lora": cfg.lora.model_dump(),
            "runtime": {"max_length": cfg.runtime.max_length},
        },
        "tokenizer_sha256": hash_tokenizer(model.encoder.tokenizer),
        "trained_max_options": model.trained_max_options,
    }
    write_json(path / "decision.json", meta)


@torch.inference_mode()
def predict_rows(
    model: ChoiceModel, rows: list[Sample], batch_size: int, temperature: float = 1.0
) -> list[Prediction]:
    """逐批计算全部候选概率，自动忽略不同样本间的填充位。

    Args:
        model: 用于预测的单选模型。
        rows: 待预测样本，顺序决定输出顺序。
        batch_size: 每次前向处理的题数。
        temperature: 正温度，仅作用于推理分数，默认不缩放。

    Returns:
        每题的预测选项、候选概率及截断状态。
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须是有限正数")
    model.eval()
    result = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = [model.encoder.encode(row) for row in batch]
        # 每行沿候选维度归一化，输出时按原始候选数取有效列。
        logits = model(encoded).float()
        if temperature != 1.0:
            logits = logits.double() / temperature
        scores = logits.softmax(-1).cpu().tolist()
        for row, values, features in zip(batch, scores, encoded, strict=True):
            probabilities = dict(zip(row.options, values[: len(row.options)], strict=True))
            result.append(
                Prediction(
                    sample=row,
                    predicted=max(probabilities, key=probabilities.__getitem__),
                    probabilities=probabilities,
                    truncated=features.truncated,
                )
            )
    return result
