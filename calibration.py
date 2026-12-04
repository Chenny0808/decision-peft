# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : calibration.py
Time     : 2026/12/04 16:30
Author   : gpc
Contact  : phone@163.com
Desc     : 用未参与训练和选模的验证样本拟合单个正温度。
Detail   : 不读取测试数据，不改写检查点。推理时按权重和模型配置的摘要匹配温度。
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

from settings import (
    Sample,
    Settings,
    build_common_parser,
    load_samples,
    load_settings,
    text_key,
    write_json,
)
from tasks.choice import ChoiceModel, load_model, restore_settings


def fingerprint(path: Path) -> dict[str, str]:
    """分别校验头、适配器及其配置，允许整份检查点换目录。"""
    hashes = {}
    for name in ("decision.json", "head.safetensors", "adapter_config.json", "adapter_model.safetensors"):
        with (path / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def load_temperature(cfg: Settings, checkpoint: Path, artifact: Path) -> float:
    """拒绝套用其他轮次或其他头的温度。"""
    _, path, _ = restore_settings(cfg, checkpoint)
    record = json.loads(artifact.read_text(encoding="utf-8"))
    if record["checkpoint_sha256"] != fingerprint(path):
        raise ValueError("温度文件与当前检查点不匹配")
    temperature = float(record["temperature"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("温度必须是有限正数")
    return temperature


def select_calibration_rows(directory: Path, run: dict) -> list[Sample]:
    """仅从原验证分区选取剩余样本，按 ID 和规范化正文排除重叠。"""
    train = load_samples(directory / "train.jsonl")
    valid = load_samples(directory / "validation.jsonl")
    used = set(run["validation_ids"])
    if run["initial_checkpoint"] or not used.issubset({x.id for x in valid}):
        raise ValueError("无法核实训练历史或验证分区，请使用首次训练的原数据目录")
    train_ids = {x.id for x in train}
    if not set(run["train_ids"]).issubset(train_ids):
        raise ValueError("训练分区与当前实验不一致")
    excluded = {text_key(x.text) for x in train}
    excluded.update(text_key(x.text) for x in valid if x.id in used)
    excluded_ids = used | train_ids
    rows = [x for x in valid if x.id not in excluded_ids and text_key(x.text) not in excluded]
    if not rows:
        raise ValueError("没有独立校准样本，请在验证分区中预留未参与选模的样本")
    return rows


@torch.inference_mode()
def fit_temperature(model: ChoiceModel, rows: list[Sample]) -> float:
    """在逆温度上二分搜索候选交叉熵最小值，温度范围为 0.01 到 100。"""
    model.eval()
    step = model.cfg.runtime.eval_batch_size
    width = max(len(x.options) for x in rows)
    batches = []
    for start in range(0, len(rows), step):
        encoded = [model.encoder.encode(x) for x in rows[start : start + step]]
        logits = model(encoded)
        batches.append(torch.nn.functional.pad(logits, (0, width - logits.size(1)), value=-torch.inf))
    scores = torch.cat(batches).double()
    counts = torch.tensor([len(x.options) for x in rows], device=scores.device)
    valid = torch.arange(width, device=scores.device) < counts[:, None]
    if not torch.isfinite(scores[valid]).all():
        raise ValueError("有效候选含非有限分数")
    gold = torch.tensor([x.options.index(x.label) for x in rows], device=scores.device)
    # 每行减去正确答案的分数不改变概率，导数等于各候选分数差的加权平均。
    gaps = scores - scores.gather(1, gold[:, None])
    finite_gaps = gaps.masked_fill(~valid, 0)
    low, high = 0.01, 100.0
    inverse = 1.0
    for _ in range(48):
        derivative = ((gaps * inverse).softmax(-1) * finite_gaps).sum().item()
        if abs(derivative) < 1e-10:
            break
        if derivative > 0:
            high = inverse
        else:
            low = inverse
        inverse = (low + high) / 2
    temperature = 1.0 / inverse
    return temperature


def main() -> None:
    """为已有实验生成独立温度文件，原模型及选模结果保持不变。"""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_common_parser()
    parser.add_argument("--checkpoint", type=Path, required=True, help="训练目录或指定轮次")
    parser.add_argument("--output", type=Path, required=True, help="新建温度 JSON 文件")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = load_settings(args.config, args.set)
    _, path, _ = restore_settings(cfg, args.checkpoint)
    run = json.loads((path.parent / "run.json").read_text(encoding="utf-8"))
    rows = select_calibration_rows(cfg.data.directory, run)
    model = load_model(cfg, path)
    temperature = fit_temperature(model, rows)
    record = {
        "temperature": temperature,
        "checkpoint_sha256": fingerprint(path),
        "fit_ids": [x.id for x in rows],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, record)
    print(f"[OK] {model.cfg.head.type} 使用 {len(rows)} 条验证样本，拟合温度 {temperature:.4f}")


if __name__ == "__main__":
    main()
