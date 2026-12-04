# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : settings.py
Time     : 2026/11/28 21:00
Author   : gpc
Contact  : phone@163.com
Desc     : 配置、样本契约与文件读写。
Detail   : 校验配置值、标签和样本标识；路径相对于配置文件解析。
"""
from pathlib import Path
from typing import Literal, Optional
import argparse
import json
import random
import unicodedata

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator, model_serializer


class Schema(BaseModel):
    """配置和样本都拒绝未知字段，及时发现拼写错误。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ModelSettings(Schema):
    """底座的固定版本及可选本地目录。"""

    base_id: str
    base_revision: str
    base_path: Optional[Path] = None


class LoraSettings(Schema):
    """新适配器的秩、缩放、随机失活率及目标层。"""

    r: int = Field(gt=0)
    alpha: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    target_modules: list[str] = Field(min_length=1)


class HeadSettings(Schema):
    """每次只训练一种头，符号按候选出现顺序分配。"""

    type: Literal["marker", "slot", "pointer", "mlp"]
    symbols: str = Field(min_length=2)

    @model_validator(mode="after")
    def validate_symbols(self) -> "HeadSettings":
        """禁止重复标记和空白符。"""
        if len(set(self.symbols)) != len(self.symbols) or not self.symbols.isalnum():
            raise ValueError("候选符号必须互不重复，且只包含文字或数字")
        return self


class MarkerSettings(Schema):
    """词表读出的训练归一化范围。"""

    loss_scope: Literal["candidates", "full_vocab"]


class SlotSettings(Schema):
    """位置槽位的容量和权重初始化方式。"""

    num_slots: int = Field(ge=2, le=255)
    init: Literal["token_rows", "random"]
    bias: bool


class PointerSettings(Schema):
    """查询和选项键的共同投影维度。"""

    normalize: bool = False
    projection_dim: int = Field(gt=0)
    bias: bool


class MlpSettings(Schema):
    """问题和选项配对打分的中间层参数。"""

    normalize: bool = False
    hidden_dim: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)


class DataSettings(Schema):
    """统一 JSONL 的位置以及数据准备和演示的抽样规模。"""

    directory: Path
    demo_train_size: int = Field(gt=0)
    demo_validation_size: int = Field(gt=0)
    demo_test_size: int = Field(gt=0)
    train_size: int = Field(gt=0)
    validation_size: int = Field(gt=0)
    test_size: int = Field(gt=0)
    seed: int


class TrainingSettings(Schema):
    """优化器、梯度、验证频率及可复现实验参数。"""

    seed: int
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    accumulation_steps: int = Field(gt=0)
    learning_rate: float = Field(gt=0)
    head_learning_rate: Optional[float] = Field(default=None, gt=0)
    weight_decay: float = Field(ge=0)
    scheduler: Literal["linear", "cosine", "constant"]
    warmup_ratio: float = Field(ge=0, lt=1)
    max_grad_norm: float = Field(gt=0)
    metric_for_best_model: Literal["accuracy", "nll", "brier"] = "accuracy"
    patience: int = Field(ge=0)
    shuffle_options: bool
    gradient_checkpointing: bool


class RuntimeSettings(Schema):
    """训练与预测共用的运行设置。"""

    device: Literal["auto", "cpu", "cuda"]
    precision: Literal["auto", "fp32", "bf16"]
    max_length: int = Field(ge=8)
    eval_batch_size: int = Field(gt=0)


class Settings(Schema):
    """一次实验所需的完整配置。"""

    overrides: list[str] = Field(default_factory=list, exclude=True)
    model: ModelSettings
    lora: LoraSettings
    head: HeadSettings
    marker: MarkerSettings
    slot: SlotSettings
    pointer: PointerSettings
    mlp: MlpSettings
    data: DataSettings
    training: TrainingSettings
    runtime: RuntimeSettings


class Question(Schema):
    """一道题的候选键、顺序和可见描述。"""

    type: Literal["choice", "noul", "score"]
    instructions: str
    labels: list[str] = Field(min_length=2, max_length=255)
    criteria: dict[str, str]

    @model_validator(mode="after")
    def validate_candidates(self) -> "Question":
        """布尔固定 no/yes，评分使用严格递增的整数键。"""
        if len(set(self.labels)) != len(self.labels) or set(self.labels) != self.criteria.keys():
            raise ValueError("labels 必须互异，并与 criteria 的键完全一致")
        descriptions = list(self.criteria.values())
        if any(not x.strip() for x in [self.instructions, *self.labels, *descriptions]):
            raise ValueError("问题、候选键和描述不能为空")
        if len(set(descriptions)) != len(descriptions):
            raise ValueError("选项描述重复")
        if self.type == "noul" and self.labels != ["no", "yes"]:
            raise ValueError("noul 的 labels 必须是 no、yes，按此顺序")
        if self.type == "score":
            values = [int(x) for x in self.labels]
            if values != sorted(values) or any(str(v) != k or abs(v) > 2**53-1
                                                for k, v in zip(self.labels, values)):
                raise ValueError("score 的键必须是从小到大排列的安全整数字符串")
        return self


class Target(Schema):
    """唯一正确的候选键。"""

    label: str


class DecisionRecord(Schema):
    """统一对外协议，每条记录包含一道问题。"""

    id: str
    state: str
    questions: dict[str, Question] = Field(min_length=1, max_length=1)
    targets: Optional[dict[str, Target]] = None
    meta: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_target(self) -> "DecisionRecord":
        """训练答案必须对应问题名和候选键。"""
        name, question = next(iter(self.questions.items()))
        if not all(x.strip() for x in (self.id, self.state, name)):
            raise ValueError("id、state 和问题名不能为空")
        if self.targets is not None:
            if set(self.targets) != {name} or self.targets[name].label not in question.labels:
                raise ValueError("targets 与问题名或候选键不匹配")
        return self


class Sample(Schema):
    """内部用有序键索引监督和概率，兼容旧单选并统一导出标准记录。"""

    task: str = "choice"
    id: str
    text: str
    question: str
    options: list[str]
    label: Optional[str] = None
    kind: Literal["choice", "noul", "score"] = "choice"
    criteria: dict[str, str]
    meta: dict = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def parse_record(cls, raw: object) -> dict:
        """将原文即答案的旧格式转换为候选键与描述相同的单选题。"""
        if isinstance(raw, dict) and "text" in raw:
            if set(raw) - {"id", "task", "text", "question", "options", "label"}:
                raise ValueError("旧格式不能混入其他字段")
            name = raw.get("task", "choice")
            options = raw.get("options")
            if not isinstance(name, str) or not isinstance(options, list) or not all(isinstance(x, str) for x in options):
                raise ValueError("旧格式要求字符串任务名及字符串候选列表")
            question = dict(type="choice", instructions=raw.get("question"), labels=options,
                            criteria={x: x for x in options})
            targets = {name: {"label": raw["label"]}} if raw.get("label") is not None else None
            raw = dict(id=raw.get("id"), state=raw["text"], questions={name: question}, targets=targets)
        record = DecisionRecord.model_validate(raw)
        name, item = next(iter(record.questions.items()))
        fields = dict(id=record.id, task=name, text=record.state, question=item.instructions,
                      options=item.labels, kind=item.type, criteria=item.criteria, meta=record.meta,
                      label=record.targets[name].label if record.targets else None)
        return fields

    @model_serializer
    def export_record(self) -> dict:
        """训练与推理共享输入，监督和元信息不进入编码器。"""
        question = dict(type=self.kind, instructions=self.question, labels=self.options, criteria=self.criteria)
        result = dict(id=self.id, state=self.text, questions={self.task: question})
        if self.label is not None:
            result["targets"] = {self.task: {"label": self.label}}
        if self.meta:
            result["meta"] = self.meta
        return result


def load_settings(path: Path, overrides: Optional[list[str]] = None) -> Settings:
    """读取配置，并将相对路径解析到配置所在目录。

    Args:
        path: YAML 配置文件的位置。
        overrides: 命令行给定的“组.字段=值”覆盖项。

    Returns:
        通过校验且本地路径已解析的配置。
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    for override in overrides or []:
        key, separator, value = override.partition("=")
        group, dot, field = key.partition(".")
        if not separator or not dot or group not in raw or field not in raw[group]:
            raise ValueError(f"不认识的配置项：{override}")
        raw[group][field] = yaml.safe_load(value)
    cfg = Settings.model_validate(raw)
    cfg.overrides = [arg.partition("=")[0] for arg in overrides or []]
    root = path.resolve().parent
    cfg.data.directory = (root / cfg.data.directory).resolve()
    if cfg.model.base_path is not None:
        cfg.model.base_path = (root / cfg.model.base_path).resolve()
    return cfg


def text_key(text: str) -> str:
    """归一化全半角、大小写和空白，用于重复文本检查。

    Args:
        text: 待编码或规范化的原始文本。

    Returns:
        用于判断正文重复的字符串。
    """
    key = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    return key


def load_samples(path: Path, labeled: bool = True) -> list[Sample]:
    """按行校验 JSONL，并报告失败的文件和行号。

    Args:
        path: 读写目标的本地路径。
        labeled: 是否要求每条样本提供正确答案。

    Returns:
        校验后的样本列表，顺序与文件一致。
    """
    samples = []
    ids = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = Sample.model_validate_json(line)
                if row.id in ids or (labeled and row.label is None):
                    raise ValueError("标识重复或样本缺少标签")
            except ValueError as error:
                raise ValueError(f"{path} 第 {line_number} 行数据无效") from error
            samples.append(row)
            ids.add(row.id)
    if not samples:
        raise ValueError(f"数据文件为空：{path}")
    return samples


def sample_balanced(rows: list[Sample], limit: Optional[int], seed: int) -> list[Sample]:
    """按任务轮流抽样，任务内随机抽取，最后混排。

    Args:
        rows: 按顺序处理的样本或记录。
        limit: 需要抽取的样本数，省略时保留全部。
        seed: 控制抽样顺序的随机种子。

    Returns:
        按指定规模选取的样本。
    """
    if limit is None:
        return rows
    if not 0 < limit <= len(rows):
        raise ValueError(f"要求 {limit} 条，实际可用 {len(rows)} 条")
    rng = random.Random(seed)
    groups: dict[str, list[Sample]] = {}
    for row in rows:
        groups.setdefault(row.task, []).append(row)
    buckets = list(groups.values())
    rng.shuffle(buckets)
    for bucket in buckets:
        rng.shuffle(bucket)
    result = []
    while len(result) < limit:
        for bucket in buckets:
            if bucket:
                result.append(bucket.pop())
                if len(result) == limit:
                    break
    rng.shuffle(result)
    return result


def write_json(path: Path, value: object) -> None:
    """独占创建 JSON，保留完整精度。

    Args:
        path: 读写目标的本地路径。
        value: 需要保存的 JSON 数据。
    """
    with path.open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)


def write_rows(path: Path, rows: list[dict]) -> None:
    """按行保存结构化记录。

    Args:
        path: 读写目标的本地路径。
        rows: 按顺序处理的样本或记录。
    """
    with path.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def build_common_parser() -> argparse.ArgumentParser:
    """构造训练、推理和统一入口共用的配置参数解析器。

    Returns:
        带配置路径与参数覆盖选项的解析器。
    """
    parser = argparse.ArgumentParser(description="中文决策模型微调实验")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"), help="配置文件")
    parser.add_argument("--set", action="append", default=[], metavar="组.参数=值", help="覆盖配置，可以重复给出")
    return parser


def add_train_arguments(train: argparse.ArgumentParser) -> None:
    """登记训练参数。默认抽取演示样本。

    Args:
        train: 训练命令的参数解析器。
    """
    train.add_argument(
        "--mode",
        choices=("demo", "full"),
        default="demo",
        help="demo 按配置抽样，full 使用整个分区",
    )
    train.add_argument("--output", type=Path, help="新建本轮训练目录")
    train.add_argument("--checkpoint", type=Path, help="以指定模型继续微调，重新初始化优化器")
    train.add_argument("--train-data", type=Path, help="自备训练 JSONL")
    train.add_argument("--validation-data", type=Path, help="自备验证 JSONL")
    train.add_argument("--train-limit", type=int, help="确定性分层抽取训练样本")
    train.add_argument("--validation-limit", type=int, help="确定性分层抽取验证样本")


def add_infer_arguments(predict: argparse.ArgumentParser) -> None:
    """登记单条和文件推理参数。

    Args:
        predict: 推理命令的参数解析器。
    """
    predict.add_argument(
        "--mode",
        choices=("demo", "full"),
        default="demo",
        help="内置测试集使用 demo 抽样或 full 全量",
    )
    group = predict.add_mutually_exclusive_group()
    group.add_argument("--input", type=Path, help="自备 JSONL，可省略标签")
    group.add_argument("--text", help="预测单条正文，须配合问题与候选项")
    predict.add_argument("--checkpoint", type=Path, help="训练输出目录或其中的 checkpoint 目录")
    predict.add_argument("--question", help="单条推理的问题")
    predict.add_argument("--options", nargs="+", help="单条推理的有序候选项")
    predict.add_argument("--calibration", type=Path, help="应用与指定检查点绑定的温度文件")
    predict.add_argument("--check-order", action="store_true", help="额外预测逆序候选，统计答案一致率")
    predict.add_argument("--limit", type=int, help="从测试集确定性分层抽样")
    predict.add_argument("--output", type=Path, help="新建目录保存预测和指标，单条预测可省略")


def select_samples(
    rows: list[Sample], mode: Optional[str], limit: Optional[int], demo_size: int, seed: int
) -> list[Sample]:
    """按运行模式分层抽样；未指定模式时只使用显式给定的上限。

    Args:
        rows: 已通过校验的单个分区。
        mode: demo、full 或自备推理数据的默认值 None。
        limit: 本次显式要求的条数。
        demo_size: 演示模式的默认条数。
        seed: 数据抽样种子，独立于训练种子。

    Returns:
        用于训练、验证或推理的样本列表。
    """
    if mode == "full" and limit is not None:
        raise ValueError("full 使用整个分区，自定义抽样数请使用 demo")
    if mode == "demo" and limit is None:
        limit = min(demo_size, len(rows))
    selected = sample_balanced(rows, limit, seed)
    return selected
