# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : evaluation.py
Time     : 2026/11/28 21:00
Author   : gpc
Contact  : phone@163.com
Desc     : 计算独立测试结果并按样本身份配对微调前后的预测。
Detail   : 动态候选按任务汇总准确率与概率质量，保留概率分布和双向改判明细。
"""
from collections import Counter
from pathlib import Path
import math

from pydantic import model_validator

from settings import Sample, Schema, write_json, write_rows


class Prediction(Schema):
    """一次预测的完整输入、原始候选概率和截断状态。"""

    sample: Sample
    predicted: str
    probabilities: dict[str, float]
    truncated: bool

    @model_validator(mode="after")
    def validate_distribution(self) -> "Prediction":
        """确保预测的候选和分布与原始问题一致。"""
        if set(self.probabilities) != set(self.sample.options):
            raise ValueError("概率字段和候选项不一致")
        if any(p < 0 or p > 1 for p in self.probabilities.values()) or not math.isclose(
            sum(self.probabilities.values()), 1.0, abs_tol=1e-5
        ):
            raise ValueError("候选概率分布无效")
        if self.predicted != max(self.sample.options, key=self.probabilities.__getitem__):
            raise ValueError("预测类别与候选概率不一致")
        return self


def summarize(predictions: list[Prediction]) -> dict:
    """计算准确率、Brier 分数和负对数似然，固定标签集合时补充 Macro-F1。"""
    size = len(predictions)
    hits = Counter(x.predicted for x in predictions if x.predicted == x.sample.label)
    gold_probs = [x.probabilities[x.sample.label] for x in predictions]
    squared_errors = [
        sum((prob - int(option == item.sample.label)) ** 2 for option, prob in item.probabilities.items())
        for item in predictions
    ]
    # 最高概率的 ECE，10 个等宽区间，最后一区间包含置信度 1。
    residuals = [0.0] * 10
    total_confidence = 0.0
    for item in predictions:
        confidence = item.probabilities[item.predicted]
        correct = int(item.predicted == item.sample.label)
        residuals[min(int(10 * confidence), 9)] += confidence - correct
        total_confidence += confidence
    metrics = {
        "samples": size,
        "mean_confidence": total_confidence / size,
        "ece": sum(abs(x) for x in residuals) / size,
        "accuracy": sum(hits.values()) / size,
        "brier": sum(squared_errors) / size,
        "nll": -sum(math.log(max(prob, 1e-30)) for prob in gold_probs) / size,
        "truncated": sum(x.truncated for x in predictions),
    }
    # 阅读理解中，选项文本随题目变化。把这些文本当固定类别计算 F1 会误导。
    labels = set(predictions[0].sample.options)
    if size > 1 and all(set(x.sample.options) == labels for x in predictions):
        gold = Counter(x.sample.label for x in predictions)
        counts = Counter(x.predicted for x in predictions)
        classes = {}
        for label in sorted(labels):
            denominator = gold[label] + counts[label]
            f1 = 2 * hits[label] / denominator if denominator else 0.0
            classes[label] = {"support": gold[label], "predicted": counts[label], "f1": f1}
        metrics["macro_f1"] = sum(row["f1"] for row in classes.values()) / len(classes)
        metrics["per_class"] = classes
    return metrics


def score_predictions(predictions: list[Prediction]) -> dict:
    """分别汇总整体、任务和候选数，避免混合任务的均值掩盖差异。"""
    if not predictions or any(item.sample.label is None for item in predictions):
        raise ValueError("评估需要非空且全部带标签的预测")
    tasks: dict[str, list[Prediction]] = {}
    sizes: dict[int, list[Prediction]] = {}
    for item in predictions:
        tasks.setdefault(item.sample.task, []).append(item)
        sizes.setdefault(len(item.sample.options), []).append(item)
    scores = summarize(predictions)
    scores["by_task"] = {name: summarize(items) for name, items in tasks.items()}
    scores["by_option_count"] = {str(k): summarize(items) for k, items in sizes.items()}
    return scores


def load_predictions(path: Path) -> dict[str, Prediction]:
    """以唯一样本标识索引结果，兼容文件中行顺序不同的两次预测。

    Args:
        path: 读写目标的本地路径。

    Returns:
        以样本 ID 索引的预测结果。
    """
    rows = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                item = Prediction.model_validate_json(line)
                if item.sample.id in rows:
                    raise ValueError(f"{path} 中含有重复标识：{item.sample.id}")
                rows[item.sample.id] = item
    return rows


def compare_predictions(before_path: Path, after_path: Path, output: Path) -> dict:
    """校验两组样本完全对应，写入总表、逐样本改判和概率差。

    Args:
        before_path: 原始模型的预测 JSONL。
        after_path: 微调后的预测 JSONL。
        output: 保存结果的新目录。

    Returns:
        两组分类指标、指标差值与四种改判计数。
    """
    before, after = load_predictions(before_path), load_predictions(after_path)
    if before.keys() != after.keys():
        raise ValueError("两次预测的样本标识集合不同")
    baseline, tuned = score_predictions(list(before.values())), score_predictions(list(after.values()))
    switches = {"wrong_to_right": 0, "right_to_wrong": 0, "both_right": 0, "both_wrong": 0}
    details = []
    ###### 对齐同一题的两次预测 ######
    # 同时检查候选顺序，避免把顺序效应计为微调收益。
    for key, left in before.items():
        right = after[key]
        if left.sample != right.sample or left.truncated != right.truncated:
            raise ValueError(f"样本 {key} 的正文、题目、选项顺序、标签或截断状态不一致")
        label = left.sample.label
        if left.predicted == label:
            status = "both_right" if right.predicted == label else "right_to_wrong"
        else:
            status = "wrong_to_right" if right.predicted == label else "both_wrong"
        switches[status] += 1
        details.append(
            {
                **left.sample.model_dump(),
                "change": status,
                "before": left.predicted,
                "after": right.predicted,
                "before_probs": left.probabilities,
                "after_probs": right.probabilities,
                "gold_probability_delta": right.probabilities[label] - left.probabilities[label],
            }
        )
    ##################

    delta = {
        key: tuned[key] - baseline[key]
        for key in ("accuracy", "brier", "nll", "ece", "macro_f1")
        if key in baseline
    }
    report = {"before": baseline, "after": tuned, "delta": delta, "changes": switches}
    output.mkdir(parents=True, exist_ok=False)
    write_rows(output / "samples.jsonl", details)
    write_json(output / "summary.json", report)
    return report
