# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : train.py
Time     : 2026/12/03 20:18
Author   : gpc
Contact  : phone@163.com
Desc     : 读取训练与验证分区，训练可配置的文本单选模型。
Detail   : 按样本数累积梯度，用指定的验证指标选模并保存可独立加载的权重。
"""
import argparse
from datetime import datetime
import math
from pathlib import Path
import random
import sys
from typing import Optional

import torch
from transformers import get_scheduler, set_seed

from evaluation import score_predictions
from settings import (
    Sample,
    Settings,
    add_train_arguments,
    build_common_parser,
    load_samples,
    load_settings,
    select_samples,
    text_key,
    write_json,
    write_rows,
)
from tasks.choice import ChoiceModel, load_model, predict_rows, save_model


def check_disjoint(train: list[Sample], validation: list[Sample]) -> None:
    """防止自备数据中的标识或相同文本跨训练和验证集。

    Args:
        train: 训练分区中的样本。
        validation: 用于选模的验证样本。
    """
    if {x.id for x in train} & {x.id for x in validation} or (
        {text_key(x.text) for x in train} & {text_key(x.text) for x in validation}
    ):
        raise ValueError("训练集和验证集存在相同标识或重复正文")


def train_epoch(
    model: ChoiceModel,
    rows: list[Sample],
    cfg: Settings,
    rng: random.Random,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
) -> tuple[float, int]:
    """按有效批大小累积逐样本梯度，末尾不完整的累积组也按实际样本数取均值。

    Args:
        model: 已加载可训练 LoRA 和决策头的模型。
        rows: 当前训练分区的带标签样本。
        cfg: 批大小、梯度累积与裁剪等参数。
        rng: 控制样本顺序及候选顺序的随机数生成器。
        optimizer: 同时更新 LoRA 和决策头的优化器。
        scheduler: 每次参数更新后前进一步的学习率计划。

    Returns:
        平均每条样本的损失及正文发生截断的样本数。
    """
    model.train()
    order = rows.copy()
    rng.shuffle(order)
    params = cfg.training
    total_loss = 0.0
    truncated = 0
    group_size = params.batch_size * params.accumulation_steps
    for start in range(0, len(order), group_size):
        ###### 累积一组样本的梯度 ######
        # 例如每批 2 条、累积 8 批，正常一组有 16 条，最后一组可能更少。
        group = order[start : start + group_size]
        optimizer.zero_grad(set_to_none=True)
        for pos in range(0, len(group), params.batch_size):
            batch = group[pos : pos + params.batch_size]
            if params.shuffle_options:
                batch = [
                    row.model_copy(update={"options": rng.sample(row.options, len(row.options))})
                    if row.kind == "choice" else row
                    for row in batch
                ]
            encoded = [model.encoder.encode(row) for row in batch]
            loss = model.compute_loss(encoded, batch)  # 本批损失之和
            # 先除以整组实际样本数，确保最后一批和其他批次中的样本权重相等。
            (loss / len(group)).backward()
            total_loss += loss.detach().item()
            truncated += sum(x.truncated for x in encoded)
        ##################

        # 整组反向计算完毕后，裁剪梯度并更新一次参数和学习率。
        torch.nn.utils.clip_grad_norm_(model.parameters(), params.max_grad_norm, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    epoch_stats = (total_loss / len(rows), truncated)
    return epoch_stats


def train_model(
    cfg: Settings,
    rows: list[Sample],
    validation: list[Sample],
    output: Path,
    checkpoint: Optional[Path] = None,
) -> dict:
    """新建模型或从统一检查点继续微调，按指定验证指标登记最佳轮次。

    Args:
        cfg: 本次训练的有效配置。
        rows: 实际参与优化的训练样本。
        validation: 独立验证分区，用于选模和提前停止。
        output: 本次训练将创建的目录。
        checkpoint: 可选初始权重，优化器会重新初始化。

    Returns:
        最佳轮次、验证准确率和相对权重目录。
    """
    check_disjoint(rows, validation)
    params = cfg.training
    set_seed(params.seed)
    rng = random.Random(params.seed)
    model = load_model(cfg, checkpoint, trainable=True)
    cfg = model.cfg
    ###### 配置参数组和更新步数 ######
    # 第一组是底座上可训练的 LoRA，有独立决策头参数时再创建第二组。
    adapter_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if not adapter_params:
        raise ValueError("未找到可训练的 LoRA 权重")
    groups = [{"params": adapter_params, "lr": params.learning_rate}]
    head_params = list(model.head.parameters())
    if head_params:
        groups.append({"params": head_params, "lr": params.head_learning_rate or params.learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=params.weight_decay)
    steps = math.ceil(len(rows) / (params.batch_size * params.accumulation_steps)) * params.epochs
    schedule = "constant_with_warmup" if params.scheduler == "constant" else params.scheduler
    scheduler = get_scheduler(
        schedule, optimizer, num_warmup_steps=int(steps * params.warmup_ratio), num_training_steps=steps
    )
    ##################

    # 在写入之前检查全部实际参与训练和选模的输入。
    for row in rows + validation:
        model.encoder.encode(row)
    output.mkdir(parents=True, exist_ok=False)
    save_model(model, output / "initial")
    model.trained_max_options = max(model.trained_max_options, max(len(row.options) for row in rows))
    set_seed(params.seed)
    write_json(output / "config.json", cfg.model_dump(mode="json"))
    write_json(
        output / "run.json",
        {
            "samples": len(rows),
            "validation_samples": len(validation),
            "train_ids": [row.id for row in rows],
            "validation_ids": [row.id for row in validation],
            "initial_checkpoint": str(checkpoint.resolve()) if checkpoint else None,
            "device": str(model.backbone.device),
            "head_type": cfg.head.type,
            "head_parameters": sum(p.numel() for p in head_params),
            "trained_max_options": model.trained_max_options,
            "backbone_dtype": str(model.backbone.dtype),
            "torch_version": str(torch.__version__),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        },
    )
    best = {}
    metric = params.metric_for_best_model
    best_rank = None
    history = []
    for epoch in range(1, params.epochs + 1):
        loss, clipped = train_epoch(model, rows, cfg, rng, optimizer, scheduler)
        ###### 验证并选择最佳轮次 ######
        # 预测时关闭 dropout，验证集保持原有候选顺序。
        predictions = predict_rows(model, validation, cfg.runtime.eval_batch_size)
        scores = score_predictions(predictions)
        record = {"epoch": epoch, "train_loss": loss, "truncated": clipped, "validation": scores}
        history.append(record)
        write_json(output / f"epoch-{epoch:02d}.json", record)
        print(
            f"[OK] 第 {epoch} 轮完成，训练损失 {loss:.4f}，验证准确率 {scores['accuracy']:.4f}，"
            f"验证 Brier {scores['brier']:.4f}",
            flush=True,
        )
        # 准确率优先时用 Brier 打破平局，概率损失优先时用准确率打破平局。
        rank = (scores["accuracy"], -scores["brier"])
        if metric != "accuracy":
            rank = (-scores[metric], scores["accuracy"])
        if best_rank is None or rank > best_rank:
            best_rank = rank
            directory = f"checkpoint-{epoch:02d}"
            save_model(model, output / directory)
            best = {
                "epoch": epoch,
                "metric_for_best_model": metric,
                "nll": scores["nll"],
                "accuracy": scores["accuracy"],
                "brier": scores["brier"],
                "checkpoint": directory,
            }
        elif params.patience and epoch - best["epoch"] >= params.patience:
            break
        ##################
    write_rows(output / "history.jsonl", history)
    write_json(output / "best.json", best)
    return best


def run_training(cfg: Settings, args: argparse.Namespace) -> None:
    """准备独立训练、验证分区，执行一轮完整的训练任务。

    Args:
        cfg: 已解析模型和数据路径的配置。
        args: 命令行指定的模式、输入文件、抽样上限、初始权重和输出目录。
    """
    data = cfg.data
    train = load_samples(args.train_data or data.directory / "train.jsonl")
    validation = load_samples(args.validation_data or data.directory / "validation.jsonl")
    rows = select_samples(train, args.mode, args.train_limit, data.demo_train_size, data.seed)
    held_out = select_samples(
        validation, args.mode, args.validation_limit, data.demo_validation_size, data.seed
    )

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = args.output or Path(__file__).resolve().parent / "runs" / f"choice-{timestamp}"
    print(f"[OK] 训练 {len(rows)} 条，验证 {len(held_out)} 条，输出到 {output}", flush=True)
    best = train_model(cfg, rows, held_out, output, args.checkpoint)
    print(f"[OK] 最佳轮次 {best['epoch']}，模型位于 {output / best['checkpoint']}")


def main() -> None:
    """启动单选模型训练，默认运行小样本演示。"""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_common_parser()
    add_train_arguments(parser)
    args = parser.parse_args()
    cfg = load_settings(args.config, args.set)
    run_training(cfg, args)


if __name__ == "__main__":
    main()
