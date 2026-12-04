# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : infer.py
Time     : 2026/12/03 20:18
Author   : gpc
Contact  : phone@163.com
Desc     : 对单条文本、自备文件或内置测试集运行推理。
Detail   : 原始权重与训练后的权重共用任务模块，保留每条样本的候选概率。
"""
import argparse
import json
import sys

from calibration import load_temperature
from evaluation import score_predictions
from settings import (
    Sample,
    Settings,
    add_infer_arguments,
    build_common_parser,
    load_samples,
    load_settings,
    select_samples,
    write_json,
    write_rows,
)
from tasks.choice import load_model, predict_rows


def predict(cfg: Settings, args: argparse.Namespace) -> None:
    """统一处理单条和批量预测，导出全精度概率与评估结果。

    Args:
        cfg: 模型、数据和批量预测配置。
        args: 单条文本或文件，以及可选的权重、规模和输出目录。
    """

    if args.text is None and (args.question or args.options):
        raise ValueError("--question 和 --options 只能与 --text 一起使用")
    if args.text is not None:
        if not args.question or not args.options:
            raise ValueError("单条预测必须指定 --question 和 --options")
        rows = [Sample(id="interactive", text=args.text, options=args.options, question=args.question)]
    else:
        if args.output is None:
            raise ValueError("批量预测需要指定 --output")
        rows = load_samples(args.input or cfg.data.directory / "test.jsonl", labeled=False)
    # 内置分区可按演示规模抽样，自备输入默认逐条预测。
    mode = args.mode if args.input is None and args.text is None else None
    rows = select_samples(rows, mode, args.limit, cfg.data.demo_test_size, cfg.data.seed)
    if args.output and args.output.exists():
        raise FileExistsError(f"输出目录已存在：{args.output}")
    if len({row.label is None for row in rows}) > 1:
        raise ValueError("有标签评估与无标签推理请分别提交")
    if args.check_order and not any(row.kind == "choice" for row in rows):
        raise ValueError("只有 choice 支持候选逆序检查")
    temperature = 1.0
    if args.calibration:
        if args.checkpoint is None:
            raise ValueError("应用校准时必须指定 --checkpoint")
        temperature = load_temperature(cfg, args.checkpoint, args.calibration)
    model = load_model(cfg, args.checkpoint)
    cfg = model.cfg
    if (
        cfg.head.type == "slot"
        and model.trained_max_options
        and any(len(row.options) > model.trained_max_options for row in rows)
    ):
        print(f"[WARN] 训练时最多使用 {model.trained_max_options} 个槽位，本批包含未训练的槽位")
    results = predict_rows(model, rows, cfg.runtime.eval_batch_size, temperature)
    metrics = score_predictions(results) if all(x.sample.label is not None for x in results) else None
    order = None
    if args.check_order:
        choices = [x for x in results if x.sample.kind == "choice"]
        reversed_rows = [x.sample.model_copy(update={"options": x.sample.options[::-1]}) for x in choices]
        alternate = predict_rows(model, reversed_rows, cfg.runtime.eval_batch_size, temperature)
        matched = sum(a.predicted == b.predicted for a, b in zip(choices, alternate, strict=True))
        order = {"samples": len(choices), "agreement": matched / len(choices)}
        if metrics:
            order["reversed_accuracy"] = score_predictions(alternate)["accuracy"]
        print(f"[OK] 候选顺序反转后答案一致率 {order['agreement']:.4f}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        write_rows(args.output / "predictions.jsonl", [x.export_answer() for x in results])
        write_json(args.output / "config.json", cfg.model_dump(mode="json"))
        write_json(
            args.output / "source.json",
            {
                "base": cfg.model.base_id,
                "revision": cfg.model.base_revision,
                "checkpoint": str(args.checkpoint.resolve()) if args.checkpoint else None,
                "head_type": cfg.head.type,
                "temperature": temperature,
                "trained_max_options": model.trained_max_options,
            },
        )
        if order:
            write_json(args.output / "order.json", order)
        if metrics:
            write_json(args.output / "metrics.json", metrics)
    if metrics:
        print(f"[OK] 完成 {len(rows)} 条预测，准确率 {metrics['accuracy']:.4f}，Brier {metrics['brier']:.4f}")
    elif args.text is None:
        print(f"[OK] 完成 {len(rows)} 条预测，结果保存于 {args.output}")
    if args.text is not None:
        print(json.dumps(results[0].export_answer(), ensure_ascii=False, indent=2))


def main() -> None:
    """读取命令参数并加载原始模型或指定训练轮次。"""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = build_common_parser()
    add_infer_arguments(parser)
    args = parser.parse_args()
    cfg = load_settings(args.config, args.set)
    predict(cfg, args)


if __name__ == "__main__":
    main()
