# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : decision.py
Time     : 2026/11/28 21:00
Author   : gpc
Contact  : phone@163.com
Desc     : 中文决策微调命令行入口。
Detail   : prepare、predict、train 和 compare 分步运行；命令行覆盖项会进入本轮有效配置。
"""
import argparse
import sys
from pathlib import Path

from evaluation import compare_predictions
from prepare_data import prepare_data
from settings import add_infer_arguments, add_train_arguments, build_common_parser, load_settings


def build_parser() -> argparse.ArgumentParser:
    """与独立入口共用相同的参数名和默认样本数。

    Returns:
        包含四个子命令的参数解析器。
    """
    parser = build_common_parser()
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="准备统一单选分区")
    prepare.add_argument("--source", choices=("massive", "c3"), default="massive", help="选择数据来源")
    prepare.add_argument("--raw-dir", type=Path, help="从本地读取原始数据文件")
    train = commands.add_parser("train", help="训练所选决策模型")
    add_train_arguments(train)
    predict = commands.add_parser("predict", help="单条或批量推理")
    add_infer_arguments(predict)
    compare = commands.add_parser("compare", help="比较独立进程保存的两份预测")
    compare.add_argument("--before", type=Path, required=True, help="原始预测 JSONL")
    compare.add_argument("--after", type=Path, required=True, help="微调后预测 JSONL")
    compare.add_argument("--output", type=Path, required=True, help="新建结果目录")
    return parser


def main() -> None:
    """调用相应子命令，保留底层异常堆栈。"""
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()
    if args.command == "compare":
        report = compare_predictions(args.before, args.after, args.output)
        delta, changes = report["delta"], report["changes"]
        print(
            f"[OK] 准确率变化 {delta['accuracy'] * 100:+.2f} 个百分点，"
            f"Brier 变化 {delta['brier']:+.4f}，错转对 {changes['wrong_to_right']} 条，"
            f"对转错 {changes['right_to_wrong']} 条"
        )
        return
    cfg = load_settings(args.config, args.set)
    if args.command == "prepare":
        report = prepare_data(cfg.data, args.raw_dir, args.source)
        counts = [report["splits"][s]["selected"] for s in ("train", "validation", "test")]
        print(f"[OK] 训练、验证、测试样本数 {counts}，数据文件合计 {report['bytes']} 字节")
    elif args.command == "train":
        from train import run_training

        run_training(cfg, args)
    else:
        from infer import predict

        predict(cfg, args)


if __name__ == "__main__":
    main()
