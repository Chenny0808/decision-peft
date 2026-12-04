# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--
Project  : decision-peft
File     : prepare_typed.py
Time     : 2026/12/04
Author   : gpc
Contact  : phone@163.com
Desc     : 从 MASSIVE、LCQMC 和中文 STS-B 准备三类标准问题。
Detail   : 文本单题，保留来源分片。
"""
import argparse
import hashlib
import io
import random
import sys
import zipfile
from collections import Counter
from pathlib import Path

from prepare_data import SCENARIOS, read_checked_file
from settings import DecisionRecord, Sample, load_samples, sample_balanced, text_key, write_json, write_rows

ROOT = Path(__file__).resolve().parent
URL = "https://github.com/shibing624/text2vec/releases/download/1.1.2/senteval_cn.zip"
SHA256 = "9b0e22ca55c701a7f791db55d724ebc28bf8dc212ca89c56cf3eb508daa3db8c"
SIZES = {"train": 2000, "validation": 400, "test": 400}
LEVELS = ["完全无关", "话题略有关联", "部分内容相似", "主要意思相近但有重要差异", "大体相同只有细微差异", "意思完全相同"]


def convert_massive(row: Sample) -> Sample:
    """固定类别使用来源场景键，动态片段使用题内键。"""
    names = {description: key for key, description in SCENARIOS.items()}
    keys = [names[item] if row.task == "scenario" else f"opt_{i}"
            for i, item in enumerate(row.options, 1)]
    data = row.model_dump()
    data["questions"][row.task].update(labels=keys, criteria=dict(zip(keys, row.options)))
    data["targets"][row.task]["label"] = keys[row.options.index(row.label)]
    data["meta"] = {"source": "MASSIVE-zh-CN"}
    sample = Sample.model_validate(data)
    return sample


def select_pairs(archive: zipfile.ZipFile, source: str, split: str, size: int,
                 seen: set, rng: random.Random) -> list[Sample]:
    """随机无放回抽样，忽略句对顺序查重，保留源文件原始等级。"""
    part = "valid" if split == "validation" else split
    lines = archive.read(f"senteval_cn/{source}/{source}.{part}.data").decode("utf-8-sig").split("\n")
    indices = list(range(len(lines)))
    rng.shuffle(indices)
    if source == "LCQMC":
        name, kind = "intent_match", "noul"
        instructions = "这两个问题的意图是否相同？"
        criteria = {"no": "意图不同", "yes": "意图相同"}
    else:
        name, kind = "similarity", "score"
        instructions = "两句话的语义相似程度是几分？0 分最低，5 分最高。"
        criteria = {str(i): f"{i} 分，{level}" for i, level in enumerate(LEVELS)}
    question = dict(type=kind, instructions=instructions, labels=list(criteria), criteria=criteria)
    rows = []
    for index in indices:
        line = lines[index].strip()
        if not line:
            continue
        a, b, label = line.split("\t")
        key = tuple(sorted((text_key(a), text_key(b))))
        if key in seen or not all(key):
            continue
        seen.add(key)
        if source == "LCQMC":
            label = {"0": "no", "1": "yes"}[label]
        row = Sample.model_validate(dict(
            id=f"{source}-{part}-{index+1}", state=f"句子一：{a}\n句子二：{b}",
            questions={name: question}, targets={name: {"label": label}}, meta={"source": source}))
        rows.append(row)
        if len(rows) == size:
            break
    if len(rows) != size:
        raise ValueError(f"{source} 的 {split} 分片不足 {size} 条")
    return rows


def main() -> None:
    """校验来源摘要，生成分片、统计信息和可供三端参考的 JSON Schema。"""
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="可选本地 senteval_cn.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "data/typed")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    rng = random.Random(42)
    manifest = dict(schema_version=1, seed=42, archive_url=URL, archive_sha256=SHA256, splits={})
    ids, states, pairs = set(), set(), set()
    splits = {}
    with zipfile.ZipFile(io.BytesIO(read_checked_file(URL, args.archive, SHA256))) as archive:
        for split, size in SIZES.items():
            file = ROOT / "data/choice" / (split + ".jsonl")
            selected = sample_balanced(load_samples(file), size, 42)
            rows = [convert_massive(row) for row in selected]
            for source in ("LCQMC", "STS-B"):
                rows.extend(select_pairs(archive, source, split, size, pairs, rng))
            rng.shuffle(rows)
            for row in rows:
                key = text_key(row.text)
                if row.id in ids or key in states:
                    raise ValueError(f"重复题目 {row.id}")
                ids.add(row.id)
                states.add(key)
            splits[split] = rows
            manifest["splits"][split] = dict(massive_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                types=dict(Counter(x.kind for x in rows)),
                labels={k: dict(Counter(x.label for x in rows if x.kind == k)) for k in ("noul", "score")})
    args.output.mkdir(parents=True)
    for split, rows in splits.items():
        path = args.output / (split + ".jsonl")
        write_rows(path, [row.model_dump() for row in rows])
        manifest["splits"][split]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(args.output / "manifest.json", manifest)
    write_json(args.output / "schema.json", DecisionRecord.model_json_schema())
    print("[OK] 三类题目已生成，统计与来源摘要见 manifest.json")


if __name__ == "__main__":
    main()
