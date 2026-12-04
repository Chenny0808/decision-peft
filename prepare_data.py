# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : prepare_data.py
Time     : 2026/12/04 10:00
Author   : gpc
Contact  : phone@163.com
Desc     : 分别从 MASSIVE 简体中文和 C³ 中文对话构建统一格式的单选分区。
Detail   : 保留分区，按规范化正文去重。原始标注仅用于生成题目、候选和监督标签。
"""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import random
import re
from typing import Optional
from urllib.request import urlopen

from settings import DataSettings, Sample, sample_balanced, text_key, write_json, write_rows

# 固定官方仓库的 Parquet 转换版本。只下载 zh-CN 文件，用摘要校验来源。
REPOSITORY = "https://huggingface.co/datasets/AmazonScience/massive"
REVISION = "ed58ac423a2f4121720918bf5301577edce4ffd3"
DIGESTS = {
    "train": "ff3f4ff65f2e7419ec8ee01f9e5e8f50b500fd1fdc4affcb29dc57e04aa7a6bf",
    "validation": "582f45a93e7a5b8f8094746b585f12e5f98ba13be3ee1a42ee4d866f190d7506",
    "test": "7eca92a47e6bffeec3fc7de751948b82904680353a42eef7e8c6fdbe89adb2db",
}
# C³-D 是对话阅读理解，仅用于非商业研究。
C3_REPOSITORY = "https://github.com/nlpdata/c3"
C3_REVISION = "1f41682ebb684d63afe7c583c8f38e137fc8a826"
C3_DIGESTS = {
    "train": "baf81f327dee84c6f451c9a4dd662e6193c67473b8791ffb72cce75cdb528f20",
    "validation": "8c7054930a40aeb288ad7c51c42fa93d54aef678ccab29c75d46a7432f4f6278",
    "test": "e9920491b31f9d00ecf31e51727b495dd6b0d05f4a96f273a343e81b6775a8f0",
}
SCENARIOS = {
    "calendar": "日程管理",
    "email": "邮件与联系人",
    "play": "娱乐播放",
    "qa": "知识问答",
    "transport": "交通出行",
    "iot": "智能家居",
}
# 字段名称只用于构造问题，正文始终使用无标注的原始用户话语。
FIELDS = {
    "date": "日期",
    "time": "时间",
    "timeofday": "时段",
    "place_name": "地点",
    "event_name": "事件名称",
    "person": "人名",
    "media_type": "媒体类型",
    "business_name": "商家名称",
    "weather_descriptor": "天气描述",
    "transport_type": "交通工具",
    "food_type": "食物类型",
    "relation": "人际关系",
    "artist_name": "艺人名",
    "device_type": "设备类型",
    "house_place": "家中的位置",
    "list_name": "清单名",
    "business_type": "商家类型",
    "news_topic": "新闻主题",
    "music_genre": "音乐风格",
    "radio_name": "电台名",
    "song_name": "歌曲名",
    "color_type": "颜色",
    "game_name": "游戏名",
    "time_zone": "时区",
    "app_name": "应用名",
    "general_frequency": "频率",
    "playlist_name": "播放列表名",
}


def read_checked_file(url: str, file: Optional[Path], expected: str) -> bytes:
    """校验下载内容或离线文件与官方固定版本逐字节一致。"""
    if file is None:
        with urlopen(url, timeout=60) as source:
            content = source.read()
    else:
        content = file.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"原始文件的 SHA-256 与固定版本不符：{file or url}")
    return content


def read_c3(split: str, raw_dir: Optional[Path]) -> list[dict]:
    """读取官方带答案的对话，保留材料编号和原始选项顺序。"""
    part = "dev" if split == "validation" else split
    filename = f"c3-d-{part}.json"
    url = f"https://raw.githubusercontent.com/nlpdata/c3/{C3_REVISION}/data/{filename}"
    source = raw_dir / filename if raw_dir else None
    data = json.loads(read_checked_file(url, source, C3_DIGESTS[split]))
    rows = [{"id": uid, "utt": "\n".join(lines), "questions": questions} for lines, questions, uid in data]
    return rows


def make_reading_sample(row: dict, rng: random.Random) -> Optional[Sample]:
    """一篇对话随机选一道有效题，剔除显式引用答案顺序的候选。"""
    if not row["utt"].strip():
        return None
    valid = []
    for index, item in enumerate(row["questions"]):
        options = [x.strip() for x in item["choice"]]
        label = item["answer"].strip()
        unique = len({text_key(x) for x in options}) == len(options)
        if not unique or not all(options) or label not in options or not item["question"].strip():
            continue
        if any(re.search(r"以上|上述|前两项|[A-DＡ-Ｄ].{0,3}[A-DＡ-Ｄ]", x) for x in options):
            continue
        valid.append(
            Sample(
                id=f"c3-d-{row['id']}-{index}",
                task="reading",
                text=row["utt"],
                question=item["question"],
                options=options,
                label=label,
            )
        )
    sample = rng.choice(valid) if valid else None
    return sample


def read_massive(split: str, raw_dir: Optional[Path]) -> tuple[list[dict], list[str]]:
    """读取一个官方分区及其场景编号表，重建数据时才需要 PyArrow。"""
    import pyarrow.parquet as pq

    url = f"{REPOSITORY}/resolve/{REVISION}/zh-CN/{split}/0000.parquet"
    source = raw_dir / f"{split}.parquet" if raw_dir else None
    content = read_checked_file(url, source, DIGESTS[split])
    table = pq.read_table(io.BytesIO(content), columns=["id", "scenario", "utt", "annot_utt"])
    metadata = json.loads(table.schema.metadata[b"huggingface"])
    names = metadata["info"]["features"]["scenario"]["names"]
    result = (table.to_pylist(), names)
    return result


def make_massive_sample(row: dict, scenario: str, rng: random.Random) -> Optional[Sample]:
    """每条话语只生成一道题。优先生成动态片段题，其次生成固定场景题。"""
    uid = f"massive-zh-{row['id']}"
    text = row["utt"].strip()
    pairs = re.findall(r"\[(\w+)\s*:\s*([^\[\]]+)\]", row["annot_utt"])
    fields = [name for name, _ in pairs]
    options = [part.strip() for _, part in pairs]
    unique = len(set(fields)) == len(fields) and len({text_key(x) for x in options}) == len(options)
    # 仅使用正文中存在的片段，排除一题有多个相同类型答案的情况。
    targets = [i for i, name in enumerate(fields) if name in FIELDS]
    if unique and targets and len(options) >= 2 and all(x and x in text for x in options):
        index = rng.choice(targets)
        question = f"这句话中哪个片段表示{FIELDS[fields[index]]}？"
        label = options[index]
        rng.shuffle(options)
        sample = Sample(id=uid, task="span", text=text, question=question, options=options, label=label)
    elif text and scenario in SCENARIOS:
        sample = Sample(
            id=uid,
            task="scenario",
            text=text,
            question="这条请求属于哪种场景？",
            options=list(SCENARIOS.values()),
            label=SCENARIOS[scenario],
        )
    else:
        sample = None
    return sample


def prepare_data(data: DataSettings, raw_dir: Optional[Path], source: str = "massive") -> dict:
    """保留官方分区，同文优先留给测试集，再按任务均衡抽样、混排。

    Args:
        data: 分区输出目录、选取规模及随机种子。
        raw_dir: 可选本地原始文件目录。
        source: 只准备指定来源，massive 或 c3。

    Returns:
        记录版本、来源摘要、样本构成和输出摘要的清单。
    """
    if data.directory.exists():
        raise FileExistsError(f"请指定新的数据目录：{data.directory}")
    report = {
        "repository": REPOSITORY,
        "revision": REVISION,
        "locale": "zh-CN",
        "license": "CC BY 4.0",
        "seed": data.seed,
        "splits": {},
        "bytes": 0,
    }
    digests = DIGESTS
    if source == "c3":
        report.update(repository=C3_REPOSITORY, revision=C3_REVISION, license="仅供非商业研究", subset="C3-D")
        digests = C3_DIGESTS
    elif source != "massive":
        raise ValueError(f"不支持的数据来源：{source}")
    seen_text, seen_ids = set(), set()
    selected = {}
    for split in ("test", "validation", "train"):
        if source == "massive":
            rows, names = read_massive(split, raw_dir)
        else:
            rows = read_c3(split, raw_dir)
        rng = random.Random(data.seed)
        pool = []
        for row in rows:
            key = text_key(row["utt"])
            if key in seen_text or row["id"] in seen_ids:
                continue
            seen_text.add(key)
            seen_ids.add(row["id"])
            if source == "massive":
                sample = make_massive_sample(row, names[row["scenario"]], rng)
            else:
                sample = make_reading_sample(row, rng)
            if sample is not None:
                pool.append(sample)
        size = getattr(data, f"{split}_size")
        items = sample_balanced(pool, size, data.seed)
        selected[split] = items
        report["splits"][split] = {
            "source_sha256": digests[split],
            "source_rows": len(rows),
            "eligible": len(pool),
            "selected": len(items),
            "tasks": dict(Counter(x.task for x in items)),
            "option_counts": dict(Counter(len(x.options) for x in items)),
            "questions": len({x.question for x in items}),
        }
    data.directory.mkdir(parents=True, exist_ok=False)
    for split, items in selected.items():
        path = data.directory / f"{split}.jsonl"
        write_rows(path, [x.model_dump() for x in items])
        report["splits"][split]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        report["bytes"] += path.stat().st_size
    write_json(data.directory / "manifest.json", report)
    return report
