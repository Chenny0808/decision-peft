# !/usr/bin/python
# -*- coding: utf-8 -*-
"""
IDE--Env : PyCharm--unsloth / Python 3.12
Project  : decision-peft
File     : heads.py
Time     : 2026/12/04 10:00
Author   : gpc
Contact  : phone@163.com
Desc     : 定义四种单选打分方式。
Detail   : 输入是同一次前向产生的上下文向量。各实现返回原始分数，候选掩码由任务层统一处理。
"""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from settings import Settings


@dataclass
class Features:
    """一批样本的上下文表示与读取位置。

    Attributes:
        hidden: [批大小, 序列长度, 底座维度]。
        decision: 答案前最后一个 token 的表示。
        spans: 问题在首列，其后是各选项的文本区间，左闭右开。
        valid: 有效候选位置为 True，填充位置为 False。
    """

    hidden: Tensor
    decision: Tensor
    spans: Tensor
    valid: Tensor


class MarkerHead(nn.Module):
    """只读取冻结词表中对应候选符号的行，梯度流向底座中的 LoRA。"""

    def __init__(self, tokens: list[int]) -> None:
        """登记固定符号编号，不创建可训练参数。"""
        super().__init__()
        self.register_buffer("tokens", torch.tensor(tokens))

    def forward(self, batch: Features, vocabulary: Tensor) -> Tensor:
        """按当前批次最大候选数读取答案符号分数。"""
        ids = self.tokens[: batch.valid.size(1)]
        scores = F.linear(batch.decision.float(), vocabulary[ids].float())
        return scores


class SlotHead(nn.Module):
    """独立学习每个候选位置的输出向量。"""

    def __init__(self, width: int, slots: int, bias: bool) -> None:
        """建立槽位矩阵，可选偏置从零开始。"""
        super().__init__()
        self.slots = nn.Linear(width, slots, bias=bias)
        if bias:
            nn.init.zeros_(self.slots.bias)

    def forward(self, batch: Features, vocabulary: Tensor) -> Tensor:
        """截取本批实际用到的槽位。"""
        scores = self.slots(batch.decision.float())[:, : batch.valid.size(1)]
        return scores


class PointerHead(nn.Module):
    """计算答案位置与每个选项末尾之间的缩放点积。"""

    def __init__(self, width: int, projection_dim: int, bias: bool, normalize: bool) -> None:
        """分别创建查询和键的投影层。"""
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False) if normalize else nn.Identity()
        self.query = nn.Linear(width, projection_dim, bias=bias)
        self.key = nn.Linear(width, projection_dim, bias=bias)
        self.scale = 1 / math.sqrt(projection_dim)

    def forward(self, batch: Features, vocabulary: Tensor) -> Tensor:
        """问题所在的首列不参与候选打分。"""
        ends = (batch.spans[:, 1:, 1] - 1).clamp_min(0)
        rows = torch.arange(ends.size(0), device=ends.device)[:, None]
        keys = self.key(self.norm(batch.hidden[rows, ends].float()))
        query = self.query(self.norm(batch.decision.float())).unsqueeze(1)
        scores = (keys * query).sum(-1) * self.scale
        return scores


class MlpHead(nn.Module):
    """对问题、选项以及二者的逐元素乘积进行共享的非线性打分。"""

    def __init__(self, width: int, hidden_dim: int, dropout: float, normalize: bool) -> None:
        """每对问题与选项得到一个标量。"""
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False) if normalize else nn.Identity()
        self.scorer = nn.Sequential(
            nn.Linear(3 * width, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, batch: Features, vocabulary: Tensor) -> Tensor:
        """利用区间端点的前缀和之差计算均值，排除模板和填充。"""
        prefix = batch.hidden.cumsum(dim=1, dtype=torch.float32)
        prefix = F.pad(prefix, (0, 0, 1, 0))
        starts, ends = batch.spans.unbind(-1)
        rows = torch.arange(ends.size(0), device=ends.device)[:, None]
        lengths = (ends - starts).clamp_min(1).unsqueeze(-1)
        means = (prefix[rows, ends] - prefix[rows, starts]) / lengths
        # 底座可能输出很大的值，标准化可缓解乘积特征放大数值的问题。
        means = self.norm(means)
        options = means[:, 1:]
        question = means[:, :1].expand_as(options)
        pairs = torch.cat((question, options, self.norm(question * options)), dim=-1)
        scores = self.scorer(pairs).squeeze(-1)
        return scores


def build_head(cfg: Settings, tokens: list[int], vocabulary: Tensor) -> nn.Module:
    """按配置创建决策头。

    Args:
        cfg: 包含头类型及专属参数的有效配置。
        tokens: 经分词器验证的单 token 符号编号。
        vocabulary: 当前底座共享的输入和输出权重。

    Returns:
        本次实验唯一使用的打分模块。
    """
    width = vocabulary.size(1)
    kind = cfg.head.type
    if kind == "marker":
        head = MarkerHead(tokens)
    elif kind == "slot":
        head = SlotHead(width, cfg.slot.num_slots, cfg.slot.bias)
        if cfg.slot.init == "token_rows":
            with torch.no_grad():
                head.slots.weight.copy_(vocabulary[tokens[: cfg.slot.num_slots]])
    elif kind == "pointer":
        head = PointerHead(width, cfg.pointer.projection_dim, cfg.pointer.bias, cfg.pointer.normalize)
    else:
        head = MlpHead(width, cfg.mlp.hidden_dim, cfg.mlp.dropout, cfg.mlp.normalize)
    return head
