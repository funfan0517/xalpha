# -*- coding: utf-8 -*-
"""v17 · 标普500 · EQ_V12_V10 等权（V12 八态趋势 + V10 波动层）。

来源：`research/leg_rank/_leg_rank.md` §7 落地汇总（2026-12-11 用户指定采用）。
2026-12-11 用户要求把标普500 的采用项从 EQ13（V12+V9）改为 **EQ_V12_V10（V12+V10）**：
V12 八态趋势负责趋势许可，V10 波动层负责波动/换手压缩，两条原生引擎各 1/2。
⚠ 该组合在全历史 / 5y / 3y 三个窗口都**未过双闸门**（全历史净夏普 0.59 vs ★1 V12 0.64），
属用户指定项，报告与看板必须标「用户指定」；与全历史 ★1 的差距不得当成策略进步。

规则：V12 与 V10 的逐日决策仓位等权（V10 按其 T+2 语义先换算成决策序列）→
执行层 10pp 幅度阈值。`weight(t)` = t 日收盘决策，`run()` 内 `shift(1)` → T+1 收益生效。
成本：研究口径统一单边 10bp，空仓货基 1.40%。
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_HERE)
_VL = os.path.dirname(_STRAT)
for _p in (_HERE, _STRAT, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _top3_bridge import CASH_ANNUAL, FEE_SIDE, STEP, WARMUP, bridge, step  # noqa: E402

LEG = "spx"
LABEL = "v17 标普500 · EQ_V12_V10 等权（V12+V10）"
STATUS = "用户指定（2026-12-11）"
RULE_TXT = "(V12 八态趋势许可 + V10 波动层) 等权融合，两条原生引擎各 1/2；执行层 10pp 幅度阈值"
PARAMS = {}

def load(leg=LEG):
    """该腿信号价：真实指数收盘（黄金 = 518880 场内 ETF）。"""
    return bridge.load(leg)


def weight(px):
    """t 日收盘决策仓位 ∈ [0,1]（含 T+1 时滞前的最后一步 + 执行层 10pp 阈值）。"""
    px = px.astype("float64")
    w = (bridge.v12(px, LEG) + bridge.v10(px, LEG)) / 2.0
    return step(w.reindex(px.index).fillna(0.0).clip(0.0, 1.0))


def run(px, sig=None, cash=None, fee=None):
    s = weight(px) if sig is None else sig
    return bridge.run(px, s, cash=cash, fee=fee)


def perf(nav):
    return bridge.perf(nav)
