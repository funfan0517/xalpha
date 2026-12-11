# -*- coding: utf-8 -*-
"""v14 · 中证A500 · E2 前二等权融合（V12 + V9）。

来源：`strategies/vol_legs/research/leg_rank/_leg_rank.md`（2026-12-10 合并流程重跑）。
状态：**用户指定采用（2026-12-10）** —— 不是双闸门结论。同尺夏普 0.88 → **0.90**，
但后段 0.50 < 基线 0.55（MAX2 的后段是 0.57），回撤 −17.45% → **−21.68%**。

> 2026-12-10 由 **E2（V3+V12）改为 E2（V12+V9）**：合并流程重排前三后，A500 的
> ★1/★2/★3 = V12(0.88) / V9(0.74) / V2(0.71)，而 E2 只取前两条 → 成分换成 V12 与 V9。
> 用户在同日明确指定「中证A500 最终采用改为 E2 前二等权融合」。
> 5 年窗口里 E2 只有 0.33（原采用项 E2×TV20 是 0.41）—— 换用前请知悉这一点。

规则：`(V12 八态趋势许可 + V9 波动率目标) / 2` —— 两条**跨信号族**的信号等权
（趋势 × 波动层），不重写任何一条规则。
逐日权重直接调各变种的**原生引擎**（经 `strategies/vol_legs/_top3_bridge.py` 隔离加载）。
`weight(t)` = t 日收盘决策，`run()` 内 `shift(1)` → T+1 收益生效。
**2026-12-03 起加执行层 10pp 幅度阈值**（`_top3_bridge.step`）：与当前持仓偏离不足 10pp
不换仓 —— 研究报告（`_beat_best_top3.md`）换手 42.8 → 31.6 次/年，夏普 0.85 不变。
成本：研究口径统一单边 10bp（非该腿原生费率），空仓货基 1.40%。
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

LEG = "a500"
LABEL = "v14 中证A500 · E2 前二等权融合（V12+V9）"
STATUS = "用户指定（2026-12-10）"
RULE_TXT = ("(V12 八态趋势许可 + V9 波动率目标) 等权融合，两条原生引擎各 1/2；"
            "执行层 10pp 幅度阈值")
PARAMS = {"EXEC_STEP": 0.10}

def load(leg=LEG):
    """该腿信号价：真实指数收盘（黄金 = 518880 场内 ETF）。"""
    return bridge.load(leg)


def weight(px):
    """t 日收盘决策仓位 ∈ [0,1]（含 T+1 时滞前的最后一步 + 执行层 10pp 阈值）。"""
    px = px.astype("float64")
    parts = (bridge.v12(px, LEG), bridge.v9(px, LEG))
    w = sum(p.reindex(px.index).fillna(0.0) for p in parts).div(2.0).clip(0.0, 1.0)
    return step(w)


def run(px, sig=None, cash=None, fee=None):
    s = weight(px) if sig is None else sig
    return bridge.run(px, s, cash=cash, fee=fee)


def perf(nav):
    return bridge.perf(nav)
