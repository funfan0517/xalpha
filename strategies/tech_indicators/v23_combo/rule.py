# -*- coding: utf-8 -*-
"""变种 23 · 六单指标组合优化（研究候选，非生产参数）。

本文件是 V23 的**参数权威源**，标的池与 `v20_vol_layer` 一致
（第三类 31 只行业主题 ETF + 第一/二类 21 条真实指数 = 52 只，均派生自
`data/reference/_universe.md`）。

  默认执行口径 `MACD+BOLL[pow2]`（用户 2026-12-29 决定，全池 52 只统一套用）
  - `W = ((MACD信号 + BOLL信号) / 2)²`（0~1 连续仓位，agg 族最优）；
  - 由 `signal_panel()` / `latest_weights()` 实现，`backtest.py` 与 `research/05_daily_exec_opt/daily/_default_daily.py`
    必须以此口径为准。

  历史研究主候选 `MA+MACD[pow2]×MA+RSI[min->xs5]@0.65`（仅作历史记录）
  - 分量 A：`MA+MACD[pow2]` = (MA信号 + MACD信号)/2 的平方（保守仓位聚合）；
  - 分量 B：`MA+RSI[min->xs5]` = MA 与 RSI 同时看多（AND）的标的中，
    按过去 20 日收益取前 5 只、每只目标仓位 100%（家族禁止杠杆，故投入约 5/52 资金）；
  - 集成：`W = (1−0.65)·A + 0.65·B`；
  - 保留在 `research_primary_panel()` / `research_primary_weights()`，供
    `research/05_daily_exec_opt/_daily_exec_opt.py` 复现旧研究产物。

信号严格因果（第 t 日只用 t 及以前数据），T 日收盘出信号、T+1 日收盘成交，
成本/货基/年化口径由家族 `_cost.py` 决定。本规则的输入是
`_combo_common.load_panel()` 构建的面板，不是单只标的序列。

**纪律（AGENTS.md §9 / §11）**：
  - `DAILY_ENABLED = False` —— 未注册 `pipeline/strategies.json`，不进每日操作报告 / 调度；
  - 不修改 v11~v16 任何 `rule.py`，不改变任何现行生产参数；
  - 默认口径 `MACD+BOLL[pow2]`：夏普 +0.662 vs 锚定 MACD +0.539（Δ +0.123、
    三段差 +0.18/+0.04/+0.18、暴露 21.7%），相对锚定与买入持有均 §11 路径 A 通过；
    按用户指令跳过第 4 步因果复核，仅作研究候选，不作为上线建议。
  - 2026-12-28 池改为 52 只（同 v20）并修订选型口径（锚定事前固定 MACD、训练段排序 +
    OOS 验收）后重跑：第 3 步 1181 个配置中 10 个通过全样本 §11、3 个全样本+OOS 双通过
    （均为 `MACD+BOLL[pow2]×MACD+RSI[min->gate2]@0.20/0.35/0.50`，去重 1 个核心）；
    04 复核置换 p=0.353、逐年独立胜出 7/10、20bp 不通过，仍无稳健可上线候选。
    旧主候选夏普 +0.597 vs MACD +0.539（Δ +0.058、三段差 −0.09/+0.00/+0.09、暴露 15.4%
    < 20% 门槛），§11 不通过。

模拟结果，非投资建议。
"""
from __future__ import annotations

import numpy as np

VARIANT = "V23"
DAILY_ENABLED = False
# 锚定策略事前固定为生产锚定 MACD（与 research/_combo_common.py::FIXED_ANCHOR 一致）
ANCHOR = "MACD"
SIGNAL_KEYS = ("MA", "VOL", "MACD", "KDJ", "BOLL", "RSI")

# 默认执行口径（2026-12-29 用户决定，与 research/05_daily_exec_opt/daily/_default_daily.py::DEFAULT_STRATEGY 一致）
DEFAULT_STRATEGY = "MACD+BOLL[pow2]"
DEFAULT_KEYS = ("MACD", "BOLL")
DEFAULT_MODE = "pow2"

# 历史研究主候选参数（与 research/03_combo_opt 的网格一一对应）
AGG_A_KEYS = ("MA", "MACD")
AGG_A_MODE = "pow2"
AGG_B_KEYS = ("MA", "RSI")
AGG_B_MODE = "min"
XS_K = 5
MOM_WIN = 20
LAMBDA = 0.65
THRESHOLD = 0.01

# 备选核心机制（旧 31 只 ETF 池下第 4 步复核的其余三个 §11 通过候选；
# 2026-12-28 新 52 只池下无 §11 通过候选，保留作历史记录）
ALTERNATIVES = (
    "MA+VOL+KDJ[hyst:0.67/0.33]×MA+RSI[min->xs5]@0.80",
    "MA+MACD+RSI[hyst:0.67/0.33]×MA+RSI[min->xs5]@0.80",
    "MA+RSI[min->xs5]",
)


def agg_signal(sig, subset, mode):
    """子集内信号聚合（0~1 目标仓位矩阵，形状 (D,C)）。"""
    M = np.stack([sig[k] for k in subset], axis=0)
    k = len(subset)
    score = M.sum(axis=0) / k
    if mode == "pow2":
        return np.power(score, 2.0)
    if mode == "min":
        return (M.sum(axis=0) >= k).astype(float)
    if mode == "mean":
        return score
    raise ValueError(f"unknown mode: {mode}")


def xs_mom(w, panel, k=XS_K, win=MOM_WIN):
    """在 w>0 的标的中按过去 win 日收益取前 k 只，目标仓位 100%（无杠杆）。"""
    close, prev = panel["close"], panel["prev_active"]
    D, Cnum = close.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        mom = close / np.vstack([np.full((win, Cnum), np.nan), close[:-win]]) - 1.0
    mom = np.where(prev, mom, np.nan)
    # 只用 w>0 且动量有限的标的；勿用默认 nan_to_num（会把 -inf 变成有限大数，
    # 从而在全票 0 / 陈旧 bar 日仍按代码顺序硬选出前 k 只）
    score = np.where((w > 0) & np.isfinite(mom), mom, -np.inf)
    out = np.zeros((D, Cnum), dtype=float)
    for t in range(D):
        cand = np.flatnonzero(score[t] > -np.inf)
        if len(cand) == 0:
            continue
        out[t, cand[np.argsort(-score[t, cand])[:k]]] = 1.0
    return out


def signal_panel(panel):
    """返回默认执行口径 `MACD+BOLL[pow2]` 的 (D,C) 目标仓位矩阵（T 日收盘算、T+1 成交）。"""
    return agg_signal(panel["sig"], DEFAULT_KEYS, DEFAULT_MODE)


def research_primary_panel(panel):
    """返回历史研究主候选的 (D,C) 目标仓位矩阵（仅供复现 05 步旧研究产物）。"""
    wa = agg_signal(panel["sig"], AGG_A_KEYS, AGG_A_MODE)
    wb = xs_mom(agg_signal(panel["sig"], AGG_B_KEYS, AGG_B_MODE), panel)
    return (1.0 - LAMBDA) * wa + LAMBDA * wb


def _weights_of(W, panel, threshold):
    return {
        "date": panel["dates"][-1],
        "prev_date": panel["dates"][-2],
        "codes": list(panel["codes"]),
        "weights": [float(x) for x in W[-1]],
        "prev_weights": [float(x) for x in W[-2]],
        "single_signals": {
            k: [float(x) for x in panel["sig"][k][-1]] for k in SIGNAL_KEYS
        },
        "threshold": threshold,
    }


def latest_weights(panel, threshold=THRESHOLD):
    """最新交易日各标的默认口径目标仓位（含动作判断需要的前一日仓位）。"""
    return _weights_of(signal_panel(panel), panel, threshold)


def research_primary_weights(panel, threshold=THRESHOLD):
    """历史研究主候选的最新交易日目标仓位（仅供复现 05 步旧研究产物）。"""
    return _weights_of(research_primary_panel(panel), panel, threshold)
