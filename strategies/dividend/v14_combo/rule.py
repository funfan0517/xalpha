#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 六因子全组合温度策略 —— 参数权威源

在 V13 的六个「各自按自身历史分位频率校准到统一 0–100 温度刻度」的单因子之上，
穷举所有 2^6−1 = 63 个非空等权组合（6 个单因子 + 15 个 2 因子 + 20 个 3 因子 +
15 个 4 因子 + 6 个 5 因子 + 1 个 6 因子），全部走同一张 BANDS / POS_MULT 动作表，
在同一执行口径下横向回测。

与 V13 的关系
  * 数据与因子校准完全复用 `v13_divtemp`（data.py / factors.py / strategy_backtest.py），
    不复制缓存、不重定义温度刻度，保证与 V13 口径逐位可比；
  * V13 的执行信号 `pe_pb` 就是本策略 k=2 组合中的 `pe+pb`；
  * 本策略是研究产物，不进每日操作报告 / 调度（AGENTS.md §9）。
"""
from __future__ import annotations

import os

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)                       # strategies/dividend
ROOT = os.path.dirname(os.path.dirname(_STRAT))      # 仓库根
V13 = os.path.join(_STRAT, "v13_divtemp")            # 数据与因子校准复用 V13

SIGNAL = "divtemp_combo"
TITLE = "V14 · 六因子全组合温度策略（单因子 + 2/3/4/5/6 因子等权组合）"

# ------------------------------------------------------------------ 六个单因子
# 全部为「越高越热」，由 factors.calibrate_factor 按自身历史分位频率校准到统一 0–100 刻度：
#   PE/PB/RSI14/年线乖离 sign=+1；股息率/股债利差 sign=−1。
FACTORS = ("pe", "pb", "rsi14", "dy", "spread", "dev250")
T_COL = {
    "pe": "T_pe", "pb": "T_pb", "rsi14": "T_rsi",
    "dy": "T_dy", "spread": "T_spread", "dev250": "T_dev250",
}
LABEL = {
    "pe": "PE", "pb": "PB", "rsi14": "RSI14",
    "dy": "股息率", "spread": "股债利差", "dev250": "年线乖离",
}
# 港股 930914 无 PB 历史：
#   * 单因子 pb 组合 -> 退化为 PE 温度（与 V13 的 pb_only 港股口径一致，保证三样本共同窗非空）；
#   * 含 PB 的多因子组合 -> 按可用因子权重归一（PB 自动剔除），与 V13 的 _weighted 一致。
PB_FALLBACK = "pe"

# 组合规模：1..6 全部非空子集，等权
MIN_K, MAX_K = 1, len(FACTORS)

# ------------------------------------------------------------------ 温度档位与动作（透传 V13）
BANDS = [
    (85, "沸腾", "停止买入；分批减仓（分 4 次，每次 1/4 仓）；底仓吃息"),
    (75, "过热", "停止加仓；可止盈 1/3；红利再投照常"),
    (65, "偏热", "暂停新增买入；持有观望，红利再投照常"),
    (45, "中性", "按计划定投 / 持有，不加码不减仓"),
    (35, "偏冷", "正常定投；新资金可小幅加码（单批 ≤ 计划总资金 15%）"),
    (20, "冷", "分批加仓：4–6 批，每 2–4 周一批，单批 ≤ 计划总资金 15%"),
    (0, "冰点", "加快分批节奏、提高单批额度；仍不一次性满仓"),
]
POS_MULT = [(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)]


def pos_mult(temp: float) -> float:
    for lo, m in POS_MULT:
        if temp >= lo:
            return m
    return 1.0


def band_of(temp: float):
    for lo, name, act in BANDS:
        if temp >= lo:
            return name, act
    return BANDS[-1][1], BANDS[-1][2]


# ------------------------------------------------------------------ 回测口径（与 V13 RULES.md §二 一致）
COST = 0.0010          # 单边 0.10%
CASH_Y = 0.015         # 现金 1.5%/年（Sharpe 亦按此扣除空仓计息）
CASH_ANNUAL = CASH_Y   # §11 判定口径别名
# §11 有效性判定（决策口径，绝对增幅，非显著性检验）
SEG_SPLIT = (0.30, 0.30, 0.40)   # 前 30% / 中 30% / 后 40%
PATH_A_FULL_DELTA = 0.10         # 全样本夏普绝对增幅 > 0.1
PATH_B_MDD_GAIN_PP = 5.0         # 路径 B：MDD 改善 > 5pp
MDD_WORSE_PP = 2.0               # 路径 A：MDD 恶化不超过 2pp
EXPO_FLOOR = 0.20                # 平均仓位暴露 ≥ 20%

# ------------------------------------------------------------------ 样本（与 V13 RULES.md §二 三样本一致）
A4 = ["000922", "H30269", "000824", "000825"]
B5 = A4 + ["930914"]
C7 = ["000922", "H30269", "930955", "000824", "000825", "931468", "930914"]
SAMPLES = [
    ("A股4指数（合成收益）", A4, "synth", "A 股价格收益 + 真实股息率/12；4 只全 A 股红利"),
    ("含港股5指数（合成收益）", B5, "synth", "A 股价格收益 + 真实股息率/12；港股仅价格收益"),
    ("7只基金净值", C7, "nav", "基金累计净值（含分红再投、已扣费用）"),
]
PRIMARY = "A股4指数（合成收益）"
INDEXES = [
    dict(index="000922", short="中证红利",       mkt="CN", fund="090010"),
    dict(index="H30269", short="中证红利低波",   mkt="CN", fund="007467"),
    dict(index="930955", short="红利低波100",    mkt="CN", fund="008115"),
    dict(index="000824", short="国企红利",       mkt="CN", fund="561060"),
    dict(index="000825", short="央企红利",       mkt="CN", fund="561580"),
    dict(index="931468", short="红利质量",       mkt="CN", fund="016441"),
    dict(index="930914", short="港股通高股息",   mkt="HK", fund="018388"),
]
CODES = [x["index"] for x in INDEXES]
BY_INDEX = {x["index"]: x for x in INDEXES}
FUND_OF = {x["index"]: x["fund"] for x in INDEXES}

# ------------------------------------------------------------------ 路径
DATA_DIR = os.path.join(V13, "data")                 # 复用 V13 缓存
IDX_DIR = os.path.join(DATA_DIR, "_idx")
BT_DIR = os.path.join(_DIR, "backtest")
DAILY_DIR = os.path.join(_DIR, "daily")
OUT_MD = os.path.join(BT_DIR, "_v14_report.md")
OUT_JSON = os.path.join(BT_DIR, "_v14_results.json")
OUT_SIGNAL_MD = os.path.join(DAILY_DIR, "_v14_signal.md")
OUT_SIGNAL_JSON = os.path.join(DAILY_DIR, "_v14_signal.json")
