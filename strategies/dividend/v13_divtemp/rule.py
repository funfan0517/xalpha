#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 · 多因子组合温度策略（pe/pb/rsi14/股息率/股债利差/年线乖离）—— 参数权威源

`RULES.md` 是文字版，本文件是代码版。核心公式来自 2026-12 的候选横向研究：12 个候选在 3 个样本上的综合排名。
2026-12-15 统一温度口径：分项先滚动分位标准化 -> 加权合成固定 0–100 -> 固定阈值；
统一口径下 `pe_pb` 在多因子组第一、12 候选合并第三，执行信号仍为 `pe_pb`（PE+PB 双估值）。

    执行温度 = 50% × T_pe + 50% × T_pb

口径：
  * PE：中证官网 `index-perf` 的 `peg`（加权静态），7 只全有；
  * PB：etf.run 等权日频（仅 A 股 6 只）；**港股 930914 无 PB 历史 -> 温度 = PE 分位**
    （权重自动归一，见 `factors.score_panel`）。
  * 分位窗口滚动 60 个月（5 年）、最少 36 个月；含当前点。

保留但**不进温度**的“红利旁证”（只在读数卡展示）：
  * 股债利差 = 股息率 − 10Y（A 股中债、港股美债；港股美债锚仍是必要的口径校验）；
  * 股息率、RSI14、估算派息率。
研究里股息率/利差四项单独成温（`v13_4d` 旧四维、`div61`、`spread_only`、`dy_only`）都不如双估值稳定；
在 2026-12-22 校准口径下，纯 RSI14（`rsi14_only`）综合第二、`pe_pb_rsi14` 多因子组第三，故执行温度暂不变。
"""
from __future__ import annotations

import os

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)                       # strategies/dividend
ROOT = os.path.dirname(os.path.dirname(_STRAT))      # 仓库根

SIGNAL = "divtemp"
TITLE = "V13 · 多因子组合温度策略（pe/pb/rsi14/股息率/股债利差/年线乖离）"

# ------------------------------------------------------------------ 因子与权重
FACTORS = ("pe", "pb")
LABEL = {"pe": "PE", "pb": "PB"}

W = {"pe": 0.50, "pb": 0.50}
# 方向：PE / PB 越高越贵 = 越热
SIGN = {"pe": +1, "pb": +1}
PB_FALLBACK = "PE"           # 港股 930914 无 PB 历史，温度退化为 PE 分位

# 分位窗口：滚动 60 个月末观测（含当前），最少 36 个月
PCT_WIN = 60
PCT_MIN_N = 36
RSI_N = 14

# 各因子温度校准：把因子原始值按「自身历史分位频率」映射到统一温度刻度。
# CALIB_T 是统一刻度上的 偏热/过热/沸腾；对应因子自身历史的分位为 t/100，
# 即各因子各有自己的阈值（top 35%/25%/15%），再进同一张动作表。
CALIB_T = (65, 75, 85)
CALIB_MIN_N = 36

# 对照：2 年短窗（与 V9 同量级），只为展示口径敏感性，不参与主温度
PCT_WIN_SHORT = 24
PCT_MIN_N_SHORT = 18

# ------------------------------------------------------------------ 档位与动作
# 温度 ≥ 下限 -> (状态, 建议操作)
BANDS = [
    (85, "沸腾", "停止买入；分批减仓（分 4 次，每次 1/4 仓）；底仓吃息"),
    (75, "过热", "停止加仓；可止盈 1/3；红利再投照常"),
    (65, "偏热", "暂停新增买入；持有观望，红利再投照常"),
    (45, "中性", "按计划定投 / 持有，不加码不减仓"),
    (35, "偏冷", "正常定投；新资金可小幅加码（单批 ≤ 计划总资金 15%）"),
    (20, "冷", "分批加仓：4–6 批，每 2–4 周一批，单批 ≤ 计划总资金 15%"),
    (0, "冰点", "加快分批节奏、提高单批额度；仍不一次性满仓"),
]

# 仓位纪律（规则层，不随温度变化）
MAX_SINGLE_BATCH = 0.15      # 单批 ≤ 计划总资金 15%
MAX_BATCHES = 6              # 单轮加仓最多 6 批
TAX_HK_DIV = 0.20            # 港股通个人投资者 H 股股息红利税约 20%（税后利差仅展示）

# 组合层仓位系数（V13-T 温度折扣）：目标权重 = 系数 / N，剩余现金
POS_MULT = [(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)]


def pos_mult(temp: float) -> float:
    for lo, m in POS_MULT:
        if temp >= lo:
            return m
    return 1.0

# ------------------------------------------------------------------ 标的池
# 7 个指数：6 个 A 股红利 + 1 个港股通高股息。
# 入选条件：① 中证官网 index-perf 有日频 OHLC + pe（2016 年以来连续）；② 中证官网
# 《指数估值》有最新 dy1（A 股另有月度股息率历史；港股用「派息率 / PE」反推历史）。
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

MKT_ANCHOR = {"CN": "中债10Y", "HK": "美债10Y"}
ANCHOR_FULL = {"CN": "中债 10 年期国债收益率", "HK": "美债 10 年期国债收益率（FRED DGS10）"}

# ------------------------------------------------------------------ 港股股息率口径
# 中证官网只提供最近约 20 个交易日的日频股息率，港股 930914 没有可用的月度股息率历史
# （`yield_hist.py` 明确「港股不做 A 股代理」）。
# 这里用恒等式 股息率 = 派息率 / PE 反推历史：派息率取「最新官方快照 dy1 × pe1」，
# 于是最新点的反推值 = 官方 dy1（构造上相等），历史序列只承担「分位」用途。
# 局限：派息率变化（分红下调 / 成分调整）会带来偏差，见 RULES.md §六。
HK_PAYOUT_SOURCE = "csindex 指数估值最新快照：派息率 = dy1 × pe1"

# ------------------------------------------------------------------ 路径
DATA_DIR = os.path.join(_DIR, "data")
IDX_DIR = os.path.join(DATA_DIR, "_idx")
SNAP_JSON = os.path.join(DATA_DIR, "_csindex_value.json")     # 官方指数估值快照（近 20 日）
US10Y_CSV = os.path.join(DATA_DIR, "_us10y_d.csv")            # FRED DGS10 日频
BT_DIR = os.path.join(_DIR, "backtest")
DAILY_DIR = os.path.join(_DIR, "daily")

DIV_YIELD_CSV = os.path.join(ROOT, "data", "valuation", "_div_yield_m.csv")                # A 股指数股息率月度历史
BOND_CN_D = os.path.join(ROOT, "data", "caches", "bt", "bond10y_d.csv")         # 中债 10Y 日频
BOND_US_M = os.path.join(ROOT, "data", "caches", "bt", "ust10y_m.csv")          # 美债 10Y 月频（兜底）
ETF_RUN_CSV = os.path.join(ROOT, "data", "valuation", "_etfrun_eva.csv")                   # A 股指数日频等权 PE/PB

OUT_REPORT = os.path.join(BT_DIR, "_v13_report.md")
OUT_MD = os.path.join(DAILY_DIR, "_v13_signal.md")
OUT_JSON = os.path.join(DAILY_DIR, "_v13_signal.json")


def band_of(temp: float):
    """温度 -> (状态, 动作)。"""
    for lo, name, act in BANDS:
        if temp >= lo:
            return name, act
    return BANDS[-1][1], BANDS[-1][2]
