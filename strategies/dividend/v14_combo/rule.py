#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 六因子全组合温度策略 —— 参数权威源（自包含，不依赖 V13）

数据与因子校准、回测引擎全部内化在本目录：
  * `_data.py`    数据采集 + 缓存（data/_idx/*.csv、_csindex_value.json、_us10y_d.csv）
  * `_factors.py` 月度面板 -> 各因子滚动分位校准 -> 0–100 统一温度刻度
  * `_engine.py`  温度折扣组合回测（simulate / perf / synthetic_tr / fund_nav / mult）
  * `combo.py`    63 子集生成 + 组合温度

优化后规则（2026-12-23 单因子分层优化结论，见 research/single_factor_opt/）：
  * 校准窗 60 → 36 月（最少 24 月），贴合近期 regime、缓解估值中枢漂移；
  * 动作表 base → aggr（沸腾清仓 0 / 过热 0.25 / 偏热 0.50 / <65→1.00），加大高位减仓；
  * 最优单因子 = dev250（年线乖离），36 月窗 + aggr 下 §11 3/3 通过（数值见优化报告）；
  * dy 原始水平仍为负增益，12 月变化率去趋势后翻正（独立研究，见优化报告）。

保留 `POS_MULT_BASE` / `pos_mult_base` 供优化前后对照；`POS_MULT` / `pos_mult` 为优化后默认。
本策略为研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）。
"""
from __future__ import annotations

import os

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)                       # strategies/dividend
ROOT = os.path.dirname(os.path.dirname(_STRAT))      # 仓库根

SIGNAL = "dev250"                                     # 优化后最优单因子
TITLE = "V14 · 六因子全组合温度策略（自包含 · 36 月窗 + aggr 优化口径）"

# ------------------------------------------------------------------ 六个单因子
# 全部为「越高越热」，由 _factors.calibrate_factor 按自身历史分位频率校准到统一 0–100 刻度。
FACTORS = ("pe", "pb", "rsi14", "dy", "spread", "dev250")
SRC = {"pe": "pe", "pb": "pb", "rsi14": "rsi", "dy": "dy",
       "spread": "spread", "dev250": "dev250"}
SIGN = {"pe": +1, "pb": +1, "rsi14": +1, "dy": -1, "spread": -1, "dev250": +1}
W = {"pe": 0.50, "pb": 0.50}                         # 供 _factors.score_panel 的 temp 列使用
T_COL = {
    "pe": "T_pe", "pb": "T_pb", "rsi14": "T_rsi",
    "dy": "T_dy", "spread": "T_spread", "dev250": "T_dev250",
}
LABEL = {
    "pe": "PE", "pb": "PB", "rsi14": "RSI14",
    "dy": "股息率", "spread": "股债利差", "dev250": "年线乖离",
}
# 港股 930914 无 PB 历史：
#   * 单因子 pb 组合 -> 退化为 PE 温度（保证三样本共同窗非空）；
#   * 含 PB 的多因子组合 -> 按可用因子权重归一（PB 自动剔除）。
PB_FALLBACK = "pe"
MIN_K, MAX_K = 1, len(FACTORS)

# ------------------------------------------------------------------ 温度校准（优化后：36 月窗）
PCT_WIN = 36                                          # 优化：60 -> 36 月滚动窗
PCT_MIN_N = 24                                        # 优化：36 -> 24 月最少观测
RSI_N = 14
CALIB_T = (65, 75, 85)                                # 自身历史 top 35%/25%/15% -> 统一刻度 65/75/85
CALIB_MIN_N = 24                                      # 优化：36 -> 24
# 对照：原 60 月窗（优化前基线，供口径敏感性对照）
PCT_WIN_BASE = 60
PCT_MIN_N_BASE = 36
CALIB_MIN_N_BASE = 36

# ------------------------------------------------------------------ 温度档位与仓位动作（优化后：aggr）
BANDS = [
    (85, "沸腾", "停止买入；分批清仓（分 4 次，每次 1/4 仓）；不留底仓"),
    (75, "过热", "停止加仓；可止盈 1/3；红利再投照常"),
    (65, "偏热", "暂停新增买入；持有观望，红利再投照常"),
    (45, "中性", "按计划定投 / 持有，不加码不减仓"),
    (35, "偏冷", "正常定投；新资金可小幅加码（单批 ≤ 计划总资金 15%）"),
    (20, "冷", "分批加仓：4–6 批，每 2–4 周一批，单批 ≤ 计划总资金 15%"),
    (0, "冰点", "加快分批节奏、提高单批额度；仍不一次性满仓"),
]
# 优化后动作表 aggr：≥85→0.00 / 75–85→0.25 / 65–75→0.50 / <65→1.00
POS_MULT = [(85, 0.00), (75, 0.25), (65, 0.50), (0, 1.00)]
# 优化前基线 base：≥85→0.25 / 75–85→0.50 / 65–75→0.75 / <65→1.00
POS_MULT_BASE = [(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)]


def pos_mult(temp: float) -> float:
    """优化后仓位系数（aggr）。"""
    for lo, m in POS_MULT:
        if temp >= lo:
            return m
    return 1.0


def pos_mult_base(temp: float) -> float:
    """优化前基线仓位系数（base），供对照。"""
    for lo, m in POS_MULT_BASE:
        if temp >= lo:
            return m
    return 1.0


def band_of(temp: float):
    for lo, name, act in BANDS:
        if temp >= lo:
            return name, act
    return BANDS[-1][1], BANDS[-1][2]


# ------------------------------------------------------------------ 仓位纪律
MAX_SINGLE_BATCH = 0.15      # 单批 ≤ 计划总资金 15%
MAX_BATCHES = 6              # 单轮加仓最多 6 批
TAX_HK_DIV = 0.20            # 港股通个人投资者 H 股股息红利税约 20%（仅展示）

# ------------------------------------------------------------------ 回测口径
COST = 0.0010                # 单边 0.10%
CASH_Y = 0.015               # 现金 1.5%/年
CASH_ANNUAL = CASH_Y         # §11 判定口径别名
SEG_SPLIT = (0.30, 0.30, 0.40)   # 前 30% / 中 30% / 后 40%
PATH_A_FULL_DELTA = 0.10     # 全样本夏普绝对增幅 > 0.1
PATH_B_MDD_GAIN_PP = 5.0     # 路径 B：MDD 改善 > 5pp
MDD_WORSE_PP = 2.0           # 路径 A：MDD 恶化不超过 2pp
EXPO_FLOOR = 0.20            # 平均仓位暴露 ≥ 20%

# ------------------------------------------------------------------ 标的池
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
MKT_ANCHOR = {"CN": "中债10Y", "HK": "美债10Y"}
ANCHOR_FULL = {"CN": "中债 10 年期国债收益率", "HK": "美债 10 年期国债收益率（FRED DGS10）"}
HK_PAYOUT_SOURCE = "csindex 指数估值最新快照：派息率 = dy1 × pe1"

# ------------------------------------------------------------------ 样本
A4 = ["000922", "H30269", "000824", "000825"]
B5 = A4 + ["930914"]
C7 = ["000922", "H30269", "930955", "000824", "000825", "931468", "930914"]
SAMPLES = [
    ("A股4指数（合成收益）", A4, "synth", "A 股价格收益 + 真实股息率/12；4 只全 A 股红利"),
    ("含港股5指数（合成收益）", B5, "synth", "A 股价格收益 + 真实股息率/12；港股仅价格收益"),
    ("7只基金净值", C7, "nav", "基金累计净值（含分红再投、已扣费用）"),
]
PRIMARY = "A股4指数（合成收益）"

# ------------------------------------------------------------------ 路径（全部相对本目录 / 仓库根）
DATA_DIR = os.path.join(_DIR, "data")
IDX_DIR = os.path.join(DATA_DIR, "_idx")
SNAP_JSON = os.path.join(DATA_DIR, "_csindex_value.json")
US10Y_CSV = os.path.join(DATA_DIR, "_us10y_d.csv")
BT_DIR = os.path.join(_DIR, "backtest")
DAILY_DIR = os.path.join(_DIR, "daily")
DIV_YIELD_CSV = os.path.join(ROOT, "data", "valuation", "_div_yield_m.csv")
BOND_CN_D = os.path.join(ROOT, "data", "caches", "bt", "bond10y_d.csv")
BOND_US_M = os.path.join(ROOT, "data", "caches", "bt", "ust10y_m.csv")
ETF_RUN_CSV = os.path.join(ROOT, "data", "valuation", "_etfrun_eva.csv")

OUT_MD = os.path.join(BT_DIR, "_v14_report.md")
OUT_JSON = os.path.join(BT_DIR, "_v14_results.json")
OUT_SIGNAL_MD = os.path.join(DAILY_DIR, "_v14_signal.md")
OUT_SIGNAL_JSON = os.path.join(DAILY_DIR, "_v14_signal.json")
