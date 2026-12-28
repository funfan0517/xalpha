#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · 年线乖离（dev250）单因子温度策略 —— 参数权威源

把 `v14_combo` 六个单因子积木中的 `dev250`（年线乖离）独立成策略，参数与
`v14_combo/rule.py` 静态生产口径 `dev250`（`SIGNAL = "dev250"`、`BEST_CALIB`、
`BEST_TABLE`、`POS_MULT_BY_FACTOR`）逐项对齐：

    原始值 dev250 = close / MA250 − 1（日频滚动、满 250 根才给值，sign=+1 越高越热）
    温度   T = calibrate_by(dev250, +1, calib="T20", win=36, min_n=24)
    仓位   查 aggr_deep 表：≥85→0.00 / 75–85→0.15 / 65–75→0.35 / <65→1.00
    目标权重 = 仓位系数 / N，剩余现金

数据与因子校准、回测引擎完全复用 `v14_combo`（`_data.py` / `_factors.py` / `_engine.py`），
温度读数与 v14 生产锚定 `P_dev250` 同源、逐位一致。

研究产物，不进每日操作报告 / 调度（AGENTS.md §9）。
"""
from __future__ import annotations

import os

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)                       # strategies/dividend
ROOT = os.path.dirname(os.path.dirname(_STRAT))      # 仓库根
V14 = os.path.join(_STRAT, "v14_combo")              # 数据与因子校准、执行口径统一复用 V14

SIGNAL = "div_dev250"
TITLE = "V2 · 年线乖离单因子温度策略"
FACTOR = "dev250"             # V14 FACTORS 中的因子键
LABEL = "年线乖离"
SRC_COL = "dev250"            # V14 面板原始列名（close / MA250 − 1）
SIGN = +1                     # 年线乖离越高越热

# ------------------------------------------------------------------ 温度校准口径（透传 v14 rule.py 静态 dev250）
CALIB = "T20"                 # 换算公式：20/40/60/80 分位锚点（v14 rule.BEST_CALIB["dev250"]）
PCT_WIN = 36                  # 36 月滚动窗（v14 rule.PCT_WIN）
PCT_MIN_N = 24                # 最少 24 月（v14 rule.PCT_MIN_N）
CALIB_TARGETS = (20.0, 40.0, 60.0, 80.0)

# ------------------------------------------------------------------ 温度档位与动作（透传 V14）
BANDS = [
    (85, "沸腾", "停止买入；分批清仓（分 4 次，每次 1/4 仓）；不留底仓"),
    (75, "过热", "停止加仓；可止盈 1/3；红利再投照常"),
    (65, "偏热", "暂停新增买入；持有观望，红利再投照常"),
    (45, "中性", "按计划定投 / 持有，不加码不减仓"),
    (35, "偏冷", "正常定投；新资金可小幅加码（单批 ≤ 计划总资金 15%）"),
    (20, "冷", "分批加仓：4–6 批，每 2–4 周一批，单批 ≤ 计划总资金 15%"),
    (0, "冰点", "加快分批节奏、提高单批额度；仍不一次性满仓"),
]
# v14 rule.TABLES["aggr_deep"]（v14 rule.POS_MULT_BY_FACTOR["dev250"]）
POS_MULT = [(85, 0.00), (75, 0.15), (65, 0.35), (0, 1.00)]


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


# ------------------------------------------------------------------ 回测口径（与 V14 一致）
COST = 0.0010          # 单边 0.10%
CASH_Y = 0.015         # 现金 1.5%/年（Sharpe 亦按此扣除空仓计息）
CASH_ANNUAL = CASH_Y   # §11 判定口径别名
SEG_SPLIT = (0.30, 0.30, 0.40)   # 前 30% / 中 30% / 后 40%
PATH_A_FULL_DELTA = 0.10         # 全样本夏普绝对增幅 > 0.1
PATH_B_MDD_GAIN_PP = 5.0         # 路径 B：MDD 改善 > 5pp
MDD_WORSE_PP = 2.0               # 路径 A：MDD 恶化不超过 2pp
EXPO_FLOOR = 0.20                # 平均仓位暴露 ≥ 20%

# ------------------------------------------------------------------ 样本与标的池（透传 V14）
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
DATA_DIR = os.path.join(V14, "data")                 # 复用 V14 缓存
IDX_DIR = os.path.join(DATA_DIR, "_idx")
BT_DIR = os.path.join(_DIR, "backtest")
DAILY_DIR = os.path.join(_DIR, "daily")
OUT_MD = os.path.join(BT_DIR, "_v2_report.md")
OUT_JSON = os.path.join(BT_DIR, "_v2_results.json")
OUT_SIGNAL_MD = os.path.join(DAILY_DIR, "_v2_signal.md")
OUT_SIGNAL_JSON = os.path.join(DAILY_DIR, "_v2_signal.json")
