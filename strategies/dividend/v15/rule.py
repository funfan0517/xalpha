#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V15 · 红利双因子温度分位闸 + 最冷单标的 —— 参数权威源（自包含策略包）

来源：V14 流程第 5 步 `research/05_causal_verify/_causal_verify.md` §2.3 首推 2 席中的
「简洁/高超额版」`T_amt_chg+dd[geo][gate+xs1]`（5★，2 因子、年化超额 +9.01pp、
置换 z=8.76）；2026-12-28 按用户指令单独拆出为 v15，形态为自包含策略包。

本目录自含参数（rule.py）、策略引擎（engine.py）、回测（backtest.py）与信号（signal.py）；
数据层只读复用 `strategies/dividend/v14_combo/` 的离线缓存与第 2 步冻结校准口径，
不联网、不修改 v14 生产参数、不上每日操作报告 / 调度（AGENTS.md §9 / §11）。

路径一律相对本文件推导，禁止写死盘符。
"""
from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_DIV = os.path.dirname(_HERE)                             # strategies/dividend
ROOT = os.path.dirname(os.path.dirname(_DIV))             # 仓库根
V14_DIR = os.path.join(_DIV, "v14_combo")                 # 只读数据/校准源

TITLE = "V15 · 红利双因子温度分位闸 + 最冷单标的（简洁/高超额版）"
LABEL = "T_amt_chg+dd[geo][gate+xs1]"                     # v14 第 5 步机制标签

# ------------------------------------------------------------------ 策略参数（冻结自 v14 第 2 步 / 第 4 步）
FACTORS = ("amt_chg", "dd")
FACTOR_LABEL = {"amt_chg": "成交额 12 月变化率", "dd": "距 12 月高点回撤"}
FUSE_MODE = "geo"                                         # Q = √(T_amt_chg · T_dd)

# 第 2 步冻结三件套（_per_factor_table.json::best，asof=2026-12-11；check_calib_source 做 fail-fast 校验）
FROZEN_CALIB = {
    "amt_chg": dict(sign=+1, win=60, min_n=36, calib="T20", win_key="W60", table="boil_only"),
    "dd": dict(sign=+1, win=60, min_n=36, calib="T20", win_key="W60", table="uniform5_hi"),
}
# 第 1 层换算公式锚点（与 v14 rule.CALIBS 一致；本策略仅用 T20，其余保留作对照）
CALIBS = {
    "T65": (65.0, 75.0, 85.0),
    "T20": (20.0, 40.0, 60.0, 80.0),
    "TPCT": None,
}

# 温度分布分位闸：训练段（前 70%）Q̄ 分布的 95.9 / 49.7 分位 -> 清仓 / 减半档
GATE_TRAIN_FRAC = 0.70
GATE_CLEAR_FRAC = 0.041
GATE_HALF_FRAC = 0.462
GATE_LEVELS = (1.0, 0.5, 0.0)                             # 满仓档 / 减半档 / 清仓档
# 横截面选温度最低（最冷）的 k 只等权；k=1 即单标的集中，× 闸档得到组合总仓位
XS_K = 1

# ------------------------------------------------------------------ 回测口径（与 v14 完全一致）
COST = 0.0010                                             # 单边 0.10%
CASH_Y = 0.015                                            # 现金 1.5%/年
CASH_ANNUAL = CASH_Y                                      # §11 口径别名
SEG_SPLIT = (0.30, 0.30, 0.40)                            # 前 30% / 中 30% / 后 40%
PATH_A_FULL_DELTA = 0.10                                  # 路径 A：全样本 ΔSharpe > +0.1
MDD_WORSE_PP = 2.0                                        # 路径 A：MDD 恶化 ≤ 2pp
PATH_B_MDD_GAIN_PP = 5.0                                  # 路径 B：MDD 改善 > 5pp
EXPO_FLOOR = 0.20                                         # 平均仓位暴露 ≥ 20%

# ------------------------------------------------------------------ 标的池（与 v14 一致）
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

A4 = ["000922", "H30269", "000824", "000825"]
B5 = A4 + ["930914"]
C7 = ["000922", "H30269", "930955", "000824", "000825", "931468", "930914"]
SAMPLES = [
    ("A股4指数（合成收益）", A4, "synth", "A 股价格收益 + 真实股息率/12；4 只全 A 股红利"),
    ("含港股5指数（合成收益）", B5, "synth", "A 股价格收益 + 真实股息率/12；港股仅价格收益"),
    ("7只基金净值", C7, "nav", "基金累计净值（含分红再投、已扣费用）"),
]
PRIMARY = "A股4指数（合成收益）"

# ------------------------------------------------------------------ 路径（全部相对本文件 / 仓库根）
CALIB_JSON = os.path.join(V14_DIR, "research", "02_per_factor_table", "_per_factor_table.json")
CAUSAL_JSON = os.path.join(V14_DIR, "research", "05_causal_verify", "_causal_verify.json")
OUT_MD = os.path.join(_HERE, "_v15_report.md")
OUT_JSON = os.path.join(_HERE, "_v15_report.json")
DAILY_DIR = os.path.join(_HERE, "daily")
SIGNAL_MD = os.path.join(DAILY_DIR, "_v15_signal.md")
SIGNAL_JSON = os.path.join(DAILY_DIR, "_v15_signal.json")
