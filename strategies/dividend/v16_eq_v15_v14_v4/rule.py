#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V16 · V15 / V14 / V4 三策略等权 × V4 档位 —— 参数权威源

来源：2026-12-29 板块4 总览卡 `dividend_summary`（`pipeline/daily_digest.py::parse_dividend_summary`），
用户要求把总卡片口径固化为独立策略：

    v16_i = (v15_i + v14_i + v4_base_i) / 3 × v4_mult

* `v15_i` / `v14_i`：V15 / V14 逐标的原始目标仓位（**未乘 V4 档位**）；
* `v4_base_i`：V4 单只基础权重（**已剥离 V4 档位**，选中 = 50%），不重复乘档位；
* `v4_mult`：V4 板块档位倍率（满仓 1.0 / 减半 0.5 / 清仓 0.0），**全公式只乘一次**；
* 10 只红利基金为行，按 `data/_dividend_pool.json` 的 `csi` 对应到 V15/V14 的 7 类指数；
  `008163` / `007760` / `005125` 不在 V15/V14 覆盖范围，两列记 `—`，平均时按 0% 计入。

本目录自含参数（本文件）、口径文档（RULES.md）、每日信号（daily.py）与回测（backtest.py）；
只读复用 V4 / V14 / V15 的每日信号快照与离线数据缓存，不修改上游生产参数。
按 AGENTS.md §9，新策略默认 `daily.enabled=false`，不进每日操作报告 / 调度。

路径一律相对本文件推导，禁止写死盘符。
"""
from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))
DIV_DIR = os.path.dirname(_HERE)                       # strategies/dividend
ROOT = os.path.dirname(os.path.dirname(DIV_DIR))       # 仓库根
V4_DIR = os.path.join(DIV_DIR, "v4_rsi")
V14_DIR = os.path.join(DIV_DIR, "v14_combo")
V15_DIR = os.path.join(DIV_DIR, "v15_amt_dd_xs1")

TITLE = "V16 · V15 / V14 / V4 三策略等权 × V4 档位"
LABEL = "eq_v15_v14_v4"

# ------------------------------------------------------------------ 策略参数（口径权威源）
WEIGHTS = dict(v15=1.0 / 3.0, v14=1.0 / 3.0, v4=1.0 / 3.0)
GATE_ONCE = True                                      # V4 档位全公式只乘一次
V4_BASE_UNSCALED = True                               # 输入 V4 必须先剥离档位，再统一乘一次
UNCOVERED_AS_ZERO = True                              # V15/V14 未覆盖的基金按 0% 参与等权平均
ACTION_THRESH = 0.05                                  # |Δ| ≥ 5pp 判加仓 / 减仓，否则维持

# 回测口径（与 V4 / V14 / V15 统一）
COST = 0.0010                                         # 单边 0.10%
CASH_Y = 0.015                                        # 空仓 1.5%/年
CASH_ANNUAL = CASH_Y                                  # §11 口径别名
SEG_SPLIT = (0.30, 0.30, 0.40)                        # 前 30% / 中 30% / 后 40%
PATH_A_FULL_DELTA = 0.10
MDD_WORSE_PP = 2.0
PATH_B_MDD_GAIN_PP = 5.0
EXPO_FLOOR = 0.20

# ------------------------------------------------------------------ 只读输入（上游快照 / 池）
POOL_JSON = os.path.join(DIV_DIR, "data", "_dividend_pool.json")
V4_SIGNAL_JSON = os.path.join(V4_DIR, "daily", "_v4_signal.json")
V14_SIGNAL_JSON = os.path.join(V14_DIR, "daily", "_v14_daily_signal.json")
V15_SIGNAL_JSON = os.path.join(V15_DIR, "daily", "_v15_signal.json")

# 上游 7 类指数（V14 / V15 覆盖范围，与 v14_combo/rule.py::CODES 一致）
INDEX_CODES = ("000922", "H30269", "930955", "000824", "000825", "931468", "930914")

# ------------------------------------------------------------------ 产物路径（相对本文件）
DAILY_DIR = os.path.join(_HERE, "daily")
SIGNAL_MD = os.path.join(DAILY_DIR, "_v16_signal.md")
SIGNAL_JSON = os.path.join(DAILY_DIR, "_v16_signal.json")
BACKTEST_DIR = os.path.join(_HERE, "backtest")
BT_MD = os.path.join(BACKTEST_DIR, "_v16_backtest.md")
BT_JSON = os.path.join(BACKTEST_DIR, "_v16_backtest.json")
