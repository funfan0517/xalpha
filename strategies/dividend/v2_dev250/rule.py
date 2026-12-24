#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · dev250 年线乖离单指标红利策略 —— 参数权威源（`RULES.md` 是文字版）

完全按 `../v4_rsi/` 的执行口径，只把信号从 Wilder RSI14 换成 dev250：

* 数据：基金**累计净值**（`pool.load_navs` 的 `totvalue`，含分红再投）；
* 指标：`dev250 = close / MA250 − 1`（日频滚动、满 250 根才给值）；
* 分数：`score = clip(50 + 200 × dev250, 0, 100)`（越高越热/越贵），
  与 RSI 一样保留**绝对刻度、不做分位化**，不依赖 36 个月预热；
* 贵度：`q = score / 100`（时间维度）与横截面 `score`（越低越便宜）；
* 规则：板块分数均值 ≥70 清仓 / ≥50 减半；横截面取分数最低 2 只等权；
* 执行：月末收盘算信号、**下月首个交易日**调仓，单边成本 0.03%（Σ|Δw|）；
* 池：全池 10 只（`pool.TIMING_POOL_ALL`，与 V4 相同）—— 池 ≠ 持仓，
  每期只持分数最低的 2 只，其余 8 只权重 0。

研究产物，不进每日操作报告 / 调度（AGENTS.md §9）。
"""
from __future__ import annotations

import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)
if _STRAT not in sys.path:
    sys.path.insert(0, _STRAT)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_DIR)))

import pool  # noqa: E402  pylint: disable=wrong-import-position

SIGNAL = "dev250"
TITLE = "V2 · dev250 年线乖离单指标红利策略"
TOP_K = 2
Q_OUT, Q_HALF = 0.70, 0.50          # 板块分数均值 ≥70 清仓 / ≥50 减半（与 V4 相同）
WINDOW = 250                        # 年线窗口
MID = 50.0                          # dev250 = 0% → 50 分（中轴）
SCALE = 200.0                       # +10% → 70 分；±25% → 100/0 分

POOL_MODE = "all10"
POOL = pool.TIMING_POOL_ALL
CODES = [p["code"] for p in POOL]
NAME = {p["code"]: p["name"] for p in POOL}
BASE_LABEL = f"基准：{len(CODES)} 只等权"

UNIT = "分"

SUBTITLE = [
    "指标：dev250 = close / MA250 − 1（基金累计净值，日频滚动、满 250 根）→ "
    "分数 = clip(50 + 200 × dev250, 0, 100)（绝对刻度，不做分位化）",
    f"样本 2020-01 起 · {len(CODES)} 只基金（全池，与 V4 相同）"
    " · 月末信号下月生效 · 成本单边 0.03%",
    f"规则：板块分数均值 ≥70 清仓 / ≥50 减半；横截面在 {len(CODES)} 只里选分数最低 "
    f"{TOP_K} 只等权（**只持这 {TOP_K} 只，其余 {len(CODES) - TOP_K} 只权重 0**）",
]

NOTE = ("dev250 测的是**位置**（价格离年线多远），与 V4 的 RSI（速度）不冗余；"
        "线性标定把「0% 乖离」放在 50 分、「+10%」放在 70 分，保留绝对刻度且不依赖"
        "长期分位预热。与 RSI 一样，它在强单边趋势里会钝化：红利慢牛中净值长期高于"
        "年线，分数持续在 50–70 之间意味着「长期半仓」，这是本策略的已知代价。"
        f"池是全池 {len(CODES)} 只，但**每个时点只持分数最低的 {TOP_K} 只**，"
        "池子大小只影响候选广度，不是持仓数量。")

OUT_MD = os.path.join(_DIR, "backtest", "_v2_report.md")
