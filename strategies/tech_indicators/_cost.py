# -*- coding: utf-8 -*-
"""tech_indicators 家族统一回测口径（2026-12-10 用户指令）。

四条硬口径，所有子策略的回测引擎一律引用本文件，不再各写一份：

1. **成本**：单边 `FEE_SIDE = 5bp`（买入/卖出各扣一次），ETF 免印花税；
2. **空仓计货基**：未投入的资金按 `CASH_ANNUAL = 1.40%` 年化逐 bar 计息，
   日利率按 **365 日历日**折算（`CASH_PER_BAR`）；
3. **仓位制**：比例 `0%~100%`，任何策略的目标仓位先 `clip(0, 1)` 再进引擎，
   5bp 成本按 `|Δw|` 计（部分建仓/减仓只付对应比例的费用）；
4. **年化折算**：收益/波动/夏普/Calmar 统一按 **365 日历日**，
   有日期序列时按首尾实际日历天数，无日期时按 bar 数近似 365。

样本起点不统一：每只标的从自身最长可用历史起算（指标预热之后）。
成交时点沿用既有规则（多数为 T+1 收盘，v16 主口径/v18 为 T+1 开盘）。

机械规则输出，非投资建议。
"""
import math

import numpy as np

FEE_SIDE = 0.0005
CASH_ANNUAL = 0.014
DAYS_PER_YEAR = 365.0
CASH_PER_BAR = (1.0 + CASH_ANNUAL) ** (1.0 / DAYS_PER_YEAR) - 1.0


def clip_w(w):
    """目标仓位 -> [0, 1] 比例（禁止杠杆/做空；>1 档一律截到 100%）。"""
    return float(np.clip(float(w), 0.0, 1.0))


def span_days(dates):
    """日期序列跨过的日历天数（首尾同日按 1 天，避免除 0）。"""
    if dates is None or len(dates) < 2:
        return None
    d0, d1 = dates[0], dates[-1]
    try:
        days = (d1 - d0).days
    except TypeError:
        return None
    return float(max(days, 1))


def perf(nav, dates=None, rf=0.0, periods=DAYS_PER_YEAR):
    """净值 -> 绩效字典，统一 365 日历日折算。

    `nav` 为净值序列；有 `dates` 时用首尾实际日历天数算几何年化，
    否则按 `periods`（默认 365）个 bar 折算。波动/夏普同样按 365 年化。
    """
    nav = np.asarray(nav, dtype=float)
    n = len(nav)
    if n < 2:
        return dict(ann=0.0, vol=0.0, sharpe=0.0, mdd=0.0, calmar=0.0, total=0.0)
    total = float(nav[-1] / nav[0] - 1.0)
    days = span_days(dates)
    years = days / DAYS_PER_YEAR if days is not None else (n - 1) / periods
    ann = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1 and years > 0 else -1.0
    dr = nav[1:] / nav[:-1] - 1.0
    vol = float(np.std(dr, ddof=1) * math.sqrt(periods)) if len(dr) > 1 else 0.0
    sharpe = (ann - rf) / vol if vol > 0 else 0.0
    mdd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0))
    calmar = ann / abs(mdd) if mdd < 0 else 0.0
    return dict(ann=ann, vol=vol, sharpe=sharpe, mdd=mdd, calmar=calmar, total=total)
