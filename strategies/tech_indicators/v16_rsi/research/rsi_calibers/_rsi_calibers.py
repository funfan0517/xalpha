# -*- coding: utf-8 -*-
"""v16 RSI 口径对比研究：常见 RSI 用法在家族标的池上的因果回测。

候选口径（均为 0/1 目标仓位、仅用 t 及以前数据、T+1 收盘成交）：
- c1  超卖/超买区间状态：RSI14<30 买、>70 卖，中间维持（初版基线，`rule.signal_legacy`）
- c2  区间穿越：RSI14 上穿 30 买、下穿 70 卖（离超卖买、离超买卖）
- c3  RSI50 多空分界状态：RSI14>50 买、<50 卖
- c4  RSI50 穿越：RSI14 上穿 50 买、下穿 50 卖
- c5  短周期 RSI6 超卖/超买状态：RSI6<20 买、>80 卖
- c6  双周期共振：RSI6>RSI24 且 RSI24>50 买；RSI6<RSI24 或 RSI24<50 卖
- c7  背离 + 确认：底背离(价创20根新低而 RSI 不创新低) + RSI 上穿30 买；
                  顶背离 + RSI 下穿70 卖（形态后 5 根内确认，严格因果）
- c8  MA20 顺势 + 超卖反弹：收盘>MA20 且 RSI14<40 买；收盘<MA20 或 RSI14>70 卖
- c9  周线共振：周 RSI14>50 且 日 RSI14>50 买；周线转弱或日线 RSI14<50 卖
- c10 强势区 + 牛熊线：RSI14>50 且 收盘>MA60 买；RSI14<50 或 收盘<MA60 卖

RSI 用 `v16_rsi/rule.py::rsi_series`（Wilder 平滑，与 v22 引擎逐点一致），
由市价收盘价现算；周线按结束日时间序、只用已完成周。

用法：python strategies/tech_indicators/v16_rsi/research/rsi_calibers/_rsi_calibers.py
产物（相对本文件）：_rsi_calibers.md / _rsi_calibers.jsonl / _rsi_calibers.png
研究产物，不进每日看板/调度；模拟结果，非投资建议。
"""
import os
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V16 = os.path.dirname(_RES)
_TI = os.path.dirname(_V16)
for _p in (os.path.join(_TI, "research"), _RES, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _calibers_common as cc  # noqa: E402

rule = cc.load_module(os.path.join(_V16, "rule.py"), "v16_cal_rule")
_base, _pool, _variant, _ti = cc.setup(_HERE)
DIV_WIN = 20
CONF_BARS = 5


@lru_cache(maxsize=None)
def _rsi_cached(close_tuple, win):
    return rule.rsi_series(np.asarray(close_tuple, dtype=float), win)


def _rsi(close, win=14):
    return _rsi_cached(tuple(float(x) for x in close), win)


def _cross_level(v, level, up=True):
    b = np.full(len(v), float(level))
    return cc.cross_up(v, b) if up else cc.cross_dn(v, b)


def c1_legacy(close, r, dates):
    """口径 1：初版 RSI14 超卖/超买区间状态（研究基准，`rule.signal_legacy`）。"""
    return np.asarray(rule.signal_legacy(close, r), dtype=int)


def c2_zone_cross(close, r, dates):
    """口径 2：RSI14 上穿 30 买、下穿 70 卖。"""
    v = _rsi(close, 14)
    return cc.state_machine(len(close), _cross_level(v, 30, True),
                            _cross_level(v, 70, False))


def c3_50_state(close, r, dates):
    """口径 3：RSI14>50 状态。"""
    v = _rsi(close, 14)
    ok = np.isfinite(v)
    return cc.state_machine(len(close), ok & (v > 50), ok & (v < 50), valid=ok)


def c4_50_cross(close, r, dates):
    """口径 4：RSI14 穿越 50。"""
    v = _rsi(close, 14)
    return cc.state_machine(len(close), _cross_level(v, 50, True),
                            _cross_level(v, 50, False))


def c5_rsi6_zone(close, r, dates):
    """口径 5：短周期 RSI6<20 买、>80 卖。"""
    v = _rsi(close, 6)
    ok = np.isfinite(v)
    return cc.state_machine(len(close), ok & (v < 20), ok & (v > 80), valid=ok)


def c6_dual_rsi(close, r, dates):
    """口径 6：RSI6>RSI24 且 RSI24>50 买；短线下穿长线或长线<50 卖。"""
    f, s = _rsi(close, 6), _rsi(close, 24)
    ok = np.isfinite(f) & np.isfinite(s)
    buy = ok & (f > s) & (s > 50)
    sell = ok & ((f < s) | (s < 50))
    return cc.state_machine(len(close), buy, sell, valid=ok)


def c7_divergence(close, r, dates):
    """口径 7：价/RSI 背离 + 区间穿越确认（严格因果）。"""
    c, v = cc.arr(close), _rsi(close, 14)
    n = len(c)
    div_bull = np.zeros(n, dtype=bool)
    div_bear = np.zeros(n, dtype=bool)
    for j in range(DIV_WIN, n):
        pc, pv = c[j - DIV_WIN:j], v[j - DIV_WIN:j]
        if not (np.all(np.isfinite(pc)) and np.all(np.isfinite(pv))):
            continue
        div_bull[j] = (c[j] < np.min(pc)) and (v[j] > np.min(pv))
        div_bear[j] = (c[j] > np.max(pc)) and (v[j] < np.max(pv))
    buy_conf, sell_conf = _cross_level(v, 30, True), _cross_level(v, 70, False)
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        lo = max(0, t - CONF_BARS)
        if p == 0 and bool(np.any(div_bull[lo:t])) and buy_conf[t]:
            p = 1
        elif p == 1 and bool(np.any(div_bear[lo:t])) and sell_conf[t]:
            p = 0
        sig[t] = p
    return sig


def c8_ma20_pullback(close, r, dates):
    """口径 8：MA20 顺势 + RSI14 超卖反弹。"""
    c, m20, v = cc.arr(close), cc.arr(r["MA20"]), _rsi(close, 14)
    ok = np.isfinite(c) & np.isfinite(m20) & np.isfinite(v)
    buy = ok & (c > m20) & (v < 40)
    sell = ok & ((c < m20) | (v > 70))
    return cc.state_machine(len(close), buy, sell, valid=ok)


def weekly_rsi_bull(close, dates, win=14):
    """周线 RSI>50，按周结束日时间序、只用已完成周，无前视。"""
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    s = pd.Series(cc.arr(close), index=idx)
    iso = idx.isocalendar()
    key = pd.Index([f"{y}-{w}" for y, w in zip(iso.year, iso.week)])
    wk_close = s.groupby(key).last()
    wk_end = pd.Series(idx, index=key).groupby(level=0).max()
    order = np.argsort(pd.to_datetime(wk_end.to_numpy()).to_numpy())
    wk_close, wk_end = wk_close.iloc[order], wk_end.iloc[order]
    bull = pd.Series(rule.rsi_series(wk_close.to_numpy(), win) > 50.0, index=wk_close.index)
    bull.index = pd.DatetimeIndex(wk_end.to_numpy())
    return bull.reindex(idx).astype("boolean").ffill().fillna(False).astype(bool).to_numpy()


def c9_weekly_state(close, r, dates):
    """口径 9：周线 RSI14>50 + 日线 RSI14>50。"""
    v = _rsi(close, 14)
    wk = weekly_rsi_bull(close, dates)
    ok = np.isfinite(v)
    buy = wk & ok & (v > 50)
    sell = (~wk) | (ok & (v < 50))
    return cc.state_machine(len(close), buy, sell)


def c10_strong_ma60(close, r, dates):
    """口径 10：RSI14>50 且 收盘>MA60；任一转弱卖。"""
    c, m60, v = cc.arr(close), cc.arr(r["MA60"]), _rsi(close, 14)
    ok = np.isfinite(c) & np.isfinite(m60) & np.isfinite(v)
    buy = ok & (v > 50) & (c > m60)
    sell = ok & ((v < 50) | (c < m60))
    return cc.state_machine(len(close), buy, sell, valid=ok)


CALIBERS = [
    ("c1", "1 RSI14 超卖/超买状态（初版 v16）", "RSI14<30", "RSI14>70", c1_legacy),
    ("c2", "2 区间穿越 30/70", "RSI14 上穿 30", "RSI14 下穿 70", c2_zone_cross),
    ("c3", "3 RSI50 多空状态", "RSI14>50", "RSI14<50", c3_50_state),
    ("c4", "4 RSI50 穿越", "RSI14 上穿 50", "RSI14 下穿 50", c4_50_cross),
    ("c5", "5 短周期 RSI6 区间状态", "RSI6<20", "RSI6>80", c5_rsi6_zone),
    ("c6", "6 双周期 RSI6/RSI24 共振", "RSI6>RSI24 且 RSI24>50", "RSI6<RSI24 或 RSI24<50", c6_dual_rsi),
    ("c7", "7 背离+穿越确认", f"近{CONF_BARS}根内底背离 + RSI14 上穿30",
     f"近{CONF_BARS}根内顶背离 + RSI14 下穿70", c7_divergence),
    ("c8", "8 MA20顺势+超卖反弹", "收盘>MA20 且 RSI14<40", "收盘<MA20 或 RSI14>70", c8_ma20_pullback),
    ("c9", "9 周线共振·RSI50 状态", "周 RSI14>50 且 日 RSI14>50", "周线转弱或日线 RSI14<50", c9_weekly_state),
    ("c10", "10 强势区+MA60牛熊线", "RSI14>50 且 收盘>MA60", "RSI14<50 或 收盘<MA60", c10_strong_ma60),
]

COLORS = {"c1": "#111", "c2": "#d33", "c3": "#e90", "c4": "#2a2", "c5": "#93c",
          "c6": "#a46", "c7": "#e3b", "c8": "#27c", "c9": "#6ac", "c10": "#8b1"}

if __name__ == "__main__":
    cc.run_study(_HERE, "# v16 RSI 十类常见口径对比研究", "RSI(6/14/24) Wilder 市价收盘价现算",
                 CALIBERS, rule.signal_legacy, colors=COLORS,
                 extra_notes=[f"口径 7 背离：收盘较前 {DIV_WIN} 根创新低/高而 RSI 未同步创新低/高，"
                              f"形态出现后 {CONF_BARS} 根内由 RSI 上穿30/下穿70 确认；RSI 与各窗口均为严格过去数据。",
                              "口径 9 周线 RSI14 用时间序（WK_CHRONO），以每周最后交易日为锚、周内各日只用上一已完成周。"])
