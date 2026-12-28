# -*- coding: utf-8 -*-
"""v15 BOLL 口径对比研究：常见布林带战法在家族标的池上的因果回测。

候选口径（均为 0/1 目标仓位、仅用 t 及以前数据、T+1 收盘成交）：
- c1  收盘触及/跌破下轨买；触及/升破上轨卖（旧 v15，`rule.signal_legacy`）
- c2  中轨穿越：收盘上穿中轨买、下穿卖
- c3  中轨上方状态（多空分界，边界维持）
- c4  上轨突破追势：收盘≥上轨买、跌破中轨卖
- c5  上轨突破 + 带宽放大：收盘≥上轨且带宽(5日)放大买、跌破中轨卖
- c6  %b 超卖/超买状态：%b<0.1 买、%b>0.9 卖（中间维持）
- c7  触下轨后回中轨确认：近 5 根内触下轨 + 当日上穿中轨买；触及上轨或下穿中轨卖
- c8  布林挤压突破：前一日带宽为近 20 根最低且当日收盘>中轨买；跌破中轨或触上轨卖
- c9  中轨顺势 + 下轨低吸：收盘>中轨且近 5 根内触下轨买；跌破中轨或触上轨卖
- c10 周线共振·日线中轨状态：周收盘>周20均线 且 日线收盘>中轨买；周线转空或日线转弱卖

指标用 `data/market/_indicators_hist.json` 预计算列（BOLL 20/2）。周线按结束日时间序、只用已完成周。

用法：python strategies/tech_indicators/v15_boll/research/boll_calibers/_boll_calibers.py
产物（相对本文件）：_boll_calibers.md / _boll_calibers.jsonl / _boll_calibers.png
研究产物，不进每日看板/调度；模拟结果，非投资建议。
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V15 = os.path.dirname(_RES)
_TI = os.path.dirname(_V15)
for _p in (os.path.join(_TI, "research"), _RES, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _calibers_common as cc  # noqa: E402

rule = cc.load_module(os.path.join(_V15, "rule.py"), "v15_cal_rule")
_base, _pool, _variant, _ti = cc.setup(_HERE)
CONF_BARS = 5
SQZ_WIN = 20


def _bands(r):
    return cc.arr(r["BOLL_UPPER"]), cc.arr(r["BOLL_MID"]), cc.arr(r["BOLL_LOWER"])


def _pct_b(close, upper, lower):
    width = upper - lower
    with np.errstate(invalid="ignore", divide="ignore"):
        pb = (close - lower) / width
    return np.where((width > 0) & np.isfinite(pb), pb, np.nan)


def _bandwidth(upper, lower, mid):
    with np.errstate(invalid="ignore", divide="ignore"):
        bw = (upper - lower) / mid
    return np.where((mid > 0) & np.isfinite(bw), bw, np.nan)


def c1_legacy(close, r, dates):
    """口径 1：旧 v15 下轨买、上轨卖（研究基准）。"""
    return np.asarray(rule.signal_legacy(close, r), dtype=int)


def c2_mid_cross(close, r, dates):
    """口径 2：收盘穿越中轨。"""
    c, _u, m, _l = cc.arr(close), *_bands(r)
    return cc.state_machine(len(c), cc.cross_up(c, m), cc.cross_dn(c, m))


def c3_mid_state(close, r, dates):
    """口径 3：收盘>中轨状态。"""
    c, _u, m, _l = cc.arr(close), *_bands(r)
    ok = np.isfinite(c) & np.isfinite(m)
    return cc.state_machine(len(c), ok & (c > m), ok & (c < m), valid=ok)


def c4_upper_break(close, r, dates):
    """口径 4：收盘≥上轨买、跌破中轨卖。"""
    c, u, m, _l = cc.arr(close), *_bands(r)
    ok = np.isfinite(c) & np.isfinite(u) & np.isfinite(m)
    return cc.state_machine(len(c), ok & (c >= u), ok & (c < m), valid=ok)


def c5_upper_expand(close, r, dates):
    """口径 5：收盘≥上轨且带宽较 5 日前放大买、跌破中轨卖。"""
    c, u, m, l = cc.arr(close), *_bands(r)
    bw = _bandwidth(u, l, m)
    exp = np.full(len(c), False)
    exp[5:] = (bw[5:] > bw[:-5]) & np.isfinite(bw[5:]) & np.isfinite(bw[:-5])
    ok = np.isfinite(c) & np.isfinite(u) & np.isfinite(m)
    return cc.state_machine(len(c), ok & (c >= u) & exp, ok & (c < m), valid=ok)


def c6_pctb_state(close, r, dates):
    """口径 6：%b<0.1 买、%b>0.9 卖。"""
    c, u, _m, l = cc.arr(close), *_bands(r)
    pb = _pct_b(c, u, l)
    ok = np.isfinite(pb)
    return cc.state_machine(len(c), ok & (pb < 0.1), ok & (pb > 0.9), valid=ok)


def c7_touch_then_mid(close, r, dates):
    """口径 7：近 5 根内触下轨 + 当日上穿中轨买；触上轨或下穿中轨卖。"""
    c, u, m, l = cc.arr(close), *_bands(r)
    touch = np.zeros(len(c), dtype=bool)
    for t in range(len(c)):
        lo = max(0, t - CONF_BARS)
        touch[t] = bool(np.any(np.isfinite(c[lo:t + 1]) & np.isfinite(l[lo:t + 1])
                               & (c[lo:t + 1] <= l[lo:t + 1])))
    buy = cc.cross_up(c, m) & touch
    sell = cc.cross_dn(c, m) | (np.isfinite(c) & np.isfinite(u) & (c >= u))
    return cc.state_machine(len(c), buy, sell)


def c8_squeeze_break(close, r, dates):
    """口径 8：前一日带宽为近 20 根最低 + 当日收盘>中轨买；跌破中轨或触上轨卖。"""
    c, u, m, l = cc.arr(close), *_bands(r)
    bw = _bandwidth(u, l, m)
    sqz = np.zeros(len(c), dtype=bool)
    for t in range(SQZ_WIN + 1, len(c)):
        win = bw[t - SQZ_WIN:t]
        if np.all(np.isfinite(win)) and np.isfinite(bw[t - 1]):
            sqz[t] = bw[t - 1] <= np.min(win)
    ok = np.isfinite(c) & np.isfinite(u) & np.isfinite(m)
    buy = sqz & ok & (c > m)
    sell = ok & ((c < m) | (c >= u))
    return cc.state_machine(len(c), buy, sell)


def c9_mid_pullback(close, r, dates):
    """口径 9：收盘>中轨且近 5 根内触下轨买；跌破中轨或触上轨卖。"""
    c, u, m, l = cc.arr(close), *_bands(r)
    touch = np.zeros(len(c), dtype=bool)
    for t in range(len(c)):
        lo = max(0, t - CONF_BARS + 1)
        touch[t] = bool(np.any(np.isfinite(c[lo:t + 1]) & np.isfinite(l[lo:t + 1])
                               & (c[lo:t + 1] <= l[lo:t + 1])))
    ok = np.isfinite(c) & np.isfinite(u) & np.isfinite(m)
    buy = ok & (c > m) & touch
    sell = ok & ((c < m) | (c >= u))
    return cc.state_machine(len(c), buy, sell)


def c10_weekly_state(close, r, dates):
    """口径 10：周线多头(周收盘>周20均线) + 日线收盘>中轨。"""
    c, _u, m, _l = cc.arr(close), *_bands(r)
    wk = cc.weekly_bull(close, dates, kind="ma", span=20)
    ok = np.isfinite(c) & np.isfinite(m)
    buy = wk & ok & (c > m)
    sell = (~wk) | (ok & (c < m))
    return cc.state_machine(len(c), buy, sell)


CALIBERS = [
    ("c1", "1 下轨买/上轨卖（旧 v15）", "收盘≤下轨", "收盘≥上轨", c1_legacy),
    ("c2", "2 中轨穿越", "收盘上穿中轨", "收盘下穿中轨", c2_mid_cross),
    ("c3", "3 中轨上方状态", "收盘>中轨", "收盘<中轨", c3_mid_state),
    ("c4", "4 上轨突破追势", "收盘≥上轨", "收盘<中轨", c4_upper_break),
    ("c5", "5 上轨突破+带宽放大", "收盘≥上轨 且 带宽(5日)放大", "收盘<中轨", c5_upper_expand),
    ("c6", "6 %b 超卖/超买状态", "%b<0.1", "%b>0.9", c6_pctb_state),
    ("c7", "7 触下轨后回中轨确认", f"近{CONF_BARS}根内触下轨 + 当日上穿中轨", "收盘≥上轨 或 下穿中轨", c7_touch_then_mid),
    ("c8", "8 布林挤压突破", f"前一日带宽为近{SQZ_WIN}根最低 且 收盘>中轨", "收盘<中轨 或 收盘≥上轨", c8_squeeze_break),
    ("c9", "9 中轨顺势+下轨低吸", f"收盘>中轨 且 近{CONF_BARS}根内触下轨", "收盘<中轨 或 收盘≥上轨", c9_mid_pullback),
    ("c10", "10 周线共振·日线中轨状态", "周收盘>周20均线 + 日线收盘>中轨", "周线转空或日线收盘<中轨", c10_weekly_state),
]

COLORS = {"c1": "#111", "c2": "#d33", "c3": "#e90", "c4": "#2a2", "c5": "#93c",
          "c6": "#a46", "c7": "#e3b", "c8": "#27c", "c9": "#6ac", "c10": "#8b1"}

if __name__ == "__main__":
    cc.run_study(_HERE, "# v15 BOLL 十类常见口径对比研究", "BOLL(20,2) 市价收盘价",
                 CALIBERS, rule.signal_legacy, colors=COLORS,
                 extra_notes=[f"口径 7/9 的确认窗口为 {CONF_BARS} 根；口径 8 的带宽挤压窗口为 {SQZ_WIN} 根；"
                              "带宽 = (上轨−下轨)/中轨，%b = (收盘−下轨)/(上轨−下轨)，窗口均为严格过去数据。",
                              "口径 10 周线用时间序（WK_CHRONO），以每周最后交易日为锚、周内各日只用上一已完成周。"])
