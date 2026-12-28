# -*- coding: utf-8 -*-
"""v11 MA 口径对比研究：常见均线战法在家族标的池上的因果回测。

候选口径（均为 0/1 目标仓位、仅用 t 及以前数据、T+1 收盘成交）：
- c1  收盘上穿 MA20 且收盘>MA60 买；收盘下穿 MA20 卖（旧 v11，`rule.signal_legacy`）
- c2  MA20 穿越：收盘上穿 MA20 买、下穿卖
- c3  价>MA20 多头状态（生命线分界，边界维持）
- c4  价>MA20 且 MA20>MA60（牛熊顺势状态）
- c5  MA5 上穿 MA20 且价>MA60 买；MA5 下穿 MA20 或价跌破 MA60 卖
- c6  MA20 上穿 MA60 买、下穿卖（慢速双均线交叉）
- c7  MA5>MA10>MA20>MA60 多头排列状态；破 MA10 或收盘<MA20 卖
- c8  MA20 斜率向上(5日)且收盘>MA20 买；斜率转下或收盘<MA20 卖
- c9  周线多头(周收盘>周10均线) + 日线价>MA20 买；周线转空或日线转弱卖
- c10 价>MA60 牛熊线状态

指标用 `data/market/_indicators_hist.json` 预计算列（MA5/10/20/60）。周线按结束日时间序、只用已完成周。

用法：python strategies/tech_indicators/v11_ma/research/ma_calibers/_ma_calibers.py
产物（相对本文件）：_ma_calibers.md / _ma_calibers.jsonl / _ma_calibers.png
研究产物，不进每日看板/调度；模拟结果，非投资建议。
"""
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V11 = os.path.dirname(_RES)
_TI = os.path.dirname(_V11)
for _p in (os.path.join(_TI, "research"), _RES, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _calibers_common as cc  # noqa: E402

rule = cc.load_module(os.path.join(_V11, "rule.py"), "v11_cal_rule")
_base, _pool, _variant, _ti = cc.setup(_HERE)


def _mas(r):
    return {n: cc.arr(r[f"MA{n}"]) for n in (5, 10, 20, 60)}


def c1_legacy(close, r, dates):
    """口径 1：v11 双均线生命线（研究基准，现行默认）。"""
    return np.asarray(rule.signal_legacy(close, r), dtype=int)


def c2_cross20(close, r, dates):
    """口径 2：收盘穿越 MA20。"""
    c, m = cc.arr(close), _mas(r)[20]
    return cc.state_machine(len(c), cc.cross_up(c, m), cc.cross_dn(c, m))


def c3_state20(close, r, dates):
    """口径 3：价>MA20 状态。"""
    c, m = cc.arr(close), _mas(r)[20]
    ok = np.isfinite(c) & np.isfinite(m)
    return cc.state_machine(len(c), ok & (c > m), ok & (c < m), valid=ok)


def c4_trend_state(close, r, dates):
    """口径 4：价>MA20 且 MA20>MA60 顺势状态。"""
    c, m = cc.arr(close), _mas(r)
    ok = np.isfinite(c) & np.isfinite(m[20]) & np.isfinite(m[60])
    buy = ok & (c > m[20]) & (m[20] > m[60])
    sell = ok & ((c < m[20]) | (m[20] < m[60]))
    return cc.state_machine(len(c), buy, sell, valid=ok)


def c5_5_20_60(close, r, dates):
    """口径 5：MA5 上穿 MA20 且价>MA60；死叉或跌破 MA60 卖。"""
    c, m = cc.arr(close), _mas(r)
    ok = np.isfinite(c) & np.isfinite(m[60])
    buy = cc.cross_up(m[5], m[20]) & (c > m[60])
    sell = cc.cross_dn(m[5], m[20]) | (ok & (c < m[60]))
    return cc.state_machine(len(c), buy, sell)


def c6_20_60_cross(close, r, dates):
    """口径 6：MA20 上穿/下穿 MA60。"""
    m = _mas(r)
    return cc.state_machine(len(m[20]), cc.cross_up(m[20], m[60]),
                            cc.cross_dn(m[20], m[60]))


def c7_perfect_align(close, r, dates):
    """口径 7：MA5>MA10>MA20>MA60 多头排列；破 MA10 或收盘<MA20 卖。"""
    c, m = cc.arr(close), _mas(r)
    ok = np.all([np.isfinite(c), np.isfinite(m[5]), np.isfinite(m[10]),
                 np.isfinite(m[20]), np.isfinite(m[60])], axis=0)
    align = (m[5] > m[10]) & (m[10] > m[20]) & (m[20] > m[60])
    buy = ok & align
    sell = ok & ((m[5] < m[10]) | (c < m[20]))
    return cc.state_machine(len(c), buy, sell, valid=ok)


def c8_ma20_slope(close, r, dates):
    """口径 8：MA20 5 日斜率向上 + 收盘>MA20；转下或跌破卖。"""
    c, m20 = cc.arr(close), _mas(r)[20]
    slope = np.full(len(c), np.nan)
    slope[5:] = m20[5:] - m20[:-5]
    ok = np.isfinite(c) & np.isfinite(m20) & np.isfinite(slope)
    buy = ok & (slope > 0) & (c > m20)
    sell = ok & ((slope < 0) | (c < m20))
    return cc.state_machine(len(c), buy, sell, valid=ok)


def c9_weekly_state(close, r, dates):
    """口径 9：周线收盘>周10均线 + 日线价>MA20。"""
    c, m20 = cc.arr(close), _mas(r)[20]
    wk = cc.weekly_bull(close, dates, kind="ma", span=10)
    ok = np.isfinite(c) & np.isfinite(m20)
    buy = wk & ok & (c > m20)
    sell = (~wk) | (ok & (c < m20))
    return cc.state_machine(len(c), buy, sell)


def c10_ma60_state(close, r, dates):
    """口径 10：价>MA60 牛熊线状态。"""
    c, m60 = cc.arr(close), _mas(r)[60]
    ok = np.isfinite(c) & np.isfinite(m60)
    return cc.state_machine(len(c), ok & (c > m60), ok & (c < m60), valid=ok)


CALIBERS = [
    ("c1", "1 双均线生命线（v11 现行）", "收盘上穿 MA20 且收盘>MA60", "收盘下穿 MA20", c1_legacy),
    ("c2", "2 MA20 穿越", "收盘上穿 MA20", "收盘下穿 MA20", c2_cross20),
    ("c3", "3 价>MA20 状态", "收盘>MA20", "收盘<MA20", c3_state20),
    ("c4", "4 MA20上方+MA20>MA60", "收盘>MA20 且 MA20>MA60", "收盘<MA20 或 MA20<MA60", c4_trend_state),
    ("c5", "5 MA5穿MA20+MA60顺势", "MA5 上穿 MA20 且收盘>MA60", "MA5 下穿 MA20 或收盘<MA60", c5_5_20_60),
    ("c6", "6 MA20/MA60 双均线交叉", "MA20 上穿 MA60", "MA20 下穿 MA60", c6_20_60_cross),
    ("c7", "7 四线多头排列", "MA5>MA10>MA20>MA60", "MA5<MA10 或收盘<MA20", c7_perfect_align),
    ("c8", "8 MA20 斜率向上+价在线上", "MA20 5日斜率>0 且收盘>MA20", "斜率<0 或收盘<MA20", c8_ma20_slope),
    ("c9", "9 周线共振·日线MA20状态", "周收盘>周10均线 + 日线收盘>MA20", "周线转空或日线收盘<MA20", c9_weekly_state),
    ("c10", "10 MA60 牛熊线状态", "收盘>MA60", "收盘<MA60", c10_ma60_state),
]

COLORS = {"c1": "#111", "c2": "#d33", "c3": "#e90", "c4": "#2a2", "c5": "#93c",
          "c6": "#a46", "c7": "#e3b", "c8": "#27c", "c9": "#6ac", "c10": "#8b1"}

if __name__ == "__main__":
    cc.run_study(_HERE, "# v11 MA 十类常见口径对比研究", "MA(5/10/20/60) 市价收盘价",
                 CALIBERS, rule.signal_legacy, colors=COLORS,
                 extra_notes=["口径 8 的斜率 = MA20[t] − MA20[t−5]，所用窗口均为严格过去数据。",
                              "口径 9 周线用时间序（WK_CHRONO），以每周最后交易日为锚、周内各日只用上一已完成周。"])
