# -*- coding: utf-8 -*-
"""v12 VOL 口径对比研究：常见量价战法在家族标的池上的因果回测。

候选口径（均为 0/1 目标仓位、仅用 t 及以前数据、T+1 收盘成交）：
- c1  放量上涨买；放量下跌或缩量上涨卖（旧 v12，`rule.signal_legacy`）
- c2  放量上涨买、放量下跌卖（缩量时持有）
- c3  量价齐升状态：价涨且量>5日均量买，任一不满足卖
- c4  MA20 顺势 + 放量：收盘>MA20 且量>5日均量买；收盘<MA20 或缩量卖
- c5  缩量回调买 / 放量上涨兑现（超短反转）
- c6  强量比突破：量>1.5×5日均量且上涨买；量<0.8×5日均量或下跌卖
- c7  OBV 能量潮上升状态：OBV[t]>OBV[t−10] 买、< 卖
- c8  20 日均量放量：量>20日均量且上涨买；放量下跌或跌破 MA20 卖
- c9  量价背离 + 放量确认：底背离(价创新低而 OBV 不创新低)+放量上涨买；顶背离+放量下跌卖
- c10 周线量价共振 + 日线放量上涨买；日线放量下跌或周线转弱卖

量能来自 `data/market/_indicators_hist.json::volume`（真实成交量，含缺失日）；
5/20 日均量、OBV 均为含当日的滚动/累积量（不含未来）。周线按结束日时间序、只用已完成周。

用法：python strategies/tech_indicators/v12_vol/research/vol_calibers/_vol_calibers.py
产物（相对本文件）：_vol_calibers.md / _vol_calibers.jsonl / _vol_calibers.png
研究产物，不进每日看板/调度；模拟结果，非投资建议。
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V12 = os.path.dirname(_RES)
_TI = os.path.dirname(_V12)
for _p in (os.path.join(_TI, "research"), _RES, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _calibers_common as cc  # noqa: E402

rule = cc.load_module(os.path.join(_V12, "rule.py"), "v12_cal_rule")
_base, _pool, _variant, _ti = cc.setup(_HERE)
DIV_WIN = 20
CONF_BARS = 5
OBV_WIN = 10


def _pv(close, r):
    c, v = cc.arr(close), cc.arr(r["volume"])
    vma5 = pd.Series(v).rolling(5).mean().to_numpy()
    vma20 = pd.Series(v).rolling(20).mean().to_numpy()
    dc = np.diff(c, prepend=c[0])
    obv = np.cumsum(np.where(dc > 0, v, np.where(dc < 0, -v, 0.0)))
    return c, v, vma5, vma20, obv


def c1_legacy(close, r, dates):
    """口径 1：旧 v12 量价配合（研究基准）。"""
    return np.asarray(rule.signal_legacy(close, r), dtype=int)


def c2_vol_dir(close, r, dates):
    """口径 2：放量上涨买、放量下跌卖。"""
    c, v, vma5, _v20, _obv = _pv(close, r)
    up, dn, vup = c > np.roll(c, 1), c < np.roll(c, 1), v > vma5
    buy = np.isfinite(vma5) & up & vup
    sell = np.isfinite(vma5) & dn & vup
    return cc.state_machine(len(c), buy, sell)


def c3_vol_state(close, r, dates):
    """口径 3：量价齐升状态。"""
    c, v, vma5, _v20, _obv = _pv(close, r)
    ok = np.isfinite(vma5) & (c > np.roll(c, 1))
    up = np.isfinite(vma5) & (c > np.roll(c, 1)) & (v > vma5)
    return cc.state_machine(len(c), up, ok & ~up, valid=np.isfinite(vma5))


def c4_ma20_vol(close, r, dates):
    """口径 4：MA20 顺势 + 放量。"""
    c, v, vma5, _v20, _obv = _pv(close, r)
    m20 = cc.arr(r["MA20"])
    ok = np.isfinite(vma5) & np.isfinite(m20)
    buy = ok & (c > m20) & (v > vma5)
    sell = ok & ((c < m20) | (v < vma5))
    return cc.state_machine(len(c), buy, sell, valid=ok)


def c5_pullback_reverse(close, r, dates):
    """口径 5：缩量回调买、放量上涨兑现。"""
    c, v, vma5, _v20, _obv = _pv(close, r)
    ok = np.isfinite(vma5)
    up, dn = c > np.roll(c, 1), c < np.roll(c, 1)
    buy = ok & dn & (v < vma5)
    sell = ok & up & (v > vma5)
    return cc.state_machine(len(c), buy, sell, valid=ok)


def c6_strong_ratio(close, r, dates):
    """口径 6：强量比 1.5 / 0.8。"""
    c, v, vma5, _v20, _obv = _pv(close, r)
    ok = np.isfinite(vma5)
    buy = ok & (c > np.roll(c, 1)) & (v > 1.5 * vma5)
    sell = ok & ((v < 0.8 * vma5) | (c < np.roll(c, 1)))
    return cc.state_machine(len(c), buy, sell, valid=ok)


def c7_obv_state(close, r, dates):
    """口径 7：OBV 能量潮 10 日斜率状态。"""
    c, _v, _v5, _v20, obv = _pv(close, r)
    slope = np.full(len(c), np.nan)
    slope[OBV_WIN:] = obv[OBV_WIN:] - obv[:-OBV_WIN]
    ok = np.isfinite(slope)
    return cc.state_machine(len(c), ok & (slope > 0), ok & (slope < 0), valid=ok)


def c8_vma20_break(close, r, dates):
    """口径 8：20 日均量放量。"""
    c, v, _v5, vma20, _obv = _pv(close, r)
    m20 = cc.arr(r["MA20"])
    ok = np.isfinite(vma20) & np.isfinite(m20)
    vup = v > vma20
    buy = ok & vup & (c > np.roll(c, 1))
    sell = ok & ((vup & (c < np.roll(c, 1))) | (c < m20))
    return cc.state_machine(len(c), buy, sell, valid=ok)


def c9_divergence(close, r, dates):
    """口径 9：价/OBV 背离 + 放量确认（严格因果）。"""
    c, v, vma5, _v20, obv = _pv(close, r)
    n = len(c)
    div_bull = np.zeros(n, dtype=bool)
    div_bear = np.zeros(n, dtype=bool)
    for j in range(DIV_WIN, n):
        pc, po = c[j - DIV_WIN:j], obv[j - DIV_WIN:j]
        if not (np.all(np.isfinite(pc)) and np.all(np.isfinite(po))):
            continue
        div_bull[j] = (c[j] < np.min(pc)) and (obv[j] > np.min(po))
        div_bear[j] = (c[j] > np.max(pc)) and (obv[j] < np.max(po))
    buy_conf = np.isfinite(vma5) & (c > np.roll(c, 1)) & (v > vma5)
    sell_conf = np.isfinite(vma5) & (c < np.roll(c, 1)) & (v > vma5)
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


def c10_weekly_cross(close, r, dates):
    """口径 10：周线量价共振 + 日线放量上涨。"""
    c, v, vma5, _v20, _obv = _pv(close, r)
    wk = cc.weekly_vol_bull(close, dates, r["volume"], span=5)
    ok = np.isfinite(vma5)
    vup = v > vma5
    up, dn = c > np.roll(c, 1), c < np.roll(c, 1)
    buy = wk & ok & up & vup
    sell = (~wk) | (ok & dn & vup)
    return cc.state_machine(len(c), buy, sell)


CALIBERS = [
    ("c1", "1 量价配合（旧 v12）", "价涨且量>5日均量", "放量下跌 或 缩量上涨", c1_legacy),
    ("c2", "2 放量方向", "放量上涨", "放量下跌", c2_vol_dir),
    ("c3", "3 量价齐升状态", "价涨且量>5日均量", "价跌 或 缩量", c3_vol_state),
    ("c4", "4 MA20顺势+放量", "收盘>MA20 且量>5日均量", "收盘<MA20 或 缩量", c4_ma20_vol),
    ("c5", "5 缩量回调买/放量兑现", "缩量下跌", "放量上涨", c5_pullback_reverse),
    ("c6", "6 强量比 1.5/0.8", "价涨且量>1.5×5日均量", "量<0.8×5日均量 或 价跌", c6_strong_ratio),
    ("c7", "7 OBV 能量潮状态", f"OBV {OBV_WIN}日上升", f"OBV {OBV_WIN}日下降", c7_obv_state),
    ("c8", "8 20日均量放量", "量>20日均量且价涨", "放量下跌 或 收盘<MA20", c8_vma20_break),
    ("c9", "9 量价背离+放量确认", f"近{CONF_BARS}根内底背离 + 当日放量上涨",
     f"近{CONF_BARS}根内顶背离 + 当日放量下跌", c9_divergence),
    ("c10", "10 周线量价共振", "周放量上涨 + 日线放量上涨", "周线转弱 或 日线放量下跌", c10_weekly_cross),
]

COLORS = {"c1": "#111", "c2": "#d33", "c3": "#e90", "c4": "#2a2", "c5": "#93c",
          "c6": "#a46", "c7": "#e3b", "c8": "#27c", "c9": "#6ac", "c10": "#8b1"}

if __name__ == "__main__":
    cc.run_study(_HERE, "# v12 VOL 十类常见口径对比研究", "VOL(5/20日均量) + OBV（真实成交量）",
                 CALIBERS, rule.signal_legacy, colors=COLORS,
                 extra_notes=[f"口径 9 背离：收盘价较前 {DIV_WIN} 根创新低/高而 OBV 未同步创新低/高，"
                              f"形态出现后 {CONF_BARS} 根内由放量上涨/下跌确认；OBV 与各滚动窗口均为严格过去数据。",
                              "口径 10 周线用时间序（WK_CHRONO），周量=周内成交量之和，以每周最后交易日为锚。"])
