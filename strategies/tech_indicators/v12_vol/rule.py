# -*- coding: utf-8 -*-
"""变种 12 · VOL（MA20 顺势 + 放量）单指标规则。

**本文件是 VOL 策略的唯一实现**：家族引擎 `../backtest.py::build_signals` 通过
`_rule("VOL")` 按名分发到这里，其它变种与每日建议复用同一份代码，不另存副本。

规则（2026-12-28 用户指令，依据 `research/vol_calibers/` 十类口径对比结论切换）：
- 入场：收盘 > MA20 且 成交量 > 5 日均量（顺势放量，不做无趋势的量价博弈）；
- 离场：收盘 < MA20 或 成交量 < 5 日均量（趋势转弱或量能退潮即走）；
- 量或均线为 NaN 时维持上一状态；
- 因果：量价与 5 日均量均含 t 当日（不含未来）。

旧口径（放量上涨买；放量下跌或缩量上涨卖）保留为 `signal_legacy()`，
仅供研究对照（`research/vol_calibers/_vol_calibers.py` 的 c1 基准）与历史对账，
不再用于默认信号。
"""
import numpy as np
import pandas as pd

VARIANT = "VOL"
FAMILY_KEY = "VOL"
DESC = "收盘>MA20 且量>5日均量（MA20 顺势+放量）买入；收盘<MA20 或缩量卖出"
CALIBER = "ma20_vol_break"
CALIBER_SINCE = "2026-12-28"
PARAMS = {"VOL_MA": 5, "MA_FILTER": 20}


def _arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def signal(close, r, vol_ma=PARAMS["VOL_MA"]):
    """按「MA20 顺势 + 放量」生成目标仓位序列（0/1，逐日因果）。

    close: np.ndarray 收盘价；r: 指标字典（需 volume / MA20）。
    """
    n = len(close)
    c, vol, ma20 = _arr(close), _arr(r["volume"]), _arr(r["MA20"])
    vma = pd.Series(vol).rolling(vol_ma).mean().to_numpy()
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if np.isnan(vol[t]) or np.isnan(vma[t]) or np.isnan(ma20[t]):
            sig[t] = p
            continue
        if c[t] > ma20[t] and vol[t] > vma[t]:
            p = 1
        elif c[t] < ma20[t] or vol[t] < vma[t]:
            p = 0
        sig[t] = p
    return sig


def signal_legacy(close, r, vol_ma=PARAMS["VOL_MA"]):
    """旧 v12 口径（2026-12-28 前默认）：放量上涨买；放量下跌或缩量上涨卖。

    仅供研究对照与历史对账（c1 基准），默认信号请用 `signal()`。
    """
    n = len(close)
    c, vol = _arr(close), _arr(r["volume"])
    vma = pd.Series(vol).rolling(vol_ma).mean().to_numpy()
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if np.isnan(vol[t]) or np.isnan(vma[t]):
            sig[t] = p
            continue
        up, dn = c[t] > c[t - 1], c[t] < c[t - 1]
        vup = vol[t] > vma[t]
        if p == 0 and up and vup:
            p = 1
        elif p == 1 and ((dn and vup) or (up and not vup)):
            p = 0
        sig[t] = p
    return sig
