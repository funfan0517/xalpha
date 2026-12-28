# -*- coding: utf-8 -*-
"""变种 16 · RSI（强势区 + MA60 牛熊线）单指标规则。

**本文件是 RSI 策略的唯一实现**：本目录 `backtest.py` 与 `research/rsi_calibers/`
共用本文件；指标由市价收盘价现算（Wilder RSI），不改动共享指标库。

RSI 口径（与 `v22_boll_rsi_reversion/engine.py::rsi` 逐点一致）：
- `delta = close.diff()`，`gain/loss` 分别取正/负部分；
- `ag/al = ewm(alpha=1/win, adjust=False, min_periods=win)`（Wilder 平滑）；
- `RSI = 100 − 100/(1 + ag/al)`；全涨 100、全跌 0、无波动 50；
- 逐点因果：第 t 根只用 t 与以前的收盘价。

规则（2026-12-28 用户指令，依据 `research/rsi_calibers/` 十类口径对比结论切换）：
- 入场：RSI14 > 50 且 收盘 > MA60（强势区 + 牛熊线之上，顺趋势做多）；
- 离场：RSI14 < 50 或 收盘 < MA60（动能转弱或跌破牛熊线即走）；
- 边界（RSI==50 或 收盘==MA60）及 NaN 时维持上一状态。

初版口径（RSI14<30 买、>70 卖）保留为 `signal_legacy()`，
仅供研究对照（`research/rsi_calibers/_rsi_calibers.py` 的 c1 基准）与历史对账，
不再用于默认信号。
"""
import numpy as np
import pandas as pd

VARIANT = "RSI"
FAMILY_KEY = "RSI"
DESC = "RSI14>50 且 收盘>MA60（强势区+牛熊线）买入；RSI14<50 或 收盘<MA60 卖出"
CALIBER = "strong_rsi_ma60"
CALIBER_SINCE = "2026-12-28"
PARAMS = {"WIN": 14, "MA_FILTER": 60}


def _arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def rsi_series(close, win=PARAMS["WIN"]):
    """Wilder RSI（0~100），与 v22 引擎同口径；前 win 根为 NaN。"""
    s = pd.Series(_arr(close), dtype="float64")
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    ag = gain.ewm(alpha=1.0 / win, adjust=False, min_periods=win).mean()
    al = loss.ewm(alpha=1.0 / win, adjust=False, min_periods=win).mean()
    both0 = (ag == 0) & (al == 0)
    rs = ag / al.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(~(ag > 0) | (al != 0), 100.0)
    out = out.mask(both0, 50.0)
    return out.to_numpy()


def signal(close, r):
    """按「强势区 + MA60 牛熊线」生成目标仓位序列（0/1，逐日因果）。

    close: np.ndarray 收盘价；r: 指标字典（需 MA60；RSI 由 close 现算）。
    """
    n = len(close)
    c = _arr(close)
    m60, v = _arr(r["MA60"]), rsi_series(close)
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(n):
        if not (np.isfinite(c[t]) and np.isfinite(m60[t]) and np.isfinite(v[t])):
            sig[t] = p
            continue
        if v[t] > 50 and c[t] > m60[t]:
            p = 1
        elif v[t] < 50 or c[t] < m60[t]:
            p = 0
        sig[t] = p
    return sig


def signal_legacy(close, r, low=30.0, high=70.0):
    """初版 v16 口径（研究 c1 基准）：RSI14<30 买、>70 卖，中间维持。

    仅供研究对照与历史对账，默认信号请用 `signal()`。
    """
    n = len(close)
    v = rsi_series(close)
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(n):
        if not np.isfinite(v[t]):
            sig[t] = p
            continue
        if v[t] < low:
            p = 1
        elif v[t] > high:
            p = 0
        sig[t] = p
    return sig
