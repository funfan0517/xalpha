# -*- coding: utf-8 -*-
"""变种 15 · BOLL（上轨突破 + 带宽放大）单指标规则。

**本文件是 BOLL 策略的唯一实现**：家族引擎 `../backtest.py::build_signals` 通过
`_rule("BOLL")` 按名分发到这里；v7 风格路由的「防御」档也走这里，不另存副本。

规则（2026-12-28 用户指令，依据 `research/boll_calibers/` 十类口径对比结论切换）：
- 入场：收盘 ≥ 布林上轨 且 带宽较 5 日前放大（`bw = (upper−lower)/mid`）—— 放量突破/开口扩张，顺势追势；
- 离场：收盘 < 布林中轨（跌破均值即走）；
- 带宽或上下轨 NaN 时维持上一状态；
- 因果：第 t 根只用 t 与 t−5 及以前的收盘与轨道（无未来函数）。

旧口径（收盘触及/跌破下轨买、触及/升破上轨卖）保留为 `signal_legacy()`，
仅供研究对照（`research/boll_calibers/_boll_calibers.py` 的 c1 基准）与历史对账，
不再用于默认信号。
"""
import numpy as np

VARIANT = "BOLL"
FAMILY_KEY = "BOLL"
DESC = "收盘≥上轨 且 带宽(5日)放大买入；收盘<中轨卖出"
CALIBER = "upper_break_band_expand"
CALIBER_SINCE = "2026-12-28"
PARAMS = {"N": 20, "K": 2.0, "BW_LOOKBACK": 5}      # 指标由 data/market/_indicators_hist.json 预计算


def _arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def signal(close, r, bw_lookback=PARAMS["BW_LOOKBACK"]):
    """按「上轨突破 + 带宽放大」生成目标仓位序列（0/1，逐日因果）。

    close: np.ndarray 收盘价；r: 指标字典（需 BOLL_UPPER / BOLL_MID / BOLL_LOWER）。
    """
    n = len(close)
    c = _arr(close)
    upper, mid, lower = _arr(r["BOLL_UPPER"]), _arr(r["BOLL_MID"]), _arr(r["BOLL_LOWER"])
    with np.errstate(invalid="ignore", divide="ignore"):
        bw = (upper - lower) / mid
    bw = np.where((mid > 0) & np.isfinite(bw), bw, np.nan)
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(n):
        ok = (np.isfinite(c[t]) and np.isfinite(upper[t]) and np.isfinite(mid[t])
              and np.isfinite(bw[t]))
        if ok and t >= bw_lookback and np.isfinite(bw[t - bw_lookback]):
            if c[t] >= upper[t] and bw[t] > bw[t - bw_lookback]:
                p = 1
            elif c[t] < mid[t]:
                p = 0
            sig[t] = p
        else:
            sig[t] = p
    return sig


def signal_legacy(close, r):
    """旧 v15 口径（2026-12-28 前默认）：下轨买、上轨卖。

    仅供研究对照与历史对账（c1 基准），默认信号请用 `signal()`。
    """
    n = len(close)
    c = _arr(close)
    upper, lower = _arr(r["BOLL_UPPER"]), _arr(r["BOLL_LOWER"])
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(n):
        if np.isnan(upper[t]) or np.isnan(lower[t]):
            sig[t] = p
            continue
        if p == 0 and c[t] <= lower[t]:
            p = 1
        elif p == 1 and c[t] >= upper[t]:
            p = 0
        sig[t] = p
    return sig
