# -*- coding: utf-8 -*-
"""变种 14 · KDJ（MA20 顺势过滤）单指标规则。

**本文件是 KDJ 策略的唯一实现**：家族引擎 `../backtest.py::build_signals` 通过
`_rule("KDJ")` 按名分发到这里，其它变种复用同一份代码，不另存副本。

规则（2026-12-28 用户指令，依据 `research/kdj_calibers/` 十类口径对比结论切换）：
- 入场：收盘 > MA20 且 K > D（顺势多头状态，不因 20/80 阈值错过主升段）；
- 离场：收盘 < MA20 或 K < D（跌破生命线或 KDJ 转弱即走）；
- 边界（收盘 == MA20 或 K == D）及 NaN 时维持上一状态；
- 因果：逐日判定，只用当日及以前数据（无未来函数）。

旧口径（K 上穿 D 且 K<20 买、K 下穿 D 且 K>80 卖）保留为 `signal_legacy()`，
仅供研究对照（`research/kdj_calibers/_kdj_calibers.py` 的 c1 基准）与历史对账，
不再用于默认信号。
"""
import numpy as np

VARIANT = "KDJ"
FAMILY_KEY = "KDJ"
DESC = "收盘>MA20 且 K>D（MA20 顺势过滤）买入；收盘<MA20 或 K<D 卖出"
CALIBER = "ma20_trend_filter"
CALIBER_SINCE = "2026-12-28"
PARAMS = {"N": 9, "MA_FILTER": 20}                 # 指标由 data/market/_indicators_hist.json 预计算


def _arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def signal(close, r):
    """按「MA20 顺势过滤」生成目标仓位序列（0/1，逐日因果）。

    close: np.ndarray 收盘价；r: 指标字典（需 K / D / MA20）。
    """
    n = len(close)
    c, k, d, ma20 = _arr(close), _arr(r["K"]), _arr(r["D"]), _arr(r["MA20"])
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(n):
        if not (np.isfinite(c[t]) and np.isfinite(k[t]) and np.isfinite(d[t])
                and np.isfinite(ma20[t])):
            sig[t] = p
            continue
        if c[t] > ma20[t] and k[t] > d[t]:
            p = 1
        elif c[t] < ma20[t] or k[t] < d[t]:
            p = 0
        sig[t] = p
    return sig


def signal_legacy(close, r, k_low=20.0, k_high=80.0):
    """旧 v14 口径（2026-12-28 前默认）：超卖金叉买、超买死叉卖。

    仅供研究对照与历史对账（c1 基准），默认信号请用 `signal()`。
    """
    n = len(close)
    k, d = _arr(r["K"]), _arr(r["D"])
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if np.isnan(k[t]) or np.isnan(d[t]) or np.isnan(k[t - 1]) or np.isnan(d[t - 1]):
            sig[t] = p
            continue
        golden = k[t] > d[t] and k[t - 1] <= d[t - 1]
        death = k[t] < d[t] and k[t - 1] >= d[t - 1]
        if p == 0 and golden and k[t] < k_low:
            p = 1
        elif p == 1 and death and k[t] > k_high:
            p = 0
        sig[t] = p
    return sig
