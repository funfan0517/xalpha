# -*- coding: utf-8 -*-
"""变种 13 · MACD 单指标规则（2026-12-28 起默认口径 = 零轴上金叉状态）。

**本文件是 MACD 策略的唯一实现**：家族引擎 `../backtest.py::build_signals` 通过
`_rule("MACD")` 按名分发到这里；每日建议（`../daily/_daily_recommend.py` 的 `MACD` 列）
与 v7 风格路由的「中枢/其他」也走这里，不另存副本。

规则（2026-12-28 用户指令，依据 research/macd_calibers 六类口径对比结论切换）：
- 入场：DIF>0 且 DIF>DEA（零轴上方金叉状态）；
- 离场：DIF<0 或 DIF<DEA（跌破零轴或死叉）；
- 边界（DIF==0 或 DIF==DEA）维持上一状态；
- 因果：逐日判定，只用当日及以前的 DIF/DEA。

旧口径（DIF 上穿 DEA 金叉买、下穿死叉卖）保留为 `signal_cross()`，仅供研究对照
（`research/macd_calibers/_macd_calibers.py` 的 c1 基准）与历史对账，不再用于默认信号。
"""
import numpy as np

VARIANT = "MACD"
FAMILY_KEY = "MACD"
DESC = "DIF>0 且 DIF>DEA（零轴上金叉状态）买入；DIF<0 或 DIF<DEA 卖出"
CALIBER = "zero_axis_gold"
CALIBER_SINCE = "2026-12-28"
PARAMS = {"FAST": 12, "SLOW": 26, "SIGNAL": 9}     # 指标由 data/market/_indicators_hist.json 预计算


def _arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def signal(close, r):
    """按「零轴上金叉状态」生成目标仓位序列（0/1，逐日因果）。

    close: np.ndarray 收盘价（本规则不用，保持统一签名）；r: 指标字典（需 DIF / DEA）。
    """
    n = len(close)
    dif, dea = _arr(r["DIF"]), _arr(r["DEA"])
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if np.isnan(dif[t]) or np.isnan(dea[t]):
            sig[t] = p
            continue
        if dif[t] > 0 and dif[t] > dea[t]:
            p = 1
        elif dif[t] < 0 or dif[t] < dea[t]:
            p = 0
        sig[t] = p
    return sig


def signal_cross(close, r):
    """旧 v13 口径（2026-12-28 前默认）：DIF 上穿 DEA 金叉买、下穿死叉卖。

    仅供研究对照与历史对账（c1 基准），默认信号请用 `signal()`。
    """
    n = len(close)
    dif, dea = _arr(r["DIF"]), _arr(r["DEA"])
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if np.isnan(dif[t]) or np.isnan(dea[t]) or np.isnan(dif[t - 1]) or np.isnan(dea[t - 1]):
            sig[t] = p
            continue
        golden = dif[t] > dea[t] and dif[t - 1] <= dea[t - 1]
        death = dif[t] < dea[t] and dif[t - 1] >= dea[t - 1]
        if p == 0 and golden:
            p = 1
        elif p == 1 and death:
            p = 0
        sig[t] = p
    return sig
