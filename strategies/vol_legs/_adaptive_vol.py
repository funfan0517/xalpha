# -*- coding: utf-8 -*-
"""波动资产 · 自适应波动层（ER20 滞回 + 逐腿两档 TV + vol20）。

全族共用实现（v2 / v3 / v5 / v6 / v7 的波动层都走这里；v10 是该层的本体，v12 直接叠加）。
口径与 `v10_vol_layer/vol_layer.py` 的 ER 自适应层一致：

    scale_t = min(1, TV(ER) / vol20)       # TV 按腿、按 ER(20) 滞回在趋势档/震荡档间切换
    ER ≥ 0.40 → 趋势档；ER ≤ 0.30 → 震荡档；中间维持上一状态
    TV_BY_LEG 与 v10 现行落地值一致（2026-12-16）

开关（默认开）：
- 每个策略模块顶部有 `VOL_LAYER_ON = True`；关掉即该层系数恒为 1（不缩放）。
- 环境变量 `XALPHA_VOL_LAYER_OFF=1` 可全局强制关闭（研究排名脚本用它保证同口径比较）。
  各策略函数也可传 `on=False` 显式覆盖。
"""
import math
import os

import numpy as np
import pandas as pd

ER_N = 20
ER_HI, ER_LO = 0.40, 0.30
VOL_WIN = 20
DEAD = 0.10
DEAD_DAYS = 5
TV = 0.20
TV_LOW = 0.10

# 与 v10 `TV_BY_LEG` 一致的逐腿两档（腿 -> (趋势档, 震荡档)）
TV_BY_LEG = {
    "a500": (0.20, 0.00),
    "hs300": (0.20, 0.00),
    "ndx": (0.15, 0.05),
    "spx": (0.20, 0.10),
    "kc50": (0.10, 0.05),
    "hkt": (0.25, 0.05),
    "gold": (0.10, 0.05),
}

ENV_OFF = "XALPHA_VOL_LAYER_OFF"


def env_off():
    """环境变量强制关闭（研究排名脚本用）。"""
    return str(os.environ.get(ENV_OFF, "")).strip().lower() in ("1", "true", "yes", "on")


def layer_on(local=True, on=None):
    """生效开关：显式 `on` > 环境变量 > 策略模块常量 `VOL_LAYER_ON`。"""
    if on is not None:
        return bool(on)
    return bool(local) and not env_off()


def tv_pair(leg=None, tv=None, tv_low=None, tv_by_leg=None):
    """该腿 `(趋势档 TV, 震荡档 TV_LOW)`；显式 `tv`/`tv_low` 可覆盖任一侧。"""
    if leg is not None:
        table = TV_BY_LEG if tv_by_leg is None else tv_by_leg
        if leg in table:
            hi, lo = table[leg]
            if tv is not None:
                hi = tv
            if tv_low is not None:
                lo = tv_low
            return float(hi), float(lo)
    return float(TV if tv is None else tv), float(TV_LOW if tv_low is None else tv_low)


def efficiency_ratio(px, n=ER_N):
    """Kaufman ER(n) = |n 日净变动| / n 日路径总变动。只判趋势纯度，不判涨跌。"""
    s = pd.Series(px).astype("float64")
    return (s - s.shift(int(n))).abs() / s.diff().abs().rolling(int(n)).sum()


def er_state(er, hi=ER_HI, lo=ER_LO):
    """ER ≥ hi → 趋势态；≤ lo → 震荡态；中间维持（带滞回）。"""
    fast, out = False, []
    for v in er.to_numpy(dtype=float):
        if not np.isnan(v):
            if v >= float(hi):
                fast = True
            elif v <= float(lo):
                fast = False
        out.append(fast)
    return pd.Series(out, index=er.index, dtype=bool)


def tv_series(px, leg=None, adaptive=True, tv=None, tv_low=None, tv_by_leg=None,
              er_n=ER_N, er_hi=ER_HI, er_lo=ER_LO):
    """目标波动序列：自适应 = ER 滞回选两档；`adaptive=False` = 固定趋势档。"""
    s = pd.Series(px).astype("float64")
    hi, lo = tv_pair(leg, tv, tv_low, tv_by_leg)
    if not adaptive:
        return pd.Series(hi, index=s.index, dtype="float64")
    fast = er_state(efficiency_ratio(s, er_n), er_hi, er_lo)
    return pd.Series(np.where(fast, hi, lo), index=s.index, dtype="float64")


def vol_series(px, win=VOL_WIN):
    """年化已实现波动：`win` 日收益标准差 × √252（ddof=1）。"""
    s = pd.Series(px).astype("float64")
    return s.pct_change().rolling(int(win), min_periods=int(win)).std() * math.sqrt(252.0)


def raw_scale(px, leg=None, adaptive=True, tv=None, tv_low=None, tv_by_leg=None,
              win=VOL_WIN, shift=True, floor=0.0, cap=1.0,
              er_n=ER_N, er_hi=ER_HI, er_lo=ER_LO):
    """未过死区的系数 `clip(min(cap, TV(ER)/vol), floor, cap)`；预热期保留 NaN。

    `shift=True`（默认）表示 `t` 日仓位只用 `t-1` 及以前的波动，无前视。
    """
    s = pd.Series(px).astype("float64")
    v = vol_series(s, win)
    tvs = tv_series(s, leg=leg, adaptive=adaptive, tv=tv, tv_low=tv_low,
                    tv_by_leg=tv_by_leg, er_n=er_n, er_hi=er_hi, er_lo=er_lo)
    out = (tvs / v).replace([np.inf, -np.inf], np.nan).clip(lower=float(floor), upper=float(cap))
    return out.shift(1) if shift else out


def deadzone(tgt, dead=DEAD, gap=DEAD_DAYS, init=0.0):
    """幅度死区 + 时间死区：`|新值−现值| ≥ dead` 且距上次变动 ≥ gap 日才更新。

    NaN 跳过（保留现值）；`init` 为初始值（v2/v3 用 0，v6/v7 用 1）。
    """
    g = pd.Series(tgt).astype("float64").to_numpy(dtype=float)
    out = np.empty(len(g), dtype="float64")
    cur, last = float(init), -10 ** 9
    for i, v in enumerate(g):
        if np.isfinite(v) and (i - last) >= int(gap) and abs(v - cur) >= float(dead) - 1e-12:
            cur, last = float(v), i
        out[i] = cur
    return pd.Series(out, index=pd.Series(tgt).index, dtype="float64")
