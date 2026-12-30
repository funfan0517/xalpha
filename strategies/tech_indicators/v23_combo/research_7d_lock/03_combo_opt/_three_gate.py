# -*- coding: utf-8 -*-
"""V23 · 03 步准入判据：doc/_strategy_rule.md §8 三闸准入 + §9 留出验收。

与 `strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py` 的 §8 口径一致，
用于 03 步组合搜索的 accepted 判据；01/02/05/06 步经 `_locked_common.verdict`
同步当前 AGENTS.md §11（2026-12-30 已对齐 §8 闸1：路径 A/B、相对回撤压缩 ≥50%、
暴露 ≥13%）。

- 闸1 有效性（选择段 = 本研究全样本语境）：
  路径 A：三段 ΔSharpe 均 > -0.2 且 ≥2 段 > 0，整体 ΔSharpe > 0，MDD 恶化 ≤2pp；
  路径 B：三段 ΔSharpe 均 > -0.2 且 ≥2 段 > -0.1，整体 ΔSharpe > -0.1，
          ΔMDD ≥ 0.5 × |MDD(基准)|（回撤幅度压缩至少一半）；
  两条路径都要求平均暴露 ≥ 13%（AGENTS.md §11 暴露下限；本研究 31 只池
  BH 夏普 +0.104 > 0.05，不触发弱势豁免，统一按 13% 执行）。
- 闸2 一致性：三段名次按加入后的候选数 N 重算，
  top_m = min(max(2, ⌈N/3⌉), ⌊N/2⌋)、bottom = N − ⌈N/3⌉；
  ≥2 段进 top_m 且至多 1 段掉进后 1/3 才通过。
- 闸3 调仓闸门：单个标的年内平均调仓次数 tpy < 50 次/年
  （逐标的统计锁仓后执行仓位变化天数、按 252 交易日/年折算，再对全池取均值）。
- §9 留出验收：留出段（OOS）口径与闸1 一致（含整体 ΔSharpe > -0.1、tpy < 50），
  闸1通过即为留出通过；三闸 + 留出全过 = 配置级（accepted）。
"""
from __future__ import annotations

import math

import numpy as np

import _locked_common as LC

SEG_TOL = -0.20          # 闸1：三段 ΔSharpe 均 > -0.2
GAIN_MIN = 0.0           # 路径 A：整体 ΔSharpe > 0
PATH_B_TOL = -0.10       # 路径 B：至少两段 > -0.1，整体 > -0.1
MDD_TOL = 0.02           # 路径 A：MDD 恶化 ≤2pp
MDD_HALF = 0.5           # 路径 B：ΔMDD ≥ 0.5 × |MDD(基准)|
EXPO_NORMAL = 0.13       # AGENTS.md §11 暴露下限（与 01/02/05/06 统一）
EXPO_WEAK = 0.05         # §7 弱势豁免（选择段 BH 夏普 ≤ 0.05；本线未触发）
WEAK_BH_SHARPE = 0.05
TPY_MAX = 50             # 闸3：年均调仓 < 50 次/年
TD = 252                 # 年化交易日数（tpy 口径，与 _leg_rank_v2 一致）


def eval_with_tpy(sig, panel):
    """与 `_locked_common.eval_signal` 逐点同口径，额外返回年均调仓次数 tpy。"""
    h_dec, pen = LC._locked_decision(sig, panel, ret_cost=True)
    W_ret, W_exec = LC._lag_positions(h_dec, panel)
    pen_ret = np.zeros_like(pen)
    D, W, lag = panel["D"], panel["W"], panel["lag"]
    if D > W + lag:
        pen_ret[W + lag :] = pen[W : D - lag]
    act = panel["active"]
    cnt = act.sum(axis=1)
    expo_dates = np.divide(np.where(act, W_exec, 0.0).sum(axis=1), np.maximum(cnt, 1))
    exposure = float(expo_dates[cnt > 0].mean())
    dw = np.abs(np.diff(W_exec, axis=0, prepend=np.zeros((1, panel["C"]))))
    turnover = float(
        np.divide(np.where(act, dw, 0.0).sum(axis=1), np.maximum(cnt, 1))[
            cnt > 0
        ].mean()
    )
    step = np.where(
        panel["prev_active"],
        W_ret * panel["ret"] + (1.0 - W_ret) * panel["cash"] - pen_ret,
        0.0,
    )
    port_ret = np.nansum(np.where(panel["prev_active"], step, 0.0), axis=1) / panel["C"]
    stats = LC._stats_from_ret(panel, port_ret, exposure, turnover)
    h = W_exec[W + lag :]
    n = len(h)
    if n > 0:
        dh = np.abs(np.diff(h, axis=0, prepend=np.zeros((1, panel["C"]))))
        # 闸3：单个标的年内平均调仓次数（先逐标的按 252 交易日/年折算，再对全池取均值）
        per_code = (dh > 1e-9).sum(axis=0) / (n / TD)
        stats["tpy"] = float(np.mean(per_code))
        stats["tpy_max"] = float(np.max(per_code))
    else:
        stats["tpy"] = float("nan")
        stats["tpy_max"] = float("nan")
    return stats


def gate1(s, bench, expo_floor, tpy=None):
    """闸1 有效性（路径 A / B 任一通过），同时返回差量与条件明细。"""
    dseg = [float(s["seg"][i] - bench["seg"][i]) for i in range(3)]
    dfull = float(s["sharpe"] - bench["sharpe"])
    dmdd = float(s["mdd"] - bench["mdd"])
    expo = float(s["exposure"])
    mdd_b = float(bench["mdd"])
    mdd_ok = dmdd >= -MDD_TOL + 1e-12
    mdd_better = dmdd >= MDD_HALF * abs(mdd_b) - 1e-12
    expo_ok = expo >= expo_floor - 1e-9
    ok_a = bool(
        all(x > SEG_TOL for x in dseg)
        and sum(1 for x in dseg if x > 0) >= 2
        and dfull > GAIN_MIN
        and mdd_ok
        and expo_ok
    )
    ok_b = bool(
        all(x > SEG_TOL for x in dseg)
        and sum(1 for x in dseg if x > PATH_B_TOL) >= 2
        and dfull > PATH_B_TOL
        and mdd_better
        and expo_ok
    )
    tag = "路径A通过" if ok_a else ("路径B通过" if ok_b else "不通过")
    path = "A+B" if ok_a and ok_b else ("A" if ok_a else ("B" if ok_b else ""))
    return {
        "tag": tag,
        "path": path,
        "gate1": ok_a or ok_b,
        "d_seg": dseg,
        "d_sharpe": dfull,
        "d_mdd": dmdd,
        "exposure": expo,
        "expo_ok": expo_ok,
        "mdd_ok": mdd_ok,
        "mdd_better": mdd_better,
        "tpy": None if tpy is None else float(tpy),
        "gate3": None if tpy is None else bool(tpy < TPY_MAX),
    }


def holdout(s, bench, expo_floor, tpy):
    """§9 留出验收：口径与闸1 一致（含整体 ΔSharpe > -0.1、tpy < 50）。"""
    g = gate1(s, bench, expo_floor, tpy)
    g["pass"] = bool(g["gate1"] and g["gate3"])
    return g


def gate2(ranks, n_cand):
    """闸2 一致性：≥2 段进 top_m，至多 1 段掉进后 1/3。"""
    top_m = min(max(2, math.ceil(n_cand / 3.0)), n_cand // 2)
    bottom = n_cand - math.ceil(n_cand / 3.0)
    hit = sum(1 for r in ranks if r <= top_m)
    nbottom = sum(1 for r in ranks if r > bottom)
    return {
        "ranks": list(ranks),
        "top_m": top_m,
        "bottom": bottom,
        "hit": hit,
        "nbottom": nbottom,
        "gate2": bool(hit >= 2 and nbottom <= 1),
    }
