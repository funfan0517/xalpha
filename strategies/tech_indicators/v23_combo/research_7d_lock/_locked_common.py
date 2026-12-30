# -*- coding: utf-8 -*-
"""V23 · 新研究线共用引擎：全策略 7 日 FIFO 锁仓 +「7 日内卖出 1.5%，其余免费」。

用户 2026-12-29 指定新计费口径并重开研究：
  - 7 个自然日锁仓：加仓不受限；减仓只卖已满 7 自然日的批次，未满期卖单按 FIFO
    顺延到满期；仓位因此可能被「卡住」高于目标；
  - 费率只有一条：卖出持有不足 7 自然日的份额按该部分卖出市值收 1.5%，其余一律免费
    （买入、持有、满 7 日卖出、空仓均 0 费）。锁仓正是为了避开这 1.5%，因此正常路径
    下 `cost[t]` 恒为 0；本模块仍逐日计算破锁费，保证口径显式可核；
  - 原 V23 家族单边 5bp 不再计（「其他免费」）；空仓货基 1.40% 年化、365 日历日、
    夏普 rf=0、WARMUP=60、T 日收盘决策 → T+1 日收盘成交、等权日再平衡等其余口径
    全部沿用 `research/_combo_common.py`（面板与统计的唯一上游）。

锁仓算法与 `strategies/_exec_gate.py::gate` 严格等价（7 自然日 FIFO），但按全池矩阵
向量化实现：记 `B[t]` 为最近 7 自然日内买入且尚未满期的份额合计，则
`h[t] = max(w[t], B[t])`，`buy[t] = max(0, w[t] - h[t-1])`。
本模块同时提供 `unlocked_penalty`（照卖但按持有期收费）作对照，用于量化锁仓价值。

本目录是独立研究线，不修改旧 `research/` 的产物，不改生产参数、不上板（AGENTS.md §9）。
判定口径同步 AGENTS.md §11（2026-12-30 对齐 `doc/_strategy_rule.md` §8 闸1）：
本模块覆盖上游旧 `verdict`，三段 ΔSharpe 容差 −0.2、路径 A/B 双通过、相对回撤压缩 ≥50%、
平均暴露 ≥13%（详见 `verdict`）。
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))       # .../v23_combo/research_7d_lock
_V23 = os.path.dirname(_HERE)                            # .../v23_combo
_TI = os.path.dirname(_V23)                              # .../tech_indicators
_STRATEGIES = os.path.dirname(_TI)                       # .../strategies
_ROOT = os.path.dirname(_STRATEGIES)

MIN_HOLD_DAYS = 7          # 7 个自然日锁仓（与 strategies/_exec_gate.py 一致）
REDEEM_FEE_7D = 0.015      # 7 日内卖出 1.5%，其余免费
FEE_SIDE = 0.0             # 取消原单边 5bp（「其他免费」）
CALIBER = "7日FIFO锁仓 + 7日内卖出1.5%/其余免费 + 空仓货基1.40% + 无双边费用"

# 载入旧共用面板引擎（只取面板与统计函数，评估入口在本模块被锁仓口径覆盖）
_LC_PATH = os.path.join(_V23, "research", "_combo_common.py")
_spec = importlib.util.spec_from_file_location("_v23_legacy_combo_common", _LC_PATH)
_LC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_LC)
for _k in dir(_LC):
    if not _k.startswith("__"):
        globals()[_k] = getattr(_LC, _k)

# AGENTS.md §11（2026-12-30 对齐 doc/_strategy_rule.md §8 闸1）：本线专用判定口径，
# 覆盖上游 research/_combo_common.py 的旧 §11（三段全高于、全样本 >+0.1、5pp 绝对回撤、暴露 ≥20%），
# 不改上游旧研究线。01/02/05/06 步经 C.verdict 统一走本口径；03 步另按 doc §8 三闸（_three_gate.py）。
SEG_TOL = -0.20         # 三段 ΔSharpe 均 > -0.2
GAIN_MIN = 0.0          # 路径 A：全样本 ΔSharpe > 0
PATH_B_TOL = -0.10      # 路径 B：至少两段 > -0.1，全样本 > -0.1
MDD_WORSE_PP = 0.02     # 路径 A：MDD 恶化 ≤2pp
MDD_HALF = 0.5          # 路径 B：ΔMDD ≥ 0.5 × |MDD(基准)|（相对口径，回撤压缩 ≥50%）
EXPO_FLOOR = 0.13       # 路径 A/B 均要求平均暴露 ≥13%
# 兼容上游常量名（供 01 步口径冻结与下游引用）
SHARPE_A = GAIN_MIN
SHARPE_B = PATH_B_TOL
MDD_GAIN_PP = MDD_HALF  # 相对口径（ratio），非绝对 pp；01 步冻结键改用 mdd_half


def verdict(cand, bench):
    """AGENTS.md §11（2026-12-30 对齐 doc/_strategy_rule.md §8 闸1）：路径 A / B 任一通过。

    路径 A：三段 ΔSharpe 均 > -0.2 且 ≥2 段 > 0，全样本 ΔSharpe > 0，MDD 恶化 ≤2pp；
    路径 B：三段 ΔSharpe 均 > -0.2 且 ≥2 段 > -0.1，全样本 ΔSharpe > -0.1，
            ΔMDD ≥ 0.5 × |MDD(基准)|（相对口径）；
    两条路径均要求平均暴露 ≥13%。
    """
    dseg = [float(cand["seg"][i] - bench["seg"][i]) for i in range(3)]
    dfull = float(cand["sharpe"] - bench["sharpe"])
    dmdd = float(cand["mdd"] - bench["mdd"])
    exp = float(cand["exposure"])
    seg_ok = all(x > SEG_TOL for x in dseg)
    expo_ok = exp >= EXPO_FLOOR - 1e-9
    mdd_b = float(bench["mdd"])
    mdd_ok = dmdd >= -MDD_WORSE_PP + 1e-12
    mdd_better = dmdd >= MDD_HALF * abs(mdd_b) - 1e-12
    pass_a = bool(
        seg_ok
        and sum(1 for x in dseg if x > 0) >= 2
        and dfull > GAIN_MIN
        and mdd_ok
        and expo_ok
    )
    pass_b = bool(
        seg_ok
        and sum(1 for x in dseg if x > PATH_B_TOL) >= 2
        and dfull > PATH_B_TOL
        and mdd_better
        and expo_ok
    )
    tag = "路径A通过" if pass_a else ("路径B通过" if pass_b else "不通过")
    return tag, dseg, dfull, dmdd


if _STRATEGIES not in sys.path:
    sys.path.insert(0, _STRATEGIES)
import _exec_gate as EG  # noqa: E402  仓库唯一 7 日 FIFO 锁仓权威源（对账用）

if int(EG.MIN_HOLD_DAYS) != MIN_HOLD_DAYS or float(EG.REDEEM_FEE_7D) != REDEEM_FEE_7D:
    raise AssertionError("锁仓天数/费率与 strategies/_exec_gate.py 不一致")


def load_panel():
    """构建 31 只第三类 A 股行业主题场内基金（`_pool.CATS=(3,)`）面板。

    从旧 52 只面板截取 ETF 列（剔除第一/二类 21 条真实指数），并重算等权
    BH 日收益；费率改为「7 日内卖出 1.5%，其他免费」（单边 5bp 归零）。
    """
    p = dict(_LC.load_panel())
    p["fee"] = FEE_SIDE
    p["lock_days"] = MIN_HOLD_DAYS
    p["redeem_fee"] = REDEEM_FEE_7D
    p["caliber"] = CALIBER
    keep = list(p["etf_codes"])
    keep_set = set(keep)
    cols = [p["codes"].index(c) for c in keep]
    p["codes"] = keep
    p["etf_codes"] = keep
    p["index_codes"] = []
    p["C"] = len(keep)
    for k in ("ret", "close", "active", "prev_active"):
        p[k] = p[k][:, cols]
    p["sig"] = {k: v[:, cols] for k, v in p["sig"].items()}
    p["bh_ret"] = (
        np.nansum(np.where(p["active"], np.nan_to_num(p["ret"]), 0.0), axis=1)
        / p["C"]
    )
    p["meta"] = [m for m in p["meta"] if m["code"] in keep_set]
    for k in ("ind", "lk", "bars", "names"):
        p[k] = {c: v for c, v in p[k].items() if c in keep_set}
    p["pool_desc"] = (
        f"第三类 A 股行业主题场内基金 {len(keep)} 只（_pool.CATS="
        f"{list(p['pool'].CATS)}，含 161725 白酒基金 LOF）"
    )
    p["full_idx"] = p["idx"]      # 供 slice_panel 子窗口在全历史上先算锁仓再切片
    p["a"] = 0
    return p


def lock_matrix(w, idx, min_hold=MIN_HOLD_DAYS, fee=REDEEM_FEE_7D, ret_cost=False):
    """7 自然日 FIFO 锁仓（加仓不限、卖单顺延），返回 (D,C) 执行目标与逐日破锁费。

    `w` 为决策日目标仓位 (D,C)，`idx` 为对应日期（长度 D）。
    与 `strategies/_exec_gate.py::gate` 数学等价；`ret_cost=True` 时额外返回破锁费矩阵
    （正常路径恒 0，仅用于显式核对「7 日内卖出 1.5%」未被触发）。
    """
    s = np.clip(np.nan_to_num(np.asarray(w, dtype=float), nan=0.0), 0.0, 1.0)
    dt = pd.DatetimeIndex(idx)
    D, Cnum = s.shape
    if len(dt) != D:
        raise ValueError(f"日期长度 {len(dt)} != 信号行数 {D}")
    pen = np.zeros((D, Cnum), dtype=float)
    if min_hold <= 0:
        return (s.copy(), pen) if ret_cost else s.copy()
    out = np.zeros((D, Cnum), dtype=float)
    h_prev = np.zeros(Cnum, dtype=float)
    B = np.zeros(Cnum, dtype=float)       # 未满 min_hold 自然日的买入合计（滚动窗口）
    win = []                              # [(date, 当日买入向量), ...]
    for t in range(D):
        while win and (dt[t] - win[0][0]).days >= min_hold:
            B -= win.pop(0)[1]
        wt = s[t]
        h_t = np.maximum(wt, B)
        buy = np.maximum(0.0, h_t - h_prev)
        sell = np.maximum(0.0, h_prev - h_t)
        mature = np.maximum(0.0, h_prev - B)
        pen[t] = np.maximum(0.0, sell - mature) * fee
        B += buy
        win.append((dt[t], buy))
        out[t] = h_t
        h_prev = h_t
    out = np.where(out < 1e-12, 0.0, out)
    return (out, pen) if ret_cost else out


def slice_panel(panel, a, b):
    """取面板行区间 [a,b) 的浅拷贝视图（用于 70/30 前推样本外验证）。

    与上游 `_combo_common.slice_panel` 的区别：`sig` 保留**全历史**信号矩阵，
    使子窗口评估在 `_locked_decision` 中走「全历史先锁仓再切片」分支
    （若把 sig 也切片，长度等于窗口 D 时会误走窗口内锁仓，导致子窗口起点
    把持有不满 7 天的批次误当成可自由卖出）。
    """
    out = dict(panel)
    for k in ("ret", "close", "active", "prev_active", "bh_ret"):
        out[k] = panel[k][a:b].copy()
    out["prev_active"][0] = False
    out["sig"] = panel["sig"]                 # 保留全历史信号，勿切片
    out["idx"] = panel["idx"][a:b]
    out["dates"] = panel["dates"][a:b]
    out["D"] = b - a
    out["W"] = 0
    out["a"] = a
    return out


def unlocked_penalty(w, idx, min_hold=MIN_HOLD_DAYS, fee=REDEEM_FEE_7D):
    """对照口径：不锁仓、照卖但按 FIFO 持有期收费（与 `_exec_gate.penalty` 等价）。"""
    s = np.clip(np.nan_to_num(np.asarray(w, dtype=float), nan=0.0), 0.0, 1.0)
    dt = pd.DatetimeIndex(idx)
    D, Cnum = s.shape
    out = np.zeros((D, Cnum), dtype=float)
    if min_hold <= 0 or D == 0:
        return out
    h_prev = np.zeros(Cnum, dtype=float)
    B = np.zeros(Cnum, dtype=float)
    win = []
    for t in range(D):
        while win and (dt[t] - win[0][0]).days >= min_hold:
            B -= win.pop(0)[1]
        wt = s[t]
        need = np.maximum(0.0, h_prev - wt)
        out[t] = np.minimum(need, B) * fee    # 未满期部分按 1.5% 收费；满期部分免费
        buy = np.maximum(0.0, wt - h_prev)
        B += buy
        win.append((dt[t], buy))
        h_prev = wt
    return out


def _locked_decision(sig, panel, ret_cost=False, min_hold=None):
    """给决策信号矩阵施加 7 日 FIFO 锁仓，返回 (锁定决策仓位, 破锁费)。

    子窗口（`a` 偏移）必须先在**全历史**算完 FIFO 锁仓再切出窗口，
    否则窗口起点会把持有不满 7 天的批次误当成可自由卖出（`doc/_strategy_rule_simple.md`）。
    """
    s = np.clip(np.nan_to_num(np.asarray(sig, dtype=float), nan=0.0), 0.0, 1.0)
    if s.shape[1] != panel["C"]:
        raise ValueError(f"信号列数 {s.shape[1]} != 面板 {panel['C']}")
    hold = panel["lock_days"] if min_hold is None else int(min_hold)
    a = int(panel.get("a", 0))
    if s.shape[0] >= a + panel["D"]:
        idx_full = panel.get("full_idx", panel["idx"])
        if len(idx_full) != s.shape[0]:
            raise ValueError(f"全历史日期长度 {len(idx_full)} != 信号行数 {s.shape[0]}")
        full_h, full_pen = lock_matrix(
            s, idx_full, hold, panel["redeem_fee"], ret_cost=True
        )
        h, pen = full_h[a : a + panel["D"]], full_pen[a : a + panel["D"]]
    else:
        if s.shape[0] != panel["D"]:
            raise ValueError(f"信号矩阵形状 {s.shape} != 面板 {(panel['D'], panel['C'])}")
        h, pen = lock_matrix(s, panel["idx"], hold, panel["redeem_fee"], ret_cost=True)
    return (h, pen) if ret_cost else h


def eval_signal(sig, panel, min_hold=None):
    """锁仓口径下评估 (D,C) 决策信号矩阵 -> 组合绩效（含 §11 指标）。

    `min_hold` 仅用于锁仓天数敏感性对照；主口径恒为 7 自然日。
    """
    h_dec, pen = _locked_decision(sig, panel, ret_cost=True, min_hold=min_hold)
    W_ret, W_exec = _LC._lag_positions(h_dec, panel)
    # 费用与仓位同步滞后：决策日 pen[s] -> 收益日 s + lag（与 base.backtest 一致）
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
        W_ret * panel["ret"]
        + (1.0 - W_ret) * panel["cash"]
        - pen_ret,
        0.0,
    )
    port_ret = np.nansum(np.where(panel["prev_active"], step, 0.0), axis=1) / panel["C"]
    return _LC._stats_from_ret(panel, port_ret, exposure, turnover)


def eval_portfolio_weights(w1, panel):
    """单列组合目标仓位 (D,) 施加 7 日锁仓后评估（用于净值层组合）。"""
    return eval_signal(np.asarray(w1, dtype=float).reshape(-1, 1), {**panel, "C": 1,
        "ret": panel["ret"][:, :1], "active": panel["active"][:, :1],
        "prev_active": panel["prev_active"][:, :1]})


def backtest_code(close, sig, dates, panel, code="", warmup=None):
    """逐标的回测（与 `base.backtest` 同口径，但施加 7 日锁仓 + 免双边费）。

    返回与 `base.backtest` 同形的 (metrics, eq, trades)：metrics 含 sharpe/ann/dd/
    exposure/n；`eq` 从预热末根起算。
    """
    base = panel["base"]
    cost = panel["cost"]
    s = int(base.WARMUP if warmup is None else warmup)
    lag = int(panel["lag"])
    cl = base._arr(close)
    sig = np.asarray(sig, dtype=float).ravel()
    n = len(cl)
    h_dec, pen = lock_matrix(
        sig.reshape(-1, 1), pd.DatetimeIndex(pd.to_datetime(dates)),
        panel["lock_days"], panel["redeem_fee"], ret_cost=True,
    )
    h_dec, pen = h_dec[:, 0], pen[:, 0]
    pos = np.zeros(n, dtype=float)
    pen_ret = np.zeros(n, dtype=float)
    if n > s + lag:
        pos[s + lag :] = h_dec[s : n - lag]
        pen_ret[s + lag :] = pen[s : n - lag]
    eq = [1.0]
    for t in range(s + 1, n):
        w = pos[t - 1]
        r = cl[t] / cl[t - 1] - 1.0
        eq.append(eq[-1] * (1.0 + w * r + (1.0 - w) * cost.CASH_PER_BAR - pen_ret[t]))
    m = base._metrics(eq, [], dates=list(dates[s:]))
    m["exposure"] = float(np.mean(pos[s:n]))
    return m, eq, []


def backtest_bh(close, dates, panel):
    """买入持有对照（起始买入一次、全程不卖 → 锁仓与 1.5% 费率均无影响）。"""
    base, cost = panel["base"], panel["cost"]
    s = int(base.WARMUP)
    cl = base._arr(close)
    eq = [1.0 if t == s else cl[t] / cl[s] for t in range(s, len(cl))]
    m = base._metrics(eq, [], dates=list(dates[s:]))
    m["exposure"] = 1.0
    return m, eq


def verify_against_exec_gate(panel, n_codes=8):
    """与仓库权威 `_exec_gate.gate` 逐点核对（抽取前 n_codes 只标的）。"""
    idx = pd.DatetimeIndex(panel["dates"])
    worst = 0.0
    for j, code in enumerate(panel["codes"][:n_codes]):
        w = pd.Series(
            np.clip(np.nan_to_num(panel["sig"]["MACD"][:, j], nan=0.0), 0.0, 1.0),
            index=idx, dtype="float64",
        )
        ref = EG.gate(w, pd.Series(1.0, index=idx), min_hold=MIN_HOLD_DAYS)
        got = lock_matrix(w.to_numpy().reshape(-1, 1), idx)[:, 0]
        worst = max(worst, float(np.max(np.abs(got - ref.to_numpy(dtype=float)))))
    if worst > 1e-9:
        raise AssertionError(f"7 日锁仓与 _exec_gate.gate 最大偏差 {worst:.3g}")
    return worst
