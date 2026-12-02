# -*- coding: utf-8 -*-
"""V7 · 风险预算引擎：ERC（等风险贡献）+ 硬约束 + 风险贡献分解。

三类风险资产（债腿内部）：利率 / 信用 / 转债。现金腿 10pp 单独定额，不参与。
月频：月末最后交易日用**过去 60 个交易日**的收缩协方差解 ERC，T+1 承担。
"""
import math
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import rule  # noqa: E402
import data  # noqa: E402

CFG = rule.CFG
BLOCKS = rule.BLOCKS
LEGS = rule.CFG["legs"]


# ---------------------------------------------------------------- 收益与协方差
def rate_leg_codes():
    """利率腿由 ``CFG["rate_mix"]`` 的全部标的合成（2026-11-30 起为 003376 40% + 002864 60%）。"""
    return list(CFG["rate_mix"])


def block_returns(navs, index=None, inner=None):
    """-> DataFrame(index=日期, columns=[rate, credit, conv]) 的**债腿内部**日收益。

    利率腿 = Σ ``rate_mix`` 权重 × 对应标的日收益（固定权重，日频再平衡近似）。
    2026-11-30 起：0.40×003376（7-10 国开）+ 0.60×002864（短债），中端 001512 权重 0
    （口径②，见 research/rate_split/_rate_split.md）。

    ``inner`` 给出时（档位层开启）利率腿按**逐日内部配比**合成（DataFrame，列=利率腿标的），
    用于风险贡献读数；不传则保持固定 ``rate_mix``，与历史口径逐字一致。
    """
    if inner is None:
        need = rate_leg_codes() + [CFG["credit_leg"], CFG["conv_leg"]]
    else:
        need = list(dict.fromkeys(list(inner.columns)
                                  + [CFG["credit_leg"], CFG["conv_leg"]]))
    px = pd.concat({c: navs[c] for c in need}, axis=1, join="inner").dropna()
    if index is not None:
        px = px.reindex(pd.DatetimeIndex(index).union(px.index)).ffill().reindex(index).dropna()
    r = px.pct_change().dropna()
    if inner is None:
        m = CFG["rate_mix"]
        rate = sum(r[c] * w for c, w in m.items())
    else:
        w_in = inner.reindex(r.index).ffill().reindex(r.index)
        rate = (r[list(inner.columns)] * w_in).sum(axis=1)
    return pd.DataFrame({
        "rate": rate,
        "credit": r[CFG["credit_leg"]],
        "conv": r[CFG["conv_leg"]],
    }, index=r.index)


def cov_est(rets, shrink=None):
    """年化协方差 + 向对角收缩（δ 默认 0.30）。"""
    d = CFG["erc"]["shrink"] if shrink is None else shrink
    cov = rets.cov().values * 252.0
    diag = np.diag(np.diag(cov))
    return (1 - d) * cov + d * diag


def erc_weights(cov, target=None, iters=None, damp=None, tol=None):
    """等风险贡献解（不动点迭代，无外部依赖）。

    约束在 ``project`` 里另行施加 —— 这里解的是**无约束** ERC，再投影到可行域，
    投影后风险贡献不再精确相等（这是约束的代价，报告里会显示实际贡献）。
    """
    e = CFG["erc"]
    iters = e["iters"] if iters is None else iters
    damp = e["damp"] if damp is None else damp
    tol = e["tol"] if tol is None else tol
    n = cov.shape[0]
    tgt = np.full(n, 1.0 / n) if target is None else np.asarray(target, float)
    tgt = tgt / tgt.sum()
    var = np.maximum(np.diag(cov), 1e-12)
    w = (1.0 / np.sqrt(var))
    w = w / w.sum()
    rc = np.full(n, 1.0 / n)
    for _ in range(int(iters)):
        sw = cov @ w
        port = float(w @ sw)
        rc = w * sw / max(port, 1e-18)
        w = w * np.power(np.maximum(tgt, 1e-9) / np.maximum(rc, 1e-9), damp)
        w = np.maximum(w, 1e-8)
        w = w / w.sum()
        if np.max(np.abs(rc - tgt)) < tol:
            break
    return w


def project(w, caps=None, floors=None):
    """把权重投影到 [floors, caps] ∩ {Σw=1}（按剩余容量比例分配缺口）。"""
    lo = np.array([CFG["floors"][b] for b in BLOCKS], float) if floors is None else np.asarray(floors, float)
    hi = np.array([CFG["caps"][b] for b in BLOCKS], float) if caps is None else np.asarray(caps, float)
    w = np.clip(np.asarray(w, float), lo, hi)
    for _ in range(200):
        w = np.clip(w, lo, hi)
        gap = 1.0 - w.sum()
        if abs(gap) < 1e-12:
            break
        room = np.clip((hi - w) if gap > 0 else (w - lo), 0.0, None)
        tot = room.sum()
        if tot < 1e-12:
            break
        w = w + gap * room / tot
    w = np.clip(w, lo, hi)
    gap = 1.0 - w.sum()
    if abs(gap) > 1e-9:                     # 兜底：全部余量压给有空间的那一格
        room = np.clip((hi - w) if gap > 0 else (w - lo), 0.0, None)
        i = int(np.argmax(room))
        w[i] += gap
    return np.clip(w, lo, hi)


def risk_contrib(w, cov):
    """-> (rc_share, port_vol)。rc_share 之和为 1，>1/n 表示「这一类在偷风险」。"""
    w = np.asarray(w, float)
    sw = cov @ w
    port = float(w @ sw)
    if port <= 0:
        return np.full(len(w), 1.0 / len(w)), 0.0
    return w * sw / port, math.sqrt(port)


# ---------------------------------------------------------------- 三层可选覆盖（默认全关）
# 2026-12-01 用户要求：把「门槛 / 档位 / 波动」做成 v7 的开关项，默认 关/关/关。
# 三关时 ``build_target`` 必须退化成「block 权重 × 固定 rate_mix」，与旧 ``backtest`` 逐字一致；
# 这条由 ``backtest.py`` 的「三关」行与历史读数比对来守（+3.57% / 2.33 / −1.36%）。
RATE_INNER = ("003376", "001512", "002864")     # 利率腿内部三档


def active_switches():
    """-> dict(档位 / 波动 / 门槛 三个布尔)，来源是 ``rule.CFG`` 的三段配置。"""
    return {
        "rate_band": bool(CFG["rate_band"]["on"]),
        "vol_target": bool(CFG["vol_target"]["enabled"]),
        "trend_gate": bool(CFG["trend_gate"]["on"]),
    }


def band_state(y, lo=None, hi=None):
    """10Y 收益率 -> HIGH / MID / LOW（三区直接映射，v9 默认口径，无记忆状态机）。"""
    rb = CFG["rate_band"]
    lo = rb["low"] if lo is None else lo
    hi = rb["high"] if hi is None else hi
    st = pd.Series("MID", index=y.index, dtype=object)
    st[y > hi] = "HIGH"
    st[y < lo] = "LOW"
    return st


def rate_inner(idx, y10=None, on=None):
    """利率腿内部配比 -> DataFrame(index=idx, columns=RATE_INNER)，行和 = 1。

    档位关（默认）时就是 ``rate_mix``（40% 长 + 60% 短，中端 0），
    开时按 10Y 落在哪区取 ``CFG["rate_band"]["weights"]`` 的那一档。
    """
    on = CFG["rate_band"]["on"] if on is None else on
    out = pd.DataFrame(0.0, index=pd.DatetimeIndex(idx), columns=list(RATE_INNER))
    if not on:
        for c, w in CFG["rate_mix"].items():
            out[c] = float(w)
        return out
    y = data.load_yield() if y10 is None else y10
    y = y.reindex(y.index.union(out.index)).ffill().reindex(out.index)
    st = band_state(y)
    for k, m in CFG["rate_band"]["weights"].items():
        msk = (st == k).to_numpy()
        for c, w in m.items():
            out.loc[msk, c] = float(w)
    return out


def leg_rets(navs, index):
    """标的层面日收益（5 只债腿，对齐到 ``index``；缺日用 ffill，不缩短窗口）。"""
    idx = pd.DatetimeIndex(index)
    cols = {}
    for c in LEGS:
        if c not in navs:
            continue
        s = pd.Series(navs[c], dtype=float).dropna().sort_index()
        s = s.reindex(s.index.union(idx)).ffill().reindex(idx)
        cols[c] = s.pct_change().fillna(0.0)
    return pd.DataFrame(cols, index=idx).reindex(columns=LEGS).fillna(0.0)


def trend_gate_state(nav, mom_win=None, hold=None, index=None):
    """长端日频趋势闸门（v8 原样）-> Series(int)：1 持有、0 离场。

    动量转负立即离场；转正且**离场已满** ``min_hold`` 个交易日才回场；
    回场后不足 ``min_hold`` 日时动量转负也不卖（双向最短持有，躲 7 日内 1.50% 赎回费档）。
    """
    g = CFG["trend_gate"]
    win = int(g["mom_win"] if mom_win is None else mom_win)
    hold = int(g["min_hold"] if hold is None else hold)
    s = pd.Series(nav, dtype=float).dropna().sort_index()
    if index is not None:
        idx = pd.DatetimeIndex(index)
        s = s.reindex(s.index.union(idx)).ffill().reindex(idx)
    vals = np.ones(len(s), dtype=int)
    if len(s) <= win + 1:
        return pd.Series(vals, index=s.index, dtype=int)
    mom = (s / s.shift(win) - 1.0).to_numpy()
    cur, entered, exited = 1, 0, 0
    for i in range(len(s)):
        if i <= win or not np.isfinite(mom[i]):
            vals[i] = cur
            continue
        if cur == 1:
            if mom[i] < 0 and (i - entered) >= hold:
                cur, exited = 0, i
        elif mom[i] > 0 and (i - exited) >= hold:
            cur, entered = 1, i
        vals[i] = cur
    return pd.Series(vals, index=s.index, dtype=int)


def redeem_rate(days, ladder=None):
    """A 类赎回费：按持有**自然日**取阶梯（<7 日 1.50% / 7~30 日 0.50% / ...）。"""
    lad = CFG["trend_gate"]["redeem_ladder"] if ladder is None else ladder
    for lim, pct in lad:
        if days < int(lim):
            return float(pct) / 100.0
    return 0.0


def hold_days(index, pos):
    """每行的「连续持有自然日数」（``pos`` 为 False 处为 0）。"""
    out = np.zeros(len(index), dtype=int)
    entry = None
    for i, (d, p) in enumerate(zip(index, pos)):
        if not p:
            entry = None
            continue
        if entry is None:
            entry = pd.Timestamp(d)
        out[i] = (pd.Timestamp(d) - entry).days + 1
    return out


def apply_gate(W, navs, index=None):
    """门槛层：长端动量转负 -> 该腿权重整块移到 ``CFG["trend_gate"]["to"]``。"""
    g = CFG["trend_gate"]
    leg, to = g["leg"], g["to"]
    st = trend_gate_state(navs[leg], index=W.index if index is None else index)
    st = st.reindex(W.index).ffill().fillna(1).astype(int)
    W2 = W.copy()
    if to not in W2.columns:
        W2[to] = 0.0
    moved = W2[leg] * (1 - st)
    W2[leg] = W2[leg] * st
    W2[to] = W2[to] + moved
    return W2, st


def apply_vol_target(W, rets, return_scale=False):
    """波动层：``scale = clip(target / 60 日已实现波动, 0.40, 1.00)``，月末算、剩余给 ``to``。"""
    cfg = CFG["vol_target"]
    w_prev = W.reindex(columns=LEGS).fillna(0.0).shift(1).fillna(0.0)
    port = (rets.reindex(columns=LEGS) * w_prev).sum(axis=1)
    vol = port.rolling(int(cfg["lookback"])).std() * np.sqrt(252.0)
    raw = (float(cfg["target"]) / vol).clip(float(cfg["min_scale"]), float(cfg["max_scale"]))
    reb = rule.is_rebalance(W.index).to_numpy()
    cur, held = 1.0, np.ones(len(W))
    for i in range(len(W)):
        if reb[i] and np.isfinite(raw.iloc[i]):
            v = float(raw.iloc[i])
            if abs(v - cur) >= float(cfg["min_change"]):
                cur = v
        held[i] = cur
    sc = pd.Series(held, index=W.index)
    W2 = W.mul(sc, axis=0)
    to = cfg["to"]
    W2[to] = W2[to] + (1.0 - W2.sum(axis=1))
    return (W2, sc) if return_scale else W2


def build_target(navs, switches=None, y10=None, constrained=True, return_diag=False):
    """-> DataFrame(index, columns=LEGS) 的**债腿内部**日频目标权重（行和 = 1）。

    串联顺序固定：ERC 门派解 → 利率腿内部（档位）→ 波动缩放 → 长期闸门。
    三关全关时与旧 ``build_weights`` 展开完全等价（``rate`` 列 × ``rate_mix``），
    这是默认口径不被改动的保证。
    """
    sw = active_switches() if switches is None else switches
    block = block_returns(navs)
    idx = block.index
    w_block = build_weights(block, constrained=constrained).reindex(idx).ffill()
    inner = rate_inner(idx, y10=y10, on=sw["rate_band"])
    W = pd.DataFrame(0.0, index=idx, columns=LEGS)
    for c in inner.columns:
        W[c] = w_block["rate"] * inner[c]
    W[CFG["credit_leg"]] = w_block["credit"]
    W[CFG["conv_leg"]] = w_block["conv"]
    diag = {"scale": pd.Series(1.0, index=idx), "gate": pd.Series(1, index=idx)}
    if sw["vol_target"]:
        W, diag["scale"] = apply_vol_target(W, leg_rets(navs, idx), return_scale=True)
    if sw["trend_gate"]:
        W, diag["gate"] = apply_gate(W, navs, idx)
    return (W, diag) if return_diag else W


def aggregate_block(W):
    """标的权重 -> 门派权重（rate 为利率腿三只之和），用于卡片/风险贡献读数。"""
    out = pd.DataFrame(0.0, index=W.index, columns=BLOCKS)
    out["rate"] = W[[c for c in RATE_INNER if c in W.columns]].sum(axis=1)
    for k, c in (("credit", CFG["credit_leg"]), ("conv", CFG["conv_leg"])):
        out[k] = W[c] if c in W.columns else 0.0
    return out


# ---------------------------------------------------------------- 权重序列
def _solve(rets_hist, constrained=True):
    cov = cov_est(rets_hist)
    w = erc_weights(cov)
    if constrained:
        w = project(w)
    return np.asarray(w, float), cov


def build_weights(rets, constrained=True, hysteresis_pp=None, min_obs=None):
    """月末解 ERC -> 下一交易日生效。-> DataFrame(index=交易日, columns=BLOCKS)。"""
    e = CFG["erc"]
    min_obs = e["min_obs"] if min_obs is None else min_obs
    thr = (CFG["hysteresis_pp"] if hysteresis_pp is None else hysteresis_pp) / 100.0
    idx = rets.index
    reb = rule.is_rebalance(idx).values
    rows = pd.DataFrame(np.nan, index=idx, columns=BLOCKS, dtype=float)
    cur = None
    for i, d in enumerate(idx):
        if not reb[i] or i + 1 < min_obs:
            continue
        w, _ = _solve(rets.iloc[max(0, i + 1 - int(e["window"])):i + 1], constrained)
        if cur is not None and float(np.max(np.abs(w - cur))) < thr:
            w = cur
        cur = w
        rows.loc[d] = w
    if cur is None:                       # 历史不够：给一个保守起点（v0 口径）
        rows.iloc[0] = [0.85, 0.15, 0.0]
    return rows.ffill().bfill()


# ---------------------------------------------------------------- 当日决策
def evaluate(navs, asof=None):
    sw = active_switches()
    need = rate_leg_codes() + [CFG["credit_leg"], CFG["conv_leg"]]
    if sw["rate_band"]:
        need = list(dict.fromkeys(need + list(RATE_INNER)))
    for c in need:
        if c not in navs:
            raise KeyError(f"缺腿净值 {c}")

    W_leg, diag = build_target(navs, sw, return_diag=True)   # 标的层面（含三层覆盖）
    idx = W_leg.index
    w_series = aggregate_block(W_leg)        # 门派层面（rate = 利率腿三只之和）
    held = w_series.iloc[-1].values.astype(float)
    # 上期权重：月末日 = 上月已执行的那组；月中 = 与 held 相同
    prev = w_series.iloc[-2].values.astype(float) if len(w_series) > 1 else held.copy()
    inner_all = rate_inner(idx, on=sw["rate_band"])
    rets = block_returns(navs, idx, inner=inner_all if sw["rate_band"] else None)
    win = int(CFG["erc"]["window"])
    target, cov = _solve(rets.iloc[-win:])

    # 目标也要过**同一组覆盖层**：否则「当前→目标」的偏差会把缩放/闸门层混进来，
    # 卡片上看起来像"该加仓"，实际只是波动层在压敞口。
    tgt_leg = pd.Series(0.0, index=LEGS)
    for i, b in enumerate(BLOCKS):
        if b == "rate":
            for c in RATE_INNER:
                tgt_leg[c] = float(target[i]) * float(inner_all[c].iloc[-1])
        elif b == "credit":
            tgt_leg[CFG["credit_leg"]] = float(target[i])
        else:
            tgt_leg[CFG["conv_leg"]] = float(target[i])
    if sw["vol_target"]:
        sc_now = float(diag["scale"].iloc[-1])
        tgt_leg = tgt_leg * sc_now
        to = CFG["vol_target"]["to"]
        tgt_leg[to] = float(tgt_leg[to]) + (1.0 - float(tgt_leg.sum()))
    if sw["trend_gate"]:
        st_now = int(diag["gate"].iloc[-1])
        leg = CFG["trend_gate"]["leg"]
        to = CFG["trend_gate"]["to"]
        moved = float(tgt_leg[leg]) * (1 - st_now)
        tgt_leg[leg] = float(tgt_leg[leg]) * st_now
        tgt_leg[to] = float(tgt_leg[to]) + moved
    target = np.array([float(tgt_leg[list(RATE_INNER)].sum()),
                       float(tgt_leg[CFG["credit_leg"]]),
                       float(tgt_leg[CFG["conv_leg"]])], dtype=float)

    rc_held, vol = risk_contrib(held, cov)
    rc_tgt, _ = risk_contrib(target, cov)
    bp = CFG["sleeve_bond_pp"]
    # 滞后带按**债腿内部权重**计（1.5% = 总资产 0.45pp），与 build_weights 同一把尺子；
    # 2026-12-01 修：原先用 target-vs-held（held 已含当日新解，恒等 → moved 永远 False）
    thr = CFG["hysteresis_pp"] / 100.0
    is_reb = bool(rule.is_rebalance(rets.index).iloc[-1])
    moved = is_reb and float(np.max(np.abs(held - prev))) >= thr
    d_risk = float((held[1] + held[2]) - (prev[1] + prev[2]))

    rows = []
    leg_label = dict(rule.BLOCK_LEG)
    if sw["rate_band"]:
        inner_now = inner_all.iloc[-1]
        leg_label["rate"] = " + ".join(f"{c}×{float(inner_now[c]) * 100:.0f}%"
                                       for c in RATE_INNER if float(inner_now[c]) > 1e-9)
    for i, b in enumerate(BLOCKS):
        note = f"目标 {target[i] * 100:.1f}% · 风险贡献 {rc_held[i] * 100:.1f}%"
        if b == "rate" and sw["trend_gate"]:
            note += " · ⛔ 长端闸门离场" if float(W_leg["003376"].iloc[-1]) <= 1e-9 \
                else " · ✅ 长端闸门持有"
        rows.append(dict(code=leg_label[b], name=rule.BLOCK_LEGNAME[b], short=rule.BLOCK_NAME[b],
                         theme="门派", role=rule.BLOCK_NAME[b], nav=None, r=None,
                         pp=round(held[i] * bp, 2), act="hold" if held[i] > 0 else "none",
                         label=f"{held[i] * bp:.1f}pp", note=note))
    for c, frac in CFG["cash"].items():
        rows.append(dict(code=c, name=rule.NAMES[c], short=rule.NAMES[c], theme="现金腿",
                         role="现金腿", nav=None, r=None,
                         pp=round(frac * CFG["sleeve_cash_pp"], 2), act="hold",
                         label=f"{frac * CFG['sleeve_cash_pp']:.1f}pp", note="固定 10pp，不进 ERC"))

    return dict(
        as_of=asof or str(rets.index[-1].date()),
        vol=round(vol * 100, 2),
        switches=sw,
        held={b: round(float(held[i]) * bp, 2) for i, b in enumerate(BLOCKS)},
        target={b: round(float(target[i]) * bp, 2) for i, b in enumerate(BLOCKS)},
        leg_held={c: round(float(W_leg[c].iloc[-1]) * bp, 2) for c in LEGS},
        rc_held={b: round(float(rc_held[i]) * 100, 1) for i, b in enumerate(BLOCKS)},
        rc_target={b: round(float(rc_tgt[i]) * 100, 1) for i, b in enumerate(BLOCKS)},
        weights_held={b: round(float(held[i]), 4) for i, b in enumerate(BLOCKS)},
        weights_target={b: round(float(target[i]), 4) for i, b in enumerate(BLOCKS)},
        cash_pp=CFG["sleeve_cash_pp"],
        bond_pp=bp,
        signal=dict(is_rebalance=is_reb, moved=bool(moved),
                    # 「买/卖」按**风险资产（信用+转债）净变化**定方向：利率端是资金池，
                    # 信用/转债加仓 = 买，减仓 = 卖（与 v1 的 buy/sell/hold 词表一致）
                    act=("hold" if not moved else ("buy" if d_risk > 0 else "sell")),
                    moved_pp={b: round(float(held[i] - prev[i]) * bp, 2) for i, b in enumerate(BLOCKS)},
                    diff_pp={b: round(float(target[i] - held[i]) * bp, 2) for i, b in enumerate(BLOCKS)},
                    next_rebalance=(f"{rets.index[-1]:%Y-%m-%d}（月末信号日，T+1 承担）"
                                    if is_reb else
                                    "下月最后一个交易日（月末算、T+1 承担）")),
        rows=rows,
    )


# ---------------------------------------------------------------- 回测
def _fixed_target(weights, idx):
    """固定权重 -> 标的层面（dict 可按 block 或标的代码给；list 按 LEGS 顺序）。"""
    W = pd.DataFrame(0.0, index=pd.DatetimeIndex(idx), columns=LEGS)
    if isinstance(weights, dict) and set(weights) <= set(BLOCKS):
        for c, w in CFG["rate_mix"].items():
            W[c] = float(weights.get("rate", 0.0)) * float(w)
        W[CFG["credit_leg"]] = float(weights.get("credit", 0.0))
        W[CFG["conv_leg"]] = float(weights.get("conv", 0.0))
    elif isinstance(weights, dict):
        for c, w in weights.items():
            if c in W.columns:
                W[c] = float(w)
    else:
        wv = np.asarray(weights, float)
        if len(wv) == len(BLOCKS):           # 与 BLOCKS 同长的 list（逆波动等）按 block 语义
            for i, b in enumerate(BLOCKS):
                if b == "rate":
                    for c, w in CFG["rate_mix"].items():
                        W[c] = float(wv[i]) * float(w)
                elif b == "credit":
                    W[CFG["credit_leg"]] = float(wv[i])
                else:
                    W[CFG["conv_leg"]] = float(wv[i])
        else:
            W.iloc[:, :] = wv
    s = W.sum(axis=1).replace(0.0, np.nan)
    return W.div(s, axis=0).fillna(0.0)


def backtest(navs, start=None, fee_side=None, constrained=True, weights=None,
             switches=None, gate_real_fee=True):
    """回测 -> dict(ret, w, w_leg, switches(换手次数), turn, sw, gate)。

    ``switches`` 三层开关（None = 读 ``rule.CFG``，默认全关）；``weights`` 给定时走固定权重
    基准，**不套三层**（基准要的是「全程持有」对照），返回的 ``sw`` 也标成全关。

    ``gate_real_fee``：门槛开时 ``003376`` 的买卖按 A 类**真实赎回阶梯 + 申购费**计，
    并从统一 ``fee_side`` 里扣掉该腿的近似部分，避免一笔卖出收两次费。
    v8 §2.5 的教训：日频闸门按 10bp 统一近似会**系统性低估**成本，费前夏普不可引用。
    """
    sw = active_switches() if switches is None else dict(switches)
    fee = CFG["fee_side"] if fee_side is None else fee_side
    block = block_returns(navs)
    idx = block.index

    if weights is None:
        W = build_target(navs, sw, constrained=constrained)
        rets = leg_rets(navs, W.index)
    else:
        W = _fixed_target(weights, idx)
        rets = leg_rets(navs, idx)
        sw = {"rate_band": False, "vol_target": False, "trend_gate": False}

    W = W.reindex(columns=LEGS).shift(1).ffill().bfill()
    rets = rets.reindex(columns=LEGS).fillna(0.0)
    gross = (W.values * rets.values).sum(axis=1)
    turn = np.abs(np.diff(W.values, axis=0)).sum(axis=1)
    cost = np.concatenate([[0.0], turn * fee])

    gate = None
    if sw["trend_gate"] and weights is None and gate_real_fee and fee > 0:
        leg = CFG["trend_gate"]["leg"]
        wl = W[leg].to_numpy(dtype=float)
        dw = np.diff(wl, prepend=wl[0])
        hold = hold_days(W.index, wl > 1e-12)
        hold_prev = np.concatenate([[0], hold[:-1]])
        sell = np.clip(-dw, 0.0, None)
        buy = np.clip(dw, 0.0, None)
        rf = np.array([redeem_rate(int(h)) for h in hold_prev])
        bf = float(CFG["trend_gate"]["buy_fee_pct"]) / 100.0
        real = sell * rf + buy * bf
        # 对齐：dw[i] 是 i 日收盘调仓，费用与 cost 同源（i+1 扣），必须一起 shift
        gate_paid = np.concatenate([[0.0], dw[:-1]])
        real_paid = np.concatenate([[0.0], real[:-1]])
        cost = cost - np.abs(gate_paid) * fee + real_paid
        gate = dict(redeem=round(float((sell * rf).sum()) * 100, 2),
                    buy=round(float((buy * bf).sum()) * 100, 2),
                    off_share=round(float((wl <= 1e-12).mean()) * 100, 1),
                    sells=int((sell > 1e-12).sum()),
                    hold_min=int(hold_prev[sell > 1e-12].min())
                    if (sell > 1e-12).any() else 0)

    net = pd.Series(gross - cost, index=idx)
    if start:
        keep = net.index >= pd.Timestamp(start)
        net, W = net[keep], W[keep]
    turn_s = pd.Series(np.concatenate([[0.0], turn]), index=idx)
    return dict(ret=net, switches=int((turn_s.reindex(net.index) > 1e-9).sum()),
                turn=float(turn_s.reindex(net.index).sum()),
                w=aggregate_block(W).reindex(net.index),
                w_leg=W.reindex(net.index), sw=sw, gate=gate)


def metrics(ret, rf=None):
    rf = CFG["rf_annual"] if rf is None else rf
    if len(ret) < 2:
        return dict(years=0.0, cagr=0.0, vol=0.0, sharpe=0.0, mdd=0.0, worst_year=0.0, total=0.0)
    nav = (1 + ret).cumprod()
    years = (ret.index[-1] - ret.index[0]).days / 365.25
    cagr = float(nav.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0
    vol = float(ret.std() * math.sqrt(252))
    mdd = float((nav / nav.cummax() - 1).min())
    yearly = ret.groupby(ret.index.year).apply(lambda x: (1 + x).prod() - 1)
    return dict(years=round(years, 2), cagr=round(cagr * 100, 2), vol=round(vol * 100, 2),
                sharpe=round((cagr - rf) / vol, 2) if vol > 1e-9 else 0.0,
                mdd=round(mdd * 100, 2),
                worst_year=round(float(yearly.min()) * 100, 2) if len(yearly) else 0.0,
                total=round(float(nav.iloc[-1] - 1) * 100, 2))
