#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V15 · 策略引擎（自包含策略逻辑 + 只读复用 v14 离线数据层）

机制（与 v14 第 5 步 `T_amt_chg+dd[geo][gate+xs1]` 逐字段等价）：
  1. 两个因子 `amt_chg`（成交额 12 月变化率）与 `dd`（距 12 月高点回撤）按第 2 步冻结
     三件套（W60 / T20 / sign=+1）逐标的换算为 0–100 温度；
  2. 几何平均融合 Q = √(T_amt_chg · T_dd)；Q̄ = 池内各标的 Q 的横截面均值；
  3. 分位闸阈值在 Q̄ 训练段（前 70%）上标定：≥ 95.9 分位清仓（0）、≥ 49.7 分位减半（0.5）、
     其余满仓（1.0）；
  4. 横截面选 Q 最低（最冷）的 1 只等权，乘以闸档得月末目标权重，其余现金；
  5. 月末再平衡、单边成本 0.10%、空仓现金 1.5%/年；Sharpe = (CAGR − 1.5%)/波动。

为避免与 v15 自己的 `rule.py` 同名冲突，v14 数据层在隔离命名空间中短暂加载后即恢复。
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

import rule

# v14 数据层导入期间会用到的裸模块名；加载完立即恢复 v15 的 sys.modules / sys.path
_V14_BARE = ("rule", "_data", "_factors", "_engine", "pool")


def load_v14() -> SimpleNamespace:  # pylint: disable=import-outside-toplevel
    """隔离加载 v14_combo 只读数据层（不联网），返回模块引用。"""
    saved_path = list(sys.path)
    saved_mods = {k: sys.modules.pop(k) for k in _V14_BARE if k in sys.modules}
    try:
        sys.path.insert(0, rule.V14_DIR)
        import rule as v14_rule            # noqa: E402
        import _data as v14_data           # noqa: E402
        import _factors as v14_factors     # noqa: E402
        import _engine as v14_engine       # noqa: E402
        import pool as v14_pool            # noqa: E402
    finally:
        for k in _V14_BARE:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path
    return SimpleNamespace(rule=v14_rule, data=v14_data, factors=v14_factors,
                           engine=v14_engine, pool=v14_pool)


def check_calib_source() -> dict:
    """fail-fast：核对 v14 第 2 步冻结三件套与 rule.FROZEN_CALIB 一致。"""
    with open(rule.CALIB_JSON, encoding="utf-8") as fh:
        pft = json.load(fh)
    for f, cfg in rule.FROZEN_CALIB.items():
        got = pft["best"].get(f)
        if got is None:
            raise RuntimeError(f"第 2 步校准源缺少 {f}")
        for k in ("sign", "win", "min_n", "calib", "win_key"):
            if got[k] != cfg[k]:
                raise RuntimeError(f"{f} 校准参数漂移：{k} rule={cfg[k]} vs pft={got[k]}")
    return pft


# ------------------------------------------------------------------ 原始因子（月度面板 -> 原始月度序列）
def raw_factor_series(res: dict[str, pd.DataFrame]) -> dict[str, dict[str, pd.Series]]:
    """仅构造本策略 2 个因子的原始月度序列，与 v14 01_factor_gate::build_series 同口径。"""
    out = {f: {} for f in rule.FACTORS}
    for c in rule.CODES:
        p = res[c]
        out["amt_chg"][c] = p["amount"].astype(float) / p["amount"].astype(float).shift(12) - 1.0
        out["dd"][c] = (p["close"].astype(float)
                        / p["close"].astype(float).rolling(12, min_periods=6).max() - 1.0)
    return out


# ------------------------------------------------------------------ 温度校准（自包含实现，与 v14 _factors 同公式）
def rolling_pct(s: pd.Series, win: int, min_n: int) -> pd.Series:
    out = pd.Series(index=s.index, dtype=float)
    v = s.to_numpy(dtype=float)
    for i in range(len(v)):
        if not np.isfinite(v[i]):
            continue
        w = v[max(0, i - win + 1): i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= min_n:
            out.iloc[i] = float((w <= v[i]).sum()) / len(w) * 100.0
    return out


def calibrate_factor(s: pd.Series, sign: float, targets: tuple[float, ...],
                     win: int, min_n: int) -> pd.Series:
    v = s.astype(float) * sign
    tg = tuple(float(x) for x in targets)
    xp_q = np.column_stack([
        v.rolling(win, min_periods=min_n).quantile(t / 100.0).to_numpy(dtype=float)
        for t in tg
    ])
    vals = v.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    fp = np.array([0.0] + list(tg) + [100.0], dtype=float)
    for i in range(len(v)):
        if not np.isfinite(vals[i]) or not np.isfinite(xp_q[i]).all():
            continue
        span = max(xp_q[i, -1] - xp_q[i, 0], 1e-9)
        xp = np.concatenate(([xp_q[i, 0] - 1.5 * span], xp_q[i], [xp_q[i, -1] + 1.5 * span]))
        if not np.isfinite(xp).all():
            continue
        for j in range(1, len(xp)):
            if xp[j] <= xp[j - 1]:
                xp[j] = xp[j - 1] + 1e-9
        out[i] = np.interp(vals[i], xp, fp)
    return pd.Series(out, index=s.index, dtype=float)


def calibrate_by(s: pd.Series, sign: float, calib: str, win: int, min_n: int) -> pd.Series:
    if calib not in rule.CALIBS:
        raise KeyError(f"未知换算公式 {calib!r}")
    targets = rule.CALIBS[calib]
    if targets is None:
        return rolling_pct(s.astype(float) * sign, win, min_n)
    return calibrate_factor(s, sign, targets, win, min_n)


def temperature(raw_series: dict[str, dict[str, pd.Series]]) -> dict[str, dict[str, pd.Series]]:
    """两因子原始月度序列 -> 0–100 统一温度（逐标的 × 逐因子，冻结三件套）。"""
    out = {}
    for f in rule.FACTORS:
        cfg = rule.FROZEN_CALIB[f]
        out[f] = {c: calibrate_by(raw_series[f][c], cfg["sign"], cfg["calib"],
                                  cfg["win"], cfg["min_n"])
                  for c in rule.CODES}
    return out


# ------------------------------------------------------------------ 策略核心：geo 融合 + 分位闸 + 最冷横截面
def geo_temp(T: dict[str, dict[str, pd.Series]]) -> dict[str, pd.DataFrame]:
    """按标的池返回 Q = √(T_amt_chg · T_dd) 的月度面板。"""
    out = {}
    for c in rule.CODES:
        a = T["amt_chg"][c].astype(float)
        d = T["dd"][c].astype(float)
        q = np.sqrt(np.clip(a.to_numpy(dtype=float), 1e-9, None)
                    * np.clip(d.to_numpy(dtype=float), 1e-9, None))
        out[c] = pd.Series(q, index=a.index, name=c)
    return out


def qgate_thr(xbar: pd.Series) -> tuple[float, float]:
    """训练段（前 70%）Q̄ 分布的清仓 / 减半阈值。"""
    tr = xbar.iloc[:max(1, int(round(len(xbar) * rule.GATE_TRAIN_FRAC)))]
    return (float(tr.quantile(1.0 - rule.GATE_CLEAR_FRAC)),
            float(tr.quantile(max(0.0, 1.0 - rule.GATE_CLEAR_FRAC - rule.GATE_HALF_FRAC))))


def gate_arr(xbar: pd.Series, c_thr: float, h_thr: float) -> np.ndarray:
    v = xbar.to_numpy(dtype=float)
    return np.where(v >= c_thr, rule.GATE_LEVELS[2],
                    np.where(v >= h_thr, rule.GATE_LEVELS[1], rule.GATE_LEVELS[0]))


def xs_arr(Q: pd.DataFrame, k: int = rule.XS_K) -> np.ndarray:
    """横截面选温度最低（最冷）的 k 只等权。"""
    arr = Q.to_numpy(dtype=float)
    W = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        idx = np.where(np.isfinite(arr[i]))[0]
        if len(idx):
            pick = idx[np.argsort(arr[i, idx])[:k]]
            W[i, pick] = 1.0 / len(pick)
    return W


def weights_df(Q: pd.DataFrame, thr: tuple[float, float] | None = None) -> pd.DataFrame:
    """完整目标权重面板（含闸档、阈值、选中标的的诊断信息挂在 attrs）。"""
    xbar = Q.mean(axis=1)
    c_thr, h_thr = thr if thr is not None else qgate_thr(xbar)
    g = gate_arr(xbar, c_thr, h_thr)
    W = xs_arr(Q, rule.XS_K) * g[:, None]
    df = pd.DataFrame(W, index=Q.index, columns=Q.columns)
    df.attrs.update(c_thr=c_thr, h_thr=h_thr, gate=g, xbar=xbar)
    return df


def coef_of(Q: pd.DataFrame) -> np.ndarray:
    return weights_df(Q).to_numpy(dtype=float)


# ------------------------------------------------------------------ 回测（与 v14 同口径）
def target_weights(Q: pd.DataFrame) -> pd.DataFrame:
    return weights_df(Q)


def simulate(Rdf: pd.DataFrame, coef: np.ndarray) -> pd.Series:
    idx = Rdf.index
    n = len(idx)
    if n < 2:
        s = pd.Series([1.0] * n, index=idx)
        s.attrs.update(turnover=np.nan, exposure=np.nan)
        return s
    Rm = Rdf.to_numpy(dtype=float)
    W = pd.DataFrame(coef, index=idx, columns=Rdf.columns).reindex(
        columns=Rdf.columns).fillna(0.0).to_numpy(dtype=float)
    r = Rm[1:] / Rm[:-1] - 1.0
    w_prev = np.zeros(Rdf.shape[1])
    eq, eqs, tos, exps = 1.0, [1.0], [], []
    for i in range(n - 1):
        w = W[i]
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - rule.COST * to) * (1.0 + float(np.dot(w, r[i]))
                                        + cash_w * rule.CASH_Y / 12.0)
        w_prev = w
        eqs.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(eqs, index=idx)
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def perf(s: pd.Series, cash_y: float = rule.CASH_Y) -> dict:
    r = s.pct_change().dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    vol = float(r.std() * np.sqrt(12))
    mdd = float((s / s.cummax() - 1.0).min())
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=(cagr - cash_y) / vol if vol else np.nan,
                total=(s.iloc[-1] / s.iloc[0] - 1.0) * 100, years=years,
                win=float((r > 0).mean() * 100), worst=float(r.min() * 100),
                best=float(r.max() * 100), n=len(r),
                turnover=getattr(s, "attrs", {}).get("turnover"),
                exposure=getattr(s, "attrs", {}).get("exposure"))


def bench_ew_bh(Rdf: pd.DataFrame) -> pd.Series:
    return Rdf.div(Rdf.iloc[0]).mean(axis=1)


def seg_bounds(n: int):
    a = int(round(n * rule.SEG_SPLIT[0]))
    b = int(round(n * (rule.SEG_SPLIT[0] + rule.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def eval_sample(Rdf: pd.DataFrame, coef: np.ndarray) -> dict:
    """单样本回测 + §11 路径 A/B + 同平均仓位恒定基准择时差（与 v14 eval_coef 一致）。"""
    bp = perf(bench_ew_bh(Rdf), cash_y=rule.CASH_Y)
    p = perf(simulate(Rdf, coef), cash_y=rule.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in seg_bounds(len(Rdf)):
        if b - a < 3:
            seg_ds.append(np.nan)
            continue
        sp = perf(simulate(Rdf.iloc[a:b], coef[a:b]), cash_y=rule.CASH_Y)
        sbp = perf(bench_ew_bh(Rdf.iloc[a:b]), cash_y=rule.CASH_Y)
        seg_ds.append(sp["sharpe"] - sbp["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= rule.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds) and ds > rule.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - rule.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds) and ds > -0.1
                and p["mdd"] > bp["mdd"] + rule.PATH_B_MDD_GAIN_PP and expo)
    e = p["exposure"] or 0.0
    w_const = np.full((len(Rdf), Rdf.shape[1]), e / float(Rdf.shape[1]))
    cp = perf(simulate(Rdf, w_const), cash_y=rule.CASH_Y)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"],
                d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
                timing=ds - (cp["sharpe"] - bp["sharpe"]),
                bench_cagr=bp["cagr"], bench_mdd=bp["mdd"], bench_sharpe=bp["sharpe"],
                const_sharpe=cp["sharpe"], const_mdd=cp["mdd"],
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def agg_of(recs: list[dict]) -> dict:
    return dict(
        excess_cagr=float(np.mean([x["excess_cagr"] for x in recs])),
        d_sharpe=float(np.mean([x["d_sharpe"] for x in recs])),
        mdd_gain=float(np.mean([x["mdd_gain"] for x in recs])),
        exposure=float(np.mean([x["exposure"] or 0.0 for x in recs])),
        turnover=float(np.mean([x["turnover"] or 0.0 for x in recs])),
        cagr=float(np.mean([x["cagr"] for x in recs])),
        mdd=float(np.mean([x["mdd"] for x in recs])),
        timing=float(np.mean([x["timing"] for x in recs])),
        n_valid=sum(1 for x in recs if x["valid"]),
        paths="/".join(x["path"] or "—" for x in recs),
    )


# ------------------------------------------------------------------ 样本构造
def load_context(asof: str | None = None) -> dict:
    """读离线缓存 -> {raw, res, T, Q, asof}；不联网。asof 用于锁定历史复核快照。"""
    check_calib_source()
    v14 = load_v14()
    raw = v14.data.load(refresh=False, asof=asof)
    res = v14.factors.compute(raw)          # 含 score_panel 的 temp 列，供 v14 synthetic_tr 复用
    T = temperature(raw_factor_series(res))
    Q = geo_temp(T)
    return dict(raw=raw, res=res, T=T, Q=Q, asof=raw["asof"], v14=v14)


def build_samples(ctx: dict | None = None, max_end: str | None = None) -> dict[str, dict]:
    """按 v14 三样本口径构造共同窗（两因子温度与收益序列交集）；max_end 可锁定历史复核终点。"""
    ctx = ctx or load_context()
    v14, raw, res, T, Q = ctx["v14"], ctx["raw"], ctx["res"], ctx["T"], ctx["Q"]
    samples = {}
    for name, codes, knd, _desc in rule.SAMPLES:
        Rdf = (v14.engine.synthetic_tr(res, codes) if knd == "synth"
               else v14.engine.fund_nav(codes))
        common = Rdf.dropna(how="any").index
        for f in rule.FACTORS:
            for c in codes:
                common = common.intersection(T[f][c].dropna().index)
        common = common.sort_values()
        if max_end is not None:
            common = common[common <= pd.Timestamp(max_end)]
        Qdf = pd.DataFrame({c: Q[c].reindex(common) for c in codes}, index=common)
        samples[name] = dict(name=name, codes=codes, kind=knd,
                             R=Rdf.loc[common], Q=Qdf,
                             coef=coef_of(Qdf),
                             start=str(common[0].date()), end=str(common[-1].date()),
                             n=len(common))
    return samples
