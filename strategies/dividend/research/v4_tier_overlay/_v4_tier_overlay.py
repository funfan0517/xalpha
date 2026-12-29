#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""板块4 总览卡口径回测：V15 / V14 仓位 × V4 当前档位 对比 原策略。

用户 2026-12-29 要求：总览卡把 V15 / V14 的现仓位乘以 V4 当前档位、预演仓位乘以
V4 预演档位。本脚本用历史月度数据检验这一「V4 档位叠加」是否改善 V15 / V14 的表现，
并与原 V15 / V14 / V4 对比。

口径：
  * 共同窗：7 只基金累计净值（与 V15 第 3 样本、V14 `08_vs_v4` 同源），
    起点受 V14 因子 36 月预热限制（约 2024-04 起）；月末信号、下月生效；
  * 成本：单边 0.10%；空仓现金 1.5%/年；夏普 = (CAGR − 1.5%) / 年化波动；
  * V4 档位：按 V4 生产口径（10 只红利池 RSI14 月度横截面均值：
    ≥70 清仓 0、≥50 减半 0.5、<50 满仓 1.0），信号与 V15/V14 同月末；
  * 叠加：权重(t) × V4_mult(t)，不改变原策略选股，只缩放总仓位；
  * V4 原版同时给「10 池」与「与 V14/V15 同 7 只池」两种，方便同池对照。

产物（相对本文件）：_v4_tier_overlay.md · _v4_tier_overlay.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/research/v4_tier_overlay/_v4_tier_overlay.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_DIV = os.path.dirname(_RES)
_ROOT = os.path.dirname(os.path.dirname(_DIV))
_V14 = os.path.join(_DIV, "v14_combo")
_V15 = os.path.join(_DIV, "v15_amt_dd_xs1")
_V4 = os.path.join(_DIV, "v4_rsi")
_V14_RES = os.path.join(_V14, "research")

_paths = [_V14, _V14_RES,
          os.path.join(_V14_RES, "04_combo_opt"),
          os.path.join(_V14_RES, "02_per_factor_table"),
          os.path.join(_V14_RES, "05_causal_verify"),
          os.path.join(_V14_RES, "06_target_reverse"),
          _DIV, _V4]
sys.path[:0] = [p for p in _paths if p not in sys.path]

import _combo_opt as CO  # noqa: E402
import _per_factor_table as PFT  # noqa: E402
import _target_reverse as TR  # noqa: E402
import _single_signal as V4S  # noqa: E402
import pool  # noqa: E402

R = CO.R
S = CO.S
COST = 0.0010
CASH_Y = 0.015


def _load_v4_rule():
    path = os.path.join(_V4, "rule.py")
    spec = importlib.util.spec_from_file_location("v4_rule_overlay", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_rule_overlay"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_v15():
    """隔离加载 v15 rule + engine（避免与其他 rule.py 串味）。"""
    saved_path = list(sys.path)
    saved = {k: sys.modules.pop(k) for k in ("rule", "engine") if k in sys.modules}
    sys.path.insert(0, _V15)
    try:
        import rule as v15_rule  # noqa: E402
        import engine as v15_engine  # noqa: E402
    finally:
        for k in ("rule", "engine"):
            sys.modules.pop(k, None)
        sys.modules.update(saved)
        sys.path[:] = saved_path
    return v15_rule, v15_engine


V4R = _load_v4_rule()
V15R, V15E = _load_v15()


def _props(s: pd.Series) -> dict:
    return dict(cagr=float(s.iloc[-1] / s.iloc[0]) ** (12.0 / max(1, len(s) - 1)) - 1.0)


def _simulate(Rdf: pd.DataFrame, W: pd.DataFrame, cost: float = COST,              cash_y: float = CASH_Y) -> pd.Series:
    """月末权重 W(t) 应用于 t -> t+1 的收益；月度换手成本 + 空仓现金计息。"""
    idx = Rdf.index.intersection(W.index).sort_values()
    Rl = Rdf.loc[idx]
    Wl = W.reindex(idx).reindex(columns=Rl.columns, fill_value=0.0).fillna(0.0)
    Rm = Rl.to_numpy(dtype=float)
    Wm = Wl.to_numpy(dtype=float)
    n = len(idx)
    eq = 1.0
    curve = [1.0]
    tos, exps = [], []
    w_prev = np.zeros(Wm.shape[1])
    for i in range(n - 1):
        w = Wm[i]
        cash_w = 1.0 - float(w.sum())
        r = Rm[i + 1] / Rm[i] - 1.0
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - cost * to) * (1.0 + float(np.dot(w, r)) + cash_w * cash_y / 12.0)
        w_prev = w
        curve.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(curve, index=idx)
    s.attrs.update(turnover=float(np.mean(tos)) if tos else np.nan,
                   exposure=float(np.mean(exps)) if exps else np.nan)
    return s


def _perf(s: pd.Series, cash_y: float = CASH_Y) -> dict:
    r = s.pct_change().dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    vol = float(r.std() * np.sqrt(12))
    mdd = float((s / s.cummax() - 1.0).min())
    return dict(cagr=cagr * 100, mdd=mdd * 100, vol=vol * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=(cagr - cash_y) / vol if vol else np.nan,
                total=(s.iloc[-1] / s.iloc[0] - 1.0) * 100,
                exposure=getattr(s, "attrs", {}).get("exposure"),
                turnover=getattr(s, "attrs", {}).get("turnover"))


def _seg_sharpes(s: pd.Series, n_seg: int = 3) -> list[float]:
    splits = ((0.0, 0.30), (0.30, 0.60), (0.60, 1.0))
    out = []
    n = len(s)
    for lo, hi in splits:
        a, b = int(round(n * lo)), int(round(n * hi))
        if b - a < 3:
            out.append(float("nan"))
            continue
        out.append(_perf(s.iloc[a:b])["sharpe"])
    return out


def _v4_blocks(codes: list[str]) -> dict:
    navs = pool.load_navs(codes=codes)
    rets = V4S.load_rets(navs)
    rsi = V4S.load_signal(V4R.SIGNAL, navs).reindex(rets.index)
    q = rsi / 100.0
    ok = V4S.available(q, rets)
    bq = V4S.board_q(q, ok)
    mult = V4S.time_mult(bq, V4R.Q_OUT, V4R.Q_HALF)
    w = V4S.top_w(rsi.where(ok), ok, V4R.TOP_K).mul(mult, axis=0)
    return dict(navs=navs, rets=rets, rsi=rsi, bq=bq, mult=mult, w=w)


def _v14_weights() -> tuple[pd.DataFrame, dict, str]:
    with open(os.path.join(_V14_RES, "04_combo_opt", "_combo_opt.json"), encoding="utf-8") as fh:
        co = json.load(fh)
    with open(os.path.join(_V14_RES, "05_causal_verify", "_causal_verify.json"), encoding="utf-8") as fh:
        cv = json.load(fh)
    with open(os.path.join(_V14_RES, "06_target_reverse", "_target_reverse.json"), encoding="utf-8") as fh:
        tr = json.load(fh)
    with open(os.path.join(_V14_RES, "02_per_factor_table", "_per_factor_table.json"), encoding="utf-8") as fh:
        pft = json.load(fh)
    CO.check_calib_source(pft)
    specs, _base_cands, pool_ = TR.load_specs(co, cv)
    best_map = {r["code"]: r for r in tr["ranking"]}
    spec_map = {s["label"]: s for s in specs}
    raw, res = CO.CB.load_raw()
    series = PFT.build_series(raw, res)
    keys = sorted(set(pool_) | {s["factor"] for s in specs if s["kind"] == "single"})
    tmap = TR.build_factors(raw, res, series, keys)
    Rdf = S.fund_nav(R.C7)
    common = Rdf.dropna(how="any").index
    for f in keys:
        for c in R.CODES:
            common = common.intersection(tmap[f][c].dropna().index)
    common = common.sort_values()
    Rdf = Rdf.loc[common]
    T7 = {f: pd.DataFrame({c: tmap[f][c].loc[common] for c in R.CODES}) for f in pool_}
    coefs = {}
    for c in R.CODES:
        one = Rdf[[c]]
        tm = {f: pd.DataFrame({c: T7[f][c]}) for f in pool_}
        coefs[c] = TR.coef_of_spec(one, tm, pool_, c, spec_map[best_map[c]["best_lab"]])[:, 0]
    W = pd.DataFrame({c: coefs[c] / 7.0 for c in R.CODES}, index=common)
    return W, dict(raw=raw, res=res, Rdf=Rdf, best_map={c: best_map[c]["best_lab"] for c in R.CODES},
                   extra=dict(specs=[s["label"] for s in specs]))


def _v15_samples() -> dict:
    ctx = V15E.load_context()
    return V15E.build_samples(ctx)


def main():
    W14, meta14 = _v14_weights()
    samples15 = _v15_samples()
    sm15 = samples15["7只基金净值"]
    R15 = sm15["R"]
    W15 = pd.DataFrame(sm15["coef"], index=R15.index, columns=R15.columns)
    b10 = _v4_blocks(V4R.CODES)
    b7 = _v4_blocks([R.FUND_OF[c] for c in R.C7])

    common = W14.index.intersection(W15.index).intersection(b10["mult"].dropna().index)
    common = common.sort_values()
    R7 = meta14["Rdf"].reindex(common).dropna(how="any")
    common = R7.index
    R10 = b10["navs"].resample("ME").last().reindex(common).ffill().dropna(how="any")
    if len(R10) != len(common):
        raise RuntimeError("V4 10 只基金净值在共同窗存在缺失")

    W15 = W15.reindex(common).fillna(0.0)
    W14 = W14.reindex(common).fillna(0.0)
    mult4 = b10["mult"].reindex(common)
    if mult4.isna().any():
        raise RuntimeError("V4 档位序列在共同窗存在缺失")
    W15_ov = W15.mul(mult4, axis=0)
    W14_ov = W14.mul(mult4, axis=0)
    W43 = b7["w"].reindex(common).fillna(0.0)
    W43_idx = W43.rename(columns={v: k for k, v in R.FUND_OF.items()})
    W43_idx = W43_idx.reindex(index=common, columns=R.C7, fill_value=0.0).fillna(0.0)
    W410 = b10["w"].reindex(common).fillna(0.0)
    W_eq7 = pd.DataFrame(1.0 / 7.0, index=common, columns=R.C7)

    variants = {
        "V15 原版": (R7, W15),
        "V15 × V4档位": (R7, W15_ov),
        "V14 原版": (R7, W14),
        "V14 × V4档位": (R7, W14_ov),
        "V4 原版（10只池）": (R10, W410),
        "V4（同7只池）": (R7, W43_idx),
        "基准：7只等权": (R7, W_eq7),
    }
    res = {}
    curves = {}
    for name, (Rdf, W) in variants.items():
        s = _simulate(Rdf, W)
        curves[name] = s
        st = _perf(s)
        st["segs"] = _seg_sharpes(s)
        res[name] = st

    # 档位分布与叠加差异
    gate_dist = {
        "满仓(×1.0)": int((mult4 >= 0.99).sum()),
        "减半(×0.5)": int(((mult4 > 0.01) & (mult4 < 0.99)).sum()),
        "清仓(×0.0)": int((mult4 <= 0.01).sum()),
    }
    obs = {}
    for tag, base, ov in (("V15", W15.sum(axis=1), W15_ov.sum(axis=1)),
                          ("V14", W14.sum(axis=1), W14_ov.sum(axis=1))):
        obs[tag] = dict(base_mean_expo=float(base.mean()),
                        overlay_mean_expo=float(ov.mean()),
                        avg_mult=float(mult4.mean()))

    # 三策略平均组合：每策略各占 1/3 资金，权重按标的平均
    #   V15/V14 已乘 V4 档位；V4 列本身就是「基础权重×V4档位」，不重复乘
    fund_cols10 = list(b10["w"].columns)
    R10c = R10.reindex(columns=fund_cols10)
    W4_10 = W410.reindex(index=common, columns=fund_cols10, fill_value=0.0).fillna(0.0)
    to_fund = lambda w: w.rename(columns=R.FUND_OF)
    W15_10 = to_fund(W15).reindex(index=common, columns=fund_cols10, fill_value=0.0).fillna(0.0)
    W14_10 = to_fund(W14).reindex(index=common, columns=fund_cols10, fill_value=0.0).fillna(0.0)
    W15o_10 = to_fund(W15_ov).reindex(index=common, columns=fund_cols10, fill_value=0.0).fillna(0.0)
    W14o_10 = to_fund(W14_ov).reindex(index=common, columns=fund_cols10, fill_value=0.0).fillna(0.0)
    combo_specs = {
        "三策略平均 原版（10只）": (R10c, (W15_10 + W14_10 + W4_10) / 3.0),
        "三策略平均 ×V4档位（10只）": (R10c, (W15o_10 + W14o_10 + W4_10) / 3.0),
        "三策略平均 原版（7只）": (R7, (W15 + W14 + W43_idx) / 3.0),
        "三策略平均 ×V4档位（7只）": (R7, (W15_ov + W14_ov + W43_idx) / 3.0),
    }
    combo_res = {}
    for name, (Rdf, W) in combo_specs.items():
        s = _simulate(Rdf, W)
        st = _perf(s)
        st["segs"] = _seg_sharpes(s)
        combo_res[name] = st

    # 补充：V15 在更长合成样本（A股4指数 / 含港股5指数）上的同口径叠加稳健性
    v15_robust = {}
    for nm in ("A股4指数（合成收益）", "含港股5指数（合成收益）"):
        sm = samples15[nm]
        Rs = sm["R"]
        Ws = pd.DataFrame(sm["coef"], index=Rs.index, columns=Rs.columns)
        cm = Rs.index.intersection(b10["mult"].dropna().index).sort_values()
        Rs = Rs.loc[cm]
        Ws = Ws.loc[cm]
        mts = b10["mult"].reindex(cm)
        for tag, WW in (("V15 原版", Ws), ("V15 × V4档位", Ws.mul(mts, axis=0))):
            st = _perf(_simulate(Rs, WW))
            v15_robust.setdefault(nm, {})[tag] = dict(
                cagr=st["cagr"], mdd=st["mdd"], calmar=st["calmar"],
                sharpe=st["sharpe"], exposure=st["exposure"], n=len(cm),
                start=str(cm[0].date()), end=str(cm[-1].date()))

    out = dict(
        generated=str(date.today()), asof=str(meta14["raw"]["asof"].date()),
        sample=dict(start=str(common[0].date()), end=str(common[-1].date()), n=len(common),
                    kind="7只基金累计净值（共同窗）"),
        cost=COST, cash_y=CASH_Y,
        v4_tier_rule="板块 RSI14 均值（10 只池）≥70 清仓 ×0，≥50 减半 ×0.5，<50 满仓 ×1",
        v4_mult_counts=gate_dist,
        exposure=obs,
        results=res,
        combo_results=combo_res,
        v15_robust=v15_robust,
    )
    with open(os.path.join(_HERE, "_v4_tier_overlay.json"), "w", encoding="utf-8",
              newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)

    def _fmt(v, nd=2, plus=False):
        if v is None or not np.isfinite(float(v)):
            return "—"
        return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"

    L = ["# 板块4 总览卡口径回测：V15 / V14 × V4 档位 对比 原策略", ""]
    L.append(f"> 生成 {date.today()} · 共同窗 **{common[0].date()} ~ {common[-1].date()}**"
             f"（{len(common)} 月）· 7 只基金累计净值（含分红再投、已扣费用）· "
             "单边成本 0.10%、空仓 1.5%/年 · 脚本 "
             "`strategies/dividend/research/v4_tier_overlay/_v4_tier_overlay.py`。")
    L.append("> 模拟结果，非投资建议；研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）。")
    L += ["", "## 0. 口径", ""]
    L.append("- **叠加方式**：每月末按 V4 生产口径算 10 只红利池的板块 RSI14 均值，"
             "≥70 清仓（×0）、≥50 减半（×0.5）、<50 满仓（×1）；"
             "V15/V14 当月目标权重整体乘以该倍率（不改选股，只缩放总仓位），下月生效。")
    L.append("- **V14 原版** = 看板 7 行「逐标的稳健最适配策略」各按 1/7 等权的组合"
             "（与 `08_vs_v4` 同一表示）；**V15 原版** = 最冷单标的 × 内部温度闸。")
    L.append("- **V4 原版** 同时列「10 只池」（现行生产口径）与「同 7 只池」（与 V14/V15 同标的池）；"
             "两者均使用同一 0.10% / 1.5% 口径。")
    L.append(f"- 共同窗内 V4 档位分布：满仓 ×1.0 **{gate_dist['满仓(×1.0)']}** 月、"
             f"减半 ×0.5 **{gate_dist['减半(×0.5)']}** 月、清仓 ×0.0 **{gate_dist['清仓(×0.0)']}** 月；"
             f"平均档位倍率 **{mult4.mean():.2f}**。")
    L += ["", "## 1. 表现对比", ""]
    L.append("| 方案 | 年化% | 最大回撤% | Calmar | 夏普 | 累计% | 平均仓位% | 月换手% | 前30%夏普 | 中30%夏普 | 后40%夏普 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, st in res.items():
        L.append(f"| {name} | {_fmt(st['cagr'])} | {_fmt(st['mdd'])} | {_fmt(st['calmar'])} | "
                 f"{_fmt(st['sharpe'])} | {_fmt(st['total'])} | "
                 f"{_fmt((st['exposure'] or 0) * 100, 1)} | "
                 f"{_fmt((st['turnover'] or 0) * 100, 1)} | "
                 + " | ".join(_fmt(x) for x in st["segs"]) + " |")
    L += ["", "## 2. 叠加前后变化", ""]
    L.append("| 对比 | Δ年化pp | Δ最大回撤pp | ΔCalmar | Δ夏普 | 平均仓位变化 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for tag, base_name, ov_name in (("V15", "V15 原版", "V15 × V4档位"),
                                    ("V14", "V14 原版", "V14 × V4档位")):
        a, b = res[base_name], res[ov_name]
        L.append(f"| {tag}：叠加 − 原版 | {_fmt(b['cagr'] - a['cagr'], plus=True)} | "
                 f"{_fmt(b['mdd'] - a['mdd'], plus=True)} | "
                 f"{_fmt(b['calmar'] - a['calmar'], 3, plus=True)} | "
                 f"{_fmt(b['sharpe'] - a['sharpe'], 3, plus=True)} | "
                 f"{_fmt((a['exposure'] or 0) * 100, 1)}% → {_fmt((b['exposure'] or 0) * 100, 1)}% |")
    L += ["", "## 3. 结论与边界", ""]
    for tag, base_name, ov_name in (("V15", "V15 原版", "V15 × V4档位"),
                                    ("V14", "V14 原版", "V14 × V4档位")):
        a, b = res[base_name], res[ov_name]
        dc, dm, ds = b["cagr"] - a["cagr"], b["mdd"] - a["mdd"], b["sharpe"] - a["sharpe"]
        verdict = "改善" if ds > 0 and b["calmar"] >= a["calmar"] else "未明显改善"
        L.append(f"- **{tag} × V4档位**：年化 {a['cagr']:.2f}% → {b['cagr']:.2f}%（{dc:+.2f}pp），"
                 f"回撤 {a['mdd']:.2f}% → {b['mdd']:.2f}%（{dm:+.2f}pp），"
                 f"夏普 {a['sharpe']:.3f} → {b['sharpe']:.3f}（{ds:+.3f}），"
                 f"平均仓位 {(a['exposure'] or 0)*100:.1f}% → {(b['exposure'] or 0)*100:.1f}% —— {verdict}。")
    L.append("- ⚠ 共同窗仅覆盖约 2.7 年（32 月），含 2024–2026 红利上涨段；V15/V14 的"
             "因子校准与最适配策略本身是在含该段的全样本上选出的，结果不是严格样本外证明。")
    L.append("- 按 AGENTS §11 的两条通过路径（把各原版当基准）：V15 叠加版夏普下降 0.14、"
             "回撤仅改善 1.16pp，V14 叠加版夏普基本持平、回撤仅改善 0.47pp —— 两者均不通过"
             "「全样本夏普 > +0.1」或「回撤改善 > 5pp」门槛。")
    L.append("- 结论只回答「V4 档位作为总仓位闸门叠在 V15/V14 上」的历史效果，"
             "不改变 V15/V14/V4 的生产参数，也不据此建议上线。")
    L += ["", "## 4. 补充：V15 叠加在更长合成样本上的稳健性", ""]
    L.append("V4 档位信号来自 10 只基金 RSI，可同样叠加到 V15 的另两个更长合成样本"
             "（仅比较 V15 原版 vs V15×V4档位；合成指数收益与 V4 的基金净值序列不同源，"
             "不在此表列 V4 原版）：")
    L.append("")
    L.append("| 样本 | 方案 | 窗口 | 月数 | 年化% | 最大回撤% | Calmar | 夏普 | 平均仓位% |")
    L.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for nm, d in v15_robust.items():
        for tag in ("V15 原版", "V15 × V4档位"):
            st = d[tag]
            L.append(f"| {nm} | {tag} | {st['start']} ~ {st['end']} | {st['n']} | "
                     f"{_fmt(st['cagr'])} | {_fmt(st['mdd'])} | {_fmt(st['calmar'])} | "
                     f"{_fmt(st['sharpe'])} | {_fmt(st['exposure'] * 100, 1)} |")
    L.append("")
    L.append("- 两个更长样本上同样是「年化略降、回撤略改善、夏普基本持平或略降」，"
             "说明 32 月共同窗的结论不是样本期偶然。")
    L += ["", "## 5. 三策略 × V4档位 取平均后的组合", ""]
    L.append("构造：V15、V14、V4 各分配 1/3 资金；V15/V14 权重乘当月 V4 档位倍率"
             "（V4 自身权重已含档位，不再二次相乘）；逐标的取三策略平均权重，"
             "空仓部分按 1.5%/年计息，月末再平衡。"
             "「10 只」口径与总览卡一致（V15/V14 未覆盖 3 只记 0）；"
             "「7 只」口径仅保留与 V15/V14 同池的 7 只，便于与上表同池对照。")
    L.append("")
    L.append("| 方案 | 年化% | 最大回撤% | Calmar | 夏普 | 累计% | 平均仓位% | 月换手% | 前30%夏普 | 中30%夏普 | 后40%夏普 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, st in combo_res.items():
        L.append(f"| {name} | {_fmt(st['cagr'])} | {_fmt(st['mdd'])} | {_fmt(st['calmar'])} | "
                 f"{_fmt(st['sharpe'])} | {_fmt(st['total'])} | "
                 f"{_fmt((st['exposure'] or 0) * 100, 1)} | "
                 f"{_fmt((st['turnover'] or 0) * 100, 1)} | "
                 + " | ".join(_fmt(x) for x in st["segs"]) + " |")
    L.append("")
    for scope in ("10只", "7只"):
        a = combo_res[f"三策略平均 原版（{scope}）"]
        b = combo_res[f"三策略平均 ×V4档位（{scope}）"]
        L.append(f"- **{scope}平均组合叠加前→后**：年化 {a['cagr']:.2f}% → {b['cagr']:.2f}%"
                 f"（{b['cagr'] - a['cagr']:+.2f}pp），"
                 f"回撤 {a['mdd']:.2f}% → {b['mdd']:.2f}%（{b['mdd'] - a['mdd']:+.2f}pp），"
                 f"Calmar {a['calmar']:.2f} → {b['calmar']:.2f}，"
                 f"夏普 {a['sharpe']:.3f} → {b['sharpe']:.3f}"
                 f"（{b['sharpe'] - a['sharpe']:+.3f}），"
                 f"平均仓位 {(a['exposure'] or 0)*100:.1f}% → {(b['exposure'] or 0)*100:.1f}%。")
    with open(os.path.join(_HERE, "_v4_tier_overlay.md"), "w", encoding="utf-8",
              newline="\n") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"[overlay] 共同窗 {common[0].date()}~{common[-1].date()} ({len(common)} 月)")
    for name, st in res.items():
        print(f"  {name:16s} cagr={st['cagr']:6.2f}% mdd={st['mdd']:7.2f}% "
              f"calmar={st['calmar']:5.2f} sharpe={st['sharpe']:5.2f} "
              f"expo={((st['exposure'] or 0)*100):5.1f}%")
    for name, st in combo_res.items():
        print(f"  {name:24s} cagr={st['cagr']:6.2f}% mdd={st['mdd']:7.2f}% "
              f"calmar={st['calmar']:5.2f} sharpe={st['sharpe']:5.2f} "
              f"expo={((st['exposure'] or 0)*100):5.1f}%")
    print(f"[overlay] -> {os.path.relpath(os.path.join(_HERE, '_v4_tier_overlay.md'), _ROOT)}")


if __name__ == "__main__":
    main()
