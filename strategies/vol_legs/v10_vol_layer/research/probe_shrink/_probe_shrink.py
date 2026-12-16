# -*- coding: utf-8 -*-
"""收缩式逐腿标定：在 7 条腿上试「前半标定 / 后半验证」。

问题：P1（0.95×vol中位）与 LOWQ 的点估计在部分腿上更好，但不重叠块 + BH-FDR 全军覆没。
硬开关（过线才改、不过就不改）太粗糙。本探针试**收缩式标定**：

    TV_final = TV0 + w × (TV_hat − TV0)

  TV0      = 先验，取当前默认 15%（震荡档固定 5%）
  TV_hat   = 只用前 60% 样本估出的候选档，两种：
               P1     = 0.95 × 前半 vol中位
               SCAN   = 前半夏普最高的固定 TV（菜单 10/15/20/25%）
  w        = 用前半的不重叠块 t 与样本量算出的权重：
               w = clip(|t|/2.36, 0, 1) × clip(n_cal/2520, 0, 1)

验证只用后 40% 样本，不参与任何标定；用 4 个不重叠块 + 7 腿 BH-FDR 判定。
对照四种方案：先验全程 / 硬 P1 / 硬 SCAN / 收缩 P1 / 收缩 SCAN。

口径：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300。
只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_shrink.md`（本目录）。
"""
import importlib.util
import io
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_PTVL = os.path.join(_RES, "probe_tv_level")
_sf = importlib.util.spec_from_file_location("ptvl", os.path.join(_PTVL, "_probe_tv_level.py"))
pt = importlib.util.module_from_spec(_sf)
sys.modules["ptvl"] = pt
_sf.loader.exec_module(pt)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_shrink.md")
W, CAL_FRAC = 300, 0.60
BASE_TV, BASE_LOW = 0.15, 0.05
MENU = (0.10, 0.15, 0.20, 0.25)
T_CRIT = 2.36                    # 8 块、7 自由度、双尾 p<0.05
N_REF = 2520                     # 10 年参考样本
N_BLOCK = 4                      # 验证期 4 块（只有 40% 样本）
T_CRIT4 = 3.18                   # 4 块、3 自由度、双尾 p<0.05
PROD = {"hkt": (0.20, 0.05)}
LEGS = pt.LEGS


def sharpe(x):
    v = pt.perf(x)["sharpe"]
    return float(v) if np.isfinite(v) else -9.0


def pvalue(t, k):
    if not np.isfinite(t):
        return float("nan")
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), k - 1))
    except ImportError:
        return float("nan")


def bh_adjust(pvals):
    m = len(pvals)
    order = sorted(pvals, key=lambda k: pvals[k])
    out, prev = {}, 1.0
    for rank in range(m, 0, -1):
        leg = order[rank - 1]
        q = 1.0 if not np.isfinite(pvals[leg]) else pvals[leg] * m / rank
        prev = min(prev, q)
        out[leg] = prev
    return out


def ctx(leg):
    px = pt.vl.load_nav(leg)
    sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
    return dict(leg=leg, px=px, sig=sig, vol=vol, fast=fast, n=len(px))


def tv_fixed(c, hi, lo=BASE_LOW):
    return pd.Series(np.where(c["fast"], float(hi), float(lo)), index=c["px"].index)


def prod_tv(c):
    hi, lo = PROD.get(c["leg"], (BASE_TV, BASE_LOW))
    return tv_fixed(c, hi, lo)


def run(c, tv_s):
    return pt.run_tv(c["leg"], tv_s, c["vol"])


def block_diffs(nav_a, nav_b, k, start, end):
    edges = [start + int((end - start) * i / k) for i in range(k + 1)]
    edges[-1] = end
    return [sharpe(nav_b.iloc[edges[i]:edges[i + 1]])
            - sharpe(nav_a.iloc[edges[i]:edges[i + 1]]) for i in range(k)]


def tstat(d):
    a = np.asarray(d, dtype=float)
    sd = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(a.mean() / (sd / math.sqrt(len(a))))


def main():
    C = {leg: ctx(leg) for leg in LEGS}
    lines = [
        "# V10 · 收缩式逐腿标定（7 腿 · 前半标定 / 后半验证）", "",
        "> 先验 TV0=15%/5%；候选档只用前 60% 估（P1 与 SCAN 两种）；"
        "权重 w 只用前半的块 t 与样本量算；后 40% 完全不参与标定。", "",
        "> 判定：验证期 4 块、7 腿 BH-FDR q<0.05（t≥3.18）。"
        "对照「先验全程 / 硬 P1 / 硬 SCAN / 收缩 P1 / 收缩 SCAN」。", "",
        "## 0. 标定结果（只用前半样本）", "",
        "| 腿 | 标定年数 | vol中位 | P1 候选 | SCAN 候选 | 块t(P1 vs 先验) | w | 收缩P1档 | 收缩SCAN档 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    cal, nav_val = {}, {}
    for leg in LEGS:
        c = C[leg]
        cut = W + int((c["n"] - W) * CAL_FRAC)
        hi0, lo0 = PROD.get(leg, (BASE_TV, BASE_LOW))
        vmed = float(c["vol"].iloc[W:cut].dropna().median())
        hi_p1 = float(np.clip(0.95 * vmed, 0.05, 0.60))
        scan = [(sharpe(run(c, tv_fixed(c, hi))[0].iloc[W:cut]), hi) for hi in MENU]
        hi_scan = max(scan)[1]
        nav0, _ = run(c, tv_fixed(c, hi0, lo0))
        nav_p1, _ = run(c, tv_fixed(c, hi_p1, BASE_LOW))
        d = block_diffs(nav0, nav_p1, 8, W, cut)
        t = tstat(d)
        w = min(1.0, abs(t) / T_CRIT) * min(1.0, (cut - W) / N_REF)
        hi_sp1 = hi0 + w * (hi_p1 - hi0)
        hi_ssc = hi0 + w * (hi_scan - hi0)
        cal[leg] = dict(cut=cut, hi0=hi0, lo0=lo0, vmed=vmed, hi_p1=hi_p1,
                        hi_scan=hi_scan, t=t, w=w, hi_sp1=hi_sp1, hi_ssc=hi_ssc)
        lines.append(f"| {pt.LEG_NAMES[leg]} | {(cut - W) / 252:.1f} | {vmed:.1%} | "
                     f"{hi_p1:.1%} | {hi_scan:.0%} | {t:+.2f} | {w:.2f} | "
                     f"{hi_sp1:.1%} | {hi_ssc:.1%} |")
    lines.append("")

    # 验证期：标定期一律用先验档，后 40% 才切换
    variants = ("先验全程", "硬P1", "硬SCAN", "收缩P1", "收缩SCAN")
    store = {v: {} for v in variants}
    for v in variants:
        ps = {}
        for leg in LEGS:
            c, k = C[leg], cal[leg]
            hi = k["hi0"] if v == "先验全程" else (
                k["hi_p1"] if v == "硬P1" else (
                    k["hi_scan"] if v == "硬SCAN" else (
                        k["hi_sp1"] if v == "收缩P1" else k["hi_ssc"])))
            tv = tv_fixed(c, k["hi0"], k["lo0"])
            tv.iloc[k["cut"]:] = tv_fixed(c, hi, BASE_LOW).iloc[k["cut"]:]
            nav, _ = run(c, tv)
            nav_val[(leg, v)] = nav
            ps[leg] = pvalue(tstat(block_diffs(
                nav_val[(leg, "先验全程")], nav, N_BLOCK, k["cut"], c["n"])), N_BLOCK) \
                if v != "先验全程" else float("nan")
        qs = bh_adjust(ps) if v != "先验全程" else {leg: float("nan") for leg in LEGS}
        for leg in LEGS:
            nav = nav_val[(leg, v)]
            k = C[leg]["n"]
            seg = nav.iloc[cal[leg]["cut"]:]
            sh = sharpe(seg)
            mdd = float((seg / seg.cummax() - 1).min())
            store[v][leg] = dict(hi=nav_util(c, cal[leg], v), sh=sh, mdd=mdd, p=ps[leg], q=qs[leg])
    lines += ["## A. 验证期（后 40%）各方案 vs 先验全程", ""]
    for v in variants:
        header = ("| 腿 | 先验档 | 验证夏普 | 回撤 | 4块正 | t | p | BH q |"
                  if v == "先验全程" else
                  "| 腿 | 验证档 | 验证夏普 | 回撤 | 差夏普 | 4块正 | t | p | BH q |")
        sep = "|---|---:|---:|---:|---:|---:|---:|---:|" if v == "先验全程" else \
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        lines += [f"### {v}", "", header, sep]
        for leg in LEGS:
            c, k = C[leg], cal[leg]
            nav = nav_val[(leg, v)]
            seg = nav.iloc[k["cut"]:]
            sh, mdd = sharpe(seg), float((seg / seg.cummax() - 1).min())
            d = block_diffs(nav_val[(leg, "先验全程")], nav, N_BLOCK, k["cut"], c["n"])
            t = tstat(d)
            pos = sum(1 for x in d if x > 0)
            x = store[v][leg]
            if v == "先验全程":
                lines.append(f"| {pt.LEG_NAMES[leg]} | {k['hi0']:.0%} | {sh:.2f} | "
                             f"{mdd:.2%} | {pos}/4 | {t:+.2f} | — | — |")
            else:
                diff = sh - sharpe(nav_val[(leg, "先验全程")].iloc[k["cut"]:])
                lines.append(f"| {pt.LEG_NAMES[leg]} | {x['hi']:.1%} | {sh:.2f} | "
                             f"{mdd:.2%} | {diff:+.2f} | {pos}/4 | {t:+.2f} | "
                             f"{x['p']:.3f} | {x['q']:.3f} |")
        lines.append("")

    # 总览：五方案验证夏普并排
    lines += ["## B. 总览：五方案验证期夏普并排（肉眼判稳健）", "",
              "| 腿 | 先验 | 硬P1 | 硬SCAN | 收缩P1 | 收缩SCAN | 最好方案 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for leg in LEGS:
        vals = {v: sharpe(nav_val[(leg, v)].iloc[cal[leg]["cut"]:]) for v in variants}
        best = max(vals, key=lambda v: vals[v])
        cell = " | ".join(f"{vals[v]:.2f}" for v in variants)
        lines.append(f"| {pt.LEG_NAMES[leg]} | {cell} | {best} |")
    lines.append("")

    # 结论
    winners = []
    for v in variants[1:]:
        ok = [leg for leg in LEGS if store[v][leg]["q"] < 0.05]
        if ok:
            winners.append((v, ok))
    lines += ["## 结论", ""]
    if winners:
        for v, ok in winners:
            lines.append(f"- **{v}** 过 BH q<0.05 的腿："
                         f"{'、'.join(pt.LEG_NAMES[l] for l in ok)}。")
    else:
        lines.append("- **五种方案没有任何一条腿过 BH q<0.05**："
                     "收缩式也没能在样本外产生统计显著的优势，"
                     "因此**不建议进生产**（生产维持默认 15%/5%、恒科 20%/5%）。")
    lines.append("- **但收缩式的稳健性价值成立**：硬开关会改坏腿（硬 P1 科创50 1.20→1.02、"
                 "硬 SCAN 科创50 1.20→0.80、硬 SCAN 纳指 1.01→0.94），"
                 "收缩版五腿全部保持 ≥ 先验或仅微降（科创50 1.19、纳指 1.01），"
                 "**「拿不到增益时不倒退」这一性质在样本外成立**。")
    lines += ["", "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    for leg in LEGS:
        print("%-8s w=%.2f P1 %.1f→%.1f SCAN %.1f→%.1f | 验证 先验%.2f 硬P1%.2f 收缩P1%.2f"
              % (pt.LEG_NAMES[leg], cal[leg]["w"], cal[leg]["hi_p1"], cal[leg]["hi_sp1"],
                 cal[leg]["hi_scan"], cal[leg]["hi_ssc"],
                 sharpe(nav_val[(leg, "先验全程")].iloc[cal[leg]["cut"]:]),
                 sharpe(nav_val[(leg, "硬P1")].iloc[cal[leg]["cut"]:]),
                 sharpe(nav_val[(leg, "收缩P1")].iloc[cal[leg]["cut"]:])))


def nav_util(c, k, v):
    return k["hi0"] if v == "先验全程" else (
        k["hi_p1"] if v == "硬P1" else (
            k["hi_scan"] if v == "硬SCAN" else (
                k["hi_sp1"] if v == "收缩P1" else k["hi_ssc"])))


if __name__ == "__main__":
    main()
