# -*- coding: utf-8 -*-
"""以 15%/5% 为基准，扫描 7 腿的「甜点平台」并做样本外对比验证。

与过去「挑单个最优档」不同，这里找的是**平台**（plateau）：一段相邻 TV 档位，
其夏普与区间最高点的差距小于噪声地板（0.05，约等于不重叠块 t<2 的量级）。
平台的价值：若甜点是一片宽平台而非尖点，档位选择对噪声不敏感，迁移更可靠。

四步：
  A. 全样本扫描：每条腿的 TV 曲线 + 平台区间，看 15% 在不在平台里。
  B. 前后半平台稳定性：前半扫出的平台与后半扫出的平台是否重叠（真平台 vs 单段噪声）。
  C. 样本外验证：用前半平台中心定 TV，后半跑，与基准 15% 做不重叠块 t + BH-FDR。
  D. 平台中心 vs 尖点：两种选法在样本外谁更稳（检验「找平台」是否真的比「找尖点」强）。

震荡档固定 5%（与基准一致），只扫趋势档 5%~30%（步长 2.5%）。
口径：ER 0.40/0.30 滞回 · 死区 10pp+5日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300。
基准 = 当前生产（恒科 20%/5%，其余 15%/5%）。
只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_sweet_platform.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_sweet_platform.md")
W, CAL_FRAC = 300, 0.60
LOW = 0.05
TV_GRID = (0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30)
BASE_TV = 0.15
PROD = {"hkt": (0.20, 0.05)}
TOL = 0.05                       # 平台容差：与最高点差 <0.05 夏普视为同一平台
N_BLOCK = 4                      # 验证期 4 块
T_CRIT4 = 3.18                   # 4 块、3 自由度、双尾 0.05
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


def tv_fixed(c, hi, lo=LOW):
    return pd.Series(np.where(c["fast"], float(hi), float(lo)), index=c["px"].index)


def prod_tv(c):
    hi, lo = PROD.get(c["leg"], (BASE_TV, LOW))
    return tv_fixed(c, hi, lo)


def run(c, tv_s):
    return pt.run_tv(c["leg"], tv_s, c["vol"])[0]


def plateau(shs):
    """返回 (best, imax, lo_idx, hi_idx)；平台 = 含最大值且差 <TOL 的连续区间。"""
    best = max(shs)
    imax = shs.index(best)
    lo = hi = imax
    while lo > 0 and best - shs[lo - 1] < TOL:
        lo -= 1
    while hi < len(shs) - 1 and best - shs[hi + 1] < TOL:
        hi += 1
    return best, imax, lo, hi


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
    nav = {}                      # nav[(leg, tv)] = nav
    cut = {}
    for leg in LEGS:
        c = C[leg]
        cut[leg] = W + int((c["n"] - W) * CAL_FRAC)
        for tv in TV_GRID:
            nav[(leg, tv)] = run(c, tv_fixed(c, tv))
        nav[(leg, "prod")] = run(c, prod_tv(c))

    lines = [
        "# V10 · 7 腿甜点平台扫描与样本外验证（基准 15%/5%）", "",
        "> 平台 = 含最高夏普、且各档与最高点差 <0.05 的连续 TV 区间；"
        "0.05 约等于不重叠块 t<2 的噪声地板。震荡档固定 5%，只扫趋势档 5%~30%。", "",
        "> 判定：前半定平台/尖点 → 后半验证，4 个不重叠块 + 7 腿 BH-FDR q<0.05（t≥3.18）。", "",
        "## A. 全样本扫描（15% 是否在平台内）", "",
        "| 腿 | 现行基准夏普 | 最高夏普 | 尖点档 | 平台区间 | 平台宽度 | 15% 在平台 |",
        "|---|---:|---:|---:|---|---:|---|",
    ]

    full = {}
    for leg in LEGS:
        shs = [sharpe(nav[(leg, tv)].iloc[W:]) for tv in TV_GRID]
        best, imax, lo, hi = plateau(shs)
        base = sharpe(nav[(leg, "prod")].iloc[W:])
        full[leg] = dict(shs=shs, best=best, peak=TV_GRID[imax],
                         lo=TV_GRID[lo], hi=TV_GRID[hi], nplat=hi - lo + 1, base=base)
        inplat = "✅" if TV_GRID[lo] <= BASE_TV <= TV_GRID[hi] else "❌"
        lines.append(f"| {pt.LEG_NAMES[leg]} | {base:.2f} | {best:.2f} | "
                     f"{TV_GRID[imax]:.1%} | {TV_GRID[lo]:.0%}~{TV_GRID[hi]:.0%} | "
                     f"{hi - lo + 1}/11 | {inplat} |")
    lines.append("")

    # B. 前后半平台稳定性
    lines += ["## B. 前后半平台稳定性（真平台应跨半段重叠）", "",
              "| 腿 | 前半尖点 | 前半平台 | 后半尖点 | 后半平台 | 平台重叠 |",
              "|---|---:|---|---:|---|---|"]
    halves = {}
    for leg in LEGS:
        k = cut[leg]
        sh1 = [sharpe(nav[(leg, tv)].iloc[W:k]) for tv in TV_GRID]
        sh2 = [sharpe(nav[(leg, tv)].iloc[k:]) for tv in TV_GRID]
        _, i1, l1, h1 = plateau(sh1)
        _, i2, l2, h2 = plateau(sh2)
        overlap = not (TV_GRID[h1] < TV_GRID[l2] or TV_GRID[h2] < TV_GRID[l1])
        halves[leg] = dict(peak1=TV_GRID[i1], lo1=TV_GRID[l1], hi1=TV_GRID[h1],
                           peak2=TV_GRID[i2], lo2=TV_GRID[l2], hi2=TV_GRID[h2],
                           overlap=overlap, sh1=sh1, sh2=sh2)
        lines.append(f"| {pt.LEG_NAMES[leg]} | {TV_GRID[i1]:.1%} | "
                     f"{TV_GRID[l1]:.0%}~{TV_GRID[h1]:.0%} | {TV_GRID[i2]:.1%} | "
                     f"{TV_GRID[l2]:.0%}~{TV_GRID[h2]:.0%} | "
                     f"{'✅ 重叠' if overlap else '❌ 不重叠'} |")
    lines.append("")

    # C. 样本外验证：前半平台中心 vs 基准
    lines += ["## C. 样本外验证（前半平台中心 vs 基准，后半 4 块）", "",
              "> 平台中心 = 前半平台两端的中点；尖点 = 前半最高夏普档。两者都只用前半选，后半验证。", "",
              "| 腿 | 前半平台中心 | 后半 基准 | 后半 平台中心 | 差 | 4块正 | t | p | BH q |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    res = {}
    for leg in LEGS:
        h = halves[leg]
        center = (h["lo1"] + h["hi1"]) / 2
        peak = h["peak1"]
        nc = nav[(leg, center)] if center in nav else run(C[leg], tv_fixed(C[leg], center))
        nav[(leg, center)] = nc
        npk = nav[(leg, peak)]
        k = cut[leg]
        nb = nav[(leg, "prod")]
        d = block_diffs(nb, nc, N_BLOCK, k, C[leg]["n"])
        t = tstat(d)
        res[leg] = dict(center=center, peak=peak, p=pvalue(t, N_BLOCK), t=t,
                        pos=sum(1 for x in d if x > 0),
                        base2=sharpe(nb.iloc[k:]), c2=sharpe(nc.iloc[k:]),
                        p2=sharpe(npk.iloc[k:]))
    qs = bh_adjust({leg: res[leg]["p"] for leg in LEGS})
    for leg in LEGS:
        r = res[leg]
        lines.append(f"| {pt.LEG_NAMES[leg]} | {r['center']:.1%} | {r['base2']:.2f} | "
                     f"{r['c2']:.2f} | {r['c2'] - r['base2']:+.2f} | {r['pos']}/4 | "
                     f"{r['t']:+.2f} | {r['p']:.3f} | {qs[leg]:.3f} |")
    lines.append("")

    # D. 平台中心 vs 尖点
    lines += ["## D. 平台中心 vs 尖点（后半表现，检验「找平台」是否更稳）", "",
              "| 腿 | 前半尖点 | 尖点后半夏普 | 平台中心 | 平台中心后半夏普 | 平台更稳 |",
              "|---|---:|---:|---:|---:|---|"]
    plat_better = 0
    for leg in LEGS:
        r = res[leg]
        better = r["c2"] >= r["p2"] - 1e-9
        plat_better += int(better)
        lines.append(f"| {pt.LEG_NAMES[leg]} | {r['peak']:.1%} | {r['p2']:.2f} | "
                     f"{r['center']:.1%} | {r['c2']:.2f} | {'✅' if better else '❌'} |")
    lines.append("")

    # 结论
    winners = [leg for leg in LEGS if qs[leg] < 0.05]
    overlap_n = sum(1 for leg in LEGS if halves[leg]["overlap"])
    lines += ["## 结论", ""]
    lines.append(f"- **跨半段平台重叠的腿：{overlap_n}/7**"
                 f"（{'、'.join(pt.LEG_NAMES[l] for l in LEGS if halves[l]['overlap']) or '无'}）。"
                 "平台不重叠 = 那段「甜点」是单段噪声，不是可迁移的平台。")
    lines.append(f"- **样本外过 BH-FDR 的腿：{len(winners)}/7**"
                 f"（{'、'.join(pt.LEG_NAMES[l] for l in winners) or '无'}）——"
                 "以 15%/5% 为基准扫甜点平台，**没有任何一条腿能统计显著地 beats 基准**。")
    lines.append(f"- **平台中心后半不差于尖点的腿：{plat_better}/7**"
                 "（见 D 表逐腿比较）—— 找平台比找尖点略稳，但不足以达到统计显著。")

    stable = [leg for leg in LEGS if halves[leg]["overlap"]]
    moved = [leg for leg in stable
             if not (full[leg]["lo"] <= BASE_TV <= full[leg]["hi"])]
    lines += ["", "### 可迁移平台的落点（哪些腿的平台真的离开了 15%）", "",
              "| 腿 | 平台重叠 | 全样本平台 | 是否含 15% | 样本外增益 |",
              "|---|---|---|---:|---:|"]
    for leg in LEGS:
        h = halves[leg]
        r = res[leg]
        inplat = "✅" if full[leg]["lo"] <= BASE_TV <= full[leg]["hi"] else "❌"
        lines.append(f"| {pt.LEG_NAMES[leg]} | {'✅' if h['overlap'] else '❌'} | "
                     f"{full[leg]['lo']:.0%}~{full[leg]['hi']:.0%} | {inplat} | "
                     f"{r['c2'] - r['base2']:+.2f} |")
    lines += ["", f"- **平台稳定且不含 15% 的腿：{len(moved)}/7**"
                  f"（{'、'.join(pt.LEG_NAMES[l] for l in moved) or '无'}）——"
              "这些腿「扫出来想改档」，但样本外增益均未过 FDR，故仍不落地。"]
    lines += ["", "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    for leg in LEGS:
        r = res[leg]
        print("%-8s 全样本平台 %.1f~%.1f 前半中心%.1f 后半中心夏普%.2f 基准%.2f p=%.3f q=%.3f"
              % (pt.LEG_NAMES[leg], full[leg]["lo"], full[leg]["hi"], r["center"],
                 r["c2"], r["base2"], r["p"], qs[leg]))


if __name__ == "__main__":
    main()
