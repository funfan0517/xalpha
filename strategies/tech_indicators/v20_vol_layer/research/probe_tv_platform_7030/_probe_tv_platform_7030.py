# -*- coding: utf-8 -*-
"""按 2026-12-15 判定标准（AGENTS.md §11）重新扫描 7 腿两档 TV 平台。

判定标准（预热 300 根后按时间切前 70% / 后 30%）：
1) 前 70% 夏普 > 基准前 70%；
2) 后 30% 夏普 > 基准后 30%；
3) 全样本（预热后）夏普绝对增幅 > 0.1；
4) 最大回撤不明显变差（新 MDD >= 旧 MDD - 2pp）；
5) 修改后的平均仓位暴露 >= 20%（防止靠长期空仓吃货基收益抬高夏普）。
五条同时满足才算「有效」。不重叠块 t + BH-FDR 只作研究参考，不作门槛。

网格：趋势档 hi 0%~40%（步长 5%，9 档） × 震荡档 lo
{0, 5, 10, 15, 20}%（要求 lo <= hi，共 35 对；lo=hi 即固定 TV，状态门失效）。
`lo=0` 表示震荡态 TV 清零（不再保留 5% 正暴露），需与「平台/阈值发现」区分开。
基准 = 现行生产：TV 15%/5%（恒科 20%/5%）。
口径与 `probe_tv_level` 一致：ER 0.40/0.30 滞回 · 死区 10pp+5日 · T+1 · 成本 0.1% ·
空仓 1.40% · 无杠杆。只做研究，不改 vol_layer.py / 任何策略产物。
产物：`_probe_tv_platform_7030.md`（本目录）。
"""
import importlib.util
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

OUT = os.path.join(_HERE, "_probe_tv_platform_7030.md")
W = 300
SPLIT = 0.70                     # §11 主切点：前 70% / 后 30%
CUT_CHECK = (0.60, 0.70, 0.80)   # 切点稳健性
HI_GRID = tuple(round(0.05 * i, 4) for i in range(9))
LO_GRID = tuple(round(0.05 * i, 4) for i in range(5))
PROD = {"hkt": (0.20, 0.05)}
BASE_HI, BASE_LO = 0.15, 0.05
GAIN_MIN = 0.10                  # §11：全样本夏普绝对增幅 > 0.1
MDD_TOL = 0.02                   # §11：回撤恶化不超过 2pp
MIN_EXPOSURE = 0.20              # §11：修改后平均仓位暴露 >= 20%
N_BLOCK = 8                      # 参考检验：8 个不重叠块
LEGS = pt.LEGS
PAIRS = [(hi, lo) for hi in HI_GRID for lo in LO_GRID if lo <= hi]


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


def pvalue(t, k):
    if not np.isfinite(t):
        return float("nan")
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), k - 1))
    except ImportError:
        return float("nan")


def tstat(d):
    a = np.asarray(d, dtype=float)
    sd = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(a.mean() / (sd / math.sqrt(len(a))))


def sharpe(x):
    v = pt.perf(x)["sharpe"]
    return float(v) if np.isfinite(v) else -9.0


def ctx(leg):
    px = pt.vl.load_nav(leg)
    sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
    return dict(leg=leg, px=px, vol=vol, fast=fast, n=len(px))


def pair_tv(c, hi, lo):
    return pd.Series(np.where(c["fast"], float(hi), float(lo)), index=c["px"].index)


def prod_pair(leg):
    return PROD.get(leg, (BASE_HI, BASE_LO))


def run_pair(c, hi, lo):
    nav, st = pt.run_tv(c["leg"], pair_tv(c, hi, lo), c["vol"])
    return nav, st


def safe_sh(v):
    f = float(v)
    return f if np.isfinite(f) else -9.0


def metrics(nav, st, cut):
    full = pt.perf(nav.iloc[W:])
    pre = pt.perf(nav.iloc[W:cut])
    post = pt.perf(nav.iloc[cut:])
    return dict(
        full_sh=safe_sh(full["sharpe"]), full_mdd=float(full["mdd"]),
        pre_sh=safe_sh(pre["sharpe"]), post_sh=safe_sh(post["sharpe"]),
        avg_pos=float(st.iloc[W:].mean()),
        n_tr=int((st.diff().abs() > 1e-12).iloc[W:].sum()),
        nav=nav,
    )


def judge(m, b):
    gain_full = m["full_sh"] - b["full_sh"]
    gain_pre = m["pre_sh"] - b["pre_sh"]
    gain_post = m["post_sh"] - b["post_sh"]
    mdd_ok = m["full_mdd"] >= b["full_mdd"] - MDD_TOL
    exp_ok = float(m.get("avg_pos", 1.0)) >= MIN_EXPOSURE - 1e-9
    ok = ((gain_pre > 0) and (gain_post > 0) and (gain_full > GAIN_MIN)
          and mdd_ok and exp_ok)
    return dict(gain_full=gain_full, gain_pre=gain_pre, gain_post=gain_post,
                mdd_ok=mdd_ok, exp_ok=exp_ok, ok=ok)


def eval_at(nav_c, nav_b, cut_frac, avg_pos):
    n = len(nav_b)
    cut = W + int((n - W) * cut_frac)
    m = dict(full_sh=sharpe(nav_c.iloc[W:]), full_mdd=pt.perf(nav_c.iloc[W:])["mdd"],
             pre_sh=sharpe(nav_c.iloc[W:cut]), post_sh=sharpe(nav_c.iloc[cut:]),
             avg_pos=avg_pos)
    b = dict(full_sh=sharpe(nav_b.iloc[W:]), full_mdd=pt.perf(nav_b.iloc[W:])["mdd"],
             pre_sh=sharpe(nav_b.iloc[W:cut]), post_sh=sharpe(nav_b.iloc[cut:]))
    return judge(m, b)


def block_diffs(nav_a, nav_b, k, start, end):
    edges = [start + int((end - start) * i / k) for i in range(k + 1)]
    edges[-1] = end
    return [sharpe(nav_b.iloc[edges[i]:edges[i + 1]])
            - sharpe(nav_a.iloc[edges[i]:edges[i + 1]]) for i in range(k)]


def ref_test(nav_b, nav_c, end):
    d = block_diffs(nav_b, nav_c, N_BLOCK, W, end)
    t = tstat(d)
    return dict(d=d, t=t, p=pvalue(t, N_BLOCK),
                pos=sum(1 for x in d if x > 0))


def clusters_of(cells):
    """cells: iterable of (hi, lo)；按网格索引的 Chebyshev 邻接聚成连续块。"""
    cells = set(cells)
    hi_i = {v: i for i, v in enumerate(HI_GRID)}
    lo_i = {v: i for i, v in enumerate(LO_GRID)}
    seen, out = set(), []
    for start in sorted(cells):
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for cand in cells:
                if cand in seen:
                    continue
                if (abs(hi_i[cand[0]] - hi_i[cur[0]]) <= 1
                        and abs(lo_i[cand[1]] - lo_i[cur[1]]) <= 1):
                    seen.add(cand)
                    stack.append(cand)
        out.append(sorted(comp))
    return out


def fmt_pair(p):
    return f"{p[0] * 100:.1f}%/{p[1] * 100:.1f}%"


def fmt_reason(j):
    if j["ok"]:
        return "通过"
    why = []
    if not (j["gain_pre"] > 0):
        why.append(f"前70% {j['gain_pre']:+.2f}")
    if not (j["gain_post"] > 0):
        why.append(f"后30% {j['gain_post']:+.2f}")
    if not (j["gain_full"] > GAIN_MIN):
        why.append(f"全样本 {j['gain_full']:+.2f}≤0.1")
    if not j["mdd_ok"]:
        why.append("MDD 恶化>2pp")
    if not j["exp_ok"]:
        why.append("仓位暴露<20%")
    return "；".join(why)


def main():
    C = {}
    base, sanity = {}, {}
    all_res, all_judge, all_st = {}, {}, {}
    for leg in LEGS:
        c = ctx(leg)
        C[leg] = c
        cut = W + int((c["n"] - W) * SPLIT)
        hi0, lo0 = prod_pair(leg)
        nb, sb = run_pair(c, hi0, lo0)
        base[leg] = metrics(nb, sb, cut)
        nav_p, st_p, _ = pt.vl.build(leg)
        nv_p = pt.vl.run_leg(st_p, nav_p)
        sanity[leg] = float((base[leg]["nav"] - nv_p).abs().max())
        all_res[leg], all_judge[leg], all_st[leg] = {}, {}, {}
        for hi, lo in PAIRS:
            nav, st = run_pair(c, hi, lo)
            m = metrics(nav, st, cut)
            all_res[leg][(hi, lo)] = m
            all_judge[leg][(hi, lo)] = judge(m, base[leg])
            all_st[leg][(hi, lo)] = st

    lines = [
        "# V10 · 按 §11 新标准重新扫描 7 腿两档 TV 平台（70%/30% 判定）", "",
        "> 问题：按 2026-12-15 用户定的 §11 判定标准，重新找各腿「趋势档 TV / 震荡档 TV」"
        "两档的最优平台，并判断是否要改生产。",
        "> 基准 = 现行生产：趋势档 15% / 震荡档 5%（恒生科技 20% / 5%）。", "",
        "## 0. 方法与判定（AGENTS.md §11）", "",
        "- 预热 300 根后，把回测区间按时间切 **前 70% / 后 30%**，分别算新方案与基准的夏普"
        "（年化收益扣除空仓计息 1.40% 后除以年化波动）。",
        "- **通过（有效）必须同时满足**：前 70% 夏普更高、后 30% 夏普更高、"
        "全样本（预热后）夏普绝对增幅 > 0.1、最大回撤不明显变差（新 MDD ≥ 旧 MDD − 2pp）、"
        "**修改后平均仓位暴露 ≥ 20%**。",
        "- 仓位暴露 = 预热后全样本逐日实际仓位（state）的算术均值；低于 20% 即判不通过"
        "（防止靠长期空仓吃 1.40% 货基收益抬高夏普）。",
        "- 扫描网格：趋势档 hi 0%~40%（步长 5%，9 档）× 震荡档 lo "
        "{0, 5, 10, 15, 20}%（要求 lo <= hi，共 35 对）。",
        "- `lo=hi` 表示两档相同（固定 TV，状态门不改变仓位的档位选择）；"
        "`hi=lo=0` 为全程空仓（仅吃 1.40% 空仓计息）。",
        "- `lo=0` 表示震荡态仓位清零（不再保留 5% 正暴露）；`lo>0` 才是"
        "「两档都保留正预算」的纯平台/阈值调整。两者在暴露上不同，报告分开标注。",
        "- 不重叠 8 块 t + 7 腿 BH-FDR 只作**研究参考**，不再作为准入门槛。",
        "- 基准净值与 `vol_layer.build()` 逐位对齐："
        f"7 腿最大净值差 {max(sanity.values()):.3e}。",
        "- 仅做研究，不改 `vol_layer.py` / `POOL` / 任何策略产物。", "",
    ]

    # ---------------------------------------------------------- §1 基准现状
    lines += ["## 1. 各腿基准现状（现行生产档）", "",
              "| 腿 | 基准档(趋势/震荡) | 全样本夏普 | 前70% | 后30% | 全样本MDD | 平均仓位 | 调仓次数 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for leg in LEGS:
        b = base[leg]
        hi0, lo0 = prod_pair(leg)
        lines.append(
            f"| {pt.LEG_NAMES[leg]} | {fmt_pair((hi0, lo0))} | {b['full_sh']:.2f} | "
            f"{b['pre_sh']:.2f} | {b['post_sh']:.2f} | {b['full_mdd']:.1%} | "
            f"{b['avg_pos']:.1%} | {b['n_tr']} |")
    lines.append("")

    # ---------------------------------------------------------- §2 扫描总览
    robust = {}
    for leg in LEGS:
        passes = [p for p in PAIRS if all_judge[leg][p]["ok"]]
        robust[leg] = [p for p in passes
                       if all(eval_at(all_res[leg][p]["nav"], base[leg]["nav"], cf,
                                      all_res[leg][p]["avg_pos"])["ok"]
                              for cf in CUT_CHECK)]

    lines += ["## 2. 扫描总览：各腿通过数与最佳候选", "",
              "| 腿 | 通过/35 | lo>0 通过 | lo=0 通过 | 三切点全过 | "
              "最佳通过档(趋势/震荡) | 全样本夏普差 | 前70%差 | 后30%差 | "
              "MDD差(pp) | 仓位(基准→候选) |",
              "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|"]
    best_pass = {}
    best_any = {}
    for leg in LEGS:
        b = base[leg]
        passes = [p for p in PAIRS if all_judge[leg][p]["ok"]]
        pass_pos = [p for p in passes if p[1] > 0]
        pass_zero = [p for p in passes if p[1] == 0]
        cands = [p for p in PAIRS if p != prod_pair(leg)]
        anys = sorted(cands, key=lambda p: -all_judge[leg][p]["gain_full"])
        best_any[leg] = anys[0]
        if passes:
            bp = max(passes, key=lambda p: all_judge[leg][p]["gain_full"])
            best_pass[leg] = bp
            j = all_judge[leg][bp]
            m = all_res[leg][bp]
            mdds = (m["full_mdd"] - b["full_mdd"]) * 100
            lines.append(
                f"| {pt.LEG_NAMES[leg]} | {len(passes)} | {len(pass_pos)} | "
                f"{len(pass_zero)} | {len(robust[leg])} | {fmt_pair(bp)} | "
                f"{j['gain_full']:+.2f} | {j['gain_pre']:+.2f} | {j['gain_post']:+.2f} | "
                f"{mdds:+.1f} | {b['avg_pos']:.1%}→{m['avg_pos']:.1%} |")
        else:
            ba = best_any[leg]
            j = all_judge[leg][ba]
            m = all_res[leg][ba]
            mdds = (m["full_mdd"] - b["full_mdd"]) * 100
            lines.append(
                f"| {pt.LEG_NAMES[leg]} | 0 | 0 | 0 | 0 | —（最高 {fmt_pair(ba)}） | "
                f"{j['gain_full']:+.2f} | {j['gain_pre']:+.2f} | {j['gain_post']:+.2f} | "
                f"{mdds:+.1f} | {b['avg_pos']:.1%}→{m['avg_pos']:.1%} |")
    lines.append("")

    # ---------------------------------------------------------- §2b 三切点稳健平台
    lines += ["### 2b. 三切点全过（60/40、70/30、80/20 都满足 §11 五条）的方案", "",
              "| 腿 | 三切点全过 | 其中 lo>0 | 其中 lo=0 | 最佳稳健档 | 稳健档全样本差 | "
              "前70%差 | 后30%差 | 仓位变化 |",
              "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    for leg in LEGS:
        rb = robust[leg]
        b = base[leg]
        if not rb:
            lines.append(f"| {pt.LEG_NAMES[leg]} | 0 | 0 | 0 | — | — | — | — | — |")
            continue
        br = max(rb, key=lambda p: all_judge[leg][p]["gain_full"])
        j = all_judge[leg][br]
        m = all_res[leg][br]
        lines.append(
            f"| {pt.LEG_NAMES[leg]} | {len(rb)} | {sum(1 for p in rb if p[1] > 0)} | "
            f"{sum(1 for p in rb if p[1] == 0)} | {fmt_pair(br)} | {j['gain_full']:+.2f} | "
            f"{j['gain_pre']:+.2f} | {j['gain_post']:+.2f} | "
            f"{b['avg_pos']:.1%}→{m['avg_pos']:.1%} |")
    lines.append("")

    # ---------------------------------------------------------- §3 未通过腿
    no_pass = [leg for leg in LEGS if leg not in best_pass]
    if no_pass:
        lines += ["### 3. 未通过腿的最佳候选（即使全样本最高也不达标）", "",
                  "| 腿 | 全样本最高档 | 全样本夏普差 | 前70%差 | 后30%差 | MDD差(pp) | 未通过原因 |",
                  "|---|---|---:|---:|---:|---:|---|"]
        for leg in no_pass:
            bn = best_any[leg]
            j = all_judge[leg][bn]
            m = all_res[leg][bn]
            lines.append(
                f"| {pt.LEG_NAMES[leg]} | {fmt_pair(bn)} | {j['gain_full']:+.2f} | "
                f"{j['gain_pre']:+.2f} | {j['gain_post']:+.2f} | "
                f"{(m['full_mdd'] - base[leg]['full_mdd']) * 100:+.1f} | {fmt_reason(j)} |")
        lines.append("")

    # ---------------------------------------------------------- §4 通过明细与平台
    pass_legs = [leg for leg in LEGS if leg in best_pass]
    lines += ["## 4. 通过方案明细（按全样本夏普差排序，最多列 20 条）", ""]
    for leg in pass_legs:
        b = base[leg]
        passes = [p for p in PAIRS if all_judge[leg][p]["ok"]]
        passes.sort(key=lambda p: -all_judge[leg][p]["gain_full"])
        lines += [f"### {pt.LEG_NAMES[leg]}（通过 {len(passes)}/35，三切点全过 {len(robust[leg])}）", "",
                  "| 趋势档/震荡档 | 全样本差 | 前70%差 | 后30%差 | 三切点全过 | "
                  "MDD(候选) | MDD差(pp) | 仓位(基准→候选) | 调仓(基准→候选) |",
                  "|---|---:|---:|---:|---|---:|---:|---|---|"]
        for p in passes[:20]:
            j = all_judge[leg][p]
            m = all_res[leg][p]
            lines.append(
                f"| {fmt_pair(p)} | {j['gain_full']:+.2f} | {j['gain_pre']:+.2f} | "
                f"{j['gain_post']:+.2f} | {'✓' if p in robust[leg] else '✗'} | "
                f"{m['full_mdd']:.1%} | "
                f"{(m['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{m['avg_pos']:.1%} | "
                f"{b['n_tr']}→{m['n_tr']} |")
        if len(passes) > 20:
            lines.append(f"\n> 另有 {len(passes) - 20} 个通过方案未列出。")
        lines.append("")
        comps = clusters_of(passes)
        lines += ["连续平台块（网格邻接成片）：", "",
                  "| 平台块 | 趋势档范围 | 震荡档范围 | 格数 | 最高全样本差 | 含 lo=0 | 含 lo 正值 |",
                  "|---|---|---|---:|---:|---|---|"]
        for idx, comp in enumerate(sorted(comps, key=lambda x: -len(x)), 1):
            his = sorted({p[0] for p in comp})
            los = sorted({p[1] for p in comp})
            bg = max(all_judge[leg][p]["gain_full"] for p in comp)
            lines.append(
                f"| #{idx} | {his[0] * 100:.1f}%~{his[-1] * 100:.1f}% | "
                f"{los[0] * 100:.1f}%~{los[-1] * 100:.1f}% | {len(comp)} | "
                f"{bg:+.2f} | {'是' if los[0] == 0 else '否'} | "
                f"{'是' if len(los) > 1 or los[0] > 0 else '否'} |")
        lines.append("")

    # ---------------------------------------------------------- §5 纯两档 vs 清零低档
    lines += ["## 5. 「两档都保留正预算」候选 vs 「震荡档清零」候选", "",
              "> `lo>0` 保持震荡档正暴露（只调整两档水平）；`lo=0` 等于在震荡态空仓，"
              "通常靠降平均仓位提夏普，属于风险预算选择。", "",
              "| 腿 | 类别 | 代表档 | 全样本差 | 前70%差 | 后30%差 | MDD差(pp) | 仓位变化 |",
              "|---|---|---|---:|---:|---:|---:|---|"]
    cand_pos, cand_zero = {}, {}
    for leg in LEGS:
        passes = [p for p in PAIRS if all_judge[leg][p]["ok"]]
        b = base[leg]
        for tag, sel in (("lo>0", [p for p in passes if p[1] > 0]),
                         ("lo=0", [p for p in passes if p[1] == 0])):
            if not sel:
                continue
            bp = max(sel, key=lambda p: all_judge[leg][p]["gain_full"])
            (cand_pos if tag == "lo>0" else cand_zero)[leg] = bp
            j = all_judge[leg][bp]
            m = all_res[leg][bp]
            lines.append(
                f"| {pt.LEG_NAMES[leg]} | {tag} | {fmt_pair(bp)} | {j['gain_full']:+.2f} | "
                f"{j['gain_pre']:+.2f} | {j['gain_post']:+.2f} | "
                f"{(m['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{m['avg_pos']:.1%} |")
    lines.append("")

    lines += ["### 5b. 专项：趋势档 10% / 震荡档 5%（即 `5/10`）逐腿对比基准", "",
              "| 腿 | 基准档 | 全样本差 | 前70%差 | 后30%差 | MDD差(pp) | 仓位变化 | "
              "§11 通过 | 三切点全过 | 未通过原因 |",
              "|---|---|---:|---:|---:|---:|---|---|---|---|"]
    for leg in LEGS:
        p = (0.10, 0.05)
        b = base[leg]
        if p in all_res[leg]:
            j, m = all_judge[leg][p], all_res[leg][p]
            nb, nc = b["nav"], m["nav"]
            rt = [eval_at(nc, nb, cf, m["avg_pos"])["ok"] for cf in CUT_CHECK]
            hi0, lo0 = prod_pair(leg)
            lines.append(
                f"| {pt.LEG_NAMES[leg]} | {fmt_pair((hi0, lo0))} | {j['gain_full']:+.2f} | "
                f"{j['gain_pre']:+.2f} | {j['gain_post']:+.2f} | "
                f"{(m['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{m['avg_pos']:.1%} | "
                f"{'✓' if j['ok'] else '✗'} | {'✓' if all(rt) else '✗'} | "
                f"{fmt_reason(j)} |")
    lines.append("")

    # ---------------------------------------------------------- §6 切点稳健性
    lines += ["## 6. 切点稳健性（60/40、70/30、80/20 下五条是否仍同时满足）", "",
              "> 单元格为「前段差 / 后段差」，✓=通过判定，✗=不通过。"
              "全样本差、MDD 与仓位暴露判定三列相同。每条有通过方案的腿优先取"
              "「三切点全过」中的正低档候选，否则取全样本最优。", "",
              "| 腿 | 候选档 | 全样本差 | 60/40 | 70/30 | 80/20 | 三切点全过 |",
              "|---|---|---:|---|---|---|---|"]
    all_cands = {}
    for leg in pass_legs:
        pool = robust[leg] if robust[leg] else [p for p in PAIRS if all_judge[leg][p]["ok"]]
        pos_pool = [p for p in pool if p[1] > 0]
        pick_pool = pos_pool if pos_pool else pool
        bp = max(pick_pool, key=lambda p: all_judge[leg][p]["gain_full"])
        all_cands[leg] = ("两档" if bp[1] > 0 else "清零低档", bp)
        tag, bp = all_cands[leg]
        nb = base[leg]["nav"]
        nc = all_res[leg][bp]["nav"]
        cells, oks = [], []
        for cf in CUT_CHECK:
            r = eval_at(nc, nb, cf, all_res[leg][bp]["avg_pos"])
            cells.append(f"{r['gain_pre']:+.2f}/{r['gain_post']:+.2f} "
                         f"{'✓' if r['ok'] else '✗'}")
            oks.append(r["ok"])
        g = all_judge[leg][bp]
        lines.append(
            f"| {pt.LEG_NAMES[leg]} | {fmt_pair(bp)}（{tag}） | {g['gain_full']:+.2f} | "
            f"{cells[0]} | {cells[1]} | {cells[2]} | {'是' if all(oks) else '否'} |")
    lines.append("")

    # ---------------------------------------------------------- §7 参考统计检验
    lines += ["## 7. 参考检验：不重叠 8 块 t + 7 腿 BH-FDR（不作门槛）", "",
              "> 对第 6 节各腿代表候选（无通过腿的腿取全样本最高档）做参考检验；"
              "纯噪声下两段方向都为正的概率约 25%，故 §11 只是决策口径。", "",
              "| 腿 | 候选档 | 8块正 | t | p | BH q | 参考结论 |",
              "|---|---|---:|---:|---:|---:|---|"]
    pvals, ref_rows = {}, {}
    for leg in LEGS:
        bp = all_cands[leg][1] if leg in all_cands else best_any[leg]
        r = ref_test(base[leg]["nav"], all_res[leg][bp]["nav"], C[leg]["n"])
        ref_rows[leg] = (bp, r)
        pvals[leg] = r["p"]
    qs = bh_adjust(pvals)
    for leg in LEGS:
        bp, r = ref_rows[leg]
        verdict = "q<0.05 显著" if qs[leg] < 0.05 else "不显著"
        lines.append(
            f"| {pt.LEG_NAMES[leg]} | {fmt_pair(bp)} | {r['pos']}/{N_BLOCK} | "
            f"{r['t']:+.2f} | {r['p']:.3f} | {qs[leg]:.3f} | {verdict} |")
    lines.append("")

    # ---------------------------------------------------------- §8 结论
    lines += ["## 8. 结论与是否要改", ""]
    lines.append(f"- 35 对网格 × 7 腿，按 §11 判定标准："
                 f"**{len(pass_legs)}/7 条腿存在通过方案**"
                 f"（{'、'.join(pt.LEG_NAMES[l] for l in pass_legs) or '无'}）；"
                 f"未通过：{'、'.join(pt.LEG_NAMES[l] for l in no_pass) or '无'}。")
    for leg in pass_legs:
        b = base[leg]
        ps = [p for p in PAIRS if all_judge[leg][p]["ok"]]
        pos = [p for p in ps if p[1] > 0]
        zero = [p for p in ps if p[1] == 0]
        bp = best_pass[leg]
        j = all_judge[leg][bp]
        m = all_res[leg][bp]
        pos_note = ""
        if pos:
            pp = max(pos, key=lambda p: all_judge[leg][p]["gain_full"])
            jp = all_judge[leg][pp]
            pos_note = (f"；保留正低档的最佳是 {fmt_pair(pp)}（全样本 {jp['gain_full']:+.2f}、"
                        f"前段 {jp['gain_pre']:+.2f}、后段 {jp['gain_post']:+.2f}）")
        lines.append(
            f"- **{pt.LEG_NAMES[leg]}**：通过 {len(ps)} 对（lo>0 {len(pos)} 对 / lo=0 {len(zero)} 对）。"
            f"最佳 {fmt_pair(bp)}：全样本 {j['gain_full']:+.2f}、前段 {j['gain_pre']:+.2f}、"
            f"后段 {j['gain_post']:+.2f}、MDD {m['full_mdd']:.1%}"
            f"（{'+' if m['full_mdd'] >= b['full_mdd'] else ''}"
            f"{(m['full_mdd'] - b['full_mdd']) * 100:.1f}pp）、"
            f"平均仓位 {b['avg_pos']:.1%}→{m['avg_pos']:.1%}{pos_note}。")
    lines += ["", "> 本探针只给结论，未改任何策略代码。"
                  "是否写入 `TV_BY_LEG` / `TV` / `TV_LOW` 须经用户明确指令（AGENTS.md §9）。", ""]

    rec = {
        "a500": ("可改（可选）", (0.20, 0.0),
                 "仅 20%/0% 单点通过（三切点稳健）；无保留正低档方案；"
                 "本质是趋势档上调 + 震荡档清零的预算再分配"),
        "hs300": ("不改", None,
                  "仅 1 对通过（20%/0%）且 lo=0；三切点稳健 0 个；无正低档方案"),
        "ndx": ("不改", None, "无方案通过 §11（详见 §3）"),
        "spx": ("不改", None, "无方案通过 §11（详见 §3）"),
        "kc50": ("可改候选（稳健性弱）", (0.10, 0.05),
                 "2 对通过：10%/5%（+0.12，保留正低档，仓位 32.6%→27.0%）与 "
                 "20%/0%（+0.12，仓位 32.6%→22.1%）；三切点稳健 0 个"),
        "hkt": ("不改", None,
                "原通过方案仓位暴露均 <20%（最高 24.1%→11.4%，全样本 +0.24），"
                "按新增 §11 暴露约束不通过"),
        "gold": ("不改", None, "无方案通过 §11（详见 §3）"),
    }
    lines += ["### 8.1 逐腿判断与推荐（参考）", "",
              "| 腿 | 判断 | 推荐档（若改） | 全样本差 | 前70%差 | 后30%差 | "
              "MDD差(pp) | 仓位变化 | 依据 |",
              "|---|---|---|---:|---:|---:|---:|---|---|"]
    for leg in LEGS:
        verdict, pair, reason = rec.get(leg, ("待定", None, ""))
        b = base[leg]
        if pair is not None and pair in all_res[leg]:
            j, m = all_judge[leg][pair], all_res[leg][pair]
            lines.append(
                f"| {pt.LEG_NAMES[leg]} | {verdict} | {fmt_pair(pair)} | "
                f"{j['gain_full']:+.2f} | {j['gain_pre']:+.2f} | {j['gain_post']:+.2f} | "
                f"{(m['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{m['avg_pos']:.1%} | {reason} |")
        else:
            lines.append(
                f"| {pt.LEG_NAMES[leg]} | {verdict} | — | — | — | — | — | — | {reason} |")
    lines.append("")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    for leg in LEGS:
        ps = [p for p in PAIRS if all_judge[leg][p]["ok"]]
        bn = best_pass.get(leg, best_any[leg])
        j = all_judge[leg][bn]
        print("%-8s 通过%2d/35 代表%s 全%+.2f 前%+.2f 后%+.2f 仓位%.0f%%→%.0f%%"
              % (pt.LEG_NAMES[leg], len(ps), fmt_pair(bn), j["gain_full"],
                 j["gain_pre"], j["gain_post"], base[leg]["avg_pos"] * 100,
                 all_res[leg][bn]["avg_pos"] * 100))


if __name__ == "__main__":
    main()
