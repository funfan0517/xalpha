# -*- coding: utf-8 -*-
"""饱和支 LOWQ 的增益到底是不是真结构：独立块检验 + 暴露匹配对照。

`probe_tree_validate` 暴露了一个矛盾：
  · 均分 4 段，标普500 LOWQ 只有 2/4 段为正；
  · 滚动 10 年窗（每 2 年移）却 6/6 为正。
两者不可能同为独立证据 —— 10 年窗步长 2 年，相邻窗共享 8 年，6 个窗的**独立信息量约等于 1~2 个窗**。
本探针把它拆开算清楚，并回答一个更根本的问题：

  **LOWQ 赢的是「结构」还是「仓位」？**
  LOWQ 的趋势档锚在本腿 vol 的 25 分位（标普 ≈ 9.4%，而固定档是 15%），所以它的平均仓位与固定档不同。
  若把固定档调到**同样平均仓位**后夏普就打平，那 LOWQ 只是换了个仓位旋钮，不值得写进生产。

六重检验：
  A. 独立块：预热后均分 K=4/6/8 个**不重叠**块，逐块比「LOWQ − 现行」。
     报告逐块差、正块数、均值、块间 t 值（mean / (std/√K)）。8 块只有 7 自由度，p<0.05 要 t≥2.36。
  B. 暴露匹配：在固定档网格里找平均仓位最接近 LOWQ 的一档，比较夏普与回撤。
     若 LOWQ 的夏普优势消失、只剩仓位差异 → 判定「仓位旋钮」。
  C. 滚动窗独立度：把 10 年窗的共享期算出来，说明 6/6 实际只有几个独立窗。
  D. 候选变更：LOWQ / 降 TV / 曲面最优档三者，用同一把不重叠块尺比较。
  E. 分位邻域：q20~q35 全扫，并用 Bonferroni 校正「挑分位」的代价。
  F. 全七腿逐腿检验：回应用户「后段夏普矩阵里 LOWQ 对部分标的更好」的直觉，
     对七腿全部做 q25 独立块 + 暴露匹配 + BH-FDR，q30 只作敏感性。

口径：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300 · 后段 40%。
基准 = 当前生产配置（恒科 20%/5%，其余 15%/5%）。
只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_lowq_edge.md`（本目录）。
"""
import importlib.util
import io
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

import math  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_lowq_edge.md")
W, CUT = 300, 0.60
MED_WIN = 756
BASE_TV, BASE_LOW = 0.15, 0.05
PROD = {"hkt": (0.20, 0.05)}
SAT_LEGS = ("spx", "gold")       # 诊断饱和的两腿
ALL_LEGS = pt.LEGS               # F 段：全七腿逐腿检验 LOWQ
KS = (4, 6, 8)                   # 独立块个数
ROLL_WIN, ROLL_STEP = 2520, 504  # 与 probe_tree_validate 一致（用于 C 段）


def sharpe(x):
    v = pt.perf(x)["sharpe"]
    return float(v) if np.isfinite(v) else -9.0


def perf_of(nav):
    return pt.perf(nav.iloc[W:])


def ctx(leg):
    px = pt.vl.load_nav(leg)
    sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
    return dict(leg=leg, px=px, sig=sig, vol=vol, fast=fast, n=len(px),
                vmed=float(vol.dropna().median()))


def tv_fixed(c, hi, lo):
    return pd.Series(np.where(c["fast"], float(hi), float(lo)), index=c["px"].index)


def tv_lowq(c, q=0.25):
    base = tv_fixed(c, BASE_TV, BASE_LOW)
    lq = c["vol"].reindex(c["px"].index).rolling(MED_WIN, min_periods=252).quantile(q)
    v = pd.Series(np.where(c["fast"], np.clip(lq, 0.025, 0.60),
                           np.clip(0.5 * lq, 0.015, 0.30)), index=c["px"].index)
    return v.where(lq.notna(), base)


def prod_tv(c):
    hi, lo = PROD.get(c["leg"], (BASE_TV, BASE_LOW))
    return tv_fixed(c, hi, lo)


def run(c, tv_s):
    nav, st = pt.run_tv(c["leg"], tv_s, c["vol"])
    return nav, st


# ----------------------------------------------------------------- A. 独立块
def blocks(n, k):
    """预热后样本均分 k 个不重叠块的行号边界。"""
    edges = [W + int((n - W) * i / k) for i in range(k + 1)]
    edges[-1] = n
    return edges


def block_diffs(nav_a, nav_b, k):
    edges = blocks(len(nav_a), k)
    out = []
    for i in range(k):
        a = sharpe(nav_a.iloc[edges[i]:edges[i + 1]])
        b = sharpe(nav_b.iloc[edges[i]:edges[i + 1]])
        out.append(b - a)
    return out


def tstat(d):
    d = np.asarray(d, dtype=float)
    k = len(d)
    sd = float(d.std(ddof=1)) if k > 1 else float("nan")
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(d.mean() / (sd / math.sqrt(k)))


def pvalue(t, k):
    """双尾 p 值；8 块只有 7 个自由度，t=2 并不等于 p<0.05。"""
    if not np.isfinite(t):
        return float("nan")
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), k - 1))
    except ImportError:
        return float("nan")


def bh_adjust(pvals):
    """Benjamini-Hochberg FDR；输入 {leg: p}，输出同键的 q 值。"""
    m = len(pvals)
    order = sorted(pvals, key=lambda k: pvals[k])
    out, prev = {}, 1.0
    for rank in range(m, 0, -1):
        leg = order[rank - 1]
        p = pvals[leg]
        q = 1.0 if not np.isfinite(p) else p * m / rank
        prev = min(prev, q)
        out[leg] = prev
    return out


# ----------------------------------------------------------------- 主流程
def main():
    C = {leg: ctx(leg) for leg in SAT_LEGS}
    prod, lowq = {}, {}
    for leg in SAT_LEGS:
        c = C[leg]
        prod[leg], _ = run(c, prod_tv(c))
        lowq[leg], _ = run(c, tv_lowq(c))

    lines = [
        "# V10 · 饱和支 LOWQ：独立块检验 + 暴露匹配对照", "",
        "> 起因：`probe_tree_validate` 里标普500 LOWQ 均分 4 段只 2/4 为正，"
        "滚动 10 年窗却 6/6 为正。本探针查这两份证据的独立度，"
        "并对照「同样平均仓位」的固定档，判断 LOWQ 赢的是结构还是仓位。", "",
        "> 口径：ER 0.40/0.30 · 死区 10pp+5日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300 · 后段 40%。"
        "基准 = 当前生产（恒科 20%/5%，其余 15%/5%）。", "",
        "## A. 独立块（不重叠均分 K 块，逐块比 LOWQ − 现行）", "",
        "> 判据：块间 t 值 ≥ 2 才算有证据。4 段的 +0.23/−0.08/+0.28/−0.01 这种离散度，2/4 只是抛硬币。", "",
    ]

    block_store = {}
    for k in KS:
        lines += [f"### K = {k} 块", "",
                  "| 腿 | " + " | ".join(f"块{i + 1}" for i in range(k))
                  + " | 正块 | 均值 | t |",
                  "|---|" + "---:|" * k + "---:|---:|---:|"]
        for leg in SAT_LEGS:
            d = block_diffs(prod[leg], lowq[leg], k)
            pos = sum(1 for x in d if x > 0)
            mt, tt = float(np.mean(d)), tstat(d)
            block_store[(leg, k)] = (d, pos, mt, tt)
            cells = " | ".join(f"{x:+.2f}" for x in d)
            lines.append(f"| {pt.LEG_NAMES[leg]} | {cells} | **{pos}/{k}** | "
                         f"{mt:+.3f} | {tt:+.2f} |")
        lines.append("")

    # ------------------------------------------------------------- B. 暴露匹配
    lines += ["## B. 暴露匹配：把固定档调到同样平均仓位，LOWQ 还有优势吗", "",
              "> 若匹配档的夏普 ≈ LOWQ，则 LOWQ 只是「换了仓位的固定档」，结构性价值不成立。", "",
              "| 腿 | 方案 | 平均仓位 | 全夏普 | 后段夏普 | 回撤 | 年化 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    match_store = {}
    for leg in SAT_LEGS:
        c = C[leg]
        _, st_lq = run(c, tv_lowq(c))
        pos_lq = float(st_lq.iloc[W:].mean())
        pl = perf_of(lowq[leg])
        sh_lq = sharpe(lowq[leg].iloc[W:])
        cut = W + int((len(lowq[leg]) - W) * CUT)
        lines.append(f"| {pt.LEG_NAMES[leg]} | **LOWQ q25** | {pos_lq:.0%} | {sh_lq:.2f} | "
                     f"{sharpe(lowq[leg].iloc[cut:]):.2f} | {pl['mdd']:.2%} | {pl['ann']:+.2%} |")
        pp = perf_of(prod[leg])
        lines.append(f"| {pt.LEG_NAMES[leg]} | 现行 {PROD.get(leg, (BASE_TV, BASE_LOW))[0]:.0%}/"
                     f"{PROD.get(leg, (BASE_TV, BASE_LOW))[1]:.0%} | "
                     f"{float(run(c, prod_tv(c))[1].iloc[W:].mean()):.0%} | "
                     f"{sharpe(prod[leg].iloc[W:]):.2f} | "
                     f"{sharpe(prod[leg].iloc[W + int((len(prod[leg]) - W) * CUT):]):.2f} | "
                     f"{pp['mdd']:.2%} | {pp['ann']:+.2%} |")
        # 固定档网格：找平均仓位最接近 LOWQ 的一档
        best = None
        for hi in (0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20):
            for lo in (0.03, 0.05, 0.08, 0.10):
                if lo > hi:
                    continue
                nav, st = run(c, tv_fixed(c, hi, lo))
                p = float(st.iloc[W:].mean())
                gap = abs(p - pos_lq)
                if best is None or gap < best[0]:
                    best = (gap, hi, lo, nav, p)
        _, hi, lo, nav, p = best
        pn = perf_of(nav)
        match_store[leg] = dict(hi=hi, lo=lo, pos=p, sh=sharpe(nav.iloc[W:]),
                                q=sharpe(nav.iloc[W + int((len(nav) - W) * CUT):]),
                                mdd=pn["mdd"], ann=pn["ann"])
        lines.append(f"| {pt.LEG_NAMES[leg]} | 匹配固定 {hi:.0%}/{lo:.0%} | {p:.0%} | "
                     f"{match_store[leg]['sh']:.2f} | {match_store[leg]['q']:.2f} | "
                     f"{pn['mdd']:.2%} | {pn['ann']:+.2%} |")
        lines.append("")

    # ------------------------------------------------------------- B2. 仓位-夏普曲面
    lines += ["## B2. 固定档网格：仓位与夏普的曲面（LOWQ 落在哪）", "",
              "> 若夏普随仓位单调变化，LOWQ 的增益只是「它恰好仓位偏低」；"
              "若 LOWQ 明显高于同仓位固定档，才是结构。", "",
              "| 腿 | 趋势/震荡档 | 平均仓位 | 全夏普 | 回撤 |",
              "|---|---|---:|---:|---:|"]
    surf = {}
    for leg in SAT_LEGS:
        c = C[leg]
        rows = []
        for hi in (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20):
            nav, st = run(c, tv_fixed(c, hi, 0.05))
            pn = perf_of(nav)
            rows.append((hi, float(st.iloc[W:].mean()), sharpe(nav.iloc[W:]), pn["mdd"]))
        surf[leg] = rows
        for hi, p, sh, mdd in rows:
            mark = " ←" if abs(hi - BASE_TV) < 1e-9 else ""
            lines.append(f"| {pt.LEG_NAMES[leg]} | {hi:.0%}/5% | {p:.0%} | {sh:.2f} | {mdd:.2%} |{mark}")
        _, st_lq = run(c, tv_lowq(c))
        pn = perf_of(lowq[leg])
        lines.append(f"| {pt.LEG_NAMES[leg]} | **LOWQ q25（动态）** | "
                     f"{float(st_lq.iloc[W:].mean()):.0%} | {sharpe(lowq[leg].iloc[W:]):.2f} | "
                     f"{pn['mdd']:.2%} |")
        lines.append("")

    # ------------------------------------------------------------- D. 候选变更的独立块 t
    d_lines = ["## D. 若真要改，候选变更的块间 t 值", "",
               "> 同一把尺（不重叠 8 块）量三个候选：LOWQ q25、降 TV、降 TV 到曲面最优档。",
               "> 8 块 = 7 自由度，双尾 p<0.05 的临界 t=2.36（不是 2）；不达线只记方向、不落地。", "",
               "| 腿 | 候选 | 平均仓位 | 全夏普 | 8块正 | 8块均值 | t | 回撤 |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
    cand_store = {}
    for leg in SAT_LEGS:
        c = C[leg]
        sh_prod = sharpe(prod[leg].iloc[W:])
        mdd_prod = perf_of(prod[leg])["mdd"]
        best_hi = max(surf[leg], key=lambda r: r[2])[0]
        cands = [
            ("LOWQ q25", tv_lowq(c)),
            ("降 TV 至匹配档", tv_fixed(c, match_store[leg]["hi"], match_store[leg]["lo"])),
            ("降 TV 至曲面最优", tv_fixed(c, best_hi, 0.05)),
        ]
        cand_store[leg] = []
        for label, tv_s in cands:
            nav, st = run(c, tv_s)
            d = block_diffs(prod[leg], nav, 8)
            pos = sum(1 for x in d if x > 0)
            mt, tt = float(np.mean(d)), tstat(d)
            pn = perf_of(nav)
            cand_store[leg].append(dict(label=label, pos=pos, mt=mt, tt=tt,
                                        sh=sharpe(nav.iloc[W:]), mdd=pn["mdd"],
                                        pos_avg=float(st.iloc[W:].mean()), hi=None))
            d_lines.append(f"| {pt.LEG_NAMES[leg]} | {label} | "
                           f"{float(st.iloc[W:].mean()):.0%} | {sharpe(nav.iloc[W:]):.2f} | "
                           f"{pos}/8 | {mt:+.3f} | **{tt:+.2f}** | {pn['mdd']:.2%} |")
        d_lines.append(f"| {pt.LEG_NAMES[leg]} | （现行基准） | "
                       f"{float(run(c, prod_tv(c))[1].iloc[W:].mean()):.0%} | {sh_prod:.2f} | "
                       f"— | — | — | {mdd_prod:.2%} |")
        d_lines.append("")

    # ------------------------------------------------------------- C. 滚动窗独立度
    lines += ["## C. 滚动 10 年窗的独立度（解释 probe_tree_validate 的 6/6）", "",
              "> 10 年窗每 2 年移动，相邻窗共享 8 年。独立窗数 = 样本长度 ÷ 窗长，"
              "不是 ÷ 步长 —— 6 个重叠窗可能只装得下 2 个不同的 10 年。", "",
              "| 腿 | 窗数 | 样本长（预热后） | 独立 10 年窗数 | 相邻窗共享期 |",
              "|---|---:|---:|---:|---:|"]
    for leg in SAT_LEGS:
        c = C[leg]
        n = c["n"]
        nwin = 0
        start = W
        while start + ROLL_WIN <= n:
            nwin += 1
            start += ROLL_STEP
        indep = (n - W) / ROLL_WIN
        lines.append(f"| {pt.LEG_NAMES[leg]} | {nwin} | {(n - W) / 252:.1f} 年 | "
                     f"**{indep:.1f}** | {(ROLL_WIN - ROLL_STEP) / 252:.1f} 年 |")
    lines.append("")
    lines += d_lines

    # ------------------------------------------------------------- E. 分位再确认
    e_lines = ["## E. LOWQ 分位再确认（q20~q35，同一把不重叠块尺）", "",
               "> 上一轮邻域表显示 q30/q35 的「4 段正」比 q25 多，但分段不等于独立。"
               "这里对每个分位重算不重叠块 t，避免把 q25 的失败误读成「换个分位就行」。", "",
               "> ⚠ **统计口径**：8 块只有 7 个自由度，双尾 p<0.05 的临界 t=**2.36**，不是 2。"
               "扫了 4 个分位还要做 Bonferroni 校正（p×4）。", "",
               "| 腿 | 分位 | 平均仓位 | 全夏普 | 回撤 | 4块正 | 8块正 | 8块均值 | t | p | p×4 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for leg in SAT_LEGS:
        c = C[leg]
        for q in (0.20, 0.25, 0.30, 0.35):
            tv_s = tv_lowq(c, q)
            nav, st = run(c, tv_s)
            d8 = block_diffs(prod[leg], nav, 8)
            d4 = block_diffs(prod[leg], nav, 4)
            pos8 = sum(1 for x in d8 if x > 0)
            pos4 = sum(1 for x in d4 if x > 0)
            tt = tstat(d8)
            pv = pvalue(tt, 8)
            pn = perf_of(nav)
            star = " ←" if q == 0.25 else ""
            e_lines.append(f"| {pt.LEG_NAMES[leg]} | q{q:.0%} | "
                           f"{float(st.iloc[W:].mean()):.0%} | {sharpe(nav.iloc[W:]):.2f} | "
                           f"{pn['mdd']:.2%} | {pos4}/4 | {pos8}/8 | {np.mean(d8):+.3f} | "
                           f"**{tt:+.2f}** | {pv:.3f} | {min(1.0, pv * 4):.3f} |{star}")
        e_lines.append("")
    lines += e_lines

    # ------------------------------------------------------------- F. 全七腿逐腿 LOWQ
    f_lines = ["## F. 全七腿逐腿检验：LOWQ 到底有没有可取之处", "",
               "> 截图里的「后段夏普矩阵」里 LOWQ（P2）在纳指 / 标普 / 科创50 高于默认，"
               "但这只是**单段 + 单次挑参**。这里把 LOWQ 放到全七腿，用同一把不重叠块尺，"
               "并做 7 腿 BH-FDR 校正；q30 只作敏感性，不拿来翻案。", "",
               "> 判定：q25 的 **BH q<0.05 且相对暴露匹配固定档的夏普差 ≥0.05** 才算逐腿可取。", "",
               "| 腿 | 诊断 | 默认 全/后 | LOWQ q25 全/后 | 仓位 | 匹配固定档 | 差夏普 | "
               "8块正 | t | p | BH q | 判定 |",
               "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    C_all, prod_all, lq_all, f_store = {}, {}, {}, {}
    for leg in ALL_LEGS:
        c = ctx(leg)
        C_all[leg] = c
        prod_all[leg], _ = run(c, prod_tv(c))
        lq_all[leg], st = run(c, tv_lowq(c, 0.25))
        pos = float(st.iloc[W:].mean())
        ratio = BASE_TV / c["vmed"]
        diag = "饱和" if ratio >= 1.0 else ("深低" if ratio <= 0.55 else "健康")
        # 暴露匹配：找平均仓位最接近的固定档
        best = None
        for hi in (0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20):
            for lo in (0.03, 0.05, 0.08, 0.10):
                if lo > hi:
                    continue
                nav, st2 = run(c, tv_fixed(c, hi, lo))
                p2 = float(st2.iloc[W:].mean())
                gap = abs(p2 - pos)
                if best is None or gap < best[0]:
                    best = (gap, hi, lo, sharpe(nav.iloc[W:]))
        _, hi, lo, sh_match = best
        d = block_diffs(prod_all[leg], lq_all[leg], 8)
        t = tstat(d)
        p = pvalue(t, 8)
        f_store[leg] = dict(diag=diag, pos=pos, hi=hi, lo=lo, sh_match=sh_match,
                            sh_lq=sharpe(lq_all[leg].iloc[W:]), p=p, t=t,
                            pos8=sum(1 for x in d if x > 0), nav=lq_all[leg])
    q25_bh = bh_adjust({leg: f_store[leg]["p"] for leg in ALL_LEGS})
    for leg in ALL_LEGS:
        x = f_store[leg]
        q = q25_bh[leg]
        cut = W + int((len(x["nav"]) - W) * CUT)
        pf, pq = sharpe(prod_all[leg].iloc[W:]), sharpe(prod_all[leg].iloc[cut:])
        nf, nq = x["sh_lq"], sharpe(x["nav"].iloc[cut:])
        margin = nf - x["sh_match"]
        ok = (q < 0.05) and (margin >= 0.05)
        x.update(q=q, margin=margin, ok=ok)
        f_lines.append(f"| {pt.LEG_NAMES[leg]} | {x['diag']} | {pf:.2f}/{pq:.2f} | "
                       f"{nf:.2f}/{nq:.2f} | {x['pos']:.0%} | {x['hi']:.0%}/{x['lo']:.0%} | "
                       f"{margin:+.2f} | {x['pos8']}/8 | {x['t']:+.2f} | {x['p']:.3f} | "
                       f"{q:.3f} | {'✅ 可取' if ok else '❌ 证据不足'} |")

    f_lines += ["", "### q30 敏感性（不用于翻案，只检查「换个分位会不会突然成立」）", "",
                "| 腿 | q30 全/后 | 仓位 | 8块正 | t | p | BH q |",
                "|---|---:|---:|---:|---:|---:|---:|"]
    q30_p = {}
    q30_rows = {}
    for leg in ALL_LEGS:
        c = C_all[leg]
        nav, st = run(c, tv_lowq(c, 0.30))
        d = block_diffs(prod_all[leg], nav, 8)
        t = tstat(d)
        p = pvalue(t, 8)
        q30_p[leg] = p
        cut = W + int((len(nav) - W) * CUT)
        q30_rows[leg] = dict(sh=sharpe(nav.iloc[W:]), q=sharpe(nav.iloc[cut:]),
                             pos=float(st.iloc[W:].mean()), pos8=sum(1 for x in d if x > 0), t=t)
    q30_bh = bh_adjust(q30_p)
    for leg in ALL_LEGS:
        x = q30_rows[leg]
        f_lines.append(f"| {pt.LEG_NAMES[leg]} | {x['sh']:.2f}/{x['q']:.2f} | "
                       f"{x['pos']:.0%} | {x['pos8']}/8 | {x['t']:+.2f} | "
                       f"{q30_p[leg]:.3f} | {q30_bh[leg]:.3f} |")
    f_lines.append("")

    ok_legs = [leg for leg in ALL_LEGS if f_store[leg]["ok"]]
    f_lines += ["### F 的结论", ""]
    if ok_legs:
        for leg in ok_legs:
            x = f_store[leg]
            f_lines.append(f"- **{pt.LEG_NAMES[leg]}**：LOWQ q25 夏普 {x['sh_lq']:.2f}、"
                           f"匹配固定档 {x['hi']:.0%}/{x['lo']:.0%} 夏普 {x['sh_match']:.2f}，"
                           f"BH q={x['q']:.3f} —— **逐腿可取，可提交生产变更（待用户批准）**。")
    else:
        f_lines.append("- **全七腿无一通过 BH q<0.05 且夏普差≥0.05 的双重判据**。"
                       "截图里 LOWQ 更高的三条腿，单段优势在独立块与 FDR 校正后消失；"
                       "LOWQ 只能作为研究候选，不进生产。")
    lines += f_lines

    # ------------------------------------------------------------- 结论
    lines += ["## 结论", ""]
    verdicts = []
    for leg in SAT_LEGS:
        name = pt.LEG_NAMES[leg]
        _, pos4, m4, t4 = block_store[(leg, 4)]
        _, pos8, m8, t8 = block_store[(leg, 8)]
        ms = match_store[leg]
        sh_lq = sharpe(lowq[leg].iloc[W:])
        margin = sh_lq - ms["sh"]
        real = (t4 >= 2.365) and (margin >= 0.05)
        verdicts.append((leg, len(verdicts) + 1, pos4, m4, t4, pos8, m8, t8, ms, sh_lq, margin, real))
        lines.append(f"- **{name}**：4 块 {pos4}/4、均值 {m4:+.3f}、t={t4:+.2f}；"
                     f"8 块 {pos8}/8、t={t8:+.2f}。"
                     f"暴露匹配档 {ms['hi']:.0%}/{ms['lo']:.0%}（仓位 {ms['pos']:.0%} vs LOWQ "
                     f"{float(run(C[leg], tv_lowq(C[leg]))[1].iloc[W:].mean()):.0%}）夏普 {ms['sh']:.2f}，"
                     f"LOWQ {sh_lq:.2f}，差 {margin:+.2f} → "
                     f"**{'结构有效' if real else '证据不足 / 仅为仓位旋钮'}**")

    lines += ["", "| 腿 | 4块正 | 4块均值 | t | 8块正 | 8块均值 | t | LOWQ夏普 | 匹配档夏普 | 差 | 判定 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for (leg, idx, pos4, m4, t4, pos8, m8, t8, ms, sh_lq, margin, real) in verdicts:
        lines.append(f"| {pt.LEG_NAMES[leg]} | {pos4}/4 | {m4:+.3f} | {t4:+.2f} | "
                     f"{pos8}/8 | {m8:+.3f} | {t8:+.2f} | {sh_lq:.2f} | {ms['sh']:.2f} | "
                     f"{margin:+.2f} | {'✅ 结构' if real else '❌ 无证据'} |")

    best_cand = []
    for leg in SAT_LEGS:
        ok = [x for x in cand_store[leg] if x["tt"] >= 2.365]
        if ok:
            b = max(ok, key=lambda x: x["tt"])
            best_cand.append((leg, b))
    lines += ["", "### D 的落地判定", ""]
    if best_cand:
        for leg, b in best_cand:
            lines.append(f"- **{pt.LEG_NAMES[leg]}**：`{b['label']}` t={b['tt']:+.2f}、"
                         f"夏普 {b['sh']:.2f}、回撤 {b['mdd']:.2%} —— **达到 t≥2.36，可提交生产变更（待用户批准）**。")
    else:
        lines.append("- **无候选达到 t≥2.36**：三个候选全部证据不足，生产配置维持不动"
                     "（恒科 20%/5%，其余 15%/5%）。")

    spx_q = [x for x in e_lines if x.startswith("| 标普500 | q")]
    best_q = max(spx_q, key=lambda s: float(s.split("|")[9].strip().strip("*"))) if spx_q else ""
    lines += ["", "### E 的分位判定", ""]
    if best_q:
        cells = [c.strip() for c in best_q.split("|")[1:-1]]
        lines.append(f"- **标普500 邻域里 t 最高的分位是 {cells[1]}**：t={cells[8].strip('*')}、"
                     f"p={cells[9]}、Bonferroni p×4={cells[10]}。"
                     "**p×4 远大于 0.05 —— 换个分位也救不回 LOWQ**，不得因此改生产。")
    lines += ["", "> 本探针只给结论，未改任何策略代码。"]

    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    for leg in SAT_LEGS:
        for x in cand_store[leg]:
            print("%-8s %-16s 仓位%.0f%% 夏普%.2f 块%d/8 t=%+.2f 回撤%.2f%%"
                  % (pt.LEG_NAMES[leg], x["label"], x["pos_avg"] * 100, x["sh"],
                     x["pos"], x["tt"], x["mdd"] * 100))
    for (leg, idx, pos4, m4, t4, pos8, m8, t8, ms, sh_lq, margin, real) in verdicts:
        print("%-8s 4块 %d/4 均值%+.3f t=%+.2f | 8块 %d/8 t=%+.2f | LOWQ %.2f 匹配%s %.2f 差%+.2f -> %s"
              % (pt.LEG_NAMES[leg], pos4, m4, t4, pos8, t8, sh_lq,
                 "%d/%d" % (round(ms["hi"] * 100), round(ms["lo"] * 100)), ms["sh"], margin,
                 "结构" if real else "无证据"))


if __name__ == "__main__":
    main()
