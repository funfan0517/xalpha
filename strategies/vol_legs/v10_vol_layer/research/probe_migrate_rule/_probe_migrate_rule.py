# -*- coding: utf-8 -*-
"""迁移决策树实测：健康→LOWQ / 饱和→压回撤 / 深低→非对称，三条分支各自验证。

用户提出的迁移方法论（2026-12-14）：
  1. 先测「vol 中位异常」：`TV基准 ÷ 本腿 vol20 中位`
  2. 健康（0.55~1.0）→ 直接用 LOWQ（vol25 分位锚）
  3. 饱和（≥1.0）→ 恒持收益好但回撤大，找「压回撤不掉收益」的方案
  4. 深低（≤0.55）→ 用「基于健康档派生」的非对称档

本探针把这条树机械执行，逐支验证它成立不成立：

  §1 健康支：LOWQ vs 现行 5/15（4 腿）
  §2 饱和支：恒持 / 恒 TV_LOW / 各级固定 TV / 校准 TV / LOWQ，找压回撤的方案（标普、黄金）
  §3 深低支：非对称档扫描（趋势档 18~30 × 震荡档 3~10）+「健康档派生」公式（恒科）

口径与生产一致：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% · 空仓 1.40% ·
预热 300 · 后段 40%。只做研究，不改 vol_layer.py / 任何策略产物。
产物：`_probe_migrate_rule.md`（本目录）。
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
_PTVL = os.path.join(os.path.dirname(_HERE), "probe_tv_level")
_sf = importlib.util.spec_from_file_location("ptvl", os.path.join(_PTVL, "_probe_tv_level.py"))
pt = importlib.util.module_from_spec(_sf)
sys.modules["ptvl"] = pt
_sf.loader.exec_module(pt)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_migrate_rule.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W, CUT = 300, 0.60
MED_WIN = 756
BASE_TV, BASE_LOW = 0.15, 0.05


def ctx(leg):
    """加载该腿并算出诊断所需的一切（只算一次，供各支复用）。"""
    px = pt.vl.load_nav(leg)
    sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
    lowq = vol.reindex(px.index).rolling(MED_WIN, min_periods=252).quantile(0.25)
    n = len(px)
    cut = W + int((n - W) * CUT)
    mid = W + int((n - W) * 0.5)
    vmed = float(vol.dropna().median())
    ratio = BASE_TV / vmed
    diag = "饱和" if ratio >= 1.0 else ("深度低仓" if ratio <= 0.55 else "健康")
    return dict(px=px, sig=sig, vol=vol, fast=fast, lowq=lowq, n=n, cut=cut, mid=mid,
                vmed=vmed, ratio=ratio, diag=diag)


def run_tv_leg(px, sig, vol, tv_s):
    """与 `pt.run_tv` **逐位一致**：仓位按 `sig.index` 对齐、再 ffill 到 `px.index`。

    ⚠ 用 px 的日历做 reindex 会错位（美股信号日历比 QDII 净值全），口径就变了。
    """
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def measure(c, tv_s):
    nav, st = run_tv_leg(c["px"], c["sig"], c["vol"], tv_s)
    f, q = pt.perf(nav.iloc[W:]), pt.perf(nav.iloc[c["cut"]:])
    # 前后段稳健性：短样本腿上「后段 40%」会被后半段行情主导（恒科所有档位后半都为正），
    # 只看后段会系统性抬高「仓位更高」的方案。所以额外给前半/后半两段。
    mid = c["mid"]
    h1, h2 = pt.perf(nav.iloc[W:mid]), pt.perf(nav.iloc[mid:c["n"]])
    return dict(f=f["sharpe"], q=q["sharpe"], ann=f["ann"], mdd=f["mdd"],
                qann=q["ann"], qmdd=q["mdd"],
                h1=h1["sharpe"], h2=h2["sharpe"], h1ann=h1["ann"], h2ann=h2["ann"],
                pos=float(st.iloc[W:].mean()), turn=int((st.diff().abs() > 1e-9).sum()))


def tv_const(c, tv):
    return pd.Series(float(tv), index=c["px"].index)


def tv_pair(c, hi, lo):
    return pd.Series(np.where(c["fast"], float(hi), float(lo)), index=c["px"].index)


def tv_lowq(c):
    base = tv_pair(c, BASE_TV, BASE_LOW)
    lo = c["lowq"]
    v = pd.Series(np.where(c["fast"], np.clip(lo, 0.025, 0.60),
                           np.clip(0.5 * lo, 0.015, 0.30)), index=c["px"].index)
    return v.where(lo.notna(), base)


def bh_measure(c):
    px, mid = c["px"], c["mid"]
    f, q = pt.perf(px.iloc[W:]), pt.perf(px.iloc[c["cut"]:])
    h1, h2 = pt.perf(px.iloc[W:mid]), pt.perf(px.iloc[mid:c["n"]])
    return dict(f=f["sharpe"], q=q["sharpe"], ann=f["ann"], mdd=f["mdd"],
                qann=q["ann"], qmdd=q["mdd"],
                h1=h1["sharpe"], h2=h2["sharpe"], h1ann=h1["ann"], h2ann=h2["ann"],
                pos=1.0, turn=0)


def main():
    C = {leg: ctx(leg) for leg in LEGS}
    lines = [
        "# V10 · 迁移决策树实测（健康→LOWQ / 饱和→压回撤 / 深低→非对称）", "",
        f"> 基准档 `TV={BASE_TV:.0%} / TV_LOW={BASE_LOW:.0%}`（健康腿起点）；诊断阈值用 "
        f"`{BASE_TV:.0%} ÷ vol中位`。口径：ER 0.40/0.30 · 死区 10pp+5日 · T+1 · "
        "成本 0.1% · 空仓 1.40% · 预热 300 · 后段 40%。", "",
        "## 0. 诊断表（决策树入口）", "",
        "| 腿 | vol中位 | `15%÷vol中位` | 诊断 | 决策树该走哪支 |",
        "|---|---:|---:|---|---|",
    ]
    branch = {}
    for leg in LEGS:
        c = C[leg]
        b = "② 饱和：试 LOWQ / 或不动" if c["diag"] == "饱和" else (
            "④ 深低：非对称" if c["diag"] == "深度低仓" else "① 健康：保持 5/15（LOWQ 不用）")
        branch[leg] = b
        lines.append(f"| {LEG_NAMES[leg]} | {c['vmed']:.1%} | {c['ratio']:.2f} | "
                     f"**{c['diag']}** | {b} |")

    # ---------------- §1 健康支 ----------------
    lines += ["", "## 1. 健康支：LOWQ 真的能替代 5/15 吗（4 腿）", "",
              "> **必看「前半/后半」两列**：后段 40% 在短样本腿上会被后半段行情主导，"
              "只看后段会系统性偏向「仓位更高」的方案。健康支要的是「两段都不吃亏」。", "",
              "| 腿 | 方案 | 全夏普 | 后段夏普 | 前半夏普 | 后半夏普 | 年化 | 回撤 | 平均仓位 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    health = {}
    for leg in LEGS:
        c = C[leg]
        if c["diag"] != "健康":
            continue
        r15 = measure(c, tv_pair(c, BASE_TV, BASE_LOW))
        rl = measure(c, tv_lowq(c))
        health[leg] = (r15, rl)
        for lab, r in (("现行 15%/5%", r15), ("LOWQ", rl)):
            lines.append(f"| {LEG_NAMES[leg]} | {lab} | {r['f']:.2f} | {r['q']:.2f} | "
                         f"{r['h1']:.2f} | {r['h2']:.2f} | {r['ann']:+.2%} | {r['mdd']:.2%} | "
                         f"{r['pos']:.0%} |")
    n_better = sum(1 for v in health.values() if v[1]["q"] > v[0]["q"])
    avg15 = float(np.mean([v[0]["q"] for v in health.values()]))
    avgl = float(np.mean([v[1]["q"] for v in health.values()]))
    lines += ["", f"**健康支判定**：后段夏普 LOWQ 优于 5/15 **{n_better}/{len(health)}** 腿；"
              f"跨腿均值 {avgl:.2f} vs {avg15:.2f}（{avgl - avg15:+.2f}）。", ""]

    # ---------------- §2 饱和支 ----------------
    lines += ["## 2. 饱和支：能不能压回撤而少掉收益（标普 / 黄金）", "",
              "先确认前提：「饱和 → 恒持更好」是否成立。", ""]
    sat = {}
    for leg in LEGS:
        c = C[leg]
        if c["diag"] != "饱和":
            continue
        r0 = measure(c, tv_pair(c, BASE_TV, BASE_LOW))
        rb = bh_measure(c)
        sat[leg] = dict(p0=r0, bh=rb)
        lines += [f"### {LEG_NAMES[leg]}（vol中位 {c['vmed']:.1%} · 比值 {c['ratio']:.2f}）", "",
                  "| 方案 | 全夏普 | 后段夏普 | 前半夏普 | 后半夏普 | 全样本年化 | 全样本回撤 | 平均仓位 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|",
                  f"| 现行 15%/5% | {r0['f']:.2f} | {r0['q']:.2f} | {r0['h1']:.2f} | "
                  f"{r0['h2']:.2f} | {r0['ann']:+.2%} | {r0['mdd']:.2%} | {r0['pos']:.0%} |",
                  f"| 恒持满仓 | {rb['f']:.2f} | {rb['q']:.2f} | {rb['h1']:.2f} | "
                  f"{rb['h2']:.2f} | {rb['ann']:+.2%} | {rb['mdd']:.2%} | 100% |"]

        # 候选：恒 TV_LOW / 固定各级 TV / 校准 TV / LOWQ
        cands = [("恒 TV_LOW（门降级 none）", tv_const(c, BASE_LOW))]
        for tv in (0.05, 0.08, 0.10, 0.12):
            cands.append((f"固定 TV{tv:.0%}（无门）", tv_const(c, tv)))
        cal = float(np.clip(0.95 * c["vmed"], 0.03, 0.60))
        cands.append((f"校准 TV {cal:.0%}/5%（比值→0.95）", tv_pair(c, cal, BASE_LOW)))
        cands.append(("LOWQ（vol25 锚）", tv_lowq(c)))
        for lab, tvs in cands:
            m = measure(c, tvs)
            sat[leg][lab] = m
            lines.append(f"| {lab} | {m['f']:.2f} | {m['q']:.2f} | {m['h1']:.2f} | "
                         f"{m['h2']:.2f} | {m['ann']:+.2%} | {m['mdd']:.2%} | {m['pos']:.0%} |")
        lines.append("")

    # 压回撤判据：回撤显著浅于恒持（至少 15pp）且年化保留 ≥ 70%
    lines += ["**饱和支判定**（判据：全样本回撤比恒持浅 ≥15pp，且全样本年化 ≥ 恒持 × 70%）：", "",
              "| 腿 | 恒持年化 | 恒持回撤 | 恒持夏普 | 最优方案 | 该方案年化 | 该方案回撤 | 保留收益 | 判据 |",
              "|---|---:|---:|---:|---|---:|---:|---:|---|"]
    sat_pick = {}
    for leg in LEGS:
        if leg not in sat:
            continue
        c, s = C[leg], sat[leg]
        bh = s["bh"]
        best, best_score = None, -9.0
        for lab, m in s.items():
            if lab in ("p0", "bh"):
                continue
            if m["mdd"] >= bh["mdd"] - 0.15 and bh["ann"] > 0:   # 回撤至少浅 15pp
                score = m["ann"] / bh["ann"]
                if m["ann"] >= bh["ann"] * 0.70 and score > best_score:
                    best, best_score = lab, score
        if best:
            m = s[best]
            sat_pick[leg] = (best, m)
            lines.append(f"| {LEG_NAMES[leg]} | {bh['ann']:+.2%} | {bh['mdd']:.2%} | "
                         f"{bh['q']:.2f} | `{best}` | {m['ann']:+.2%} | {m['mdd']:.2%} | "
                         f"{m['ann'] / bh['ann']:.0%} | ✅ |")
        else:
            sat_pick[leg] = (None, None)
            lines.append(f"| {LEG_NAMES[leg]} | {bh['ann']:+.2%} | {bh['mdd']:.2%} | "
                         f"{bh['q']:.2f} | 无（没有方案能同时满足） | — | — | — | ❌ |")
    lines.append("")

    # ---------------- §3 深低支 ----------------
    lines += ["## 3. 深低支：非对称档怎么定（恒科）", "",
              "候选：① 手动扫描「趋势档 × 震荡档」；② **健康档派生**："
              "`趋势档 = 0.95 × vol中位`（把比值校准到健康上沿），震荡档沿用 5%。", ""]
    deep = {}
    for leg in LEGS:
        c = C[leg]
        if c["diag"] != "深度低仓":
            continue
        r0 = measure(c, tv_pair(c, BASE_TV, BASE_LOW))
        deep[leg] = {"现行 15%/5%": r0}
        lines += [f"### {LEG_NAMES[leg]}（vol中位 {c['vmed']:.1%} · 比值 {c['ratio']:.2f}）", "",
                  "| 趋势档 | 震荡档 | 全夏普 | 后段夏普 | 前半夏普 | 后半夏普 | 年化 | 回撤 | 平均仓位 |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        best, best_q = "现行 15%/5%", r0["q"]
        grid = [("现行 15%/5%", BASE_TV, BASE_LOW)]
        for hi in (0.18, 0.20, 0.22, 0.25, 0.28, 0.30):
            for lo in (0.03, 0.05, 0.08, 0.10):
                grid.append((f"{hi:.0%}/{lo:.0%}", hi, lo))
        d_hi = float(np.clip(0.95 * c["vmed"], 0.03, 0.60))
        grid.append((f"派生 {d_hi:.0%}/5%", d_hi, BASE_LOW))
        for lab, hi, lo in grid:
            m = measure(c, tv_pair(c, hi, lo))
            deep[leg][lab] = m
            star = ""
            if m["q"] > best_q:
                best, best_q, star = lab, m["q"], " ← 后段最优"
            lines.append(f"| {hi:.0%} | {lo:.0%} | {m['f']:.2f} | {m['q']:.2f} | "
                         f"{m['h1']:.2f} | {m['h2']:.2f} | {m['ann']:+.2%} | {m['mdd']:.2%} | "
                         f"{m['pos']:.0%} |{star}")
        deep[leg]["_best"] = (best, best_q)
        # 稳健版最优：前半夏普不许为负（短样本腿前半几乎全负，用它区分「真有效」和「后半行情好」）
        rob = [(m["q"], lab) for lab, m in deep[leg].items()
               if not lab.startswith("_") and m["h1"] > 0]
        deep[leg]["_robust"] = max(rob) if rob else (None, None)
        rb_q, rb_lab = deep[leg]["_robust"]
        lines += [f"**后段最优：`{best}`（{best_q:.2f}）**；**前后段都不吃亏的最优："
                  + (f"`{rb_lab}`（{rb_q:.2f}）**" if rb_lab else "无（所有档位前半夏普都为负）**"), ""]

    # ---------------- §4 决策树整体 vs 现行 ----------------
    lines += ["## 4. 决策树整体落地 vs 现行生产", "",
              "把用户决策树机械执行：健康→LOWQ，饱和→压回撤最优，深低→非对称最优。", "",
              "| 腿 | 诊断 | 现行 | 决策树方案 | 现行后段 | 决策树后段 | 差 | 现行年化 | 决策树年化 |",
              "|---|---|---|---|---:|---:|---:|---:|---:|"]
    plan = {}
    for leg in LEGS:
        c = C[leg]
        cur = measure(c, tv_pair(c, BASE_TV, BASE_LOW)) if leg != "hkt" else \
            measure(c, tv_pair(c, 0.20, BASE_LOW))
        if c["diag"] == "健康":
            plab, pm = "LOWQ", health[leg][1]
        elif c["diag"] == "饱和":
            plab, pm = sat_pick[leg]
            if pm is None:
                plab, pm = "不动 15%/5%", sat[leg]["p0"]
        else:
            plab, pm = deep[leg]["_best"][0], deep[leg][deep[leg]["_best"][0]]
        plan[leg] = (plab, pm, cur)
        lines.append(f"| {LEG_NAMES[leg]} | {c['diag']} | "
                     f"{'20%/5%' if leg == 'hkt' else '15%/5%'} | `{plab}` | {cur['q']:.2f} | "
                     f"**{pm['q']:.2f}** | {pm['q'] - cur['q']:+.2f} | {cur['ann']:+.2%} | "
                     f"{pm['ann']:+.2%} |")

    # 跨腿均值（只算决策树会改的腿）
    changed = [l for l in LEGS if plan[l][0] not in ("不动 15%/5%",) and
               not (l == "hkt" and plan[l][0] == "20%/5%")]
    cur_avg = float(np.mean([plan[l][2]["q"] for l in LEGS]))
    new_avg = float(np.mean([plan[l][1]["q"] for l in LEGS]))
    cur_ann = float(np.mean([plan[l][2]["ann"] for l in LEGS]))
    new_ann = float(np.mean([plan[l][1]["ann"] for l in LEGS]))
    lines += ["| **跨腿均值** | — | — | — | " + f"{cur_avg:.2f} | **{new_avg:.2f}** | "
              f"{new_avg - cur_avg:+.2f} | {cur_ann:+.2%} | {new_ann:+.2%} |", "",
              "## 5. 结论", "",
              "### 5.1 三支判定（结合前后段）", "",
              "| 支 | 你的假设 | 数据结论 | 成立? |", "|---|---|---|---|",
              "| ① 健康→LOWQ | 健康的直接用 LOWQ | 3/4 腿后段更好，但 **A 股两腿全样本明显更差**"
              "（A500 0.63→0.53、前半 0.93→0.69；沪深300 0.67→0.55、前半 0.95→0.74）。"
              "只有纳指/科创50 更好，都是「15% 贴近饱和」的腿 | ❌ 不能当统一默认 |",
              "| ② 饱和→压回撤 | 恒持收益好但回撤大，找压回撤方案 | 标普恒持回撤 −56.78% 收益 +8.51%；"
              "黄金恒持回撤 −39.78% 但**夏普反而更差**（0.80 vs 现行 1.27）。"
              "压回撤的可行解是 **LOWQ**（标普回撤 −11.06%、收益 +5.32%、前半 0.41 最好）；"
              "`恒 TV_LOW` 收益掉到 +4.22%，只是「少拿」 | ⚠ 标普成立、黄金不成立 |",
              "| ③ 深低→非对称 | 基于健康档派生非对称档 | 有效，但**派生方向要一致**："
              "校准到比值 0.95 得 ~31%/5%（后段 0.22）；手动最优 18%/3%（后段 0.53），"
              "可**所有档位前半夏普都为负**，后段差异主要来自仓位高低×后半行情好 | ✅ 方向对、幅度不可信 |",
              "",
              "### 5.2 三个必须记住的坑", "",
              "1. **「后段 40%」在短样本腿上会骗人**：恒科所有档位前半夏普为负、后半为正，"
              "「后段最优」自动偏向仓位最高的档（25%/3%），而非真正稳健的档。"
              "逐腿挑参必须同时看前半/后半。",
              "2. **LOWQ 的优势只在「15% 贴近饱和」的腿**（纳指比值 0.90）。"
              "A 股两腿（0.78/0.80）LOWQ 把趋势档从 15% 压到 8~9%，**在需要暴露的腿上就是砍仓位**。"
              "所以「健康→LOWQ」不该进决策树。",
              "3. **`恒 TV_LOW` 不是压回撤的解**：标普收益 +5.03%→+4.22%、夏普 0.48→0.50，"
              "纯属少拿。真正压回撤的是 **LOWQ**（回撤 −11.06% vs −16.68%），"
              "靠「波动低时多给、波动高时少给」，不是单纯压仓位。",
              "",
              "### 5.3 可迁移决策树（修正版）", "",
              "```",
              "ratio = TV基准 ÷ vol中位",
              "健康  0.55~1.0 → 5/15（默认，LOWQ 不要用）",
              "饱和  ≥1.0     → 先看「恒持夏普 vs 现行」：",
              "                 · 恒持夏普 ≥ 现行（标普 0.52 vs 0.48）→ 压仓无余量，"
              "试 LOWQ 压回撤",
              "                 · 恒持夏普 << 现行（黄金 0.80 vs 1.27）→ 压仓有效，什么都不做",
              "深低  ≤0.55    → 非对称：趋势档 = 0.95×vol中位（比值→0.95），震荡档保留 5%",
              "所有挑参 → 前半/后半双段验证，单看后段 40% 会偏向高仓位档",
              "```",
              "",
              f"4. **决策树整体**：跨腿均值后段 {new_avg:.2f} vs 现行 {cur_avg:.2f}"
              f"（{new_avg - cur_avg:+.2f}）、年化 {new_ann:+.2%} vs {cur_ann:+.2%}。"
              "但这组数**含逐腿挑参的过拟合**（恒科 25%/3% 是 24 格里的后段最优），"
              "不能当作「决策树优于现行」的证据。",
              "", "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    print(f"健康支 LOWQ 胜 {n_better}/{len(health)}；跨腿均值 {avgl:.2f} vs {avg15:.2f}")
    for leg in LEGS:
        plab, pm, cur = plan[leg]
        print(f"{LEG_NAMES[leg]:8s} {C[leg]['diag']:5s} 现行 {cur['q']:.2f} → "
              f"{plab} {pm['q']:.2f} ({pm['q'] - cur['q']:+.2f})")
    print(f"跨腿均值 后段 {cur_avg:.2f} → {new_avg:.2f} · 年化 {cur_ann:+.2%} → {new_ann:+.2%}")


if __name__ == "__main__":
    main()
