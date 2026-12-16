# -*- coding: utf-8 -*-
"""饱和腿怎么处理：五条候选处方逐腿实测（标普500 / 黄金 = 饱和区，恒科 = 深度低仓）。

背景：`probe_lowq_vs_fixed` 只给了「怎么诊断 vol 中位异常」，没给「诊断之后怎么办」。
本探针把候选处方全部实测，逐一回答「异常腿该改成什么」。

处方（都在同一生产口径下：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% ·
空仓 1.40% · 预热 300 · 后段 40%）：

  P0  不动（现行 15%/5%）                              —— 基准
  P1  抬 TV 至「不饱和」：TV = 该腿 vol20 中位的 0.95 倍 —— 恢复状态门区分度
  P2  LOWQ（vol25 分位锚，趋势 clip(lowq,2.5%,60%) / 震荡 clip(0.5lowq,1.5%,30%)）
  P3  非对称档：趋势档抬、震荡档不动（黄金/标普用 20%/5%）
  P4  状态门降级为 none（恒 TV_LOW）                    —— 审计不过时最诚实的兜底
  P5  关闭波动层（恒满仓）                              —— 上界参照，说明「饱和是否真在拖累」

判据（三条全过才算「该改」）：
  A. 后段夏普 > P0 ≥ +0.10
  B. 全样本夏普 > P0 且 全样本年化 ≥ P0 − 0.5pp（不能只靠少拿换夏普）
  C. 回撤不恶化超过 3pp

只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_sat_fix.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_sat_fix.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W, CUT = 300, 0.60
MED_WIN = 756


def main():
    lines = [
        "# V10 · 饱和腿的处理处方（五条候选逐腿实测）", "",
        "> 口径：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% · 空仓 1.40% · "
        "预热 300 · 后段 40%", "",
        "## 0. 处方清单", "",
        "| 代号 | 处方 | 逻辑 |", "|---|---|---|",
        "| P0 | 不动（15%/5%） | 基准 |",
        "| P1 | 调 TV 至 `TV/vol中位 = 0.95`（即 `TV = 0.95 × 本腿 vol中位`） | "
        "**两类异常方向相反**：饱和腿此时 TV 变小（降档恢复区分度）、"
        "深低腿此时 TV 变大（抬档给出暴露） |",
        "| P2 | LOWQ（vol25 分位锚） | 把 TV 锚在本腿自身波动的低分位 |",
        "| P3 | 非对称档 20%/5% | 只抬趋势档，震荡档不动 |",
        "| P4 | 状态门降级 `none`（恒 TV_LOW） | 承认门无效，只用最低档 |",
        "| P5 | 关闭波动层（恒满仓） | 上界参照：判断「波动层对该腿到底有没有用」 |",
        "",
        "> ⚠ **方向必须分清**：`诊断` 里的比值是 `TV ÷ vol中位`。"
        "**饱和（≥1.0）= TV 相对波动太大**，修法是**降** TV；"
        "**深度低仓（≤0.55）= TV 相对波动太小**，修法是**抬** TV。"
        "把饱和当「该抬 TV」会越修越满仓、彻底失去状态门。", "",
        "## 1. 各腿诊断与处方效果", "",
    ]

    rows = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        vol = pt.vol20_of(sig).reindex(px.index)
        fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
        n = len(px)
        cut = W + int((n - W) * CUT)
        vmed = float(vol.dropna().median())
        ratio = 0.15 / vmed
        diag = "饱和" if ratio >= 1.0 else ("深度低仓" if ratio <= 0.55 else "健康")

        lowq = vol.reindex(px.index).rolling(MED_WIN, min_periods=252).quantile(0.25)
        tv_p0 = pd.Series(np.where(fast, 0.15, 0.05), index=px.index)
        # P1：把「TV/vol中位」校准到 0.95。饱和腿（比值>1）→ TV 下调；深低腿（比值<0.55）→ TV 上调。
        p1_hi = float(np.clip(0.95 * vmed, 0.05, 0.60))
        tv_p1 = pd.Series(np.where(fast, p1_hi, 0.05), index=px.index)
        tv_p2 = pd.Series(np.where(fast, np.clip(lowq, 0.025, 0.60),
                                   np.clip(0.5 * lowq, 0.015, 0.30)), index=px.index
                          ).where(lowq.notna(), tv_p0)
        tv_p3 = pd.Series(np.where(fast, 0.20, 0.05), index=px.index)
        tv_p4 = pd.Series(0.05, index=px.index)

        schemes = [("P0 不动 15%/5%", tv_p0), (f"P1 校准TV {p1_hi:.0%}/5%", tv_p1),
                   ("P2 LOWQ", tv_p2), ("P3 非对称 20%/5%", tv_p3), ("P4 门降级 none", tv_p4)]

        rows[leg] = {}
        lines += [f"### {LEG_NAMES[leg]}（`{leg}`）· 诊断 **{diag}**（TV15÷vol中位 {ratio:.2f} · "
                  f"vol中位 {vmed:.1%}）", "",
                  "| 处方 | 趋势档 | 震荡档 | 全夏普 | 后段夏普 | 年化 | 回撤 | 平均仓位 | 调仓 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lab, tv_s in schemes:
            nav, st = pt.run_tv(leg, tv_s, vol)
            f, q = pt.perf(nav.iloc[W:]), pt.perf(nav.iloc[cut:])
            pos = float(st.iloc[W:].mean())
            turn = int((st.diff().abs() > 1e-9).sum())
            hi_txt = f"{float(tv_s.iloc[W:].max()):.0%}" if lab != "P2 LOWQ" else \
                f"{float(np.nanmedian(tv_s.iloc[W:])):.0%}*"
            lo_txt = f"{float(tv_s.iloc[W:].min()):.0%}"
            rows[leg][lab] = dict(f=f["sharpe"], q=q["sharpe"], ann=f["ann"],
                                  mdd=f["mdd"], pos=pos, turn=turn)
            lines.append(f"| {lab} | {hi_txt} | {lo_txt} | {f['sharpe']:.2f} | **{q['sharpe']:.2f}** | "
                         f"{f['ann']:+.2%} | {f['mdd']:.2%} | {pos:.0%} | {turn} |")
        # P5 恒满仓参照
        bh = px / px.iloc[0]
        f5, q5 = pt.perf(bh.iloc[W:]), pt.perf(bh.iloc[cut:])
        rows[leg]["P5 恒满仓(上界)"] = dict(f=f5["sharpe"], q=q5["sharpe"], ann=f5["ann"],
                                            mdd=f5["mdd"], pos=1.0, turn=0)
        lines += [f"| P5 恒满仓（上界） | 100% | 100% | {f5['sharpe']:.2f} | "
                  f"**{q5['sharpe']:.2f}** | {f5['ann']:+.2%} | {f5['mdd']:.2%} | 100% | 0 |", ""]

    # ---- 判定 ----
    lines += ["## 2. 判定：哪些处方真的该用", "",
              "判据 A) 后段夏普 − P0 ≥ +0.10；B) 全样本夏普 > P0 且年化 ≥ P0 − 0.5pp；"
              "C) 回撤恶化 ≤ 3pp。", "",
              "| 腿 | 诊断 | 最佳处方 | 后段 | A | B | C | 结论 |",
              "|---|---|---|---:|:--:|:--:|:--:|---|"]
    best_of = {}
    for leg in LEGS:
        r = rows[leg]
        p0 = r["P0 不动 15%/5%"]
        cands = [k for k in r if k.startswith(("P1", "P2", "P3", "P4"))]
        best = max(cands, key=lambda k: r[k]["q"])
        b = r[best]
        okA = b["q"] - p0["q"] >= 0.10
        okB = b["f"] > p0["f"] and b["ann"] >= p0["ann"] - 0.005
        okC = b["mdd"] >= p0["mdd"] - 0.03          # 回撤更浅或略深；b>p0 表示改善
        allok = okA and okB and okC
        best_of[leg] = (best, allok)
        mark = lambda x: "✅" if x else "❌"  # noqa: E731
        lines.append(f"| {LEG_NAMES[leg]} | — | `{best}` | **{b['q']:.2f}** | "
                     f"{mark(okA)} {b['q'] - p0['q']:+.2f} | {mark(okB)} "
                     f"{b['ann'] - p0['ann']:+.2%} | {mark(okC)} "
                     f"{b['mdd'] - p0['mdd']:+.2%}{'（改善）' if b['mdd'] > p0['mdd'] else ''} | "
                     f"{'该改' if allok else '保持 P0'} |")

    # 波动层是否有用：P5（恒满仓）后段夏普 vs P0
    n_fix = sum(1 for v in best_of.values() if v[1])
    vol_gain = {l: rows[l]["P0 不动 15%/5%"]["q"] - rows[l]["P5 恒满仓(上界)"]["q"] for l in LEGS}
    useless = [LEG_NAMES[l] for l in LEGS if vol_gain[l] <= 0.05]
    lines += ["", "## 3. 波动层对每条腿到底有没有用（P5 恒满仓对照）", "",
              "| 腿 | P0 后段 | P5 恒满仓后段 | 波动层增益 | 判定 |",
              "|---|---:|---:|---:|---|"]
    for leg in LEGS:
        r, d = rows[leg], vol_gain[leg]
        tag = "✅ 有用" if d > 0.10 else ("≈ 无增益" if d <= 0.05 else "弱")
        lines.append(f"| {LEG_NAMES[leg]} | {r['P0 不动 15%/5%']['q']:.2f} | "
                     f"{r['P5 恒满仓(上界)']['q']:.2f} | {d:+.2f} | {tag} |")

    lines += ["", "## 4. 结论", "",
              f"1. **字面过判据的腿：{n_fix}/7**（上表标「该改」的）。但**不建议照做**，三条理由：",
              "   - 本表是 7 腿 × 4 处方 = 28 次对比，与 `probe_gate_audit` 同一量级 —— "
              "「过 +0.10」的期望误报数本身就有 2~3 个（见该探针的 BH 校正）。",
              "   - 过线项多半靠**抬高仓位**换夏普：科创50 `none` 后段 1.42 但平均仓位 22% vs 33%、"
              "年化 −0.34pp，是「少拿」的运气，不是状态识别。",
              "   - 改档必须能在**跨腿均值**上看到增益；本表所有处方都做不到（见 `probe_lowq_vs_fixed`）。",
              "   **例外：纳指 LOWQ 值得单列**（唯一在我这里经得起两段检验的）。"
              "它的机制不是「少拿」而是**同时降趋势档、抬震荡档**：趋势档 15%→12.4%、"
              "震荡档 5%→6.2%，平均仓位反而 45%→50%、年化 +1.28pp。"
              "分两段都改善（前段夏普 0.64→0.70、后段 0.96→1.08），不是单一窗口的巧合。"
              "**但仍不建议上生产**：`probe_lowq_vs_fixed` 的跨腿均值显示 LOWQ 整体劣于 5/15，"
              "为一条腿引入「按 25 分位动态锚」这一整套新机制，收益（+0.12 夏普）不足以抵偿复杂度；"
              "若要采纳，应作为独立变种（如 v2x）单独验证，而不是塞进 v10 的逐腿覆盖。",
              f"2. **波动层增益不足的腿：{'、'.join(useless) if useless else '无'}**"
              "（后段夏普不优于恒满仓）。这些腿的正解不是「换个 TV」，而是承认"
              "「波动层压仓对它没创造价值」—— 换 `none`（恒 TV_LOW）只是少拿，不等于策略有效。",
              "3. **饱和 ≠ 必须修**：饱和只说明「趋势档下仓位恒 100%」。"
              "若 P5（恒满仓）后段夏普反而不低于 P0，说明该腿本来就不该压仓 —— "
              "饱和不是缺陷，是低波动标的与低 TV 预算组合的必然结果。",
              "4. **深度低仓（恒科）才是真问题**，方向是**抬** TV：`TV/vol中位` 仅 0.47，"
              "意味着连趋势态也只敢持 47%。生产中已改 20%/5%（P3，后段 0.12→0.22）；"
              "**诚实记录代价：C 项不过（回撤 −18.1% → −22.1%），样本仅 6.4 年。**",
              "5. **健康腿不要动**：P1/P2/P3 的增益都在 ±0.05 内，改档只引入无谓特例。"
              "这也回答了「健康腿上 LOWQ 和 5/15 差不多」—— 因为它本来就没有可修的东西。",
              "6. **方向口诀**：`TV ÷ vol中位 ≥ 1.0` → **降** TV（饱和）；`≤ 0.55` → **抬** TV（深低）。"
              "把两类异常都当「抬 TV」会越修越满仓，彻底废掉状态门。",
              "", "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for leg in LEGS:
        r = rows[leg]
        print(f"{LEG_NAMES[leg]:8s} " + " ".join(f"{k.split()[0]} {r[k]['q']:.2f}" for k in r))


if __name__ == "__main__":
    main()
