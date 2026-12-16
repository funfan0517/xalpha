# -*- coding: utf-8 -*-
"""逐腿 TV 标定：LOWQ（vol25 分位锚）两档取值与效果，同尺对比固定 5/10、5/15、10/20、5/20。

回答两个问题：
1) 「vol 中位异常」到底该怎么判定？—— 给出可操作判据：固定 TV ÷ 该腿 vol20 中位，
   落在饱和区（≥1.0，趋势档长期满仓）或深度低仓区（≤0.55）即为「固定 TV 对该腿没区分度」。
2) LOWQ 的动态两档实际取值是多少、效果如何？与三个固定档并排读。

LOWQ 定义（与 `probe_tv_optimize` / `probe_tv_continuous` 完全一致）：
    lowq  = vol20 的 3 年（756 日）滚动 25 分位
    趋势档 = clip(lowq,    2.5%, 60%)
    震荡档 = clip(0.5×lowq, 1.5%, 30%)
即「TV 锚在本腿自身波动的低分位」，两档都随行就市。

其余口径与生产一致：ER 0.40/0.30 滞回 · 幅度死区 10pp + 时间死区 5 日 · T+1 收盘成交 ·
单边 0.1% · 空仓 1.40% · 预热 300 根 · 后段 40%。
只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_lowq_vs_fixed.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_lowq_vs_fixed.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W, CUT = 300, 0.60
MED_WIN = 756
FIXED = (("ER5/10", 0.05, 0.10), ("ER5/15", 0.05, 0.15),
         ("ER10/20", 0.10, 0.20), ("ER5/20", 0.05, 0.20))
SCHEMES = [c[0] for c in FIXED] + ["LOWQ"]


def main():
    lines = [
        "# V10 · 逐腿 TV 标定：LOWQ vs 固定四档（7 腿实测）", "",
        f"> 口径：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% · 空仓 1.40% · "
        f"预热 300 · 后段 40%", "",
        "## 0. 「vol 中位异常」的可操作判据", "",
        "固定 TV 的意义是「状态门在高/低档之间调风险预算」。若某腿的 vol20 中位使 "
        "`TV/vol20` 长期停在 100%（饱和）或长期极低，**固定 TV 对该腿就失去了区分度**：", "",
        "- **饱和区**：`TV ÷ 本腿 vol20 中位 ≥ 1.0` —— 趋势档下仓位恒为 100%，状态门形同虚设。",
        "- **深度低仓区**：`TV ÷ 本腿 vol20 中位 ≤ 0.55` —— 仓位恒低，档位差异被波动本身淹没。",
        "- 健康区：`0.55 < 比值 < 1.0`，TV 真正在起作用。", "",
        "LOWQ 就是针对异常的动态解法：把 TV 锚在该腿自身 vol 的 25 分位，而不是全池固定值。", "",
        "## 1. 各腿 vol20 分布与饱和诊断", "",
        "| 腿 | vol中位 | vol25 | vol75 | 现vol | TV15÷中位 | 诊断 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    px_all, sig_all, vol_all = {}, {}, {}
    ratios = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        vol = pt.vol20_of(sig).reindex(px.index)
        px_all[leg], sig_all[leg], vol_all[leg] = px, sig, vol
        v = vol.dropna()
        med = float(v.median())
        r = 0.15 / med
        ratios[leg] = r
        if r >= 1.0:
            diag = "⚠ 饱和（趋势档恒满仓）"
        elif r <= 0.55:
            diag = "⚠ 深度低仓"
        else:
            diag = "健康"
        lines.append(f"| {LEG_NAMES[leg]} | {med:.1%} | {float(v.quantile(.25)):.1%} | "
                     f"{float(v.quantile(.75)):.1%} | {float(v.iloc[-1]):.1%} | {r:.2f} | {diag} |")

    # ---- 2. 逐腿四档 + LOWQ ----
    rows = {}
    lines += ["", "## 2. 逐腿效果（全/后段夏普 · 年化 · 回撤 · 平均仓位 · 调仓）", ""]
    for leg in LEGS:
        px, sig, vol = px_all[leg], sig_all[leg], vol_all[leg]
        fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
        n = len(px)
        cut = W + int((n - W) * CUT)
        lowq = vol.reindex(px.index).rolling(MED_WIN, min_periods=252).quantile(0.25)
        hi_lowq = np.clip(lowq, 0.025, 0.60)
        lo_lowq = np.clip(0.5 * lowq, 0.015, 0.30)
        tv_map = {lab: pd.Series(np.where(fast, hi, lo), index=px.index) for lab, lo, hi in FIXED}
        tv_map["LOWQ"] = pd.Series(np.where(fast, hi_lowq, lo_lowq), index=px.index
                                   ).where(lowq.notna(),
                                           pd.Series(np.where(fast, 0.15, 0.05), index=px.index))
        # LOWQ 实际两档取值（预热后中位）
        lowq_hi_med = float(np.nanmedian(hi_lowq.iloc[W:]))
        lowq_lo_med = float(np.nanmedian(lo_lowq.iloc[W:]))

        rows[leg] = {}
        lines += [f"### {LEG_NAMES[leg]}（`{leg}`）", "",
                  f"LOWQ 实际两档（预热后中位）：趋势 **{lowq_hi_med:.1%}** / 震荡 **{lowq_lo_med:.1%}**"
                  f"　（对比固定 15% / 5%）", "",
                  "| 方案 | 趋势档 | 震荡档 | 全夏普 | 后段夏普 | 年化 | 回撤 | 平均仓位 | 调仓 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lab in SCHEMES:
            nav, st = pt.run_tv(leg, tv_map[lab], vol)
            f, q = pt.perf(nav.iloc[W:]), pt.perf(nav.iloc[cut:])
            pos = float(st.iloc[W:].mean())
            turn = int((st.diff().abs() > 1e-9).sum())
            if lab == "LOWQ":
                hi_s, lo_s = f"{lowq_hi_med:.1%}*", f"{lowq_lo_med:.1%}*"
            else:
                d = dict((c[0], (c[1], c[2])) for c in FIXED)
                lo_s, hi_s = f"{d[lab][0]:.0%}", f"{d[lab][1]:.0%}"
            rows[leg][lab] = dict(f=f["sharpe"], q=q["sharpe"], ann=f["ann"], mdd=f["mdd"],
                                  pos=pos, turn=turn, hi=hi_s, lo=lo_s)
            lines.append(f"| {lab} | {hi_s} | {lo_s} | {f['sharpe']:.2f} | **{q['sharpe']:.2f}** | "
                         f"{f['ann']:+.2%} | {f['mdd']:.2%} | {pos:.0%} | {turn} |")
        lines.append("")

    # ---- 3. 总表 ----
    lines += ["## 3. 总表：全样本 / 后段夏普", "",
              "| 腿 | 5/10 | 5/15 | 10/20 | 5/20 | LOWQ | LOWQ vs 5/15 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    better = 0
    for leg in LEGS:
        r = rows[leg]
        d = r["LOWQ"]["q"] - r["ER5/15"]["q"]
        better += d > 0
        tag = f"{d:+.2f} {'✅' if d > 0.05 else ('≈' if abs(d) <= 0.05 else '❌')}"
        lines.append(f"| {LEG_NAMES[leg]} | {r['ER5/10']['f']:.2f}/{r['ER5/10']['q']:.2f} | "
                     f"**{r['ER5/15']['f']:.2f}/{r['ER5/15']['q']:.2f}** | "
                     f"{r['ER10/20']['f']:.2f}/{r['ER10/20']['q']:.2f} | "
                     f"{r['ER5/20']['f']:.2f}/{r['ER5/20']['q']:.2f} | "
                     f"{r['LOWQ']['f']:.2f}/{r['LOWQ']['q']:.2f} | {tag} |")

    avg = {lab: float(np.mean([rows[lg][lab]["q"] for lg in LEGS])) for lab in SCHEMES}
    avgf = {lab: float(np.mean([rows[lg][lab]["f"] for lg in LEGS])) for lab in SCHEMES}
    lines += ["| **跨腿均值** | " + " | ".join(f"{avgf[l]:.2f}/{avg[l]:.2f}" for l in SCHEMES)
              + " | — |", "",
              "> `*` = LOWQ 的动态档位，表内为中位数；实际逐日随本腿 vol25 分位漂移。", "",
              "## 4. 结论", "",
              f"1. **LOWQ 后段只在 {better}/7 腿赢 5/15**，跨腿均值后段 {avg['LOWQ']:.2f} vs "
              f"5/15 的 {avg['ER5/15']:.2f}（{avg['LOWQ'] - avg['ER5/15']:+.2f}）。"
              "它相对旧基线 ER10/20 的「4/7 双升」优势，在 5/15 基线下基本消失 —— "
              "因为 5/15 本身已经把 TV 压到低档，LOWQ 的「保守化」与它重叠。",
              f"2. **LOWQ 的代价是年化**：跨腿全样本年化均值 "
              f"{np.mean([rows[l]['LOWQ']['ann'] for l in LEGS]):+.2%} vs "
              f"5/15 {np.mean([rows[l]['ER5/15']['ann'] for l in LEGS]):+.2%}。",
              "3. **饱和诊断才是真正的信号**：`TV15 ÷ vol中位 ≥ 1.0` 的腿（标普、黄金）"
              "在趋势档恒满仓，状态门失效 —— 这才是「vol 中位异常」的可操作含义，"
              "而不是「vol 中位数看起来偏高/偏低」。",
              "", "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for leg in LEGS:
        r = rows[leg]
        print(f"{LEG_NAMES[leg]:8s} " + " ".join(f"{lab} {r[lab]['f']:.2f}/{r[lab]['q']:.2f}"
                                                for lab in SCHEMES))


if __name__ == "__main__":
    main()
