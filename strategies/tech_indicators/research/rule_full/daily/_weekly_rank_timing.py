# -*- coding: utf-8 -*-
"""按「今日仓位」选前五（权重按总仓位）· 周几调仓的敏感性，成交 T+1 / 收益 T+2。

与 `_weekly_rank_signal.py` 的选股权重口径完全一致（按今日仓位 hc 排序选前五、
按总仓位 total/5 定权、其余货基、夏普≥0.60 筛选、共同日历），只改：
- 调仓日：周一~周五各自收盘看信号；
- 成交时滞：统一 T 日收盘决策 → **T+1 净值成交 → T+2 起算收益**（lag=2）。
  信号日 i 的仓位从 i+2 生效到下个调仓点的 i+2，中间持有上一期仓位（不断仓）。

对照原 `_weekly_timing.py`（那是按总仓位选股）与 `_weekly_top5.py`（周五、lag=1）。
⚠ 含前视偏差（策略与标的池由全样本定稿），本表只比较时点差异，非样本外。

产物（相对本文件）：_weekly_rank_timing.md、_weekly_rank_timing.png。
用法：python strategies/tech_indicators/research/rule_full/daily/_weekly_rank_timing.py
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RULE = os.path.dirname(_HERE)
_RES = os.path.dirname(_RULE)
for _p in (_HERE, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _frozen_load_index import CUTOFF  # noqa: E402
from _weekly_rank_signal import (  # noqa: E402
    WARMUP, CASH_D, TOP_N,
    _panel, _metrics, _pct, _num, _yearly,
)

OUT_MD = os.path.join(_HERE, "_weekly_rank_timing.md")
OUT_PNG = os.path.join(_HERE, "_weekly_rank_timing.png")
LAG = 2  # T+1 成交 → T+2 起算收益
DAYS = [(5, "周五"), (4, "周四"), (3, "周三"), (2, "周二"), (1, "周一")]


def _run(idx, codes, pos, pool, hc, total, ret, wd):
    """按 hc 选前五、按 total 定权；每周 wd 收盘信号 → lag 个交易日生效。"""
    weeks = {}
    for k, d in enumerate(idx):
        iso = d.isocalendar()
        if iso[2] <= wd:
            weeks[iso[:2]] = k
    rebal = sorted(v for v in weeks.values() if v >= WARMUP)
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for kk, i in enumerate(rebal):
        j = rebal[kk + 1] if kk + 1 < len(rebal) else len(idx) - 1
        sig = hc.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        eff, eff_next = i + LAG, (rebal[kk + 1] + LAG if kk + 1 < len(rebal) else len(idx))
        w.iloc[eff:eff_next, cols] = [float(total.iloc[i][c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(total.iloc[i][c]) for c in top]))
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D
    start = rebal[0] + LAG
    return _metrics(r.iloc[start:]), picks, start, r.iloc[start:]


def main():
    idx, codes, pos, pool, hc, total, ret, names, _vol = _panel()
    results = {}
    for wd, wd_name in DAYS:
        results[wd] = _run(idx, codes, pos, pool, hc, total, ret, wd)
    base = results[5]

    nav_all = (1.0 + ret).cumprod()
    r_bh = nav_all.mean(axis=1).pct_change().fillna(0.0)
    m_bh = _metrics(r_bh.iloc[base[2]:])
    yr_bh = _yearly(r_bh.iloc[base[2]:])

    L = []
    L.append("# 今日仓位选前五 · 调仓日敏感性（T+1 成交 / T+2 收益）")
    L.append("")
    L.append(f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
             "选股按今日仓位（最优组合策略，不含波动层）、权重按总仓位，与 `_weekly_rank_signal.md` 一致。")
    L.append("> 统一成交口径：**T 日收盘决策 → T+1 净值成交 → T+2 起算收益**；"
             "信号日的仓位从 T+2 生效到下个调仓日的 T+2，中间持有上一期仓位（不断仓）。")
    L.append("> ⚠ 含前视偏差（策略由全样本定稿）；本表只比较调仓日差异，非样本外表现。模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append("1. **调仓日**：每周 weekday ≤ 目标日的最后一根交易日（周五=每周最后一根）；休市周自动取更早交易日。")
    L.append(f"2. **持仓**：每周按今日仓位降序取前 {TOP_N}，每只按 {100.0/TOP_N:.0f}%×总仓位持有，"
             "其余按 1.40% 货基计息；T+2 生效（lag=2）。")
    L.append(f"3. **区间**：共同日历预热 {WARMUP} 根后，"
             f"{str(idx[base[2]])[:10]} ~ {str(idx[-1])[:10]}（{base[0]['n']} 个交易日）；起点归 1。")
    L.append("")
    L.append("![今日仓位选前五·调仓日对比](./_weekly_rank_timing.png)")
    L.append("")
    L.append("## 一、全调仓日对比（今日仓位选股 · T+2 收益）")
    L.append("")
    L.append("| 调仓日 | 累计 | 年化 | 波动 | 夏普 | MDD | 相对周五年化差 |")
    L.append("|---|---|---|---|---|---|---|")
    for wd, wd_name in DAYS:
        m = results[wd][0]
        delta_pp = (m["ann"] - base[0]["ann"]) * 100.0
        L.append("| " + " | ".join([wd_name, _pct(m["total"]), _pct(m["ann"]),
                  _pct(m["vol"]), _num(m["sharpe"]), _pct(m["mdd"]),
                  f"{delta_pp:+.1f}pp"]) + " |")
    L.append("")
    L.append(f"| 基准（全标的等权恒持） | {_pct(m_bh['total'])} | {_pct(m_bh['ann'])} | "
             f"{_pct(m_bh['vol'])} | {_num(m_bh['sharpe'])} | {_pct(m_bh['mdd'])} | — |")
    L.append("")
    L.append("## 二、关键问题")
    L.append("")
    L.append("- **周五 → 周四**：年化 "
             f"{_pct(base[0]['ann'])} → {_pct(results[4][0]['ann'])}，"
             f"夏普 {_num(base[0]['sharpe'])} → {_num(results[4][0]['sharpe'])}，"
             f"MDD {_pct(base[0]['mdd'])} → {_pct(results[4][0]['mdd'])}。")
    all_ann = [results[wd][0]["ann"] for wd, _ in DAYS]
    all_shp = [results[wd][0]["sharpe"] for wd, _ in DAYS]
    L.append(f"- **五个调仓日年化区间**：{_pct(min(all_ann))} ~ {_pct(max(all_ann))}，"
             f"极差 {_pct(max(all_ann) - min(all_ann))}；"
             f"夏普 {_num(min(all_shp))} ~ {_num(max(all_shp))}。")
    L.append(f"- **与总仓位选股口径对比**：`_weekly_timing.md` 中周五·隔日（T+2）年化 9.5%/夏普 0.56，"
             f"本口径（今日仓位选股）周五·T+2 为 {_pct(base[0]['ann'])}/{_num(base[0]['sharpe'])}。")
    L.append("")
    L.append("## 三、分年收益（周五 vs 周四 vs 基准）")
    L.append("")
    yr_a, yr_b = _yearly(base[3]), _yearly(results[4][3])
    L.append("| 年份 | 周五 | 周四 | 基准 |")
    L.append("|---|---|---|---|")
    for y in sorted(yr_bh):
        L.append("| " + " | ".join([str(y), _pct(yr_a.get(y, 0)), _pct(yr_b.get(y, 0)),
                  _pct(yr_bh[y])]) + " |")
    L.append("")
    L.append("> T 日收盘决策→T+1 净值成交→T+2 收益；空仓 1.40% 货基；模拟结果，非投资建议。")
    L.append("")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    _plot(idx[base[2]:], results)
    print(f"[weekly_rank_timing] T+2 收益 · "
          + " | ".join(f"{nm} {_pct(results[wd][0]['ann'])}/{_num(results[wd][0]['sharpe'])}"
                       for wd, nm in DAYS)
          + f" → {OUT_MD}")


def _plot(_idx, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {5: ("#7b52ab", 2.1, "-"), 4: ("#2b7bba", 1.8, "--"),
              3: ("#e08a2e", 1.4, "-."), 2: ("#3a9d5d", 1.3, ":"),
              1: ("#c0504d", 1.3, "-")}
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    for wd, nm in [(5, "周五"), (4, "周四"), (3, "周三"), (2, "周二"), (1, "周一")]:
        c, lw, ls = colors[wd]
        nav = results[wd][0]["nav"]
        ax.plot(nav.index, nav.to_numpy(), color=c, lw=lw, ls=ls, label=f"{nm}调仓")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title("今日仓位选前五 · 调仓日敏感性（T+1 净值成交 / T+2 起算收益 · 指数口径）\n"
                 "权重按总仓位 · 夏普≥0.60 筛选 · 起点归 1 · 含前视偏差，非样本外",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：选股按今日仓位、权重按总仓位；每周末 T 日决策→T+1 成交→T+2 收益；"
             "空仓货基 1.40%；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
