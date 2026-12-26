# -*- coding: utf-8 -*-
"""三种选股信号选前五 · 月内调仓时点敏感性，成交 T+1 / 收益 T+2。

与 `_monthly_rank_signal.py` 的权重口径完全一致（按总仓位 total/5 定权、其余货基、
夏普≥0.60 筛选、共同日历），分三章各跑月内 6 个调仓时点（按交易日序号定位，休市自动顺延）：
- §一 按今日仓位 hc（最优组合策略，不含波动层）；
- §二 按波动层仓位 vol（波动层叠加基准）；
- §三 按总仓位 total（含层直接取今日、否则 今日×波动层）。

只换调仓时点，权重与成交口径三者相同；成交时滞统一 **T 日收盘决策 → T+1 净值成交 →
T+2 起算收益**（lag=2）：信号日 i 的仓位从 i+2 生效到下个调仓点的 i+2，中间持有上一期仓位
（不断仓）。§四汇总三种口径最优调仓时点，§五为分年收益。

⚠ 含前视偏差（策略与标的池由全样本定稿），本表只比较时点差异，非样本外。

产物（相对本文件）：_monthly_rank_timing.md、_monthly_rank_timing.png。
用法：python strategies/tech_indicators/research/rule_full/monthly/research/_monthly_rank_timing.py
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))       # rule_full/monthly/research
_MONTHLY = os.path.dirname(_HERE)                        # rule_full/monthly
_DAILY = os.path.join(os.path.dirname(_MONTHLY), "daily")  # rule_full/daily
_RULE = os.path.dirname(_MONTHLY)                        # rule_full
_RES = os.path.dirname(_RULE)                            # research
for _p in (_HERE, _MONTHLY, _DAILY, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402

from _frozen_load_index import CUTOFF  # noqa: E402
from _monthly_ops import (  # noqa: E402
    WARMUP, CASH_D, LAG, TOP_N,
    _panel, _metrics, _pct, _num, _yearly, monthly_rebal,
)
import _plot_compare as PC  # noqa: E402

OUT_MD = os.path.join(_HERE, "_monthly_rank_timing.md")
OUT_PNG = os.path.join(_HERE, "_monthly_rank_timing.png")
DAYS = [(-1, "月末最后交易日"), (20, "第20交易日"), (15, "第15交易日"),
        (10, "第10交易日"), (5, "第5交易日"), (1, "月初首交易日")]
BASE_DAY = -1


def _run(idx, codes, pos, pool, hc, total, ret, day, start, rank=None):
    """按 rank(默认 hc) 选前五、按 total 定权；每月 day 收盘信号 → lag 个交易日生效。"""
    rebal = monthly_rebal(idx, day=day)
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    rk = hc if rank is None else rank
    for kk, i in enumerate(rebal):
        eff = i + LAG
        eff_next = rebal[kk + 1] + LAG if kk + 1 < len(rebal) else len(idx)
        sig = rk.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        w.iloc[eff:eff_next, cols] = [float(total.iloc[i][c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(total.iloc[i][c]) for c in top]))
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D
    mm = _metrics(r.iloc[start:])
    mm["expo"] = float(w.sum(axis=1).iloc[start:].mean())
    return mm, picks, start, r.iloc[start:]


def main():
    idx, codes, pos, pool, hc, vol, total, ret, names = _panel()
    # 统一起点：取所有调仓时点中首个决策 T+2 的最晚者，保证各时点同期可比
    start = max(monthly_rebal(idx, day=d)[0] + LAG for d, _nm in DAYS)

    results = {d: _run(idx, codes, pos, pool, hc, total, ret, d, start) for d, _ in DAYS}
    res_vol = {d: _run(idx, codes, pos, pool, hc, total, ret, d, start, rank=vol)
               for d, _ in DAYS}
    res_total = {d: _run(idx, codes, pos, pool, hc, total, ret, d, start, rank=total)
                 for d, _ in DAYS}

    nav_all = (1.0 + ret).cumprod()
    r_bh = nav_all.mean(axis=1).pct_change().fillna(0.0)
    m_bh = _metrics(r_bh.iloc[start:])
    yr_bh = _yearly(r_bh.iloc[start:])

    L = []
    L.append("# 月频选前五 · 月内调仓时点敏感性（T+1 成交 / T+2 收益）")
    L.append("")
    L.append(f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
             "分「按今日仓位 / 按波动层仓位 / 按总仓位」三种选股信号，各跑月内 6 个调仓时点，"
             "权重均按总仓位 total/5，与 `_monthly_rank_signal.md` 一致。")
    L.append("> 统一成交口径：**T 日收盘决策 → T+1 净值成交 → T+2 起算收益**；"
             "信号日的仓位从 T+2 生效到下个调仓日的 T+2，中间持有上一期仓位（不断仓）。")
    L.append("> ⚠ 含前视偏差（策略由全样本定稿）；本表只比较调仓时点差异，非样本外表现。模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append("1. **调仓时点**：按每月交易日序号定位（第 1 / 5 / 10 / 15 / 20 交易日、月末最后交易日）；"
             "末月尚未到达该时点则剔除，休市自动顺延。")
    L.append(f"2. **持仓**：每月按选股信号降序取前 {TOP_N}，每只按 {100.0/TOP_N:.0f}%×总仓位持有，"
             "其余按 1.40% 货基计息；T+2 生效（lag=2）。")
    L.append(f"3. **区间**：共同日历预热 {WARMUP} 根后，"
             f"{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}（{results[BASE_DAY][0]['n']} 个交易日）；"
             "起点归 1，各时点统一起点同期比较。")
    L.append("4. **三种选股信号**：今日仓位 = 最优组合策略逐日仓位（不含波动层）；"
             "波动层仓位 = 波动层叠加基准逐日仓位（逐标 TV）；总仓位 = 含层策略直接取今日仓位、否则 今日仓位 × 波动层。"
             "三者**权重均按 total/5**，只换「选哪五只」的依据。")
    L.append("")
    L.append("![按今日仓位选前五·月内调仓时点对比](./_monthly_rank_timing.png)")
    L.append("")

    def _chapter(no, cn_title, res, desc):
        """输出一个选股口径的完整调仓时点章节（六时点表 + 基准 + 关键结论）。"""
        best_shp = max(DAYS, key=lambda t: res[t[0]][0]["sharpe"])
        best_ann = max(DAYS, key=lambda t: res[t[0]][0]["ann"])
        L.append(f"## {no}、{cn_title}")
        L.append("")
        L.append(f"> {desc}")
        L.append("")
        L.append("| 调仓时点 | 累计 | 年化 | 波动 | 夏普 | MDD | 相对月末年化差 |")
        L.append("|---|---|---|---|---|---|---|")
        for d, d_name in DAYS:
            m = res[d][0]
            delta_pp = (m["ann"] - res[BASE_DAY][0]["ann"]) * 100.0
            mark = " ★" if d == best_shp[0] else ""
            L.append("| " + " | ".join([d_name + mark, _pct(m["total"]), _pct(m["ann"]),
                      _pct(m["vol"]), _num(m["sharpe"]), _pct(m["mdd"]),
                      f"{delta_pp:+.1f}pp"]) + " |")
        L.append("")
        L.append(f"| 基准（全标的等权恒持） | {_pct(m_bh['total'])} | {_pct(m_bh['ann'])} | "
                 f"{_pct(m_bh['vol'])} | {_num(m_bh['sharpe'])} | {_pct(m_bh['mdd'])} | — |")
        L.append("")
        all_ann = [res[d][0]["ann"] for d, _ in DAYS]
        all_shp = [res[d][0]["sharpe"] for d, _ in DAYS]
        L.append(f"- **最好（夏普判据）**：{best_shp[1]}，夏普 {_num(res[best_shp[0]][0]['sharpe'])}、"
                 f"年化 {_pct(res[best_shp[0]][0]['ann'])}、MDD {_pct(res[best_shp[0]][0]['mdd'])}；"
                 f"**年化最优**：{best_ann[1]}（{_pct(res[best_ann[0]][0]['ann'])}）。")
        L.append(f"- **月末 → 月初**：年化 {_pct(res[BASE_DAY][0]['ann'])} → {_pct(res[1][0]['ann'])}，"
                 f"夏普 {_num(res[BASE_DAY][0]['sharpe'])} → {_num(res[1][0]['sharpe'])}，"
                 f"MDD {_pct(res[BASE_DAY][0]['mdd'])} → {_pct(res[1][0]['mdd'])}。")
        L.append(f"- **六个时点年化区间**：{_pct(min(all_ann))} ~ {_pct(max(all_ann))}，"
                 f"极差 {_pct(max(all_ann) - min(all_ann))}；"
                 f"夏普 {_num(min(all_shp))} ~ {_num(max(all_shp))}。")
        L.append("")
        return best_shp, best_ann

    b_today_shp, b_today_ann = _chapter(
        "一", "按今日仓位选前五", results,
        "按今日仓位（最优组合策略，不含独立波动层叠加）降序取前五、按 total/5 定权；T+2 收益。")
    b_vol_shp, b_vol_ann = _chapter(
        "二", "按波动层仓位选前五", res_vol,
        "按波动层仓位（波动层叠加基准逐日仓位，逐标 TV）降序取前五、权重仍按 total/5；T+2 收益，与 §一完全同口径。")
    b_total_shp, b_total_ann = _chapter(
        "三", "按总仓位选前五", res_total,
        "按总仓位（含层策略直接取今日仓位、否则 今日仓位 × 波动层）降序取前五、按 total/5 定权；"
        "T+2 收益，即 `_monthly_ops.md` 的选股口径加上月内时点维度。")

    L.append("## 四、三种选股口径最优调仓时点汇总")
    L.append("")
    L.append("| 选股口径 | 夏普最优时点 | 夏普 | 年化最优时点 | 年化 |")
    L.append("|---|---|---|---|---|")
    for nm, bs, ba, r in (("按今日仓位", b_today_shp, b_today_ann, results),
                          ("按波动层仓位", b_vol_shp, b_vol_ann, res_vol),
                          ("按总仓位", b_total_shp, b_total_ann, res_total)):
        L.append("| " + " | ".join([nm, bs[1], _num(r[bs[0]][0]["sharpe"]),
                  ba[1], _pct(r[ba[0]][0]["ann"])]) + " |")
    L.append("")
    L.append("## 五、分年收益（按今日仓位·月末 vs 月中第15交易日 vs 基准）")
    L.append("")
    yr_a, yr_b = _yearly(results[BASE_DAY][3]), _yearly(results[15][3])
    L.append("| 年份 | 月末最后交易日 | 第15交易日 | 基准 |")
    L.append("|---|---|---|---|")
    for y in sorted(yr_bh):
        L.append("| " + " | ".join([str(y), _pct(yr_a.get(y, 0)), _pct(yr_b.get(y, 0)),
                  _pct(yr_bh[y])]) + " |")
    L.append("")
    L.append("> T 日收盘决策→T+1 净值成交→T+2 收益；空仓 1.40% 货基；模拟结果，非投资建议。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    _plot(idx[start:], results, m_bh)
    print(f"[monthly_rank_timing] T+2 收益 · "
          + " | ".join(f"{nm} {_pct(results[d][0]['ann'])}/{_num(results[d][0]['sharpe'])}"
                       for d, nm in DAYS)
          + f" → {OUT_MD}")


def _plot(_idx, results, m_bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {
        -1: ("#7b52ab", 2.1, "-"),
        20: ("#2b7bba", 1.8, "--"),
        15: ("#e08a2e", 1.5, "-."),
        10: ("#3a9d5d", 1.3, ":"),
        5: ("#c0504d", 1.3, "-"),
        1: ("#7a9e9f", 1.3, "--"),
    }
    fig, ax = plt.subplots(figsize=(15.0, 6.4))
    for d, nm in reversed(DAYS):
        c, lw, ls = colors[d]
        nav = results[d][0]["nav"]
        ax.plot(nav.index, nav.to_numpy(), color=c, lw=lw, ls=ls, label=f"{nm}调仓")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title("按今日仓位选前五 · 月内调仓时点敏感性（T+1 净值成交 / T+2 起算收益 · 指数口径）\n"
                 "权重按总仓位 · 夏普≥0.60 筛选 · 统一起点归 1 · 含前视偏差，非样本外",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=8.6, frameon=False, loc="upper left", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：选股按今日仓位、权重按总仓位；每月 T 日决策→T+1 成交→T+2 收益；"
             "空仓货基 1.40%；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    m_bh["expo"] = 1.0
    rows = [(f"{nm}调仓" + (" ★" if d == BASE_DAY else ""), results[d][0])
            for d, nm in DAYS] + [("全标的等权恒持（基准）", m_bh)]
    PC.dress(fig, ax, rows, note="暴露 = 逐日组合仓位均值（Σw）；空仓 1.40% 货基；含前视偏差，非样本外")
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
