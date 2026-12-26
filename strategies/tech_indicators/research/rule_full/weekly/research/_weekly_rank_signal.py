# -*- coding: utf-8 -*-
"""解耦「选股信号」与「仓位权重」：按今日仓位/总仓位/波动层排序选前五，权重仍按总仓位。

背景：之前 weekly_top5 的选股与权重都用「总仓位」= 最优组合 × 波动层，
入选标的长期集中在防御/消费主线；用户怀疑是波动层（压低高波动标的仓位）
主导了排序。本脚本把选股依据与权重拆开，做三组对照（权重口径完全相同）：

- 选股 A（今日仓位）：用「今日仓位」= 最优组合策略逐日仓位（**不含**独立波动层叠加）；
- 选股 B（总仓位）：原口径，排序与权重都用「总仓位」= 含层策略直接取今日仓位、
  否则 今日仓位 × 波动层；
- 选股 C（波动层）：用「波动层仓位」= 波动层叠加基准逐日仓位（逐标 TV）；
- 仓位权重：三者都用「总仓位」/5，其余货基（即收益计算口径与 weekly_top5 完全一致，
  只换「选哪五只」的依据）。

筛选（夏普≥0.60）、共同日历、周末调仓、信号加权、基准全部与 weekly_top5 一致。
重点输出入选频次（近3年/近1年/近半年）与三者差异，看集中度是否来自波动层排序。

产物（相对本文件）：_weekly_rank_signal.md、_weekly_rank_signal.png。
用法：python strategies/tech_indicators/research/rule_full/weekly/_weekly_rank_signal.py
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))  # rule_full/weekly/research
_WEEKLY = os.path.dirname(_HERE)                    # rule_full/weekly
_RULE = os.path.dirname(_WEEKLY)                    # rule_full
_RES = os.path.dirname(_RULE)                       # research
_DAILY = os.path.join(_RULE, "daily")               # rule_full/daily
for _p in (_HERE, _WEEKLY, _DAILY, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import build_curves  # noqa: E402
from _daily_ops import SHARPE_MIN, TOP_N, _has_vol_layer  # noqa: E402
import _plot_compare as PC  # noqa: E402

OUT_MD = os.path.join(_HERE, "_weekly_rank_signal.md")
OUT_PNG = os.path.join(_HERE, "_weekly_rank_signal.png")
WARMUP = RC.W
CASH_D = RC.CASH_D


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _metrics(r):
    r = r.dropna()
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (252.0 / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(252.0))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan
    return dict(nav=nav, ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                total=float(nav.iloc[-1] - 1.0), n=n)


def _yearly(r):
    return {int(y): float((1.0 + g).prod() - 1.0) for y, g in r.groupby(r.index.year)}


def _panel():
    ind, lk, _meta = index_load()
    with io.open(os.path.join(_RULE, "_rule_full.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]
    adopt = {r["code"]: r for r in s2 if r.get("tier") == "采纳"}
    names = S.names({x["code"]: x for x in S._pool.rows()})

    calendar = sorted(set.intersection(*[set(lk[c]["dates"]) for c in ind]))
    idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    codes = list(ind.keys())
    pos = {c: k for k, c in enumerate(codes)}
    px = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    hc = pd.DataFrame(index=idx, columns=codes, dtype="float64")     # 今日仓位
    vol = pd.DataFrame(index=idx, columns=codes, dtype="float64")    # 波动层仓位
    total = pd.DataFrame(index=idx, columns=codes, dtype="float64")  # 总仓位
    shp_map, name_map = {}, {}
    for code in codes:
        b = build_curves(code, ind[code], lk, s1, s2)
        px[code] = b["px"].reindex(idx).astype(float)
        combo = b["roles"]["最优组合策略"]
        shp = combo["metrics"]["sharpe"]
        shp_map[code], name_map[code] = shp, names.get(code, code)
        if shp is None or not np.isfinite(shp) or shp < SHARPE_MIN:
            hc[code] = np.nan
            vol[code] = np.nan
            total[code] = np.nan
            continue
        inherited = combo.get("inherited", False)
        has_layer, _ = _has_vol_layer(
            combo.get("short", ""), inherited,
            None if inherited else adopt.get(code), code)
        h = combo["h"].reindex(idx).fillna(0.0).clip(0, 1)
        hv = b["roles"]["波动层策略"]["h"].reindex(idx).fillna(0.0).clip(0, 1)
        hc[code] = h
        vol[code] = hv
        total[code] = h if has_layer else h * hv
    pool = [c for c in codes
            if shp_map[c] is not None and np.isfinite(shp_map[c])
            and shp_map[c] >= SHARPE_MIN]
    ret = px.pct_change().fillna(0.0)
    return idx, codes, pos, pool, hc, total, ret, name_map, vol


def _run(idx, codes, pos, pool, rank_panel, weight_panel, ret):
    """按 rank_panel 选前五、按 weight_panel 定权重；返回 (metrics, picks, start, r)。"""
    iso = [d.isocalendar()[:2] for d in idx]
    all_rebal = [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]
    rebal = [i for i in all_rebal if i >= WARMUP]
    start = rebal[0] + 1
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for kk, i in enumerate(rebal):
        j = rebal[kk + 1] if kk + 1 < len(rebal) else len(idx) - 1
        sig = rank_panel.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        w.iloc[i + 1:j + 1, cols] = [float(weight_panel.iloc[i][c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(weight_panel.iloc[i][c]) for c in top]))
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D
    mm = _metrics(r.iloc[start:])
    mm["expo"] = float(w.sum(axis=1).iloc[start:].mean())
    return mm, picks, start, r.iloc[start:]


def _freq(picks, idx, windows):
    wsets = {lb: [p for p in picks if p[0] >= idx[-1] - pd.Timedelta(days=d)]
             for lb, d in windows}
    freq = {}
    for lb, plist in wsets.items():
        for _d, top, _s in plist:
            for c in top:
                freq.setdefault(c, {}).setdefault(lb, [0, 0.0])[0] += 1
    return wsets, freq


def _jaccard(pa, pb):
    """两组每周前五的平均 Jaccard 重合度。"""
    vals = [len(set(a[1]) & set(b[1])) / len(set(a[1]) | set(b[1]))
            for a, b in zip(pa, pb) if a[0] == b[0]]
    return float(np.mean(vals)) if vals else float("nan")


def main():
    idx, codes, pos, pool, hc, total, ret, names, vol = _panel()
    # 三种选股排序，权重都用 total
    m_today, picks_today, start, _r_today = _run(idx, codes, pos, pool, hc, total, ret)
    m_total, picks_total, _s2, _r_total = _run(idx, codes, pos, pool, total, total, ret)
    m_vol, picks_vol, _s3, _r_vol = _run(idx, codes, pos, pool, vol, total, ret)
    # 基准
    nav_all = (1.0 + ret).cumprod()
    r_bh = nav_all.mean(axis=1).pct_change().fillna(0.0)
    m_bh = _metrics(r_bh.iloc[start:])

    windows = [("近3年", 365 * 3), ("近1年", 365), ("近半年", 182)]
    ws_today, fq_today = _freq(picks_today, idx, windows)
    ws_total, fq_total = _freq(picks_total, idx, windows)
    ws_vol, fq_vol = _freq(picks_vol, idx, windows)

    # 每周前五的两两 / 三者重合度（Jaccard）
    jac_today_total = _jaccard(picks_today, picks_total)
    jac_today_vol = _jaccard(picks_today, picks_vol)
    jac_vol_total = _jaccard(picks_vol, picks_total)
    jac3 = [len(set(a[1]) & set(b[1]) & set(c[1])) / len(set(a[1]) | set(b[1]) | set(c[1]))
            for a, b, c in zip(picks_today, picks_total, picks_vol)
            if a[0] == b[0] == c[0]]
    avg_jac3 = float(np.mean(jac3)) if jac3 else float("nan")

    L = []
    L.append("# 选股信号解耦：按「今日仓位」/「波动层仓位」/「总仓位」选前五")
    L.append("")
    L.append(f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
             "筛选、共同日历、周末调仓、信号加权、基准全部与 `_weekly_top5.md` 一致。")
    L.append("> **今日仓位** = 最优组合策略逐日仓位（不含独立波动层叠加）；"
             "**波动层仓位** = 波动层叠加基准逐日仓位（逐标 TV）；"
             "**总仓位** = 含层策略直接取今日仓位、否则 今日仓位 × 波动层。")
    L.append("> 三种口径的**选股依据不同、但权重与收益计算完全相同**（都用总仓位）；"
             "看集中度是否来自波动层对排序的影响。⚠ 含前视偏差（策略由全样本定稿），非样本外。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **三种选股信号**：A 按今日仓位（hc）、B 按波动层仓位（vol）、C 按总仓位（total，原口径），"
             f"各自每周末降序取前 {TOP_N}。")
    L.append(f"2. **权重**：三者都用 total/{TOP_N}，其余货基；区间 "
             f"{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}（{m_today['n']} 交易日、{len(picks_today)} 次调仓）；"
             "起点归 1。")
    L.append("")
    L.append("![今日仓位 vs 总仓位 vs 波动层选股](./_weekly_rank_signal.png)")
    L.append("")

    chapters = [
        ("一", "按今日仓位选前五", "按今日仓位（最优组合策略逐日仓位，不含独立波动层叠加）降序取前五",
         m_today, picks_today, fq_today),
        ("二", "按波动层仓位选前五", "按波动层仓位（波动层叠加基准逐日仓位，逐标 TV）降序取前五",
         m_vol, picks_vol, fq_vol),
        ("三", "按总仓位选前五（原）", "按总仓位（含层策略直接取今日仓位、否则 今日仓位 × 波动层）降序取前五",
         m_total, picks_total, fq_total),
    ]
    for no, title, desc, m, picks, fq in chapters:
        L.append(f"## {no}、{title}")
        L.append("")
        L.append(f"> {desc}；权重均按 total/{TOP_N}，其余货基。")
        L.append("")
        L.append("| 口径 | 累计 | 年化 | 波动 | 夏普 | MDD |")
        L.append("|---|---|---|---|---|---|")
        for label, mm in ((title, m), ("全标的等权恒持（基准）", m_bh)):
            L.append("| " + " | ".join([label, _pct(mm["total"]), _pct(mm["ann"]),
                      _pct(mm["vol"]), _num(mm["sharpe"]), _pct(mm["mdd"])]) + " |")
        L.append("")
        L.append("### 入选频次（近3年 / 近1年 / 近半年，单位：周）")
        L.append("")
        L.append("| 标的 | 近3年 | 近1年 | 近半年 |")
        L.append("|---|---:|---:|---:|")
        for c in sorted(fq, key=lambda c: -fq.get(c, {}).get("近3年", [0])[0]):
            cells = [str(fq.get(c, {}).get(lb, [0])[0]) for lb, _d in windows]
            L.append("| " + " | ".join([names[c]] + cells) + " |")
        L.append("")
        L.append("### 最近 6 周选股")
        L.append("")
        L.append("| 周末 | 前五标的（总仓位） |")
        L.append("|---|---|")
        for d, top, sigs in picks[-6:]:
            txt = "、".join(f"{names[c]} {_pct(v, 0)}" for c, v in zip(top, sigs))
            L.append(f"| {str(d)[:10]} | {txt} |")
        L.append("")
        L.append("> 括号内为用于**权重**的总仓位。"
                 + ("波动层口径中括号内可能为 0%（波动层仓位高但最优策略今日仓位为 0），当周该标的实际权重为 0。"
                    if no == "二" else ""))
        L.append("")

    L.append("## 四、三口径汇总与重合度")
    L.append("")
    L.append("| 口径 | 累计 | 年化 | 波动 | 夏普 | MDD |")
    L.append("|---|---|---|---|---|---|")
    for label, m in (("按今日仓位选前五", m_today), ("按波动层仓位选前五", m_vol),
                     ("按总仓位选前五（原）", m_total), ("全标的等权恒持（基准）", m_bh)):
        L.append("| " + " | ".join([label, _pct(m["total"]), _pct(m["ann"]),
                  _pct(m["vol"]), _num(m["sharpe"]), _pct(m["mdd"])]) + " |")
    L.append("")
    L.append("- 每周前五重合度（Jaccard）："
             f"今日 vs 总仓位 {_pct(jac_today_total, 0)}、"
             f"今日 vs 波动层 {_pct(jac_today_vol, 0)}、"
             f"波动层 vs 总仓位 {_pct(jac_vol_total, 0)}；"
             f"三者共同 {_pct(avg_jac3, 0)}。")
    L.append(f"- 窗口周数：近3年 {len(ws_today['近3年'])}、近1年 {len(ws_today['近1年'])}、"
             f"近半年 {len(ws_today['近半年'])}（三口径相同）。")
    L.append("")
    L.append("### 最近 6 周选股差异（三口径并列）")
    L.append("")
    L.append("| 周末 | 今日仓位选前五 | 波动层选前五 | 总仓位选前五 |")
    L.append("|---|---|---|---|")
    for (d1, t1, s1), (d3, t3, s3), (d2, t2, s2) in zip(
            picks_today[-6:], picks_vol[-6:], picks_total[-6:]):
        a = "、".join(f"{names[c]} {_pct(v,0)}" for c, v in zip(t1, s1))
        b = "、".join(f"{names[c]} {_pct(v,0)}" for c, v in zip(t3, s3))
        cc = "、".join(f"{names[c]} {_pct(v,0)}" for c, v in zip(t2, s2))
        L.append(f"| {str(d1)[:10]} | {a} | {b} | {cc} |")
    L.append("")
    L.append("> 括号内为用于**权重**的总仓位（三口径相同）；选股名单的不同即波动层排序的影响。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    _plot(idx[start:], m_today, m_total, m_vol, m_bh)
    print(f"[weekly_rank_signal] {str(idx[start])[:10]}~{str(idx[-1])[:10]} · "
          f"今日 {_pct(m_today['ann'])}/{_num(m_today['sharpe'])} | "
          f"总仓位 {_pct(m_total['ann'])}/{_num(m_total['sharpe'])} | "
          f"波动层 {_pct(m_vol['ann'])}/{_num(m_vol['sharpe'])} · "
          f"前五重合(今日vs总) {_pct(jac_today_total,0)} → {OUT_MD}")


def _plot(idx, m_today, m_total, m_vol, m_bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(15.0, 6.4))
    ax.plot(idx, m_today["nav"].to_numpy(), color="#7b52ab", lw=1.9, label="按今日仓位选前五")
    ax.plot(idx, m_total["nav"].to_numpy(), color="#2b7bba", lw=1.5, ls="--", label="按总仓位选前五（原口径）")
    ax.plot(idx, m_vol["nav"].to_numpy(), color="#e08a2e", lw=1.5, ls="-.", label="按波动层选前五")
    ax.plot(idx, m_bh["nav"].to_numpy(), color="#8a8a8a", lw=1.3, ls=":", label="全标的等权恒持（基准）")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"选股信号解耦：今日仓位 vs 总仓位 vs 波动层排序（收益口径相同 · 行情截至 {CUTOFF}）\n"
                 "权重均按总仓位 · 夏普≥0.60 筛选 · 起点归 1 · 含前视偏差，非样本外",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：今日仓位=最优组合策略仓位（不含波动层）；波动层仓位=波动层叠加基准；"
             "总仓位=含层或今日×波动层；权重均按总仓位；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    m_bh["expo"] = 1.0
    rows = [("按今日仓位选前五", m_today), ("按波动层选前五", m_vol),
            ("按总仓位选前五（原）", m_total), ("全标的等权恒持（基准）", m_bh)]
    PC.dress(fig, ax, rows, note="暴露 = 逐日组合仓位均值（Σw）；空仓 1.40% 货基；含前视偏差，非样本外")
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
