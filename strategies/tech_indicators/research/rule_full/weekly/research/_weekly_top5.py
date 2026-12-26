# -*- coding: utf-8 -*-
"""周度轮动回测：分三种选股信号（今日仓位 / 波动层仓位 / 总仓位）选前五，
按该信号加权持仓，对比全部标的等权恒持（基准）；各附等权满仓对照变体。

口径（与 rule_full/daily/_daily_ops.py 完全同源）：
- 数据源：_frozen_load_index.index_load() 指数口径行情 + _rule_full.jsonl 判定；
- 筛选：最优组合策略选择段绝对夏普 ≥ 0.60（固定，来自全样本选择段 —— 含前视偏差）；
- 三种选股信号：今日仓位 = 最优组合策略逐日仓位（不含波动层）；
  波动层仓位 = 波动层叠加基准逐日仓位（逐标 TV）；
  总仓位 = 含层策略直接取今日仓位、否则 = 最优组合 × 波动层；
- 调仓（主口径）：每周最后一个交易日收盘按该信号取前五，下一交易日起至下个周末，
  每只权重 = 20% × 该标的的该信号，剩余现金按 1.40% 货基计息；
- 基准：全部 31 标的等权恒持（初始等权、之后不再平衡）；
- 对照变体：等权满仓（每只固定 20%，信号仅用于选股排序）；
- 统计区间：31 标的共同交易日历（交集）预热 300 根后，起点归 1；
  价格指数收益（不含分红），不含锁仓费（无日内换仓）。

⚠ 前视偏差：筛选与最优策略均由全样本选择段确定，历史每周的「前五」是用未来信息
   选出的；本回测是「按当前规则的历史复现」，不是样本外可复制的实盘结果。

产物（相对本文件）：_weekly_top5.md、_weekly_top5.png。
用法：python strategies/tech_indicators/research/rule_full/weekly/_weekly_top5.py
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

_HERE = os.path.dirname(os.path.abspath(__file__))            # rule_full/weekly/research
_WEEKLY = os.path.dirname(_HERE)                                # rule_full/weekly
_RULE = os.path.dirname(_WEEKLY)                                # rule_full
_RES = os.path.dirname(_RULE)                                   # research
_DAILY = os.path.join(_RULE, "daily")                           # rule_full/daily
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

OUT_MD = os.path.join(_HERE, "_weekly_top5.md")
OUT_PNG = os.path.join(_HERE, "_weekly_top5.png")
WARMUP = RC.W
CASH_D = RC.CASH_D


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _metrics(r):
    """与 _rule_compare.Perf.metrics 同口径的收益序列统计。"""
    r = r.dropna()
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (RC.TD / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(RC.TD))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan
    return dict(nav=nav, ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                total=float(nav.iloc[-1] - 1.0), n=n)


def _yearly(r):
    return {int(y): float((1.0 + g).prod() - 1.0) for y, g in r.groupby(r.index.year)}


def _run_signal(idx, codes, pos, pool, sig_panel, ret, rebal, start):
    """按 sig_panel 选前五、按该信号 /5 加权（信号加权）及等权满仓对照。"""
    w_eq = pd.DataFrame(0.0, index=idx, columns=codes)   # 等权满仓
    w_sig = pd.DataFrame(0.0, index=idx, columns=codes)  # 按信号加权
    picks = []
    for k, i in enumerate(rebal):
        j = rebal[k + 1] if k + 1 < len(rebal) else len(idx) - 1
        sig = sig_panel.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        w_eq.iloc[i + 1:j + 1, cols] = 1.0 / TOP_N
        w_sig.iloc[i + 1:j + 1, cols] = [float(sig[c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(sig[c]) for c in top]))

    r_top = (w_eq * ret).sum(axis=1)
    r_sig = (w_sig * ret).sum(axis=1) + (1.0 - w_sig.sum(axis=1)) * CASH_D
    sl = slice(start, None)
    m_top = _metrics(r_top.iloc[sl])
    m_sig = _metrics(r_sig.iloc[sl])
    m_top["expo"] = 1.0                                    # 等权满仓（20%×5）
    m_sig["expo"] = float(w_sig.sum(axis=1).iloc[start:].mean())
    yr_top = _yearly(r_top.iloc[sl])
    yr_sig = _yearly(r_sig.iloc[sl])
    turns = [1.0 - len(set(a[1]) & set(b[1])) / len(set(a[1]) | set(b[1]))
             for a, b in zip(picks, picks[1:])]
    avg_turn = float(np.mean(turns)) if turns else float("nan")
    return dict(m_top=m_top, m_sig=m_sig, yr_top=yr_top, yr_sig=yr_sig,
                picks=picks, avg_turn=avg_turn,
                nav_top=m_top["nav"], nav_sig=m_sig["nav"])


def _chapter(L, no, title, desc, res, idx, name_map, windows, m_bh, yr_bh, years):
    """输出一个选股信号章节（核心指标 + 分年 + 入选频次 + 逐周持仓）。"""
    m_top, m_sig, picks = res["m_top"], res["m_sig"], res["picks"]
    yr_top, yr_sig = res["yr_top"], res["yr_sig"]
    L.append(f"## {no}、{title}")
    L.append("")
    L.append(f"> {desc}")
    L.append("")
    L.append("### 核心指标对比")
    L.append("")
    L.append("| 组合 | 累计收益 | 年化 | 年化波动 | 夏普 | 最大回撤 | Calmar |")
    L.append("|---|---|---|---|---|---|---|")
    for label, m in ((f"{title}·按信号加权（主口径）", m_sig),
                     ("全部标的·等权恒持（基准）", m_bh),
                     (f"{title}·等权满仓（对照变体）", m_top)):
        L.append("| " + " | ".join([label, _pct(m["total"]), _pct(m["ann"]),
                  _pct(m["vol"]), _num(m["sharpe"]), _pct(m["mdd"]),
                  _num(m["calmar"])]) + " |")
    L.append("")
    L.append(f"- 信号加权 vs 基准：年化 {_pct(m_sig['ann'])} vs {_pct(m_bh['ann'])}，"
             f"夏普 {_num(m_sig['sharpe'])} vs {_num(m_bh['sharpe'])}，"
             f"MDD {_pct(m_sig['mdd'])} vs {_pct(m_bh['mdd'])}。")
    L.append(f"- 平均每周持仓重合度变化（Jaccard 换手）：{_pct(res['avg_turn'])}；"
             f"共 {len(picks)} 次调仓。")
    L.append("")
    L.append("### 分年收益")
    L.append("")
    L.append("| 年份 | 前五信号加权（主口径） | 全标的恒持（基准） | 超额（加权−基准） | 前五等权（对照） |")
    L.append("|---|---|---|---|---|")
    for y in years:
        L.append("| " + " | ".join([str(y), _pct(yr_sig[y]), _pct(yr_bh[y]),
                  _pct(yr_sig[y] - yr_bh[y]), _pct(yr_top[y])]) + " |")
    L.append("")
    wsets = {label: [p for p in picks if p[0] >= idx[-1] - pd.Timedelta(days=days)]
             for label, days in windows}
    freq = {}
    for label, plist in wsets.items():
        for _d, top, sigs in plist:
            for c, s in zip(top, sigs):
                acc = freq.setdefault(c, {}).setdefault(label, [0, 0.0])
                acc[0] += 1
                acc[1] += s
    def _sort_key(c):
        return (-freq[c].get("近3年", [0, 0.0])[0], -freq[c].get("近1年", [0, 0.0])[0])
    recent = wsets["近半年"]
    L.append("### 入选频次：近3年 / 近1年 / 近半年")
    L.append("")
    L.append("| 标的 | 近3年(周/占比) | 近1年(周/占比) | 近半年(周/占比) | 近半年平均仓位 |")
    L.append("|---|---|---|---|---|")
    for c in sorted(freq, key=_sort_key):
        cells = [f"{freq[c].get(lb, [0, 0.0])[0]}/"
                 f"{_pct(freq[c].get(lb, [0, 0.0])[0] / len(wsets[lb]), 0)}"
                 for lb, _d in windows]
        acc_h = freq[c].get("近半年", [0, 0.0])
        avg_h = _pct(acc_h[1] / acc_h[0]) if acc_h[0] else "—"
        L.append("| " + " | ".join([name_map[c]] + cells + [avg_h]) + " |")
    L.append("")
    L.append(f"> 窗口：近3年 {str(wsets['近3年'][0][0])[:10]} ~ {str(wsets['近3年'][-1][0])[:10]}"
             f"（{len(wsets['近3年'])} 周）；近1年 {len(wsets['近1年'])} 周；"
             f"近半年 {str(recent[0][0])[:10]} ~ {str(recent[-1][0])[:10]}（{len(recent)} 周）。")
    L.append("")
    L.append("### 逐周持仓（近半年）")
    L.append("")
    L.append("| 周末 | 前五标的（该信号） |")
    L.append("|---|---|")
    for d, top, sigs in recent:
        L.append(f"| {str(d)[:10]} | " + "、".join(
            f"{name_map[c]} {_pct(s)}" for c, s in zip(top, sigs)) + " |")
    L.append("")


def main():
    ind, lk, _meta = index_load()
    jl = os.path.join(_RULE, "_rule_full.jsonl")
    with io.open(jl, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]
    adopt = {r["code"]: r for r in s2 if r.get("tier") == "采纳"}
    names = S.names({x["code"]: x for x in S._pool.rows()})

    # 共同交易日历（31 标的日期交集）
    calendar = sorted(set.intersection(*[set(lk[c]["dates"]) for c in ind]))
    idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    codes = list(ind.keys())
    pos = {c: k for k, c in enumerate(codes)}

    px = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    hc = pd.DataFrame(index=idx, columns=codes, dtype="float64")      # 今日仓位
    vol = pd.DataFrame(index=idx, columns=codes, dtype="float64")     # 波动层仓位
    total = pd.DataFrame(index=idx, columns=codes, dtype="float64")   # 总仓位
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

    # 周末调仓点：共同日历上「本周最后一根」
    iso = [d.isocalendar()[:2] for d in idx]
    all_rebal = [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]
    rebal = [i for i in all_rebal if i >= WARMUP]
    start = rebal[0] + 1

    # 基准：全部标的等权恒持（不再平衡）
    nav_all = (1.0 + ret).cumprod()
    nav_bh = nav_all.mean(axis=1)
    r_bh = nav_bh.pct_change().fillna(0.0)
    m_bh = _metrics(r_bh.iloc[start:])
    yr_bh = _yearly(r_bh.iloc[start:])
    years = sorted(yr_bh)

    windows = [("近3年", 365 * 3), ("近1年", 365), ("近半年", 182)]
    res_today = _run_signal(idx, codes, pos, pool, hc, ret, rebal, start)
    res_vol = _run_signal(idx, codes, pos, pool, vol, ret, rebal, start)
    res_total = _run_signal(idx, codes, pos, pool, total, ret, rebal, start)

    L = []
    L.append("# 周度前五信号加权持仓 vs 全部标的等权恒持")
    L.append("")
    L.append(f"> 生成 {date.today()}；信号判定取 `rule_full/_rule_full.jsonl`，"
             f"仓位复用 `rule_full/_rule_plot.build_curves()`，行情截至 {CUTOFF}（指数口径）。")
    L.append("> 分「按今日仓位 / 按波动层仓位 / 按总仓位」三种选股信号，各按该信号降序取前五，"
             "下一交易日起按信号加权持有（每只 20%×该信号、其余按 1.40% 货基计息）到本周末；"
             "附等权满仓对照变体；基准为全部 31 标的等权恒持（不再平衡）。")
    L.append("> **⚠ 前视偏差**：筛选与最优策略均由全样本选择段确定，历史每周的前五带有未来信息；"
             "本回测是「按当前规则的历史复现」，不是样本外可复制结果。模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **筛选**：最优组合策略选择段绝对夏普 ≥ {SHARPE_MIN:.2f}；"
             f"共同日历内 {len(codes)} 标的保留 {len(pool)} 只、剔除 {len(codes)-len(pool)} 只。")
    L.append("2. **三种选股信号**：今日仓位 = 最优组合策略逐日仓位（不含波动层）；"
             "波动层仓位 = 波动层叠加基准逐日仓位（逐标 TV）；"
             "总仓位 = 含层策略直接取今日仓位、否则 今日仓位 × 波动层。")
    L.append(f"3. **持仓（主口径）**：每周最后一个交易日收盘按该信号降序取前 {TOP_N}，"
             f"下一交易日起每只按 {100.0/TOP_N:.0f}%×该信号持有至本周末（周度再平衡），"
             "其余现金按 1.40% 货基计息；对照变体「等权满仓」为每只固定 20%、信号仅用于排序。")
    L.append("4. **基准**：全部 31 标的初始等权、之后恒持不再平衡；各曲线均从预热后起点归 1。")
    L.append("5. **区间**：共同交易日历预热 300 根后，"
             f"{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}（{res_total['m_sig']['n']} 个交易日）；"
             "价格指数收益（不含分红），不含锁仓费。")
    L.append("")
    L.append("![周度前五信号加权 vs 全标的等权恒持](./_weekly_top5.png)")
    L.append("")

    _chapter(L, "一", "按今日仓位选前五",
             "按今日仓位（最优组合策略逐日仓位，不含独立波动层叠加）降序取前五、每只 20%×今日仓位；T 日收盘决策→次日生效。",
             res_today, idx, name_map, windows, m_bh, yr_bh, years)
    _chapter(L, "二", "按波动层仓位选前五",
             "按波动层仓位（波动层叠加基准逐日仓位，逐标 TV）降序取前五、每只 20%×波动层仓位；T 日收盘决策→次日生效。",
             res_vol, idx, name_map, windows, m_bh, yr_bh, years)
    _chapter(L, "三", "按总仓位选前五（原主口径）",
             "按总仓位（含层策略直接取今日仓位、否则 今日仓位 × 波动层）降序取前五、每只 20%×总仓位；与 `_daily_ops.md` 前五同源。",
             res_total, idx, name_map, windows, m_bh, yr_bh, years)

    L.append("## 四、三种选股口径汇总")
    L.append("")
    L.append("| 选股口径 | 信号加权 累计 | 年化 | 夏普 | MDD | 等权满仓 年化 | 夏普 |")
    L.append("|---|---|---|---|---|---|---|")
    for nm, res in (("按今日仓位", res_today), ("按波动层仓位", res_vol), ("按总仓位（原）", res_total)):
        a, b = res["m_sig"], res["m_top"]
        L.append("| " + " | ".join([nm, _pct(a["total"]), _pct(a["ann"]),
                  _num(a["sharpe"]), _pct(a["mdd"]), _pct(b["ann"]),
                  _num(b["sharpe"])]) + " |")
    L.append("")
    L.append(f"| 基准（全标的等权恒持） | {_pct(m_bh['total'])} | {_pct(m_bh['ann'])} | "
             f"{_num(m_bh['sharpe'])} | {_pct(m_bh['mdd'])} | — | — |")
    L.append("")
    L.append("> 7 日锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基（信号加权口径含空仓计息）；"
             "T 日收盘决策→次日生效；模拟结果，非投资建议。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    _plot(idx[start:], res_today, res_vol, res_total, m_bh)
    print(f"[weekly_top5] {str(idx[start])[:10]}~{str(idx[-1])[:10]} · {len(res_total['picks'])} 次调仓 · "
          f"今日 {_pct(res_today['m_sig']['ann'])}/{_num(res_today['m_sig']['sharpe'])} | "
          f"波动层 {_pct(res_vol['m_sig']['ann'])}/{_num(res_vol['m_sig']['sharpe'])} | "
          f"总仓位 {_pct(res_total['m_sig']['ann'])}/{_num(res_total['m_sig']['sharpe'])} → {OUT_MD}")
    return 0


def _plot(idx, res_today, res_vol, res_total, m_bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(15.0, 6.4))
    ax.plot(idx, res_today["nav_sig"].to_numpy(), color="#7b52ab", lw=1.9, label="按今日仓位选前五·信号加权")
    ax.plot(idx, res_vol["nav_sig"].to_numpy(), color="#2b7bba", lw=1.6, ls="--", label="按波动层仓位选前五·信号加权")
    ax.plot(idx, res_total["nav_sig"].to_numpy(), color="#e08a2e", lw=1.6, ls="-.", label="按总仓位选前五·信号加权（原）")
    ax.plot(idx, m_bh["nav"].to_numpy(), color="#8a8a8a", lw=1.3, ls=":", label="全部标的·等权恒持（基准）")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"周度前五信号加权 vs 全部标的等权恒持（三选股口径 · 指数口径 · 行情截至 {CUTOFF}）\n"
                 "每周末按该信号取前五、每只 20%×该信号持有 · 预热 300 根后起点归 1 · 含前视偏差，非样本外",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：夏普≥0.60 筛选；三种选股信号（今日/波动层/总仓位），各自按该信号加权；"
             "其余货基；价格指数（不含分红）；前视偏差；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    m_bh["expo"] = 1.0
    rows = [("今日仓位·信号加权", res_today["m_sig"]),
            ("波动层·信号加权", res_vol["m_sig"]),
            ("总仓位·信号加权（原）", res_total["m_sig"]),
            ("全标的等权恒持（基准）", m_bh)]
    PC.dress(fig, ax, rows, note="暴露 = 逐日组合仓位均值（Σw）；空仓 1.40% 货基；含前视偏差，非样本外")
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
