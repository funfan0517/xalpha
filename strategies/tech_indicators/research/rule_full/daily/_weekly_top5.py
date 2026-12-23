# -*- coding: utf-8 -*-
"""周度轮动回测：每周末取 _daily_ops.md 口径的「总仓位前五」按信号加权持仓，
对比全部标的等权恒持（基准）；附等权满仓对照变体。

口径（与 rule_full/daily/_daily_ops.py 完全同源）：
- 数据源：_frozen_load_index.index_load() 指数口径行情 + _rule_full.jsonl 判定；
- 筛选：最优组合策略选择段绝对夏普 ≥ 0.60（固定，来自全样本选择段 —— 含前视偏差）；
- 信号：总仓位 = 最优组合策略逐日仓位（含层），否则 = 最优组合 × 波动层；
- 调仓（主口径）：每周最后一个交易日收盘看信号，下一交易日起至下个周末持有前五，
  每只权重 = 20% × 该标的的总仓位，剩余现金按 1.40% 货基计息；
- 基准：全部 31 标的等权恒持（初始等权、之后不再平衡）；
- 对照变体：等权满仓（每只固定 20%，信号仅用于选股排序）；
- 统计区间：31 标的共同交易日历（交集）预热 300 根后，起点归 1；
  价格指数收益（不含分红），不含锁仓费（无日内换仓）。

⚠ 前视偏差：筛选与最优策略均由全样本选择段确定，历史每周的「前五」是用未来信息
   选出的；本回测是「按当前规则的历史复现」，不是样本外可复制的实盘结果。

产物（相对本文件）：_weekly_top5.md、_weekly_top5.png。
用法：python strategies/tech_indicators/research/rule_full/daily/_weekly_top5.py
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

_HERE = os.path.dirname(os.path.abspath(__file__))            # rule_full/daily
_RULE = os.path.dirname(_HERE)                                  # rule_full
_RES = os.path.dirname(_RULE)                                   # research
for _p in (_HERE, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import build_curves  # noqa: E402
from _daily_ops import SHARPE_MIN, TOP_N, _has_vol_layer  # noqa: E402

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
    total = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    shp_map, name_map = {}, {}
    for code in codes:
        b = build_curves(code, ind[code], lk, s1, s2)
        px[code] = b["px"].reindex(idx).astype(float)
        combo = b["roles"]["最优组合策略"]
        shp = combo["metrics"]["sharpe"]
        shp_map[code], name_map[code] = shp, names.get(code, code)
        if shp is None or not np.isfinite(shp) or shp < SHARPE_MIN:
            total[code] = np.nan
            continue
        inherited = combo.get("inherited", False)
        has_layer, _ = _has_vol_layer(
            combo.get("short", ""), inherited,
            None if inherited else adopt.get(code), code)
        hc = combo["h"].reindex(idx).fillna(0.0).clip(0, 1)
        hv = b["roles"]["波动层策略"]["h"].reindex(idx).fillna(0.0).clip(0, 1)
        total[code] = hc if has_layer else hc * hv

    pool = [c for c in codes
            if shp_map[c] is not None and np.isfinite(shp_map[c])
            and shp_map[c] >= SHARPE_MIN]
    ret = px.pct_change().fillna(0.0)

    # 周末调仓点：共同日历上「本周最后一根」
    iso = [d.isocalendar()[:2] for d in idx]
    all_rebal = [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]
    rebal = [i for i in all_rebal if i >= WARMUP]
    start = rebal[0] + 1

    w_eq = pd.DataFrame(0.0, index=idx, columns=codes)   # 等权满仓
    w_sig = pd.DataFrame(0.0, index=idx, columns=codes)  # 按信号加权
    picks = []
    for k, i in enumerate(rebal):
        j = rebal[k + 1] if k + 1 < len(rebal) else len(idx) - 1
        sig = total.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        w_eq.iloc[i + 1:j + 1, cols] = 1.0 / TOP_N
        w_sig.iloc[i + 1:j + 1, cols] = [float(sig[c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(sig[c]) for c in top]))

    r_top = (w_eq * ret).sum(axis=1)
    r_sig = (w_sig * ret).sum(axis=1) + (1.0 - w_sig.sum(axis=1)) * CASH_D
    # 基准：全部标的等权恒持（不再平衡）
    nav_all = (1.0 + ret).cumprod()
    nav_bh = nav_all.mean(axis=1)
    r_bh = nav_bh.pct_change().fillna(0.0)

    sl = slice(start, None)
    m_top, m_sig, m_bh = _metrics(r_top.iloc[sl]), _metrics(r_sig.iloc[sl]), _metrics(r_bh.iloc[sl])
    yr_top, yr_sig, yr_bh = _yearly(r_top.iloc[sl]), _yearly(r_sig.iloc[sl]), _yearly(r_bh.iloc[sl])
    years = sorted(yr_bh)

    # 换手：相邻周前五的权重重叠（Jaccard 式）
    turns = []
    for a, b in zip(picks, picks[1:]):
        sa, sb = set(a[1]), set(b[1])
        turns.append(1.0 - len(sa & sb) / len(sa | sb))
    avg_turn = float(np.mean(turns)) if turns else float("nan")

    L = []
    L.append("# 周度前五信号加权持仓 vs 全部标的等权恒持")
    L.append("")
    L.append(f"> 生成 {date.today()}；信号判定取 `rule_full/_rule_full.jsonl`，"
             f"仓位复用 `rule_full/_rule_plot.build_curves()`，行情截至 {CUTOFF}（指数口径）。")
    L.append("> 每周末按 `_daily_ops.md` 口径筛「最优策略夏普 ≥ 0.60」并按总仓位降序取前五，"
             "下一交易日起按信号加权持有（每只 20%×总仓位、其余按 1.40% 货基计息）到本周末；"
             "基准为全部 31 标的等权恒持（不再平衡）。")
    L.append("> **⚠ 前视偏差**：筛选与最优策略均由全样本选择段确定，历史每周的前五带有未来信息；"
             "本回测是「按当前规则的历史复现」，不是样本外可复制结果。模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **筛选**：最优组合策略选择段绝对夏普 ≥ {SHARPE_MIN:.2f}；"
             f"共同日历内 {len(codes)} 标的保留 {len(pool)} 只、剔除 {len(codes)-len(pool)} 只。")
    L.append("2. **信号**：总仓位 = 最优组合策略逐日可执行仓位（含波动层则直接取），"
             "否则 = 最优组合 × 波动层。")
    L.append(f"3. **持仓（主口径）**：每周最后一个交易日收盘取总仓位前 {TOP_N}，"
             f"下一交易日起每只按 {100.0/TOP_N:.0f}%×总仓位持有至本周末（周度再平衡），"
             "其余现金按 1.40% 货基计息；即尊重策略自身仓位建议，信号低则留现金。"
             "对照变体「等权满仓」为每只固定 20%、信号仅用于排序。")
    L.append("4. **基准**：全部 31 标的初始等权、之后恒持不再平衡；各曲线均从预热后起点归 1。")
    L.append("5. **区间**：共同交易日历预热 300 根后，"
             f"{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}（{m_sig['n']} 个交易日）；"
             "价格指数收益（不含分红），不含锁仓费。")
    L.append("")
    L.append("![周度前五信号加权 vs 全标的等权恒持](./_weekly_top5.png)")
    L.append("")
    L.append("## 一、核心指标对比")
    L.append("")
    L.append("| 组合 | 累计收益 | 年化 | 年化波动 | 夏普 | 最大回撤 | Calmar |")
    L.append("|---|---|---|---|---|---|---|")
    for label, m in (("周度前五·按信号加权（主口径）", m_sig),
                     ("全部标的·等权恒持（基准）", m_bh),
                     ("周度前五·等权满仓（对照变体）", m_top)):
        L.append("| " + " | ".join([label, _pct(m["total"]), _pct(m["ann"]),
                  _pct(m["vol"]), _num(m["sharpe"]), _pct(m["mdd"]),
                  _num(m["calmar"])]) + " |")
    L.append("")
    L.append(f"- 信号加权 vs 基准：年化 {_pct(m_sig['ann'])} vs {_pct(m_bh['ann'])}，"
             f"夏普 {_num(m_sig['sharpe'])} vs {_num(m_bh['sharpe'])}，"
             f"MDD {_pct(m_sig['mdd'])} vs {_pct(m_bh['mdd'])}。")
    L.append(f"- 平均每周持仓重合度变化（Jaccard 换手）：{_pct(avg_turn)}；"
             f"共 {len(picks)} 次调仓。")
    L.append("")
    L.append("## 二、分年收益")
    L.append("")
    L.append("| 年份 | 前五信号加权（主口径） | 全标的恒持（基准） | 超额（加权−基准） | 前五等权（对照） |")
    L.append("|---|---|---|---|---|")
    for y in years:
        L.append("| " + " | ".join([str(y), _pct(yr_sig[y]), _pct(yr_bh[y]),
                  _pct(yr_sig[y] - yr_bh[y]), _pct(yr_top[y])]) + " |")
    L.append("")
    # 频次统计：近 1 年 / 近 3 年 / 近半年并列，看集中度是长期还是短期
    windows = [
        ("近3年", 365 * 3),
        ("近1年", 365),
        ("近半年", 182),
    ]
    wsets = {}
    for label, days in windows:
        cut = idx[-1] - pd.Timedelta(days=days)
        wsets[label] = [p for p in picks if p[0] >= cut]
    freq = {}
    for label, plist in wsets.items():
        for _d, top, sigs in plist:
            for c, s in zip(top, sigs):
                acc = freq.setdefault(c, {})
                a = acc.setdefault(label, [0, 0.0])
                a[0] += 1
                a[1] += s
    # 排序按近3年入选周数（无则近1年）
    def _sort_key(c):
        a3 = freq[c].get("近3年", [0, 0.0])[0]
        a1 = freq[c].get("近1年", [0, 0.0])[0]
        return (-a3, -a1)

    recent = wsets["近半年"]
    L.append(f"## 三、持仓集中度（每周取前 5）")
    L.append("")
    L.append("### 入选频次：近3年 / 近1年 / 近半年")
    L.append("")
    L.append("| 标的 | 近3年(周/占比) | 近1年(周/占比) | 近半年(周/占比) | 近半年平均仓位 |")
    L.append("|---|---|---|---|---|")
    for c in sorted(freq, key=_sort_key):
        cells = []
        for label, _days in windows:
            cnt = freq[c].get(label, [0, 0.0])[0]
            cells.append(f"{cnt}/{_pct(cnt / len(wsets[label]), 0)}")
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
    L.append("| 周末 | 前五标的（总仓位） |")
    L.append("|---|---|")
    for d, top, sigs in recent:
        L.append(f"| {str(d)[:10]} | " + "、".join(
            f"{name_map[c]} {_pct(s)}" for c, s in zip(top, sigs)) + " |")
    L.append("")
    L.append("> 7 日锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基（信号加权口径含空仓计息）；"
             "T 日收盘决策→次日生效；模拟结果，非投资建议。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    _plot(idx[start:], m_top["nav"], m_sig["nav"], m_bh["nav"])
    print(f"[weekly_top5] {str(idx[start])[:10]}~{str(idx[-1])[:10]} · {len(picks)} 次调仓 · "
          f"信号加权 {_pct(m_sig['ann'])}/{_num(m_sig['sharpe'])} vs "
          f"基准 {_pct(m_bh['ann'])}/{_num(m_bh['sharpe'])} → {OUT_MD}")
    return 0


def _plot(idx, nav_top, nav_sig, nav_bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    ax.plot(idx, nav_sig.to_numpy(), color="#7b52ab", lw=1.9, label="周度前五·按信号加权（主口径）")
    ax.plot(idx, nav_bh.to_numpy(), color="#8a8a8a", lw=1.5, ls="--", label="全部标的·等权恒持（基准）")
    ax.plot(idx, nav_top.to_numpy(), color="#e08a2e", lw=1.3, ls=":", label="周度前五·等权满仓（对照）")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"周度前五信号加权持仓 vs 全部标的等权恒持（指数口径 · 行情截至 {CUTOFF}）\n"
                 "每周末取总仓位前五、每只 20%×信号持有 · 预热 300 根后起点归 1 · 含前视偏差，非样本外",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：夏普≥0.60 筛选；总仓位排序；每只 20%×信号、其余货基；价格指数（不含分红）；"
             "前视偏差（策略由全样本选择段定）；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
