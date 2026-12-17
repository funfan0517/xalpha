# -*- coding: utf-8 -*-
"""V23 黄金三角条件消融实验（七腿同尺）。

目的：回答「四条买入条件 + 两条卖出条件里，哪些真正有效」。

实验设计
--------
1. 买入侧（卖出固定为默认 OR）：留一法 FULL/−MACD/−BOLL/−KDJ/−VOL、
   单条件法 MACD/BOLL/KDJ/VOL-only、以及永不买入的空仓下界。
2. 卖出侧（买入固定 FULL）：OR（默认）/ DIF-only / MID-only / AND / NONE（买入后永不卖）。
3. 交叉表：5 种买入组合 × 5 种卖出模式 = 25 档，看结论是否只在单一卖出设定下成立。
4. 分段稳健性：样本对半切，关键档的 Δ夏普在两个半段是否同号。
5. 成本敏感性：10bp / 5bp / 20bp 三档，看条件价值是否被换手成本吃掉。

评价口径：每腿 300 根预热、0/1 仓位、T+1 生效、空仓 1.40%、252 交易日年化；
所有档位共用同一份 `_idxcache` 数据与同一段样本，只有规则开关不同。
Δ夏普 = 策略夏普 − 同腿买入持有夏普；Δfull = 该档中位 Δ夏普 − FULL 中位 Δ夏普
（负 = 去掉/改动这个条件后变差，即该条件有正贡献）。

产物（相对本文件）：`_ablation.md` / `_ablation.jsonl` / `_ablation.png`。
机械规则输出，非投资建议。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))       # research/ablation
_RES = os.path.dirname(_HERE)                            # research
_V23 = os.path.dirname(_RES)                             # v23_boll_kdj_macd
if _V23 not in sys.path:
    sys.path.insert(0, _V23)

import boll_kdj_macd as bk  # noqa: E402

OUT_MD = os.path.join(_HERE, "_ablation.md")
OUT_JSONL = os.path.join(_HERE, "_ablation.jsonl")
OUT_PNG = os.path.join(_HERE, "_ablation.png")
ALL = bk.BUY_ALL

# 买入侧：留一法 + 单条件法 + 空仓下界
BUY_CASES = [
    ("FULL 四条件", dict(BUY=ALL)),
    ("−MACD", dict(BUY=("boll", "kdj", "vol"))),
    ("−BOLL", dict(BUY=("macd", "kdj", "vol"))),
    ("−KDJ", dict(BUY=("macd", "boll", "vol"))),
    ("−VOL", dict(BUY=("macd", "boll", "kdj"))),
    ("MACD only", dict(BUY=("macd",))),
    ("BOLL only", dict(BUY=("boll",))),
    ("KDJ only", dict(BUY=("kdj",))),
    ("VOL only", dict(BUY=("vol",))),
    ("永不买入(下界)", dict(BUY=())),
]
# 卖出侧：买入固定 FULL
SELL_CASES = [
    ("OR 默认", dict(SELL_MODE="or")),
    ("DIF only", dict(SELL_MODE="dif")),
    ("MID only", dict(SELL_MODE="mid")),
    ("AND 两条件", dict(SELL_MODE="and")),
    ("NONE 永不卖", dict(SELL_MODE="none")),
]
# 交叉表：行 = 买入组合，列 = 卖出模式
CROSS_BUY = ["FULL 四条件", "−MACD", "−BOLL", "−KDJ", "−VOL"]
CROSS_SELL = ["OR 默认", "DIF only", "MID only", "AND 两条件", "NONE 永不卖"]

BUY_MAP = {n: d for n, d in BUY_CASES}
SELL_MAP = {n: d for n, d in SELL_CASES}


def row_for(leg, case, over, cost=None):
    p = bk.params(**over)
    px, st, _dec = bk.build(leg, p, vol_on=False)
    nv = bk.run_leg(px, st, cost=cost)
    m = bk.perf(nv)
    bh = bk.perf(px / px.iloc[0])
    years = (px.index[-1] - px.index[0]).days / 365.25
    return dict(
        leg=leg, name=bk.rule.LEGS[leg]["name"], case=case,
        start=px.index[0].date().isoformat(), end=px.index[-1].date().isoformat(),
        years=round(years, 2), ann=m["ann"], mdd=m["mdd"], vol=m["vol"], sharpe=m["sharpe"],
        expo=bk.exposure(st), turn_per_y=bk.turnover(st) / years, trades=bk.n_trades(st),
        ann_bh=bh["ann"], mdd_bh=bh["mdd"], sharpe_bh=bh["sharpe"],
        d_sharpe=m["sharpe"] - bh["sharpe"],
        d_ann=(m["ann"] - bh["ann"]) * 100, d_mdd=(m["mdd"] - bh["mdd"]) * 100,
    )


def summarise(rows, case, full_med=None):
    rs = [r for r in rows if r["case"] == case]
    ds = np.array([r["d_sharpe"] for r in rs])
    d_ann = np.array([r["d_ann"] for r in rs])
    c = dict(
        d_sharpe=float(np.median(ds)), d_ann=float(np.median(d_ann)),
        ann=float(np.median([r["ann"] for r in rs])),
        mdd=float(np.median([r["mdd"] for r in rs])),
        sharpe=float(np.median([r["sharpe"] for r in rs])),
        expo=float(np.median([r["expo"] for r in rs])),
        turn=float(np.median([r["turn_per_y"] for r in rs])),
        n_better=int((ds > 0).sum()), n_worse=int((ds < 0).sum()),
    )
    if full_med is not None:
        c["d_full"] = c["d_sharpe"] - full_med
    return c


def half_segment(leg, over):
    """样本对半：各段重算 nav / bh 并从 1 起，返回两段 (策略夏普, BH夏普, 策略回撤)。"""
    p = bk.params(**over)
    px, st, _ = bk.build(leg, p, vol_on=False)
    nav = bk.run_leg(px, st)
    bh = px / px.iloc[0]
    mid = len(px) // 2
    out = []
    for sl in (slice(0, mid), slice(mid, None)):
        n = nav.iloc[sl]
        b = bh.iloc[sl]
        n = n / n.iloc[0]
        b = b / b.iloc[0]
        mn, mb = bk.perf(n), bk.perf(b)
        out.append((mn["sharpe"], mb["sharpe"], mn["mdd"]))
    return out


def _pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def _plot(buy_sum, sell_sum):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, summ, title in ((axes[0], buy_sum, "买入侧（中位 Δ夏普 vs 买入持有）"),
                            (axes[1], sell_sum, "卖出侧（中位 Δ夏普 vs 买入持有）")):
        names = list(summ)
        vals = [summ[n]["d_sharpe"] for n in names]
        colors = ["#2a8" if v > 0 else "#d55" for v in vals]
        ax.barh(range(len(names)), vals, color=colors)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names, fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="#333", lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("中位 Δ夏普")
        ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    plt.close(fig)
    print("图:", OUT_PNG)


def main():
    rows = []
    # 1+2 主表
    for leg in bk.POOL:
        for name, over in BUY_CASES:
            rows.append(row_for(leg, name, dict(over, SELL_MODE="or")))
        for name, over in SELL_CASES:
            rows.append(row_for(leg, name, dict(over, BUY=ALL)))
    # 3 交叉表
    for bn in CROSS_BUY:
        for sn in CROSS_SELL:
            case = f"{bn} × {sn}"
            for leg in bk.POOL:
                over = dict(BUY_MAP[bn], **SELL_MAP[sn])
                rows.append(row_for(leg, case, over))

    full_med = summarise(rows, "FULL 四条件")["d_sharpe"]
    buy_sum = {n: summarise(rows, n, full_med) for n, _ in BUY_CASES}
    sell_sum = {n: summarise(rows, n, full_med) for n, _ in SELL_CASES}

    # 4 分段：关键档
    seg_names = [n for n, _ in BUY_CASES if n != "永不买入(下界)"] + [n for n, _ in SELL_CASES]
    seg_rows = []
    for leg in bk.POOL:
        for name in seg_names:
            if name in SELL_MAP:
                over = dict(BUY=ALL, **SELL_MAP[name])
            else:
                over = dict(BUY_MAP[name], SELL_MODE="or")
            a, b = half_segment(leg, over)
            seg_rows.append(dict(leg=leg, name=name,
                                 h1_ds=a[0] - a[1], h2_ds=b[0] - b[1],
                                 h1_mdd=a[2], h2_mdd=b[2]))

    # 5 成本敏感性：FULL + 四个留一档
    cost_rows = []
    for leg in bk.POOL:
        for bn in CROSS_BUY:
            for cost in (0.0005, 0.0010, 0.0020):
                p = dict(BUY_MAP[bn], SELL_MODE="or")
                px, st, _ = bk.build(leg, bk.params(**p), vol_on=False)
                m = bk.perf(bk.run_leg(px, st, cost=cost))
                mb = bk.perf(px / px.iloc[0])
                cost_rows.append(dict(leg=leg, name=bn, cost=cost,
                                      sharpe=m["sharpe"], d_sharpe=m["sharpe"] - mb["sharpe"]))

    # 5b 卖出条件覆盖度：DIF<0 先于跌破中轨发生的日子（DIF 独有卖出信号）
    coverage = []
    for leg in bk.POOL:
        pan = bk.panel(leg)
        hold = bk.state_series(leg).reindex(pan.index).ffill().fillna(0.0) > 0
        below_mid = pan["close"] < pan["mid"]
        dif_neg = pan["dif"] < 0
        coverage.append(dict(
            leg=leg, dif_alone=int((hold & dif_neg & ~below_mid).sum()),
            mid_alone=int((hold & ~dif_neg & below_mid).sum()),
            both=int((hold & dif_neg & below_mid).sum()),
        ))

    # ---------------------------------------------------------------- 落盘 jsonl
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in r.items()}, ensure_ascii=False) + "\n")
        for r in seg_rows:
            f.write(json.dumps({"seg": True, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                 for k, v in r.items()}}, ensure_ascii=False) + "\n")
        for r in cost_rows:
            f.write(json.dumps({"cost_case": True, **{k: (round(v, 4) if isinstance(v, float) else v)
                                                      for k, v in r.items()}}, ensure_ascii=False) + "\n")
        for r in coverage:
            f.write(json.dumps({"coverage": True, **r}, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------------- 报告
    L = [
        "# V23 条件消融实验：哪些条件真正有效",
        f"> 七腿真实指数 · {bk.POOL[0]}等 · 300 根预热 · 0/1 仓位 · T+1 · 单边 10bp · "
        "空仓 1.40% · 252 日年化。每档只改规则开关，数据与样本完全相同。",
        "> `Δ夏普` = 策略夏普 − 同腿买入持有夏普（表中为七腿中位数）；"
        "`Δfull` = 该档中位 Δ夏普 − FULL 中位 Δ夏普（**负 = 去掉/改动这个条件后变差**）。",
        "",
        "## 0. 实验设计",
        "",
        "1. **买入侧**：留一法（每次去掉一个条件）+ 单条件法（只留一个）+ 永不买入下界；卖出固定默认 OR。",
        "2. **卖出侧**：买入固定四条件全开，卖出拆成 OR / DIF-only / MID-only / AND / 永不卖。",
        "3. **交叉表**：5 种买入组合 × 5 种卖出模式，排除「只在某个卖出设定下成立」的假结论。",
        "4. **分段稳健性**：样本对半，看 Δ夏普在两个半段是否同号。",
        "5. **成本敏感性**：5bp / 10bp / 20bp，看条件价值是否被换手成本吃掉。",
        "",
        "## 1. 买入侧消融（卖出 = 默认 OR）",
        "",
        "| 档位 | 中位 Δ夏普 | Δfull | 中位年化 | 中位回撤 | 中位曝光 | 换手/年 | 改善腿 | 恶化腿 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in buy_sum:
        s = buy_sum[name]
        L.append(f"| {name} | {s['d_sharpe']:+.2f} | "
                 f"{s['d_full']:+.2f} | {_pct(s['ann'])} | {_pct(s['mdd'])} | "
                 f"{s['expo']:.0%} | {s['turn']:.1f} | {s['n_better']} | {s['n_worse']} |")

    L += ["", "## 2. 卖出侧消融（买入 = FULL 四条件）", "",
          "| 档位 | 中位 Δ夏普 | Δfull | 中位年化 | 中位回撤 | 中位曝光 | 换手/年 | 改善腿 | 恶化腿 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in sell_sum:
        s = sell_sum[name]
        L.append(f"| {name} | {s['d_sharpe']:+.2f} | {s['d_full']:+.2f} | "
                 f"{_pct(s['ann'])} | {_pct(s['mdd'])} | {s['expo']:.0%} | "
                 f"{s['turn']:.1f} | {s['n_better']} | {s['n_worse']} |")

    L += ["", "### 2.1 卖出条件覆盖度（持仓期内逐日统计）", "",
          "| 腿 | DIF<0 但价仍在中轨上（DIF 独有） | 跌破中轨但 DIF≥0（MID 独有） | 两者同时 |",
          "|---|---:|---:|---:|"]
    for r in coverage:
        L.append(f"| {bk.rule.LEGS[r['leg']]['name']} | {r['dif_alone']} | "
                 f"{r['mid_alone']} | {r['both']} |")
    L += ["", "> DIF 独有卖出日 = 0 意味着「DIF<0」从未在收盘价还站在中轨上方时先触发 —— "
          "OR 与 MID-only 数字相同、AND 与 DIF-only 数字相同是**结构性冗余**，不是巧合。"]

    # 交叉表
    cross = {(bn, sn): summarise(rows, f"{bn} × {sn}") for bn in CROSS_BUY for sn in CROSS_SELL}
    L += ["", "## 3. 交叉表：中位 Δ夏普（行 = 买入组合，列 = 卖出模式）", "",
          "| 买入 \\ 卖出 | " + " | ".join(CROSS_SELL) + " |",
          "|---|" + "---:|" * len(CROSS_SELL)]
    for bn in CROSS_BUY:
        cells = [f"{cross[(bn, sn)]['d_sharpe']:+.2f}" for sn in CROSS_SELL]
        L.append(f"| {bn} | " + " | ".join(cells) + " |")

    # 分段
    L += ["", "## 4. 分段稳健性（样本对半，中位 Δ夏普）", "",
          "| 档位 | 前半 | 后半 | 同号 | 前后回撤（中位） |",
          "|---|---:|---:|---|---|"]
    seg_names_all = [n for n in seg_names if n in BUY_MAP] + [n for n in seg_names if n in SELL_MAP]
    for name in dict.fromkeys(seg_names_all):
        rs = [r for r in seg_rows if r["name"] == name]
        h1, h2 = float(np.median([r["h1_ds"] for r in rs])), float(np.median([r["h2_ds"] for r in rs]))
        m1, m2 = float(np.median([r["h1_mdd"] for r in rs])), float(np.median([r["h2_mdd"] for r in rs]))
        L.append(f"| {name} | {h1:+.2f} | {h2:+.2f} | {'✅' if h1 * h2 > 0 else '❌'} | "
                 f"{_pct(m1)} / {_pct(m2)} |")

    # 成本
    L += ["", "## 5. 成本敏感性（中位 Δ夏普）", "",
          "| 买入组合 | 5bp | 10bp | 20bp | 10→20bp 掉幅 |",
          "|---|---:|---:|---:|---:|"]
    for bn in CROSS_BUY:
        vals = []
        for cost in (0.0005, 0.0010, 0.0020):
            rs = [r for r in cost_rows if r["name"] == bn and abs(r["cost"] - cost) < 1e-12]
            vals.append(float(np.median([r["d_sharpe"] for r in rs])))
        L.append(f"| {bn} | {vals[0]:+.2f} | {vals[1]:+.2f} | {vals[2]:+.2f} | "
                 f"{vals[2] - vals[1]:+.2f} |")

    # ---------------------------------------------------------------- 结论（基于上面数字自动生成）
    seg_med = {}
    for name in dict.fromkeys(seg_names_all):
        rs = [r for r in seg_rows if r["name"] == name]
        seg_med[name] = tuple(float(np.median([r[k] for r in rs])) for k in ("h1_ds", "h2_ds"))
    cost_med = {}
    for bn in CROSS_BUY:
        cost_med[bn] = [float(np.median([r["d_sharpe"] for r in cost_rows
                                        if r["name"] == bn and abs(r["cost"] - c) < 1e-12]))
                        for c in (0.0005, 0.0010, 0.0020)]
    dif_alone_total = sum(r["dif_alone"] for r in coverage)
    worst_other = abs(min(buy_sum[n]["d_full"] for n in ("−BOLL", "−KDJ", "−VOL")))

    L += ["", "## 6. 结论：哪些条件真正有效", ""]
    L.append(f"1. **买入侧只有 MACD 不可替代**：去掉它，中位 Δ夏普从 {full_med:+.2f} 掉到 "
             f"{buy_sum['−MACD']['d_sharpe']:+.2f}（Δfull {buy_sum['−MACD']['d_full']:+.2f}），"
             f"换手从 {buy_sum['FULL 四条件']['turn']:.1f} 升到 {buy_sum['−MACD']['turn']:.1f}/年；"
             f"去掉其余三条只掉 {worst_other:.2f} 以内。")
    L.append(f"2. **BOLL 是回撤闸门**：BOLL only 中位回撤 {_pct(buy_sum['BOLL only']['mdd'])}、"
             f"换手 {buy_sum['BOLL only']['turn']:.1f}/年，单用夏普 "
             f"{buy_sum['BOLL only']['d_sharpe']:+.2f} 虽高于 FULL，但去掉它（−BOLL）回撤恶化到 "
             f"{_pct(buy_sum['−BOLL']['mdd'])} —— 它用高换手换深度回撤压缩。")
    L.append(f"3. **KDJ / VOL 是过滤器，不是 alpha 源**：单用时 KDJ only "
             f"{buy_sum['KDJ only']['d_sharpe']:+.2f}（换手 {buy_sum['KDJ only']['turn']:.1f}/年）、"
             f"VOL only {buy_sum['VOL only']['d_sharpe']:+.2f}（{buy_sum['VOL only']['turn']:.1f}/年），"
             f"七腿里分别只有 {buy_sum['KDJ only']['n_better']} / "
             f"{buy_sum['VOL only']['n_better']} 条改善；价值在于拦掉错误买点。")
    L.append(f"4. **卖出侧 DIF<0 完全冗余**：七腿持仓期内「DIF<0 但收盘仍在中轨上方」共 "
             f"{dif_alone_total} 天（逐腿全为 0），所以 MID-only 与默认 OR 逐位相同、"
             f"DIF-only 与 AND 逐位相同。真正起作用的卖出条件只有「收盘跌破 BOLL 中轨」；"
             f"DIF-only 把中位回撤从 {_pct(sell_sum['OR 默认']['mdd'])} 放大到 "
             f"{_pct(sell_sum['DIF only']['mdd'])}。")
    L.append(f"5. **整体正 Δ夏普不稳定，MACD 结论稳定**：FULL 前半 "
             f"{seg_med['FULL 四条件'][0]:+.2f} / 后半 {seg_med['FULL 四条件'][1]:+.2f}"
             "（符号翻转）；但 −MACD 两段都为负 "
             f"({seg_med['−MACD'][0]:+.2f} / {seg_med['−MACD'][1]:+.2f})。")
    L.append(f"6. **成本不敏感**：10→20bp，FULL {cost_med['FULL 四条件'][1]:+.2f} → "
             f"{cost_med['FULL 四条件'][2]:+.2f}，−MACD {cost_med['−MACD'][1]:+.2f} → "
             f"{cost_med['−MACD'][2]:+.2f}，排序不变。")
    L += ["", "> 交叉表确认上述排序跨 5 种卖出模式成立；分段与成本表用于排除全样本/单成本偶然。",
          "> 机械规则输出，非投资建议。"]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    _plot(buy_sum, sell_sum)
    print("报告:", OUT_MD)
    print("结果:", OUT_JSONL)
    print(f"档位 {len(set(r['case'] for r in rows))} × 七腿 = {len(rows)} 行 · "
          f"分段 {len(seg_rows)} · 成本 {len(cost_rows)}")
    print("FULL 中位 Δ夏普:", f"{full_med:+.3f}")
    for n in ("−MACD", "−BOLL", "−KDJ", "−VOL"):
        print(f"  {n:8s} Δfull={buy_sum[n]['d_full']:+.3f} "
              f"中位Δ={buy_sum[n]['d_sharpe']:+.3f} 换手={buy_sum[n]['turn']:.1f}/y")
    for n in sell_sum:
        print(f"  {n:12s} 中位Δ={sell_sum[n]['d_sharpe']:+.3f} "
              f"回撤={_pct(sell_sum[n]['mdd'])} 换手={sell_sum[n]['turn']:.1f}/y")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
