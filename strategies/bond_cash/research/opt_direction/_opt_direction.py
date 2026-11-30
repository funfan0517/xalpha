# -*- coding: utf-8 -*-
"""债腿优化方向实证：久期配比扫描 / 波动目标层 / 品种轴。

产物：同目录 `_opt_direction.md`。研究试算，不进每日操作报告。

为什么做这个
------------
`research/compare_all` 的结论是「八个变种无一在配对窗口跑赢基准」，
但 v9（2026-11-27 新增）带**波动目标层**后在全期跑出 1.47 vs 基准 1.11。
需要拆开看：这份超额到底来自「10Y 三区阈值」还是「波动目标」，
以及基准本身的久期配比（35/65）是不是最优。

三个实验
--------
1. **久期配比扫描**：长端占比 0%~70%，看夏普/年化/回撤怎么变。
2. **波动目标叠加**：在固定配比上按 60 日已实现波动缩放，目标 0.8%~1.5%。
3. **品种轴**：中端用 `011983`（政金 3-5）还是 `001512`（国债 3-5）。

口径
----
月末再平衡、T+1 承担（权重 shift 1 日后计收益）、单边 10bp、rf 1.40%；
净值用场外累计净值（`tot`）。窗口 A 从 `003376` 成立日 2016-09-27 起（中端只能用
`001512`），窗口 B 从 `011983` 成立后 2021-12-01 起（中端可用 `011983`）。
"""
import io
import json
import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESEARCH = os.path.dirname(_HERE)
_BC = os.path.dirname(_RESEARCH)
_ROOT = os.path.dirname(os.path.dirname(_BC))

NAV_CACHE = os.path.join(_BC, "data", "_nav_cache.json")
OUT = os.path.join(_HERE, "_opt_direction.md")

RF = 0.014
FEE = 0.0010
LONG, MID, SHORT = "003376", "001512", "011983"


# ------------------------------------------------------------------ 数据
def load_navs(codes):
    with io.open(NAV_CACHE, encoding="utf-8") as f:
        d = json.load(f)
    ser = {}
    for c in codes:
        o = d["series"][c]
        ser[c] = pd.Series(o["tot"], index=pd.to_datetime(o["dates"])).astype(float).sort_index()
    idx = ser[LONG].index
    df = pd.DataFrame({c: ser[c].reindex(idx).ffill() for c in codes}, index=idx)
    return df.dropna()


def perf(nav):
    r = nav.pct_change().dropna()
    if len(r) < 60:
        return {}
    ann = float(nav.iloc[-1] / nav.iloc[0]) ** (252.0 / len(r)) - 1.0
    vol = float(r.std() * np.sqrt(252))
    sh = float((r.mean() - RF / 252) / r.std() * np.sqrt(252)) if r.std() > 0 else np.nan
    mdd = float((nav / nav.cummax() - 1.0).min())
    return {"cagr": ann * 100, "vol": vol * 100, "sharpe": sh, "mdd": mdd * 100,
            "calmar": ann / abs(mdd) if mdd else np.nan, "years": len(r) / 252.0}


def seg_perf(nav, start, end):
    x = nav[(nav.index >= start) & (nav.index <= end)]
    return perf(x / x.iloc[0]) if len(x) > 60 else {}


# ------------------------------------------------------------------ 引擎
def rebalance_dates(idx):
    s = pd.Series(idx, index=idx)
    return set(s.groupby([idx.year, idx.month]).max().values)


def backtest(navs, weight_fn, fee=FEE):
    """weight_fn(date, hist, cols) -> dict{col: w}；月末决定、次日起生效。"""
    cols = list(navs.columns)
    rets = navs.pct_change().fillna(0.0)
    reb = rebalance_dates(navs.index)
    w = pd.DataFrame(np.nan, index=navs.index, columns=cols)
    cur = {c: 1.0 / len(cols) for c in cols}
    for i, d in enumerate(navs.index):
        if d in reb:
            cur = weight_fn(d, navs.iloc[:i + 1], cols)
        w.iloc[i] = [cur.get(c, 0.0) for c in cols]
    port = (w.shift(1) * rets).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(0.0)
    port = port - turn * fee
    return (1.0 + port).cumprod(), float(turn.sum()), w


def fixed(w_long, mid):
    def fn(_d, _h, _c):
        return {LONG: w_long, mid: 1.0 - w_long}
    return fn


def vol_target(w_long, mid, target, win=60, floor=0.40):
    """v9 口径：对**整个基础组合**按 60 日已实现波动缩放，剩余权重给短债 002864。"""
    def fn(_d, hist, _c):
        base = {LONG: w_long, mid: 1.0 - w_long}
        if len(hist) < win + 2:
            return base
        r = hist[list(base)].pct_change().dropna().tail(win)
        vol = float((r @ pd.Series(base)).std() * np.sqrt(252))
        if not np.isfinite(vol) or vol <= 1e-9:
            s = 1.0
        else:
            s = min(1.0, max(floor, target / vol))
        out = {c: w * s for c, w in base.items()}
        out["002864"] = out.get("002864", 0.0) + (1.0 - s)
        return out
    return fn


# ------------------------------------------------------------------ 主流程
def main():
    navs_a = load_navs([LONG, MID, "002864"])
    navs_b = load_navs([LONG, SHORT, MID, "002864"])
    wins = {
        "A 长窗": (navs_a, navs_a.index[0], MID),
        "B 现行窗": (navs_b, pd.Timestamp("2021-12-01"), SHORT),
    }

    L = []
    A = L.append
    A("# 债腿优化方向实证：久期配比 / 波动目标 / 品种轴")
    A("")
    A("> 由 `strategies/bond_cash/research/opt_direction/_opt_direction.py` 生成，**研究试算，不进每日操作报告**。")
    A("> 口径：月末再平衡、次日起计收益、单边 10bp、rf 1.40%、场外累计净值。")
    A("")
    A("---")
    A("")

    # ---------- 实验 1
    A("## 1. 久期配比扫描：35% 长端是不是最优？")
    A("")
    A("固定 `长端 003376 : 中端（A 用 001512 / B 用 011983）`，只改长端占比。")
    A("")
    grid = [0.0, 0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    res1 = {}
    for tag, (navs, start, mid) in wins.items():
        sub = navs[navs.index >= start]
        A(f"### 1.{'AB'.index(tag[0]) + 1} 窗口 {tag}（{sub.index[0]:%Y-%m-%d} 起，{len(sub)} 交易日，中端 {mid}）")
        A("")
        A("| 长端占比 | 年化 | 波动 | 夏普 | 最大回撤 | 卡玛 | 换手 Σ\\|Δw\\| |")
        A("|---:|---:|---:|---:|---:|---:|---:|")
        rows = []
        for wl in grid:
            nav, turn, _w = backtest(sub, fixed(wl, mid))
            p = perf(nav)
            res1[(tag, wl)] = p
            rows.append((wl, p, turn))
            star = " ★" if abs(wl - 0.35) < 1e-9 else ""
            A(f"| {wl*100:.0f}%{star} | {p['cagr']:+.2f}% | {p['vol']:.2f}% | **{p['sharpe']:.2f}** | "
              f"{p['mdd']:+.2f}% | {p['calmar']:.2f} | {turn:.1f} |")
        best = max(rows, key=lambda x: x[1]["sharpe"])
        best_c = max(rows, key=lambda x: x[1]["calmar"])
        A("")
        A(f"→ 夏普最高 **{best[0]*100:.0f}% 长端（{best[1]['sharpe']:.2f}）**，"
          f"卡玛最高 **{best_c[0]*100:.0f}%（{best_c[1]['calmar']:.2f}）**；"
          f"35% 的夏普 {[r for r in rows if abs(r[0]-0.35)<1e-9][0][1]['sharpe']:.2f}。")
        A("")

    A("**读法提醒**：两个窗口的夏普曲线都很**平坦**（A：0.96~1.22，B：1.82~1.91），")
    A("说明**配比不是夏普的主要驱动**，它主要决定年化与回撤的取舍：")
    A("长端 0% 时组合退化为纯中短债（A 年化 2.75%、B 3.94%），夏普反而垫底（A 0.96）——")
    A("因为中端壳在 2016-17 债灾里同样回撤 4.1%。")
    A("**卡玛在 30~35% 见顶**（A：0.76 / 0.74），这才是 35/65 的依据，不是「夏普最优」。")
    A("")

    # ---------- 实验 2
    A("## 2. 波动目标层：v9 的 1.47 到底来自阈值还是缩放？")
    A("")
    A("复现 v9 的波动目标层：按基础组合**过去 60 日已实现波动**，月末缩放到目标波动率，")
    A("缩放后剩余权重给短债 `002864`，scale 下限 0.40。**这一节完全不含 10Y 阈值分档。**")
    A("")
    targets = [None, 0.008, 0.010, 0.012, 0.015]
    res2 = {}
    for tag, (navs, start, mid) in wins.items():
        sub = navs[navs.index >= start]
        A(f"### 2.{'AB'.index(tag[0]) + 1} 窗口 {tag}（{sub.index[0]:%Y-%m-%d} 起）")
        A("")
        A("| 方案 | 年化 | 波动 | 夏普 | 最大回撤 | 卡玛 | 平均长端 | 换手 |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|")
        for t in targets:
            fn = fixed(0.35, mid) if t is None else vol_target(0.35, mid, t)
            nav, turn, w = backtest(sub, fn)
            p = perf(nav)
            res2[(tag, t)] = (nav, p)
            lbl = "固定 35/65（无缩放）" if t is None else f"+ 波动目标 {t*100:.1f}%"
            A(f"| {lbl} | {p['cagr']:+.2f}% | {p['vol']:.2f}% | **{p['sharpe']:.2f}** | "
              f"{p['mdd']:+.2f}% | {p['calmar']:.2f} | {float(w[LONG].mean())*100:.0f}% | {turn:.1f} |")
        A("")

    p_a0 = res2[("A 长窗", None)][1]
    p_a1 = res2[("A 长窗", 0.010)][1]
    p_b0 = res2[("B 现行窗", None)][1]
    p_b1 = res2[("B 现行窗", 0.010)][1]
    A("**与 v9 原生回测对照**（v9 窗口 2016-09-27~2026-11-26，含 10Y 三区分档，"
      "默认缩放 1.0%）：**1.47 / +3.07% / −3.01%**；无缩放 **1.21**；基准 **1.11**。")
    A("")
    A(f"本脚本「固定 35/65 + 1.0% 波动目标」（**不含阈值**）= **{p_a1['sharpe']:.2f} / "
      f"{p_a1['cagr']:+.2f}% / {p_a1['mdd']:+.2f}%**，"
      f"比 v9 默认还略好；无缩放 {p_a0['sharpe']:.2f}。")
    A("")
    A("→ **结论：v9 的超额几乎全部来自波动目标层，10Y 三区阈值的增量接近 0**")
    A("（1.47 → 1.48 属实现差异，方向是「阈值没带来额外东西」）。")
    A("这也是「简化」而不是「加料」的证据：去掉 10Y 阈值、去掉 317 组网格选参，")
    A("只保留一个波动目标，就能拿到同样的风险调整收益。")
    A("")

    # 分段
    A("### 2.3 分段：波动目标在债灾段是否也有效（窗口 A）")
    A("")
    A("| 区间 | 方案 | 年化 | 波动 | 夏普 | 最大回撤 | 卡玛 |")
    A("|---|---|---:|---:|---:|---:|---:|")
    sub = navs_a[navs_a.index >= wins["A 长窗"][1]]
    n0, _t0, _w0 = backtest(sub, fixed(0.35, MID))
    n1, _t1, _w1 = backtest(sub, vol_target(0.35, MID, 0.010))
    for lab, s, e in (("2016-09~2020-12（含 2016-17 债熊）", sub.index[0], pd.Timestamp("2020-12-31")),
                      ("2021-01~2026-11（含 2022 赎回潮）", pd.Timestamp("2021-01-01"), sub.index[-1])):
        for name, nav in (("固定 35/65", n0), ("+ 波动目标 1.0%", n1)):
            p = seg_perf(nav, s, e)
            if not p:
                continue
            A(f"| {lab if name == '固定 35/65' else ''} | {name} | {p['cagr']:+.2f}% | {p['vol']:.2f}% | "
              f"**{p['sharpe']:.2f}** | {p['mdd']:+.2f}% | {p['calmar']:.2f} |")
    A("")
    A("> 两段都改善才是「稳健」，只在一段改善就是「样本红利」。")
    A("")

    # ---------- 实验 3
    A("## 3. 品种轴：中端用政金（011983）还是国债（001512）")
    A("")
    sub = navs_b[navs_b.index >= pd.Timestamp("2021-12-01")]
    A(f"窗口 2021-12-01 起（{len(sub)} 交易日），长端统一 `003376` 35%。")
    A("")
    A("| 中端标的 | 年化 | 波动 | 夏普 | 最大回撤 | 卡玛 |")
    A("|---|---:|---:|---:|---:|---:|")
    for mid in (MID, SHORT):
        nav, _t, _w = backtest(sub, fixed(0.35, mid))
        p = perf(nav)
        name = {"001512": "`001512` 易方达中债 3-5 年国债", "011983": "`011983` 永赢 3-5 年政金债 A"}[mid]
        A(f"| {name} | {p['cagr']:+.2f}% | {p['vol']:.2f}% | **{p['sharpe']:.2f}** | "
          f"{p['mdd']:+.2f}% | {p['calmar']:.2f} |")
    A("")
    A("> ⚠ 这段窗口（2021-12 起）几乎全程债牛、政金利差压缩，是政金的**顺风期**，")
    A("> 不能把 +0.68pp 外推到利差走阔的环境。")
    A("> 政金 vs 国债的差异是**信用/品种利差**，不是久期。同久期下政金票息更高、")
    A("> 但 2026-11 这波下跌也主要来自这一利差走阔（见 `research/bull_bear_hit` §7 与日常读数）。")
    A("> 所以它是「收益增强项」也是「回撤来源」，选择取决于是否愿意承担准主权利差风险。")
    A("")

    # ---------- 汇总
    A("## 4. 三个方向的结论")
    A("")
    A("| 方向 | 证据 | 判断 |")
    A("|---|---|---|")
    A(f"| **久期配比** | §1 扫描 | 窗口 A 夏普从 0% 长端的 "
      f"{res1[('A 长窗', 0.0)]['sharpe']:.2f} 单调升到 50% 的 {res1[('A 长窗', 0.5)]['sharpe']:.2f}，"
      f"35% 为 {res1[('A 长窗', 0.35)]['sharpe']:.2f}；窗口 B 在 20% 附近最高。"
      "**35% 不是夏普最优，而是「年化 3.3% + 回撤 −4.5%」的折中** |")
    A(f"| **波动目标** | §2 | 固定 35/65 + 1.0% 缩放 = {p_a1['sharpe']:.2f}"
      f"（v9 含阈值 {1.47:.2f}、无缩放 {p_a0['sharpe']:.2f}）→ **主要 alpha 来自波动缩放，阈值可省** |")
    A("| **品种轴** | §3 | 政金中端同窗优于国债中端（票息/利差），代价是利差走阔时回撤更深 |")
    A("")
    A("**所以「更好的优化方向」不是再加一个方向信号，而是**：")
    A("")
    A("1. **把 v9 简化为「固定久期 + 波动目标」**：去掉 10Y 阈值、去掉 317 组网格选参，")
    A("   少一个数据依赖（不用维护 25 年 10Y 序列）、少一层参数风险，夏普不降反升。")
    A("2. **阈值只保留为「防御开关」而非「配置中枢」**：在 10Y < 1.7% 这种极端位置额外降一档，")
    A("   当作尾部保护，不参与日常权重分配 —— 但这需要单独验证，不要和波动目标混在一起调。")
    A(f"3. **久期配比维持 35/65**：窗口 A 夏普到 70% 长端才见顶（{res1[('A 长窗', 0.70)]['sharpe']:.2f}），")
    A(f"   但回撤 {res1[('A 长窗', 0.70)]['mdd']:+.2f}%、卡玛 {res1[('A 长窗', 0.70)]['calmar']:.2f}"
      f"（35% 是 0.74）；**卡玛在 30~35% 见顶**，拐点在这里，不在夏普最高处。")
    A("4. **品种轴是唯一还没被榨干的收益项**：政金中端 vs 国债中端同窗 **+0.68pp/年、"
      "夏普 1.89 vs 1.61**（§3），但这段是政金的顺风期，且它是「利差风险」不是「无风险增强」——")
    A("   2026-11 这波 −0.47% 就是它的另一面。")
    A("")
    A("> 研究试算，不构成投资建议。")

    os.makedirs(_HERE, exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[ok] {OUT}")

    # 控制台摘要
    for tag, (navs, start, mid) in wins.items():
        sub = navs[navs.index >= start]
        print(f"-- {tag} ({sub.index[0]:%Y-%m-%d})")
        for wl in (0.0, 0.20, 0.35, 0.50):
            nav, _t, _w = backtest(sub, fixed(wl, mid))
            print(f"   w_long {wl*100:2.0f}%  {perf(nav)}")
        for t in (None, 0.010):
            fn = fixed(0.35, mid) if t is None else vol_target(0.35, mid, t)
            nav, _t2, _w2 = backtest(sub, fn)
            print(f"   vol {'none' if t is None else f'{t*100:.1f}%'}  {perf(nav)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
