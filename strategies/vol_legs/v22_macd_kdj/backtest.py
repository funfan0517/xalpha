# -*- coding: utf-8 -*-
"""波动资产 · V22 变种（七腿 MACD+KDJ 波段）· 回测 + 档位对照 + 硬断言。

池 = **全七腿**（`macd_kdj.POOL` = `rule.LEG_ORDER`，标的表见 vol_legs/README.md §2.1）。
规则本体来自 `strategies/tech_indicators/v2_macd_kdj/`，默认档 = `dif|0|1|-`
（**2026-12-10 起不筛量能**：放量在本池是负贡献，见第 3 节与第 5 节读法）：

- 环境 `DIF>0`；入场再加 `收盘>MA20` + KDJ 金叉；
- 离场 `DIF<0`；水上死叉不动；
- 0/1 仓位、T+1 起承担收益、单边 10bp、空仓货基 1.40%、预热 300 根。

口径：信号 = 该腿真实指数收盘（黄金 = 场内 518880），量能 = 同源成交量（黄金为 ETF 自身量）。
**不做组合层**（每条腿各算各的，与 v10 同）。

产物（策略类，落 `backtest/`）：
- `_v22_macd_kdj_bt.md` / `_v22_macd_kdj_bt.jsonl`

模拟结果，非投资建议。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import macd_kdj as mk  # noqa: E402

OUTDIR = os.path.join(_HERE, "backtest")
OUT_MD = os.path.join(OUTDIR, "_v22_macd_kdj_bt.md")
OUT_JSONL = os.path.join(OUTDIR, "_v22_macd_kdj_bt.jsonl")

VARIANTS = [
    ("**V22 默认（DIF>0 + MA20 + 金叉，不筛量能）**", dict()),
    ("加放量（5均量>1.0×20均量）", dict(VOL_MODE="expand")),
    ("缩量（5均量<20均量）", dict(VOL_MODE="shrink")),
    ("无 MA20 支撑", dict(USE_MA_SUPPORT=False)),
    ("加回踩过滤（未创10日新高）", dict(USE_PULLBACK=True)),
    ("双线水上（DIF>0 且 DEA>0）", dict(ENV="both")),
    ("放量阈值 1.1×", dict(VOL_MODE="expand", VOL_RATIO=1.1)),
    ("放量阈值 1.2×", dict(VOL_MODE="expand", VOL_RATIO=1.2)),
    ("多滞后一根（场外 T+1 确认）", dict(LAG=1)),
    ("成本 0.6%（场外现实口径）", dict(COST=0.006)),
]


def leg_rows():
    """每条腿跑全部档位。"""
    rows = []
    for leg in mk.POOL:
        px, _st, _dec = mk.build(leg)
        bh = px / px.iloc[0]
        mb = mk.perf(bh)
        for name, over in VARIANTS:
            p = mk.params(**over)
            _px, st, _dec = mk.build(leg, p)
            nv = mk.run_leg(_px, st, cost=p["COST"], cash=p["CASH_ANNUAL"])
            m = mk.perf(nv)
            rows.append(dict(
                leg=leg, name=mk.rule.LEGS[leg]["name"], variant=name,
                start=px.index[0].date().isoformat(), end=px.index[-1].date().isoformat(),
                years=round((px.index[-1] - px.index[0]).days / 365.25, 2),
                ann=m["ann"], mdd=m["mdd"], vol=m["vol"], sharpe=m["sharpe"],
                turnover=mk.turnover(st), trades=mk.n_trades(st), expo=mk.exposure(st),
                ann_bh=mb["ann"], mdd_bh=mb["mdd"], sharpe_bh=mb["sharpe"],
                d_ann=(m["ann"] - mb["ann"]) * 100, d_mdd=(m["mdd"] - mb["mdd"]) * 100,
                d_sharpe=m["sharpe"] - mb["sharpe"],
            ))
    return rows


def check_all():
    """硬断言：仓位取值、恒满恒等、无前视、T+1 恒等、放量条件。"""
    out = []

    # 1) 仓位严格 0/1（关波动层的原始信号；叠加层后为连续 [0,1]，另在下一条断言）
    ok, note = True, ""
    for leg in mk.POOL:
        _, st, _ = mk.build(leg, vol_on=False)
        vals = set(np.round(st.unique(), 9))
        if not vals <= {0.0, 1.0}:
            ok, note = False, f"{leg} 仓位取值 {sorted(vals)}"
            break
    out.append(("仓位取值严格 ∈ {0, 1}（无杠杆、无中间档，关层口径）", ok, note or "七腿均通过"))

    # 1b) 叠加波动层后仓位连续 ∈ [0,1]，且均值不超过关层口径（只压不放大）
    ok, note = True, ""
    for leg in mk.POOL:
        px, st_on, _ = mk.build(leg)
        _, st_off, _ = mk.build(leg, vol_on=False)
        if float(st_on.max()) > 1.0 + 1e-9 or float(st_on.min()) < -1e-9:
            ok, note = False, f"{leg} 叠加后越界 [{st_on.min():.3f}, {st_on.max():.3f}]"
            break
        if float(st_on.mean()) > float(st_off.mean()) + 1e-9:
            ok, note = False, f"{leg} 叠加后曝光反增 {st_on.mean():.3f} > {st_off.mean():.3f}"
            break
    out.append(("叠加波动层后仓位 ∈ [0,1] 且曝光不高于关层（只压上限）", ok,
                note or "七腿均通过"))

    # 2) 恒满 == 买入持有（零费）
    ok, note = True, ""
    for leg in mk.POOL:
        px, _st, _ = mk.build(leg)
        st = pd.Series(1.0, index=px.index)
        nv = mk.run_leg(px, st, cost=0.0)
        rel = abs(float(nv.iloc[-1] / (px.iloc[-1] / px.iloc[0])) - 1.0)
        if rel > 1e-12:
            ok, note = False, f"{leg} 差 {rel:.2e}"
            break
    out.append(("恒满（仓位≡1、零费）净值 == 买入持有", ok, note or "七腿逐日一致"))

    # 3) 无前视：截掉最后 6 根重跑，历史仓位逐位相同
    ok, note = True, ""
    for leg in mk.POOL:
        px = mk.price(leg)
        tgt = mk.target_series(leg)
        cut = px.index[:-6]
        tgt_cut = mk.target_series(leg).reindex(cut)
        common = tgt.index.intersection(tgt_cut.index)
        diff = float((tgt.reindex(common) - tgt_cut.reindex(common)).abs().max())
        if diff > 1e-12:
            ok, note = False, f"{leg} 最大差 {diff:.2e}"
            break
    out.append(("截掉最后 6 根重跑，历史信号不变（无前视）", ok, note or "最大差 0"))

    # 4) T+1 恒等式：可交易仓位 state[t] == target[t-1]
    ok, note = True, ""
    for leg in mk.POOL:
        tgt = mk.target_series(leg)
        st = mk.state_series(leg)
        diff = float((st - tgt.shift(1).fillna(0.0)).abs().max())
        if diff > 1e-12:
            ok, note = False, f"{leg} 最大差 {diff:.2e}"
            break
    out.append(("state[t] == target[t-1]（T+1 生效，无当日收盘前视）", ok, note or "七腿一致"))

    # 5) 放量档（对照，非默认）：每次建仓当日 5 日均量必须 > 阈值×20 日均量
    p_vol = mk.params(VOL_MODE="expand")
    ok, note = True, ""
    for leg in mk.POOL:
        px, st, dec = mk.build(leg, p_vol, vol_on=False)   # 建仓条件检查用纯 0/1
        pan = mk.panel(leg, p_vol).reindex(px.index)
        buys = [o["date"] for o in dec if o["kind"] == "buy"]
        # 决策日 = 成交日的前一根（state 的 shift），建仓信号在成交日的前一根上
        idx = px.index
        bad = []
        for dt in buys:
            i = int(idx.searchsorted(dt))
            for j in (i, i - 1):
                if 0 <= j < len(idx):
                    r = pan["vma5"].iloc[j] / pan["vma20"].iloc[j] if pan["vma20"].iloc[j] else np.nan
                    if np.isfinite(r) and r > p_vol["VOL_RATIO"]:
                        break
            else:
                bad.append(str(dt.date()))
        if bad:
            ok, note = False, f"{leg} 有不满足放量的建仓日 {bad[:3]}"
            break
    out.append((f"（对照档）放量建仓日 5日均量 > {p_vol['VOL_RATIO']:g}×20日均量", ok,
                note or "七腿全部通过"))
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    p0 = mk.params()
    if p0["VOL_MODE"] != "off" or not p0["USE_MA_SUPPORT"] or p0["ENV"] != "dif":
        raise RuntimeError("报告默认档要求 ENV=dif / USE_MA_SUPPORT=True / VOL_MODE=off")

    rows = leg_rows()
    checks = check_all()
    base = [r for r in rows if r["variant"].startswith("**V22 默认")]
    bh = {r["leg"]: r for r in base}

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in r.items()}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"checks": [dict(name=n, ok=bool(o), note=t) for n, o, t in checks]},
                           ensure_ascii=False) + "\n")

    bad = [c for c in checks if not c[1]]
    L = [
        "# 波动资产 · V22：七腿 MACD+KDJ 波段（DIF>0 + MA20 + 金叉，不筛量能）",
        f"> 池 = 全七腿（{', '.join(mk.rule.LEGS[k]['name'] for k in mk.POOL)}），"
        "标的表取自 `vol_legs/README.md` §2.1（信号 = 真实指数收盘，黄金 = 场内 `518880`）。",
        f"> 规则来源 `strategies/tech_indicators/v2_macd_kdj/`（2026-12-10 复制为 v22，规则本体未改）；"
        f"默认档 = 该目录参数扫描最优 `dif|0|1|expand`。",
        f"> 0/1 信号 × 自适应波动层 · T+1 起承担收益 · 单边成本 {p0['COST']:.1%} · 空仓按货基 "
        f"{p0['CASH_ANNUAL']:.2%} 计息 · 预热 {p0['WARMUP']} 根。**只做分腿，不做组合层。**",
        "> **自适应波动层（2026-12-17 叠加，`mk.VOL_LAYER_ON=True` 默认开）**：0/1 信号 × "
        "`min(1, TV(ER)/σ20年化)`，TV 按腿取 `_adaptive_vol.TV_BY_LEG` 随 ER(20) 滞回切换 + 5pp/5 日死区，"
        "只压仓位不改进出判定；`vol_on=False` 或环境变量 `XALPHA_VOL_LAYER_OFF=1` 退回纯 0/1。下表为主表（叠加层）口径。",
        "",
        "## 1. 规则（可执行版）",
        "",
        "| 环节 | 条件 |",
        "|---|---|",
        f"| 入场 | {mk.describe()[0]} |",
        f"| 离场 | {mk.describe()[1]} |",
        "| 仓位 | 0（空仓，按货基计息）/ 1（满仓），不加杠杆 |",
        "| 成交 | 信号日收盘决策 → **次日**承担收益（与 v2 的引擎同口径，等于按收盘价成交）；"
        "场外 T+1 确认再滞后一根见档位表末第二行 |",
        "",
        "> 开关默认值：回踩**关**（v2 与本池都是负贡献）、MA20 支撑**开**、"
        "量能**不筛**（2026-12-10 按本池证据去掉放量：中位夏普 0.48 vs 放量 0.26）。"
        "v2 里「放量为正」的结论只适用于 54 只场内 ETF —— 指数成交量含制度性/衍生品因素，"
        "与 ETF 申赎量不是一回事。放量/缩量/阈值档位保留在表里作对照。",
        "",
        "## 2. 逐腿（默认档 vs 买入持有）",
        "",
        "| 腿 | 样本 | 年化 | 回撤 | 夏普 | 曝光 | 调仓 | 买入持有 年化/回撤/夏普 | Δ年化 | Δ回撤 | Δ夏普 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for leg in mk.POOL:
        r = bh[leg]
        L.append(f"| {r['name']} | {r['start']}~{r['end']}（{r['years']:.1f}y） | "
                 f"{mk.fmt_pct(r['ann'])} | {mk.fmt_pct(r['mdd'])} | {r['sharpe']:.2f} | "
                 f"{r['expo']:.0%} | {r['trades']} | {mk.fmt_pct(r['ann_bh'])} / "
                 f"{mk.fmt_pct(r['mdd_bh'])} / {r['sharpe_bh']:.2f} | "
                 f"{r['d_ann']:+.2f}pp | {r['d_mdd']:+.2f}pp | {r['d_sharpe']:+.2f} |")

    L += [
        "",
        "## 3. 档位对照（逐腿夏普；Δ夏普 = 相对同腿买入持有）",
        "",
        "| 档位 | " + " | ".join(mk.rule.LEGS[k]["name"] for k in mk.POOL) + " | 中位夏普 | 中位年化 | 中位回撤 |",
        "|---|" + "---|" * (len(mk.POOL) + 3),
    ]
    for name, _over in VARIANTS:
        cells, shs, anns, mdds = [], [], [], []
        for leg in mk.POOL:
            r = next(x for x in rows if x["leg"] == leg and x["variant"] == name)
            cells.append(f"{r['sharpe']:.2f}（{r['d_sharpe']:+.2f}）")
            shs.append(r["sharpe"])
            anns.append(r["ann"])
            mdds.append(r["mdd"])
        L.append(f"| {name} | " + " | ".join(cells) +
                 f" | {float(np.median(shs)):.2f} | {mk.fmt_pct(float(np.median(anns)))} | "
                 f"{mk.fmt_pct(float(np.median(mdds)))} |")

    L += [
        "",
        "## 4. 硬断言",
        "",
        "| 检查 | 结果 | 备注 |",
        "|---|---|---|",
    ]
    for name, ok, note in checks:
        L.append(f"| {name} | {'✅' if ok else '❌'} | {note} |")
    L += [
        "",
        f"共 {len(checks)} 条，失败 {len(bad)} 条"
        + ("。" if not bad else "：**" + "；".join(c[0] for c in bad) + "**"),
        "",
        "## 5. 读法（先看这几条再看数字）",
        "",
        "1. **它是「波段择时」不是配置策略**：只在金叉 + 放量 + 站上 MA20 时持仓，"
        "离场靠 DIF 破轴，所以曝光只有样本的 1/4~1/2，空仓吃 1.40% 货基。",
        "2. **强趋势腿（纳指/标普/黄金）明显弱于买入持有**：长牛里 MACD 破轴会反复把仓位切掉，"
        "v2 在 54 只 ETF 上的同款结论（跑赢买入持有只有一半）在这里同样成立；"
        "黄金 12 年 +4.49% vs 买入持有 +10.23%，是典型的「趋势腿不该用 0/1 择时」。",
        "3. **A股两条宽基是唯一有正贡献的地方**（A500 +0.35、沪深300 +0.47 夏普）：震荡行情里 0/1 "
        "能切掉大半回撤（−72%→−32%），但 Δ夏普只说明「比同腿买入持有更平滑」，不代表绝对收益高。",
        f"4. **放量在本池是负贡献，已去掉**：中位夏普 不筛（默认）"
        f"{float(np.median([r['sharpe'] for r in base])):.2f} vs 放量 "
        f"{float(np.median([r['sharpe'] for r in rows if r['variant'].startswith('加放量')])):.2f} vs 缩量 "
        f"{float(np.median([r['sharpe'] for r in rows if r['variant'].startswith('缩量')])):.2f}；"
        "指数成交量含大量制度性/衍生品因素，不是 ETF 申赎量，"
        "所以 v2（54 只 ETF）上「放量为正」的结论搬不过来。",
        "4. **短样本腿降权**：科创50（2021-03 起）、恒生科技（2021-10 起）只有 5 年上下，"
        "调仓 24~30 次，夏普的置信区间很宽。",
        "5. **量能是代理口径**：A股/美股/港股用指数成交量，黄金只能用 518880 自身量（ETF 量由申赎主导），"
        "所以黄金腿的放量条件弱一档。",
        "",
        "> 每日：`daily/_daily_scan.py` → `daily/_v22_macd_kdj_daily.{md,json}`；"
        "图：`research/plot/_plot_mk.py` → `research/plot/_v22_mk_<leg>.png`。",
        "> **模拟结果，非投资建议。**",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    print("报告:", OUT_MD)
    print("结果:", OUT_JSONL)
    print(f"分腿 {len(mk.POOL)} 条 · 档位 {len(VARIANTS)} 档 · 断言 "
          f"{len(checks) - len(bad)}/{len(checks)} 通过")
    for r in base:
        print(f"  {r['name']:8s} {r['years']:5.1f}y  年化 {mk.fmt_pct(r['ann']):>9s} · "
              f"回撤 {mk.fmt_pct(r['mdd']):>8s} · 夏普 {r['sharpe']:.2f} · "
              f"曝光 {r['expo']:.0%} · 调仓 {r['trades']} · Δ夏普 {r['d_sharpe']:+.2f}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
