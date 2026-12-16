# -*- coding: utf-8 -*-
"""波动资产 · V7 变种（自适应波动 + 金叉）· 回测。

池 = 全七腿（`us_gate.POOL` = rule.LEG_ORDER）；信号与回测价格同为各腿真实指数收盘；
默认：每周末（`FREQ="week"`）按 `min(1, TV(ER) / vol20)` 定目标（死区 10pp），
叠加 MA50/200 日频金叉/离场；空仓按货基计息，单边成本 0.1%。

产物（本目录 `backtest/`）：`_v7_us_gate_bt.md` / `_v7_us_gate_bt.jsonl`。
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
sys.path.insert(0, _HERE)

import us_gate as ug  # noqa: E402

OUTDIR = os.path.join(_HERE, "backtest")
OUT_MD = os.path.join(OUTDIR, "_v7_us_gate_bt.md")
OUT_JSONL = os.path.join(OUTDIR, "_v7_us_gate_bt.jsonl")

VARIANTS = [
    ("**本变种默认（自适应波动+金叉，周末调仓）**", dict()),
    ("对照：改回月末调仓（FREQ=month）", dict(FREQ="month")),
    ("对照：关日频离场", dict(EXIT_ON=False)),
    ("对照：关波动层（仅日频离场）", dict(VOL_LAYER_ON=False)),
    ("对照：两层都关（买入持有）", dict(VOL_LAYER_ON=False, EXIT_ON=False)),
]

WINDOWS = [
    ("2022 加息熊市", "2022-01-03", "2022-12-30"),
    ("2025 至今年内", "2025-01-02", "2026-11-02"),
]


def leg_rows():
    rows = []
    for leg in ug.POOL:
        nav = ug.load_nav(leg)
        bh = nav / nav.iloc[0]
        mb = ug.perf(bh)
        for name, over in VARIANTS:
            p = dict(over)
            _, st, _ = ug.build(leg, **p)
            nv = ug.run_leg(st, nav, cost=p.get("COST"), cash=p.get("CASH_ANNUAL"))
            m = ug.perf(nv)
            mdd_me = ug.mdd_sampled(nv)
            rows.append(dict(
                leg=leg, name=ug.rule.LEGS[leg]["name"], variant=name,
                start=nav.index[0].date().isoformat(), end=nav.index[-1].date().isoformat(),
                years=round((nav.index[-1] - nav.index[0]).days / 365.25, 2),
                ann=m["ann"], mdd=m["mdd"], vol=m["vol"], sharpe=m["sharpe"],
                calmar=ug.calmar(nv), mdd_me=mdd_me,
                calmar_me=ug.calmar(nv, mdd_me),
                turnover=ug.turnover(st), trades=ug.n_trades(st),
                expo=float(st.mean()), ann_bh=mb["ann"], mdd_bh=mb["mdd"],
                calmar_bh=ug.calmar(bh), d_ann=(m["ann"] - mb["ann"]) * 100,
                d_mdd=(m["mdd"] - mb["mdd"]) * 100,
            ))
    return rows


def portfolio_all():
    navs, idx = {}, None
    for leg in ug.POOL:
        nav = ug.load_nav(leg)
        navs[leg] = nav
        idx = nav.index if idx is None else idx.intersection(nav.index)
    idx = pd.DatetimeIndex(idx).sort_values()
    navs = {k: v.reindex(idx).ffill() for k, v in navs.items()}
    rows = []
    for name, over in VARIANTS:
        p = dict(over)
        stx = {}
        for leg in ug.POOL:
            _, st, _ = ug.build(leg, **p)
            stx[leg] = st.reindex(idx).ffill()
        nv, inv = ug.portfolio(navs, stx, cost=p.get("COST"), cash=p.get("CASH_ANNUAL"))
        m = ug.perf(nv)
        mdd_me = ug.mdd_sampled(nv)
        rows.append(dict(name=name, cum=m["cum"], ann=m["ann"], vol=m["vol"],
                         mdd=m["mdd"], mdd_me=mdd_me, calmar=ug.calmar(nv),
                         calmar_me=ug.calmar(nv, mdd_me), sharpe=m["sharpe"],
                         expo=inv,
                         trades=sum(ug.n_trades(s) for s in stx.values()),
                         turnover=sum(ug.turnover(s) for s in stx.values()), nav=nv))
    # 额外口径：0.6% 单边成本（场外现实口径），不参与配对比较
    stx = {}
    for leg in ug.POOL:
        _, st, _ = ug.build(leg)
        stx[leg] = st.reindex(idx).ffill()
    nv_hi, inv_hi = ug.portfolio(navs, stx, cost=0.006)
    m_hi, mdd_hi = ug.perf(nv_hi), ug.mdd_sampled(nv_hi)
    cost_row = dict(name="成本 0.6%（场外现实口径）", cum=m_hi["cum"], ann=m_hi["ann"],
                    vol=m_hi["vol"], mdd=m_hi["mdd"], mdd_me=mdd_hi,
                    calmar=ug.calmar(nv_hi), calmar_me=ug.calmar(nv_hi, mdd_hi),
                    sharpe=m_hi["sharpe"], expo=inv_hi,
                    trades=sum(ug.n_trades(s) for s in stx.values()),
                    turnover=sum(ug.turnover(s) for s in stx.values()), nav=nv_hi)
    return rows, cost_row, navs, idx


def check_all():
    out = []
    # 1) 两层都关 == 买入持有（零费）
    ok, note = True, ""
    for leg in ug.POOL:
        nav, st, _ = ug.build(leg, VOL_LAYER_ON=False, EXIT_ON=False)
        nv = ug.run_leg(st, nav, cost=0.0)
        bh = nav / nav.iloc[0]
        rel = abs(float(nv.iloc[-1] / bh.iloc[-1]) - 1.0)
        if rel > 1e-12:
            ok, note = False, f"{leg} 差 {rel:.2e}"
            break
    out.append(("两层都关净值 == 买入持有（零费）", ok, note or "全池逐日一致"))

    # 2) 仓位始终 ∈ [0, 1]；关波动层时只剩 {0, 1}（离场掩码）
    ok, note = True, ""
    for leg in ug.POOL:
        _, st, _ = ug.build(leg)
        if float(st.max()) > 1.0 + 1e-12 or float(st.min()) < -1e-12:
            ok, note = False, f"{leg} 仓位越界 [{st.min():.3f}, {st.max():.3f}]"
            break
        _, st_off, _ = ug.build(leg, VOL_LAYER_ON=False)
        got = set(np.round(st_off.unique(), 9))
        if not got <= {0.0, 1.0}:
            ok, note = False, f"{leg} 关波动层后出现 {sorted(got - {0.0, 1.0})}"
            break
    out.append(("仓位 ∈ [0, 100%]，不加杠杆；关波动层后仅 {0%, 100%}", ok,
                note or "全池均通过"))

    # 3) 看盘决策 + 次一交易日生效（无前视）
    ok, note = True, ""
    freq_default = str(ug.params()["FREQ"])
    for leg in ug.POOL:
        sig = ug.load_signal(leg)
        nav, st, dec = ug.build(leg, EXIT_ON=False)
        sig_idx = pd.DatetimeIndex(sig.index)
        for x in dec:
            d = pd.Timestamp(x["date"])
            pos_s = int(sig_idx.searchsorted(d, side="right"))
            if pos_s < len(sig_idx):
                if freq_default == "month" and \
                        (sig_idx[pos_s].year, sig_idx[pos_s].month) == (d.year, d.month):
                    ok, note = False, f"{leg} 决策日 {d.date()} 不是信号月末"
                    break
                if freq_default == "week":
                    ia, ib = d.isocalendar(), sig_idx[pos_s].isocalendar()
                    if (ia[0], ia[1]) == (ib[0], ib[1]):
                        ok, note = False, f"{leg} 决策日 {d.date()} 不是信号周末"
                        break
        if not ok:
            break
        dts = np.array([x["date"] for x in dec])
        tg = np.array([x["target"] for x in dec])
        exp = []
        for d in st.index:
            prior = dts < d
            exp.append(float(tg[prior][-1]) if prior.any() else 1.0)
        if not np.allclose(st.to_numpy(dtype=float), np.array(exp)):
            ok, note = False, f"{leg} 仓位序列与「最近一次决策」不符"
            break
    out.append((f"决策在信号周期末（FREQ={freq_default}）、仓位只在决策日之后生效（T+1，无前视）",
                ok, note or "全池逐日一致"))

    # 4) 截断最后 6 天重跑：历史仓位与离场掩码不变
    ok, note = True, ""
    for leg in ug.POOL:
        nav, st, dec = ug.build(leg, EXIT_ON=False)
        cut = nav.iloc[:-6]
        st_cut = ug.state_series(cut.index, dec)
        common = st.index.intersection(st_cut.index)
        diff = float((st.reindex(common) - st_cut.reindex(common)).abs().max())
        if diff > 1e-12:
            ok, note = False, f"{leg} 月度状态最大差 {diff:.2e}"
            break
        sig = ug.load_signal(leg)
        m_full = ug.exit_mask(nav.index, sig)
        m_cut = ug.exit_mask(cut.index, sig.loc[:cut.index[-1]])
        d2 = float((m_full.reindex(common).astype(float)
                    - m_cut.reindex(common).astype(float)).abs().max())
        if d2 > 1e-12:
            ok, note = False, f"{leg} 离场掩码差 {d2:.2e}"
            break
    out.append(("截掉最后 6 天重跑，历史仓位与离场掩码不变（无前视）", ok, note or "最大差 0"))

    # 5) 全池恒满时组合 == 等权手工复利（零费）
    navs, idx = {}, None
    for leg in ug.POOL:
        nav = ug.load_nav(leg)
        navs[leg] = nav
        idx = nav.index if idx is None else idx.intersection(nav.index)
    idx = pd.DatetimeIndex(idx).sort_values()
    navs = {k: v.reindex(idx).ffill() for k, v in navs.items()}
    stx = {k: pd.Series(1.0, index=idx) for k in ug.POOL}
    nv, _ = ug.portfolio(navs, stx, cost=0.0)
    manual, rets = 1.0, {k: navs[k].pct_change().fillna(0.0) for k in ug.POOL}
    w = 1.0 / len(ug.POOL)
    for i in range(len(idx)):
        manual *= (1.0 + sum(w * float(rets[k].iloc[i]) for k in ug.POOL))
    rel = abs(manual / float(nv.iloc[-1]) - 1.0)
    out.append((f"全池恒满时组合 == {len(ug.POOL)} 腿等权手工复利（零费）",
                bool(rel < 1e-10), f"差 {rel:.1e}"))

    # 6) 波动层：固定 TV=15%，scale == min(1, TV/vol)，0 ≤ target ≤ 1
    ok, note, n_vol = True, "", 0
    for leg in ug.POOL:
        for x in ug.decisions(leg, TV=0.15):
            if x["vol"] is None:
                continue
            n_vol += 1
            want = min(ug.CAP, 0.15 / x["vol"])
            if (abs(x["scale"] - want) > 1e-9 or not (0.0 <= x["scale"] <= ug.CAP + 1e-12)
                    or x["target"] > 1.0 + 1e-12):
                ok, note = False, (f"{leg} {x['date'].date()} scale {x['scale']:.4f} "
                                   f"want {want:.4f} target {x['target']:.3f}")
                break
        if not ok:
            break
    out.append((f"波动层 scale == min(1, TV/vol)、target ≤ 100%（{n_vol} 条决策）", ok,
                note or "全池逐条一致"))

    # 7) 死区：相邻看盘日目标要么不动、要么变化 ≥ VOL_DEAD
    ok, note = True, ""
    dead = float(ug.params()["VOL_DEAD"] or 0.0)
    n_zero = 0
    for leg in ug.POOL:
        prev = None
        for x in ug.decisions(leg):
            if prev is not None:
                delta = abs(x["target"] - prev["target"])
                if 1e-12 < delta < dead - 1e-9:
                    ok, note = False, (f"{leg} {x['date'].date()} 动了 {delta * 100:.1f}pp"
                                       f"（< 死区 {dead:.0%}）")
                    break
                if delta <= 1e-12:
                    n_zero += 1
            prev = x
        if not ok:
            break
    out.append((f"死区生效：目标要么不动、要么变化 ≥ {dead:.0%}（未变的决策对 {n_zero} 个）", ok,
                note or "全池逐条一致"))

    # 8) 日频离场只减不加：开离场 ≤ 关离场
    ok, note = True, ""
    for leg in ug.POOL:
        _, st_on, _ = ug.build(leg)
        _, st_off, _ = ug.build(leg, EXIT_ON=False)
        d = float((st_on.reindex(st_off.index) - st_off).max())
        if d > 1e-12:
            ok, note = False, f"{leg} 离场后仓位高出 {d:.3f}"
            break
    out.append(("日频离场只减不加：开离场后仓位逐日 ≤ 关离场", ok, note or "全池逐日成立"))
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    p0 = ug.params()
    legs = leg_rows()
    prows, cost_row, navs, idx = portfolio_all()
    checks = check_all()

    base = next(r for r in prows if r["name"].startswith("**本变种默认"))
    static = next(r for r in prows if r["name"].startswith("对照：两层都关"))
    exit_off = next(r for r in prows if r["name"] == "对照：关日频离场")
    vol_off = next(r for r in prows if r["name"].startswith("对照：关波动层"))
    month_alt = next((r for r in prows if "改回月末调仓" in r["name"]), None)
    wins = []
    for label, a, b in WINDOWS:
        for nm, nv in (("本变种默认", base["nav"]), ("两层都关", static["nav"])):
            seg = ug.window_nav(nv, a, b)
            if len(seg) < 5:
                continue
            m = ug.perf(seg)
            wins.append(dict(win=label, name=nm, ret=float(seg.iloc[-1] / seg.iloc[0] - 1.0),
                             mdd=m["mdd"], start=a, end=b))
    bad = [c for c in checks if not c[1]]
    yrs = (idx[-1] - idx[0]).days / 365.25
    win = f"{idx[0].date()} ~ {idx[-1].date()}"
    yr = ug.yearly(base["nav"])
    yr_s = ug.yearly(static["nav"])

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in legs:
            f.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in r.items()}, ensure_ascii=False) + "\n")
        for r in prows:
            f.write(json.dumps({"portfolio": r["name"],
                                **{k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in r.items() if k != "nav"}},
                               ensure_ascii=False) + "\n")
        f.write(json.dumps({"cost_0_6": {k: (round(v, 4) if isinstance(v, float) else v)
                                        for k, v in cost_row.items() if k != "nav"}},
                           ensure_ascii=False) + "\n")
        for r in wins:
            f.write(json.dumps({"window": r["win"],
                                **{k: (round(v, 4) if isinstance(v, float) else v)
                                   for k, v in r.items() if k != "win"}},
                               ensure_ascii=False) + "\n")
        f.write(json.dumps({"checks": [dict(name=n, ok=bool(o), note=t) for n, o, t in checks]},
                           ensure_ascii=False) + "\n")

    L = [
        "# 波动资产 · V7 变种：自适应波动 + 金叉",
        f"> 池 = **全七腿**（`us_gate.POOL` = {', '.join(ug.rule.LEGS[k]['name'] for k in ug.POOL)}）；"
        f"{ug.vdata.us_signal_exec_desc()}。",
        f"> 空仓按货基 {ug.CASH_ANNUAL:.2%} 计息 · 单边成本 {p0['COST']:.1%}。"
        "规则权威源 `v7_golden_cross/us_gate.py` 顶部常量。",
        "",
        "## 1. 规则",
        "",
        "| 环节 | 规则 |",
        "|---|---|",
        "| 信号价 | 各腿真实指数收盘（黄金 518880） |",
        f"| 自适应波动层 | `目标 = min(1, TV(ER20) / vol{p0['VOL_WIN']})`；"
        f"TV 随 ER(20) 滞回按腿切两档（`_adaptive_vol.TV_BY_LEG`）；"
        f"变动 < {float(p0['VOL_DEAD']):.0%} 不调仓 |",
        f"| 看盘 / 调仓频率 | 默认 `FREQ={p0['FREQ']}`：每周最后一个交易日收盘决策 → 次一交易日成交 |",
        f"| 日频离场 / 金叉 | MA{p0['EXIT_FAST']} < MA{p0['EXIT_SLOW']} → 次日清仓；"
        "重新金叉 → 回到最近一次看盘目标 |",
        "| 成本 | 单边 0.1%；空仓按货基 1.40% 计息 |",
        "",
        "## 2. 逐腿（含 0.1% 单边成本）",
        "",
        "| 腿 | 档位 | 年化 | 回撤·日频 | 回撤·月末 | Calmar(月末) | 夏普 | 仓位 | 换手 | 调仓 | vs 买入持有 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for leg in ug.POOL:
        for r in [x for x in legs if x["leg"] == leg]:
            L.append(f"| {r['name']} | {r['variant']} | {ug.fmt_pct(r['ann'])} | "
                     f"{ug.fmt_pct(r['mdd'])} | {ug.fmt_pct(r['mdd_me'])} | "
                     f"{r['calmar_me']:.2f} | {r['sharpe']:.2f} | "
                     f"{r['expo']:.0%} | {r['turnover']:.1f} | {r['trades']} | "
                     f"{r['d_ann']:+.2f}pp / {r['d_mdd']:+.2f}pp |")
    L += [
        "",
        "## 3. 组合层（全七腿等权 1/7）",
        "",
        f"> 样本 `{win}`（{yrs:.1f} 年）。",
        "",
        "| 组合 | 累计 | 年化 | 波动 | 回撤·日频 | 回撤·月末 | Calmar(月末) | 夏普 | 平均仓位 | 调仓 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in prows + [cost_row]:
        L.append(f"| {r['name']} | {ug.fmt_pct(r['cum'], 1)} | {ug.fmt_pct(r['ann'])} | "
                 f"{r['vol'] * 100:.2f}% | {ug.fmt_pct(r['mdd'])} | {ug.fmt_pct(r['mdd_me'])} | "
                 f"{r['calmar_me']:.2f} | {r['sharpe']:.2f} | {r['expo']:.0%} | {r['trades']} |")
    L += [
        "",
        f"> **默认 vs 两层都关（买入持有）**：年化 {ug.fmt_pct(base['ann'])} vs "
        f"{ug.fmt_pct(static['ann'])}（{(base['ann'] - static['ann']) * 100:+.2f}pp）、"
        f"日频回撤 {ug.fmt_pct(base['mdd'])} vs {ug.fmt_pct(static['mdd'])}、"
        f"Calmar(月末) {base['calmar_me']:.2f} vs {static['calmar_me']:.2f}。",
        f"> **离场的作用**：关离场后年化 {ug.fmt_pct(exit_off['ann'])}、"
        f"日频回撤 {ug.fmt_pct(exit_off['mdd'])}、Calmar(月末) {exit_off['calmar_me']:.2f}。",
        f"> **波动层的作用**：关波动层（只留离场）后年化 {ug.fmt_pct(vol_off['ann'])}、"
        f"日频回撤 {ug.fmt_pct(vol_off['mdd'])}、Calmar(月末) {vol_off['calmar_me']:.2f}。",
        *([f"> **看盘频率的作用**：改回月末调仓后年化 {ug.fmt_pct(month_alt['ann'])}、"
           f"日频回撤 {ug.fmt_pct(month_alt['mdd'])}、Calmar(月末) {month_alt['calmar_me']:.2f}。"]
          if month_alt is not None else []),
        f"> 成本 0.1% → 0.6%：年化 {ug.fmt_pct(base['ann'])} → {ug.fmt_pct(cost_row['ann'])}"
        f"（−{(base['ann'] - cost_row['ann']) * 100:.2f}pp）。",
        "",
        "## 4. 压力窗口（默认 vs 买入持有）",
        "",
        "| 窗口 | 区间 | 本变种 收益 | 买入持有 收益 | 本变种 回撤 | 买入持有 回撤 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for i in range(0, len(wins), 2):
        a, b = wins[i], wins[i + 1]
        L.append(f"| {a['win']} | {a['start']} ~ {a['end']} | {ug.fmt_pct(a['ret'])} | "
                 f"{ug.fmt_pct(b['ret'])} | {ug.fmt_pct(a['mdd'])} | {ug.fmt_pct(b['mdd'])} |")
    L += [
        "",
        "## 5. 逐年收益（默认 vs 买入持有）",
        "",
        "| 年份 | 本变种 | 买入持有 | 差 |",
        "|---|---:|---:|---:|",
    ]
    for y in sorted(yr):
        a, b = yr.get(y), yr_s.get(y)
        diff = "—" if (a is None or b is None) else f"{(a - b) * 100:+.2f}pp"
        L.append(f"| {y} | {ug.fmt_pct(a)} | {ug.fmt_pct(b)} | {diff} |")
    L += [
        "",
        "## 6. 硬断言",
        "",
        "| 检查 | 结果 | 备注 |",
        "|---|---|---|",
    ]
    for name, ok, note in checks:
        L.append(f"| {name} | {'✅' if ok else '❌'} | {note} |")
    L += [
        "",
        f"共 {len(checks)} 条，失败 {len(bad)} 条" + ("。" if not bad else
            "：**" + "；".join(c[0] for c in bad) + "**"),
        "",
        "## 7. 口径与已知边界",
        "",
        "1. **样本自 2005 起**（真实指数长库）：完整包含 2008；不含 2000-2002。",
        "2. **信号与回测价格同源（真实指数）**：收益不含汇率、QDII 跟踪误差与分红再投；"
        "美股腿实盘走场外 QDII A 类，对账时按 −1.3pp/年 折算分红。",
        "3. **只降不升、不加杠杆**：波动层是风险预算不是择时；目标指标是回撤/Calmar。",
        "4. **日频离场是「快」的开关，不是趋势预测**：MA50 死叉 MA200 次日清仓、金叉后回到"
        "最近一次看盘目标；V 型急跌可能来回打脸。",
        f"5. **波动层是{'周度' if str(p0['FREQ']) == 'week' else '月度'}慢变量**：低波动阴跌里会满仓挨打；"
        f"它按 `FREQ={p0['FREQ']}` 看盘、"
        f"`|Δ| < {float(p0['VOL_DEAD']):.0%}` 不动手。",
        "6. **QDII 通道风险未计**：纳指/标普 QDII 可能限购、暂停申购；"
        "实盘执行按 T+1~T+2 提交。",
        "",
        "> **模拟结果，非投资建议。**",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    print("报告:", OUT_MD)
    print("结果:", OUT_JSONL)
    print(f"窗口 {win} · {yrs:.1f} 年")
    for r in prows + [cost_row]:
        print(f"  {r['name']:32s} 年化 {ug.fmt_pct(r['ann']):>9s} · "
              f"回撤·日频 {ug.fmt_pct(r['mdd']):>8s} · 回撤·月末 {ug.fmt_pct(r['mdd_me']):>8s} · "
              f"Calmar(月末) {r['calmar_me']:>5.2f} · 夏普 {r['sharpe']:>5.2f} · 仓位 {r['expo']:.0%}")
    print(f"断言 {len(checks) - len(bad)}/{len(checks)} 通过")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
