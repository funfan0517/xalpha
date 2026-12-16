# -*- coding: utf-8 -*-
"""V7 · 看盘频率探针：月末（对照）vs 周末（现行默认）vs 每日（均保留死区 10pp + 日频离场）。

问题（2026-12-16 用户）：月度目标只看一次（月末），日频离场已在日频看盘；
若把波动层目标重算也改成每周 / 每日一次，加减仓会更及时，且死区（`VOL_DEAD=10pp`）
仍能过滤微调。按 AGENTS.md §11 双路径判定（预热 300 根后 30%/30%/40% 三段）评估。

口径与 `us_gate.build` 完全一致，仅替换「决策日集合」：
- month：每月最后一个交易日（= `us_gate.month_ends`，作对照基准）；
- week ：每周最后一个交易日（ISO 周分组取组内最后交易日，现行默认）；
- day  ：每个交易日；
所有决策仍为 t 日收盘算目标、t+1 收盘生效（`us_gate.state_series`），
离场仍为 MA50 < MA200 → 次日清仓（`us_gate.exit_mask` 已 shift(1)）；
单边成本 0.1%，空仓按 1.40% 计息。

产物：`_probe_freq.md` / `_probe_freq.jsonl`。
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
_V7 = os.path.dirname(os.path.dirname(_HERE))
if _V7 not in sys.path:
    sys.path.insert(0, _V7)

import us_gate as ug  # noqa: E402

OUT_MD = os.path.join(_HERE, "_probe_freq.md")
OUT_JSONL = os.path.join(_HERE, "_probe_freq.jsonl")

W = 300
SEG_FRAC = (0.30, 0.30, 0.40)
GAIN_MIN = 0.10
MDD_TOL = 0.02
MIN_EXPOSURE = 0.20
FREQS = [("month", "月末（对照）"), ("week", "每周（现行默认）"), ("day", "每日")]


# ---------------------------------------------------------------- 决策日集合
def review_dates(idx, freq):
    idx = pd.DatetimeIndex(idx)
    if freq == "month":
        return list(ug.month_ends(idx))
    if freq == "day":
        return list(idx)
    if freq == "week":
        iso = idx.isocalendar()
        keys = list(zip(iso["year"].to_numpy(), iso["week"].to_numpy()))
        out = []
        for i in range(len(idx) - 1):
            if keys[i] != keys[i + 1]:
                out.append(idx[i])
        if len(idx):
            # 样本末根只有在确实是本周最后一个交易日时才计入（同 month_ends 的思路）
            last = idx[-1]
            nxt = last + pd.offsets.BDay(1)
            nk = nxt.isocalendar()
            lk = last.isocalendar()
            if (nk[0], nk[1]) != (lk[0], lk[1]):
                out.append(last)
        return out
    raise KeyError(freq)


def decisions_on(leg, freq, **kw):
    """与 `us_gate.decisions` 同构，只改决策日集合；month 应与原实现逐条一致。"""
    p = ug.params(**kw)
    sig = ug.load_signal(leg)
    tvs = ug.target_vol(sig, leg, p)
    vol = ug.vol_series(sig, p) if tvs is not None else None
    dead = float(p["VOL_DEAD"] or 0.0)
    hold = 1.0
    out = []
    for d in review_dates(sig.index, freq):
        close = float(sig.loc[d])
        v = float(vol.loc[d]) if vol is not None and d in vol.index else None
        tv_d = float(tvs.loc[d]) if tvs is not None and d in tvs.index else 0.0
        scale = ug.vol_scale(v, p, tv=tv_d)
        tgt = scale
        if dead > 0.0 and vol is not None and abs(tgt - hold) < dead:
            tgt = hold
        hold = tgt
        out.append(dict(date=d, close=close, vol=v, tv=tv_d, scale=scale, target=tgt))
    return out


def build_on(leg, freq, **kw):
    p = ug.params(**kw)
    nav = ug.load_nav(leg)
    sig = ug.load_signal(leg)
    dec = decisions_on(leg, freq, **kw)
    st = ug.state_series(nav.index, dec)
    m = ug.exit_mask(nav.index, sig, p)
    if m is not None:
        st = st.where(m, 0.0)
    return nav, st.astype(float), dec


# ---------------------------------------------------------------- 指标 / 判定
def edges_of(n):
    post = n - W
    a = W + int(post * SEG_FRAC[0])
    b = W + int(post * (SEG_FRAC[0] + SEG_FRAC[1]))
    return [W, a, b, n]


def seg_metrics(nav, st):
    n = len(nav)
    edges = edges_of(n)
    full = ug.perf(nav.iloc[W:])
    segs = [ug.perf(nav.iloc[edges[i]:edges[i + 1]]) for i in range(3)]
    return dict(
        start=str(nav.index[0].date()), end=str(nav.index[-1].date()),
        full_sh=float(full["sharpe"]) if np.isfinite(full["sharpe"]) else -9.0,
        full_ann=float(full["ann"]) if np.isfinite(full["ann"]) else float("nan"),
        full_mdd=float(full["mdd"]),
        full_calmar=float(ug.calmar(nav.iloc[W:])),
        sh1=float(segs[0]["sharpe"]) if np.isfinite(segs[0]["sharpe"]) else -9.0,
        sh2=float(segs[1]["sharpe"]) if np.isfinite(segs[1]["sharpe"]) else -9.0,
        sh3=float(segs[2]["sharpe"]) if np.isfinite(segs[2]["sharpe"]) else -9.0,
        avg_pos=float(st.iloc[W:].mean()),
        n_tr=int((st.diff().abs() > 1e-12).iloc[W:].sum()),
    )


def judge(m, b):
    g1 = m["sh1"] - b["sh1"]
    g2 = m["sh2"] - b["sh2"]
    g3 = m["sh3"] - b["sh3"]
    gfull = m["full_sh"] - b["full_sh"]
    mdd_ok = m["full_mdd"] >= b["full_mdd"] - MDD_TOL
    exp_ok = m["avg_pos"] >= MIN_EXPOSURE - 1e-9
    ok_a = (g1 > 0) and (g2 > 0) and (g3 > 0) and (gfull > GAIN_MIN) and mdd_ok and exp_ok
    mdd_better = m["full_mdd"] - b["full_mdd"] > 0.05
    ok_b = ((g1 > -0.1) and (g2 > -0.1) and (g3 > -0.1)
            and (gfull > -0.1) and mdd_better and exp_ok)
    path = "A+B" if (ok_a and ok_b) else ("A" if ok_a else ("B" if ok_b else ""))
    return dict(g1=g1, g2=g2, g3=g3, gfull=gfull,
                mdd_ok=mdd_ok, exp_ok=exp_ok,
                ok_a=ok_a, ok_b=ok_b, path=path, ok=bool(path))


def reason(j):
    if j["ok"]:
        return f"通过({j['path']})"
    why = []
    for name, val in (("前30%", j["g1"]), ("中30%", j["g2"]), ("后40%", j["g3"])):
        if not (val > 0):
            why.append(f"{name} {val:+.2f}")
    if not (j["gfull"] > GAIN_MIN):
        why.append(f"全样本 {j['gfull']:+.2f}≤0.1")
    if not j["mdd_ok"]:
        why.append("MDD 恶化>2pp")
    if not j["exp_ok"]:
        why.append("仓位暴露<20%")
    return "；".join(why)


def run_portfolio(freq):
    navs, idx = {}, None
    for leg in ug.POOL:
        nav = ug.load_nav(leg)
        navs[leg] = nav
        idx = nav.index if idx is None else idx.intersection(nav.index)
    idx = pd.DatetimeIndex(idx).sort_values()
    navs = {k: v.reindex(idx).ffill() for k, v in navs.items()}
    stx = {}
    n_dec = 0
    for leg in ug.POOL:
        _, st, dec = build_on(leg, freq)
        n_dec += len(dec)
        stx[leg] = st.reindex(idx).ffill()
    nv, _inv = ug.portfolio(navs, stx, cost=ug.COST, cash=ug.CASH_ANNUAL)
    w = 1.0 / len(ug.POOL)
    daily_exp = sum(w * stx[k] for k in ug.POOL)
    return nv, stx, daily_exp, navs, idx, n_dec


def main():
    # 0) 对账：默认 frequency 档 == us_gate.build
    sane = {}
    for leg in ug.POOL:
        nav0, st0, dec0 = ug.build(leg)
        nav1, st1, dec1 = build_on(leg, str(ug.params()["FREQ"]))
        d_st = float((st0 - st1).abs().max())
        n_d = sum(1 for a, b in zip(dec0, dec1)
                  if a["date"] != b["date"] or abs(a["target"] - b["target"]) > 1e-12)
        sane[leg] = max(d_st, float(n_d))
    rows, leg_rows = [], []

    # 1) 逐腿
    for leg in ug.POOL:
        res = {}
        base = None
        nav = None
        for freq, label in FREQS:
            nav, st, dec = build_on(leg, freq)
            nv = ug.run_leg(st, nav, cost=ug.COST, cash=ug.CASH_ANNUAL)
            m = seg_metrics(nv, st)
            m["ann"] = float(ug.perf(nv)["ann"])
            m["mdd"] = float(ug.perf(nv)["mdd"])
            m["sharpe"] = float(ug.perf(nv)["sharpe"])
            m["calmar"] = float(ug.calmar(nv))
            m["trades"] = int((st.diff().abs() > 1e-12).sum())
            m["expo"] = float(st.mean())
            m["n_dec"] = len(dec)
            m["freq"] = freq
            m["leg"] = leg
            m["name"] = ug.rule.LEGS[leg]["name"]
            if freq == "month":
                base = m
            res[freq] = m
            rows.append(m)
        for freq, label in FREQS:
            if freq == "month":
                leg_rows.append(dict(res[freq], label=label, base=True, j=None))
                continue
            j = judge(res[freq], base)
            leg_rows.append(dict(res[freq], label=label, base=False, j=j))

    # 2) 组合层
    portfolio = {}
    pbase = None
    pnavs = {}
    for freq, label in FREQS:
        nv, stx, daily_exp, navs, idx, n_dec = run_portfolio(freq)
        pnavs[freq] = nv
        m = seg_metrics(nv, daily_exp)
        nv6, _ = ug.portfolio(navs, stx, cost=0.006, cash=ug.CASH_ANNUAL)
        m.update(ann=float(ug.perf(nv)["ann"]), mdd=float(ug.perf(nv)["mdd"]),
                 sharpe=float(ug.perf(nv)["sharpe"]), calmar=float(ug.calmar(nv)),
                 ann6=float(ug.perf(nv6)["ann"]), mdd6=float(ug.perf(nv6)["mdd"]),
                 sharpe6=float(ug.perf(nv6)["sharpe"]),
                 trades=int(sum((stx[k].diff().abs() > 1e-12).sum() for k in ug.POOL)),
                 turnover=float(sum(ug.turnover(stx[k]) for k in ug.POOL)),
                 expo=float(daily_exp.mean()), freq=freq, label=label, n_dec=n_dec)
        if freq == "month":
            pbase = m
        else:
            m["judge"] = judge(m, pbase)
        portfolio[freq] = m

    # 3) 写 jsonl
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in leg_rows:
            item = {k: v for k, v in r.items() if k not in ("j",)}
            if r.get("j") is not None:
                item["judge"] = r["j"]
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        for freq, _ in FREQS[1:]:
            m = dict(portfolio[freq])
            m["leg"] = "portfolio"
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    # 4) 写报告
    L = [
        "# V7 · 看盘频率探针（月末 vs 周末 vs 每日，均含死区 10pp + 日频离场）",
        "",
        "> 问题：波动层目标只在月末看一次，是否改成每周 / 每日看一次（死区 10pp 过滤微调，",
        "> 加减仓更及时）？判定按 AGENTS.md §11（预热 300 根后 30%/30%/40% 三段）。",
        "> 基准 = month 档（对照，month 档已按 `us_gate.month_ends` 对账）；",
        f"> 现行默认 = `{ug.params()['FREQ']}` 档（与 `us_gate.build` 逐条对账）。",
        "",
        f"- 对账：默认档（{ug.params()['FREQ']}）与原实现最大差 = `{max(sane.values()):.2e}`（应为 0）",
        f"- 样本：逐腿按各腿可用历史；组合层共同样本 `{portfolio['month']['start']} ~ "
        f"{portfolio['month']['end']}`（{portfolio['month']['start']} 至 {portfolio['month']['end']}）",
        "- 口径：单边 0.1%、空仓 1.40%、月末/周末/每日均为收盘算目标、次一交易日收盘生效；",
        "  离场 MA50 < MA200 → 次日清仓（三档相同）；预热 300 根后切三段。",
        "> 「夏普」= 全期（含预热期）；「预热后夏普」= §11 判定口径（预热 300 根后全样本），"
        "三段差与判定均以预热后为准。",
        "",
        "## 1. 组合层（全七腿等权 1/7）",
        "",
        "| 看盘频率 | 决策数 | 年化 | 日频回撤 | Calmar | 夏普 | 预热后夏普 | 年化@0.6% | 夏普@0.6% | 平均仓位 | 调仓笔数 | 换手 | 三段夏普 前/中/后 | 相对基准 三段差/全样本 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for freq, label in FREQS:
        m = portfolio[freq]
        if freq == "month":
            j = None
            extra = "—"
        else:
            j = m["judge"]
            extra = (f"{j['g1']:+.2f} / {j['g2']:+.2f} / {j['g3']:+.2f} · 全 {j['gfull']:+.2f}"
                     f" · 预热后MDD {(m['full_mdd'] - pbase['full_mdd']) * 100:+.2f}pp")
        L.append(
            f"| {label} | {m['n_dec']} | "
            f"{m['ann'] * 100:+.2f}% | {m['mdd'] * 100:.2f}% | {m['calmar']:.2f} | "
            f"{m['sharpe']:.2f} | {m['full_sh']:.2f} | {m['ann6'] * 100:+.2f}% | "
            f"{m['sharpe6']:.2f} | {m['expo'] * 100:.0f}% | {m['trades']} | {m['turnover']:.0f} | "
            f"{m['sh1']:.2f} / {m['sh2']:.2f} / {m['sh3']:.2f} | {extra} | "
            f"{'基准' if freq == 'month' else (reason(j) if j else '—')} |")

    L += [
        "",
        "## 2. 逐腿（年化 / 日频回撤 / 夏普 / 平均仓位 / 调仓次数）",
        "",
        "| 腿 | 频率 | 决策数 | 年化 | 日频回撤 | Calmar | 夏普 | 预热后夏普 | 平均仓位 | 调仓 | 全样本Δ夏普 | 三段Δ夏普(前/中/后) | 判定 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in leg_rows:
        if r["freq"] == "month":
            jtxt = "基准"
            dj = "—"
            segd = f"{r['sh1']:.2f} / {r['sh2']:.2f} / {r['sh3']:.2f}"
        else:
            j = r["j"]
            jtxt = reason(j)
            dj = f"{j['gfull']:+.2f}"
            segd = f"{r['sh1'] - leg_base(leg_rows, r['leg'])['sh1']:+.2f} / " \
                   f"{r['sh2'] - leg_base(leg_rows, r['leg'])['sh2']:+.2f} / " \
                   f"{r['sh3'] - leg_base(leg_rows, r['leg'])['sh3']:+.2f}"
        L.append(
            f"| {r['name']} | {r['label']} | {r['n_dec']} | {r['ann'] * 100:+.2f}% | "
            f"{r['mdd'] * 100:.2f}% | {r['calmar']:.2f} | {r['sharpe']:.2f} | "
            f"{r['full_sh']:.2f} | {r['expo'] * 100:.0f}% | {r['trades']} | {dj} | {segd} | {jtxt} |")

    # 逐腿通过统计
    for freq, label in FREQS[1:]:
        lst = [r for r in leg_rows if r["freq"] == freq]
        n_ok = sum(1 for r in lst if r["j"]["ok"])
        n_b = sum(1 for r in lst if r["j"]["ok_b"])
        n_a = sum(1 for r in lst if r["j"]["ok_a"])
        L.append("")
        L.append(f"- {label}：逐腿通过 **{n_ok}/{len(lst)}**（路径 A {n_a}，路径 B {n_b}）；"
                 f"失败原因：" + "；".join(f"{r['name']} {reason(r['j'])}"
                                           for r in lst if not r["j"]["ok"]))

    L += [
        "",
        "## 3. 结论",
        "",
        "> 以下为机械判定，非投资建议。",
        "",
    ]
    for freq, label in FREQS[1:]:
        m = portfolio[freq]
        j = m["judge"]
        b = portfolio["month"]
        start_s = str(portfolio["month"]["start"]); end_s = str(portfolio["month"]["end"])
        L.append(
            f"- **{label}**：组合 {m['ann'] * 100:+.2f}% / {m['mdd'] * 100:.2f}% / 夏普 {m['sharpe']:.2f} "
            f"vs 月末 {b['ann'] * 100:+.2f}% / {b['mdd'] * 100:.2f}% / 夏普 {b['sharpe']:.2f}；"
            f"样本（{start_s}~{end_s}）预热后夏普 {m['full_sh']:.2f} vs {b['full_sh']:.2f}，"
            f"三段差 {j['g1']:+.2f}/{j['g2']:+.2f}/{j['g3']:+.2f}，全样本Δ夏普 {j['gfull']:+.2f}，"
            f"判定：{reason(j)}；换手 {m['turnover']:.0f} vs {b['turnover']:.0f}，"
            f"0.6% 成本年化 {m['ann6'] * 100:+.2f}% vs {b['ann6'] * 100:+.2f}%（"
            f"{(m['ann6'] - b['ann6']) * 100:+.2f}pp）。")
    L += [
        "",
        "> 注：三档都比较「波动层目标按该频率重算 + 死区 10pp」；日频离场三档一致。",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("报告:", OUT_MD)
    print("明细:", OUT_JSONL)
    print(f"对账 默认档（{ug.params()['FREQ']}）最大差: {max(sane.values()):.2e}")
    for freq, label in FREQS:
        m = portfolio[freq]
        print(f"  [组合] {label:10s} 年化 {m['ann'] * 100:+.2f}% 回撤 {m['mdd'] * 100:.2f}% "
              f"夏普 {m['sharpe']:.2f} Calmar {m['calmar']:.2f} 仓位 {m['expo']:.0%} 调仓 {m['trades']}")
        if freq != "month":
            j = m["judge"]
            print(f"         三段差 {j['g1']:+.2f}/{j['g2']:+.2f}/{j['g3']:+.2f} 全 {j['gfull']:+.2f} "
                  f"判定 {reason(j)}")
    return 0


def leg_base(rows, leg):
    for r in rows:
        if r["leg"] == leg and r["freq"] == "month":
            return r
    raise KeyError(leg)


if __name__ == "__main__":
    sys.exit(main())
