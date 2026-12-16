# -*- coding: utf-8 -*-
"""V7 · 金叉参数探针：MA50/MA200（现行默认）vs MA5/MA20 / MA20/MA60 / MA60/MA250。

问题（2026-12-16 用户）：日频金叉/离场用的 MA50/MA200 换成更快或更慢的均线对，
是否算有效提升？按 AGENTS.md §11 双路径判定（预热 300 根后 30%/30%/40% 三段）评估。

口径与 `us_gate.build` 完全一致，只改 `EXIT_FAST` / `EXIT_SLOW`：
- 波动层目标仍为默认（week 看盘 + ER20 自适应 TV_BY_LEG + 死区 10pp）；
- 离场仍为 MA{fast} < MA{slow} → 次日清仓（`us_gate.exit_mask` 已 shift(1)），离场只减不加；
- 单边成本 0.1%，空仓按 1.40% 计息。

产物：`_probe_exit_ma.md` / `_probe_exit_ma.jsonl`。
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
_RES = os.path.dirname(_HERE)
_V7 = os.path.dirname(_RES)
if _V7 not in sys.path:
    sys.path.insert(0, _V7)

import us_gate as ug  # noqa: E402

OUT_MD = os.path.join(_HERE, "_probe_exit_ma.md")
OUT_JSONL = os.path.join(_HERE, "_probe_exit_ma.jsonl")

W = 300
SEG_FRAC = (0.30, 0.30, 0.40)
GAIN_MIN = 0.10
MDD_TOL = 0.02
MIN_EXPOSURE = 0.20

# (key, 展示名, EXIT_FAST, EXIT_SLOW)
PAIRS = [
    ("50/200", "MA50/MA200（现行默认）", 50, 200),
    ("5/20", "MA5/MA20", 5, 20),
    ("20/60", "MA20/MA60", 20, 60),
    ("60/250", "MA60/MA250", 60, 250),
]
BASE_KEY = "50/200"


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


# ---------------------------------------------------------------- 逐腿 / 组合
def run_portfolio(fast, slow):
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
        _, st, dec = ug.build(leg, EXIT_FAST=fast, EXIT_SLOW=slow)
        n_dec += len(dec)
        stx[leg] = st.reindex(idx).ffill()
    nv, _exp = ug.portfolio(navs, stx, cost=ug.COST, cash=ug.CASH_ANNUAL)
    nv6, _exp6 = ug.portfolio(navs, stx, cost=0.006, cash=ug.CASH_ANNUAL)
    w = 1.0 / len(ug.POOL)
    daily_exp = sum(w * stx[k] for k in ug.POOL)
    m = seg_metrics(nv, daily_exp)
    m.update(
        ann=float(ug.perf(nv)["ann"]), mdd=float(ug.perf(nv)["mdd"]),
        sharpe=float(ug.perf(nv)["sharpe"]), calmar=float(ug.calmar(nv)),
        ann6=float(ug.perf(nv6)["ann"]), sharpe6=float(ug.perf(nv6)["sharpe"]),
        trades=int(sum((stx[k].diff().abs() > 1e-12).sum() for k in ug.POOL)),
        turnover=float(sum(ug.turnover(stx[k]) for k in ug.POOL)),
        n_dec=n_dec,
    )
    return nv, m


def main():
    # 0) 对账：默认参数与 us_gate.build 逐条一致
    sane = {}
    for leg in ug.POOL:
        _, st0, dec0 = ug.build(leg)
        _, st1, dec1 = ug.build(leg, EXIT_FAST=ug.EXIT_FAST, EXIT_SLOW=ug.EXIT_SLOW)
        d_st = float((st0 - st1).abs().max())
        n_d = sum(1 for a, b in zip(dec0, dec1)
                  if a["date"] != b["date"] or abs(a["target"] - b["target"]) > 1e-12)
        sane[leg] = max(d_st, float(n_d))

    # 1) 逐腿
    leg_rows = []
    for leg in ug.POOL:
        res = {}
        for key, label, fast, slow in PAIRS:
            nav, st, dec = ug.build(leg, EXIT_FAST=fast, EXIT_SLOW=slow)
            nv = ug.run_leg(st, nav, cost=ug.COST, cash=ug.CASH_ANNUAL)
            m = seg_metrics(nv, st)
            m.update(
                ann=float(ug.perf(nv)["ann"]), mdd=float(ug.perf(nv)["mdd"]),
                sharpe=float(ug.perf(nv)["sharpe"]), calmar=float(ug.calmar(nv)),
                trades=ug.n_trades(st), turnover=ug.turnover(st), n_dec=len(dec),
                leg=leg, name=ug.rule.LEGS[leg]["name"], pair=key, label=label,
            )
            res[key] = m
        base = res[BASE_KEY]
        for key, label, _f, _s in PAIRS:
            m = dict(res[key])
            if key == BASE_KEY:
                leg_rows.append(dict(m, base=True, j=None))
            else:
                leg_rows.append(dict(m, base=False, j=judge(m, base)))

    # 2) 组合层
    portfolio = {}
    for key, label, fast, slow in PAIRS:
        nv, m = run_portfolio(fast, slow)
        m.update(pair=key, label=label)
        portfolio[key] = m
    pbase = portfolio[BASE_KEY]
    for key, label, _f, _s in PAIRS:
        if key != BASE_KEY:
            portfolio[key]["judge"] = judge(portfolio[key], pbase)

    # 3) 写 jsonl
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in leg_rows:
            item = {k: v for k, v in r.items() if k not in ("j",)}
            if r.get("j") is not None:
                item["judge"] = r["j"]
            f.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
        for key, _label, _f, _s in PAIRS[1:]:
            m = dict(portfolio[key])
            m["leg"] = "portfolio"
            f.write(json.dumps(m, ensure_ascii=False, default=str) + "\n")

    # 4) 写报告
    L = [
        "# V7 · 金叉参数探针（MA50/200 vs MA5/20 vs MA20/60 vs MA60/250）",
        "",
        "> 问题：日频金叉/离场用更快的 MA5/MA20、MA20/MA60 或更慢的 MA60/MA250 替代现行 MA50/MA200，",
        "> 是否算有效提升？判定按 AGENTS.md §11 双路径（预热 300 根后 30%/30%/40% 三段）。",
        "> 基准 = 现行 `v7_golden_cross` 默认（MA50/MA200，week 看盘 + ER20 自适应 TV + 死区 10pp）。",
        "",
        f"- 对账：默认参数（MA{ug.EXIT_FAST}/MA{ug.EXIT_SLOW}）与 `us_gate.build` 最大差 = "
        f"`{max(sane.values()):.2e}`（应为 0）",
        f"- 口径：单边 0.1%、空仓 1.40%、决策日次一交易日收盘成交；离场 MA{ug.EXIT_FAST}/MA{ug.EXIT_SLOW} 为基准，",
        "  其他档快线 < 慢线 → 次日清仓；预热 300 根后切三段；「预热后夏普 / 回撤 / 平均仓位」均为 §11 判定口径。",
        "",
        "## 1. 组合层（全七腿等权 1/7）",
        "",
        "| 金叉参数 | 年化 | 日频回撤 | Calmar | 夏普 | 预热后夏普 | 平均仓位 | 调仓 | 换手 | "
        "三段夏普 前/中/后 | 相对基准 三段差/全样本 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for key, label, _f, _s in PAIRS:
        m = portfolio[key]
        if key == BASE_KEY:
            extra = "—"
        else:
            j = m["judge"]
            extra = (f"{j['g1']:+.2f} / {j['g2']:+.2f} / {j['g3']:+.2f} · 全 {j['gfull']:+.2f}"
                     f" · MDD {(m['full_mdd'] - pbase['full_mdd']) * 100:+.2f}pp")
        L.append(
            f"| {label} | {m['ann'] * 100:+.2f}% | {m['mdd'] * 100:.2f}% | {m['calmar']:.2f} | "
            f"{m['sharpe']:.2f} | {m['full_sh']:.2f} | {m['avg_pos'] * 100:.0f}% | "
            f"{m['trades']} | {m['turnover']:.0f} | {m['sh1']:.2f} / {m['sh2']:.2f} / {m['sh3']:.2f} | "
            f"{extra} | {'基准' if key == BASE_KEY else reason(m['judge'])} |")

    L += [
        "",
        "## 2. 逐腿（年化 / 日频回撤 / 预热后夏普 / 平均仓位 / 调仓）",
        "",
        "| 腿 | 金叉参数 | 年化 | 日频回撤 | Calmar | 预热后夏普 | 平均仓位 | 调仓 | "
        "全样本Δ夏普 | 三段Δ夏普(前/中/后) | 判定 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in leg_rows:
        if r["base"]:
            jtxt = "基准"
            dj = "—"
            segd = f"{r['sh1']:.2f} / {r['sh2']:.2f} / {r['sh3']:.2f}"
        else:
            j = r["j"]
            jtxt = reason(j)
            dj = f"{j['gfull']:+.2f}"
            segd = f"{j['g1']:+.2f} / {j['g2']:+.2f} / {j['g3']:+.2f}"
        L.append(
            f"| {r['name']} | {r['label']} | {r['ann'] * 100:+.2f}% | {r['mdd'] * 100:.2f}% | "
            f"{r['calmar']:.2f} | {r['full_sh']:.2f} | {r['avg_pos'] * 100:.0f}% | "
            f"{r['trades']} | {dj} | {segd} | {jtxt} |")

    L.append("")
    for key, label, _f, _s in PAIRS[1:]:
        lst = [r for r in leg_rows if r["pair"] == key]
        n_ok = sum(1 for r in lst if r["j"]["ok"])
        n_a = sum(1 for r in lst if r["j"]["ok_a"])
        n_b = sum(1 for r in lst if r["j"]["ok_b"])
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
    b = portfolio[BASE_KEY]
    for key, label, _f, _s in PAIRS[1:]:
        m = portfolio[key]
        j = m["judge"]
        L.append(
            f"- **{label}**：组合 {m['ann'] * 100:+.2f}% / {m['mdd'] * 100:.2f}% / 夏普 {m['sharpe']:.2f} "
            f"vs 基准 {b['ann'] * 100:+.2f}% / {b['mdd'] * 100:.2f}% / 夏普 {b['sharpe']:.2f}；"
            f"预热后夏普 {m['full_sh']:.2f} vs {b['full_sh']:.2f}，"
            f"三段差 {j['g1']:+.2f}/{j['g2']:+.2f}/{j['g3']:+.2f}，全样本Δ夏普 {j['gfull']:+.2f}，"
            f"预热后 MDD {(m['full_mdd'] - b['full_mdd']) * 100:+.2f}pp，平均仓位 {m['avg_pos'] * 100:.0f}%，"
            f"调仓 {m['trades']} vs {b['trades']}，判定：{reason(j)}。")
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("报告:", OUT_MD)
    print("明细:", OUT_JSONL)
    print(f"对账 默认档（{ug.EXIT_FAST}/{ug.EXIT_SLOW}）最大差: {max(sane.values()):.2e}")
    for key, label, _f, _s in PAIRS:
        m = portfolio[key]
        print(f"  [组合] {label:18s} 年化 {m['ann'] * 100:+.2f}% 回撤 {m['mdd'] * 100:.2f}% "
              f"夏普 {m['sharpe']:.2f} Calmar {m['calmar']:.2f} 仓位 {m['avg_pos']:.0%} "
              f"调仓 {m['trades']}")
        if key != BASE_KEY:
            j = m["judge"]
            print(f"         三段差 {j['g1']:+.2f}/{j['g2']:+.2f}/{j['g3']:+.2f} 全 {j['gfull']:+.2f} "
                  f"判定 {reason(j)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
