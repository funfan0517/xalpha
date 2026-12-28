#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · 年线乖离单因子温度策略 —— 三样本回测与 §11 有效性判定。

单因子 `dev250`（close / MA250 − 1，日频滚动、满 250 根才给值）由
`v14_combo._factors.calibrate_by` 按 v14 静态生产口径（`T20` 换算公式、36 月窗 /
最少 24 月）校准到统一 0–100 温度刻度，进 `rule.POS_MULT`（aggr_deep）动作表，
在 3 个样本上以与 V14 完全一致的执行口径回测
（月末再平衡、温度折扣 0.00/0.15/0.35/1.00、单边 0.10%、现金 1.5%/年）。
温度读数与 `v14_combo` 生产锚定 `dev250`（`P_dev250`）逐位一致。

产物（相对本文件）：backtest/_v2_report.md · backtest/_v2_results.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9）。

用法：python strategies/dividend/v2_dev250/backtest.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import factor as FC  # noqa: E402
R = FC.R2
S = FC.S13


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def run_sample(name: str, codes, kind: str, desc: str, raw: dict, res: dict) -> dict:
    Rdf = S.synthetic_tr(res, codes) if kind == "synth" else S.fund_nav(codes)
    T = pd.DataFrame({c: FC.heat_by_code(res, c) for c in codes})
    common = T.dropna(how="any").index.intersection(Rdf.dropna(how="any").index).sort_values()
    Rs, Ts = Rdf.loc[common], T.loc[common]
    bench = S.bench_ew_bh(Rs)
    bp = S.perf(bench, cash_y=R.CASH_Y)
    nav = S.simulate(Rs, Ts, "opt", cost=R.COST, cash_y=R.CASH_Y, factor=R.FACTOR)
    p = S.perf(nav, cash_y=R.CASH_Y)
    d_sharpe = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in _seg_bounds(len(Rs)):
        rs, ts = Rs.iloc[a:b], Ts.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(S.simulate(rs, ts, "opt", cost=R.COST, cash_y=R.CASH_Y,
                               factor=R.FACTOR), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo_ok = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds)
                and d_sharpe > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo_ok)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds)
                and d_sharpe > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo_ok)
    path = "A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else ""))
    return dict(
        name=name, codes=codes, kind=kind, desc=desc,
        start=str(common[0].date()), end=str(common[-1].date()), n=len(common) - 1,
        bench=bp,
        cagr=p["cagr"], vol=p["vol"], mdd=p["mdd"], calmar=p["calmar"],
        sharpe=p["sharpe"], total=p["total"], win=p["win"],
        turnover=p["turnover"], exposure=p["exposure"],
        d_sharpe=d_sharpe, d_calmar=p["calmar"] - bp["calmar"],
        excess_cagr=p["cagr"] - bp["cagr"], mdd_gain=p["mdd"] - bp["mdd"],
        seg_ds=seg_ds, valid=bool(a_ok or b_ok), path=path, expo_ok=expo_ok,
    )


def _num(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def build_report(raw, samples) -> str:
    L = ["# V2 · 年线乖离单因子温度策略 —— 三样本回测", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v2_dev250/backtest.py` · 参数 `strategies/dividend/v2_dev250/rule.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9）；模拟结果，非投资建议。")
    L += ["", "## 0. 口径", ""]
    L.append("年线乖离 `dev250 = close / MA250 − 1`（日频滚动、满 250 根才给值，sign=+1，越高越热）由 "
             "`v14_combo._factors.calibrate_by` 按 v14 静态生产口径（`T20`：自身 20/40/60/80 分位 "
             "→ 刻度 20/40/60/80；滚动 36 月、最少 24 月）校准到统一 0–100 温度刻度，"
             "进 `rule.POS_MULT`（aggr_deep：≥85→0.00 / 75–85→0.15 / 65–75→0.35 / <65→1.00）动作表，"
             "目标权重 = 系数/N，剩余现金。与 `v14_combo` 生产锚定 `dev250`（`P_dev250`）同源、逐位一致。")
    L.append("")
    L.append("执行口径与 V14 一致：月末再平衡、单边 0.10%、现金 1.5%/年；"
             "Sharpe = (年化 − 1.5%)/年化波动，Δ 相对各样本等权恒持基准。"
             "有效性按 AGENTS.md §11 路径 A（三段 ΔSharpe 全 >0、全样本 >+0.1、MDD 恶化 ≤2pp）"
             "或路径 B（三段 ΔSharpe 全 >−0.1、全样本 >−0.1、MDD 改善 >5pp），两条路径均要求平均仓位 ≥20%。")
    L += ["", "## 1. 样本与逐样本绩效", ""]
    L.append(_md_table(["样本", "共同月区间", "月数", "恒持年化", "恒持回撤", "恒持Calmar", "恒持Sharpe", "说明"],
        [[s["name"], f"{s['start']}~{s['end']}", s["n"],
          f"{s['bench']['cagr']:.2f}%", f"{s['bench']['mdd']:.1f}%",
          f"{s['bench']['calmar']:.2f}", f"{s['bench']['sharpe']:.2f}", s["desc"]] for s in samples]))
    L.append("")
    L.append(_md_table(["样本", "年化", "回撤", "Calmar", "Sharpe", "ΔSharpe", "年化超额",
                        "回撤改善", "平均仓位", "三段Δ", "§11", "路径"],
        [[s["name"], f"{s['cagr']:.2f}%", f"{s['mdd']:.1f}%", f"{s['calmar']:.2f}",
          f"{s['sharpe']:.2f}", _num(s["d_sharpe"], 2, True),
          _num(s["excess_cagr"], 2, True) + "pp", _num(s["mdd_gain"], 2, True) + "pp",
          f"{(s['exposure'] or 0)*100:.0f}%",
          "/".join(_num(x, 2, True) for x in s["seg_ds"]),
          "通过" if s["valid"] else "—", s["path"] or "—"] for s in samples]))
    L.append("")
    L.append("> 三样本共同窗取单因子温度与收益序列的交集，保证与 v14_combo 生产锚定 `dev250` 同窗可比。")
    L += ["", "## 2. 三样本汇总", ""]
    ex = float(np.mean([s["excess_cagr"] for s in samples]))
    mk = float(np.mean([s["mdd_gain"] for s in samples]))
    ds = float(np.mean([s["d_sharpe"] for s in samples]))
    nv = sum(1 for s in samples if s["valid"])
    L.append(f"- 平均年化超额 **{ex:+.2f}pp**、平均回撤改善 **{mk:+.2f}pp**、平均 ΔSharpe **{ds:+.3f}**；"
             f"§11 通过 **{nv}/3** 样本（路径 {'/'.join(s['path'] or '—' for s in samples)}）。")
    L.append("- 本策略固定采用 v14 `rule.py` 静态生产口径 dev250（36 月窗 + `T20` + `aggr_deep`，即 "
             "`v14_combo/research/04_combo_opt/` 的生产锚定 `P_dev250`）；"
             "第 2 步逐因子选型另给出 `W60/TPCT/uniform5` 研究口径（见 "
             "`v14_combo/research/02_per_factor_table/_per_factor_table.md`），本策略不改生产参数。")
    L += ["", "## 3. 温度档位与操作", ""]
    L.append(_md_table(["温度", "状态", "建议操作"],
        [[{85: "≥85", 75: "75–85", 65: "65–75", 45: "45–65", 35: "35–45", 20: "20–35", 0: "<20"}.get(lo, str(lo)),
          nm, ac] for lo, nm, ac in R.BANDS]))
    L.append("")
    L.append("> 温度是纪律表，不是择时信号；每日读数见 `daily/_v2_signal.md`。"
             "单因子优化与校准口径选型见 `v14_combo/research/02_per_factor_table/` 与 "
             "`03_single_factor_opt/`；本策略固定采用 v14 静态生产口径，不切换生产参数（AGENTS.md §9 / §11）。")
    L += ["", "## 4. 重跑", "", "```powershell",
          "python strategies/dividend/v2_dev250/backtest.py", "```", ""]
    return "\n".join(L)


def main():
    raw = FC.load_raw()
    res = FC.compute(raw)
    samples = []
    for name, codes, kind, desc in R.SAMPLES:
        print(f"[v2] {name} ...", flush=True)
        samples.append(run_sample(name, codes, kind, desc, raw, res))
    os.makedirs(R.BT_DIR, exist_ok=True)
    with open(R.OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples))
    summary = dict(asof=raw["asof"].strftime("%Y-%m-%d"), factor=R.FACTOR,
                   calib=R.CALIB, pos_mult=R.POS_MULT,
                   cost=R.COST, cash_y=R.CASH_Y, samples=samples)
    with open(R.OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[v2] → {R.OUT_MD}")
    for s in samples:
        print(f"  {s['name']}: 年化超额 {s['excess_cagr']:+.2f}pp · "
              f"ΔSharpe {s['d_sharpe']:+.3f} · §11 {s['path'] or '—'}")


if __name__ == "__main__":
    main()
