#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 六因子全组合温度策略 —— 63 个等权组合横向回测（优化口径）。

候选 = rule.FACTORS 的 63 个非空子集（6 个单因子 + 57 个 2~6 因子等权组合），
全部走同一温度校准刻度（36 月滚动窗、最少 24 月）与同一优化后 POS_MULT 动作表
（aggr：≥85→0 / 75–85→0.25 / 65–75→0.50 / <65→1.00），在 3 个样本上以同一执行口径
（月末再平衡、单边 0.10%、现金 1.5%/年）回测。

排名口径：Calmar 平均名次 + Sharpe 平均名次（越低越好），
另按 AGENTS.md §11 的两条通过路径（路径 A 常规增强 / 路径 B 回撤改善）做有效性判定，
仓位暴露硬下限 20%。

产物（相对本文件）：backtest/_v14_report.md · backtest/_v14_results.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9）。

用法：python strategies/dividend/v14_combo/backtest.py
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

import combo as CB  # noqa: E402
R = CB.R14
S = CB.S13
NAMES = [CB.name_of(cb) for cb in CB.COMBOS]
K_OF = {CB.name_of(cb): len(cb) for cb in CB.COMBOS}


def _common(mats: dict, Rdf: pd.DataFrame) -> pd.DatetimeIndex:
    common = None
    for T in mats.values():
        v = T.dropna(how="any").index
        common = v if common is None else common.intersection(v)
    return common.intersection(Rdf.dropna(how="any").index).sort_values()


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def _run_one(Rs: pd.DataFrame, T: pd.DataFrame, bench: pd.Series, bp: dict) -> dict:
    nav = S.simulate(Rs, T, "opt", cost=R.COST, cash_y=R.CASH_Y)
    p = S.perf(nav, cash_y=R.CASH_Y)
    d_sharpe = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in _seg_bounds(len(Rs)):
        rs, ts = Rs.iloc[a:b], T.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            continue
        bs = S.bench_ew_bh(rs)
        bps = S.perf(bs, cash_y=R.CASH_Y)
        sp = S.perf(S.simulate(rs, ts, "opt", cost=R.COST, cash_y=R.CASH_Y), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - bps["sharpe"])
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
        cagr=p["cagr"], vol=p["vol"], mdd=p["mdd"], calmar=p["calmar"],
        sharpe=p["sharpe"], total=p["total"], win=p["win"],
        turnover=p["turnover"], exposure=p["exposure"],
        d_sharpe=d_sharpe, d_calmar=p["calmar"] - bp["calmar"],
        excess_cagr=p["cagr"] - bp["cagr"], mdd_gain=p["mdd"] - bp["mdd"],
        seg_ds=seg_ds, valid=bool(a_ok or b_ok), path=path, expo_ok=expo_ok,
    )


def run_sample(name: str, codes, kind: str, desc: str, raw: dict, res: dict) -> dict:
    Rdf = S.synthetic_tr(res, codes) if kind == "synth" else S.fund_nav(codes)
    mats = {nm: pd.DataFrame({c: CB.heat_by_code(res, c)[nm] for c in codes}) for nm in NAMES}
    common = _common(mats, Rdf)
    Rs = Rdf.loc[common]
    bench = S.bench_ew_bh(Rs)
    bp = S.perf(bench, cash_y=R.CASH_Y)
    per = {}
    for nm in NAMES:
        per[nm] = _run_one(Rs, mats[nm].loc[common], bench, bp)
    # 样本内名次（Calmar / Sharpe 降序）
    for key, rk in (("calmar", "calmar_rank"), ("sharpe", "sharpe_rank")):
        order = sorted(NAMES, key=lambda nm: per[nm][key], reverse=True)
        for i, nm in enumerate(order):
            per[nm][rk] = i + 1
    return dict(name=name, codes=codes, kind=kind, desc=desc,
                start=str(common[0].date()), end=str(common[-1].date()),
                n=len(common) - 1, bench=bp, per=per)


def _num(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def build_report(raw, samples, agg) -> str:
    order = sorted(NAMES, key=lambda nm: (agg[nm]["total_rank"], -agg[nm]["d_sharpe"], nm))
    n_valid_any = sum(1 for nm in NAMES if agg[nm]["n_valid"] >= 1)
    n_valid_2 = sum(1 for nm in NAMES if agg[nm]["n_valid"] >= 2)
    n_valid_3 = sum(1 for nm in NAMES if agg[nm]["n_valid"] == 3)
    L = [f"# V14 · 六因子全组合温度策略 —— 63 候选横向回测", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/backtest.py` · 参数 `strategies/dividend/v14_combo/rule.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9）；模拟结果，非投资建议。")
    L += ["", "## 0. 口径", ""]
    L.append("六个单因子均先由本目录 `_factors.calibrate_factor` 按**自身历史分位频率**校准到统一 "
             "0–100 温度刻度（优化后 36 月滚动窗、最少 24 月，PE/PB/RSI14/年线乖离 sign=+1，"
             "股息率/股债利差 sign=−1），子集内等权平均得到组合温度，统一进优化后 `POS_MULT` 动作表"
             "（aggr：≥85→0.00 / 75–85→0.25 / 65–75→0.50 / <65→1.00），目标权重 = 系数/N。"
             "港股 930914 无 PB：多因子组合按可用因子归一，单因子 `pb` 退化为 PE 温度。")
    L.append("")
    L.append("执行口径：月末再平衡、单边 0.10%、现金 1.5%/年；"
             "Sharpe = (年化 − 1.5%)/年化波动，Δ 相对各样本等权恒持基准。"
             "排名 = Calmar 平均名次 + Sharpe 平均名次（3 样本，越低越好）；"
             "有效性按 AGENTS.md §11 路径 A（三段 ΔSharpe 全 >0、全样本 >+0.1、MDD 恶化 ≤2pp）"
             "或路径 B（三段 ΔSharpe 全 >−0.1、全样本 >−0.1、MDD 改善 >5pp），两条路径均要求平均仓位 ≥20%。")
    L.append("")
    L.append("候选共 63 个 = C(6,1)+C(6,2)+C(6,3)+C(6,4)+C(6,5)+C(6,6) = 6+15+20+15+6+1；"
             "优化结论见 `research/single_factor_opt/_single_factor_opt.md`（最优单因子 `dev250` "
             "在 36 月窗 + aggr 下 3/3 样本通过 §11，详见该报告）。")
    L += ["", "## 1. 样本", ""]
    L.append(_md_table(["样本", "共同月区间", "月数", "恒持年化", "恒持回撤", "恒持Calmar", "恒持Sharpe", "说明"],
        [[s["name"], f"{s['start']}~{s['end']}", s["n"],
          f"{s['bench']['cagr']:.2f}%", f"{s['bench']['mdd']:.1f}%",
          f"{s['bench']['calmar']:.2f}", f"{s['bench']['sharpe']:.2f}", s["desc"]] for s in samples]))
    L.append("")
    L.append("> 三样本共同窗取全部 63 个候选与收益序列的交集，保证候选之间严格同窗可比。")
    L += ["", "## 2. 总排行（前 25）", ""]
    L.append(_md_table(["组合", "k", "Calmar均名", "Sharpe均名", "合计", "平均年化超额", "平均回撤改善",
                        "平均ΔSharpe", "§11通过样本", "路径"],
        [[nm, K_OF[nm], _num(agg[nm]["calmar_rank"], 2), _num(agg[nm]["sharpe_rank"], 2),
          _num(agg[nm]["total_rank"], 2), _num(agg[nm]["excess_cagr"], 2, True) + "pp",
          _num(agg[nm]["mdd_gain"], 2, True) + "pp", _num(agg[nm]["d_sharpe"], 2, True),
          f"{agg[nm]['n_valid']}/3", agg[nm]["paths"]] for nm in order[:25]]))
    L.append("")
    L.append(f"**§11 有效性**：通过 3/3 样本 {n_valid_3} 个、≥2/3 样本 {n_valid_2} 个、≥1/3 样本 {n_valid_any} 个"
             f"（共 {len(NAMES)} 候选）。")
    L += ["", "## 3. 按因子个数分组最佳", ""]
    rows = []
    for k in range(1, 7):
        grp = sorted([nm for nm in NAMES if K_OF[nm] == k],
                     key=lambda nm: (agg[nm]["total_rank"], -agg[nm]["d_sharpe"]))
        top = grp[0]
        rows.append([f"{k} 因子", top, _num(agg[top]["total_rank"], 2),
                     _num(agg[top]["excess_cagr"], 2, True) + "pp",
                     _num(agg[top]["mdd_gain"], 2, True) + "pp",
                     _num(agg[top]["d_sharpe"], 2, True), f"{agg[top]['n_valid']}/3",
                     f"{len(grp)} 个候选"])
    L.append(_md_table(["规模", "最佳组合", "合计名次", "平均年化超额", "平均回撤改善",
                        "平均ΔSharpe", "§11通过", "组内数"], rows))
    L += ["", "## 4. 单因子 6 个全表（V14 基线）", ""]
    L.append(_md_table(["单因子", "名称", "Calmar均名", "Sharpe均名", "合计",
                        "平均年化超额", "平均回撤改善", "平均ΔSharpe", "§11通过"],
        [[nm, R.LABEL[nm], _num(agg[nm]["calmar_rank"], 2), _num(agg[nm]["sharpe_rank"], 2),
          _num(agg[nm]["total_rank"], 2), _num(agg[nm]["excess_cagr"], 2, True) + "pp",
          _num(agg[nm]["mdd_gain"], 2, True) + "pp", _num(agg[nm]["d_sharpe"], 2, True),
          f"{agg[nm]['n_valid']}/3"] for nm in sorted([n for n in NAMES if K_OF[n] == 1],
                                                      key=lambda n: agg[n]["total_rank"])]))
    L += ["", "## 5. §11 有效性通过清单（按合计名次）", ""]
    passed = [nm for nm in order if agg[nm]["n_valid"] >= 2]
    L.append(_md_table(["组合", "k", "合计名次", "平均年化超额", "平均回撤改善", "平均ΔSharpe",
                        "通过样本", "路径（A股4/含港股5/基金7）"],
        [[nm, K_OF[nm], _num(agg[nm]["total_rank"], 2),
          _num(agg[nm]["excess_cagr"], 2, True) + "pp",
          _num(agg[nm]["mdd_gain"], 2, True) + "pp",
          _num(agg[nm]["d_sharpe"], 2, True), f"{agg[nm]['n_valid']}/3",
          " / ".join(agg[nm]["path_by_sample"])] for nm in passed[:30]]))
    L.append("")
    L.append("> 通过 ≥2 个样本者列于上表；仅通过 1 个样本的组合见附录全表 `§11通过样本=1/3`，"
             "单样本通过不作推荐。")
    L += ["", "## 6. 各样本前 10（按 ΔSharpe）", ""]
    for s in samples:
        top = sorted(NAMES, key=lambda nm: s["per"][nm]["d_sharpe"], reverse=True)[:10]
        L.append(f"### {s['name']}（{s['start']}~{s['end']}，{s['n']} 月）")
        L.append("")
        L.append(_md_table(["组合", "ΔSharpe", "年化", "回撤", "Calmar", "平均仓位", "三段Δ", "§11"],
            [[nm, _num(s["per"][nm]["d_sharpe"], 2, True),
              f"{s['per'][nm]['cagr']:.2f}%", f"{s['per'][nm]['mdd']:.1f}%",
              f"{s['per'][nm]['calmar']:.2f}", f"{(s['per'][nm]['exposure'] or 0)*100:.0f}%",
              "/".join(_num(x, 2, True) for x in s["per"][nm]["seg_ds"]),
              s["per"][nm]["path"] or "—"] for nm in top]))
        L.append("")
    L += ["", "## 7. 优化口径说明", ""]
    pb = agg["pe+pb"]
    L.append(f"- 双估值 `pe+pb`（50% PE + 50% PB）在本策略中为 `pe+pb`；"
             f"三样本平均年化超额 {pb['excess_cagr']:+.2f}pp、平均回撤改善 {pb['mdd_gain']:+.2f}pp、"
             f"合计名次 {pb['total_rank']:.2f}（63 候选第 {order.index('pe+pb')+1} 名）。")
    L.append("- 本策略每个子集内为**等权**；数据与因子校准、回测引擎全部自包含于本目录，"
             "不依赖其它策略目录。优化前后（60 月窗+base vs 36 月窗+aggr）的单因子对照见 "
             "`research/single_factor_opt/_single_factor_opt.md`。")
    L += ["", "## 8. 附录：63 候选全表", ""]
    L.append(_md_table(["组合", "k", "Calmar均名", "Sharpe均名", "合计", "平均年化超额",
                        "平均回撤改善", "平均ΔSharpe", "§11通过样本"],
        [[nm, K_OF[nm], _num(agg[nm]["calmar_rank"], 2), _num(agg[nm]["sharpe_rank"], 2),
          _num(agg[nm]["total_rank"], 2), _num(agg[nm]["excess_cagr"], 2, True) + "pp",
          _num(agg[nm]["mdd_gain"], 2, True) + "pp", _num(agg[nm]["d_sharpe"], 2, True),
          f"{agg[nm]['n_valid']}/3"] for nm in order]))
    L += ["", "## 9. 重跑", "", "```powershell",
          "python strategies/dividend/v14_combo/backtest.py", "```", ""]
    return "\n".join(L)


def main():
    raw, res = CB.load_raw()
    samples = []
    for name, codes, kind, desc in R.SAMPLES:
        print(f"[v14] {name} ...", flush=True)
        samples.append(run_sample(name, codes, kind, desc, raw, res))
    agg = {}
    for nm in NAMES:
        cr = np.mean([s["per"][nm]["calmar_rank"] for s in samples])
        sr = np.mean([s["per"][nm]["sharpe_rank"] for s in samples])
        agg[nm] = dict(
            k=K_OF[nm], calmar_rank=cr, sharpe_rank=sr, total_rank=cr + sr,
            excess_cagr=np.mean([s["per"][nm]["excess_cagr"] for s in samples]),
            mdd_gain=np.mean([s["per"][nm]["mdd_gain"] for s in samples]),
            d_sharpe=np.mean([s["per"][nm]["d_sharpe"] for s in samples]),
            n_valid=sum(1 for s in samples if s["per"][nm]["valid"]),
            path_by_sample=[s["per"][nm]["path"] or "—" for s in samples],
            paths="/".join(s["per"][nm]["path"] or "—" for s in samples),
        )
    os.makedirs(R.BT_DIR, exist_ok=True)
    with open(R.OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, agg))
    summary = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
                   n_candidates=len(NAMES), factors=list(R.FACTORS),
                   cost=R.COST, cash_y=R.CASH_Y,
                   agg=agg,
                   samples=[dict(name=s["name"], start=s["start"], end=s["end"],
                                 n=s["n"], bench=s["bench"], per=s["per"]) for s in samples])
    with open(R.OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=float)
    order = sorted(NAMES, key=lambda nm: agg[nm]["total_rank"])
    print(f"[v14] 共 {len(NAMES)} 候选 → {R.OUT_MD}")
    print("总排行前 10:", [(nm, round(agg[nm]["total_rank"], 2), agg[nm]["n_valid"]) for nm in order[:10]])


if __name__ == "__main__":
    main()
