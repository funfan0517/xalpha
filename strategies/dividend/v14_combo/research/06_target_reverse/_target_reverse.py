#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 6 步：按优秀单因子前三 + 组合前三反向筛选红利标的。

读取 `research/04_combo_opt/_combo_opt.json` 固化的「优秀单因子前三」（按平均 ΔSharpe）
与「优秀组合前三」（按 §11 通过数 → ΔSharpe → 年化超额），对 7 类红利标的逐一做
单标的回测（同一标的自身等权恒持为基准，口径与前向研究一致，因果对齐）：

  - 逐标的 × 6 个选定策略（3 单因子 + 3 组合）算 ΔSharpe / 年化超额 / 回撤改善 / 仓位；
  - 按「6 策略平均总夏普（绝对 Sharpe）」降序排列标的，记录前三与逐标的最优策略，
    并给出 70/30 前后段最优策略一致性作为样本内稳健性提示；
  - 结果作为第 7 步每日操作执行口径的标的与策略映射。

注意：7 只标的本身就是前向三样本（合成面板）的构成成分，本步是「哪类标的更适配
这批优秀策略」的相对筛选，不是独立样本外标的选择；港股 930914 数据区间较短。

产物（相对本文件）：_target_reverse.md · _target_reverse.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/06_target_reverse/_target_reverse.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
_COMBO = os.path.join(_RES, "04_combo_opt")
_PFT = os.path.join(_RES, "02_per_factor_table")
for _p in (_HERE, _COMBO, _PFT, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402

R, PFT, CB, S = CO.R, CO.PFT, CO.CB, CO.S
COMBO_JSON = os.path.join(_COMBO, "_combo_opt.json")


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def build_factors(raw: dict, res: dict, series: dict, keys: list[str]) -> dict:
    """按 combo_opt 同口径（含 RELEASE_LAG 因果对齐 + 第 2 步冻结三件套）构造所需因子的逐标的温度。"""
    return {f: PFT.temp_map(series[f], CO.BEST_OF[f]["sign"], f, res,
                            calib=CO.BEST_OF[f]["calib"], win=CO.BEST_OF[f]["win"],
                            min_n=CO.BEST_OF[f]["min_n"])
            for f in keys}


def _mode_of(kind: str) -> str:
    """从机制族 kind 解析聚合方式：pair_geo -> geo，其余回落 mean。"""
    return kind.split("_", 1)[1] if kind.startswith("pair_") else "mean"


def eval_one(Rdf: pd.DataFrame, tmap: dict, code: str, spec: dict) -> dict:
    """单标的策略回测；spec 为 dict(kind='single', factor=...) 或 (kind='combo', ...)。"""
    cols = [code]
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    if spec["kind"] == "single":
        f = spec["factor"]
        T = pd.DataFrame({code: tmap[f][code]}, index=Rdf.index)
        eq = PFT.simulate_table(Rdf, T, CO.TAB_OF[f])
    else:
        Ts = {f: pd.DataFrame({code: tmap[f][code]}, index=Rdf.index)
              for f in spec["factors"]}
        fs = spec["factors"]
        w = spec["weights"] or {f: 1.0 / len(fs) for f in fs}
        coef = CO.combo_coef(Ts, cols, fs, w, spec["mode"])
        eq = CO._simulate_coef(Rdf, coef, cols)
    p = S.perf(eq, cash_y=R.CASH_Y)
    return dict(cagr=p["cagr"], mdd=p["mdd"], sharpe=p["sharpe"],
                d_sharpe=p["sharpe"] - bp["sharpe"],
                excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"],
                exposure=p["exposure"] or 0.0)


def main():
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    with open(CO.PFT_JSON, encoding="utf-8") as fh:
        CO.check_calib_source(json.load(fh))
    single = [dict(kind="single", factor=x["key"], label=x["key"])
              for x in co["top_single"]]
    combo = [dict(kind="combo", label=x["label"], factors=tuple(x["factors"]),
                  mode=_mode_of(x.get("kind", "")), weights=x.get("weights"))
             for x in co["top_combo"][:3]]
    specs = single + combo
    keys = sorted({s["factor"] for s in single} |
                  {f for s in combo for f in s["factors"]})

    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    tmap = build_factors(raw, res, series, keys)

    rows, details = [], {}
    for c in R.CODES:
        Rdf = S.synthetic_tr(res, [c])
        common = Rdf.dropna(how="any").index
        for f in keys:
            common = common.intersection(tmap[f][c].dropna().index)
        common = common.sort_values()
        Rdf = Rdf.loc[common]
        recs = {s["label"]: eval_one(Rdf, tmap, c, s) for s in specs}
        s3 = [recs[s["label"]]["sharpe"] for s in single]
        c3 = [recs[s["label"]]["sharpe"] for s in combo]
        all_sh = [recs[s["label"]]["sharpe"] for s in specs]
        all_ds = [recs[s["label"]]["d_sharpe"] for s in specs]
        best_lab = max(recs, key=lambda k: (recs[k]["sharpe"], recs[k]["excess_cagr"]))
        best = recs[best_lab]
        # 70/30 前后段最优策略一致性：提示样本内策略映射的稳健性
        cut = int(round(len(common) * 0.70))
        half_best = []
        for part in (common[:cut], common[cut:]):
            if len(part) < 12:
                half_best.append(None)
                continue
            hrecs = {s["label"]: eval_one(Rdf.loc[part], tmap, c, s) for s in specs}
            half_best.append(max(hrecs, key=lambda k: (hrecs[k]["sharpe"],
                                                       hrecs[k]["excess_cagr"])))
        stable = all(x == best_lab for x in half_best if x is not None)
        rows.append(dict(code=c, short=R.BY_INDEX[c]["short"], mkt=R.BY_INDEX[c]["mkt"],
                         start=str(common[0].date()), end=str(common[-1].date()),
                         n=len(common),
                         mean_sh=float(np.mean(all_sh)),
                         mean_ds=float(np.mean(all_ds)),
                         mean_ex=float(np.mean([recs[s["label"]]["excess_cagr"]
                                                for s in specs])),
                         mean_mdd_gain=float(np.mean([recs[s["label"]]["mdd_gain"] for s in specs])),
                         single_sh=float(np.mean(s3)), combo_sh=float(np.mean(c3)),
                         win=int(sum(1 for v in all_ds if v > 0)),
                         stable=stable, half_best=half_best,
                         best_lab=best_lab, best_sh=best["sharpe"],
                         best_ds=best["d_sharpe"], best_ex=best["excess_cagr"]))
        details[c] = recs
    rows.sort(key=lambda x: -x["mean_sh"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    selected = [r for r in rows if r["mean_sh"] > 0 and r["mean_ex"] > 0]

    L = ["# V14 · 流程第 6 步：优秀单因子与组合反向筛选红利标的", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/06_target_reverse/_target_reverse.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 筛选口径", ""]
    L.append("输入 = `combo_opt` 固化的优秀单因子前三（按平均 ΔSharpe）："
             + "、".join(f"`{s['label']}`" for s in single)
             + "；优秀组合前三："
             + "、".join(f"`{s['label']}`" for s in combo) + "。")
    L.append("对 7 类红利标的分别做单标的月末再平衡回测（单边 0.10%、现金 1.5%/年，"
             "以该标的自身等权恒持为基准），温度序列已按 `MACRO_RELEASE_LAG` 因果对齐。")
    L.append("")
    n_spec = len(specs)
    L.append(f"**判据（2026-12-24 用户口径）**：按 {n_spec} 个选定策略的**平均总夏普**（绝对 Sharpe，"
             "扣除空仓计息后除以年化波动）降序，不按相对恒持的夏普增量；逐标的最优策略亦按"
             "总夏普取第一。「优秀标的」需平均总夏普 > 0 且平均年化超额 > 0，"
             "ΔSharpe 仅作辅助诊断列。")
    L.append("")
    L.append("「前后段最优一致」= 共同月区间按 70/30 切分，两段各自按总夏普选出的最优策略是否"
             "都等于全样本最优策略；用于提示样本内「标的 × 策略」映射的稳健性（否 = 存在切分敏感）。")
    L.append("")
    short = [f"`{r['code']} {r['short']}`（{r['n']} 月）" for r in rows if r["n"] < 60]
    L.append("> **口径提醒**：这 7 类标的正是前向合成面板的构成成分，本步是相对适配度筛选"
             "（不是独立样本外选标的）。样本不足 60 月的标的排名稳定性较弱，需下调权重："
             + ("、".join(short) if short else "无") + "。")
    L += ["", "## 1. 标的反向筛选排名", ""]
    L.append(_md_table(
        ["排名", "标的", "市场", "共同月区间", "月数", f"{n_spec}策略均值总夏普",
         f"{n_spec}策略均值超额",
         "单因子均值总夏普", "组合均值总夏普", f"{n_spec}策略均值ΔSharpe", "正增益策略数",
         "最优策略", "最优总夏普", "前后段最优一致"],
        [[r["rank"], f"{r['code']} {r['short']}", r["mkt"],
          f"{r['start']}~{r['end']}", r["n"],
          _fmt(r["mean_sh"], 3), _fmt(r["mean_ex"], 2, True) + "pp",
          _fmt(r["single_sh"], 3), _fmt(r["combo_sh"], 3),
          _fmt(r["mean_ds"], 3, True), f"{r['win']}/{n_spec}",
          f"`{r['best_lab']}`", _fmt(r["best_sh"], 3),
          "是" if r["stable"] else "否（" + "/".join(str(x) if x is not None else "—"
                                                   for x in r["half_best"]) + "）"]
         for r in rows]))
    L.append("")
    L.append("**优秀标的（共 "
             + f"{len(selected)}/7 只，满足 {n_spec} 策略平均总夏普 > 0 且平均超额 > 0）**："
             + "按均值总夏普前三为 "
             + ("、".join(f"`{r['code']} {r['short']}`" for r in selected[:3]) if selected else "无")
             + "；完整名单见排名表与 `daily/_v14_daily_signal.md` 的 ★ 标注。")
    L += ["", "## 2. 逐标的 × 策略明细（总夏普 / ΔSharpe / 年化超额 / 仓位）", ""]
    labs = [s["label"] for s in specs]
    for r in rows:
        c = r["code"]
        L.append("")
        L.append(f"### {r['rank']}. {c} {r['short']}（{r['mkt']}，{r['start']}~{r['end']}，{r['n']} 月）")
        L.append("")
        L.append(_md_table(["策略"] + labs,
                           [["总夏普"] + [_fmt(details[c][x]["sharpe"], 3) for x in labs],
                            ["ΔSharpe"] + [_fmt(details[c][x]["d_sharpe"], 3, True) for x in labs],
                            ["年化超额"] + [_fmt(details[c][x]["excess_cagr"], 2, True) + "pp" for x in labs],
                            ["回撤改善"] + [_fmt(details[c][x]["mdd_gain"], 2, True) + "pp" for x in labs],
                            ["仓位"] + [f"{details[c][x]['exposure']*100:.0f}%" for x in labs]]))
    L += ["", "## 3. 交接第 7 步", ""]
    L.append("每日操作执行口径按「优秀标的 + 逐标的最优策略」映射（见 §1 最优策略列）；"
             "单标的策略的仓位系数由该标的自身温度查选定表得到，详见 `v14_combo/daily.py`"
             " 生成的 `daily/_v14_daily_signal.{md,json}`。")
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_target_reverse.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               single=[s["label"] for s in single],
               combo=[s["label"] for s in combo],
               ranking=rows, selected=[r["code"] for r in selected], details=details)
    with open(os.path.join(_HERE, "_target_reverse.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[target_reverse] 优秀标的（按总夏普排序）:",
          "、".join(f"{r['code']} {r['short']}({r['mean_sh']:+.3f})" for r in rows[:3]))
    for r in rows:
        print(f"  {r['code']} {r['short']:8s} mean Sharpe={r['mean_sh']:+.3f} "
              f"dS={r['mean_ds']:+.3f} ex={r['mean_ex']:+.2f}pp "
              f"best={r['best_lab']} ({r['best_sh']:+.3f})")


if __name__ == "__main__":
    main()
