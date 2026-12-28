#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 6 步：步骤 4 单因子前三 × 步骤 5 组合前三反向筛选 7 类红利标的。

输入 = 步骤 4 `_combo_opt.json::top_single` 前三最优单因子策略（mom12 / dd / dev250）
+ 步骤 5 `_causal_verify.json::top3_combo` 前三最优组合因子策略（星级降序 → 同星
ΔSharpe 降序）。对 7 类红利标的逐一做单标的月末再平衡回测（同一标的自身等权恒持为
基准，口径与前向研究一致，因果对齐）：

  - 逐标的 × 6 个选定策略算总夏普 / ΔSharpe / 年化超额 / 回撤改善 / 仓位；
  - 每类标的按 §11 同口径三段（前 30% / 中 30% / 后 40%）测分段总夏普，
    「最适配策略」= 收益 + 三段稳定性综合分最高者（稳定性权重 70%，见 STAB_WEIGHTS）；
  - 标的反向筛选排名按 6 策略平均总夏普降序（避免取 6 个最大值的选择偏差），
    并保留 70/30 前后段最优策略一致性作为辅助诊断；
  - 结果中的 `ranking[*].best_lab` 交接第 7 步，决定每个标的的每日操作执行口径（仓位）。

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
_CAUSAL = os.path.join(_RES, "05_causal_verify")
for _p in (_HERE, _COMBO, _PFT, _CAUSAL, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402
import _causal_verify as CV  # noqa: E402

R, PFT, CB, S = CO.R, CO.PFT, CO.CB, CO.S
COMBO_JSON = os.path.join(_COMBO, "_combo_opt.json")
CAUSAL_JSON = os.path.join(_CAUSAL, "_causal_verify.json")
N_TOP = 3
# 稳健最适配综合分权重：收益 30% + 三段夺冠率 35% + 三段总夏普为正率 20% + 分段离散度 15%
STAB_WEIGHTS = dict(full=0.30, top=0.35, pos=0.20, smooth=0.15)
STAB_SENSITIVITY = [
    dict(full=0.40, top=0.30, pos=0.15, smooth=0.15),
    dict(full=0.30, top=0.35, pos=0.20, smooth=0.15),
    dict(full=0.25, top=0.40, pos=0.20, smooth=0.15),
]


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def load_specs(co: dict, cv: dict) -> tuple[list[dict], dict, list[str]]:
    """还原步骤 4 单因子前三 + 步骤 5 组合前三的 coef_fn，返回 (specs, base_cands, pool)。"""
    pool = co["candidate_pool"]
    base_cands = CO.build_cands(pool)
    with open(CO.PFT_JSON, encoding="utf-8") as fh:
        CO.check_calib_source(json.load(fh))
    single = [dict(kind="single", source="step4", factor=x["key"], label=x["key"])
              for x in co["top_single"][:N_TOP]]
    top3 = cv.get("top3_combo") or CV.top_k_of(cv["recommendation"], cv["base"], N_TOP)
    assert len(top3) == N_TOP, "步骤 5 前三最优组合因子策略不足 3 个"
    combo = []
    for lab in top3:
        rec = cv["recommendation"][lab]
        c = dict(label=lab, kind=rec["tier"], stars=rec["stars"],
                 factors=tuple(co["candidates"][lab]["factors"]),
                 coef_fn=CO.coef_fn_of(lab, base_cands))
        combo.append(dict(kind="combo", source="step5", label=lab,
                          factors=c["factors"], coef_fn=c["coef_fn"],
                          stars=c["stars"], tier=rec["tier"]))
    return single + combo, base_cands, pool


def build_factors(raw: dict, res: dict, series: dict, keys: list[str]) -> dict:
    """按 combo_opt 同口径（含 RELEASE_LAG 因果对齐 + 第 2 步冻结三件套）构造所需因子的逐标的温度。"""
    return {f: PFT.temp_map(series[f], CO.BEST_OF[f]["sign"], f, res,
                            calib=CO.BEST_OF[f]["calib"], win=CO.BEST_OF[f]["win"],
                            min_n=CO.BEST_OF[f]["min_n"])
            for f in keys}


def coef_of_spec(Rdf: pd.DataFrame, tmap: dict, pool: list[str],
                 code: str, spec: dict) -> np.ndarray:
    """单标的仓位系数矩阵：单因子查第 2 步表，组合按 coef_fn 精确复算。"""
    if spec["kind"] == "single":
        f = spec["factor"]
        T = pd.DataFrame({code: tmap[f][code]}, index=Rdf.index)
        return PFT._coef_matrix(T.to_numpy(dtype=float), CO.TAB_OF[f])
    v = dict(R=Rdf,
             T={f: pd.DataFrame({code: tmap[f][code]}, index=Rdf.index)
                for f in pool},
             codes=[code])
    return spec["coef_fn"](v)


def eval_coef(Rdf: pd.DataFrame, coef: np.ndarray, code: str) -> dict:
    """给定仓位系数矩阵，回测单标的并输出与恒持基准的对比指标。"""
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(CO._simulate_coef(Rdf, coef, [code]), cash_y=R.CASH_Y)
    return dict(cagr=p["cagr"], mdd=p["mdd"], sharpe=p["sharpe"],
                d_sharpe=p["sharpe"] - bp["sharpe"],
                excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"],
                exposure=p["exposure"] or 0.0,
                turnover=p["turnover"] or 0.0)


def seg_bounds(n: int) -> list[tuple[int, int]]:
    """§11 同口径三段：前 30% / 中 30% / 后 40%。"""
    a, b = round(n * 0.30), round(n * 0.70)
    return [(0, a), (a, b), (b, n)]


def _rank_pct(vals) -> np.ndarray:
    """6 策略内的平均名次百分位：最好 = 1，最差 = 0（并列取平均名次）。"""
    a = np.asarray(vals, dtype=float)
    n = len(a)
    return np.array([(n - (np.sum(a >= v) + np.sum(a > v) + 1) / 2.0) / (n - 1)
                     for v in a])


def score_stability(recs: dict, segs: dict, weights: dict) -> dict:
    """稳健最适配综合分：收益 + 三段稳定性（全部为 6 策略内百分位，消除量纲）。"""
    labs = list(recs)
    full = np.array([recs[l]["sharpe"] for l in labs])
    seg = np.array([segs[l] for l in labs], dtype=float)
    tops = np.argmax(seg, axis=0)
    top_rate = np.array([np.sum(tops == i) for i in range(len(labs))]) / seg.shape[1]
    pos_rate = np.mean(seg > 0, axis=1)
    seg_std = np.std(seg, axis=1)
    sc = (weights["full"] * _rank_pct(full)
          + weights["top"] * _rank_pct(top_rate)
          + weights["pos"] * _rank_pct(pos_rate)
          + weights["smooth"] * _rank_pct(-seg_std))
    return {l: dict(score=float(sc[i]), top_rate=float(top_rate[i]),
                    pos_rate=float(pos_rate[i]), seg_std=float(seg_std[i]),
                    top_segs=[labs[int(t)] for t in tops])
            for i, l in enumerate(labs)}


def short_lab(lab: str) -> str:
    """长机制标签缩写，仅用于 70/30 与表头展示；全名仍见 JSON/明细。"""
    if "×" in lab and "@0.80" in lab:
        return "ens@0.80"
    if lab == "T_amt_chg+dd[geo][gate+xs1]":
        return "gate+xs1"
    if "×" in lab and "@0.20" in lab:
        return "k3_ens@0.20"
    return lab


def main():
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    with open(CAUSAL_JSON, encoding="utf-8") as fh:
        cv = json.load(fh)
    specs, _base_cands, pool = load_specs(co, cv)
    single = [s for s in specs if s["kind"] == "single"]
    combo = [s for s in specs if s["kind"] == "combo"]
    # 温度闸 / 集成类 coef_fn 会引用候选池全部因子（_rule_temps / _coef_of），
    # 故按步骤 5 的 9 因子池构造温度面板，共同窗与步骤 5 一致
    keys = sorted(set(pool) | {s["factor"] for s in single})

    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    tmap = build_factors(raw, res, series, keys)

    rows, details, segments, stability = [], {}, {}, {}
    sens_all = True
    for c in R.CODES:
        Rdf = S.synthetic_tr(res, [c])
        common = Rdf.dropna(how="any").index
        for f in keys:
            common = common.intersection(tmap[f][c].dropna().index)
        common = common.sort_values()
        Rdf = Rdf.loc[common]
        coefs = {s["label"]: coef_of_spec(Rdf, tmap, pool, c, s) for s in specs}
        recs = {s["label"]: eval_coef(Rdf, coefs[s["label"]], c) for s in specs}
        # §11 三段总夏普：全窗仓位系数切片回测（与第 5 步 eval_custom 同口径）
        seg_sh = {lab: [] for lab in coefs}
        for a, b in seg_bounds(len(common)):
            for lab, coef in coefs.items():
                seg_sh[lab].append(
                    float(S.perf(CO._simulate_coef(Rdf.iloc[a:b], coef[a:b], [c]),
                                 cash_y=R.CASH_Y)["sharpe"]))
        stab = score_stability(recs, seg_sh, STAB_WEIGHTS)
        best_lab = max(recs, key=lambda k: (stab[k]["score"], recs[k]["sharpe"]))
        full_best_lab = max(recs, key=lambda k: (recs[k]["sharpe"], recs[k]["excess_cagr"]))
        sens_labs = [max(recs, key=lambda k: (score_stability(recs, seg_sh, w)[k]["score"],
                                             recs[k]["sharpe"]))
                     for w in STAB_SENSITIVITY]
        if not all(x == best_lab for x in sens_labs):
            sens_all = False
        best = recs[best_lab]
        s3 = [recs[s["label"]]["sharpe"] for s in single]
        c3 = [recs[s["label"]]["sharpe"] for s in combo]
        all_sh = [recs[s["label"]]["sharpe"] for s in specs]
        all_ds = [recs[s["label"]]["d_sharpe"] for s in specs]
        # 70/30 前后段最优策略一致性（保留作辅助诊断，不再作为唯一稳定性判据）
        cut = int(round(len(common) * 0.70))
        half_best = []
        for a, b in ((0, cut), (cut, len(common))):
            if b - a < 12:
                half_best.append(None)
                continue
            hrecs = {s["label"]: eval_coef(Rdf.iloc[a:b], coefs[s["label"]][a:b], c)
                     for s in specs}
            half_best.append(max(hrecs, key=lambda k: (hrecs[k]["sharpe"],
                                                       hrecs[k]["excess_cagr"])))
        stable7030 = (None if None in half_best
                      else all(x == best_lab for x in half_best))
        rows.append(dict(code=c, short=R.BY_INDEX[c]["short"], mkt=R.BY_INDEX[c]["mkt"],
                         start=str(common[0].date()), end=str(common[-1].date()),
                         n=len(common),
                         mean_sh=float(np.mean(all_sh)),
                         mean_ds=float(np.mean(all_ds)),
                         mean_ex=float(np.mean([recs[s["label"]]["excess_cagr"]
                                                for s in specs])),
                         mean_mdd_gain=float(np.mean([recs[s["label"]]["mdd_gain"]
                                                      for s in specs])),
                         single_sh=float(np.mean(s3)), combo_sh=float(np.mean(c3)),
                         win=int(sum(1 for v in all_ds if v > 0)),
                         stable7030=stable7030, half_best=half_best,
                         best_lab=best_lab, best_sh=best["sharpe"],
                         best_ds=best["d_sharpe"], best_ex=best["excess_cagr"],
                         best_mdd_gain=best["mdd_gain"],
                         best_exposure=best["exposure"],
                         best_score=stab[best_lab]["score"],
                         best_top_rate=stab[best_lab]["top_rate"],
                         best_pos_rate=stab[best_lab]["pos_rate"],
                         best_seg_std=stab[best_lab]["seg_std"],
                         full_best_lab=full_best_lab,
                         sens_labs=sens_labs))
        details[c] = recs
        segments[c] = seg_sh
        stability[c] = stab
    rows.sort(key=lambda x: -x["mean_sh"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    selected = [r for r in rows if r["mean_sh"] > 0 and r["mean_ex"] > 0]

    L = ["# V14 · 流程第 6 步：单因子前三 × 组合前三反向筛选 7 类红利标的（含稳定性）", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/06_target_reverse/_target_reverse.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 筛选口径", ""]
    L.append("输入 = 步骤 4 `_combo_opt.json::top_single` 前三最优单因子策略（按平均 ΔSharpe）："
             + "、".join(f"`{s['label']}`" for s in single)
             + "；步骤 5 `_causal_verify.json::top3_combo` 前三最优组合因子策略"
             "（星级降序 → 同星全样本 ΔSharpe 降序）："
             + "、".join(f"`{s['label']}`（{'★' * s['stars']}）" for s in combo) + "。")
    L.append("对 7 类红利标的分别做单标的月末再平衡回测（单边 0.10%、现金 1.5%/年，"
             "以该标的自身等权恒持为基准），温度序列已按 `MACRO_RELEASE_LAG` 因果对齐，"
             "换算公式 / 校准窗 / 仓位表取第 2 步冻结三件套。共同月区间按步骤 5 的 9 因子池"
             "取交集（与步骤 5 统一共同窗一致）。")
    L.append("")
    n_spec = len(specs)
    w = STAB_WEIGHTS
    L.append(f"**判据（稳健最适配）**：逐标的在 {n_spec} 个策略上回测，并按 §11 同口径三段"
             "（前 30% / 中 30% / 后 40%，全窗仓位系数切片回测）计算每段总夏普。"
             "**最适配策略 = 综合分最高者**，综合分 = "
             f"{w['full']:.2f}×全样本总夏普百分位 + {w['top']:.2f}×三段夺冠率百分位 + "
             f"{w['pos']:.2f}×三段总夏普为正率百分位 + {w['smooth']:.2f}×分段夏普离散度（取负）百分位；"
             "百分位为该标的 6 个策略内的平均名次百分位（最好 1、最差 0），"
             f"稳定性权重合计 {w['top']+w['pos']+w['smooth']:.2f}。"
             "并列时按全样本总夏普决胜；标的排名仍按 6 策略平均总夏普降序"
             "（避免「从 6 个里挑最大」的选择偏差）。")
    L.append("")
    L.append("**辅助诊断**：①70/30 前后段最优策略一致性（单一 70/30 切分，易受切分点影响，"
             "不再作为唯一稳定性判据）；②权重敏感性：三组权重 "
             + " / ".join(f"{x['full']:.2f}/{x['top']:.2f}/{x['pos']:.2f}/{x['smooth']:.2f}"
                         for x in STAB_SENSITIVITY)
             + f" 得出的 7 个最适配策略{'完全一致' if sens_all else '存在变化'}。")
    L.append("")
    short = [f"`{r['code']} {r['short']}`（{r['n']} 月）" for r in rows if r["n"] < 60]
    L.append("> **口径提醒**：这 7 类标的正是前向合成面板的构成成分，本步是相对适配度筛选"
             "（不是独立样本外选标的）。样本不足 60 月的标的排名稳定性较弱，需下调权重："
             + ("、".join(short) if short else "无") + "。")
    L += ["", "## 1. 每类红利标的最适配策略及表现（收益 + 三段稳定性）", ""]
    L.append(_md_table(
        ["排名", "标的", "市场", "共同月区间", "月数", "最适配策略", "来源",
         "稳健分", "三段夺冠", "三段为正", "分段夏普标准差",
         "最适配总夏普", "ΔSharpe", "年化超额", "回撤改善", "仓位",
         "6策略均值总夏普", "70/30一致"],
        [[r["rank"], f"{r['code']} {r['short']}", r["mkt"],
          f"{r['start']}~{r['end']}", r["n"],
          f"`{r['best_lab']}`",
          "步骤4单因子" if r["best_lab"] in {s["label"] for s in single} else "步骤5组合",
          _fmt(r["best_score"], 3), f"{r['best_top_rate']*3:.0f}/3",
          f"{r['best_pos_rate']*3:.0f}/3", _fmt(r["best_seg_std"], 3),
          _fmt(r["best_sh"], 3), _fmt(r["best_ds"], 3, True),
          _fmt(r["best_ex"], 2, True) + "pp",
          _fmt(r["best_mdd_gain"], 2, True) + "pp",
          f"{r['best_exposure']*100:.0f}%",
          _fmt(r["mean_sh"], 3),
          ("—（前后段不足 12 月，不可判）" if r["stable7030"] is None else
           ("是" if r["stable7030"] else "否（" + "/".join(short_lab(str(x)) for x in r["half_best"])
            + "）"))]
         for r in rows]))
    L.append("")
    flips = [r for r in rows if r["full_best_lab"] != r["best_lab"]]
    L.append("**适配标的（共 "
             + f"{len(selected)}/7 只，满足 {n_spec} 策略平均总夏普 > 0 且平均超额 > 0）**："
             + "按平均总夏普前三为 "
             + ("、".join(f"`{r['code']} {r['short']}`" for r in selected[:3]) if selected else "无")
             + "；稳定性约束改变了 "
             + f"{len(flips)}/7 只标的的最适配策略："
             + ("、".join(f"`{r['code']} {r['short']}`（`{short_lab(r['full_best_lab'])}` → "
                         f"`{short_lab(r['best_lab'])}`）" for r in flips) if flips else "无")
             + "。")
    L += ["", "## 2. 逐标的 × 策略明细（总夏普 / ΔSharpe / 年化超额 / 回撤改善 / 仓位 / 三段总夏普）", ""]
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
                            ["仓位"] + [f"{details[c][x]['exposure']*100:.0f}%" for x in labs],
                            ["前30%夏普"] + [_fmt(segments[c][x][0], 3) for x in labs],
                            ["中30%夏普"] + [_fmt(segments[c][x][1], 3) for x in labs],
                            ["后40%夏普"] + [_fmt(segments[c][x][2], 3) for x in labs],
                            ["稳健分"] + [_fmt(stability[c][x]["score"], 3) for x in labs]]))
    L += ["", "## 3. 交接第 7 步与纪律", ""]
    L.append("第 7 步按 `_target_reverse.json::ranking[*].best_lab` 的「标的 → 稳健最适配策略」映射"
             "决定每个标的的每日操作执行口径（仓位）；单标的仓位系数由该标的自身温度查选定表得到。"
             "第 7 步脚本与每日信号产物当前未落地，需另行实现/恢复。")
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
               stab_weights=STAB_WEIGHTS, stab_sensitivity_ok=sens_all,
               ranking=rows, selected=[r["code"] for r in selected],
               details=details, segments=segments, stability=stability)
    with open(os.path.join(_HERE, "_target_reverse.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[target_reverse] 稳健最适配（权重 {STAB_WEIGHTS}，敏感性一致={sens_all}）：")
    for r in rows:
        flip = "  ← 稳定性改判" if r["full_best_lab"] != r["best_lab"] else ""
        print(f"  {r['code']} {r['short']:8s} score={r['best_score']:.3f} "
              f"top={r['best_top_rate']*3:.0f}/3 pos={r['best_pos_rate']*3:.0f}/3 "
              f"best={r['best_lab'][:52]:52s} full={r['best_sh']:+.3f}{flip}")


if __name__ == "__main__":
    main()
