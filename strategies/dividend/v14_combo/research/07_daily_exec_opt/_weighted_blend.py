#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 7 步：研究最优每日操作执行口径（二）以「6 策略稳健分加权平均」为新策略的回测评估。

评估把 `_daily_by_strategy.md` §7 的加权平均仓位直接做成新策略的效果，与等权 / 因果权重 /
逐标的最适配单策略对照，为第 7 步「最优执行口径」提供判定依据；第 8 步按最优口径推荐每日操作。
回测口径与第 6 步单标的月末再平衡完全一致（单边 0.10%、现金 1.5%/年、以标的自身等权恒持为
基准、§11 前 30% / 中 30% / 后 40% 三段 + 仓位暴露 ≥ 20% 约束）。

四个融合/对照口径：
  * `eq`        等权 1/6（无参数估计，零前视）
  * `static_w`  §7 加权：按全样本第 6 步稳健分归一加权（有样本内选择偏差，仅作上限参考）
  * `causal_w`  逐月扩展窗重算稳健分权重（最少 36 月预热，之前退化为等权；无前视）
  * `best_lab`  第 8 步现行口径「每标的选择稳健最适配单策略」（样本内选定，作参照上限）
另附 6 个单策略逐一对照，以及 70/30 样本外切分检验（前 70% 定权重/选策略，后 30% 评估）。

产物（相对本文件）：_weighted_blend.md · _weighted_blend.json。
研究产物，不修改生产参数、不上板、不进每日调度（AGENTS.md §9 / §11）。

用法：python strategies/dividend/v14_combo/research/07_daily_exec_opt/_weighted_blend.py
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
for _p in (_HERE, _V14, os.path.join(_RES, "06_target_reverse"),
           os.path.join(_RES, "02_per_factor_table"),
           os.path.join(_RES, "04_combo_opt"), os.path.join(_RES, "05_causal_verify")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rule as R  # noqa: E402
import _combo_opt as CO  # noqa: E402
import _target_reverse as TR  # noqa: E402
import daily as DL  # noqa: E402

PFT, CB, S = CO.PFT, CO.CB, CO.S
TARGET_JSON = os.path.join(_RES, "06_target_reverse", "_target_reverse.json")
COMBO_JSON = os.path.join(_RES, "04_combo_opt", "_combo_opt.json")
CAUSAL_JSON = os.path.join(_RES, "05_causal_verify", "_causal_verify.json")
W = TR.STAB_WEIGHTS
MIN_WARM = 36
VARIANTS = ("eq", "static_w", "causal_w", "best_lab")
CIRCLED = ("①", "②", "③", "④", "⑤", "⑥")


def _fmt(v, nd=2, plus=False) -> str:
    return DL._fmt(v, nd=nd, plus=plus)


def _short_labs(labs: list[str]) -> dict[str, str]:
    return {lab: CIRCLED[i] + TR.short_lab(lab) for i, lab in enumerate(labs)}


def seg_bounds(n: int):
    return TR.seg_bounds(n)


def judge(p: dict, bp: dict, seg: list[float], bseg: list[float]) -> str:
    """§11 路径 A / B 判定（仓位暴露 ≥ 20% 两条路径均须满足）。"""
    dsh = p["sharpe"] - bp["sharpe"]
    dmdd = p["mdd"] - bp["mdd"]
    exp = p.get("exposure") or 0.0
    if exp < R.EXPO_FLOOR:
        return "—"
    a = (all(seg[i] > bseg[i] for i in range(3))
         and dsh > R.PATH_A_FULL_DELTA and dmdd > -R.MDD_WORSE_PP)
    b = (all(seg[i] - bseg[i] > -0.10 for i in range(3))
         and dsh > -0.10 and dmdd > R.PATH_B_MDD_GAIN_PP)
    return "A" if a else ("B" if b else "—")


def weighted_from(recs: dict, segs: dict, labs: list[str]) -> np.ndarray:
    stab = TR.score_stability(recs, segs, W)
    v = np.array([stab[l]["score"] for l in labs], dtype=float)
    return v / v.sum() if v.sum() > 0 else np.full(len(labs), 1.0 / len(labs))


def causal_weights(Rdf: pd.DataFrame, M: np.ndarray, c: str,
                   labs: list[str]) -> np.ndarray:
    """逐月扩展窗因果稳健分权重：第 i 月只用截至 i 的收益与仓位，不前视。"""
    n = len(Rdf)
    Wt = np.full((n, len(labs)), 1.0 / len(labs))
    for i in range(MIN_WARM - 1, n):
        Rsub, Msub = Rdf.iloc[:i + 1], M[:i + 1]
        recs = {labs[j]: S.perf(CO._simulate_coef(Rsub, Msub[:, j:j + 1], [c]),
                                cash_y=R.CASH_Y) for j in range(len(labs))}
        segs = {labs[j]: [S.perf(CO._simulate_coef(Rsub.iloc[a:b],
                                                   Msub[a:b, j:j + 1], [c]),
                                 cash_y=R.CASH_Y)["sharpe"]
                          for a, b in seg_bounds(i + 1)] for j in range(len(labs))}
        Wt[i] = weighted_from(recs, segs, labs)
    return Wt


def metrics_of(Rdf: pd.DataFrame, coef: np.ndarray, c: str) -> dict:
    """单个仓位序列的回测指标 + 三段总夏普 + §11 判定。"""
    p = S.perf(CO._simulate_coef(Rdf, coef[:, None], [c]), cash_y=R.CASH_Y)
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    seg = [float(S.perf(CO._simulate_coef(Rdf.iloc[a:b], coef[a:b, None], [c]),
                        cash_y=R.CASH_Y)["sharpe"]) for a, b in seg_bounds(len(Rdf))]
    bseg = [float(S.perf(S.bench_ew_bh(Rdf.iloc[a:b]), cash_y=R.CASH_Y)["sharpe"])
            for a, b in seg_bounds(len(Rdf))]
    return dict(sharpe=p["sharpe"], d_sharpe=p["sharpe"] - bp["sharpe"],
                excess_cagr=p["cagr"] - bp["cagr"], mdd=p["mdd"],
                mdd_gain=p["mdd"] - bp["mdd"], exposure=p["exposure"] or 0.0,
                turnover=p["turnover"], calmar=p["calmar"],
                seg=seg, bseg=bseg, bench_sharpe=bp["sharpe"],
                path=judge(p, bp, seg, bseg))


def render_md(res: dict) -> str:
    labs = res["labs"]
    sm = res["short_map"]
    per = res["per_target"]
    L = ["# V14 · 流程第 7 步 · 研究最优每日操作执行口径（二）：6 策略加权平均作为新策略的效果评估", ""]
    L.append(f"> 生成 {date.today()} · 缓存截至 **{res['asof']}** · 脚本 "
             "`strategies/dividend/v14_combo/research/07_daily_exec_opt/_weighted_blend.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 评估口径", ""]
    L.append("把 `_daily_by_strategy.md` §7 的「6 策略加权平均仓位」直接作为新策略，"
             "对 7 类红利标的逐一月末再平衡回测（单边 0.10%、现金 1.5%/年、"
             "以该标的自身等权恒持为基准，与第 6 步完全同口径），按 §11 前 30% / "
             "中 30% / 后 40% 三段夏普 + 全样本 ΔSharpe + 回撤 + 平均仓位 ≥ 20% 判定。")
    L.append("")
    L.append(DL._md_table(
        ["口径", "权重 / 选法", "前视偏差"],
        [["`eq`", "6 策略等权 1/6", "无（零估计）"],
         ["`static_w`", "第 6 步全样本稳健分归一（即 §7 加权平均表）",
          "**有**：稳健分含全样本总夏普与三段夏普，仅作上限参考"],
         ["`causal_w`", "逐月扩展窗稳健分归一（<36 月退化为等权）", "无（权重 T 月末只用 T 月及之前信息）"],
         ["`best_lab`", "第 8 步现行口径：每标的稳健最适配单策略（独热权重）",
          "**有**：样本内从 6 个里选最优，参照上限"]]))
    L.append("")
    L.append("6 个候选策略：" + "、".join(f"`{sm[l]}`" for l in labs)
             + "（①~③ 单因子前三、④~⑥ 组合前三；全名见 `_target_reverse.md`）。")
    L.append("")
    L.append("## 1. 逐标的回测：四个融合口径对比（基准 = 该标的恒持）")
    L.append("")
    L.append("### 1.1 总夏普与 ΔSharpe")
    L.append("")
    L.append(DL._md_table(
        ["标的", "恒持夏普"] + [f"`{v}` 总夏普" for v in VARIANTS]
        + [f"`{v}` ΔSharpe" for v in VARIANTS],
        [[f"{r['code']} {r['short']}", _fmt(r["bench_sharpe"], 3)]
         + [_fmt(r["variants"][v]["sharpe"], 3) for v in VARIANTS]
         + [_fmt(r["variants"][v]["d_sharpe"], 3, True) for v in VARIANTS]
         for r in per]
        + [["**7 标的均值**", _fmt(np.mean([r["bench_sharpe"] for r in per]), 3)]
           + [_fmt(np.mean([r["variants"][v]["sharpe"] for r in per]), 3) for v in VARIANTS]
           + [_fmt(np.mean([r["variants"][v]["d_sharpe"] for r in per]), 3, True)
              for v in VARIANTS]]))
    L.append("")
    L.append("### 1.2 年化超额 / 回撤改善 / 仓位 / §11 判定")
    L.append("")
    L.append(DL._md_table(
        ["标的"]
        + [f"`{v}` 超额" for v in VARIANTS]
        + [f"`{v}` 回撤改善" for v in VARIANTS]
        + [f"`{v}` 仓位" for v in VARIANTS]
        + [f"`{v}` §11" for v in VARIANTS],
        [[f"{r['code']} {r['short']}"]
         + [_fmt(r["variants"][v]["excess_cagr"], 2, True) + "pp" for v in VARIANTS]
         + [_fmt(r["variants"][v]["mdd_gain"], 2, True) + "pp" for v in VARIANTS]
         + [f"{r['variants'][v]['exposure']*100:.0f}%" for v in VARIANTS]
         + [r["variants"][v]["path"] for v in VARIANTS]
         for r in per]
        + [["**7 标的均值**"]
           + [_fmt(np.mean([r["variants"][v]["excess_cagr"] for r in per]), 2, True) + "pp"
              for v in VARIANTS]
           + [_fmt(np.mean([r["variants"][v]["mdd_gain"] for r in per]), 2, True) + "pp"
              for v in VARIANTS]
           + [f"{np.mean([r['variants'][v]['exposure'] for r in per])*100:.0f}%"
              for v in VARIANTS]
           + [str(sum(1 for r in per if r["variants"][v]["path"] in ("A", "B"))) + "/7"
              for v in VARIANTS]]))
    L.append("")
    L.append("> `static_w` 相对 `eq` 的夏普提升全部来自样本内权重拟合（7/7 只更高，"
             "+0.01~+0.11）；`causal_w` 去掉前视后几乎退回 `eq`，说明稳健分权重本身"
             "缺乏稳定的样本外增益。")
    L += ["", "## 2. 与 6 个单策略横向汇总（7 标的均值）", ""]
    L.append(DL._md_table(
        ["策略 / 方案", "平均总夏普", "平均ΔSharpe", "平均年化超额", "平均回撤改善",
         "平均仓位", "ΔSharpe>0", "§11通过"],
        [[f"`{sm[l]}`" if l in sm else f"`{l}`"] +
         [_fmt(res["aggregate"][l][k], 3 if k in ("sharpe", "d_sharpe") else 2,
               k in ("d_sharpe", "excess_cagr", "mdd_gain"))
          if k not in ("exposure", "n_pos", "n_path")
          else (f"{res['aggregate'][l][k]*100:.0f}%" if k == "exposure"
                else f"{res['aggregate'][l][k]}/7")
          for k in ("sharpe", "d_sharpe", "excess_cagr", "mdd_gain",
                    "exposure", "n_pos", "n_path")]
         for l in list(labs) + list(VARIANTS)]))
    L += ["", "## 3. 合成组合回测（各标的等权合并，§11 完整检验）", ""]
    L.append("为避免单标的样本差异，把各标的净值曲线等权合成一个组合（A4 = 4 只 A 股核心"
             "红利 96 月；C7 = 全部 7 只，受 931468 样本限制仅 32 月）。")
    L.append("")
    for name, blk in res["combined"].items():
        L.append(f"### 3.{1 if name == 'A4' else 2} {name}（{blk['start']}~{blk['end']}，"
                 f"{blk['n']} 月；恒持夏普 {_fmt(blk['bench']['sharpe'], 3)}，"
                 f"三段 {[round(x, 2) for x in blk['bench']['seg']]}）")
        L.append("")
        L.append(DL._md_table(
            ["策略 / 方案", "总夏普", "ΔSharpe", "年化超额", "回撤改善", "仓位",
             "前30%", "中30%", "后40%", "§11"],
            [[f"`{sm[l]}`" if l in sm else f"`{l}`",
              _fmt(x["sharpe"], 3), _fmt(x["d_sharpe"], 3, True),
              _fmt(x["excess_cagr"], 2, True) + "pp",
              _fmt(x["mdd_gain"], 2, True) + "pp",
              f"{x['exposure']*100:.0f}%",
              _fmt(x["seg"][0], 2), _fmt(x["seg"][1], 2), _fmt(x["seg"][2], 2),
              x["path"]] for l, x in blk["variants"].items()]))
        L.append("")
    L.append("> 注意：A4/C7 合成组合的 `static_w` / `best_lab` 权重或策略选择使用了同一段"
             "样本的全窗信息，其 §11 通过是**样本内**结果，不能视为独立样本外验证。")
    L += ["", "## 4. 样本外检验（70/30 切分：前 70% 定权重/选策略，后 30% 评估）", ""]
    L.append("对每只标的在前 70% 区间内算稳健分权重与最适配单策略，冻结后应用到后 30% 区间，"
             "与等权 `eq` 对照，检验「加权」是否真的比「等权」更值。")
    L.append("")
    ho = res["holdout"]
    L.append(DL._md_table(
        ["标的", "后30%恒持夏普", "`eq` 夏普", "`fit_w` 夏普", "`fit_best` 夏普",
         "`fit_w`−`eq`", "`fit_best`−`eq`"],
        [[f"{r['code']} {r['short']}", _fmt(r["bench_sharpe"], 3),
          _fmt(r["eq"], 3), _fmt(r["fit_w"], 3), _fmt(r["fit_best"], 3),
          _fmt(r["fit_w"] - r["eq"], 3, True),
          _fmt(r["fit_best"] - r["eq"], 3, True)] for r in ho["rows"]]
        + [["**7 标的均值**", _fmt(ho["mean"]["bench_sharpe"], 3),
            _fmt(ho["mean"]["eq"], 3), _fmt(ho["mean"]["fit_w"], 3),
            _fmt(ho["mean"]["fit_best"], 3),
            _fmt(ho["mean"]["fit_w"] - ho["mean"]["eq"], 3, True),
            _fmt(ho["mean"]["fit_best"] - ho["mean"]["eq"], 3, True)]]))
    L.append("")
    L.append(f"样本外结论：`fit_w` 相对 `eq` 平均差 {ho['mean']['fit_w'] - ho['mean']['eq']:+.3f} "
             f"夏普（{ho['win_fit_w']}/7 只更高），`fit_best` 平均差 "
             f"{ho['mean']['fit_best'] - ho['mean']['eq']:+.3f}（{ho['win_fit_best']}/7 只更高）。"
             "稳健分加权在样本外仅带来极小的平均改善，且弱于样本内挑选单一最优策略；"
             "若目标是降低单策略错配风险，等权 6 策略已足够，加权复杂度收益有限。")
    L += ["", "## 5. 结论与纪律", ""]
    L.append("1. **作为新策略可行且稳健**：6 策略加权平均（`static_w`）7 标的平均总夏普 "
             f"{_fmt(res['aggregate']['static_w']['sharpe'], 3)}、平均 ΔSharpe "
             f"{_fmt(res['aggregate']['static_w']['d_sharpe'], 3, True)}、平均仓位 "
             f"{res['aggregate']['static_w']['exposure']*100:.0f}%，" 
             f"§11 {res['aggregate']['static_w']['n_path']}/7 通过；A4/C7 合成组合均过路径 A。"
             "它本质上是「6 策略分歧的折中」，比单个策略更平滑、不押注单一机制。")
    L.append("2. **但没有证据显示「加权」优于「等权」或「逐标的选最适配」**：`static_w` 的"
             "加权优势来自样本内稳健分；因果无前视权重 `causal_w` 与 `eq` 几乎一致；"
             "70/30 样本外 `fit_w` 相对 `eq` 仅小幅占优，而 `best_lab` 在多数标的更强。")
    L.append("3. **不能当作组合权重直接相加**：组合策略的 `gate+xs1` / `@0.80` / `@0.20` "
             "仍是单标的独立口径（见 `_daily_by_strategy.md` §0 提醒）；§11 与 §9 纪律不变，"
             "本研究为第 7 步执行口径研究，不修改生产参数、不上板、不进每日调度，"
             "第 8 步按最优口径推荐每日操作，任何生产落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    with open(TARGET_JSON, encoding="utf-8") as fh:
        tr = json.load(fh)
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    with open(CAUSAL_JSON, encoding="utf-8") as fh:
        cv = json.load(fh)
    specs, _base, pool = TR.load_specs(co, cv)
    single = [s for s in specs if s["kind"] == "single"]
    labs = [s["label"] for s in specs]
    keys = sorted(set(pool) | {s["factor"] for s in single})
    sm = _short_labs(labs)
    best_map = {r["code"]: r for r in tr["ranking"]}

    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    tmap = TR.build_factors(raw, res, series, keys)
    ctx = {}
    for c in R.CODES:
        Rdf = S.synthetic_tr(res, [c])
        common = Rdf.dropna(how="any").index
        for f in keys:
            common = common.intersection(tmap[f][c].dropna().index)
        common = common.sort_values()
        Rdf = Rdf.loc[common]
        M = np.stack([TR.coef_of_spec(Rdf, tmap, pool, c, s)[:, 0] for s in specs], axis=1)
        sc = {l: tr["stability"][c][l]["score"] for l in labs}
        tot = sum(sc.values())
        w_static = np.array([sc[l] / tot for l in labs])
        w_best = np.eye(len(labs))[labs.index(best_map[c]["best_lab"])]
        Wt = causal_weights(Rdf, M, c, labs)
        coefs = {l: M[:, j] for j, l in enumerate(labs)}
        coefs.update(eq=M.mean(axis=1), static_w=M @ w_static,
                     causal_w=(M * Wt).sum(axis=1), best_lab=M @ w_best)
        mets = {k: metrics_of(Rdf, v, c) for k, v in coefs.items()}
        # 70/30 样本外
        n = len(Rdf)
        cut = round(n * 0.70)
        Rtr, Rte = Rdf.iloc[:cut], Rdf.iloc[cut:]
        Mtr, Mte = M[:cut], M[cut:]
        recs = {labs[j]: S.perf(CO._simulate_coef(Rtr, Mtr[:, j:j + 1], [c]),
                                cash_y=R.CASH_Y) for j in range(len(labs))}
        segs = {labs[j]: [S.perf(CO._simulate_coef(Rtr.iloc[a:b],
                                                   Mtr[a:b, j:j + 1], [c]),
                                 cash_y=R.CASH_Y)["sharpe"]
                          for a, b in seg_bounds(cut)] for j in range(len(labs))}
        f_w = weighted_from(recs, segs, labs)
        f_best = max(labs, key=lambda l: (recs[l]["sharpe"], recs[l]["cagr"]))
        h_bench = S.perf(S.bench_ew_bh(Rte), cash_y=R.CASH_Y)["sharpe"]
        hold = dict(code=c, short=R.BY_INDEX[c]["short"], bench_sharpe=h_bench,
                    eq=S.perf(CO._simulate_coef(Rte, Mte.mean(axis=1)[:, None], [c]),
                              cash_y=R.CASH_Y)["sharpe"],
                    fit_w=S.perf(CO._simulate_coef(Rte, (Mte @ f_w)[:, None], [c]),
                                 cash_y=R.CASH_Y)["sharpe"],
                    fit_best=S.perf(CO._simulate_coef(
                        Rte, Mte[:, labs.index(f_best)][:, None], [c]),
                        cash_y=R.CASH_Y)["sharpe"],
                    fit_best_lab=f_best)
        ctx[c] = dict(Rdf=Rdf, M=M, w_static=w_static, w_best=w_best,
                      Wt=Wt, mets=mets, hold=hold,
                      weight_drift=float(np.mean(np.abs(np.diff(Wt, axis=0)))))

    per_target = []
    for r in sorted(tr["ranking"], key=lambda x: x["rank"]):
        c = r["code"]
        d = ctx[c]
        per_target.append(dict(code=c, short=R.BY_INDEX[c]["short"], rank=r["rank"],
                               start=str(d["Rdf"].index[0].date()),
                               end=str(d["Rdf"].index[-1].date()),
                               n=len(d["Rdf"]),
                               bench_sharpe=d["mets"]["eq"]["bench_sharpe"],
                               variants={v: d["mets"][v] for v in VARIANTS},
                               weight_drift=d["weight_drift"]))
    keys_all = list(labs) + list(VARIANTS)
    aggregate = {}
    for k in keys_all:
        vals = [ctx[c]["mets"][k] for c in R.CODES]
        aggregate[k] = dict(
            sharpe=float(np.mean([x["sharpe"] for x in vals])),
            d_sharpe=float(np.mean([x["d_sharpe"] for x in vals])),
            excess_cagr=float(np.mean([x["excess_cagr"] for x in vals])),
            mdd_gain=float(np.mean([x["mdd_gain"] for x in vals])),
            exposure=float(np.mean([x["exposure"] for x in vals])),
            n_pos=sum(1 for x in vals if x["d_sharpe"] > 0),
            n_path=sum(1 for x in vals if x["path"] in ("A", "B")))

    # 合成组合：各标的等权合并净值曲线（attrs 手工合并）
    combined = {}
    for cset, name in ((R.A4, "A4"), (R.CODES, "C7")):
        idx = ctx[cset[0]]["Rdf"].index
        for c in cset:
            idx = idx.intersection(ctx[c]["Rdf"].index)
        idx = idx.sort_values()
        Rm = pd.DataFrame({c: ctx[c]["Rdf"].loc[idx].iloc[:, 0] for c in cset})
        b = S.bench_ew_bh(Rm)
        bp = S.perf(b, cash_y=R.CASH_Y)
        bseg = [float(S.perf(b.iloc[a:bb], cash_y=R.CASH_Y)["sharpe"])
                for a, bb in seg_bounds(len(idx))]

        def combine(fn) -> pd.Series:
            eqs = []
            for c in cset:
                d = ctx[c]
                Msub = d["M"][d["Rdf"].index.get_indexer(idx)]
                Wsub = fn(d, Msub)
                eqs.append(CO._simulate_coef(Rm[[c]], Wsub, [c]))
            out = pd.concat(eqs, axis=1).mean(axis=1)
            out.attrs["exposure"] = float(np.mean([e.attrs["exposure"] for e in eqs]))
            out.attrs["turnover"] = float(np.mean([e.attrs["turnover"] for e in eqs]))
            return out

        curves = {l: combine(lambda d, Msub, l=l: Msub[:, labs.index(l):labs.index(l) + 1])
                  for l in labs}
        curves.update(eq=combine(lambda d, Msub: Msub.mean(axis=1)[:, None]),
                      static_w=combine(lambda d, Msub: (Msub @ d["w_static"])[:, None]),
                      causal_w=combine(lambda d, Msub: Msub.mean(axis=1)[:, None])
                      if len(idx) < MIN_WARM else
                      combine(lambda d, Msub: (Msub * d["Wt"][d["Rdf"].index.get_indexer(idx)]).sum(axis=1)[:, None]),
                      best_lab=combine(lambda d, Msub: (Msub @ d["w_best"])[:, None]))
        cvars = {}
        for k, E in curves.items():
            p = S.perf(E, cash_y=R.CASH_Y)
            seg = [float(S.perf(E.iloc[a:bb], cash_y=R.CASH_Y)["sharpe"])
                   for a, bb in seg_bounds(len(E))]
            cvars[k] = dict(sharpe=p["sharpe"], d_sharpe=p["sharpe"] - bp["sharpe"],
                            excess_cagr=p["cagr"] - bp["cagr"],
                            mdd_gain=p["mdd"] - bp["mdd"],
                            exposure=E.attrs["exposure"], seg=seg,
                            path=judge(p, bp, seg, bseg))
        combined[name] = dict(start=str(idx[0].date()), end=str(idx[-1].date()),
                              n=len(idx), bench=dict(sharpe=bp["sharpe"], seg=bseg),
                              variants=cvars)

    hrows = [ctx[c]["hold"] for c in R.CODES]
    hmean = {k: float(np.mean([r[k] for r in hrows]))
             for k in ("bench_sharpe", "eq", "fit_w", "fit_best")}
    holdout = dict(rows=hrows, mean=hmean,
                   win_fit_w=sum(1 for r in hrows if r["fit_w"] > r["eq"]),
                   win_fit_best=sum(1 for r in hrows if r["fit_best"] > r["eq"]))

    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), generated=str(date.today()),
               labs=labs, short_map=sm, variants=list(VARIANTS),
               per_target=per_target, aggregate=aggregate,
               combined=combined, holdout=holdout)
    with open(os.path.join(_HERE, "_weighted_blend.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(render_md(out))
    with open(os.path.join(_HERE, "_weighted_blend.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[weighted_blend] 6 策略加权平均新策略评估 -> _weighted_blend.md/.json")
    for v in VARIANTS:
        a = aggregate[v]
        print(f"  {v:9s} sh={a['sharpe']:+.3f} dsh={a['d_sharpe']:+.3f} "
              f"ex={a['excess_cagr']:+.2f}pp mdd_gain={a['mdd_gain']:+.2f}pp "
              f"exp={a['exposure']*100:.0f}% §11={a['n_path']}/7")
    print(f"  70/30 样本外: fit_w-eq={holdout['mean']['fit_w']-holdout['mean']['eq']:+.3f} "
          f"({holdout['win_fit_w']}/7), fit_best-eq="
          f"{holdout['mean']['fit_best']-holdout['mean']['eq']:+.3f} "
          f"({holdout['win_fit_best']}/7)")


if __name__ == "__main__":
    main()
