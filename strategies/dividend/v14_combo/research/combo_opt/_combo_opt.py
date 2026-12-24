#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 两阶段研究：初步筛选因子 -> 组合优化探索更优策略。

阶段一（筛选，口径沿用 research/per_factor_table）：
  对 23 个因子族代表参数按硬门槛筛出 CORE（§11 3/3、ΔSharpe≥0.15、年化超额>0、
  平均仓位≥20%）与 EXT（2/3、ΔSharpe≥0.20、年化超额>0、仓位≥20%），
  并给出入选池的温度仓位系数相关性矩阵，用于识别共线族。

阶段二（组合优化，统一共同窗、逐因子公式+表）：
  每个因子先按 rule.CALIB_BY_FACTOR[f] 转温度，再查 rule.POS_MULT_BY_FACTOR[f]
  得逐标的仓位系数 m_f；组合仓位系数按 mean（加权）/ min（最保守）/ max（最激进）
  聚合，再按等权篮子扣费再平衡回测。搜索等权 2–3 因子组合、CORE 4–5 因子、
  CORE 组合的 min/max 对照，以及 Top 组合权重网格；并做 70/30 样本外前推验证，
  以 dev250 单因子与全样本最优组合为对照。

产物（相对本文件）：_combo_opt.md · _combo_opt.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/combo_opt/_combo_opt.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
_PFT = os.path.join(_RES, "per_factor_table")
for _p in (_HERE, _PFT, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _engine as S  # noqa: E402
import _factors as CB  # noqa: E402
import _per_factor_table as PFT  # noqa: E402

R = CB.R14
PFT_JSON = os.path.join(_PFT, "_per_factor_table.json")

# 筛选门槛（先定型，再看结果；避免按结果反推阈值）
GATE_CORE = dict(n_valid=3, d_sharpe=0.15)
GATE_EXT = dict(n_valid=2, d_sharpe=0.20)
EXCESS_FLOOR = 0.0
EXPO_FLOOR = 0.20
WF_TRAIN = 0.70


def screen_factors(pft: dict) -> tuple[list[dict], list[str], list[str]]:
    """阶段一：23 个因子族代表参数的门槛筛选。"""
    rows, core, ext = [], [], []
    for fam in pft["family_order"]:
        key = pft["rep"][fam]
        b = pft["family_best"][fam]
        a = b["agg"]
        ok_base = (b["table"] != "full" and a["excess_cagr"] > EXCESS_FLOOR
                   and a["exposure"] >= EXPO_FLOOR)
        if ok_base and a["n_valid"] >= GATE_CORE["n_valid"] and a["d_sharpe"] >= GATE_CORE["d_sharpe"]:
            tier = "CORE"
            core.append(key)
        elif ok_base and a["n_valid"] >= GATE_EXT["n_valid"] and a["d_sharpe"] >= GATE_EXT["d_sharpe"]:
            tier = "EXT"
            ext.append(key)
        else:
            tier = "—"
        reasons = []
        if b["table"] == "full":
            reasons.append("full 回落")
        if a["excess_cagr"] <= EXCESS_FLOOR:
            reasons.append("年化超额≤0")
        if a["exposure"] < EXPO_FLOOR:
            reasons.append("仓位<20%")
        if a["n_valid"] < GATE_EXT["n_valid"]:
            reasons.append(f"§11 仅{a['n_valid']}/3")
        elif a["d_sharpe"] < GATE_EXT["d_sharpe"]:
            reasons.append("ΔSharpe<0.20")
        rows.append(dict(family=fam, key=key, calib=b["calib"], table=b["table"],
                         d_sharpe=a["d_sharpe"], excess_cagr=a["excess_cagr"],
                         mdd_gain=a["mdd_gain"], exposure=a["exposure"],
                         n_valid=a["n_valid"], paths=a["paths"], tier=tier,
                         reason="；".join(reasons) if tier == "—" else "入选"))
    rows.sort(key=lambda x: (-x["d_sharpe"], -x["excess_cagr"]))
    return rows, core, ext


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def _simulate_coef(Rdf: pd.DataFrame, coef: np.ndarray, columns) -> pd.Series:
    """与 PFT.simulate_table 完全一致的月末再平衡模拟，仅替换仓位系数矩阵。"""
    idx = Rdf.index
    n = len(idx)
    if n < 2:
        s = pd.Series([1.0] * n, index=idx)
        s.attrs.update(turnover=np.nan, exposure=np.nan)
        return s
    Rm = Rdf.to_numpy(dtype=float)
    W = pd.DataFrame(coef, index=idx, columns=columns).reindex(
        columns=Rdf.columns).fillna(0.0).to_numpy(dtype=float)
    r = Rm[1:] / Rm[:-1] - 1.0
    w_prev = np.zeros(Rdf.shape[1])
    eq, eqs, tos, exps = 1.0, [1.0], [], []
    for i in range(n - 1):
        w = W[i]
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - R.COST * to) * (1.0 + float(np.dot(w, r[i])) + cash_w * R.CASH_Y / 12.0)
        w_prev = w
        eqs.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(eqs, index=idx)
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def _coef_of(T: pd.DataFrame, factor: str) -> np.ndarray:
    """单因子温度 -> 仓位系数（已除以标的数量，得到组合权重）。"""
    return PFT._coef_matrix(T.to_numpy(dtype=float), R.POS_MULT_BY_FACTOR[factor]) / float(T.shape[1])


def combo_coef(Ts: dict, codes, factors, weights: dict, mode: str) -> np.ndarray:
    """多因子仓位系数聚合：mean 加权 / min 最保守 / max 最激进。"""
    mats = np.stack([_coef_of(Ts[f], f) for f in factors])
    if mode == "mean":
        w = np.array([weights[f] for f in factors], dtype=float)
        return np.tensordot(w, mats, axes=(0, 0))
    if mode == "min":
        return mats.min(axis=0)
    if mode == "max":
        return mats.max(axis=0)
    raise ValueError(mode)


def eval_combo(Rdf: pd.DataFrame, Ts: dict, codes, factors, weights: dict,
               mode: str = "mean") -> dict:
    """单样本回测 + §11 路径 A/B 判定。"""
    coef = combo_coef(Ts, codes, factors, weights, mode)
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(_simulate_coef(Rdf, coef, codes), cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in _seg_bounds(len(Rdf)):
        if b - a < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(_simulate_coef(Rdf.iloc[a:b], coef[a:b], codes), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(Rdf.iloc[a:b]), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds) and ds > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds) and ds > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"],
                d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def evaluate(samples: dict, factors, weights: dict | None = None,
             mode: str = "mean") -> dict:
    """三样本评估 -> 与 PFT.agg_of 同结构的聚合指标 + 逐样本明细。"""
    w = {f: 1.0 / len(factors) for f in factors} if weights is None else dict(weights)
    recs = [eval_combo(v["R"], v["T"], v["codes"], factors, w, mode)
            for v in samples.values()]
    return dict(agg=PFT.agg_of(recs), samples=recs)


def make_cand(factors, mode: str = "mean", weights: dict | None = None) -> dict:
    fs = tuple(factors)
    w = {f: 1.0 / len(fs) for f in fs} if weights is None else dict(weights)
    tag = "" if weights is None else " w=" + "/".join(f"{w[f]:.2f}" for f in fs)
    suffix = "" if mode == "mean" else f"[{mode}]"
    return dict(factors=fs, weights=w, mode=mode,
                label="+".join(fs) + suffix + tag)


def corr_matrix(samples: dict, pool: list[str]) -> pd.DataFrame:
    """各因子逐标的仓位系数的相关系数矩阵（衡量共线程度）。"""
    cols = {}
    for f in pool:
        parts = []
        for v in samples.values():
            m = PFT._coef_matrix(v["T"][f].to_numpy(dtype=float),
                                 R.POS_MULT_BY_FACTOR[f])
            parts.append(m.ravel())
        cols[f] = np.concatenate(parts)
    return pd.DataFrame(cols).corr()


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def _rank_key(a: dict) -> tuple:
    return (a["n_valid"], a["d_sharpe"], a["excess_cagr"])


def build_report(raw: dict, screen: list[dict], core: list[str], ext: list[str],
                 samples: dict, corr: pd.DataFrame, results: dict,
                 wf: dict, top: list[dict], nocpi: list[str]) -> str:
    L = ["# V14 · 两阶段研究：初步筛选因子 → 组合优化", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/combo_opt/_combo_opt.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 研究设计与口径", ""]
    L.append("**阶段一（筛选）**：以 `research/per_factor_table/_per_factor_table.json` 的 23 个因子族"
             "代表参数为候选，门槛先定后看：")
    L.append(f"- CORE：§11 {GATE_CORE['n_valid']}/3、平均ΔSharpe ≥ {GATE_CORE['d_sharpe']:.2f}、"
             f"年化超额 > {EXCESS_FLOOR:.0f}pp、平均仓位 ≥ {EXPO_FLOOR*100:.0f}%、非 `full` 回落；")
    L.append(f"- EXT：§11 {GATE_EXT['n_valid']}/3、平均ΔSharpe ≥ {GATE_EXT['d_sharpe']:.2f}、"
             f"其余同 CORE。")
    L.append("")
    L.append("**阶段二（组合）**：入选因子先各按 `rule.CALIB_BY_FACTOR[f]` 转温度、"
             "再查 `rule.POS_MULT_BY_FACTOR[f]` 得逐标的仓位系数 `m_f`；组合系数按"
             " `mean`（加权）/ `min`（最保守：任一因子过热即减仓）/ `max`（最激进）聚合，"
             "等权篮子月末再平衡、单边 0.10%、现金 1.5%/年，ΔSharpe 相对各样本等权恒持基准。")
    L.append("**统一共同窗**：三样本上所有入选因子取同一个共同非空区间，使单因子与组合严格可比。")
    L += ["", _md_table(["样本", "共同月区间", "月数"],
                        [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]), ""]
    L.append("**样本外验证**：每样本按时间前 70% / 后 30% 切分，在前 70% 上从候选集中选最优，"
             "后 30% 完全不参与选型，与 `dev250` 单因子、全样本最优组合对照。")
    L += ["", "## 1. 阶段一：因子筛选结果", ""]
    L.append(_md_table(
        ["因子族", "变体键", "公式", "最佳表", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11", "档位", "排除原因"],
        [[f"{PFT.FAMILY_LABEL[x['family']]} `{x['family']}`", f"`{x['key']}`",
          f"`{x['calib']}`", x["table"],
          _fmt(x["d_sharpe"], 3, True), _fmt(x["excess_cagr"], 2, True) + "pp",
          _fmt(x["mdd_gain"], 2, True) + "pp", f"{x['exposure']*100:.0f}%",
          f"{x['n_valid']}/3", x["tier"], x["reason"]] for x in screen]))
    L.append("")
    L.append(f"**CORE（{len(core)}）**：" + "、".join(f"`{f}`" for f in core) + "。")
    L.append(f"**EXT（{len(ext)}）**：" + "、".join(f"`{f}`" for f in ext) + "。")
    L.append("")
    L.append("### 1.1 入选池仓位系数相关性（识别共线族）")
    L.append("")
    pool = core + ext
    L.append(_md_table([""] + [f"`{f}`" for f in pool],
                       [[f"`{f}`"] + [_fmt(corr.loc[f, g], 2) for g in pool] for f in pool]))
    L.append("")
    L.append("> 价格趋势/回撤族（`dev250` / `dd` / `mom12`）及 `boll20` 相关性偏高，"
             "组合时需控制在 1–2 个代表，避免重复下注同一风险源。")
    L += ["", "## 2. 阶段二：组合搜索总览", ""]
    L.append(f"候选：入选 {len(pool)} 因子的等权 2–3 因子组合（"
             f"{len(list(itertools.combinations(pool, 2)))} + {len(list(itertools.combinations(pool, 3)))}）、"
             f"CORE 的 4–5 因子组合、CORE 组合的 min/max 对照、Top 组合权重网格；"
             f"共 {len(results)} 个配置 × 3 样本。")
    L.append("")
    L.append("### 2.1 按 §11 通过数与平均ΔSharpe 排序的 Top 20")
    L.append("")
    ranked = sorted(results.items(), key=lambda kv: _rank_key(kv[1]["agg"]), reverse=True)[:20]
    L.append(_md_table(
        ["排名", "组合配置", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11", "路径"],
        [[i, lab, _fmt(a["agg"]["d_sharpe"], 3, True),
          _fmt(a["agg"]["excess_cagr"], 2, True) + "pp",
          _fmt(a["agg"]["mdd_gain"], 2, True) + "pp",
          f"{a['agg']['exposure']*100:.0f}%", f"{a['agg']['n_valid']}/3", a["agg"]["paths"]]
         for i, (lab, a) in enumerate(ranked, 1)]))
    L.append("")
    L.append("### 2.2 聚合方式对照（CORE 组合：mean / min / max）")
    L.append("")
    rows = []
    for fs in itertools.combinations(core, 2):
        for mode in ("mean", "min", "max"):
            lab = "+".join(fs) + ("" if mode == "mean" else f"[{mode}]")
            a = results[lab]["agg"]
            rows.append([lab, _fmt(a["d_sharpe"], 3, True),
                         _fmt(a["excess_cagr"], 2, True) + "pp",
                         _fmt(a["mdd_gain"], 2, True) + "pp",
                         f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3"])
    L.append(_md_table(["CORE 两两组合", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11"], rows))
    L += ["", "## 3. 最优候选逐样本明细", ""]
    L.append("以下为全样本排序 Top 3 与锚定单因子 `dev250` 的逐样本对比（相同统一共同窗）：")
    L.append("")
    rows = []
    for lab in [x["label"] for x in top[:3]] + ["dev250"]:
        a = results[lab]
        for r, name in zip(a["samples"], samples.keys()):
            rows.append([lab, name, f"{r['cagr']:.2f}%", f"{r['mdd']:.1f}%",
                         _fmt(r["d_sharpe"], 3, True), _fmt(r["excess_cagr"], 2, True) + "pp",
                         f"{(r['exposure'] or 0)*100:.0f}%", r["path"] or "—"])
    L.append(_md_table(["配置", "样本", "年化", "回撤", "ΔSharpe", "年化超额", "仓位", "§11"], rows))
    L += ["", "## 4. 样本外前推验证（70% 选 / 30% 验）", ""]
    pool = core + ext
    n_eq = (len(list(itertools.combinations(pool, 2)))
            + len(list(itertools.combinations(pool, 3)))
            + len(list(itertools.combinations(core, 4))) + 1)
    L.append(f"候选集 = {len(pool)} 个单因子 + {n_eq} 个等权组合；训练段筛选条件："
             "平均仓位 ≥20%、年化超额 >0，按训练段 ΔSharpe 取第一。测试段完全不参与选型。")
    L.append("")
    rows = []
    for name, d in wf.items():
        rows.append([name, d["train_start"] + "~" + d["train_end"], d["test_start"] + "~" + d["test_end"],
                     d["picked"], _fmt(d["test"]["d_sharpe"], 3, True),
                     _fmt(d["test"]["excess_cagr"], 2, True) + "pp",
                     _fmt(d["dev250"]["d_sharpe"], 3, True),
                     d["nocpi_picked"], _fmt(d["nocpi_wf"]["d_sharpe"], 3, True),
                     _fmt(d["nocpi_best"]["d_sharpe"], 3, True),
                     _fmt(d["full_best"]["d_sharpe"], 3, True)])
    L.append(_md_table(["样本", "训练段", "测试段", "训练段选中", "测试ΔSharpe", "测试超额",
                        "dev250测试ΔSharpe", "无cpi训练选中", "无cpi测试ΔSharpe",
                        "无cpi全样本最优测试ΔSharpe", "全样本最优测试ΔSharpe"], rows))
    L.append("")
    t_pick = float(np.mean([d["test"]["d_sharpe"] for d in wf.values()]))
    t_dev = float(np.mean([d["dev250"]["d_sharpe"] for d in wf.values()]))
    t_best = float(np.mean([d["full_best"]["d_sharpe"] for d in wf.values()]))
    t_nc = float(np.mean([d["nocpi_best"]["d_sharpe"] for d in wf.values()]))
    t_ncwf = float(np.mean([d["nocpi_wf"]["d_sharpe"] for d in wf.values()]))
    ex_pick = float(np.mean([d["test"]["excess_cagr"] for d in wf.values()]))
    ex_dev = float(np.mean([d["dev250"]["excess_cagr"] for d in wf.values()]))
    L.append(f"三样本测试段平均：训练段选中组合 ΔSharpe {t_pick:+.3f} / 超额 {ex_pick:+.2f}pp；"
             f"`dev250` 单因子 ΔSharpe {t_dev:+.3f} / 超额 {ex_dev:+.2f}pp；"
             f"无 `cpi_yoy` 训练段选中组合 {t_ncwf:+.3f}；"
             f"无 `cpi_yoy` 全样本最优（含前视）{t_nc:+.3f}；全样本最优（含前视）{t_best:+.3f}。")
    L.append("")
    L.append("### 4.1 剔除 `cpi_yoy` 的稳健性对照")
    L.append("")
    L.append("`cpi_yoy`（美国 CPI 同比）与其余入选因子的仓位系数相关性均在 ±0.18 以内，"
             "带来显著的分散收益，但「用美国通胀择时 A 股红利」经济含义牵强，"
             "故单列不含该因子的对照，避免把伪相关当成结构性规律。")
    L.append("")
    L.append(_md_table(
        ["配置", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11", "路径"],
        [[lab, _fmt(results[lab]["agg"]["d_sharpe"], 3, True),
          _fmt(results[lab]["agg"]["excess_cagr"], 2, True) + "pp",
          _fmt(results[lab]["agg"]["mdd_gain"], 2, True) + "pp",
          f"{results[lab]['agg']['exposure']*100:.0f}%",
          f"{results[lab]['agg']['n_valid']}/3", results[lab]["agg"]["paths"]]
         for lab in nocpi[:10]]))
    L += ["", "## 5. 结论与纪律", ""]
    b = results["dev250"]["agg"]
    best_lab, best_rec = top[0]["label"], top[0]
    nc_lab, nc_a = nocpi[0], results[nocpi[0]]["agg"]
    L.append(f"1. **单因子锚定**：在统一共同窗下 `dev250`（T20 + aggr_deep）平均 ΔSharpe "
             f"{_fmt(b['d_sharpe'], 3, True)}、年化超额 {_fmt(b['excess_cagr'], 2, True)}pp、"
             f"仓位 {b['exposure']*100:.0f}%、§11 {b['n_valid']}/3。")
    L.append(f"2. **全样本最优组合**：`{best_lab}` 平均 ΔSharpe "
             f"{_fmt(best_rec['agg']['d_sharpe'], 3, True)}、年化超额 "
             f"{_fmt(best_rec['agg']['excess_cagr'], 2, True)}pp、仓位 "
             f"{best_rec['agg']['exposure']*100:.0f}%、§11 {best_rec['agg']['n_valid']}/3；"
             f"相对锚定提升 ΔSharpe {_fmt(best_rec['agg']['d_sharpe'] - b['d_sharpe'], 3, True)}。")
    L.append(f"3. **经济可解释候选（不含 `cpi_yoy`）**：全样本最优为 `{nc_lab}`（ΔSharpe "
             f"{_fmt(nc_a['d_sharpe'], 3, True)}、年化超额 {_fmt(nc_a['excess_cagr'], 2, True)}pp、"
             f"回撤改善 {_fmt(nc_a['mdd_gain'], 2, True)}pp、仓位 {nc_a['exposure']*100:.0f}%、"
             f"§11 {nc_a['n_valid']}/3，含选择偏差）；真样本外（训练段内选无 `cpi_yoy` 最优）"
             f"测试段平均 ΔSharpe {t_ncwf:+.3f}，"
             f"{'高于' if t_ncwf > t_dev else '未超过'}锚定的 {t_dev:+.3f}。")
    L.append(f"4. **样本外判定**：训练段选中组合的测试段平均 ΔSharpe 为 {t_pick:+.3f}"
             f"（{'高于' if t_pick > t_dev else '未超过'} `dev250` 的 {t_dev:+.3f}），"
             f"但测试段平均年化超额 {ex_pick:+.2f}pp 低于 `dev250` 的 {ex_dev:+.2f}pp，"
             "说明样本外增益主要是波动/回撤下降而非收益增强；"
             f"全样本最优（含选择偏差）ΔSharpe {t_best:+.3f}，两者差距即多重比较的代价。"
             "尚无组合在样本外同时胜出夏普与超额，暂不建议切换生产口径。")
    L.append("5. **过拟合防线**：候选组合数较多，本报告仅作研究探索；下一步应对样本外胜出的"
             " 1–2 个配置做逐年前推、参数邻域扰动与置换检验，确认不是红利上涨市里的"
             "「降仓位换夏普」。")
    L.append("6. **纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    with open(PFT_JSON, encoding="utf-8") as fh:
        pft = json.load(fh)
    screen, core, ext = screen_factors(pft)
    pool = core + ext
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)

    # 换算公式键：由 rule.CALIB_BY_FACTOR[f] 反查 CALIBS 名称
    calib_name = {id(v): k for k, v in R.CALIBS.items()}
    tmap = {f: PFT.temp_map(series[f], PFT.VARIANT_META[f]["sign"], f, res,
                            calib=calib_name[id(R.CALIB_BY_FACTOR[f])])
            for f in pool}
    samples = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        panels = {f: pd.DataFrame({c: tmap[f][c] for c in codes}) for f in pool}
        common = Rdf.dropna(how="any").index
        for f in pool:
            common = common.intersection(panels[f].dropna(how="any").index)
        common = common.sort_values()
        samples[name] = dict(codes=codes, R=Rdf.loc[common],
                             T={f: panels[f].loc[common] for f in pool},
                             start=str(common[0].date()), end=str(common[-1].date()),
                             n=len(common))

    # 一致性自检：单因子 mean 模式必须精确复现 per_factor_table 的仓位表回测
    for f in pool:
        ref = PFT.simulate_table(samples[R.SAMPLES[0][0]]["R"],
                                 samples[R.SAMPLES[0][0]]["T"][f],
                                 R.POS_MULT_BY_FACTOR[f])
        got = _simulate_coef(samples[R.SAMPLES[0][0]]["R"],
                             _coef_of(samples[R.SAMPLES[0][0]]["T"][f], f),
                             samples[R.SAMPLES[0][0]]["codes"])
        assert np.allclose(ref.to_numpy(), got.to_numpy()), f"模拟口径不一致: {f}"

    corr = corr_matrix(samples, pool)
    cands, results = {}, {}

    def add(cand: dict):
        cands[cand["label"]] = cand
        results[cand["label"]] = evaluate(samples, cand["factors"],
                                          cand["weights"], cand["mode"])

    for f in pool:
        add(make_cand([f]))
    eq_cands = [make_cand(c) for c in itertools.combinations(pool, 2)]
    eq_cands += [make_cand(c) for c in itertools.combinations(pool, 3)]
    eq_cands += [make_cand(c) for c in itertools.combinations(core, 4)]
    eq_cands += [make_cand(core)]
    for c in eq_cands:
        add(c)
    for fs in itertools.combinations(core, 2):
        for mode in ("min", "max"):
            add(make_cand(fs, mode=mode))

    # 权重网格：只针对等权搜索中靠前的 3 个两两组合与 2 个三三组合
    pairs = sorted([c for c in eq_cands if len(c["factors"]) == 2],
                   key=lambda c: _rank_key(results[c["label"]]["agg"]), reverse=True)[:3]
    for c in pairs:
        f1, f2 = c["factors"]
        for w1 in (0.20, 0.35, 0.65, 0.80):
            add(make_cand((f1, f2), weights={f1: w1, f2: 1.0 - w1}))
    triples = sorted([c for c in eq_cands if len(c["factors"]) == 3],
                     key=lambda c: _rank_key(results[c["label"]]["agg"]), reverse=True)[:2]
    for c in triples:
        f1, f2, f3 = c["factors"]
        for hi in (f1, f2, f3):
            ws = {f: 0.50 if f == hi else 0.25 for f in (f1, f2, f3)}
            add(make_cand((f1, f2, f3), weights=ws))

    ranked = sorted(results.items(), key=lambda kv: _rank_key(kv[1]["agg"]), reverse=True)
    top = [dict(label=lab, agg=rec["agg"]) for lab, rec in ranked[:5]]
    nocpi = [lab for lab, _rec in ranked if "cpi_yoy" not in lab][:10]

    # 样本外前推：候选集 = 单因子 + 等权组合
    wf_cands = [make_cand([f]) for f in pool] + eq_cands
    wf = {}
    for name, v in samples.items():
        cut = int(round(v["n"] * WF_TRAIN))
        if cut < 24 or v["n"] - cut < 6:
            continue
        tr = dict(R=v["R"].iloc[:cut], T={f: d.iloc[:cut] for f, d in v["T"].items()},
                  codes=v["codes"])
        te = dict(R=v["R"].iloc[cut:], T={f: d.iloc[cut:] for f, d in v["T"].items()},
                  codes=v["codes"])
        tr_scores = {}
        for c in wf_cands:
            r = eval_combo(tr["R"], tr["T"], tr["codes"], c["factors"], c["weights"], c["mode"])
            if r["exposure"] >= EXPO_FLOOR and r["excess_cagr"] > EXCESS_FLOOR:
                tr_scores[c["label"]] = (r["d_sharpe"], -len(c["factors"]), r["excess_cagr"])
        picked = max(tr_scores, key=tr_scores.get)
        nc_wf_cands = [c for c in wf_cands if "cpi_yoy" not in c["label"]]
        nc_tr = {}
        for c in nc_wf_cands:
            r = eval_combo(tr["R"], tr["T"], tr["codes"], c["factors"], c["weights"], c["mode"])
            if r["exposure"] >= EXPO_FLOOR and r["excess_cagr"] > EXCESS_FLOOR:
                nc_tr[c["label"]] = (r["d_sharpe"], -len(c["factors"]), r["excess_cagr"])
        nc_picked = max(nc_tr, key=nc_tr.get)
        pc, bc, nc, nc_wf = (cands[picked], cands[top[0]["label"]],
                             cands[nocpi[0]], cands[nc_picked])
        wf[name] = dict(
            train_start=str(tr["R"].index[0].date()), train_end=str(tr["R"].index[-1].date()),
            test_start=str(te["R"].index[0].date()), test_end=str(te["R"].index[-1].date()),
            picked=picked, nocpi_picked=nc_picked,
            test=eval_combo(te["R"], te["T"], te["codes"], pc["factors"], pc["weights"], pc["mode"]),
            dev250=eval_combo(te["R"], te["T"], te["codes"], ("dev250",),
                              {"dev250": 1.0}, "mean"),
            nocpi_wf=eval_combo(te["R"], te["T"], te["codes"],
                                nc_wf["factors"], nc_wf["weights"], nc_wf["mode"]),
            nocpi_best=eval_combo(te["R"], te["T"], te["codes"],
                                  nc["factors"], nc["weights"], nc["mode"]),
            full_best=eval_combo(te["R"], te["T"], te["codes"],
                                 bc["factors"], bc["weights"], bc["mode"]))

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_combo_opt.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, screen, core, ext, samples, corr, results, wf, top, nocpi))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), screen=screen, core=core, ext=ext,
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               corr={f: {g: float(corr.loc[f, g]) for g in pool} for f in pool},
               results=results, top=top, nocpi=nocpi, walkforward=wf)
    with open(os.path.join(_HERE, "_combo_opt.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[combo_opt] CORE={core} EXT={ext} · {len(results)} 个配置 × 3 样本")
    for i, (lab, rec) in enumerate(ranked[:8], 1):
        a = rec["agg"]
        print(f"  {i}. {lab:45s} dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"mdd={a['mdd_gain']:+.2f}pp exp={a['exposure']*100:.0f}% §11={a['n_valid']}/3")
    for name, d in wf.items():
        print(f"  WF {name[:6]}: picked={d['picked']} test dS={d['test']['d_sharpe']:+.3f} "
              f"vs dev250 {d['dev250']['d_sharpe']:+.3f}")


if __name__ == "__main__":
    main()
