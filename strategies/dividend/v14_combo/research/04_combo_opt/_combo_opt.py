#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 两阶段研究：初步筛选因子 -> 组合优化探索更优策略。

阶段一（筛选，口径沿用 research/02_per_factor_table，流程第 4 步）：
  - 给第 5 步的组合候选池（两层并集、去重）：①全门槛优秀因子（CORE：§11 3/3、
    ΔSharpe≥0.15、超额>0、仓位≥20%）全进；②再按 RULES.md §二 的 6 个维度各取
    放宽门槛（ΔSharpe≥0.10 / 超额>0 / §11≥2/3 / 仓位≥20%）下的最优因子补充进池；
  - 给第 6 步的记录：按全部因子平均 ΔSharpe 取前三（仅记录，不额外决定候选池）；
  - EXT（§11 2/3 且 ΔSharpe≥0.20）为辅助分档；输出候选池相关性矩阵。
  因果闸门：`01_factor_gate.RELEASE_LAG` 已把次月公布的宏观 CPI（及 `real_dy` 的
  CPI 分项）滞后到「t 月末已公布」；再显式排除发布时滞 ≥1 月且滞后后年度胜率崩塌、
  缺少可辩护传导机制的 CPI 族与派生因子（详见 research/_lessons.md）。

阶段二（组合优化，统一共同窗、逐因子公式+表）：
  每个因子先按 rule.CALIB_BY_FACTOR[f] 转温度，再查 rule.POS_MULT_BY_FACTOR[f]
  得逐标的仓位系数 m_f；组合仓位系数按 mean（加权）/ min（最保守）/ max（最激进）
  聚合，再按等权篮子扣费再平衡回测。搜索等权 2–3 因子组合、CORE 4–5 因子、
  CORE 组合的 min/max 对照，以及 Top 组合权重网格；并做 70/30 样本外前推验证，
  以 dev250 单因子与全样本最优组合为对照。

产物（相对本文件）：_combo_opt.md · _combo_opt.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/04_combo_opt/_combo_opt.py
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
_PFT = os.path.join(_RES, "02_per_factor_table")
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

# 因果性 / 经济可解释性排除清单（2026-12-24）：
#   01_factor_gate.RELEASE_LAG 已把 CPI 对齐到 t 月末已公布信息，但滞后 1 月后
#   cpi_yoy 在 §11 数值上仍可能过 CORE；其逐年 13 块胜率由 8/13 崩到 1/13（cn 侧）、
#   us 侧仅 4/13，且「用 CPI 同比择时 A 股红利」缺少可辩护传导机制，
#   故将 CPI 族与其派生因子整体排除出组合候选池（证据见 research/_lessons.md）。
CAUSAL_EXCLUDE_FAMILIES = {"cpi_yoy"}
CAUSAL_EXCLUDE_KEYS = {"real_dy"}

# 因子维度（大类）划分，与 RULES.md §二 一致；每维度取一个最优因子进入第 5 步组合候选池。
DIMENSIONS = {
    "估值/安全边际": ["pe", "pb", "dy", "real_dy"],
    "相对价值/机会成本": ["spread", "ratio", "hs300_pe"],
    "质量/可持续性": ["payout"],
    "低波/防御": ["vol", "crowd", "mdd", "beta", "boll", "breadth"],
    "价格/技术位置": ["dev", "rsi", "mom", "pos52"],
    "宏观/利率": ["cpi_yoy", "y10", "dfii10", "term_spread", "vix"],
}
FAMILY_DIM = {f: d for d, fs in DIMENSIONS.items() for f in fs}
# 维度「全都很差」判据（先定后看）：该维度最优因子需同时满足以下底线，否则整维度不入选
DIM_GATE = dict(d_sharpe=0.10, n_valid=2, excess_cagr=0.0, exposure=0.20)
CAUSAL_TAG = "发布时滞"


def check_param_sync(pft: dict) -> None:
    """fail-fast：rule.py 静态最佳表必须与 per_factor_table 因果重算结果一致。

    被因果闸门排除的 CPI 族与派生因子不参与后续温度面板，允许不同；其余变体
    一旦错配，下游会「用新结果筛选、用旧参数回测」且无任何报错，必须直接中断。
    """
    mism = []
    for key, b in pft["best"].items():
        fam = b["family"]
        if fam in CAUSAL_EXCLUDE_FAMILIES or key in CAUSAL_EXCLUDE_KEYS:
            continue
        rc, rt = R.BEST_CALIB.get(key), R.BEST_TABLE.get(key)
        if rc != b["calib"] or rt != b["table"]:
            mism.append(f"{key}: rule=({rc},{rt}) vs pft=({b['calib']},{b['table']})")
    if mism:
        raise RuntimeError("rule.py 与 _per_factor_table.json 参数不同步：\n  "
                           + "\n  ".join(mism)
                           + "\n请同步 rule.BEST_CALIB / BEST_TABLE 或重跑 per_factor_table")


def causal_exclude_reason(fam: str, key: str, pft: dict) -> str | None:
    """命中因果/传导机制排除时返回原因，否则 None。"""
    if fam not in CAUSAL_EXCLUDE_FAMILIES and key not in CAUSAL_EXCLUDE_KEYS:
        return None
    lag = pft.get("variants", {}).get(key, {}).get(
        "release_lag", pft.get("release_lag", {}).get(key, 1))
    return f"发布时滞+{lag}月；滞后后年度胜率崩塌且缺因果传导，排除"


def screen_factors(pft: dict) -> tuple[list[dict], list[str], list[str]]:
    """阶段一：23 个因子族代表参数的因果闸门 + 硬门槛筛选。"""
    rows, core, ext = [], [], []
    for fam in pft["family_order"]:
        key = pft["rep"][fam]
        b = pft["family_best"][fam]
        a = b["agg"]
        ex_reason = causal_exclude_reason(fam, key, pft)
        ok_base = (b["table"] != "full" and a["excess_cagr"] > EXCESS_FLOOR
                   and a["exposure"] >= EXPO_FLOOR)
        if ex_reason:
            tier, reasons = "—", [ex_reason]
        elif ok_base and a["n_valid"] >= GATE_CORE["n_valid"] and a["d_sharpe"] >= GATE_CORE["d_sharpe"]:
            tier, reasons = "CORE", []
            core.append(key)
        elif ok_base and a["n_valid"] >= GATE_EXT["n_valid"] and a["d_sharpe"] >= GATE_EXT["d_sharpe"]:
            tier, reasons = "EXT", []
            ext.append(key)
        else:
            tier, reasons = "—", []
        if not ex_reason:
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
                         release_lag=b.get("release_lag", 0),
                         d_sharpe=a["d_sharpe"], excess_cagr=a["excess_cagr"],
                         mdd_gain=a["mdd_gain"], exposure=a["exposure"],
                         n_valid=a["n_valid"], paths=a["paths"], tier=tier,
                         reason="；".join(reasons) if tier == "—" else "入选"))
    rows.sort(key=lambda x: (-x["d_sharpe"], -x["excess_cagr"]))
    return rows, core, ext


def select_dimension_pool(screen: list[dict], core: list[str]) -> tuple[list[str], list[dict]]:
    """第 4 步：全门槛优秀因子全进 + 各维度放宽门槛的最优因子补充（去重）。"""
    # 第一层：CORE——全门槛通过且 ΔSharpe 较大，全部进入第 5 步候选池
    keys = list(core)
    by_dim: dict[str, list[dict]] = {}
    for x in screen:
        by_dim.setdefault(FAMILY_DIM[x["family"]], []).append(x)
    dims = []
    for dim, _fams in DIMENSIONS.items():
        items = by_dim.get(dim, [])
        avail = [x for x in items if CAUSAL_TAG not in x["reason"]]

        def qualifies(x: dict) -> bool:
            return (x["table"] != "full"
                    and x["d_sharpe"] >= DIM_GATE["d_sharpe"]
                    and x["n_valid"] >= DIM_GATE["n_valid"]
                    and x["excess_cagr"] > DIM_GATE["excess_cagr"]
                    and x["exposure"] >= DIM_GATE["exposure"])

        ok_items = [x for x in avail if qualifies(x)]
        if ok_items:
            best = max(ok_items, key=lambda x: (x["d_sharpe"], x["excess_cagr"]))
            ok = True
            if best["key"] in keys:
                reason = "入选（已在 CORE，维度代表重合）"
            else:
                keys.append(best["key"])
                reason = "入选（放宽门槛后本维度最优，补充进池）"
        elif avail:
            best = max(avail, key=lambda x: (x["d_sharpe"], x["excess_cagr"]))
            ok = False
            reason = (f"本维度全差：最优 {best['key']} ΔSharpe {best['d_sharpe']:+.3f}、"
                      f"超额 {best['excess_cagr']:+.2f}pp、§11 {best['n_valid']}/3，"
                      f"未达 ΔSharpe≥{DIM_GATE['d_sharpe']:.2f} / 超额>0 / §11≥{DIM_GATE['n_valid']}/3")
        else:
            dims.append(dict(dim=dim, key=None, admitted=False,
                             reason="该维度因子全部被因果闸门排除"))
            continue
        dims.append(dict(dim=dim, key=best["key"], family=best["family"],
                         calib=best["calib"], table=best["table"],
                         d_sharpe=best["d_sharpe"], excess_cagr=best["excess_cagr"],
                         n_valid=best["n_valid"], exposure=best["exposure"],
                         admitted=ok, reason=reason))
    return keys, dims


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
                 pool: list[str], dims: list[dict],
                 samples: dict, corr: pd.DataFrame, results: dict,
                 wf: dict, top: list[dict], causal_top: list[str],
                 top_single: list[dict], cands: dict) -> str:
    L = ["# V14 · 两阶段研究：初步筛选因子 → 组合优化", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/04_combo_opt/_combo_opt.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 研究设计与口径", ""]
    L.append("**阶段一（流程第 4 步 · 筛选）**：以 `research/02_per_factor_table/_per_factor_table.json`"
             " 的 23 个因子族代表参数为候选，两条输出各自服务后续步骤：")
    L.append(f"- **第 5 步组合候选池（两层并集，去重）**：①**全门槛优秀因子全进**——"
             "CORE（§11 3/3、ΔSharpe ≥ 0.15、年化超额 >0、仓位 ≥20%、非 `full` 回落）；"
             f"②**各维度补充**——按 `RULES.md` §二 的 {len(DIMENSIONS)} 个维度各取放宽门槛后的最优因子"
             f"（ΔSharpe ≥ {DIM_GATE['d_sharpe']:.2f}、超额 > {DIM_GATE['excess_cagr']:.0f}pp、"
             f"§11 ≥ {DIM_GATE['n_valid']}/3、仓位 ≥ {DIM_GATE['exposure']*100:.0f}%、非 `full` 回落），"
             "已在 CORE 的不重复加入，该维度全差才不补；见 §1.3。")
    L.append("- **第 6 步记录用前三**：按全部因子平均 ΔSharpe 降序取前三（仅记录，不额外决定"
             "第 5 步候选池），见 §1.2；下方 EXT 为按 §11 2/3 且 ΔSharpe ≥ 0.20 的辅助分档"
             "（超额 >0、仓位 ≥20%、非 `full` 回落），不直接进候选池。")
    L.append("")
    L.append("**因果闸门（前置，先于筛选）**：`01_factor_gate.RELEASE_LAG` 已把次月公布的"
             "宏观 CPI 同比与 `real_dy` 的 CPI 分项滞后 1 月到「t 月末已公布」信息集；"
             "再显式排除发布时滞 ≥1 月且滞后后年度胜率崩塌、缺乏可辩护传导机制的 "
             + "、".join(f"`{k}`" for k in sorted(CAUSAL_EXCLUDE_KEYS | CAUSAL_EXCLUDE_FAMILIES))
             + "，不进入候选池与后续组合搜索（证据见 `research/_lessons.md`）。")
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
        ["因子族", "变体键", "公式", "最佳表", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11", "档位", "发布时滞", "排除原因"],
        [[f"{PFT.FAMILY_LABEL[x['family']]} `{x['family']}`", f"`{x['key']}`",
          f"`{x['calib']}`", x["table"],
          _fmt(x["d_sharpe"], 3, True), _fmt(x["excess_cagr"], 2, True) + "pp",
          _fmt(x["mdd_gain"], 2, True) + "pp", f"{x['exposure']*100:.0f}%",
          f"{x['n_valid']}/3", x["tier"],
          f"+{x['release_lag']}月" if x.get("release_lag") else "0", x["reason"]] for x in screen]))
    L.append("")
    L.append(f"**CORE（{len(core)}）**：" + "、".join(f"`{f}`" for f in core) + "。")
    L.append(f"**EXT（{len(ext)}）**：" + "、".join(f"`{f}`" for f in ext) + "。")
    L.append("")
    L.append("### 1.1 候选池仓位系数相关性（跨维度低关联核对）")
    L.append("")
    L.append(_md_table([""] + [f"`{f}`" for f in pool],
                       [[f"`{f}`"] + [_fmt(corr.loc[f, g], 2) for g in pool] for f in pool]))
    L.append("")
    L.append("> 候选池由全门槛 CORE 与每维度补充代表并集构成；同维度可能同时存在 CORE 因子与"
             "补充代表，组合时需核对相关系数，避免重复下注同一风险源。")
    L.append("")
    L.append("### 1.2 优秀单因子前三（按平均 ΔSharpe，仅记录供第 6 步使用）")
    L.append("")
    L.append(_md_table(
        ["排名", "变体键", "因子族", "换算公式", "最佳表", "ΔSharpe", "年化超额", "仓位", "§11", "发布时滞"],
        [[i, f"`{x['key']}`", PFT.FAMILY_LABEL[x["family"]], f"`{x['calib']}`", x["table"],
          _fmt(x["d_sharpe"], 3, True), _fmt(x["excess_cagr"], 2, True) + "pp",
          f"{x['exposure']*100:.0f}%", f"{x['n_valid']}/3",
          f"+{x['release_lag']}月" if x.get("release_lag") else "0"]
         for i, x in enumerate(top_single, 1)]))
    L.append("")
    s3 = [x["key"] for x in top_single]
    L.append("> 前三：" + "、".join(f"`{f}`" for f in s3)
             + "只作为第 6 步反向筛选的记录口径；它们同属价格趋势/回撤族，"
             "两两仓位系数相关 "
             + "、".join(f"`{a}`–`{b}` {corr.loc[a, b]:+.2f}"
                        for i, a in enumerate(s3) for b in s3[i + 1:])
             + "，仅作第 6 步记录；第 5 步候选池见 §1.3。")
    L.append("")
    L.append("### 1.3 第 5 步组合候选池：全门槛 CORE + 每维度放宽门槛补充")
    L.append("")
    L.append(_md_table(
        ["维度", "入选因子", "因子族", "换算/表", "ΔSharpe", "年化超额", "§11", "判定"],
        [[d["dim"], f"`{d['key']}`" if d.get("key") else "—",
          PFT.FAMILY_LABEL[d["family"]] if d.get("family") else "—",
          f"`{d['calib']}` / {d['table']}" if d.get("key") else "—",
          _fmt(d["d_sharpe"], 3, True) if d.get("key") else "—",
          _fmt(d["excess_cagr"], 2, True) + "pp" if d.get("key") else "—",
          f"{d['n_valid']}/3" if d.get("key") else "—",
          d["reason"]] for d in dims]))
    L.append("")
    L.append(f"**候选池（{len(pool)}）**：" + "、".join(f"`{f}`" for f in pool)
             + "（CORE " + "、".join(f"`{f}`" for f in core)
             + " + 维度补充 " + "、".join(f"`{f}`" for f in pool if f not in core) + "）。")
    L += ["", "## 2. 阶段二：组合搜索总览", ""]
    n_ge4 = sum(len(list(itertools.combinations(pool, k))) for k in range(4, len(pool) + 1))
    L.append(f"候选：候选池 {len(pool)} 因子的等权 2–{max(2, min(3, len(pool)))} 因子组合（"
             f"{len(list(itertools.combinations(pool, 2)))} + {len(list(itertools.combinations(pool, 3)))}）、"
             f"4 因子及以上组合 {n_ge4} 个、候选池两两组合的 min/max 对照、Top 组合权重网格；"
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
    L.append("### 2.2 聚合方式对照（维度池两两组合：mean / min / max）")
    L.append("")
    rows = []
    for fs in itertools.combinations(pool, 2):
        for mode in ("mean", "min", "max"):
            lab = "+".join(fs) + ("" if mode == "mean" else f"[{mode}]")
            a = results[lab]["agg"]
            rows.append([lab, _fmt(a["d_sharpe"], 3, True),
                         _fmt(a["excess_cagr"], 2, True) + "pp",
                         _fmt(a["mdd_gain"], 2, True) + "pp",
                         f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3"])
    L.append(_md_table(["维度池两两组合", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11"], rows))
    L.append("")
    L.append("### 2.3 优秀组合前三（按 §11 通过数 → 平均ΔSharpe → 年化超额，流程第 5 步口径）")
    L.append("")
    rows = []
    for i, rec in enumerate(top[:3], 1):
        lab, a = rec["label"], rec["agg"]
        fs = rec["cand"]["factors"]
        cr = (f"{corr.loc[fs[0], fs[1]]:+.2f}" if len(fs) == 2
              else "/".join(f"{corr.loc[fs[j], fs[j+1]]:+.2f}"
                            for j in range(len(fs) - 1)))
        rows.append([i, lab, cr, _fmt(a["d_sharpe"], 3, True),
                     _fmt(a["excess_cagr"], 2, True) + "pp",
                     _fmt(a["mdd_gain"], 2, True) + "pp",
                     f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3", a["paths"]])
    L.append(_md_table(["排名", "组合配置", "因子相关", "ΔSharpe", "年化超额", "回撤改善",
                        "仓位", "§11", "路径"], rows))
    L.append("")
    low_corr = sorted(
        [lab for lab, c in cands.items() if len(c["factors"]) == 2 and c["mode"] == "min"],
        key=lambda lab: abs(corr.loc[cands[lab]["factors"][0], cands[lab]["factors"][1]]))[:1]
    if low_corr:
        lc = low_corr[0]
        f1, f2 = cands[lc]["factors"]
        L.append("> 维度池已天然跨维度；上表「因子相关」列为两因子仓位系数相关系数。"
                 f"池内最低关联的 `min` 组合为 `{lc}`（相关 {corr.loc[f1, f2]:+.2f}，ΔSharpe "
                 f"{_fmt(results[lc]['agg']['d_sharpe'], 3, True)}）；"
                 "所有前三组合的过拟合防线见 `research/05_causal_verify/_causal_verify.md`。")
    else:
        L.append("> 上表「因子相关」列为两因子仓位系数相关系数；"
                 "前三组合的过拟合防线见 `research/05_causal_verify/_causal_verify.md`。")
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
    n_eq = (len(list(itertools.combinations(pool, 2)))
            + len(list(itertools.combinations(pool, 3)))
            + len(list(itertools.combinations(pool, 4))) + 1)
    L.append(f"候选集 = {len(pool)} 个单因子 + {n_eq} 个等权组合；训练段筛选条件："
             "平均仓位 ≥20%、年化超额 >0，按训练段 ΔSharpe 取第一。测试段完全不参与选型。")
    L.append("")
    rows = []
    for name, d in wf.items():
        rows.append([name, d["train_start"] + "~" + d["train_end"], d["test_start"] + "~" + d["test_end"],
                     d["picked"], _fmt(d["test"]["d_sharpe"], 3, True),
                     _fmt(d["test"]["excess_cagr"], 2, True) + "pp",
                     _fmt(d["dev250"]["d_sharpe"], 3, True),
                     _fmt(d["full_best"]["d_sharpe"], 3, True)])
    L.append(_md_table(["样本", "训练段", "测试段", "训练段选中", "测试ΔSharpe", "测试超额",
                        "dev250测试ΔSharpe", "全样本最优测试ΔSharpe"], rows))
    L.append("")
    t_pick = float(np.mean([d["test"]["d_sharpe"] for d in wf.values()]))
    t_dev = float(np.mean([d["dev250"]["d_sharpe"] for d in wf.values()]))
    t_best = float(np.mean([d["full_best"]["d_sharpe"] for d in wf.values()]))
    ex_pick = float(np.mean([d["test"]["excess_cagr"] for d in wf.values()]))
    ex_dev = float(np.mean([d["dev250"]["excess_cagr"] for d in wf.values()]))
    L.append(f"三样本测试段平均：训练段选中组合 ΔSharpe {t_pick:+.3f} / 超额 {ex_pick:+.2f}pp；"
             f"`dev250` 单因子 ΔSharpe {t_dev:+.3f} / 超额 {ex_dev:+.2f}pp；"
             f"全样本最优（含选择偏差）{t_best:+.3f}。")
    L.append("")
    L.append("### 4.1 因果候选池 Top 10 配置")
    L.append("")
    L.append("以下配置全部由通过因果闸门（发布时滞 0 月、无非因果宏观派生）的因子构成，"
             "用于替代此前「剔除 `cpi_yoy` 的稳健性对照」。")
    L.append("")
    L.append(_md_table(
        ["配置", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11", "路径"],
        [[lab, _fmt(results[lab]["agg"]["d_sharpe"], 3, True),
          _fmt(results[lab]["agg"]["excess_cagr"], 2, True) + "pp",
          _fmt(results[lab]["agg"]["mdd_gain"], 2, True) + "pp",
          f"{results[lab]['agg']['exposure']*100:.0f}%",
          f"{results[lab]['agg']['n_valid']}/3", results[lab]["agg"]["paths"]]
         for lab in causal_top[:10]]))
    L += ["", "## 5. 结论与纪律", ""]
    b = results["dev250"]["agg"]
    best_lab, best_rec = top[0]["label"], top[0]
    L.append("1. **因果闸门与两层候选池**：`cpi_yoy` 与 `real_dy` 在发布时滞 +1 月对齐后，"
             "仍因年度胜率崩塌与传导机制缺失被排除；第 5 步候选池 = 全门槛 CORE（"
             + "、".join(f"`{f}`" for f in core)
             + "）∪ 各维度放宽门槛最优（"
             + ("、".join(f"`{f}`" for f in pool if f not in core) or "无新增")
             + "）；前三单因子仅记录供第 6 步使用。")
    L.append(f"2. **单因子锚定**：在统一共同窗下 `dev250`（T20 + aggr_deep）平均 ΔSharpe "
             f"{_fmt(b['d_sharpe'], 3, True)}、年化超额 {_fmt(b['excess_cagr'], 2, True)}pp、"
             f"仓位 {b['exposure']*100:.0f}%、§11 {b['n_valid']}/3。")
    L.append(f"3. **全样本最优组合**：`{best_lab}` 平均 ΔSharpe "
             f"{_fmt(best_rec['agg']['d_sharpe'], 3, True)}、年化超额 "
             f"{_fmt(best_rec['agg']['excess_cagr'], 2, True)}pp、回撤改善 "
             f"{_fmt(best_rec['agg']['mdd_gain'], 2, True)}pp、仓位 "
             f"{best_rec['agg']['exposure']*100:.0f}%、§11 {best_rec['agg']['n_valid']}/3；"
             f"相对锚定提升 ΔSharpe {_fmt(best_rec['agg']['d_sharpe'] - b['d_sharpe'], 3, True)}"
             "（含全样本选择偏差；因果池 Top 10 见 §4.1）。")
    both_win = t_pick > t_dev and ex_pick > ex_dev
    L.append(f"4. **样本外判定**：训练段选中组合的测试段平均 ΔSharpe 为 {t_pick:+.3f}"
             f"（{'高于' if t_pick > t_dev else '未超过'} `dev250` 的 {t_dev:+.3f}），"
             f"平均年化超额 {ex_pick:+.2f}pp"
             f"（{'高于' if ex_pick > ex_dev else '低于'} `dev250` 的 {ex_dev:+.2f}pp）；"
             f"全样本最优（含选择偏差）ΔSharpe {t_best:+.3f}，两者差距即多重比较的代价。"
             + ("虽在 70/30 切分上同时胜出夏普与超额，但须经 `causal_verify` 四道防线再判定；"
                if both_win else
                "尚无组合在 70/30 样本外同时胜出夏普与超额，")
             + "维持 `dev250` 锚定，不切换生产口径。")
    L.append("5. **纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    with open(PFT_JSON, encoding="utf-8") as fh:
        pft = json.load(fh)
    check_param_sync(pft)
    assert set(FAMILY_DIM) == set(PFT.FAMILY_ORDER), "维度映射与因子族清单不一致"
    screen, core, ext = screen_factors(pft)
    pool, dims = select_dimension_pool(screen, core)
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)

    # 换算公式键：由 rule.CALIB_BY_FACTOR[f] 反查 CALIBS 名称
    # dev250 为生产锚定对照，始终进温度面板但不进维度池搜索
    calc_keys = sorted(set(pool) | {"dev250"})
    calib_name = {id(v): k for k, v in R.CALIBS.items()}
    tmap = {f: PFT.temp_map(series[f], PFT.VARIANT_META[f]["sign"], f, res,
                            calib=calib_name[id(R.CALIB_BY_FACTOR[f])])
            for f in calc_keys}
    samples = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        panels = {f: pd.DataFrame({c: tmap[f][c] for c in codes}) for f in calc_keys}
        common = Rdf.dropna(how="any").index
        for f in calc_keys:
            common = common.intersection(panels[f].dropna(how="any").index)
        common = common.sort_values()
        samples[name] = dict(codes=codes, R=Rdf.loc[common],
                             T={f: panels[f].loc[common] for f in calc_keys},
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

    corr = corr_matrix(samples, calc_keys)
    cands, results = {}, {}

    def add(cand: dict):
        cands[cand["label"]] = cand
        results[cand["label"]] = evaluate(samples, cand["factors"],
                                          cand["weights"], cand["mode"])

    for f in pool:
        add(make_cand([f]))
    add(make_cand(["dev250"]))   # 生产锚定对照，不参与维度池组合搜索
    eq_cands = [make_cand(c) for c in itertools.combinations(pool, 2)]
    eq_cands += [make_cand(c) for c in itertools.combinations(pool, 3)]
    eq_cands += [make_cand(c) for c in itertools.combinations(pool, 4)]
    eq_cands += [make_cand(pool)]
    for c in eq_cands:
        add(c)
    for fs in itertools.combinations(pool, 2):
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
    top = [dict(label=lab, cand=cands[lab], agg=rec["agg"]) for lab, rec in ranked[:5]]
    causal_top = [lab for lab, _rec in ranked][:10]
    top_single = sorted(screen, key=lambda x: -x["d_sharpe"])[:3]

    # 样本外前推：候选集 = 单因子 + 等权组合（全部已过因果闸门）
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
        pc, bc = cands[picked], cands[top[0]["label"]]
        wf[name] = dict(
            train_start=str(tr["R"].index[0].date()), train_end=str(tr["R"].index[-1].date()),
            test_start=str(te["R"].index[0].date()), test_end=str(te["R"].index[-1].date()),
            picked=picked,
            test=eval_combo(te["R"], te["T"], te["codes"], pc["factors"], pc["weights"], pc["mode"]),
            dev250=eval_combo(te["R"], te["T"], te["codes"], ("dev250",),
                              {"dev250": 1.0}, "mean"),
            full_best=eval_combo(te["R"], te["T"], te["codes"],
                                 bc["factors"], bc["weights"], bc["mode"]))

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_combo_opt.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, screen, core, ext, pool, dims,
                              samples, corr, results, wf, top, causal_top, top_single, cands))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), screen=screen, core=core, ext=ext,
               candidate_pool=pool, dimension_pool=pool, dimension_select=dims,
               top_single=top_single,
               top_combo=[dict(label=x["label"], factors=list(x["cand"]["factors"]),
                               mode=x["cand"]["mode"], weights=dict(x["cand"]["weights"]),
                               agg=x["agg"]) for x in top[:3]],
               release_lag=PFT.RELEASE_LAG,
               causal_exclude=dict(families=sorted(CAUSAL_EXCLUDE_FAMILIES),
                                   keys=sorted(CAUSAL_EXCLUDE_KEYS)),
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               corr={f: {g: float(corr.loc[f, g]) for g in calc_keys} for f in calc_keys},
               results=results, top=top, causal_top=causal_top, walkforward=wf)
    with open(os.path.join(_HERE, "_combo_opt.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[combo_opt] 候选池={pool}（CORE={core} + 维度补充={[f for f in pool if f not in core]}；"
          f"EXT={ext}） · {len(results)} 个配置 × 3 样本")
    for i, (lab, rec) in enumerate(ranked[:8], 1):
        a = rec["agg"]
        print(f"  {i}. {lab:45s} dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"mdd={a['mdd_gain']:+.2f}pp exp={a['exposure']*100:.0f}% §11={a['n_valid']}/3")
    for name, d in wf.items():
        print(f"  WF {name[:6]}: picked={d['picked']} test dS={d['test']['d_sharpe']:+.3f} "
              f"vs dev250 {d['dev250']['d_sharpe']:+.3f}")


if __name__ == "__main__":
    main()
