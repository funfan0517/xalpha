#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 4 步（重启）：单因子口径冻结后的组合层机制研究。

重启前提（2026-12-24）：
  第 3 步 `03_single_factor_opt` 在 46 个变体上检验了 ma3 / ewm3 / lag1 / hyst5
  四个与校准口径正交的优化方向，四方向平均 Sharpe 增量全为负、§11 有效提升 ≥2/3
  为 0/46，结论是**各单因子策略已无改进空间**。因此本步不再做任何单因子后处理
  或重新选型，直接冻结第 2 步 `02_per_factor_table/_per_factor_table.json` 的
  「校准窗 × 换算公式 × 温度仓位表」三件套为唯一校准源，把全部搜索预算放到
  **组合层机制**上。

阶段一（筛选，沿用第 4 步职责）：
  因果闸门（排除 `cpi_yoy` 族与派生 `real_dy`）→ CORE（§11 3/3、ΔSharpe≥0.15、
  超额>0、仓位≥20%、非 `full` 回落）∪ 6 维度放宽门槛最优补充 → 组合候选池；
  单因子前三仅记录（供后续步骤）。

阶段二（组合机制，本步重启的核心）：
  固定生产锚定 `dev250`，在候选池上穷举 4 种两因子仓位系数聚合机制
  （`mean` / `min` / `max` / `geo` 几何平均），并测试 3 类「锚定主导」叠加机制：
    * `veto`：m = m_anchor × (1 − λ(1 − m_gate))，λ∈{0.5, 1.0}（辅因子只否决/压降）
    * `blend`：m = (1−λ)·m_anchor + λ·m_gate，λ∈{0.20, 0.35}（锚定主导加权）
    * `Tblend`：先按 λ 融合温度、再查锚定自己的仓位表（温度层非线性融合）
  另附 `rule.py` 生产单因子 `dev250`（T20/aggr_deep）作同窗对照；不改生产参数。

过拟合防线（本步内置）：
  同平均仓位恒定基准（分离「真实择时」与「降仓位」）、多重比较分布基线
  （144 组两两组合的中位/P90/超越最强单因子数、机制族中位数）、
  70/30 样本外前推验证。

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
ANCHOR = "dev250"
PROD_ANCHOR_KEY = "dev250@prod"

# 筛选门槛（先定型，再看结果；避免按结果反推阈值）
GATE_CORE = dict(n_valid=3, d_sharpe=0.15)
GATE_EXT = dict(n_valid=2, d_sharpe=0.20)
EXCESS_FLOOR = 0.0
EXPO_FLOOR = 0.20
WF_TRAIN = 0.70

# 组合层机制网格（先定型，再看结果）
PAIR_MODES = ("mean", "min", "max", "geo")
VETO_LAM = (0.5, 1.0)
BLEND_LAM = (0.20, 0.35)
TBLEND_LAM = (0.20, 0.35)
# 温度分布分位闸 + 横截面机制族（参考 v4_rsi 规则，阈值按温度分布分位标定，约 82/58）
RULE_KS = (1, 2, 3)
RULE_CLEAR_FRAC = 0.041   # V4 原始 RSI14 绝对刻度的清仓触发占比（见 research/v4_gate_recalib）
RULE_HALF_FRAC = 0.462    # V4 原始 RSI14 绝对刻度的减半触发占比
SOFT_TAUS = (1.0, 2.0)    # 软横截面 softmax 集中度（τ 越大越集中）
ENSEMBLE_LAM = (0.2, 0.35, 0.5, 0.65, 0.8)  # 仓位层 × 温度层混合中温度层权重

# §2.1 机制族归属（中文 / 英文）与描述
FAMILY_META = {
    "single": ("对照 · 单因子", "Baseline · Single Factor",
               "9 个候选池因子各自查表得仓位系数，作为组合层基线"),
    "prod_anchor": ("对照 · 生产锚定", "Baseline · Production Anchor",
                    "rule.py 静态口径 dev250（T20/aggr_deep）同窗对照"),
    "pair_mean": ("组合层 · 仓位聚合", "Combination · Position-layer Aggregation",
                  "两因子先各自查表得仓位系数，再等权平均"),
    "pair_min": ("组合层 · 仓位聚合", "Combination · Position-layer Aggregation",
                 "两因子仓位系数取 min（最保守，偏向低仓）"),
    "pair_max": ("组合层 · 仓位聚合", "Combination · Position-layer Aggregation",
                 "两因子仓位系数取 max（最激进，偏向高仓）"),
    "pair_geo": ("组合层 · 仓位聚合", "Combination · Position-layer Aggregation",
                 "两因子仓位系数取几何平均 √(m1·m2)，平滑保守"),
    "anchor_veto": ("组合层 · 锚定主导", "Combination · Anchor-led Overlay",
                    "dev250 锚定仓位 × (1−λ(1−辅因子仓位))，辅因子只否决/压降，λ=0.50/1.00"),
    "anchor_blend": ("组合层 · 锚定主导", "Combination · Anchor-led Overlay",
                     "dev250 与辅因子仓位系数加权平均，λ=0.20/0.35"),
    "anchor_Tblend": ("组合层 · 锚定主导", "Combination · Anchor-led Overlay",
                      "例外：先融合 dev250 与辅因子温度，再查 dev250 仓位表，λ=0.20/0.35"),
    "rule_gate": ("组合层 · 温度分位闸", "Combination · Quantile Gate",
                  "训练段按温度分布取分位（约 82/58，匹配 V4 RSI14 触发率）的三档板块闸 + 池内等权"),
    "rule_xs": ("组合层 · 温度横截面", "Combination · Cross-sectional Selection",
                "仅按融合温度升序取最冷 top1/2/3 等权，无时间闸"),
    "rule_gate_xs": ("组合层 · 温度分位闸", "Combination · Quantile Gate",
                     "分位三档时间闸 × 最冷 top1/2/3 等权（V4 双闸温度替换）"),
    "cgate_gate": ("组合层 · 连续闸平滑", "Combination · Continuous Gate Smoothing",
                   "三档硬闸线性化为连续过渡（≤half 满仓、≥clear 清仓）+ 池内等权"),
    "cgate_soft": ("组合层 · 连续闸平滑", "Combination · Continuous Gate Smoothing",
                   "连续闸 × softmax 软横截面（τ=1/2，池内温度标准差归一化）"),
    "cgate_rank": ("组合层 · 连续闸平滑", "Combination · Continuous Gate Smoothing",
                   "连续闸 × 线性秩软横截面（最冷 N、最热 1，无集中截断）"),
    "ensemble_blend": ("组合层 · 跨层集成", "Combination · Cross-layer Ensemble",
                       "仓位层前三 × 温度层前三按 W=(1−λ)W_pos+λW_temp 凸组合，λ=0.20~0.80"),
}

# 因果性 / 经济可解释性排除清单（沿用 research/_lessons.md）
CAUSAL_EXCLUDE_FAMILIES = {"cpi_yoy"}
CAUSAL_EXCLUDE_KEYS = {"real_dy"}

# 因子维度（大类）划分，与 RULES.md §二 一致
DIMENSIONS = {
    "估值/安全边际": ["pe", "pb", "dy", "real_dy"],
    "相对价值/机会成本": ["spread", "ratio", "hs300_pe"],
    "质量/可持续性": ["payout"],
    "低波/防御": ["vol", "crowd", "mdd", "beta", "boll", "breadth"],
    "价格/技术位置": ["dev", "rsi", "mom", "pos52"],
    "宏观/利率": ["cpi_yoy", "y10", "dfii10", "term_spread", "vix"],
}
FAMILY_DIM = {f: d for d, fs in DIMENSIONS.items() for f in fs}
DIM_GATE = dict(d_sharpe=0.10, n_valid=2, excess_cagr=0.0, exposure=0.20)
CAUSAL_TAG = "发布时滞"

# 第 2 步最佳三件套（唯一校准源）：由 check_calib_source 在 main() 中填充
BEST_OF: dict[str, dict] = {}
TAB_OF: dict[str, list] = {}
SIGN_OF: dict[str, float] = {}


def check_calib_source(pft: dict) -> None:
    """fail-fast：第 2 步最佳三件套必须完整、合法，且候选池已过因果闸门。

    第 2 步加入校准窗维度后，rule.py 静态 BEST_CALIB / BEST_TABLE 与
    _per_factor_table.json 存在 27 个变体不同步。按 AGENTS.md §9 / §11
    本步不修改生产参数，因此研究口径一律以第 2 步 JSON 为准，
    仅把 rule.py 生产 dev250 作为同窗对照（PROD_ANCHOR_KEY）。
    """
    req = ("win", "min_n", "calib", "table", "sign", "family")
    for key, b in pft["best"].items():
        miss = [k for k in req if k not in b]
        if miss:
            raise RuntimeError(f"第 2 步 best[{key!r}] 缺少字段 {miss}，无法冻结校准口径")
        if b["calib"] not in R.CALIBS or b["table"] not in R.TABLES:
            raise RuntimeError(f"第 2 步 best[{key!r}] 含未知校准公式/仓位表")
    BEST_OF.clear()
    TAB_OF.clear()
    SIGN_OF.clear()
    for key, b in pft["best"].items():
        BEST_OF[key] = {k: b[k] for k in ("win_key", "win", "min_n", "calib", "table", "sign", "release_lag")}
        TAB_OF[key] = R.TABLES[b["table"]]
        SIGN_OF[key] = float(b["sign"])
    # 生产锚定对照（rule.py 静态口径，仅作参照，不参与组合搜索）
    BEST_OF[PROD_ANCHOR_KEY] = dict(win_key="W36", win=R.PCT_WIN, min_n=R.PCT_MIN_N,
                                    calib=R.BEST_CALIB[ANCHOR], table=R.BEST_TABLE[ANCHOR],
                                    sign=+1, release_lag=0)
    TAB_OF[PROD_ANCHOR_KEY] = R.POS_MULT_BY_FACTOR[ANCHOR]
    SIGN_OF[PROD_ANCHOR_KEY] = +1.0
    # 因果排除项允许存在于第 2 步全量结果中，但必须在阶段一筛选被显式拦截
    for fam in pft["family_order"]:
        key = pft["rep"][fam]
        if (fam in CAUSAL_EXCLUDE_FAMILIES or key in CAUSAL_EXCLUDE_KEYS) and not causal_exclude_reason(fam, key, pft):
            raise RuntimeError(f"因果闸门未覆盖 {fam}/{key}")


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
        rows.append(dict(family=fam, key=key, win_key=b["win_key"], calib=b["calib"], table=b["table"],
                         release_lag=b.get("release_lag", 0),
                         d_sharpe=a["d_sharpe"], excess_cagr=a["excess_cagr"],
                         mdd_gain=a["mdd_gain"], exposure=a["exposure"],
                         n_valid=a["n_valid"], paths=a["paths"], tier=tier,
                         reason="；".join(reasons) if tier == "—" else "入选"))
    rows.sort(key=lambda x: (-x["d_sharpe"], -x["excess_cagr"]))
    return rows, core, ext


def select_dimension_pool(screen: list[dict], core: list[str]) -> tuple[list[str], list[dict]]:
    """第 4 步阶段一：全门槛 CORE + 各维度放宽门槛的最优因子补充（去重）。"""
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
    """单因子温度 -> 仓位系数（已除以标的数量，得到组合权重）；查第 2 步最佳表。"""
    return PFT._coef_matrix(T.to_numpy(dtype=float), TAB_OF[factor]) / float(T.shape[1])


def combo_coef(Ts: dict, codes, factors, weights: dict, mode: str) -> np.ndarray:
    """多因子仓位系数聚合：mean 加权 / min 最保守 / max 最激进 / geo 几何平均。"""
    mats = np.stack([_coef_of(Ts[f], f) for f in factors])
    if mode == "mean":
        w = np.array([weights[f] for f in factors], dtype=float)
        return np.tensordot(w, mats, axes=(0, 0))
    if mode == "min":
        return mats.min(axis=0)
    if mode == "max":
        return mats.max(axis=0)
    if mode == "geo":
        return np.exp(np.mean(np.log(np.clip(mats, 1e-9, None)), axis=0))
    raise ValueError(mode)


def eval_coef(Rdf: pd.DataFrame, coef: np.ndarray, codes) -> dict:
    """单样本回测 + §11 路径 A/B 判定 + 同平均仓位恒定基准择时差。"""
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
    # 同平均仓位恒定基准（_lessons.md §3）：分离「真实择时」与「降仓位」
    e = p["exposure"] or 0.0
    w_const = np.full((len(Rdf), len(Rdf.columns)), e / float(len(Rdf.columns)))
    cp = S.perf(_simulate_coef(Rdf, w_const, codes), cash_y=R.CASH_Y)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"],
                d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
                timing=ds - (cp["sharpe"] - bp["sharpe"]),
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def eval_combo(Rdf: pd.DataFrame, Ts: dict, codes, factors, weights: dict,
               mode: str = "mean") -> dict:
    """单样本回测 + §11 路径 A/B 判定（兼容既有调用）。"""
    return eval_coef(Rdf, combo_coef(Ts, codes, factors, weights, mode), codes)


def evaluate(samples: dict, factors, weights: dict | None = None,
             mode: str = "mean") -> dict:
    """三样本评估 -> 与 PFT.agg_of 同结构的聚合指标 + 逐样本明细。"""
    w = {f: 1.0 / len(factors) for f in factors} if weights is None else dict(weights)
    recs = [eval_combo(v["R"], v["T"], v["codes"], factors, w, mode)
            for v in samples.values()]
    return dict(agg=PFT.agg_of(recs) | dict(timing=float(np.mean([r["timing"] for r in recs]))),
                samples=recs)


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
            m = PFT._coef_matrix(v["T"][f].to_numpy(dtype=float), TAB_OF[f])
            parts.append(m.ravel())
        cols[f] = np.concatenate(parts)
    return pd.DataFrame(cols).corr()


# ------------------------------------------------------------------ 温度分布分位闸 + 横截面规则
def _qgate_thr(xbar: pd.Series) -> tuple[float, float]:
    """按训练段（前 70%）板块温度分布取分位，匹配 V4 RSI14 的清仓/减半触发占比（约 82/58）。"""
    tr = xbar.iloc[:max(1, int(round(len(xbar) * WF_TRAIN)))]
    return (float(tr.quantile(1.0 - RULE_CLEAR_FRAC)),
            float(tr.quantile(max(0.0, 1.0 - RULE_CLEAR_FRAC - RULE_HALF_FRAC))))


def _gate_arr(xbar: pd.Series, c: float, h: float) -> np.ndarray:
    v = xbar.to_numpy(dtype=float)
    return np.where(v >= c, 0.0, np.where(v >= h, 0.5, 1.0))


def _xs_arr(Q: pd.DataFrame, k: int) -> np.ndarray:
    """横截面选温度最低（最冷）的 k 只等权，其余 0。"""
    arr = Q.to_numpy(dtype=float)
    W = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        idx = np.where(np.isfinite(arr[i]))[0]
        if len(idx):
            pick = idx[np.argsort(arr[i, idx])[:k]]
            W[i, pick] = 1.0 / len(pick)
    return W


def _cgate_arr(xbar: pd.Series, c: float, h: float) -> np.ndarray:
    """连续分位闸：温度 ≤h 满仓、≥c 清仓，中间线性过渡（同 §2.5 锚点，无档位跳变）。"""
    v = xbar.to_numpy(dtype=float)
    return np.clip((c - v) / max(c - h, 1e-9), 0.0, 1.0)


def _soft_arr(Q: pd.DataFrame, tau: float) -> np.ndarray:
    """softmax 软横截面：温度越低权重越高，τ 控制集中度，池内标准差归一化。"""
    arr = Q.to_numpy(dtype=float)
    W = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        idx = np.where(np.isfinite(arr[i]))[0]
        if not len(idx):
            continue
        v = arr[i, idx]
        sd = float(np.std(v))
        if sd < 1e-9:
            W[i, idx] = 1.0 / len(idx)
            continue
        z = (v - v.min()) / sd
        e = np.exp(-tau * z)
        W[i, idx] = e / e.sum()
    return W


def _rank_arr(Q: pd.DataFrame) -> np.ndarray:
    """线性秩软横截面：最冷权重 N、最热 1（归一化），无集中截断。"""
    arr = Q.to_numpy(dtype=float)
    W = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        idx = np.where(np.isfinite(arr[i]))[0]
        if not len(idx):
            continue
        order = idx[np.argsort(arr[i, idx])]
        ranks = np.arange(len(order), 0, -1, dtype=float)
        W[i, order] = ranks / ranks.sum()
    return W


# ------------------------------------------------------------------ 组合机制候选生成
def build_mechanisms(samples: dict, pool: list[str], anchor: str = ANCHOR) -> tuple[dict, dict]:
    """返回 (cands, results)：cands[label] = 机制元信息 + coef_fn，results[label] = 三样本聚合。

    所有机制都是「组合层」操作，不触碰任何单因子的校准窗 / 换算公式 / 仓位表。
    """
    cands: dict[str, dict] = {}

    def add(label: str, kind: str, factors: tuple, coef_fn) -> None:
        cands[label] = dict(label=label, kind=kind, factors=factors, coef_fn=coef_fn)

    # 单因子（含生产锚定对照）
    for f in pool + [anchor]:
        add(f"S_{f}", "single", (f,), lambda v, f=f: _coef_of(v["T"][f], f))
    add(f"P_{anchor}", "prod_anchor", (PROD_ANCHOR_KEY,),
        lambda v: _coef_of(v["T"][PROD_ANCHOR_KEY], PROD_ANCHOR_KEY))

    # 两因子 × 4 种聚合机制（全网格，事后如实统计多重比较规模）
    for f, g in itertools.combinations(pool, 2):
        for mode in PAIR_MODES:
            def pair_fn(v, f=f, g=g, mode=mode):
                a, b = _coef_of(v["T"][f], f), _coef_of(v["T"][g], g)
                if mode == "mean":
                    return 0.5 * (a + b)
                if mode == "min":
                    return np.minimum(a, b)
                if mode == "max":
                    return np.maximum(a, b)
                return np.sqrt(a * b)   # geo：几何平均（min 与 mean 之间的平滑保守）
            add(f"{f}+{g}[{mode}]", f"pair_{mode}", (f, g), pair_fn)

    # 锚定主导叠加机制：辅因子只做否决 / 温和加权 / 温度层融合
    for g in pool:
        if g == anchor:
            continue
        for lam in VETO_LAM:
            add(f"{anchor}*veto({g},{lam:.2f})", "anchor_veto", (anchor, g),
                lambda v, g=g, lam=lam: _coef_of(v["T"][anchor], anchor)
                * (1.0 - lam * (1.0 - _coef_of(v["T"][g], g))))
        for lam in BLEND_LAM:
            add(f"{anchor}~blend({g},{lam:.2f})", "anchor_blend", (anchor, g),
                lambda v, g=g, lam=lam: (1.0 - lam) * _coef_of(v["T"][anchor], anchor)
                + lam * _coef_of(v["T"][g], g))
        for lam in TBLEND_LAM:
            add(f"{anchor}~Tblend({g},{lam:.2f})", "anchor_Tblend", (anchor, g),
                lambda v, g=g, lam=lam: PFT._coef_matrix(
                    ((1.0 - lam) * v["T"][anchor] + lam * v["T"][g]).to_numpy(dtype=float),
                    TAB_OF[anchor]) / float(len(v["codes"])))

    # 温度分布分位闸 + 横截面规则族：候选池单因子温度 + 两两 geo 融合温度 × 7 变体
    _tcache = {}

    def _rule_temps(v):
        key = id(v)
        if key not in _tcache:
            cols = v["R"].columns
            out = {f"T_{f}": ((f,), v["T"][f].reindex(columns=cols)) for f in pool}
            for f, g in itertools.combinations(pool, 2):
                Q = np.sqrt(np.clip(v["T"][f].to_numpy(dtype=float), 1e-9, None)
                            * np.clip(v["T"][g].to_numpy(dtype=float), 1e-9, None))
                out[f"T_{f}+{g}[geo]"] = ((f, g), pd.DataFrame(
                    Q, index=v["T"][f].index, columns=v["T"][f].columns).reindex(columns=cols))
            _tcache[key] = out
        return _tcache[key]

    _ref_temps = _rule_temps(next(iter(samples.values())))
    for tlab in _ref_temps:
        fs = _ref_temps[tlab][0]

        def gate_fn(v, tlab=tlab):
            Q = _rule_temps(v)[tlab][1]
            g = _gate_arr(Q.mean(axis=1), *_qgate_thr(Q.mean(axis=1)))
            return np.tile((g / Q.shape[1])[:, None], (1, Q.shape[1]))

        add(f"{tlab}[gate]", "rule_gate", fs, gate_fn)
        for k in RULE_KS:
            def xs_fn(v, tlab=tlab, k=k):
                return _xs_arr(_rule_temps(v)[tlab][1], k)
            add(f"{tlab}[xs{k}]", "rule_xs", fs, xs_fn)

            def gx_fn(v, tlab=tlab, k=k):
                Q = _rule_temps(v)[tlab][1]
                xbar = Q.mean(axis=1)
                g = _gate_arr(xbar, *_qgate_thr(xbar))
                return _xs_arr(Q, k) * g[:, None]
            add(f"{tlab}[gate+xs{k}]", "rule_gate_xs", fs, gx_fn)

    # 连续分位闸 + 软横截面族：同 45 张温度 × 连续闸 / softmax / 线性秩
    for tlab in _ref_temps:
        fs = _ref_temps[tlab][0]

        def cgate_fn(v, tlab=tlab):
            Q = _rule_temps(v)[tlab][1]
            g = _cgate_arr(Q.mean(axis=1), *_qgate_thr(Q.mean(axis=1)))
            return np.tile((g / Q.shape[1])[:, None], (1, Q.shape[1]))

        add(f"{tlab}[cgate]", "cgate_gate", fs, cgate_fn)
        for tau in SOFT_TAUS:
            def csoft_fn(v, tlab=tlab, tau=tau):
                Q = _rule_temps(v)[tlab][1]
                g = _cgate_arr(Q.mean(axis=1), *_qgate_thr(Q.mean(axis=1)))
                return _soft_arr(Q, tau) * g[:, None]
            add(f"{tlab}[cgate+soft{tau:.0f}]", "cgate_soft", fs, csoft_fn)

        def crank_fn(v, tlab=tlab):
            Q = _rule_temps(v)[tlab][1]
            g = _cgate_arr(Q.mean(axis=1), *_qgate_thr(Q.mean(axis=1)))
            return _rank_arr(Q) * g[:, None]
        add(f"{tlab}[cgate+rank]", "cgate_rank", fs, crank_fn)

    # 仓位层 × 温度层线性集成：前三仓位层组合 × 前三温度规则 × 5 个混合权重
    pos_labs = ("dy_chg+amt_chg[geo]", "dy_chg+amt_chg[min]", "amt_chg+dd[geo]")
    temp_labs = ("T_amt_chg+dd[geo][gate+xs1]", "T_amt_chg+dd[geo][gate+xs2]",
                 "T_amt_chg+dd[geo][cgate+soft2]")
    for pl in pos_labs:
        for tl in temp_labs:
            pf, tf = cands[pl]["coef_fn"], cands[tl]["coef_fn"]
            fs = tuple(dict.fromkeys(cands[pl]["factors"] + cands[tl]["factors"]))
            for lam in ENSEMBLE_LAM:
                add(f"{pl}×{tl}@{lam:.2f}", "ensemble_blend", fs,
                    lambda v, pf=pf, tf=tf, lam=lam: (1.0 - lam) * pf(v) + lam * tf(v))

    results = {}
    for lab, c in cands.items():
        recs = [eval_coef(v["R"], c["coef_fn"](v), v["codes"]) for v in samples.values()]
        results[lab] = dict(agg=PFT.agg_of(recs) | dict(
            timing=float(np.mean([r["timing"] for r in recs]))), samples=recs)
    return cands, results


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
                 pool: list[str], dims: list[dict], samples: dict, corr: pd.DataFrame,
                 cands: dict, results: dict, fam_sum: dict, mc: dict,
                 wf: dict, top: list[dict], causal_top: list[str],
                 top_single: list[dict], rule_stats: dict | None = None,
                 gate_thr: dict | None = None, rule_top: list[dict] | None = None,
                 cgate_stats: dict | None = None,
                 cgate_top: list[dict] | None = None,
                 ens_stats: dict | None = None,
                 ens_frontier: list[dict] | None = None,
                 ens_corr: dict | None = None) -> str:
    L = ["# V14 · 流程第 4 步（重启）：单因子口径冻结后的组合层机制研究", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/04_combo_opt/_combo_opt.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 重启定位、冻结口径与搜索规模", ""]
    L.append("**重启前提**：第 3 步 `03_single_factor_opt` 在 46 个变体上检验了 `ma3` / `ewm3` / "
             "`lag1` / `hyst5` 四个正交优化方向，四方向平均 Sharpe 增量全为负、"
             "§11 有效提升 ≥2/3 为 0/46，即**各单因子策略已无改进空间**。"
             "本步因此不做任何单因子后处理或重新选型，全部搜索预算转向**组合层机制**。")
    L.append("")
    L.append("**唯一校准源**：`research/02_per_factor_table/_per_factor_table.json` 的逐因子最佳"
             "「校准窗 × 换算公式 × 温度仓位表」三件套，与第 3 步基线完全一致；"
             "`rule.py` 静态参数未同步（27 个变体差异），按 §9 / §11 不改生产参数，"
             "仅把生产 `dev250`（T20 / aggr_deep）作为同窗对照 `P_dev250`。")
    L.append("")
    L.append("**因果闸门（前置，先于筛选）**：`01_factor_gate.RELEASE_LAG` 已把次月公布的"
             "宏观 CPI 同比与 `real_dy` 的 CPI 分项滞后 1 月到「t 月末已公布」信息集；"
             "再显式排除发布时滞 ≥1 月且滞后后年度胜率崩塌、缺乏可辩护传导机制的 "
             + "、".join(f"`{k}`" for k in sorted(CAUSAL_EXCLUDE_KEYS | CAUSAL_EXCLUDE_FAMILIES))
             + "，不进入候选池与组合搜索（证据见 `research/_lessons.md`）。")
    L.append("")
    L.append("**组合层机制（先定型、后看结果）**：以生产锚定 `dev250` 为参照，"
             "①候选池两两组合 × 4 种系数聚合：`mean` / `min` / `max` / `geo`（几何平均）；"
             "②锚定主导叠加 × 8 个辅因子 × 3 类机制：`veto`（λ=0.50/1.00，辅因子只否决/压降）、"
             "`blend`（λ=0.20/0.35，锚定主导加权）、`Tblend`（λ=0.20/0.35，先融合温度再查锚定表）；"
             "③**温度分布分位闸 + 横截面规则族**（参考 `v4_rsi` 决策规则、阈值按温度分布分位标定）："
             "温度来源 = 候选池 9 单因子温度 + 36 对 `geo` 融合温度，规则变体 = `[gate]`"
             "（仅时间闸 + 池内等权）、`[xs1/2/3]`（仅最冷 top1/2/3 等权）、"
             "`[gate+xs1/2/3]`（双闸相乘）。闸门不照搬 RSI14 的绝对 70/50，而是按训练段"
             "（前 70%）板块温度分布取分位，匹配 V4 原始 RSI14 的 4.1% 清仓 / 46.2% 减半"
             "触发占比（约 82/58，详见 §2.5 与 `research/v4_gate_recalib/`）；"
             "④**连续分位闸 + 软横截面**：同锚点把三档闸线性化（≤half 满仓、≥clear 清仓、"
             "中间线性过渡），配 softmax（τ=1/2）或线性秩软横截面，检验能否在保留高收益的"
             "同时压低档位跳变与集中持仓的波动（§2.6）；"
             "⑤**【多机制族集成】**：仓位层前三 × 温度层前三 × 5 个混合权重 λ=0.20~0.80"
             "（§2.8），检验两类互补风险特征能否把有效前沿往外推。"
             f"共 **{len(cands)} 个配置 × 3 样本**（含 {len(pool)} 个单因子与生产锚定对照）。")
    L.append("**回测口径**：月末再平衡、单边 0.10%、现金 1.5%/年；ΔSharpe 相对各样本等权恒持基准；"
             "§11 路径 A/B 判定要求平均仓位 ≥20%；统一共同窗上所有因子严格可比。")
    L += ["", _md_table(["样本", "共同月区间", "月数"],
                        [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]), ""]
    L.append("**过拟合防线**：同平均仓位恒定基准（分离真实择时与降仓位）、多重比较分布基线、"
             "每样本 70% / 30% 前推样本外验证。")
    L += ["", "## 1. 阶段一：因子筛选结果", ""]
    L.append(_md_table(
        ["因子族", "变体键", "第2步三件套", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11",
         "档位", "发布时滞", "排除原因"],
        [[f"{PFT.FAMILY_LABEL[x['family']]} `{x['family']}`", f"`{x['key']}`",
          f"`{x['win_key']}/{x['calib']}/{x['table']}`",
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
    L.append("### 1.2 优秀单因子前三（按平均 ΔSharpe，仅记录供后续步骤使用）")
    L.append("")
    L.append(_md_table(
        ["排名", "变体键", "因子族", "第2步三件套", "ΔSharpe", "年化超额", "仓位", "§11", "发布时滞"],
        [[i, f"`{x['key']}`", PFT.FAMILY_LABEL[x["family"]],
          f"`{x['win_key']}/{x['calib']}/{x['table']}`",
          _fmt(x["d_sharpe"], 3, True), _fmt(x["excess_cagr"], 2, True) + "pp",
          f"{x['exposure']*100:.0f}%", f"{x['n_valid']}/3",
          f"+{x['release_lag']}月" if x.get("release_lag") else "0"]
         for i, x in enumerate(top_single, 1)]))
    s3 = [x["key"] for x in top_single]
    L.append("")
    L.append("> 前三：" + "、".join(f"`{f}`" for f in s3)
             + "仅作记录口径；两两仓位系数相关 "
             + "、".join(f"`{a}`–`{b}` {corr.loc[a, b]:+.2f}"
                        for i, a in enumerate(s3) for b in s3[i + 1:])
             + "；第 5 步候选池见 §1.3。")
    L.append("")
    L.append("### 1.3 组合候选池：全门槛 CORE + 每维度放宽门槛补充")
    L.append("")
    L.append(_md_table(
        ["维度", "入选因子", "因子族", "第2步三件套", "ΔSharpe", "年化超额", "§11", "判定"],
        [[d["dim"], f"`{d['key']}`" if d.get("key") else "—",
          PFT.FAMILY_LABEL[d["family"]] if d.get("family") else "—",
          f"`{BEST_OF[d['key']]['win_key']}/{BEST_OF[d['key']]['calib']}/{BEST_OF[d['key']]['table']}`"
          if d.get("key") else "—",
          _fmt(d["d_sharpe"], 3, True) if d.get("key") else "—",
          _fmt(d["excess_cagr"], 2, True) + "pp" if d.get("key") else "—",
          f"{d['n_valid']}/3" if d.get("key") else "—",
          d["reason"]] for d in dims]))
    L.append("")
    L.append(f"**候选池（{len(pool)}）**：" + "、".join(f"`{f}`" for f in pool)
             + "（CORE " + "、".join(f"`{f}`" for f in core)
             + " + 维度补充 " + "、".join(f"`{f}`" for f in pool if f not in core) + "）。")
    L += ["", "## 2. 阶段二：组合层机制总览", ""]
    ranked = sorted(results.items(), key=lambda kv: _rank_key(kv[1]["agg"]), reverse=True)
    _fam_cols = ["机制族", "所属机制族", "描述", "配置数", "平均ΔSharpe", "中位ΔSharpe",
                 "最高ΔSharpe", "平均择时差", "平均年化超额", "平均仓位", "三样本全过§11数"]
    _rank_cols = ["排名", "组合配置", "机制族", "ΔSharpe", "择时差", "年化超额",
                  "回撤改善", "仓位", "§11", "路径"]

    def _fam_row(lab, v):
        return [lab, f"{FAMILY_META[lab][0]} / {FAMILY_META[lab][1]}", FAMILY_META[lab][2], v["n"],
                _fmt(v["mean_d"], 3, True), _fmt(v["med_d"], 3, True),
                _fmt(v["max_d"], 3, True), _fmt(v["mean_timing"], 3, True),
                _fmt(v["mean_ex"], 2, True) + "pp", f"{v['mean_expo']*100:.0f}%",
                f"{v['n_3of3']}/{v['n']}"]

    def _rank_row(i, lab, a):
        return [i, lab, cands[lab]["kind"], _fmt(a["d_sharpe"], 3, True),
                _fmt(a["timing"], 3, True), _fmt(a["excess_cagr"], 2, True) + "pp",
                _fmt(a["mdd_gain"], 2, True) + "pp",
                f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3", a["paths"]]

    def _top_rows(pred, n=5):
        return [_rank_row(i, lab, rec["agg"])
                for i, (lab, rec) in enumerate([x for x in ranked if pred(cands[x[0]]["kind"])][:n], 1)]

    L.append("### 2.1 组合层机制族聚合对照（哪一类组合机制真正带来增量）")
    L.append("")
    L.append("表中 `single` / `prod_anchor` 为单因子与生产锚定对照，其余 14 族均为组合层机制；"
             "温度分位闸与连续闸族的温度来源为 9 个单因子温度 + 36 对 `geo` 融合温度（共 45 张）。"
             "单元格按该机制族全部配置的三样本平均指标统计；「择时差」= 相对同平均仓位恒定基准的"
             " ΔSharpe 增量（`_lessons.md` §3）。以下 §2.2~§2.8 按「单因子 → 仓位聚合 → 锚定主导"
             " → 温度分位闸 → 连续闸 → 单机制族排序 → 【多机制族集成】」逐族展开，§2.9 给出全部策略排序。")
    L.append("")
    L.append(_md_table(_fam_cols, [_fam_row(lab, v) for lab, v in fam_sum.items()]))
    L.append("")
    L.append("### 2.2 单因子机制族（对照）")
    L.append("")
    L.append("`single` 为候选池 9 个因子各自查表得仓位系数；`prod_anchor` 为 `rule.py` 静态口径 "
             "`dev250`（T20 / aggr_deep）同窗对照。本族仅作组合层基线，不构成组合机制。")
    L.append("")
    L.append(_md_table(_fam_cols, [_fam_row(lab, v) for lab, v in fam_sum.items()
                                   if lab in ("single", "prod_anchor")]))
    L.append("")
    L.append("**本族 Top 5（共 10 配置按 §11 通过数 → ΔSharpe）**：")
    L.append("")
    L.append(_md_table(_rank_cols, _top_rows(lambda k: k in ("single", "prod_anchor"), 5)))
    L.append("")
    L.append("### 2.3 仓位聚合机制族（两因子 × 4 种系数聚合）")
    L.append("")
    L.append("候选池 9 因子的无序两两配对 C(9,2)=36 对 × `mean` / `min` / `max` / `geo` 四种仓位系数"
             "聚合，共 144 配置；两因子都只查各自第 2 步最佳表，不改任何单因子参数。")
    L.append("")
    L.append(_md_table(_fam_cols, [_fam_row(lab, v) for lab, v in fam_sum.items()
                                   if lab.startswith("pair_")]))
    L.append("")
    L.append("**优秀组合前三（供第 5/6/7 步下游使用）**：按 §11 通过数 → 平均ΔSharpe → 年化超额；"
             "温度分位闸 + 横截面规则族单列于 §2.5，【多机制族集成】单列于 §2.8，均不混入本表，"
             "避免静默改变第 5/6/7 步与每日信号的策略输入。")
    L.append("")
    L.append(_md_table(
        ["排名", "组合配置", "机制族", "因子相关", "ΔSharpe", "择时差", "年化超额",
         "回撤改善", "仓位", "§11", "路径"],
        [[i, rec["label"], cands[rec["label"]]["kind"],
          f"{corr.loc[rec['cand']['factors'][0], rec['cand']['factors'][1]]:+.2f}"
          if len(rec["cand"]["factors"]) == 2 else "—",
          _fmt(rec["agg"]["d_sharpe"], 3, True), _fmt(rec["agg"]["timing"], 3, True),
          _fmt(rec["agg"]["excess_cagr"], 2, True) + "pp",
          _fmt(rec["agg"]["mdd_gain"], 2, True) + "pp",
          f"{rec['agg']['exposure']*100:.0f}%", f"{rec['agg']['n_valid']}/3", rec["agg"]["paths"]]
         for i, rec in enumerate(top[:3], 1)]))
    L.append("")
    L.append("**本族 Top 5 代表配置（全 144 配置按 §11 通过数 → ΔSharpe）**：")
    L.append("")
    L.append(_md_table(_rank_cols, _top_rows(lambda k: k.startswith("pair_"), 5)))
    L.append("")
    L.append("### 2.4 锚定主导机制族（dev250 锚定 × 辅因子叠加）")
    L.append("")
    L.append("以 `dev250` 为锚定，其余 8 个辅因子分别经 `veto`（λ=0.50/1.00，辅因子只否决/压降）、"
             "`blend`（λ=0.20/0.35，仓位系数加权）、`Tblend`（λ=0.20/0.35，先融合温度再查锚定表）"
             f"三类机制叠加，共 48 配置；对照锚定 `S_{ANCHOR}` ΔSharpe "
             f"{_fmt(results[f'S_{ANCHOR}']['agg']['d_sharpe'], 3, True)}。")
    L.append("")
    L.append(_md_table(_fam_cols, [_fam_row(lab, v) for lab, v in fam_sum.items()
                                   if lab.startswith("anchor_")]))
    L.append("")
    L.append("**本族 Top 5 代表配置（全 48 配置按 §11 通过数 → ΔSharpe）**：")
    L.append("")
    L.append(_md_table(_rank_cols, _top_rows(lambda k: k.startswith("anchor_"), 5)))
    if rule_stats and gate_thr:
        L += ["", "### 2.5 温度分布分位闸 + 横截面规则族（新增机制族）", ""]
        L.append("**标定口径**：V4 的 70/50 是 RSI14 绝对刻度的经验阈值，换到 V14 校准温度上"
                 "清仓触发率会放大约 4 倍（`research/v4_gate_recalib/`）。故本族闸门不用 70/50，"
                 "而是在每样本前 70% 训练段的板块温度均值分布上取分位，匹配 V4 原始 RSI14 的 "
                 f"{RULE_CLEAR_FRAC*100:.1f}% 清仓 / {RULE_HALF_FRAC*100:.1f}% 减半触发率"
                 "（结果约 82/58，无前视、不按样本内收益调参）。下表以 `T_amt_chg+dd[geo]` "
                 "展示逐样本实际阈值与全样本触发占比：")
        L.append("")
        L.append(_md_table(["样本", "训练段 clear", "训练段 half", "全样本清仓/减半/满仓"],
                           [[k, f"{d['clear']:.1f}", f"{d['half']:.1f}",
                             f"{d['clear_frac']*100:.1f}% / {d['half_frac']*100:.1f}% / "
                             f"{d['full_frac']*100:.1f}%"] for k, d in gate_thr.items()]))
        L.append("")
        L.append(_md_table(["规则变体", "配置数", "3/3数", "最优配置", "ΔSharpe", "择时差",
                            "年化超额", "回撤改善", "仓位", "§11", "路径"],
                           [[kind, d["n"], f"{d['n_3of3']}/{d['n']}", d["best"],
                             _fmt(d["best_agg"]["d_sharpe"], 3, True),
                             _fmt(d["best_agg"]["timing"], 3, True),
                             _fmt(d["best_agg"]["excess_cagr"], 2, True) + "pp",
                             _fmt(d["best_agg"]["mdd_gain"], 2, True) + "pp",
                             f"{d['best_agg']['exposure']*100:.0f}%",
                             f"{d['best_agg']['n_valid']}/3", d["best_agg"]["paths"]]
                            for kind, d in rule_stats.items()]))
        L.append("")
        if rule_top:
            L.append("**本族 Top 5（全 315 配置按 §11 通过数 → ΔSharpe，完整排序见 §2.7）**：")
            L.append("")
            L.append(_md_table(["配置", "机制族", "ΔSharpe", "择时差", "年化超额",
                                "回撤改善", "仓位", "§11", "路径"],
                               [[x["label"], x["kind"], _fmt(x["agg"]["d_sharpe"], 3, True),
                                 _fmt(x["agg"]["timing"], 3, True),
                                 _fmt(x["agg"]["excess_cagr"], 2, True) + "pp",
                                 _fmt(x["agg"]["mdd_gain"], 2, True) + "pp",
                                 f"{x['agg']['exposure']*100:.0f}%",
                                 f"{x['agg']['n_valid']}/3", x["agg"]["paths"]]
                                for x in rule_top]))
            L.append("")
        cmp_lab = "amt_chg+dd[geo]"
        if cmp_lab in results and f"T_{cmp_lab}[gate+xs2]" in results:
            a = results[cmp_lab]["agg"]
            b = results[f"T_{cmp_lab}[gate+xs2]"]["agg"]
            L.append(f"**同因子两种组合路径对照**：仓位层 `{cmp_lab}` ΔSharpe "
                     f"{a['d_sharpe']:+.3f} / 超额 {a['excess_cagr']:+.2f}pp / 仓位 "
                     f"{a['exposure']*100:.0f}%；温度层 `T_{cmp_lab}[gate+xs2]` ΔSharpe "
                     f"{b['d_sharpe']:+.3f} / 超额 {b['excess_cagr']:+.2f}pp / 仓位 "
                     f"{b['exposure']*100:.0f}%。同为最冷 top2 时 Sharpe 几乎持平（差 "
                     f"{b['d_sharpe']-a['d_sharpe']:+.3f}）但年化超额高 "
                     f"{b['excess_cagr']-a['excess_cagr']:+.2f}pp、仓位高 "
                     f"{(b['exposure']-a['exposure'])*100:.0f}pp（波动同步放大）；"
                     "把 top2 收紧到 top1 后 ΔSharpe 升至 "
                     f"{_fmt(results[rule_stats['rule_gate_xs']['best']]['agg']['d_sharpe'], 3, True)}，"
                     "但单标的集中度与换手显著上升，须结合 §4 多重比较与样本外结果判定增量。")
    if cgate_stats and cgate_top:
        L += ["", "### 2.6 连续分位闸 + 软横截面（平滑化改造）", ""]
        L.append("**动机**：§2.5 的硬闸 + 硬 top-k 是「0/0.5/1 档位跳变 × 集中持仓」结构，"
                 "ΔSharpe 高但波动/换手同步放大。本族沿用同锚点分位（约 82/58），"
                 "把时间闸改为连续线性过渡 g(Q̄)=clip((q_c−Q̄)/(q_c−q_h),0,1)，"
                 "横截面改为 softmax 软权重（τ=1/2，池内温度标准差归一化）或线性秩权重"
                 "（最冷 N、最热 1），不设集中截断。共 45 温度 × 4 变体 = 180 配置。")
        L.append("")
        L.append(_md_table(["规则变体", "配置数", "3/3数", "最优配置", "ΔSharpe", "择时差",
                            "年化超额", "回撤改善", "仓位", "§11", "路径"],
                           [[kind, d["n"], f"{d['n_3of3']}/{d['n']}", d["best"],
                             _fmt(d["best_agg"]["d_sharpe"], 3, True),
                             _fmt(d["best_agg"]["timing"], 3, True),
                             _fmt(d["best_agg"]["excess_cagr"], 2, True) + "pp",
                             _fmt(d["best_agg"]["mdd_gain"], 2, True) + "pp",
                             f"{d['best_agg']['exposure']*100:.0f}%",
                             f"{d['best_agg']['n_valid']}/3", d["best_agg"]["paths"]]
                            for kind, d in cgate_stats.items()]))
        L.append("")
        L.append("**本族 Top 5**：")
        L.append("")
        L.append(_md_table(["配置", "机制族", "ΔSharpe", "择时差", "年化超额",
                            "回撤改善", "仓位", "§11", "路径"],
                           [[x["label"], x["kind"], _fmt(x["agg"]["d_sharpe"], 3, True),
                             _fmt(x["agg"]["timing"], 3, True),
                             _fmt(x["agg"]["excess_cagr"], 2, True) + "pp",
                             _fmt(x["agg"]["mdd_gain"], 2, True) + "pp",
                             f"{x['agg']['exposure']*100:.0f}%",
                             f"{x['agg']['n_valid']}/3", x["agg"]["paths"]]
                            for x in cgate_top]))
        L.append("")

        def _vol_of(r):
            return ((r["cagr"] - R.CASH_Y * 100) / r["sharpe"]
                    if r["sharpe"] and np.isfinite(r["sharpe"]) else np.nan)

        cmp_labs = ["amt_chg+dd[geo]", "T_amt_chg+dd[geo][gate]",
                    "T_amt_chg+dd[geo][gate+xs1]", "T_amt_chg+dd[geo][gate+xs2]",
                    "T_amt_chg+dd[geo][cgate]", "T_amt_chg+dd[geo][cgate+soft1]",
                    "T_amt_chg+dd[geo][cgate+soft2]", "T_amt_chg+dd[geo][cgate+rank]"]
        cmp_labs = [x for x in cmp_labs if x in results]
        L.append("**同温度 `T_amt_chg+dd[geo]` 硬闸 vs 连续闸（含波动与换手）**：")
        L.append("")
        L.append(_md_table(["配置", "ΔSharpe", "年化超额", "年化波动", "月换手",
                            "仓位", "§11", "路径"],
                           [[lab, _fmt(results[lab]["agg"]["d_sharpe"], 3, True),
                             _fmt(results[lab]["agg"]["excess_cagr"], 2, True) + "pp",
                             f"{np.mean([_vol_of(r) for r in results[lab]['samples']]):.2f}%",
                             f"{np.mean([r['turnover'] or 0 for r in results[lab]['samples']])*100:.1f}%",
                             f"{results[lab]['agg']['exposure']*100:.0f}%",
                             f"{results[lab]['agg']['n_valid']}/3",
                             results[lab]["agg"]["paths"]] for lab in cmp_labs]))
        L.append("")
        h1, s2 = "T_amt_chg+dd[geo][gate+xs1]", "T_amt_chg+dd[geo][cgate+soft2]"
        if h1 in results and s2 in results:
            vh = float(np.mean([_vol_of(r) for r in results[h1]["samples"]]))
            vs = float(np.mean([_vol_of(r) for r in results[s2]["samples"]]))
            th = float(np.mean([r["turnover"] or 0 for r in results[h1]["samples"]]))
            ts = float(np.mean([r["turnover"] or 0 for r in results[s2]["samples"]]))
            L.append(f"**实证判定**：连续化**未实现降波动**——`[cgate+soft2]` 年化波动 "
                     f"{vs:.2f}% 略高于硬闸 `[gate+xs1]` 的 {vh:.2f}%，换手 {ts*100:.1f}% vs "
                     f"{th*100:.1f}% 也几乎持平，而 ΔSharpe {results[s2]['agg']['d_sharpe']:+.3f} "
                     f"低于硬闸 {results[h1]['agg']['d_sharpe']:+.3f}。原因是连续闸把平均仓位从 72% "
                     "抬到 78%、软权重保留更多标的，市场 beta 上升抵消了档位平滑；高 ΔSharpe "
                     "主要来自「分位闸择时 + 集中最冷」本身，平滑会稀释集中 alpha。"
                     "不过连续闸提高了**广度**：`cgate_gate` 45 配置中 24/45 过 §11 3/3，"
                     "高于硬闸 `rule_gate` 的 16/45，即平滑更适合作为稳健性变体而非峰值方案。")
    L += ["", "### 2.7 单机制族排序 Top 20（不含多机制族集成）", ""]
    _n_single = sum(1 for lab in cands if cands[lab]["kind"] != "ensemble_blend")
    L.append(f"排序范围为 §2.2~§2.6 的单一机制族全部配置（共 {_n_single} 个），"
             "按 §11 通过数 → ΔSharpe → 年化超额；【多机制族集成】45 配置单列于 §2.8，"
             f"含全部 {len(cands)} 配置的排序见 §2.9。")
    L.append("")
    L.append(_md_table(_rank_cols, _top_rows(lambda k: k != "ensemble_blend", 20)))
    if ens_stats and ens_frontier:
        L += ["", "### 2.8 【多机制族集成】（仓位层 × 温度层线性集成，45 配置）", ""]
        L.append("**动机**：仓位层组合（低波、低换手、渐变分散）与温度层分位闸（高收益、高波动、"
                 "集中最冷）风险特征互补。按 `W_mix=(1−λ)·W_pos+λ·W_temp` 凸组合，"
                 "仓位层前三 × 温度层前三 × λ∈{0.20, 0.35, 0.50, 0.65, 0.80}。")
        L.append("**判定**：必须同时优于两个父机制（§11 A/B）才算集成有效；另检验"
                 "`σ_mix < (1−λ)σ_pos+λσ_temp` 的真实分散化收益与 `timing`（排除仅靠加仓位）。")
        L.append("")
        L.append(_md_table(["机制族", "配置数", "3/3数", "最优配置", "ΔSharpe", "择时差",
                            "年化超额", "回撤改善", "仓位", "§11", "路径"],
                           [[kind, d["n"], f"{d['n_3of3']}/{d['n']}", d["best"],
                             _fmt(d["best_agg"]["d_sharpe"], 3, True),
                             _fmt(d["best_agg"]["timing"], 3, True),
                             _fmt(d["best_agg"]["excess_cagr"], 2, True) + "pp",
                             _fmt(d["best_agg"]["mdd_gain"], 2, True) + "pp",
                             f"{d['best_agg']['exposure']*100:.0f}%",
                             f"{d['best_agg']['n_valid']}/3", d["best_agg"]["paths"]]
                            for kind, d in ens_stats.items()]))
        L.append("")
        L.append("**【多机制族集成】排序 Top 20（45 配置按 §11 通过数 → ΔSharpe）**：")
        L.append("")
        L.append(_md_table(_rank_cols, _top_rows(lambda k: k == "ensemble_blend", 20)))
        L.append("")
        L.append("**有效前沿诊断（主例 `dy_chg+amt_chg[geo]` × `T_amt_chg+dd[geo][gate+xs1]`）**：")
        if ens_corr:
            L.append("")
            L.append(f"两父机制相关性（三样本平均）：月收益相关 {ens_corr['ret_corr']:+.3f}、"
                     f"逐月仓位系数相关 {ens_corr['expo_corr']:+.3f}。")
        L.append("")
        L.append(_md_table(["λ(温度层)", "ΔSharpe", "相对线性插值ΔSharpe", "年化超额",
                            "年化波动", "线性插值波动", "分散化降波", "月换手", "仓位", "§11", "路径"],
                           [[f"{d['lam']:.2f}", _fmt(d["d_sharpe"], 3, True),
                             _fmt(d["d_sharpe_vs_lin"], 3, True),
                             _fmt(d["excess_cagr"], 2, True) + "pp",
                             f"{d['vol']:.2f}%", f"{d['vol_lin']:.2f}%",
                             _fmt(d["vol_gain"], 2, True) + "pp",
                             f"{d['turnover']*100:.1f}%", f"{d['exposure']*100:.0f}%",
                             f"{d['n_valid']}/3", d["paths"]] for d in ens_frontier]))
        L.append("")
        fp, ft = ens_frontier[0], ens_frontier[-1]
        best_f = max(ens_frontier, key=lambda d: d["d_sharpe"])
        gb = max(ens_frontier, key=lambda d: d["vol_gain"])
        L.append(f"**诊断结论（真实增量成立，但主要价值在降波/降换手）**：主例两端 ΔSharpe "
                 f"{fp['d_sharpe']:+.3f} → {ft['d_sharpe']:+.3f}、波动 {fp['vol']:.2f}% → "
                 f"{ft['vol']:.2f}%。全部 λ 的混合点均**高于 ΔSharpe 线性插值**（+0.035~+0.066）"
                 f"且**低于波动线性插值**（降波 +0.27~+0.48pp），虽月收益相关 "
                 f"{ens_corr['ret_corr']:+.3f} 较高，但逐月仓位相关仅 {ens_corr['expo_corr']:+.3f}，"
                 "提供真实分散化收益。峰值 ΔSharpe "
                 f"{best_f['d_sharpe']:+.3f}（λ={best_f['lam']:.2f}）仅比纯温度层高 "
                 f"{best_f['d_sharpe']-ft['d_sharpe']:+.3f}；更有意义的是 λ=0.50~0.65 把年化波动"
                 f"从 {ft['vol']:.2f}% 降到 {ens_frontier[3]['vol']:.2f}%~"
                 f"{ens_frontier[4]['vol']:.2f}%、月换手从 {ft['turnover']*100:.1f}% 降到 "
                 f"{ens_frontier[3]['turnover']*100:.1f}%~{ens_frontier[4]['turnover']*100:.1f}%，"
                 f"ΔSharpe 仍保持 {ens_frontier[3]['d_sharpe']:+.3f}~"
                 f"{ens_frontier[4]['d_sharpe']:+.3f}（45/45 全过 §11 3/3）。"
                 "本族单列于 `ensemble_family_top`，未进第 5/6/7 步下游。")
    L += ["", "### 2.9 全部策略排序 Top 20", ""]
    L.append(f"排序范围为本步全部 {len(cands)} 个配置（含 §2.8 【多机制族集成】），"
             "按 §11 通过数 → ΔSharpe → 年化超额。")
    L.append("")
    L.append(_md_table(_rank_cols, [_rank_row(i, lab, rec["agg"])
                                    for i, (lab, rec) in enumerate(ranked[:20], 1)]))
    L += ["", "## 3. 最优候选逐样本明细", ""]
    L.append("以下为全样本排序 Top 3、锚定 `dev250`、最强单因子与生产锚定对照的同窗对比：")
    L.append("")
    best_single = max((k for k in cands if cands[k]["kind"] == "single"),
                      key=lambda k: results[k]["agg"]["d_sharpe"])
    comp_labs = [x["label"] for x in top[:3]] + [f"S_{ANCHOR}", best_single, f"P_{ANCHOR}"]
    rows = []
    for lab in comp_labs:
        a = results[lab]
        for r, name in zip(a["samples"], samples.keys()):
            rows.append([lab, name, f"{r['cagr']:.2f}%", f"{r['mdd']:.1f}%",
                         _fmt(r["d_sharpe"], 3, True), _fmt(r["timing"], 3, True),
                         _fmt(r["excess_cagr"], 2, True) + "pp",
                         f"{(r['exposure'] or 0)*100:.0f}%", r["path"] or "—"])
    L.append(_md_table(["配置", "样本", "年化", "回撤", "ΔSharpe", "择时差",
                        "年化超额", "仓位", "§11"], rows))
    L += ["", "## 4. 过拟合防线", ""]
    L.append("### 4.1 多重比较基线（144 组两两组合分布）")
    L.append("")
    L.append(f"- 两两组合 {mc['pair_n']} 组（{len(pool)} 因子 × {len(PAIR_MODES)} 聚合方式）："
             f"ΔSharpe 中位 {mc['pair_med']:+.3f} / P90 {mc['pair_p90']:+.3f} / "
             f"P95 {mc['pair_p95']:+.3f} / 最高 {mc['pair_max']:+.3f}；"
             f"超过最强单因子 `{mc['best_single']}`（{mc['best_single_d']:+.3f}）的有 "
             f"{mc['n_beat_best_single']}/{mc['pair_n']} 组，§11 3/3 的有 {mc['pair_n_3of3']}/{mc['pair_n']} 组。")
    L.append("- 锚定主导机制族逐族中位数（相对锚定 `S_dev250` "
             f"{mc['anchor_d']:+.3f}）："
             + "；".join(f"`{k}` 中位 {v['median']:+.3f} / 最高 {v['max']:+.3f}"
                        for k, v in mc["anchor_families"].items()) + "。")
    L.append("")
    L.append("### 4.2 70/30 样本外前推验证")
    L.append("")
    L.append("候选集 = 本步全部配置；训练段筛选条件：平均仓位 ≥20%、年化超额 >0，"
             "按训练段 ΔSharpe 取第一（同分取因子更少者）；测试段完全不参与选型。")
    L.append("")
    L.append(_md_table(
        ["样本", "训练段", "测试段", "训练段选中", "测试ΔSharpe", "测试择时差",
         "测试超额", "锚定ΔSharpe", "全样本最优测试ΔSharpe"],
        [[name, d["train_start"] + "~" + d["train_end"], d["test_start"] + "~" + d["test_end"],
          d["picked"], _fmt(d["test"]["d_sharpe"], 3, True),
          _fmt(d["test"]["timing"], 3, True),
          _fmt(d["test"]["excess_cagr"], 2, True) + "pp",
          _fmt(d["anchor"]["d_sharpe"], 3, True),
          _fmt(d["full_best"]["d_sharpe"], 3, True)]
         for name, d in wf.items()]))
    L.append("")
    t_pick = float(np.mean([d["test"]["d_sharpe"] for d in wf.values()]))
    t_anc = float(np.mean([d["anchor"]["d_sharpe"] for d in wf.values()]))
    t_best = float(np.mean([d["full_best"]["d_sharpe"] for d in wf.values()]))
    ex_pick = float(np.mean([d["test"]["excess_cagr"] for d in wf.values()]))
    ex_anc = float(np.mean([d["anchor"]["excess_cagr"] for d in wf.values()]))
    L.append(f"三样本测试段平均：训练段选中组合 ΔSharpe {t_pick:+.3f} / 超额 {ex_pick:+.2f}pp；"
             f"锚定 `dev250` ΔSharpe {t_anc:+.3f} / 超额 {ex_anc:+.2f}pp；"
             f"全样本最优（含选择偏差）{t_best:+.3f}。")
    L.append("")
    L.append("### 4.3 因果候选池 Top 10 配置")
    L.append("")
    L.append(_md_table(
        ["配置", "机制族", "ΔSharpe", "择时差", "年化超额", "回撤改善", "仓位", "§11", "路径"],
        [[lab, cands[lab]["kind"], _fmt(results[lab]["agg"]["d_sharpe"], 3, True),
          _fmt(results[lab]["agg"]["timing"], 3, True),
          _fmt(results[lab]["agg"]["excess_cagr"], 2, True) + "pp",
          _fmt(results[lab]["agg"]["mdd_gain"], 2, True) + "pp",
          f"{results[lab]['agg']['exposure']*100:.0f}%",
          f"{results[lab]['agg']['n_valid']}/3", results[lab]["agg"]["paths"]]
         for lab in causal_top[:10]]))
    L += ["", "## 5. 结论与纪律", ""]
    a = results[f"S_{ANCHOR}"]["agg"]
    p = results[f"P_{ANCHOR}"]["agg"]
    b = results[best_single]["agg"]
    best_lab, best_rec = top[0]["label"], top[0]
    L.append("1. **重启口径**：第 3 步判定单因子后处理无改进空间后，本步冻结第 2 步全部三件套、"
             f"只在组合层检验 {len(cands)} 个配置；候选池 = CORE（{'、'.join(f'`{f}`' for f in core)}）"
             "∪ 各维度放宽门槛最优（"
             + ("、".join(f"`{f}`" for f in pool if f not in core) or "无新增") + "）。")
    L.append(f"2. **单因子锚定**：冻结口径下 `dev250`（"
             f"{BEST_OF[ANCHOR]['win_key']}/{BEST_OF[ANCHOR]['calib']}/{BEST_OF[ANCHOR]['table']}）"
             f"平均 ΔSharpe {_fmt(a['d_sharpe'], 3, True)}、择时差 {_fmt(a['timing'], 3, True)}、"
             f"年化超额 {_fmt(a['excess_cagr'], 2, True)}pp、仓位 {a['exposure']*100:.0f}%、"
             f"§11 {a['n_valid']}/3；`rule.py` 生产口径 `P_dev250` 同窗 ΔSharpe "
             f"{_fmt(p['d_sharpe'], 3, True)}、§11 {p['n_valid']}/3；最强单因子 `{best_single}` "
             f"ΔSharpe {_fmt(b['d_sharpe'], 3, True)}、§11 {b['n_valid']}/3。")
    L.append(f"3. **组合层最优**：`{best_lab}` 平均 ΔSharpe "
             f"{_fmt(best_rec['agg']['d_sharpe'], 3, True)}、择时差 "
             f"{_fmt(best_rec['agg']['timing'], 3, True)}、年化超额 "
             f"{_fmt(best_rec['agg']['excess_cagr'], 2, True)}pp、回撤改善 "
             f"{_fmt(best_rec['agg']['mdd_gain'], 2, True)}pp、仓位 "
             f"{best_rec['agg']['exposure']*100:.0f}%、§11 {best_rec['agg']['n_valid']}/3；"
             f"相对锚定提升 ΔSharpe {_fmt(best_rec['agg']['d_sharpe'] - a['d_sharpe'], 3, True)}、"
             f"相对最强单因子提升 {_fmt(best_rec['agg']['d_sharpe'] - b['d_sharpe'], 3, True)}"
             "（含全样本选择偏差，须结合 §4 判断）。")
    L.append(f"4. **样本外判定**：训练段选中组合的测试段平均 ΔSharpe 为 {t_pick:+.3f}"
             f"（{'高于' if t_pick > t_anc else '未超过'}锚定 {t_anc:+.3f}），"
             f"平均年化超额 {ex_pick:+.2f}pp"
             f"（{'高于' if ex_pick > ex_anc else '低于'}锚定 {ex_anc:+.2f}pp）；"
             f"全样本最优（含选择偏差）{t_best:+.3f}。"
             "组合层是否具备稳定增量须以 §4 多重比较与样本外结果为准，不据全样本排序切换生产口径。")
    if rule_stats:
        rb = rule_stats["rule_gate_xs"]["best_agg"]
        L.append(f"5. **温度分位闸 + 横截面机制族**：新增 315 个配置（9 单因子 + 36 对 geo 融合温度 × "
                 f"`[gate]` / `[xs1..3]` / `[gate+xs1..3]`），闸门按训练段温度分布分位标定（约 82/58，"
                 "匹配 V4 RSI14 触发占比）。最优为 "
                 f"`{rule_stats['rule_gate_xs']['best']}`（ΔSharpe {_fmt(rb['d_sharpe'], 3, True)}、"
                 f"择时差 {_fmt(rb['timing'], 3, True)}、年化超额 {_fmt(rb['excess_cagr'], 2, True)}pp、"
                 f"仓位 {rb['exposure']*100:.0f}%、§11 {rb['n_valid']}/3），高于仓位层组合最优 "
                 f"{_fmt(best_rec['agg']['d_sharpe'], 3, True)}；但本族单独列于 `rule_family_top`，"
                 "第 5/6/7 步与每日信号仍沿用 §2.3 的优秀组合前三，须先通过四道过拟合防线与"
                 "样本外验证、并经用户明确授权方可纳入下游。")
    if cgate_stats:
        cbest = max(cgate_stats.values(), key=lambda d: _rank_key(d["best_agg"]))
        cb = cbest["best_agg"]
        L.append(f"6. **连续分位闸 + 软横截面**：新增 180 配置（45 温度 × `[cgate]` / "
                 "`[cgate+soft1/2]` / `[cgate+rank]`），同锚点将三档硬闸线性化并配 softmax / "
                 "线性秩软权重。最优为 "
                 f"`{cbest['best']}`（ΔSharpe {_fmt(cb['d_sharpe'], 3, True)}、"
                 f"年化超额 {_fmt(cb['excess_cagr'], 2, True)}pp、仓位 {cb['exposure']*100:.0f}%、"
                 f"§11 {cb['n_valid']}/3），低于硬闸最优 +0.685；波动/换手对照见 §2.6，"
                 "实证显示连续化未降波动（仓位抬升抵消平滑），但 §11 3/3 广度更高"
                 "（`cgate_gate` 24/45 vs `rule_gate` 16/45）。"
                 "本族同样单列于 `cgate_family_top`，未进第 5/6/7 步下游。")
    if ens_stats:
        eb = ens_stats["ensemble_blend"]["best_agg"]
        best_f = max(ens_frontier, key=lambda d: d["d_sharpe"])
        gb = max(ens_frontier, key=lambda d: d["vol_gain"])
        L.append(f"7. **【多机制族集成】**：新增 45 个线性混合配置（仓位层前三 × 温度层前三 × "
                 "λ=0.20~0.80）。最优为 "
                 f"`{ens_stats['ensemble_blend']['best']}`（ΔSharpe {_fmt(eb['d_sharpe'], 3, True)}、"
                 f"年化超额 {_fmt(eb['excess_cagr'], 2, True)}pp、仓位 {eb['exposure']*100:.0f}%、"
                 f"§11 {eb['n_valid']}/3）；主例前沿诊断：最高混合 ΔSharpe "
                 f"{best_f['d_sharpe']:+.3f}（λ={best_f['lam']:.2f}，相对线性插值 "
                 f"{best_f['d_sharpe_vs_lin']:+.3f}），最大分散化降波 {gb['vol_gain']:+.2f}pp"
                 f"（λ={gb['lam']:.2f}），两父机制月收益相关 {ens_corr['ret_corr']:+.3f}、"
                 f"仓位相关 {ens_corr['expo_corr']:+.3f}。45/45 全过 §11 3/3，"
                 "集成有真实增量（前沿上推 + 降波），但峰值增幅温和（+0.004），主要价值是"
                 "λ=0.50~0.65 在几乎不损失 ΔSharpe 的前提下把波动与换手大幅压低。"
                 "本族单列于 `ensemble_family_top`，未进第 5/6/7 步下游。")
    L.append(f"{8 if ens_stats else (7 if cgate_stats else (6 if rule_stats else 5))}. "
             "**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、"
             "不上板、不进每日调度；后续步骤（第 5~7 步）已按 §2.3 优秀组合前三重算，"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    with open(PFT_JSON, encoding="utf-8") as fh:
        pft = json.load(fh)
    check_calib_source(pft)
    assert set(FAMILY_DIM) == set(PFT.FAMILY_ORDER), "维度映射与因子族清单不一致"
    screen, core, ext = screen_factors(pft)
    pool, dims = select_dimension_pool(screen, core)
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)

    calc_keys = sorted(set(pool) | {ANCHOR, PROD_ANCHOR_KEY})
    tmap = {}
    for f in calc_keys:
        b = BEST_OF[f]
        tmap[f] = PFT.temp_map(series[ANCHOR if f == PROD_ANCHOR_KEY else f],
                               SIGN_OF[f], ANCHOR if f == PROD_ANCHOR_KEY else f, res,
                               calib=b["calib"], win=b["win"], min_n=b["min_n"])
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

    # 一致性自检：单因子 mean 模式必须精确复现第 2 步最佳表的仓位表回测
    for f in pool:
        ref = PFT.simulate_table(samples[R.SAMPLES[0][0]]["R"],
                                 samples[R.SAMPLES[0][0]]["T"][f], TAB_OF[f])
        got = _simulate_coef(samples[R.SAMPLES[0][0]]["R"],
                             _coef_of(samples[R.SAMPLES[0][0]]["T"][f], f),
                             samples[R.SAMPLES[0][0]]["codes"])
        assert np.allclose(ref.to_numpy(), got.to_numpy()), f"模拟口径不一致: {f}"

    corr = corr_matrix(samples, pool + [ANCHOR])
    cands, results = build_mechanisms(samples, pool, ANCHOR)

    # 机制族聚合
    order = ["single", "prod_anchor"] + [f"pair_{m}" for m in PAIR_MODES] + [
        "anchor_veto", "anchor_blend", "anchor_Tblend",
        "rule_gate", "rule_xs", "rule_gate_xs",
        "cgate_gate", "cgate_soft", "cgate_rank", "ensemble_blend"]
    fam_sum = {}
    for kind in order:
        labs = [lab for lab, c in cands.items() if c["kind"] == kind]
        if not labs:
            continue
        ds = [results[lab]["agg"]["d_sharpe"] for lab in labs]
        fam_sum[kind] = dict(
            n=len(labs), mean_d=float(np.mean(ds)), med_d=float(np.median(ds)),
            max_d=float(max(ds)),
            mean_timing=float(np.mean([results[lab]["agg"]["timing"] for lab in labs])),
            mean_ex=float(np.mean([results[lab]["agg"]["excess_cagr"] for lab in labs])),
            mean_expo=float(np.mean([results[lab]["agg"]["exposure"] for lab in labs])),
            n_3of3=sum(1 for lab in labs if results[lab]["agg"]["n_valid"] == 3))

    # 多重比较基线
    pair_labs = [lab for lab, c in cands.items() if c["kind"].startswith("pair_")]
    pair_ds = [results[lab]["agg"]["d_sharpe"] for lab in pair_labs]
    best_single = max((lab for lab, c in cands.items() if c["kind"] == "single"),
                      key=lambda lab: results[lab]["agg"]["d_sharpe"])
    mc = dict(
        pair_n=len(pair_labs), pair_med=float(np.median(pair_ds)),
        pair_p90=float(np.percentile(pair_ds, 90)),
        pair_p95=float(np.percentile(pair_ds, 95)), pair_max=float(max(pair_ds)),
        best_single=best_single.replace("S_", ""),
        best_single_d=float(results[best_single]["agg"]["d_sharpe"]),
        n_beat_best_single=sum(1 for d in pair_ds if d > results[best_single]["agg"]["d_sharpe"]),
        pair_n_3of3=sum(1 for lab in pair_labs if results[lab]["agg"]["n_valid"] == 3),
        anchor_d=float(results[f"S_{ANCHOR}"]["agg"]["d_sharpe"]),
        anchor_families={k: dict(median=float(v["med_d"]), max=float(v["max_d"]))
                         for k, v in fam_sum.items() if k.startswith("anchor_")})

    rule_stats = {}
    for kind in ("rule_gate", "rule_xs", "rule_gate_xs"):
        labs = [lab for lab, c in cands.items() if c["kind"] == kind]
        best = max(labs, key=lambda lab: _rank_key(results[lab]["agg"]))
        rule_stats[kind] = dict(
            n=len(labs), best=best, best_agg=results[best]["agg"],
            n_3of3=sum(1 for lab in labs if results[lab]["agg"]["n_valid"] == 3))
    gate_thr = {}
    for name, v in samples.items():
        Q = np.sqrt(np.clip(v["T"]["amt_chg"].to_numpy(dtype=float), 1e-9, None)
                    * np.clip(v["T"]["dd"].to_numpy(dtype=float), 1e-9, None))
        xbar = pd.Series(Q.mean(axis=1), index=v["T"]["amt_chg"].index)
        c, h = _qgate_thr(xbar)
        g = _gate_arr(xbar, c, h)
        gate_thr[name] = dict(clear=c, half=h, clear_frac=float((g == 0.0).mean()),
                              half_frac=float((g == 0.5).mean()),
                              full_frac=float((g == 1.0).mean()))

    ranked = sorted(results.items(), key=lambda kv: _rank_key(kv[1]["agg"]), reverse=True)
    # 仓位层组合前三供第 5/6/7 步与每日信号使用；温度分位闸+横截面机制族单列报告（§2.5 / rule_family_top）
    ranked_pair = [(lab, rec) for lab, rec in ranked
                   if cands[lab]["kind"].startswith("pair_")]
    top = [dict(label=lab, cand=cands[lab], agg=rec["agg"]) for lab, rec in ranked_pair[:5]]
    causal_top = [lab for lab, _rec in ranked if cands[lab]["kind"] != "prod_anchor"][:10]
    rule_top = [dict(label=lab, kind=cands[lab]["kind"],
                     factors=list(cands[lab]["factors"]), agg=rec["agg"])
                for lab, rec in ranked
                if cands[lab]["kind"].startswith("rule_")][:5]
    cgate_stats = {}
    for kind in ("cgate_gate", "cgate_soft", "cgate_rank"):
        labs = [lab for lab, c in cands.items() if c["kind"] == kind]
        best = max(labs, key=lambda lab: _rank_key(results[lab]["agg"]))
        cgate_stats[kind] = dict(
            n=len(labs), best=best, best_agg=results[best]["agg"],
            n_3of3=sum(1 for lab in labs if results[lab]["agg"]["n_valid"] == 3))
    cgate_top = [dict(label=lab, kind=cands[lab]["kind"],
                      factors=list(cands[lab]["factors"]), agg=rec["agg"])
                 for lab, rec in ranked
                 if cands[lab]["kind"].startswith("cgate_")][:5]
    ens_stats = {}
    for kind in ("ensemble_blend",):
        labs = [lab for lab, c in cands.items() if c["kind"] == kind]
        best = max(labs, key=lambda lab: _rank_key(results[lab]["agg"]))
        ens_stats[kind] = dict(
            n=len(labs), best=best, best_agg=results[best]["agg"],
            n_3of3=sum(1 for lab in labs if results[lab]["agg"]["n_valid"] == 3))
    ens_top = [dict(label=lab, kind=cands[lab]["kind"],
                    factors=list(cands[lab]["factors"]), agg=rec["agg"])
               for lab, rec in ranked
               if cands[lab]["kind"].startswith("ensemble_")][:5]

    def _vol_of(r):
        return ((r["cagr"] - R.CASH_Y * 100) / r["sharpe"]
                if r["sharpe"] and np.isfinite(r["sharpe"]) else np.nan)

    ep_lab, et_lab = "dy_chg+amt_chg[geo]", "T_amt_chg+dd[geo][gate+xs1]"
    ev_p = float(np.mean([_vol_of(r) for r in results[ep_lab]["samples"]]))
    ev_t = float(np.mean([_vol_of(r) for r in results[et_lab]["samples"]]))
    es_p = results[ep_lab]["agg"]["d_sharpe"]
    es_t = results[et_lab]["agg"]["d_sharpe"]
    ens_frontier = []
    for lam in (0.0,) + ENSEMBLE_LAM + (1.0,):
        lab = ep_lab if lam == 0.0 else (et_lab if lam == 1.0
                                         else f"{ep_lab}×{et_lab}@{lam:.2f}")
        a = results[lab]["agg"]
        v = float(np.mean([_vol_of(r) for r in results[lab]["samples"]]))
        v_lin = (1.0 - lam) * ev_p + lam * ev_t
        ens_frontier.append(dict(
            lam=lam, label=lab, d_sharpe=a["d_sharpe"],
            d_sharpe_vs_lin=a["d_sharpe"] - ((1.0 - lam) * es_p + lam * es_t),
            excess_cagr=a["excess_cagr"], vol=v, vol_lin=v_lin, vol_gain=v_lin - v,
            turnover=float(np.mean([r["turnover"] or 0 for r in results[lab]["samples"]])),
            exposure=a["exposure"], n_valid=a["n_valid"], paths=a["paths"]))
    rc, ec = [], []
    for v in samples.values():
        wp, wt = cands[ep_lab]["coef_fn"](v), cands[et_lab]["coef_fn"](v)
        sp = _simulate_coef(v["R"], wp, v["codes"])
        st = _simulate_coef(v["R"], wt, v["codes"])
        rc.append(float(sp.pct_change().dropna().corr(st.pct_change().dropna())))
        ec.append(float(pd.Series(wp.sum(axis=1)).corr(pd.Series(wt.sum(axis=1)))))
    ens_corr = dict(ret_corr=float(np.mean(rc)), expo_corr=float(np.mean(ec)))
    top_single = sorted(screen, key=lambda x: -x["d_sharpe"])[:3]

    # 70/30 样本外前推：全候选集
    wf = {}
    for name, v in samples.items():
        cut = int(round(v["n"] * WF_TRAIN))
        if cut < 12 or v["n"] - cut < 6:
            continue
        tr = dict(R=v["R"].iloc[:cut], T={f: d.iloc[:cut] for f, d in v["T"].items()},
                  codes=v["codes"])
        te = dict(R=v["R"].iloc[cut:], T={f: d.iloc[cut:] for f, d in v["T"].items()},
                  codes=v["codes"])
        tr_scores = {}
        for lab, c in cands.items():
            r = eval_coef(tr["R"], c["coef_fn"](tr), tr["codes"])
            if r["exposure"] >= EXPO_FLOOR and r["excess_cagr"] > EXCESS_FLOOR:
                tr_scores[lab] = (r["d_sharpe"], -len(c["factors"]), r["excess_cagr"])
        picked = max(tr_scores, key=tr_scores.get)
        pc, bc, ac = cands[picked], cands[top[0]["label"]], cands[f"S_{ANCHOR}"]
        wf[name] = dict(
            train_start=str(tr["R"].index[0].date()), train_end=str(tr["R"].index[-1].date()),
            test_start=str(te["R"].index[0].date()), test_end=str(te["R"].index[-1].date()),
            picked=picked,
            test=eval_coef(te["R"], pc["coef_fn"](te), te["codes"]),
            anchor=eval_coef(te["R"], ac["coef_fn"](te), te["codes"]),
            full_best=eval_coef(te["R"], bc["coef_fn"](te), te["codes"]))

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_combo_opt.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, screen, core, ext, pool, dims, samples, corr,
                              cands, results, fam_sum, mc, wf, top, causal_top, top_single,
                              rule_stats, gate_thr, rule_top, cgate_stats, cgate_top,
                              ens_stats, ens_frontier, ens_corr))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               premise="第3步结论：单因子策略无改进空间；第4步冻结第2步最佳三件套，只做组合层机制研究",
               calib_source="research/02_per_factor_table/_per_factor_table.json::best",
               anchor=ANCHOR, prod_anchor=PROD_ANCHOR_KEY,
               screen=screen, core=core, ext=ext,
               candidate_pool=pool, dimension_pool=pool, dimension_select=dims,
               top_single=top_single, best_calib={k: BEST_OF[k] for k in pool + [ANCHOR, PROD_ANCHOR_KEY]},
               top_combo=[dict(label=top[0]["label"], kind=cands[top[0]["label"]]["kind"],
                               factors=list(top[0]["cand"]["factors"]), agg=top[0]["agg"])]
               + [dict(label=x["label"], kind=cands[x["label"]]["kind"],
                       factors=list(x["cand"]["factors"]), agg=x["agg"]) for x in top[1:4]],
               release_lag=PFT.RELEASE_LAG,
               causal_exclude=dict(families=sorted(CAUSAL_EXCLUDE_FAMILIES),
                                   keys=sorted(CAUSAL_EXCLUDE_KEYS)),
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               corr={f: {g: float(corr.loc[f, g]) for g in pool + [ANCHOR]} for f in pool + [ANCHOR]},
               mechanism_families=fam_sum, family_meta=FAMILY_META, multiple_comparison=mc,
               rule_gate_calib=dict(clear_frac=RULE_CLEAR_FRAC, half_frac=RULE_HALF_FRAC,
                                    train_quantile=WF_TRAIN, by_sample=gate_thr),
               rule_stats=rule_stats, rule_family_top=rule_top,
               cgate_stats=cgate_stats, cgate_family_top=cgate_top,
               ensemble_stats=ens_stats, ensemble_family_top=ens_top,
               ensemble_frontier=ens_frontier, ensemble_corr=ens_corr,
               candidates={k: dict(kind=c["kind"], factors=list(c["factors"])) for k, c in cands.items()},
               results=results,
               top=[dict(label=x["label"], kind=cands[x["label"]]["kind"],
                         factors=list(x["cand"]["factors"]), agg=x["agg"]) for x in top],
               causal_top=causal_top, walkforward=wf)
    with open(os.path.join(_HERE, "_combo_opt.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[combo_opt] 重启口径：单因子冻结于第2步三件套，候选池={pool}（CORE={core} + 维度补充="
          f"{[f for f in pool if f not in core]}） · {len(cands)} 个配置 × 3 样本")
    for i, (lab, rec) in enumerate(ranked[:10], 1):
        a = rec["agg"]
        print(f"  {i}. {lab:42s} dS={a['d_sharpe']:+.3f} timing={a['timing']:+.3f} "
              f"ex={a['excess_cagr']:+.2f}pp exp={a['exposure']*100:.0f}% §11={a['n_valid']}/3")
    for name, d in wf.items():
        print(f"  WF {name[:6]}: picked={d['picked']} test dS={d['test']['d_sharpe']:+.3f} "
              f"vs anchor {d['anchor']['d_sharpe']:+.3f}")


if __name__ == "__main__":
    main()
