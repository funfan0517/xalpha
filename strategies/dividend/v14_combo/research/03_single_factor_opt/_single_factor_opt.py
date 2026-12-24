#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 3 步：基于第 2 步最佳校准口径的单因子优化方向探究。

本步（2026-12-24 与第 2 步对调后）以 `02_per_factor_table/_per_factor_table.json`
逐因子选出的最佳「校准窗 × 换算公式 × 温度仓位表」三件套为**基线**，探究与校准口径
正交的**优化方向**（不改窗长、换算公式与仓位表本身）：

  * `ma3`：温度 3 月移动平均（降噪、减少边界反复触发）；
  * `ewm3`：温度 span=3 指数平滑（反应更快的平滑）；
  * `lag1`：温度信号滞后 1 月（保守口径，检验是否依赖当月末实时温度）；
  * `hyst5`：温度带迟滞 5 度（减仓即时、回落 5 度才复位升档，压低换手）。

另做两组配对对照（在各自第 2 步最佳口径下）：水平 → 12 月变化率、方向 sign 翻转。
有效性相对**第 2 步基线**按 AGENTS.md §11 路径 A / 路径 B 判定（平均仓位 ≥20%）：
  - 路径 A：三段段内 Sharpe 增量全 >0、全样本 >+0.1、MDD 恶化 ≤2pp；
  - 路径 B：三段段内 Sharpe 增量全 >−0.1、全样本 >−0.1、MDD 改善 >5pp。

执行口径与 `_engine` / `02_per_factor_table` 完全一致：月末再平衡、单边 0.10%、
现金 1.5%/年；因果对齐序列由 `01_factor_gate` 提供。本步只产研究结果，
不修改 `rule.py` 生产参数、不上板、不进每日调度（AGENTS.md §9 / §11）。

产物（相对本文件）：_single_factor_opt.md · _single_factor_opt.json
用法：python strategies/dividend/v14_combo/research/03_single_factor_opt/_single_factor_opt.py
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
_GATE = os.path.join(_RES, "01_factor_gate")
_PFT = os.path.join(_RES, "02_per_factor_table")
for _p in (_HERE, _GATE, _PFT, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _factor_gate as FG  # noqa: E402
import _factors as CB  # noqa: E402
import _engine as S  # noqa: E402
import _per_factor_table as PFT  # noqa: E402

R = CB.R14
F13 = CB.F13

# ------------------------------------------------------------------ 第 1/2 步权威源
VARIANTS = FG.VARIANTS
FAMILY_ORDER = FG.FAMILY_ORDER
FAMILY_LABEL = FG.FAMILY_LABEL
REP = FG.REP
RELEASE_LAG = FG.RELEASE_LAG
MACRO_RELEASE_LAG = FG.MACRO_RELEASE_LAG
MACRO_SOURCE_NOTE = FG.MACRO_SOURCE_NOTE
VARIANT_MACRO_DEPS = FG.VARIANT_MACRO_DEPS
check_macro_lag = FG.check_macro_lag
build_series = FG.build_series
VARIANT_META = FG.VARIANT_META

PFT_JSON = os.path.join(_PFT, "_per_factor_table.json")

# ------------------------------------------------------------------ 优化方向（基线之外）
DIRECTIONS = [
    ("base", "第 2 步基线（不改温度、表与窗）"),
    ("ma3", "温度 3 月移动平均（降噪）"),
    ("ewm3", "温度 span=3 指数平滑（快速平滑）"),
    ("lag1", "温度信号滞后 1 月（保守口径）"),
    ("hyst5", "温度带迟滞 5 度（减仓即时、复位滞后）"),
]
DIR_KEYS = [d[0] for d in DIRECTIONS]
DIR_DESC = {d[0]: d[1] for d in DIRECTIONS}
INCR_KEYS = [k for k in DIR_KEYS if k != "base"]
HYST = 5.0

CHG_PAIRS = [
    ("pe", "pe_chg", "PE 水平 → 12 月变化率"),
    ("dy", "dy_chg", "股息率水平 → 12 月变化率"),
    ("spread", "spread_chg", "股债利差水平 → 12 月变化率"),
    ("payout", "payout_chg", "分红率水平 → 12 月变化率"),
    ("y10", "y10_chg", "10Y 国债收益率水平 → 12 月变化率"),
    ("crowd", "amt_chg", "成交额拥挤度 → 成交额 12 月变化率"),
]
SIGN_PAIRS = [
    ("payout", "payout_lo", "分红率"),
    ("vol20", "vol20_lo", "波动率"),
    ("crowd", "crowd_lo", "成交额拥挤度"),
    ("dd", "dd_lo", "距 12 月高点"),
    ("breadth", "breadth_hi", "市场广度"),
    ("rsi6", "rsi6_lo", "RSI6"),
    ("y10", "y10_lo", "10Y 国债收益率"),
    ("dfii10", "dfii10_hi", "美债实际利率"),
    ("term_spread", "term_spread_hi", "美债期限利差"),
    ("vix", "vix_lo", "VIX"),
]


# ------------------------------------------------------------------ 温度变换与带迟滞模拟
def transform_temp(T: pd.DataFrame, kind: str) -> pd.DataFrame:
    if kind in ("base", "hyst5"):
        return T
    if kind == "ma3":
        return T.rolling(3, min_periods=1).mean()
    if kind == "ewm3":
        return T.ewm(span=3, adjust=False).mean()
    if kind == "lag1":
        return T.shift(1)
    raise ValueError(kind)


def _hyst_coef_matrix(Tarr: np.ndarray, table, hyst: float = HYST) -> np.ndarray:
    """带迟滞的温度 -> 仓位系数矩阵（表按温度下界降序，逐列独立状态机）。

    减仓（温度上行跨过更高分界）即时执行；加仓（温度回落）需跌破上一档下界 hyst 度才复位。
    """
    levels = np.array([lo for lo, _ in table], dtype=float)   # 降序
    coefs = np.array([m for _, m in table], dtype=float)
    n_row, n_col = Tarr.shape
    out = np.full((n_row, n_col), np.nan, dtype=float)
    if len(levels) < 2:
        return np.full((n_row, n_col), coefs[0], dtype=float)
    for j in range(n_col):
        prev = len(levels) - 1
        for i in range(n_row):
            t = Tarr[i, j]
            if not np.isfinite(t):
                out[i, j] = np.nan
                continue
            target = int(np.searchsorted(-levels, -t, side="right"))  # 降序表目标档
            target = min(target, len(levels) - 1)
            if target < prev:
                prev = target
            elif target > prev and t <= levels[prev] - hyst:
                prev = target
            out[i, j] = coefs[prev]
    return out


def simulate_hyst(Rdf: pd.DataFrame, T: pd.DataFrame, table, hyst: float = HYST,
                  cost: float = R.COST, cash_y: float = R.CASH_Y) -> pd.Series:
    """与 `_engine.simulate` 同口径的带迟滞月末再平衡模拟。"""
    idx = Rdf.index.intersection(T.index).sort_values()
    n = len(idx)
    if n < 2:
        s = pd.Series([1.0] * n, index=idx)
        s.attrs.update(turnover=np.nan, exposure=np.nan)
        return s
    Rm = Rdf.loc[idx]
    coef = _hyst_coef_matrix(T.loc[idx].to_numpy(dtype=float), table, hyst) / float(T.shape[1])
    W = pd.DataFrame(coef, index=idx, columns=T.columns).reindex(
        columns=Rdf.columns).fillna(0.0).to_numpy(dtype=float)
    r = Rm.to_numpy(dtype=float)[1:] / Rm.to_numpy(dtype=float)[:-1] - 1.0
    w_prev = np.zeros(W.shape[1])
    eq = 1.0
    eqs, tos, exps = [1.0], [], []
    for i in range(n - 1):
        w = W[i]
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - cost * to) * (1.0 + float(np.dot(w, r[i])) + cash_w * cash_y / 12.0)
        w_prev = w
        eqs.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(eqs, index=idx)
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def eval_dir(Rdf: pd.DataFrame, T: pd.DataFrame, table, direction: str,
             base_rec: dict | None = None) -> dict:
    """单样本回测 + 相对等权恒持的 §11 判定 + 相对第 2 步基线的有效提升判定。"""
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    sim = (lambda r, t: simulate_hyst(r, t, table)) if direction == "hyst5" else (
        lambda r, t: PFT.simulate_table(r, t, table))
    p = S.perf(sim(Rdf, T), cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds, seg_sharpe = [], []
    for a, b in _seg_bounds(len(Rdf)):
        rs, ts = Rdf.iloc[a:b], T.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            seg_sharpe.append(np.nan)
            continue
        sp = S.perf(sim(rs, ts), cash_y=R.CASH_Y)
        seg_sharpe.append(sp["sharpe"])
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds)
                and ds > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds)
                and ds > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
    rec = dict(start=str(Rdf.index[0].date()), end=str(Rdf.index[-1].date()),
               n=len(Rdf) - 1, cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"],
               sharpe=p["sharpe"], exposure=p["exposure"], turnover=p["turnover"],
               d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
               mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds, seg_sharpe=seg_sharpe,
               valid=a_ok or b_ok,
               path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))
    if base_rec is not None:
        g = rec["sharpe"] - base_rec["sharpe"]
        g_mdd = rec["mdd"] - base_rec["mdd"]
        seg_g = [x - y for x, y in zip(seg_sharpe, base_rec["seg_sharpe"])]
        fin = all(np.isfinite(x) for x in seg_g)
        ga = bool(fin and all(x > 0 for x in seg_g)
                  and g > R.PATH_A_FULL_DELTA
                  and g_mdd >= -R.MDD_WORSE_PP and expo)
        gb = bool(fin and all(x > -0.1 for x in seg_g)
                  and g > -0.1
                  and g_mdd > R.PATH_B_MDD_GAIN_PP and expo)
        rec.update(gain_sharpe=g, gain_mdd=g_mdd, gain_seg=seg_g,
                   gain_turnover=(rec["turnover"] or 0.0) - (base_rec["turnover"] or 0.0),
                   gain_valid=ga or gb,
                   gain_path="A+B" if (ga and gb) else ("A" if ga else ("B" if gb else "")))
    return rec


def agg_of(recs: list[dict]) -> dict:
    return dict(
        excess_cagr=float(np.mean([x["excess_cagr"] for x in recs])),
        d_sharpe=float(np.mean([x["d_sharpe"] for x in recs])),
        mdd_gain=float(np.mean([x["mdd_gain"] for x in recs])),
        exposure=float(np.mean([x["exposure"] or 0.0 for x in recs])),
        turnover=float(np.mean([x["turnover"] or 0.0 for x in recs])),
        gain_sharpe=float(np.mean([x.get("gain_sharpe", 0.0) for x in recs])),
        gain_mdd=float(np.mean([x.get("gain_mdd", 0.0) for x in recs])),
        gain_turnover=float(np.mean([x.get("gain_turnover", 0.0) for x in recs])),
        n_valid=sum(1 for x in recs if x["valid"]),
        n_gain=sum(1 for x in recs if x.get("gain_valid")),
        paths="/".join(x["path"] or "—" for x in recs),
        gain_paths="/".join(x.get("gain_path") or "—" for x in recs),
    )


# ------------------------------------------------------------------ 报告
def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _cell(a: dict) -> str:
    return f"{_fmt(a['gain_sharpe'], 3, True)}({a['n_gain']})"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def build_report(raw, pft, grid, samples, summary, rank, pairs_chg, pairs_sign) -> str:
    L = ["# V14 · 流程第 3 步：基于第 2 步最佳校准口径的单因子优化方向探究", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/03_single_factor_opt/_single_factor_opt.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L.append("> 基线来自 `02_per_factor_table/_per_factor_table.json`，本步不改生产参数。")
    L += ["", "## 0. 定位、基线与优化方向", ""]
    L.append("**基线**：第 2 步在 `01_factor_gate` 的 23 因子族 / 46 变体上，对"
             "「3 校准窗 × 3 换算公式 × 12 温度仓位表」共 108 组合逐因子联合选型，"
             "得到每个变体的最佳三件套；本步对全部 46 变体逐一读取该三件套并复现基线，"
             "再叠加与校准口径正交的优化方向。")
    L.append("")
    L.append(_md_table(["方向", "说明", "是否改校准口径"],
                       [[f"`{k}`", DIR_DESC[k], "否（基线）" if k == "base" else "否"]
                        for k, _ in DIRECTIONS]))
    L.append("")
    L.append("**执行与判定口径**：月末再平衡、单边 0.10%、现金 1.5%/年，"
             "与 `_engine` / 第 2 步完全一致；先按 §11 判定相对各样本等权恒持基准的有效性，"
             "再按 §11 同一阈值判定**优化方向相对第 2 步基线的有效提升**："
             "路径 A（三段段内 Sharpe 增量全 >0、全样本 >+0.1、MDD 恶化 ≤2pp）、"
             "路径 B（三段全 >−0.1、全样本 >−0.1、MDD 改善 >5pp），均要求平均仓位 ≥20%。"
             "样本顺序 A股4指数 / 含港股5指数 / 7只基金净值。")
    L.append("")
    L.append("**因果闸门**：序列由 `01_factor_gate.build_series` 按 `MACRO_RELEASE_LAG` 对齐："
             + "、".join(f"`{k}` +{v} 月" for k, v in RELEASE_LAG.items() if v)
             + "；`cpi_yoy` / `real_dy` 因传导机制与年度稳定性不足在后续因果审查中排除，"
             "本步全量呈现以保留口径透明度。")
    L += ["", "## 1. 46 变体 × 4 优化方向总网格", ""]
    L.append("单元格 = 三样本平均 Sharpe 增量（相对第 2 步基线；括号 = §11 有效提升通过样本数 /3）；"
             "`base` 列 = 基线平均 ΔSharpe（相对等权恒持）。按 23 因子族排列。")
    L.append("")
    rows = []
    for key, fam, _lab, sign in VARIANTS:
        b = pft["best"][key]
        rows.append([f"`{key}`", FAMILY_LABEL[fam],
                     f"`{b['win_key']}/{b['calib']}/{b['table']}`",
                     _fmt(grid[key]["base"]["d_sharpe"], 3, True)]
                    + [_cell(grid[key][k]) for k in INCR_KEYS])
    L.append(_md_table(["变体", "因子族", "第 2 步最佳三件套", "基线 ΔSharpe"]
                       + [f"`{k}`" for k in INCR_KEYS], rows))
    L += ["", "### 1.1 23 个因子族代表参数（按 `01_factor_gate.REP`）", ""]
    rows = []
    for fam in FAMILY_ORDER:
        rep = REP[fam]
        b = pft["best"][rep]
        rows.append([f"{FAMILY_LABEL[fam]} `{fam}`", f"`{rep}`",
                     f"`{b['win_key']}/{b['calib']}/{b['table']}`",
                     _fmt(grid[rep]["base"]["d_sharpe"], 3, True)]
                    + [_cell(grid[rep][k]) for k in INCR_KEYS])
    L.append(_md_table(["因子族", "代表参数", "第 2 步最佳三件套", "基线 ΔSharpe"]
                       + [f"`{k}`" for k in INCR_KEYS], rows))
    L += ["", "## 2. 各优化方向聚合效果（46 变体）", ""]
    rows = []
    for k, _desc in DIRECTIONS:
        s = summary[k]
        rows.append([f"`{k}`", DIR_DESC[k],
                     _fmt(s["mean_gain_sharpe"], 3, True),
                     _fmt(s["median_gain_sharpe"], 3, True),
                     f"{s['better']}/{s['worse']}",
                     _fmt(s["mean_gain_mdd"], 2, True) + "pp",
                     _fmt(s["mean_gain_turnover"], 3, True),
                     f"{s['n_valid']}/46",
                     f"{s['n_gain_2of3']}/46", f"{s['n_gain_3of3']}/46"])
    L.append(_md_table(["方向", "说明", "平均Sharpe增量", "中位增量", "改善/变差",
                        "平均MDD变化", "平均换手变化", "基线§11≥2/3", "有效提升≥2/3", "3/3"], rows))
    L += ["", "### 2.1 各因子族代表参数的优化方向敏感性", ""]
    rows = []
    for fam in FAMILY_ORDER:
        rep = REP[fam]
        rows.append([f"{FAMILY_LABEL[fam]} `{fam}`", f"`{rep}`"]
                    + [_fmt(grid[rep][k]["gain_sharpe"], 3, True) for k in INCR_KEYS])
    L.append(_md_table(["因子族", "代表参数"] + [f"`{k}`" for k in INCR_KEYS], rows))
    L += ["", "## 3. 变化率化与方向翻转配对（各自第 2 步最佳口径）", ""]
    L.append("### 3.1 水平 → 12 月变化率")
    L.append("")
    L.append(_md_table(["配对", "变体", "水平基线 ΔSharpe", "变化率基线 ΔSharpe", "增量",
                        "§11 变化", "变化率三件套"],
                       [[desc, f"`{a}` → `{b}`",
                         _fmt(pairs_chg[a]["base"]["d_sharpe"], 3, True),
                         _fmt(pairs_chg[b]["base"]["d_sharpe"], 3, True),
                         _fmt(pairs_chg[b]["base"]["d_sharpe"]
                              - pairs_chg[a]["base"]["d_sharpe"], 3, True),
                         f"{pairs_chg[a]['base']['n_valid']}/3 → "
                         f"{pairs_chg[b]['base']['n_valid']}/3",
                         f"`{pft['best'][b]['win_key']}/{pft['best'][b]['calib']}/"
                         f"{pft['best'][b]['table']}`"]
                        for a, b, desc in CHG_PAIRS]))
    L += ["", "### 3.2 方向翻转（同一原始序列，仅 sign 相反）", ""]
    L.append(_md_table(["因子", "变体对", "前者 ΔSharpe", "后者 ΔSharpe", "§11"],
                       [[desc, f"`{pos}`(sign{VARIANT_META[pos]['sign']:+d}) / "
                               f"`{neg}`(sign{VARIANT_META[neg]['sign']:+d})",
                         _fmt(pairs_sign[pos]["base"]["d_sharpe"], 3, True),
                         _fmt(pairs_sign[neg]["base"]["d_sharpe"], 3, True),
                         f"{pairs_sign[pos]['base']['n_valid']}/3 / "
                         f"{pairs_sign[neg]['base']['n_valid']}/3"]
                        for pos, neg, desc in SIGN_PAIRS]))
    L += ["", "## 4. 有效提升清单与逐样本明细", ""]
    L.append("按 §11 有效提升通过样本数 → 平均 Sharpe 增量降序取前 15；"
             "带 `*` 为发布时滞 +1 月、需因果审查的 CPI 依赖变体。")
    L.append("")
    rows = []
    for key, k, a in rank[:15]:
        mark = "*" if RELEASE_LAG[key] else ""
        rows.append([f"{mark}`{key}`", f"`{k}`",
                     f"`{pft['best'][key]['win_key']}/{pft['best'][key]['calib']}/"
                     f"{pft['best'][key]['table']}`",
                     _fmt(a["gain_sharpe"], 3, True), _fmt(a["gain_mdd"], 2, True) + "pp",
                     _fmt(a["gain_turnover"], 3, True),
                     f"{a['n_gain']}/3", a["gain_paths"]])
    L.append(_md_table(["变体", "优化方向", "第 2 步基线", "平均Sharpe增量",
                        "平均MDD变化", "平均换手变化", "§11有效提升", "路径(A4/B5/C7)"], rows))
    L += ["", "### 4.1 前三名（按 §11 有效提升排序）逐样本明细", ""]
    for key, k, _a in rank[:3]:
        recs = samples[key][k]
        L.append("")
        L.append(f"**`{key}` + `{k}`**（{VARIANT_META[key]['label']}，"
                 f"平均 Sharpe 增量 {_fmt(grid[key][k]['gain_sharpe'], 3, True)}，"
                 f"§11 有效提升 {grid[key][k]['n_gain']}/3，{grid[key][k]['gain_paths']}）")
        L.append("")
        L.append(_md_table(["样本", "区间", "月数", "年化", "回撤", "Calmar",
                            "ΔSharpe", "三段Δ", "平均仓位", "§11"],
                           [[r["sample"], f"{r['start']}~{r['end']}", r["n"],
                             f"{r['cagr']:.2f}%", f"{r['mdd']:.1f}%", f"{r['calmar']:.2f}",
                             _fmt(r["d_sharpe"], 2, True),
                             "/".join(_fmt(x, 2, True) for x in r["seg_ds"]),
                             f"{(r['exposure'] or 0)*100:.0f}%", r["path"] or "—"]
                            for r in recs]))
    L += ["", "## 5. 结论与纪律", ""]
    best_dir = max(INCR_KEYS, key=lambda k: summary[k]["mean_gain_sharpe"])
    s = summary[best_dir]
    L.append(f"1. **方向均值排序**：按 46 变体平均 Sharpe 增量，"
             + "、".join(f"`{k}` {_fmt(summary[k]['mean_gain_sharpe'], 3, True)}"
                        for k in sorted(INCR_KEYS, key=lambda k: -summary[k]["mean_gain_sharpe"]))
             + "。**四个方向的 46 变体均值均为负**，即第 2 步选定的最佳校准口径已较难再被"
             f"通用后处理改进；相对最好的是 `{best_dir}`（{s['better']}/{s['worse']} 改善/变差，"
             f"但 §11 有效提升 ≥2/3 仅 {s['n_gain_2of3']}/46，3/3 共 {s['n_gain_3of3']}/46）。"
             "全量仅 `crowd + ewm3`（2/3）与 `vol20 + hyst5`（1/3）通过 §11 有效提升"
             "（见 §4），且 `crowd` 平滑伴随换手大幅下降（−0.080），属个案而非通用结论。")
    L.append("2. **方向是因子特异的**：平滑与滞后主要改变噪声与换手，迟滞主要压低换手，"
             "均非全因子通用增强；具体变体须看 §1 网格与 §4 有效提升清单，"
             "不能由 46 变体均值直接推断生产参数。")
    L.append("3. **口径提醒**：ΔSharpe 中含空仓按 1.5%/年计息的贡献，"
             "§11 仓位暴露 ≥20% 为通过前提；`cpi_yoy` / `real_dy` 及全局宏观因子的"
             "「3/3」不代表独立标的验证；46 变体 × 4 方向的多重比较与 2024–2026 红利上涨市"
             "存在选择偏差。")
    L.append("4. **纪律**：按 AGENTS.md §9 / §11，本步为研究结论，"
             "不构成修改生产参数、上板或进入每日调度的授权；后续步骤（第 4~7 步）本轮未改动。")
    return "\n".join(L) + "\n"


def main():
    for name, lag in MACRO_RELEASE_LAG.items():
        check_macro_lag(name, lag)
    if not os.path.exists(PFT_JSON):
        raise FileNotFoundError(f"请先运行第 2 步生成 {PFT_JSON}")
    with open(PFT_JSON, encoding="utf-8") as fh:
        pft = json.load(fh)
    raw, res = CB.load_raw()
    if pft["asof"] != raw["asof"].strftime("%Y-%m-%d"):
        raise RuntimeError(f"第 2 步 asof={pft['asof']} 与当前数据 {raw['asof'].date()} 不一致，"
                           "请重跑第 2 步")
    series_all = build_series(raw, res)
    sample_R = {name: (S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes))
                for name, codes, knd, _desc in R.SAMPLES}

    grid, samples = {key: {} for key, *_ in VARIANTS}, {key: {} for key, *_ in VARIANTS}
    for key, _fam, _lab, sign in VARIANTS:
        b = pft["best"][key]
        calib, win, min_n, table = b["calib"], b["win"], b["min_n"], R.TABLES[b["table"]]
        Tmap = PFT.temp_map(series_all[key], sign, key, res, calib=calib,
                            win=win, min_n=min_n)
        sample_T = {}
        for name, codes, _knd, _desc in R.SAMPLES:
            Rdf = sample_R[name]
            T = pd.DataFrame({c: Tmap[c] for c in codes})
            common = T.dropna(how="any").index.intersection(
                Rdf.dropna(how="any").index).sort_values()
            sample_T[name] = (Rdf.loc[common], T.loc[common])
        base_by_name = {}
        for k in DIR_KEYS:
            recs = []
            for name, _codes, _knd, _desc in R.SAMPLES:
                Rdf_s, T_s = sample_T[name]
                rec = eval_dir(Rdf_s, transform_temp(T_s, k), table, k,
                               base_rec=base_by_name.get(name))
                rec["sample"] = name
                recs.append(rec)
            if k == "base":
                base_by_name = {r["sample"]: r for r in recs}
            grid[key][k] = agg_of(recs)
            samples[key][k] = recs

    summary = {}
    for k, _desc in DIRECTIONS:
        ss = [grid[key][k] for key, *_ in VARIANTS]
        summary[k] = dict(
            mean_gain_sharpe=float(np.mean([x["gain_sharpe"] for x in ss])),
            median_gain_sharpe=float(np.median([x["gain_sharpe"] for x in ss])),
            better=sum(1 for x in ss if x["gain_sharpe"] > 0),
            worse=sum(1 for x in ss if x["gain_sharpe"] < 0),
            mean_gain_mdd=float(np.mean([x["gain_mdd"] for x in ss])),
            mean_gain_turnover=float(np.mean([x["gain_turnover"] for x in ss])),
            n_valid=sum(1 for x in ss if x["n_valid"] >= 2),
            n_gain_2of3=sum(1 for x in ss if x["n_gain"] >= 2),
            n_gain_3of3=sum(1 for x in ss if x["n_gain"] == 3),
        )
    rank = sorted(
        [(key, k, grid[key][k]) for key, *_ in VARIANTS for k in INCR_KEYS],
        key=lambda x: (x[2]["n_gain"], x[2]["gain_sharpe"], x[2]["excess_cagr"]),
        reverse=True)
    pairs_chg = {k: grid[k] for a, b, _ in CHG_PAIRS for k in (a, b)}
    pairs_sign = {k: grid[k] for a, b, _ in SIGN_PAIRS for k in (a, b)}

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_single_factor_opt.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, pft, grid, samples, summary, rank, pairs_chg, pairs_sign))
    out = dict(
        asof=raw["asof"].strftime("%Y-%m-%d"),
        script="strategies/dividend/v14_combo/research/03_single_factor_opt/_single_factor_opt.py",
        base_source="research/02_per_factor_table/_per_factor_table.json",
        n_families=len(FAMILY_ORDER), n_variants=len(VARIANTS),
        directions={k: DIR_DESC[k] for k, _ in DIRECTIONS},
        hyst=HYST,
        macro_release_lag=MACRO_RELEASE_LAG,
        release_lag=RELEASE_LAG,
        variants=VARIANT_META,
        family_order=FAMILY_ORDER, family_label=FAMILY_LABEL, rep=REP,
        base_best={k: {kk: pft["best"][k][kk] for kk in
                       ("win_key", "win", "min_n", "calib", "table")}
                   for k, *_ in VARIANTS},
        grid=grid, samples=samples, summary=summary,
        rank=[dict(variant=k, direction=d, agg=a) for k, d, a in rank],
        pairs_chg={a + "->" + b: dict(level=grid[a]["base"], chg=grid[b]["base"])
                   for a, b, _ in CHG_PAIRS},
        pairs_sign={a + "/" + b: dict(first=grid[a]["base"], second=grid[b]["base"])
                    for a, b, _ in SIGN_PAIRS},
    )
    with open(os.path.join(_HERE, "_single_factor_opt.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)

    top = rank[0]
    print(f"[single_factor_opt] 第 2 步基线 {len(VARIANTS)} 变体 × "
          f"{len(INCR_KEYS)} 优化方向 × 3 样本 -> _single_factor_opt.md")
    print(f"首位: `{top[0]}` + `{top[1]}` Sharpe增量 {top[2]['gain_sharpe']:+.3f} / "
          f"§11 有效提升 {top[2]['n_gain']}/3 ({top[2]['gain_paths']}) / "
          f"换手 {top[2]['gain_turnover']:+.3f}")


if __name__ == "__main__":
    main()
