#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 2 步：逐因子校准口径选型 —— 校准窗 × 换算公式 × 温度仓位表。

前提规则（2026-12-23）：
  「每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位转温度再查这张表」

第 2 步（2026-12-24 与第 3 步对调后）负责**逐因子校准口径的三件套联合选型**：
  - 第 0 层 校准窗（新增选择维度）：`W24`(24/16) / `W36`(36/24，现行默认) / `W60`(60/36，优化前基线)；
  - 第 1 层 换算公式（`rule.CALIBS`）：`T65` / `T20` / `TPCT`；
  - 第 2 层 温度仓位表（`rule.TABLES`，12 张）：9 张 65/75/85 阶梯表 + 3 张均分 5 档表；
  - 覆盖 `01_factor_gate` 的 23 因子族 / 46 参数变体，共 3×3×12 = 108 组合/变体；
  - 选型规则：三样本 §11 路径 A/B 判定，先取通过样本数最多，再取平均 ΔSharpe 最高，
    再取平均年化超额最高；若无「§11 有效且平均 ΔSharpe > 0」的组合，回落
    `W36 + T65 + full`（恒 1.00，不做温度操作）；
  - 因果性闸门：显式导入 `01_factor_gate/_factor_gate.py` 的 `MACRO_RELEASE_LAG` /
    `MACRO_SOURCE_NOTE` / `check_macro_lag` / `build_series`，CPI 同比与 `real_dy` 按 +1 月对齐。

本步只产研究结果，不写 `rule.py` 生产参数；第 3 步读取本步 `_per_factor_table.json`
的逐因子最佳三件套作为基线，探究温度平滑 / 信号滞后 / 温度带迟滞等优化方向。
按 AGENTS.md §9 / §11，研究产物不进每日操作报告 / 调度。

产物（相对本文件）：_per_factor_table.md · _per_factor_table.json
用法：python strategies/dividend/v14_combo/research/02_per_factor_table/_per_factor_table.py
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
for _p in (_HERE, _GATE, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _factor_gate as FG  # noqa: E402
import _factors as CB  # noqa: E402
import _engine as S  # noqa: E402

R = CB.R14
F13 = CB.F13

# ------------------------------------------------------------------ 第 1 步权威源再导出（兼容既有调用）
VARIANTS = FG.VARIANTS
MACRO_RELEASE_LAG = FG.MACRO_RELEASE_LAG
MACRO_SOURCE_NOTE = FG.MACRO_SOURCE_NOTE
VARIANT_MACRO_DEPS = FG.VARIANT_MACRO_DEPS
check_macro_lag = FG.check_macro_lag
release_lag = FG.release_lag
RELEASE_LAG = FG.RELEASE_LAG
VARIANT_META = FG.VARIANT_META
FAMILY_ORDER = FG.FAMILY_ORDER
FAMILY_LABEL = FG.FAMILY_LABEL
REP = FG.REP
_rd_csv = FG._rd_csv
build_series = FG.build_series

# ------------------------------------------------------------------ 候选校准窗 / 换算公式 / 温度仓位表
# (key, win, min_n, 说明)
CALIB_WINDOWS = [
    ("W24", 24, 16, "24 月窗 / 最少 16 月（短窗，最贴近期 regime）"),
    ("W36", 36, 24, "36 月窗 / 最少 24 月（现行默认）"),
    ("W60", 60, 36, "60 月窗 / 最少 36 月（优化前基线）"),
]
WINDOW_KEYS = [w[0] for w in CALIB_WINDOWS]
WIN_OF = {w[0]: (w[1], w[2]) for w in CALIB_WINDOWS}
WIN_DESC = {w[0]: w[3] for w in CALIB_WINDOWS}
DEFAULT_WIN_KEY = "W36"

TABLES = R.TABLES
CALIBS = R.CALIBS
TABLE_DESC = {
    "full": "对照：恒 1.00，不做温度操作（纯等权恒持再平衡）",
    "base": "优化前基线：≥85→0.25 / 75–85→0.50 / 65–75→0.75 / <65→1.00",
    "aggr": "当前全局默认：≥85→0.00 / 75–85→0.25 / 65–75→0.50 / <65→1.00",
    "aggr_deep": "更深减仓：≥85→0.00 / 75–85→0.15 / 65–75→0.35 / <65→1.00",
    "aggr_soft": "更温和：≥85→0.10 / 75–85→0.35 / 65–75→0.65 / <65→1.00",
    "boil_only": "仅沸腾清仓：≥85→0.00 / <85→1.00",
    "no_boil": "沸腾不清仓：≥85→0.25 / 75–85→0.25 / 65–75→0.50 / <65→1.00",
    "step_up": "阈值上移 +5：≥90→0.00 / 80–90→0.25 / 70–80→0.50 / <70→1.00",
    "step_dn": "阈值下移 −5：≥80→0.00 / 70–80→0.25 / 60–70→0.50 / <60→1.00",
    "uniform5": "均分 5 档：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.25 / 80–100→0.00",
    "uniform5_hi": "均分 5 档·更激进：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.00 / 80–100→0.00",
    "uniform5_lo": "均分 5 档·更温和：0–20→1.00 / 20–40→1.00 / 40–60→0.75 / 60–80→0.50 / 80–100→0.25",
}


def temp_map(series_map: dict[str, pd.Series], sign: float, key: str, res: dict,
             calib: str = R.DEFAULT_CALIB, win: int = R.PCT_WIN,
             min_n: int = R.PCT_MIN_N) -> dict[str, pd.Series]:
    """单因子原始月度值 × sign -> 0–100 温度（按命名换算公式与校准窗）。"""
    out = {}
    for c in R.CODES:
        v = series_map[c].astype(float)
        t = F13.calibrate_by(v, sign, calib=calib, win=win, min_n=min_n)
        if key == "pb":
            t = t.fillna(F13.calibrate_by(res[c]["pe"].astype(float), +1, calib=calib,
                                          win=win, min_n=min_n))
        out[c] = t
    return out


# ------------------------------------------------------------------ 回测（与 _engine.simulate 同口径）
def _coef_matrix(Tarr: np.ndarray, table) -> np.ndarray:
    """温度矩阵 -> 仓位系数矩阵（逐元素等价 _step）。"""
    los = np.array([lo for lo, _ in table], dtype=float)
    ms = np.array([m for _, m in table], dtype=float)
    order = np.argsort(los)
    los_s, ms_s = los[order], ms[order]
    idx = np.searchsorted(los_s, Tarr, side="right") - 1
    return ms_s[np.clip(idx, 0, len(los_s) - 1)]


def _sim_np(Rm: np.ndarray, W: np.ndarray, index, cost: float = R.COST,
            cash_y: float = R.CASH_Y) -> pd.Series:
    r = Rm[1:] / Rm[:-1] - 1.0
    w_prev = np.zeros(W.shape[1])
    eq = 1.0
    eqs = [1.0]
    tos, exps = [], []
    for i in range(len(W) - 1):
        w = W[i]
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - cost * to) * (1.0 + float(np.dot(w, r[i])) + cash_w * cash_y / 12.0)
        w_prev = w
        eqs.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(eqs, index=index)
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def simulate_table(Rdf: pd.DataFrame, T: pd.DataFrame, table,
                   cost: float = R.COST, cash_y: float = R.CASH_Y) -> pd.Series:
    """与 `_engine.simulate` 等价的向量化实现（目标权重 = 系数 / 标的数）。"""
    idx = Rdf.index.intersection(T.index).sort_values()
    n = len(idx)
    if n < 2:
        s = pd.Series([1.0] * n, index=idx)
        s.attrs.update(turnover=np.nan, exposure=np.nan)
        return s
    Rm = Rdf.loc[idx]
    coef = _coef_matrix(T.loc[idx].to_numpy(dtype=float), table) / float(T.shape[1])
    W = pd.DataFrame(coef, index=idx, columns=T.columns).reindex(
        columns=Rdf.columns).fillna(0.0).to_numpy(dtype=float)
    return _sim_np(Rm.to_numpy(dtype=float), W, idx, cost, cash_y)


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def eval_table(Rdf: pd.DataFrame, T: pd.DataFrame, table) -> dict:
    """单样本回测 + AGENTS.md §11 路径 A/B 判定（基准与回测同用无 NaN 的 common 区间）。"""
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(simulate_table(Rdf, T, table), cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in _seg_bounds(len(Rdf)):
        rs, ts = Rdf.iloc[a:b], T.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(simulate_table(rs, ts, table), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds)
                and ds > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds)
                and ds > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"],
                d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def agg_of(recs: list[dict]) -> dict:
    return dict(
        excess_cagr=float(np.mean([x["excess_cagr"] for x in recs])),
        d_sharpe=float(np.mean([x["d_sharpe"] for x in recs])),
        mdd_gain=float(np.mean([x["mdd_gain"] for x in recs])),
        exposure=float(np.mean([x["exposure"] or 0.0 for x in recs])),
        turnover=float(np.mean([x["turnover"] or 0.0 for x in recs])),
        cagr=float(np.mean([x["cagr"] for x in recs])),
        mdd=float(np.mean([x["mdd"] for x in recs])),
        n_valid=sum(1 for x in recs if x["valid"]),
        paths="/".join(x["path"] or "—" for x in recs),
    )


# ------------------------------------------------------------------ 报告
def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _fmt_table(table) -> str:
    if table == [(0, 1.0)]:
        return "恒 1.00（不做温度操作）"
    parts, prev = [], None
    for i, (lo, m) in enumerate(table):
        if i == 0:
            seg = f"≥{lo}"
        elif lo == 0:
            seg = f"<{prev}"
        else:
            seg = f"{lo}–{prev}"
        parts.append(f"{seg}→{m:.2f}")
        prev = lo
    return " / ".join(parts)


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def build_report(raw, best, family_best, panel_best, grid, win_deltas, rule_diff) -> str:
    L = ["# V14 · 流程第 2 步：逐因子校准口径选型 —— 校准窗 × 换算公式 × 温度仓位表", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/02_per_factor_table/_per_factor_table.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 定位、候选空间与选型口径", ""]
    L.append("**前提规则（2026-12-23）**：「每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位转温度再查这张表」")
    L.append("")
    L.append("- 第 0 层 **校准窗**（本步新增选择维度）：`W24` / `W36` / `W60`；")
    L.append("- 第 1 层 **换算公式**（`rule.CALIBS`，逐因子可不同）：把因子原始值按 `sign` 翻向后转 0–100 温度；")
    L.append("- 第 2 层 **温度仓位表**（`rule.TABLES` / `rule.POS_MULT_BY_FACTOR`）：每个因子选一张自己的表，"
             "策略内所有标的共用该表；第 0/1 层产物 `T_f` 查该表得仓位系数。")
    L.append("")
    L.append("**校准窗候选（3 个）**：")
    L.append("")
    L.append(_md_table(["窗口键", "滚动窗 / 最少月数", "说明"],
                       [[k, f"{w} / {n}", WIN_DESC[k]] for k, w, n, _ in CALIB_WINDOWS]))
    L.append("")
    L.append("**换算公式候选（3 个）**：")
    L.append("")
    L.append(_md_table(["换算公式", "说明"],
                       [[k, v["desc"]] for k, v in CALIBS.items()]))
    L.append("")
    L.append("**温度仓位表候选（12 张）**：")
    L.append("")
    L.append(_md_table(["表名", "温度→仓位", "说明"],
                       [[k, _fmt_table(TABLES[k]), TABLE_DESC[k]] for k in TABLES]))
    L.append("")
    L.append(f"**选型规则**：对每个参数变体在「{len(CALIB_WINDOWS)} 校准窗 × "
             f"{len(CALIBS)} 换算公式 × {len(TABLES)} 候选表」的 "
             f"{len(CALIB_WINDOWS)*len(CALIBS)*len(TABLES)} 个组合上按三样本 §11 路径 A/B 判定；"
             "先取 §11 通过样本数最多，再取三样本平均 ΔSharpe 最高，再取平均年化超额最高；"
             f"若无「§11 有效且平均 ΔSharpe > 0」的组合，回落 `{DEFAULT_WIN_KEY}` + "
             f"`{R.DEFAULT_CALIB}` + `full`（恒 1.00），即该因子没有可用的温度换算/仓位表，"
             "不做温度操作。")
    L.append("")
    L.append("**因果性闸门（第 1 步）**：`t` 月末定仓吃 `t→t+1` 月收益，信息集只能是 `t` 月末"
             "已公布的数据。`RELEASE_LAG` 声明各变体的发布时滞（月），原始序列在转温度前先对齐："
             + "、".join(f"`{k}` +{v} 月" for k, v in RELEASE_LAG.items() if v)
             + "；其余变体为 0 月（`real_dy` 仅 CPI 分项滞后，`dy` 月末已知）。"
             "新增宏观序列须在 `MACRO_RELEASE_LAG` 登记，未登记或滞后不足时 `check_macro_lag` 直接报错。")
    L.append("")
    L.append("**与第 3 步的分工**：本步只选定每个变体的「校准窗 × 换算公式 × 温度仓位表」三件套"
             "（校准口径），不改 `rule.py` 生产参数；第 3 步 `03_single_factor_opt` 读取本步的 "
             "`_per_factor_table.json`，在最佳口径基线上探究温度平滑、信号滞后、温度带迟滞、"
             "变化率与方向等优化方向。")
    L += ["", "## 1. 23 个因子族最佳三件套（按代表参数选型）", ""]
    L.append("代表参数与 `01_factor_gate.REP` 一致；路径顺序 A股4 / 含港股5 / 基金7。")
    L.append("")
    rows = []
    for fam in FAMILY_ORDER:
        b = family_best[fam]
        a = b["agg"]
        rep = b["rep"]
        rows.append([
            f"{FAMILY_LABEL[fam]} `{fam}`", f"`{rep}`", f"`{b['win_key']}`({b['win']}/{b['min_n']})",
            f"`{b['calib']}`", b["table"] if b["table"] != "full" else "full（回落）",
            _fmt_table(b["table_def"]),
            _fmt(a["excess_cagr"], 2, True) + "pp", _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp", f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"], f"+{release_lag(rep)}月" if release_lag(rep) else "0",
        ])
    L.append(_md_table(["因子族", "代表参数", "最佳窗", "换算公式", "最佳表", "温度→仓位",
                        "平均年化超额", "平均ΔSharpe", "平均回撤改善", "平均仓位",
                        "§11", "路径", "时滞"], rows))
    L.append("")
    L.append("> `full（回落）` 表示该因子在全部 108 个组合上都没有 §11 有效且正增益的方案，"
             f"最佳组合即「{DEFAULT_WIN_KEY} + {R.DEFAULT_CALIB} + 恒 1.00、不做温度操作」。")
    L += ["", "## 2. 全部 46 个参数变体的最佳三件套", ""]
    L.append("按三样本平均 ΔSharpe 降序；`★` 为因子族代表参数。")
    L.append("")
    ranked = sorted(VARIANTS, key=lambda x: -(best[x[0]]["agg"]["d_sharpe"]))
    rows = []
    for key, fam, _lab, sign in ranked:
        b = best[key]
        a = b["agg"]
        star = "★" if REP[fam] == key else ""
        rows.append([
            f"{star}`{key}`", FAMILY_LABEL[fam], "+1" if sign > 0 else "−1",
            f"`{b['win_key']}`", f"`{b['calib']}`",
            b["table"] if b["table"] != "full" else "full（回落）",
            _fmt(a["excess_cagr"], 2, True) + "pp", _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp", f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"], f"+{release_lag(key)}月" if release_lag(key) else "0",
        ])
    L.append(_md_table(["变体", "因子族", "方向", "最佳窗", "换算公式", "最佳表",
                        "平均年化超额", "平均ΔSharpe", "平均回撤改善", "平均仓位",
                        "§11", "路径", "时滞"], rows))
    L += ["", "## 3. 当前代码 6 个面板因子的最佳三件套", ""]
    L.append("`rule.FACTORS` 实际使用 6 个面板因子参数；它们与 §1「代表参数」可能不同"
             "（如股息率族代表为 `dy_chg`，面板用 `dy` 水平），因此单列对照：")
    L.append("")
    rows = []
    for f in R.FACTORS:
        b = panel_best[f]
        a = b["agg"]
        rows.append([
            f"{R.LABEL[f]} `{f}`", f"`{b['win_key']}`", f"`{b['calib']}`",
            b["table"] if b["table"] != "full" else "full（回落）",
            _fmt_table(b["table_def"]),
            _fmt(a["excess_cagr"], 2, True) + "pp", _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp", f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"],
        ])
    L.append(_md_table(["面板因子", "最佳窗", "换算公式", "最佳表", "温度→仓位",
                        "平均年化超额", "平均ΔSharpe", "平均回撤改善", "平均仓位",
                        "§11", "路径"], rows))
    L += ["", "## 4. 校准窗边际贡献与三件套选择分布", ""]
    L.append("**4.1 校准窗配对差**（固定换算公式与仓位表，仅换窗口；46 变体 × 3 换算 × 12 表上的配对均值）：")
    L.append("")
    rows = []
    for tag, d in win_deltas.items():
        rows.append([tag, _fmt(d["mean_d_sharpe"], 3, True),
                     _fmt(d["median_d_sharpe"], 3, True),
                     f"{d['better']}/{d['worse']}",
                     _fmt(d["mean_excess_cagr"], 2, True) + "pp",
                     _fmt(d["mean_exposure_pp"], 1, True) + "pp",
                     f"{d['n_valid_b']} → {d['n_valid_a']}"])
    L.append(_md_table(["窗口差", "平均ΔSharpe增量", "中位增量", "改善/变差",
                        "平均年化超额增量", "平均仓位增量", "§11≥2/3"], rows))
    L.append("")
    for label, field in (("校准窗", "win_key"), ("换算公式", "calib"), ("温度仓位表", "table")):
        cnt = {}
        for b in best.values():
            cnt[b[field]] = cnt.get(b[field], 0) + 1
        L.append(f"- **{label}选择分布**：" + "、".join(f"`{k}` {v} 个" for k, v in
                 sorted(cnt.items(), key=lambda x: -x[1])) + "。")
    L.append("")
    L.append("**4.2 各因子族代表参数在三窗 × 三换算下的最佳表 ΔSharpe**"
             "（每格 = 该窗 × 该换算下 12 张表的最优值，括号 = §11 通过数）：")
    for wk in WINDOW_KEYS:
        L.append("")
        L.append(f"### 4.2.{WINDOW_KEYS.index(wk)+1} 校准窗 `{wk}`（{WIN_OF[wk][0]}/{WIN_OF[wk][1]}）")
        L.append("")
        headers = ["因子族（代表参数）"] + [f"`{c}`" for c in CALIBS]
        rows = []
        for fam in FAMILY_ORDER:
            rep = REP[fam]
            cells = [f"{FAMILY_LABEL[fam]} (`{rep}`)"]
            for calib in CALIBS:
                a = max((grid[rep][wk][calib][tn] for tn in TABLES),
                        key=lambda x: (x["n_valid"], x["d_sharpe"], x["excess_cagr"]))
                cells.append(f"{_fmt(a['d_sharpe'], 3, True)} ({a['n_valid']}/3)")
            rows.append(cells)
        L.append(_md_table(headers, rows))
    L += ["", "## 5. 与 `rule.py` 静态表差异、结论与纪律", ""]
    L.append(f"本次联合选型加入校准窗维度，结果与 `rule.py` 现有静态表"
             f"（`BEST_CALIB` / `BEST_TABLE`）存在差异的变体共 **{len(rule_diff)}** 个"
             "（不含因果排除的 `cpi_yoy` / `real_dy`）：")
    L.append("")
    if rule_diff:
        L.append(_md_table(["变体", "rule.py（换算/表）", "本步最佳（窗/换算/表）", "ΔSharpe"],
                           [[f"`{r['key']}`", f"`{r['rule_calib']}` / `{r['rule_table']}`",
                             f"`{r['win_key']}` / `{r['calib']}` / `{r['table']}`",
                             _fmt(r["d_sharpe"], 3, True)]
                            for r in rule_diff[:25]]))
        if len(rule_diff) > 25:
            L.append("")
            L.append(f"> 其余 {len(rule_diff)-25} 个差异见 `_per_factor_table.json` 的 `rule_diff`。")
    else:
        L.append("无差异。")
    L.append("")
    L.append("1. **本步不改生产参数**：`rule.py` 仍维持现有 36 月窗与静态表；"
             "按 AGENTS.md §9 / §11，是否同步静态表须经用户明确授权。"
             "后续步骤（第 4 步 `check_param_sync`）重跑前须先处理此处差异。")
    L.append("2. **多重比较提醒**：单变体候选组合由 36 个增至 108 个，"
             "ΔSharpe 差距常在 0.01 量级，选型先看 §11 通过样本数、再看 ΔSharpe / 年化超额，"
             "未追求小数点后的最优；2024–2026 为红利上涨市，存在选择偏差。")
    L.append("3. **全局因子提醒**：宏观 / 相对估值类的「3/3」指同一条择时曲线在三个样本上有效，"
             "非独立标的验证；`cpi_yoy` / `real_dy` 已按 +1 月对齐且在后续因果审查中排除。")
    L.append("4. **纪律**：按 AGENTS.md §9 / §11，本步为研究结论，不构成上板、"
             "每日调度或替代手动授权的依据。")
    return "\n".join(L) + "\n"


def _win_delta(grid: dict, a: str, b: str) -> dict:
    ds = [grid[k][a][c][t]["d_sharpe"] - grid[k][b][c][t]["d_sharpe"]
          for k, *_ in VARIANTS for c in CALIBS for t in TABLES]
    ex = [grid[k][a][c][t]["excess_cagr"] - grid[k][b][c][t]["excess_cagr"]
          for k, *_ in VARIANTS for c in CALIBS for t in TABLES]
    ep = [grid[k][a][c][t]["exposure"] - grid[k][b][c][t]["exposure"]
          for k, *_ in VARIANTS for c in CALIBS for t in TABLES]
    def best_n(wk):
        return sum(1 for k, *_ in VARIANTS
                   if max((grid[k][wk][c][t] for c in CALIBS for t in TABLES),
                          key=lambda x: (x["n_valid"], x["d_sharpe"], x["excess_cagr"]))["n_valid"] >= 2)
    return dict(mean_d_sharpe=float(np.mean(ds)), median_d_sharpe=float(np.median(ds)),
                better=sum(1 for x in ds if x > 0), worse=sum(1 for x in ds if x < 0),
                mean_excess_cagr=float(np.mean(ex)),
                mean_exposure_pp=float(np.mean(ep)) * 100,
                n_valid_b=best_n(b), n_valid_a=best_n(a))


# ------------------------------------------------------------------ 主流程
def main():
    raw, res = CB.load_raw()
    series_all = build_series(raw, res)
    sample_R = {}
    for name, codes, knd, _desc in R.SAMPLES:
        sample_R[name] = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)

    grid, recs_cache, best = {}, {}, {}
    for key, fam, _lab, sign in VARIANTS:
        grid[key] = {wk: {} for wk in WINDOW_KEYS}
        for wk, win, min_n, _wdesc in CALIB_WINDOWS:
            for calib in CALIBS:
                Tmap = temp_map(series_all[key], sign, key, res, calib=calib,
                                win=win, min_n=min_n)
                sample_T = {}
                for name, codes, _knd, _desc in R.SAMPLES:
                    Rdf = sample_R[name]
                    T = pd.DataFrame({c: Tmap[c] for c in codes})
                    common = T.dropna(how="any").index.intersection(
                        Rdf.dropna(how="any").index).sort_values()
                    sample_T[name] = (Rdf.loc[common], T.loc[common])
                grid[key][wk][calib] = {}
                for tn, table in TABLES.items():
                    recs = [eval_table(Rdf_s, T_s, table) for Rdf_s, T_s in sample_T.values()]
                    grid[key][wk][calib][tn] = agg_of(recs)
                    recs_cache[(key, wk, calib, tn)] = recs
        cands = [
            (wk, cal, tn, grid[key][wk][cal][tn])
            for wk in WINDOW_KEYS for cal in CALIBS for tn in TABLES
            if grid[key][wk][cal][tn]["n_valid"] >= 1
            and grid[key][wk][cal][tn]["d_sharpe"] > 0
        ]
        if cands:
            bwk, bcal, bname, bagg = max(
                cands, key=lambda x: (x[3]["n_valid"], x[3]["d_sharpe"], x[3]["excess_cagr"]))
            reason = "§11 有效且平均 ΔSharpe > 0"
        else:
            bwk, bcal, bname = DEFAULT_WIN_KEY, R.DEFAULT_CALIB, "full"
            bagg = grid[key][bwk][bcal][bname]
            reason = "无 §11 有效正增益组合，回落 W36 + T65 + full（不做温度操作）"
        best[key] = dict(family=fam, label=_lab, sign=sign,
                         release_lag=release_lag(key),
                         win_key=bwk, win=WIN_OF[bwk][0], min_n=WIN_OF[bwk][1],
                         calib=bcal, calib_desc=CALIBS[bcal]["desc"], table=bname,
                         table_def=TABLES[bname], agg=bagg, reason=reason,
                         samples=recs_cache[(key, bwk, bcal, bname)])

    family_best = {fam: dict(rep=REP[fam], **{k: v for k, v in best[REP[fam]].items()
                                              if k != "family"})
                   for fam in FAMILY_ORDER}
    panel_best = {f: dict(rep=f, **best[f]) for f in R.FACTORS}
    win_deltas = {
        f"`{a}` − `{b}`": _win_delta(grid, a, b)
        for a, b in (("W24", "W36"), ("W60", "W36"), ("W36", "W60"))
    }
    rule_diff = [
        dict(key=k, rule_calib=R.BEST_CALIB.get(k), rule_table=R.BEST_TABLE.get(k),
             win_key=b["win_key"], win=b["win"], min_n=b["min_n"],
             calib=b["calib"], table=b["table"], d_sharpe=b["agg"]["d_sharpe"])
        for k, b in best.items()
        if b["family"] not in {"cpi_yoy"} and k not in {"real_dy"}
        and (R.BEST_CALIB.get(k) != b["calib"] or R.BEST_TABLE.get(k) != b["table"])
    ]

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_per_factor_table.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, best, family_best, panel_best, grid, win_deltas, rule_diff))
    out = dict(
        asof=raw["asof"].strftime("%Y-%m-%d"),
        script="strategies/dividend/v14_combo/research/02_per_factor_table/_per_factor_table.py",
        rule="每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位转温度再查这张表",
        selection="逐因子联合选型：3 校准窗 × 3 换算公式 × 12 候选表；"
                  "§11 n_valid -> avg d_sharpe -> excess_cagr；无有效正增益组合回落 W36 + T65 + full",
        calib_windows={k: dict(win=w, min_n=n, desc=d) for k, w, n, d in CALIB_WINDOWS},
        default_win_key=DEFAULT_WIN_KEY,
        calibs={k: dict(desc=v["desc"],
                        targets=list(v["targets"]) if v["targets"] else None)
                for k, v in CALIBS.items()},
        candidates={k: dict(table=v, desc=TABLE_DESC[k]) for k, v in TABLES.items()},
        variants={k: VARIANT_META[k] for k, _, _, _ in VARIANTS},
        release_lag=RELEASE_LAG,
        macro_release_lag=MACRO_RELEASE_LAG,
        macro_source_note=MACRO_SOURCE_NOTE,
        variant_macro_deps=VARIANT_MACRO_DEPS,
        rep=REP, family_order=FAMILY_ORDER,
        grid=grid,
        best={k: {kk: vv for kk, vv in v.items() if kk != "samples"}
              for k, v in best.items()},
        family_best={k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                     for k, v in family_best.items()},
        panel_best={k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                    for k, v in panel_best.items()},
        samples={k: v["samples"] for k, v in best.items()},
        window_deltas=win_deltas,
        rule_diff=rule_diff,
    )
    with open(os.path.join(_HERE, "_per_factor_table.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)

    print(f"[per_factor_table] {len(FAMILY_ORDER)} 因子族 / {len(VARIANTS)} 变体 × "
          f"{len(CALIB_WINDOWS)} 窗 × {len(CALIBS)} 换算 × {len(TABLES)} 表 × 3 样本 "
          f"-> _per_factor_table.md")
    for fam in FAMILY_ORDER:
        b = family_best[fam]
        a = b["agg"]
        print(f"  {fam:12s} rep={b['rep']:12s} {b['win_key']}/{b['calib']}/{b['table']:11s} "
              f"dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"§11 {a['n_valid']}/3 {a['paths']}")
    print(f"  与 rule.py 静态表差异: {len(rule_diff)} 个变体（未改生产参数）")


if __name__ == "__main__":
    main()
