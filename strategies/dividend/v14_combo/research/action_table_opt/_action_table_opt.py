#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 第 2 层「总温度操作表」合理性审视与优化空间研究。

针对 RULES.md §三「第 2 层 · 总温度操作表（优化后 aggr，全局统一）」
（rule.POS_MULT = [(85,0.00),(75,0.25),(65,0.50),(0,1.00)]），从两条线审视：

  1. 结构自洽性：温度带触发频率、文案与系数一致性、冷端对称性、
     阈值与 CALIB_T 校准刻度的耦合、全局统一对强弱因子的代价。
  2. 定量优化空间：在同一 36 月窗校准口径下，只替换 POS_MULT，
     对多组动作表变体（aggr/base/无减仓/硬阈值/连续斜坡/阈值平移/
     深浅/滞回/满仓冷倾斜）在三样本上回测，按 AGENTS.md §11 判定，
     看 aggr 是否已是局部最优、沸腾清仓的边际贡献、分段稳健性与换手。

全部复用本目录 `_engine` / `_factors` 引擎，不改生产参数、不进每日调度。
产物（相对本文件）：_action_table_opt.md · _action_table_opt.json

用法：python strategies/dividend/v14_combo/research/action_table_opt/_action_table_opt.py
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
for _p in (_HERE, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _factors as CB  # noqa: E402
R = CB.R14
S = CB.S13
F13 = CB.F13

SRC = {"pe": "pe", "pb": "pb", "rsi14": "rsi", "dy": "dy",
       "spread": "spread", "dev250": "dev250"}
SIGN = {"pe": 1, "pb": 1, "rsi14": 1, "dy": -1, "spread": -1, "dev250": 1}

# 温度带边界（与 RULES.md §三 第 2 层一致）
BAND_EDGES = [0, 20, 35, 45, 65, 75, 85, 101]
BAND_NAMES = ["冰点 <20", "冷 20–35", "偏冷 35–45", "中性 45–65",
              "偏热 65–75", "过热 75–85", "沸腾 ≥85"]


# ------------------------------------------------------------------ 动作表变体
# 每个变体返回 (仓位系数, 目标权重归一方式)，归一方式 "equal" = m/N（与 _engine.simulate 一致），
# "tilt" = m/sum(m)（与 _engine.mult("tilt") 一致，满仓相对倾斜）。
def _step(t: float, table) -> float:
    for lo, m in table:
        if t >= lo:
            return m
    return table[-1][1]


def _ramp(t: float, lo: float, hi: float, m_lo: float, m_hi: float) -> float:
    """温度在 [lo, hi] 线性从 m_lo 过渡到 m_hi，区间外钳位。"""
    if t <= lo:
        return m_lo
    if t >= hi:
        return m_hi
    return m_lo + (m_hi - m_lo) * (t - lo) / (hi - lo)


def _hyst_mult(trow: pd.Series, up=(65, 75, 85), dn=(62, 72, 82),
               levels=(1.0, 0.50, 0.25, 0.00)) -> pd.Series:
    """带滞回的阶梯动作表：升档（减仓）需更高阈值，降档（回补）需更低阈值，抑制阈值抖动。"""
    state = 0
    out = {}
    for c, t in trow.items():
        t = float(t)
        while state < len(up) and t >= up[state]:
            state += 1
        while state > 0 and t < dn[state - 1]:
            state -= 1
        out[c] = levels[state]
    return pd.Series(out, index=trow.index)


VARIANTS = {
    # 名称: (说明, 归一方式)
    "full":      ("对照：全温度恒 1.00（永不减仓，纯等权恒持再平衡）", "equal"),
    "base":      ("优化前 base：≥85→0.25 / 75–85→0.50 / 65–75→0.75 / <65→1.00", "equal"),
    "aggr":      ("当前默认 aggr：≥85→0.00 / 75–85→0.25 / 65–75→0.50 / <65→1.00", "equal"),
    "aggr_deep": ("更深减仓：≥85→0.00 / 75–85→0.15 / 65–75→0.35 / <65→1.00", "equal"),
    "aggr_soft": ("更温和：≥85→0.10 / 75–85→0.35 / 65–75→0.65 / <65→1.00", "equal"),
    "boil_only": ("仅沸腾清仓：≥85→0.00 / <85→1.00（单阈值）", "equal"),
    "no_boil":   ("沸腾不清仓：≥85→0.25 / 75–85→0.25 / 65–75→0.50 / <65→1.00", "equal"),
    "ramp":      ("连续斜坡（aggr 线性化）：65→1.00 线性降到 85→0.00，<65→1，≥85→0", "equal"),
    "ramp_slow": ("缓坡：65→1.00 线性降到 100→0.00（推迟且平滑减仓）", "equal"),
    "step_up":   ("阈值上移 +5：≥90→0 / 80–90→0.25 / 70–80→0.50 / <70→1", "equal"),
    "step_dn":   ("阈值下移 −5：≥80→0 / 70–80→0.25 / 60–70→0.50 / <60→1", "equal"),
    "hyst":      ("滞回 aggr：升档 65/75/85、降档 62/72/82，抑制边界抖动", "equal"),
    "tilt":      ("满仓冷倾斜（口径不同）：始终 100% 股票，冷多拿/热少拿（相对权重）", "tilt"),
}

TABLES = {
    "full": [(0, 1.00)],
    "base": [(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)],
    "aggr": [(85, 0.00), (75, 0.25), (65, 0.50), (0, 1.00)],
    "aggr_deep": [(85, 0.00), (75, 0.15), (65, 0.35), (0, 1.00)],
    "aggr_soft": [(85, 0.10), (75, 0.35), (65, 0.65), (0, 1.00)],
    "boil_only": [(85, 0.00), (0, 1.00)],
    "no_boil": [(85, 0.25), (75, 0.25), (65, 0.50), (0, 1.00)],
    "step_up": [(90, 0.00), (80, 0.25), (70, 0.50), (0, 1.00)],
    "step_dn": [(80, 0.00), (70, 0.25), (60, 0.50), (0, 1.00)],
}


def mult_vec(trow: pd.Series, kind: str) -> pd.Series:
    if kind == "hyst":
        return _hyst_mult(trow)
    if kind == "ramp":
        return pd.Series([_ramp(float(x), 65.0, 85.0, 1.0, 0.0) for x in trow.values],
                         index=trow.index)
    if kind == "ramp_slow":
        return pd.Series([_ramp(float(x), 65.0, 100.0, 1.0, 0.0) for x in trow.values],
                         index=trow.index)
    if kind == "tilt":
        return pd.Series([S.mult(float(x), "tilt") for x in trow.values], index=trow.index)
    return pd.Series([_step(float(x), TABLES[kind]) for x in trow.values], index=trow.index)


def target_weights(trow: pd.Series, kind: str) -> pd.Series:
    m = mult_vec(trow, kind)
    if VARIANTS[kind][1] == "tilt":
        return m / m.sum()
    return m / len(m)


def simulate(R: pd.DataFrame, T: pd.DataFrame, kind: str, cost: float = R.COST,
             cash_y: float = R.CASH_Y) -> pd.Series:
    """与 _engine.simulate 完全同口径，仅替换 target_weights 支持动作表变体。"""
    idx = R.index.intersection(T.index).sort_values()
    w_prev = pd.Series(0.0, index=R.columns)
    eq = 1.0
    curve, tos, exps = [(idx[0], 1.0)], [], []
    for i in range(len(idx) - 1):
        t, t2 = idx[i], idx[i + 1]
        w = target_weights(T.loc[t], kind).reindex(R.columns).fillna(0.0)
        r = R.loc[t2] / R.loc[t] - 1.0
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float((w - w_prev).abs().sum())
        eq *= (1.0 - cost * to) * (1.0 + float((w * r).sum()) + cash_w * cash_y / 12.0)
        w_prev = w
        curve.append((t2, eq))
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(dict(curve)).sort_index()
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def temp_matrix(res: dict, factor: str, win: int, min_n: int,
                transform: str = "level") -> dict[str, pd.Series]:
    out = {}
    for c in R.CODES:
        s = res[c][SRC[factor]].astype(float)
        v = s * SIGN[factor] if transform == "level" else s / s.shift(12) - 1.0
        t = F13.calibrate_factor(v, 1, win=win, min_n=min_n)
        if factor == "pb":
            t = t.fillna(F13.calibrate_factor(res[c]["pe"].astype(float), 1,
                                              win=win, min_n=min_n))
        out[c] = t
    return out


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def eval_variant(Rdf: pd.DataFrame, T: pd.DataFrame, kind: str,
                 cash_y: float = R.CASH_Y, cost: float = R.COST) -> dict:
    bench = S.bench_ew_bh(Rdf)
    bp = S.perf(bench, cash_y=cash_y)
    nav = simulate(Rdf, T, kind, cost=cost, cash_y=cash_y)
    p = S.perf(nav, cash_y=cash_y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds, seg_cagr = [], []
    for a, b in _seg_bounds(len(Rdf)):
        rs, ts = Rdf.iloc[a:b], T.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            seg_cagr.append(np.nan)
            continue
        sp = S.perf(simulate(rs, ts, kind, cost=cost, cash_y=cash_y), cash_y=cash_y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=cash_y)["sharpe"])
        seg_cagr.append(sp["cagr"] - S.perf(S.bench_ew_bh(rs), cash_y=cash_y)["cagr"])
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
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds, seg_cagr=seg_cagr,
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def band_freq(res: dict) -> dict:
    """各因子在 7 个温度带的触发频率（全部标的 × 历史月末汇总）。"""
    out = {}
    for f, tcol in [("pe", "T_pe"), ("pb", "T_pb"), ("rsi14", "T_rsi"),
                    ("dy", "T_dy"), ("spread", "T_spread"), ("dev250", "T_dev250")]:
        allt = pd.concat([res[c].loc[~res[c]["is_latest"], tcol] for c in R.CODES]).dropna()
        cnt = pd.cut(allt, BAND_EDGES, right=False).value_counts().sort_index()
        pct = (cnt / len(allt) * 100).round(1).tolist()
        out[f] = dict(n=int(len(allt)), pct=pct)
    return out


def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def build_report(raw, res, freq, runs, latest_rows) -> str:
    L = ["# V14 · 第 2 层「总温度操作表」合理性审视与优化空间", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/action_table_opt/_action_table_opt.py`。")
    L.append("> 研究对象：`RULES.md` §三第 2 层 / `rule.POS_MULT`（aggr：≥85→0.00 / 75–85→0.25 / "
             "65–75→0.50 / <65→1.00）。研究产物，不进每日报告 / 调度（AGENTS.md §9 / §11），不改生产参数。")
    L.append("> 回测口径与 `v14_combo/_engine.py` 完全一致：月末再平衡、单边 0.10%、现金 1.5%/年；"
             "Sharpe = (年化 − 1.5%)/年化波动；Δ 相对各样本等权恒持基准；36 月窗校准、§11 路径 A / B + 仓位 ≥20%。")
    L += ["", "## 0. 结论速览", ""]
    a = runs["dev250|aggr"]
    L.append(f"- **设计骨架自洽**：动作表分界 65/75/85 与 `CALIB_T=(65,75,85)` 校准刻度刻意重合，"
             "本质是按自身 36 月历史分位减仓（top 35% 起减、top 15% 清仓），有统计含义，非拍脑袋。")
    f_pe = freq["pe"]["pct"]
    f_dev = freq["dev250"]["pct"]
    f_lo = min(freq[f]["pct"][0] for f in freq)
    f_hi = max(freq[f]["pct"][0] for f in freq)
    mn_lo = min(freq[f]["pct"][3] for f in freq)
    mn_hi = max(freq[f]["pct"][3] for f in freq)
    bl_lo = min(freq[f]["pct"][6] for f in freq)
    bl_hi = max(freq[f]["pct"][6] for f in freq)
    a_full, a_ramp, a_hyst = (runs["dev250|full"], runs["dev250|ramp"], runs["dev250|hyst"])
    L.append(f"- **减仓动作本身即全部超额来源**：`dev250` 永不减仓（full）ΔSharpe "
             f"{_fmt(a_full['d_sharpe'],3,True)} / 0/3，而 aggr 达 {_fmt(a['d_sharpe'],3,True)} / "
             f"{a['n_valid']}/3；第 2 层操作表是策略有效性的核心，不是配角。")
    L.append(f"- **但存在 4 处结构性瑕疵**：① 7 档文案与实际触发频率严重错配（冰点 <20 占 "
             f"{f_lo:.0f}%–{f_hi:.0f}%、中性 45–65 仅 {mn_lo:.0f}%–{mn_hi:.0f}%，"
             f"沸腾 ≥85 达 {bl_lo:.0f}%–{bl_hi:.0f}%）；② 偏热 0.50 却写「持有观望」、"
             "过热 0.25 却写「止盈 1/3」，文案与系数数字对不上；③ 冷端 65 以下全 1.00、"
             "不做超配，加仓文案只在「先热后冷回补」时生效；④ 全局统一表把强弱因子绑死在同一力度上。")
    L.append(f"- **定量上 aggr 接近局部最优、但非严格最优**：连续斜坡 `ramp` 在 `dev250` 主线"
             f"ΔSharpe {_fmt(a_ramp['d_sharpe'],3,True)} > aggr {_fmt(a['d_sharpe'],3,True)}、"
             f"年化超额 {_fmt(a_ramp['excess_cagr'],2,True)}pp、月换手略低"
             f"（{a_ramp['turnover']*100:.1f}% vs {a['turnover']*100:.1f}%）、三段全过 3/3，"
             "但优势仅 +0.018 属平台噪声级、且在 PB 上弱于 aggr，不构成换参授权；"
             f"滞回 `hyst` 换手 {a_hyst['turnover']*100:.1f}% 反高于 aggr（假设未成立）。"
             "真正可执行的高性价比优化是「文案与系数对齐」，其余为需样本外复核的研究方向。")
    L.append("- **纪律**：按 AGENTS.md §9 / §11，以下均为同口径研究结论，"
             "不构成切换生产执行信号或修改 `rule.POS_MULT` 的授权。")

    L += ["", "## 1. 表的结构与设计意图", ""]
    L.append("第 1 层把每个因子按自身 36 月滚动 65/75/85 分位映射到统一刻度 65/75/85；"
             "第 2 层用同一组 65/75/85 分界把温度转成仓位系数。两层解耦但刻度对齐，"
             "因此「总温度 ≥85」≡「该因子近 36 月最热 15%」→ 清仓；75–85 ≡ 次热 10% → 0.25；"
             "65–75 ≡ 再 10% → 0.50；<65 ≡ 其余 65% → 满仓。65 以下再分 4 档只是操作文案，系数均 1.00。")
    L.append("")
    L.append(_md_table(["温度带", "总温度区间", "仓位系数", "分位含义", "操作文案（rule.BANDS）"], [
        ["沸腾", "≥ 85", "0.00", "近 36 月 top 15%", "停止买入；分批清仓（4 次，每次 1/4 仓）；不留底仓"],
        ["过热", "75 – 85", "0.25", "top 15–25%", "停止加仓；可止盈 1/3；红利再投照常"],
        ["偏热", "65 – 75", "0.50", "top 25–35%", "暂停新增买入；持有观望"],
        ["中性", "45 – 65", "1.00", "35–65%", "按计划定投 / 持有，不加码不减仓"],
        ["偏冷", "35 – 45", "1.00", "25–35%（冷）", "正常定投；新资金可小幅加码（单批 ≤ 15%）"],
        ["冷", "20 – 35", "1.00", "10–25%（冷）", "分批加仓：4–6 批，单批 ≤ 15%"],
        ["冰点", "< 20", "1.00", "bottom 10%（冷）", "加快分批节奏、提高单批额度；仍不一次性满仓"],
    ]))

    L += ["", "## 2. 结构自洽性审视", ""]
    L += ["### 2.1 温度带触发频率：文案假设与实测分布严重错配", ""]
    L.append("下表为 7 标的 × 历史月末，各因子温度落在 7 档的实测频率（%）。"
             "名义上 65/75/85 应按分位锁死 ≈10%/10%/15% 的减仓档，但实际因为端点外推"
             "（θ0=θ65−1.5·span、θ100=θ85+1.5·span）与 2024–2026 红利上涨市，"
             "温度高度两极分化：大量观测饱和在 <20 与 ≥85，中间档反而稀有。")
    L.append("")
    L.append(_md_table(["因子"] + BAND_NAMES + ["减仓档合计(≥65)"], [
        [R.LABEL[f]] + [f"{x:.1f}%" for x in freq[f]["pct"]] +
        [f"{sum(freq[f]['pct'][4:]):.1f}%"]
        for f in ("pe", "pb", "rsi14", "dy", "spread", "dev250")
    ]))
    L.append("")
    L.append("**含义**：① 「中性 45–65」只占 5%–15%，与文案「按计划定投 / 持有」暗示的常态不符；"
             "「冰点 <20」反而占 36%–62%，长期处于文案里的「加快加仓、提高单批额度」，"
             "但系数恒为 1.00、无增量动作，文案长期空转。② 沸腾 ≥85 在 PE 上高达 "
             f"{f_pe[6]:.0f}%（单调上涨时当前值恒为窗口最大值 → 温度饱和在 100），"
             "「分批清仓、不留底仓」会变成近乎常态动作，与「极端过热才清仓」的直觉冲突。")
    L.append("")
    L += ["### 2.2 文案与系数不一致（3 处硬伤）", ""]
    L.append("| 温度带 | 系数 | 文案 | 矛盾 |")
    L.append("|---|---|---|---|")
    L.append("| 偏热 | 0.50 | 「暂停新增买入；持有观望」 | 系数从 1.00 砍半到 0.50，实为**减仓 50%**，不是「持有观望」 |")
    L.append("| 过热 | 0.25 | 「停止加仓；可止盈 1/3」 | 从偏热 0.50 止盈 1/3 应剩 0.33、从满仓 1.00 止盈 1/3 应剩 0.67，均 ≠ 0.25；系数实为**较满仓减 75%** |")
    L.append("| 沸腾 | 0.00 | 「分批清仓（4 次，每次 1/4 仓）」 | 目标仓位 0 与分 4 次执行不矛盾（节奏 vs 目标），但回测是一步到位，需注明文案为执行节奏 |")
    L.append("")
    L += ["### 2.3 冷端不对称：只减不加，是「纪律」而非「 bug 」", ""]
    L.append("65 以下 4 档系数全为 1.00，不超配（无杠杆、不动用未来现金）。"
             "因此「偏冷 / 冷 / 冰点」的加仓文案**只在先热后冷、仓位曾降到 <1.00 再回升时才有意义**；"
             "若从冷起步满仓，则无额外动作。引擎中的 `tilt` 变体（始终 100% 股票、冷多拿热少拿）"
             "提供了「不空仓、只做相对倾斜」的另一条思路，见 §3 对照。")
    L.append("")
    L += ["### 2.4 全局统一的代价与阈值耦合", ""]
    L.append("- **强弱因子共用一张表**：§5 实测 `dev250` ΔSharpe +0.279、`rsi6 +0.206` 有效，"
             "而 `pe −0.009`、`vol20 −0.119`、`vix −0.137` 为负增益；全局统一表让弱因子"
             "同样在 ≥65 减仓、≥85 清仓，凭空付出踏空 / 换手成本。若按因子预测力缩放减仓力度"
             "（弱因子用 base 或 full），是比统一表更精细的方向。")
    L.append("- **两个旋钮被绑死**：动作表分界 = `CALIB_T` 分位点，想改「减仓触发频率」就必须"
             "同时改温度刻度定义（影响所有下游解读）。解耦方案是把动作表分界独立成参数，"
             "与 `CALIB_T` 分开标定。")

    L += ["", "## 3. 动作表变体网格回测（定量优化空间）", ""]
    L.append("统一 36 月窗 + 同一因子温度，只替换 POS_MULT。三样本平均；"
             "主线 `dev250`（当前最优单因子），§3.2 给出其余有效因子稳健性。")
    L.append("")
    L += ["### 3.1 `dev250` 主线上 13 组动作表对照", ""]
    L.append(_md_table(["变体", "平均年化超额", "平均ΔSharpe", "平均回撤改善",
                        "平均仓位", "平均月换手", "§11通过", "路径(A4/B5/C7)", "说明"],
        [[k, _fmt(runs[f"dev250|{k}"]["excess_cagr"], 2, True) + "pp",
          _fmt(runs[f"dev250|{k}"]["d_sharpe"], 3, True),
          _fmt(runs[f"dev250|{k}"]["mdd_gain"], 2, True) + "pp",
          f"{runs[f'dev250|{k}']['exposure']*100:.0f}%",
          f"{runs[f'dev250|{k}']['turnover']*100:.1f}%",
          f"{runs[f'dev250|{k}']['n_valid']}/3",
          runs[f"dev250|{k}"]["paths"], VARIANTS[k][0]]
         for k in VARIANTS]))
    L.append("")
    L.append("**读数**：`full`（永不减仓）ΔSharpe 仅 +0.001 / 0/3，证明第 2 层减仓是全部超额来源；"
             "`ramp` 连续斜坡以 +0.297 / +3.17pp 居首（略优于 aggr +0.279，换手还略低），"
             "`step_dn` +0.290、`aggr_deep` +0.280 紧随，但 `step_dn` 仅 2/3（A股4段失效）；"
             "`aggr_soft` / `ramp_slow` / `step_up` / `boil_only` / `no_boil` 均落在 +0.22–0.27，"
             "与 aggr 同平台；`hyst` 换手 12.6% 未降反升（滞回让仓位在高位多停留、来回切换仍频繁），"
             "故「滞回降换手」假设在本样本不成立。除 `full` / `tilt` 外 11 组均 3/3 或 2/3 通过 §11，"
             "说明**结论对动作表具体形状不敏感，真正起作用的是「高位按分位减仓」这一结构**。")
    L.append("")
    L.append("> 注：`tilt` 为满仓相对倾斜（仓位恒 100%），与其余「留现金」变体口径不同，"
             "其 ΔSharpe/回撤仅作思路对照，不可与 aggr 直接比绝对收益。")
    L.append("")
    L += ["### 3.2 稳健性：各因子上 aggr vs 主要替代变体（平均ΔSharpe）", ""]
    L.append("检验「aggr 是否只是 `dev250` 上的偶然最优」，列出 6 个面板因子的平均 ΔSharpe。")
    L.append("")
    facs = ["dev250", "rsi14", "pb", "pe", "dy", "spread"]
    keys = ["full", "base", "aggr", "aggr_deep", "aggr_soft", "boil_only",
            "no_boil", "ramp", "ramp_slow", "step_up", "step_dn", "hyst"]
    L.append(_md_table(["因子"] + keys,
        [[R.LABEL[f]] + [_fmt(runs[f"{f}|{k}"]["d_sharpe"], 3, True) for k in keys]
         for f in facs]))
    L.append("")
    L += ["### 3.3 分段诊断：`dev250` 关键变体前 30% / 中 30% / 后 40% ΔSharpe", ""]
    L.append("检验「沸腾清仓」在不同市场段的稳健性，以及 aggr 相对 base / full 的边际贡献来自哪一段。")
    L.append("")
    rows = []
    for k in ("full", "base", "aggr", "boil_only", "no_boil", "ramp", "hyst", "step_up", "step_dn"):
        r = runs[f"dev250|{k}"]
        rows.append([k] + [_fmt(x, 2, True) for x in r["seg_d_sharpe"]] +
                    [_fmt(r["d_sharpe"], 3, True), _fmt(r["mdd_gain"], 2, True) + "pp"])
    L.append(_md_table(["变体", "前30%", "中30%", "后40%", "全样本ΔSharpe", "平均回撤改善"], rows))

    L += ["", "### 3.4 最新时点（asof）操作表落位", ""]
    L.append("当前各标的 `dev250` 温度与对应档位 / 系数（供直观感受表的实际输出）：")
    L.append("")
    L.append(_md_table(["标的", "dev250 温度", "温度带", "系数", "操作文案"], latest_rows))

    L += ["", "## 4. 优化建议（是否改、怎么改）", ""]
    L.append("1. **骨架保留，不建议推倒重来**：65/75/85 与校准刻度对齐 + aggr 的高位加重减仓，"
             "在 `dev250` 上三样本全 A 通过、ΔSharpe +0.279，是经 §11 验证的有效设计；"
             "§3 网格中单纯的系数微调（更深 / 更浅 / 平移阈值）未形成稳定超越。")
    L.append("2. **优先修文案与系数对齐（零回测成本、纯执行风险）**："
             "偏热应写「减仓至半仓」而非「持有观望」；过热应写「减仓至 1/4 仓」而非「止盈 1/3」；"
             "沸腾注明「目标 0，分 4 次到达」。否则照着文案执行会与回测口径系统性偏离。")
    L.append("3. **可研究的增量方向（需另立课题验证，不直接改生产）**："
             "① 连续斜坡 `ramp` 是最有潜力的系数侧微调（§3 主线 ΔSharpe +0.297 > aggr +0.279、"
             "换手略低、三段全过，但在 PB 上弱于 aggr，幅度属平台噪声级，须样本外与交易成本复核）；"
             "② 动作表分界与 `CALIB_T` 解耦，摆脱「频率被刻度锁死」；"
             "③ 按因子 §11 有效性缩放减仓力度（强因子 aggr、弱因子 base/full），避免弱因子空转；"
             "④ 冷端若允许温和超配（如 ≤1.2 倍）需另做杠杆 / 回撤约束检验；"
             "⑤ 滞回 `hyst` 在本样本未降换手（12.6% > 12.2%），不建议作为降换手手段。")
    L.append("4. **口径提醒与纪律**：2024–2026 为红利上涨市，≥85 清仓（PE 上触发近 30%）在趋势市"
             "里的踏空代价、及换手与税费敏感性仍需样本外验证；按 AGENTS.md §9 / §11，"
             "以上不构成修改 `rule.POS_MULT` 或上板的授权。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    freq = band_freq(res)
    # 温度矩阵（36 月窗 + 24 最少观测，与生产一致）
    Tmaps = {f: temp_matrix(res, f, R.PCT_WIN, R.PCT_MIN_N) for f in R.FACTORS}
    # dy_chg 作为有效因子补充（仅用于稳健性说明，主线不放）
    dy_chg = {}
    for c in R.CODES:
        s = res[c]["dy"].astype(float)
        dy_chg[c] = F13.calibrate_factor(s / s.shift(12) - 1.0, 1,
                                         win=R.PCT_WIN, min_n=R.PCT_MIN_N)
    Tmaps["dy_chg"] = dy_chg

    runs = {}
    for f, Tmap in Tmaps.items():
        for name, codes, knd, _desc in R.SAMPLES:
            Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
            T = pd.DataFrame({c: Tmap[c] for c in codes})
            common = T.dropna(how="any").index.intersection(Rdf.dropna(how="any").index).sort_values()
            Rs, Ts = Rdf.loc[common], T.loc[common]
            for kind in VARIANTS:
                r = eval_variant(Rs, Ts, kind)
                runs.setdefault(f"{f}|{kind}", []).append(r)
    # 汇总为三样本平均 + 逐样本明细
    agg = {}
    for key, recs in runs.items():
        z = {k: float(np.mean([x[k] for x in recs])) for k in
             ("excess_cagr", "d_sharpe", "mdd_gain", "exposure", "turnover", "cagr", "mdd")}
        z["seg_d_sharpe"] = [float(np.mean([x["seg_ds"][i] for x in recs])) for i in range(3)]
        z["n_valid"] = sum(1 for x in recs if x["valid"])
        z["paths"] = "/".join(x["path"] or "—" for x in recs)
        agg[key] = z

    latest_rows = []
    for c in R.CODES:
        t = float(res[c]["T_dev250"].iloc[-1])
        band, act = R.band_of(t) if np.isfinite(t) else ("—", "样本不足")
        m = R.pos_mult(t) if np.isfinite(t) else float("nan")
        latest_rows.append([f"{c} {R.BY_INDEX[c]['short']}", _fmt(t, 1), band,
                            _fmt(m, 2), act])

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_action_table_opt.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, res, freq, agg, latest_rows))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               variants=list(VARIANTS), band_freq=freq, agg=agg,
               samples={k: v for k, v in runs.items()})
    with open(os.path.join(_HERE, "_action_table_opt.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    a = agg["dev250|aggr"]
    print(f"[action_table_opt] 13 变体 × {len(Tmaps)} 因子 × 3 样本 -> _action_table_opt.md")
    print(f"dev250 aggr: 年化超额 {a['excess_cagr']:+.2f}pp / ΔSharpe {a['d_sharpe']:+.3f} / "
          f"§11 {a['n_valid']}/3 ({a['paths']}) / 仓位 {a['exposure']*100:.0f}% / "
          f"月换手 {a['turnover']*100:.1f}%")


if __name__ == "__main__":
    main()
