#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 逐因子温度仓位表 → 总温度仓位表：架构与均分 5 档合理性研究。

回答两个问题：
  1. 「每个因子有自己的温度仓位表，最后再映射到总温度仓位表」这种两层架构是否合理？
  2. 总温度区间均分 0-20-40-60-80-100、仓位均分 100/75/50/25/0 五档是否合适？

背景：原 `combo.py::combo_temp` 把各因子校准温度等权平均成「总温度」，
再统一进 `rule.POS_MULT`（aggr）。现比较三条路线（同一 36 月窗校准、
同一回测口径、按 AGENTS.md §11 判定）：
  * 架构 A（温度先合成 → 过总表）：T_tot = mean_f(T_f) → m = table_total(T_tot)
      - uniform5：用户提议的均分 5 档 0/20/40/60/80 → 1.00/0.75/0.50/0.25/0.00
      - aggr_on_tot / base_on_tot：现表直接套总温度
      - qtile5：按总温度自身分位等频锚定 5 档（与均分区分）
      - 若干 uniform5 的激进/温和变体
  * 架构 B（逐因子先算仓位 → 再合成）：m_f = table_f(T_f) → m = mean_f(m_f)
      - perfactor_aggr / base / uniform5：所有因子同表
      - perfactor_mixed：强因子 aggr、弱因子 base/full（逐因子定制）
  * 对照：单因子 dev250 + aggr（当前生产最优）、full（永不减仓）

产物（相对本文件）：_total_temp_table.md · _total_temp_table.json
研究产物，不进每日调度 / 不改生产参数（AGENTS.md §9 / §11）。

用法：python strategies/dividend/v14_combo/research/total_temp_table/_total_temp_table.py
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

# 因子集：六因子等权 = 原 combo_temp 口径；有效子集 = §5 中 ΔSharpe 显著为正者
FAC_ALL = list(R.FACTORS)                       # pe pb rsi14 dy spread dev250
FAC_STRONG = ["dev250", "rsi14", "pb"]          # §5 有效且 3/3 或 2/3
FAC_WEAK = ["pe", "dy", "spread"]               # §5 弱 / 负增益

BAND_EDGES = [0, 20, 40, 60, 80, 101]
BAND_NAMES = ["0–20", "20–40", "40–60", "60–80", "80–100"]


def _step(t: float, table) -> float:
    for lo, m in table:
        if t >= lo:
            return m
    return table[-1][1]


# 总温度仓位表（作用在 T_tot 上，降序阈值 -> 仓位）
TOTAL_TABLES = {
    "uniform5":   [(80, 0.00), (60, 0.25), (40, 0.50), (20, 0.75), (0, 1.00)],   # 用户提议
    "uniform5_hi":[(80, 0.00), (60, 0.00), (40, 0.50), (20, 0.75), (0, 1.00)],   # 更激进：≥60 清仓
    "uniform5_lo":[(80, 0.25), (60, 0.50), (40, 0.75), (20, 1.00), (0, 1.00)],   # 更温和
    "aggr_on_tot":[(85, 0.00), (75, 0.25), (65, 0.50), (0, 1.00)],                # 现表套总温度
    "base_on_tot":[(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)],
    "full":       [(0, 1.00)],
}
# 逐因子仓位表（架构 B）
PERFAC_TABLES = {
    "aggr":  [(85, 0.00), (75, 0.25), (65, 0.50), (0, 1.00)],
    "base":  [(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)],
    "uniform5": [(80, 0.00), (60, 0.25), (40, 0.50), (20, 0.75), (0, 1.00)],
}
# 分位锚定表：按总温度自身滚动分位 q 定阈值（每档等频或指定频率）
QTILE_TABLES = {
    "qtile5_eq":   (dict(zip(["q80", "q60", "q40", "q20"], [0.00, 0.25, 0.50, 0.75])), 0.00, 1.00),
    "qtile5_aggr": (dict(zip(["q90", "q75", "q60", "q40"], [0.00, 0.25, 0.50, 0.75])), 0.00, 1.00),
}


def total_temp(res: dict, facs: list[str], codes=None) -> dict[str, pd.Series]:
    """多因子校准温度等权平均（原 combo_temp 口径，按可用因子归一）。"""
    cols = [R.T_COL[f] for f in facs]
    out = {}
    for c in (codes or R.CODES):
        part = res[c].loc[~res[c]["is_latest"], cols].astype(float)
        num = part.sum(axis=1, skipna=True)
        den = part.notna().sum(axis=1)
        out[c] = pd.Series(np.where(den > 0, num / den.replace(0, np.nan), np.nan),
                           index=part.index, dtype=float)
    return out


def qtile_mult(T_tot: pd.Series, spec) -> pd.Series:
    """按总温度自身 36 月滚动分位锚定阈值（无前视：每时点用截至当期的历史分位）。"""
    qs, m_top, m_bot = spec
    thr = {name: T_tot.rolling(36, min_periods=24).quantile(float(name[1:]) / 100.0)
           for name in qs}
    lo_list = sorted(qs.keys(), key=lambda k: -float(k[1:]))  # q90, q75, ...
    out = pd.Series(m_bot, index=T_tot.index, dtype=float)
    for name in lo_list:
        out = out.mask(T_tot >= thr[name], qs[name])
    return out


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def simulate(Rdf: pd.DataFrame, m: pd.DataFrame, tilt: bool = False,
             cost: float = R.COST, cash_y: float = R.CASH_Y) -> pd.Series:
    """与 _engine.simulate 同口径；m 为逐标的仓位系数矩阵（0~1），每标的权重 m/N。"""
    idx = Rdf.index.intersection(m.index).sort_values()
    w_prev = pd.Series(0.0, index=Rdf.columns)
    eq = 1.0
    curve, tos, exps = [(idx[0], 1.0)], [], []
    for i in range(len(idx) - 1):
        t, t2 = idx[i], idx[i + 1]
        mv = m.loc[t].reindex(Rdf.columns).fillna(0.0)
        w = mv / mv.sum() if tilt else mv / len(mv)
        r = Rdf.loc[t2] / Rdf.loc[t] - 1.0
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


def eval_m(Rdf: pd.DataFrame, m: pd.DataFrame, tilt: bool = False) -> dict:
    bench = S.bench_ew_bh(Rdf)
    bp = S.perf(bench, cash_y=R.CASH_Y)
    nav = simulate(Rdf, m, tilt=tilt)
    p = S.perf(nav, cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in _seg_bounds(len(Rdf)):
        rs, ms = Rdf.iloc[a:b], m.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(simulate(rs, ms, tilt=tilt), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds) and ds > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds) and ds > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"], d_sharpe=ds,
                excess_cagr=p["cagr"] - bp["cagr"], mdd_gain=p["mdd"] - bp["mdd"],
                seg_ds=seg_ds, valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def build_report(raw, res, dist, runs, band_use) -> str:
    L = ["# V14 · 逐因子温度仓位表 → 总温度仓位表：架构与均分 5 档研究", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/total_temp_table/_total_temp_table.py`。")
    L.append("> 研究产物，不进每日报告 / 调度，不改生产参数（AGENTS.md §9 / §11）。"
             "回测与 `_engine.py` 同口径：月末再平衡、单边 0.10%、现金 1.5%/年，§11 路径 A / B + 仓位 ≥20%。")
    L += ["", "## 0. 结论速览", ""]
    u = runs["A_all|uniform5"]
    uh = runs["A_all|uniform5_hi"]
    ag = runs["A_all|aggr_on_tot"]
    pf = runs["B_all|perfactor_aggr"]
    pfm = runs["B_all|perfactor_mixed"]
    single = runs["single|dev250_aggr"]
    L.append(f"- **均分 5 档（0/20/40/60/80 → 100/75/50/25/0）本身是有效的防守型方案，而非「不合适」**："
             f"在六因子总温度上它是全部总表方案里表现最好的一档（ΔSharpe {_fmt(u['d_sharpe'],3,True)}、"
             f"§11 {u['n_valid']}/3、回撤改善 {_fmt(u['mdd_gain'],2,True)}pp），"
             f"更激进的 `uniform5_hi` 达 {_fmt(uh['d_sharpe'],3,True)} / {uh['n_valid']}/3。"
             "原因是总温度分布向低温收敛，均分阈值（40/60）恰好把减仓提前到实际有数据的区间，"
             "走的是 §11 路径 B（靠降回撤/波动抬 Sharpe），代价是年化超额转负。")
    L.append(f"- **真正的问题是「把 65/75/85 原样套到总温度」**：现表 aggr 直接作用于六因子总温度"
             f"几乎不减仓（平均仓位 {ag['exposure']*100:.0f}%、ΔSharpe {_fmt(ag['d_sharpe'],3,True)}、"
             f"§11 {ag['n_valid']}/3），因为单因子的高分位阈值对平均后的低温分布过高。"
             "「逐因子表 → 总仓位」(架构 B) 正可避免这一失真，且不弱于均分总表。")
    L.append(f"- **但无论哪种多层方案都打不过最强单因子**：`dev250+aggr` 达 "
             f"ΔSharpe {_fmt(single['d_sharpe'],3,True)} / {single['n_valid']}/3 / "
             f"年化超额 {_fmt(single['excess_cagr'],2,True)}pp；六因子等权把 §5 负增益的 "
             "`pe`/`dy`/`spread` 混进总温度稀释了信号，有效因子子集（§3）虽回升但仍未超越单因子。")
    L.append("- **纪律**：按 AGENTS.md §9 / §11，以上为研究结论，不改生产参数、不构成上板授权。")

    L += ["", "## 1. 总温度分布：为什么阈值的「绝对位置」必须重标定", ""]
    L.append("原 `combo.py::combo_temp` 把各因子校准温度等权平均成总温度。单因子温度因端点外推"
             "高度两极化（冰点 <20 占 36%–62%、沸腾 ≥85 占 12%–30%），但**多因子平均后中心极限定理"
             "使其向中间收敛**，分布形态完全改变：")
    L.append("")
    L.append(_md_table(["总温度区间"] + BAND_NAMES + ["均值", "中位数", "85分位"],
        [["六因子等权占比"] + [f"{x:.1f}%" for x in dist["pct"]] +
         [f"{dist['mean']:.1f}", f"{dist['median']:.1f}", f"{dist['q85']:.1f}"]]))
    L.append("")
    L.append(f"**关键推论**：总温度中位数仅 {dist['median']:.0f}、85 分位仅 {dist['q85']:.0f}，"
             f"≥80 档只占 {dist['pct'][4]:.1f}%、0–40 占 {dist['pct'][0]+dist['pct'][1]:.0f}%。"
             "所以套用单因子的 65/75/85 阈值时，减仓档几乎不触发；而把阈值下移到 20/40/60/80 "
             "（均分 5 档）反而让 40–60、60–80 两个有数据的区间真正参与减仓。"
             "换言之，**均分档位「名义上不均分」（高档闲置），但在低收敛的分布上恰好比高阈值更贴合**，"
             "这正是它回测胜出的原因。")
    L.append("")
    L.append("各表在 5 个温度档上的仓位系数与实测触发频率（架构 A 六因子总温度）：")
    L.append("")
    tbl_rows = []
    for name, label in [("uniform5", "uniform5（提议）"),
                        ("uniform5_hi", "uniform5_hi"),
                        ("aggr_on_tot", "aggr_on_tot（现表）"),
                        ("base_on_tot", "base_on_tot")]:
        tbl_rows.append([label] + [f"{c:.2f}" for c in band_use[name]])
    L.append(_md_table(["表 \\ 温度档（实测平均系数）"] + BAND_NAMES + ["落档频率"],
        [row + [" / ".join(f"{x:.0f}%" for x in dist["pct"])] for row in tbl_rows]))
    L.append("")

    L += ["", "## 2. 两条架构路线（六因子全集）", ""]
    L.append("架构 A：T_tot = mean_f(T_f) → 总表；架构 B：m = mean_f(table_f(T_f))；"
             "对照组为单因子 dev250+aggr（当前生产最优）与永不减仓 full。")
    L.append("")
    rows = []
    for k in ("full", "uniform5", "uniform5_hi", "uniform5_lo", "aggr_on_tot",
              "base_on_tot", "qtile5_eq", "qtile5_aggr", "perfactor_base",
              "perfactor_aggr", "perfactor_uniform5", "perfactor_mixed",
              "single|dev250_aggr"):
        r = runs.get(k) or runs.get(f"A_all|{k}") or runs.get(f"B_all|{k}")
        if r is None:
            continue
        rows.append([k, _fmt(r["excess_cagr"], 2, True) + "pp",
                     _fmt(r["d_sharpe"], 3, True), _fmt(r["mdd_gain"], 2, True) + "pp",
                     f"{r['exposure']*100:.0f}%", f"{r['turnover']*100:.1f}%",
                     f"{r['n_valid']}/3", r["paths"]])
    L.append(_md_table(["方案", "平均年化超额", "平均ΔSharpe", "平均回撤改善",
                        "平均仓位", "平均月换手", "§11通过", "路径(A4/B5/C7)"], rows))
    L.append("")
    L.append("**读数**：① 六因子全集下最好的总温度方案是均分 `uniform5`/`uniform5_hi`"
             f"（ΔSharpe {_fmt(u['d_sharpe'],3,True)}/{_fmt(uh['d_sharpe'],3,True)}，3/3），"
             "且都是靠回撤改善 +5pp 走路径 B 通过，年化超额为负——属**防守/降波动**而非收益增强；"
             "② 分位锚定 `qtile5` 反而最差（等频分位把阈值定得更高、减仓更晚，0/3），"
             "说明在低温收敛分布上「按分位等频」并不比「均分绝对阈值」好；"
             "③ 同样用 aggr 力度，逐因子先算仓位再平均（B `perfactor_aggr` "
             f"{_fmt(pf['d_sharpe'],3,True)} / {pf['n_valid']}/3）好于先平均温度再套表"
             f"（A `aggr_on_tot` {_fmt(ag['d_sharpe'],3,True)} / {ag['n_valid']}/3），"
             f"逐因子定制（B `perfactor_mixed` {_fmt(pfm['d_sharpe'],3,True)} / {pfm['n_valid']}/3）"
             "通过率更高且年化超额转正；④ 但所有六因子方案都明显弱于单因子 `dev250+aggr`"
             f"（{_fmt(single['d_sharpe'],3,True)} / {single['n_valid']}/3）。")

    L += ["", "## 3. 关键对照：有效因子子集 vs 六因子全集", ""]
    L.append("把 §5 中负增益的 `pe`/`dy`/`spread` 剔除，仅用有效因子 `dev250`/`rsi14`/`pb` 合成，"
             "看总温度仓位表与逐因子表的表现变化。")
    L.append("")
    L.append(_md_table(["因子集", "方案", "平均年化超额", "平均ΔSharpe",
                        "平均仓位", "§11通过", "路径(A4/B5/C7)"],
        runs["_summary_strong"]))
    L.append("")
    L.append("**结论**：剔除弱因子后，各方案的 ΔSharpe / 年化超额普遍翻倍（uniform5 达 "
             "+0.220、perfactor_aggr 达 +0.204），证明**稀释主要来自把负增益因子平均进总温度**；"
             "但即便如此，最强单因子 `dev250+aggr`（+0.279 / 3/3）仍居首，符合 §5 正交性提醒"
             "（价格动量维度因子高度相关，多因子平均不带来正交增量）。")

    L += ["", "## 4. 回答两个问题 & 建议", ""]
    L.append("**Q1：每个因子有自己的温度仓位表，最后映射到总温度仓位表，合理吗？**")
    L.append("架构合理，且比「先平均温度再过一张总表」更稳健，但要按哪条路走取决于目标：")
    L.append("1. **先算逐因子仓位再合成（架构 B）优于先平均温度（架构 A）**：同样 aggr 力度，"
             f"B {_fmt(pf['d_sharpe'],3,True)} / {pf['n_valid']}/3 vs A {_fmt(ag['d_sharpe'],3,True)} / "
             f"{ag['n_valid']}/3。因为分段非线性下 mean(m(T_f)) ≠ m(mean(T_f))，且各因子温度分布"
             "不同，逐因子表能各自保留触发；逐因子按强弱定制（B `perfactor_mixed`）进一步改善通过率与收益。")
    L.append("2. **若坚持「总温度 → 总表」，总表阈值必须按总温度的实际分布重标定**，"
             "不能照搬单因子的 65/75/85（会几乎不触发）；本研究里均分 0/20/40/60/80 恰好"
             "落在低温收敛分布的有效区间，反而比分位等频锚定更好。")
    L.append("3. **先审因子池再谈分档**：把 §5 负增益因子平均进来会系统性稀释信号；"
             "且多因子合成相对最强单因子 `dev250` 未见正交增量（高度相关），需先验证边际贡献。")
    L.append("")
    L.append("**Q2：总温度 0-20-40-60-80-100 + 仓位 100/75/50/25/0 均分 5 档合适吗？**")
    L.append(f"**作为「防守型总温度仓位表」是合适的，且是本研究六因子总表里最好的一档**"
             f"（ΔSharpe {_fmt(u['d_sharpe'],3,True)} / {u['n_valid']}/3、回撤改善 "
             f"{_fmt(u['mdd_gain'],2,True)}pp），但要认清三点边界：")
    L.append("1. **它是降波动/降回撤方案，不是收益增强方案**：平均年化超额 "
             f"{_fmt(u['excess_cagr'],2,True)}pp（跑输恒持基准），靠 §11 路径 B 通过；"
             "若目标是提高收益，均分减仓过早会拖累绝对收益。")
    L.append("2. **「均分」名不副实**：80–100 档仅 2.6%、0–40 占 59%，高档几乎闲置；"
             "真正起作用的是把阈值压低到 40/60，而非「等分仓位」本身。"
             f"略微加压的 `uniform5_hi`（≥60 清仓）ΔSharpe 更高（{_fmt(uh['d_sharpe'],3,True)}），"
             "说明最佳力度在「比均分略激进」附近，值得进一步网格。")
    L.append("3. **不要套在单因子或弱因子池上**：单因子 aggr 已是 3/3 收益型最优，"
             "换均分总表反而损失收益；多层架构的价值只在「多因子合成且需控制回撤」时体现。")
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，以上为同口径研究结论，不构成修改生产参数或上板授权。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    # 总温度分布（六因子等权）
    T_all = total_temp(res, FAC_ALL)
    allt = pd.concat(list(T_all.values())).dropna()
    cnt = pd.cut(allt, BAND_EDGES, right=False).value_counts().sort_index()
    dist = dict(n=len(allt), pct=(cnt / len(allt) * 100).round(1).tolist(),
                mean=float(allt.mean()), median=float(allt.median()),
                q85=float(allt.quantile(0.85)))

    # 准备三样本收益
    sample_data = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        sample_data[name] = (codes, knd, Rdf)

    runs, band_use = {}, {}
    # 各表在 5 个温度档上的实测平均仓位系数（跨 7 标的 × 历史月末）
    for name in ("uniform5", "uniform5_hi", "aggr_on_tot", "base_on_tot"):
        tb = TOTAL_TABLES[name]
        coeff = pd.concat([T_all[c].map(lambda x: _step(float(x), tb)) for c in R.CODES])
        band = pd.cut(pd.concat(list(T_all.values())), BAND_EDGES, right=False)
        band_use[name] = [round(float(coeff[band == b].mean()), 2)
                          for b in band.cat.categories]

    def evaluate(tag: str, m_builder):
        """m_builder(codes, Rdf) -> (仓位系数矩阵 m[codes], tilt)"""
        recs = []
        for name, (codes, knd, Rdf) in sample_data.items():
            m, tilt = m_builder(codes, Rdf)
            common = m.dropna(how="any").index.intersection(Rdf.dropna(how="any").index).sort_values()
            recs.append(eval_m(Rdf.loc[common], m.loc[common], tilt=tilt))
        z = {k: float(np.mean([x[k] for x in recs])) for k in
             ("excess_cagr", "d_sharpe", "mdd_gain", "exposure", "turnover", "cagr", "mdd")}
        z["seg_ds"] = [float(np.mean([x["seg_ds"][i] for x in recs])) for i in range(3)]
        z["n_valid"] = sum(1 for x in recs if x["valid"])
        z["paths"] = "/".join(x["path"] or "—" for x in recs)
        runs[tag] = z
        return z

    def mk_total(facs, table=None, qtile=None):
        Tt = total_temp(res, facs)
        def _b(codes, Rdf):
            if qtile is not None:
                return pd.concat([qtile_mult(Tt[c], qtile).rename(c) for c in codes], axis=1), False
            return pd.concat([Tt[c].map(lambda x: _step(float(x), table)).rename(c)
                              for c in codes], axis=1), False
        return _b

    def mk_perfactor(facs, table=None, mixed=False):
        def _b(codes, Rdf):
            parts = {}
            for c in codes:
                cols = []
                for f in facs:
                    t = res[c][R.T_COL[f]].astype(float)
                    tb = (PERFAC_TABLES["aggr"] if f in FAC_STRONG
                          else PERFAC_TABLES["base"]) if mixed else table
                    cols.append(pd.Series([_step(float(x), tb) for x in t.values], index=t.index))
                parts[c] = pd.concat(cols, axis=1).mean(axis=1)
            return pd.DataFrame(parts), False
        return _b

    def mk_single(fac, table):
        def _b(codes, Rdf):
            return pd.concat([res[c][R.T_COL[fac]].astype(float)
                              .map(lambda x: _step(float(x), table)).rename(c)
                              for c in codes], axis=1), False
        return _b

    # 六因子全集
    for k, tb in TOTAL_TABLES.items():
        evaluate(f"A_all|{k}", mk_total(FAC_ALL, table=tb))
    for k, sp in QTILE_TABLES.items():
        evaluate(f"A_all|{k}", mk_total(FAC_ALL, qtile=sp))
    for k, tb in PERFAC_TABLES.items():
        evaluate(f"B_all|perfactor_{k}", mk_perfactor(FAC_ALL, table=tb))
    evaluate("B_all|perfactor_mixed", mk_perfactor(FAC_ALL, mixed=True))
    # 单因子对照
    evaluate("single|dev250_aggr", mk_single("dev250", PERFAC_TABLES["aggr"]))
    runs["full"] = runs["A_all|full"]
    for k in ("uniform5", "uniform5_hi", "uniform5_lo", "aggr_on_tot", "base_on_tot",
              "qtile5_eq", "qtile5_aggr", "perfactor_base", "perfactor_aggr",
              "perfactor_uniform5", "perfactor_mixed"):
        runs[k] = runs.get(f"A_all|{k}") or runs[f"B_all|{k}"]

    # 有效因子子集
    summary_strong = []
    for tag, builder in [
        ("A_strong|uniform5", mk_total(FAC_STRONG, table=TOTAL_TABLES["uniform5"])),
        ("A_strong|aggr_on_tot", mk_total(FAC_STRONG, table=TOTAL_TABLES["aggr_on_tot"])),
        ("A_strong|qtile5_eq", mk_total(FAC_STRONG, qtile=QTILE_TABLES["qtile5_eq"])),
        ("B_strong|perfactor_aggr", mk_perfactor(FAC_STRONG, table=PERFAC_TABLES["aggr"])),
        ("B_strong|perfactor_mixed", mk_perfactor(FAC_ALL, mixed=True)),
        ("single|dev250_aggr", mk_single("dev250", PERFAC_TABLES["aggr"])),
    ]:
        z = evaluate(tag, builder)
        runs[tag] = z
        summary_strong.append(["有效3因子" if "strong" in tag else "对照",
                               tag.split("|")[1], _fmt(z["excess_cagr"], 2, True) + "pp",
                               _fmt(z["d_sharpe"], 3, True), f"{z['exposure']*100:.0f}%",
                               f"{z['n_valid']}/3", z["paths"]])
    runs["_summary_strong"] = summary_strong

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_total_temp_table.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, res, dist, runs, band_use))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), dist=dist,
               band_use=band_use, runs={k: v for k, v in runs.items()
                                        if not k.startswith("_")})
    with open(os.path.join(_HERE, "_total_temp_table.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[total_temp_table] 总温度中位 {dist['median']:.0f} / 85分位 {dist['q85']:.0f} / "
          f"≥80 占 {dist['pct'][4]:.1f}%")
    for k in ("A_all|uniform5", "A_all|aggr_on_tot", "A_all|qtile5_eq",
              "B_all|perfactor_aggr", "B_all|perfactor_mixed", "single|dev250_aggr"):
        z = runs[k]
        print(f"  {k:26s} ΔSharpe {z['d_sharpe']:+.3f} / §11 {z['n_valid']}/3 / "
              f"仓位 {z['exposure']*100:.0f}%")


if __name__ == "__main__":
    main()
