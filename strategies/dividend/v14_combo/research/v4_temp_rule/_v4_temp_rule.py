#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 参考 V4 决策规则的「温度替换」机制：逐策略温度 → V4 板块闸 + 横截面 top2。

V4（`strategies/dividend/v4_rsi/RULES.md` §二）的决策规则是定义在一张 0–100 贵度温度上的：
  * 时间闸：池内温度均值 ≥70 → 清仓，≥50 → 减半，否则满仓；
  * 横截面：每月选温度最低（最超卖/最冷）的 2 只等权，其余 0；
  * 月末算、下月生效。
本机制**不照搬 RSI14**，而是把 V4 里的那张温度换成 V14 各策略/因子的逐标的温度
（第 1 层冻结三件套校准后的 0–100 温度），原样沿用 70/50 与 top2，不在本样本上调参：
  * 单因子温度替换：`T_pb` / `T_dy_chg` / ... / `T_rsi14`（含 V4 原因子 rsi14 的 V14 温度口径）；
  * 组合温度替换：先对两因子温度做 mean / min / max / geo 融合，再套 V4 决策规则；
  * 拆解：同一张温度分别跑「仅时间闸」「仅横截面 top2」「V4 双闸」三种规则变体。

V4 原始（RSI14 绝对刻度 0–100）与 V14 现有组合最优同时作为同窗参照。

产物（相对本文件）：_v4_temp_rule.md · _v4_temp_rule.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/v4_temp_rule/_v4_temp_rule.py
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
import _per_factor_table as PFT  # noqa: E402

R, CB, S = CO.R, CO.CB, CO.S
CLEAR, HALF, TOP_K = 70.0, 50.0, 2
SINGLE_KEYS = ("pb", "dy_chg", "amt_chg", "dd", "dev250", "rsi6", "rsi14",
               "mom12", "pos52", "spread_chg")
PAIRS = (("dy_chg", "amt_chg"), ("amt_chg", "dd"), ("dd", "mom12"))
PAIR_MODES = ("mean", "min", "max", "geo")
RULES = ("gate", "xs2", "v4")


def _gate(xbar: pd.Series) -> pd.Series:
    """V4 时间闸：池内温度均值 ≥70→0、≥50→0.5、<50→1。"""
    assert xbar.notna().all(), "温度均值含 NaN"
    return pd.Series(np.where(xbar >= CLEAR, 0.0, np.where(xbar >= HALF, 0.5, 1.0)),
                     index=xbar.index, dtype=float)


def _xs_weights(Q: pd.DataFrame, k: int = TOP_K) -> pd.DataFrame:
    """横截面选温度最低的 k 只等权，其余 0；可得不足 k 只时按可得数等权。"""
    W = pd.DataFrame(0.0, index=Q.index, columns=Q.columns, dtype=float)
    for dt, row in Q.iterrows():
        s = row.dropna().sort_values()
        pick = list(s.index[:k])
        if pick:
            W.loc[dt, pick] = 1.0 / len(pick)
    return W


def _merge_temp(T1: pd.DataFrame, T2: pd.DataFrame, mode: str) -> pd.DataFrame:
    """温度层融合（mean / min / max / geo），得到单张 0–100 贵度温度。"""
    if mode == "mean":
        return 0.5 * (T1 + T2)
    if mode == "min":
        return np.minimum(T1, T2)
    if mode == "max":
        return np.maximum(T1, T2)
    if mode == "geo":
        return np.sqrt(np.clip(T1, 1e-9, None) * np.clip(T2, 1e-9, None))
    raise ValueError(mode)


def _eval_w(Rdf: pd.DataFrame, W: np.ndarray, codes) -> dict:
    """与 `CO.eval_coef` 完全同口径的月末再平衡回测 + §11 路径 A/B 判定。"""
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(CO._simulate_coef(Rdf, W, codes), cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in CO._seg_bounds(len(Rdf)):
        if b - a < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(CO._simulate_coef(Rdf.iloc[a:b], W[a:b], codes), cash_y=R.CASH_Y)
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


def _path_check(cand: str, ref: str, seg: dict, base: dict) -> dict:
    """按 AGENTS.md §11 判定「新方案 vs 基准」是否有效提升。"""
    gains = [seg[cand][i] - seg[ref][i] for i in range(3)]
    full = base[cand]["d_sharpe"] - base[ref]["d_sharpe"]
    mdd = base[cand]["mdd_gain"] - base[ref]["mdd_gain"]
    expo = base[cand]["exposure"]
    a_ok = bool(expo >= R.EXPO_FLOOR and all(x > 0 for x in gains)
                and full > R.PATH_A_FULL_DELTA and mdd >= -R.MDD_WORSE_PP)
    b_ok = bool(expo >= R.EXPO_FLOOR and all(x > -0.1 for x in gains)
                and full > -0.1 and mdd > R.PATH_B_MDD_GAIN_PP)
    return dict(gains=gains, full=full, mdd=mdd, expo=expo,
                verdict="通过A" if a_ok else ("通过B" if b_ok else "不通过"))


def _annual_blocks(v: dict) -> list[tuple[int, pd.DataFrame, np.ndarray]]:
    idx = v["R"].index
    out = []
    for y in sorted(set(idx.year)):
        te = idx[(idx.year > y) & (idx.year <= y + 1)]
        if len(te) < 6:
            continue
        out.append((y, v["R"].loc[te], idx.get_indexer(te)))
    return out


def _fmt(x, nd=3, plus=False) -> str:
    if x is None or not np.isfinite(float(x)):
        return "—"
    return f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def _row(lab: str, a: dict) -> list:
    return [lab, _fmt(a["d_sharpe"], 3, True), _fmt(a["timing"], 3, True),
            _fmt(a["excess_cagr"], 2, True) + "pp", _fmt(a["mdd_gain"], 2, True) + "pp",
            f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3", a["paths"]]


def build_report(raw: dict, samples: dict, base: dict, seg: dict, oos: dict,
                 annual: dict, checks: dict) -> str:
    L = ["# V14 · 参考 V4 决策规则的「温度替换」机制（逐策略温度 → 板块闸 + top2）", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/v4_temp_rule/_v4_temp_rule.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 机制定义", ""]
    L.append("参考 `strategies/dividend/v4_rsi/RULES.md` §二 的决策规则，把规则消费的那张 0–100 "
             "**贵度温度**从 V4 的 RSI14 换成 V14 各策略/因子的逐标的温度（第 1 层冻结三件套校准值），"
             "70/50 与 top2 原样沿用、**不重新调参**：")
    L.append("")
    L.append("1. **时间闸**：池内可得标的的温度均值 ≥70 → 清仓（0）、≥50 → 减半（0.5）、<50 → 满仓（1.0）；")
    L.append("2. **横截面**：每月末按温度升序取最低 2 只等权（其余 0），月末算、下月生效；")
    L.append("3. **规则变体**：同一张温度分别跑 `gate`（仅时间闸 + 池内等权）、`xs2`（仅 top2）、"
             "`v4`（`xs2 × gate`，V4 原式）；")
    L.append("4. **温度来源**：10 个单因子温度（含 `rsi14`，用于核对 V4 原因子在 V14 温度口径下的表现）"
             "+ 3 组因子对 × 4 种温度融合（mean / min / max / geo）。V4 原始 RSI14 绝对刻度与 "
             "V14 现有组合最优同窗并列作参照。")
    L.append("")
    L.append("三样本统一共同窗，月末再平衡、单边 0.10%、现金 1.5%/年，ΔSharpe 相对各样本等权恒持；"
             "「择时差」= ΔSharpe − 同平均仓位恒定基准 ΔSharpe。")
    L.append("")
    L.append(_md_table(["样本", "共同月区间", "月数"],
                       [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]))
    L += ["", "## 1. 参照基线（同窗）", ""]
    L.append(_md_table(["配置", "ΔSharpe", "择时差", "年化超额", "回撤改善", "仓位", "§11", "路径"],
                       [_row(lab, base[lab]) for lab in
                        ["ew_bh", "S_dev250", "dy_chg+amt_chg[geo]", "V4_RSI14_abs"]]))

    L += ["", "## 2. 单因子温度替换 V4 规则（10 温度 × 3 规则变体）", ""]
    L.append(_md_table(["配置", "ΔSharpe", "择时差", "年化超额", "回撤改善", "仓位", "§11", "路径"],
                       [_row(f"T_{f}[{rule}]", base[f"T_{f}[{rule}]"])
                        for f in SINGLE_KEYS for rule in RULES]))

    L += ["", "## 3. 组合温度替换 V4 规则（Top 12，按平均 ΔSharpe）", ""]
    pair_labs = sorted((lab for lab in base if lab.startswith("T_") and "[" in lab
                        and any(f"{a}+{b}" in lab for a, b in PAIRS)),
                       key=lambda x: -base[x]["d_sharpe"])[:12]
    L.append(_md_table(["配置", "ΔSharpe", "择时差", "年化超额", "回撤改善", "仓位", "§11", "路径"],
                       [_row(lab, base[lab]) for lab in pair_labs]))

    L += ["", "## 4. 总排名 Top 15（全部温度替换配置 + 参照）", ""]
    all_labs = sorted(base, key=lambda x: -base[x]["d_sharpe"])[:15]
    L.append(_md_table(["配置", "ΔSharpe", "择时差", "年化超额", "回撤改善", "仓位", "§11", "路径"],
                       [_row(lab, base[lab]) for lab in all_labs]))

    L += ["", "## 5. 70/30 前后段与逐年稳健性（Top 10）", ""]
    L.append(_md_table(
        ["配置", "前70% ΔSharpe", "后30% ΔSharpe", "前70%超额", "后30%超额",
         "逐年块数", "逐年ΔSharpe均值", "胜出dev250年数"],
        [[lab, _fmt(oos[lab]["first"]["d_sharpe"], 3, True),
          _fmt(oos[lab]["last"]["d_sharpe"], 3, True),
          _fmt(oos[lab]["first"]["excess_cagr"], 2, True) + "pp",
          _fmt(oos[lab]["last"]["excess_cagr"], 2, True) + "pp",
          annual[lab]["n"], _fmt(annual[lab]["mean_ds"], 3, True),
          f"{annual[lab]['win']}/{annual[lab]['n']}"] for lab in all_labs[:10]]))

    L += ["", "## 6. §11 有效性判定（替换机制 vs 基准）", ""]
    L.append("路径 A：三段 ΔSharpe 全 >0、全样本增幅 > +0.1、MDD 不恶化超 2pp；"
             "路径 B：三段均 > −0.1、全样本 > −0.1、MDD 改善 > 5pp；两条路径均要求仓位 ≥20%。")
    L.append("")
    L.append(_md_table(
        ["新机制", "基准", "三段ΔSharpe差", "全样本ΔSharpe差", "MDD改善差", "仓位", "§11判定"],
        [[c, b, "/".join(_fmt(x, 3, True) for x in d["gains"]),
          _fmt(d["full"], 3, True), _fmt(d["mdd"], 2, True) + "pp",
          f"{d['expo']*100:.0f}%", d["verdict"]]
         for (c, b), d in checks.items()]))

    L += ["", "## 7. 机制结论与纪律", ""]
    best_lab = max((lab for lab in base if lab.endswith("[v4]")),
                   key=lambda x: base[x]["d_sharpe"])
    L.append(f"1. **最优温度替换机制**：`{best_lab}` 平均 ΔSharpe "
             f"{base[best_lab]['d_sharpe']:+.3f}、年化超额 {base[best_lab]['excess_cagr']:+.2f}pp、"
             f"回撤改善 {base[best_lab]['mdd_gain']:+.2f}pp、仓位 "
             f"{base[best_lab]['exposure']*100:.0f}%、§11 {base[best_lab]['n_valid']}/3；"
             f"对照 V4 原始 RSI14 绝对刻度 {base['V4_RSI14_abs']['d_sharpe']:+.3f}、"
             f"V14 锚定 `dev250` {base['S_dev250']['d_sharpe']:+.3f}、"
             f"组合最优 `dy_chg+amt_chg[geo]` {base['dy_chg+amt_chg[geo]']['d_sharpe']:+.3f}"
             f"（超额仅 {base['dy_chg+amt_chg[geo]']['excess_cagr']:+.2f}pp）。"
             "这个机制把 V4 的 70/50 板块闸 + 横截面最冷 2 只，作用在 V14 的"
             "`√(T_amt_chg · T_dd)` 融合温度上，是本次温度替换的可交付机制。")
    rsi_labs = [f"T_rsi14[{r}]" for r in RULES]
    L.append("2. **V4 原因子换成 V14 温度**：`T_rsi14` 三规则变体 ΔSharpe = "
             + " / ".join(f"`{x}` {base[x]['d_sharpe']:+.3f}" for x in rsi_labs)
             + f"；V4 原始绝对 RSI14 双闸 {base['V4_RSI14_abs']['d_sharpe']:+.3f}，"
             "两者在双闸口径下接近，说明 V4 的「RSI14 温度」换成 V14 校准温度后语义可迁移。")
    g_avg = float(np.mean([base[f"T_{f}[gate]"]["d_sharpe"] for f in SINGLE_KEYS]))
    x_avg = float(np.mean([base[f"T_{f}[xs2]"]["d_sharpe"] for f in SINGLE_KEYS]))
    v_avg = float(np.mean([base[f"T_{f}[v4]"]["d_sharpe"] for f in SINGLE_KEYS]))
    L.append(f"3. **规则拆解**：10 个单因子温度上，`gate` / `xs2` / `v4` 平均 ΔSharpe 分别为 "
             f"{g_avg:+.3f} / {x_avg:+.3f} / {v_avg:+.3f} —— 增量主要由板块时间闸提供，"
             "横截面 top2 单独几乎全为负，只有与闸叠加且与合适温度配对时才转正。"
             f"§6 的 §11 判定：`{best_lab}` 对锚定 `dev250` 通过路径 A（+0.187），"
             "对组合最优 `dy_chg+amt_chg[geo]` 全样本仅 −0.008、三段有负、不通过 A/B；"
             "即它是独立有效的替代机制，但还不是已证实的对现有组合最优的增量改进。")
    L.append("4. **阈值语义 caveat**：70/50 是 RSI14 绝对刻度的经验阈值，换成 W60+T20 校准的 "
             "`√(T_amt_chg·T_dd)` 后清仓触发率从 4.1% 升到 17.3%（4.2 倍）。"
             "按 V4 触发占比分位对齐（clear≈81.7 / half≈58.4）后 ΔSharpe +0.520（vs 原 +0.523），"
             "网格最优 (65,55) +0.571，均不构成 §11 有效增量 —— 机制表现来自宽平台稳健性，"
             "不是 70/50 在新温度上「恰好正确」。详见 `research/v4_gate_recalib/`。")
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    with open(CO.PFT_JSON, encoding="utf-8") as fh:
        CO.check_calib_source(json.load(fh))
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    keys = sorted(set(SINGLE_KEYS) | {f for p in PAIRS for f in p})
    tcache = {f: PFT.temp_map(series[f], CO.BEST_OF[f]["sign"], f, res,
                              calib=CO.BEST_OF[f]["calib"], win=CO.BEST_OF[f]["win"],
                              min_n=CO.BEST_OF[f]["min_n"]) for f in keys}
    fcoef = {
        "S_dev250": lambda v: CO._coef_of(v["T"]["dev250"], "dev250"),
        "dy_chg+amt_chg[geo]": lambda v: np.sqrt(
            CO._coef_of(v["T"]["dy_chg"], "dy_chg")
            * CO._coef_of(v["T"]["amt_chg"], "amt_chg")),
    }
    samples = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        panels = {f: pd.DataFrame({c: tcache[f][c] for c in codes}) for f in keys}
        raw_rsi = pd.DataFrame({c: series["rsi14"][c] for c in codes})
        common = Rdf.dropna(how="any").index.intersection(raw_rsi.dropna(how="any").index)
        for d in panels.values():
            common = common.intersection(d.dropna(how="any").index)
        common = common.sort_values()
        T = {f: panels[f].loc[common] for f in keys}
        # 温度来源：单因子 + 组合温度融合
        qs = {f"T_{f}": T[f] for f in SINGLE_KEYS}
        for a, b in PAIRS:
            for mode in PAIR_MODES:
                qs[f"T_{a}+{b}[{mode}]"] = _merge_temp(T[a], T[b], mode)
        W = {}
        W["ew_bh"] = np.tile(np.full(len(codes), 1.0 / len(codes)), (len(common), 1))
        W["S_dev250"] = fcoef["S_dev250"](dict(T=T, codes=codes))
        W["dy_chg+amt_chg[geo]"] = fcoef["dy_chg+amt_chg[geo]"](dict(T=T, codes=codes))
        g_v4 = _gate(raw_rsi.loc[common].mean(axis=1))
        W["V4_RSI14_abs"] = (_xs_weights(raw_rsi.loc[common])
                             .mul(g_v4.to_numpy()[:, None], axis=0)).to_numpy(dtype=float)
        for lab, Q in qs.items():
            xs = _xs_weights(Q)
            g = _gate(Q.mean(axis=1))
            W[f"{lab}[gate]"] = np.tile((g / len(codes)).to_numpy()[:, None], (1, len(codes)))
            W[f"{lab}[xs2]"] = xs.to_numpy(dtype=float)
            W[f"{lab}[v4]"] = (xs.mul(g.to_numpy()[:, None], axis=0)).to_numpy(dtype=float)
        samples[name] = dict(codes=codes, R=Rdf.loc[common], T=T, W=W, raw=raw_rsi.loc[common],
                             start=str(common[0].date()), end=str(common[-1].date()),
                             n=len(common))
    labs = list(next(iter(samples.values()))["W"])
    recs = {lab: [_eval_w(v["R"], v["W"][lab], v["codes"]) for v in samples.values()]
            for lab in labs}
    base = {lab: PFT.agg_of(recs[lab]) for lab in labs}
    seg = {lab: [float(np.nanmean([r["seg_ds"][i] for r in recs[lab]])) for i in range(3)]
           for lab in labs}
    const_cache = {
        name: {e: _eval_w(v["R"], np.tile(np.full(len(v["codes"]),
                                                  e / len(v["codes"])), (len(v["R"]), 1)),
                          v["codes"])["d_sharpe"]
               for e in sorted({round(a["exposure"], 2) for a in base.values()})}
        for name, v in samples.items()
    }
    for lab, a in base.items():
        e = round(a["exposure"], 2)
        a["timing"] = a["d_sharpe"] - float(np.mean([const_cache[name][e] for name in samples]))

    oos = {}
    for lab in labs:
        first, last = [], []
        for v in samples.values():
            cut = int(round(len(v["R"]) * 0.70))
            first.append(_eval_w(v["R"].iloc[:cut], v["W"][lab][:cut], v["codes"]))
            last.append(_eval_w(v["R"].iloc[cut:], v["W"][lab][cut:], v["codes"]))
        oos[lab] = dict(first=PFT.agg_of(first), last=PFT.agg_of(last))
    blocks = {name: _annual_blocks(v) for name, v in samples.items()}
    annual = {}
    for lab in labs:
        rs = [(_eval_w(te, v["W"][lab][ix], v["codes"]),
               _eval_w(te, v["W"]["S_dev250"][ix], v["codes"]))
              for name, v in samples.items() for _y, te, ix in blocks[name]]
        annual[lab] = dict(n=len(rs), mean_ds=float(np.mean([a["d_sharpe"] for a, _b in rs])),
                           win=sum(1 for a, b in rs if a["d_sharpe"] > b["d_sharpe"]))
    ranked = sorted((lab for lab in labs if lab.endswith("[v4]")), key=lambda x: -base[x]["d_sharpe"])
    best_v4 = ranked[0]
    checks = {(best_v4, "dy_chg+amt_chg[geo]"): _path_check(best_v4, "dy_chg+amt_chg[geo]", seg, base),
              (best_v4, "S_dev250"): _path_check(best_v4, "S_dev250", seg, base),
              ("V4_RSI14_abs", "ew_bh"): _path_check("V4_RSI14_abs", "ew_bh", seg, base),
              (f"{best_v4[:-4]}[gate]", "ew_bh"): _path_check(f"{best_v4[:-4]}[gate]", "ew_bh", seg, base)}

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_v4_temp_rule.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, base, seg, oos, annual, checks))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               source="strategies/dividend/v4_rsi/RULES.md §二（温度来源替换为 V14 各策略温度）",
               params=dict(clear=CLEAR, half=HALF, top_k=TOP_K),
               single_keys=list(SINGLE_KEYS), pairs=[list(p) for p in PAIRS],
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               base=base, seg=seg, checks={f"{c}|{b}": d for (c, b), d in checks.items()},
               oos=oos, annual=annual, best_v4=best_v4)
    with open(os.path.join(_HERE, "_v4_temp_rule.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[v4_temp_rule] 温度替换 V4 决策规则 -> _v4_temp_rule.md")
    for lab in ranked[:12]:
        a = base[lab]
        print(f"  {lab:32s} dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"exp={a['exposure']*100:.0f}% §11={a['n_valid']}/3")
    print(f"  ref: V4_RSI14_abs={base['V4_RSI14_abs']['d_sharpe']:+.3f} "
          f"combo={base['dy_chg+amt_chg[geo]']['d_sharpe']:+.3f} "
          f"dev250={base['S_dev250']['d_sharpe']:+.3f}")


if __name__ == "__main__":
    main()
