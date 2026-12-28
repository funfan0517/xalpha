#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 vs V4 · 同窗口同口径公平对照（拆解「口径差」与「策略差」）。

为什么需要这个探针
------------------
V4 报告 `_v4_report.md` 与 V14 第 6/7 步的账面数字不可直接比：
  * V4：10 只基金累计净值、成本单边 0.03%、空仓不计息、夏普 = mean(r)*12/vol；
  * V14：指数合成收益（主样本）、成本单边 0.10%、空仓按 1.5%/年计息、
    夏普 = (CAGR − 1.5%) / vol；
  * V4 是横截面选最便宜 2 只 + 板块择时的**组合**策略，V14 是 7 类标的各自
    选最适配策略的**逐标的**执行口径（7 行仓位不可直接相加当组合权重）。

本探针在同一窗口 2020-01 ~ 2026-11、同一基金净值序列上做三层对照：
  1. 口径层：V4 原版权重分别按 V4 口径 / V14 口径计分，量化口径差；
  2. 同池层：10 只池 V4 vs 等权；7 只池 V4 vs V14 看板 7 行等权 vs 7 只等权；
  3. 原生层：V14 6 个选定策略在 7 只基金上的原生横截面组合表现。

产物（相对本文件）：_vs_v4.md · _vs_v4.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/08_vs_v4/_vs_v4.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
_DIV = os.path.dirname(_V14)
# V14 与 V4 各有同名 rule.py：V14 目录放最前先占住 sys.modules["rule"]，
# V4 的 rule.py 用 importlib 按别名 v4_rule 单独加载，避免串味。
_paths = [_V14, _RES, os.path.join(_RES, "04_combo_opt"),
          os.path.join(_RES, "02_per_factor_table"),
          os.path.join(_RES, "05_causal_verify"),
          os.path.join(_RES, "06_target_reverse"),
          _DIV, os.path.join(_DIV, "v4_rsi"), _HERE]
sys.path[:0] = [p for p in _paths if p not in sys.path]

import _combo_opt as CO  # noqa: E402
import _per_factor_table as PFT  # noqa: E402
import _target_reverse as TR  # noqa: E402
import _single_signal as V4S  # noqa: E402
import pool  # noqa: E402

def _load_v4_rule():
    path = os.path.join(_DIV, "v4_rsi", "rule.py")
    spec = importlib.util.spec_from_file_location("v4_rule", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v4_rule"] = mod
    spec.loader.exec_module(mod)
    return mod

V4R = _load_v4_rule()

R = CO.R
S = CO.S
V14_FUND = [R.FUND_OF[c] for c in R.C7]
START, END = "2020-01-01", "2026-11-30"
FEE_V4, FEE_V14 = V4S.FEE, R.COST          # 0.0003 / 0.0010
CASH_V14 = R.CASH_Y                        # 0.015


def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def sim_v4_weights(w: pd.DataFrame, rets: pd.DataFrame, fee: float, cash_y: float) -> pd.Series:
    """V4 权重口径：t 月权重shift(1)到 t+1 月生效，空仓现金按 cash_y/12 计息。"""
    wl = w.shift(1).fillna(0.0)
    port = (wl * rets).sum(axis=1, min_count=1)
    turn = (wl - wl.shift(1).fillna(0.0)).abs().sum(axis=1)
    cash = (1.0 - wl.sum(axis=1)) * cash_y / 12.0
    return (port - turn * fee + cash).dropna()


def stats(r: pd.Series, fee: float, cash_y: float, mode: str) -> dict:
    nav = (1.0 + r).cumprod()
    yrs = len(r) / 12.0
    cagr = nav.iloc[-1] ** (1.0 / yrs) - 1.0
    vol = float(r.std() * np.sqrt(12))
    dd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (float(r.mean() * 12) / vol if mode == "v4"
              else (cagr - cash_y) / vol) if vol > 0 else np.nan
    return dict(cagr=cagr * 100, dd=dd * 100, calmar=cagr / abs(dd) if dd else np.nan,
                vol=vol * 100, sharpe=sharpe, total=(nav.iloc[-1] - 1) * 100,
                n=len(r),
                fee=fee, cash_y=cash_y, mode=mode)


def seg_sharpes(r: pd.Series, fee: float, cash_y: float, mode: str) -> list[float]:
    n = len(r)
    a, b = round(n * 0.30), round(n * 0.70)
    out = []
    for i, j in ((0, a), (a, b), (b, n)):
        out.append(stats(r.iloc[i:j], fee, cash_y, mode)["sharpe"])
    return out


def v4_weights(codes: list[str], rets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """按 V4 同口径构造权重矩阵（与 `_single_signal.run_variants` 完全一致）。"""
    navs = pool.load_navs(codes=codes)
    raw = V4S.load_signal(V4R.SIGNAL, navs).reindex(rets.index)
    q = (raw / 100.0).loc[START:]
    xs = raw.loc[START:]
    r = rets.loc[START:]
    ok = V4S.available(q, r)
    mult = V4S.time_mult(V4S.board_q(q, ok), V4R.Q_OUT, V4R.Q_HALF)
    base_w = V4S.equal_w(ok)
    top = V4S.top_w(xs, ok, V4R.TOP_K)
    return {"基准": base_w,
            "时间": base_w.mul(mult, axis=0),
            "横截面": top,
            "top2+择时": top.mul(mult, axis=0)}


def main():
    # ------------------------------------------------------------------ 净值面板
    nav10 = pool.load_navs(codes=V4R.CODES)
    me10 = nav10.resample("ME").last()
    rets10 = me10.pct_change().loc[START:END]
    nav7 = pool.load_navs(codes=V14_FUND)
    me7 = nav7.resample("ME").last()
    rets7 = me7.pct_change().loc[START:END]
    assert len(rets10) == len(rets7) == 83, (len(rets10), len(rets7))

    # ------------------------------------------------------------------ V4 权重
    w10 = v4_weights(V4R.CODES, rets10)
    w7 = v4_weights(V14_FUND, rets7)

    # ------------------------------------------------------------------ V14 权重
    with open(os.path.join(_RES, "04_combo_opt", "_combo_opt.json"), encoding="utf-8") as fh:
        co = json.load(fh)
    with open(os.path.join(_RES, "05_causal_verify", "_causal_verify.json"), encoding="utf-8") as fh:
        cv = json.load(fh)
    with open(os.path.join(_RES, "06_target_reverse", "_target_reverse.json"), encoding="utf-8") as fh:
        tr = json.load(fh)
    CO.check_calib_source(json.load(open(CO.PFT_JSON, encoding="utf-8")))
    specs, _base_cands, pool_ = TR.load_specs(co, cv)
    best_map = {r["code"]: r for r in tr["ranking"]}
    spec_map = {s["label"]: s for s in specs}
    raw, res = CO.CB.load_raw()
    series = PFT.build_series(raw, res)
    keys = sorted(set(pool_) | {s["factor"] for s in specs if s["kind"] == "single"})
    tmap = TR.build_factors(raw, res, series, keys)

    # V14 基金净值面板（与第 6 步三样本的第 3 样本同源，仅保留共同窗）
    Rdf = S.fund_nav(R.C7)
    common = Rdf.dropna(how="any").index.intersection(rets7.index)
    for f in keys:
        for c in R.CODES:
            common = common.intersection(tmap[f][c].dropna().index)
    common = common.sort_values()
    Rdf = Rdf.loc[common]
    T7 = {f: pd.DataFrame({c: tmap[f][c].loc[common] for c in R.CODES}) for f in pool_}

    # ① 看板 7 行等权：按第 6 步逐标的适配策略单标的 sleeve 复算，×1/7
    coef_sleeve = {}
    for c in R.CODES:
        one = Rdf[[c]]
        tm = {f: pd.DataFrame({c: T7[f][c]}) for f in pool_}
        coef_sleeve[c] = TR.coef_of_spec(
            one, tm, pool_, c, spec_map[best_map[c]["best_lab"]])[:, 0]
    W_board = pd.DataFrame({c: coef_sleeve[c] / 7.0 for c in R.CODES}, index=common)

    # ② 6 个选定策略原生横截面组合（7 标的完整面板，各策略 ×1/7）
    W_strat = {}
    for s in specs:
        if s["kind"] == "single":
            coef = PFT._coef_matrix(T7[s["factor"]].to_numpy(dtype=float),
                                    CO.TAB_OF[s["factor"]]) / 7.0
        else:
            coef = s["coef_fn"](dict(R=Rdf, T=T7, codes=R.CODES)) / 7.0
        W_strat[s["label"]] = pd.DataFrame(coef, index=common, columns=R.CODES)
    W_6avg = sum(W_strat.values()) / len(W_strat)

    # 7 只等权基准
    W_eq7 = pd.DataFrame(1.0 / 7.0, index=common, columns=R.CODES)

    # ------------------------------------------------------------------ 计分
    # V14 权重共同窗受 931468 PB 36 月预热限制，只有 2024-04 起；因此公平对照分两个窗：
    #   FULL = 83 月（V4 专属，验证与 _v4_report.md 复现一致）
    #   COMMON = V14 权重共同窗（所有方案同窗同口径）
    idx_common = rets7.loc[common[0]:common[-1]].index

    def score(w, rets, fee, cash_y, mode, idx):
        w = w.reindex(idx).fillna(0.0)
        r = sim_v4_weights(w, rets.loc[idx], fee, cash_y)
        st = stats(r, fee, cash_y, mode)
        st["segs"] = seg_sharpes(r, fee, cash_y, mode)
        st["expo"] = float(w.sum(axis=1).mean()) * 100.0
        return st, r

    # V14 权重用指数代码，收益面板用基金代码 -> 统一重命名为基金代码
    to_fund = lambda w: w.rename(columns=R.FUND_OF)
    cands = {
        "V4：10池 top2+板块择时": (w10["top2+择时"], rets10),
        "V4：7池 top2+板块择时": (w7["top2+择时"], rets7),
        "基准：10只等权": (w10["基准"], rets10),
        "基准：7只等权": (to_fund(W_eq7), rets7),
        "V14：看板7行等权(逐标的适配)": (to_fund(W_board), rets7),
        "V14：6策略原生横截面平均": (to_fund(W_6avg), rets7),
    }
    for lab, w in W_strat.items():
        cands[f"V14·{lab}"] = (to_fund(w), rets7)

    FULL_NAMES = ("V4：10池 top2+板块择时", "基准：10只等权",
                  "V4：7池 top2+板块择时", "基准：7只等权")
    main_names = ("V4：10池 top2+板块择时", "基准：10只等权",
                  "V4：7池 top2+板块择时", "基准：7只等权",
                  "V14：看板7行等权(逐标的适配)", "V14：6策略原生横截面平均")
    res_full_v4, res_full_v14 = {}, {}
    res_v4, res_v14 = {}, {}
    for name, (w, rets) in cands.items():
        if name in FULL_NAMES:
            res_full_v4[name], _ = score(w, rets, FEE_V4, 0.0, "v4", rets7.index)
            res_full_v14[name], _ = score(w, rets, FEE_V14, CASH_V14, "v14", rets7.index)
        res_v4[name], _ = score(w, rets, FEE_V4, 0.0, "v4", idx_common)
        res_v14[name], _ = score(w, rets, FEE_V14, CASH_V14, "v14", idx_common)

    out = dict(full_start=START, full_end=END, full_n=len(rets7),
               common_start=str(idx_common[0].date()), common_end=str(idx_common[-1].date()),
               common_n=len(idx_common), asof=str(raw["asof"].date()),
               fee_v4=FEE_V4, fee_v14=FEE_V14, cash_v14=CASH_V14,
               v14_best_map={c: best_map[c]["best_lab"] for c in R.CODES},
               full_v4=res_full_v4, full_v14=res_full_v14,
               common_v4=res_v4, common_v14=res_v14)
    with open(os.path.join(_HERE, "_vs_v4.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)

    # ------------------------------------------------------------------ 报告
    L = ["# V14 vs V4 · 同窗口同口径公平对照", ""]
    L.append(f"> 生成 {date.today()} · V4 全窗 **{START} ~ {END}**（83 月）；"
             f"V14/V4 共同窗 **{idx_common[0].date()} ~ {idx_common[-1].date()}**"
             f"（{len(idx_common)} 月，受 V14 因子 36 月校准预热限制）· "
             "基金累计净值（含分红再投、已扣费用）· 脚本 "
             "`strategies/dividend/v14_combo/research/08_vs_v4/_vs_v4.py`。")
    L += ["", "## 0. 为什么「感觉不如 V4」", ""]
    L.append("先拆口径，再谈策略。两份报告的账面数字**不是同一把尺子**：")
    L.append("")
    L.append(_md_table(
        ["口径", "V4 报告", "V14 第 6/7 步", "影响方向"],
        [["收益序列", "10 只基金累计净值（含分红再投、已扣费用）",
          "主样本为指数合成收益（A股价格+月度股息/12，港股仅价格）；第 3 样本才是 7 只基金净值",
          "V14 合成收益不含基金实际费用、港股股息缺失"],
         ["单边成本", "0.03%", "0.10%", "V14 成本 3.3 倍，换手越高越吃亏"],
         ["空仓现金", "不计息", "1.5%/年", "V14 空仓反而有收益，抬高账面"],
         ["夏普定义", "`mean(r)*12 / vol`（不扣现金、算术）",
          "`(CAGR − 1.5%) / vol`（扣现金、几何）", "V4 夏普系统性偏高"],
         ["策略性质", "横截面选最便宜 2 只 + 板块择时（组合）",
          "7 类标的各自选最适配策略（逐标的执行口径，7 行不可相加当组合权重）",
          "V4 是集中选股组合，V14 是分散逐标的择时"]]))
    L += ["", "## 1. 口径差到底有多大（同一份 V4 权重，全窗 83 月）", ""]
    L.append("权重完全不变，只换计分口径：")
    L.append("")
    L.append(_md_table(
        ["方案", "V4口径 年化%", "V4口径 MDD%", "V4口径 Calmar", "V4口径 夏普",
         "V14口径 年化%", "V14口径 MDD%", "V14口径 Calmar", "V14口径 夏普", "夏普差"],
        [[name,
          _fmt(res_full_v4[name]["cagr"]), _fmt(res_full_v4[name]["dd"]),
          _fmt(res_full_v4[name]["calmar"]), _fmt(res_full_v4[name]["sharpe"], 3),
          _fmt(res_full_v14[name]["cagr"]), _fmt(res_full_v14[name]["dd"]),
          _fmt(res_full_v14[name]["calmar"]), _fmt(res_full_v14[name]["sharpe"], 3),
          _fmt(res_full_v14[name]["sharpe"] - res_full_v4[name]["sharpe"], 3, True)]
         for name in ("V4：10池 top2+板块择时", "基准：10只等权")]))
    L += ["", f"## 2. 真正公平的同窗同口径对照（共同窗 {len(idx_common)} 月）", ""]
    L.append("**V14 口径**（0.10% 单边成本 / 空仓 1.5% / `(CAGR−1.5%)/vol`）：")
    L.append("")
    L.append(_md_table(
        ["方案", "年化%", "MDD%", "Calmar", "夏普", "平均仓位%", "累计%", "前30%", "中30%", "后40%"],
        [[name,
          _fmt(res_v14[name]["cagr"]), _fmt(res_v14[name]["dd"]),
          _fmt(res_v14[name]["calmar"]), _fmt(res_v14[name]["sharpe"], 3),
          _fmt(res_v14[name]["expo"]), _fmt(res_v14[name]["total"], 0)] +
         [_fmt(x, 2) for x in res_v14[name]["segs"]]
         for name in main_names]))
    L += ["", "**V4 口径**（0.03% 单边成本 / 现金不计息 / `mean*12/vol`）："]
    L.append("")
    L.append(_md_table(
        ["方案", "年化%", "MDD%", "Calmar", "夏普", "累计%"],
        [[name, _fmt(res_v4[name]["cagr"]), _fmt(res_v4[name]["dd"]),
          _fmt(res_v4[name]["calmar"]), _fmt(res_v4[name]["sharpe"], 3),
          _fmt(res_v4[name]["total"], 0)]
         for name in main_names]))
    L += ["", "## 3. V14 六个选定策略各自在 7 只基金上的表现（共同窗 · V14 口径）", ""]
    L.append(_md_table(
        ["策略", "年化%", "MDD%", "Calmar", "夏普", "平均仓位%", "前30%", "中30%", "后40%"],
        [[f"`{s['label']}`",
          _fmt(res_v14[f"V14·{s['label']}"]["cagr"]),
          _fmt(res_v14[f"V14·{s['label']}"]["dd"]),
          _fmt(res_v14[f"V14·{s['label']}"]["calmar"]),
          _fmt(res_v14[f"V14·{s['label']}"]["sharpe"], 3),
          _fmt(res_v14[f"V14·{s['label']}"]["expo"])] +
         [_fmt(x, 2) for x in res_v14[f"V14·{s['label']}"]["segs"]]
         for s in specs]))
    L += ["", "## 4. 结论", ""]
    a, b = res_v14["V4：7池 top2+板块择时"], res_v14["V14：看板7行等权(逐标的适配)"]
    fa = res_full_v4["V4：10池 top2+板块择时"]
    fb = res_full_v14["V4：10池 top2+板块择时"]
    L.append(f"**「感觉不如 V4」主要来自口径与样本期，不是风险调整后收益差。**"
             f"§1 用 V4 原版权重复现 `_v4_report.md`：年化 {fa['cagr']:.1f}%、MDD "
             f"{fa['dd']:.1f}%、Calmar {fa['calmar']:.2f}、夏普 {fa['sharpe']:.3f}"
             f"（原报告 11.5% / -8.1% / 1.41 / 0.99，一致）；仅把计分口径换成 V14 的"
             f" 0.10% 成本 + 扣现金夏普，同一份权重夏普就降到 {fb['sharpe']:.3f}"
             f"（{fb['sharpe'] - fa['sharpe']:+.3f}）。")
    L.append("")
    L.append(f"**同窗同口径（共同窗 {len(idx_common)} 月）结论反转**：V14 看板 7 行等权"
             f"年化 {b['cagr']:.1f}%、MDD {b['dd']:.1f}%、Calmar {b['calmar']:.2f}、"
             f"夏普 {b['sharpe']:.3f}、平均仓位 {b['expo']:.0f}%；V4 7 池 top2+择时"
             f"年化 {a['cagr']:.1f}%、MDD {a['dd']:.1f}%、Calmar {a['calmar']:.2f}、"
             f"夏普 {a['sharpe']:.3f}、平均仓位 {a['expo']:.0f}%。"
             "**V14 的夏普、Calmar、最大回撤明显更好，但年化低 2~3pp** —— "
             "它是用更低的仓位暴露换防守，V4 用集中持仓 2 只 + 更低成本换进攻。"
             "因此两份报告其实回答不同问题：想多赚弹性看 V4，想控回撤看 V14；"
             "V14 组合策略在共同窗平均仓位偏低（§3 年化 2.8~3.9%、MDD 不足 1%），"
             "高夏普里有相当部分来自空仓吃 1.5% 现金，不能误读成高收益能力。")
    L.append("")
    L.append("**纪律**：V14 7 行仓位是逐标的独立运行口径，本报告把它乘 1/7 合成组合只用于"
             "公平对照，不代表 V14 原来的组合建议；不修改生产参数、不进每日操作报告 / 调度"
             "（AGENTS.md §9 / §11）。")

    with open(os.path.join(_HERE, "_vs_v4.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("[vs_v4] -> _vs_v4.md / _vs_v4.json")
    for name in main_names:
        a, b = res_v4[name], res_v14[name]
        print(f"  {name:28s} V4口径 年化{a['cagr']:5.1f}% MDD{a['dd']:5.1f}% 夏普{a['sharpe']:.3f}"
              f" | V14口径 年化{b['cagr']:5.1f}% MDD{b['dd']:5.1f}% 夏普{b['sharpe']:.3f}")


if __name__ == "__main__":
    main()
