#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V15 · 横截面 xs1 改 xs2 实测（研究探针，不修改生产参数 / 不上看板）。

运行：python strategies/dividend/v15_amt_dd_xs1/research/xs2/_xs2.py
产物（相对本文件）：_xs2.md · _xs2.json

口径：
  * 只改 XS_K（1 -> 2，可选 3），温度、分位闸阈值（基于 Q̄ 与 k 无关）、成本、样本与
    评估窗全部保持 V15 原口径；xs2 即池内最冷的 2 只各拿 0.5 × 闸档，其余现金。
  * 改动有效性按 AGENTS.md §11，以 xs1 为基准判定 xs2（三段夏普差、全样本 ΔSharpe
    > +0.1、MDD 不恶化超 2pp、平均仓位 ≥ 20%；或路径 B 回撤改善型）。
  * 同步测日频严移 / 20 日均下的 xs2，检验分散持仓能否缓解日频换手抖动。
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
_V15 = os.path.dirname(_RES)
_DIV = os.path.dirname(_V15)
ROOT = os.path.dirname(os.path.dirname(_DIV))
for p in (_V15, os.path.join(_RES, "daily_freq")):
    if p not in sys.path:
        sys.path.insert(0, p)

import engine as E  # noqa: E402
import rule  # noqa: E402
from _daily_freq import (  # noqa: E402
    DAYS_Y, DailyData, build_daily_samples, daily_raw, daily_temp,
    eval_d, eval_month_as_d, simulate_d, perf_d,
)

OUT_MD = os.path.join(_HERE, "_xs2.md")
OUT_JSON = os.path.join(_HERE, "_xs2.json")


def weights_k(Q: pd.DataFrame, k: int) -> pd.DataFrame:
    """与 E.weights_df 逐字段同口径，仅把 XS_K 换成 k。"""
    xbar = Q.mean(axis=1)
    c_thr, h_thr = E.qgate_thr(xbar)
    g = E.gate_arr(xbar, c_thr, h_thr)
    W = E.xs_arr(Q, k) * g[:, None]
    df = pd.DataFrame(W, index=Q.index, columns=Q.columns)
    df.attrs.update(c_thr=c_thr, h_thr=h_thr, gate=g, xbar=xbar)
    return df


def judge_change(s_base: pd.Series, s_new: pd.Series, ann: int,
                 expo_base: float, expo_new: float) -> dict:
    """AGENTS.md §11：以 s_base 为基准判定 s_new 是否算有效提升。"""
    p1 = E.perf(s_base) if ann == 12 else perf_d(s_base)
    p2 = E.perf(s_new) if ann == 12 else perf_d(s_new)
    segs = []
    for a, b in E.seg_bounds(len(s_base)):
        if b - a < 3:
            segs.append(np.nan)
            continue
        q1 = E.perf(s_base.iloc[a:b]) if ann == 12 else perf_d(s_base.iloc[a:b])
        q2 = E.perf(s_new.iloc[a:b]) if ann == 12 else perf_d(s_new.iloc[a:b])
        segs.append(q2["sharpe"] - q1["sharpe"])
    ds = p2["sharpe"] - p1["sharpe"]
    dmdd = p2["mdd"] - p1["mdd"]
    fine = all(np.isfinite(x) for x in segs)
    a_ok = bool(fine and all(x > 0 for x in segs) and ds > rule.PATH_A_FULL_DELTA
                and dmdd >= -rule.MDD_WORSE_PP and expo_new >= rule.EXPO_FLOOR)
    b_ok = bool(fine and all(x > -0.1 for x in segs) and ds > -0.1
                and dmdd > rule.PATH_B_MDD_GAIN_PP and expo_new >= rule.EXPO_FLOOR)
    return dict(seg_ds=segs, d_sharpe=ds, d_mdd=dmdd, d_cagr=p2["cagr"] - p1["cagr"],
                expo_base=expo_base, expo_new=expo_new,
                valid=a_ok or b_ok, path="A+B" if (a_ok and b_ok)
                else ("A" if a_ok else ("B" if b_ok else "")))


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def main():
    ctx = E.load_context()
    m_samples = E.build_samples(ctx)
    dd = DailyData()

    # fail-fast：k=1 必须与 v15.engine.coef_of 完全一致
    for name, ms in m_samples.items():
        d1 = weights_k(ms["Q"], 1).to_numpy(dtype=float)
        d0 = E.coef_of(ms["Q"])
        if not np.allclose(d1, d0):
            raise RuntimeError(f"k=1 与 v15.coef_of 不一致：{name}")

    # 日频 Q（缓存两种：严格平移 / 20 日均）
    d_cache = {}
    for tag, smooth in (("strict", 1), ("ma20", 20)):
        T = daily_temp(daily_raw(dd, amt_smooth=smooth), 1260, 756)
        d_cache[tag] = build_daily_samples(dd, m_samples, T)

    results = {}
    curves = {}
    for k in (1, 2, 3):
        r = {}
        c = {}
        for name, ms in m_samples.items():
            coef = weights_k(ms["Q"], k).to_numpy(dtype=float)
            r[name] = eval_month_as_d(ms["R"], coef)
            c[name] = E.simulate(ms["R"], coef)
        results[f"M_k{k}"] = r
        curves[f"M_k{k}"] = c
    for tag in ("strict", "ma20"):
        for k in (1, 2):
            r = {}
            c = {}
            for name, ds in d_cache[tag].items():
                coef = weights_k(ds["Q"], k).to_numpy(dtype=float)
                r[name] = eval_d(ds["R"], coef, 0.0010)
                c[name] = simulate_d(ds["R"], coef, 0.0010)
            results[f"D_{tag}_k{k}"] = r
            curves[f"D_{tag}_k{k}"] = c
        print(f"[done] 日频 {tag}: k1/k2 均值 ΔSharpe "
              f"{np.mean([results[f'D_{tag}_k1'][n]['d_sharpe'] for n in m_samples]):+.3f} / "
              f"{np.mean([results[f'D_{tag}_k2'][n]['d_sharpe'] for n in m_samples]):+.3f}",
              flush=True)

    names = list(m_samples)
    judge = {}
    for tag, ann in (("M", 12), ("D_strict", DAYS_Y), ("D_ma20", DAYS_Y)):
        for name in names:
            judge[f"{tag}|{name}"] = judge_change(
                curves[f"{tag}_k1"][name], curves[f"{tag}_k2"][name], ann,
                results[f"{tag}_k1"][name]["exposure"], results[f"{tag}_k2"][name]["exposure"])

    def _avg(key, field):
        return float(np.mean([results[key][n][field] for n in names]))

    L = ["# V15 · 横截面 xs1 改 xs2 实测", ""]
    L.append(f"> 生成 {date.today()} · 脚本 `strategies/dividend/v15_amt_dd_xs1/research/xs2/_xs2.py`"
             " · 研究产物，不修改 v15 生产参数、不上看板。仅改 `XS_K`，温度/闸阈值/成本/样本同 V15。")
    L += ["", "## 1. 月频：k=1 / 2 / 3 逐样本与均值", ""]
    rows = []
    for key in ("M_k1", "M_k2", "M_k3"):
        for name in names:
            r = results[key][name]
            rows.append([key, name, _fmt(r["cagr"]), _fmt(r["mdd"]),
                         _fmt(r["sharpe"], 3), _fmt(r["d_sharpe"], 3, True),
                         _fmt(r["excess_cagr"], 2, True), _fmt(r["exposure"] * 100),
                         _fmt(r["ann_turnover"] * 100, 0), r["path"]])
        rows.append([f"**{key} 均值**", "—", _fmt(_avg(key, "cagr")), _fmt(_avg(key, "mdd")),
                     _fmt(_avg(key, "sharpe"), 3), _fmt(_avg(key, "d_sharpe"), 3, True),
                     _fmt(_avg(key, "excess_cagr"), 2, True),
                     _fmt(_avg(key, "exposure") * 100), _fmt(_avg(key, "ann_turnover") * 100, 0),
                     "/".join(results[key][n]["path"] or "—" for n in names)])
    L.append(_md_table(["变体", "样本", "年化%", "MDD%", "夏普", "ΔSharpe", "超额pp",
                        "仓位%", "年换手%", "§11"], rows))
    L += ["", "## 2. §11 判定：月频 xs2 相对 xs1 是否算有效提升", ""]
    rows = []
    for name in names:
        j = judge[f"M|{name}"]
        rows.append([name] + [_fmt(x, 3, True) for x in j["seg_ds"]]
                    + [_fmt(j["d_sharpe"], 3, True), _fmt(j["d_mdd"], 2, True),
                       _fmt(j["d_cagr"], 2, True), _fmt(j["expo_new"] * 100),
                       "✅" if j["valid"] else "❌", j["path"] or "—"])
    L.append(_md_table(["样本", "前30%Δ夏普", "中30%Δ夏普", "后40%Δ夏普", "全样本Δ夏普",
                        "MDD差pp", "年化差pp", "仓位%", "§11通过", "路径"], rows))
    L.append("")
    L.append("判据：三段夏普差全 > 0、全样本 ΔSharpe > +0.1、MDD 恶化不超过 2pp、"
             "仓位 ≥ 20%（路径 A）；或三段/全样本 ΔSharpe > −0.1 且 MDD 改善 > 5pp（路径 B）。")
    L += ["", "## 3. 日频下 xs2 能否缓解换手抖动（对照）", ""]
    rows = []
    for tag in ("strict", "ma20"):
        for k in (1, 2):
            key = f"D_{tag}_k{k}"
            rows.append([key, _fmt(_avg(key, "cagr")), _fmt(_avg(key, "mdd")),
                         _fmt(_avg(key, "sharpe"), 3), _fmt(_avg(key, "d_sharpe"), 3, True),
                         _fmt(_avg(key, "excess_cagr"), 2, True),
                         _fmt(_avg(key, "ann_turnover") * 100, 0),
                         "/".join(results[key][n]["path"] or "—" for n in names)])
    L.append(_md_table(["变体(三样本均值)", "年化%", "MDD%", "夏普", "ΔSharpe", "超额pp",
                        "年换手%", "§11"], rows))
    L += ["", "## 4. 结论", ""]
    j_avg = lambda f: float(np.mean([judge[f"M|{n}"][f] for n in names]))
    L.append(f"1. 月频 xs2 相对 xs1：三样本均值 ΔSharpe "
             f"{_avg('M_k1', 'd_sharpe'):+.3f} → {_avg('M_k2', 'd_sharpe'):+.3f}"
             f"（差 {j_avg('d_sharpe'):+.3f}），年化 {_avg('M_k1', 'cagr'):.2f}% → "
             f"{_avg('M_k2', 'cagr'):.2f}%（差 {j_avg('d_cagr'):+.2f}pp），"
             f"MDD {_avg('M_k1', 'mdd'):.2f}% → {_avg('M_k2', 'mdd'):.2f}%"
             f"（差 {j_avg('d_mdd'):+.2f}pp），年换手 "
             f"{_avg('M_k1', 'ann_turnover')*100:.0f}% → {_avg('M_k2', 'ann_turnover')*100:.0f}%。"
             f"§11 判定：{sum(judge[f'M|{n}']['valid'] for n in names)}/3 通过，"
             "逐样本明细见第 2 节。")
    L.append(f"2. 月频 k=3 均值 ΔSharpe {_avg('M_k3', 'd_sharpe'):+.3f}"
             f"（年换手 {_avg('M_k3', 'ann_turnover')*100:.0f}%），"
             "可看分散度边际趋势。")
    L.append(f"3. 日频下 xs2 把严格平移的 ΔSharpe 从 "
             f"{_avg('D_strict_k1', 'd_sharpe'):+.3f} 变为 {_avg('D_strict_k2', 'd_sharpe'):+.3f}、"
             f"年换手 {_avg('D_strict_k1', 'ann_turnover')*100:.0f}% → "
             f"{_avg('D_strict_k2', 'ann_turnover')*100:.0f}%；"
             f"20 日均下从 {_avg('D_ma20_k1', 'd_sharpe'):+.3f} 变为 "
             f"{_avg('D_ma20_k2', 'd_sharpe'):+.3f}。")

    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(generated=str(date.today()), results=results, judge=judge,
                       samples={k: dict(start=v["start"], end=v["end"], n=v["n"])
                                for k, v in m_samples.items()}),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"[v15:xs2] 报告 -> {os.path.relpath(OUT_MD, ROOT)}")


if __name__ == "__main__":
    main()
