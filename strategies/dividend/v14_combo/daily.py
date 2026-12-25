#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 7 步：优秀红利标的每日操作执行口径（独立信号文件，不上看板）。

按 `research/06_target_reverse/_target_reverse.json` 固化的「逐标的最优策略」，
用本目录静态缓存的最新可得温度计算每只标的的目标仓位系数、较上一有效观测月末变化与
操作文案；同时给出单因子前三与组合前三的逐标的仓位作为交叉核对。
不联网、不刷新缓存，属于「快照口径」而非当日实时信号。

数据来源仅为本目录缓存（`_factors.load_raw`），不联网、不写数据文件；
产物仅 `daily/_v14_daily_signal.{md,json}`。按 AGENTS.md §9，本策略
`daily.enabled=false`，不进每日操作报告 / 调度。

用法：python strategies/dividend/v14_combo/daily.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT = os.path.join(_HERE, "daily")
_RES = os.path.join(_HERE, "research")
for _p in (_HERE, os.path.join(_RES, "02_per_factor_table"),
           os.path.join(_RES, "04_combo_opt"), os.path.join(_RES, "06_target_reverse")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _factors as CB  # noqa: E402
import _per_factor_table as PFT  # noqa: E402
import rule as R  # noqa: E402

TARGET_JSON = os.path.join(_RES, "06_target_reverse", "_target_reverse.json")
COMBO_JSON = os.path.join(_RES, "04_combo_opt", "_combo_opt.json")


def _mode_of(kind: str) -> str:
    """从机制族 kind 解析聚合方式：pair_geo -> geo，其余回落 mean。"""
    return kind.split("_", 1)[1] if kind.startswith("pair_") else "mean"


def _coef_of_temp(t: float, factor: str, tabs: dict) -> float:
    return float(PFT._coef_matrix(np.array([[t]], dtype=float), tabs[factor])[0, 0])


def _combo_coef(temps: dict[str, float], spec: dict, tabs: dict) -> float:
    ms = [_coef_of_temp(temps[f], f, tabs) for f in spec["factors"]]
    mode = spec["mode"]
    if mode == "min":
        return float(min(ms))
    if mode == "max":
        return float(max(ms))
    if mode == "geo":
        return float(np.exp(np.mean(np.log(np.clip(ms, 1e-9, None)))))
    w = spec["weights"] or {f: 1.0 / len(ms) for f in spec["factors"]}
    return float(sum(wi * mi for wi, mi in zip((w[f] for f in spec["factors"]), ms)))


def _action(delta: float) -> str:
    if delta >= 0.05:
        return "加仓"
    if delta <= -0.05:
        return "减仓"
    return "维持"


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def main():
    with open(TARGET_JSON, encoding="utf-8") as fh:
        tr = json.load(fh)
    singles = tr["single"]
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    best_calib = co["best_calib"]
    combos = {x["label"]: dict(kind="combo", label=x["label"],
                               factors=tuple(x["factors"]), mode=_mode_of(x.get("kind", "")),
                               weights=x.get("weights"))
              for x in co["top_combo"][:3]}
    single_specs = {f: dict(kind="single", factor=f) for f in singles}
    specs = dict(single_specs, **combos)
    best_map = {r["code"]: r["best_lab"] for r in tr["ranking"]}
    rank_map = {r["code"]: r["rank"] for r in tr["ranking"]}
    selected_codes = set(tr["selected"])
    keys = sorted({f for s in specs.values() for f in s.get("factors", [s.get("factor")])})
    tabs = {f: R.TABLES[best_calib[f]["table"]] for f in keys}

    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    tmap = {f: PFT.temp_map(series[f], best_calib[f]["sign"], f, res,
                            calib=best_calib[f]["calib"], win=best_calib[f]["win"],
                            min_n=best_calib[f]["min_n"])
            for f in keys}

    rows, asof_dates, prev_dates = [], set(), set()
    for c in R.CODES:
        temps, temps_prev = {}, {}
        for f in keys:
            s = tmap[f][c].dropna()
            temps[f] = float(s.iloc[-1])
            temps_prev[f] = float(s.iloc[-2]) if len(s) > 1 else float(s.iloc[-1])
            asof_dates.add(str(s.index[-1].date()))
            prev_dates.add(str(s.index[-2].date()) if len(s) > 1 else str(s.index[-1].date()))
        m_s = {f: _coef_of_temp(temps[f], f, tabs) for f in singles}
        m_c = {lab: _combo_coef(temps, s, tabs) for lab, s in combos.items()}
        ms = dict(m_s, **m_c)
        best_lab = best_map[c]
        best_m = ms[best_lab]
        best_prev = (_coef_of_temp(temps_prev[best_lab], best_lab, tabs)
                     if specs[best_lab]["kind"] == "single"
                     else _combo_coef(temps_prev, specs[best_lab], tabs))
        # 操作文案取最优策略主因子的温度带（组合取最热因子）
        focus = (specs[best_lab]["factors"] if specs[best_lab]["kind"] == "combo"
                 else [specs[best_lab]["factor"]])
        hot = max(focus, key=lambda f: temps[f])
        band, act_txt = R.band_of(temps[hot])
        rows.append(dict(code=c, short=R.BY_INDEX[c]["short"], rank=rank_map[c],
                         selected=c in selected_codes,
                         best_lab=best_lab, best_kind=specs[best_lab]["kind"],
                         best_m=best_m, best_prev=best_prev,
                         delta=best_m - best_prev, action=_action(best_m - best_prev),
                         band=band, band_action=act_txt,
                         focus=hot, t_focus=temps[hot],
                         temps={f: round(temps[f], 2) for f in keys},
                         m_single={f: round(m_s[f], 3) for f in singles},
                         m_combo={lab: round(v, 3) for lab, v in m_c.items()},
                         combo_consensus=round(float(np.mean(list(m_c.values()))), 3)))
    rows.sort(key=lambda x: x["rank"])

    L = ["# V14 · 流程第 7 步：优秀红利标的每日操作执行口径", ""]
    lag_days = (date.today() - raw["asof"].date()).days
    L.append(f"> 生成 {date.today()} · 缓存截至 **{raw['asof'].date()}**"
             + f"（快照口径，缓存滞后 {lag_days} 天，非当日信号）· 最新温度 "
             + "、".join(sorted(asof_dates)) + " · 各标的上一有效观测月末对照 "
             + "、".join(sorted(prev_dates))
             + " · 脚本 `strategies/dividend/v14_combo/daily.py`。")
    L.append("> 独立信号文件（按 AGENTS.md §9，`daily.enabled=false`，不进每日操作报告 / 调度）；"
             "模拟结果，非投资建议。")
    L += ["", "## 0. 执行口径", ""]
    L.append("标的与逐标的最优策略来自 `research/06_target_reverse/_target_reverse.md`（流程第 6 步），"
             "单因子前三 = " + "、".join(f"`{f}`" for f in singles)
             + "，组合前三 = " + "、".join(f"`{k}`" for k in combos) + "。")
    L.append("每只标的用最新可得温度查该策略自身的换算公式与温度仓位表得目标仓位系数；"
             "`Δ` = 最新 − 上一有效观测月末（通常为上月末），阈值 ±0.05 判加仓 / 减仓 / 维持；"
             "操作文案按最优策略主因子（组合取最热因子）的 `rule.BANDS` 温度带给出。")
    L.append("")
    L += ["", "## 1. 标的快照执行信号（★ 为第 6 步优秀标的：平均总夏普 >0 且平均超额 >0）", ""]
    L.append(_md_table(
        ["排名", "标的", "最优策略", "主因子温度", "温度带", "最新目标仓位", "上月末", "Δ", "操作", "组合共识仓位"],
        [[f"{r['rank']}" + (" ★" if r["selected"] else ""),
          f"{r['code']} {r['short']}", f"`{r['best_lab']}`",
          _fmt(r["t_focus"], 1), r["band"], f"{r['best_m']*100:.1f}%",
          f"{r['best_prev']*100:.1f}%", f"{r['delta']*100:+.1f}pp",
          r["action"], f"{r['combo_consensus']*100:.1f}%"] for r in rows]))
    L.append("")
    L.append("## 2. 温度带操作文案")
    L.append("")
    L.append(_md_table(["标的", "温度带", "操作建议"],
                       [[f"{r['code']} {r['short']}", r["band"], r["band_action"]] for r in rows]))
    L.append("")
    L.append("## 3. 单因子前三与组合前三仓位交叉核对")
    L.append("")
    L.append(_md_table(
        ["标的"] + [f"`{f}`" for f in singles] + [f"`{k}`" for k in combos],
        [[f"{r['code']} {r['short']}"] +
         [f"{r['m_single'][f]*100:.0f}%" for f in singles] +
         [f"{r['m_combo'][k]*100:.0f}%" for k in combos] for r in rows]))
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，本文件仅为独立信号产物，不修改生产参数、"
             "不上板、不进每日调度；任何实盘或看板落地须经用户明确授权。")

    os.makedirs(_OUT, exist_ok=True)
    with open(os.path.join(_OUT, "_v14_daily_signal.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), lag_days=lag_days,
               snapshot=True,
               temp_dates=sorted(asof_dates), prev_dates=sorted(prev_dates),
               single=singles, combo=list(combos),
               rows=rows)
    with open(os.path.join(_OUT, "_v14_daily_signal.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[daily] V14 每日操作执行口径 -> daily/_v14_daily_signal.md")
    for r in rows:
        print(f"  {r['rank']}{'★' if r['selected'] else ' '} {r['code']} {r['short']:8s} "
              f"{r['best_lab']:16s} m={r['best_m']*100:5.1f}% "
              f"Δ={r['delta']*100:+5.1f}pp {r['action']} ({r['band']})")


if __name__ == "__main__":
    main()
