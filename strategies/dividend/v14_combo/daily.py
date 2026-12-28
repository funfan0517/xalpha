#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 8 步：按最优每日操作执行口径推荐每日操作（仓位）。

第 7 步 `research/07_daily_exec_opt/` 研究最优执行口径（`_daily_by_strategy.*` +
`_weighted_blend.*` + 现行口径快照 `_v14_daily_signal.*`）；本步按第 7 步选定的
「标的 → 稳健最适配策略」口径（`research/06_target_reverse/_target_reverse.json` 固化）
推荐每日操作。

读取 `research/06_target_reverse/_target_reverse.json` 固化的「标的 → 稳健最适配策略」
（第 6 步按收益 + 三段稳定性综合分选出），对每只标的用其自身共同月窗与第 2 步冻结三件套
复算该策略的最新月末目标仓位系数、较上一有效观测月末变化与加减仓动作；同时给出 6 个
候选策略的逐标的仓位作为交叉核对。

仓位口径与第 6 步逐标的回测完全一致（单标的 sleeve：单因子查表、组合用 coef_fn 精确
复算，闸门按该标的自身历史前 70% 分位标定），不联网、不刷新缓存，属「快照口径」
而非当日实时信号。

产物仅 `daily/_v14_daily_signal.{md,json}`。2026-12-26 经用户明确要求替换板块4 原 V9 卡片，
`daily.enabled=true`，由 `run_daily_dividend.ps1` 第 2 步刷新静态缓存快照（不联网），不改生产参数。

用法：python strategies/dividend/v14_combo/daily.py
"""
from __future__ import annotations

import calendar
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
           os.path.join(_RES, "04_combo_opt"), os.path.join(_RES, "05_causal_verify"),
           os.path.join(_RES, "06_target_reverse")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rule as R  # noqa: E402
import _data as D  # noqa: E402
import _combo_opt as CO  # noqa: E402
import _target_reverse as TR  # noqa: E402

PFT, CB, S = CO.PFT, CO.CB, CO.S
TARGET_JSON = os.path.join(_RES, "06_target_reverse", "_target_reverse.json")
COMBO_JSON = os.path.join(_RES, "04_combo_opt", "_combo_opt.json")
CAUSAL_JSON = os.path.join(_RES, "05_causal_verify", "_causal_verify.json")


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


def gate_state(tmap: dict, code: str, best_lab: str, common: pd.Index) -> str:
    """闸类策略最新板块闸状态（按 T_<温度标签>[gate+...] 精确还原闸门因子与阈值）。"""
    if "[gate+" not in best_lab or "T_" not in best_lab:
        return "—"
    tpart = best_lab.split("T_", 1)[1].split("[", 1)[0]
    fs = tuple(dict.fromkeys(tpart.split("+")))
    Q = np.exp(np.mean(np.log(np.clip(
        np.stack([tmap[f][code].loc[common].to_numpy(dtype=float) for f in fs]),
        1e-9, None)), axis=0))
    qbar = pd.Series(Q, index=common)
    c_thr, h_thr = CO._qgate_thr(qbar)
    v = float(qbar.iloc[-1])
    return ("清仓档" if v >= c_thr else
            ("减半档" if v >= h_thr else "满仓档")) + f"（Q̄={v:.1f}，闸 {h_thr:.1f}/{c_thr:.1f}）"


def main():
    with open(TARGET_JSON, encoding="utf-8") as fh:
        tr = json.load(fh)
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    with open(CAUSAL_JSON, encoding="utf-8") as fh:
        cv = json.load(fh)
    specs, _base_cands, pool = TR.load_specs(co, cv)
    single = [s for s in specs if s["kind"] == "single"]
    combo = [s for s in specs if s["kind"] == "combo"]
    spec_map = {s["label"]: s for s in specs}
    keys = sorted(set(pool) | {s["factor"] for s in single})

    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    tmap = TR.build_factors(raw, res, series, keys)
    best_map = {r["code"]: r for r in tr["ranking"]}

    rows = []
    for c in R.CODES:
        Rdf = S.synthetic_tr(res, [c])
        common = Rdf.dropna(how="any").index
        for f in keys:
            common = common.intersection(tmap[f][c].dropna().index)
        common = common.sort_values()
        Rdf = Rdf.loc[common]
        M = {s["label"]: TR.coef_of_spec(Rdf, tmap, pool, c, s)[:, 0] for s in specs}
        rk = best_map[c]
        best_lab = rk["best_lab"]
        spec = spec_map[best_lab]
        best_m, best_prev = float(M[best_lab][-1]), float(M[best_lab][-2])
        delta = best_m - best_prev
        temps = {f: float(tmap[f][c].loc[common[-1]]) for f in pool}
        prev_temps = {f: float(tmap[f][c].loc[common[-2]]) for f in pool}
        focus_pool = (spec["factors"] if spec["kind"] == "combo"
                      else (spec["factor"],))
        hot = max(focus_pool, key=lambda f: temps[f])
        band, act_txt = R.band_of(temps[hot])
        gstate = gate_state(tmap, c, best_lab, common)
        # 下次预演：把缓存最新已收盘行（res[c] 的 is_latest，日期 raw["asof"]）接到月末共同窗尾部，
        # 用同一 coef_of_spec 复算「若当日即为月末」的目标仓位；仅作预演，非确认信号。
        p = res[c]
        last = p.index[-1]
        preview_m, preview_delta, preview_action = best_m, 0.0, "维持"
        if last > common[-1]:
            ext = common.union(pd.DatetimeIndex([last])).sort_values()
            Rdf_ext = Rdf.reindex(ext)
            r_last = float(p.loc[last, "close"]) / float(p.loc[common[-1], "close"]) - 1.0
            if R.BY_INDEX[c]["mkt"] == "CN":
                # 当月未走完，股息按已过日历天数折算（与 synthetic_tr 的 dy.shift(1)/1200 同口径）
                dy_prev = float(p.loc[common[-1], "dy"])
                dim = calendar.monthrange(last.year, last.month)[1]
                r_last += dy_prev / 1200.0 * last.day / dim
            Rdf_ext.loc[last] = float(Rdf_ext.loc[common[-1]].iloc[0]) * (1.0 + r_last)
            tm_ext = {f: pd.DataFrame({c: tmap[f][c].reindex(ext)}) for f in pool}
            w_ext = TR.coef_of_spec(Rdf_ext[[c]], tm_ext, pool, c, spec)[:, 0]
            preview_m = float(w_ext[-1])
            preview_delta = preview_m - best_m
            preview_action = _action(preview_delta)
        rows.append(dict(code=c, short=R.BY_INDEX[c]["short"], mkt=R.BY_INDEX[c]["mkt"],
                         rank=rk["rank"], selected=c in set(tr["selected"]),
                         best_lab=best_lab,
                         source="步骤4单因子" if spec["kind"] == "single" else "步骤5组合",
                         best_score=rk["best_score"], best_top_rate=rk["best_top_rate"],
                         best_pos_rate=rk["best_pos_rate"],
                         asof=str(common[-1].date()), prev=str(common[-2].date()),
                         n=len(common),
                         focus=hot, t_focus=temps[hot], band=band, band_action=act_txt,
                         gate_state=gstate,
                         best_m=best_m, best_prev=best_prev, delta=delta,
                         action=_action(delta),
                         preview_asof=str(last.date()), preview_m=preview_m,
                         preview_delta=preview_delta, preview_action=preview_action,
                         temps={f: round(temps[f], 2) for f in pool},
                         prev_temps={f: round(prev_temps[f], 2) for f in pool},
                         positions={lab: round(float(M[lab][-1]), 4) for lab in M},
                         positions_prev={lab: round(float(M[lab][-2]), 4) for lab in M}))
    # 2026-12-26 用户要求：每日操作口径按最新目标仓位降序排列（rank 仍保留第 6 步稳健适配排名）
    rows.sort(key=lambda x: (-x["best_m"], x["rank"]))

    L = ["# V14 · 流程第 8 步：按最优每日操作执行口径推荐每日操作（仓位）", ""]
    lag_days = (date.today() - raw["asof"].date()).days
    L.append(f"> 生成 {date.today()} · 缓存截至 **{raw['asof'].date()}**"
             + f"（快照口径，缓存滞后 {lag_days} 天，非当日实时信号）· 脚本 "
             "`strategies/dividend/v14_combo/daily.py`。")
    L.append("> 2026-12-26 经用户明确要求替换每日操作看板板块4 原 V9 卡片（静态缓存快照，不联网刷新）；"
             "模拟结果，非投资建议。")
    L += ["", "## 0. 执行口径", ""]
    L.append("执行口径由第 7 步 `research/07_daily_exec_opt/` 研究确定（6 策略逐标的展开 "
             "`_daily_by_strategy.md`、加权平均等方案对照 `_weighted_blend.md`、"
             "现行口径快照 `_v14_daily_signal.md`），本步按最优口径推荐每日操作。")
    L.append("每只标的的「稳健最适配策略」来自 `research/06_target_reverse/_target_reverse.json`"
             f"（第 6 步收益 + 三段稳定性综合分，稳定性权重 "
             f"{tr['stab_weights']['top']+tr['stab_weights']['pos']+tr['stab_weights']['smooth']:.2f}）："
             "步骤 4 单因子前三 = " + "、".join(f"`{s['label']}`" for s in single)
             + "；步骤 5 组合前三 = " + "、".join(f"`{s['label']}`" for s in combo) + "。")
    L.append("对每只标的按其自身共同月窗与第 2 步冻结三件套（换算公式 / 校准窗 / 仓位表）"
             "精确复算该策略最新月末仓位系数，与第 6 步逐标的回测完全同口径；"
             "`Δ` = 最新 − 上一有效观测月末，阈值 ±0.05 判加仓 / 减仓 / 维持。"
             "温度带操作文案取策略主因子中温度最高者（组合取最热因子）的 `rule.BANDS`。"
             "表格按**最新目标仓位降序**排列，§1 的「排名」列保留第 6 步稳健适配排名。")
    L.append("")
    cn_last = max(raw["indexes"][c].index.max().date() for c in R.CODES
                  if R.BY_INDEX[c]["mkt"] == "CN")
    hk_last = max(raw["indexes"][c].index.max().date() for c in R.CODES
                  if R.BY_INDEX[c]["mkt"] == "HK")
    snap_dates = sorted({(D.snapshot_at(raw["snapshot"], c, raw["asof"]) or {}).get("date")
                         for c in R.CODES} - {None})
    L.append(f"**下次预演（2026-12-28 用户要求）**：在最近已确认月末仓位之外，把缓存最新已收盘行"
             f"（`asof = {raw['asof'].date()}`；A 股指数至 {cn_last}、港股指数至 {hk_last}、"
             f"官方估值快照至 {snap_dates[-1] if snap_dates else '—'}）接到共同月窗尾部，"
             "用同一 `coef_of_spec` 复算「若该日即为月末」的目标仓位，给出 `下次预演仓位` / "
             "`预演Δ`（相对本次确认仓位）/ `下次预演动作`（±0.05 阈值）。"
             "**预演非确认信号**：当月尚未走完，月末收盘前因子与仓位仍会变化；每日操作脚本不联网，"
             "需盘后手动跑 `python strategies/dividend/v14_combo/_data.py --refresh` 才会推进预演时点。")
    L.append("")
    L.append("> **横截面策略提醒**：`gate+xs1` / `@0.80` / `@0.20` 在第 6 步是按「单标的独立运行」"
             "回测的（横截面选最冷 1 只退化为该标的自身，闸阈值按该标的自身历史前 70% 分位）；"
             "若把 7 只标的作为同一个组合同时执行，横截面选股只会落在最冷的 1 只上，"
             "不能把下表的逐标的仓位直接相加当作组合权重。")
    L += ["", "## 1. 逐标的每日操作仓位（★ 为第 6 步适配标的）", ""]
    L.append(f"> 「数据日期」= 参与计算的最新已收盘日（`asof = {raw['asof'].date()}`，"
             "全局统一截断至此日，非当日实时信号）；「最新目标仓位」对应的观测月末见本节末行。")
    L.append("")
    L.append(_md_table(
        ["排名", "标的", "数据日期", "稳健最适配策略", "来源", "稳健分", "三段夺冠",
         "主因子温度", "温度带", "板块闸", "最新目标仓位", "上月末", "Δ", "操作",
         "下次预演仓位", "预演Δ", "下次预演动作"],
        [[f"{r['rank']}" + (" ★" if r["selected"] else ""),
          f"{r['code']} {r['short']}", r["preview_asof"],
          f"`{r['best_lab']}`", r["source"],
          _fmt(r["best_score"], 3), f"{r['best_top_rate']*3:.0f}/3",
          _fmt(r["t_focus"], 1), r["band"], r["gate_state"],
          f"{r['best_m']*100:.1f}%", f"{r['best_prev']*100:.1f}%",
          f"{r['delta']*100:+.1f}pp", r["action"],
          f"{r['preview_m']*100:.1f}%", f"{r['preview_delta']*100:+.1f}pp",
          r["preview_action"]] for r in rows]))
    L.append("")
    L.append("各标的共同月窗与最新观测月末（港股 930914 缓存多 1 个月）："
             + "、".join(f"`{r['code']} {r['short']}` {r['asof']}（{r['n']} 月）" for r in rows))
    L += ["", "## 2. 温度带操作文案", ""]
    L.append(_md_table(["标的", "主因子", "温度", "温度带", "操作建议"],
                       [[f"{r['code']} {r['short']}", r["focus"], _fmt(r["t_focus"], 1),
                         r["band"], r["band_action"]] for r in rows]))
    L += ["", "## 3. 6 策略逐标的仓位交叉核对（最新月末）", ""]
    labs = [s["label"] for s in specs]
    L.append(_md_table(
        ["标的"] + [f"`{lab}`" for lab in labs],
        [[f"{r['code']} {r['short']}"] +
         [f"{r['positions'][lab]*100:.1f}%" for lab in labs] for r in rows]))
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，本文件为静态缓存快照，不修改生产参数、不联网刷新；"
             "2026-12-26 经用户明确要求替换每日操作看板板块4 原 V9 卡片，调度权归出卡的 `dividend` 卡"
             "（`run_daily_dividend.ps1` 第 2 步）。")

    os.makedirs(_OUT, exist_ok=True)
    with open(os.path.join(_OUT, "_v14_daily_signal.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               as_of=raw["asof"].strftime("%Y-%m-%d"),
               preview_asof=raw["asof"].strftime("%Y-%m-%d"),
               generated=str(date.today()), lag_days=lag_days,
               snapshot=True,
               signal_dates=sorted({r["asof"] for r in rows}),
               stab_weights=tr["stab_weights"],
               single=[s["label"] for s in single],
               combo=[s["label"] for s in combo],
               rows=rows)
    with open(os.path.join(_OUT, "_v14_daily_signal.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[daily] V14 每日操作执行口径 -> daily/_v14_daily_signal.md")
    for r in rows:
        print(f"  {r['rank']}{'★' if r['selected'] else ' '} {r['code']} {r['short']:8s} "
              f"{r['asof']} {r['best_lab'][:52]:52s} "
              f"m={r['best_m']*100:5.1f}% Δ={r['delta']*100:+5.1f}pp {r['action']} ({r['band']})"
              f" | 预演 {r['preview_m']*100:5.1f}% ({r['preview_delta']*100:+5.1f}pp {r['preview_action']})")


if __name__ == "__main__":
    main()
