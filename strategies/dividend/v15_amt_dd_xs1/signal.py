#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V15 · 当前目标仓位与下次预演（离线缓存快照，不联网）。

按 7 只红利标的 pool 的横截面 `xs1` + 分位闸给出最新已确认月末的目标仓位，
并把缓存最新已收盘行（`asof`）接到窗口尾部做「若该日即为月末」的预演。
产物仅 `daily/_v15_signal.{md,json}`；2026-12-28 用户要求接入每日操作看板板块4（静态缓存快照，
只在看板展示，不改策略参数）。

运行：python strategies/dividend/v15_amt_dd_xs1/signal.py
"""
from __future__ import annotations

import json
import os
from datetime import date

import numpy as np
import pandas as pd

import engine as E
import rule


def _action(delta: float) -> str:
    if delta >= 0.05:
        return "加仓"
    if delta <= -0.05:
        return "减仓"
    return "维持"


def _gate_name(g: float) -> str:
    return "满仓档" if g >= 1.0 else ("减半档" if g >= 0.5 else "清仓档")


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
    v14, raw, res, T, Q = ctx["v14"], ctx["raw"], ctx["res"], ctx["T"], ctx["Q"]
    codes = list(rule.CODES)

    common = v14.engine.synthetic_tr(res, codes).dropna(how="any").index
    for f in rule.FACTORS:
        for c in codes:
            common = common.intersection(T[f][c].dropna().index)
    common = common.sort_values()
    Qdf = pd.DataFrame({c: Q[c].reindex(common) for c in codes}, index=common)
    W = E.weights_df(Qdf)
    thr = (W.attrs["c_thr"], W.attrs["h_thr"])
    last = W.index[-1]
    prev = W.index[-2]
    w_last, w_prev = W.loc[last], W.loc[prev]
    g_last = float(W.attrs["gate"][-1])
    qbar_last = float(W.attrs["xbar"].iloc[-1])

    # 预演：把缓存最新已收盘行（res[c] 的 is_latest，日期 raw["asof"]）接到共同窗尾部
    asof = max(pd.Timestamp(raw["asof"]), *(Q[c].dropna().index.max() for c in codes))
    preview_date = None
    w_prev_row = dict.fromkeys(codes, 0.0)
    q_preview = dict.fromkeys(codes, np.nan)
    qbar_preview = gate_preview = None
    picked_preview = None
    if asof > last:
        q_ext = pd.concat([Qdf, pd.DataFrame({c: [Q[c].reindex([asof]).iloc[0]] for c in codes},
                                             index=pd.DatetimeIndex([asof]))])
        q_ext = q_ext.dropna(how="any")
        if len(q_ext) and q_ext.index[-1] == asof:
            W_ext = E.weights_df(q_ext, thr=thr)
            w_prev_row = {c: float(W_ext.loc[asof, c]) for c in codes}
            q_preview = {c: float(q_ext.loc[asof, c]) for c in codes}
            qbar_preview = float(W_ext.attrs["xbar"].iloc[-1])
            gate_preview = float(W_ext.attrs["gate"][-1])
            picked_preview = str(max(w_prev_row, key=w_prev_row.get))
            preview_date = asof.strftime("%Y-%m-%d")

    def _t_at(factor: str, code: str, dt) -> float:
        s = T[factor][code].reindex([dt])
        return float(s.iloc[0]) if len(s) and np.isfinite(s.iloc[0]) else np.nan

    rows = []
    for c in codes:
        m = float(w_last[c])
        pm = w_prev_row.get(c, m)
        rows.append(dict(code=c, short=rule.BY_INDEX[c]["short"], mkt=rule.BY_INDEX[c]["mkt"],
                         t_amt_chg=float(T["amt_chg"][c].loc[last]),
                         t_dd=float(T["dd"][c].loc[last]),
                         q=float(Q[c].loc[last]),
                         t_amt_chg_preview=_t_at("amt_chg", c, asof),
                         t_dd_preview=_t_at("dd", c, asof),
                         q_preview=q_preview.get(c, np.nan),
                         selected=m > 0,
                         m=m, m_prev=float(w_prev[c]), delta=m - float(w_prev[c]),
                         action=_action(m - float(w_prev[c])),
                         preview_m=pm, preview_delta=pm - m,
                         preview_action=_action(pm - m)))
    for i, r in enumerate(sorted(rows, key=lambda x: x["q_preview"]), 1):
        r["q_preview_rank"] = i
    rows.sort(key=lambda x: (-x["m"], x["q"]))

    L = ["# V15 · 当前目标仓位与下次预演（离线缓存快照）", ""]
    lag_days = (date.today() - raw["asof"].date()).days
    L.append(f"> 生成 {date.today()} · 缓存截至 **{raw['asof'].date()}**"
             f"（快照口径，滞后 {lag_days} 天，非当日实时信号）· 脚本 "
             "`strategies/dividend/v15_amt_dd_xs1/signal.py`。")
    L.append("> 2026-12-28 用户要求接入每日操作看板板块4（静态缓存快照，非当日实时信号）；"
             "模拟结果，非投资建议。")
    L += ["", "## 0. 策略状态", ""]
    L.append(f"最新已确认月末 **{last.date()}**：`{rule.LABEL}`，"
             f"Q̄={qbar_last:.1f}，闸阈值 {thr[1]:.1f}/{thr[0]:.1f}（减半/清仓），"
             f"当前板块闸 **{_gate_name(g_last)}**（档位 {g_last:.1f}），"
             f"横截面选最冷 1 只：`{w_last.idxmax()} {rule.BY_INDEX[w_last.idxmax()]['short']}`"
             f"（目标仓位 {float(w_last.max())*100:.1f}%）。")
    if preview_date:
        L.append(f"今日预演（{preview_date}，沿用同一闸阈值）："
                 f"今日 Q̄={qbar_preview:.1f}，板块闸 **{_gate_name(gate_preview)}**"
                 f"（档位 {gate_preview:.1f}），选最冷 1 只 "
                 f"`{picked_preview} {rule.BY_INDEX[picked_preview]['short']}`"
                 f"（目标仓位 {max(w_prev_row.values())*100:.1f}%）；"
                 "**预演非确认信号**，当月尚未走完，月末收盘前仍会变化。")
    L += ["", "## 1. 7 只标的横截面温度与目标仓位", ""]
    L.append(_md_table(
        ["标的", "T_amt_chg", "T_dd", "Q=√(T1·T2)", "最新目标仓位", "上月末", "Δ", "操作",
         "今日Q", "预演仓位", "预演Δ", "预演动作"],
        [[f"{r['code']} {r['short']}" + (" ★" if r["selected"] else ""),
          _fmt(r["t_amt_chg"], 1), _fmt(r["t_dd"], 1), _fmt(r["q"], 1),
          f"{r['m']*100:.1f}%", f"{r['m_prev']*100:.1f}%",
          f"{r['delta']*100:+.1f}pp", r["action"],
          _fmt(r["q_preview"], 1),
          f"{r['preview_m']*100:.1f}%", f"{r['preview_delta']*100:+.1f}pp",
          r["preview_action"]] for r in rows]))
    L += ["", "## 2. 今日 Q 升序（横截面最冷排序）", ""]
    L.append(f"按 {preview_date or '最新已收盘日'} 的 `Q=√(T_amt_chg·T_dd)` 升序排列，"
             "第 1 名即 `xs1` 当前选中标的（乘以闸档决定总仓位）：")
    L.append("")
    L.append(_md_table(
        ["今日Q排名", "标的", "今日 T_amt_chg", "今日 T_dd", "今日 Q", "月末 Q",
         "预演仓位", "预演Δ", "预演动作"],
        [[f"{r['q_preview_rank']}" + (" ★" if r["q_preview_rank"] == 1 else ""),
          f"{r['code']} {r['short']}",
          _fmt(r["t_amt_chg_preview"], 1), _fmt(r["t_dd_preview"], 1),
          _fmt(r["q_preview"], 1), _fmt(r["q"], 1),
          f"{r['preview_m']*100:.1f}%", f"{r['preview_delta']*100:+.1f}pp",
          r["preview_action"]]
         for r in sorted(rows, key=lambda x: x["q_preview"])]))
    L.append("")
    L.append("**执行提醒**：`xs1` 是组合层单标的集中持仓，每期只持有 Q 最低的 1 只，"
             "闸档决定总仓位（1.0 / 0.5 / 0.0），其余现金；不可把 7 行仓位相加或当作逐标的独立信号。")

    os.makedirs(rule.DAILY_DIR, exist_ok=True)
    with open(rule.SIGNAL_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               as_of=raw["asof"].strftime("%Y-%m-%d"),
               generated=str(date.today()),
               lag_days=lag_days,
               last_month=last.strftime("%Y-%m-%d"), prev_month=prev.strftime("%Y-%m-%d"),
               preview_date=preview_date, snapshot=True,
               label=rule.LABEL, gate=_gate_name(g_last), gate_level=g_last,
               qbar=float(qbar_last), c_thr=thr[0], h_thr=thr[1],
               picked=str(w_last.idxmax()),
               qbar_preview=qbar_preview,
               gate_preview=_gate_name(gate_preview) if gate_preview is not None else None,
               gate_level_preview=gate_preview, picked_preview=picked_preview,
               rows=rows)
    with open(rule.SIGNAL_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[v15] 信号 -> {os.path.relpath(rule.SIGNAL_MD, rule.ROOT)}")
    print(f"  {last.date()} {_gate_name(g_last)} Q̄={qbar_last:.1f} "
          f"闸 {thr[1]:.1f}/{thr[0]:.1f} -> {w_last.idxmax()} {float(w_last.max())*100:.1f}%")
    if preview_date:
        print(f"  今日预演 {preview_date} Q̄={qbar_preview:.1f} "
              f"{_gate_name(gate_preview)} -> {picked_preview} "
              f"{max(w_prev_row.values())*100:.1f}%")


if __name__ == "__main__":
    main()
