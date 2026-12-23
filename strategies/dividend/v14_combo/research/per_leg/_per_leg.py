#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 单标的 × 4 个推荐策略表现拆解。

把 4 个推荐策略（dev250 / rsi14 / rsi14+dev250 / pe+dev250）分别应用到 7 只红利标的
上，按「单标的独立组合」口径回测：目标仓位 = pos_mult(该标的该策略温度)，
剩余现金（1 − 仓位）按 1.5%/年计息，单边 0.10%，月末再平衡；基准 = 该标的满仓买入持有。

两种收益口径：
  * synth：指数合成收益（A 股价格 + 真实股息率/12；港股仅价格），长样本；
  * nav：7 只对应基金累计净值（含分红再投、已扣费用），2023-09 起。

产物（相对本文件）：_per_leg.md · _per_leg.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9）。

用法：python strategies/dividend/v14_combo/research/per_leg/_per_leg.py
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

import combo as CB  # noqa: E402
R = CB.R14
S = CB.S13

STRATS = ["dev250", "rsi14", "rsi14+dev250", "pe+dev250"]
COMBO_OF = {CB.name_of(cb): cb for cb in CB.COMBOS}
KINDS = [("synth", "指数合成收益"), ("nav", "基金累计净值")]


def _single_leg_nav(r: pd.Series, T: pd.Series) -> pd.Series:
    """单标的策略净值：w = pos_mult(T)，现金 1−w，单边 0.10%、现金 1.5%/年、月末再平衡。"""
    idx = r.index.intersection(T.index).sort_values()
    rs, ts = r.loc[idx], T.loc[idx]
    w_prev = 0.0
    eq = 1.0
    curve = [(idx[0], 1.0)]
    tos, exps = [], []
    for i in range(len(idx) - 1):
        w = R.pos_mult(float(ts.iloc[i]))
        ret = float(rs.iloc[i + 1] / rs.iloc[i] - 1.0)
        to = abs(w - w_prev)
        cash_w = 1.0 - w
        eq *= (1.0 - R.COST * to) * (1.0 + w * ret + cash_w * R.CASH_Y / 12.0)
        curve.append((idx[i + 1], eq))
        tos.append(to)
        exps.append(w)
        w_prev = w
    s = pd.Series(dict(curve)).sort_index()
    s.attrs.update(turnover=float(np.mean(tos)) if tos else 0.0,
                   exposure=float(np.mean(exps)) if exps else 0.0)
    return s


def _perf(s: pd.Series) -> dict:
    r = s.pct_change().dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    vol = float(r.std() * np.sqrt(12))
    mdd = float((s / s.cummax() - 1.0).min())
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=(cagr - R.CASH_Y) / vol if vol else np.nan,
                exposure=s.attrs.get("exposure"), turnover=s.attrs.get("turnover"))


def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def main():
    raw, res = CB.load_raw()
    # 预取 7 标的的温度矩阵（历史月末行）
    heat = {c: CB.heat_by_code(res, c) for c in R.CODES}
    # 收益序列：每标的各自 synth / nav
    rets = {}
    for kind, _ in KINDS:
        for c in R.CODES:
            if kind == "synth":
                r = S.synthetic_tr(res, [c])[c]
            else:
                nav = S.fund_nav([c])
                r = nav[c]
            rets[(kind, c)] = r

    detail = {}   # (kind, code, strat) -> metrics + bench
    for kind, _ in KINDS:
        for c in R.CODES:
            r = rets[(kind, c)]
            bench = r.div(r.iloc[0])
            bp = _perf(bench)
            for st in STRATS:
                T = heat[c][st].dropna()
                nav = _single_leg_nav(r, T)
                p = _perf(nav)
                detail[(kind, c, st)] = dict(
                    bench=bp, **p,
                    d_sharpe=p["sharpe"] - bp["sharpe"],
                    d_cagr=p["cagr"] - bp["cagr"],
                    d_mdd=p["mdd"] - bp["mdd"],
                    n=len(r.index.intersection(T.index)) - 1,
                    start=str(min(r.index.intersection(T.index)).date()),
                    end=str(max(r.index.intersection(T.index)).date()),
                )

    L = ["# V14 · 单标的 × 4 个推荐策略表现拆解", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/per_leg/_per_leg.py`。")
    L.append("> 4 个推荐策略 = 回测总排行中 §11 有效性 ≥2/3 样本通过的组合："
             "`dev250` / `rsi14` / `rsi14+dev250` / `pe+dev250`。")
    L.append("> 单标的口径：目标仓位 = pos_mult(该标的温度)，剩余现金；基准 = 该标的满仓买入持有。"
             "研究产物，不进每日操作报告/调度；模拟结果，非投资建议。")
    L += ["", "## 0. 标的与窗口", ""]
    L.append(_md_table(["标的", "代码", "基金", "synth 窗口", "synth 月数", "nav 窗口", "nav 月数"],
        [[R.BY_INDEX[c]["short"], c, R.FUND_OF[c],
          f"{detail[('synth', c, 'dev250')]['start']}~{detail[('synth', c, 'dev250')]['end']}",
          detail[("synth", c, "dev250")]["n"],
          f"{detail[('nav', c, 'dev250')]['start']}~{detail[('nav', c, 'dev250')]['end']}",
          detail[("nav", c, "dev250")]["n"]] for c in R.CODES]))
    L.append("")

    # 两种口径分别出表
    for kind, kname in KINDS:
        L += ["", f"## {'一' if kind == 'synth' else '二'}、{kname}：逐标的 × 4 策略", ""]
        L.append("### 基准（满仓买入持有）")
        L.append("")
        L.append(_md_table(["标的", "年化", "回撤", "Calmar", "Sharpe"],
            [[f"{R.BY_INDEX[c]['short']}（{c}）",
              f"{detail[(kind, c, 'dev250')]['bench']['cagr']:.2f}%",
              f"{detail[(kind, c, 'dev250')]['bench']['mdd']:.1f}%",
              f"{detail[(kind, c, 'dev250')]['bench']['calmar']:.2f}",
              f"{detail[(kind, c, 'dev250')]['bench']['sharpe']:.2f}"] for c in R.CODES]))
        L.append("")
        L.append("### 策略绝对表现（年化 / Calmar / Sharpe，括号为 ΔSharpe 相对基准）")
        L.append("")
        for st in STRATS:
            L.append(f"**{st}**")
            L.append("")
            L.append(_md_table(["标的", "年化", "回撤", "Calmar", "Sharpe", "ΔSharpe", "平均仓位"],
                [[f"{R.BY_INDEX[c]['short']}（{c}）",
                  f"{detail[(kind, c, st)]['cagr']:.2f}%",
                  f"{detail[(kind, c, st)]['mdd']:.1f}%",
                  f"{detail[(kind, c, st)]['calmar']:.2f}",
                  f"{detail[(kind, c, st)]['sharpe']:.2f}",
                  _fmt(detail[(kind, c, st)]["d_sharpe"], 2, True),
                  f"{detail[(kind, c, st)]['exposure'] * 100:.0f}%"] for c in R.CODES]))
            L.append("")

    # 综合排名：每标的在 4 策略上的平均表现
    L += ["", "## 三、综合比较：哪些标的表现更好", ""]
    L.append("每标的在 4 个策略上的平均值（绝对 Sharpe / Calmar / 年化，以及相对各自基准的平均 ΔSharpe）。"
             "另列「4 策略 ΔSharpe>0 个数」作稳健性参考。")
    L.append("")
    for kind, kname in KINDS:
        L.append(f"### {kname}")
        L.append("")
        rows = []
        for c in R.CODES:
            ms = [detail[(kind, c, st)] for st in STRATS]
            rows.append(dict(
                code=c, short=R.BY_INDEX[c]["short"],
                avg_cagr=float(np.mean([m["cagr"] for m in ms])),
                avg_calmar=float(np.mean([m["calmar"] for m in ms])),
                avg_sharpe=float(np.mean([m["sharpe"] for m in ms])),
                avg_dsharpe=float(np.mean([m["d_sharpe"] for m in ms])),
                n_pos=sum(1 for m in ms if m["d_sharpe"] > 0),
                bench_sharpe=detail[(kind, c, "dev250")]["bench"]["sharpe"],
                bench_calmar=detail[(kind, c, "dev250")]["bench"]["calmar"],
            ))
        order = sorted(rows, key=lambda x: -x["avg_sharpe"])
        L.append(_md_table(["排名", "标的", "平均年化", "平均回撤Calmar", "平均Sharpe",
                            "平均ΔSharpe", "Δ>0策略数", "基准Sharpe"],
            [[i + 1, f"{x['short']}（{x['code']}）", f"{x['avg_cagr']:.2f}%",
              f"{x['avg_calmar']:.2f}", f"{x['avg_sharpe']:.2f}",
              _fmt(x["avg_dsharpe"], 2, True), f"{x['n_pos']}/4",
              f"{x['bench_sharpe']:.2f}"] for i, x in enumerate(order)]))
        L.append("")

    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), strats=STRATS,
               detail={f"{k}|{c}|{st}": v for (k, c, st), v in detail.items()})
    with open(os.path.join(_HERE, "_per_leg.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(_HERE, "_per_leg.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("\n".join(L))
    return detail


if __name__ == "__main__":
    main()
