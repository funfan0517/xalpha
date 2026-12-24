#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · dev250 年线乖离单指标红利策略 —— 回测与报告生成（对齐 `../v4_rsi/backtest.py`）

完全按 V4 的执行口径：全池 10 只、月末收盘算信号、下月首个交易日调仓、
板块分数均值 ≥70 清仓 / ≥50 减半、横截面取分数最低 2 只等权、单边 0.03%。

报告含：① 主表（当前读数 / 回测 / 分年度 / 稳健性 / 读法）；② 阈值敏感性；
③ 逐只最优策略（dev250 择时 vs 买入持有，计算在 `fit.py`）。

产物（相对本文件）：backtest/_v2_report.md
研究产物，不进每日操作报告 / 调度（AGENTS.md §9）。

用法::

    python strategies/dividend/v2_dev250/backtest.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)
for _p in (_DIR, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import factor as FC  # noqa: E402  pylint: disable=wrong-import-position
import fit  # noqa: E402  pylint: disable=wrong-import-position
import pool  # noqa: E402  pylint: disable=wrong-import-position
import rule  # noqa: E402  pylint: disable=wrong-import-position

GRID = ((0.70, 0.50), (0.80, 0.50), (0.60, 0.40))   # (清仓线, 减半线)，与 V4 同网格
OOS_START = "2025-01-01"


def load() -> tuple:
    """V2 池的 (贵度 q, 横截面键 xs, 原始分数 raw, 月度收益)。q = score/100。"""
    navs = pool.load_navs(codes=rule.CODES)
    rets = S.load_rets(navs)
    raw = FC.load_signal(navs).reindex(rets.index)
    return (raw / 100.0).loc[S.START:], raw.loc[S.START:], raw, rets


def _run(codes: list[str]) -> dict:
    """给定池，跑「横截面 topK + 时间择时」与等权基准，返回全样本与 2025+ 两段绩效。"""
    navs = pool.load_navs(codes=codes)
    rets = S.load_rets(navs)
    raw = FC.load_signal(navs).reindex(rets.index)
    q, xs = (raw / 100.0).loc[S.START:], raw.loc[S.START:]
    sims, _, _ = S.run_variants(q, rets, xs, k=rule.TOP_K, q_out=rule.Q_OUT,
                                q_half=rule.Q_HALF, base_label=f"基准：{len(codes)} 只等权")
    best = sims[f"横截面 top{rule.TOP_K} + 时间择时"]
    base = sims[S.base_key(sims)]
    out = {"n": len(codes), "codes": list(codes)}
    for tag, r in (("all", best), ("all_base", base),
                   ("oos", best.loc[OOS_START:]), ("oos_base", base.loc[OOS_START:])):
        st = S.stats(r.dropna())
        out[tag] = (st["cagr"], st["dd"], st["calmar"])
    out["n_oos"] = len(best.loc[OOS_START:].dropna())
    return out


def render_report(q: pd.DataFrame, raw: pd.DataFrame, rets: pd.DataFrame,
                  sims: dict) -> str:
    """与 V4 `S.render_report` 同骨架，仅把指标名/表头换成 dev250 分数。"""
    codes, name = rule.CODES, rule.NAME
    L = [f"# {rule.TITLE}", ""]
    L += [f"> {s}" for s in rule.SUBTITLE]
    L.append("")

    # 一、当前读数
    last = q.index[-1]
    row = raw.loc[last].dropna()
    order = {c: i + 1 for i, c in enumerate(row.sort_values().index)}
    bq = float(S.board_q(q, S.available(q, rets)).iloc[-1]) * 100.0
    L += ["## 一、当前读数", "",
          "| 标的 | dev250 分数 | 贵度 q | 横截面便宜度排名 |", "|---|---:|---:|---:|"]
    for c in codes:
        if c not in q.columns or pd.isna(q[c].iloc[-1]):
            continue
        L.append(f"| {name.get(c, c)}({c}) | {raw[c].iloc[-1]:.1f} | "
                 f"{q[c].iloc[-1]:.2f} | {order[c]}/{len(order)} |")
    L += ["", f"> 板块分数均值（{len(codes)} 只 q ×100）**{bq:.1f}**"
              f"（阈值 {rule.Q_HALF * 100:.0f} 减半 / {rule.Q_OUT * 100:.0f} 清仓）。"
              "分数 = clip(50 + 200 × dev250, 0, 100)，与 RSI 同为 0–100 绝对刻度；"
              "时间维度用板块均值，横截面取分数最低者。", ""]

    # 二、回测
    L += [f"## 二、回测（{q.index[0]:%Y-%m} ~ {q.index[-1]:%Y-%m}，"
          f"{len(q)} 月，成本单边 0.03%）", "",
          "| 方案 | 年化 | 最大回撤 | Calmar | 波动 | 夏普 | 累计 | 平均仓位 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    ok = S.available(q, rets)
    base_w = S.equal_w(ok)
    mult = S.time_mult(S.board_q(q, ok), rule.Q_OUT, rule.Q_HALF)
    for nm, r in sims.items():
        st = S.stats(r)
        pos = float(base_w.mul(mult, axis=0).sum(axis=1).mean()) if "时间" in nm else 1.0
        L.append(f"| {nm} | {S.fmt_pct(st['cagr'])} | {S.fmt_pct(st['dd'])} | "
                 f"{st['calmar']:.2f} | {S.fmt_pct(st['vol'])} | {st['sharpe']:.2f} | "
                 f"{S.fmt_pct(st['total'], 0)} | {pos:.0%} |")
    n_switch = int((mult.diff().abs() > 1e-9).sum())
    L += ["", f"- 时间维度仓位倍率变动 **{n_switch} 次** / {len(mult)} 个月；"
              f"满仓 {int((mult >= 0.99).sum())} 月、减半 {int(((mult > 0.01) & (mult < 0.99)).sum())} 月、"
              f"清仓 {int((mult <= 0.01).sum())} 月。", ""]

    # 三、分年度
    y = S.yearly(sims)
    L += ["## 三、分年度收益", "", "| 年份 | " + " | ".join(y.columns) + " |",
          "|---|" + "---:|" * len(y.columns)]
    for ts, r in y.iterrows():
        L.append(f"| {int(ts)} | " + " | ".join(S.fmt_pct(v) for v in r.values) + " |")
    L.append("")

    # 四、稳健性
    rb = S.robustness(sims)
    L += ["## 四、稳健性（剔除相对基准贡献最大的 N 个月后的年化）", "",
          "| 方案 | 全部 | 剔除 3 月 | 剔除 5 月 |", "|---|---:|---:|---:|"]
    for _, r in rb.iterrows():
        L.append(f"| {r['方案']} | {S.fmt_pct(r['剔除0'])} | {S.fmt_pct(r['剔除3'])} | "
                 f"{S.fmt_pct(r['剔除5'])} |")
    L += ["", f"- 基准同口径：全部 {S.fmt_pct(S.stats(sims[S.base_key(sims)])['cagr'])}。", ""]
    return "\n".join(L)


def pool_compare() -> list[str]:
    """5 只筛池 vs 全 10 只池 —— 同一套规则、同一段样本（与 V4 同对照）。"""
    a = _run(list(pool.TIMING_CODES))
    b = _run(list(pool.TIMING_CODES_ALL))
    L = ["## 附一：筛选池（5 只） vs 全池（10 只）", "",
         f"同一套规则（横截面 top{rule.TOP_K} + 板块分数 {rule.Q_OUT * 100:.0f}/"
         f"{rule.Q_HALF * 100:.0f}），只差池子。现行实盘口径取 **全 {b['n']} 只**。",
         "",
         "| 池 | 只数 | 全样本 年化 | 回撤 | Calmar | "
         f"{OOS_START[:4]} 起 年化 | 回撤 | Calmar |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, r in (("筛选池（ΔCalmar 双窗口 ≥0.10，历史 5 只）", a),
                   (f"全池（现行口径，{b['n']} 只）", b)):
        L.append(f"| {tag} | {r['n']} | "
                 f"{S.fmt_pct(r['all'][0])} | {S.fmt_pct(r['all'][1])} | {r['all'][2]:.2f} | "
                 f"{S.fmt_pct(r['oos'][0])} | {S.fmt_pct(r['oos'][1])} | {r['oos'][2]:.2f} |")
        L.append(f"| └ 同池等权基准 | {r['n']} | "
                 f"{S.fmt_pct(r['all_base'][0])} | {S.fmt_pct(r['all_base'][1])} | "
                 f"{r['all_base'][2]:.2f} | {S.fmt_pct(r['oos_base'][0])} | "
                 f"{S.fmt_pct(r['oos_base'][1])} | {r['oos_base'][2]:.2f} |")
    L += ["", f"- 「{OOS_START[:4]} 起」= {b['n_oos']} 个月；旧 5 只筛池含选择偏差，"
          "只作历史口径对照（详见 `../v4_rsi/research/_oos_pool.md`）。", ""]
    return L


def fit_table() -> list[str]:
    """逐只最优策略：dev250 择时 vs 买入持有。"""
    rows = fit.fit_all()
    L = ["## 附二：逐只最优策略（dev250 择时 vs 买入持有）", "",
         "单标的跑同一套 `dev250 分数 ≥70 清仓 / ≥50 减半`，与买入持有比 ΔCalmar。"
         f"ΔCalmar ≥ +{fit.BEST_EPS:.2f} → 最优 = **dev250 择时**；否则 → 最优 = **买入持有**。",
         "计算在 `fit.py`（唯一实现），每日报告与看板读同一份结果。", "",
         "| 代码 | 名称 | 月数 | 持有 年化 | 持有 回撤 | 持有 Calmar | "
         "择时 年化 | 择时 回撤 | 择时 Calmar | ΔCalmar | 最优策略 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['code']} | {r['name']} | {r['months']} | "
                 f"{S.fmt_pct(r['cagr_hold'])} | {S.fmt_pct(r['dd_hold'])} | {r['calmar_hold']:.2f} | "
                 f"{S.fmt_pct(r['cagr_sig'])} | {S.fmt_pct(r['dd_sig'])} | {r['calmar_sig']:.2f} | "
                 f"{r['dcalmar']:+.2f} | {'dev250 择时' if r['best'] == 'dev250' else '买入持有'} |")
    hold = [r for r in rows if r["best"] == "hold"]
    L += ["",
          f"- **{len(rows) - len(hold)} 只最优是 dev250 择时、{len(hold)} 只最优是买入持有**"
          f"（{'、'.join(r['code'] for r in hold) or '无'}）。",
          "- 标「买入持有」的标的被减仓是负和：V2 仍可能因横截面分数最低而持有它们，"
          "但不必指望它们贡献择时收益。", ""]
    return L


def main() -> int:
    q, xs, raw, rets = load()
    sims, _, _ = S.run_variants(q, rets, xs, k=rule.TOP_K, q_out=rule.Q_OUT,
                                q_half=rule.Q_HALF, base_label=rule.BASE_LABEL)

    text = render_report(q, raw, rets, sims)
    text += "\n" + "\n".join(S.conclusion(sims, rule.NOTE)) + "\n"

    sens = ["## 附：阈值敏感性（时间维度）", "",
            "| 清仓线 / 减半线 | 年化 | 最大回撤 | Calmar | 减半月数 | 清仓月数 |",
            "|---|---:|---:|---:|---:|---:|"]
    for qo, qh in GRID:
        sm, _, mt = S.run_variants(q, rets, xs, k=rule.TOP_K, q_out=qo, q_half=qh,
                                   base_label=rule.BASE_LABEL)
        st = S.stats(sm["时间：板块贵度择时"])
        sens.append(f"| 分数 {qo * 100:.0f} / {qh * 100:.0f} | {S.fmt_pct(st['cagr'])} | "
                    f"{S.fmt_pct(st['dd'])} | {st['calmar']:.2f} | "
                    f"{int(((mt > 0.01) & (mt < 0.99)).sum())} | {int((mt <= 0.01).sum())} |")
    sens += ["", f"- 基准同口径 Calmar {S.stats(sims[S.base_key(sims)])['calmar']:.2f}。", ""]

    text += "\n" + "\n".join(sens) + "\n"
    text += "\n" + "\n".join(pool_compare()) + "\n"
    text += "\n" + "\n".join(fit_table()) + "\n"
    S.write(rule.OUT_MD, text)

    base = S.stats(sims[S.base_key(sims)])
    print(f"[v2] 样本 {rets.index[0]:%Y-%m}~{rets.index[-1]:%Y-%m} ({len(rets)} 月)")
    for nm, r in sims.items():
        st = S.stats(r)
        print(f"[v2] {nm:24s} 年化 {st['cagr'] * 100:5.1f}%  回撤 {st['dd'] * 100:6.1f}%  "
              f"Calmar {st['calmar']:5.2f}")
    print(f"[v2] 基准 Calmar {base['calmar']:.2f} · 产物 -> "
          f"{os.path.relpath(rule.OUT_MD, _STRAT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
