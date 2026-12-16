#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V4 · 「每周五调仓」vs 现行月末调仓 —— 全口径对照

要回答
------
用户问：V4 是按月持有的，改成**每周五**调仓效果如何？
本脚本把规则完全不变（板块 RSI ≥70 清仓 / ≥50 减半；横截面 RSI 最低 2 只等权），
只把**信号取样与生效频率**从月末改成每周五（周五收盘算、下周生效），
在**同一段样本、同一套成本**下对照。另把距高点门槛（3%/5%）也放到周频上测。

频率口径（关键，不可直接套月频引擎）
------------------------------------
* 周频净值：`resample("W-FRI").last().ffill()` → 每周最后一个可得净值日
* 周频收益：周净值 pct_change；周频 RSI：日频 Wilder RSI14 在周五取值
* 成本：单边 0.03%，按周度 Σ|Δw| 计（**调仓越频繁成本越高**，这是核心代价）
* 货基：1.40%/年常数 → 周利率 (1.014)^(1/52)−1
* 年化：cagr = nav^(52/N)−1、波动 ×√52（月频版是 12）
* 信号 `w.shift(1)`：周五信号下周生效，无前视

产物（AGENTS §8.4 ④）
    v4_rsi/research/weekly_rebalance/_weekly_rebalance.{py,md}

用法::

    python strategies/dividend/v4_rsi/research/weekly_rebalance/_weekly_rebalance.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V4 = os.path.dirname(_RES)
_STRAT = os.path.dirname(_V4)
for _p in (_HERE, _RES, os.path.join(_RES, "dist_from_high"),
           os.path.join(_RES, "threshold_gate"), os.path.join(_RES, "rsi_gate"),
           _V4, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import pool  # noqa: E402  pylint: disable=wrong-import-position
import rule as V4  # noqa: E402  pylint: disable=wrong-import-position
import _dist_from_high as D  # noqa: E402  pylint: disable=wrong-import-position

OUT_MD = os.path.join(_HERE, "_weekly_rebalance.md")
MF_ANNUAL = 0.0140
MF_WEEK = (1.0 + MF_ANNUAL) ** (1.0 / 52.0) - 1.0
MF_MONTH = (1.0 + MF_ANNUAL) ** (1.0 / 12.0) - 1.0
OOS_START = "2025-01-01"
PPY_W, PPY_M = 52, 12            # periods per year: 周 / 月


# ------------------------------------------------------------------ 数据
def weekly_panel() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    navs = pool.load_navs(codes=V4.CODES)
    wnav = navs.resample("W-FRI").last().ffill()
    rets = wnav.pct_change().loc[S.START:].dropna(how="all")
    rsi_d = pd.DataFrame({c: S.rsi_series(navs[c].dropna()) for c in navs.columns})
    rsi_w = rsi_d.resample("W-FRI").last().reindex(rets.index)
    return rets, rsi_w, navs


def monthly_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    navs = pool.load_navs(codes=V4.CODES)
    rets = S.load_rets(navs)
    rsi_m = S.load_signal("rsi", navs).reindex(rets.index)
    return rets, rsi_m


# ------------------------------------------------------------------ 回测
def simulate(w: pd.DataFrame, rets: pd.DataFrame, cash_rate: float) -> pd.Series:
    wl = w.reindex(rets.index).shift(1).fillna(0.0)
    cash = (1.0 - wl.sum(axis=1)).clip(lower=0.0)
    port = (wl * rets).sum(axis=1, min_count=1) + cash * cash_rate
    turn = (wl - wl.shift(1).fillna(0.0)).abs().sum(axis=1)
    return (port - turn * S.FEE).dropna()


def stats(r: pd.Series, ppy: int) -> dict:
    nav = (1 + r).cumprod()
    yrs = max(len(r) / ppy, 1e-9)
    cagr = nav.iloc[-1] ** (1 / yrs) - 1
    dd = float((nav / nav.cummax() - 1).min())
    vol = float(r.std() * np.sqrt(ppy))
    return {"cagr": cagr, "dd": dd, "calmar": cagr / abs(dd) if dd else float("nan"),
            "vol": vol, "sharpe": float(r.mean() * ppy) / vol if vol else float("nan"),
            "total": float(nav.iloc[-1] - 1), "n": len(r)}


def profile(w: pd.DataFrame, rets: pd.DataFrame, cash_rate: float,
            ppy: int) -> dict:
    r = simulate(w, rets, cash_rate)
    st = stats(r, ppy)
    wl = w.reindex(rets.index).shift(1).fillna(0.0)
    turn = (wl - wl.shift(1).fillna(0.0)).abs().sum(axis=1)
    st.update(expo=float(wl.sum(axis=1).mean()),
              turnover=float(turn.mean() * ppy),
              nav=(1 + r).cumprod(), ret=r)
    return st


def segment(st: dict, start: str, ppy: int) -> dict:
    r = st["ret"].loc[start:].dropna()
    return stats(r, ppy)


def weights(rsi: pd.DataFrame, rets: pd.DataFrame, dist=None,
            cut: float = 0.05) -> tuple[pd.DataFrame, pd.Series]:
    ok = rsi.notna() & rets.notna()
    bq = rsi.where(ok).mean(axis=1)
    mult = S.time_mult(bq / 100.0, V4.Q_OUT, V4.Q_HALF)
    top = S.top_w(rsi.where(ok), ok, V4.TOP_K)
    if dist is not None:
        g = top.where((dist <= -cut) & (top > 0), 0.0)
        tot = g.sum(axis=1)
        has = tot > 1e-12
        top = g.div(tot.where(has), axis=0).fillna(0.0)
        return top.mul(mult, axis=0), has
    return top.mul(mult, axis=0), pd.Series(True, index=rsi.index)


# ------------------------------------------------------------------ 报告
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rets_w, rsi_w, navs = weekly_panel()
    rets_m, rsi_m = monthly_panel()
    # D.dist_from_high 内部硬编码 resample("ME")，周频必须自己按 W-FRI 采样。
    # 日频 rolling(250).max() 只用历史 → causal，无前视。
    _hi = navs.rolling(D.LOOKBACK, min_periods=D.MIN_N).max()
    dist_w = (navs / _hi - 1.0).resample("W-FRI").last().reindex(rets_w.index)
    dist_m = D.dist_from_high(navs, rets_m)

    panels = {}
    wm, _ = weights(rsi_m, rets_m)
    panels["月频 V4（现行）"] = (profile(wm, rets_m, MF_MONTH, PPY_M), PPY_M)
    ww, _ = weights(rsi_w, rets_w)
    panels["周频 V4"] = (profile(ww, rets_w, MF_WEEK, PPY_W), PPY_W)
    for cut in (0.03, 0.05):
        wg, _ = weights(rsi_w, rets_w, dist_w, cut)
        panels[f"周频 V4 + 距高点{cut * 100:.0f}%"] = (
            profile(wg, rets_w, MF_WEEK, PPY_W), PPY_W)

    # 同周频的等权基准（扣掉成本后的公平对照）
    ok_w = rsi_w.notna() & rets_w.notna()
    eq_w = S.equal_w(ok_w)
    eqp = profile(eq_w, rets_w, MF_WEEK, PPY_W)

    L = [
        "# V4 · 每周五调仓 vs 月末调仓",
        "",
        f"> 样本 周频 {rets_w.index[0]:%Y-%m-%d}~{rets_w.index[-1]:%Y-%m-%d}"
        f"（{len(rets_w)} 周）/ 月频 {rets_m.index[0]:%Y-%m}~{rets_m.index[-1]:%Y-%m}"
        f"（{len(rets_m)} 月）· 检验段 {OOS_START[:4]} 起 · 全池 10 只 · "
        f"单边 0.03% · 货基 1.40%/年。",
        "> 规则完全不变（板块 RSI ≥70 清仓/≥50 减半 + 横截面 RSI 最低 2 只等权），"
        "只改**信号取样与生效频率**：周五收盘算、下周生效。",
        "> 机械规则输出，非投资建议。周频方案**只留研究产物**，不改 `rule.py`、不进每日报告。",
        "",
        "## 一、主结果",
        "",
        "| 方案 | 年化 | 回撤 | Calmar | 夏普 | 平均仓位 | 年化换手 | "
        f"{OOS_START[:4]} 起 年化 | {OOS_START[:4]} 起 Calmar |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, (p, ppy) in panels.items():
        s = segment(p, OOS_START, ppy)
        L.append(f"| {name} | {S.fmt_pct(p['cagr'])} | {S.fmt_pct(p['dd'])} | "
                 f"{p['calmar']:.2f} | {p['sharpe']:.2f} | {p['expo']:.0%} | "
                 f"{p['turnover'] * 100:.0f}% | {S.fmt_pct(s['cagr'])} | {s['calmar']:.2f} |")
    L += [f"| 周频等权基准（10 只满仓） | {S.fmt_pct(eqp['cagr'])} | "
          f"{S.fmt_pct(eqp['dd'])} | {eqp['calmar']:.2f} | {eqp['sharpe']:.2f} | "
          f"{eqp['expo']:.0%} | {eqp['turnover'] * 100:.0f}% | — | — |", ""]

    # 决策次数与成本拆分（零成本对照：区分「成本」与「信号噪声」）
    mv = panels["月频 V4（现行）"][0]
    wv = panels["周频 V4"][0]
    mturn = mv["turnover"]
    wturn = wv["turnover"]

    def no_fee(w: pd.DataFrame, rets: pd.DataFrame, cash_rate: float, ppy: int) -> dict:
        wl = w.reindex(rets.index).shift(1).fillna(0.0)
        cash = (1.0 - wl.sum(axis=1)).clip(lower=0.0)
        r = ((wl * rets).sum(axis=1, min_count=1) + cash * cash_rate).dropna()
        return stats(r, ppy)

    mz = no_fee(wm, rets_m, MF_MONTH, PPY_M)
    ww, _ = weights(rsi_w, rets_w)
    wz = no_fee(ww, rets_w, MF_WEEK, PPY_W)
    L += ["## 二、换手与成本（零成本对照拆分）", "",
          f"- 月频 V4 年化换手 **{mturn * 100:.0f}%**，周频 V4 **{wturn * 100:.0f}%**"
          f"（{wturn / mturn:.1f}×）。按单边 0.03% 计，年成本从 "
          f"{mturn * S.FEE * 100:.2f}% 升到 {wturn * S.FEE * 100:.2f}%。",
          f"- 但**成本不是主因**：零成本下周频仍是 {S.fmt_pct(wz['cagr'])} / Calmar "
          f"{wz['calmar']:.2f}，月频 {S.fmt_pct(mz['cagr'])} / {mz['calmar']:.2f} —— "
          f"含成本时差 {(mv['cagr'] - wv['cagr']) * 100:.1f}pp、零成本时反而差 "
          f"{(mz['cagr'] - wz['cagr']) * 100:.1f}pp —— **成本只解释了很小一部分**。"
          "真正的问题是 **RSI14 在周度上噪声更多**：top2 频繁换位、档位在 50/70 附近反复横跳，"
          "周频版本甚至跑不赢同频等权基准（Calmar "
          f"{wv['calmar']:.2f} vs {eqp['calmar']:.2f}）。", ""]

    # 分年度（周频 V4 vs 月频 V4）
    mr = panels["月频 V4（现行）"][0]["ret"]
    wr = panels["周频 V4"][0]["ret"]
    y = pd.DataFrame({"月频 V4": mr, "周频 V4": wr})
    y = (1 + y).groupby(y.index.year).prod() - 1
    L += ["## 三、分年度", "", "| 年份 | 月频 V4 | 周频 V4 |", "|---|---:|---:|"]
    for ts, row in y.iterrows():
        L.append(f"| {int(ts)} | {S.fmt_pct(row['月频 V4'])} | "
                 f"{S.fmt_pct(row['周频 V4'])} |")

    nwin = int((y["周频 V4"] > y["月频 V4"]).sum())
    L += ["",
          "## 四、结论", "",
          f"1. **周频调仓没有跑赢月频**：Calmar {wv['calmar']:.2f} vs "
          f"{mv['calmar']:.2f}，年化 {S.fmt_pct(wv['cagr'])} vs {S.fmt_pct(mv['cagr'])}；"
          f"分年度周频只赢 {nwin}/{len(y)} 年。零成本对照证明主因是**周频信号噪声**"
          f"（{S.fmt_pct(wz['cagr'])} vs 月频零成本 {S.fmt_pct(mz['cagr'])}），"
          f"换手放大 {wturn / mturn:.1f}× 的成本只占小部分。",
          f"2. **周频 + 距高点门槛也无增量**："
          + "、".join(f"{cut * 100:.0f}% 档 Calmar "
                     f"{panels[f'周频 V4 + 距高点{cut * 100:.0f}%'][0]['calmar']:.2f}"
                     for cut in (0.03, 0.05))
          + f"，仍低于月频 V4 的 {mv['calmar']:.2f}。门槛在月频上的优势（5% 档 2.35）"
          "在周频上被换手稀释。",
          "3. **维持月末调仓**：V4 的信号是慢变量（RSI14 + 板块均值），"
          "提高取样频率只增加噪声与成本，没有新增信息。",
          "",
          "### 处置建议", "",
          "- 按硬规则（新方案未稳定不进每日报告）：周频方案只留研究产物，"
          "不改 `rule.py`、不进 `daily_digest` / `intraday_preview`。",
          "",
          f"> 复现：`python strategies/dividend/v4_rsi/research/weekly_rebalance/"
          f"{os.path.basename(__file__)}`",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"[weekly] 周 {len(rets_w)} 期 / 月 {len(rets_m)} 期")
    for name, (p, _) in panels.items():
        print(f"[weekly] {name:24s} 年化 {p['cagr'] * 100:5.1f}%  回撤 "
              f"{p['dd'] * 100:6.1f}%  Calmar {p['calmar']:5.2f}  换手 "
              f"{p['turnover'] * 100:5.0f}%")
    print(f"[weekly] 产物 -> {os.path.relpath(OUT_MD, _HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
