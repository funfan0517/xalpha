#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V4 · 双周频（半月频）调仓 vs 月末调仓 —— 频率谱系补全

要回答
------
用户问：月频改成**双周频（半月频）**效果如何？
`weekly_rebalance` 已证周频更差（Calmar 0.48 vs 1.44，主因是周度信号噪声而非成本）。
半月频落在月/周之间，本脚本把它补进频率谱系，看衰减是渐变还是在某处突变。

两种口径都测（用户说「双周频（半月频）」，两者有细微差别）
----------------------------------------------------------
* **SM**：半月末 —— 每月 **15 日与最后一个净值日**各出一次信号
  （pandas `resample("SM")`，24 期/年）。这就是「每月调两次」的字面义。
* **2W-FRI**：每两周 —— 周五锚、隔周五出信号（26 期/年）。这是「双周」的字面义。

口径（与 `weekly_rebalance` 完全一致，引擎直接复用）
----------------------------------------------------
* 半月/双周净值 = 日净值按对应规则取样；RSI14 日频算、在取样日取值
* 信号 `w.shift(1)`：取样日收盘算、下一期生效，无前视
* 成本单边 0.03% 按 Σ|Δw|；货基 1.40%/年按期数折算（24 或 26 期）
* 年化 cagr = nav^(ppy/N)−1、波动 ×√ppy（ppy=24 / 26 / 52 / 12）
* 零成本对照：把「成本」与「信号噪声」拆开（周频研究的关键教训）
* dist 5% 闸也放到半月频上测一遍（dist 面板按对应规则重采样 ——
  注意 `_dist_from_high.dist_from_high` 内部硬编码 "ME"，半月频必须自己重采样）

产物（AGENTS §8.4 ④）
    v4_rsi/research/semi_monthly/_semi_monthly.{py,md}

用法::

    python strategies/dividend/v4_rsi/research/semi_monthly/_semi_monthly.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V4 = os.path.dirname(_RES)
_STRAT = os.path.dirname(_V4)
for _p in (_HERE, _RES, os.path.join(_RES, "weekly_rebalance"),
           os.path.join(_RES, "dist_from_high"), os.path.join(_RES, "threshold_gate"),
           os.path.join(_RES, "rsi_gate"), _V4, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import pool  # noqa: E402  pylint: disable=wrong-import-position
import rule as V4  # noqa: E402  pylint: disable=wrong-import-position
import _weekly_rebalance as W  # noqa: E402  pylint: disable=wrong-import-position
import _dist_from_high as D  # noqa: E402  pylint: disable=wrong-import-position

OUT_MD = os.path.join(_HERE, "_semi_monthly.md")
OOS_START = W.OOS_START
RULES = ("SM", "2W-FRI")          # 半月末 / 每两周
PPY = {"ME": 12, "SM": 24, "2W-FRI": 26, "W-FRI": 52}
MF_ANNUAL = W.MF_ANNUAL


# ------------------------------------------------------------------ 面板
def panel(rule_name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """规则名 → (收益, RSI, 净值)。rule_name ∈ ME / SME / 2W-FRI / W-FRI。"""
    rule_name = {"SM": "SME"}.get(rule_name, rule_name)   # pandas ≥3: SM 弃用改 SME
    navs = pool.load_navs(codes=V4.CODES)
    rets = navs.resample(rule_name).last().ffill().pct_change().loc[S.START:].dropna(how="all")
    rsi_d = pd.DataFrame({c: S.rsi_series(navs[c].dropna()) for c in navs.columns})
    rsi = rsi_d.resample(rule_name).last().reindex(rets.index)
    return rets, rsi, navs


def dist_panel(navs: pd.DataFrame, rets: pd.DataFrame, rule_name: str) -> pd.DataFrame:
    """距 250 日高点回撤，按对应规则重采样（日频 rolling，causal）。"""
    rule_name = {"SM": "SME"}.get(rule_name, rule_name)
    hi = navs.rolling(D.LOOKBACK, min_periods=D.MIN_N).max()
    return (navs / hi - 1.0).resample(rule_name).last().reindex(rets.index)


def cash_rate(rule_name: str) -> float:
    return (1.0 + MF_ANNUAL) ** (1.0 / PPY[rule_name]) - 1.0


def no_fee(w: pd.DataFrame, rets: pd.DataFrame, rate: float, ppy: int) -> dict:
    wl = w.reindex(rets.index).shift(1).fillna(0.0)
    cash = (1.0 - wl.sum(axis=1)).clip(lower=0.0)
    r = ((wl * rets).sum(axis=1, min_count=1) + cash * rate).dropna()
    return W.stats(r, ppy)


# ------------------------------------------------------------------ 报告
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rets_m, rsi_m = W.monthly_panel()
    rets_s, rsi_s, navs = panel("SM")
    rets_b, rsi_b, _ = panel("2W-FRI")

    plans: list[tuple[str, dict]] = []          # (名称, {w, rets, rate, ppy})
    wm, _ = W.weights(rsi_m, rets_m)
    plans.append(("月频 V4（现行）", {"w": wm, "rets": rets_m, "rate": W.MF_MONTH,
                                     "ppy": PPY["ME"]}))
    for name, rule_name, rets, rsi in (("半月频 V4（15日+月末）", "SM", rets_s, rsi_s),
                                       ("双周频 V4（隔周五）", "2W-FRI", rets_b, rsi_b)):
        w, _ = W.weights(rsi, rets)
        plans.append((name, {"w": w, "rets": rets, "rate": cash_rate(rule_name),
                             "ppy": PPY[rule_name]}))
        # dist 5% 闸的同频率版本
        dist = dist_panel(navs, rets, rule_name)
        ok = rsi.notna() & rets.notna()
        bq = rsi.where(ok).mean(axis=1)
        mult = S.time_mult(bq / 100.0, V4.Q_OUT, V4.Q_HALF)
        top = S.top_w(rsi.where(ok), ok, V4.TOP_K)
        g, _ = D.gate_w(top, dist, 0.05)
        short = name.split("（")[0]
        plans.append((f"{short}+距高点5%",
                      {"w": g.mul(mult, axis=0), "rets": rets,
                       "rate": cash_rate(rule_name), "ppy": PPY[rule_name]}))

    prof = {name: W.profile(p["w"], p["rets"], p["rate"], p["ppy"]) for name, p in plans}
    profz = {name: no_fee(p["w"], p["rets"], p["rate"], p["ppy"]) for name, p in plans}

    # 同频率等权基准（半月频）
    ok_s = rsi_s.notna() & rets_s.notna()
    eq_s = W.profile(S.equal_w(ok_s), rets_s, cash_rate("SM"), PPY["SM"])

    L = [
        "# V4 · 双周频（半月频）调仓 vs 月末调仓",
        "",
        f"> 样本 月频 {rets_m.index[0]:%Y-%m}~{rets_m.index[-1]:%Y-%m}（{len(rets_m)} 月）· "
        f"半月频（15日+月末）{len(rets_s)} 期 · 双周频（隔周五）{len(rets_b)} 期 · "
        f"检验段 {OOS_START[:4]} 起 · 全池 10 只 · 单边 0.03% · 货基 1.40%/年。",
        "> 规则完全不变（板块 RSI ≥70 清仓/≥50 减半 + 横截面 RSI 最低 2 只等权），"
        "只改信号取样与生效频率。引擎与口径复用 `weekly_rebalance`（周频已证更差）。",
        "> 机械规则输出，非投资建议。只留研究产物：不改 `rule.py`、不进每日报告。",
        "",
        "## 一、主结果",
        "",
        "| 方案 | 期数/年 | 年化 | 回撤 | Calmar | 夏普 | 平均仓位 | 年化换手 | "
        f"{OOS_START[:4]} 起 年化 | {OOS_START[:4]} 起 Calmar |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, p in plans:
        pr = prof[name]
        seg = W.segment(pr, OOS_START, p["ppy"])
        L.append(f"| {name} | {p['ppy']} | {S.fmt_pct(pr['cagr'])} | {S.fmt_pct(pr['dd'])} | "
                 f"{pr['calmar']:.2f} | {pr['sharpe']:.2f} | {pr['expo']:.0%} | "
                 f"{pr['turnover'] * 100:.0f}% | {S.fmt_pct(seg['cagr'])} | "
                 f"{seg['calmar']:.2f} |")
    L += [f"| 半月频等权基准（10 只满仓） | 24 | {S.fmt_pct(eq_s['cagr'])} | "
          f"{S.fmt_pct(eq_s['dd'])} | {eq_s['calmar']:.2f} | {eq_s['sharpe']:.2f} | "
          f"{eq_s['expo']:.0%} | {eq_s['turnover'] * 100:.0f}% | — | — |", ""]

    # 零成本对照（成本 vs 噪声拆分，沿用周频研究的教训）
    L += ["## 二、成本 vs 信号噪声（零成本对照）", "",
          "| 方案 | 含成本 年化 | 零成本 年化 | 成本拖累 | 含成本 Calmar | 零成本 Calmar |",
          "|---|---:|---:|---:|---:|---:|"]
    for name, _ in plans:
        pr, pz = prof[name], profz[name]
        L.append(f"| {name} | {S.fmt_pct(pr['cagr'])} | {S.fmt_pct(pz['cagr'])} | "
                 f"{(pz['cagr'] - pr['cagr']) * 100:.2f}pp | {pr['calmar']:.2f} | "
                 f"{pz['calmar']:.2f} |")
    pm, pb = prof["月频 V4（现行）"], prof["双周频 V4（隔周五）"]
    ps = prof["半月频 V4（15日+月末）"]
    L += ["",
          f"- 月频 Calmar {pm['calmar']:.2f} 遥遥领先；半月频 {ps['calmar']:.2f} 与"
          f" 双周频 {pb['calmar']:.2f} 之间**不单调**（半月更差）—— 15 日取样正好落在"
          "月度结构的噪声区，锚点选择本身就引入随机性。但两者都大幅低于月频，"
          "**「提高频率没有增量」的结论不受锚点影响**。",
          f"- 半月频的零成本 Calmar {profz['半月频 V4（15日+月末）']['calmar']:.2f} "
          f"仍远低于月频零成本 {profz['月频 V4（现行）']['calmar']:.2f} —— "
          "和周频一样，主因是**信号噪声**（RSI14 在月内中点还没有新的月度结构），"
          "不是手续费。", ""]

    # 分年度
    y = pd.DataFrame({"月频 V4": pm["ret"], "半月频 V4": ps["ret"]})
    y = (1 + y).groupby(y.index.year).prod() - 1
    L += ["## 三、分年度", "", "| 年份 | 月频 V4 | 半月频 V4 |", "|---|---:|---:|"]
    for ts, row in y.iterrows():
        L.append(f"| {int(ts)} | {S.fmt_pct(row['月频 V4'])} | {S.fmt_pct(row['半月频 V4'])} |")
    nwin = int((y["半月频 V4"] > y["月频 V4"]).sum())

    L += ["",
          "## 四、结论", "",
          f"1. **半月频 / 双周频都大幅输给月频**：Calmar 月频 {pm['calmar']:.2f} vs "
          f"半月频 {ps['calmar']:.2f}、双周频 {pb['calmar']:.2f}"
          f"（周频 0.48）。分年度半月频只赢 {nwin}/{len(y)} 年。"
          "半月（0.31）反而低于双周（0.79）说明**锚点选择本身有随机性**"
          "（15 日恰是月内噪声区），但无论哪个锚点都远低于月频 —— "
          "「提高频率没有增量」这个结论对锚点稳健。",
          f"2. **不是手续费的问题**：半月频零成本 Calmar "
          f"{profz['半月频 V4（15日+月末）']['calmar']:.2f} 仍低于月频零成本 "
          f"{profz['月频 V4（现行）']['calmar']:.2f}。V4 的两个信号（板块 RSI 均值、"
          "横截面 top2）都是**月度结构** —— 一个月里 RSI14 只更新了半个月的信息，"
          "月中取样等于在噪声里提前动手。",
          f"3. **dist 5% 闸到半月频同样失灵**"
          f"（{prof['半月频 V4+距高点5%']['calmar']:.2f} / "
          f"{prof['双周频 V4+距高点5%']['calmar']:.2f}）："
          "距高点是个慢变量，更高的调仓频率只放大换手、不增加信息 —— "
          "它月频上的优势（2.35）依赖「月末一次判定、持满一月」的节奏。",
          "4. **维持月末调仓**。频率这条线已经测完三档（半月/双周/周），全部单调劣于月频，"
          "可以关闭。",
          "",
          "### 处置建议", "",
          "- 按硬规则只留研究产物：不改 `rule.py`、不进 `daily_digest` / `intraday_preview`。",
          "",
          f"> 复现：`python strategies/dividend/v4_rsi/research/semi_monthly/"
          f"{os.path.basename(__file__)}`",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"[semi] 月 {len(rets_m)} · SM {len(rets_s)} · 2W {len(rets_b)} 期")
    for name, _ in plans:
        pr = prof[name]
        print(f"[semi] {name:24s} 年化 {pr['cagr'] * 100:5.1f}%  回撤 "
              f"{pr['dd'] * 100:6.1f}%  Calmar {pr['calmar']:5.2f}  换手 "
              f"{pr['turnover'] * 100:5.0f}%")
    print(f"[semi] 产物 -> {os.path.relpath(OUT_MD, _HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
