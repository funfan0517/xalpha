#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13-T · 温度折扣组合 —— 策略回测（对比等权恒持）

策略（月度，月末收盘信号，下月持有；温度 = 50% PE 分位 + 50% PB 分位）：
    温度 ≥85   -> 仓位系数 0.25（留底仓）
    温度 75–85 -> 0.50
    温度 65–75 -> 0.75
    温度 <65   -> 1.00
    目标权重 w_i = 系数_i / N；现金 = 1 − Σw_i；现金按 1.5%/年计息
    单边交易成本 0.10%；每月末再平衡

两个样本：
  A. 长样本（合成收益）：5 个指数（000922 / H30269 / 000824 / 000825 / 930914），
     2019-10 ~ 2026-10（85 个月）。A 股 = 价格收益 + 真实股息率/12；港股 930914 无真实
     股息率历史，只用价格收益（避免期末快照反推值造成前视），故港股腿不含股息。
  B. 真实基金净值：7 只对应基金（090010 / 007467 / 008115 / 561060 / 561580 / 016441 / 018388），
     2023-09 ~ 2026-10（37 个月）。累计净值含分红再投，已扣基金费用。

基准：等权恒持（期初等权买入、不再平衡）与等权月度再平衡。
产物：backtest/_v13_strategy.md · _v13_strategy.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)
for p in (_DIR, _STRAT):
    if p not in sys.path:
        sys.path.insert(0, p)
import rule  # noqa: E402
import data as D  # noqa: E402
import factors as F  # noqa: E402
import pool  # noqa: E402

COST = 0.0010          # 单边
CASH_Y = 0.015         # 现金年化

FUND_OF = {x["index"]: x["fund"] for x in rule.INDEXES}
LONG5 = ["000922", "H30269", "000824", "000825", "930914"]


# ------------------------------------------------------------------ 仓位系数
def mult(t: float, kind: str = "base") -> float:
    if kind == "base":          # 与档位动作一致（rule.pos_mult）
        return rule.pos_mult(t)
    if kind == "aggr":          # 更激进的减仓：沸腾清仓
        return 0.00 if t >= 85 else 0.25 if t >= 75 else 0.50 if t >= 65 else 1.00
    if kind == "gate":          # 二元闸门：偏热以上不持有
        return 0.0 if t >= 65 else 1.0
    if kind == "tilt":          # 满仓冷倾斜：冷的多拿，热少拿，始终 100% 股票
        return 1.50 if t < 35 else 1.25 if t < 45 else 1.00 if t < 65 else 0.75 if t < 75 else 0.50 if t < 85 else 0.25
    raise ValueError(kind)


def target_weights(trow: pd.Series, kind: str) -> pd.Series:
    m = np.array([mult(float(x), kind) for x in trow.values])
    if kind == "tilt":
        return pd.Series(m / m.sum(), index=trow.index)
    return pd.Series(m / len(m), index=trow.index)


# ------------------------------------------------------------------ 收益序列
def synthetic_tr(res: dict, codes) -> pd.DataFrame:
    """价格指数 -> 累计指数；A 股叠加真实月度股息率/12，港股不叠加。

    港股 930914 没有真实股息率历史（官方仅近 20 日 dy1），面板里的 dy 是
    「期末快照派息率 / PE」反推、与 PE 完全共线。把它按月加进收益序列，
    等于把期末信息写进被解释变量（前视）。故港股腿只用价格收益：策略与
    基准仍用同一条序列，相对比较不受影响，但港股全收益水平被系统性低估。
    """
    out = {}
    for c in codes:
        d = F.history_only(res[c])
        r = d["close"].pct_change()
        if rule.BY_INDEX[c]["mkt"] == "CN":
            r = r + d["dy"].shift(1) / 1200.0
        out[c] = (1.0 + r.fillna(0.0)).cumprod()
    return pd.DataFrame(out)


def fund_nav(codes) -> pd.DataFrame:
    navs = pool.load_navs(codes=[FUND_OF[c] for c in codes])
    nav = pd.DataFrame({c: navs[FUND_OF[c]] for c in codes}).resample("ME").last()
    nav = nav.iloc[:-1]           # 去掉未走完的当月
    return nav.dropna(how="any")  # 只在 7 只全部成立的月份上比


# ------------------------------------------------------------------ 模拟
def simulate(R: pd.DataFrame, T: pd.DataFrame, kind: str, cost: float = COST,
             cash_y: float = CASH_Y):
    idx = R.index.intersection(T.index).sort_values()
    w_prev = pd.Series(0.0, index=R.columns)
    eq = 1.0
    curve, tos, exps = [(idx[0], 1.0)], [], []
    for i in range(len(idx) - 1):
        t, t2 = idx[i], idx[i + 1]
        w = target_weights(T.loc[t], kind).reindex(R.columns).fillna(0.0)
        r = R.loc[t2] / R.loc[t] - 1.0
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float((w - w_prev).abs().sum())
        eq *= (1.0 - cost * to) * (1.0 + float((w * r).sum()) + cash_w * cash_y / 12.0)
        w_prev = w
        curve.append((t2, eq))
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(dict(curve)).sort_index()
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def perf(s: pd.Series, cash_y: float = CASH_Y) -> dict:
    r = s.pct_change().dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    vol = float(r.std() * np.sqrt(12))
    mdd = float((s / s.cummax() - 1.0).min())
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=(cagr - cash_y) / vol if vol else np.nan,
                total=(s.iloc[-1] / s.iloc[0] - 1.0) * 100, years=years,
                win=float((r > 0).mean() * 100), worst=float(r.min() * 100),
                best=float(r.max() * 100), n=len(r),
                turnover=getattr(s, "attrs", {}).get("turnover"),
                exposure=getattr(s, "attrs", {}).get("exposure"))


def bench_ew_bh(R: pd.DataFrame) -> pd.Series:
    return R.div(R.iloc[0]).mean(axis=1)


def bench_ew_rebal(R: pd.DataFrame) -> pd.Series:
    r = R.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    return (1.0 + r).cumprod()


def drawdown_episode(s: pd.Series) -> str:
    """最大回撤：峰值日 -> 谷底日 -> 收复日（未收复标注）。"""
    dd = s / s.cummax() - 1.0
    trough = dd.idxmin()
    peak_val = s.loc[:trough].cummax().iloc[-1]
    peak = s.loc[:trough][s.loc[:trough] == peak_val].index[-1]
    after = s.loc[trough:]
    rec = after[after >= peak_val]
    rec_s = rec.index[0].strftime("%Y-%m") if len(rec) else "未收复"
    return f"{peak.strftime('%Y-%m')} → {trough.strftime('%Y-%m')}（{dd.loc[trough]*100:.1f}%），收复 {rec_s}"


# ------------------------------------------------------------------ 报告
def _row(name: str, p: dict) -> str:
    to = "—" if p.get("turnover") is None else f"{p['turnover'] * 100:.1f}%"
    ex = "—" if p.get("exposure") is None else f"{p['exposure'] * 100:.0f}%"
    return (f"| {name} | {p['cagr']:.2f}% | {p['vol']:.1f}% | {p['mdd']:.1f}% | {p['calmar']:.2f} | "
            f"{p['sharpe']:.2f} | {p['total']:.1f}% | {p['win']:.0f}% | {to} | {ex} |")


def run() -> None:
    raw = D.load()
    res = F.compute(raw)
    L = []
    L.append("# V13-T · 温度折扣组合 —— 策略回测\n")
    L.append(f"> 生成 {pd.Timestamp.now():%Y-%m-%d %H:%M} · 数据截至 **{raw['asof'].date()}** · "
             f"单边成本 {COST*100:.2f}% · 现金 {CASH_Y*100:.1f}%/年\n")
    L.append("## 一、策略定义\n")
    L.append("每月最后一个交易日，用 V13 多因子组合温度（执行口径 pe_pb，PE+PB）给每只标的定“仓位系数”，等权底仓 × 系数，剩余进现金：\n")
    L.append("| 温度 | 仓位系数 | 对应动作 |")
    L.append("|---|---:|---|")
    L.append("| ≥85（沸腾） | 0.25 | 只留 1/4 底仓 |")
    L.append("| 75–85（过热） | 0.50 | 减半 |")
    L.append("| 65–75（偏热） | 0.75 | 减到 3/4 |")
    L.append("| <65（中性及以下） | 1.00 | 满权持有 / 定投 |")
    L.append("")
    L.append("目标权重 = 系数 / N；现金 = 1 − Σ权重。**不加杠杆、不做空、不清仓**；温度回落即恢复满权。"
             "每月末再平衡，单边 0.10%。\n")

    # ---------------- A. 长样本：5 指数合成收益（港股仅价格）
    TR = synthetic_tr(res, LONG5)
    T5 = pd.DataFrame({c: F.history_only(res[c])["temp"] for c in LONG5}).dropna(how="any")
    idxA = TR.index.intersection(T5.index).sort_values()
    TRa = TR.loc[idxA]
    Ta = T5.loc[idxA]
    sA = simulate(TRa, Ta, "base")
    sA2 = simulate(TRa, Ta, "aggr")
    sA3 = simulate(TRa, Ta, "gate")
    sA4 = simulate(TRa, Ta, "tilt")
    ewA = bench_ew_bh(TRa)
    ewrA = bench_ew_rebal(TRa)

    L.append(f"## 二、长样本：5 指数合成收益（{idxA[0]:%Y-%m} ~ {idxA[-1]:%Y-%m}，{len(idxA)-1} 个月收益）\n")
    L.append(f"样本：{'、'.join(LONG5)}；A 股 = 价格收益 + 真实股息率/12 月度累积；"
             f"港股 930914 无真实股息率历史，只用价格收益（不叠加期末快照反推的 dy，避免前视）。"
             f"策略与基准用同一条序列，相对比较不受影响，但港股腿的全收益水平被低估。\n")
    L.append("| 方案 | 年化 | 年化波动 | 最大回撤 | Calmar | Sharpe | 累计 | 月胜率 | 月均换手 | 平均股票仓位 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    L.append(_row("**V13-T（档位系数 0.25/0.5/0.75/1）**", perf(sA)))
    L.append(_row("V13-T 激进（0/0.25/0.5/1）", perf(sA2)))
    L.append(_row("V13 二元闸门（≥65 空仓）", perf(sA3)))
    L.append(_row("V13-T 冷倾斜（满仓，权重 ∝ 冷度）", perf(sA4)))
    L.append(_row("基准：等权恒持（不再平衡）", perf(ewA)))
    L.append(_row("基准：等权月度再平衡", perf(ewrA)))
    L.append("")

    # ---------------- B. 真实基金净值
    T7 = pd.DataFrame({c: F.history_only(res[c])["temp"] for c in rule.CODES}).dropna(how="any")
    NAV = fund_nav(rule.CODES)
    idxB = NAV.index.intersection(T7.index).sort_values()
    NAVb = NAV.loc[idxB]
    Tb = T7.loc[idxB]
    sB = simulate(NAVb, Tb, "base")
    sB2 = simulate(NAVb, Tb, "aggr")
    sB3 = simulate(NAVb, Tb, "gate")
    sB4 = simulate(NAVb, Tb, "tilt")
    ewB = bench_ew_bh(NAVb)
    ewrB = bench_ew_rebal(NAVb)

    L.append(f"## 三、真实基金净值：7 只（{idxB[0]:%Y-%m} ~ {idxB[-1]:%Y-%m}，{len(idxB)-1} 个月收益）\n")
    L.append(f"基金：{'、'.join(FUND_OF[c] for c in rule.CODES)}；累计净值含分红再投、已扣基金费用。\n")
    L.append("| 方案 | 年化 | 年化波动 | 最大回撤 | Calmar | Sharpe | 累计 | 月胜率 | 月均换手 | 平均股票仓位 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    L.append(_row("**V13-T（档位系数 0.25/0.5/0.75/1）**", perf(sB)))
    L.append(_row("V13-T 激进（0/0.25/0.5/1）", perf(sB2)))
    L.append(_row("V13 二元闸门（≥65 空仓）", perf(sB3)))
    L.append(_row("V13-T 冷倾斜（满仓，权重 ∝ 冷度）", perf(sB4)))
    L.append(_row("基准：等权恒持（不再平衡）", perf(ewB)))
    L.append(_row("基准：等权月度再平衡", perf(ewrB)))
    L.append("")

    # ---------------- 分年度
    def yearly(s: pd.Series) -> pd.Series:
        m = s.resample("YE").last()
        return m.pct_change().dropna() * 100

    L.append("## 四、分年度收益（%）\n")
    L.append("| 年份 | 长样本 V13 | 长样本 等权恒持 | 基金样本 V13 | 基金样本 等权恒持 |")
    L.append("|---|---:|---:|---:|---:|")
    yA, yB = yearly(sA), yearly(ewA)
    yC, yD = yearly(sB), yearly(ewB)
    years = sorted(set(yA.index) | set(yB.index) | set(yC.index) | set(yD.index))
    for y in years:
        def g(s, y):
            return "—" if y not in s.index else f"{s.loc[y]:.1f}"
        L.append(f"| {y.year} | {g(yA, y)} | {g(yB, y)} | {g(yC, y)} | {g(yD, y)} |")
    L.append("")

    # ---------------- 仓位/换手诊断
    expo = sA.attrs["exposure"]
    to = sA.attrs["turnover"]
    pA, pA2, pA4 = perf(sA), perf(sA2), perf(sA4)
    eA, eAr = perf(ewA), perf(ewrA)
    pB, pB2, pB4 = perf(sB), perf(sB2), perf(sB4)
    eB, eBr = perf(ewB), perf(ewrB)
    L.append("## 五、最大回撤路径\n")
    L.append("| 样本 | 方案 | 最大回撤区间 |")
    L.append("|---|---|---|")
    L.append(f"| 长样本 | V13-T | {drawdown_episode(sA)} |")
    L.append(f"| 长样本 | 等权恒持 | {drawdown_episode(ewA)} |")
    L.append(f"| 长样本 | 等权月度再平衡 | {drawdown_episode(ewrA)} |")
    L.append(f"| 基金样本 | V13-T | {drawdown_episode(sB)} |")
    L.append(f"| 基金样本 | 等权恒持 | {drawdown_episode(ewB)} |")
    L.append(f"| 基金样本 | 等权月度再平衡 | {drawdown_episode(ewrB)} |")
    L.append("")
    L.append("## 六、诊断与结论\n")
    L.append(f"- 平均股票仓位：长样本 **{expo*100:.0f}%**、月均换手 **{to*100:.1f}%**；"
             f"基金样本 **{sB.attrs['exposure']*100:.0f}%**、月均换手 **{sB.attrs['turnover']*100:.1f}%**。"
             "组合温度（pe_pb）在 PE/PB 高位时减仓，不是一直满仓。")
    L.append(f"- **长样本（{idxA[0]:%Y-%m}~{idxA[-1]:%Y-%m}，{len(idxA)-1} 月）**：V13-T 年化 {pA['cagr']:.2f}%、"
             f"最大回撤 {pA['mdd']:.1f}%、Calmar {pA['calmar']:.2f}；等权恒持 {eA['cagr']:.2f}%、{eA['mdd']:.1f}%、"
             f"{eA['calmar']:.2f}；等权月度再平衡 {eAr['cagr']:.2f}%、{eAr['mdd']:.1f}%、{eAr['calmar']:.2f}。"
             f"→ 温度折扣没有增量，回撤{abs(pA['mdd'])-abs(eA['mdd']):+.1f}pp（更差），最简单的等权月度再平衡反而最好。")
    L.append(f"- **基金样本（{idxB[0]:%Y-%m}~{idxB[-1]:%Y-%m}，{len(idxB)-1} 月）**：V13-T 年化 {pB['cagr']:.2f}%、"
             f"回撤 {pB['mdd']:.1f}%、Calmar {pB['calmar']:.2f}；等权恒持 {eB['cagr']:.2f}%、{eB['mdd']:.1f}%、"
             f"{eB['calmar']:.2f}；等权月度再平衡 {eBr['cagr']:.2f}%、{eBr['mdd']:.1f}%、{eBr['calmar']:.2f}。"
             f"→ 收益 {pB['cagr']-eB['cagr']:+.2f}pp/年、回撤浅 {abs(eB['mdd'])-abs(pB['mdd']):.1f}pp，"
             "但样本只有 3 年，不足以下结论。")
    L.append(f"- 冷倾斜版本（满仓、按冷度配权）：长样本 {pA4['cagr']:.2f}%/{pA4['mdd']:.1f}%、"
             f"基金样本 {pB4['cagr']:.2f}%/{pB4['mdd']:.1f}% —— 也没有跑赢等权月度再平衡。")
    diffA = (sA.pct_change() - ewA.pct_change()).dropna()
    diffB = (sB.pct_change() - ewB.pct_change()).dropna()
    L.append(f"- 相对等权恒持的月度超额：长样本 {diffA.mean()*100:+.2f}pp/月（t={diffA.mean()/diffA.std()*np.sqrt(len(diffA)):.2f}）、"
             f"基金样本 {diffB.mean()*100:+.2f}pp/月（t={diffB.mean()/diffB.std()*np.sqrt(len(diffB)):.2f}）—— 统计上都是 0。")
    L.append(f"- **结论：这套温度折扣是“温和降风险”，不是收益增强器。** 长样本 {pA['cagr']-eA['cagr']:+.2f}pp/年、"
             f"基金样本 {pB['cagr']-eB['cagr']:+.2f}pp/年；它没有赢过等权月度再平衡。"
             f"唯一可见的作用是高位减仓，基金样本回撤浅 {abs(eB['mdd'])-abs(pB['mdd']):.1f}pp。"
             "若目标是控回撤，V4 的 RSI 仓位档更直接；若目标是收益，等权月度再平衡更简单。")
    L.append("- **两点口径限制**：① 回撤按**月末净值**计算，真实日频回撤会更深；"
             "② 回测没有新增资金，冷档“分批加仓”在组合层只体现为“不减仓”，无法体现定投摊薄成本的效果。")
    L.append("- **样本边界**：长样本 84 个月、基金样本 37 个月，且 2024–2026 是红利上涨市；"
             "组合温度（pe_pb）与未来收益的 IC 偏负但弱（见 `_v13_report.md`），不要把它当择时信号。"
             "A 股合成收益 = 指数价格 + 股息率/12 月度累积，未计股息税与调样摩擦；港股无真实股息率历史，只用价格收益；"
             "基金样本含费用与分红再投，更接近实盘。")
    L.append("")

    L.append("## 七、重跑\n")
    L.append("```powershell")
    L.append("python strategies/dividend/v13_divtemp/strategy_backtest.py")
    L.append("```")

    os.makedirs(rule.BT_DIR, exist_ok=True)
    with open(os.path.join(rule.BT_DIR, "_v13_strategy.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    summary = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
                   long_sample=dict(period=[str(idxA[0].date()), str(idxA[-1].date())],
                                    v13=perf(sA), ew_bh=perf(ewA), ew_rebal=perf(ewrA),
                                    aggr=perf(sA2), gate=perf(sA3)),
                   fund_sample=dict(period=[str(idxB[0].date()), str(idxB[-1].date())],
                                    v13=perf(sB), ew_bh=perf(ewB), ew_rebal=perf(ewrB),
                                    aggr=perf(sB2), gate=perf(sB3)))
    with open(os.path.join(rule.BT_DIR, "_v13_strategy.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1, default=float)
    print("wrote", os.path.join(rule.BT_DIR, "_v13_strategy.md"))
    for name, p in [("V13 long", perf(sA)), ("EW long", perf(ewA)), ("V13 fund", perf(sB)), ("EW fund", perf(ewB))]:
        print(name, {k: round(v, 2) if isinstance(v, float) else v for k, v in p.items()})


if __name__ == "__main__":
    run()