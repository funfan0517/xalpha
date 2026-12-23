#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 温度折扣回测引擎（自包含，不依赖 V13）。

供 combo / backtest / daily / research 共用的引擎函数：
  * mult / target_weights：温度 -> 仓位系数（opt=按 factor 查每因子表、未指定走全局 aggr；base=优化前基线；aggr/gate/tilt 对照）
  * simulate / perf：月末再平衡净值模拟与绩效指标
  * synthetic_tr / fund_nav：合成收益与基金累计净值两条收益序列
  * bench_ew_bh / bench_ew_rebal / drawdown_episode：基准与回撤路径诊断

执行口径：月末再平衡、单边 0.10%、现金 1.5%/年；目标权重 = 系数 / N。
"""
from __future__ import annotations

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
import _factors as F  # noqa: E402
import pool  # noqa: E402

COST = rule.COST
CASH_Y = rule.CASH_Y

FUND_OF = {x["index"]: x["fund"] for x in rule.INDEXES}
LONG5 = ["000922", "H30269", "000824", "000825", "930914"]


# ------------------------------------------------------------------ 仓位系数
def mult(t: float, kind: str = "opt", factor: str | None = None) -> float:
    if kind == "opt":           # 优化后动作表（未指定 factor 走全局 aggr；指定则查该因子的表）
        return rule.pos_mult(t, factor=factor)
    if kind == "base":          # 优化前基线（0.25/0.50/0.75/1.00），供对照
        return rule.pos_mult_base(t)
    if kind == "aggr":          # 与 opt 等价（沸腾清仓）
        return 0.00 if t >= 85 else 0.25 if t >= 75 else 0.50 if t >= 65 else 1.00
    if kind == "gate":          # 二元闸门：偏热以上不持有
        return 0.0 if t >= 65 else 1.0
    if kind == "tilt":          # 满仓冷倾斜：冷的多拿，热少拿，始终 100% 股票
        return 1.50 if t < 35 else 1.25 if t < 45 else 1.00 if t < 65 else 0.75 if t < 75 else 0.50 if t < 85 else 0.25
    raise ValueError(kind)


def target_weights(trow: pd.Series, kind: str, factor: str | None = None) -> pd.Series:
    m = np.array([mult(float(x), kind, factor=factor) for x in trow.values])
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
             cash_y: float = CASH_Y, factor: str | None = None):
    idx = R.index.intersection(T.index).sort_values()
    w_prev = pd.Series(0.0, index=R.columns)
    eq = 1.0
    curve, tos, exps = [(idx[0], 1.0)], [], []
    for i in range(len(idx) - 1):
        t, t2 = idx[i], idx[i + 1]
        w = target_weights(T.loc[t], kind, factor=factor).reindex(R.columns).fillna(0.0)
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
