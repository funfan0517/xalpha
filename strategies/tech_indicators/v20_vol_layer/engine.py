# -*- coding: utf-8 -*-
"""V20 · 绩效计算（从 vol_legs/v10_vol_layer 原样复制，不反向 import vol_legs）。

`vol_layer.perf()`/`calmar()` 只用 `metrics()` 这一个函数；本文件自包含，
杜绝家族里 5 个同名 `engine.py` 的导入漂移。

⚠ 口径沿用 V10：年化按 `periods=252`（vol20 也用 √252）、夏普里扣 `CASH_ANNUAL`。
这与 tech_indicators 家族其余变种的 `_cost.py`（365 日历日、夏普 rf=0）**不同口径**，
本变种报告不与家族其它变种横比（见 README §6）。
"""
import math

import rule  # noqa: E402  本目录规则（同目录导入）


def metrics(nav, rf=None, periods=252):
    """净值 -> {cum, ann, vol, mdd, sharpe, days}（V10 口径，252 交易日年化）。"""
    rf = rule.CASH_ANNUAL if rf is None else rf
    nav = nav.dropna()
    if len(nav) < 3:
        return dict(cum=0.0, ann=0.0, vol=0.0, mdd=0.0, sharpe=0.0, days=len(nav))
    rs = nav.pct_change().dropna().tolist()
    n = len(rs)
    growth = float(nav.iloc[-1] / nav.iloc[0])
    ann = growth ** (periods / n) - 1.0
    mu = sum(rs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in rs) / n) * math.sqrt(periods)
    peak, mdd = float(nav.iloc[0]), 0.0
    for v in nav:
        peak = max(peak, float(v))
        mdd = min(mdd, float(v) / peak - 1.0)
    return dict(cum=growth - 1.0, ann=ann, vol=sd, mdd=mdd,
                sharpe=(ann - rf) / sd if sd > 1e-9 else 0.0, days=n)
