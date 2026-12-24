#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · dev250 指标与 0–100 绝对刻度分数（唯一计算源）。

替代 V4 的 `Wilder RSI14`，其余执行口径与 V4 完全相同：

* 数据：基金**累计净值**（`pool.load_navs` 的 `totvalue`，含分红再投）；
* 原始值：`dev250 = close / MA250 − 1`，日频滚动、满 250 根才给值；
* 分数：`score = clip(50 + 200 × dev250, 0, 100)`（越高越热/越贵），
  与 RSI 一样保留**绝对刻度、不做分位化** —— 因此不依赖 36 个月预热，
  样本起点与 V4 一致；
* 标定：0% 乖离（价格正好在年线上）= 50 分（中轴）、+10% = 70 分
  （与 V4 的清仓线对齐）、−10% = 30 分、±25% 封顶/封底。

月末取分数做决策，与 V4 的「月末信号、下月生效」同口径。
"""
from __future__ import annotations

import pandas as pd

import pool
import rule as V2


def dev250_series(nav: pd.Series, window: int = V2.WINDOW) -> pd.Series:
    """年线乖离 `close / MA250 − 1`（日频滚动、满 250 根才给值）。"""
    nav = nav.dropna().astype(float)
    return nav / nav.rolling(window, min_periods=window).mean() - 1.0


def score_series(nav: pd.Series, window: int = V2.WINDOW) -> pd.Series:
    """dev250 → 0–100 绝对刻度分数（越高越热）。"""
    return (V2.MID + V2.SCALE * dev250_series(nav, window)).clip(0.0, 100.0)


def _month_end(s: pd.Series) -> pd.Series:
    return s.resample("ME").last().dropna()


def load_dev(navs: pd.DataFrame | None = None) -> pd.DataFrame:
    """月末 dev250 原始宽表（date × 基金）。"""
    navs = pool.load_navs(codes=V2.CODES) if navs is None else navs
    return pd.DataFrame({c: _month_end(dev250_series(navs[c].dropna()))
                         for c in navs.columns}).sort_index()


def load_signal(navs: pd.DataFrame | None = None) -> pd.DataFrame:
    """月末分数宽表（date × 基金），与 `_single_signal.load_signal('rsi', navs)` 同接口。"""
    navs = pool.load_navs(codes=V2.CODES) if navs is None else navs
    return pd.DataFrame({c: _month_end(score_series(navs[c].dropna()))
                         for c in navs.columns}).sort_index()


def score_now(navs: pd.DataFrame) -> pd.Series:
    """最新日度分数（预览用，与 V4 的 `rsi_now` 同口径）。"""
    return pd.Series({c: float(score_series(navs[c].dropna()).iloc[-1])
                      for c in navs.columns}).reindex(V2.CODES).dropna()
