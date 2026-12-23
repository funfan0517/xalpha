#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 六因子子集生成与组合温度计算（自包含，不依赖 V13）。

按 `rule.FACTORS` 穷举所有 2^6−1 = 63 个非空子集，每个子集内各因子等权，
先把每个因子由 `_factors.calibrate_factor` 校准到统一 0–100 温度刻度，
再按可用因子归一平均（港股无 PB 时自动退化，单因子 pb 用 PE 补齐）。

模块加载：直接 `import` 本目录的 rule/_data/_factors/_engine，无跨版本路径依赖。
对外保留 R14/R13/D13/F13/S13 别名（指向同一套内化模块），兼容既有脚本。
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import rule as R14  # noqa: E402
import _data as D13  # noqa: E402
import _factors as F13  # noqa: E402
import _engine as S13  # noqa: E402

# 兼容别名：优化后已合并为单一权威源，R13 与 R14 同源
R13 = R14


def all_combos() -> list[tuple[str, ...]]:
    """按因子个数 1..6 穷举所有非空子集（同层内按 rule.FACTORS 顺序）。"""
    out = []
    for k in range(R14.MIN_K, R14.MAX_K + 1):
        out += list(itertools.combinations(R14.FACTORS, k))
    return out


COMBOS = all_combos()


def name_of(combo: tuple[str, ...]) -> str:
    return "+".join(combo)


def combo_temp(panel: pd.DataFrame, combo: tuple[str, ...]) -> pd.Series:
    """一个指数的完整面板 -> 某个子集的组合温度（统一 0–100 刻度，越高越热）。

    等权平均该子集内各因子的校准温度 T_*；港股无 PB 时按可用因子归一。
    单因子 pb 组合退化为 PE 温度（与 V14 港股口径一致）。
    """
    cols = [R14.T_COL[f] for f in combo]
    part = panel[cols].astype(float)
    if combo == ("pb",):
        return part["T_pb"].fillna(panel[R14.T_COL[R14.PB_FALLBACK]].astype(float))
    num = part.sum(axis=1, skipna=True)
    den = part.notna().sum(axis=1)
    out = np.where(den > 0, num / den.replace(0, np.nan), np.nan)
    return pd.Series(out, index=panel.index, dtype=float)


def heat_by_code(res: dict, code: str) -> pd.DataFrame:
    """单个指数 -> 63 列组合温度矩阵（真实月末观测，剔除 is_latest 最新行）。"""
    panel = res[code]
    hist = panel[~panel["is_latest"]].copy()
    return pd.DataFrame({name_of(cb): combo_temp(hist, cb) for cb in COMBOS}, index=hist.index)


def load_raw():
    """读本目录缓存 -> (raw, res)，不联网、不写数据文件。"""
    raw = D13.load()
    res = F13.compute(raw)
    return raw, res
