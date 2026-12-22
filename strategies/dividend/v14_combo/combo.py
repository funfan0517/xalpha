#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 六因子子集生成与组合温度计算。

按 `rule.FACTORS` 穷举所有 2^6−1 = 63 个非空子集，每个子集内各因子等权，
先把每个因子由 `v13_divtemp.factors.calibrate_factor` 校准到统一 0–100 温度刻度，
再按可用因子归一平均（港股 930914 无 PB 时自动退化，单因子 pb 用 PE 补齐）。

模块加载用 importlib 按文件路径显式绑定 V13 的 rule/data/factors/strategy_backtest，
避免与 V14 自己的 `rule.py` 发生 `import rule` 名字冲突。
"""
from __future__ import annotations

import importlib.util
import itertools
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R14 = _load(os.path.join(_HERE, "rule.py"), "v14_rule")
V13 = R14.V13
for _p in (V13, R14._STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# V13 的 data/factors/strategy_backtest 内部写 `import rule` / `import data as D`，
# 先注册 V13 的 rule，再按顺序加载，保证绑定到 V13 的参数权威源。
R13 = _load(os.path.join(V13, "rule.py"), "rule")
D13 = _load(os.path.join(V13, "data.py"), "data")
F13 = _load(os.path.join(V13, "factors.py"), "factors")
S13 = _load(os.path.join(V13, "strategy_backtest.py"), "strategy_backtest")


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
    单因子 pb 组合退化为 PE 温度（与 V13 的 pb_only 港股口径一致）。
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
    """读 V13 缓存 -> (raw, res)，不联网、不写数据文件。"""
    raw = D13.load()
    res = F13.compute(raw)
    return raw, res
