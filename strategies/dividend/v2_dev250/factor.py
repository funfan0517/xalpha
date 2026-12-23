#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · 年线乖离单因子温度计算。

按 `rule.FACTOR` 从 v14_combo 面板取出对应的校准温度列 `T_*`（由
`v14_combo._factors.calibrate_factor` 按自身历史分位频率校准到统一 0–100 刻度），
与 v14_combo 单因子 `dev250` 完全同源、不依赖 V13。

模块加载：把 v14_combo 加入 sys.path 后直接 `import _factors`，复用其内化并导出的
rule/_data/_factors/_engine，并与 V2 自己的 `rule.py`（注册名 v2_rule）隔离。
"""
from __future__ import annotations

import importlib.util
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_HERE)
_V14 = os.path.join(_STRAT, "v14_combo")
for _p in (_HERE, _STRAT, _V14):   # _V14 置顶：确保 _factors 内 import rule 拿到 v14 的 rule
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _load(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R2 = _load(os.path.join(_HERE, "rule.py"), "v2_rule")
import _factors as CB  # noqa: E402

R13, D13, F13, S13 = CB.R13, CB.D13, CB.F13, CB.S13


def factor_temp(panel: pd.DataFrame) -> pd.Series:
    """单个指数完整面板 -> 年线乖离单因子温度（统一 0–100，越高越热）。"""
    return panel[R2.T_COL].astype(float)


def heat_by_code(res: dict, code: str, history_only: bool = True) -> pd.Series:
    """单指数温度序列；默认剔除 is_latest 最新行（与 v14_combo.heat_by_code 一致）。"""
    panel = res[code]
    if history_only:
        panel = panel[~panel["is_latest"]]
    return factor_temp(panel)


def load_raw(refresh: bool = False, asof: str | None = None):
    """读 v14_combo 缓存 -> raw，不联网（refresh=True 时先刷新）。"""
    return D13.load(refresh=refresh, asof=asof)


def compute(raw: dict) -> dict:
    return F13.compute(raw)
