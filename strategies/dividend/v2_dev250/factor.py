#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · 年线乖离（dev250）单因子温度计算。

按 `rule.CALIB` / `rule.PCT_WIN` / `rule.PCT_MIN_N` 从 v14 面板原始列 `dev250`
用 `v14_combo._factors.calibrate_by` 换算为统一 0–100 温度（T20：自身 20/40/60/80
分位锚点），与 v14 生产锚定 `dev250`（`rule.BEST_CALIB["dev250"]="T20"`）逐位一致。

模块加载：把 v14_combo 置顶加入 sys.path 后直接 `import _factors`，复用其内化并导出的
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

if R13.POS_MULT_BY_FACTOR.get(R2.FACTOR) != R2.POS_MULT:
    raise RuntimeError(
        f"V2 仓位表与 v14 静态 {R2.FACTOR} 表不一致："
        f"{R2.POS_MULT} vs {R13.POS_MULT_BY_FACTOR.get(R2.FACTOR)}"
    )
if (R13.BEST_CALIB.get(R2.FACTOR) != R2.CALIB
        or (R13.PCT_WIN, R13.PCT_MIN_N) != (R2.PCT_WIN, R2.PCT_MIN_N)):
    raise RuntimeError(
        f"V2 温度口径与 v14 静态 {R2.FACTOR} 不一致：calib={R2.CALIB} "
        f"win={R2.PCT_WIN}/{R2.PCT_MIN_N} vs v14 "
        f"calib={R13.BEST_CALIB.get(R2.FACTOR)} win={R13.PCT_WIN}/{R13.PCT_MIN_N}"
    )


def factor_temp(panel: pd.DataFrame) -> pd.Series:
    """单个指数完整面板 -> 年线乖离单因子温度（统一 0–100，越高越热）。"""
    return F13.calibrate_by(panel[R2.SRC_COL].astype(float), R2.SIGN,
                            calib=R2.CALIB, win=R2.PCT_WIN, min_n=R2.PCT_MIN_N)


def heat_by_code(res: dict, code: str, history_only: bool = True) -> pd.Series:
    """单指数温度序列；默认剔除 is_latest 最新行（与 v14 回测样本口径一致）。"""
    panel = res[code]
    t = factor_temp(panel)
    if history_only:
        t = t[~panel["is_latest"]]
    return t


def load_raw(refresh: bool = False, asof: str | None = None):
    """读 v14_combo 缓存 -> raw，不联网（refresh=True 时先刷新）。"""
    return D13.load(refresh=refresh, asof=asof)


def compute(raw: dict) -> dict:
    return F13.compute(raw)
