# -*- coding: utf-8 -*-
"""V23 两条默认/组合策略在 31 只行业指数上的信号适配器（7 日锁仓研究线）。

不修改 `rule_full/` 与 `_sig9.py` 任何文件：本模块只把下列两条 V23 策略
追加到 `rule_full` 的 9+1 条基础策略之后，组成 12 策略候选集，并在内存中
注入 `_rule_compare` / `_sig9`（`install()`）：

- `MACD+BOLL[pow2]` = `v23_combo/rule.py::DEFAULT_STRATEGY`
  `((MACD 信号 + BOLL 信号) / 2)²`（0~1 连续仓位，agg 族 pow2 聚合）；
- `VOL+MACD+BOLL+RSI[vote:3]` = v23 默认执行策略（agg 族 vote 聚合）
  四个信号票数 `≥3` 即满仓，否则空仓。

六条底层单指标信号直接调用 `v11_ma` ~ `v16_rsi` 的 `rule.py::signal`
（规则唯一实现，与 `v23_combo/research/_combo_common.py::load_panel` 同源），
指标字典取 `rule_full/_rule_compare_index.py::build_indicator_row` 的结果：
价格取 31 只行业主题 ETF 对应场内指数，成交量为成分股合计口径（非 ETF 成交量）。
聚合公式照搬 `v23_combo/research_7d_lock/03_combo_opt/_combo_opt.py::agg_signal`。

所有策略的 10pp 幅度阈值、7 日 FIFO 锁仓与「<7 自然日卖出 1.5%、其他免费」
计费口径均由 `_rule_compare.execute` / `_rule_compare.Perf` 统一执行，本模块
不自行叠锁、不自行计费，保证 12 条策略严格同尺。

用法：在 `_rule_full_7d_lock.py` 入口先调用 `install()`。
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))               # research/rule_full_7d_lock
_RES = os.path.dirname(_HERE)                                     # research
_RULE = os.path.join(_RES, "rule_full")
_TI = os.path.dirname(_RES)                                       # tech_indicators
for _p in (_HERE, _RES, _RULE, _TI):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402

V23_DEFAULT = "MACD+BOLL[pow2]"
V23_VOTE3 = "VOL+MACD+BOLL+RSI[vote:3]"
V23_LABELS = (V23_DEFAULT, V23_VOTE3)

# 底层六信号与 v23_combo/research/_combo_common.py::SIGNALS 一一对应
SIX_DIRS = {
    "MA": "v11_ma",
    "VOL": "v12_vol",
    "MACD": "v13_macd",
    "KDJ": "v14_kdj",
    "BOLL": "v15_boll",
    "RSI": "v16_rsi",
}
SIX_KEYS = tuple(SIX_DIRS)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RULES = {
    k: _load(os.path.join(_TI, d, "rule.py"), "rf7d_rule_" + k)
    for k, d in SIX_DIRS.items()
}
_ORIG_SIG_SET = S.sig_set_v20


def base_six(close, r):
    """按各变种 rule.py 的唯一实现算六条 0/1 信号（长度与 close 一致）。"""
    c = np.asarray(close, dtype=float)
    out = {}
    for k, mod in RULES.items():
        s = np.asarray(mod.signal(c, r), dtype=float).ravel()
        if len(s) != len(c):
            raise AssertionError(f"{k}: 信号长度 {len(s)} != 收盘 {len(c)}")
        out[k] = s
    return out


def agg(six, subset, mode, param=None):
    """由子集 0/1 信号聚合目标仓位（与 v23_combo agg_signal 逐字同口径）。"""
    M = np.stack([six[k] for k in subset], axis=0)
    s = M.sum(axis=0)
    score = s / len(subset)
    if mode == "pow2":
        return np.power(score, 2.0)
    if mode == "vote":
        return (s >= int(param)).astype(float)
    raise ValueError(f"unknown agg mode: {mode}")


def v23_sigs(close, r):
    """返回两条 V23 策略的逐日目标仓位（T 日收盘算出，调用方统一 shift(1)）。"""
    six = base_six(close, r)
    return {
        V23_DEFAULT: agg(six, ("MACD", "BOLL"), "pow2"),
        V23_VOTE3: agg(six, ("VOL", "MACD", "BOLL", "RSI"), "vote", 3),
    }


def sig_set_12(close, r, code, dates):
    """`_sig9.sig_set_v20` + V23 两条策略 = 12 策略统一信号字典。"""
    out = dict(_ORIG_SIG_SET(close, r, code, dates))
    out.update(v23_sigs(close, r))
    return out


def install():
    """内存注入 12 策略口径（幂等）；不修改任何既有源文件。"""
    S.sig_set_v20 = sig_set_12
    RC.S = S
    if V23_DEFAULT not in RC.LABELS:
        RC.LABELS = list(RC.LABELS) + list(V23_LABELS)
    return list(RC.LABELS)
