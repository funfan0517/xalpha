#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 完整版规则（rule_full）的口径引擎。

「口径」继承 V13 三样本研究（A 股 4 指数合成收益 / 含港股 5 指数合成收益 /
7 只基金累计净值）：
  * 候选集 = candidates.MAIN 的 12 个温度算法（abs_div / south 仅参考，不参赛）；
  * 三样本 = A 股 4 指数合成收益 / 含港股 5 指数合成收益 / 7 只基金累计净值；
  * 信号 = 温度折扣 0.25/0.5/0.75/1，月度再平衡（strategy_backtest.mult / S.simulate）。
记账与执行按 doc/_strategy_rule.md §3 的同尺口径（现金 1.40%/年、月频持有>7 日故单边
成本 0、10pp 总暴露阈值），与 rule_full/engine.py、rule_full/pick.py 逐位一致。

本模块只做「数据 / 执行 / 组合重建 / 序列化」共用件，不含任何判定逻辑；
判定在 rule_full/_rule_full.py 内实现（复用 rule_full/engine.py）。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))              # research
_RES = _HERE
_V13 = os.path.dirname(_RES)                                    # v13_divtemp
_STRAT = os.path.dirname(_V13)                                  # dividend
_ROOT = os.path.dirname(os.path.dirname(_STRAT))                # 仓库根
_SEL = os.path.join(_RES, "rule_full")                       # 完整版判定引擎（本地 engine.py）
_PICK = _SEL                                                 # 切段/工具（本地 pick.py）
for _p in (_RES, _SEL, _PICK, _V13, _STRAT, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as D  # noqa: E402
import factors as F  # noqa: E402
import rule  # noqa: E402
import strategy_backtest as S  # noqa: E402
import candidates as C  # noqa: E402
import pick as PK  # noqa: E402   （rule_full/pick.py: _common/_split/_fmt/_sg）


def _loadmod(path, name):
    """按文件路径加载模块：select 与 Python 标准库 select.pyd 同名，必须避开 sys.path 解析。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# 完整版判定/执行/组件的本地实现（rule_full/engine.py）；以别名避开标准库 select
SL = _loadmod(os.path.join(_SEL, "engine.py"), "rule_full_engine")

# ---------------------------------------------------------------- 口径常量（透传，不另立）
CASH_ANNUAL = SL.CASH_ANNUAL          # 0.0140
EXEC_STEP = SL.EXEC_STEP              # 10pp
BH = "买入持有"
LABELS = list(C.MAIN)                 # 12 个参赛候选
SAMPLES = SL.SAMPLES                  # (name, codes, kind, desc) × 3

def pct(x, nd=2):
    return PK._fmt(x, nd)


def num(x, nd=2, plus=False):
    return PK._fmt(x, nd, plus)


def _md_table(headers, lines):
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in lines:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def load_raw():
    """读缓存快照（不联网、不写数据文件），返回 (raw, res)。"""
    raw = D.load()
    res = F.compute(raw)
    return raw, res


def sample_ctx(name, codes, kind, res):
    """准备一个样本的 R / 候选热度矩阵 / 共同有效索引（post-warmup）。"""
    R = S.synthetic_tr(res, codes) if kind == "synth" else S.fund_nav(codes)
    mats = {k: pd.DataFrame({c: C.heat_by_code(res, c)[k] for c in codes}) for k in LABELS}
    common = PK._common(mats, R)
    return dict(name=name, codes=codes, kind=kind, R=R, mats=mats, common=common)


def weights_of(heat: pd.DataFrame) -> pd.DataFrame:
    return SL._target_w(heat)


def metrics(R: pd.DataFrame, W: pd.DataFrame) -> dict:
    return SL._metrics_w(R, W)


def simulate(R: pd.DataFrame, W: pd.DataFrame):
    return SL._simulate_w(R, W)


def bench_nav(R: pd.DataFrame) -> pd.Series:
    return S.bench_ew_bh(R)


def _monthly_factor(daily: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    return SL._sample_monthly(daily, dates)


def overlay_factors(ctx: dict):
    """组合叠加层：CAP_A(10/15/20%)、自适应波动层(20/10)、金叉掩码，月末取样。"""
    common = ctx["common"]
    if kind_is_nav(ctx):
        bench_daily = SL._bench_daily(_RAW["raw"], ctx["codes"], ctx["kind"]) if _RAW.get("raw") else None
    else:
        bench_daily = SL._bench_daily(_RAW["raw"], ctx["codes"], ctx["kind"]) if _RAW.get("raw") else None
    if bench_daily is None:
        return {}
    out = {}
    for tv in (10, 15, 20):
        out[f"CAP_A({tv}%)"] = _monthly_factor(SL._vol_cap_daily(bench_daily, tv / 100.0), common).fillna(1.0)
    out["LAYER_A"] = _monthly_factor(SL._layer_daily(bench_daily, 0.20, 0.10), common).fillna(1.0)
    out["XC_A"] = _monthly_factor(SL._xc_daily(bench_daily), common).fillna(0.0)
    return out


def kind_is_nav(ctx: dict) -> bool:
    return ctx["kind"] == "nav"


_RAW = {"raw": None, "res": None}


def set_raw(raw, res):
    _RAW["raw"], _RAW["res"] = raw, res


# ---------------------------------------------------------------- 组合权重重建（绘图用）
def rebuild_combo_weights(ctx: dict, candidate: str, components) -> pd.DataFrame:
    """把 JSONL 的组合候选名 + 成分标签还原成逐月目标权重矩阵，供阶段三绘图。

    完整版命名：A/E2_AB/E3_ABC/MIN2/MAX2/ROT/SW，以及 ×CAP_A(t%)、×LAYER_A、×XC_A
    （可叠加一个含波动层因子）；成分按 roles A/B/C 顺序给出。
    """
    common = ctx["common"]
    mats = ctx["mats"]
    comps = list(components)
    if not comps:
        comps = [LABELS[0], LABELS[1]][:2]
    Wfull = SL._target_w(pd.DataFrame({c: [1.0] * len(common) for c in ctx["R"].columns}, index=common))
    W = {nm: (Wfull if nm == BH else weights_of(mats[nm].loc[common]))
         for nm in comps if (nm in mats or nm == BH)}
    if not W:
        W = {comps[0]: weights_of(mats[LABELS[0]].loc[common])}
    keys = list(W)
    A = W[keys[0]]
    B = W[keys[1]] if len(keys) > 1 else A
    Cw = W[keys[2]] if len(keys) > 2 else B

    base = candidate
    overlay = ""
    if "×" in candidate:
        base, overlay = candidate.split("×", 1)

    bmap = {"A": A, "B": B, "C": Cw}
    if base in bmap:
        Wb = bmap[base]
    elif base == "E2_AB":
        Wb = (A + B) / 2.0
    elif base == "E3_ABC":
        Wb = (A + B + Cw) / 3.0
    elif base == "MIN2":
        Wb = SL._ewise(A, B, np.minimum)
    elif base == "MAX2":
        Wb = SL._ewise(A, B, np.maximum)
    elif base == "ROT":
        comps2 = keys[:min(3, len(keys))]
        roles2 = list("ABC"[:len(comps2)])
        W_role = {r: W[c] for r, c in zip(roles2, comps2)}
        Wb = SL._rot_weights(ctx["R"].loc[common], W_role, roles2, common)
    elif base == "SW":
        comps2 = keys[:min(3, len(keys))]
        roles2 = list("ABC"[:len(comps2)])
        W_role = {r: W[c] for r, c in zip(roles2, comps2)}
        bench_daily = SL._bench_daily(_RAW["raw"], ctx["codes"], ctx["kind"]) if _RAW.get("raw") else None
        if bench_daily is None:
            Wb = A
        else:
            Wb, _ = SL._sw_weights(ctx["R"].loc[common], W_role, roles2,
                                   common, bench_daily, common)
    else:
        Wb = A

    if not overlay:
        return Wb
    ov = overlay_factors(ctx)
    fac = ov.get(overlay)
    if fac is None:
        return Wb
    return Wb.mul(fac.reindex(common).astype(float), axis=0)


def clean(obj):
    """JSON 序列化清洗：Timestamp / numpy 标量 / DataFrame 统一成原生类型。"""
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return float(obj) if isinstance(obj, (float, np.floating)) else int(obj)
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(clean(r), ensure_ascii=False, sort_keys=True) + "\n")


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
