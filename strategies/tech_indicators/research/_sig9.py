# -*- coding: utf-8 -*-
"""9 策略统一信号适配器（v2/3/4/6/7/11/13/17/22；v20 已移出对比，2026-12-16）· 供 compare.py / compare_all.py 共用。

口径与 `research/combo_per_leg/_combo_per_leg.py` 完全一致（2026-12-11 用户指定）：
- v2/v3/v4/v6 走各自 `build_variant/build_score(close, r)`，同库同预热；
- v11/v13 = 基线 MA/MACD（`base.signal`）；
- v7 用其固定 `ROUTE` 表按标的 style 选策略（人工先验，官方分期 2023/2024）；
- v17 把八态判定接到统一行情库（close+volume 取家族库），预热仍 270 根；
- v22 把买卖点 + 3 年上市过滤 + 90 根超时复刻成逐日 0/1 仓位（指标自算）；
- v20 已移出对比（2026-12-16 用户要求），信号生成口径差异如实标注。
所有候选统一走 `base.backtest`（T+1 收盘、5bp + 货基 1.40%、365 日历日）;
买入持有只作 Δ年化基准，不参与排名。v7/v17/v22 的信号生成口径差异如实标注。

⚠ 本文件与 combo_per_leg 里的适配器是**两份副本**（各自课题独立、互不 import）。
口径必须一致；改一处要同步另一处，并以 `python .../combo_per_leg/_combo_per_leg.py`
与本目录两个对比脚本一起重跑验证。

另提供 `v20_vol(code, dates, adaptive=True)`：引用 `v20_vol_layer/vol_layer.py` 的自适应
波动层目标仓位序列（逐标的 `TV_BY_LEG` + ER20 滞回 + 10pp/5日死区），与 combo_per_leg
同一口径；daily_top5 的 VL 组合档与它共用。

用法：被同目录 compare.py / compare_all.py / daily_top5 import，不单独跑。
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # research
_RES = _HERE                                                 # research
_PARENT = os.path.dirname(_RES)                              # strategies/tech_indicators
_STRAT = os.path.dirname(_PARENT)                            # strategies/
_ROOT = os.path.dirname(_STRAT)                              # 仓库根
for _p in (_ROOT, _PARENT, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pool  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_BARE = ("data", "rule", "engine", "backtest", "vdata", "_exec_gate")


def _isolated_load(path, name, pre=None):
    """隔离加载带裸模块名依赖的策略（仓库有 5 个 data.py + 多个 rule.py）。"""
    saved = {k: sys.modules.get(k) for k in _BARE}
    saved_path = list(sys.path)
    for k in _BARE:
        sys.modules.pop(k, None)
    for nm, mod in (pre or {}).items():
        sys.modules[nm] = mod
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        for k in _BARE:
            v = saved.get(k)
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.path[:] = saved_path


base = _load(os.path.join(_PARENT, "backtest.py"), "s9_base")
V = {n: _load(os.path.join(_PARENT, n, "backtest.py"), "s9_" + n)
     for n in ["v2_macd_kdj", "v3_macd_boll", "v4_boll_kdj_macd", "v6_score_wf"]}
V7 = _isolated_load(os.path.join(_PARENT, "v7_style_route", "backtest.py"), "s9_v7")
V17_RULE = _isolated_load(os.path.join(_PARENT, "v17_octo_trend", "rule.py"), "s9_v17_rule")
V17_ENG = _isolated_load(os.path.join(_PARENT, "v17_octo_trend", "engine.py"),
                         "s9_v17_engine", pre={"rule": V17_RULE})
V22_DATA = _isolated_load(os.path.join(_PARENT, "v22_boll_rsi_reversion", "data.py"), "s9_v22_data")
V22_ENG = _isolated_load(os.path.join(_PARENT, "v22_boll_rsi_reversion", "engine.py"),
                         "s9_v22_engine", pre={"data": V22_DATA})
# V20 自适应波动层（规则权威源）：注入它自己的 data/rule/engine，避免裸名撞到家族其他模块
_V20 = os.path.join(_PARENT, "v20_vol_layer")
V20_RULE = _isolated_load(os.path.join(_V20, "rule.py"), "s9_v20_rule")
V20_ENG = _isolated_load(os.path.join(_V20, "engine.py"), "s9_v20_engine",
                         pre={"rule": V20_RULE})
V20_DATA = _isolated_load(os.path.join(_V20, "data.py"), "s9_v20_data",
                          pre={"rule": V20_RULE})
V20_VL = _isolated_load(os.path.join(_V20, "vol_layer.py"), "s9_v20_vl",
                        pre={"data": V20_DATA, "rule": V20_RULE, "engine": V20_ENG})

BH = "买入持有"
V7_ROUTE = V7.ROUTE
V7_META = V7.load_meta()
LABELS = ["v2 MACD+KDJ", "v3 MACD+BOLL", "v4 BOLL_KDJ_MACD", "v6 打分制",
          "v7 风格路由", "v11 MA", "v13 MACD", "v17 八态", "v22 布林RSI"]
STYLE = {
    "v2 MACD+KDJ": "波段", "v3 MACD+BOLL": "突破", "v4 BOLL_KDJ_MACD": "反转",
    "v6 打分制": "打分", "v7 风格路由": "路由", "v11 MA": "趋势", "v13 MACD": "趋势",
    "v17 八态": "状态机", "v22 布林RSI": "反转",
}
NOTE = {
    "v2 MACD+KDJ": "零轴上+KDJ金叉，破零轴走（2026-12-11 更新）",
    "v3 MACD+BOLL": "零轴上+布林开口突破，窗口自适应",
    "v4 BOLL_KDJ_MACD": "布林回踩+MACD放大+KDJ金叉+放量四重共振（2026-12-11 更新）",
    "v6 打分制": "4 项看多票数投票，阈值网格选优（样本内乐观偏差）",
    "v7 风格路由": "按风格：避险→买入持有 / 防御→BOLL / 中枢→MACD / 进攻→v3",
    "v11 MA": "MA20 生命线 + MA60 牛熊过滤（基线）",
    "v13 MACD": "DIF>0 且 DIF>DEA 持仓 / DIF<0 或 DIF<DEA 离场（零轴上金叉状态，2026-12-28 起）",
    "v17 八态": "三票多数决 regime + 八态许可仓位（统一行情库，预热 270 根）",
    "v22 布林RSI": "%b + RSI20 买卖点，3 年过滤 + 90 根超时（自算指标）",
}


def _v7_sig(close, r, code):
    style = V7_META.get(code, {}).get("style", "其他")
    lb = V7_ROUTE.get(style, "MACD")
    if lb == BH:
        return np.ones(len(close), dtype=float)
    if lb in ("MA", "VOL", "MACD", "KDJ", "BOLL"):
        return base.signal(lb, close, r)
    return V["v3_macd_boll"].build_variant(close, r)


def _v17_sig(close, r, code, dates):
    vol = base._arr(r.get("volume", [np.nan] * len(close)))
    df = pd.DataFrame({"close": np.asarray(close, dtype=float), "volume": vol},
                      index=pd.to_datetime(dates))
    p = V17_RULE.params(code)
    ind = V17_ENG.indicators(df, p)
    cx = V17_ENG.classify(ind, p)
    w = V17_ENG.positions(cx["state"], cap_map=V17_RULE.cap_map(code))
    cfg = V17_RULE.vol_layer_of(code)
    if cfg:
        w = V17_ENG.vol_layer(df, w, cfg)
    return np.nan_to_num(np.asarray(w, dtype=float), nan=0.0)


def _v22_sig(close, r, code, dates):
    p = V22_ENG.PARAMS
    ind = V22_ENG.indicators(pd.Series(np.asarray(close, dtype=float)), p)
    buy, sell = ind["buy"].to_numpy(), ind["sell"].to_numpy()
    n = len(close)
    warm = max(int(p["boll_win"]), int(p["rsi_win"])) + 2
    dt = pd.to_datetime(dates)
    list_ok = dt[0] + pd.DateOffset(years=int(p["list_years"]))
    sig = np.zeros(n, dtype=float)
    pos, entry = False, -1
    for t in range(warm, n - 1):
        if dt[t] < list_ok:
            continue
        if not pos:
            if bool(buy[t]):
                pos, entry = True, t
        elif bool(sell[t]) or (t - entry) >= int(p["timeout"]):
            pos = False
        sig[t] = 1.0 if pos else 0.0
    return sig


def _v20_sig_on_px(close, code):
    """v20 自适应波动层目标仓位，**按传入价格序列现场计算**（与 sig_set 同尺同日历）。

    与 `v20_vol()` 的区别：后者读 v20_vol_layer 自己的 ETF 库 `_long_klines.json` 并按
    其日历 reindex，适合 ETF 口径；本函数直接用调用方给的 close（rule_full 为指数口径），
    避免"ETF 信号 + 指数价格"错配。参数取 v20 的权威源 `V20_VL.params()`：逐标的
    `TV_BY_LEG` + ER(20) 0.40/0.30 滞回 + vol20 + 10pp/5 日死区，下限 0。

    返回 T 日收盘决策的原始目标仓位（调用方统一 shift(1) 得 h[t]=sig[t-1]，不重复错时）。
    """
    px = pd.Series(np.asarray(close, dtype=float))
    p = V20_VL.params()
    hi, lo = V20_VL.tv_pair(code, p)
    er = V20_VL.efficiency_ratio(px, p["ER_N"])
    st = V20_VL.er_state(er, p["ER_HI"], p["ER_LO"])
    v = px.pct_change().rolling(int(p["VOL_WIN"]), min_periods=int(p["VOL_WIN"])).std() * np.sqrt(252.0)
    tv = pd.Series(np.where(st.to_numpy(), hi, lo), index=px.index, dtype="float64")
    raw = (tv / v).replace([np.inf, -np.inf], np.nan).clip(lower=float(p["FLOOR"]), upper=1.0).fillna(1.0)
    tgt = V20_VL.deadzone(raw, float(p["DEAD"]), int(p["DEAD_DAYS"]))
    return np.clip(tgt.to_numpy(dtype=float), 0.0, 1.0)


def sig_set(close, r, code, dates):
    """9 条候选的逐日目标仓位 + 买入持有基准（与 combo_per_leg 同口径）。"""
    out = {
        "v2 MACD+KDJ": V["v2_macd_kdj"].build_variant(close, r),
        "v3 MACD+BOLL": V["v3_macd_boll"].build_variant(close, r),
        "v4 BOLL_KDJ_MACD": V["v4_boll_kdj_macd"].build_variant(close, r),
        "v6 打分制": V["v6_score_wf"].build_score(close, r),
        "v7 风格路由": _v7_sig(close, r, code),
        "v11 MA": base.signal("MA", close, r),
        "v13 MACD": base.signal("MACD", close, r),
        "v17 八态": _v17_sig(close, r, code, dates),
        "v22 布林RSI": _v22_sig(close, r, code, dates),
    }
    out = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    out[BH] = np.ones(len(close), dtype=float)
    return out


def sig_set_v20(close, r, code, dates):
    """rule_full 用：9 条基础策略 + v20 自适应波动层（按传入价格现场算）。"""
    out = sig_set(close, r, code, dates)
    out["v20 自适应波动层"] = _v20_sig_on_px(close, code)
    return out


def v20_vol(code, dates, adaptive=True):
    """引用 v20_vol_layer 的自适应波动层 -> 与 `dates` 对齐的目标仓位序列（0~1）。

    自适应档 = `target_raw(code)`（逐标的 TV_BY_LEG + ER20 滞回 + 10pp/5日死区）；
    adaptive=False = 固定 TV20 对照（ADAPTIVE=False + 清空逐标的覆盖，仍保留 10pp 死区、无时间死区）。
    """
    if adaptive:
        p = V20_VL.params()
    else:
        p = V20_VL.params(ADAPTIVE=False, TV=0.20, TV_BY_LEG={})
    raw = V20_VL.target_raw(code, p)
    idx = pd.to_datetime(dates)
    s = raw.reindex(idx).ffill().fillna(1.0)
    return np.clip(s.to_numpy(dtype=float), 0.0, 1.0)


def load():
    return base.load()


def matrix():
    """逐标的 × 9 策略统一重算矩阵 -> ({label: {code: row}}, curves, dates_ref, ref)。

    row 字段与 compare_all 的 A/C/D/E 表兼容：ann/dd/sharpe/expo/trades/win/bh_ann/bh_dd；
    curves[label] = 代表标的的净值曲线（含 BH）。
    """
    ind, lk = base.load()
    meta = {x["code"]: x for x in _pool.rows()}
    out = {lb: {} for lb in LABELS}
    ref = _pool.rows()[0]["code"]
    curves, dates_ref = {}, None
    for code, r in ind.items():
        if code not in lk:
            continue
        close = base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= base.WARMUP + 2:
            continue
        bh_m, bh_eq = base.backtest_bh(close, dates, code)
        sigs = sig_set(close, r, code, dates)
        for lb in LABELS:
            m, eq, tr = base.backtest(close, sigs[lb], dates, code)
            out[lb][code] = dict(
                code=code, ann=m["ann"], dd=m["dd"], sharpe=m["sharpe"],
                expo=m["exposure"], trades=m["n"], win=m["win_rate"],
                bh_ann=bh_m["ann"], bh_dd=bh_m["dd"])
            if code == ref:
                curves.setdefault(lb, eq)
        if code == ref:
            dates_ref = dates[base.WARMUP:]
            curves[BH] = bh_eq
    return out, curves, dates_ref, ref, meta


def names(meta):
    return {c: meta.get(c, {}).get("inner_name", c) for c in meta}


def pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"
