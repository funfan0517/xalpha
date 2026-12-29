# -*- coding: utf-8 -*-
"""V23 · 六单指标策略组合优化研究的共用框架。

沿用 `tech_indicators/research/_calibers_common.py` 的家族统一口径，
并参照 `strategies/dividend/v14_combo/research/` 的分步研究结构：
- 信号源：v11_ma / v12_vol / v13_macd / v14_kdj / v15_boll / v16_rsi 的 `rule.py::signal`，
  本模块不复制任何指标逻辑，规则的唯一实现仍在各变种目录；
- 回测口径：家族 `_cost.py` + `backtest.py`（0~1 仓位、T 日收盘出信号 T+1 日收盘成交、
  单边 5bp、空仓货基 1.40% 年化、365 日历日、夏普 rf=0）；
- 汇总口径：全池 52 只（与 `v20_vol_layer` 一致 = 第三类 31 只行业主题 ETF
  + 第一/二类 21 条真实指数，均派生自 `data/reference/_universe.md`）按日期对齐成
  面板（区间从 ETF 池最早起点 2015-01-05 起）后等权日再平衡组合（与 v11~v16 口径
  对比研究逐点一致，便于横向对照）；
  真实指数价格取 `data/market/_universe_index_klines.json`（与 v20 `index_data.py` 同源），
  指标由收盘价现算（`_refresh_data._recompute`）；该库无成交量，故 21 条真实指数的
  VOL 信号恒为 0（缺量，不降级到代理）；
- 有效性判据：AGENTS.md §11 路径 A / B，两条路径均要求平均暴露 ≥20%；
  锚定**事前固定**为 `FIXED_ANCHOR`（生产锚定 MACD），不按全样本夏普改选；
- 过拟合防线：同平均仓位恒定基准（分离「真实择时」与「降仓位」）、多重比较分布、
  选择 / 评估分离（前 70% 训练段排序 → 后 30% 样本外验收 + 全样本 §11 双通过，见 03 / 04 步）。

研究产物，不进每日操作报告 / 调度（AGENTS.md §9），不改任何生产参数。
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V23 = os.path.dirname(_HERE)
_TI = os.path.dirname(_V23)
_ROOT = os.path.dirname(os.path.dirname(_TI))

# 六个单指标基线（信号唯一实现 = 各变种 rule.py）
SIGNALS = (
    ("MA", "v11_ma"),
    ("VOL", "v12_vol"),
    ("MACD", "v13_macd"),
    ("KDJ", "v14_kdj"),
    ("BOLL", "v15_boll"),
    ("RSI", "v16_rsi"),
)
KEYS = tuple(k for k, _d in SIGNALS)
DIRS = dict(SIGNALS)
SEG_SPLIT = (0.30, 0.30, 0.40)
EXPO_FLOOR = 0.20
SHARPE_A = 0.10
SHARPE_B = -0.10
MDD_WORSE_PP = 0.02
MDD_GAIN_PP = 0.05
WF_TRAIN = 0.70
# 锚定策略事前固定（生产锚定 MACD），不再取全样本夏普最高的单指标
FIXED_ANCHOR = "MACD"

# v20_vol_layer 同口径排除行：203/204（标普等权总回报指数无免费真实指数日频源）、
# 211~213（主动 QDII 无跟踪指数）。池本身仍由 `_universe.md` 派生，不硬编码代码表。
V20_EXCLUDE = {203, 204, 211, 212, 213}
_INDEX_LIB = os.path.join(_ROOT, "data", "market", "_universe_index_klines.json")


def load_module(path, name):
    """按独立命名载入模块（可重复载入，避免 sys.modules 名字冲突）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_core():
    """载入家族引擎、成本口径、标的池、口径对比共用框架与六条规则。"""
    base = load_module(os.path.join(_TI, "backtest.py"), "_v23_base")
    cost = load_module(os.path.join(_TI, "_cost.py"), "_v23_cost")
    pool = load_module(os.path.join(_TI, "_pool.py"), "_v23_pool")
    cc = load_module(
        os.path.join(_TI, "research", "_calibers_common.py"), "_v23_calibers_common"
    )
    rules = {
        k: load_module(os.path.join(_TI, d, "rule.py"), "_v23_rule_" + k)
        for k, d in SIGNALS
    }
    return base, cost, pool, cc, rules


def v20_index_rows():
    """第一/二类 21 条真实指数 [(指数代码, 主题名)]（与 `v20_vol_layer/rule.py` 同口径）。"""
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    from pipeline import universe

    out = []
    for r in universe.parse():
        if str(r["num"])[0] not in ("1", "2") or r["num"] in V20_EXCLUDE:
            continue
        cs = universe.index_codes(r["index_code"])
        if len(cs) != 1:
            raise ValueError(
                f"#{r['num']} {r['theme']} 指数代码列应恰有 1 条真实指数，实际 {cs}"
            )
        out.append((cs[0], r["theme"]))
    return out


def _read_index_lib():
    try:
        with open(_INDEX_LIB, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        raise RuntimeError(
            f"读不到 {os.path.relpath(_INDEX_LIB, _ROOT)}: {exc}"
        ) from exc


def _index_series(lib, code):
    """真实指数收盘 -> (dates, close)，与 v20 `index_data.series` 同口径（排序去空）。"""
    node = lib.get(code)
    if not node or not node.get("dates"):
        raise KeyError(
            f"真实指数 {code} 不在 {os.path.relpath(_INDEX_LIB, _ROOT)}"
            "（先跑 python strategies/tech_indicators/v20_vol_layer/index_data.py --refresh）"
        )
    s = (
        pd.Series(node["close"], index=pd.to_datetime(node["dates"]), dtype="float64")
        .sort_index()
        .dropna()
    )
    return [d.strftime("%Y-%m-%d") for d in s.index], [float(x) for x in s.to_numpy()]


def arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def pct(v, nd=1, plus=False):
    s = f"{v * 100:+.{nd}f}%" if plus else f"{v * 100:.{nd}f}%"
    return s


def seg_bounds(n, split=SEG_SPLIT):
    a = int(round(n * split[0]))
    b = int(round(n * (split[0] + split[1])))
    return [(0, a), (a, b), (b, n)]


def verdict(cand, bench):
    """AGENTS.md §11：路径 A 常规增强 / 路径 B 回撤改善；均须暴露 ≥20%。"""
    dseg = [cand["seg"][i] - bench["seg"][i] for i in range(3)]
    dfull = cand["sharpe"] - bench["sharpe"]
    dmdd = cand["mdd"] - bench["mdd"]
    exp = cand["exposure"]
    pass_a = bool(
        all(x > 0 for x in dseg)
        and dfull > SHARPE_A
        and dmdd >= -MDD_WORSE_PP
        and exp >= EXPO_FLOOR
    )
    pass_b = bool(
        all(x > -SHARPE_B for x in dseg)
        and dfull > SHARPE_B
        and dmdd > MDD_GAIN_PP
        and exp >= EXPO_FLOOR
    )
    tag = "路径A通过" if pass_a else ("路径B通过" if pass_b else "不通过")
    return tag, dseg, dfull, dmdd


def load_panel():
    """构建六信号全池面板（所有脚本共用，保证严格同口径）。

    标的池与 `v20_vol_layer` 一致 = 第三类 31 只行业主题 ETF（家族 `_pool.py`）
    + 第一/二类 21 条真实指数（`_universe.md` 派生，`_universe_index_klines.json` 收盘价）。
    面板区间从第三类 ETF 池最早起点（2015-01-05）起，真实指数在此区间内用 2015 年前
    历史做指标预热（不引入前视）。

    返回 dict:
      codes / dates / idx / D / C / W / lag / cash / fee / ann
      ret    (D,C) 日收益，非活跃日 NaN
      active (D,C) 是否有行情
      prev_active (D,C) 该标的上一日也有行情（用于跳过上市首根，避免多计货基利息）
      close  (D,C) 收盘价
      sig    {key: (D,C)} 第 t 日收盘算出的目标仓位（0/1，非活跃 0）
      bh_ret (D,) 全池等权买入持有日收益（与策略引擎同口径）
      ind    {code: 指标字典}（ETF 取 `_indicators_hist.json`，真实指数由收盘价现算）
      lk     {code: {"dates", "close"}}（合并后的 52 只全量行情，供因果检验）
      bars   {code: {"dates", "close"}}（面板区间内的逐标的行情，供逐标的回测）
      names  {code: 名称}
      etf_codes / index_codes  两类标的代码（按 codes 顺序）
    """
    base, cost, pool, cc, rules = load_core()
    ind, lk = base.load()
    # 第三类 31 只场内 ETF（与 v20 的 ETF_ORDER 同源）
    etf_rows = pool.rows()
    names = {
        r["code"]: (r.get("inner_name") or r.get("off_name") or r["code"])
        for r in etf_rows
    }
    etf_codes = sorted(
        r["code"]
        for r in etf_rows
        if r["code"] in ind
        and r["code"] in lk
        and ind[r["code"]]["dates"] == lk[r["code"]]["dates"]
        and len(lk[r["code"]]["dates"]) > base.WARMUP + 2
    )
    # 第一/二类 21 条真实指数（与 v20 的 INDEX_ORDER 同源）：收盘价来自真实指数库，
    # 指标由 `_refresh_data._recompute` 按收盘价现算（该库无成交量 -> volume 全 None，
    # 故 VOL 信号对这些指数恒为 0，不引入代理量）。
    import _refresh_data  # noqa: PLC0415  家族公用刷新器（data/tools 已在 sys.path）

    idx_lib = _read_index_lib()
    index_codes = []
    for code, theme in v20_index_rows():
        dates_i, close_i = _index_series(idx_lib, code)
        if len(dates_i) <= base.WARMUP + 2:
            continue
        names[code] = theme
        ind[code] = _refresh_data._recompute(
            dates_i, close_i, [None] * len(dates_i)
        )
        lk[code] = {"dates": dates_i, "close": close_i}
        index_codes.append(code)
    if not etf_codes:
        raise RuntimeError("第三类 ETF 标的池为空，无法构建面板")
    index_set = set(index_codes)
    codes = sorted(etf_codes + index_codes)
    # 面板评价区间与原先 ETF 池口径一致：从第三类 ETF 池最早可用起点起
    # （2015-01-05）。真实指数虽有 2005 年起的历史，但其 2005~2014 段没有
    # 其它腿可比（31 只 ETF 全部未上市），保留会让面板早期只剩 21 条指数 +
    # 31 个空槽，把三段检验的第一段算成退化夏普；预热所需历史仍在指标层保留。
    panel_start = min(lk[c]["dates"][0] for c in etf_codes)
    dates = sorted(
        d
        for d in set().union(*(set(lk[c]["dates"]) for c in codes))
        if d >= panel_start
    )
    dpos = {d: i for i, d in enumerate(dates)}
    D, C = len(dates), len(codes)
    W, lag = int(base.WARMUP), int(base.EXEC_LAG)
    cash, fee, ann = (
        float(cost.CASH_PER_BAR),
        float(cost.FEE_SIDE),
        float(cost.DAYS_PER_YEAR),
    )

    ret = np.full((D, C), np.nan, dtype=float)
    close = np.full((D, C), np.nan, dtype=float)
    active = np.zeros((D, C), dtype=bool)
    bh_step = np.zeros((D, C), dtype=float)
    prev_active = np.zeros((D, C), dtype=bool)
    sigs = {k: np.zeros((D, C), dtype=float) for k in KEYS}
    # 因果自检记录：逐标的确认信号与规则模块一致、且无前视
    causal_checks = []
    bars = {}       # 面板区间内的逐标的行情（与 panel["sig"][:, j][active] 等长）
    for j, code in enumerate(codes):
        r, d_all = ind[code], lk[code]["dates"]
        cl_all = base._arr(lk[code]["close"])
        idx_keep = [i for i, x in enumerate(d_all) if x >= panel_start]
        d = [d_all[i] for i in idx_keep]
        cl = cl_all[idx_keep]
        bars[code] = {"dates": d, "close": [float(x) for x in cl]}
        rows = np.array([dpos[x] for x in d], dtype=int)
        ret[rows[1:], j] = cl[1:] / cl[:-1] - 1.0
        ret[rows[0], j] = 0.0
        prev_active[rows[1:], j] = True
        close[rows, j] = cl
        active[rows, j] = True
        # 买入持有的首根扣单边 5bp（与 base.backtest_bh 一致）
        bh_step[rows[0], j] = -fee
        bh_step[rows[1:], j] = ret[rows[1:], j]
        n = len(cl_all)
        for k in KEYS:
            s = np.asarray(rules[k].signal(cl_all, r), dtype=float).ravel()
            if len(s) != n:
                raise AssertionError(f"{code}/{k}: 信号长度 {len(s)} != 收盘 {n}")
            sigs[k][rows, j] = s[idx_keep]
        causal_checks.append(
            {
                "code": code,
                "kind": "index" if code in index_set else "etf",
                "bars": len(cl),
                "start": d[0],
                "end": d[-1],
                "signals": list(KEYS),
            }
        )
    bh_ret = np.nansum(bh_step, axis=1) / C
    return {
        "codes": codes,
        "dates": dates,
        "idx": pd.to_datetime(dates),
        "D": D,
        "C": C,
        "W": W,
        "lag": lag,
        "cash": cash,
        "fee": fee,
        "ann": ann,
        "ret": ret,
        "close": close,
        "active": active,
        "prev_active": prev_active,
        "sig": sigs,
        "bh_ret": bh_ret,
        "meta": causal_checks,
        "ind": ind,
        "lk": lk,
        "bars": bars,
        "names": names,
        "etf_codes": [c for c in codes if c not in index_set],
        "index_codes": [c for c in codes if c in index_set],
        "base": base,
        "cost": cost,
        "pool": pool,
        "cc": cc,
        "rules": rules,
    }


def _stats_from_ret(panel, port_ret, exposure, turnover=None):
    """由组合日收益序列计算净值、三段夏普、全样本绩效与同平均仓位恒定基准。

    与 `research/_calibers_common.py::portfolio_stats` 逐点同口径：
    有效收益从预热后第二根开始（W+1），净值起=1，按 30/30/40 切三段；
    夏普由 `_cost.perf` 按 365 日历日折算、rf=0。
    """
    cost = panel["cost"]
    start = panel["W"] + 1
    r = np.asarray(port_ret, dtype=float)[start:]
    dates = panel["idx"][start:]
    eq = np.cumprod(1.0 + r)
    n = len(eq)
    bounds = seg_bounds(n)
    seg = [cost.perf(eq[a:b], dates=list(dates[a:b]))["sharpe"] for a, b in bounds]
    p = cost.perf(eq, dates=list(dates))
    e = float(exposure)
    # 同平均仓位恒定基准：仓位 e 均摊到每只活跃标的（分离「真实择时」与「降仓位」）
    act = panel["active"][start:]
    w_const = np.where(act, e, 0.0)
    w_prev = np.zeros_like(w_const)
    w_prev[1:] = w_const[:-1]
    step = np.where(
        panel["prev_active"][start:],
        w_const * panel["ret"][start:]
        + (1.0 - w_const) * panel["cash"]
        - np.abs(w_const - w_prev) * panel["fee"],
        0.0,
    )
    c_ret = (
        np.nansum(np.where(panel["prev_active"][start:], step, 0.0), axis=1)
        / panel["C"]
    )
    c_eq = np.cumprod(1.0 + c_ret)
    const_sharpe = float(cost.perf(c_eq, dates=list(dates))["sharpe"])
    return {
        "eq": eq,
        "dates": dates,
        "ret": r,
        "seg": seg,
        "sharpe": float(p["sharpe"]),
        "ann": float(p["ann"]),
        "vol": float(p["vol"]),
        "mdd": float(p["mdd"]),
        "calmar": float(p["calmar"]),
        "exposure": e,
        "turnover": float(turnover) if turnover is not None else np.nan,
        "const_sharpe": const_sharpe,
    }


def _lag_positions(sig, panel):
    """由目标信号矩阵派生：W_exec[t]（t 日收盘持仓）与 W_ret[t]（t 日收益所用仓位）。

    与 `base.backtest` 完全一致：pos[s+lag:] = sig[s:n-lag]，
    第 t 根收益使用 w=pos[t-1]=sig[t-1-lag]、w_prev=pos[t-2]=sig[t-2-lag]。
    """
    D, C, W, lag = panel["D"], panel["C"], panel["W"], panel["lag"]
    s = np.asarray(sig, dtype=float)
    if s.shape != (D, C):
        raise ValueError(f"信号矩阵形状 {s.shape} != 面板 {(D, C)}")
    W_exec = np.zeros((D, C), dtype=float)
    if D > W + lag:
        W_exec[W + lag :] = np.clip(s[W : D - lag], 0.0, 1.0)
    W_ret = np.zeros((D, C), dtype=float)
    W_ret[1:] = W_exec[:-1]
    return W_ret, W_exec


def eval_signal(sig, panel):
    """评估 (D,C) 目标信号矩阵 -> 组合绩效 + §11 所需指标。"""
    s = np.asarray(sig, dtype=float)
    if s.shape[0] != panel["D"] and "a" in panel:
        a = panel["a"]
        if s.shape[0] >= a + panel["D"]:
            s = s[a : a + panel["D"]]
    W_ret, W_exec = _lag_positions(s, panel)
    act = panel["active"]
    # 与 _calibers_common 一致：pos_df 按日期先对活跃标的求均值，再对全期求均值
    cnt = act.sum(axis=1)
    expo_dates = np.divide(np.where(act, W_exec, 0.0).sum(axis=1), np.maximum(cnt, 1))
    exposure = float(expo_dates[cnt > 0].mean())
    dw = np.abs(np.diff(W_exec, axis=0, prepend=np.zeros((1, panel["C"]))))
    turnover = float(
        np.divide(np.where(act, dw, 0.0).sum(axis=1), np.maximum(cnt, 1))[
            cnt > 0
        ].mean()
    )
    step = np.where(
        panel["prev_active"],
        W_ret * panel["ret"]
        + (1.0 - W_ret) * panel["cash"]
        - np.abs(W_ret - np.vstack([np.zeros((1, panel["C"])), W_ret[:-1]]))
        * panel["fee"],
        0.0,
    )
    port_ret = np.nansum(np.where(panel["prev_active"], step, 0.0), axis=1) / panel["C"]
    return _stats_from_ret(panel, port_ret, exposure, turnover)


def eval_returns(port_ret, exposure, turnover=np.nan, panel=None):
    """评估已合成的组合日收益序列（用于净值层集成 / 等权分仓对照）。"""
    return _stats_from_ret(panel, port_ret, exposure, turnover)


def slice_panel(panel, a, b):
    """取面板行区间 [a,b) 的浅拷贝视图（用于 70/30 前推样本外验证）。

    信号仍由全历史因果计算后传入，因此窗口内不重新预热；窗口首根不计跨窗利息。
    """
    out = dict(panel)
    for k in ("ret", "close", "active", "prev_active", "bh_ret"):
        out[k] = panel[k][a:b].copy()
    out["prev_active"][0] = False
    out["sig"] = {k: v[a:b] for k, v in panel["sig"].items()}
    out["idx"] = panel["idx"][a:b]
    out["dates"] = panel["dates"][a:b]
    out["D"] = b - a
    out["W"] = 0
    out["a"] = a
    return out


def signal_matrix(key, panel):
    """取单个单指标策略的信号矩阵（D,C）。"""
    return panel["sig"][key]


def md_table(headers, rows):
    L = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        L.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(L)


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=float)


def write_text(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("报告:", path)
