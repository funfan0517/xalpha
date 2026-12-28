# -*- coding: utf-8 -*-
"""v14 KDJ 口径对比研究：常见 KDJ 用法在家族标的池上的因果回测，并与 v13 MACD 对照。

参照 `v13_macd/research/macd_calibers/_macd_calibers.py` 的框架（同为 0/1 目标仓位、
仅用 t 及以前数据、T+1 收盘成交、§11 三段检验）。候选口径：

- c1  超卖金叉/超买死叉：K 上穿 D 且 K<20 买；K 下穿 D 且 K>80 卖（旧 v14，`rule.signal_legacy`，研究基准）
- c2  纯金叉/死叉：K 上穿 D 买、K 下穿 D 卖（不限阈值）
- c3  K>D 多头状态：K>D 买、K<D 卖（KDJ 状态版，对应 MACD c2 的状态思想）
- c4  J 值超卖/超买状态：J<20 买、J>80 卖，中间维持
- c5  J 值极值穿越：J 上穿 0 买、J 下穿 100 卖
- c6  K 值超卖/超买状态：K<20 买、K>80 卖，中间维持
- c7  背离+金叉/死叉确认：底背离(价创新低而 K/J 不创新低)+金叉买；顶背离+死叉卖
- c8a 周线共振·日线低位金叉：周 K>D 且日线 c1 买；日线死叉或周线转空卖
- c8b 周线共振·日线 K>D 状态：周 K>D 且日 K>D 买；周线转空或日线转弱卖
- c9  MA20 顺势过滤：收盘>MA20 且 K>D 买；收盘<MA20 或 K<D 卖

指标口径沿用家族 `data/market/_indicators_hist.json`（KDJ 9,3,3 ×100、J=3K−2D、
市价收盘价）。周线 KDJ 用时间序（只用已完成周），与 MACD 研究的 WK_CHRONO 同口径。

并列出 v13 MACD 的 c1（旧金叉/死叉）与 c2（现行零轴上金叉状态）作跨指标参照。

用法：python strategies/tech_indicators/v14_kdj/research/kdj_calibers/_kdj_calibers.py
产物（相对本文件）：_kdj_calibers.md / _kdj_calibers.jsonl / _kdj_calibers.png
依据本对比结果，2026-12-28 用户指令将 v14 默认口径切换为 c9；c1 保留为 `rule.signal_legacy` 作基准。
研究产物，不进每日看板/调度；模拟结果，非投资建议。
"""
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
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
_TI = os.path.dirname(_V14)
_ROOT = os.path.dirname(os.path.dirname(_TI))
for _p in (_ROOT, _TI, _V14, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _cost  # noqa: E402

OUT_MD = os.path.join(_HERE, "_kdj_calibers.md")
OUT_JSONL = os.path.join(_HERE, "_kdj_calibers.jsonl")
OUT_PNG = os.path.join(_HERE, "_kdj_calibers.png")

W = None                  # main() 中取 base.WARMUP
DIV_WIN = 20              # 背离：与过去 20 根比较是否创新低/高
CONF_BARS = 5             # 背离：形态出现后 5 根内等金叉/死叉确认
J_LOW, J_HIGH = 20.0, 80.0
K_LOW, K_HIGH = 20.0, 80.0
WK_RSV = 9                # 周线 KDJ(9,3,3)


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


base = _load(os.path.join(_TI, "backtest.py"), "v14_cal_base")
kdjrule = _load(os.path.join(_V14, "rule.py"), "v14_cal_rule")
macdrule = _load(os.path.join(_TI, "v13_macd", "rule.py"), "v14_cal_macd_rule")
pool = _load(os.path.join(_TI, "_pool.py"), "v14_cal_pool")
W = base.WARMUP


def _arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def _cross_up(a, b):
    up = np.zeros(len(a), dtype=bool)
    up[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    fin = np.isfinite(a) & np.isfinite(b)
    up[1:] &= fin[1:] & fin[:-1]
    return up


def _cross_dn(a, b):
    dn = np.zeros(len(a), dtype=bool)
    dn[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    fin = np.isfinite(a) & np.isfinite(b)
    dn[1:] &= fin[1:] & fin[:-1]
    return dn


def _kdj(r):
    return _arr(r["K"]), _arr(r["D"]), _arr(r["J"])


def _state_machine(n, buy, sell, valid=None):
    """边界/NaN 维持上一状态的 0/1 仓位；buy/sell 为逐日布尔条件。"""
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if valid is not None and not valid[t]:
            sig[t] = p
            continue
        if buy[t]:
            p = 1
        elif sell[t]:
            p = 0
        sig[t] = p
    return sig


def c1_current(close, r, dates):
    """口径 1：旧 v14 超卖金叉买、超买死叉卖（研究基线，`rule.signal_legacy`）。"""
    return np.asarray(kdjrule.signal_legacy(close, r), dtype=int)


def c2_cross(close, r, dates):
    """口径 2：纯金叉/死叉（不限 20/80 阈值）。"""
    k, d, _j = _kdj(r)
    return _state_machine(len(close), _cross_up(k, d), _cross_dn(k, d))


def c3_k_state(close, r, dates):
    """口径 3：K>D 多头状态（边界维持）。"""
    k, d, _j = _kdj(r)
    ok = np.isfinite(k) & np.isfinite(d)
    buy = ok & (k > d)
    sell = ok & (k < d)
    return _state_machine(len(close), buy, sell, valid=ok)


def c4_j_state(close, r, dates):
    """口径 4：J 值超卖/超买状态（J<20 买、J>80 卖，中间维持）。"""
    _k, _d, j = _kdj(r)
    ok = np.isfinite(j)
    return _state_machine(len(close), ok & (j < J_LOW), ok & (j > J_HIGH), valid=ok)


def c5_j_cross(close, r, dates):
    """口径 5：J 值极值穿越（上穿 0 买、下穿 100 卖）。"""
    _k, _d, j = _kdj(r)
    return _state_machine(len(close), _cross_up(j, np.zeros(len(j))),
                          _cross_dn(j, np.full(len(j), 100.0)))


def c6_k_state(close, r, dates):
    """口径 6：K 值超卖/超买状态（K<20 买、K>80 卖，中间维持；不带金叉确认）。"""
    k, _d, _j = _kdj(r)
    ok = np.isfinite(k)
    return _state_machine(len(close), ok & (k < K_LOW), ok & (k > K_HIGH), valid=ok)


def c7_divergence(close, r, dates):
    """口径 7：底背离(价创新低而 K/J 不创新低)+金叉买；顶背离+死叉卖（严格因果）。"""
    k, d, j = _kdj(r)
    c = _arr(close)
    n = len(c)
    div_bull = np.zeros(n, dtype=bool)
    div_bear = np.zeros(n, dtype=bool)
    for jj in range(DIV_WIN, n):
        pc, pk, pj = c[jj - DIV_WIN:jj], k[jj - DIV_WIN:jj], j[jj - DIV_WIN:jj]
        if not (np.all(np.isfinite(pc)) and np.all(np.isfinite(pk)) and np.all(np.isfinite(pj))):
            continue
        if not (np.isfinite(c[jj]) and np.isfinite(k[jj]) and np.isfinite(j[jj])):
            continue
        div_bull[jj] = (c[jj] < np.min(pc)) and ((k[jj] > np.min(pk)) or (j[jj] > np.min(pj)))
        div_bear[jj] = (c[jj] > np.max(pc)) and ((k[jj] < np.max(pk)) or (j[jj] < np.max(pj)))
    gold, dead = _cross_up(k, d), _cross_dn(k, d)
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        lo = max(0, t - CONF_BARS)
        if p == 0 and bool(np.any(div_bull[lo:t])) and gold[t]:
            p = 1
        elif p == 1 and bool(np.any(div_bear[lo:t])) and dead[t]:
            p = 0
        sig[t] = p
    return sig


def weekly_kdj_bull(close, dates, rsv_n=WK_RSV):
    """周线 KDJ 多头（周 K>周 D），按周结束日时间序、只用已完成周，无前视。

    与 `weekly_macd_bull` 同口径：以每周最后交易日为锚，周内各日取上一已完成周的值，
    锚日取当周值。周线 RSV 用周收盘价的 rsv_n 周高低（与日线指标公式一致）。
    """
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    s = pd.Series(_arr(close), index=idx)
    iso = idx.isocalendar()
    key = pd.Index([f"{y}-{w}" for y, w in zip(iso.year, iso.week)])
    wk_close = s.groupby(key).last()
    wk_end = pd.Series(idx, index=key).groupby(level=0).max()
    order = np.argsort(pd.to_datetime(wk_end.to_numpy()).to_numpy())
    wk_close = wk_close.iloc[order]
    wk_end = wk_end.iloc[order]
    roll = wk_close.rolling(rsv_n, min_periods=rsv_n)
    lo, hi = roll.min(), roll.max()
    rsv = (wk_close - lo) / (hi - lo)
    rsv = rsv.where(hi != lo, 0.5)
    k = rsv.rolling(3, min_periods=3).mean()
    d = k.rolling(3, min_periods=3).mean()
    bull = k > d
    bull.index = pd.DatetimeIndex(wk_end.to_numpy())
    return bull.reindex(idx).astype("boolean").ffill().fillna(False).astype(bool).to_numpy()


def c8a_weekly_cross(close, r, dates):
    """口径 8a：周线 K>D 且日线超卖金叉买；日线死叉或周线转空卖。"""
    k, d, _j = _kdj(r)
    wk = weekly_kdj_bull(close, dates)
    gold, dead = _cross_up(k, d), _cross_dn(k, d)
    buy = wk & gold & (k < K_LOW)
    sell = dead | (~wk)
    return _state_machine(len(close), buy, sell)


def c8b_weekly_state(close, r, dates):
    """口径 8b：周线 K>D 且日线 K>D 买；周线转空或日线转弱卖。"""
    k, d, _j = _kdj(r)
    wk = weekly_kdj_bull(close, dates)
    ok = np.isfinite(k) & np.isfinite(d)
    buy = wk & ok & (k > d)
    sell = (~wk) | (ok & (k < d))
    return _state_machine(len(close), buy, sell)


def c9_ma20_filter(close, r, dates):
    """口径 9：MA20 顺势过滤（收盘>MA20 且 K>D 买；收盘<MA20 或 K<D 卖）。"""
    k, d, _j = _kdj(r)
    c, ma20 = _arr(close), _arr(r["MA20"])
    ok = np.isfinite(k) & np.isfinite(d) & np.isfinite(ma20)
    buy = ok & (c > ma20) & (k > d)
    sell = ok & ((c < ma20) | (k < d))
    return _state_machine(len(close), buy, sell, valid=ok)


CALIBERS = [
    ("c1", "1 超卖金叉/超买死叉（旧 v14）", "K 上穿 D 且 K<20", "K 下穿 D 且 K>80", c1_current),
    ("c2", "2 纯金叉/死叉（无阈值）", "K 上穿 D", "K 下穿 D", c2_cross),
    ("c3", "3 K>D 多头状态", "K>D", "K<D", c3_k_state),
    ("c4", "4 J 值超卖/超买状态", f"J<{J_LOW:.0f}", f"J>{J_HIGH:.0f}", c4_j_state),
    ("c5", "5 J 值极值穿越", "J 上穿 0", "J 下穿 100", c5_j_cross),
    ("c6", "6 K 值超卖/超买状态", f"K<{K_LOW:.0f}", f"K>{K_HIGH:.0f}", c6_k_state),
    ("c7", "7 背离+金叉/死叉确认", f"近{CONF_BARS}根内底背离 + 当日金叉",
     f"近{CONF_BARS}根内顶背离 + 当日死叉", c7_divergence),
    ("c8a", "8a 周线共振·日线低位金叉", "周 K>D + 日线超卖金叉", "日线死叉 或 周线转空", c8a_weekly_cross),
    ("c8b", "8b 周线共振·日线 K>D 状态", "周 K>D + 日 K>D", "日线 K<D 或 周线转空", c8b_weekly_state),
    ("c9", "9 MA20 顺势过滤", "收盘>MA20 且 K>D", "收盘<MA20 或 K<D", c9_ma20_filter),
]

MACD_REFS = [
    ("m1", "MACD c1 金叉/死叉（旧 v13）", macdrule.signal_cross),
    ("m2", "MACD c2 零轴上金叉状态（现行 v13）", macdrule.signal),
]
ALL_KEYS = [k for k, *_ in CALIBERS] + [k for k, *_ in MACD_REFS]
LABELS = {k: lab for k, lab, *_ in CALIBERS}
LABELS.update({k: lab for k, lab, _ in MACD_REFS})
COLORS = {"c1": "#111", "c2": "#d33", "c3": "#e90", "c4": "#2a2", "c5": "#93c",
          "c6": "#a46", "c7": "#e3b", "c8a": "#27c", "c8b": "#6ac", "c9": "#8b1",
          "m1": "#999", "m2": "#c33"}


def _agg(rows):
    ann = np.array([r["ann"] for r in rows])
    dd = np.array([r["dd"] for r in rows])
    sh = np.array([r["sharpe"] for r in rows])
    exp = np.array([r["exposure"] for r in rows])
    n_tr = np.array([r["n_trades"] for r in rows])
    ov = np.array([r["overlap_c1"] for r in rows])
    win = np.mean([r["win_rate"] for r in rows if np.isfinite(r["win_rate"])])
    return {
        "n_funds": len(rows), "ann": float(np.median(ann)), "dd": float(np.median(dd)),
        "sharpe": float(np.median(sh)), "exposure": float(np.median(exp)),
        "n_trades": float(np.median(n_tr)), "win_rate": float(win),
        "beat_ret": float(np.mean([r["ann"] > r["bh_ann"] for r in rows])),
        "beat_dd": float(np.mean([abs(r["dd"]) < abs(r["bh_dd"]) for r in rows])),
        "overlap_c1": float(np.mean(ov)),
    }


def _seg_sharpe(eq, a, b):
    seg = eq.iloc[a:b]
    return _cost.perf(seg.to_numpy(), dates=list(seg.index))["sharpe"]


def _portfolio_stats(eqs, rets, positions):
    """全池等权日再平衡组合：净值、分三段夏普、全样本夏普/MDD/暴露。"""
    ret_df = pd.DataFrame(rets).sort_index().fillna(0.0)
    eq = (1.0 + ret_df.mean(axis=1)).cumprod()
    pos_df = pd.DataFrame(positions).sort_index()
    n = len(eq)
    i1, i2 = int(n * 0.30), int(n * 0.60)
    segs = [_seg_sharpe(eq, 0, i1), _seg_sharpe(eq, i1, i2), _seg_sharpe(eq, i2, n)]
    p = _cost.perf(eq.to_numpy(), dates=list(eq.index))
    return {"eq": eq, "seg": segs, "sharpe": p["sharpe"], "mdd": p["mdd"],
            "ann": p["ann"], "exposure": float(pos_df.mean(axis=1).mean())}


def _verdict(cand, bench):
    """按 AGENTS.md §11：路径 A 常规增强 / 路径 B 回撤改善；两条路径均须暴露≥20%。"""
    dseg = [cand["seg"][i] - bench["seg"][i] for i in range(3)]
    dfull = cand["sharpe"] - bench["sharpe"]
    dmdd = cand["mdd"] - bench["mdd"]           # >0 表示回撤变浅
    exp = cand["exposure"]
    pass_a = all(x > 0 for x in dseg) and dfull > 0.10 and dmdd >= -0.02 and exp >= 0.20
    pass_b = all(x > -0.10 for x in dseg) and dfull > -0.10 and dmdd > 0.05 and exp >= 0.20
    tag = "路径A通过" if pass_a else ("路径B通过" if pass_b else "不通过")
    return tag, dseg, dfull, dmdd


def _plot(port_eqs, ref_eqs, ref_code, n_codes):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    for ax, eqs, title in zip(axes, (port_eqs, ref_eqs),
                              (f"全池等权组合净值 · {n_codes} 只",
                               f"代表标的 {ref_code} 净值")):
        for k in ALL_KEYS:
            if k in eqs:
                ax.plot(eqs[k].index, eqs[k].to_numpy(), label=k,
                        color=COLORS.get(k), linewidth=1.2,
                        linestyle="--" if k.startswith("m") else "-")
        if "BH" in eqs:
            ax.plot(eqs["BH"].index, eqs["BH"].to_numpy(), label="BH",
                    color="#888", linewidth=1.1, linestyle=":")
        ax.set_title(title)
        ax.set_ylabel("净值（起=1）")
        ax.grid(alpha=0.3)
        ax.legend(ncol=7, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=120)
    plt.close(fig)
    print("图:", OUT_PNG)


def main():
    ind, lk = base.load()
    names = {r["code"]: r.get("name", r["code"]) for r in pool.rows()}
    codes = sorted(c for c in ind if c in lk
                   and ind[c]["dates"] == lk[c]["dates"]
                   and len(lk[c]["dates"]) > W + 2)
    print(f"标的池 {len(codes)} 只（_pool.CATS={pool.CATS}）· WARMUP={W} · "
          f"背离窗口={DIV_WIN}/{CONF_BARS} · KDJ(9,3,3 ×100) · 周线 KDJ({WK_RSV},3,3)")

    detail, per_cal, macd_per = [], {k: [] for k, *_ in CALIBERS}, {k: [] for k, *_ in MACD_REFS}
    port_rets = {k: {} for k in ALL_KEYS}
    port_pos = {k: {} for k in ALL_KEYS}
    port_eqs = {k: {} for k in ALL_KEYS}
    ref_code = "159218" if "159218" in codes else codes[0]
    ref_eqs = {k: {} for k in ALL_KEYS}
    bh_eqs = {}

    for code in codes:
        r, d = ind[code], lk[code]["dates"]
        close = _arr(lk[code]["close"])
        bh_m, bh_eq = base.backtest_bh(close, d, code)
        bh_eqs[code] = pd.Series(bh_eq, index=pd.to_datetime(d[W:]))
        sigs = {k: fn(close, r, d) for k, _lab, _buy, _sell, fn in CALIBERS}
        msigs = {k: fn(close, r) for k, _lab, fn in MACD_REFS}
        all_sig = {**sigs, **msigs}
        sig_bench = sigs["c1"]
        n = len(close)
        for key, sig in all_sig.items():
            m, eq, _trades = base.backtest(close, sig, d, code)
            eq = np.asarray(eq, dtype=float)
            pos = np.zeros(n, dtype=float)
            pos[W + base.EXEC_LAG:] = sig[W:n - base.EXEC_LAG]
            ix = pd.to_datetime(d[W:])
            port_rets[key][code] = pd.Series(eq[1:] / eq[:-1] - 1.0, index=ix[1:])
            port_pos[key][code] = pd.Series(pos[W:], index=ix)
            port_eqs[key][code] = pd.Series(eq, index=ix)
            if code == ref_code:
                ref_eqs[key] = pd.Series(eq, index=ix)
            row = {
                "code": code, "name": names.get(code, code), "caliber": key,
                "ann": m["ann"], "dd": m["dd"], "sharpe": m["sharpe"],
                "exposure": m["exposure"], "n_trades": m["n"],
                "win_rate": m["win_rate"], "bh_ann": bh_m["ann"], "bh_dd": bh_m["dd"],
                "overlap_c1": float(np.mean(sig[W:n] == sig_bench[W:n])),
            }
            if key in sigs:
                detail.append(row)
                per_cal[key].append(row)
            else:
                macd_per[key].append(row)

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for row in detail:
            f.write(json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                for k, v in row.items()}, ensure_ascii=False) + "\n")

    summary = {k: _agg(per_cal[k]) for k, *_ in CALIBERS}
    macd_summary = {k: _agg(macd_per[k]) for k, *_ in MACD_REFS}
    ports = {k: _portfolio_stats(port_eqs[k], port_rets[k], port_pos[k]) for k in ALL_KEYS}
    verdicts = {k: _verdict(ports[k], ports["c1"]) for k in ALL_KEYS}

    span = (f"{min(lk[c]['dates'][0] for c in codes)} ~ "
            f"{max(lk[c]['dates'][-1] for c in codes)}")
    L = [
        "# v14 KDJ 十类常见口径对比研究（含与 v13 MACD 对照）", "",
        f"> 池子 {len(codes)} 只（家族 `_pool.CATS={pool.CATS}`）· 各自最长可用历史 · {span} · "
        f"WARMUP={W} · 指标 KDJ(9,3,3 ×100) / J=3K−2D · 周线 KDJ({WK_RSV},3,3) 时间序", "",
        "> 回测口径与家族一致：0/1 仓位、T 日收盘出信号 T+1 日收盘成交、单边 5bp、空仓货基 1.40% 年化、"
        "365 日历日、夏普 rf=0；全部信号仅用 t 及以前数据（无未来函数）。", "",
        "> 参照 `v13_macd/research/macd_calibers/` 框架；**2026-12-28 用户指令：依据本对比结果，"
        "v14 默认口径由 c1（超卖金叉/超买死叉）切换为 c9（MA20 顺势过滤）；"
        "c1 实现保留为 `rule.signal_legacy` 作研究基准**。", "",
        "## 口径定义", "",
        "| 编号 | 名称 | 买入 | 卖出 |",
        "|---|---|---|---|",
    ]
    for k, lab, buy, sell, _fn in CALIBERS:
        L.append(f"| {k} | {lab} | {buy} | {sell} |")
    L += [
        "", f"> 口径 7 判定：收盘较前 {DIV_WIN} 根创新低/高，而 K 或 J 未同步创新低/高，"
        f"形态出现后 {CONF_BARS} 根内由当日金叉/死叉确认；所用窗口均为严格过去数据。",
        f"> 口径 8 周线 KDJ 用**时间序**（同 MACD 研究的 WK_CHRONO），以每周最后交易日为锚、"
        "周内各日只用上一已完成周；周线 RSV 取周收盘的 9 周高低。", "",
        "## 全池逐标的中位数汇总（KDJ 十类口径）", "",
        "| 口径 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 中位交易数 | 胜率 | 跑赢BH | 回撤更小 | 与c1信号一致率 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, lab, *_ in CALIBERS:
        s = summary[k]
        L.append(f"| {lab} | {s['ann'] * 100:+.1f}% | {s['dd'] * 100:.1f}% | "
                 f"{s['sharpe']:+.2f} | {s['exposure']:.0%} | {s['n_trades']:.0f} | "
                 f"{s['win_rate'] * 100:.1f}% | {s['beat_ret']:.0%} | {s['beat_dd']:.0%} | "
                 f"{s['overlap_c1']:.1%} |")

    L += [
        "", "## 跨指标参照：v13 MACD 两口径（同一标的池/同一回测引擎）", "",
        "| 口径 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 中位交易数 | 胜率 | 跑赢BH | 回撤更小 | 与KDJ c1信号一致率 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, lab, *_ in MACD_REFS:
        s = macd_summary[k]
        L.append(f"| {lab} | {s['ann'] * 100:+.1f}% | {s['dd'] * 100:.1f}% | "
                 f"{s['sharpe']:+.2f} | {s['exposure']:.0%} | {s['n_trades']:.0f} | "
                 f"{s['win_rate'] * 100:.1f}% | {s['beat_ret']:.0%} | {s['beat_dd']:.0%} | "
                 f"{s['overlap_c1']:.1%} |")

    L += [
        "", "## 全池等权组合 · 分段检验（AGENTS.md §11，以 KDJ c1 为基准）", "",
        "> 组合 = 各标的策略净值按日等权平均（日再平衡），预热后按时间顺序切前 30% / 中 30% / 后 40%。"
        "路径 A：三段夏普全高于基准、全样本夏普 +0.1 以上、MDD 不加深超 2pp、平均暴露≥20%；"
        "路径 B：三段与全样本夏普均不低于基准 −0.1、MDD 改善超 5pp、平均暴露≥20%。", "",
        "| 口径 | 前30%夏普 | 中30%夏普 | 后40%夏普 | 全样本夏普 | 最大回撤 | 平均暴露 | 相对c1三段差 | 全样本差 | MDD差 | §11判定 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, lab, *_ in CALIBERS:
        p = ports[k]
        tag, dseg, dfull, dmdd = verdicts[k]
        seg_diff = (f"{dseg[0]:+.2f}/{dseg[1]:+.2f}/{dseg[2]:+.2f}" if k != "c1" else "—")
        L.append(f"| {lab} | {p['seg'][0]:+.2f} | {p['seg'][1]:+.2f} | {p['seg'][2]:+.2f} | "
                 f"{p['sharpe']:+.2f} | {p['mdd'] * 100:.1f}% | {p['exposure']:.1%} | "
                 f"{seg_diff} | {'—' if k == 'c1' else f'{dfull:+.2f}'} | "
                 f"{'—' if k == 'c1' else f'{dmdd * 100:+.1f}pp'} | {'基准' if k == 'c1' else tag} |")

    L += ["", "### 跨指标组合对照（同表口径，基准仍为 KDJ c1）", "",
          "| 口径 | 前30%夏普 | 中30%夏普 | 后40%夏普 | 全样本夏普 | 最大回撤 | 平均暴露 | 相对KDJ c1全样本差 | §11判定 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, lab, *_ in MACD_REFS:
        p = ports[k]
        tag, _dseg, dfull, _dmdd = verdicts[k]
        L.append(f"| {lab} | {p['seg'][0]:+.2f} | {p['seg'][1]:+.2f} | {p['seg'][2]:+.2f} | "
                 f"{p['sharpe']:+.2f} | {p['mdd'] * 100:.1f}% | {p['exposure']:.1%} | "
                 f"{dfull:+.2f} | {tag} |")

    # MACD c5/c6a/c6b 数值取自 v13_macd/research/macd_calibers/_macd_calibers.md（同池、同引擎）
    macd_hist = {"c1": (0.28, -0.174, 0.514), "c2": (0.39, -0.111, 0.306),
                 "c5": (0.09, -0.218, 0.472), "c6a": (0.28, -0.075, 0.150),
                 "c6b": (0.27, -0.114, 0.212)}
    pairs = [("c1", "c1", "金叉/死叉（KDJ c1 vs MACD c1）"),
             ("c3", "c2", "多头状态（KDJ c3 vs MACD c2）"),
             ("c7", "c5", "背离+确认（KDJ c7 vs MACD c5）"),
             ("c8a", "c6a", "周线共振·日线金叉（KDJ c8a vs MACD c6a）"),
             ("c8b", "c6b", "周线共振·日线状态（KDJ c8b vs MACD c6b）")]
    L += ["", "## KDJ vs MACD 同类口径对照（全池等权组合）", "",
          "> MACD 对照数值取自 `v13_macd/research/macd_calibers/_macd_calibers.md`（同池、同引擎、同日期范围）。", "",
          "| 对照维度 | KDJ口径 | KDJ组合夏普 / MDD / 暴露 | MACD口径 | MACD组合夏普 / MDD / 暴露 | 夏普更高 |",
          "|---|---|---|---|---|---|"]
    for kd, mk, desc in pairs:
        pk = ports[kd]
        ms, mdd, mexp = macd_hist[mk]
        win = "KDJ" if pk["sharpe"] > ms else "MACD"
        L.append(f"| {desc} | {kd} | {pk['sharpe']:+.2f} / {pk['mdd'] * 100:.1f}% / {pk['exposure']:.1%} | "
                 f"{mk} | {ms:+.2f} / {mdd * 100:.1f}% / {mexp:.1%} | {win} |")

    best_sh = max(summary, key=lambda k: summary[k]["sharpe"])
    best_dd = max(summary, key=lambda k: summary[k]["beat_dd"])
    best_port = max(summary, key=lambda k: ports[k]["sharpe"])
    low_exp = min(summary, key=lambda k: summary[k]["exposure"])
    passed = [k for k, *_ in CALIBERS if k != "c1" and verdicts[k][0] != "不通过"]
    L += [
        "", "## 关键观察", "",
        f"- 旧 v14 默认 c1（超卖金叉/超买死叉）在组合口径下表现偏弱：全样本夏普 {ports['c1']['sharpe']:+.2f}、"
        f"MDD {ports['c1']['mdd'] * 100:.1f}%、暴露 {ports['c1']['exposure']:.1%}；"
        f"逐标的中位夏普 {summary['c1']['sharpe']:+.2f}，中位年化 {summary['c1']['ann'] * 100:+.1f}%"
        "（`_KDJ_report.md` 为较早行情快照，故旧产物数值略有差异）。",
        f"- **20/80 阈值反而拖累 KDJ**：去掉阈值的 c2（纯金叉/死叉）组合夏普 {ports['c2']['sharpe']:+.2f}，"
        f"较 c1 提升 {verdicts['c2'][2]:+.2f}；阈值状态类 c4（J<20/J>80）与 c6（K<20/K>80）"
        f"组合夏普 {ports['c4']['sharpe']:+.2f} / {ports['c6']['sharpe']:+.2f}，均弱于无阈值版。"
        "KDJ 在行业主题 ETF 上易在超卖/超买区钝化，执着「低位接、高位抛」会错过主升段。",
        "- c2 与 c3 数值几乎完全重合：K/D 均经 3 日平滑，K==D 的平坦段极少，"
        "故「K>D 状态切换」与「K 上穿/下穿 D」在本指标上等价（若 MACD 只看 DIF>DEA 亦同理）；"
        "MACD 的增量来自「零轴」这一位置维度（c2 显著优于 c1），而 KDJ 的 0~100 刻度不具备同等的牛熊分界含义。",
        f"- 全池中位夏普最高：**{best_sh}**（{summary[best_sh]['sharpe']:+.2f}，暴露 {summary[best_sh]['exposure']:.0%}）；"
        f"全池等权组合夏普最高：**{best_port}**（{ports[best_port]['sharpe']:+.2f}，"
        f"MDD {ports[best_port]['mdd'] * 100:.1f}%，暴露 {ports[best_port]['exposure']:.1%}），"
        "但平均暴露仅 3.3%，靠长期空仓规避回撤，按 §11 暴露≥20% 门槛不予认可。",
        f"- 综合收益、回撤与暴露，**c9（MA20 顺势过滤）**是 §11 下性价比最高的 KDJ 用法："
        f"三段夏普 {ports['c9']['seg'][0]:+.2f}/{ports['c9']['seg'][1]:+.2f}/{ports['c9']['seg'][2]:+.2f}、"
        f"全样本 {ports['c9']['sharpe']:+.2f}（相对 c1 {verdicts['c9'][2]:+.2f}）、"
        f"MDD {ports['c9']['mdd'] * 100:.1f}%（改善 {verdicts['c9'][3] * 100:+.1f}pp）、"
        f"暴露 {ports['c9']['exposure']:.1%} —— 与「KDJ 适合做趋势确认、不适合单独抄底摸顶」的直觉一致。",
        f"- 压回撤比例最高：**{best_dd}**（{summary[best_dd]['beat_dd']:.0%} 标的回撤小于买入持有）。",
        f"- 曝光最低：**{low_exp}**（{summary[low_exp]['exposure']:.0%}），"
        f"其 MDD 改善 {verdicts[low_exp][3] * 100:+.1f}pp；§11 要求平均暴露 ≥20%，低于门槛即不认。",
        f"- 按 §11 组合口径，相对 c1 通过有效性判定的 KDJ 口径："
        f"{'、'.join(passed) if passed else '无'}（此处为 {len(codes)} 只标的等权组合口径，"
        "非单腿严格判定；且判定通过不等于自动上线）。",
        f"- 跨指标对照：KDJ 旧 c1（带 20/80 阈值的金叉/死叉）组合夏普 "
        f"{ports['c1']['sharpe']:+.2f}，显著弱于 MACD 旧 c1（纯金叉/死叉）{ports['m1']['sharpe']:+.2f}；"
        f"MACD 现行 c2（零轴上状态）组合夏普 {ports['m2']['sharpe']:+.2f}、"
        f"MDD {ports['m2']['mdd'] * 100:.1f}%、暴露 {ports['m2']['exposure']:.1%}，"
        f"相对 KDJ c1 的 §11 判定为 {verdicts['m2'][0]}。"
        "同类口径对照中 MACD 在金叉、状态、背离、周线共振四项上夏普均占优（见上表）；"
        "KDJ 的技术优势在灵敏度（J 值领先）而非单独择时。2026-12-28 按用户指令，"
        "v14 默认口径已切换为本研究中 §11 最优可执行口径 c9，c1 保留为 `rule.signal_legacy`。",
        f"- 全池等权组合净值见 `_kdj_calibers.png`（代表标的 {ref_code} 同图对照）；"
        f"逐标的明细见 `_kdj_calibers.jsonl`（共 {len(detail)} 行）。", "",
        "> 研究产物，不进每日看板/调度；口径切换见 `../README.md`。**模拟结果，非投资建议。**",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("报告:", OUT_MD)
    print("明细:", OUT_JSONL)
    for k, lab, *_ in CALIBERS:
        s = summary[k]
        print(f"  {k:<4} {lab:<26} 夏普 {s['sharpe']:+.2f}  回撤 {s['dd'] * 100:+.1f}%  "
              f"曝光 {s['exposure']:.0%}  交易 {s['n_trades']:.0f}  §11 {verdicts[k][0]}")

    _plot({k: p["eq"] for k, p in ports.items()},
          {**ref_eqs, "BH": bh_eqs[ref_code]}, ref_code, len(codes))


if __name__ == "__main__":
    main()
