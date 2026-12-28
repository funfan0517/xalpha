# -*- coding: utf-8 -*-
"""v13 MACD 口径对比研究：网上 6 类 MACD 战法在家族标的池上的因果回测。

候选口径（均为 0/1 目标仓位、仅用 t 及以前数据、T+1 收盘成交）：
- c1 金叉/死叉：DIF 上穿 DEA 买、下穿 DEA 卖（旧 v13 口径，`rule.signal_cross`）
- c2 零轴上金叉状态：DIF>0 且 DIF>DEA 买、DIF<0 或 DIF<DEA 卖（**2026-12-28 起 v13 默认口径**）
- c3 双线水上：DIF>0 且 DEA>0 且 DIF>DEA 买、任一不满足卖
- c4 红柱 2 日放大：DIF>0 且 HIST[t]>0 且 HIST[t]>HIST[t-2] 买、DIF<0 或 HIST[t]<0 卖
- c5 背离：底背离（价创新低而 DIF/绿柱不创新低）+ 金叉确认买；
           顶背离（价创新高而 DIF/柱不创新高）+ 死叉确认卖
- c6a 周线共振·日线金叉：周线 MACD 多头 + 日线金叉买、日线死叉或周线转空卖
- c6b 周线共振·日线零轴上：周线 MACD 多头 + 日线零轴上多头状态买、周线转空或日线转弱卖

指标口径沿用家族 `data/market/_indicators_hist.json`（MACD 12/26/9、市价收盘价、
HIST=DIF−DEA；柱乘 2 不改变 c4 的符号与放大比较）。周线 MACD 用**时间序**
（WK_CHRONO，修正 v10_lights/factors.py 默认字符串字典序的已知缺陷），只用已完成周。

用法：python strategies/tech_indicators/v13_macd/research/macd_calibers/_macd_calibers.py
产物（相对本文件）：_macd_calibers.md / _macd_calibers.jsonl / _macd_calibers.png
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
_V13 = os.path.dirname(_RES)
_TI = os.path.dirname(_V13)
_ROOT = os.path.dirname(os.path.dirname(_TI))
for _p in (_ROOT, _TI, _V13, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _cost  # noqa: E402

OUT_MD = os.path.join(_HERE, "_macd_calibers.md")
OUT_JSONL = os.path.join(_HERE, "_macd_calibers.jsonl")
OUT_PNG = os.path.join(_HERE, "_macd_calibers.png")

W = None                  # main() 中取 base.WARMUP
DIV_WIN = 20              # 背离：与过去 20 根比较是否创新低/高
CONF_BARS = 5             # 背离：形态出现后 5 根内等金叉/死叉确认
WK_PARAMS = (12, 26, 9)   # 周线 MACD 参数


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


base = _load(os.path.join(_TI, "backtest.py"), "v13_cal_base")
v13rule = _load(os.path.join(_V13, "rule.py"), "v13_cal_rule")
pool = _load(os.path.join(_TI, "_pool.py"), "v13_cal_pool")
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


def c1_cross(close, r, dates):
    """口径 1：DIF 上穿 DEA 买、下穿 DEA 卖（旧 v13 口径，复用 rule.signal_cross，研究基准）。"""
    return np.asarray(v13rule.signal_cross(close, r), dtype=int)


def c2_zero_gold(close, r, dates):
    """口径 2：零轴上方金叉状态买、零轴下或死叉卖（边界维持原仓）。"""
    dif, dea = _arr(r["DIF"]), _arr(r["DEA"])
    sig = np.zeros(len(close), dtype=int)
    p = 0
    for t in range(1, len(close)):
        if not (np.isfinite(dif[t]) and np.isfinite(dea[t])):
            sig[t] = p
            continue
        if dif[t] > 0 and dif[t] > dea[t]:
            p = 1
        elif dif[t] < 0 or dif[t] < dea[t]:
            p = 0
        sig[t] = p
    return sig


def c3_both_above(close, r, dates):
    """口径 3：双线水上（DIF>0 且 DEA>0 且 DIF>DEA）买，任一不满足即卖。"""
    dif, dea = _arr(r["DIF"]), _arr(r["DEA"])
    sig = np.zeros(len(close), dtype=int)
    p = 0
    for t in range(1, len(close)):
        if not (np.isfinite(dif[t]) and np.isfinite(dea[t])):
            sig[t] = p
            continue
        p = 1 if (dif[t] > 0 and dea[t] > 0 and dif[t] > dea[t]) else 0
        sig[t] = p
    return sig


def c4_hist_expand(close, r, dates):
    """口径 4：DIF>0 且红柱 2 日放大买、DIF<0 或出现绿柱卖。"""
    dif, hist = _arr(r["DIF"]), _arr(r["HIST"])
    sig = np.zeros(len(close), dtype=int)
    p = 0
    for t in range(2, len(close)):
        if not (np.isfinite(dif[t]) and np.isfinite(hist[t]) and np.isfinite(hist[t - 2])):
            sig[t] = p
            continue
        if dif[t] > 0 and hist[t] > 0 and hist[t] > hist[t - 2]:
            p = 1
        elif dif[t] < 0 or hist[t] < 0:
            p = 0
        sig[t] = p
    return sig


def c5_divergence(close, r, dates):
    """口径 5：底背离 + 金叉确认买，顶背离 + 死叉确认卖（严格因果）。

    背离形态在 j 日成立：收盘较前 DIV_WIN 根创新低/高，而 DIF 或 HIST 未同步创新低/高；
    形态出现后 CONF_BARS 根内出现金叉/死叉才确认进出（窗口 [t-CONF_BARS, t-1] 不含当日）。
    """
    dif, dea, hist = _arr(r["DIF"]), _arr(r["DEA"]), _arr(r["HIST"])
    c = _arr(close)
    n = len(c)
    div_bull = np.zeros(n, dtype=bool)
    div_bear = np.zeros(n, dtype=bool)
    for j in range(DIV_WIN, n):
        pc, pd, ph = c[j - DIV_WIN:j], dif[j - DIV_WIN:j], hist[j - DIV_WIN:j]
        if not (np.all(np.isfinite(pc)) and np.all(np.isfinite(pd)) and np.all(np.isfinite(ph))):
            continue
        if not (np.isfinite(c[j]) and np.isfinite(dif[j]) and np.isfinite(hist[j])):
            continue
        div_bull[j] = (c[j] < np.min(pc)) and ((dif[j] > np.min(pd)) or (hist[j] > np.min(ph)))
        div_bear[j] = (c[j] > np.max(pc)) and ((dif[j] < np.max(pd)) or (hist[j] < np.max(ph)))
    gold, dead = _cross_up(dif, dea), _cross_dn(dif, dea)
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


def weekly_macd_bull(close, dates, fast=12, slow=26, signal=9):
    """周线 MACD 多头（周 DIF>周 DEA），按周结束日时间序、只用已完成周，无前视。

    与 `v10_lights/factors.py::weekly_macd_bull(..., order=WK_CHRONO)` 同口径：
    以每周最后交易日为锚，周内各日取上一已完成周的值，锚日取当周值。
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
    ef = wk_close.ewm(span=fast, adjust=False).mean()
    es = wk_close.ewm(span=slow, adjust=False).mean()
    wdif = ef - es
    bull = wdif > wdif.ewm(span=signal, adjust=False).mean()
    bull.index = pd.DatetimeIndex(wk_end.to_numpy())
    return bull.reindex(idx).astype("boolean").ffill().fillna(False).astype(bool).to_numpy()


def c6a_weekly_cross(close, r, dates):
    """口径 6a：周线 MACD 多头 + 日线金叉买；日线死叉或周线转空卖。"""
    dif, dea = _arr(r["DIF"]), _arr(r["DEA"])
    wk = weekly_macd_bull(close, dates, *WK_PARAMS)
    gold, dead = _cross_up(dif, dea), _cross_dn(dif, dea)
    sig = np.zeros(len(close), dtype=int)
    p = 0
    for t in range(1, len(close)):
        if wk[t] and gold[t]:
            p = 1
        elif (not wk[t]) or dead[t]:
            p = 0
        sig[t] = p
    return sig


def c6b_weekly_zero(close, r, dates):
    """口径 6b：周线 MACD 多头 + 日线零轴上多头状态买；周线转空或日线转弱卖。"""
    dif, dea = _arr(r["DIF"]), _arr(r["DEA"])
    wk = weekly_macd_bull(close, dates, *WK_PARAMS)
    sig = np.zeros(len(close), dtype=int)
    p = 0
    for t in range(1, len(close)):
        if not (np.isfinite(dif[t]) and np.isfinite(dea[t])):
            sig[t] = p
            continue
        if wk[t] and dif[t] > 0 and dif[t] > dea[t]:
            p = 1
        elif (not wk[t]) or dif[t] < 0 or dif[t] < dea[t]:
            p = 0
        sig[t] = p
    return sig


CALIBERS = [
    ("c1", "1 金叉/死叉（旧 v13）", "DIF 上穿 DEA 买；DIF 下穿 DEA 卖",
     "DIF 上穿 DEA", "DIF 下穿 DEA", c1_cross),
    ("c2", "2 零轴上金叉状态（现行 v13）", "DIF>0 且 DIF>DEA 买；DIF<0 或 DIF<DEA 卖",
     "DIF>0 且 DIF>DEA", "DIF<0 或 DIF<DEA", c2_zero_gold),
    ("c3", "3 双线水上", "DIF>0 且 DEA>0 且 DIF>DEA 买；任一不满足卖",
     "DIF>0 且 DEA>0 且 DIF>DEA", "任一不满足", c3_both_above),
    ("c4", "4 红柱 2 日放大", "DIF>0 且 HIST[t]>0 且 HIST[t]>HIST[t-2] 买；DIF<0 或 HIST[t]<0 卖",
     "DIF>0 且 HIST[t]>0 且 HIST[t]>HIST[t-2]", "DIF<0 或 HIST[t]<0（绿柱）", c4_hist_expand),
    ("c5", "5 背离+金叉/死叉确认", f"底背离(价创新低而 DIF/绿柱不创新低, 窗口{DIV_WIN}) + 金叉买；顶背离 + 死叉卖",
     f"近{CONF_BARS}根内底背离 + 当日金叉", f"近{CONF_BARS}根内顶背离 + 当日死叉", c5_divergence),
    ("c6a", "6a 周线共振·日线金叉", "周线 DIF>DEA 且日线金叉买；日线死叉或周线转空卖",
     "周线 MACD 多头 + 日线金叉", "日线死叉 或 周线转空", c6a_weekly_cross),
    ("c6b", "6b 周线共振·日线零轴上", "周线 DIF>DEA 且日线 DIF>0 且 DIF>DEA 买；周线转空或日线转弱卖",
     "周线 MACD 多头 + 日线零轴上金叉状态", "日线 DIF<0 或 DIF<DEA 或 周线转空", c6b_weekly_zero),
]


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


def _plot(port_eqs, ref_eqs, ref_code):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    colors = {"c1": "#111", "c2": "#d33", "c3": "#e90", "c4": "#2a2",
              "c5": "#93c", "c6a": "#27c", "c6b": "#a46"}
    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    for ax, eqs, title in zip(axes, (port_eqs, ref_eqs),
                              (f"全池等权组合净值 · {len(port_eqs['c1'])} 只",
                               f"代表标的 {ref_code} 净值")):
        for k, _, _, _, _, _ in CALIBERS:
            if k in eqs:
                ax.plot(eqs[k].index, eqs[k].to_numpy(), label=k,
                        color=colors.get(k), linewidth=1.3)
        if "BH" in eqs:
            ax.plot(eqs["BH"].index, eqs["BH"].to_numpy(), label="BH",
                    color="#888", linewidth=1.1, linestyle="--")
        ax.set_title(title)
        ax.set_ylabel("净值（起=1）")
        ax.grid(alpha=0.3)
        ax.legend(ncol=4, fontsize=9)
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
          f"背离窗口={DIV_WIN}/{CONF_BARS} · 周线MACD={WK_PARAMS}(WK_CHRONO)")

    detail, per_cal = [], {k: [] for k, *_ in CALIBERS}
    port_rets = {k: {} for k, *_ in CALIBERS}
    port_pos = {k: {} for k, *_ in CALIBERS}
    port_eqs = {k: {} for k, *_ in CALIBERS}
    ref_code = "510300" if "510300" in codes else codes[0]
    ref_eqs = {k: {} for k, *_ in CALIBERS}
    bh_eqs = {}

    for code in codes:
        r, d = ind[code], lk[code]["dates"]
        close = _arr(lk[code]["close"])
        bh_m, bh_eq = base.backtest_bh(close, d, code)
        bh_eqs[code] = pd.Series(bh_eq, index=pd.to_datetime(d[W:]))
        sigs = {k: fn(close, r, d) for k, _lab, _buy, _sell, _desc, fn in CALIBERS}
        sig_bench = sigs["c1"]
        n = len(close)
        for k, _lab, _buy, _sell, _desc, _fn in CALIBERS:
            sig = sigs[k]
            m, eq, trades = base.backtest(close, sig, d, code)
            eq = np.asarray(eq, dtype=float)
            pos = np.zeros(n, dtype=float)
            pos[W + base.EXEC_LAG:] = sig[W:n - base.EXEC_LAG]
            ix = pd.to_datetime(d[W:])
            port_rets[k][code] = pd.Series(eq[1:] / eq[:-1] - 1.0, index=ix[1:])
            port_pos[k][code] = pd.Series(pos[W:], index=ix)
            port_eqs[k][code] = pd.Series(eq, index=ix)
            if code == ref_code:
                ref_eqs[k] = pd.Series(eq, index=ix)
            row = {
                "code": code, "name": names.get(code, code), "caliber": k,
                "ann": m["ann"], "dd": m["dd"], "sharpe": m["sharpe"],
                "exposure": m["exposure"], "n_trades": m["n"],
                "win_rate": m["win_rate"], "bh_ann": bh_m["ann"], "bh_dd": bh_m["dd"],
                "overlap_c1": float(np.mean(sig[W:n] == sig_bench[W:n])),
            }
            detail.append(row)
            per_cal[k].append(row)

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for row in detail:
            f.write(json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                for k, v in row.items()}, ensure_ascii=False) + "\n")

    summary = {k: _agg(per_cal[k]) for k, *_ in CALIBERS}
    ports = {k: _portfolio_stats(port_eqs[k], port_rets[k], port_pos[k]) for k, *_ in CALIBERS}
    verdicts = {k: _verdict(ports[k], ports["c1"]) for k, *_ in CALIBERS}

    span = (f"{min(lk[c]['dates'][0] for c in codes)} ~ "
            f"{max(lk[c]['dates'][-1] for c in codes)}")
    L = [
        "# v13 MACD 六类网上口径对比研究", "",
        f"> 池子 {len(codes)} 只（家族 `_pool.CATS={pool.CATS}`）· 各自最长可用历史 · {span} · "
        f"WARMUP={W} · 指标 MACD(12,26,9) / HIST=DIF−DEA（乘 2 不影响口径 4 的符号与放大比较）", "",
        f"> 回测口径与家族一致：0/1 仓位、T 日收盘出信号 T+1 日收盘成交、单边 5bp、空仓货基 1.40% 年化、"
        f"365 日历日、夏普 rf=0；全部信号仅用 t 及以前数据（无未来函数）。", "",
        "> 2026-12-28 用户指令：依据本对比结果，**v13 默认口径由 c1（金叉/死叉）切换为 c2（零轴上金叉状态）**；"
        "c1 实现保留为 `rule.signal_cross` 作研究基准。", "",
        "## 口径定义", "",
        "| 编号 | 名称 | 买入 | 卖出 |",
        "|---|---|---|---|",
    ]
    for k, lab, _desc, buy, sell, _fn in CALIBERS:
        L.append(f"| {k} | {lab} | {buy} | {sell} |")
    L += [
        "", f"> 口径 5 判定：收盘较前 {DIV_WIN} 根创新低/高，而 DIF 或绿柱/红柱未同步创新低/高，"
        f"形态出现后 {CONF_BARS} 根内由当日金叉/死叉确认；所用窗口均为严格过去数据。",
        f"> 口径 6 周线 MACD 用**时间序**（WK_CHRONO，修正 `v10_lights/factors.py` 默认字符串字典序的已知缺陷），"
        "以每周最后交易日为锚、周内各日只用上一已完成周。", "",
        "## 全池逐标的中位数汇总", "",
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
        "", "## 全池等权组合 · 分段检验（AGENTS.md §11）", "",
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

    best_sh = max(summary, key=lambda k: summary[k]["sharpe"])
    best_dd = max(summary, key=lambda k: summary[k]["beat_dd"])
    low_exp = min(summary, key=lambda k: summary[k]["exposure"])
    passed = [k for k, *_ in CALIBERS if k != "c1" and verdicts[k][0] != "不通过"]
    L += [
        "", "## 关键观察", "",
        f"- 全池中位夏普最高：**{best_sh}**（{summary[best_sh]['sharpe']:+.2f}，暴露 {summary[best_sh]['exposure']:.0%}）；"
        f"基线 c1 为 {summary['c1']['sharpe']:+.2f}。",
        f"- 压回撤比例最高：**{best_dd}**（{summary[best_dd]['beat_dd']:.0%} 标的回撤小于买入持有）。",
        f"- 曝光最低：**{low_exp}**（{summary[low_exp]['exposure']:.0%}），"
        f"其 MDD 改善 {verdicts[low_exp][3] * 100:+.1f}pp 但低于 §11 的 20% 暴露门槛，故不通过；"
        f"背离口径 c5 逐标的中位交易数仅 {summary['c5']['n_trades']:.0f} 笔、"
        f"但中位曝光 {summary['c5']['exposure']:.0%} —— 入场需「背离形态 + 金叉」双重确认而稀疏，"
        "离场同样需「顶背离 + 死叉」，持仓周期因此被拉长。",
        f"- 按 §11 组合口径，相对基线 c1 通过有效性判定的口径："
        f"{'、'.join(passed) if passed else '无'}（注意：此处为 31 只标的等权组合口径，"
        "非单腿严格判定；且判定通过不等于自动上线）。",
        f"- 全池等权组合净值见 `_macd_calibers.png`（代表标的 {ref_code} 同图对照）；"
        f"逐标的明细见 `_macd_calibers.jsonl`（共 {len(detail)} 行）。", "",
        "> 研究产物，不进每日看板/调度；未改动 `rule.py` 及生产参数。**模拟结果，非投资建议。**",
    ]
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("报告:", OUT_MD)
    print("明细:", OUT_JSONL)
    for k, lab, *_ in CALIBERS:
        s = summary[k]
        print(f"  {k:<4} {lab:<22} 夏普 {s['sharpe']:+.2f}  回撤 {s['dd']*100:+.1f}%  "
              f"曝光 {s['exposure']:.0%}  交易 {s['n_trades']:.0f}  §11 {verdicts[k][0]}")

    _plot({k: p["eq"] for k, p in ports.items()},
          {**ref_eqs, "BH": bh_eqs[ref_code]}, ref_code)


if __name__ == "__main__":
    main()
