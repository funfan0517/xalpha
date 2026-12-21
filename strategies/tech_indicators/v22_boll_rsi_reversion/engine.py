# -*- coding: utf-8 -*-
"""v22 · BOLL20/2 + RSI14 超跌均值回归（家族全池 ETF，逐票独立分仓）。

视频口径：%b < 0.1 且 RSI14 < 30 买入；%b > 0.9 或 RSI14 > 70 卖出，
再加 10% 止损、90 日超时。赚「超跌 → 回归中轨」的钱，不是通用策略。

**2026-12-10 优化（`research/_optimize.md`）**：训练/测试切分 + 参数邻域显示，
`RSI20 + 去掉止损` 在训练段最优、测试段同向且回撤更浅，故 `PARAMS`（默认口径）
= 优化版；`PARAMS_BASE` 保留视频原版（RSI14 + 10% 止损）作对照。

## 标的池（2026-12-11 跟随家族 = 第三类 31 只）

家族统一池 `../_pool.py`（= `data/reference/_universe.md` 第三类 A 股行业主题，31 只，见 `data.py`）。
2026-12-10 曾短时间按前四类 54 只跑过，2026-12-11 按用户要求**跟随家族**收窄回 31 只，
以便与其它变种在同一批标的上横比。

## 与原始个股版的口径

- **静态过滤**：ETF 无 ST/板块/强周期概念，只保留「上市 ≥ 3 年」（用日线首日近似）；
  不再有 5~100 元价格过滤（ETF 净值多在 0.5~10 元，5~100 不适用）。
- **成交**：T+1 收盘成交（`_long_klines.json` 只有收盘价，无开盘，故以收盘近似）。
- **统一口径（2026-12-10）**：单边成本 5bp、不另计滑点；仓位比例 0%~100%；
  空仓部分按货基 1.40% 年化计息；年化 / 波动 / 夏普按 365 日历日折算。
- **组合层**：最多 `max_pos=15` 只等权（单票 1/15≈6.67% ≤ 10%），逐票独立止损/超时，
  不共用资金池；同一日超出 15 只时按入场 `%b` 从小到大（超跌最强）取前 15。

机械规则输出，非投资建议。
"""
import math
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import data as _data  # noqa: E402

TD = 365.0                       # 2026-12-10 家族统一：年化/波动/夏普按 365 日历日
CASH_ANNUAL = 0.014              # 家族统一：空仓按货基 1.40% 年化计息
CASH_PER_BAR = (1.0 + CASH_ANNUAL) ** (1.0 / TD) - 1.0
# 视频原版（基线）：RSI14 + 10% 止损。保留用于对照与复现，见 research/_optimize.md。
PARAMS_BASE = dict(
    boll_win=20,
    boll_k=2.0,
    pctb_buy=0.10,
    pctb_sell=0.90,
    rsi_win=14,
    rsi_buy=30.0,
    rsi_sell=70.0,
    rsi_gate=True,        # False = 去掉 RSI 门控，只留 %b < 0.1
    stop_pct=0.10,
    stop_on=True,
    timeout=90,
    bh_horizon=60,        # 配对买入持有：同价入场后固定持有 60 根
    max_pos=15,           # 组合最多同时持仓数（单票 1/15≈6.67%）
    list_years=3,         # 上市 ≥ 3 年（日线首日近似）
    fee=0.0005,           # 家族统一单边 5bp（含佣金；2026-12-10）
    stamp=0.0000,         # ETF 无印花税
    slip=0.0,             # 家族统一口径不另计滑点
    exec_lag=1,           # T+1 收盘成交
)
# 推荐口径（2026-12-10 按关键发现优化）：RSI20 + 去掉止损。
# 依据 research/_optimize.md：训练段最优、测试段同向、邻域平滑、回撤与尾部更浅。
PARAMS = dict(PARAMS_BASE, rsi_win=20, stop_on=False)
PARAMS_OPT = PARAMS


# ---------------------------------------------------------------- 指标
def boll(close, win=20, k=2.0):
    s = pd.Series(close).astype("float64")
    mid = s.rolling(win, min_periods=win).mean()
    sd = s.rolling(win, min_periods=win).std(ddof=0)
    return mid - k * sd, mid, mid + k * sd


def rsi(close, win=14):
    s = pd.Series(close).astype("float64")
    delta = s.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    ag = gain.ewm(alpha=1.0 / win, adjust=False, min_periods=win).mean()
    al = loss.ewm(alpha=1.0 / win, adjust=False, min_periods=win).mean()
    both0 = (ag == 0) & (al == 0)
    rs = ag / al.replace(0.0, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out = out.where(~(ag > 0) | (al != 0), 100.0)
    out = out.mask(both0, 50.0)
    return out


def indicators(close, p=None):
    p = dict(PARAMS, **(p or {}))
    s = pd.Series(close).astype("float64")
    lo, mid, hi = boll(s, p["boll_win"], p["boll_k"])
    pctb = (s - lo) / (hi - lo + 1e-8)
    r = rsi(s, p["rsi_win"])
    buy = (pctb < p["pctb_buy"])
    if p["rsi_gate"]:
        buy &= (r < p["rsi_buy"])
    sell = (pctb > p["pctb_sell"]) | (r > p["rsi_sell"])
    return pd.DataFrame(dict(close=s, pctb=pctb, rsi=r, buy=buy, sell=sell), index=s.index)


# ---------------------------------------------------------------- 逐票模拟
def simulate_one(code, close, p=None, start=None, end=None):
    """单票逐笔模拟 -> list[dict]（T+1 收盘成交；含净收益与配对买入持有）。"""
    p = dict(PARAMS, **(p or {}))
    s = close.astype("float64").dropna()
    ind = indicators(s, p)
    dates = s.index
    c = s.to_numpy(dtype="float64")
    n = len(s)
    warm = max(p["boll_win"], p["rsi_win"]) + 2
    buy = ind["buy"].to_numpy()
    sell = ind["sell"].to_numpy()
    pctb = ind["pctb"].to_numpy()
    first = dates[0]
    list_ok = first + pd.DateOffset(years=p["list_years"])
    trades = []
    pos = False
    ei = esig = -1
    ep = eraw = 0.0
    e_pctb = np.nan
    highest = 0.0

    for t in range(warm, n - 1):
        dt = dates[t]
        if dt < list_ok:
            continue
        if start is not None and dt < pd.Timestamp(start):
            continue
        if end is not None and dt > pd.Timestamp(end):
            break
        if not pos:
            if bool(buy[t]):
                j = t + 1 if p["exec_lag"] else t
                eraw = float(c[j]); ei = j; esig = t
                ep = eraw * (1.0 + p["slip"]) * (1.0 + p["fee"])
                e_pctb = float(pctb[t]); highest = eraw; pos = True
        else:
            held = t - ei
            highest = max(highest, float(c[t]))
            why = None
            if bool(sell[t]):
                why = "signal"
            if p["stop_on"] and float(c[t]) <= ep * (1.0 - p["stop_pct"]):
                why = "stop"
            if held >= p["timeout"]:
                why = "timeout"
            if why is None:
                continue
            j = t + 1 if p["exec_lag"] else t
            if j >= n:
                break
            xraw = float(c[j]); xi = j
            xp = xraw * (1.0 - p["slip"]) * (1.0 - p["fee"] - p["stamp"])
            ret = xp / ep - 1.0
            bj = min(ei + int(p["bh_horizon"]), n - 1)
            bhp = float(c[bj]) * (1.0 - p["slip"]) * (1.0 - p["fee"] - p["stamp"])
            trades.append(dict(
                code=code, theme=_data.META[code]["theme"], name=_data.META[code]["name"],
                sig_date=str(dates[esig].date()), entry_date=str(dates[ei].date()),
                exit_date=str(dates[xi].date()), exit_reason=why, hold=held,
                entry_px=round(ep, 4), exit_px=round(xp, 4),
                ret=round(ret, 6), bh=round(bhp / ep - 1.0, 6),
                excess=round(ret - (bhp / ep - 1.0), 6),
                entry_pctb=round(e_pctb, 4), max_fav=round(highest / eraw - 1.0, 6),
            ))
            pos = False
    return trades


def latest_state(code, close, p=None):
    """跑到最新一根，返回当前持仓状态与「今日动作」（信号 T+1 成交）。

    动作枚举固定为 买入 / 卖出 / 持有 / 空仓，避免下游汇总归到 none。
    """
    p = dict(PARAMS, **(p or {}))
    s = close.astype("float64").dropna()
    ind = indicators(s, p)
    dates = s.index
    c = s.to_numpy(dtype="float64")
    n = len(s)
    warm = max(p["boll_win"], p["rsi_win"]) + 2
    empty = dict(state="flat", action="空仓", pctb=None, rsi=None, hold_days=0,
                 entry_date="", entry_px=None, ret_since_entry=None)
    if n < warm + 1:
        return empty
    buy = ind["buy"].to_numpy()
    sell = ind["sell"].to_numpy()
    pctb = ind["pctb"].to_numpy()
    rsi = ind["rsi"].to_numpy()
    list_ok = dates[0] + pd.DateOffset(years=p["list_years"])

    pos, ei, ep = False, -1, 0.0
    for t in range(warm, n - 1):
        if dates[t] < list_ok:
            continue
        if not pos:
            if buy[t]:
                j = t + 1
                ep = float(c[j]) * (1.0 + p["slip"]) * (1.0 + p["fee"])
                ei, pos = j, True
        else:
            held = t - ei
            why = bool(sell[t])
            if p["stop_on"] and float(c[t]) <= ep * (1.0 - p["stop_pct"]):
                why = True
            if held >= p["timeout"]:
                why = True
            if why:
                pos = False

    t = n - 1
    last = dict(state=("hold" if pos else "flat"),
                pctb=round(float(pctb[t]), 4), rsi=round(float(rsi[t]), 2),
                hold_days=0, entry_date="", entry_px=None, ret_since_entry=None)
    if pos:
        held = t - ei
        exit_now = bool(sell[t])
        if p["stop_on"] and float(c[t]) <= ep * (1.0 - p["stop_pct"]):
            exit_now = True
        if held >= p["timeout"]:
            exit_now = True
        last.update(action=("卖出" if exit_now else "持有"), hold_days=int(held),
                    entry_date=str(dates[ei].date()), entry_px=round(ep, 4),
                    ret_since_entry=round(float(c[t] / ep - 1.0), 6))
    else:
        last["action"] = "买入" if (buy[t] and dates[t] >= list_ok) else "空仓"
    return last


def simulate(data, p=None, start=None, end=None, verbose=False):
    """全池逐票 -> (trades, 组合 NAV)。最多 max_pos 只等权，逐票独立，空仓零收益。"""
    p = dict(PARAMS, **(p or {}))
    codes = [k for k in data if not k.startswith("_")]
    all_trades, daily = [], {}
    seq = 0
    for code in codes:
        s = data[code].astype("float64").dropna()
        for tr in simulate_one(code, s, p, start, end):
            tr["seq"] = seq
            seq += 1
            all_trades.append(tr)
        daily[code] = (s.index, np.zeros(len(s), dtype="float64"))
    if not all_trades:
        return all_trades, pd.Series(dtype="float64")

    for tr in all_trades:
        code = tr["code"]
        idx, arr = daily[code]
        ei = idx.get_loc(pd.Timestamp(tr["entry_date"]))
        xi = idx.get_loc(pd.Timestamp(tr["exit_date"]))
        c = data[code].astype("float64").dropna().to_numpy()
        arr[ei] = c[ei] / tr["entry_px"] - 1.0
        if xi > ei:
            arr[ei + 1:xi] = c[ei + 1:xi] / c[ei:xi - 1] - 1.0
            arr[xi] = tr["exit_px"] / c[xi - 1] - 1.0
        else:
            arr[xi] = tr["exit_px"] / tr["entry_px"] - 1.0

    timeline = sorted({pd.Timestamp(x) for k in codes for x in data[k].index if
                       (start is None or x >= pd.Timestamp(start)) and
                       (end is None or x <= pd.Timestamp(end))})
    w = 1.0 / float(p["max_pos"])
    starts, ends = {}, {}
    for tr in all_trades:
        starts.setdefault(pd.Timestamp(tr["entry_date"]), []).append(tr)
        ends.setdefault(pd.Timestamp(tr["exit_date"]), []).append(tr)
    active = {}
    port_r = []
    for dt in timeline:
        for tr in starts.get(dt, []):
            active[tr["seq"]] = tr
        picks = sorted(active.values(), key=lambda x: (x["entry_pctb"], x["seq"]))[:p["max_pos"]]
        acc = 0.0
        for tr in picks:
            idx, arr = daily[tr["code"]]
            if dt in idx:
                acc += arr[idx.get_loc(dt)] * w
        acc += (1.0 - len(picks) * w) * CASH_PER_BAR   # 未投入部分按货基计息
        port_r.append((dt, acc))
        for tr in ends.get(dt, []):
            active.pop(tr["seq"], None)

    nav = pd.Series([1.0], index=[timeline[0] - pd.Timedelta(days=1)])
    for dt, r in port_r:
        nav.loc[dt] = nav.iloc[-1] * (1.0 + r)
    nav.name = "v22"
    if verbose:
        print(f"  trades={len(all_trades)} days={len(timeline)} nav={nav.iloc[-1]:.3f}")
    return all_trades, nav


# ---------------------------------------------------------------- 指标
def perf(nav, td=TD):
    if nav is None or len(nav) < 2:
        return dict(ann=0.0, vol=0.0, mdd=0.0, sharpe=0.0, calmar=0.0, cum=0.0, years=0.0)
    s = nav.dropna().astype("float64")
    years = max((s.index[-1] - s.index[0]).days / TD, 1e-9)
    cum = float(s.iloc[-1] / s.iloc[0] - 1.0)
    ann = float((1.0 + cum) ** (1.0 / years) - 1.0) if cum > -1 else -1.0
    r = s.pct_change().dropna()
    vol = float(r.std(ddof=1) * math.sqrt(td)) if len(r) > 1 else 0.0
    sharpe = float(r.mean() * td / vol) if vol > 1e-12 else 0.0
    mdd = float((s / s.cummax() - 1.0).min())
    calmar = float(ann / abs(mdd)) if mdd < -1e-12 else 0.0
    return dict(ann=ann, vol=vol, mdd=mdd, sharpe=sharpe, calmar=calmar, cum=cum, years=years)


def trade_stats(trades):
    if not trades:
        return dict(n=0, win=0.0, med=0.0, pair_win=0.0, excess=0.0, avg=0.0)
    r = np.array([t["ret"] for t in trades], dtype="float64")
    e = np.array([t["excess"] for t in trades], dtype="float64")
    return dict(n=len(trades), win=float((r > 0).mean()), med=float(np.median(r)),
                pair_win=float((e > 0).mean()), excess=float(np.median(e)), avg=float(r.mean()))
