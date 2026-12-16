# -*- coding: utf-8 -*-
"""波动资产 · V7 变种：**自适应波动 + 金叉**（全七腿）。

两条规则，各自独立、都作用在「该腿目标带内的仓位比例」上：

1. **自适应波动层（每周末调仓）**：`目标 = min(1, TV(ER) / vol20)`。
   TV 随 ER(20) 滞回按腿切两档（`_adaptive_vol.TV_BY_LEG`）；
   目标相对当前仓位变动 < 10pp 不动手（死区）。
2. **日频离场 / 金叉**：MA50 < MA200（死叉）→ 次日清仓；重新金叉 → 回到最近一次周末目标。
   离场只减不加。

信号价 = 各腿真实指数收盘，每周最后一个交易日看盘、次交易日成交；
空仓按货基计息，单边成本 0.1%。机械规则输出，非投资建议。
"""
import math
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_VL = os.path.dirname(_HERE)
_ROOT = os.path.dirname(_VL)
for _p in (_HERE, _VL, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _adaptive_vol as av  # noqa: E402
import data as vdata      # noqa: E402
import engine             # noqa: E402
import rule               # noqa: E402


LABEL = "V7 自适应波动+金叉"

# ---------------------------------------------------------------- 1. 参数（唯一权威源）
POOL = tuple(rule.LEG_ORDER)
FREQ = "week"                   # 波动层看盘频率："week" 每周末 / "month" 月末 / "day" 每日
VOL_LAYER_ON = True             # 自适应波动层总开关（关掉 = 只剩日频离场）
VOL_ADAPTIVE = True             # True = ER(20) 滞回切逐腿两档；False = 固定 TV
TV = None                       # None = 自适应逐腿 TV_BY_LEG；>0 = 固定 TV；0/False = 关闭
TV_LOW = None                   # 自适应震荡档覆盖（None = 用 `_adaptive_vol.TV_BY_LEG`）
VOL_WIN = 20                    # realized vol 窗口（年化 = std(r, N) × sqrt(252)）
VOL_DEAD = 0.10                 # 波动层死区：目标变动 < 10pp 不调仓
CAP = 1.0                       # 波动层上限（禁止杠杆）
EXIT_ON = True                  # 日频离场总开关
EXIT_FAST = 50                  # 离场快线
EXIT_SLOW = 200                 # 离场慢线
COST = 0.001                    # 单边成本 0.1%
CASH_ANNUAL = rule.CASH_ANNUAL
CASH_DAILY = (1.0 + CASH_ANNUAL) ** (1.0 / 252) - 1.0

W = {k: 1.0 / len(POOL) for k in POOL}     # 组合层：全七腿等权


def params(**kw):
    """参数打包：回测 / 敏感性扫描用 `**{...}` 覆盖。"""
    p = dict(POOL=POOL, FREQ=FREQ, VOL_LAYER_ON=VOL_LAYER_ON, VOL_ADAPTIVE=VOL_ADAPTIVE,
             TV=TV, TV_LOW=TV_LOW, VOL_WIN=VOL_WIN, VOL_DEAD=VOL_DEAD, CAP=CAP,
             EXIT_ON=EXIT_ON, EXIT_FAST=EXIT_FAST, EXIT_SLOW=EXIT_SLOW,
             COST=COST, CASH_ANNUAL=CASH_ANNUAL)
    p.update(kw)
    return p


def load_nav(leg):
    """该腿价格序列：真实指数收盘（黄金 518880）。"""
    return vdata.series_for_leg(leg).dropna()


def load_signal(leg):
    """信号价与回测价格同源：真实指数收盘。"""
    return vdata.series_for_leg(leg).dropna()


# ---------------------------------------------------------------- 2. 波动层
def vol_series(sig, p=None):
    """年化已实现波动率 = std(r, N, ddof=1) × sqrt(252)。"""
    p = p or params()
    n = int(p["VOL_WIN"])
    return sig.pct_change().rolling(n, min_periods=n).std(ddof=1) * math.sqrt(252.0)


def target_vol(sig, leg, p=None):
    """该腿的 TV 序列（逐日）；波动层关闭时返回 None。

    默认（TV=None）：按腿取 `_adaptive_vol.TV_BY_LEG` 并随 ER(20) 滞回切换；
    显式 TV>0：固定 TV；TV=0 或 VOL_LAYER_ON=False（或环境变量 XALPHA_VOL_LAYER_OFF=1）：关闭。
    """
    p = p or params()
    if not av.layer_on(bool(p.get("VOL_LAYER_ON", VOL_LAYER_ON))):
        return None
    tv = p.get("TV")
    if tv is not None and float(tv or 0.0) <= 0.0:
        return None
    if tv is not None:
        return av.tv_series(sig, adaptive=False, tv=float(tv))
    low = p.get("TV_LOW")
    return av.tv_series(sig, leg=leg, adaptive=bool(p.get("VOL_ADAPTIVE", VOL_ADAPTIVE)),
                        tv_low=(None if low is None else float(low)))


def vol_scale(vol, p=None, tv=None):
    """波动层系数 `min(CAP, TV / vol)`，下限 0；波动层关闭或 vol 缺失时返回 1。"""
    p = p or params()
    if not av.layer_on(bool(p.get("VOL_LAYER_ON", VOL_LAYER_ON))):
        return 1.0
    if tv is None:
        tv = p.get("TV")
        if tv is None:
            tv = av.TV
    tv = float(tv or 0.0)
    if tv < 0.0 or vol is None or not np.isfinite(vol) or vol <= 0:
        return 1.0
    if tv == 0.0:
        return 0.0
    return float(min(float(p["CAP"]), max(0.0, tv / float(vol))))


def month_ends(idx):
    """每月最后一个交易日；样本末根只有确实落在月末（下一交易日跨月）才计入。"""
    idx = pd.DatetimeIndex(idx)
    out = [idx[i] for i in range(len(idx) - 1)
           if (idx[i].year, idx[i].month) != (idx[i + 1].year, idx[i + 1].month)]
    if len(idx):
        last = idx[-1]
        nxt = last + pd.offsets.BDay(1)
        if (nxt.year, nxt.month) != (last.year, last.month):
            out.append(last)
    return out


def week_ends(idx):
    """每周最后一个交易日（ISO 周）；样本末根只有确实落在周末（下一交易日跨周）才计入。"""
    idx = pd.DatetimeIndex(idx)
    iso = idx.isocalendar()
    keys = list(zip(iso["year"].to_numpy(), iso["week"].to_numpy()))
    out = [idx[i] for i in range(len(idx) - 1) if keys[i] != keys[i + 1]]
    if len(idx):
        last = idx[-1]
        nxt = last + pd.offsets.BDay(1)
        if (nxt.isocalendar()[0], nxt.isocalendar()[1]) != (
                last.isocalendar()[0], last.isocalendar()[1]):
            out.append(last)
    return out


def review_dates(idx, freq):
    """看盘决策日集合：week = 每周最后交易日；month = 月末；day = 每个交易日。"""
    if freq == "week":
        return week_ends(idx)
    if freq == "month":
        return month_ends(idx)
    if freq == "day":
        return list(pd.DatetimeIndex(idx))
    raise ValueError(f"未知看盘频率: {freq!r}（可选 week / month / day）")


def decisions(leg, **kw):
    """看盘决策：-> [{date, close, vol, tv, scale, target}]。

    `target = min(1, TV / vol20)`；相邻两次目标变动 < `VOL_DEAD` 时维持上一次目标。
    默认每周末（`FREQ="week"`）收盘定、次一交易日成交。
    """
    p = params(**kw)
    sig = load_signal(leg)
    tvs = target_vol(sig, leg, p)
    vol = vol_series(sig, p) if tvs is not None else None
    dead = float(p["VOL_DEAD"] or 0.0)
    hold = 1.0
    out = []
    for d in review_dates(sig.index, str(p["FREQ"])):
        close = float(sig.loc[d])
        v = float(vol.loc[d]) if vol is not None and d in vol.index else None
        tv_d = float(tvs.loc[d]) if tvs is not None and d in tvs.index else 0.0
        scale = vol_scale(v, p, tv=tv_d)
        tgt = scale
        if dead > 0.0 and vol is not None and abs(tgt - hold) < dead:
            tgt = hold
        hold = tgt
        out.append(dict(date=d, close=close, vol=v, tv=tv_d, scale=scale, target=tgt))
    return out


def state_series(nav_index, dec):
    """把看盘目标映射到净值日历：**决策日次一根净值日生效**，其余时间保持。"""
    idx = pd.DatetimeIndex(nav_index)
    vals = {}
    for x in dec:
        pos = int(idx.searchsorted(x["date"], side="right"))
        if pos < len(idx):
            vals[idx[pos]] = x["target"]
    s = pd.Series(vals, dtype="float64").sort_index().reindex(idx).ffill()
    return s.fillna(1.0)


def exit_mask(nav_index, sig, p=None):
    """日频离场掩码：MA50 > MA200 → True（可持有），否则 False（次日清仓）。"""
    p = p or params()
    if not bool(p.get("EXIT_ON", EXIT_ON)):
        return None
    f = sig.rolling(int(p["EXIT_FAST"]), min_periods=int(p["EXIT_FAST"])).mean()
    s = sig.rolling(int(p["EXIT_SLOW"]), min_periods=int(p["EXIT_SLOW"])).mean()
    ok = f > s
    ok[s.isna()] = True
    m = ok.reindex(pd.DatetimeIndex(nav_index)).ffill().fillna(True)
    return m.shift(1, fill_value=True)


def build(leg, **kw):
    """-> (nav, state, dec)。state 对齐到净值日历，已叠加日频离场。"""
    p = params(**kw)
    nav = load_nav(leg)
    sig = load_signal(leg)
    dec = decisions(leg, **kw)
    st = state_series(nav.index, dec)
    m = exit_mask(nav.index, sig, p)
    if m is not None:
        st = st.where(m, 0.0)
    return nav, st.astype(float), dec


# ---------------------------------------------------------------- 3. 回测
def run_leg(state, nav, cost=None, cash=None):
    """单腿净值（起点 = 1）。`state[t]` 是 t 日收盘成交后仓位，只赚 t+1 日收益。"""
    c = COST if cost is None else float(cost)
    rf = CASH_ANNUAL if cash is None else float(cash)
    cash_d = (1.0 + rf) ** (1.0 / 252) - 1.0
    ret = nav.pct_change().fillna(0.0)
    hold = state.astype(float).shift(1)
    if len(hold):
        hold.iloc[0] = float(state.iloc[0])
    d = state.astype(float).diff().fillna(0.0).abs()
    r = hold * ret + (1.0 - hold) * cash_d - d * c
    return (1.0 + r).cumprod()


def level_name(x):
    """仓位 -> 百分比文本。"""
    return f"{float(x):.0%}"


def actions(state, eps=1e-9):
    """把仓位序列折成调仓动作（成交日 = 决策日的次一交易日）。"""
    s = state.astype(float).to_numpy()
    idx = state.index
    out, prev = [], 0
    for i in range(1, len(s)):
        if abs(s[i] - s[i - 1]) > eps:
            out.append(dict(date=idx[i], frm=float(s[i - 1]), to=float(s[i]),
                            kind="buy" if s[i] > s[i - 1] else "sell", gap=i - prev))
            prev = i
    return out


def exposure(state):
    """平均仓位（0–1）。"""
    return float(state.astype(float).mean()) if len(state) else 0.0


def turnover(state):
    """累计换手（倍本金）= Σ|Δ仓位|。"""
    return float(state.astype(float).diff().fillna(0.0).abs().sum())


def n_trades(state):
    """调仓次数（每次仓位变化计 1 次）。"""
    return int((state.astype(float).diff().fillna(0.0).abs() > 1e-12).sum())


def portfolio(navs, states, weight=None, cost=None, cash=None):
    """组合净值（默认全池等权）。逐日线性加权 + 各腿成本。"""
    weight = weight or W
    cols = list(navs)
    idx = navs[cols[0]].index
    c = COST if cost is None else float(cost)
    rf = CASH_ANNUAL if cash is None else float(cash)
    cash_d = (1.0 + rf) ** (1.0 / 252) - 1.0
    rets = {k: navs[k].pct_change().fillna(0.0) for k in cols}
    sts = {k: states[k].astype(float).reindex(idx).ffill() for k in cols}
    eff = {k: sts[k].shift(1) for k in cols}
    for k in cols:
        if len(eff[k]):
            eff[k].iloc[0] = float(sts[k].iloc[0])
    nav, out, inv = 1.0, [], []
    for i, _d in enumerate(idx):
        r, e_sum = 0.0, 0.0
        for k in cols:
            e = float(eff[k].iloc[i])
            w = float(weight.get(k, 0.0))
            r += w * (e * float(rets[k].iloc[i]) + (1.0 - e) * cash_d)
            e_sum += w * e
            if i > 0:
                r -= w * abs(float(sts[k].iloc[i]) - float(sts[k].iloc[i - 1])) * c
        nav *= (1.0 + r)
        out.append(nav)
        inv.append(e_sum)
    return pd.Series(out, index=idx, name="nav"), float(np.mean(inv))


def perf(nav):
    """绩效指标（复用 engine.metrics：年化 / 波动 / 最大回撤 / 夏普）。"""
    return engine.metrics(nav)


def calmar(nav, mdd=None):
    """年化 / |最大回撤|。"""
    m = engine.metrics(nav)
    d = m["mdd"] if mdd is None else mdd
    return m["ann"] / abs(d) if d else float("nan")


def mdd_sampled(nav, freq="ME"):
    """月末采样最大回撤。"""
    me = nav.resample(freq).last().dropna()
    if not len(me):
        return float("nan")
    return float((me / me.cummax() - 1.0).min())


def yearly(nav):
    """按自然年切分的年度收益。"""
    out, seg = {}, {}
    vals = nav.to_numpy(dtype=float)
    for i, d in enumerate(nav.index):
        y = str(d.year)
        st = 1.0 if i == 0 else vals[i - 1]
        if y not in seg:
            seg[y] = [st, vals[i]]
        seg[y][1] = vals[i]
    for y, (a, b) in seg.items():
        out[y] = b / a - 1.0
    return out


def window_nav(nav, start, end):
    """按日期窗口切片。"""
    return nav.loc[(nav.index >= pd.Timestamp(start)) & (nav.index <= pd.Timestamp(end))]


def fmt_pct(x, nd=2):
    return "—" if x is None else f"{x * 100:+.{nd}f}%"


def _self_check():
    """快速自检：净值区间、仓位范围、离场只减不加。"""
    p = params()
    on = av.layer_on(bool(p["VOL_LAYER_ON"]))
    for leg in POOL:
        nav, st, dec = build(leg)
        _, st_off, _ = build(leg, EXIT_ON=False)
        assert float(st.max()) <= 1.0 + 1e-12 and float(st.min()) >= -1e-12, (leg, st.min(), st.max())
        assert float((st - st_off).max()) <= 1e-12, (leg, "日频离场只应减仓")
        print(f"{leg} {rule.LEGS[leg]['name']}: 净值 {nav.index[0].date()}~{nav.index[-1].date()} "
              f"n={len(nav)} · 当前仓位 {st.iloc[-1]:.0%} · 目标仓位 {dec[-1]['target']:.0%} · "
              f"决策 {len(dec)} 条 · 末次 {dec[-1]['date'].date()}")
    print(f"池 {len(POOL)} 腿 · 看盘 {FREQ} · 单边成本 {COST:.1%} · "
          + (f"自适应波动层 ER20/TV_BY_LEG（开）· vol{VOL_WIN} · 死区 {VOL_DEAD:.0%}"
             if on else "波动层关闭")
          + f" · 日频离场 MA{EXIT_FAST}/MA{EXIT_SLOW}（{'开' if EXIT_ON else '关'}）")


if __name__ == "__main__":
    _self_check()
