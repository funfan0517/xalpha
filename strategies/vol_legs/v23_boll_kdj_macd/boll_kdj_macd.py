# -*- coding: utf-8 -*-
"""波动资产 · V23 变种：BOLL + KDJ + MACD「黄金三角」（七腿逐腿 0/1 择时）。

来源：`strategies/tech_indicators/v4_boll_kdj_macd/`（2026-12-11 按用户要求复制到本家族成为 v23），
**规则本体与参数一字未改**（buy/sell 四条共振条件见 `target_series`），只把标的从
「54 只场内 ETF」换成 vol_legs 的七腿（`rule.LEG_ORDER`），指标改成在真实指数收盘上现算
（`_gen_indicators.py` 的 `macd_series` / `kdj_series` / `boll_series`，与源策略读的
`_indicators_hist.json` 同源同口径）。

## 规则（2026-12-11 定稿）

| 环节 | 条件 |
|---|---|
| 买入（四条同时成立） | ① MACD：`DIF>0` 且红柱近 2 日放大（`HIST[t]>0` 且 `HIST[t]>HIST[t-2]`）；② BOLL：近 10 日曾回踩中轨、今收重新站上中轨、中轨 5 日上行；③ KDJ：近 5 日出现过 K 上穿 D；④ 量能：近 3 日至少一天成交量 ≥ 前 5 日均量 × 1.2 |
| 卖出（二选一） | `DIF<0`（MACD 转水下）**或** 收盘跌破 BOLL 中轨 |
| 仓位 | 0 / 1（多头 / 空仓），不加杠杆 |

## 口径（与 v22 / v14~v20 同尺）

- 信号 / 回测价格 = 该腿真实指数收盘（`_idxcache.frame(leg)`；黄金 = 场内 `518880` 实物 ETF）；
- 量能 = 同源成交量（美股/港股为指数成交量，黄金为 ETF 自身量 —— 代理口径）；
- `t` 日收盘决策 → `t+1` 起承担收益（`state = target.shift(1)`）；
- 单边成本 10bp、空仓按货基 1.40% 计息；预热 300 根；
- **仓位 = 0/1 信号 × 自适应波动层**（`VOL_LAYER_ON` 默认开）：实际仓位 `min(1, TV(ER)/σ20年化)`，
  TV 按腿取 `_adaptive_vol.TV_BY_LEG` 随 ER(20) 滞回切换 + 5pp/5 日死区；关掉即纯 0/1；
- 七腿各算各的，组合层不存在「一个仓位」。

> 源策略原口径是 5bp / 365 日历日 / WARMUP=60；本副本按家族同尺改为 10bp / 252 / 300，
> 规则本身不变。产物不可与源策略数字逐位对账。
> 机械规则输出，非投资建议。
"""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # v23_boll_kdj_macd
_VL = os.path.dirname(_HERE)                                # strategies/vol_legs
_ROOT = os.path.dirname(os.path.dirname(_VL))               # 仓库根
for _p in (_HERE, _VL, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _adaptive_vol as av   # noqa: E402  自适应波动层（全族共用）
import _idxcache as idx      # noqa: E402  七腿信号价的唯一数据层（OHLCV）
import engine               # noqa: E402  绩效指标
import rule                 # noqa: E402  七腿标的表

_spec = importlib.util.spec_from_file_location(
    "_gen_indicators_v23", os.path.join(_ROOT, "_gen_indicators.py"))
gi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gi)

LABEL = "V23 七腿 · BOLL+KDJ+MACD 黄金三角（四重共振买入 / DIF 破轴或跌破中轨卖出）"
POOL = tuple(rule.LEG_ORDER)

# ---------------------------------------------------------------- 参数（唯一权威源，与 v4 一致）
VOL_MULT = 1.2                      # 近 3 日至少一天量 ≥ 前 5 日均量 × 1.2
VOL_N = 5
VOL_CONFIRM_N = 3
KDJ_CONFIRM_N = 5                   # 近 5 日出现 K 上穿 D
HIST_N = 2                          # 红柱近 2 日放大：HIST[t] > HIST[t-2]
TOUCH_N = 10                        # 近 10 日曾回踩中轨
MID_TREND_N = 5                     # 中轨 5 日上行

WARMUP = 300
COST = 0.0010                       # 单边成本（家族研究同尺 10bp）
CASH_ANNUAL = rule.CASH_ANNUAL      # 空仓计息 1.40%
# 自适应波动层（2026-12-17 叠加，默认开；研究排名脚本用 XALPHA_VOL_LAYER_OFF=1 关层）
VOL_LAYER_ON = True
TV_WIN, TV_DEAD, TV_GAP = 20, 0.05, 5

BUY_DESC = (f"DIF>0 且红柱近{HIST_N}日放大(HIST[t]>0 且 HIST[t]>HIST[t-{HIST_N}])；"
            f"BOLL 近{TOUCH_N}日曾回踩中轨、今收重新站上中轨、中轨{MID_TREND_N}日上行；"
            f"KDJ 近{KDJ_CONFIRM_N}日 K上穿D；"
            f"近{VOL_CONFIRM_N}日至少一天量≥前{VOL_N}日均量×{VOL_MULT:g}")
SELL_DESC = "DIF<0（MACD 转到水下）或 收盘跌破 BOLL 中轨（二选一）"

BUY_ALL = ("macd", "boll", "kdj", "vol")     # 默认四条全开（= 源策略原口径）
SELL_MODES = ("or", "dif", "mid", "and", "none")


def params(**kw):
    """参数打包：消融/扫描用 `**{...}` 覆盖，不改模块常量。

    `BUY` = 参与买入的条件键元组（`macd`/`boll`/`kdj`/`vol`），默认四条全开；
    传 `()` 表示永不买入（空仓下界对照）。`SELL_MODE` 取 `or`/`dif`/`mid`/`and`/`none`，
    默认 `or` = 源策略的「DIF<0 或跌破中轨」。
    """
    p = dict(VOL_MULT=VOL_MULT, VOL_N=VOL_N, VOL_CONFIRM_N=VOL_CONFIRM_N,
             KDJ_CONFIRM_N=KDJ_CONFIRM_N, HIST_N=HIST_N, TOUCH_N=TOUCH_N,
             MID_TREND_N=MID_TREND_N, WARMUP=WARMUP, COST=COST,
             CASH_ANNUAL=CASH_ANNUAL, BUY=BUY_ALL, SELL_MODE="or")
    p.update(kw)
    if p["SELL_MODE"] not in SELL_MODES:
        raise ValueError(f"SELL_MODE 必须是 {SELL_MODES} 之一，收到 {p['SELL_MODE']!r}")
    return p


def describe(p=None):
    """规则一句话（报告 / 消融共用）。"""
    p = p or params()
    parts = {"macd": "MACD DIF>0+红柱放大", "boll": "BOLL 回踩中轨站稳+中轨上行",
             "kdj": "KDJ 近5日金叉", "vol": "近3日放量≥1.2×前5均量"}
    buy = " + ".join(parts[k] for k in p["BUY"]) if p["BUY"] else "永不买入"
    sell = {"or": "DIF<0 或跌破中轨", "dif": "仅 DIF<0", "mid": "仅跌破中轨",
            "and": "DIF<0 且跌破中轨", "none": "不设卖出（买入后一直持有）"}[p["SELL_MODE"]]
    return buy, sell


# ---------------------------------------------------------------- 数据与指标
def frame(leg):
    """该腿 OHLCV（真实指数 / 黄金 518880 实物 ETF）。"""
    return idx.frame(leg)


def price(leg):
    return frame(leg)["close"].astype("float64").dropna()


def panel(leg, p=None):
    """指标面板：close / dif / dea / hist / k / d / mid / vma5。"""
    p = p or params()
    df = frame(leg)
    close = df["close"].astype("float64")
    dif, dea, hist = gi.macd_series(close)
    k, d, _j = gi.kdj_series(close)
    _up, mid, _lo = gi.boll_series(close)
    vol = df["volume"].astype("float64") if "volume" in df.columns else pd.Series(
        np.nan, index=close.index)
    return pd.DataFrame({"close": close, "dif": dif, "dea": dea, "hist": hist,
                         "k": k, "d": d, "mid": mid,
                         "vma5": vol.rolling(int(p["VOL_N"]), min_periods=int(p["VOL_N"])).mean(),
                         "volume": vol}).sort_index()


def buy_flags(pan, p=None):
    """买入四条件逐日布尔表（macd / boll / kdj / vol）；回测与硬断言共用。"""
    p = p or params()
    close = pan["close"].to_numpy(dtype=float)
    dif = pan["dif"].to_numpy(dtype=float)
    hist = pan["hist"].to_numpy(dtype=float)
    k = pan["k"].to_numpy(dtype=float)
    d = pan["d"].to_numpy(dtype=float)
    mid = pan["mid"].to_numpy(dtype=float)
    vol = pan["volume"].to_numpy(dtype=float)
    vol_ref = pan["vma5"].to_numpy(dtype=float)

    hist_n = int(p["HIST_N"])
    touch_n = int(p["TOUCH_N"])
    mid_trend_n = int(p["MID_TREND_N"])

    vol_hot = pd.Series(np.where(vol_ref > 0, vol >= p["VOL_MULT"] * vol_ref, False),
                        index=pan.index).rolling(
        int(p["VOL_CONFIRM_N"]), min_periods=1).max().to_numpy() > 0
    kdj_cross = pd.Series((k > d) & (np.r_[np.nan, k[:-1]] <= np.r_[np.nan, d[:-1]]),
                          index=pan.index).rolling(
        int(p["KDJ_CONFIRM_N"]), min_periods=1).max().to_numpy() > 0
    touch_mid = pd.Series(close - mid, index=pan.index).rolling(
        touch_n, min_periods=touch_n).min().shift(1).to_numpy() <= 0

    macd = (dif > 0) & (hist > 0)
    macd[hist_n:] &= np.isfinite(hist[:-hist_n]) & (hist[hist_n:] > hist[:-hist_n])
    macd[:hist_n] = False
    boll = (close >= mid) & touch_mid
    boll[mid_trend_n:] &= np.isfinite(mid[:-mid_trend_n]) & (mid[mid_trend_n:] > mid[:-mid_trend_n])
    boll[:mid_trend_n] = False
    return dict(macd=macd, boll=boll, kdj=kdj_cross, vol=vol_hot)


def target_series(leg, p=None):
    """信号日历上的目标仓位（0/1）：逐条复刻 v4::build_variant，无未来函数。"""
    p = p or params()
    pan = panel(leg, p)
    close = pan["close"].to_numpy(dtype=float)
    dif = pan["dif"].to_numpy(dtype=float)
    hist = pan["hist"].to_numpy(dtype=float)
    k = pan["k"].to_numpy(dtype=float)
    d = pan["d"].to_numpy(dtype=float)
    mid = pan["mid"].to_numpy(dtype=float)
    vol = pan["volume"].to_numpy(dtype=float)
    vol_ref = pan["vma5"].to_numpy(dtype=float)
    flags = buy_flags(pan, p)

    hist_n = int(p["HIST_N"])
    touch_n = int(p["TOUCH_N"])
    mid_trend_n = int(p["MID_TREND_N"])

    out = np.zeros(len(pan), dtype=float)
    pos = 0
    for t in range(1, len(pan)):
        need = (dif[t], hist[t], hist[t - hist_n], k[t], d[t], k[t - 1], d[t - 1],
                mid[t], mid[t - mid_trend_n], vol[t], vol_ref[t])
        if t <= touch_n or any(np.isnan(x) for x in need):
            out[t] = pos
            continue

        sell_dif = dif[t] < 0
        sell_mid = close[t] < mid[t]
        mode = p["SELL_MODE"]
        if mode == "or":
            sell = sell_dif or sell_mid
        elif mode == "and":
            sell = sell_dif and sell_mid
        elif mode == "dif":
            sell = sell_dif
        elif mode == "mid":
            sell = sell_mid
        else:  # none
            sell = False
        if pos == 0:
            keys = p.get("BUY", BUY_ALL)
            if keys and all(flags[key][t] for key in keys):
                pos = 1
        elif sell:
            pos = 0
        out[t] = pos
    return pd.Series(out, index=pan.index, dtype="float64")


def state_series(leg, p=None):
    """可交易仓位：`t` 日收盘的决策从 `t+1` 起生效（无前视）。"""
    return target_series(leg, p).shift(1).fillna(0.0)


def vol_cap(px, leg, win=None, dead=None, gap=None, on=None):
    """自适应波动层系数（∈[0,1]；`on=False` 时恒为 1）。

    TV 按腿取 `_adaptive_vol.TV_BY_LEG`、随 ER(20) 滞回切换；系数 =
    `min(1, TV(ER)/σ20年化)`，σ 与 ER 均 `shift(1)` 后才生效（无前视）；
    5pp 幅度 + 5 日时间死区。预热期 σ=NaN → 系数 0（与空仓一致）。
    """
    if not av.layer_on(VOL_LAYER_ON, on):
        return pd.Series(1.0, index=px.index)
    win = TV_WIN if win is None else int(win)
    dead = TV_DEAD if dead is None else float(dead)
    gap = TV_GAP if gap is None else int(gap)
    s = pd.Series(px).astype("float64")
    raw = av.raw_scale(s, leg=leg, adaptive=True, win=win)
    return av.deadzone(raw, dead=dead, gap=gap, init=0.0)


def weight(px, st, leg, on=None):
    """最终可交易仓位 = 0/1 状态 × 自适应波动层（连续 [0,1]）。"""
    return (st.astype(float) * vol_cap(px, leg, on=on).reindex(st.index).fillna(0.0)).clip(0.0, 1.0)


# ---------------------------------------------------------------- 回测
def run_leg(px, st, cost=None, cash=None):
    """单腿净值（起点 = 1）；`st[t]` 是第 t 根的仓位，只能赚 t+1 的收益。"""
    c = COST if cost is None else float(cost)
    rf = CASH_ANNUAL if cash is None else float(cash)
    cash_d = (1.0 + rf) ** (1.0 / 252.0) - 1.0
    hold = st.astype(float).reindex(px.index)
    ret = px.pct_change().fillna(0.0)
    d = hold.diff().fillna(0.0).abs()
    r = hold * ret + (1.0 - hold) * cash_d - d * c
    return (1.0 + r).cumprod()


def perf(nav):
    return engine.metrics(nav)


def build(leg, p=None, vol_on=None):
    """-> (px, st, dec)。px / st 都已从 WARMUP 处起算；`st` 已叠加自适应波动层。

    `vol_on=False`（研究口径 / 硬断言）时退回纯 0/1 状态，与叠加前完全一致。
    """
    p = p or params()
    px = price(leg)
    st_full = state_series(leg, p).reindex(px.index).ffill().fillna(0.0)
    w = int(p["WARMUP"])
    px, st = px.iloc[w:], st_full.iloc[w:]
    st = weight(px, st, leg, on=vol_on)               # 0/1 状态 × 自适应波动层
    return px, st, actions(st)


def actions(st, eps=1e-9):
    s = st.to_numpy(dtype=float)
    idx = st.index
    out, prev = [], 0
    for i in range(1, len(s)):
        if abs(s[i] - s[i - 1]) > eps:
            out.append(dict(date=idx[i], frm=float(s[i - 1]), to=float(s[i]),
                            kind="buy" if s[i] > s[i - 1] else "sell", gap=i - prev))
            prev = i
    return out


def exposure(st):
    return float(st.astype(float).mean()) if len(st) else 0.0


def turnover(st):
    return float(st.astype(float).diff().fillna(0.0).abs().sum())


def n_trades(st):
    return int((st.astype(float).diff().fillna(0.0).abs() > 1e-12).sum())


def fmt_pct(x, nd=2):
    return "—" if x is None else f"{x * 100:+.{nd}f}%"


# ---------------------------------------------------------------- 当前信号
def signal_now(leg, p=None):
    """最新一根的读数（供手跑日报用；本变种不进每日流程）。"""
    p = p or params()
    pan = panel(leg, p)
    tgt = target_series(leg, p)
    st = state_series(leg, p)
    last = pan.index[-1]
    row = pan.iloc[-1]
    prev = pan.iloc[-2]
    golden_5d = bool(((row["k"] > row["d"]) &
                      (pan["k"].shift(1) <= pan["d"].shift(1))).iloc[-5:].any())
    return dict(
        leg=leg, name=rule.LEGS[leg]["name"], band=float(rule.LEGS[leg]["band"]),
        idx_code=rule.LEGS[leg]["idx"], exec_code=rule.LEGS[leg]["exec"],
        exec_name=rule.LEGS[leg]["exec_name"], venue=rule.LEGS[leg]["venue"],
        date=last.date().isoformat(), close=float(row["close"]),
        dif=float(row["dif"]), dea=float(row["dea"]), hist=float(row["hist"]),
        k=float(row["k"]), d=float(row["d"]), mid=float(row["mid"]),
        above_mid=bool(row["close"] >= row["mid"]), golden_5d=golden_5d,
        vol_ratio=(float(row["volume"] / row["vma5"])
                   if np.isfinite(row["vma5"]) and row["vma5"] > 0 else float("nan")),
        target=float(tgt.iloc[-1]), state=float(st.iloc[-1]),
        pending=(float(tgt.iloc[-1]) if abs(float(tgt.iloc[-1]) - float(st.iloc[-1])) > 1e-9
                 else None),
    )


def _self_check():
    print(LABEL)
    print(f"规则：买入 {describe()[0]}；卖出 {describe()[1]}")
    print(f"口径：预热 {WARMUP} 根 · 单边成本 {COST:.2%} · 空仓 {CASH_ANNUAL:.2%}")
    for leg in POOL:
        px, st, dec = build(leg)
        m = perf(run_leg(px, st))
        print(f"  {rule.LEGS[leg]['name']:8s} 样本 {px.index[0].date()}~{px.index[-1].date()}"
              f"（{len(px)} 根）· 当前 {st.iloc[-1]:.0%} · 曝光 {exposure(st):.0%} · "
              f"年化 {fmt_pct(m['ann'])} · 回撤 {fmt_pct(m['mdd'])} · 夏普 {m['sharpe']:.2f} · "
              f"调仓 {len(dec)} 次")


if __name__ == "__main__":
    _self_check()
