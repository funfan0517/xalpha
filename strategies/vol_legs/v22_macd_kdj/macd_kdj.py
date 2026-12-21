# -*- coding: utf-8 -*-
"""波动资产 · V22 变种：MACD + KDJ 波段（七腿逐腿 0/1 择时）。

来源：`strategies/tech_indicators/v2_macd_kdj/`（2026-12-10 按用户要求复制到本家族成为 v22），
**规则本体一字未改**，只把标的从「54 只场内 ETF」换成 vol_legs 的七腿（`rule.LEG_ORDER`），
指标改成在真实指数序列上现算（v2 读的是 `data/market/_indicators_hist.json` 的预计算列，
两者同为 `_gen_indicators.py` 的 `macd_series` / `kdj_series`，口径一致）。

## 规则（v2 的 `dif|0|1|-`，量能过滤按本池证据关闭）

| 环节 | 条件 |
|---|---|
| 环境 | `DIF > 0`（`ENV="both"` 时还要 `DEA > 0`；扫描证明确实更差，只作对照） |
| 入场 | 环境成立 **且** `收盘 > MA20` **且** KDJ 金叉（K 上穿 D） |
| 离场 | `DIF` 跌破 0（破轴即走；`ENV="both"` 时任一线跌破零轴） |
| 持有 | 持仓中「水上死叉」**不动**（视为回调） |
| 仓位 | 0/1 信号 × 自适应波动层（`VOL_LAYER_ON` 默认开）：实际仓位 `min(1, TV(ER)/σ20年化)`，
  TV 按腿取 `_adaptive_vol.TV_BY_LEG` 随 ER(20) 滞回切换 + 5pp/5 日死区；关掉即纯 0/1 |

三个可选过滤：`USE_PULLBACK`（未创 N 日新高，默认**关**：负贡献）、
`USE_MA_SUPPORT`（收盘>MA20，默认**开**）、`VOL_MODE`（`off` / `shrink` 缩量 / `expand` 放量，
默认 **`off`**）——放量在 v2 的 54 只 ETF 上是正贡献，但在本池七腿上是负贡献（中位夏普 0.26 vs 0.48），
2026-12-10 按用户要求去掉。

## 口径（与 v14~v21 同尺）

- 信号 / 回测价格 = 该腿**真实指数**收盘（`_idxcache.frame(leg)`；黄金 = 场内 `518880`），
  指标在**收盘序列**上算（KDJ 的 RSV 也用收盘的 9 日高低，与 v2 同）；
- 量能 = 同源成交量（A股/美股/港股为指数成交量，黄金为 ETF 自身量 —— 代理口径）；
- `t` 日收盘决策 → `t+1` 起承担收益（`state = target.shift(1)`）；
- 单边成本 10bp、空仓按货基 1.40% 计息；预热 300 根（与 `leg_rank_v2/_combo.WARMUP` 同）；
- 七腿各算各的，组合层不存在「一个仓位」。

模拟结果，非投资建议。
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

_HERE = os.path.dirname(os.path.abspath(__file__))          # v22_macd_kdj
_VL = os.path.dirname(_HERE)                                # strategies/vol_legs
_ROOT = os.path.dirname(os.path.dirname(_VL))               # 仓库根（v22/_VL/_ROOT 三段）
for _p in (_HERE, _VL, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _adaptive_vol as av   # noqa: E402  自适应波动层（全族共用）
import _idxcache as idx      # noqa: E402  七腿信号价的唯一数据层（OHLCV）
import engine                # noqa: E402  绩效指标
import rule                  # noqa: E402  七腿标的表

# 指标实现复用仓库级 `_gen_indicators.py`（v2 的 `_indicators_hist.json` 就是它算的），
# 避免两份 KDJ/MACD 各写一遍而口径漂移。
_spec = importlib.util.spec_from_file_location("_gen_indicators_v22",
                                               os.path.join(_ROOT, "_gen_indicators.py"))
gi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gi)

LABEL = "V22 七腿 · MACD+KDJ 波段（DIF>0 + MA20 + 放量 + 金叉）"
POOL = tuple(rule.LEG_ORDER)        # 七腿（标的表 = vol_legs/README.md §2.1）

# ---------------------------------------------------------------- 1. 参数（唯一权威源）
ENV = "dif"             # "dif" = 只看 DIF>0（v2 扫描最优）；"both" = DIF>0 且 DEA>0
USE_PULLBACK = False    # 回踩过滤：未创 PULLBACK_N 日新高（v2 扫描：负贡献）
PULLBACK_N = 10
USE_MA_SUPPORT = True   # 收盘 > MA{SUPPORT_MA}
SUPPORT_MA = 20
VOL_MODE = "off"        # "off" 不筛量能（2026-12-10 按本池证据去掉放量）；"shrink" 缩量 / "expand" 放量
VOL_RATIO = 1.0         # 仅 VOL_MODE="expand" 生效

WARMUP = 300            # 预热根数（与研究同尺）
COST = 0.0010           # 单边成本（研究口径 10bp）
CASH_ANNUAL = rule.CASH_ANNUAL     # 空仓计息 1.40%
LAG = 0                 # 额外滞后根数：0 = v2 口径（按信号日收盘价成交）；1 = 场外 T+1 确认后再持有
# 自适应波动层（2026-12-17 叠加，默认开；研究排名脚本用 XALPHA_VOL_LAYER_OFF=1 关层）
VOL_LAYER_ON = True
TV_WIN, TV_DEAD, TV_GAP = 20, 0.05, 5


def params(**kw):
    """参数打包：敏感性扫描用 `**{...}` 覆盖，不改模块常量。"""
    p = dict(ENV=ENV, USE_PULLBACK=USE_PULLBACK, PULLBACK_N=PULLBACK_N,
             USE_MA_SUPPORT=USE_MA_SUPPORT, SUPPORT_MA=SUPPORT_MA,
             VOL_MODE=VOL_MODE, VOL_RATIO=VOL_RATIO,
             WARMUP=WARMUP, COST=COST, CASH_ANNUAL=CASH_ANNUAL, LAG=LAG)
    p.update(kw)
    return p


def describe(p=None):
    """规则一句话（报告 / 日报共用，避免两处口径打架）。"""
    p = p or params()
    env = "DIF>0 且 DEA>0（双线水上）" if p["ENV"] == "both" else "DIF>0"
    conds = []
    if p["USE_PULLBACK"]:
        conds.append(f"未创{p['PULLBACK_N']}日新高")
    if p["USE_MA_SUPPORT"]:
        conds.append(f"收盘>MA{p['SUPPORT_MA']}")
    if p["VOL_MODE"] == "shrink":
        conds.append("5日均量<20日均量")
    elif p["VOL_MODE"] == "expand":
        conds.append(f"5日均量>{p['VOL_RATIO']:g}×20日均量")
    buy = env + (" 且 " + " 且 ".join(conds) if conds else "") + " 且 KDJ 金叉（K 上穿 D）"
    sell = "任一线跌破零轴" if p["ENV"] == "both" else "DIF 跌破 0"
    return buy, sell + "；水上死叉不动"


# ---------------------------------------------------------------- 2. 数据与指标
def frame(leg):
    """该腿 OHLCV（真实指数 / 黄金 518880 实物 ETF）。"""
    return idx.frame(leg)


def price(leg):
    """该腿收盘价 Series（dropna）。"""
    return frame(leg)["close"].astype("float64").dropna()


def panel(leg, p=None):
    """指标面板：close / dif / dea / k / d / ma / vma5 / vma20。"""
    p = p or params()
    df = frame(leg)
    close = df["close"].astype("float64")
    dif, dea, _hist = gi.macd_series(close)
    k, d, _j = gi.kdj_series(close)
    ma = gi.ma_series(close, int(p["SUPPORT_MA"]))
    vol = df["volume"].astype("float64") if "volume" in df.columns else pd.Series(
        np.nan, index=close.index)
    return pd.DataFrame({"close": close, "dif": dif, "dea": dea, "k": k, "d": d,
                         "ma": ma, "vma5": vol.rolling(5).mean(),
                         "vma20": vol.rolling(20).mean()}).sort_index()


def target_series(leg, p=None):
    """信号日历上的目标仓位（0/1）：`t` 日收盘决策，`t+1` 起承担收益。"""
    p = p or params()
    pan = panel(leg, p)
    c = pan["close"].to_numpy(dtype=float)
    dif = pan["dif"].to_numpy(dtype=float)
    dea = pan["dea"].to_numpy(dtype=float)
    k = pan["k"].to_numpy(dtype=float)
    d = pan["d"].to_numpy(dtype=float)
    ma = pan["ma"].to_numpy(dtype=float)
    v5 = pan["vma5"].to_numpy(dtype=float)
    v20 = pan["vma20"].to_numpy(dtype=float)
    hi = pd.Series(c).rolling(int(p["PULLBACK_N"])).max().to_numpy() if p["USE_PULLBACK"] else None

    out = np.zeros(len(pan), dtype=float)
    pos = 0
    for t in range(1, len(pan)):
        if any(np.isnan(x) for x in (dif[t], dea[t], k[t], d[t], k[t - 1], d[t - 1])):
            out[t] = pos
            continue
        water = dif[t] > 0 and (dea[t] > 0 if p["ENV"] == "both" else True)
        if pos == 0:
            ok = water and k[t] > d[t] and k[t - 1] <= d[t - 1]        # KDJ 金叉
            if ok and p["USE_PULLBACK"]:
                ok = not np.isnan(hi[t]) and c[t] < hi[t]              # 未创新高
            if ok and p["USE_MA_SUPPORT"]:
                ok = not np.isnan(ma[t]) and c[t] > ma[t]
            if ok and p["VOL_MODE"] == "shrink":
                ok = not np.isnan(v20[t]) and v5[t] < v20[t]
            if ok and p["VOL_MODE"] == "expand":
                ok = not np.isnan(v20[t]) and v5[t] > v20[t] * float(p["VOL_RATIO"])
            if ok:
                pos = 1
        elif dif[t] < 0 or (p["ENV"] == "both" and dea[t] < 0):        # 破轴即走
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


# ---------------------------------------------------------------- 3. 回测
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
    lag = int(p.get("LAG", 0))
    if lag:
        st_full = st_full.shift(lag).fillna(0.0)     # 场外 T+1 确认：再多滞后一根
    w = int(p["WARMUP"])
    px, st = px.iloc[w:], st_full.iloc[w:]
    st = weight(px, st, leg, on=vol_on)               # 0/1 状态 × 自适应波动层
    return px, st, actions(st)


def actions(st, eps=1e-9):
    """把 0/1 仓位序列折成调仓动作。"""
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


def yearly(nav):
    """按自然年切分的年度收益（首尾为不完整年度）。"""
    out, seg = {}, {}
    vals = nav.to_numpy(dtype=float)
    for i, d in enumerate(nav.index):
        y = str(d.year)
        st = 1.0 if i == 0 else vals[i - 1]
        seg.setdefault(y, [st, vals[i]])
        seg[y][1] = vals[i]
    return {y: b / a - 1.0 for y, (a, b) in seg.items()}


def fmt_pct(x, nd=2):
    return "—" if x is None else f"{x * 100:+.{nd}f}%"


# ---------------------------------------------------------------- 4. 当前信号
def signal_now(leg, p=None):
    """最新一根的读数：环境 / 金叉状态 / 过滤项 / 目标与现仓（日报用）。"""
    p = p or params()
    pan = panel(leg, p)
    tgt = target_series(leg, p)
    st = state_series(leg, p)
    last = pan.index[-1]
    row = pan.iloc[-1]
    prev = pan.iloc[-2]
    golden = bool(row["k"] > row["d"] and prev["k"] <= prev["d"])
    water = bool(row["dif"] > 0 and (row["dea"] > 0 if p["ENV"] == "both" else True))
    v_ratio = (float(row["vma5"] / row["vma20"])
               if np.isfinite(row["vma20"]) and row["vma20"] > 0 else float("nan"))
    return dict(
        leg=leg, name=rule.LEGS[leg]["name"], band=float(rule.LEGS[leg]["band"]),
        idx_code=rule.LEGS[leg]["idx"], exec_code=rule.LEGS[leg]["exec"],
        exec_name=rule.LEGS[leg]["exec_name"], venue=rule.LEGS[leg]["venue"],
        date=last.date().isoformat(), close=float(row["close"]),
        dif=float(row["dif"]), dea=float(row["dea"]),
        k=float(row["k"]), d=float(row["d"]),
        ma=float(row["ma"]), above_ma=bool(row["close"] > row["ma"]),
        v_ratio=v_ratio, water=water, golden=golden,
        target=float(tgt.iloc[-1]), state=float(st.iloc[-1]),
        cap=float(vol_cap(pan["close"], leg).iloc[-1]),   # 自适应波动层系数（默认开）
        pending=(float(tgt.iloc[-1]) if abs(float(tgt.iloc[-1]) - float(st.iloc[-1])) > 1e-9
                 else None),
    )


def _self_check():
    """自检：七腿样本区间、当前读数、调仓次数（只读库，不联网）。"""
    print(LABEL)
    print(f"规则：入场 {describe()[0]}；离场 {describe()[1]}")
    print(f"口径：预热 {WARMUP} 根 · 单边成本 {COST:.2%} · 空仓 {CASH_ANNUAL:.2%}")
    for leg in POOL:
        px, st, dec = build(leg)
        nv = run_leg(px, st)
        m = perf(nv)
        print(f"  {rule.LEGS[leg]['name']:8s} 样本 {px.index[0].date()}~{px.index[-1].date()}"
              f"（{len(px)} 根）· 当前 {st.iloc[-1]:.0%} · 曝光 {exposure(st):.0%} · "
              f"年化 {fmt_pct(m['ann'])} · 回撤 {fmt_pct(m['mdd'])} · 夏普 {m['sharpe']:.2f} · "
              f"调仓 {n_trades(st)} 次")


if __name__ == "__main__":
    _self_check()
