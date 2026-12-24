#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 因子计算：月度面板 -> 各因子滚动分位校准 -> 多因子组合温度（自包含，不依赖 V13）

每个指数一条月度序列（月末观测）+ 最新一个交易日观测：
  close / pe / pb / rsi / dy / y10 / spread / payout / amount / crowd / vol20 / dev60 / dev250

口径要点
--------
* A 股（CN）：dy 来自 `_div_yield_m.csv`（000922 / H30269 真实；其余按 000922 变化率代理）；
  y10 = 中债 10Y 日频；PE = 中证官网 `peg`（加权静态）。
* 港股（HK，930914）：dy 历史 = 派息率 / PE 反推，派息率 = 最新官方快照 dy1×pe1；
  y10 = 美债 10Y（FRED DGS10）；PE = 中证官网 `peg`（与 dy1 同一套加权口径）。
* 最新点：PE / close / RSI 取 asof 当日；dy 取官方快照 `dy1`（港股由派息率反推，构造上等于 dy1）；
  y10 取 asof 当日或之前最近一个交易日。
* 分位：滚动 60 个月（含当前点），最少 36 个月；`100 × count(w ≤ v) / len(w)`。
* 执行温度 = 50%·T_pe + 50%·T_pb（各自按自身历史分位频率校准到统一刻度）；PB 缺失（港股）→ 100% T_pe。
  pe/pb/rsi14/股息率/股债利差/年线乖离六因子统一走 `calibrate_factor`，研究候选按权重合成（见 `research/candidates.py`）。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import rule
import _data as D


def rsi_wilder(close: pd.Series, n: int = rule.RSI_N) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0.0)
    dn = (-d).clip(lower=0.0)
    au = up.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = au / ad.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _me(s: pd.Series) -> pd.Series:
    return s.resample("ME").last()


def _last_le(s: pd.Series, ts: pd.Timestamp):
    x = s.loc[:ts].dropna()
    return float(x.iloc[-1]) if len(x) else np.nan


def build_panel(raw: dict, code: str) -> pd.DataFrame:
    """单个指数：历史月末行 + 最新 asof 行（`is_latest=True`）。"""
    meta = rule.BY_INDEX[code]
    mkt = meta["mkt"]
    asof: pd.Timestamp = raw["asof"]
    x = raw["indexes"][code]
    x = x.loc[:asof]                      # --asof 回看：只用 asof 及之前的行情
    px = x["close"].astype(float)
    rsi = rsi_wilder(px)
    pe_s = x["pe"].astype(float).dropna()
    amt = x["amount"].astype(float)
    vol20 = px.pct_change().rolling(20).std() * np.sqrt(252) * 100.0
    ma60 = px.rolling(60).mean()
    dev60 = px / ma60 - 1.0
    # 年线乖离：与 v9_temp5 的 dev 因子同口径（close/MA250−1，日频滚动、满 250 根才给值）。
    ma250 = px.rolling(250, min_periods=250).mean()
    dev250 = px / ma250 - 1.0
    crowd_d = amt / amt.rolling(250, min_periods=120).mean()
    pb_s = (raw.get("pb_hist") or {}).get(code)
    if pb_s is not None:
        pb_s = pb_s.loc[:asof]                # PB 缓存可能晚于 asof（调样/盘中），先截断再取末值
    snap = D.snapshot_at(raw["snapshot"], code, asof)

    if mkt == "CN":
        hist = pd.DataFrame({
            "close": _me(px),
            "pe": _me(pe_s),
            "rsi": _me(rsi),
            "amount": _me(amt),
            "crowd": _me(crowd_d),
            "vol20": _me(vol20),
            "dev60": _me(dev60),
            "dev250": _me(dev250),
        })
        hist["pb"] = _me(pb_s).reindex(hist.index) if pb_s is not None else np.nan
        dyh = raw["dy_hist"].get(code)
        if dyh is None or dyh.empty:
            raise RuntimeError(f"{code} 缺少股息率月度历史")
        hist["dy"] = dyh.reindex(hist.index)
        cn = raw["cn10y"].reindex(raw["cn10y"].index.union(px.index)).ffill().reindex(px.index)
        hist["y10"] = _me(cn)
        hist["dy_src"] = "hist"          # 股息率月度历史（real / proxy 见 _div_yield_m.csv）
        # 最新行
        if snap is not None:
            dy_last, dy_src = float(snap["dy1"]), "csindex.dy1"
        else:
            dy_last, dy_src = np.nan, "missing"
        latest = dict(close=float(px.iloc[-1]), pe=float(pe_s.iloc[-1]), rsi=float(rsi.iloc[-1]),
                      dy=dy_last, y10=_last_le(raw["cn10y"], asof), dy_src=dy_src,
                      pb=float(pb_s.iloc[-1]) if pb_s is not None and len(pb_s) else np.nan,
                      amount=float(amt.iloc[-1]), crowd=float(crowd_d.iloc[-1]),
                      vol20=float(vol20.iloc[-1]), dev60=float(dev60.iloc[-1]),
                      dev250=float(dev250.iloc[-1]))
        payout = dy_last * latest["pe"] / 100.0
    else:  # HK
        hist = pd.DataFrame({"close": _me(px), "pe": _me(pe_s), "rsi": _me(rsi),
                             "amount": _me(amt), "crowd": _me(crowd_d),
                             "vol20": _me(vol20), "dev60": _me(dev60),
                             "dev250": _me(dev250), "pb": np.nan})
        if snap is None:
            raise RuntimeError(f"{code} 港股缺少官方估值快照（dy1/pe1），无法校准派息率")
        payout = float(snap["dy1"]) * float(snap["pe1"]) / 100.0
        hist["dy"] = payout / hist["pe"] * 100.0
        us = raw["us10y"]
        us_d = us.reindex(us.index.union(px.index)).ffill().reindex(px.index)
        hist["y10"] = _me(us_d)
        hist["dy_src"] = "payout/pe"
        pe_last = float(pe_s.iloc[-1])
        latest = dict(close=float(px.iloc[-1]), pe=pe_last, rsi=float(rsi.iloc[-1]),
                      dy=payout / pe_last * 100.0, y10=_last_le(raw["us10y"], asof), dy_src="payout/pe",
                      pb=np.nan, amount=float(amt.iloc[-1]), crowd=float(crowd_d.iloc[-1]),
                      vol20=float(vol20.iloc[-1]), dev60=float(dev60.iloc[-1]),
                      dev250=float(dev250.iloc[-1]))
    latest["payout"] = payout * 100.0      # 估算派息率 %

    hist = hist.dropna(subset=["close", "pe", "rsi", "dy", "y10"])
    hist["payout"] = hist["dy"] * hist["pe"]
    hist["is_latest"] = False
    hist = hist[hist.index < pd.Timestamp(asof.year, asof.month, 1)]
    latest["spread"] = latest["dy"] - latest["y10"]
    lrow = pd.DataFrame([latest], index=pd.DatetimeIndex([asof]))
    lrow["is_latest"] = True
    panel = pd.concat([hist, lrow])
    panel["spread"] = panel["dy"] - panel["y10"]
    panel.attrs["code"] = code
    panel.attrs["mkt"] = mkt
    return panel


def rolling_pct(s: pd.Series, win: int = rule.PCT_WIN, min_n: int = rule.PCT_MIN_N) -> pd.Series:
    """滚动分位：当前值在「最近 win 个观测（含当前）」中的百分位，样本不足 -> NaN。"""
    out = pd.Series(index=s.index, dtype=float)
    v = s.to_numpy(dtype=float)
    for i in range(len(v)):
        if not np.isfinite(v[i]):
            continue
        w = v[max(0, i - win + 1): i + 1]
        w = w[np.isfinite(w)]
        if len(w) >= min_n:
            out.iloc[i] = float((w <= v[i]).sum()) / len(w) * 100.0
    return out


def calibrate_factor(s: pd.Series, sign: float = 1.0,
                     targets=rule.CALIB_T, min_n: int = rule.CALIB_MIN_N,
                     win: int = rule.PCT_WIN) -> pd.Series:
    """各因子原始值 -> 统一温度刻度（自身历史分位频率校准，无前视）。

    sign=+1 表示原值越大越热；sign=-1 表示原值越大越冷（股息率/利差）。
    对每个时点 t，用该因子最近 win 个月自身历史定阈值 θ65/θ75/θ85，
    再分段线性映射到统一刻度 (θ65→65, θ75→75, θ85→85)。
    用滚动窗而非扩展窗：扩展窗会把老 regime 的极值永久留在分布里，
    近期估值会被系统性压成「冷淡」（PE 尤其明显）。
    这样每个因子的「沸腾」都对应自身历史 top 15%，触发频率对齐，
    融合后的温度按因子查各自温度仓位表（rule.POS_MULT_BY_FACTOR）。
    """
    v = s.astype(float) * sign
    tg = tuple(float(x) for x in targets)
    xp_q = np.column_stack([
        v.rolling(win, min_periods=min_n).quantile(t / 100.0).to_numpy(dtype=float)
        for t in tg
    ])
    vals = v.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    fp = np.array([0.0] + list(tg) + [100.0], dtype=float)
    for i in range(len(v)):
        if not np.isfinite(vals[i]) or not np.isfinite(xp_q[i]).all():
            continue
        # 端点用「自身阈值间距」外推，不用扩展历史 min/max：
        # 老的历史极值会永久拉宽刻度，把近期值压在 65-85 之间（PE 尤其明显）。
        span = max(xp_q[i, -1] - xp_q[i, 0], 1e-9)
        xp = np.concatenate(([xp_q[i, 0] - 1.5 * span], xp_q[i], [xp_q[i, -1] + 1.5 * span]))
        if not np.isfinite(xp).all():
            continue
        # 阈值可能并列（分布集中时），强制严格递增以保证 np.interp 可用
        for j in range(1, len(xp)):
            if xp[j] <= xp[j - 1]:
                xp[j] = xp[j - 1] + 1e-9
        out[i] = np.interp(vals[i], xp, fp)
    return pd.Series(out, index=s.index, dtype=float)


def calibrate_by(s: pd.Series, sign: float = 1.0, calib: str = rule.DEFAULT_CALIB,
                 win: int = rule.PCT_WIN, min_n: int = rule.PCT_MIN_N) -> pd.Series:
    """按命名换算公式（rule.CALIBS）把因子原始值 -> 0–100 温度（第 1 层，逐因子可不同）。"""
    if calib not in rule.CALIBS:
        raise KeyError(f"未知换算公式 {calib!r}；可选键见 rule.CALIBS")
    targets = rule.CALIBS[calib]["targets"]
    if targets is None:
        return rolling_pct(s.astype(float) * sign, win, min_n)
    return calibrate_factor(s, sign, targets=targets, win=win, min_n=min_n)


def score_panel(panel: pd.DataFrame, win: int = rule.PCT_WIN, min_n: int = rule.PCT_MIN_N) -> pd.DataFrame:
    """加 PE/PB 温度与旁证分位（越高越热）。

    温度 = Σ w·h / Σ w（只对有值的因子归一）；PB 缺失（港股）-> 退化为 PE。
    spread/dy/rsi 的分数仍计算，但**不进温度**，只作读数卡旁证与研究工作。
    """
    d = panel.copy()
    d["pct_spread"] = rolling_pct(d["spread"], win, min_n)
    d["pct_dy"] = rolling_pct(d["dy"], win, min_n)
    d["pct_pe"] = rolling_pct(d["pe"], win, min_n)
    d["pct_pb"] = rolling_pct(d["pb"], win, min_n)
    d["pct_rsi"] = rolling_pct(d["rsi"], win, min_n)
    # 年线乖离分位在完整面板上算（history_only 会截掉预热段），避免研究候选额外损失 36 个月共同窗。
    d["pct_dev250"] = rolling_pct(d["dev250"], win, min_n)
    d["h_spread"] = 100.0 - d["pct_spread"]
    d["h_dy"] = 100.0 - d["pct_dy"]
    d["h_pe"] = d["pct_pe"]
    d["h_pb"] = d["pct_pb"]
    d["h_rsi"] = d["rsi"].clip(0.0, 100.0)

    # 各因子按自身历史分位频率校准到统一温度刻度；融合 = 统一刻度的加权平均。
    # 短窗对照（daily/backtest 的 temp_short）走同一 win/min_n，不能硬用长窗参数。
    d["T_pe"] = calibrate_factor(d["pe"], +1, win=win, min_n=min_n)
    d["T_pb"] = calibrate_factor(d["pb"], +1, win=win, min_n=min_n)
    d["T_rsi"] = calibrate_factor(d["rsi"], +1, win=win, min_n=min_n)
    d["T_dy"] = calibrate_factor(d["dy"], -1, win=win, min_n=min_n)
    d["T_spread"] = calibrate_factor(d["spread"], -1, win=win, min_n=min_n)
    d["T_dev250"] = calibrate_factor(d["dev250"], +1, win=win, min_n=min_n)

    # temp 仅作读数兼容列（50% PE + 50% PB），与 V14 六因子积木解耦
    temp_keys = tuple(rule.W.keys())
    parts = pd.DataFrame({k: d[f"T_{k}"] for k in temp_keys})
    wts = pd.Series({k: rule.W[k] for k in temp_keys})
    num = (parts * wts).sum(axis=1, skipna=True)
    den = (parts.notna() * wts).sum(axis=1)
    d["temp"] = np.where(den > 0, num / den, np.nan)
    d.loc[d["T_pe"].isna(), "temp"] = np.nan      # PE 是主因子，缺 PE 不给温度
    return d


def compute(raw: dict) -> dict:
    """-> {code: scored panel（含最新行）}。"""
    return {c: score_panel(build_panel(raw, c)) for c in rule.CODES}


# 兼容入口（原 combo.py 提供，供 v1_pe / v2_dev250 / research 复用本目录内化模块）
import _engine as S  # noqa: E402

R14 = R13 = rule
D13 = D
S13 = S
F13 = sys.modules[__name__]


def load_raw():
    """读本目录缓存 -> (raw, res)，不联网、不写数据文件。"""
    raw = D.load()
    return raw, compute(raw)


def latest(d: pd.DataFrame) -> pd.Series:
    return d[d["is_latest"]].iloc[-1]


def history_only(d: pd.DataFrame) -> pd.DataFrame:
    """只保留真实月末观测（剔除日频最新行），用于统计验证，避免用未走完的当月。"""
    return d[~d["is_latest"]].dropna(subset=["temp"])


if __name__ == "__main__":
    raw = D.load()
    res = compute(raw)
    print("asof", raw["asof"].date())
    for c, d in res.items():
        r = latest(d)
        band, act = rule.band_of(float(r["temp"])) if np.isfinite(r["temp"]) else ("—", "样本不足")
        print(f"{c} {rule.BY_INDEX[c]['short']}: temp={r['temp']:.1f} {band} | dy={r['dy']:.2f} y10={r['y10']:.2f} "
              f"spread={r['spread']:.2f} pe={r['pe']:.2f} rsi={r['rsi']:.1f} payout={r['payout']:.0f}%")
