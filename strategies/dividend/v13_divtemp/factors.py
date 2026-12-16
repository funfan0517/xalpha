#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 · 因子计算：月度面板 -> PE/PB 分位 -> 双估值温度

每个指数一条月度序列（月末观测）+ 最新一个交易日观测：
  close / pe / pb / rsi / dy / y10 / spread / payout / amount / crowd / vol20 / dev60

口径要点
--------
* A 股（CN）：dy 来自 `_div_yield_m.csv`（000922 / H30269 真实；其余按 000922 变化率代理）；
  y10 = 中债 10Y 日频；PE = 中证官网 `peg`（加权静态）。
* 港股（HK，930914）：dy 历史 = 派息率 / PE 反推，派息率 = 最新官方快照 dy1×pe1；
  y10 = 美债 10Y（FRED DGS10）；PE = 中证官网 `peg`（与 dy1 同一套加权口径）。
* 最新点：PE / close / RSI 取 asof 当日；dy 取官方快照 `dy1`（港股由派息率反推，构造上等于 dy1）；
  y10 取 asof 当日或之前最近一个交易日。
* 分位：滚动 60 个月（含当前点），最少 36 个月；`100 × count(w ≤ v) / len(w)`。
* 温度 = 50%·PE分位 + 50%·PB分位；PB 缺失（港股）→ 100% PE。
  spread/dy/rsi 的分位仍计算，但只作旁证与研究项（见 `research/`），不进温度。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import rule
import data as D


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
                      vol20=float(vol20.iloc[-1]), dev60=float(dev60.iloc[-1]))
        payout = dy_last * latest["pe"] / 100.0
    else:  # HK
        hist = pd.DataFrame({"close": _me(px), "pe": _me(pe_s), "rsi": _me(rsi),
                             "amount": _me(amt), "crowd": _me(crowd_d),
                             "vol20": _me(vol20), "dev60": _me(dev60), "pb": np.nan})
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
                      vol20=float(vol20.iloc[-1]), dev60=float(dev60.iloc[-1]))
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
    d["h_spread"] = 100.0 - d["pct_spread"]
    d["h_dy"] = 100.0 - d["pct_dy"]
    d["h_pe"] = d["pct_pe"]
    d["h_pb"] = d["pct_pb"]
    d["h_rsi"] = d["rsi"].clip(0.0, 100.0)

    parts = pd.DataFrame({k: d[f"h_{k}"] for k in rule.FACTORS})
    wts = pd.Series({k: rule.W[k] for k in rule.FACTORS})
    num = (parts * wts).sum(axis=1, skipna=True)
    den = (parts.notna() * wts).sum(axis=1)
    d["temp"] = np.where(den > 0, num / den, np.nan)
    d.loc[d["h_pe"].isna(), "temp"] = np.nan      # PE 是主因子，缺 PE 不给温度
    return d


def compute(raw: dict) -> dict:
    """-> {code: scored panel（含最新行）}。"""
    return {c: score_panel(build_panel(raw, c)) for c in rule.CODES}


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
