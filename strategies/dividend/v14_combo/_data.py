#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 数据层（采集 + 缓存，自包含，不依赖 V13）

| 数据 | 来源 | 落到 |
|---|---|---|
| 指数日频 OHLC + PE(`peg`) | 中证官网 `index-perf` | `data/_idx/<code>.csv` |
| 官方指数估值（近 20 日 pe1/pe2/dy1/dy2） | 中证官网《指数估值》（akshare） | `data/_csindex_value.json` |
| A 股指数股息率月度历史 | 共享 `data/valuation/_div_yield_m.csv`（`yield_hist.py` 生产） | 只读 |
| 中债 10Y 日频 | 共享 `data/caches/bt/bond10y_d.csv` | 只读 |
| 美债 10Y 日频（港股锚） | FRED `DGS10` | `data/_us10y_d.csv`（失败兜底月频 `ust10y_m.csv`） |

原则：单个源失败不炸整轮（沿用缓存 + 告警）；缓存没有就抛错，不编造。
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
import rule  # noqa: E402

try:
    import requests
except ImportError:                                   # pragma: no cover
    requests = None

_CSI_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf"
_FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10"
_START = "20100101"
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _warn(msg: str) -> None:
    print(f"[v14:warn] {msg}", file=sys.stderr)


# ------------------------------------------------------------------ 中证指数日频
def fetch_index_perf(code: str, start: str = _START, end: str | None = None) -> pd.DataFrame:
    """中证官网 index-perf -> DataFrame(date, close, high, low, pe)。"""
    if requests is None:
        raise RuntimeError("requests 不可用")
    params = {"indexCode": code, "startDate": start,
              "endDate": end or pd.Timestamp.today().strftime("%Y%m%d")}
    last = None
    data = None
    for i in range(4):
        try:
            r = requests.get(_CSI_URL, params=params, headers=_UA, timeout=25)
            if r.status_code == 200:
                data = (r.json() or {}).get("data") or []
                if data:
                    break
            last = RuntimeError(f"HTTP {r.status_code}")
        except Exception as exc:                      # noqa: BLE001
            last = exc
        time.sleep(1.2 * (i + 1))
    if not data:
        raise RuntimeError(f"{code} 抓取失败: {last}")
    seen, rows = set(), []
    for x in data:
        dt = str(x.get("tradeDate") or "")
        if not dt or dt in seen:
            continue
        seen.add(dt)
        try:
            rows.append({
                "date": dt,
                "close": float(x.get("close")),
                "high": float(x.get("high") or x.get("close")),
                "low": float(x.get("low") or x.get("close")),
                "pe": float(x["peg"]) if x.get("peg") not in (None, "") else np.nan,
                "amount": float(x.get("tradingValue")) if x.get("tradingValue") not in (None, "") else np.nan,
            })
        except (TypeError, ValueError):
            continue
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def refresh_indexes(codes=None, end: str | None = None) -> None:
    os.makedirs(rule.IDX_DIR, exist_ok=True)
    for code in (codes or rule.CODES):
        path = os.path.join(rule.IDX_DIR, f"{code}.csv")
        old = None
        if os.path.exists(path):
            old = pd.read_csv(path, parse_dates=["date"])
        try:
            new = fetch_index_perf(code, end=end)
            # 防盘中半根 K：若旧缓存末根日期 >= 新数据末根（同一天且非收盘），保留旧值不倒退
            if old is not None and len(old) and old["date"].max() > new["date"].max():
                new = pd.concat([new, old[old["date"] > new["date"].max()]], ignore_index=True)
            new.to_csv(path, index=False, encoding="utf-8")
            print(f"[v14] 指数 {code}: {len(new)} 行，至 {new['date'].max().date()}")
        except Exception as exc:                      # noqa: BLE001
            if old is not None and len(old):
                _warn(f"指数 {code} 刷新失败，沿用缓存（至 {old['date'].max().date()}）: {exc}")
            else:
                raise RuntimeError(f"指数 {code} 无数据且无缓存: {exc}") from exc
        time.sleep(0.3)


def load_index(code: str) -> pd.DataFrame:
    path = os.path.join(rule.IDX_DIR, f"{code}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"缺少指数缓存 {path}，先跑 python strategies/dividend/v14_combo/_data.py --refresh")
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date")
    df = df.drop_duplicates("date", keep="last").set_index("date")
    for c in ("close", "high", "low", "pe", "amount"):
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ------------------------------------------------------------------ 中证官方估值快照
def refresh_snapshot(codes=None) -> dict:
    """akshare `stock_zh_index_value_csindex` -> {code: {as_of, rows:[...]}}。"""
    try:
        import akshare as ak
    except Exception as exc:                          # noqa: BLE001
        _warn(f"akshare 不可用，跳过官方估值快照刷新: {exc}")
        return {}
    out = {}
    for code in (codes or rule.CODES):
        try:
            df = ak.stock_zh_index_value_csindex(symbol=code)
            rows = []
            for r in df.itertuples(index=False):
                v = list(r)
                rows.append(dict(date=str(v[0])[:10], pe1=float(v[6]), pe2=float(v[7]),
                                 dy1=float(v[8]), dy2=float(v[9])))
            rows = sorted(rows, key=lambda x: x["date"])
            out[code] = dict(as_of=rows[-1]["date"], rows=rows)
        except Exception as exc:                      # noqa: BLE001
            _warn(f"官方估值快照 {code} 抓取失败: {exc}")
    if out:
        raw = load_snapshot()
        raw.update(out)
        os.makedirs(rule.DATA_DIR, exist_ok=True)
        with open(rule.SNAP_JSON, "w", encoding="utf-8") as fh:
            json.dump({"fetched_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), "data": raw},
                      fh, ensure_ascii=False, indent=1)
    return out


def load_snapshot() -> dict:
    if not os.path.exists(rule.SNAP_JSON):
        return {}
    try:
        d = json.load(open(rule.SNAP_JSON, encoding="utf-8"))
        return d.get("data", d)
    except Exception as exc:                          # noqa: BLE001
        _warn(f"官方估值快照解析失败: {exc}")
        return {}


def snapshot_at(snap: dict, code: str, asof: pd.Timestamp, max_lag_days: int = 7):
    """取 <= asof 的最近一条官方快照；超过 max_lag_days 视为过期返回 None。"""
    rows = (snap.get(code) or {}).get("rows") or []
    cand = [r for r in rows if pd.Timestamp(r["date"]) <= asof]
    if not cand:
        return None
    r = max(cand, key=lambda x: x["date"])
    if (asof - pd.Timestamp(r["date"])).days > max_lag_days:
        return None
    return r


# ------------------------------------------------------------------ 共享历史序列
def load_dy_history() -> dict:
    """A 股指数股息率月度历史 -> {index: Series(index=month-end Timestamp, value=%)}。"""
    if not os.path.exists(rule.DIV_YIELD_CSV):
        raise FileNotFoundError(f"缺少 {rule.DIV_YIELD_CSV}")
    d = pd.read_csv(rule.DIV_YIELD_CSV, parse_dates=["date"])
    out = {}
    for code, sub in d.groupby("index_code"):
        s = sub.set_index("date")["dy"].astype(float).sort_index()
        s.index = s.index.to_period("M").to_timestamp("M")
        out[code] = s[~s.index.duplicated(keep="last")]
    return out


def load_cn10y() -> pd.Series:
    d = pd.read_csv(rule.BOND_CN_D, parse_dates=["date"])
    d = d.drop_duplicates("date", keep="last").set_index("date")["close"].astype(float)
    return d.sort_index()


def refresh_us10y() -> None:
    if requests is None:
        raise RuntimeError("requests 不可用")
    try:
        r = requests.get(_FRED_URL, timeout=30)
        r.raise_for_status()
        from io import StringIO
        df = pd.read_csv(StringIO(r.text))
        df.columns = ["date", "us10y"][:len(df.columns)]
        df["date"] = pd.to_datetime(df["date"])
        df["us10y"] = pd.to_numeric(df["us10y"], errors="coerce")
        df = df.dropna().sort_values("date")
        if len(df) < 1000:
            raise RuntimeError(f"FRED 返回行数异常: {len(df)}")
        os.makedirs(rule.DATA_DIR, exist_ok=True)
        df.to_csv(rule.US10Y_CSV, index=False, encoding="utf-8")
        print(f"[v14] 美债10Y: {len(df)} 行，至 {df['date'].max().date()}")
    except Exception as exc:                          # noqa: BLE001
        _warn(f"美债10Y 刷新失败（沿用缓存/月频兜底）: {exc}")


def load_us10y() -> pd.Series:
    if os.path.exists(rule.US10Y_CSV):
        d = pd.read_csv(rule.US10Y_CSV, parse_dates=["date"])
        return d.drop_duplicates("date", keep="last").set_index("date")["us10y"].astype(float).sort_index()
    _warn("美债10Y 日频缓存不存在，退回月频 ust10y_m.csv（最新点可能滞后）")
    d = pd.read_csv(rule.BOND_US_M)
    d["date"] = pd.to_datetime(d["date"]) + pd.offsets.MonthEnd(0)
    return d.drop_duplicates("date", keep="last").set_index("date")["close"].astype(float).sort_index()


def load_pb() -> dict:
    """A 股指数日频等权 PB（etf.run）-> {code: Series}；港股无 PB 历史，缺省。"""
    if not os.path.exists(rule.ETF_RUN_CSV):
        _warn("缺少 etf.run 估值缓存，PB 类候选将只用 PE")
        return {}
    d = pd.read_csv(rule.ETF_RUN_CSV, parse_dates=["date"])
    out = {}
    for code, sub in d.groupby("index_code"):
        s = sub.set_index("date")["pb"].astype(float).sort_index()
        out[code] = s[~s.index.duplicated(keep="last")]
    return out


# ------------------------------------------------------------------ 汇总
def load(refresh: bool = False, asof: str | None = None) -> dict:
    """读取（或 --refresh 采集）全部数据 -> dict。"""
    if refresh:
        refresh_indexes()
        refresh_snapshot()
        refresh_us10y()
    idx = {c: load_index(c) for c in rule.CODES}
    snap = load_snapshot()
    if not snap:
        _warn("官方估值快照为空：A 股最新股息率将退回最近月末值")
    dy_hist = load_dy_history()
    cn10y = load_cn10y()
    us10y = load_us10y()
    pb_hist = load_pb()

    last_dates = [idx[c]["close"].dropna().index.max() for c in rule.CODES]
    asof_ts = pd.Timestamp(asof) if asof else min(last_dates)
    asof_ts = asof_ts.normalize()
    return dict(indexes=idx, snapshot=snap, dy_hist=dy_hist, cn10y=cn10y, us10y=us10y,
                pb_hist=pb_hist, asof=asof_ts)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="重新抓取指数/官方估值快照/美债10Y")
    args = ap.parse_args()
    d = load(refresh=args.refresh)
    print("asof =", d["asof"].date())
    for c in rule.CODES:
        x = d["indexes"][c]
        r = snapshot_at(d["snapshot"], c, d["asof"])
        print(f"  {c}: index至 {x.index.max().date()} pe={x['pe'].dropna().iloc[-1]:.2f} | "
              f"snapshot={'—' if r is None else r['date'] + ' dy1=' + str(r['dy1']) + ' pe1=' + str(r['pe1'])}")
    print("  cn10y 至", d["cn10y"].index.max().date(), float(d["cn10y"].iloc[-1]))
    print("  us10y 至", d["us10y"].index.max().date(), float(d["us10y"].iloc[-1]))
