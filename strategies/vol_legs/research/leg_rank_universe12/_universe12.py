# -*- coding: utf-8 -*-
"""标的池扩充研究 · 12 只新增标的的行情适配层（真实指数 OHLCV）。

标的编号取自 `data/reference/_universe.md`（经 `pipeline.universe.parse()` 派生，不硬编码名称/代码）：
104 上证指数、105 中证500、106 中证800、107 中证1000、108 中证2000、
111 创业板、112 科创创业50、205 英国富时100、206 德国 DAX、207 日经225、
208 恒生指数、210 港股银行。

价格口径（与 `leg_rank_v2` 一致，真实指数收盘）：
- 收盘价读共享库 `data/market/_universe_index_klines.json`（与 `v20_vol_layer/index_data.py`
  同源、已按 `_market_clock` 逐市场裁掉未收盘 bar），**不另抓一份收盘**；
- v12/v13/v22/v23 需要真实 OHLCV（尤其 `rvol` 与 v23 的放量确认），
  额外落 `data/market/_universe_index_ohlcv.json`：按 `index_data.py` 的同一套源抓
  open/high/low/volume，收盘以 `_universe_index_klines.json` 为准对齐，不造量能代理。

`_universe_index_klines.json` 的中证系列首行是基日占位（`2005-01-01`，其后直接跳到
2013/2014/2019 年的真实起点），读侧一律剔除该非交易日占位行（见 `_clean_close`）。

用法：
    python strategies/vol_legs/research/leg_rank_universe12/_universe12.py            # 只读自检
    python strategies/vol_legs/research/leg_rank_universe12/_universe12.py --refresh  # 抓 OHLCV
"""
import datetime as dt
import importlib.util
import json
import math
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_VL = os.path.dirname(_RES)
_STRAT = os.path.dirname(_VL)
_ROOT = os.path.dirname(_STRAT)
_DATA = os.path.join(_ROOT, "data")
for _p in (_ROOT, _STRAT, _VL, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from pipeline import universe  # noqa: E402

CLOSE_LIB = os.path.join(_DATA, "market", "_universe_index_klines.json")
OHLCV_LIB = os.path.join(_DATA, "market", "_universe_index_ohlcv.json")

# 本次新增的 12 个标的编号（按 _universe.md 行序）
TARGET_NUMS = (104, 105, 106, 107, 108, 111, 112, 205, 206, 207, 208, 210)

# 指数代码 -> (源类别, 远端代码, 收盘闸门市场)，与 v20_vol_layer/index_data.py::SOURCES 一致
SOURCES = {
    "000001.SH": ("csi", "000001", "CN"),
    "000905.SH": ("csi", "000905", "CN"),
    "000906.SH": ("csi", "000906", "CN"),
    "000852.SH": ("csi", "000852", "CN"),
    "932000.CSI": ("csi", "932000", "CN"),
    "399006.SZ": ("sina_cn", "sz399006", "CN"),
    "931643.CSI": ("csi", "931643", "CN"),
    "FTSE.GI": ("sina_global", "UKX", "US"),
    "GDAXI.GI": ("sina_global", "DAX", "US"),
    "N225.GI": ("sina_global", "NKY", "CN"),
    "HSI.HI": ("sina_hk", "HSI", "HK"),
    "930793.CSI": ("csi", "930793", "CN"),
}

_UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}


def _load_clock():
    mod = sys.modules.get("_xalpha_market_clock")
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(
        "_xalpha_market_clock", os.path.join(_DATA, "tools", "_market_clock.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_xalpha_market_clock"] = mod
    spec.loader.exec_module(mod)
    return mod


clock = _load_clock()


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(lib, path=OHLCV_LIB):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(lib, f, ensure_ascii=False)
    os.replace(tmp, path)


def _target_rows():
    by_num = {r["num"]: r for r in universe.parse()}
    out = []
    for num in TARGET_NUMS:
        r = by_num[num]
        codes = universe.index_codes(r["index_code"])
        if len(codes) != 1 or codes[0] not in SOURCES:
            raise KeyError(f"#{num} 的指数代码无法唯一定位: {r['index_code']}")
        out.append(dict(
            num=num, code=f"u{num}", name=f"{r['theme']} #{num}",
            index_code=codes[0], off_code=r["off_code"], off_name=r["off_name"],
            inner_code=r["inner_code"], cat=r["cat"],
        ))
    return out


META = _target_rows()
LEGS = [m["code"] for m in META]
NAMES = {m["code"]: m["name"] for m in META}
CODES = {m["code"]: m["index_code"] for m in META}
BY_CODE = {m["code"]: m for m in META}
BY_INDEX = {m["index_code"]: m for m in META}


def _clean_close(node, code):
    """读 `_universe_index_klines.json` -> 收盘 Series，剔除基日占位行。"""
    dates, close = node["dates"], node["close"]
    # 中证系列首行 2005-01-01 是元旦假日 + 基日占位（其后可能直接跳到 2013/2014/2019）
    if dates and str(dates[0]) == "2005-01-01":
        dates, close = dates[1:], close[1:]
    s = pd.Series(close, index=pd.to_datetime(dates), dtype="float64").sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if s.isna().any():
        raise ValueError(f"{code} 收盘序列含 NaN")
    return s


def series(leg):
    """该标的的真实指数收盘（与 v20_vol_layer 同源，fail-fast）。"""
    if leg not in BY_CODE:
        raise KeyError(f"{leg} 不在 12 只扩充标的中")
    code = BY_CODE[leg]["index_code"]
    node = _read(CLOSE_LIB).get(code)
    if not node or not node.get("dates"):
        raise KeyError(f"{code} 不在 {os.path.relpath(CLOSE_LIB, _ROOT)}")
    return _clean_close(node, code)


def frame(leg):
    """该标的的真实指数 OHLCV -> DataFrame(open/high/low/close/volume)。"""
    s = series(leg)
    code = BY_CODE[leg]["index_code"]
    node = _read(OHLCV_LIB).get(code)
    if not node or not node.get("dates"):
        raise KeyError(f"{code} 的 OHLCV 不在 {os.path.relpath(OHLCV_LIB, _ROOT)}"
                       "（先跑 python strategies/vol_legs/research/leg_rank_universe12/_universe12.py --refresh）")
    df = pd.DataFrame({
        "open": node["open"], "high": node["high"],
        "low": node["low"], "close": node["close"], "volume": node["volume"],
    }, index=pd.to_datetime(node["dates"]), dtype="float64").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.reindex(s.index)
    # 上游 sina_global 首 1~2 根可能未返回，仅允许**开头**缺 OHLC（用 close 填、volume 留 NaN）；
    # 中段缺日说明数据源断裂，fail-fast。
    if df["close"].isna().any():
        bad = df.index[df["close"].isna()]
        if (bad != df.index[:len(bad)]).any():
            raise ValueError(f"{code} 的 OHLCV 中段缺 {len(bad)} 根，需重刷")
    df["close"] = s
    # 上游部分源（中证 930793、931643 等）不提供有效 open/high/low；本族引擎只用
    # close + volume，故无效 OHLC 用 close 填平。volume 缺失保留 NaN，不造量能代理。
    for col in ("open", "high", "low"):
        df[col] = df[col].where(df[col] > 0, df["close"])
    return df[["open", "high", "low", "close", "volume"]]


def volume_coverage(leg):
    """有效成交量占比（0~1）；海外指数上游长期缺量时会 < 1。"""
    return float(frame(leg)["volume"].notna().mean())


# ---------------------------------------------------------------- OHLCV 抓取
def _fetch_csi(symbol, start="20050101"):
    import requests
    end = (dt.date.today() + dt.timedelta(days=1)).strftime("%Y%m%d")
    r = requests.get("https://www.csindex.com.cn/csindex-home/perf/index-perf",
                     params={"indexCode": symbol, "startDate": start, "endDate": end},
                     headers=_UA, timeout=20)
    r.raise_for_status()
    rows = r.json().get("data") or []
    out = []
    for x in rows:
        if x.get("close") is None:
            continue
        d = str(x["tradeDate"])[:8]
        d = f"{d[:4]}-{d[4:6]}-{d[6:8]}"
        out.append((d, x.get("open"), x.get("high"), x.get("low"),
                    float(x["close"]), x.get("tradingVol")))
    if not out:
        raise RuntimeError(f"中证指数 {symbol} 返回空")
    return out


def _fetch_sina_cn(symbol):
    import requests
    r = requests.get(
        "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData",
        params={"symbol": symbol, "scale": "240", "ma": "no", "datalen": "5000"},
        headers=_UA, timeout=25)
    r.raise_for_status()
    rows = r.json()
    out = [(str(x["day"])[:10], float(x["open"]), float(x["high"]), float(x["low"]),
            float(x["close"]), float(x["volume"])) for x in rows if x.get("close") is not None]
    if not out:
        raise RuntimeError(f"新浪指数 {symbol} 返回空")
    return out


def _fetch_sina_global(symbol):
    import requests
    r = requests.get("https://gi.finance.sina.com.cn/hq/daily",
                     params={"symbol": symbol, "num": "10000"}, headers=_UA, timeout=25)
    r.raise_for_status()
    rows = ((r.json().get("result") or {}).get("data") or [])
    out = []
    for x in rows:
        if x.get("c") is None:
            continue
        out.append((str(x["d"])[:10], x.get("o"), x.get("h"), x.get("l"),
                    float(x["c"]), x.get("v")))
    if not out:
        raise RuntimeError(f"新浪环球指数 {symbol} 返回空")
    return out


def _fetch_sina_hk(symbol):
    import akshare as ak
    df = ak.stock_hk_index_daily_sina(symbol=symbol)
    if df is None or not len(df):
        raise RuntimeError(f"新浪港股指数 {symbol} 返回空")
    return [(str(pd.Timestamp(d).date()), float(o), float(h), float(l), float(c), float(v))
            for d, o, h, l, c, v in zip(df["date"], df["open"], df["high"],
                                       df["low"], df["close"], df["volume"])
            if pd.notna(c)]


FETCHERS = {"csi": _fetch_csi, "sina_cn": _fetch_sina_cn,
            "sina_global": _fetch_sina_global, "sina_hk": _fetch_sina_hk}


def _num(x):
    return float(x) if x is not None and pd.notna(x) else None


def refresh(verbose=False):
    """抓 12 只标的的 OHLCV -> `data/market/_universe_index_ohlcv.json`；收盘与权威库对齐。"""
    lib = _read(OHLCV_LIB)
    closes = _read(CLOSE_LIB)
    close_by_code = {m["index_code"]: _clean_close(closes[m["index_code"]], m["index_code"])
                     for m in META}
    latest, fails = {}, {}
    for m in META:
        code = m["index_code"]
        kind, sym, market = SOURCES[code]
        try:
            rows = FETCHERS[kind](sym)
            s_close = close_by_code[code]
            valid = {d.strftime("%Y-%m-%d"): float(c) for d, c in s_close.items()}
            merged = {}
            for d, o, h, l, c, v in rows:
                if d not in valid:
                    continue
                merged[d] = dict(open=_num(o), high=_num(h), low=_num(l),
                                 close=_num(c), volume=_num(v))
            # 按市场裁掉未收盘 bar，再与权威收盘库逐日对齐
            dates = sorted(merged)
            rows2 = [(d, merged[d]) for d in dates
                     if clock.bar_closed(market, d, dt.datetime.now())]
            node = dict(dates=[], open=[], high=[], low=[], close=[], volume=[])
            for d, r in rows2:
                node["dates"].append(d)
                for col in ("open", "high", "low", "volume"):
                    v = r[col]
                    if v is None or not (v > 0) or not math.isfinite(v):
                        v = None      # 缺量/缺 OHLC 记 null，绝不填造数字
                    node[col].append(v)
                node["close"].append(valid[d])
            if not node["dates"]:
                raise RuntimeError("裁剪/对齐后无已收盘 bar")
            lib[code] = node
            latest[code] = node["dates"][-1]
        except Exception as exc:  # noqa: BLE001 - 上报失败，不静默降级为假量能
            fails[code] = f"{type(exc).__name__}: {exc}"
            latest[code] = (lib.get(code, {}).get("dates") or [""])[-1]
        if verbose:
            print(f"  {code:12s} {kind:11s} {latest[code]} "
                  f"{'OK' if code not in fails else 'FAIL ' + fails[code]}", flush=True)
    _write(lib)
    return latest, fails


def main():
    if "--refresh" in sys.argv:
        print(f"刷新 {len(LEGS)} 只标的 OHLCV -> {os.path.relpath(OHLCV_LIB, _ROOT)}", flush=True)
        latest, fails = refresh(verbose=True)
        print(f"完成：{len(latest) - len(fails)} 成功 · {len(fails)} 失败")
        for c, e in fails.items():
            print(f"  [失败] {c}: {e}")
    print(f"12 只扩充标的（源自 {os.path.relpath(universe.UNIVERSE, _ROOT)}）：")
    for m in META:
        try:
            s = series(m["code"])
            df = frame(m["code"])
            v = df["volume"].iloc[-1]
            vtxt = "—" if pd.isna(v) else f"{v:,.0f}"
            print(f"  {m['code']:6s} #{m['num']} {m['name']:16s} "
                  f"{m['index_code']:12s} {s.index[0].date()} ~ {s.index[-1].date()} "
                  f"· {len(s):5d} 根 · 量覆盖 {volume_coverage(m['code']):.0%} · 末值 {vtxt}")
        except KeyError as exc:
            print(f"  {m['code']:6s} #{m['num']} {m['name']:16s} 缺 OHLCV: {exc}")


if __name__ == "__main__":
    main()
