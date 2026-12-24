# -*- coding: utf-8 -*-
"""V20 · 真实指数数据层：`data/reference/_universe.md` 第一/第二类 21 只标的的信号价。

按 2026-12-24 用户指令，第一大类（101–113，13 只）与第二大类（201–210 除去 203/204，
8 只）共 **21 只标的**的 ER/vol 信号**一律用真实指数收盘计算**，不用 ETF 价格代理：
指数代码直接取自 `_universe.md`「指数代码」列，经 `pipeline.universe.index_codes()` 派生。

| 指数来源 | 覆盖 | 接口 |
|---|---|---|
| 中证指数官网 | 12 只中证/上证/北证指数（含 930793.CSI 港股银行） | `csindex.com.cn/csindex-home/perf/index-perf` |
| 新浪 A 股指数日线 | 399673.SZ / 399006.SZ（深证指数） | `CN_MarketData.getKLineData` |
| 新浪环球指数日线 | FTSE.GI / GDAXI.GI / N225.GI | `gi.finance.sina.com.cn/hq/daily` |
| 新浪港股指数日线 | HSI.HI / HSTECH.HI | `akshare.stock_hk_index_daily_sina` |
| 腾讯 fqkline | NDX.GI / SPX.GI（日更，首次启动由 `_idxcache` 库播种） | `web.ifzq.gtimg.cn/appstock/app/fqkline/get` |

缓存 `data/market/_universe_index_klines.json`（数据类，AGENTS.md §8.1）：
`{指数代码: {"dates": [...], "close": [...]}}`，键与 `_universe.md` 指数代码列一致。
落库前按 `data/tools/_market_clock.py` 逐市场裁掉未收盘 bar（A股 15:05 / 港股 16:05 /
美股北京次日 05:05），与 V20「每日收盘决策」口径一致；抓取失败保留旧节点并上报，不静默降级。

自检：
```powershell
python strategies/tech_indicators/v20_vol_layer/index_data.py            # 只读自检
python strategies/tech_indicators/v20_vol_layer/index_data.py --refresh  # 增量刷新
```
机械规则输出，非投资建议。
"""
import datetime as dt
import json
import os
import sys
import time

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # v20_vol_layer/
_PARENT = os.path.dirname(_HERE)                             # strategies/tech_indicators/
_STRAT = os.path.dirname(_PARENT)                            # strategies/
_ROOT = os.path.dirname(_STRAT)                              # 仓库根
_DATA = os.path.join(_ROOT, "data")
for _p in (_ROOT, _STRAT, _PARENT, _HERE, os.path.join(_DATA, "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _market_clock as mc  # noqa: E402  半成品 bar 的唯一判据

LIB = os.path.join(_DATA, "market", "_universe_index_klines.json")

# 指数代码（_universe.md 口径）-> (源, 远端代码, 市场)
# 市场仅用于收盘闸门：欧洲/日本指数按保守市场判（美股 05:05、A股 15:05，均晚于其实际收盘）。
SOURCES = {
    # 第一大类 · 宽基 / 另类（13）
    "000300.SH": ("csi", "000300", "CN"),
    "000510.CSI": ("csi", "000510", "CN"),
    "000016.SH": ("csi", "000016", "CN"),
    "000001.SH": ("csi", "000001", "CN"),
    "000905.SH": ("csi", "000905", "CN"),
    "000906.SH": ("csi", "000906", "CN"),
    "000852.SH": ("csi", "000852", "CN"),
    "932000.CSI": ("csi", "932000", "CN"),
    "000688.SH": ("csi", "000688", "CN"),
    "399673.SZ": ("sina_cn", "sz399673", "CN"),
    "399006.SZ": ("sina_cn", "sz399006", "CN"),
    "931643.CSI": ("csi", "931643", "CN"),
    "899050.BJ": ("csi", "899050", "CN"),
    # 第二大类 · 全球 / 跨境 QDII（8，剔除 203/204 两条无免费直连日频历史源 + 211~213 主动）
    "NDX.GI": ("tencent", "us.NDX", "US"),
    "SPX.GI": ("tencent", "us.INX", "US"),
    "FTSE.GI": ("sina_global", "UKX", "US"),
    "GDAXI.GI": ("sina_global", "DAX", "US"),
    "N225.GI": ("sina_global", "NKY", "CN"),
    "HSI.HI": ("sina_hk", "HSI", "HK"),
    "HSTECH.HI": ("sina_hk", "HSTECH", "HK"),
    "930793.CSI": ("csi", "930793", "CN"),
}

# 首次播种：这几条与 `strategies/vol_legs/_idxcache.py` 维护的真实指数库同源，
# 免去腾讯 fqkline 全量分页（2005 起 5500 根 × 2 只）；日更仍走 tencent。
SEED = {
    "NDX.GI": ("_global_index_klines.json", ".NDX"),
    "SPX.GI": ("_global_index_klines.json", ".INX"),
}

_UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://quote.eastmoney.com/"}


def _read(path=LIB):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(lib, path=LIB):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(lib, f, ensure_ascii=False)
    os.replace(tmp, path)


def trim_incomplete(code, dates, close, now=None):
    """按 code 所属市场裁掉尾部未收盘 bar（只写已收盘数据）。"""
    now = now or dt.datetime.now()
    mkt = SOURCES[code][2]
    rows = [(d, c) for d, c in zip(dates, close)
            if c is not None and mc.bar_closed(mkt, str(d)[:10], now)]
    rows.sort(key=lambda x: x[0])
    return [d for d, _ in rows], [float(c) for _, c in rows]


def expected_closed(code, now=None):
    """该指数所属市场期望的已收盘最新交易日（日报新鲜度基准）。"""
    now = now or dt.datetime.now()
    mkt = SOURCES[code][2]
    d = now.date()
    if not mc.bar_closed(mkt, d, now):
        d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
        if not mc.bar_closed(mkt, d, now):
            d -= dt.timedelta(days=1)
    return d.isoformat()


# ---------------------------------------------------------------- 取数
def _fetch_csi(symbol, start="20050101"):
    import requests
    end = (dt.date.today() + dt.timedelta(days=1)).strftime("%Y%m%d")
    r = requests.get("https://www.csindex.com.cn/csindex-home/perf/index-perf",
                     params={"indexCode": symbol, "startDate": start, "endDate": end},
                     headers=_UA, timeout=15)
    r.raise_for_status()
    rows = r.json().get("data") or []
    out = [(f"{str(x['tradeDate'])[:4]}-{str(x['tradeDate'])[4:6]}-{str(x['tradeDate'])[6:8]}",
            float(x["close"])) for x in rows if x.get("close") is not None]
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
    out = [(str(x["day"])[:10], float(x["close"])) for x in rows if x.get("close") is not None]
    if not out:
        raise RuntimeError(f"新浪指数 {symbol} 返回空")
    return out


def _fetch_sina_global(symbol):
    import requests
    r = requests.get("https://gi.finance.sina.com.cn/hq/daily",
                     params={"symbol": symbol, "num": "10000"}, headers=_UA, timeout=25)
    r.raise_for_status()
    rows = ((r.json().get("result") or {}).get("data") or [])
    out = [(str(x["d"])[:10], float(x["c"])) for x in rows if x.get("c") is not None]
    if not out:
        raise RuntimeError(f"新浪环球指数 {symbol} 返回空")
    return out


def _fetch_sina_hk(symbol):
    import akshare as ak
    df = ak.stock_hk_index_daily_sina(symbol=symbol)
    if df is None or not len(df):
        raise RuntimeError(f"新浪港股指数 {symbol} 返回空")
    return [(str(pd.Timestamp(d).date()), float(c))
            for d, c in zip(df["date"], df["close"]) if pd.notna(c)]


def _fetch_tencent(symbol, start="20050101", max_pages=30):
    """腾讯 fqkline 日线（单次最多 640 根，向前分页；指数无需复权）。

    `web.ifzq.gtimg.cn` 高频时会返回 WAF 501，优先走 `proxy.finance.qq.com` 同源接口。
    """
    import requests
    beg = start.replace("-", "")
    beg_date = f"{beg[:4]}-{beg[4:6]}-{beg[6:]}"
    urls = ("https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get",
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get")
    rows, end_date, url = [], None, urls[0]
    for _ in range(max_pages):
        cur = end_date or ""
        r = requests.get(
            url,
            params={"param": f"{symbol},day,{beg_date},{cur},640,qfq"},
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://quote.qq.com/"},
            timeout=20)
        r.raise_for_status()
        d = (r.json().get("data") or {}).get(symbol) or {}
        part = d.get("qfqday") or d.get("day") or []
        if not part:
            break
        rows = part + rows
        if len(part) < 640:
            break
        first = str(part[0][0])
        if first <= beg_date:
            break
        end_date = (dt.datetime.strptime(first, "%Y-%m-%d") - dt.timedelta(days=1)).strftime("%Y-%m-%d")
    if not rows:
        raise RuntimeError(f"腾讯指数 {symbol} 返回空")
    return [(str(x[0])[:10], float(x[2])) for x in rows]


FETCHERS = {"csi": _fetch_csi, "sina_cn": _fetch_sina_cn, "sina_global": _fetch_sina_global,
            "sina_hk": _fetch_sina_hk, "tencent": _fetch_tencent}


def _fetch_em(sid, start="20050101"):
    """东财 push2his 全球指数日线（腾讯 WAF 临时封禁时的回退源）。"""
    import requests
    r = requests.get(
        "https://push2his.eastmoney.com/api/qt/stock/kline/get",
        params={"secid": sid, "fields1": "f1,f2,f3,f4,f5,f6", "fields2": "f51,f52,f53",
                "klt": "101", "fqt": "0", "beg": start.replace("-", ""), "end": "20500101"},
        headers=_UA, timeout=20)
    r.raise_for_status()
    rows = (r.json().get("data") or {}).get("klines") or []
    out = [(x.split(",")[0], float(x.split(",")[2])) for x in rows]
    if not out:
        raise RuntimeError(f"东财指数 {sid} 返回空")
    return out


# 腾讯 fqkline 的东财回退 secid（100.NDX 是纳斯达克综合，100.NDX100 才是纳斯达克100）
EM_FALLBACK = {"us.NDX": "100.NDX100", "us.INX": "100.SPX"}
# 中证官网偶发超时时的新浪 A 股指数回退（仅覆盖两端共有代码的指数）
SINA_CN_FALLBACK = {"000300.SH": "sh000300", "000016.SH": "sh000016",
                    "000001.SH": "sh000001", "000905.SH": "sh000905",
                    "000906.SH": "sh000906", "000852.SH": "sh000852",
                    "000688.SH": "sh000688", "899050.BJ": "bj899050"}


def fetch(code, start=None):
    """抓取单条真实指数 -> [(日期, 收盘)]（未裁剪，由 refresh 统一过收盘闸门）。"""
    if code not in SOURCES:
        raise KeyError(f"未知指数代码 {code}，SOURCES 未登记")
    kind, sym, _mkt = SOURCES[code]
    if kind == "tencent":
        try:
            return _fetch_tencent(sym, start=start or "20050101")
        except Exception:  # noqa: BLE001 - 腾讯 WAF 限频时走东财回退；两者同失败即抛
            sid = EM_FALLBACK.get(sym)
            if sid:
                return _fetch_em(sid, start=start or "20050101")
            raise
    if kind == "csi":
        err = None
        for _ in range(2):
            try:
                return _fetch_csi(sym, start=start or "20050101")
            except Exception as exc:  # noqa: BLE001 - 中证官网偶发超时，重试一次
                err = exc
        if code in SINA_CN_FALLBACK:
            return _fetch_sina_cn(SINA_CN_FALLBACK[code])
        raise err
    return FETCHERS[kind](sym)


def seed_from_idxcache(lib):
    """用 `vol_legs/_idxcache.py` 维护的真实指数库给 NDX/SPX 播种历史（不联网）。"""
    for code, (fn, key) in SEED.items():
        if lib.get(code, {}).get("dates"):
            continue
        path = os.path.join(_DATA, "market", fn)
        if not os.path.exists(path):
            continue
        src = _read(path).get(key) or {}
        dates, close = src.get("dates") or [], src.get("close") or []
        if dates and close:
            d, c = trim_incomplete(code, dates, close)
            lib[code] = {"dates": d, "close": c}
    return lib


def refresh(codes=None, verbose=False):
    """增量刷新真实指数库 -> (latest_map, fail_map)，按 `_universe.md` 指数代码索引。

    抓取失败保留旧节点并计入 `fails`；新建库时先播种 NDX/SPX 历史再按需联网补。
    """
    targets = list(codes) if codes else list(SOURCES)
    lib = _read(LIB)
    lib = seed_from_idxcache(lib)
    latest, fails = {}, {}
    for code in targets:
        if code not in SOURCES:
            raise KeyError(f"未知指数代码 {code}")
        old = lib.get(code) or {"dates": [], "close": []}
        try:
            kw = {}
            if SOURCES[code][0] == "tencent" and old["dates"]:
                # 腾讯按 640 根分页，增量只需最近 40 天窗口
                kw["start"] = (pd.Timestamp(old["dates"][-1]) - pd.Timedelta(days=40)).strftime("%Y%m%d")
            rows = fetch(code, **kw)
            merged = dict(zip(old["dates"], old["close"]))
            for d, c in rows:
                merged[str(d)[:10]] = float(c)      # 新日期追加，重叠日保留旧库精度
            dates = sorted(merged)
            d, c = trim_incomplete(code, dates, [merged[x] for x in dates])
            if not d:
                raise RuntimeError("裁剪后无已收盘 bar")
            lib[code] = {"dates": d, "close": c}
            latest[code] = d[-1]
        except Exception as exc:  # noqa: BLE001 - 保留旧节点，上报失败
            fails[code] = f"{type(exc).__name__}: {exc}"
            latest[code] = (old["dates"] or [""])[-1]
        if verbose:
            print(f"  {code:12s} {SOURCES[code][0]:11s} {latest[code]} "
                  f"{'OK' if code not in fails else 'FAIL ' + fails[code]}")
        time.sleep(0.05)
    _write(lib)
    return latest, fails


# ---------------------------------------------------------------- 读取
_CACHE = None


def _lib():
    global _CACHE
    if _CACHE is None:
        _CACHE = seed_from_idxcache(_read(LIB))
    return _CACHE


def series(code, as_of=None):
    """真实指数收盘 -> Series(DatetimeIndex, float64)；缺库即报错，不降级到 ETF 代理。"""
    node = _lib().get(code)
    if not node or not node.get("dates"):
        raise KeyError(f"真实指数 {code} 不在 {os.path.relpath(LIB, _ROOT)}"
                       f"（先跑 python strategies/tech_indicators/v20_vol_layer/index_data.py --refresh）")
    s = pd.Series(node["close"], index=pd.to_datetime(node["dates"]), dtype="float64").sort_index()
    if as_of is not None:
        s = s.loc[s.index <= pd.Timestamp(as_of)]
    return s.dropna()


def available():
    lib = _lib()
    return [c for c in SOURCES if len(lib.get(c, {}).get("dates") or []) > 2]


def last_date():
    lib = _lib()
    ds = [pd.Timestamp(v["dates"][-1]) for v in lib.values() if v.get("dates")]
    return max(ds) if ds else None


def main():
    if "--refresh" in sys.argv:
        print(f"刷新 {len(SOURCES)} 条真实指数 -> {os.path.relpath(LIB, _ROOT)}")
        latest, fails = refresh(verbose=True)
        print(f"完成：{len(latest) - len(fails)} 成功 · {len(fails)} 失败")
        for c, e in fails.items():
            print(f"  [失败] {c}: {e}")
    lib = _lib()
    print(f"库 {os.path.relpath(LIB, _ROOT)} · 登记 {len(SOURCES)} 条 · 有行情 {len(available())} 条 · "
          f"最新 {last_date()}")
    for c in SOURCES:
        node = lib.get(c) or {}
        ds = node.get("dates") or []
        if ds:
            print(f"  {c:12s} {SOURCES[c][0]:11s} {ds[0]} ~ {ds[-1]}  {len(ds):5d} 根")
        else:
            print(f"  {c:12s} {SOURCES[c][0]:11s} 缺失")


if __name__ == "__main__":
    main()
