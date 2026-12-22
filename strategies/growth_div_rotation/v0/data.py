# -*- coding: utf-8 -*-
"""成长/红利风格轮动 · 行情抓取与缓存（数据类 → 本策略 data/ 子目录）

抓取三个指数日线收盘（成长 科创50/创业板指 + 红利 中证红利），
落本地缓存，回测与每日信号共用同一份数据（不重复联网）。

**只写已收盘 bar**（2026-12-02 修）：上游 `xa.get_daily` 在盘中会返回当天半根
（14:36 的收盘价 = 当时点位，成交量只有全天 5~6 成），而 `append_latest` 只补增量
（`date > 缓存末根`）——半根一旦写进库，第二天重抓也不会覆盖它，库里就永久留一个
盘中"收盘价"，v5 的 R 值/MA200 全程错一天且不报错。判据统一走
`data/tools/_market_clock.py`（A 股 15:05，含 5 分钟缓冲）。

用法: python strategies/growth_div_rotation/v0/data.py [--refresh]
"""
import io
import json
import os
import sys

if not isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_DIR)))   # v0 -> 家族 -> strategies -> 仓库根
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd  # noqa: E402

import rule  # noqa: E402

CACHE = os.path.join(_DIR, "data", "_gd_index_klines.json")


def _clock():
    """按**路径**加载 `data/tools/_market_clock.py`（「这根 bar 收盘了吗」的唯一判据）。

    不写成 `import _market_clock`：那要把 `data/` 挂到 sys.path，而本脚本的
    `import rule` / `import data` 依赖 `sys.path[0]` 是本策略目录（仓库里有 5 个 `data.py`）。
    """
    name = "_xalpha_market_clock_gd"
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    import importlib.util
    path = os.path.join(_ROOT, "data", "tools", "_market_clock.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


def _sh(code):
    return rule.index_prefix(code)


# 起点回补到创业板指上市（2010-06-01，基日 2010-05-31 基点 1000），
# 对齐用户手册/视频的回测区间 2010-06~（196 个月、每月 1000 元），使两个变种可同窗对比。
DEFAULT_START = "2010-06-01"


def _fetch_qq(code, start=DEFAULT_START):
    """雪球 cookie 失效时的腾讯 fqkline 回退源 -> DataFrame(date, close)。

    腾讯前复权日线列序为 `date,open,close,high,low,volume`，单次最多 640 根，
    向前分页直到覆盖 `start`；符号由 `rule.index_prefix` 决定（SZ399006 -> sz399006）。
    """
    import datetime as _dt
    import requests

    sym = _sh(code).lower()
    beg = (start or DEFAULT_START).replace("-", "")
    beg_date = f"{beg[:4]}-{beg[4:6]}-{beg[6:]}"
    rows = []
    end_date = None
    for _ in range(30):
        cur = end_date or ""
        r = requests.get(
            "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get",
            params={"param": f"{sym},day,{beg_date},{cur},640,qfq"},
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://quote.qq.com/"},
            timeout=20,
        )
        node = (r.json().get("data") or {}).get(sym) or {}
        part = node.get("qfqday") or node.get("day") or []
        if not part:
            break
        rows = part + rows
        if len(part) < 640:
            break
        first = str(part[0][0])
        if first <= beg_date:
            break
        end_date = (_dt.datetime.strptime(first, "%Y-%m-%d") - _dt.timedelta(days=1)).strftime("%Y-%m-%d")
    if not rows:
        raise RuntimeError(f"{code} 腾讯返回空")
    return pd.DataFrame({"date": [x[0] for x in rows], "close": [float(x[2]) for x in rows]})


def fetch_index(code, start=DEFAULT_START):
    """单指数日线 -> DataFrame(date, close)；先雪球，cookie/反爬失效回退腾讯 fqkline。"""
    import xalpha as xa
    df = None
    try:
        df = xa.get_daily(_sh(code), start=start)
    except Exception:                     # noqa: BLE001 - 雪球 token 失效/反爬时走回退源
        df = None
    if df is None or not len(df):
        df = _fetch_qq(code, start=start)
    df = df.dropna(subset=["close"]).sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "close"]].astype({"close": float})


def load_cache():
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding="utf-8"))
    return {}


def save_cache(d):
    """落盘前统一丢掉尾部未收盘 bar（兜底：调用方漏判也不会把半根写进库）。"""
    before = {c: len(n.get("dates") or []) for c, n in d.items()}
    lib = _clock().trim_incomplete(d)
    for c, n in lib.items():
        cut = before.get(c, 0) - len(n.get("dates") or [])
        if cut > 0:
            print(f"[trim] {c} 尾部 {cut} 根未收盘 bar 不入库（末日 {n['dates'][-1] if n['dates'] else '—'}）")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    json.dump(lib, open(CACHE, "w", encoding="utf-8"), ensure_ascii=False)


def refresh(start=DEFAULT_START, codes=None):
    """拉取并合并缓存；codes 缺省为 [成长默认, 红利, 创业板指(备选)]。"""
    codes = codes or [rule.GROWTH_INDEX, rule.DIV_INDEX, rule.ALT_INDEX]
    cache = load_cache()
    for code in codes:
        try:
            df = fetch_index(code, start=start)
            cache[code] = {
                "name": (rule.GROWTH_NAME if code == rule.GROWTH_INDEX
                         else rule.ALT_NAME if code == rule.ALT_INDEX
                         else rule.DIV_NAME),
                "dates": [d.strftime("%Y-%m-%d") for d in df["date"]],
                "close": df["close"].tolist(),
            }
            print(f"[ok] {code} {cache[code]['name']}: {len(df)} bars "
                  f"{cache[code]['dates'][0]}~{cache[code]['dates'][-1]}")
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {code}: {type(e).__name__}: {str(e)[:160]}")
    save_cache(cache)
    return cache


def load_wide(codes=None):
    """缓存 -> 对齐的收盘宽表（index=日期, columns=code）。

    codes 顺序给出；缺数据或长度不足返回空 DataFrame（调用方自行判空）。
    """
    cache = load_cache()
    codes = codes or [rule.GROWTH_INDEX, rule.DIV_INDEX, rule.STAR50_INDEX]
    series = {}
    for code in codes:
        d = cache.get(code)
        if not d or len(d["close"]) < 30:
            continue
        s = pd.Series(d["close"], index=pd.to_datetime(d["dates"]), dtype=float)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        series[code] = s
    if not series:
        return pd.DataFrame()
    return pd.DataFrame(series).sort_index().ffill()


def append_latest():
    """每日信号前刷新最新若干 bar（仅补增量，不重抓全量）。

    只补**已收盘**的 bar：盘中跑（14:xx）上游会给一根「收盘价 = 当时点位」的半根，
    补进库就永久留下（下次 `start=last` 从它开始，`date > last` 永远拿不到真收盘）。
    """
    cache = load_cache()
    mc = _clock()
    changed = False
    for code in [rule.GROWTH_INDEX, rule.DIV_INDEX, rule.ALT_INDEX]:
        if code not in cache:
            continue
        last = cache[code]["dates"][-1]
        try:
            df = fetch_index(code, start=last)
            new_rows = df[df["date"] > pd.Timestamp(last)]
            rows = [(d, c) for d, c in zip(new_rows["date"], new_rows["close"])
                    if mc.bar_closed(code, d)]
            if len(rows) < len(new_rows):
                print(f"[wait] {code} 今日 bar 未收盘，{len(new_rows) - len(rows)} 根不入库"
                      f"（A股 15:05 之后才算收盘）")
            if rows:
                cache[code]["dates"] += [d.strftime("%Y-%m-%d") for d, _ in rows]
                cache[code]["close"] += [float(c) for _, c in rows]
                changed = True
                print(f"[+{len(rows)}] {code} -> {cache[code]['dates'][-1]}")
        except Exception as e:  # noqa: BLE001
            print(f"[skip] {code} 增量刷新失败: {type(e).__name__}: {str(e)[:120]}")
    if changed:
        save_cache(cache)
    return cache


if __name__ == "__main__":
    if "--refresh" in sys.argv or not os.path.exists(CACHE):
        refresh()
    else:
        append_latest()
