# -*- coding: utf-8 -*-
"""V20 · 数据层：31 只 ETF 前复权收盘 + 21 条真实指数收盘。

自适应波动层只需要收盘价（算 `vol20` 与 ER），不需要成交量：

| 段 | 数据源 | 用途 |
|---|---|---|
| 原第三类 31 只行业 ETF | `data/market/_long_klines.json` | 场内 ETF 前复权收盘（与 V10 副本一致） |
| 新增第一/二类 21 条真实指数 | `index_data.py` → `data/market/_universe_index_klines.json` | 信号价 = 真实指数收盘（中证官网 / 新浪 / 腾讯，按 `_universe.md` 指数代码） |

池的权威源仍是 `rule.py`（由 `_pool.py` 与 `_universe.md` 派生），本模块不写死代码表。
刷新分两路：ETF 走家族 `data/tools/_refresh_data.py::ensure_fresh()`，真实指数走
`index_data.refresh()`；两者都只写「已收盘」的 bar（15:05 / 16:05 / 美股次日 05:05）。
失败时保留旧缓存并在日报标注，**不降级到别的口径**（AGENTS.md §7 fail-fast）。

维护：
```powershell
python strategies/tech_indicators/v20_vol_layer/data.py                 # 只读自检
python strategies/tech_indicators/v20_vol_layer/data.py --refresh       # 两路增量刷新
```
机械规则输出，非投资建议。
"""
import json
import os
import sys
from datetime import date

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
_TOOLS = os.path.join(_DATA, "tools")
for _p in (_HERE, _PARENT, _STRAT, _ROOT, _TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import index_data  # noqa: E402  真实指数数据层（21 条）
import rule  # noqa: E402  本目录规则（池 + 冻结参数）

LIB = os.path.join(_DATA, "market", "_long_klines.json")
POOL = list(rule.LEG_ORDER)
CODES = list(POOL)
ETF_CODES = list(rule.ETF_ORDER)
INDEX_CODES = list(rule.INDEX_ORDER)
NAMES = dict(rule.NAMES)


# ---------------------------------------------------------------- 读取
_LIB_CACHE = None       # 进程内缓存：52 只 × 4 档回测会读库多次，避免每次 json.load 整库


def _read_lib():
    global _LIB_CACHE
    if _LIB_CACHE is None:
        try:
            with open(LIB, encoding="utf-8") as f:
                _LIB_CACHE = json.load(f)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"读不到 {os.path.relpath(LIB, _ROOT)}: {exc}") from exc
    return _LIB_CACHE


def _is_index(leg):
    return str(leg) in rule.INDEX_ORDER


def series_for_leg(leg, as_of=None):
    """该标的的收盘价 -> Series(DatetimeIndex)。缺库就报错，不降级。

    新增 21 只走 `index_data.series()` 真实指数收盘；原 31 只走 `_long_klines.json`
    场内 ETF 前复权收盘。`as_of` 只保留 `<= as_of` 的观测（前视检验用）。
    """
    if _is_index(leg):
        return index_data.series(str(leg), as_of=as_of)
    code = str(leg)
    node = _read_lib().get(code)
    if not node or not node.get("dates"):
        raise KeyError(f"{code} 不在 {os.path.relpath(LIB, _ROOT)}"
                       f"（先跑 python data/tools/_refresh_data.py --full 或本模块 --refresh）")
    s = pd.Series(node["close"], index=pd.to_datetime(node["dates"]), dtype="float64").sort_index()
    if as_of is not None:
        s = s.loc[s.index <= pd.Timestamp(as_of)]
    return s.dropna()


def frame(code):
    """单码 -> DataFrame(close)，与 `series_for_leg` 同源。"""
    return series_for_leg(code).to_frame("close")


def names():
    """代码 -> 名称（副本）。"""
    return dict(NAMES)


def available():
    """池内有行情的标的（按池顺序）。"""
    lib = _read_lib()
    idx_ok = set(index_data.available())
    return [c for c in CODES
            if (c in idx_ok if _is_index(c)
                else c in lib and len(lib[c].get("dates") or []) > 2)]


def us_signal_exec_desc(cost_txt=None):
    """报告头的「信号 / 执行」说明（函数名沿用 V10 兼容调用）。

    `cost_txt` 可覆盖成本表述（V20 回测按场外 7 日内 1.5% 赎回费、其余 0 口径）。
    """
    cost = "成本与 V10 一致（单边 0.1%）" if cost_txt is None else str(cost_txt)
    return ("信号 = **原 31 只行业 ETF 前复权收盘**（`data/market/_long_klines.json`）"
            " + **新增 21 只真实指数收盘**（`data/market/_universe_index_klines.json`，"
            "按 `_universe.md` 指数代码，第一/二类 101–113、201–210 除去 203/204/211–213）；"
            "执行 = 原 31 只场内 ETF / 新 21 只场外基金（`off_code`，有场内代理者另记）；"
            "T+1 收盘成交；**价格指数口径不含分红再投**，" + cost + "、"
            "空仓按货基 1.40% 计息")


# ---------------------------------------------------------------- 刷新
def refresh_global_index(legs=None):
    """两路增量刷新 -> (latest_map, fail_map)，按 leg 索引。

    函数名沿用 V10（daily 扫描调用 `refresh_global_index(legs=list(POOL))`）。
    """
    global _LIB_CACHE
    import _refresh_data  # noqa: E402  家族公用刷新器（data/tools 已在 sys.path）
    targets = list(legs) if legs else list(CODES)
    etfs = [c for c in targets if not _is_index(c)]
    indices = [c for c in targets if _is_index(c)]
    latest, fails = {}, {}
    if etfs:
        le, fe = _refresh_data.ensure_fresh(codes=etfs, verbose=False)
        latest.update({k: v for k, v in le.items() if k in etfs})
        fails.update({k: v for k, v in fe.items() if k in etfs})
    if indices:
        li, fi = index_data.refresh(codes=indices)
        latest.update(li)
        fails.update(fi)
    _LIB_CACHE = None                    # 库可能已更新，作废缓存
    return latest, fails


def refresh(*args, **kwargs):
    """别名：`--refresh` 自检用。"""
    return refresh_global_index(*args, **kwargs)


def last_date():
    ds = [pd.Timestamp(v["dates"][-1]) for v in _read_lib().values() if v.get("dates")]
    li = index_data.last_date()
    if li is not None:
        ds.append(li)
    return max(ds) if ds else None


def main():
    if "--refresh" in sys.argv:
        latest, fails = refresh_global_index()
        print(f"刷新 {len(latest)} 只 · 失败 {len(fails)} 只")
        for c in sorted(fails):
            print(f"  [失败] {c}: {fails[c]}")
    print(f"库 {os.path.relpath(LIB, _ROOT)} + {os.path.relpath(index_data.LIB, _ROOT)} · "
          + (f"最新 {last_date().date()}" if last_date() else "缺失"))
    print(f"池 {len(CODES)} 只（ETF {len(ETF_CODES)} + 真实指数 {len(INDEX_CODES)}）· "
          f"有行情 {len(available())} 只 · 今日 {date.today()}")
    for c in available():
        s = series_for_leg(c)
        tag = "IDX " if _is_index(c) else "ETF "
        print(f"  {tag} {c:12s} {NAMES.get(c, c):16s} {s.index[0].date()} ~ "
              f"{s.index[-1].date()}  {len(s):5d} 根")


if __name__ == "__main__":
    main()
