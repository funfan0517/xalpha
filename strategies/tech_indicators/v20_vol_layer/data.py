# -*- coding: utf-8 -*-
"""V20 · 数据层：家族池 31 只 ETF 的**前复权收盘**（`data/market/_long_klines.json`）。

自适应波动层只需要收盘价（算 `vol20` 与 ER），不需要成交量，因此直接复用家族共享的
`_long_klines.json`（与 v17 的 `_etf_cv_klines.json` 不同 —— 那份多存了成交量、给八态用）。
池的权威源仍是 `../_pool.py`（`data/reference/_universe.md` 第三类），本模块不写死代码表。

刷新走家族公用刷新器 `data/tools/_refresh_data.py::ensure_fresh(codes=...)`：
它只写「已收盘」的 bar（15:05 前不写当日半成品），与本策略「每日收盘决策」的口径一致。
失败时保留旧缓存并在日报标注，**不降级到别的口径**（AGENTS.md §7 fail-fast）。

维护：
```powershell
python strategies/tech_indicators/v20_vol_layer/data.py                 # 只读自检
python strategies/tech_indicators/v20_vol_layer/data.py --refresh       # 走家族刷新器增量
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

import rule  # noqa: E402  本目录规则（池 + 冻结参数）

LIB = os.path.join(_DATA, "market", "_long_klines.json")
POOL = list(rule.LEG_ORDER)
CODES = list(POOL)
NAMES = dict(rule.NAMES)


# ---------------------------------------------------------------- 读取
_LIB_CACHE = None       # 进程内缓存：31 只 × 17 档回测会读库数百次，避免每次 json.load 整库


def _read_lib():
    global _LIB_CACHE
    if _LIB_CACHE is None:
        try:
            with open(LIB, encoding="utf-8") as f:
                _LIB_CACHE = json.load(f)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"读不到 {os.path.relpath(LIB, _ROOT)}: {exc}") from exc
    return _LIB_CACHE


def series_for_leg(leg, as_of=None):
    """该 ETF 的前复权收盘 -> Series(DatetimeIndex)。缺库就报错，不降级。

    `as_of` 只保留 `<= as_of` 的观测 —— 前视检验靠它把「当时能看到的数据」截断掉。
    """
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
    """代码 -> 场内名称（副本）。"""
    return dict(NAMES)


def available():
    """池内有行情的标的（按池顺序）。"""
    lib = _read_lib()
    return [c for c in CODES if c in lib and len(lib[c].get("dates") or []) > 2]


def us_signal_exec_desc():
    """报告头的「信号 / 执行」说明（函数名沿用 V10 兼容调用）。"""
    return ("信号 = **场内 ETF 前复权收盘**（`data/market/_long_klines.json`，第三类行业主题 31 只）；"
            "执行同为场内 ETF，T+1 收盘成交；**价格指数口径不含分红再投**，"
            "成本与 V10 一致（单边 0.1%）、空仓按货基 1.40% 计息")


# ---------------------------------------------------------------- 刷新
def refresh_global_index(legs=None):
    """走家族刷新器增量刷新 `_long_klines.json` -> (latest_map, fail_map)，按 code 索引。

    函数名沿用 V10（daily 扫描调用 `refresh_global_index(legs=list(POOL))`）。
    """
    global _LIB_CACHE
    import _refresh_data  # noqa: E402  家族公用刷新器（data/tools 已在 sys.path）
    codes = list(legs) if legs else list(CODES)
    latest, fails = _refresh_data.ensure_fresh(codes=codes, verbose=False)
    _LIB_CACHE = None                    # 库可能已更新，作废缓存
    return latest, fails


def refresh(*args, **kwargs):
    """别名：`--refresh` 自检用。"""
    return refresh_global_index(*args, **kwargs)


def last_date():
    lib = _read_lib()
    ds = [pd.Timestamp(v["dates"][-1]) for v in lib.values() if v.get("dates")]
    return max(ds) if ds else None


def main():
    if "--refresh" in sys.argv:
        latest, fails = refresh_global_index()
        print(f"刷新 {len(latest)} 只 · 失败 {len(fails)} 只")
        for c in sorted(fails):
            print(f"  [失败] {c}: {fails[c]}")
    print(f"库 {os.path.relpath(LIB, _ROOT)} · "
          + (f"最新 {last_date().date()}" if os.path.exists(LIB) else "缺失"))
    print(f"池 {len(CODES)} 只 · 有行情 {len(available())} 只 · 今日 {date.today()}")
    for c in available():
        s = series_for_leg(c)
        print(f"  {c:8s} {NAMES.get(c, c):16s} {s.index[0].date()} ~ "
              f"{s.index[-1].date()}  {len(s):5d} 根")


if __name__ == "__main__":
    main()
