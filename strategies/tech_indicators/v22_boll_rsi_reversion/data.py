# -*- coding: utf-8 -*-
"""v22 标的池 · 与家族统一为 `_universe.md` **第三类 A 股行业主题**（31 只场内 ETF）。

池的唯一来源 = `data/reference/_universe.md` 第三类里**有场内 ETF 对应**的行（经
`pipeline.universe.inner_rows_cats((3,))` 派生，不硬编码代码）。
2026-12-11 按用户要求从「前四类 54 只」收窄回第三类 31 只，与家族其它变种同池。
行情源 = `data/market/_long_klines.json`（前复权收盘，tech_indicators 家族标准）。

例：银行 512800 / 保险 512070 / 券商 512000 / 房地产 512200 / 基建 516970 /
半导体 512480 / 软件信创 515230 / 通信 515880 / 军工 512660 / 白酒 161725 …

改池子只改 `data/reference/_universe.md`，本文件不写死任何代码。
"""
import json
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_TI = os.path.dirname(_HERE)                       # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_TI))      # 仓库根
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pipeline import universe  # noqa: E402

CATS = (3,)                  # 家族统一池：第三类 A 股行业主题（31 只）
LK = os.path.join(_ROOT, "data", "market", "_long_klines.json")


def _rows():
    return universe.inner_rows_cats(CATS)


META = {}
for _r in _rows():
    META[_r["code"]] = dict(theme=_r["theme"], name=_r["inner_name"], idx=_r["idx"])
CODES = list(META)


def load():
    """家族全池 ETF 的收盘价 Series（前复权）。缺数据的不进入回测。"""
    with open(LK, encoding="utf-8") as f:
        lk = json.load(f)
    out = {}
    for code in CODES:
        node = lk.get(code)
        if not node or not node.get("dates"):
            continue
        idx = pd.to_datetime(node["dates"])
        out[code] = pd.Series(node["close"], index=idx, dtype="float64").sort_index()
    return out


if __name__ == "__main__":
    d = load()
    for c, s in d.items():
        print(f"{c} {META[c]['theme']:12s} {META[c]['name']:10s} "
              f"{s.index[0].date()} ~ {s.index[-1].date()} n={len(s)}")
    print(f"共 {len(d)} 只（家族池第三类 {len(CODES)} 只）")
