# -*- coding: utf-8 -*-
"""研究对比用的「指数口径冻结快照」加载器（供 rule_full 指数口径使用）。

数据源与 `rule_full/_rule_compare_index.py` 一致：
- 标的：`data/reference/_universe.md` 第三类「A 股行业主题」31 只场内 ETF 对应的**场内指数**；
- 取数/清洗/指标：复用 `_rule_compare_index.fetch_index` / `build_indicator_row`
  （中证/国证官方或新浪回退；剔除发布前稀疏占位行）；
- 冻结：所有指数裁到 CUTOFF（2026-12-17，与 `_frozen_load.CUTOFF` 同一已收盘日）；
- 缓存：首次联网拉取后写入 `rule_full/_index_klines.json`，之后默认读缓存（不联网）；
  `refresh=True` 强制重抓。

⚠ 指数口径边界：指数为价格指数（不含分红）；成交量为成分股合计口径；
v4/v6/v17 量能判断与 v17 按 ETF 代码配置的参数未按指数重标。

用法：from _frozen_load_index import index_load
      ind, lk, meta = index_load()
"""
from __future__ import annotations

import io
import json
import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))            # research
_RULE = os.path.join(_HERE, "rule_full")
_PARENT = os.path.dirname(_HERE)                              # strategies/tech_indicators
for _p in (_HERE, _RULE, _PARENT, os.path.dirname(_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _rule_compare_index as RCI  # noqa: E402

CUTOFF = "2026-12-17"
SNAP = os.path.join(_HERE, "rule_full", "_index_klines.json")


def _load_snap(cutoff):
    """读本地快照；若快照冻结日早于 cutoff，返回空（缺项会按需联网补齐）。"""
    if not os.path.exists(SNAP):
        return {}
    with io.open(SNAP, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return {}
    sc = str(raw.get("_meta", {}).get("cutoff", ""))
    if sc and sc < cutoff:
        return {}
    return raw.get("data", raw)


def _save_snap(data, cutoff):
    os.makedirs(os.path.dirname(SNAP), exist_ok=True)
    obj = {
        "_meta": {
            "cutoff": cutoff,
            "source": "rule_full/_rule_compare_index.py (fetch_index/build_indicator_row)",
            "note": "指数口径：价格指数（不含分红），成交量=成分股合计口径",
        },
        "data": data,
    }
    with io.open(SNAP, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False)


def _cut(dates, close, volume, cutoff):
    keep = [i for i, d in enumerate(dates) if str(d)[:10] <= cutoff]
    return ([dates[i] for i in keep],
            [close[i] for i in keep],
            [volume[i] for i in keep])


def _fetch_rec(sp, cutoff):
    df, src = RCI.fetch_index(sp["index_code"])
    df = df[df["date"].astype(str).str[:10] <= cutoff].reset_index(drop=True)
    if len(df) < RCI.MIN_BARS:
        raise RuntimeError(
            f"{sp['etf_code']} {sp['index_code']} 指数裁剪到 {cutoff} 后 bars={len(df)}<{RCI.MIN_BARS}")
    return {
        "dates": df["date"].astype(str).tolist(),
        "close": [float(x) for x in df["close"]],
        "volume": [int(round(float(x))) for x in df["volume"]],
        "source": src,
        "index_code": sp["index_code"],
        "index_name": sp["index_name"],
        "etf_code": sp["etf_code"],
        "etf_name": sp["etf_name"],
        "theme": sp["theme"],
    }


def index_load(cutoff=CUTOFF, refresh=False):
    """返回裁剪到 cutoff 的指数口径 (ind, lk, meta)；优先读本地快照，缺项才联网。"""
    specs = RCI.parse_universe()
    if len(specs) != 31:
        raise RuntimeError(f"期望 31 只行业标的，实际解析到 {len(specs)}")
    data = {} if refresh else _load_snap(cutoff)
    dirty = False
    for sp in specs:
        code = sp["etf_code"]
        if code in data and not refresh:
            continue
        print(f"[frozen_load_index] fetch {code} {sp['index_name']}({sp['index_code']}) ...", flush=True)
        data[code] = _fetch_rec(sp, cutoff)
        dirty = True
    if dirty:
        _save_snap(data, cutoff)

    ind, lk, meta = {}, {}, {}
    for sp in specs:
        code = sp["etf_code"]
        rec = data[code]
        dates, close, volume = _cut(rec["dates"], rec["close"], rec["volume"], cutoff)
        df = pd.DataFrame({"date": dates, "close": close, "volume": volume})
        r, dates2, close2 = RCI.build_indicator_row(df)
        ind[code] = r
        lk[code] = {"dates": dates2, "close": close2}
        meta[code] = dict(
            proxy=True,
            index_code=sp["index_code"],
            index_name=sp["index_name"],
            index_source=rec.get("source", ""),
            index_bars=len(df),
            index_first=dates2[0],
            index_last=dates2[-1],
            etf_code=code,
            etf_name=sp["etf_name"],
            theme=sp["theme"],
        )
    ends = sorted({str(v["dates"][-1])[:10] for v in lk.values() if v.get("dates")})
    print(f"[frozen_load_index] cutoff={cutoff} · 标的 {len(ind)} · 末尾日期集合={ends}")
    return ind, lk, meta
