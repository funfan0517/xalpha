# -*- coding: utf-8 -*-
"""「指数口径」加载器（供 rule_full 指数口径使用，每日取最新已收盘日）。

数据源与 `rule_full/_rule_compare_index.py` 一致：
- 标的：`data/reference/_universe.md` 第三类「A 股行业主题」31 只场内 ETF 对应的**场内指数**；
- 取数/清洗/指标：复用 `_rule_compare_index.fetch_index` / `build_indicator_row`
  （中证/国证官方或新浪回退；剔除发布前稀疏占位行）；
- 截止日：不再写死冻结日 —— `latest_closed_cutoff()` 从本地行情库按
  `data/tools/_market_clock.py`（A 股 15:05）取全池共同的最新已收盘交易日，
  保证每日操作报告用当天最新已收盘数据，且绝不引入盘中半根；
- 末根外推：部分中证 `.CSI` 指数官方源比 ETF 晚 1~2 日更新（新浪无对应代码），
  `index_load` 用对应 ETF 的日收益率把指数末根补齐到 cutoff（volume 沿用末根，
  避免虚假量能信号；代理误差约 0.1~0.3pp/日，与板块2 v2/v3 的 ETF 外推先例一致），
  并在 meta 标 `tail_extended`，报告抬头注明外推只数；
- 缓存：联网拉取后写入 `rule_full/_index_klines.json`；缓存 cutoff 落后于
  最新已收盘日时自动重抓补齐，`refresh=True` 强制重抓。

⚠ 指数口径边界：指数为价格指数（不含分红）；成交量为成分股合计口径；
v4/v6/v17 量能判断与 v17 按 ETF 代码配置的参数未按指数重标。

用法：from _frozen_load_index import CUTOFF, index_load, latest_closed_cutoff
      ind, lk, meta = index_load()
"""
from __future__ import annotations

import io
import json
import os
import re
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))            # research
_RULE = os.path.join(_HERE, "rule_full")
_PARENT = os.path.dirname(_HERE)                              # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_PARENT))             # 仓库根
_TOOLS = os.path.join(_ROOT, "data", "tools")
for _p in (_HERE, _RULE, _PARENT, os.path.dirname(_PARENT), _TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _market_clock as mc  # noqa: E402
import _rule_compare_index as RCI  # noqa: E402

SNAP = os.path.join(_HERE, "rule_full", "_index_klines.json")
_LONG = os.path.join(_ROOT, "data", "market", "_long_klines.json")


def latest_closed_cutoff():
    """全池共同的最新已收盘交易日（A 股 15:05 判据）——读本地行情库，不联网。

    `scan.py --force` 每日刷新 `_long_klines.json` 且已按 `_market_clock` 裁掉未收盘
    bar；这里取所有 A 股场内 ETF 末根已收盘日的最小值，确保全池都有这一根、且不是半根。
    """
    if not os.path.exists(_LONG):
        raise RuntimeError(f"本地行情库缺失，无法确定最新已完成收盘日：{_LONG}")
    with io.open(_LONG, encoding="utf-8") as f:
        raw = json.load(f)
    ends = []
    for code, node in raw.items():
        if not re.fullmatch(r"\d{6}", str(code)):
            continue
        dates = (node or {}).get("dates") or []
        if not dates:
            continue
        k = mc.last_closed_index(code, dates)
        if k >= 0:
            ends.append(str(dates[k])[:10])
    if not ends:
        raise RuntimeError(f"本地行情库无已收盘 A 股 bar：{_LONG}")
    return min(ends)


CUTOFF = latest_closed_cutoff()


def _load_snap(cutoff):
    """读本地快照；若快照截止日早于 cutoff，返回空（缺项会按需联网补齐）。"""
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


def _extend_tail(rec, cutoff, etf_lib):
    """指数官方源末根 < cutoff 时，用对应 ETF 日收益率把 close 外推到 cutoff。

    volume 沿用末根（指数 volume 是成分股合计口径，无 ETF 对应量，避免虚假量能信号）。
    返回 (新 rec, 是否外推)。外推只发生在末根落后时，且只补 cutoff 之前的已收盘日。
    """
    dates = rec["dates"]
    if str(dates[-1])[:10] >= cutoff:
        return rec, False
    etf = etf_lib.get(rec["etf_code"]) or {}
    edates = [str(x)[:10] for x in (etf.get("dates") or [])]
    eclose = [float(x) for x in (etf.get("close") or [])]
    emap = dict(zip(edates, eclose))
    last = str(dates[-1])[:10]
    if last not in emap or emap[last] <= 0:
        return rec, False
    ratio = 1.0
    new_close, new_dates = list(rec["close"]), list(dates)
    for d in edates:
        if d <= last or d > cutoff:
            continue
        if emap.get(d) and emap[last] > 0:
            ratio *= emap[d] / emap[last]
            new_dates.append(d)
            new_close.append(float(rec["close"][-1]) * ratio)
            emap = {**emap, last: emap[d]}   # 下一日以前一日 ETF close 为基准
            last = d
    if len(new_dates) <= len(dates):
        return rec, False
    out = {**rec, "dates": new_dates, "close": new_close,
           "volume": list(rec["volume"]) + [rec["volume"][-1]] * (len(new_dates) - len(dates)),
           "tail_extended": True}
    return out, True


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


def index_load(cutoff=None, refresh=False):
    """返回裁剪到 cutoff 的指数口径 (ind, lk, meta)；默认最新已收盘日，快照落后才联网补齐。"""
    cutoff = cutoff or latest_closed_cutoff()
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
    # 官方源滞后的标的用 ETF 收益率把末根补齐到 cutoff（每日最新；见模块 docstring）
    with io.open(_LONG, encoding="utf-8") as f:
        etf_lib = json.load(f)
    extended = []
    for code, rec in data.items():
        data[code], did = _extend_tail(rec, cutoff, etf_lib)
        if did:
            extended.append(code)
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
            tail_extended=bool(rec.get("tail_extended")),
            index_bars=len(df),
            index_first=dates2[0],
            index_last=dates2[-1],
            etf_code=code,
            etf_name=sp["etf_name"],
            theme=sp["theme"],
        )
    ends = sorted({str(v["dates"][-1])[:10] for v in lk.values() if v.get("dates")})
    print(f"[frozen_load_index] cutoff={cutoff} · 标的 {len(ind)} · 末尾日期集合={ends} · "
          f"ETF 外推补齐 {len(extended)} 只")
    return ind, lk, meta
