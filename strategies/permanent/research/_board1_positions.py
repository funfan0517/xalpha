# -*- coding: utf-8 -*-
"""为板块1「总策略」卡生成仓位目录 JSON（data/digest/board1/_core_board1_positions.json）。

人类维护源 = data/digest/board1/_core_board1_picks.md（指定清单前 5 列 + 维护规则）。
本脚本按每条标的的「策略来源」解析今日执行仓位：
- `板块2主策略`：读 strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md 该腿主策略名，再读
  strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json 取该主策略的 today / 指标 / 行情截止；
  六条波动腿（ndx/spx/gold/a500/kc/hs300）一律如此 —— 板块2 主策略改了，板块1 自动跟随。
- `v7_risk_budget` / `v4_rsi` / `现金腿`：读各策略 daily 产物（与板块6/板块4 同尺对账）。

目录 JSON 只存「渲染所需的最小事实」（基准%、策略名、当前/目标仓位、信号日、下单标的拆分等）；
`pipeline/daily_digest.py::parse_permanent` 在渲染期直接读它，不导入研究引擎（保持看板轻量），
与板块2 `_board2_positions.py` 的分工一致。

用法：python strategies/permanent/research/_board1_positions.py
产物：data/digest/board1/_core_board1_positions.json + 同表 AUTO-DATA 区块
"""
from __future__ import annotations

import io
import json
import os
import re
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../strategies/permanent/research
_PERM = os.path.dirname(_HERE)                              # .../strategies/permanent
_VL = os.path.dirname(_PERM)                                # .../strategies
_ROOT = os.path.dirname(_VL)                                # 仓库根 g:/xalpha
_D1 = os.path.join(_ROOT, "data", "digest", "board1")
_B2_SPEC = os.path.join(_ROOT, "strategies", "vol_legs", "research", "specified_strategy")
_PICKS = os.path.join(_D1, "_core_board1_picks.md")
_CATALOG = os.path.join(_D1, "_core_board1_positions.json")
_B2_PICKS = os.path.join(_B2_SPEC, "_vol_board2_picks.md")
_B2_CAT = os.path.join(_B2_SPEC, "_vol_board2_positions.json")
_SIG = os.path.join(_PERM, "daily", "_permanent_signal.json")
_V7 = os.path.join(_ROOT, "strategies", "bond_cash", "v7_risk_budget", "daily", "_v7_daily.json")
_V4 = os.path.join(_ROOT, "strategies", "dividend", "v4_rsi", "daily", "_v4_signal.json")

# 板块1 leg -> 板块2 leg（科创50 在板块1 简写 kc）
_TO_B2 = {"ndx": "ndx", "spx": "spx", "gold": "gold",
          "a500": "a500", "kc": "kc50", "hs300": "hs300"}
# 与 daily_digest._PERM_V7_NAMES 同源（产物里只有代码）
_V7_NAMES = {"003376": "广发7-10年国开A", "001512": "易方达中债3-5年国债A",
             "002864": "广发安泽短债A", "000032": "易方达信用债A",
             "470058": "汇添富可转债A", "000198": "余额宝", "014437": "存单AAA 7天"}
# 单标的腿的实际下单标的（与 daily_digest._PERM_FUNDS 同源）
_FUNDS = {
    "ndx": [("270042", "广发纳斯达克100ETF联接(QDII)A")],
    "spx": [("017641", "摩根标普500指数(QDII)人民币A")],
    "gold": [("000216", "华安黄金ETF联接A")],
    "a500": [("023299", "汇添富中证A500指数增强C")],
    "kc": [("011609", "易方达上证科创板50ETF联接C")],
    "hs300": [("006131", "华泰柏瑞沪深300ETF联接C")],
}


def _read(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


def _json(path):
    return json.loads(_read(path))


def _pct(v):
    return f"{round(float(v), 2):g}%"


def parse_picks():
    """读板块1 picks MD 指定清单 -> 有序 [(key, name, base_pct, source, note)]。"""
    out = []
    in_tbl = False
    for line in _read(_PICKS).splitlines():
        s = line.strip()
        if s.startswith("<!-- AUTO-DATA:BEGIN"):
            break
        if not s.startswith("|"):
            in_tbl = False
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 5 and cells[1] == "leg" and "策略来源" in cells[3]:
            in_tbl = True
            continue
        if not in_tbl or len(cells) < 5 or cells[1].startswith("-"):
            continue
        name, key, base, source, note = cells[:5]
        out.append((key, name, float(base), source, note))
    return out


def parse_b2_picks():
    """读板块2 picks MD -> {leg: main_strategy}。"""
    out = {}
    in_tbl = False
    for line in _read(_B2_PICKS).splitlines():
        s = line.strip()
        if s.startswith("<!-- AUTO-DATA:BEGIN"):
            break
        if not s.startswith("|"):
            in_tbl = False
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 5 and cells[1] == "leg" and "主策略" in cells[2]:
            in_tbl = True
            continue
        if not in_tbl or len(cells) < 5 or cells[1].startswith("-"):
            continue
        out[cells[1]] = cells[2]
    return out


def _units(key, source, b2_main, b2_cat, v7, v4):
    """-> [(代码, 名称, 腿内权重)]：该腿实际下单标的。"""
    if source == "v7_risk_budget":
        pp = {str(c): float(v or 0) for c, v in (v7.get("leg_held") or {}).items()}
        quota = float(v7.get("bond_pp") or 0) or (sum(pp.values()) or 1.0)
        return [(c, _V7_NAMES.get(c, ""), pp[c] / quota)
                for c in sorted(pp, key=lambda x: -pp[x]) if pp[c] > 0]
    if source == "现金腿":
        quota = float(v7.get("cash_pp") or 0) or 1.0
        return [(str(r["code"]), _V7_NAMES.get(str(r["code"]), str(r.get("name") or "")),
                 float(r.get("pp") or 0) / quota)
                for r in (v7.get("rows") or [])
                if r.get("role") == "现金腿" and r.get("code")]
    if source == "v4_rsi":
        pos = [p for p in (v4.get("positions") or []) if p.get("code")]
        tot = sum(float(p.get("weight") or 0) for p in pos) or 1.0
        return [(str(p["code"]), str(p.get("name") or ""),
                 float(p.get("weight") or 0) / tot) for p in pos]
    # 板块2主策略：跟随 board2 主策略，下单标的用板块1 的场外基金
    return [(c, n, 1.0) for c, n in _FUNDS.get(key, [])]


def run():
    picks = parse_picks()
    b2p = parse_b2_picks()
    b2cat = _json(_B2_CAT)
    b2legs = b2cat.get("legs") or {}
    sig = _json(_SIG)
    base = sig.get("base") or {}
    v7 = _json(_V7)
    v4 = _json(_V4)

    items, warns = [], []
    for key, name, base_pick, source, note in picks:
        b = float(base.get(key) or 0)
        if abs(b - base_pick) > 1e-9:
            warns.append(f"{key}: picks 基准% {base_pick} != signal {b}，取 signal")
        if b <= 0:
            continue
        layer, cur, tgt, as_of, detail = "", 1.0, 1.0, None, ""
        if source == "板块2主策略":
            leg = _TO_B2.get(key)
            main = b2p.get(leg) if leg else None
            if not main:
                raise KeyError(f"板块2 picks 缺 {leg} 主策略（板块1 {key}）")
            d = (b2legs.get(leg) or {}).get(main)
            if d is None:
                raise KeyError(f"板块2 目录缺 {leg}:{main}")
            cur = tgt = float(d.get("today") or 0)
            as_of = d.get("cutoff") or b2cat.get("as_of")
            layer = d.get("layer") or ""
            detail = f"board2主策略 {main}"
        elif source == "v7_risk_budget":
            as_of = v7.get("as_of")
            detail = "债腿内部 ERC，整体满仓"
        elif source == "v4_rsi":
            cur = tgt = float(v4.get("mult") or 0)
            as_of = v4.get("as_of")
            codes = "/".join(str(p.get("code", "")) for p in (v4.get("positions") or []))
            detail = f"{v4.get('tier', '—')} · {codes}"
        elif source == "现金腿":
            detail = "无价格信号，恒 100%"
        else:
            raise ValueError(f"未知策略来源：{key} -> {source}")
        units = _units(key, source, None, b2legs, v7, v4)
        items.append(dict(key=key, name=name, base=b, source=source, layer=layer,
                          strat=detail, units=units, cur=cur, tgt=tgt, as_of=as_of,
                          note=note))

    dates = [str(x["as_of"]) for x in items if x.get("as_of")]
    as_of = max(dates) if dates else None
    data = ""
    if dates:
        lo, hi = min(dates), max(dates)
        data = f"各腿信号日 {hi}" if lo == hi else f"各腿信号日 {lo} ~ {hi}（最旧 {lo}）"
    catalog = dict(
        generated=str(date.today()), as_of=as_of, source_md="data/digest/board1/_core_board1_picks.md",
        b2_source="strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md + strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json",
        base_source="strategies/permanent/daily/_permanent_signal.json",
        data=data, warns=warns, items=items,
    )
    with io.open(_CATALOG, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[board1_positions] {len(items)} items -> {_CATALOG}")
    for w in warns:
        print(f"[board1_positions] WARN {w}")
    render_md(catalog)
    return catalog


def render_md(catalog):
    """刷新 picks MD 的 AUTO-DATA 区块（可读镜像，勿手改）。"""
    L = ["<!-- AUTO-DATA:BEGIN 由 _board1_positions.py 生成，勿手改 -->",
         f"> 自动生成 {catalog['generated']} · 行情截止 {catalog.get('as_of') or '—'} · "
         "六条波动腿跟随 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md` 主策略 · "
         "仓位取自 `strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json`。", "",
         "## 已解析仓位（各腿基准% × 主策略仓位）", "",
         "| 标的 | leg | 基准% | 策略来源 | 今日仓位 | 信号日 | 总占比 |",
         "|---|---|---|---|---:|---|---:|"]
    for x in catalog["items"]:
        L.append(f"| {x['name']} | {x['key']} | {_pct(x['base'])} | {x['source']} | "
                 f"{_pct(x['cur'] * 100)} | {x.get('as_of') or '—'} | "
                 f"{_pct(x['base'] * x['cur'])} |")
    for w in catalog.get("warns", []):
        L.append(f"> ⚠ {w}")
    L += ["", "<!-- AUTO-DATA:END -->"]
    block = "\n".join(L)
    txt = _read(_PICKS)
    pat = re.compile(r"<!-- AUTO-DATA:BEGIN.*?<!-- AUTO-DATA:END -->", re.S)
    txt = pat.sub(lambda _m: block, txt) if pat.search(txt) else txt.rstrip() + "\n\n" + block + "\n"
    with io.open(_PICKS, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[board1_positions] MD AUTO-DATA -> {_PICKS}")


if __name__ == "__main__":
    run()
