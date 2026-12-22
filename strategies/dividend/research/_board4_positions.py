# -*- coding: utf-8 -*-
"""为板块4「稳健红利」卡生成保留策略的今日仓位目录。

data/digest/board4/_div_board4_picks.md 是人类维护的保留策略清单；
本脚本按每行的「策略来源」读该策略的每日快照，解析成目录 JSON：
data/digest/board4/_div_board4_positions.json，供 pipeline/daily_digest.py::parse_dividend
与 parse_dividend_v9 渲染期直接读取（不重算策略，保持看板轻量），与板块1 `_board1_positions.py`、
板块2 `_board2_positions.py`、板块3 `_board3_positions.py`、板块5 `_board5_positions.py`、
板块6 `_board6_positions.py` 的分工一致。

板块4 自 2026-12-21 起保留两行：
- 红利 V4 · RSI14 择时（dividend）：10 只池，取 RSI 最低 2 只等权；
- 红利 V9 · 五因子估值温度（dividend_v9）：6 只估值 + 4 只 † 价格温度，只给额度参考。

用法：python strategies/dividend/research/_board4_positions.py
产物：data/digest/board4/_div_board4_positions.json + 同表 AUTO-DATA 区块
"""
from __future__ import annotations

import io
import json
import os
import re
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../strategies/dividend/research
_DIV = os.path.dirname(_HERE)                               # .../strategies/dividend
_ROOT = os.path.dirname(os.path.dirname(_DIV))              # 仓库根 g:/xalpha
_D4 = os.path.join(_ROOT, "data", "digest", "board4")
_PICKS = os.path.join(_D4, "_div_board4_picks.md")
_CATALOG = os.path.join(_D4, "_div_board4_positions.json")


def _read(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


def _json(path):
    return json.loads(_read(path))


def parse_picks():
    """读板块4 picks MD 指定清单 -> 有序 [(策略名, key, 来源相对路径, 备注)]。"""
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
        if len(cells) >= 4 and cells[1] == "key" and "策略来源" in cells[2]:
            in_tbl = True
            continue
        if not in_tbl or len(cells) < 4 or cells[1].startswith("-"):
            continue
        name, key, rel, note = cells[:4]
        out.append((name, key, rel, note))
    return out


def _item(name, key, rel, note, signal_path=None):
    """每日快照 -> 目录条目（保留看板渲染所需的全部信号字段）。"""
    path = signal_path or os.path.join(_ROOT, rel.replace("/", os.sep))
    d = _json(path)
    return {
        "key": key,
        "name": name,
        "source": key,
        "strat": name,
        "data_source": rel,
        "as_of": d.get("as_of"),
        "generated": d.get("generated"),
        "signal": d,
        "note": note,
    }


def run(signal_path=None, out_dir=None, write_md=True):
    """生成板块4 仓位目录；信号快照可由预演传临时路径覆盖。"""
    picks = parse_picks()
    if not picks:
        raise ValueError("板块4 picks 表为空，无法生成目录")
    items, warns = [], []
    for name, key, rel, note in picks:
        if key not in ("dividend", "dividend_v9"):
            raise ValueError(f"未知板块4 策略 key：{key}")
        items.append(_item(name, key, rel, note, signal_path=signal_path))

    dates = [str(x["as_of"]) for x in items if x.get("as_of")]
    as_of = max(dates) if dates else None
    catalog = dict(
        generated=str(date.today()),
        as_of=as_of,
        source_md="data/digest/board4/_div_board4_picks.md",
        data=" · ".join(f"{it['name']} 数据日 {it.get('as_of')}"
                        for it in items if it.get("as_of")),
        warns=warns,
        items=items,
    )
    out = os.path.join(out_dir or _D4, "_div_board4_positions.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[board4_positions] {len(items)} items -> {out}")
    for w in warns:
        print(f"[board4_positions] WARN {w}")
    if write_md:
        render_md(catalog)
    return catalog


def _render_v4(L, it, generated):
    d = it.get("signal") or {}
    positions = d.get("positions") or []
    prev = d.get("preview") or {}
    L.append(f"> 自动生成 {generated} · 信号日 {it.get('as_of') or '—'} · "
             f"数据源 `{it['data_source']}`（{it['name']}）。")
    L.append("")
    L.append(f"## 已解析信号（{it['name']}）")
    L.append("")
    L.append(f"- 板块 RSI **{d.get('board_rsi', '—')}** · 档位 **{d.get('tier') or '—'}** · "
             f"生效信号 {d.get('signal_date') or '—'} 收盘（月末确认，月中为预览）")
    holds = "、".join(f"`{p.get('code')}` {float(p.get('weight') or 0):.0%}"
                      for p in positions) or "空仓"
    L.append(f"- 当前持仓：{holds} · 下次决策 {d.get('next_decision') or '—'} "
             f"预计 **{prev.get('tier') or '—'}**"
             + ("（会换仓）" if prev.get("changed") else "（持仓不变）"))
    L.append("")
    L.append("| 代码 | 名称 | RSI14 | 权重 | 下次预计 |")
    L.append("|---|---|---:|---:|---|")
    pos = {p.get("code"): float(p.get("weight") or 0) for p in positions}
    rsi_pv = {p.get("code"): p.get("rsi") for p in prev.get("picks") or []}
    pool = sorted(d.get("pool") or [],
                  key=lambda p: (p.get("rsi") if p.get("rsi") is not None
                                 else rsi_pv.get(p.get("code"))) or 999)
    for p in pool:
        code = p.get("code")
        r = p.get("rsi")
        if r is None:
            r = rsi_pv.get(code)
        pv = p.get("preview_weight")
        dec = "待定" if pv is None else (
            f"预计入选 {float(pv):.0%}" if float(pv) > 1e-9 else "预计落选")
        L.append(f"| {code} | {p.get('name')} | "
                 f"{'—' if r is None else f'{float(r):.1f}'} | "
                 f"{pos.get(code, 0.0):.0%} | {dec} |")


def _render_v9(L, it, generated):
    d = it.get("signal") or {}
    funds = sorted(d.get("funds") or [], key=lambda f: -(float(f.get("temp") or 0)))
    sides = sorted(d.get("side") or [], key=lambda s: -(float(s.get("temp") or 0)))
    L.append(f"> 自动生成 {generated} · 信号日 {it.get('as_of') or '—'} · "
             f"数据源 `{it['data_source']}`（{it['name']}）。")
    L.append("")
    L.append(f"## 已解析信号（{it['name']}）")
    L.append("")
    bt, bp = d.get("board_temp"), d.get("board_pct")
    L.append(f"- 板块温度 **{'—' if bt is None else f'{float(bt):.1f}'}**"
             + (f"（自身分位 {float(bp) * 100:.0f}%）" if bp is not None else "")
             + f" · 有估值 {len(funds)} 只 · † 价格温度另列 {len(sides)} 只"
             "（单独排序、不参与排名）")
    L.append("")
    L.append("| 代码 | 名称 | 温度 | 档位 | 说明 |")
    L.append("|---|---|---:|---|---|")
    for f in funds:
        L.append(f"| {f.get('code')} | {f.get('name')} | {float(f.get('temp') or 0):.1f} | "
                 f"{f.get('band') or '—'} | {f.get('action') or '—'} · "
                 f"{f.get('index_name') or f.get('index') or ''} |")
    if sides:
        L.append("")
        L.append("| 代码 | 名称 | 价格温度 | 年线乖离 | 位置 | 来源 |")
        L.append("|---|---|---:|---:|---:|---|")
        for s in sides:
            src = ("中证指数官网" if s.get("price_src") == "csi"
                   else f"{s.get('proxy')} 代理" + ("（回退）" if s.get("used_fallback") else ""))
            L.append(f"| {s.get('code')} | {s.get('name')} † | "
                     f"{float(s.get('temp') or 0):.1f} | "
                     f"{float(s.get('dev') or 0):+.2f}% | "
                     f"{float(s.get('pos') or 0):.1f} | {src} |")


def render_md(catalog):
    """刷新 picks MD 的 AUTO-DATA 区块（可读镜像，勿手改）。"""
    L = ["<!-- AUTO-DATA:BEGIN 由 _board4_positions.py 生成，勿手改 -->"]
    for i, it in enumerate(catalog["items"]):
        if i:
            L.append("")
        if it.get("key") == "dividend":
            _render_v4(L, it, catalog["generated"])
        else:
            _render_v9(L, it, catalog["generated"])
    for w in catalog.get("warns", []):
        L.append(f"> ⚠ {w}")
    L += ["", "<!-- AUTO-DATA:END -->"]
    block = "\n".join(L)
    txt = _read(_PICKS)
    pat = re.compile(r"<!-- AUTO-DATA:BEGIN.*?<!-- AUTO-DATA:END -->", re.S)
    txt = pat.sub(lambda _m: block, txt) if pat.search(txt) else txt.rstrip() + "\n\n" + block + "\n"
    with io.open(_PICKS, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[board4_positions] MD AUTO-DATA -> {_PICKS}")


if __name__ == "__main__":
    run()
