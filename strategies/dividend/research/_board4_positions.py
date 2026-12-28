# -*- coding: utf-8 -*-
"""为板块4「稳健红利」卡生成保留策略的今日仓位目录。

data/digest/board4/_div_board4_picks.md 是人类维护的保留策略清单；
本脚本按每行的「策略来源」读该策略的每日快照，解析成目录 JSON：
data/digest/board4/_div_board4_positions.json，供 pipeline/daily_digest.py::parse_dividend
与 parse_dividend_v14 渲染期直接读取（不重算策略，保持看板轻量），与板块1 `_board1_positions.py`、
板块2 `_board2_positions.py`、板块3 `_board3_positions.py`、板块5 `_board5_positions.py`、
板块6 `_board6_positions.py` 的分工一致。

板块4 自 2026-12-28 起保留三行（用户要求以 V14 替换原 V9 卡片、新开 V15 卡片）：
- 红利 V4 · RSI14 择时（dividend）：10 只池，取 RSI 最低 2 只等权；
- 红利 V14 · 逐标的最优策略仓位（dividend_v14）：7 类红利标的按稳健最适配策略给仓位；
- 红利 V15 · 双因子温度分位闸 + 最冷单标的（dividend_v15）：组合层单标的集中持仓。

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
        "as_of": d.get("as_of") or d.get("asof"),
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
        if key not in ("dividend", "dividend_v14", "dividend_v15"):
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


def _render_v14(L, it, generated):
    d = it.get("signal") or {}
    rows = sorted(d.get("rows") or [],
                  key=lambda r: (-float(r.get("best_m") or 0), r.get("rank") or 999))
    L.append(f"> 自动生成 {generated} · 缓存截至 {it.get('as_of') or '—'} · "
             f"数据源 `{it['data_source']}`（{it['name']}）。")
    L.append("")
    L.append(f"## 已解析信号（{it['name']}）")
    L.append("")
    L.append(f"- 快照口径，缓存滞后 {d.get('lag_days', '—')} 天；"
             f"观测月末 {'、'.join(d.get('signal_dates') or [])}"
             + (f"；下次预演截至 {d.get('preview_asof')}（非确认信号）"
                if d.get("preview_asof") else ""))
    L.append("")
    L.append("| 排名 | 标的 | 稳健最适配策略 | 目标仓位 | Δ | 操作 | 温度带 | 下次预演仓位 | 预演Δ | 下次预演动作 |")
    L.append("|---:|---|---|---:|---:|---|---|---:|---:|---|")
    for r in rows:
        pm = float(r.get("preview_m") if r.get("preview_m") is not None
                   else (r.get("best_m") or 0))
        pd = float(r.get("preview_delta") or 0) * 100
        L.append(f"| {r.get('rank')} | {r.get('code')} {r.get('short')} | "
                 f"`{r.get('best_lab')}` | {float(r.get('best_m') or 0) * 100:.1f}% | "
                 f"{float(r.get('delta') or 0) * 100:+.1f}pp | {r.get('action')} | "
                 f"{r.get('band')} | {pm * 100:.1f}% | {pd:+.1f}pp | "
                 f"{r.get('preview_action') or '维持'} |")


def _render_v15(L, it, generated):
    d = it.get("signal") or {}
    rows = sorted(d.get("rows") or [],
                  key=lambda r: (-float(r.get("m") or 0), float(r.get("q") or 999)))
    L.append(f"> 自动生成 {generated} · 缓存截至 {it.get('as_of') or '—'} · "
             f"数据源 `{it['data_source']}`（{it['name']}）。")
    L.append("")
    L.append(f"## 已解析信号（{it['name']}）")
    L.append("")
    L.append(f"- 快照口径，缓存滞后 {d.get('lag_days', '—')} 天；最新已确认月末 "
             f"{d.get('last_month') or '—'} · 板块闸 **{d.get('gate') or '—'}**"
             f"（Q̄ {float(d.get('qbar') or 0):.1f}，闸 {float(d.get('h_thr') or 0):.1f}/"
             f"{float(d.get('c_thr') or 0):.1f}）· 选最冷 1 只 `{d.get('picked')}`"
             + (f"；下次预演截至 {d.get('preview_date')}（{d.get('gate_preview') or '—'}，"
                f"选 `{d.get('picked_preview')}`，非确认信号）" if d.get("preview_date") else ""))
    L.append("")
    L.append("| 今日Q排名 | 标的 | Q | 最新目标仓位 | Δ | 操作 | 今日Q | 预演仓位 | 预演Δ | 预演动作 |")
    L.append("|---:|---|---:|---:|---:|---|---:|---:|---:|---|")
    for r in rows:
        L.append(f"| {r.get('q_preview_rank', '—')} | {r.get('code')} {r.get('short')}"
                 f"{' ★' if r.get('selected') else ''} | "
                 f"{float(r.get('q') or 0):.1f} | {float(r.get('m') or 0) * 100:.1f}% | "
                 f"{float(r.get('delta') or 0) * 100:+.1f}pp | {r.get('action')} | "
                 f"{float(r.get('q_preview') or 0):.1f} | "
                 f"{float(r.get('preview_m') or 0) * 100:.1f}% | "
                 f"{float(r.get('preview_delta') or 0) * 100:+.1f}pp | "
                 f"{r.get('preview_action') or '维持'} |")


def render_md(catalog):
    """刷新 picks MD 的 AUTO-DATA 区块（可读镜像，勿手改）。"""
    L = ["<!-- AUTO-DATA:BEGIN 由 _board4_positions.py 生成，勿手改 -->"]
    for i, it in enumerate(catalog["items"]):
        if i:
            L.append("")
        if it.get("key") == "dividend":
            _render_v4(L, it, catalog["generated"])
        elif it.get("key") == "dividend_v15":
            _render_v15(L, it, catalog["generated"])
        else:
            _render_v14(L, it, catalog["generated"])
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
