# -*- coding: utf-8 -*-
"""为板块6「稳健资产」卡生成保留策略的今日仓位目录。

data/digest/board6/_bond_board6_picks.md 是人类维护的保留策略清单；
本脚本按每行的「策略来源」读该策略的每日快照，解析成目录 JSON：
data/digest/board6/_bond_board6_positions.json，供 pipeline/daily_digest.py::parse_bond_cash_v7
渲染期直接读取（不重算策略，保持看板轻量），与板块1 `_board1_positions.py`、
板块2 `_board2_positions.py`、板块5 `_board5_positions.py` 的分工一致。

板块6 自 2026-12-21 起保留一行：
- V7 门派风险预算（bond_cash_v7）：债腿 30pp 按四门派 ERC 分配（含 1.0% 波动层），
  现金腿 10pp 固定在外。

用法：python strategies/bond_cash/research/_board6_positions.py
产物：data/digest/board6/_bond_board6_positions.json + 同表 AUTO-DATA 区块
"""
from __future__ import annotations

import io
import json
import os
import re
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../strategies/bond_cash/research
_BC = os.path.dirname(_HERE)                                # .../strategies/bond_cash
_ROOT = os.path.dirname(os.path.dirname(_BC))               # 仓库根 g:/xalpha
_D6 = os.path.join(_ROOT, "data", "digest", "board6")
_PICKS = os.path.join(_D6, "_bond_board6_picks.md")
_CATALOG = os.path.join(_D6, "_bond_board6_positions.json")


def _read(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


def _json(path):
    return json.loads(_read(path))


def parse_picks():
    """读板块6 picks MD 指定清单 -> 有序 [(策略名, key, 来源相对路径, 备注)]。"""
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


def _v7_item(name, key, rel, note, signal_path=None):
    """V7 每日快照 -> 目录条目（保留看板渲染所需的全部信号字段）。"""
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
    """生成板块6 仓位目录；信号快照可由 intraday_preview 传临时路径覆盖。"""
    picks = parse_picks()
    if not picks:
        raise ValueError("板块6 picks 表为空，无法生成目录")
    items, warns = [], []
    for name, key, rel, note in picks:
        if key == "bond_cash_v7":
            items.append(_v7_item(name, key, rel, note, signal_path=signal_path))
        else:
            raise ValueError(f"未知板块6 策略 key：{key}")

    dates = [str(x["as_of"]) for x in items if x.get("as_of")]
    as_of = max(dates) if dates else None
    catalog = dict(
        generated=str(date.today()),
        as_of=as_of,
        source_md="data/digest/board6/_bond_board6_picks.md",
        data=" · ".join(str(x) for x in (items[0].get("signal") or {}).get("sources", {}).values())
            if items else "",
        warns=warns,
        items=items,
    )
    out = os.path.join(out_dir or _D6, "_bond_board6_positions.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[board6_positions] {len(items)} items -> {out}")
    for w in warns:
        print(f"[board6_positions] WARN {w}")
    if write_md:
        render_md(catalog)
    return catalog


def render_md(catalog):
    """刷新 picks MD 的 AUTO-DATA 区块（可读镜像，勿手改）。"""
    L = ["<!-- AUTO-DATA:BEGIN 由 _board6_positions.py 生成，勿手改 -->"]
    for it in catalog["items"]:
        d = it.get("signal") or {}
        L.append(f"> 自动生成 {catalog['generated']} · 信号日 {it.get('as_of') or '—'} · "
                 f"数据源 `{it['data_source']}`（{it['name']}）。")
        L.append("")
        L.append(f"## 已解析仓位（{it['name']} · 四门派 ERC + 现金腿）")
        L.append("")
        L.append("| 门派 | 当前(pp) | 目标(pp) | 当前权重 | 目标权重 | 风险贡献 |")
        L.append("|---|---:|---:|---:|---:|---:|")
        held = d.get("held") or {}
        tgt = d.get("target") or {}
        wh = d.get("weights_held") or {}
        wt = d.get("weights_target") or {}
        rc = d.get("rc_held") or {}
        for k, lab in (("rate", "利率债"), ("credit", "信用债"), ("conv", "可转债")):
            L.append(
                f"| {lab} | {float(held.get(k) or 0):.2f} | {float(tgt.get(k) or 0):.2f} | "
                f"{float(wh.get(k) or 0):.1%} | {float(wt.get(k) or 0):.1%} | "
                f"{float(rc.get(k) or 0):.1f}% |")
        cash_pp = float(d.get("cash_pp") or 0)
        L.append(f"| 现金腿 | {cash_pp:.2f} | {cash_pp:.2f} | — | — | 0%（不计入） |")
        L.append("")
        sig = d.get("signal") or {}
        sw = d.get("switches") or {}
        L.append(
            f"> 债腿额度 {float(d.get('bond_pp') or 0):.0f}pp · 现金腿 {cash_pp:.0f}pp（固定）· "
            f"债腿波动 {d.get('vol')}%（60 日年化）· "
            f"波动层{'开启' if sw.get('vol_target') else '关闭'} · "
            f"动作 {sig.get('act', '—')}"
            f"（{'今日调仓' if sig.get('moved') else '不动手'}；"
            f"{sig.get('next_rebalance') or '—'}）")
    for w in catalog.get("warns", []):
        L.append(f"> ⚠ {w}")
    L += ["", "<!-- AUTO-DATA:END -->"]
    block = "\n".join(L)
    txt = _read(_PICKS)
    pat = re.compile(r"<!-- AUTO-DATA:BEGIN.*?<!-- AUTO-DATA:END -->", re.S)
    txt = pat.sub(lambda _m: block, txt) if pat.search(txt) else txt.rstrip() + "\n\n" + block + "\n"
    with io.open(_PICKS, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[board6_positions] MD AUTO-DATA -> {_PICKS}")


if __name__ == "__main__":
    run()
