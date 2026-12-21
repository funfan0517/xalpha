# -*- coding: utf-8 -*-
"""为板块3「风格轮动」卡生成保留策略的今日仓位目录。

data/digest/board3/_gd_board3_picks.md 是人类维护的保留策略清单；
本脚本按每行的「策略来源」读该策略的每日快照，解析成目录 JSON：
data/digest/board3/_gd_board3_positions.json，供 pipeline/daily_digest.py::parse_gd_v5
渲染期直接读取（不重算策略，保持看板轻量），与板块1 `_board1_positions.py`、
板块2 `_board2_positions.py`、板块5 `_board5_positions.py` 的分工一致。

板块3 自 2026-12-21 起保留一行：
- 成长/红利轮动 v5（gd_v5）：R 水位 + 双侧 MA200 闸门 + 18% 波动率目标，
  给出成长 / 红利 / 现金三档目标仓位。

用法：python strategies/growth_div_rotation/research/_board3_positions.py
产物：data/digest/board3/_gd_board3_positions.json + 同表 AUTO-DATA 区块
"""
from __future__ import annotations

import io
import json
import os
import re
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../strategies/growth_div_rotation/research
_GD = os.path.dirname(_HERE)                                # .../strategies/growth_div_rotation
_ROOT = os.path.dirname(os.path.dirname(_GD))               # 仓库根 g:/xalpha
_D3 = os.path.join(_ROOT, "data", "digest", "board3")
_PICKS = os.path.join(_D3, "_gd_board3_picks.md")
_CATALOG = os.path.join(_D3, "_gd_board3_positions.json")


def _read(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


def _json(path):
    return json.loads(_read(path))


def parse_picks():
    """读板块3 picks MD 指定清单 -> 有序 [(策略名, key, 来源相对路径, 备注)]。"""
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


def _gd_item(name, key, rel, note, signal_path=None):
    """gd_v5 每日快照 -> 目录条目（保留看板渲染所需的全部信号字段）。"""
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
    """生成板块3 仓位目录；信号快照可由 intraday_preview 传临时路径覆盖。"""
    picks = parse_picks()
    if not picks:
        raise ValueError("板块3 picks 表为空，无法生成目录")
    items, warns = [], []
    for name, key, rel, note in picks:
        if key == "gd_v5":
            items.append(_gd_item(name, key, rel, note, signal_path=signal_path))
        else:
            raise ValueError(f"未知板块3 策略 key：{key}")

    dates = [str(x["as_of"]) for x in items if x.get("as_of")]
    as_of = max(dates) if dates else None
    catalog = dict(
        generated=str(date.today()),
        as_of=as_of,
        source_md="data/digest/board3/_gd_board3_picks.md",
        data=" · ".join(f"指数日线 {it.get('as_of')}" for it in items if it.get("as_of")),
        warns=warns,
        items=items,
    )
    out = os.path.join(out_dir or _D3, "_gd_board3_positions.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with io.open(out, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[board3_positions] {len(items)} items -> {out}")
    for w in warns:
        print(f"[board3_positions] WARN {w}")
    if write_md:
        render_md(catalog)
    return catalog


def _side_act(cur, nxt):
    if nxt - cur > 1e-6:
        return f"加仓 {cur:.0%} → {nxt:.0%}"
    if cur - nxt > 1e-6:
        return f"减仓 {cur:.0%} → {nxt:.0%}"
    return f"维持 {cur:.0%}"


def render_md(catalog):
    """刷新 picks MD 的 AUTO-DATA 区块（可读镜像，勿手改）。"""
    L = ["<!-- AUTO-DATA:BEGIN 由 _board3_positions.py 生成，勿手改 -->"]
    for it in catalog["items"]:
        d = it.get("signal") or {}
        L.append(f"> 自动生成 {catalog['generated']} · 信号日 {it.get('as_of') or '—'} · "
                 f"数据源 `{it['data_source']}`（{it['name']}）。")
        L.append("")
        L.append(f"## 已解析信号（{it['name']} · 成长 / 红利 / 现金）")
        L.append("")
        L.append("| 资产 | 当前权重 | 明日目标 | 执行代码 | 动作 |")
        L.append("|---|---:|---:|---|---|")
        w = d.get("weights") or {}
        nw = (d.get("next") or {}).get("weights") or {}
        ex = d.get("exec") or {}
        labels = {"growth": "成长（创业板）", "div": "红利（中证红利）",
                  "cash": "现金（货基/短债）"}
        for k, lab in labels.items():
            cur, nxt = float(w.get(k) or 0), float(nw.get(k) or 0)
            code = (ex.get(k) or {}).get("code") or "—"
            L.append(f"| {lab} | {cur:.0%} | {nxt:.0%} | {code} | {_side_act(cur, nxt)} |")
        L.append("")
        tr = d.get("trend") or {}
        broken = [n for n, k in (("创业板指", "growth_broken"), ("中证红利", "div_broken"))
                  if tr.get(k)]
        nx = d.get("next") or {}
        vol = d.get("vol")
        L.append(
            f"> R {float(d.get('R') or 0):.4f}（{float(d.get('low') or 0):.2f}~"
            f"{float(d.get('high') or 0):.2f} 保持原侧）· "
            f"缩放 {float(d.get('scale') or 0):.0%}（目标波动 {float(d.get('target_vol') or 0):.0%}）· "
            f"已实现波动 {'—' if vol is None else f'{float(vol):.1%}'} · "
            f"距上次调仓 {nx.get('gap', '—')} 日"
            + ("（限速中）" if nx.get("throttled") else "") + " · "
            f"明日动作：{d.get('action') or '不动'}"
            + (f"（{'/'.join(broken)}破 MA200）" if broken else ""))
        sw = d.get("switches") or []
        if sw:
            L.append("")
            L.append("## 最近调仓")
            L.append("")
            L.append("| 日期 | 成长 | 红利 | 现金 | 动作 |")
            L.append("|---|---:|---:|---:|---|")
            for x in sw[-3:]:
                tw = x.get("to_w") or [0, 0, 0]
                L.append(f"| {x.get('date') or '—'} | {float(tw[0]):.0%} | {float(tw[1]):.0%} | "
                         f"{float(tw[2]):.0%} | {x.get('action') or '—'} |")
    for w in catalog.get("warns", []):
        L.append(f"> ⚠ {w}")
    L += ["", "<!-- AUTO-DATA:END -->"]
    block = "\n".join(L)
    txt = _read(_PICKS)
    pat = re.compile(r"<!-- AUTO-DATA:BEGIN.*?<!-- AUTO-DATA:END -->", re.S)
    txt = pat.sub(lambda _m: block, txt) if pat.search(txt) else txt.rstrip() + "\n\n" + block + "\n"
    with io.open(_PICKS, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[board3_positions] MD AUTO-DATA -> {_PICKS}")


if __name__ == "__main__":
    run()
