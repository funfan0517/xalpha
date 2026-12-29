# -*- coding: utf-8 -*-
"""为板块5「技术指标」卡生成保留策略的今日仓位目录。

data/digest/board5/_tech_board5_picks.md 是人类维护的保留策略清单；
本脚本按每行的「策略来源」读该策略的每日产物，解析成目录 JSON：
data/digest/board5/_tech_board5_positions.json，供 pipeline/daily_digest.py::parse_tech_indicators
渲染期直接读取（不重算策略，保持看板轻量），与板块1 `_board1_positions.py`、
板块2 `_board2_positions.py` 的分工一致。

板块5 自 2026-12-29 起四行（用户要求去掉 V20 波动层日频/月频两行，并重点标注 V23×V20 叠加，
再新增一行 7 日锁仓口径的 V23×V20 叠加）：
- 最优策略-日频-总仓位前五（rule_full_ops）：读 rule_full/daily/_daily_ops.md（最优策略夏普 ≥ 0.60
  的标的按总仓位降序）；
- 最优策略-周频-总仓位前五★（weekly_ops）：读 rule_full/weekly/_weekly_ops.md；
- V23×V20 叠加-今日仓位前五★（v23_overlay）：读 v23_combo/research/06_v23×v20/daily/_overlay_daily.json
  （V23 默认口径 MACD+BOLL[pow2] × V20 自适应波动层全局 20%/10% 缩放，按今日仓位降序前五）；
- 【v23*v20_7d_lock】叠加锁仓执行前五（v23_overlay_7d_lock）：读
  v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.json（7 日 FIFO 锁仓口径下 V23 默认
  `VOL+MACD+BOLL+RSI[vote:3]` × V20 缩放，按叠加锁仓执行仓位降序前五）。
V20 波动层日频/月频（v20_vol_layer / v20_vol_layer_month）解析分支保留以兼容旧清单，现不再列入。
其余策略（V2/V3/V6/V7/V11/V17/V22）与旧研究目录 daily_top5 全部删掉。

用法：python strategies/tech_indicators/research/_board5_positions.py
产物：data/digest/board5/_tech_board5_positions.json + 同表 AUTO-DATA 区块
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../strategies/tech_indicators/research
_TECH = os.path.dirname(_HERE)                              # .../strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_TECH))             # 仓库根 g:/xalpha
if _TECH not in sys.path:
    sys.path.insert(0, _TECH)
import _pool  # noqa: E402  (仅用于 名称 -> 代码 映射)

_D5 = os.path.join(_ROOT, "data", "digest", "board5")
_PICKS = os.path.join(_D5, "_tech_board5_picks.md")
_CATALOG = os.path.join(_D5, "_tech_board5_positions.json")
_WEEKLY_OPS = "strategies/tech_indicators/research/rule_full/weekly/_weekly_ops.md"
_TOP_MARKS = "①②③④⑤"


def _read(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


def _json(path):
    return json.loads(_read(path))


def _pct(v):
    return f"{round(float(v), 2):g}%"


def _cell(s):
    return str(s).strip().strip("*").strip()


def _pct_parse(s):
    s = _cell(s)
    if not s or s == "—":
        return None
    return round(float(s.rstrip("%")) / 100.0, 6)


def _num_parse(s):
    s = _cell(s)
    if not s or s == "—":
        return None
    return float(s)


def parse_picks():
    """读板块5 picks MD 指定清单 -> 有序 [(策略名, key, 来源相对路径, 备注)]。"""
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


def _v20_item(name, key, rel, note):
    """V20 波动层每日产物 -> 目录条目（全池逐标的仓位 + 前五 + 汇总）。"""
    d = _json(os.path.join(_ROOT, rel.replace("/", os.sep)))
    as_of = d.get("as_of")
    legs = d.get("legs") or []
    summary = d.get("summary") or {}
    top5 = summary.get("top5") or []
    if not top5:
        top5 = sorted(legs, key=lambda x: (-float(x.get("state") or 0),
                                           -float(x.get("target") or 0),
                                           str(x.get("leg") or "")))[:5]
    avg_state = summary.get("avg_state")
    if avg_state is None and legs:
        avg_state = sum(float(x.get("state") or 0) for x in legs) / len(legs)
    avg_target = summary.get("avg_target")
    if avg_target is None and legs:
        avg_target = sum(float(x.get("target") or 0) for x in legs) / len(legs)

    clean_legs = []
    for x in sorted(legs, key=lambda y: (-float(y.get("state") or 0),
                                        -float(y.get("target") or 0),
                                        str(y.get("leg") or ""))):
        clean_legs.append({
            "leg": str(x.get("leg") or ""),
            "name": str(x.get("name") or ""),
            "state": float(x.get("state") or 0),
            "target": float(x.get("target") or 0),
            "level": x.get("level") or "",
            "action": x.get("action") or "",
            "rank": x.get("rank"),
            "top5": bool(x.get("top5")),
            "er_fast": bool(x.get("er_fast")),
            "tv": x.get("tv"),
            "vol": x.get("vol"),
            "scale": x.get("scale"),
            "nav_date": x.get("nav_date"),
            "sig_date": x.get("sig_date"),
        })

    clean_top5 = []
    for i, x in enumerate(top5[:5]):
        clean_top5.append({
            "rank": int(x.get("rank") or i + 1),
            "leg": str(x.get("leg") or ""),
            "name": str(x.get("name") or ""),
            "state": float(x.get("state") or 0),
            "target": float(x.get("target") or 0),
            "level": x.get("level") or "",
            "action": x.get("action") or "",
        })

    rule = d.get("rule") or {}
    return {
        "key": key,
        "name": name,
        "source": key,
        "strat": name,
        "data_source": rel,
        "as_of": as_of,
        "n_legs": len(clean_legs),
        "n_etf": int(rule.get("n_etf") or 0),
        "n_index": int(rule.get("n_index") or 0),
        "signal": rule.get("signal") or "",
        "avg_state": float(avg_state or 0),
        "avg_target": float(avg_target or 0),
        "up": [str(x) for x in (summary.get("up") or [])],
        "down": [str(x) for x in (summary.get("down") or [])],
        "top5": clean_top5,
        "legs": clean_legs,
        "note": note,
    }


def _rule_full_ops_item(name, key, rel, note):
    """rule_full 每日操作 MD -> 目录条目（最优策略夏普≥0.60 按总仓位降序，取前五）。"""
    txt = _read(os.path.join(_ROOT, rel.replace("/", os.sep)))
    m_cut = re.search(r"行情截至\s*(\d{4}-\d{2}-\d{2})", txt)
    as_of = m_cut.group(1) if m_cut else None
    m_gen = re.search(r"生成\s*(\d{4}-\d{2}-\d{2})", txt)
    generated = m_gen.group(1) if m_gen else str(date.today())
    m_shp = re.search(r"夏普\s*≥\s*([0-9.]+)", txt)
    sharpe_min = float(m_shp.group(1)) if m_shp else 0.60
    m_drop = re.search(r"剔除\s*(\d+)\s*个", txt)
    n_dropped = int(m_drop.group(1)) if m_drop else 0
    codes = {r["inner_name"]: r["code"] for r in _pool.rows()}

    legs, in_main = [], False
    for line in txt.splitlines():
        s = line.strip()
        if s.startswith("| 排名 |"):
            in_main = True
            continue
        if not in_main:
            continue
        if not s.startswith("|"):
            break
        if s.startswith("|---"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 12:
            continue
        rank_raw, nm, strat = cells[0], _cell(cells[1]), cells[2].strip()
        try:
            rank = int(rank_raw.lstrip("★"))
        except ValueError:
            continue
        inherited = "（沿用单体）" in strat
        short = strat.replace("（沿用单体）", "").strip()
        legs.append({
            "rank": rank,
            "leg": codes.get(nm, ""),
            "name": nm,
            "strategy": strat,
            "short": short,
            "inherited": inherited,
            "sharpe": _num_parse(cells[3]),
            "ann": _pct_parse(cells[4]),
            "mdd": _pct_parse(cells[5]),
            "expo": _pct_parse(cells[6]),
            "tpy": _num_parse(cells[7]),
            "today": _pct_parse(cells[8]),
            "vol": _pct_parse(cells[9]),
            "basis": cells[10].strip(),
            "total": _pct_parse(cells[11]),
            "top5": bool(rank_raw.startswith("★") and rank <= 5),
        })
    if not legs:
        raise ValueError(f"rule_full 每日操作表为空：{rel}")
    top5 = [x for x in legs if x["top5"]][:5]
    avg = sum(float(x.get("total") or 0) for x in top5) / len(top5) if top5 else 0.0
    return {
        "key": key,
        "name": name,
        "source": "rule_full",
        "strat": "最优策略（夏普≥0.6）",
        "data_source": rel,
        "as_of": as_of,
        "generated": generated,
        "sharpe_min": sharpe_min,
        "n_kept": len(legs),
        "n_dropped": n_dropped,
        "top5_avg_total": round(avg, 6),
        "top5": [dict(x) for x in top5],
        "legs": [dict(x) for x in legs],
        "note": note,
    }


def _v23_overlay_item(name, key, rel, note):
    """V23×V20 叠加每日产物 -> 目录条目（全池逐标的今日仓位 + 前五 + 汇总）。

    `avg_state` 沿用日频条目语义 = 前日（当前）平均仓位，`avg_target` = 今日目标平均仓位。
    """
    d = _json(os.path.join(_ROOT, rel.replace("/", os.sep)))
    as_of = d.get("asof")
    rows = d.get("rows") or []
    if not rows:
        raise ValueError(f"V23 叠加每日产物为空：{rel}")
    summary = d.get("summary") or {}
    clean_rows = []
    for x in sorted(rows, key=lambda y: (-float(y.get("weight") or 0),
                                         -float(y.get("prev_weight") or 0),
                                         str(y.get("code") or ""))):
        clean_rows.append({
            "code": str(x.get("code") or ""),
            "name": str(x.get("name") or ""),
            "weight": float(x.get("weight") or 0),
            "prev_weight": float(x.get("prev_weight") or 0),
            "action": x.get("action") or "",
            "v20_scale": x.get("v20_scale"),
            "base_weight": x.get("base_weight"),
            "data_date": x.get("data_date"),
            "stale": bool(x.get("stale")),
        })
    clean_top5 = []
    for i, x in enumerate(clean_rows[:5]):
        clean_top5.append({"rank": i + 1, **x})
    return {
        "key": key,
        "name": name,
        "source": "v23_overlay",
        "strat": name,
        "data_source": rel,
        "as_of": as_of,
        "base_strategy": d.get("base_strategy") or "",
        "overlay": d.get("overlay") or "",
        "n_legs": int(summary.get("n_codes") or len(clean_rows)),
        "avg_state": float(summary.get("prev_exposure") or 0),
        "avg_target": float(summary.get("target_exposure") or 0),
        "n_buy": int(summary.get("n_buy") or 0),
        "n_sell": int(summary.get("n_sell") or 0),
        "n_hold": int(summary.get("n_hold") or 0),
        "n_empty": int(summary.get("n_empty") or 0),
        "stale": [str(x) for x in (summary.get("stale_codes") or [])],
        "top5": clean_top5,
        "legs": clean_rows,
        "note": note,
    }


def _v23_overlay_7d_lock_item(name, key, rel, note):
    """V23×V20 叠加（7 日锁仓口径）每日产物 -> 目录条目。

    读 `_v20_overlay.json` 的 `ops`（逐标的今日信号/缩放/叠加信号/叠加锁仓执行仓位），
    按【叠加锁仓执行仓位】降序取前五；不重算策略。
    """
    d = _json(os.path.join(_ROOT, rel.replace("/", os.sep)))
    as_of = d.get("asof")
    ops = d.get("ops") or []
    if not ops:
        raise ValueError(f"V23 叠加(7日锁仓)每日产物为空：{rel}")
    summary = d.get("ops_summary") or {}
    clean_rows = []
    for x in sorted(ops, key=lambda y: (-float(y.get("overlay_exec") or 0),
                                        -float(y.get("overlay_prev_exec") or 0),
                                        str(y.get("code") or ""))):
        clean_rows.append({
            "code": str(x.get("code") or ""),
            "name": str(x.get("name") or ""),
            "weight": float(x.get("overlay_exec") or 0),
            "prev_weight": float(x.get("overlay_prev_exec") or 0),
            "action": x.get("action") or "",
            "v20_scale": x.get("v20_scale"),
            "base_weight": x.get("base_signal"),
            "overlay_signal": x.get("overlay_signal"),
            "lock_gap": float(x.get("lock_gap") or 0),
            "locked": bool(x.get("locked")),
            "data_date": x.get("data_date"),
            "stale": bool(x.get("stale")),
        })
    clean_top5 = []
    for i, x in enumerate(clean_rows[:5]):
        clean_top5.append({"rank": i + 1, **x})
    prev_mean = sum(x["prev_weight"] for x in clean_rows) / len(clean_rows)
    return {
        "key": key,
        "name": name,
        "source": "v23_overlay_7d_lock",
        "strat": name,
        "data_source": rel,
        "as_of": as_of,
        "base_strategy": d.get("default_strategy") or "",
        "overlay": d.get("overlay") or "",
        "caliber": d.get("caliber") or "",
        "n_legs": len(clean_rows),
        "avg_state": round(prev_mean, 6),
        "avg_target": float(summary.get("exec_exposure_mean") or 0),
        "signal_exposure_mean": float(summary.get("signal_exposure_mean") or 0),
        "base_exec_exposure_mean": float(summary.get("base_exec_exposure_mean") or 0),
        "n_buy": int(summary.get("n_buy") or 0),
        "n_sell": int(summary.get("n_sell") or 0),
        "n_hold": int(summary.get("n_hold") or 0),
        "n_empty": int(summary.get("n_empty") or 0),
        "stale": [str(x) for x in (summary.get("stale_codes") or [])],
        "top5": clean_top5,
        "legs": clean_rows,
        "note": note,
    }


def _weekly_ops_item():
    """读 weekly/_weekly_ops.md「本周操作」表 -> 目录条目（波动层选前五 + 总仓位定权）。

    按每周四收盘信号（T+1 净值成交、T+2 起算收益）：排序用波动层仓位、每只实际买入 = 20%×总仓位。
    """
    txt = _read(os.path.join(_ROOT, _WEEKLY_OPS.replace("/", os.sep)))
    m_head = re.search(r"## 本周操作（(\d{4}-\d{2}-\d{2}) 收盘决策\s*→\s*(\d{4}-\d{2}-\d{2})", txt)
    decision = m_head.group(1) if m_head else None
    effective = m_head.group(2) if m_head else None
    m_buy = re.search(r"合计买入\s*\*\*([\d.]+)%\*\*[，,]\s*其余\s*\*\*([\d.]+)%\*\*", txt)
    buy_sum = _pct_parse(m_buy.group(1) + "%") if m_buy else None
    cash = _pct_parse(m_buy.group(2) + "%") if m_buy else None

    rows, in_tbl = [], False
    for line in txt.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            if in_tbl:
                break
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) >= 5 and cells[0] == "排名" and "波动层仓位" in cells[2]:
            in_tbl = True
            continue
        if not in_tbl or len(cells) < 5 or cells[0].startswith("---") or not cells[0].isdigit():
            continue
        rows.append({
            "rank": int(cells[0]),
            "name": _cell(cells[1]),
            "vol": _pct_parse(cells[2]),
            "total": _pct_parse(cells[3]),
            "weight": _pct_parse(cells[4].replace("（不买入）", "")),
            "buy": "不买入" not in cells[4],
        })
    if len(rows) != 5:
        raise ValueError(f"weekly_ops 本周操作前五解析异常（{len(rows)} 行）：{_WEEKLY_OPS}")
    return {
        "key": "rule_full_weekly_ops",
        "name": "本周前五（波动层选股·总仓位定权）",
        "data_source": _WEEKLY_OPS,
        "decision": decision,
        "effective": effective,
        "as_of": decision,
        "buy_sum": buy_sum,
        "cash": cash,
        "rows": rows,
    }


def run():
    picks = parse_picks()
    if not picks:
        raise ValueError("板块5 picks 表为空，无法生成目录")
    items, warns = [], []
    for name, key, rel, note in picks:
        if key in ("v20_vol_layer", "v20_vol_layer_month"):
            items.append(_v20_item(name, key, rel, note))
        elif key == "rule_full_ops":
            items.append(_rule_full_ops_item(name, key, rel, note))
        elif key == "v23_overlay":
            items.append(_v23_overlay_item(name, key, rel, note))
        elif key == "v23_overlay_7d_lock":
            items.append(_v23_overlay_7d_lock_item(name, key, rel, note))
        else:
            raise ValueError(f"未知板块5 策略 key：{key}")

    weekly_ops = _weekly_ops_item()

    dates = [str(x["as_of"]) for x in items if x.get("as_of")]
    as_of = max(dates) if dates else None
    data = " · ".join(
        (f"V20 行情 {it.get('as_of')}" if str(it.get("key") or "").startswith("v20_vol_layer")
         else f"V23×V20 叠加行情 {it.get('as_of')}" if it.get("key") == "v23_overlay"
         else f"V23×V20 叠加(7日锁仓)行情 {it.get('as_of')}" if it.get("key") == "v23_overlay_7d_lock"
         else f"最优策略行情 {it.get('as_of')}")
        for it in items if it.get("as_of"))
    data += f" · 周度前五信号 {weekly_ops['decision']}"
    catalog = dict(
        generated=str(date.today()),
        as_of=as_of,
        source_md="data/digest/board5/_tech_board5_picks.md",
        data=data,
        warns=warns,
        items=items,
        weekly_ops=weekly_ops,
    )
    with io.open(_CATALOG, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[board5_positions] {len(items)} items -> {_CATALOG}")
    for w in warns:
        print(f"[board5_positions] WARN {w}")
    render_md(catalog)
    return catalog


def _pct1(v):
    return "—" if v is None else f"{float(v) * 100:.1f}%"


def _num2(v):
    return "—" if v is None else f"{float(v):+.2f}"


def render_md(catalog):
    """刷新 picks MD 的 AUTO-DATA 区块（可读镜像，勿手改）。"""
    L = ["<!-- AUTO-DATA:BEGIN 由 _board5_positions.py 生成，勿手改 -->"]
    for it in catalog["items"]:
        if str(it.get("key") or "").startswith("v20_vol_layer"):
            n_etf, n_idx = int(it.get("n_etf") or 0), int(it.get("n_index") or 0)
            desc = (f"{it['n_legs']} 只逐标的仓位"
                    + (f"（{n_etf} 只 ETF + {n_idx} 条真实指数）" if n_etf or n_idx else ""))
        elif it.get("key") == "v23_overlay":
            desc = (f"{it['n_legs']} 只逐标的今日仓位"
                    f"（{it.get('base_strategy') or 'MACD+BOLL[pow2]'} × V20 缩放，按今日仓位降序前五；★ 重点标注）")
        elif it.get("key") == "v23_overlay_7d_lock":
            desc = (f"{it['n_legs']} 只逐标的叠加锁仓执行仓位"
                    f"（{it.get('base_strategy') or 'VOL+MACD+BOLL+RSI[vote:3]'} × V20 缩放，"
                    "7 日 FIFO 锁仓口径，按叠加锁仓执行仓位降序前五）")
        else:
            desc = (f"前五（最优策略夏普≥{float(it.get('sharpe_min') or 0.6):.2f}，"
                    f"保留 {it.get('n_kept')} 只）")
        L.append(f"> 自动生成 {catalog['generated']} · 行情截止 {it.get('as_of') or '—'} · "
                 f"数据源 `{it['data_source']}`（{it['name']}，{desc}）。")
    L.append("")
    for it in catalog["items"]:
        if str(it.get("key") or "").startswith("v20_vol_layer"):
            L.append(f"## 已解析仓位（{it['name']} · 按现仓从高到低）")
            L.append("")
            L.append("| 排名 | 标的 | leg | 现仓 | 目标 | 档位 | 今日动作 |")
            L.append("|---:|---|---|---:|---:|---|---|")
            for i, x in enumerate(it.get("legs") or []):
                nm = x["name"]
                if i < 5:
                    nm = f"{_TOP_MARKS[i]} ★ {nm}"
                L.append(f"| {i + 1} | {nm} | {x['leg']} | {_pct(x['state'] * 100)} | "
                         f"{_pct(x['target'] * 100)} | {x.get('level') or '—'} | "
                         f"{x.get('action') or '—'} |")
            L.append("")
            up, down = it.get("up") or [], it.get("down") or []
            if up or down:
                L.append(f"> 有动作：上调 {len(up)} 只 / 下调 {len(down)} 只"
                         + (f"（下调：{', '.join(down)}）" if down else ""))
            else:
                L.append("> 今日无动作。")
            L.append(f"> 全池观察：平均仓位 {it['avg_state']:.0%} / 平均目标 {it['avg_target']:.0%}"
                     "（逐标的独立，无跨标的等权组合净值）。")
        elif it.get("key") == "v23_overlay":
            L.append(f"## 已解析仓位（{it['name']} · V23×V20 叠加★ · 按今日仓位从高到低）")
            L.append("")
            L.append("| 排名 | 标的 | 代码 | 今日仓位 | 前日仓位 | V20缩放 | 原版仓位 | 今日动作 |")
            L.append("|---:|---|---|---:|---:|---:|---:|---|")
            for i, x in enumerate(it.get("legs") or []):
                nm = x["name"]
                if x.get("stale"):
                    nm += f"（数据 {x.get('data_date')}）"
                if i < 5:
                    nm = f"{_TOP_MARKS[i]} ★ {nm}"
                L.append(f"| {i + 1} | {nm} | {x['code']} | {_pct1(x.get('weight'))} | "
                         f"{_pct1(x.get('prev_weight'))} | {_pct1(x.get('v20_scale'))} | "
                         f"{_pct1(x.get('base_weight'))} | {x.get('action') or '—'} |")
            L.append("")
            L.append(f"> 全池观察：平均今日仓位 {it['avg_target']:.1%}（前日 {it['avg_state']:.1%}）；"
                     f"买入 {it.get('n_buy', 0)} / 卖出 {it.get('n_sell', 0)} / "
                     f"持有 {it.get('n_hold', 0)} / 空仓 {it.get('n_empty', 0)}"
                     + (f"；陈旧：{', '.join(it['stale'])}" if it.get("stale") else "")
                     + "。")
        elif it.get("key") == "v23_overlay_7d_lock":
            L.append(f"## 已解析仓位（{it['name']} · 叠加锁仓执行仓位前五）")
            L.append("")
            L.append("| 排名 | 标的 | 代码 | 叠加锁仓执行仓位 | 前日执行 | V20缩放 | 叠加信号 | 今日动作 |")
            L.append("|---:|---|---|---:|---:|---:|---:|---|")
            for i, x in enumerate(it.get("legs") or []):
                nm = x["name"]
                if x.get("stale"):
                    nm += f"（数据 {x.get('data_date')}）"
                if i < 5:
                    nm = f"{_TOP_MARKS[i]} {nm}"
                act = x.get("action") or "—"
                if x.get("lock_gap"):
                    act += f"（锁仓顺延 {_pct1(x.get('lock_gap'))}）"
                L.append(f"| {i + 1} | {nm} | {x['code']} | {_pct1(x.get('weight'))} | "
                         f"{_pct1(x.get('prev_weight'))} | {_pct1(x.get('v20_scale'))} | "
                         f"{_pct1(x.get('overlay_signal'))} | {act} |")
            L.append("")
            L.append(f"> 全池观察：平均叠加锁仓执行仓位 {it['avg_target']:.1%}"
                     f"（前日 {it['avg_state']:.1%}）；信号均值 {it.get('signal_exposure_mean', 0):.1%}、"
                     f"原版锁仓执行均值 {it.get('base_exec_exposure_mean', 0):.1%}；"
                     f"买入 {it.get('n_buy', 0)} / 卖出 {it.get('n_sell', 0)} / "
                     f"持有 {it.get('n_hold', 0)} / 空仓 {it.get('n_empty', 0)}"
                     + (f"；陈旧：{', '.join(it['stale'])}" if it.get("stale") else "")
                     + f"；口径：{it.get('caliber') or '7日FIFO锁仓'}。")
        else:
            L.append(f"## 已解析仓位（{it['name']} · 按总仓位从高到低）")
            L.append("")
            L.append("| 排名 | 标的 | 代码 | 最优策略 | 夏普 | 今日仓位 | 波动层仓位 | 总仓位口径 | 总仓位 |")
            L.append("|---:|---|---|---|---:|---:|---:|---|---:|")
            for x in it.get("legs") or []:
                nm = x["name"]
                if x.get("top5"):
                    nm = f"★ {nm}"
                L.append(f"| {x['rank']} | {nm} | {x.get('leg') or '—'} | "
                         f"{x.get('strategy') or '—'} | {_num2(x.get('sharpe'))} | "
                         f"{_pct1(x.get('today'))} | {_pct1(x.get('vol'))} | "
                         f"{x.get('basis') or '—'} | {_pct1(x.get('total'))} |")
            L.append("")
            L.append(f"> 保留 {it.get('n_kept')} 只 / 剔除 {it.get('n_dropped')} 只"
                     f"（最优策略夏普≥{float(it.get('sharpe_min') or 0.6):.2f}）；"
                     f"前五平均总仓位 {float(it.get('top5_avg_total') or 0):.1%}。")
    wo = catalog.get("weekly_ops") or {}
    if wo.get("rows"):
        L.append("")
        L.append(f"## 本周前五（波动层排序·总仓位定权 · 数据源 `{wo['data_source']}`）")
        L.append("")
        L.append(f"> {wo['decision']} 收盘决策 → {wo['effective']} T+2 起算收益（T+1 净值成交）；"
                 f"合计买入 {_pct1(wo.get('buy_sum'))}、现金 {_pct1(wo.get('cash'))}（1.40% 货基）。")
        L.append("")
        L.append("| 排名 | 标的 | 波动层仓位（排序） | 总仓位（权重依据） | 实际买入仓位 |")
        L.append("|---:|---|---:|---:|---:|")
        for x in wo["rows"]:
            nm = x["name"] + ("" if x.get("buy") else "（不买入）")
            L.append(f"| {x['rank']} | {nm} | {_pct1(x.get('vol'))} | "
                     f"{_pct1(x.get('total'))} | {_pct1(x.get('weight'))} |")
    for w in catalog.get("warns", []):
        L.append(f"> ⚠ {w}")
    L += ["", "<!-- AUTO-DATA:END -->"]
    block = "\n".join(L)
    txt = _read(_PICKS)
    pat = re.compile(r"<!-- AUTO-DATA:BEGIN.*?<!-- AUTO-DATA:END -->", re.S)
    txt = pat.sub(lambda _m: block, txt) if pat.search(txt) else txt.rstrip() + "\n\n" + block + "\n"
    with io.open(_PICKS, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[board5_positions] MD AUTO-DATA -> {_PICKS}")


if __name__ == "__main__":
    run()
