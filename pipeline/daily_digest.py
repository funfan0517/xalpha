#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""每日操作汇总看板 · 跨策略归档 + 单文件 HTML

把 ``pipeline/strategies.json`` 里注册的每个策略的「每日产物」归一化成同一结构
（代码 / 名称 / 动作 / 说明），按运行日归档到 ``data/digest/_daily_digest.json``，
并渲染 ``data/digest/_daily_digest.html``（单文件、无外链，双击可看）。

卡片可选带图：策略在 ``daily.chart`` 里声明产物图（仓库相对路径），卡片就在表格下方
内嵌显示。一张卡要多图时用 ``_entry(imgs=[{"path": .., "cap": ..}])``（板块2 的八张
变种单腿图就走这条路），渲染成表下方的图墙，每张图下面一行小字标注是哪个标的。
历史库（``_daily_digest.json``）**只记路径**，图随策略脚本每日重画；
HTML 渲染时按路径读一次、base64 内嵌（按路径去重），这样 ``data/digest/_daily_digest.html``
是真正自包含的单文件 —— IDE 预览 / 内嵌浏览器的 base 路径不是仓库根时，相对路径
会 404 显示破图，内嵌可避免。

看板按 ``strategies.json`` 顶层 ``blocks`` 分节（每日操作板块 1→5：总策略 → 波动类 →
风格轮动 → 稳健红利 → 技术指标），策略通过自己的 ``daily.block`` 认领板块；
未认领的归入末尾「其他」。板块定义里不存策略清单，加策略只改那一处 ``daily.block``。

``daily.enabled=false`` → 整卡撤掉（含历史归档）；``daily.card=false`` → 数据仍取、但不单独出卡，
由所属卡片内嵌展示（只在所属卡片里占一行，不单独出卡）。

产物格式优先读结构化文件（json / jsonl）；``tech_indicators`` 目前只落 markdown，
则解析其自产表格（格式由本仓库脚本生成，稳定且简单）。
任一策略解析失败只影响它自己——卡片标「解析失败」，不中断其它策略。

用法::

    python pipeline/daily_digest.py              # 归档今天 + 重绘看板
    python pipeline/daily_digest.py --html-only  # 只按已有历史重绘
    python pipeline/daily_digest.py --date 2026-10-20   # 指定归档日（补录用）
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import mimetypes
import os
import re
import sys
from datetime import datetime

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_DIR)
# 真实仓库根（导入时定格）：预演版 `intraday_preview.py::_rooted()` 会把 `_ROOT` 临时
# 指到临时树，但研究产物 / 未被重算的 daily 仍只存在于仓库里，需要能退回来读。
_REPO_ROOT = _ROOT
CFG = os.path.join(_DIR, "strategies.json")
DB = os.path.join(_ROOT, "data", "digest", "_daily_digest.json")
HTML = os.path.join(_ROOT, "data", "digest", "_daily_digest.html")
# strategies.json 原文（collect() 时载入）：个别卡片要跨策略读产物路径，
# 例如板块2 全期口径卡的人工指定表（`_VOL_PICKS_MD` / `_VOL_PICKS_POS`）。
_DOC = {}
# 看板卡片图的同目录副本（部分预览器只 serve 与 HTML 同目录的文件）
_IMG_DIR = os.path.join(_ROOT, "data", "digest", "assets")

DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")
CODE_RE = re.compile(r"`([0-9A-Za-z]{5,6})`")

ACT = ("buy", "sell", "hold", "watch", "avoid", "none")


# ---------------------------------------------------------------- 通用工具
def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _read_bytes(path):
    """读二进制；文件不存在时返回 b""（副本判等用，省一次 exists 判断）。"""
    if not os.path.exists(path):
        return b""
    with open(path, "rb") as fh:
        return fh.read()


def _file_sha(blob):
    """内容指纹：图副本判等只认字节，不认文件大小/修改时间。"""
    return hashlib.sha1(blob).hexdigest() if blob else ""


def _rows_of_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _rel(path):
    """产物路径统一写成相对仓库根（产物换机器也能打开）。"""
    return os.path.relpath(path, _ROOT).replace("\\", "/")


def _proxy_mismatch_note(codes):
    """场内信号代理与场外执行标的**跟踪指数不同源**的腿（基差风险）—— 只列本卡池内命中的。

    清单由 ``pipeline/universe.py::proxy_mismatch`` 从 `data/reference/_universe.md` 的「指数代码」列派生
    （场内外不同源时该列写成 ``A(场外) / B(场内)``），新增标的一入库就自动带进脚注，
    不用再靠人工比对 74 行。``codes`` = 本卡出现的场内代码；无命中时返回空串。
    """
    if not codes:
        return ""
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    import universe  # 同目录 pipeline/universe.py（唯一池解析，勿改名为 pipeline.universe）
    hit = [m for m in universe.proxy_mismatch() if m["inner_code"] in set(codes)]
    if not hit:
        return ""
    legs = "、".join(
        f"{m['inner_code']} {m['inner_name']}（{m['inner_index']}）≠ 场外 {m['off_code']}（{m['off_index']}）"
        for m in hit)
    return (f"｜⚠ 信号代理与执行标的不同源（基差风险）：{legs}。"
            "这些腿的买卖点按场内代理指数解读，不代表场外基金同步涨跌。")


def _section(lines, keyword):
    """取 markdown 中以 ``## ...keyword...`` 开头到下一个二级标题之间的行。"""
    start = None
    for i, ln in enumerate(lines):
        if ln.startswith("## ") and keyword in ln:
            start = i + 1
            break
    if start is None:
        return []
    out = []
    for ln in lines[start:]:
        if ln.startswith("## "):
            break
        out.append(ln)
    return out


def _table(lines):
    """解析 markdown 表格 -> list[list[str]]，自动跳过表头与分隔行。"""
    rows, header = [], True
    for ln in lines:
        s = ln.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):
            continue
        if header:
            header = False
            if cells and cells[0] in ("代码", "标的", "策略", "资产", "标签"):
                continue
        rows.append(cells)
    return rows


def _first_date(*vals):
    for v in vals:
        if not v:
            continue
        m = DATE_RE.search(str(v))
        if m:
            return m.group(1)
    return None


def _num(s):
    """从「**31.6%**」「+1.6pp」「×1.07」「−0.0pp」这类单元格里取第一个数字。"""
    m = re.search(r"[-+−]?\d+(?:\.\d+)?", str(s).replace(",", ""))
    return float(m.group(0).replace("−", "-")) if m else None


def _card_on(meta):
    """该策略是否单独出卡。

    - ``daily.enabled`` **必须显式为 true** 才出卡（缺键 = 不上板，fail-safe）——
      新策略默认不得进每日操作报告，未经用户同意不许出现在看板上（AGENTS.md §9）；
    - ``daily.enabled=false`` → 整卡撤掉（策略已移出每日操作，历史归档也不再渲染）；
    - ``daily.card=false``   → 数据仍取、但不单独出卡（只在所属卡片里占一行）。
    """
    daily = (meta or {}).get("daily") or {}
    return daily.get("enabled") is True and daily.get("card") is not False


def _blocks(doc):
    """每日操作的板块定义（顺序即看板分节顺序）。

    ``pipeline/strategies.json`` 顶层的 ``blocks`` 只声明板块本身（序号 / 标题 / 说明），
    每个策略在 ``daily.block`` 里认领板块 key —— 归属关系由策略侧声明，避免板块里
    再维护一份策略清单导致两边不同步。未认领板块的策略统一归入「其他」。
    """
    cfg = doc.get("strategies") or {}
    out = []
    for i, b in enumerate(doc.get("blocks") or [], 1):
        key = b.get("key")
        out.append({
            "no": b.get("no", i),
            "key": key,
            "title": b.get("title") or key,
            "desc": b.get("desc") or "",
            "note": b.get("note") or "",
            # daily.enabled=false 的策略不进本板块（否则看板会渲染早已撤掉的卡）；
            # daily.card=false 表示「数据仍要、但不单独出卡」（只在所属卡片里占一行）
            "keys": [k for k, m in cfg.items()
                     if ((m.get("daily") or {}).get("block") or "") == key
                     and _card_on(m)],
            # daily.hidden=true 的卡片默认折叠隐藏（仍可展开），用于旧卡收进总卡后防版面拥挤
            "hidden": [k for k, m in cfg.items()
                       if ((m.get("daily") or {}).get("block") or "") == key
                       and _card_on(m)
                       and (m.get("daily") or {}).get("hidden") is True],
        })
    return out


def _entry(key, name, as_of, badge, tone, summary, rows, stats=None,
           note="", src="", error="", cols=None, img="", img_cap="", all_rows=False,
           imgs=None, data="", col_cls=None, headless=False):
    """``all_rows=True``: 该卡不受看板「只看有动作」筛选影响 —— 用于「池子本身就小、
    空仓标的的读数（RSI/温度）也是决策依据」的卡片，例如红利 V4 的 5 只择时池。

    ``cols`` / ``col_cls``: 表头文案与逐列 CSS 类（长度须一致；``col_cls`` 缺省则全部左对齐）。
    配合 ``row["cells"]`` 支持**非固定 4 列**的卡片（见 ``_row``）。

    ``as_of``: 该策略的**信号日**（决策依据的那根收盘）。
    ``data``: 该策略**依赖的各数据源最新时点**（如「净值 11-04~11-05（QDII 11-04）」）——
    同一策略内不同源可能差好几天（QDII 净值滞后 1~2 日、估值月度序列、ETF 行情当日），
    只写一个 as_of 会把这种差异藏掉（2026-11-06 用户要求每张卡都标出来）。

    ``imgs``: 多图卡片（板块2 的八张变种单腿图）—— `[{"path": 仓库相对路径, "cap": 标题}]`，
    渲染成表下方的图墙，每张图下面一行小字标注是哪个标的。单图卡片继续用 ``img``/``img_cap``。
    """
    return {
        "key": key,
        "name": name,
        "as_of": as_of,
        "data": data,
        "badge": badge,
        "tone": tone if tone in ACT else "none",
        "summary": summary,
        "stats": stats or [],
        "rows": rows,
        "cols": cols or ["代码", "名称", "动作", "说明"],
        "col_cls": col_cls or [],
        "note": note,
        "src": src,
        "error": error,
        "img": img,
        "img_cap": img_cap,
        "imgs": imgs or [],
        "all_rows": bool(all_rows),
        "headless": bool(headless),
    }


def _row(code, name, act, label, detail="", cells=None):
    """``cells``: 显式逐格内容 —— 元素为字符串，或 ``{"v": 文本, "cls": CSS 类}``。

    给了 ``cells`` 的行，前端按 ``cells`` 逐格渲染（列数由 ``entry["cols"]`` 决定，可以不是 4 列）；
    没给的行走老的 4 格路径（``c`` / ``n`` / ``a`` / ``d``），老归档不受影响。
    """
    r = {"c": code or "—", "n": name or "—", "act": act if act in ACT else "none",
         "a": label or "", "d": detail or ""}
    if cells:
        r["cells"] = list(cells)
    return r


def _hi_row(code, name, act, label, detail=""):
    """重点标注行（板块5 的「总仓位前五」「本周前五」）：保留老 4 列语义，加琥珀底强调。"""
    return _row(code, name, act, label, detail,
                cells=[{"v": code or "—", "cls": "hi c"},
                       {"v": name or "—", "cls": "hi n"},
                       {"v": act if act in ACT else "none", "cls": f"hi a {act if act in ACT else 'none'}"},
                       {"v": detail or "", "cls": "hi d"}])


# ---------------------------------------------------------------- 各策略解析
# 板块4「稳健红利」仓位目录 / 维护表（strategies/dividend/research/_board4_positions.py 生成）
_DIV_BOARD4_POS = "data/digest/board4/_div_board4_positions.json"
_DIV_BOARD4_PICKS = "data/digest/board4/_div_board4_picks.md"
# 板块4 总览卡下方的 V16 统一口径对比图（2026-12-29 用户要求）
_DIV_SUMMARY_IMG = "strategies/dividend/v16_eq_v15_v14_v4/backtest/_v16_compare.png"


def _div_board4_item(key):
    """读板块4 仓位目录 -> (item, signal)；缺目录/缺条目直接抛错。"""
    cat = json.loads(_read(os.path.join(_ROOT, _DIV_BOARD4_POS)))
    items = cat.get("items") or []
    if not items:
        raise ValueError(f"板块4 仓位目录为空：{_DIV_BOARD4_POS}")
    it = next((x for x in items if x.get("key") == key), None)
    if it is None:
        raise KeyError(f"板块4 仓位目录缺 {key}：{_DIV_BOARD4_POS}")
    return it, (it.get("signal") or {})


def _div_board4_catalog():
    """读板块4 仓位目录 -> ({key: item}, catalog)；缺目录直接抛错。"""
    cat = json.loads(_read(os.path.join(_ROOT, _DIV_BOARD4_POS)))
    items = cat.get("items") or []
    if not items:
        raise ValueError(f"板块4 仓位目录为空：{_DIV_BOARD4_POS}")
    return {x.get("key"): x for x in items}, cat


def parse_dividend_summary(_cfg):
    """板块4 总卡片：10 只红利标的 × V15/V14/V4【现仓位 → 预演仓位】+ 三策略平均。"""
    items, _cat = _div_board4_catalog()
    for k in ("dividend_v15", "dividend_v14", "dividend"):
        if k not in items:
            raise KeyError(f"板块4 仓位目录缺 {k}：{_DIV_BOARD4_POS}")
    s15 = items["dividend_v15"].get("signal") or {}
    s14 = items["dividend_v14"].get("signal") or {}
    s4 = items["dividend"].get("signal") or {}
    if not s15.get("rows"):
        raise ValueError("V15 信号缺少 rows：strategies/dividend/v15_amt_dd_xs1/daily/_v15_signal.json")
    if not s14.get("rows"):
        raise ValueError("V14 信号缺少 rows：strategies/dividend/v14_combo/daily/_v14_daily_signal.json")

    def _pair(cur, prev):
        cur = float(cur or 0)
        prev = float(prev if prev is not None else cur)
        return cur, prev

    m15 = {r.get("code"): _pair(r.get("m"), r.get("preview_m"))
           for r in s15.get("rows") or []}
    m14 = {r.get("code"): _pair(r.get("best_m"), r.get("preview_m"))
           for r in s14.get("rows") or []}
    # V4 覆盖全 10 只：现仓位 = 已确认持仓 positions，预演仓位 = 池内 preview_weight
    v4_pos = {p.get("code"): float(p.get("weight") or 0)
              for p in s4.get("positions") or []}
    v4_prev = {}
    for p in s4.get("pool") or []:
        pv = p.get("preview_weight")
        code = p.get("code")
        v4_prev[code] = float(pv) if pv is not None else v4_pos.get(code, 0.0)
    for code, w in v4_pos.items():
        v4_prev.setdefault(code, w)
    # V4 当前 / 预演档位倍率（总仓位档位：满仓 1.0 / 减半 0.5 / 清仓 0）
    pv4 = s4.get("preview") or {}
    m4_cur = float(s4.get("mult") if s4.get("mult") is not None else 1.0)
    m4_prev = float(pv4.get("mult") if pv4.get("mult") is not None else m4_cur)
    tier4 = s4.get("tier") or "—"
    tier4_pv = pv4.get("tier") or "—"
    rsi4 = s4.get("board_rsi")
    rsi4_pv = pv4.get("board_rsi")

    def _v4_base(weight, mult):
        """V4 单只基础权重（选中 = 1/2 = 50%）—— 由最终权重反推，再各自乘档位显示。"""
        if weight <= 1e-9:
            return 0.0
        if mult > 1e-9:
            return round(weight / mult, 6)
        return 0.5

    pool_path = os.path.join(_ROOT, "strategies", "dividend", "data", "_dividend_pool.json")
    funds = (json.loads(_read(pool_path)).get("funds") or [])
    if not funds:
        raise ValueError(f"红利标的池为空：{pool_path}")

    recs = []
    for order, f in enumerate(funds):
        code = f.get("code")
        idx = f.get("csi")
        v15 = m15.get(idx) if idx else None
        v14 = m14.get(idx) if idx else None
        v4_w = (v4_pos.get(code, 0.0), v4_prev.get(code, v4_pos.get(code, 0.0)))
        v4_base = (_v4_base(v4_w[0], m4_cur), _v4_base(v4_w[1], m4_prev))
        c15, p15 = v15 if v15 else (0.0, 0.0)
        c14, p14 = v14 if v14 else (0.0, 0.0)
        # V15/V14 现仓位 × V4 当前档位、预演仓位 × V4 预演档位
        adj15 = (c15 * m4_cur, p15 * m4_prev)
        adj14 = (c14 * m4_cur, p14 * m4_prev)
        adj4 = (v4_base[0] * m4_cur, v4_base[1] * m4_prev)
        avg_cur = (adj15[0] + adj14[0] + adj4[0]) / 3.0
        avg_prev = (adj15[1] + adj14[1] + adj4[1]) / 3.0
        recs.append({"order": order, "code": code, "name": f.get("name") or "",
                     "v15": v15, "v14": v14, "v4_base": v4_base,
                     "adj15": adj15, "adj14": adj14, "adj4": adj4,
                     "avg_cur": avg_cur, "avg_prev": avg_prev})
    recs.sort(key=lambda x: (-x["avg_prev"], -x["avg_cur"], x["order"]))

    def _fmt_pair(pair):
        if pair is None:
            return "—"
        return f"{pair[0] * 100:.1f}% → {pair[1] * 100:.1f}%"

    def _cls(pair):
        if pair is None:
            return "num"
        d = pair[1] - pair[0]
        return "num" + (" buy" if d > 1e-9 else (" sell" if d < -1e-9 else ""))

    rows, n_up, n_down, n_eq = [], 0, 0, 0
    for r in recs:
        d = r["avg_prev"] - r["avg_cur"]
        if d > 1e-9:
            act, n_up = "buy", n_up + 1
        elif d < -1e-9:
            act, n_down = "sell", n_down + 1
        else:
            act, n_eq = "hold", n_eq + 1
        avg_pair = (r["avg_cur"], r["avg_prev"])
        v15_txt = "—" if r["v15"] is None else _fmt_pair(r["adj15"])
        v14_txt = "—" if r["v14"] is None else _fmt_pair(r["adj14"])
        rows.append(_row(
            r["code"], r["name"], act, f"{r['avg_cur'] * 100:.1f}%",
            f"平均 {_fmt_pair(avg_pair)} · V15 {v15_txt}"
            f" · V14 {v14_txt} · V4 {_fmt_pair(r['adj4'])}",
            cells=[{"v": f"`{r['code']}` {r['name']}", "cls": ""},
                   {"v": v15_txt,
                    "cls": "num" if r["v15"] is None else _cls(r["adj15"])},
                   {"v": v14_txt,
                    "cls": "num" if r["v14"] is None else _cls(r["adj14"])},
                   {"v": _fmt_pair(r["adj4"]), "cls": _cls(r["adj4"])},
                   {"v": _fmt_pair(avg_pair), "cls": _cls(avg_pair)}]))

    a4 = s4.get("as_of") or items["dividend"].get("as_of")
    a14 = s14.get("as_of") or s14.get("asof") or items["dividend_v14"].get("as_of")
    a15 = s15.get("as_of") or s15.get("asof") or items["dividend_v15"].get("as_of")
    as_of = max([x for x in (a4, a14, a15) if x] or [None])
    tone = "buy" if n_up > n_down else ("sell" if n_down > n_up else "hold")
    top = recs[0] if recs else None
    top_txt = (f" · 平均预演最高 `{top['code']}` {top['name']} {top['avg_prev'] * 100:.1f}%"
               if top else "")
    v4_tier_txt = (f"V4 当前档位 {tier4}（×{m4_cur:g}）→ 预演档位 {tier4_pv}（×{m4_prev:g}）")
    return _entry(
        "dividend_summary", "红利 · 三策略总览（V4 / V14 / V15 · 现仓位 → 预演仓位，含 V4 档位）",
        as_of, f"升 {n_up} / 降 {n_down}", tone,
        f"{v4_tier_txt} · 10 只红利标的 · V15/V14 仓位已按 V4 档位缩放，表格显示最终仓位"
        f" · 第五列为三策略平均（按平均预演仓位降序）{top_txt}",
        rows,
        [["标的", f"{len(recs)} 只"],
         ["V4 当前档位", f"{tier4}（×{m4_cur:g}"
          + (f" · RSI {rsi4}" if rsi4 is not None else "") + "）"],
         ["V4 预演档位", f"{tier4_pv}（×{m4_prev:g}"
          + (f" · RSI {rsi4_pv}" if rsi4_pv is not None else "") + "）"],
         ["V15 快照", str(a15 or "—")],
         ["V14 快照", str(a14 or "—")],
         ["V4 信号", str(a4 or "—")],
         ["平均预演最高", f"{top['name']} {top['avg_prev'] * 100:.1f}%" if top else "—"]],
        note="板块4 总览卡（2026-12-29 用户要求；原 V4 / V14 / V15 三张明细卡默认隐藏，"
             "可在板块4 底部展开）：第一列为 10 只红利基金；第二至四列为 V15 / V14 / V4 "
             "的【现仓位 → 预演仓位】；第五列为三策略的【平均现仓位 → 平均预演仓位】，"
             "按平均预演仓位降序排序。"
             f"**V4 档位**：当前 {tier4}（倍率 ×{m4_cur:g}"
             + (f"，板块 RSI {rsi4}" if rsi4 is not None else "") + "）"
             f"、预演 {tier4_pv}（倍率 ×{m4_prev:g}"
             + (f"，板块 RSI {rsi4_pv}" if rsi4_pv is not None else "") + "）。"
             "**V15 / V14 的仓位按 V4 档位缩放**：现仓位 × V4 当前倍率、预演仓位 × V4 预演倍率，"
             "表格直接显示缩放后的最终仓位，不再展示乘法过程；"
             "V4 列为 V4 自身经档位缩放后的单只仓位。"
             "第五列平均仓位 = 调整后的 V15 / V14 / V4 三者等权平均。"
             "V15/V14 只覆盖 7 类指数标的，按跟踪指数代码（`pool.py::POOL` 的 `csi`）"
             "与基金对应：`008163` / `007760` / `005125` 不在其覆盖范围，该两列记 `—`，"
             "计算平均仓位时按 0% 计入。"
             "「现仓位」= 各策略最新已确认目标仓位（V15 `m` / V14 `best_m` / V4 已确认 `positions`），"
             "「预演仓位」= 下次或最新预演目标仓位（V15/V14 `preview_m` / V4 `preview_weight`）；"
             "V15/V14 为静态缓存快照，非当日实时信号。",
        src=_rel(os.path.join(_ROOT, _DIV_BOARD4_PICKS)),
        data=(f"V15 快照 {a15 or '—'} · V14 快照 {a14 or '—'} · V4 信号 {a4 or '—'}"
              "（月末确认，月中为预览）"),
        cols=["红利标的", "V15 现仓位 → 预演仓位", "V14 现仓位 → 预演仓位",
              "V4 现仓位 → 预演仓位", "三策略平均 现仓位 → 预演仓位"],
        col_cls=["", "num", "num", "num", "num"],
        all_rows=True,
        img=(_DIV_SUMMARY_IMG if os.path.exists(os.path.join(_ROOT, _DIV_SUMMARY_IMG)) else ""),
        img_cap="V16 vs 恒持 / V4 / V15 / V14（统一口径 · 总资金 100% · 无杠杆；"
                "月末信号次月生效 · 单边 0.10% · 空仓 1.5%/年；点击放大）",
    )


def parse_dividend(_cfg):
    # 2026-10-26 每日操作 = V4 RSI14 择时；2026-10-30 起 V9 五因子温度一并纳入（同卡片展示）
    _it, d = _div_board4_item("dividend")
    as_of = d.get("as_of")
    tier = d.get("tier") or "—"
    mult = float(d.get("mult") or 0)
    tone = "buy" if mult >= 0.99 else ("watch" if mult > 0.01 else "sell")

    positions = d.get("positions") or []
    pos = {p.get("code"): float(p.get("weight") or 0) for p in positions}
    prev = d.get("preview") or {}
    rsi = {p.get("code"): p.get("rsi") for p in prev.get("picks") or []}
    pool = sorted(d.get("pool") or [],
                  key=lambda p: (p.get("rsi") if p.get("rsi") is not None
                                 else rsi.get(p.get("code"))) or 999)

    nd = d.get("next_decision") or "—"
    rows = []
    for p in pool:
        code = p.get("code")
        w = pos.get(code, 0.0)
        act, label = ("hold", f"持有 {w * 100:.0f}%") if w > 0 else ("none", "空仓")
        r = p.get("rsi")
        if r is None:
            r = rsi.get(code)
        pv = p.get("preview_weight")
        if pv is None:
            dec = "待定"
        elif float(pv) > 1e-9:
            dec = f"预计入选 {float(pv) * 100:.0f}%"
        else:
            dec = "预计落选"
        # 池 10 只只是候选广度，逐只 RSI 才是「为什么选这 2 只」的依据 —— 空仓行的读数也要给全。
        detail = (f"RSI14 {r:.1f}" if r is not None else "RSI14 —（今日无快照）")
        detail += f" · 权重 {w * 100:.0f}%"
        # best_txt 由 daily.py 按 fit.py 口径生成（含「持平」处理），看板不重复实现
        if p.get("best_txt"):
            detail += f" · 最优 {p['best_txt']}"
        detail += f" · 下次 {nd} {dec}"
        rows.append(_row(code, p.get("name"), act, label, detail))

    holds = "、".join(f"`{p.get('code')}` {float(p.get('weight') or 0) * 100:.0f}%"
                     for p in positions) or "空仓"
    # 「下次预计」是策略自带的预演（用未走完的本月数据，非前瞻）—— 直接摆到卡片摘要与 chip 上，
    # 否则它只藏在明细表第四列，容易被读成「今天没有建议」。
    prev_tier = prev.get("tier") or "—"
    preview = f" · 下次 {nd} 预计 {prev_tier}"
    if prev.get("changed"):
        tgt = "、".join(f"`{t.get('code')}` {float(t.get('weight') or 0) * 100:.0f}%"
                       for t in prev.get("target") or []) or "空仓"
        preview += f"，会换仓 → {tgt}"
    else:
        preview += "，持仓不变"

    # 2026-10-30 起 V9 估值温度独立成卡（见 parse_dividend_v9）：V4 只管「仓位怎么摆」，
    # V9 只管「贵不贵、额度给谁」，混在一张表里会被读成同一层决策。
    return _entry(
        "dividend", "红利 V4 · RSI14 择时", as_of,
        tier.replace("（", " ").replace("）", ""), tone,
        f"板块 RSI {d.get('board_rsi', '—')} · 持 {holds}{preview}", rows,
        [["板块 RSI", str(d.get("board_rsi", "—"))], ["档位", tier],
         ["持仓", f"{len(positions)} 只 · {sum(pos.values()) * 100:.0f}%"],
         ["下次决策", f"{nd} · 预计 {prev_tier}"]],
        note=f"V4 · RSI14 择时（月末收盘确认、次日开盘执行；月中为预览）：板块(池内 {len(pool)} 只)"
             "RSI 均值 ≥70 清仓 / ≥50 减半，横截面取 RSI 最低 2 只等权。"
             f"**池 {len(pool)} 只只是候选广度 —— 每期只持 RSI 最低 2 只，其余 {len(pool) - 2} 只权重 0**，"
             "不要按池内只数买入。「最优」= 该标的单独跑同一套 RSI 规则 vs 买入持有（`fit.py`），"
             "标「买入持有」的标的被 RSI 减仓是负和。2026-11-20 起池由 5 只筛池改为全池。"
             "V9 五因子估值温度已拆成板块4 的第二张卡。",
        src=_rel(os.path.join(_ROOT, _DIV_BOARD4_PICKS)),
        data=f"基金累计净值 {as_of} · 生效信号 {d.get('signal_date')} 收盘（月末确认，月中为预览）",
        cols=["代码", "名称", "本月动作", "RSI / 权重 / 最优策略 / 下次预计"],
        # 池 10 只、「空仓那 8 只的 RSI」正是横截面选 2 只的依据 —— 这一卡不吃
        # 「只看有动作」筛选，否则每天只剩 2 行，看不出档位是怎么来的。
        all_rows=True,
    )


def parse_dividend_v14(_cfg):
    """V14 逐标的最优策略仓位（精简 11 列，按下次预演仓位降序）。"""
    _it, d = _div_board4_item("dividend_v14")
    # 组合策略全名过长，看板用简称，全名在卡片 note 里给出对应关系
    short_lab = {
        "dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80": "组合A",
        "T_amt_chg+dd[geo][gate+xs1]": "组合B",
        "dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20": "组合C",
    }
    recs = sorted(
        d.get("rows") or [],
        key=lambda r: (
            -float(
                r.get("preview_m")
                if r.get("preview_m") is not None
                else (r.get("best_m") or 0)
            ),
            r.get("rank") or 999,
        ),
    )
    act_cls = {"加仓": "buy", "减仓": "sell"}
    rows, nb, ns, nh, pb, ps, ph, poss = [], 0, 0, 0, 0, 0, 0, []
    for r in recs:
        act = act_cls.get(r.get("action"), "hold")
        if act == "buy":
            nb += 1
        elif act == "sell":
            ns += 1
        else:
            nh += 1
        pact = act_cls.get(r.get("preview_action"), "hold")
        if pact == "buy":
            pb += 1
        elif pact == "sell":
            ps += 1
        else:
            ph += 1
        pos = float(r.get("best_m") or 0)
        prev = float(r.get("best_prev") or 0)
        ppos = float(r.get("preview_m") if r.get("preview_m") is not None else pos)
        pdelta = float(r.get("preview_delta") or 0) * 100
        poss.append(pos)
        delta = float(r.get("delta") or 0) * 100
        tr = r.get("best_top_rate")
        rank = f"{r.get('rank')}" + (" ★" if r.get("selected") else "")
        score = f"{float(r.get('best_score') or 0):.3f}" if r.get("best_score") is not None else "—"
        top = f"{tr * 3:.0f}/3" if tr is not None else "—"
        gate = r.get("gate_state") or "—"
        detail = (f"稳健分 {score} · 三段夺冠 {top} · 最适配 `{r.get('best_lab')}`"
                  f" · {r.get('band')}（{r.get('focus')} {float(r.get('t_focus') or 0):.1f}）"
                  f" · Δ {delta:+.1f}pp" + (f" · 闸 {gate}" if gate != "—" else "")
                  + f" · 下次预演 {ppos * 100:.1f}%（{pdelta:+.1f}pp {r.get('preview_action') or '维持'}）")
        rows.append(_row(
            r.get("code"), r.get("short"), act, f"{pos * 100:.1f}%", detail,
            cells=[{"v": rank, "cls": "c"},
                   {"v": f"{r.get('code')} {r.get('short')}", "cls": "n"},
                   {"v": f"`{short_lab.get(r.get('best_lab'), r.get('best_lab'))}`", "cls": "opt"},
                   {"v": score, "cls": "num opt"},
                   {"v": f"{pos * 100:.1f}%", "cls": "num"},
                   {"v": f"{prev * 100:.1f}%", "cls": "num"},
                   {"v": f"{delta:+.1f}pp",
                    "cls": "num" + (f" {act}" if act in ("buy", "sell") else "")},
                   {"v": r.get("action") or "维持", "cls": f"a {act}"},
                   {"v": f"{ppos * 100:.1f}%", "cls": "num"},
                   {"v": f"{pdelta:+.1f}pp",
                    "cls": "num" + (f" {pact}" if pact in ("buy", "sell") else "")},
                   {"v": r.get("preview_action") or "维持", "cls": f"a {pact}"}]))
    mean_pos = sum(poss) / len(poss) * 100 if poss else 0.0
    tone = "buy" if nb > ns else ("sell" if ns > nb else "hold")
    badge = f"加 {nb} / 减 {ns}"
    return _entry(
        "dividend_v14", "红利 V14 · 逐标的最优策略仓位", d.get("as_of"), badge, tone,
        f"7 类红利标的 · 平均目标仓位 {mean_pos:.0f}% · 加仓 {nb} / 减仓 {ns} / 维持 {nh}"
        f" · 下次预演（截至 {d.get('preview_asof') or '—'}）：加 {pb} / 减 {ps} / 维持 {ph}"
        f"（非确认信号）· 静态缓存快照（滞后 {d.get('lag_days', '—')} 天，非当日实时信号）",
        rows,
        [["快照", str(d.get("as_of") or "—")],
         ["滞后", f"{d.get('lag_days', '—')} 天"],
         ["加/减", f"{nb}/{ns}"],
         ["平均目标仓位", f"{mean_pos:.0f}%"],
         ["预演截至", str(d.get("preview_asof") or "—")]],
        note="V14 · 逐标的最优策略仓位（2026-12-26 用户要求替换板块4 原 V9 卡片）："
             "第 6 步以步骤 4 前三最优单因子策略 + 步骤 5 前三最优组合因子策略，按「收益 + 三段稳定性」"
             "综合分（稳定性权重 0.70）为 7 类红利标的各选一个稳健最适配策略；第 7 步按该策略最新月末"
             "仓位系数给出目标仓位，Δ = 最新 − 上一有效观测月末，±0.05 判加仓 / 减仓 / 维持。"
             "表格为 `strategies/dividend/v14_combo/daily/_v14_daily_signal.md` §1 的精简版"
             "（去掉数据日期 / 来源 / 板块闸 / 三段夺冠 / 主因子温度 / 温度带列），"
             "按**下次预演仓位降序**，"
             "「排名」列为第 6 步稳健适配排名。组合策略简称：组合A ="
             " `dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80`、组合B ="
             " `T_amt_chg+dd[geo][gate+xs1]`、组合C ="
             " `dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20`。"
             "**下次预演**用缓存最新已收盘行（`preview_asof`，仅已收盘 bar）按同一 `coef_of_spec`"
             "推算当月末目标仓位与相对本次确认仓位的 Δ/动作，**非确认信号**，月末收盘前仍会变化；"
             "每日操作脚本不联网，需盘后手动跑 `python strategies/dividend/v14_combo/_data.py --refresh`"
             " 才会推进预演时点。"
             "`gate+xs1` / `@0.80` / `@0.20` 在第 6 步按单标的独立运行口径回测，"
             "**7 行仓位不可直接相加当作组合权重**。本卡为静态缓存快照，不联网刷新；"
             "原 V9 五因子估值温度已撤出板块4，产物保留于 `strategies/dividend/v9_temp5/daily/`。",
        src=_rel(os.path.join(_ROOT, _DIV_BOARD4_PICKS)),
        data=(f"静态缓存 {d.get('as_of')} · 观测月末 {'/'.join(d.get('signal_dates') or [])}"
              + (f" · 预演截至 {d.get('preview_asof')}" if d.get("preview_asof") else "")),
        cols=["排名", "标的", "稳健最适配策略", "稳健分", "最新目标仓位", "上月末", "Δ", "操作",
              "下次预演仓位", "预演Δ", "下次预演动作"],
        col_cls=["", "", "opt", "opt", "num", "num", "num", "", "num", "num", ""],
        all_rows=True,
    )


def parse_dividend_v15(_cfg):
    """V15 双因子温度分位闸 + 最冷单标的（10 列，按今日 Q 升序）。"""
    _it, d = _div_board4_item("dividend_v15")
    rows_src = d.get("rows") or []
    if not rows_src:
        raise ValueError("V15 信号缺少 rows：strategies/dividend/v15_amt_dd_xs1/daily/_v15_signal.json")
    recs = sorted(rows_src, key=lambda r: float(r.get("q_preview") or 999))

    def _f(v, nd=1, default=float("nan")):
        try:
            x = float(v)
        except (TypeError, ValueError):
            return default
        return x if math.isfinite(x) else default

    def _name(code):
        for r in rows_src:
            if r.get("code") == code:
                return f"{code} {r.get('short') or ''}".strip()
        return str(code or "—")

    act_cls = {"加仓": "buy", "减仓": "sell", "维持": "hold"}
    rows, nb, ns = [], 0, 0
    for r in recs:
        act = act_cls.get(r.get("action"), "hold")
        if act == "buy":
            nb += 1
        elif act == "sell":
            ns += 1
        pact = act_cls.get(r.get("preview_action"), "hold")
        m = _f(r.get("m"), 0.0) or 0.0
        delta = (_f(r.get("delta"), 0.0) or 0.0) * 100
        q = _f(r.get("q"))
        qp = _f(r.get("q_preview"))
        pm = _f(r.get("preview_m"), 0.0) or 0.0
        pd = (_f(r.get("preview_delta"), 0.0) or 0.0) * 100
        qrank = r.get("q_preview_rank")
        nm = f"{r.get('code')} {r.get('short')}" + (" ★" if r.get("selected") else "")
        rows.append(_row(
            r.get("code"), r.get("short"), act, f"{m * 100:.1f}%",
            f"Q {q:.1f} · 目标 {m * 100:.1f}% · Δ {delta:+.1f}pp · {r.get('action')}",
            cells=[{"v": str(qrank) if qrank is not None else "—", "cls": "c"},
                   {"v": nm, "cls": "n"},
                   {"v": "—" if not math.isfinite(q) else f"{q:.1f}", "cls": "num"},
                   {"v": f"{m * 100:.1f}%", "cls": "num"},
                   {"v": f"{delta:+.1f}pp",
                    "cls": "num" + (f" {act}" if act in ("buy", "sell") else "")},
                   {"v": r.get("action") or "维持", "cls": f"a {act}"},
                   {"v": "—" if not math.isfinite(qp) else f"{qp:.1f}", "cls": "num"},
                   {"v": f"{pm * 100:.1f}%", "cls": "num"},
                   {"v": f"{pd:+.1f}pp",
                    "cls": "num" + (f" {pact}" if pact in ("buy", "sell") else "")},
                   {"v": r.get("preview_action") or "维持", "cls": f"a {pact}"}]))

    by_code = {r.get("code"): r for r in rows_src}
    picked = d.get("picked")
    picked_row = by_code.get(picked) or {}
    picked_m = _f(picked_row.get("m"), 0.0) or 0.0
    prev_pick = d.get("picked_preview")
    prev_row = by_code.get(prev_pick) or {}
    prev_pm = _f(prev_row.get("preview_m"), 0.0) or 0.0
    tone = "buy" if nb > ns else ("sell" if ns > nb else "hold")
    gate = d.get("gate") or "—"
    gate_pv = d.get("gate_preview") or "—"
    qbar, qbar_pv = _f(d.get("qbar")), _f(d.get("qbar_preview"))
    c_thr, h_thr = _f(d.get("c_thr")), _f(d.get("h_thr"))
    badge = f"{gate} · {picked_row.get('short') or picked or '—'} {picked_m * 100:.0f}%"
    preview_txt = (f"下次预演（{d.get('preview_date') or '—'}）{gate_pv}"
                   + (f"（Q̄ {qbar_pv:.1f}）" if math.isfinite(qbar_pv) else "")
                   + f" · 选 {_name(prev_pick)} {prev_pm * 100:.0f}%（非确认信号）"
                   if d.get("preview_date") else "下次预演 —")
    summary = (f"7 类红利标的 · 最新月末 {d.get('last_month') or '—'} 板块闸 {gate}"
               + (f"（Q̄ {qbar:.1f}，闸 {h_thr:.1f}/{c_thr:.1f}）" if math.isfinite(qbar)
                  and math.isfinite(c_thr) and math.isfinite(h_thr) else "")
               + f" · 选最冷 1 只 {_name(picked)} {picked_m * 100:.0f}% · {preview_txt}"
               + f" · 静态缓存快照（滞后 {d.get('lag_days', '—')} 天，非当日实时信号）")
    return _entry(
        "dividend_v15", "红利 V15 · 双因子温度分位闸 + 最冷单标的", d.get("as_of") or d.get("asof"),
        badge, tone, summary, rows,
        [["快照", str(d.get("as_of") or d.get("asof") or "—")],
         ["滞后", f"{d.get('lag_days', '—')} 天"],
         ["最新月末", str(d.get("last_month") or "—")],
         ["板块闸", gate + (f"（Q̄ {qbar:.1f}）" if math.isfinite(qbar) else "")],
         ["下次预演", gate_pv + (f"（Q̄ {qbar_pv:.1f}）" if math.isfinite(qbar_pv) else "")]],
        note="V15 · 双因子温度分位闸 + 最冷单标的（2026-12-28 用户要求在板块4 新开卡片）："
             "从 v14 第 5 步 5★ `T_amt_chg+dd[geo][gate+xs1]` 拆出的「简洁/高超额版」。"
             "`amt_chg`（成交额 12 月变化率）与 `dd`（距 12 月高点回撤）按冻结三件套"
             "（W60 / T20 / sign=+1）逐标的换算 0–100 温度，几何融合 `Q=√(T_amt_chg·T_dd)`；"
             "分位闸在 `Q̄` 训练段（前 70%）上取清仓/减半阈值（≥c 清仓、≥h 减半、其余满仓），"
             "横截面 `xs1` 只选 Q 最低（最冷）的 1 只等权、乘以闸档得月末目标仓位，其余现金。"
             "表格为 `strategies/dividend/v15_amt_dd_xs1/daily/_v15_signal.md` 的精简版，"
             "**按今日预演日 Q 升序排序**（第 1 行即今日最冷），★ = 最新月末选中的标的。"
             "**`xs1` 是组合层单标的集中持仓 —— 每期只持有最冷 1 只，7 行仓位不可相加或当作逐标的独立信号**。"
             "本卡为静态缓存快照，不联网刷新；需盘后手动跑 "
             "`python strategies/dividend/v14_combo/_data.py --refresh` 推进缓存。",
        src=_rel(os.path.join(_ROOT, "strategies", "dividend", "v15_amt_dd_xs1",
                              "daily", "_v15_signal.md")),
        data=(f"静态缓存 {d.get('as_of') or d.get('asof') or '—'} · 观测月末 "
              f"{d.get('last_month') or '—'}"
              + (f" · 预演截至 {d.get('preview_date')}" if d.get("preview_date") else "")),
        cols=["今日Q排名", "标的", "Q", "最新目标仓位", "Δ", "操作", "今日Q", "预演仓位", "预演Δ", "预演动作"],
        col_cls=["c", "n", "num", "num", "num", "", "num", "num", "num", ""],
        all_rows=True,
    )


def parse_growth_div(_cfg):
    path = os.path.join(_ROOT, "strategies", "growth_div_rotation", "v0", "daily", "_gd_signal.json")
    d = json.loads(_read(path))
    snap = d.get("snapshot") or {}
    act_txt = d.get("action_tomorrow") or "不动"
    tone = {"切成长": "buy", "切红利": "sell"}.get(act_txt, "hold")
    rows = [_row(
        d.get("current_position_code"), d.get("current_position"), tone, act_txt,
        f"{d.get('reason', '')} · R {snap.get('R'):.4f} vs MA20 {snap.get('ma20'):.4f} · "
        f"Q {float(snap.get('q') or 0) * 100:.1f}%" if snap.get("R") else d.get("reason", ""),
    )]
    return _entry(
        "growth_div_rotation", "成长/红利轮动", d.get("as_of"),
        act_txt, tone,
        f"持仓 {d.get('current_position')} · 明日 {act_txt} · {d.get('reason', '')}",
        rows,
        [["R", f"{snap.get('R', 0):.2f}"], ["MA20", f"{snap.get('ma20', 0):.2f}"],
         ["Q", f"{float(snap.get('q') or 0) * 100:.1f}%"],
         ["本月切换", f"{d.get('month_switches')}/{d.get('month_cap')}"]],
        note="二元轮动（成长 / 红利·现金），信号用指数收盘，次日开盘执行。",
        src=_rel(os.path.join(_ROOT, "strategies", "growth_div_rotation", "v0", "daily", "_signal_report.md")),
        data=f"指数日线（科创50 000688 ÷ 中证红利 000922）{snap.get('date') or d.get('as_of')}",
    )


def parse_gd_v1(_cfg):
    """成长/红利轮动 v1：R 的绝对水位（0.20/0.31）+ 5 期分批，与 v0 的 MA20 缓冲带并列。"""
    daily = _cfg["daily"]
    d = json.loads(_read(os.path.join(_ROOT, daily["signal_json"])))
    act = d.get("action") or "不动"
    tone = {"切成长": "buy", "切红利": "sell", "分批中": "watch"}.get(act, "hold")
    t = d.get("trigger") or {}
    side = d.get("target") or "dividend"
    ex = (d.get("exec") or {}).get(side) or {}
    rows = [_row(ex.get("code"), f"{d.get('target_label', side)}侧", tone, act,
                 f"{d.get('reason', '')} · R {d.get('R')} 昨 {d.get('R_prev')} · "
                 f"{t.get('dist_text', '')}")]
    return _entry(
        "gd_v1", "成长/红利轮动 v1 · 绝对阈值", d.get("as_of"), act, tone,
        f"持 {d.get('target_label', side)} · 今日 {act} · {t.get('dist_text', '')}",
        rows,
        [["R", f"{float(d.get('R') or 0):.4f}"],
         ["阈值 LOW/HIGH", f"{d.get('low')} / {d.get('high')}"],
         ["当前标的", str(d.get("target_label", side))],
         ["分批剩余", f"{d.get('pending_left')} 份"]],
        note="v1 = R 的**绝对水位**（科创50 ÷ 中证红利）：R≤0.20 清红利分 5 期买成长 / R≥0.31 清成长分 5 期买红利 / "
             "中间地带不动、只按定投日买当前标的。与 v0 的差别：v0 看 R 相对 MA20±1% 缓冲带 + 250 日分位（无量纲、换标的不失效），"
             "v1 看绝对水位（量纲相关，换指数/基期必须重标定）。回测 2020-01~2026-10：v1 年化 +11.31%/回撤 -45.55%/Calmar 0.25、"
             "全期仅 2 次换仓；v0 +9.43%/-35.78%/Calmar 0.26、64 次切换 —— 风险调整后打平，v1 阈值近乎惰性。",
        src=_rel(os.path.join(_ROOT, daily["signal_report"])),
    )


def parse_gd_v2(_cfg):
    """成长/红利轮动 v2：R 绝对水位 0.35/0.65，一次性整仓切换（**信号层裸基准**）。"""
    daily = _cfg["daily"]
    d = json.loads(_read(os.path.join(_ROOT, daily["signal_json"])))
    act = d.get("action") or "不动"
    tone = {"加仓成长": "buy", "减仓成长": "sell"}.get(act, "hold")
    t = d.get("trigger") or {}
    cur_w = float(d.get("current_w") or 0)
    side = "growth" if cur_w >= 0.5 else "dividend"
    ex = (d.get("exec") or {}).get(side) or {}
    rows = [_row(ex.get("code"), f"{d.get('current_label')}侧 {cur_w:.0%}", tone, act,
                 f"{d.get('reason', '')} · {t.get('dist_text', '')}")]
    return _entry(
        "gd_v2", "成长/红利轮动 v2 · 绝对水位 0.35/0.65", d.get("as_of"), act, tone,
        f"持 {d.get('current_label')}（成长 {cur_w:.0%}）· 明日 {act} · R {d.get('R')}",
        rows,
        [["R", f"{float(d.get('R') or 0):.4f}"],
         ["阈值 LOW/HIGH", f"{d.get('low')} / {d.get('high')}"],
         ["成长权重", f"{cur_w:.0%} → {float(d.get('target_w') or 0):.0%}"],
         ["下次触发", t.get("dist_text", "—")]],
        note="v2 = R 的**绝对水位**（创业板指 ÷ 中证红利）：R≤0.35 满仓成长 / R≥0.65 满仓红利 / "
             "中间带保持原仓，无冷却、无分批。全期 +17.27%/-51.85%/Calmar 0.33 —— 年化家族最高，"
             "但回撤比它换着持有的中证红利（-46.51%）还深，**定位是「信号层裸基准」**、"
             "不是可直接实盘的仓位方案；要看风控层的加成请对照同一板块的 v5 卡。"
             "阈值是全样本内挑出的绝对值（量纲相关），换指数/基期须重标定。",
        src=_rel(os.path.join(_ROOT, daily["signal_report"])),
    )


def _gd_side_act(cur, nxt):
    """权重变化 -> (动作类型, 说明)。"""
    if nxt - cur > 1e-6:
        return "buy", f"{cur:.0%} → {nxt:.0%}"
    if cur - nxt > 1e-6:
        return "sell", f"{cur:.0%} → {nxt:.0%}"
    return "hold", f"维持 {cur:.0%}"


# 板块3「风格轮动」仓位目录 / 维护表（strategies/growth_div_rotation/research/_board3_positions.py 生成）
_GD_BOARD3_POS = "data/digest/board3/_gd_board3_positions.json"
_GD_BOARD3_PICKS = "data/digest/board3/_gd_board3_picks.md"


def parse_gd_v5(_cfg):
    """成长/红利轮动 v5：R 水位 + 双侧 MA200 闸门 + 18% 波动率目标（**家族风险调整最优**）。

    读 `data/digest/board3/_gd_board3_positions.json`（由
    `strategies/growth_div_rotation/research/_board3_positions.py` 生成）。
    """
    daily = _cfg["daily"]
    cat = json.loads(_read(os.path.join(_ROOT, _GD_BOARD3_POS)))
    items = cat.get("items") or []
    if not items:
        raise ValueError(f"板块3 仓位目录为空：{_GD_BOARD3_POS}")
    it = next((x for x in items if x.get("key") == "gd_v5"), None)
    if it is None:
        raise KeyError(f"板块3 仓位目录缺 gd_v5：{_GD_BOARD3_POS}")
    d = it.get("signal") or {}
    act = d.get("action") or "不动"
    tone = ("buy" if "加仓" in act else
            "sell" if ("减仓" in act or "降仓" in act) else
            "watch" if "限速" in act else "hold")
    w = d.get("weights") or {}
    nx = d.get("next") or {}
    nw = nx.get("weights") or {}
    ex = d.get("exec") or {}
    tr = d.get("trend") or {}
    vol = d.get("vol")

    rows = []
    for key, label in (("growth", "成长 · 创业板"), ("div", "红利 · 中证红利"), ("cash", "现金 · 货基/短债")):
        cur, nxt = float(w.get(key) or 0), float(nw.get(key) or 0)
        a, txt = _gd_side_act(cur, nxt)
        code = (ex.get(key) or {}).get("code") or "—"
        rows.append(_row(code, label, a, txt,
                         f"{label}目标 {nxt:.0%}" if key != "cash" else f"风险预算腾出 {nxt:.0%}"))

    broken = [n for n, k in (("创业板指", "growth_broken"), ("中证红利", "div_broken")) if tr.get(k)]
    badge = act if act != "不动" else f"在场 {float(w.get('growth') or 0) + float(w.get('div') or 0):.0%}"
    return _entry(
        "gd_v5", "成长/红利轮动 v5 · 水位+趋势+波动目标", d.get("as_of"), badge, tone,
        f"成长 {float(w.get('growth') or 0):.0%} / 红利 {float(w.get('div') or 0):.0%} / "
        f"现金 {float(w.get('cash') or 0):.0%} · 明日 {act}"
        + (f" · {'/'.join(broken)}破 MA200" if broken else ""),
        rows,
        [["R", f"{float(d.get('R') or 0):.4f}"],
         ["缩放系数", f"{float(d.get('scale') or 0):.0%}（目标波动 {float(d.get('target_vol') or 0):.0%}）"],
         ["已实现波动", "—" if vol is None else f"{float(vol):.1%}"],
         ["距上次调仓", f"{nx.get('gap', '—')} 日" + ("（限速中）" if nx.get("throttled") else "")]],
        note="v5 = v3 的 R 水位 + **双侧 MA200 闸门**（破线该侧减半、削掉的进现金）+ "
             "**18% 波动率目标**（120 日已实现波动缩放总仓位，死区 0.15）+ 全局限速 10 日。"
             "全期 +14.23%/-26.74%/夏普 0.88/Calmar 0.53，**家族风险调整最优**；代价是年化比 v3 少 1.4pp、"
             "平均只在场 63%（缩放均值 0.80，仅 3% 交易日满仓）。注意趋势层的贡献会随市场阶段反转："
             "2010~2021 有效（v3 反超 v2 +0.97pp），2021~2026 拖累（v3 落后 v2 6.07pp）。",
        src=_rel(os.path.join(_ROOT, _GD_BOARD3_PICKS)),
        data=f"指数日线（创业板指 399006 ÷ 中证红利 000922）{d.get('as_of')}",
        cols=["执行代码", "资产", "动作", "目标仓位"],
        # 仓位图由 scan.py 每日按当日权重重画，卡片里直接内嵌（缺图时留空，不影响卡片）
        img=daily.get("chart") or "",
        img_cap="三资产仓位（堆叠）+ 创业板指 / 中证红利点位（右轴 1 / 右轴 2）+ 风格比值 R"
                "（下栏，0.35 / 0.65 为切换阈值）· 每日随 scan.py 重画",
    )


# 板块5「技术指标」卡（2026-12-24 用户要求：把 V20 每日操作重新加入板块5 卡片并重点标注；
# 2026-12-25 用户要求删掉「今日仓位前五 / 波动层仓位前五」，最优策略只留「总仓位前五」+「本周前五」；
# 2026-12-29 用户要求去掉 V20 波动层日频/月频两行，并把 V23×V20 叠加行重点标注；
# V2/V3/V6/V7/V11/V17/V22 与旧 research/daily_top5/ 仍已删除）。
# 人类维护表 = data/digest/board5/_tech_board5_picks.md；今日仓位目录 = `_TECH_BOARD5_POS`
# （由 strategies/tech_indicators/research/_board5_positions.py 从 rule_full 每日操作表与
# V23×V20 叠加每日产物生成），渲染期只读目录、不重算策略（与板块1/2 的 boardN 目录分工一致）。
_TECH_BOARD5_POS = "data/digest/board5/_tech_board5_positions.json"
_TECH_BOARD5_PICKS = "data/digest/board5/_tech_board5_picks.md"
_RULE_OPS_ROWS = (
    # 2026-12-25 用户要求：删掉「今日仓位前五」「波动层仓位前五」两行，只留总仓位前五
    ("总仓位前五", "total", "总仓位 = 已含层直接取今日仓位，否则 今日仓位 × 波动层仓位"),
)
_DROPPED_TECH_ROWS = (
    "最优策略 · 今日仓位前五", "最优策略 · 波动层仓位前五",
    "V20 波动层-日频-总仓位前五", "V20波动层-月频-总仓位前五★",
    "V20 波动层 仓位前五",
)
_DROPPED_TECH_STATS = (
    "今日仓位前五", "波动层仓位前五",
    "V20 波动层-日频", "V20波动层-月频",
)
_TOP_MARKS = "①②③④⑤"


def _rule_full_row(legs, code, field, field_desc, sharp, n, dropped, hi=False):
    """由 rule_full 的 legs（保留标的）按总仓位降序拼一行「最优策略-日频-总仓位前五」。"""
    top = sorted(legs, key=lambda x: -float(x.get(field) or 0))[:5]
    items = []
    for i, x in enumerate(top):
        mark = _TOP_MARKS[i] if i < len(_TOP_MARKS) else f"{i + 1}."
        nm = x.get("name") or "—"
        leg_code = x.get("leg") or ""
        strat = x.get("strategy") or ""
        val = float(x.get(field) or 0)
        txt = f"{mark} {nm}" + (f"(`{leg_code}`)" if leg_code else "")
        if strat:
            txt += f" {strat}"
        txt += f" **{val:.1%}**"
        items.append(txt)
    avg = sum(float(x.get(field) or 0) for x in top) / len(top) if top else 0.0
    detail = ("\n".join(items)
              + f"\n{n} 只（最优策略夏普≥{sharp:.2f}，剔除 {dropped} 只）按总仓位降序；"
              + f"前五平均 {avg:.1%} · {field_desc}")
    row_fn = _hi_row if hi else _row
    return row_fn(code, f"夏普≥{sharp:.2f} · {n} 只 · 前五平均 {avg:.0%}",
                  "hold", "日频总仓位前五", detail)


def _v23_overlay_row_from_item(it, code=None, ref=None):
    """由 board5 目录的 V23×V20 叠加条目拼一行「今日仓位前五」（普通行，非重点标注）。"""
    top = it.get("top5") or []
    items = []
    for i, x in enumerate(top[:5]):
        mark = _TOP_MARKS[i] if i < len(_TOP_MARKS) else f"{i + 1}."
        nm = x.get("name") or x.get("code") or "—"
        leg_code = x.get("code") or ""
        wt = float(x.get("weight") or 0)
        txt = f"{mark} {nm}(`{leg_code}`) **{wt:.1%}**"
        act = x.get("action") or ""
        if act and act != "持有":
            txt += f"（{act}）"
        if x.get("stale"):
            txt += f" ⚠数据 {x.get('data_date') or '—'}"
        items.append(txt)
    n = int(it.get("n_legs") or len(it.get("legs") or []))
    avg_t = float(it.get("avg_target") or 0)
    avg_s = float(it.get("avg_state") or 0)
    nbuy = int(it.get("n_buy") or 0)
    nsell = int(it.get("n_sell") or 0)
    nhold = int(it.get("n_hold") or 0)
    nempty = int(it.get("n_empty") or 0)
    stale = it.get("stale") or []
    detail = ("\n".join(items)
              + f"\n{n} 只平均今日仓位 {avg_t:.1%}（前日 {avg_s:.1%}）；"
              + f"买入 {nbuy} / 卖出 {nsell} / 持有 {nhold} / 空仓 {nempty}；"
              + "今日仓位 = 原版 MACD+BOLL[pow2] 仓位 × V20 缩放（全局趋势 20%/震荡 10%）")
    if stale:
        detail += f"；行情陈旧：{', '.join(stale)}（按各自末根有效日计算）"
    if ref:
        detail += f"\n明细：`{ref}`"
    return _row(code or "V23×V20 叠加-今日仓位前五★",
                f"{n} 只 · 平均仓位 {avg_t:.1%}",
                "hold", "今日仓位前五★", detail)


def _v23_overlay_7d_lock_row_from_item(it, code=None, ref=None):
    """由 board5 目录的 V23×V20 叠加(7 日锁仓)条目拼一行「叠加锁仓执行仓位前五」（琥珀底 ★ 重点标注）。"""
    top = it.get("top5") or []
    items = []
    for i, x in enumerate(top[:5]):
        mark = _TOP_MARKS[i] if i < len(_TOP_MARKS) else f"{i + 1}."
        nm = x.get("name") or x.get("code") or "—"
        leg_code = x.get("code") or ""
        wt = float(x.get("weight") or 0)
        txt = f"{mark} {nm}(`{leg_code}`) **{wt:.1%}**"
        gap = float(x.get("lock_gap") or 0)
        act = x.get("action") or ""
        if gap > 0:
            txt += f"（锁仓顺延 {gap:.1%}）"
        elif act and act != "持有":
            txt += f"（{act}）"
        if x.get("stale"):
            txt += f" ⚠数据 {x.get('data_date') or '—'}"
        items.append(txt)
    n = int(it.get("n_legs") or len(it.get("legs") or []))
    avg_t = float(it.get("avg_target") or 0)
    avg_s = float(it.get("avg_state") or 0)
    sig_m = float(it.get("signal_exposure_mean") or 0)
    base_m = float(it.get("base_exec_exposure_mean") or 0)
    nbuy = int(it.get("n_buy") or 0)
    nsell = int(it.get("n_sell") or 0)
    nhold = int(it.get("n_hold") or 0)
    nempty = int(it.get("n_empty") or 0)
    stale = it.get("stale") or []
    detail = ("\n".join(items)
              + f"\n{n} 只平均叠加锁仓执行仓位 {avg_t:.1%}（前日 {avg_s:.1%}；"
              + f"信号均值 {sig_m:.1%}、原版锁仓执行均值 {base_m:.1%}）；"
              + f"买入 {nbuy} / 卖出 {nsell} / 持有 {nhold} / 空仓 {nempty}；"
              + "7 日 FIFO 锁仓口径（7 日内卖出 1.5%、其余免费）："
              + "V23 默认 VOL+MACD+BOLL+RSI[vote:3] 信号 × V20 缩放后再经锁仓顺延")
    if stale:
        detail += f"；行情陈旧：{', '.join(stale)}（按各自末根有效日计算）"
    detail += "；平均暴露 14.7% < 20%，按 §11 不通过，仅作参考展示"
    if ref:
        detail += f"\n明细：`{ref}`"
    return _hi_row(code or "【v23*v20_7d_lock】叠加锁仓执行前五",
                   f"{n} 只 · 平均执行仓位 {avg_t:.1%}",
                   "hold", "叠加锁仓执行前五", detail)


def parse_tech_indicators(_cfg):
    """板块5（技术指标）：2026-12-29 用户要求去掉 V20 波动层日频/月频两行，
    保留四行并把重点标注从 V23×V20 叠加改为【v23*v20_7d_lock】叠加锁仓执行前五：
    1. 最优策略-日频-总仓位前五；2. 最优策略-周频-总仓位前五★；
    3. V23×V20 叠加-今日仓位前五★（V23 默认口径 × V20 自适应波动层）；
    4. 【v23*v20_7d_lock】叠加锁仓执行前五（7 日 FIFO 锁仓口径，叠加锁仓执行仓位）。

    读 `data/digest/board5/_tech_board5_positions.json`（由
    `strategies/tech_indicators/research/_board5_positions.py` 生成）。
    """
    cat = json.loads(_read(os.path.join(_ROOT, _TECH_BOARD5_POS)))
    items = cat.get("items") or []
    if not items:
        raise ValueError(f"板块5 仓位目录为空：{_TECH_BOARD5_POS}")
    ops = next((it for it in items if it.get("key") == "rule_full_ops"), None)
    ov = next((it for it in items if it.get("key") == "v23_overlay"), None)
    ov7 = next((it for it in items if it.get("key") == "v23_overlay_7d_lock"), None)
    if not ops:
        raise ValueError(f"板块5 仓位目录缺少 rule_full_ops：{_TECH_BOARD5_POS}")
    legs = ops.get("legs") or []
    as_of = ops.get("as_of")
    sharp = float(ops.get("sharpe_min") or 0.6)
    n = int(ops.get("n_kept") or len(legs))
    dropped = int(ops.get("n_dropped") or 0)

    rows = []
    # 1. 最优策略-日频-总仓位前五
    label, field, desc = _RULE_OPS_ROWS[0]
    rows.append(_rule_full_row(legs, "最优策略-日频-总仓位前五", field, desc,
                               sharp, n, dropped, hi=False))

    # 2. 最优策略-周频-总仓位前五★：weekly/_weekly_ops.md「本周操作」表，
    # 按上个周四收盘信号、次日（周五）生效（波动层排序、总仓位定权）。
    wo = cat.get("weekly_ops")
    wo_buy = wo_cash = 0.0
    wo_decision = wo_effective = None
    if wo and (wo.get("rows") or []):
        wo_rows = wo["rows"]
        wo_buy = float(wo.get("buy_sum") or 0)
        wo_cash = float(wo.get("cash") or 0)
        wo_decision, wo_effective = wo.get("decision"), wo.get("effective")
        lines = []
        for i, x in enumerate(wo_rows):
            mark = _TOP_MARKS[i] if i < len(_TOP_MARKS) else f"{i + 1}."
            nm = x.get("name") or "—"
            vol = float(x.get("vol") or 0)
            tot = float(x.get("total") or 0)
            wt = float(x.get("weight") or 0)
            note_buy = "" if x.get("buy") else "（不买入）"
            lines.append(f"{mark} {nm} 波动层 {vol:.1%}/总 {tot:.1%} → **{wt:.1%}**{note_buy}")
        detail = ("\n".join(lines)
                  + f"\n{wo_decision} 收盘决策→{wo_effective} T+2 起算收益（T+1 成交）；"
                  + f"按波动层仓位降序选前五、每只实际买入 20%×总仓位；"
                  + f"合计买入 {wo_buy:.1%}、现金 {wo_cash:.1%}（1.40% 货基）")
        rows.append(_hi_row(
            "最优策略-周频-总仓位前五★",
            f"{wo_decision} 信号 · 买入 {wo_buy:.0%}",
            "hold", "周频总仓位前五", detail))

    # 3. V23×V20 叠加-今日仓位前五★（2026-12-29 用户要求取消重点标注）
    if ov:
        rows.append(_v23_overlay_row_from_item(
            ov, code="V23×V20 叠加-今日仓位前五★",
            ref="strategies/tech_indicators/v23_combo/research/06_v23×v20/daily/_overlay_daily.md"))

    # 4. 【v23*v20_7d_lock】叠加锁仓执行前五（2026-12-29 用户要求新增，并改为重点标注）
    if ov7:
        rows.append(_v23_overlay_7d_lock_row_from_item(
            ov7, code="【v23*v20_7d_lock】叠加锁仓执行前五",
            ref="strategies/tech_indicators/v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.md"))

    # summary / stats：四行各自的前五均值与领跑标的
    summ, stats = [], []
    for label, field, _desc in _RULE_OPS_ROWS:
        top = sorted(legs, key=lambda x: -float(x.get(field) or 0))[:5]
        avg = sum(float(x.get(field) or 0) for x in top) / len(top) if top else 0.0
        txt = "、".join(f"{x.get('name')} {float(x.get(field) or 0):.1%}" for x in top)
        summ.append(f"最优策略-日频-总仓位前五 平均 {avg:.0%}：{txt}")
        stats.append(["最优策略日频总仓位前五", f"平均 {avg:.0%}"])
    if wo and (wo.get("rows") or []):
        summ.append(f"最优策略-周频-总仓位前五 {wo_decision} 信号："
                    f"买入 {wo_buy:.0%}、现金 {wo_cash:.0%}")
        stats.append(["最优策略周频总仓位前五", f"买入 {wo_buy:.0%}"])
    o_avg = float(ops.get("top5_avg_total") or 0)
    ov_t = float(ov.get("avg_target") or 0) if ov else 0.0
    if ov:
        ov_s = float(ov.get("avg_state") or 0)
        ov_txt = "、".join(
            f"{x.get('name')} {float(x.get('weight') or 0):.1%}"
            for x in (ov.get("top5") or [])[:5])
        summ.append(f"V23×V20 叠加-今日仓位前五★ 平均 {ov_t:.1%}（前日 {ov_s:.1%}）：{ov_txt}")
        stats.append(["V23×V20 叠加 平均仓位", f"{ov_t:.1%}"])
    ov7_t = float(ov7.get("avg_target") or 0) if ov7 else 0.0
    if ov7:
        ov7_s = float(ov7.get("avg_state") or 0)
        ov7_txt = "、".join(
            f"{x.get('name')} {float(x.get('weight') or 0):.1%}"
            for x in (ov7.get("top5") or [])[:5])
        summ.append(f"【v23*v20_7d_lock】叠加锁仓执行前五 平均 {ov7_t:.1%}"
                    f"（前日 {ov7_s:.1%}）：{ov7_txt}")
        stats.append(["v23*v20_7d_lock 平均执行仓位", f"{ov7_t:.1%}"])
    badge = f"最优日频前五 {o_avg:.0%}"
    if ov:
        badge += f" · V23×V20 {ov_t:.1%}"
    if ov7:
        badge += f" · 7d_lock {ov7_t:.1%}"
    summary = "；".join(summ)
    data_parts = []
    if ov7 and ov7.get("as_of"):
        data_parts.append(f"v23*v20_7d_lock 行情 {ov7['as_of']}")
    if ov and ov.get("as_of"):
        data_parts.append(f"V23×V20 叠加行情 {ov['as_of']}")
    if as_of:
        data_parts.append(f"最优策略行情 {as_of}")
    note = (
        "**板块5 = 最优策略日频/周频总仓位前五 + V23×V20 叠加今日仓位前五"
        " + 【v23*v20_7d_lock】叠加锁仓执行前五（四行 · 重点标注：周频与【v23*v20_7d_lock】行）**"
        "（2026-12-25 用户指定前四行顺序与命名：1. 最优策略-日频-总仓位前五；"
        "2. 最优策略-周频-总仓位前五★；3. V20 波动层-日频-总仓位前五；"
        "4. V20波动层-月频-总仓位前五★；2026-12-29 用户追加第 5 行 "
        "`MACD+BOLL+波动层-今日仓位前五`；2026-12-29 用户要求去掉 V20 波动层日频/月频两行，"
        "并把 `V23×V20 叠加-今日仓位前五★` 重点标注（琥珀底 ★）；"
        "同日用户要求新增一行 `【v23*v20_7d_lock】`，展示 7 日 FIFO 锁仓口径下的"
        "【叠加锁仓执行仓位】前五；同日用户最新要求：取消 `V23×V20 叠加-今日仓位前五★` 的"
        "重点标注，重点标注改为 `【v23*v20_7d_lock】叠加锁仓执行前五`（琥珀底 ★）；"
        "V2/V3/V6/V7/V11/V17/V22 与旧研究目录 daily_top5 仍已删掉）。"
        "**最优策略-日频**读 `strategies/tech_indicators/research/rule_full/daily/_daily_ops.md`"
        "（绝对夏普 ≥ 0.60）按总仓位降序取前五：总仓位 = 已自带波动层时取今日仓位（不重复叠乘），"
        "否则 今日仓位 × 波动层仓位。"
        "**最优策略-周频**读 `strategies/tech_indicators/research/rule_full/weekly/_weekly_ops.md`，"
        "每周四收盘按波动层仓位降序选前五、每只实际买入 20%×总仓位、"
        "T 日收盘决策→T+1 净值成交→T+2 起算收益（同 `_weekly_rank_timing.md`），"
        "总仓位为 0 的标的当周不买入（留现金 1.40% 货基），含全样本前视偏差、非样本外。"
        "**V23×V20 叠加**读 `strategies/tech_indicators/v23_combo/research/06_v23×v20/daily/_overlay_daily.json`"
        "（报告见 `strategies/tech_indicators/v23_combo/research/06_v23×v20/daily/_overlay_daily.md`）："
        "V23 默认执行口径 `MACD+BOLL[pow2]`（0/0.25/1.00 三档）仓位 × V20 自适应波动层缩放"
        "（`clip(TV(ER20)/vol20, 0, 1)`，全局趋势 20%/震荡 10%，不引入逐标的 TV 与死区），"
        "按今日仓位（= 原版仓位 × V20 缩放）降序取前五；该叠加口径平均暴露约 14.6%，"
        "按 AGENTS.md §11 不通过，仅作参考展示。"
        "**【v23*v20_7d_lock】**读 "
        "`strategies/tech_indicators/v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.json`"
        "（报告见 `strategies/tech_indicators/v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.md`）："
        "7 日 FIFO 锁仓 +「7 日内卖出 1.5%、其余免费」口径下，V23 默认 "
        "`VOL+MACD+BOLL+RSI[vote:3]` 信号 × V20 自适应波动层缩放，再经锁仓顺延得到"
        "【叠加锁仓执行仓位】，按该列降序取前五；该叠加平均暴露约 14.7%，"
        "按 AGENTS.md §11 不通过，仅作参考展示。"
        "V20 波动层日频/月频两行不再上卡，每日产物仍由 `run_daily_tech_indicators.ps1` 第 1 步刷新"
        "（同时刷新 ETF 与真实指数两路行情），需要时可直接查看 "
        "`strategies/tech_indicators/v20_vol_layer/daily/_v20_vol_layer_daily.md` 与 "
        "`strategies/tech_indicators/v20_vol_layer/monthly/_v20_vol_layer_monthly.md`。"
        "维护表：`data/digest/board5/_tech_board5_picks.md`。")
    return _entry(
        "tech_indicators",
        "技术指标 · 最优策略日频/周频 + V23×V20 叠加 + 【v23*v20_7d_lock】重点（四行 · 重点标注）",
        as_of, badge, "hold", summary, rows, stats, note=note,
        src=_rel(os.path.join(_ROOT, _TECH_BOARD5_PICKS)),
        data=" · ".join(data_parts),
        cols=["策略 / 排序口径", "筛选统计", "动作", "该排序的前五明细"],
        all_rows=True,
    )


def parse_v1_1_ma20(_cfg):
    base_dir = os.path.join(_ROOT, "strategies", "vol_legs", "v1_price_volume", "v1_1_ma20", "daily")
    json_path = os.path.join(base_dir, "_v1_1_ma20_daily.json")
    md_path = os.path.join(base_dir, "_v1_1_ma20_daily.md")
    if not os.path.exists(json_path):
        raise ValueError("产物缺失：请先跑 run_daily_vol_legs.ps1（第 2 步）")
    data = json.loads(_read(json_path))
    legs = data.get("legs") or []
    if not legs:
        raise ValueError("产物无腿记录")
    summ = data.get("summary") or {}
    rule = data.get("rule") or {}
    tone_map = {"买入": "buy", "卖出": "sell", "持有": "hold", "空仓": "none"}
    buys = [x for x in legs if x.get("action") == "买入"]
    sells = [x for x in legs if x.get("action") == "卖出"]
    stale = [x for x in legs if str(x.get("fresh") or "").startswith(("⚠️", "❌"))]

    rows = []
    for x in legs:
        act = x.get("action") or "空仓"
        pos = "持仓" if x.get("pos") else "空仓"
        detail = "距MA20 {:+.2%} · 复权净值 {:.4f} · MA20 {:.4f} · 当前{} · 带 {:g}pp · {}".format(
            float(x.get("dist") or 0), float(x.get("nav") or 0), float(x.get("ma20") or 0),
            pos, float(x.get("band") or 0), x.get("fresh") or "")
        rows.append(_row(x.get("exec"), x.get("name"), tone_map.get(act, "none"), act, detail))

    def _txt(items):
        return "、".join(f"{x.get('name', '')}(`{x.get('exec', '')}`)" for x in items)

    if buys or sells:
        parts = []
        if buys:
            parts.append(f"买入 {_txt(buys)}")
        if sells:
            parts.append(f"卖出 {_txt(sells)}")
        summary = " · ".join(parts)
        badge = f"买 {len(buys)} 卖 {len(sells)}"
        tone = "buy" if buys else "sell"
    else:
        summary = "七腿无穿越信号 —— 维持原仓位（" + _txt(legs) + "）"
        badge, tone = "无动作", "none"

    return _entry(
        "v1_1_ma20", "波动资产 V1 量价家族 · 子策略 V1-1（七腿 MA20 穿越）", data.get("as_of"), badge, tone,
        summary, rows,
        [["七腿", str(summ.get("n", len(legs)))], ["买入", str(len(buys))],
         ["卖出", str(len(sells))], ["持有", str(summ.get("hold", 0))],
         ["空仓", str(summ.get("empty", 0))], ["陈旧/失败", str(len(stale))]],
        note=f"池 = 主策略七腿（`rule.LEGS`，增删腿只改那一处）；"
             f"{_VOL_PRICE} {rule.get('buy', '上穿MA20')} 买 / {rule.get('sell', '下穿MA20')} 卖，"
             f"T+1 {_VOL_FILL}成交（口径：真实指数，黄金用场内 `518880`）。"
             "**成本是决定性变量**：逐腿 13~16 笔/年，"
             "按 A 类真实费率扣费后组合年化 8.10% → 1.42%（C 类销售服务费未计）。"
             "本变种只管逐腿进出时点，组合层仓位带仍由主策略管。",
        src=_rel(md_path),
        cols=["执行代码", "腿", "动作", "关键值"],
    )


def parse_v3_macd_boll(_cfg):
    """V3 变种（MACD + 布林自适应窗口）：逐腿读数 = DIF/DEA + ER 窗口 + 到触发位的距离。"""
    base_dir = os.path.join(_ROOT, "strategies", "vol_legs", "v3_macd_boll", "daily")
    json_path = os.path.join(base_dir, "_v3_macd_boll_daily.json")
    md_path = os.path.join(base_dir, "_v3_macd_boll_daily.md")
    if not os.path.exists(json_path):
        raise ValueError("产物缺失：请先跑 run_daily_vol_legs.ps1（第 2 步）")
    data = json.loads(_read(json_path))
    legs = data.get("legs") or []
    if not legs:
        raise ValueError("产物无腿记录")
    summ = data.get("summary") or {}
    rule = data.get("rule") or {}
    tone_map = {"买入": "buy", "卖出": "sell", "持有": "hold", "空仓": "none"}
    buys = [x for x in legs if x.get("action") == "买入"]
    sells = [x for x in legs if x.get("action") == "卖出"]
    stale = [x for x in legs if str(x.get("fresh") or "").startswith(("⚠️", "❌"))]

    rows = []
    for x in legs:
        act = x.get("action") or "空仓"
        pos = "持仓" if x.get("pos") else "空仓"
        detail = ("DIF {:+.4f} / DEA {:+.4f} · ER {:.2f}（{}）· {} {:+.2%} · "
                  "当前{} · 带 {:g}pp · {}").format(
            float(x.get("dif") or 0), float(x.get("dea") or 0), float(x.get("er") or 0),
            x.get("window") or "—", x.get("dist_kind") or "距上轨", float(x.get("dist") or 0),
            pos, float(x.get("band") or 0), x.get("fresh") or "")
        rows.append(_row(x.get("exec"), x.get("name"), tone_map.get(act, "none"), act, detail))

    def _txt(items):
        return "、".join(f"{x.get('name', '')}(`{x.get('exec', '')}`)" for x in items)

    if buys or sells:
        parts = []
        if buys:
            parts.append(f"买入 {_txt(buys)}")
        if sells:
            parts.append(f"卖出 {_txt(sells)}")
        summary = " · ".join(parts)
        badge = f"买 {len(buys)} 卖 {len(sells)}"
        tone = "buy" if buys else "sell"
    else:
        summary = "七腿均无突破/离场信号 —— 维持原仓位（" + _txt(legs) + "）"
        badge, tone = "无动作", "none"

    return _entry(
        "v3_macd_boll", "波动资产 V3 变种 · MACD+BOLL 自适应窗口", data.get("as_of"), badge, tone,
        summary, rows,
        [["七腿", str(summ.get("n", len(legs)))], ["买入", str(len(buys))],
         ["卖出", str(len(sells))], ["持有", str(summ.get("hold", 0))],
         ["空仓", str(summ.get("empty", 0))], ["陈旧/失败", str(len(stale))]],
        note=f"池 = 主策略七腿（`rule.LEGS`）。入场 {rule.get('buy', 'DIF>0 且 DIF>DEA + 开口 + 上穿上轨')}，"
             f"离场 {rule.get('sell', '死叉 或 跌破中轨')}，布林窗口按 ER(20) 滞回 "
             f"{rule.get('window_fast')}↔{rule.get('window_slow')}，{rule.get('trade_at', 'T+1 净值')} 成交。"
             "**突破追涨型**，与主策略「跌了才加仓」的阶梯方向相反，不可叠加在同一份额度上；"
             "年笔数 2~4/年、曝光 12%~19%，扣费后组合年化 5.55%→3.74%。",
        src=_rel(md_path),
        cols=["执行代码", "腿", "动作", "关键值"],
    )


# 波动类全期口径卡（板块2 第一张卡）：2026-12-21 起主数据源改为人工指定表
# `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md` + `_board2_positions.py` 生成的
# `_vol_board2_positions.json`（2026-12-22 起每日只按指定策略独立计算，不再每日重跑全量开/关层对比；
# 指定策略目录是 vol_legs 每日操作的唯一执行口径）。
# 旧 `research/leg_rank/` 目录已删除；`_combo.py` / `_holds.py` / `_leg_rank_adopted.jsonl` 迁入 leg_rank_v2/。
# `_VOL_V2_ON`/`_VOL_V2_OFF` 仅供 `_vol_v2_legs()`（旧全量对比读取路径）使用。
_VOL_V2_ON = "strategies/vol_legs/research/leg_rank_v2/layer_on/_daily_report.json"
_VOL_V2_OFF = "strategies/vol_legs/research/leg_rank_v2/layer_off/_daily_report_off.json"
_VOL_V2_REPORT = "strategies/vol_legs/research/leg_rank_v2/comparison/_comparison_report.md"
# 板块2 人工指定最终策略：MD 为人类维护源，JSON 为 `_board2_positions.py` 生成的今日仓位目录；
# 指定策略目录 `strategies/vol_legs/research/specified_strategy/` 是 vol_legs 大策略每日操作的唯一执行口径。
_VOL_PICKS_MD = "data/digest/board2/_vol_board2_picks.md"
_VOL_PICKS_POS = "data/digest/board2/_vol_board2_positions.json"
# 板块2 七腿指定策略对比总览图（由 daily/_plot_curves.py 每日重画，卡片表下方内嵌）
_VOL_GRID_IMG = "strategies/vol_legs/research/specified_strategy/charts/_curves_grid.png"
# 全期卡里的 leg key -> 板块1 `_PERM_BEST` 的 key（科创50 在板块1 简写为 kc）。
_PERM_VOL_LEGS = {"ndx": "ndx", "spx": "spx", "gold": "gold",
                  "a500": "a500", "kc": "kc50", "hs300": "hs300"}
# v2 报告无执行代码字段，这里给出七腿下单代码（与 `_PERM_FUNDS` / 旧 daily json 同源）。
_VOL_V2_CODES = {"a500": "023299", "hs300": "000051", "ndx": "270042",
                 "spx": "017641", "kc50": "011609", "hkt": "012805", "gold": "518880"}
_VOL_V2_CACHE = {}


def _vol_v2_legs():
    """（旧全量对比读取路径，2026-12-22 起出卡不再走这里）读 leg_rank_v2 开/关层报告 -> (as_of, generated, {leg: node})。

    每个 leg 的 `strats` = 5 个非基准策略（波动层两口径共用 + 开层单体/组合 + 关层单体/组合），
    `best` = 全期最优策略（5 个非基准里夏普最高；并列时 采纳组合 > 单体 > 波动层，开层优先）。
    保留供旧 `_perm_leg_pos` 参考；板块2 现读 `_VOL_PICKS_POS`，板块1 现读 `_PERM1_POS`。
    """
    root = _ROOT
    if root in _VOL_V2_CACHE:
        return _VOL_V2_CACHE[root]
    on = json.loads(_read(os.path.join(root, _VOL_V2_ON)))
    off = json.loads(_read(os.path.join(root, _VOL_V2_OFF)))
    off_by = {x["leg"]: x for x in off.get("legs", [])}
    out = {}
    for lg in on.get("legs", []):
        leg = lg["leg"]
        onmap = {c["role"]: c for c in lg.get("compare", [])}
        offmap = {c["role"]: c for c in (off_by.get(leg) or {}).get("compare", [])}
        strats = []
        vol = onmap.get("波动层策略")
        if vol:
            strats.append({**vol, "tag": "波动层", "label": "自适应波动层",
                           "layer": "两口径共用", "role": "波动层策略"})
        for layer, m in (("开层", onmap), ("关层", offmap)):
            for role, tag in (("最优单体策略", "最优单体"), ("最优组合策略", "最优组合")):
                c = m.get(role)
                if not c:
                    continue
                short = c.get("short") or "—"
                if role == "最优组合策略" and c.get("inherited"):
                    short = "沿用单体"
                strats.append({**c, "tag": f"{layer}{tag}",
                               "label": f"{layer}{tag}（{short}）",
                               "layer": layer, "role": role, "short": short})

        def rank(s):
            role, sh = s.get("role"), s.get("sharpe")
            if role == "最优组合策略":
                rr = 1 if s.get("inherited") else 2
            elif role == "最优单体策略":
                rr = 1
            else:
                rr = 0
            return (float(sh) if sh is not None else -9.9,
                    rr, 1 if s.get("layer") == "开层" else 0)

        best = max(strats, key=rank) if strats else None
        out[leg] = {"name": lg.get("name") or leg, "strats": strats, "best": best}
    ret = (on.get("as_of"), on.get("generated"), out)
    _VOL_V2_CACHE[root] = ret
    return ret

# 板块1「总策略」卡仓位目录（strategies/permanent/research/_board1_positions.py 生成）：
# 六条波动腿的策略名/仓位跟随板块2主策略，其余腿保持 V7/V4/现金原来源。
# 换某条腿的执行策略时改 data/digest/board1/_core_board1_picks.md 并重跑生成器。
_PERM1_POS = "data/digest/board1/_core_board1_positions.json"

# 板块1：每项标的的展示映射（名称 + 下单代码）—— README §9.1 在看板侧的唯一实现处。
# 换某条腿的执行策略时，这里、README §9.1、strategies.json 的 note 三处一起改。
# (key, 标的, 场外代码, 最优策略短名, 该策略的 daily 产物仓库相对路径)
_PERM_BEST = {
    # 债腿执行标的 2026-12-04 起按 V7 实际持仓显示（原 012265/001512/003377 三等分只是基准设定，
    # 与板块6 对不上：短端换成 002864、中端 001512 权重 0、长端同基金的 A 份额 003376，另加信用/转债）
    "bond":  ("短中长期国债", "003376/002864/000032/470058", "v7_risk_budget",
              "strategies/bond_cash/v7_risk_budget/daily/_v7_daily.json"),
    "divlv": ("红利低波", "", "v4_rsi",
              "strategies/dividend/v4_rsi/daily/_v4_signal.json"),
    # 六条波动腿：2026-12-20 起读 leg_rank_v2 全期最优策略（原 leg_rank 目录已删除）。
    "ndx":   ("纳指100", "270042", "全期最优策略", _VOL_V2_ON),
    "spx":   ("标普500", "017641", "全期最优策略", _VOL_V2_ON),
    "gold":  ("黄金", "000216", "全期最优策略", _VOL_V2_ON),
    # 货基同样按 V7 现金腿的两只（余额宝 + 存单AAA）显示，2026-12-04 用户要求
    "cash":  ("货币基金", "000198/014437", "现金腿", ""),
    "a500":  ("中证A500", "023299", "全期最优策略", _VOL_V2_ON),
    "kc":    ("科创50", "011609", "全期最优策略", _VOL_V2_ON),
    "hs300": ("沪深300", "006131", "全期最优策略", _VOL_V2_ON),
}

# 「投入资金」列的示例本金（2026-12-04 用户要求：以 10 万为例，逐标的给出下单元额）。
_PERM_CAPITAL = 100000

# 每条腿**实际下单的场外标的**（代码, 名称, 腿内权重）—— 金额 = 总资产占比 × 本金 × 腿内权重。
# bond / cash：**不在这里写死**，读 V7 当日的真实持仓（见 `_perm_units`，2026-12-04 用户要求与板块6 对账）；
# divlv：取 v4 当日 `positions`（换持仓会自动跟上）；
# 其余：单标的 100%。
_PERM_V7 = "strategies/bond_cash/v7_risk_budget/daily/_v7_daily.json"
# 与 `strategies/bond_cash/v7_risk_budget/rule.py::NAMES` 同源（产物里只有代码）；改那里要同步这里
_PERM_V7_NAMES = {"003376": "广发7-10年国开A", "001512": "易方达中债3-5年国债A",
                  "002864": "广发安泽短债A", "000032": "易方达信用债A",
                  "470058": "汇添富可转债A", "000198": "余额宝", "014437": "存单AAA 7天"}
_PERM_FUNDS = {
    "ndx": [("270042", "广发纳斯达克100ETF联接(QDII)A", 1.0)],
    "spx": [("017641", "摩根标普500指数(QDII)人民币A", 1.0)],
    "gold": [("000216", "华安黄金ETF联接A", 1.0)],
    "a500": [("023299", "汇添富中证A500指数增强C", 1.0)],
    "kc": [("011609", "易方达上证科创板50ETF联接C", 1.0)],
    "hs300": [("006131", "华泰柏瑞沪深300ETF联接C", 1.0)],
}


def _perm_units(key, rel):
    """-> [(代码, 名称, 腿内权重)]：该腿实际下单的标的。

    权重以**该腿额度**为分母（债券腿 = V7 的 `bond_pp`，现金腿 = V7 的 `cash_pp`），
    所以 `腿额度 × 本金 × 权重` 就等于 V7 记账里的逐只 pp，可与板块6 逐元对账。

    - ``bond``：V7 的 `leg_held`（口径②「长40/短60、中端 0」再经波动层压到短债后的**真实持仓**），
      不是 permanent 基准的三等分 `012265/001512/003377`；
    - ``cash``：V7 `rows` 里 `role=现金腿` 的两只（余额宝 + 存单AAA，各 5pp）；
    - ``divlv``：v4 当日 `positions`；
    - 其余：`_PERM_FUNDS` 单标的。
    """
    if key in ("bond", "cash"):
        d = json.loads(_read(os.path.join(_ROOT, _PERM_V7)))
        nm = _PERM_V7_NAMES
        if key == "bond":
            pp = {str(c): float(v or 0) for c, v in (d.get("leg_held") or {}).items()}
            quota = float(d.get("bond_pp") or 0) or (sum(pp.values()) or 1.0)
            return [(c, nm.get(c, ""), pp[c] / quota)
                    for c in sorted(pp, key=lambda x: -pp[x]) if pp[c] > 0]
        quota = float(d.get("cash_pp") or 0) or 1.0
        return [(str(r["code"]), nm.get(str(r["code"]), str(r.get("name") or "")),
                 float(r.get("pp") or 0) / quota)
                for r in (d.get("rows") or [])
                if r.get("role") == "现金腿" and r.get("code")]
    if key == "divlv":
        d = json.loads(_read(os.path.join(_ROOT, rel)))
        pos = [p for p in (d.get("positions") or []) if p.get("code")]
        tot = sum(float(p.get("weight") or 0) for p in pos) or 1.0
        return [(str(p["code"]), str(p.get("name") or ""),
                 float(p.get("weight") or 0) / tot) for p in pos]
    return _PERM_FUNDS.get(key) or []


def _pct(v):
    """百分比文本：最多两位小数、去掉无意义的 0（20.0 → 20%，0.25 → 0.25%）。"""
    return f"{round(float(v), 2):g}%"


def _perm_money_txt(units, base_pct, cur, tgt):
    """「投入资金」列：一行一个标的，金额 = 基准% × 仓位倍率 × 示例本金 × 腿内权重。

    主值是**当前**口径（与列 4/列 5 一致）；确实有待执行的切换时写成「当前 → **目标**」。
    """
    if not units:
        return "—"
    chg = abs(tgt - cur) >= 0.005
    out = []
    for code, name, w in units:
        a_cur = base_pct / 100.0 * cur * _PERM_CAPITAL * w
        a_tgt = base_pct / 100.0 * tgt * _PERM_CAPITAL * w
        head = f"{name}{code}"
        out.append(head + (f"：{a_cur:.0f}元" if not chg
                           else f"：{a_cur:.0f} → **{a_tgt:.0f}** 元"))
    return "\n".join(out)


def _perm_leg_pos(key, rel):
    """-> (当前倍率, 目标倍率, 信号日, 细节)。倍率 0~1，乘基准 pp 即组合层仓位。

    只读各策略自己的 `daily/_*_daily.json`，看板不重算策略。
    """
    if key == "cash":
        return 1.0, 1.0, None, "无价格信号，恒 100%"
    d = json.loads(_read(os.path.join(_ROOT, rel)))
    as_of = d.get("as_of")
    if key == "bond":       # v7 只做债腿内部风险预算，整体恒满仓
        return 1.0, 1.0, as_of, "债腿内部 ERC，整体满仓"
    if key == "divlv":      # v4 是月度信号：mult 即当前生效档位，当前=目标
        m = float(d.get("mult") or 0)
        codes = "/".join(str(p.get("code", "")) for p in (d.get("positions") or []))
        return m, m, as_of, f"{d.get('tier', '—')} · {codes}"
    if key in _PERM_VOL_LEGS:
        leg = _PERM_VOL_LEGS[key]
        as_of_v2, _gen, vmap = _vol_v2_legs()
        node = vmap.get(leg)
        if not node or not node.get("best"):
            raise KeyError(f"全期最优策略产物缺腿 {leg}：{_VOL_V2_ON}")
        best = node["best"]
        cur = float(best.get("today") or 0)
        return cur, cur, as_of_v2 or as_of, str(best.get("label") or "")
    cur = float(d.get("current_position") or 0)
    tgt = d.get("next_target")
    tgt = cur if tgt is None else float(tgt)
    return cur, tgt, as_of, str(d.get("action") or "")


def parse_permanent(_cfg):
    """板块1：9 项标的 —— 标的 / 最优策略 / 基准*占比=总占比 / 投入资金（以10万为例）。

    **2026-12-04 改版（用户要求）**：原「基准百分比 / 当前资产最优占比 / 总资产最优占比」
    三列合并成一列「基准*占比=总占比」，按公式直写（如 `20%*100%=20%`），便于逐位验算；
    有切换时写「当前 → **目标**」。
    「占比」= 该标的自己的最优策略给出的仓位（0~100%），
    「总占比」= 基准% × 该占比%，合计不足 100% 的部分是空仓现金。
    **同日新增「投入资金（以10万为例）」列**：金额 = 总占比 × 10 万，
    腿内多标的按行拆（红利低波取 v4 当日 `positions` 的权重；债腿与货基行取 V7 当日真实持仓，
    与板块6 对账 —— 见 `_perm_units`）。
    2026-11-23 起本卡也不再显示 §2 的 ±50% 倾斜权重（仍由 `_signal.py` 算，
    写在 `_permanent_report.md`）。

    基准取 `data/digest/board1/_core_board1_positions.json`（`rule.RAW` 快照，由
    `strategies/permanent/research/_board1_positions.py` 生成）：六条波动腿的策略名与仓位
    跟随板块2主策略，债/红利/现金腿仍按 V7/V4/现金原始产物解析；两者相乘即该项占总资产的比例。
    """
    # 板块1 仓位目录：六条波动腿的策略名/仓位在生成阶段已按 board2 主策略解析好，
    # 渲染期只读目录、不重算策略（与板块2 `_board2_positions.py` 的分工一致）。
    cat = json.loads(_read(os.path.join(_ROOT, _PERM1_POS)))
    items = {str(x.get("key")): x for x in (cat.get("items") or [])}
    # 各腿 detail 里只有「动作词」时是冗余的（百分比已说明一切），只留有信息量的备注。
    trivial = {"", "none", "空仓", "持有", "买入", "卖出", "加仓", "减仓", "无动作"}
    rows, cur_tot, tgt_tot, n_empty, dates = [], 0.0, 0.0, 0, []
    for key, (name, code, _strat, _relpath) in _PERM_BEST.items():
        it = items.get(key)
        if it is None:
            raise KeyError(f"板块1 仓位目录缺腿 {key}：{_PERM1_POS}，请重跑 _board1_positions.py")
        b = float(it.get("base") or 0)
        if b <= 0:
            continue
        cur, tgt = float(it.get("cur") or 0), float(it.get("tgt") or 0)
        as_of = it.get("as_of")
        if as_of:
            dates.append(str(as_of))
        cpp, tpp = b * cur, b * tgt
        cur_tot += cpp
        tgt_tot += tpp
        if key != "cash" and tgt <= 0:
            n_empty += 1
        act = "buy" if tpp - cpp >= 0.05 else ("sell" if cpp - tpp >= 0.05 else "hold")
        # 策略列：波动腿用目录里的「board2主策略 XXX」，其余腿沿用「来源（细节）」格式。
        src = str(it.get("source") or "")
        detail = str(it.get("strat") or "").strip()
        if src == "板块2主策略":
            strat_txt = detail
        else:
            strat_txt = _strat if detail in trivial else f"{_strat}（{detail}）"
        # 「基准*占比=总占比」列：主值一律是「当前」，目标只在确实要动时才跟在后面
        chg = abs(tgt - cur) >= 0.005
        mix_txt = f"{_pct(b)}*{_pct(cur * 100)}={_pct(b * cur)}"
        if chg:
            mix_txt += f" → **{_pct(b)}*{_pct(tgt * 100)}={_pct(b * tgt)}**"
        label = f"{name}（{code}）" if code else name
        units = [(str(u[0]), str(u[1]), float(u[2])) for u in (it.get("units") or []) if u]
        money_txt = _perm_money_txt(units, b, cur, tgt)
        rows.append(_row(
            label, mix_txt, act, strat_txt, money_txt,
            cells=[label, {"v": strat_txt, "cls": "opt"},
                   {"v": mix_txt, "cls": f"num {act}"},
                   {"v": money_txt, "cls": "mny"}],
        ))
    cash_pct = float((items.get("cash") or {}).get("base") or 0)
    data = ""
    if dates:
        lo, hi = min(dates), max(dates)
        data = f"各腿信号日 {hi}" if lo == hi else f"各腿信号日 {lo} ~ {hi}（最旧 {lo}）"
    return _entry(
        "permanent", "永久组合 · 基准 / 最优策略 / 仓位", max(dates) if dates else None,
        f"投入 {cur_tot:.0f}%", "watch",
        f"{len(rows)} 项：基准% × 最优策略仓位% = 占总资产% · 当前投入 {cur_tot:.1f}% / "
        f"目标 {tgt_tot:.1f}% · {n_empty} 条策略腿空仓",
        rows,
        [["风险敞口", f"{cur_tot - cash_pct:.1f}%"],
         ["当前投入", f"{cur_tot:.1f}%"],
         ["目标投入", f"{tgt_tot:.1f}%"],
         ["未投资现金", f"{100 - cur_tot:.1f}%"]],
        note="**「基准*占比=总占比」= 基准% × 该标的自己的最优策略仓位%**，不是当日买卖："
             "任一项偏离目标超过 5 个百分点才调，半年检查一次。合计不足 100% 的部分是空仓现金"
             "（各策略腿空仓 + 现金腿本身）。有切换时写成「当前 → **目标**」。"
             "**投入资金 = 总占比 × 10 万示例本金**，"
             "一行一个下单标的。债腿与货基行按 **V7 当日真实持仓**拆（`_v7_daily.json::leg_held` "
             "与现金腿 `rows`，与板块6 逐元对账；基准设定的 `012265/001512/003377` 三等分已不执行），"
             "红利低波按 V4 当日持仓权重（现为 `561060` + `018388` 各半），其余腿单标的。"
             "债腿四只合计 29.99pp（V7 按 0.01pp 记账），与 30% 额度差 10 元属取整。"
             "六条波动腿策略名与仓位跟随板块2主策略（见 `data/digest/board1/_core_board1_picks.md`）；"
             "策略映射与实测见 `strategies/permanent/README.md` §9.1；"
             "§2 的 ±50% 倾斜权重不在此卡显示（见 `strategies/permanent/daily/_permanent_report.md`）。"
             "各腿信号日不同（QDII 净值滞后 1-2 日、红利与 V7 是月度信号）。",
        src=_rel(os.path.join(_ROOT, "strategies", "permanent", "README.md")),
        data=data,
        cols=["标的", "最优策略", "基准*占比=总占比", "投入资金（以10万为例）"],
        col_cls=["", "opt", "num", "mny"],
        all_rows=True,
    )


def parse_vol_legs(_cfg):
    """波动资产操作规则：7 腿(仓位带) + 阶梯状态。

    产物 `_vol_legs_signal.json` 已按腿组织(legs/actions/ladder/rebalance)，直接映射成表格行；
    动作 = 次日收盘待执行的挂单(§0 收盘后计算、次日执行)，空动作表示「不动」。
    """
    base = os.path.join(_ROOT, "strategies", "vol_legs", "daily")
    json_path = os.path.join(base, "_vol_legs_signal.json")
    md_path = os.path.join(base, "_vol_legs_report.md")
    if not os.path.exists(json_path):
        raise ValueError("产物缺失：请先跑 run_daily_vol_legs.ps1")
    d = json.loads(_read(json_path))
    legs = d.get("legs") or {}
    if not legs:
        raise ValueError("产物无腿记录")

    act_map = {"buy": "buy", "sell": "sell", "hold": "hold", "none": "none"}
    rows = []
    for key, x in legs.items():
        dd = x.get("dd")
        detail = "MA250 偏离 {:+.1%} · 回撤 {} · RSI14 {:.1f} · {} · 仓位 {:.1f}/{:.0f}pp".format(
            float(x.get("dev") or 0),
            "—" if dd is None else f"{-dd:.1%}",
            float(x.get("rsi") or 0), x.get("zone") or "—",
            float(x.get("pos_pp") or 0), float(x.get("band") or 0))
        if x.get("action") in ("buy", "sell"):
            detail = f"{x.get('rule', '')} · {x.get('detail', '')} | " + detail
        rows.append(_row(x.get("exec"), x.get("name"),
                         act_map.get(x.get("action") or "none", "none"),
                         x.get("action_label") or "", detail))

    # 逐腿净值日（QDII 纳指/标普滞后 1~2 日, 与境内腿不是同一天）—— 卡片上点名最旧的腿
    das = {k: str(x.get("as_of")) for k, x in legs.items() if x.get("as_of")}
    data = ""
    if das:
        lo, hi = min(das.values()), max(das.values())
        old = "/".join(str(legs[k].get("name") or k) for k, v in das.items() if v == lo)
        data = (f"净值 {hi}" if lo == hi else f"净值 {lo} ~ {hi}（最旧 {old} {lo}）")

    acts = d.get("actions") or []
    buys = [a for a in acts if a.get("kind") == "buy"]
    sells = [a for a in acts if a.get("kind") == "sell"]
    if acts:
        badge = f"买 {len(buys)} / 卖 {len(sells)}"
        tone = "buy" if buys else "sell"
        summary = "；".join(f"{a.get('label')} {a.get('name')}" for a in acts)
        summary += f" · 投入 {d.get('invested_pp')}/{d.get('sleeve_pp')}pp"
    else:
        badge, tone = "无动作", "none"
        summary = (f"七腿均未触发阈值 · 投入 {d.get('invested_pp'):g}/{d.get('sleeve_pp'):g}pp · "
                   f"现金 {d.get('cash_pp'):g}pp")

    lad = d.get("ladder") or {}
    a5 = lad.get("a500") or {}
    h3 = lad.get("hs300") or {}
    gd = lad.get("gold") or {}
    reb = d.get("rebalance") or {}
    val = d.get("valuation") or {}
    chips = [["投入", f"{d.get('invested_pp'):g}/{d.get('sleeve_pp'):g}pp"],
             ["A500 阶梯", f"{float(a5.get('units') or 0):.2f} 份"],
             ["沪深300 阶梯", f"{float(h3.get('units') or 0):.2f} 份"],
             ["黄金阶梯", f"{float(gd.get('units') or 0):.2f} 份"],
             ["再平衡核对", str(reb.get("next_check") or "—")],
             ["ERP 闸门", "null" if not val.get("a500_erp_gate") else str(val.get("a500_erp_gate"))],
             ["沪深300 ERP", str(val.get("hs300_erp_gate") or "null")],
             ["美股闸门", str(val.get("ndx_erp_gate") or "null")]]
    qdii = val.get("qdii_limit_closed") or []
    return _entry(
        "vol_legs", "波动资产(A500/沪深300/纳指/标普/科创/恒科/黄金)", d.get("as_of"),
        badge, tone, summary, rows, chips,
        note="§0 口径：收盘后计算、次日下单（场外 15:00 前提交才拿当日净值）—— 这里显示的是"
             "**下一交易日**该成交的那一笔。"
             f"七腿仓位带共 {d.get('sleeve_pp'):g}pp（中证A500 2.5 / 沪深300 2.5 / 纳指100 10 / "
             "标普500 10 / 科创50 2.5 / 恒生科技 2.5 / 黄金 10），1 份 = 带的 20%"
             "（A500·沪深300 0.5pp、美股/黄金 2pp）。"
             f"**信号与记账口径 = {_VOL_PRICE}**（黄金用场内 `518880`，"
             "不含分红再投、场内溢价与汇率）；"
             "估值闸门为 null（或美股人工分位）时按 §1「规则不执行」处理"
             + (f"；当前 QDII 额度关闭：{'/'.join(qdii)}（档位顺延）" if qdii else "")
             + "。详见报告第五、六节。",
        src=_rel(md_path),
        data=data,
        cols=["执行代码", "资产", "动作", "关键值"],
    )


# ---------------------------------------------------------------- 波动类 · 全期口径
# 2026-12-21 起改为按人工指定表（picks MD）出卡，仓位目录由 `_board2_positions.py` 每日独立计算。
# 看板**不解析 md**（列宽一改就断），只读 `_vol_board2_positions.json`。
# 2026-12-22 起读 `data/digest/board2/` 纯展示副本（由 `_board2_positions.py` 每次运行同步，
# 与板块1/3/4/5/6 对称）；权威执行口径仍在 `strategies/vol_legs/research/specified_strategy/`。
def _vol_picks():
    """读 data/digest/board2/_vol_board2_picks.md（人工指定表的展示副本）-> {leg: {main, aux, vol_star}}。

    表体为 Markdown 管道表：标的 / leg / 主策略 / 辅策略 / 自适应波动层重点。
    辅策略列 `—` 表示无；多个用「、」分隔。主策略即第一个、执行；其余仅参考。
    """
    path = os.path.join(_ROOT, _VOL_PICKS_MD)
    out = {}
    in_tbl = False
    for line in _read(path).splitlines():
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
        name, leg, main, aux, vol_star = cells[:5]
        aux_list = [] if aux in ("—", "-", "", "无") else [x.strip() for x in re.split(r"[、,，]", aux) if x.strip()]
        out[leg] = dict(name=name, main=main, aux=aux_list,
                        vol_star=("是" in vol_star or "★" in vol_star))
    return out


def parse_vol_full(_cfg):
    """板块2 · 全期口径：按人工指定表（data/digest/board2/_vol_board2_picks.md，展示副本）列每标的主策略 + 辅策略。

    主策略（每标的第一个，★重点）给动作与仓位；辅策略仅参考、不执行。
    所有标的统一把「自适应波动层」列为辅策略；标普/纳指的波动层额外★标记（仍不执行）。
    仓位取自 `_board2_positions.py` 生成的目录（同尺快照，渲染期不导入研究引擎）。
    """
    need = (_VOL_PICKS_MD, _VOL_PICKS_POS)
    miss = [p for p in need if not os.path.exists(os.path.join(_ROOT, p))]
    if miss:
        return _entry(
            "vol_full", "波动类 · 人工指定策略", None, "待刷新", "none",
            "未找到人工指定表或仓位目录", [],
            note="需先维护 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md`，再跑 "
                 "`python strategies/vol_legs/research/specified_strategy/daily/_board2_positions.py` "
                 "生成 `strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json` 并同步 "
                 "`data/digest/board2/` 展示副本后在看板显示",
            error="missing " + ", ".join(miss))
    picks = _vol_picks()
    catalog = json.loads(_read(os.path.join(_ROOT, _VOL_PICKS_POS)))
    pos = catalog.get("legs") or {}
    as_of = catalog.get("as_of")
    rows, n_buy, n_sell, held = [], 0, 0, []
    missing_specs = []

    def lookup(leg, spec):
        d = (pos.get(leg) or {}).get(spec)
        if d is None:
            missing_specs.append(f"{leg}:{spec}")
        return d

    for leg, pk in picks.items():
        if leg not in pos:
            missing_specs.append(f"{leg}:全腿缺失")
            continue
        main_spec = pk["main"]
        md = lookup(leg, main_spec)
        if md is None:
            continue
        diff = float(md.get("diff") or 0)
        if diff > 0.005:
            act, alab, n_buy = "buy", f"加 {diff:.0%}", n_buy + 1
        elif diff < -0.005:
            act, alab, n_sell = "sell", f"减 {-diff:.0%}", n_sell + 1
        else:
            act, alab = "hold", "维持"
        today = float(md.get("today") or 0)
        if today > 0.005:
            held.append(f"{pk['name']} {today:.0%}")
        code = _VOL_V2_CODES.get(leg, "")
        label = f"{pk['name']} `{code}`" if code else str(pk["name"])

        # 主策略：★重点、执行（粗体）；辅策略：仅参考不执行；自适应波动层统一列辅
        main_cell = f"**★ {main_spec}**（执行）"
        pos_cell = f"**{today:.0%}**"
        aux_bits = []
        for sp in pk["aux"]:
            ad = lookup(leg, sp)
            if ad is None:
                continue
            aux_bits.append(f"{sp} {float(ad.get('today') or 0):.0%}（参考）")
        vol = lookup(leg, "自适应波动层")
        if vol is not None:
            vtxt = f"自适应波动层 {float(vol.get('today') or 0):.0%}（参考）"
            if pk.get("vol_star"):
                vtxt = f"**★ {vtxt}**"
            aux_bits.append(vtxt)
        aux_cell = " · ".join(aux_bits) if aux_bits else "—"
        # 上次调仓：最近一次实际成交（已含 7 日 FIFO 锁仓 + 10pp 幅度阈值）的日期与调到的仓位。
        # last_change 之后仓位未再变动，故「调到的仓位」即今日仓位 today。
        lc = str(md.get("last_change") or "—")
        chg_cell = f"调至 {today:.0%}\n{lc}" if lc != "—" else "—"
        detail = (f"`{as_of}` 收盘 · 主 {main_cell} {pos_cell} · 上次调仓 {lc}"
                  + (" · 辅 " + aux_cell if aux_bits else ""))
        rows.append(_row(
            label, f"★ {main_spec} {today:.0%}", act, alab, detail,
            cells=[{"v": label, "cls": "c"},
                   {"v": main_cell, "cls": "n"},
                   {"v": pos_cell, "cls": "num"},
                   {"v": chg_cell, "cls": "d"},
                   {"v": alab, "cls": f"a {act}"},
                   {"v": aux_cell, "cls": "d"}],
        ))

    tone = "buy" if n_buy else ("sell" if n_sell else "none")
    brief = ("人工指定：主策略有仓 " + "、".join(held) if held
             else "人工指定：七腿主策略均空仓")
    badge = f"加 {n_buy} / 减 {n_sell}"
    # 本卡由 run_daily_vol_legs.ps1 每日跑 `_board2_positions.py` 按人工指定表独立重算仓位后
    # 刷新(`as_of` 已在每行 detail 里显示), 正常与每日操作同步；不按"每日产物"的 4 天阈值挂
    # "⚠ 过期"红标(七腿跨 A股/港股/美股, 各腿收盘日可差 1 天, 避免误报)。
    if missing_specs:
        badge = "⚠ 缺仓位 " + str(len(missing_specs)) + " · " + badge
    note = ("**人工指定策略卡**（2026-12-21 用户指定，基于新版规则对比）：每标的**第一个策略为主策略**"
            "（★重点标记、执行，决定动作与仓位），其余为**辅策略**（仅参考观看、不执行）；"
            "所有标的统一把「自适应波动层」列为辅策略，**标普500 / 纳指100 的波动层额外★标记**（仍不执行）。"
            "维护表在 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md`（唯一执行口径，人类可读源）；"
            "今日仓位由 `_board2_positions.py` 生成的 `strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json` 提供"
            "（每次运行同步纯展示副本到 `data/digest/board2/`，看板读该展示副本），"
            "同尺 = 7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓 1.40%；"
            "「上次调仓」列给出最近一次实际成交的日期与调至仓位（已含 7 日 FIFO 锁仓 + 10pp 幅度阈值，"
            "买入未满 7 日的份额不可卖、卖单按 FIFO 顺延至满期，故实际调仓日可能晚于信号日）。"
            "数据由 `_board2_positions.py` 按人工指定策略每日独立计算（不再每日重跑全量对比；"
            "七腿含 A股/港股/美股，无统一盘中源），对比报告见 "
            "`research/leg_rank_v2/comparison/_comparison_report.md`。"
            "仓位是**单腿目标**（每腿上限 100%），不是账户组合权重；非投资建议。")
    if missing_specs:
        note += "\n\n> ⚠ 以下指定策略在仓位目录中缺失，未显示：" + "、".join(missing_specs[:20])
    return _entry(
        "vol_full", "波动类 · 人工指定策略", as_of,
        badge, tone, brief,
        rows,
        [["标的", str(len(rows))], ["加仓", str(n_buy)], ["减仓", str(n_sell)],
         ["行情截止", str(as_of or "—")]],
        note=note,
        src=_rel(os.path.join(_ROOT, _VOL_PICKS_MD)),
        data=f"行情 {as_of or '—'}（每日重算）",
        cols=["标的", "主策略（★执行）", "仓位", "上次调仓", "动作", "辅策略（参考）"],
        col_cls=["", "", "num", "d", "", "h-d"],
        img=(_VOL_GRID_IMG if os.path.exists(os.path.join(_ROOT, _VOL_GRID_IMG)) else ""),
        img_cap="板块2 七腿指定策略对比总览（恒持基准 / 自适应波动层 / 辅策略 / 主策略 ★，各腿起点归 1）"
                "· 每日随 `_plot_curves.py` 重画",
        all_rows=True,
    )


_VOL_U12_OPS_MD = "strategies/vol_legs/research/leg_rank_universe12/daily/_daily_ops.md"
# 板块2 扩充12标的最终执行策略对比总览图（由 daily/_plot_curves.py 绘制，手动重跑刷新）
_VOL_U12_GRID_IMG = ("strategies/vol_legs/research/leg_rank_universe12/"
                     "daily/charts/_curves_grid.png")


def parse_vol_universe12(_cfg):
    """板块2 · 扩充12标的最终执行策略：3 行 × 12 列横排（按今日仓位降序）。

    第 1 行【标的】、第 2 行【今日仓位】、第 3 行【年化 / 回撤 / 夏普】，每列一个标的；
    数据源为 ``strategies/vol_legs/research/leg_rank_universe12/daily/_daily_ops.md``
    的「## 1. 今日操作总表」；按表头名取列，避免列序变动导致错位。
    """
    path = os.path.join(_ROOT, _VOL_U12_OPS_MD)
    if not os.path.exists(path):
        return _entry(
            "vol_universe12", "波动类 · 扩充12标的最终执行策略", None, "待刷新", "none",
            f"未找到 {_VOL_U12_OPS_MD}", [],
            error="missing " + _VOL_U12_OPS_MD)
    lines = _read(path).splitlines()
    cutoff = next((ln for ln in lines if "行情截止" in ln), "")
    as_of = None
    for m in re.finditer(r"\d{4}-\d{2}-\d{2}", cutoff):
        as_of = m.group(0)  # 取最后一个（最新日期）
    mc = re.search(r"行情截止：\*\*([^*]+)\*\*", cutoff)
    cutoff_txt = mc.group(1) if mc else (as_of or "—")
    in_sec, header, items = False, None, []
    for ln in lines:
        s = ln.strip()
        if s.startswith("## "):
            in_sec = s.startswith("## 1.")
            header = None
            continue
        if not in_sec or not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(set(c) <= set("-: ") for c in cells):
            continue
        if header is None:
            header = cells
            continue
        if len(cells) < len(header):
            continue
        rec = dict(zip(header, cells))
        pos, ann, mdd, shp = (_num(rec.get(k)) for k in ("今日仓位", "年化", "回撤", "夏普"))
        if None in (pos, ann, mdd, shp):
            continue
        items.append(dict(name=rec.get("标的") or "—", pos=pos, ann=ann, mdd=mdd, shp=shp))
    items.sort(key=lambda x: -x["pos"])
    names = [it["name"] for it in items]
    row_pos = [f"{it['pos']:.1f}%" for it in items]
    row_perf = [f"{it['ann']:.2f}% / {it['mdd']:.2f}% / {it['shp']:.3f}" for it in items]

    def _hrow(label, vals, cls):
        return _row(label, label, "hold", label, label,
                    cells=[{"v": label, "cls": "u12 lbl"}]
                          + [{"v": v, "cls": f"u12 {cls}".strip()} for v in vals])

    rows = [_hrow("标的", names, "name"),
            _hrow("今日仓位", row_pos, "pos"),
            _hrow("年化 / 回撤 / 夏普", row_perf, "")]
    n_held = sum(1 for it in items if it["pos"] > 0.005)
    total = sum(it["pos"] for it in items)
    note = ("**扩充12标的最终执行策略卡**（2026-12-29 用户要求加入板块2）：读 "
            "`strategies/vol_legs/research/leg_rank_universe12/daily/_daily_ops.md` 的「今日操作总表」，"
            "按**今日仓位降序**排列，**3 行 × 12 列**：第 1 行标的、第 2 行今日仓位、"
            "第 3 行年化 / 回撤 / 夏普（每列一个标的）。"
            "最终执行策略来自开/关层同尺对比与最终择优（`comparison/_final_selection.json`），"
            "其中 #208 恒生指数=开层 v13、#210 港股银行=开层 v12 为 2026-12-29 用户指定（观察级）。"
            "仓位是**单腿目标**（每腿上限 100%），12 只简单合计不是账户组合权重；"
            "本卡为研究产物快照，不随每日操作重跑全量研究，刷新行情后需手动依次跑 "
            "`_universe12.py --refresh`、`_leg_rank_universe12.py`（开/关层）、"
            "`comparison/_final_selection.py`、`daily/_daily_ops.py` 再重绘看板；"
            "下方对比总览图由 `daily/_plot_curves.py` 生成。非投资建议。")
    return _entry(
        "vol_universe12", "波动类 · 扩充12标的最终执行策略", as_of,
        f"有仓 {n_held}/{len(items)}", "buy" if n_held else "none",
        f"3 行 × 12 列（标的 / 今日仓位 / 年化·回撤·夏普），按今日仓位降序；"
        f"有仓 {n_held}/{len(items)}，仓位简单合计 {total:.1f}%（单腿目标，非组合权重）",
        rows,
        [["标的", str(len(items))], ["有仓", str(n_held)],
         ["仓位合计", f"{total:.1f}%"], ["行情截止", str(as_of or "—")]],
        note=note,
        src=_rel(path),
        data=f"行情 {cutoff_txt}（缓存最新已收盘 bar）",
        cols=[""] + names,
        col_cls=["lbl"] + ["u12"] * len(items),
        img=(_VOL_U12_GRID_IMG
             if os.path.exists(os.path.join(_ROOT, _VOL_U12_GRID_IMG)) else ""),
        img_cap="板块2 扩充12标的最终执行策略对比总览（恒持基准 / 自适应波动层 / "
                "基础策略组件 / 最终执行策略 ★，各腿起点归 1）"
                "· 手动重跑 `daily/_plot_curves.py` 重画",
        all_rows=True,
        headless=True,
    )


# ---------------------------------------------------------------- 波动类 · 近五年口径（已删除）
# 2026-12-18 用户要求：删除 leg_rank_5y 对比目录，并移除板块2 的 5y 卡片。
# 历史归档里旧的 `vol_5y` 记录由 `_normalize_vol_history` 在归档/渲染时摘掉。


def parse_bond_cash(_cfg):
    """板块6 稳健资产：债腿 30pp（**35/65 固定中性**）+ 现金腿 10pp（5+5）。

    全部读数取自 ``strategies/bond_cash/daily/_bond_cash_daily.json``（阈值与档位由
    ``_daily_scan.py`` 算，看板**不复刻**任何判断，避免两边漂移）。

    动作口径：默认 ``gate_on=False`` —— 债腿固定配比**每天都是「持有」**，不做择时。
    动量开关只作「影子档位」列出来（若开议会处于哪一档），不产生买卖动作。

    配比文字全部取自产物的 ``config.core_w`` / ``config.base_w``，不在这里写死比例
    （2026-11-20 由 70/30 改为 35/65 时，就是靠这一点避免看板与规则源漂移）。
    """
    daily = _cfg["daily"]
    path = os.path.join(_ROOT, daily["signal_json"])
    d = json.loads(_read(path))
    as_of = d.get("as_of")
    g = d.get("gate") or {}
    bond = d.get("bond") or {}
    cash = d.get("cash") or {}
    cf = d.get("config") or {}
    cw = float(cf.get("core_w") or 0.35)
    bw = float(cf.get("base_w") or (1.0 - cw))
    tilt = ("固定中性" if abs(cw - 0.35) < 1e-9
            else "固定哑铃" if abs(cw - 0.70) < 1e-9 else "固定配比")

    def _pp(m):
        return " + ".join(f"{float(v):.0f}" for v in (m.get("items") or {}).values())

    rows = []
    for r in d.get("rows") or []:
        role = r.get("role")
        pp = float(r.get("pp") or 0)
        act = r.get("act") if pp > 0 else "none"
        label = r.get("label") or ("—" if pp <= 0 else f"{pp:.1f}pp")
        bits = [r.get("role_label") or "", r.get("theme") or ""]
        r20, r250 = r.get("r20"), r.get("r250")
        if r20 is not None:
            bits.append(f"20日 {float(r20):+.2f}%")
        if r250 is not None:
            bits.append(f"250日 {float(r250):+.2f}%")
        if role in ("spare", "satellite", "excluded"):
            bits.append("不动手")
        rows.append(_row(r.get("code"), r.get("short") or r.get("name"), act, label,
                         " · ".join(b for b in bits if b)))

    mom = g.get("mom")
    shadow = "进攻档" if g.get("shadow") else "防守档"
    on = bool(g.get("on"))
    gate_txt = (f"动量 {float(mom):+.3f}%（{g.get('win')} 日）· 影子**{shadow}**"
                if mom is not None else "动量 —")
    gate_txt += f" · 开关**未启用**（{tilt}）" if not on else " · 开关**已启用**"

    summary = (f"债腿 {float(bond.get('pp') or 0):.0f}pp = {_pp(bond)}"
               f"（{cw:.0%} 003376 / {bw:.0%} 011983）· 现金腿 {float(cash.get('pp') or 0):.0f}pp = {_pp(cash)}"
               f"（余额宝 / 存单）· {gate_txt}")

    return _entry(
        "bond_cash", "稳健资产 · 债腿 30pp + 现金腿 10pp", as_of,
        tilt if not on else f"开关·{shadow}", "none", summary, rows,
        [["债腿", f"{float(bond.get('pp') or 0):.0f}pp（{_pp(bond)}）"],
         ["现金腿", f"{float(cash.get('pp') or 0):.0f}pp（{_pp(cash)}）"],
         ["动量(参考)", f"{float(mom):+.2f}% · {shadow}" if mom is not None else "—"],
         ["连跌纪律", f"{(d.get('discipline') or {}).get('down_days', 0)} 日"]],
        note="债腿与现金腿**分格不混用**：债腿只用 6xx（久期来源）、现金腿只用 7xx（存单/短融不算久期）。"
             f"债腿 = {cw:.0%} 7-10 年国开 A（`003376`）+ {bw:.0%} 3-5 年政金 A（`011983`），"
             f"**{tilt}、每天不动手**。"
             "**2026-11-20 由 70/30 改为 35/65**（用户指令）：35% 是家族里 v1/v3 的「中性」长端档，"
             "改后 v0 是纯中性基准，回测（2021-12~2026-11）由 +4.54%/−2.38%/夏普 1.80 "
             "变为 +4.20%/−1.98%/**1.87** —— 少赚 0.34pp，回撤浅 0.40pp，夏普反而更高。"
             "动量开关（中债 7-10 近 63 日累计收益符号）默认**关闭**：本仓库用真实壳复现不出文档"
             "的正增量（零死区 10 年翻 50+ 次 vs 文档 20 次，成本吃穿毛 alpha；且文档的价值集中在"
             "2016-11 债灾，003376 成立 2016-09-26 + 63 日预热后首个信号已在债灾中段），"
             "详见 `strategies/bond_cash/backtest/_bond_cash_bt.md` §五。"
             "`006331` 国企债含权**不计入债腿**（与沪深300 +0.53、与转债 +0.74 → 计权益侧）。"
             "卫星 `511090`（≤20% 债腿，需 30Y−10Y 利差>0.40pp，本仓库无该数据 → 人工复核）与 "
             "`100050`（≤1/5 债腿，需美债 10Y 分位>90 且动量转正）默认 0pp。",
        src=_rel(path),
        data=f"净值 {as_of}（15 只场外累计净值）",
        cols=["代码", "标的", "动作", "配置/读数"],
        all_rows=True,
    )


def parse_bond_cash_v1(_cfg):
    """板块6 V1 卡片：债券晴雨表（温度）→ 四因子 → 情景 → 长端占比。

    读 ``strategies/bond_cash/v1_four_factor/daily/_v1_daily.json``；所有判断已在
    v1 的 engine 里做完，看板只做展示，不复刻规则。

    V1 不改 v0 的 40pp 额度：只在债腿 30pp 内部把「7-10 年 vs 3-5 年」的比例
    交给四因子打分决定（基准 35%、上限 70%、滞后带 5.25pp）。
    """
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    as_of = d.get("as_of")
    t, s, pos, sc = (d.get(k) or {} for k in ("temp", "signal", "position", "scenario"))

    rows = []
    for r in d.get("rows") or []:
        rows.append(_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                         r.get("label") or "—", r.get("note") or ""))

    summary = (f"合成温度 {t.get('composite')}（{t.get('band')}）· score {s.get('score', 0):+d} "
               f"**{s.get('side')}**（置信{'低' if s.get('conf') == 'low' else '中' if s.get('conf') == 'medium' else '高'}）"
               f"· 长端 {pos.get('cur')}% → 目标 {pos.get('target')}%"
               f"（{'触发调仓' if pos.get('moved') else '滞后带内不动'}）"
               f"· 未来20日债牛 {sc.get('bull')}%")

    return _entry(
        "bond_cash_v1", "V1 · 四因子久期档（债券晴雨表）", as_of,
        s.get("side") or "—", pos.get("act", "hold"), summary, rows,
        [["合成温度", f"{t.get('composite')} · {t.get('band')}"],
         ["覆盖", f"{t.get('coverage')}/4 项"],
         ["长端占比", f"{pos.get('cur')}% → {pos.get('target')}%"],
         ["20日债牛", f"{sc.get('bull')}%（n={sc.get('n')}）"]],
        note="规则来源 `G:/tradingagents/bond_strategy/bond_rules.md` v1.0。"
             "**v1 只改债腿内部的久期分布，不动 v0 的 40pp 额度**：长端 `003376` 占比 = "
             "35% + score/4 × (70%−35%) × 置信折扣，其余放 `011983`；现金腿 5pp 货基 + 5pp 存单不变。"
             "温度 40% 估值 / 20% 资金 / 25% 动能 / 15% 信用，**只定赔率不定方向**（R-03）；"
             "四因子互斥强制震荡观望（R-08），R-11 背离降级；情景只出概率、不出点位（R-12/R-15）。"
             "R-18 的 1.5pp 滞后带按带宽比例 35/10 放缩为 **5.25pp**（不放缩会天天翻仓，实测 72 次/年 → 14 次/年）。"
             "**回测诚实结论**：长窗 2018-08~ 固定哑铃 +3.83%/−4.69%，V1 +2.94%/−4.47%（138 次换手）；"
             "现行窗 2023-07~ 固定哑铃 +4.45%/−2.38%，V1 +3.82%/−2.14%（74 次）。"
             "V1 以收益换回撤，在债牛里跑不赢固定哑铃 —— 四因子天然互斥（估值偏贵时趋势偏多）"
             "使多数日子回到 35% 中性。信用因子依赖 akshare 曲线，2023 年前不可用（覆盖 3/4）。",
        src=_rel(path),
        data=" · ".join(f"{k} {v}" for k, v in (d.get("sources") or {}).items()),
        cols=["项", "读数", "动作", "说明"],
        all_rows=True,
    )


def parse_bond_cash_v2(_cfg):
    """板块6 V2 对照卡：横截面双动量轮动（默认 daily.enabled=false，不进看板）。"""
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    m = d.get("momentum") or {}
    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]
    held = d.get("held") or {}
    return _entry(
        "bond_cash_v2", "V2 · 横截面双动量轮动（对照，未启用）", d.get("as_of"),
        "对照策略", "none",
        f"近 {m.get('win')} 日动量排名取前 {m.get('top_n')} 名等权 · 持仓 " +
        ("、".join(f"{k} {v:.0%}" for k, v in held.items()) if held else "—") +
        f" · 上次调仓 {(d.get('last_rebalance') or {}).get('date')}",
        rows,
        [["动量窗", f"{m.get('win')} 日"], ["持仓数", str(m.get("top_n"))],
         ["防御", str(m.get("defensive"))],
         ["下次调仓", d.get("next_rebalance") or "—"]],
        note="规则来源 Bond ETF Dual Momentum + MDPI FinTech 2026 Median（对照）。"
             "**回测结论为负**：2022-03~2026-11 双动量 top2 −1.74% / 回撤 −8.04%，"
             "v0 固定哑铃 +4.56% / −2.38%；零成本下也只有 +0.56%（满仓 003376 +4.86%）—— "
             "问题在信号本身而非成本。MDPI 的中位组在本市场也是 −1.87%，"
             "63/126/252 日 × top1/top2/median/bottom2 共 12 组全部 +0.24%~+0.91%，"
             "没有一组接近长端买入持有。`daily.enabled=false`：产物保留供研究，不进默认调度。",
        src=_rel(path),
        data="净值 " + ", ".join(f"{k} {v}" for k, v in (d.get("sources") or {}).items()),
        cols=["代码", "标的", "动作", "配置/动量"],
        all_rows=True,
    )


def parse_bond_cash_v3(_cfg):
    """板块6 V3 卡片：Carry + 趋势投票的久期择时。"""
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    c, t, s = (d.get(k) or {} for k in ("carry", "trend", "signal"))
    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]
    return _entry(
        "bond_cash_v3", "V3 · Carry + 趋势投票（久期择时）", d.get("as_of"),
        f"score {s.get('score', 0):+d}", s.get("act", "hold"),
        f"Carry {c.get('vote', 0):+d}（10Y−1Y {c.get('spread')}% / 3年分位 {c.get('pct')}%）"
        f" + Trend {t.get('vote', 0):+d} → score **{s.get('score', 0):+d}** · "
        f"长端 {s.get('cur')}% → 目标 {s.get('long_w')}%"
        f"（{'触发' if s.get('moved') else '滞后带内不动'}）",
        rows,
        [["Carry 票", f"{c.get('vote', 0):+d}（分位 {c.get('pct')}%）"],
         ["Trend 票", f"{t.get('vote', 0):+d}"],
         ["长端占比", f"{s.get('eff')}%"],
         ["下次调仓", s.get("next_rebalance") or "—"]],
        note="规则来源 Newfound Research (2018) carry-trend 双确认 + 兴业证券 (2026-05) "
             "利率 MA 投票久期轮动的可复现交集。**信号源是中债收益率曲线而非基金净值**"
             "（避开 v1 已知的净值噪声放大缺陷），月末采样、低换手。"
             "Carry = 10Y−1Y 利差近 3 年分位（≥66.7%→+1 / ≤33.3%→−1）；"
             "Trend = 10Y MA5<MA20 与 MA20<MA60 双确认；两票相加映射 0/17.5/35/52.5/70% 长端。"
             "回测 2023-05~2026-11：V3 +3.76% / −1.88% / 夏普 1.58，优于纯 Carry(+3.14%) 与纯 "
             "Trend(+3.18%)，但低于 v0 固定哑铃 +4.39%/−2.38%，夏普低于固定中性 35/65 的 1.70 —— "
             "样本仅 3.5 年且几乎全债牛，不能外推到完整周期。做空/ECFC/LPPLS 未实现。",
        src=_rel(path),
        data=" · ".join(f"{k} {v}" for k, v in (d.get("sources") or {}).items()),
        cols=["腿/信号", "标的", "动作", "配置/依据"],
        all_rows=True,
    )


def parse_bond_cash_v4(_cfg):
    """板块6 V4 卡片：Carry + Trend + Hedge 三票的久期择时（股票动量反向映射债券）。"""
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    c, t, h, s = (d.get(k) or {} for k in ("carry", "trend", "hedge", "signal"))
    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]
    return _entry(
        "bond_cash_v4", "V4 · 股债对冲三票（Carry+Trend+Hedge）", d.get("as_of"),
        f"score {s.get('score', 0):+d}", s.get("act", "hold"),
        f"Carry {c.get('vote', 0):+d}（10Y−1Y {c.get('spread')}% / 3年分位 {c.get('pct')}%）"
        f" + Trend {t.get('vote', 0):+d}"
        f" + Hedge {h.get('vote', 0):+d}（沪深300 252日 {(h.get('stock_ret') or 0):.2%} / "
        f"5年分位 {h.get('stock_pct')}%）"
        f" → score **{s.get('score', 0):+d}** · 长端 {s.get('cur')}% → 目标 {s.get('long_w')}%"
        f"（{'触发' if s.get('moved') else '滞后带内不动'}）",
        rows,
        [["Carry 票", f"{c.get('vote', 0):+d}（分位 {c.get('pct')}%）"],
         ["Trend 票", f"{t.get('vote', 0):+d}"],
         ["Hedge 票", f"{h.get('vote', 0):+d}（分位 {h.get('stock_pct')}%）"],
         ["长端占比", f"{s.get('eff')}%"],
         ["下次调仓", s.get("next_rebalance") or "—"]],
        note="规则来源 Newfound Research (2018) carry-trend-hedge 三票框架 + 国泰海通 (2026-06) "
             "股债增强配置。carry/trend 两票与 V3 逐行同源，只多一条 Hedge（沪深300 近 252 日收益的 "
             "5 年分位 ≥90%→−1 减久期 / ≤10%→+1 避险加久期）。"
             "**回测 2023-05~2026-11：V4 三票 +3.73%/−1.79%/夏普 1.61 vs V3 口径双票 "
             "+3.81%/−1.91%/1.63 —— Hedge 票独立贡献 −0.08pp，基本为零**（3.5 年里股票分位顶 291 天、"
             "分位底仅 3 天，Hedge 退化成「股票强势时减久期」的单边开关）。阈值 80/20 与 95/5 结论不变，"
             "只作研究对照。",
        src=_rel(path),
        data=" · ".join(f"{k} {v}" for k, v in (d.get("sources") or {}).items()),
        cols=["腿/信号", "标的", "动作", "配置/依据"],
        all_rows=True,
    )


def parse_bond_cash_v5(_cfg):
    """板块6 V5 卡片：波动率目标的久期敞口（不预测方向）。"""
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    v, s = (d.get(k) or {} for k in ("vol", "signal"))
    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]
    sig = "—" if v.get("sigma") is None else f"{v['sigma']:.2%}"
    return _entry(
        "bond_cash_v5", "V5 · 波动率目标（按 σ 缩放久期敞口）", d.get("as_of"),
        f"σ {sig}", s.get("act", "hold"),
        f"σ = max(σ21, σ63) = **{sig}**（σ21 {(v.get('sigma21') or 0):.2%} / "
        f"σ63 {(v.get('sigma63') or 0):.2%}）· "
        f"σ/目标 {(v.get('ratio') or 0):.2f}×"
        + (" · **熔断：长端清零**" if v.get("guard") else "")
        + f" → 长端 {s.get('cur')}% → 目标 {s.get('w_raw')}%"
          f"（{'触发' if s.get('moved') else '滞后带内不动'}）",
        rows,
        [["σ21 / σ63", f"{(v.get('sigma21') or 0):.2%} / {(v.get('sigma63') or 0):.2%}"],
         ["σ / 目标", f"{(v.get('ratio') or 0):.2f}×（目标 {v.get('target')}）"],
         ["熔断", "是" if v.get("guard") else "否"],
         ["长端占比", f"{s.get('eff')}%"],
         ["下次调仓", s.get("next_rebalance") or "—"]],
        note="规则来源 Moreira & Muir (2017) volatility-managed portfolios + 目标波动率资产组合管理"
             "（中国股/债/商品 7.5 年实证）+ 兴证 (2020-05) VaR 久期择时。"
             "**不预测方向，只按风险预算缩放**：w = 70% × min(1, 1.50%/σ)，σ>3.00% 时熔断清零。"
             "回测 2021-12~2026-11（5 年）：V5 +4.15%/−1.66%/夏普 1.80 vs v0 固定哑铃 "
             "+4.49%/−2.38%/1.79 —— **0.34pp 年化换 0.72pp 回撤，是风险预算不是 alpha**；"
             "反向对照（高波动加久期）+4.25%/−2.38%/1.66 证明回撤改善来自机制本身。"
             "目标波动调到 2.5% 会退化成「基本不动手」（平均长端 66.5%）。",
        src=_rel(path),
        data="净值 " + ", ".join(f"{k} {v2}" for k, v2 in (d.get("sources") or {}).items()),
        cols=["腿/信号", "标的", "动作", "配置/依据"],
        all_rows=True,
    )


def parse_bond_cash_v6(_cfg):
    """板块6 V6 卡片：双利差锚（期限利差定久期 × 信用利差定品种）。"""
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    c, sl, cr, s = (d.get(k) or {} for k in ("carry", "slope", "credit", "signal"))
    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]
    return _entry(
        "bond_cash_v6", "V6 · 双利差锚（期限利差 × 信用利差）", d.get("as_of"),
        f"score {s.get('score', 0):+d}", s.get("act", "hold"),
        f"久期：Carry {c.get('vote', 0):+d}（分位 {c.get('pct')}%）"
        f" + Slope {sl.get('vote', 0):+d}（Δ{sl.get('ds_bp')}bp）→ score **{s.get('score', 0):+d}**"
        f" · 长端 {s.get('cur')}% → 目标 {s.get('long_w')}%"
        f"（{'触发' if s.get('moved') else '滞后带内不动'}）"
        f" · 品种：Δ信用利差 {cr.get('dcs_bp')}bp → 底仓 **{cr.get('leg_name')}**",
        rows,
        [["Carry 票", f"{c.get('vote', 0):+d}（分位 {c.get('pct')}%）"],
         ["Slope 票", f"{sl.get('vote', 0):+d}（Δ{sl.get('ds_bp')}bp）"],
         ["Credit 票", f"{cr.get('vote', 0):+d}（Δ{cr.get('dcs_bp')}bp）"],
         ["长端占比", f"{s.get('eff')}%"],
         ["底仓", f"{cr.get('leg_name')}（{cr.get('leg')}）"]],
        note="规则来源 国信证券《基于双利差锚的周期划分和债券投资策略》(2021) + "
             "国泰海通《信用—利率与久期的双层策略》(2026)。两轴正交：久期轴 = carry（10Y−1Y 近 3 年分位）"
             "+ slope（10Y−1Y 的 60 日变化，±10bp 死区）；品种轴 = AAA3Y−国债3Y 的 60 日变化"
             "（≤−5bp 信用收窄→000032 / ≥+5bp 走阔→011983 / 中间维持）。"
             "**回测 2023-05~2026-11：V6 双轴 +3.14%/−1.58%/1.52 同时输给只久期轴 +3.79%/1.69、"
             "只品种轴 +4.13%/1.63 与 v0 +4.39%/1.67 —— 双轴互相抵消**（久期轴把长端压到平均 25.8%、"
             "品种轴 71% 时间在信用债），40bp 成本下崩到 +1.79%。唯一亮点：2025 债熊年 +0.65% vs v0 −0.13%。"
             "双利差锚适合做周期判断，不适合月度券种轮动。",
        src=_rel(path),
        data=" · ".join(f"{k} {v}" for k, v in (d.get("sources") or {}).items()),
        cols=["腿/信号", "标的", "动作", "配置/依据"],
        all_rows=True,
    )


def parse_bond_cash_v8(_cfg):
    """板块6 V8 卡片：久期阶梯结构预算 + 同档择一 + 进攻档煞车 + 长端趋势闸门。

    读 ``strategies/bond_cash/v8_duration_ladder/daily/_v8_daily.json``；权重、择壳、
    闸门状态都在 v8 的 engine 里算完，看板只展示。

    **口径提示**：v8 的 30pp 债腿内部是**六腿权重**（0~100%，和 = 100%），与 v0/v1/v3 的
    「长端占比」不是同一个量；闸门离场时长端那部分退到货基，会在卡里单独标出来。
    """
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    tg = d.get("trend_gate") or {}
    sig = d.get("signal") or {}
    wh = d.get("weights_held") or {}
    pick = d.get("pick") or "—"

    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]

    mom = tg.get("mom")
    mom_txt = f"{mom:+.2f}%" if mom is not None else "—"
    gate_txt = ("未启用" if not tg else
                (f"长端在仓（{tg.get('mom_win')} 日动量 {mom_txt}）"
                 if tg.get("state") else
                 f"长端离场 → 退 {tg.get('to')}（动量 {mom_txt}）"))
    long_w = float(wh.get("003376") or 0.0)
    summary = (f"六腿权重：长端 `003376` **{long_w:.0%}** · 中端持 `{pick}` · "
               f"债腿波动 {d.get('vol')}% · 长端闸门 {gate_txt} · "
               f"{'今日调仓' if sig.get('moved') else '不动手'}"
               f"（{sig.get('next_rebalance') or '—'}）")

    return _entry(
        "bond_cash_v8", "V8 · 久期阶梯风险预算（六腿 0~100%）", d.get("as_of"),
        f"长端 {long_w:.0%}", "hold",
        summary, rows,
        [["债腿额度", f"{d.get('bond_pp')}pp（现金 {d.get('cash_pp')}pp 固定）"],
         ["中端择壳", f"{pick}"],
         ["长端闸门", gate_txt],
         ["债腿波动", f"{d.get('vol')}%（60 日年化）"]],
        note="**V8 与 v0/v1/v3 的区别：它解的是「六条腿各配多少」（0~100%，和 100%），"
             "不是「长端占债腿几成」。** 结构预算长端 20% / 中端 45%（同档择一）/ 短端 5% / "
             "信用 30%（2/3 + 1/3），现金 10pp 仍固定在外。动态只两处：中端按 504 日夏普换壳"
             "（死区 0.15）、长端按 σ252/σ60 只煞车不追高。"
             "**回测（2021-12~2026-11，债腿内部）夏普 1.83 vs v0 固定中性 35/65 的 1.87** —— "
             "⚠ 2026-11-20 v0 由 70/30 改成 35/65 后基准变强，v8 已**不跑赢基准**（对旧 70/30 是 1.80，"
             "当初只赢 0.03）。真正起作用的是「长端降到 20%」的结构，不是择时（关掉两项动态是 1.85）；"
             "而 35/65 用一个数字就做到了同一件事。长窗（2019-06 起，中端只能用 `001512`）1.58 vs 1.41，"
             "长窗反而跑赢 —— 对底仓壳质量敏感，两个窗口结论相反，别只引一个。"
             "长端趋势闸门（2026-11-20 装）在**费前**把夏普抬到 1.98，但按 A 类真实赎回费阶梯"
             "（<7 日 1.50% / 7~30 日 0.50% / 30~365 日 0.10%）逐笔计后只有 1.65，"
             "**低于不开闸门**；它买的是「回撤更浅」，不是更高夏普。",
        src=_rel(path),
        data=" · ".join(f"{k} {v}" for k, v in (d.get("sources") or {}).items()),
        cols=["腿", "标的/信号", "动作", "占总资产"],
        all_rows=True,
    )


# 板块6「稳健资产」仓位目录 / 维护表（strategies/bond_cash/research/_board6_positions.py 生成）
_BOND_BOARD6_POS = "data/digest/board6/_bond_board6_positions.json"
_BOND_BOARD6_PICKS = "data/digest/board6/_bond_board6_picks.md"


def parse_bond_cash_v7(_cfg):
    """板块6 **默认策略**卡片：四门派 ERC 风险预算（利率 / 信用 / 转债）+ 风险贡献分解。

    读 ``data/digest/board6/_bond_board6_positions.json``（由
    ``strategies/bond_cash/research/_board6_positions.py`` 从 V7 每日快照生成）；配比、
    ERC 不动点解、风险贡献全在 v7 的 engine 里算完，看板只展示（不复刻规则，避免两边漂移）。

    2026-11-21 起 V7 是板块6 的默认策略、v0（35/65 固定中性）转为基准 —— 卡面同时给
    「债腿怎么分」与「谁在偷风险」，与基准的相对表现（短窗落后、长窗领先）写在 note 里。
    2026-12-01 起默认开启 v9 的 1.0% 波动层（用户要求），`held`/`target` 已含缩放，
    note 里同时给「默认 2.45」与「三关 2.33」两个口径，避免引用时混淆。
    """
    cat = json.loads(_read(os.path.join(_ROOT, _BOND_BOARD6_POS)))
    items = cat.get("items") or []
    if not items:
        raise ValueError(f"板块6 仓位目录为空：{_BOND_BOARD6_POS}")
    it = next((x for x in items if x.get("key") == "bond_cash_v7"), None)
    if it is None:
        raise KeyError(f"板块6 仓位目录缺 bond_cash_v7：{_BOND_BOARD6_POS}")
    d = it.get("signal") or {}
    sig = d.get("signal") or {}
    wh = d.get("weights_held") or {}
    held = d.get("held") or {}
    tgt = d.get("target") or {}
    rc = d.get("rc_held") or {}
    diff = sig.get("diff_pp") or {}
    nm = {"rate": "利率", "credit": "信用", "conv": "转债"}

    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]

    wtxt = " / ".join(f"{nm.get(k, k)} {float(v):.0%}" for k, v in wh.items())
    rctxt = " / ".join(f"{nm.get(k, k)} {float(v):.0f}%" for k, v in rc.items())
    top = max(rc, key=rc.get) if rc else None
    summary = (f"债腿权重 {wtxt} · 风险贡献 {rctxt}"
               f"（最吃风险：**{nm.get(top, top)}**）· 债腿波动 {d.get('vol')}% · "
               f"{'今日调仓' if sig.get('moved') else '不动手'}"
               f"（{sig.get('next_rebalance') or '—'}）")

    return _entry(
        "bond_cash_v7", "V7 · 门派风险预算（ERC，板块默认）", d.get("as_of"),
        f"利率 {float(wh.get('rate') or 0):.0%}", "hold",
        summary, rows,
        [["债腿额度", f"{float(d.get('bond_pp') or 0):.0f}pp"
                     f"（现金 {float(d.get('cash_pp') or 0):.0f}pp 固定、不进 ERC）"],
         ["当前→目标",
          " / ".join(f"{nm.get(k, k)} {float(held.get(k) or 0):.2f}→"
                     f"{float(tgt.get(k) or 0):.2f}" for k in ("rate", "credit", "conv"))],
         ["偏差", " / ".join(f"{nm.get(k, k)} {float(v):+.2f}pp"
                            for k, v in diff.items()) or "—"],
         ["债腿波动", f"{d.get('vol')}%（60 日年化）"]],
        note="**2026-12-01 起默认开启「波动层」**（用户要求）：债腿权重 × "
             "`clip(1.0% / 60 日已实现波动, 0.40, 1.00)`，月末算、剩余给短债 `002864`；"
             "默认口径夏普 **2.45**、年化 +3.51%、回撤 **−1.21%**，"
             "关掉该层即回到三关口径 2.33 / +3.57% / −1.36%。"
             "该层只压风险、不改门派配比，**近 5 年与三关打平**（1.64 vs 1.64），"
             "属「低回撤模式」而不是收益增强。"
             "**2026-11-21 起这是板块6 的默认策略**：债腿 30pp 按四门派等风险贡献（ERC）分配，"
             "现金 10pp 固定在外，月末调仓、平时不动手；v0（`003376` 35% + `001512` 65% 固定中性）"
             "转为**基准**，不再单独出卡。"
             "**2026-11-30 起利率腿改用 `research/rate_split` 的口径②**："
             "长 40% `003376` + 短 60% `002864`（中端 `001512` 权重归 0）—— "
             "口径② 的定义是「年化不低于现状 −0.05pp 下夏普最高」，"
             "而口径①（10:20:70，夏普最高）因短端顶到网格上界、年化掉 0.37pp 而**不采用**。"
             "它的产出有三件：① 目标配比；② **风险贡献分解**（谁在偷风险 —— 利率债受下限 50% 绑定，"
             "风险贡献高于其权重；转债权重只有 5% 却能贡献约 30%）；③ 与基准的相对位置。"
             "**三关口径（2016-12~2026-11，不含覆盖层）**：V7 夏普 **2.33**、年化 +3.57%、"
             "回撤 −1.36%；「全利率（40% 003376 + 60% 002864）」对照 2.06 / +3.50% / −2.36%。"
             "⚠ **近 5 年短窗是跑输的**（V7 夏普 1.70 < 全利率 1.97）：这 5 年 ERC 把约 45% 给了信用债，"
             "而信用在这段不如利率。长短窗结论不一致，2.33 不是稳定预期。"
             "⚠ 转债腿只有 `470058` 一只主动型壳（中证转债指数接口未落地），信用腿 `000032` 是主动信用纯债；"
             "协方差窗 60 日、收缩 δ=0.30，参数与利率腿 40/60 均为样本内标定。",
        src=_rel(os.path.join(_ROOT, _BOND_BOARD6_PICKS)),
        data=" · ".join(f"{k} {v}" for k, v in (d.get("sources") or {}).items()),
        cols=["门派/腿", "标的", "动作", "占总资产"],
        all_rows=True,
    )


def parse_bond_cash_v5(_cfg):
    """板块6 V5 卡片：按已实现波动缩放长端敞口（目标 1.5%，上限 70%，σ>3% 清零）。

    读 ``strategies/bond_cash/v5_vol_target/daily/_v5_daily.json``。与 v0/v1/v3 同样的
    「长端占比」口径（0~100%），只是这个占比由波动反推，不由方向票决定。

    **口径提示**：2026-11-20 v0 基准改为 35/65 后，V5 的夏普（1.80）低于基准（1.87）——
    它用动态缩放复制了基准的敞口位置，多付换手却没抬夏普。卡里如实标注。
    """
    path = os.path.join(_ROOT, _cfg["daily"]["signal_json"])
    d = json.loads(_read(path))
    v = d.get("vol") or {}
    sig = d.get("signal") or {}
    eff = float(sig.get("eff") or 0)
    pending = sig.get("pending")
    ratio = float(v.get("ratio") or 0)
    guard = bool(v.get("guard"))

    rows = [_row(r["code"], r.get("short") or r.get("name"), r.get("act", "none"),
                 r.get("label") or "—", r.get("note") or "") for r in d.get("rows") or []]

    summary = (f"已实现波动 **{float(v.get('sigma') or 0) * 100:.2f}%**（目标 "
               f"{float(v.get('target') or 0) * 100:.2f}% 的 **{ratio:.2f}×**）→ 长端 "
               f"**{eff:.1f}%**"
               + (" · ⛔ 熔断清零" if guard else "")
               + f" · {'今日调仓' if sig.get('moved') else '不动手'}"
               f"（{sig.get('next_rebalance') or '—'}）")

    return _entry(
        "bond_cash_v5", "V5 · 波动率目标（长端占比由 σ 反推）", d.get("as_of"),
        f"长端 {eff:.0f}%", sig.get("act", "none"), summary, rows,
        [["σ21 / σ63", f"{float(v.get('sigma21') or 0) * 100:.2f}% / "
                       f"{float(v.get('sigma63') or 0) * 100:.2f}%"],
         ["当前 / 目标", f"{eff:.1f}% → {float(pending or 0):.1f}%"],
         ["熔断", "⛔ 已触发（σ>3% 清零）" if guard else "未触发（σ≤3%）"],
         ["调仓", "月末最后一个交易日" if not sig.get("is_rebalance") else "今天"]],
        note="**口径与 v8 不同：V5 解的是「长端占债腿几成」（0~70%），v8 解的是六条腿各配多少。** "
             "规则：σ = max(σ21, σ63) 年化；`w = 70% × min(1, 1.50%/σ)`，clip 到 [0,70%]，"
             "σ>3% 直接清零；月末调仓 + 滞后带（避免噪声来回切）。"
             "**回测（2021-12~2026-11）**：+4.15% / −1.66% / 夏普 **1.80**，"
             "vs 基准 v0 35/65 **+4.15% / −1.98% / 1.87** —— ⚠ 年化相同、**夏普低 0.07，跑不赢基准**。"
             "机制对照（反过来「高波动加久期」）+4.25% / −2.38% / 1.66：收益几乎相同、回撤差 0.72pp，"
             "说明「回撤更浅」确实来自按波动缩放，不是运气；但也说明**它只是在复制敞口位置**，"
             "而 35/65 用固定配比免费拿到了同样的位置。定位是**风险预算**，不是 alpha。",
        src=_rel(path),
        data=" · ".join(f"{k} {n}" for k, n in (d.get("sources") or {}).items()),
        cols=["腿", "标的/信号", "动作", "占总资产"],
        all_rows=True,
    )


PARSERS = {
    "dividend_summary": parse_dividend_summary,
    "dividend": parse_dividend,
    "vol_full": parse_vol_full,
    "vol_universe12": parse_vol_universe12,
    "dividend_v14": parse_dividend_v14,
    "dividend_v15": parse_dividend_v15,
    "growth_div_rotation": parse_growth_div,
    "gd_v1": parse_gd_v1,
    "gd_v2": parse_gd_v2,
    "gd_v5": parse_gd_v5,
    "tech_indicators": parse_tech_indicators,
    "v1_1_ma20": parse_v1_1_ma20,
    "v3_macd_boll": parse_v3_macd_boll,
    "permanent": parse_permanent,
    "vol_legs": parse_vol_legs,
    "bond_cash": parse_bond_cash,
    "bond_cash_v1": parse_bond_cash_v1,
    "bond_cash_v2": parse_bond_cash_v2,
    "bond_cash_v3": parse_bond_cash_v3,
    "bond_cash_v4": parse_bond_cash_v4,
    "bond_cash_v5": parse_bond_cash_v5,
    "bond_cash_v6": parse_bond_cash_v6,
    "bond_cash_v7": parse_bond_cash_v7,
    "bond_cash_v8": parse_bond_cash_v8,
}


# ---------------------------------------------------------------- 归档
# 历史归档里存的是当时写下的显示名。改名后（2026-11-25 用户要求「v5 就是 v5，
# 不叫 v5.1」）翻历史日期还会看到旧名，所以归档/渲染前统一按这里刷新一遍。
# 只动文本，不动任何数值 —— 加新条目时保持「旧写法 → 新写法」。
_LABEL_RENAMES = (("V5.1", "V5"),)


def _rename_old_labels(node):
    """把归档/渲染树里的旧显示名原地替换成当前叫法（不碰非字符串叶子）。"""
    if isinstance(node, dict):
        items = list(node.items())
    elif isinstance(node, list):
        items = list(enumerate(node))
    else:
        return
    for k, v in items:
        if isinstance(v, str):
            new = v
            for old, now in _LABEL_RENAMES:
                new = new.replace(old, now)
            if new != v:
                node[k] = new
        else:
            _rename_old_labels(v)


def _normalize_vol_history(db, entries):
    """历史归档收敛：板块2 旧卡（`vol_variants` / `vol_5y`）已删除，不再渲染。

    旧归档里的 `vol_variants` 与 `vol_5y` 卡直接摘掉；其余已保留的卡片只做旧显示名替换。
    新卡 `vol_full` 没有历史数据，历史日期翻到时显示为空缺（当前数据见最新一天）。
    """
    _rename_old_labels(db)
    for run in (db.get("runs") or {}).values():
        strategies = run.get("strategies") or {}
        strategies.pop("vol_variants", None)
        strategies.pop("vol_5y", None)


_TECH_ROW_MAP = {
    "最优策略 · ★ 总仓位前五": ("最优策略-日频-总仓位前五", "日频总仓位前五", False),
    "最优策略 · ★ 本周前五": ("最优策略-周频-总仓位前五★", "周频总仓位前五", True),
    "V23×V20 叠加-今日仓位前五★": ("V23×V20 叠加-今日仓位前五★", "今日仓位前五★", False),
    "MACD+BOLL+波动层-今日仓位前五": ("V23×V20 叠加-今日仓位前五★", "今日仓位前五★", False),
    "【v23*v20_7d_lock】叠加锁仓执行前五": ("【v23*v20_7d_lock】叠加锁仓执行前五", "叠加锁仓执行前五", True),
}
_TECH_ROW_ORDER = [
    "最优策略-日频-总仓位前五", "最优策略-周频-总仓位前五★",
    "V23×V20 叠加-今日仓位前五★", "【v23*v20_7d_lock】叠加锁仓执行前五",
]


def _normalize_tech_history(db):
    """历史归档收敛：2026-12-25 / 2026-12-29 用户改版。
    渲染期从所有历史日期的板块5 卡片里摘掉旧「今日仓位前五 / 波动层仓位前五」与
    「V20 波动层-日频/月频」行，并把剩下的行统一映射到新名称、顺序与重点标注
    （json 原档不动；重点标注 = 周频★ 与【v23*v20_7d_lock】行，琥珀底 ★）。
    """
    for run in (db.get("runs") or {}).values():
        ent = (run.get("strategies") or {}).get("tech_indicators")
        if not ent:
            continue
        rows = []
        for r in (ent.get("rows") or []):
            code = str(r.get("c") or "")
            if code.startswith(_DROPPED_TECH_ROWS):
                continue
            if code in _TECH_ROW_MAP:
                new_code, act_lbl, hi = _TECH_ROW_MAP[code]
                r["c"] = new_code
                r["a"] = act_lbl
                if hi:
                    r["cells"] = [{"v": new_code, "cls": "hi c"},
                                  {"v": r.get("n") or "—", "cls": "hi n"},
                                  {"v": r.get("act") or "hold",
                                   "cls": f"hi a {r.get('act') or 'hold'}"},
                                  {"v": r.get("d") or "", "cls": "hi d"}]
                else:
                    r.pop("cells", None)
            rows.append(r)
        ent["rows"] = sorted(rows, key=lambda r: (
            _TECH_ROW_ORDER.index(r.get("c")) if r.get("c") in _TECH_ROW_ORDER
            else len(_TECH_ROW_ORDER)))
        smap = {"总仓位前五": "最优策略日频总仓位前五",
                "本周前五": "最优策略周频总仓位前五",
                "MACD+BOLL+波动层 平均仓位": "V23×V20 叠加 平均仓位",
                "V20 全池": "V20 日频全池",
                "V20 平均仓位": "V20 日频平均仓位",
                "V20 今日动作": "V20 日频今日动作"}
        ent["stats"] = [[smap.get(str(s[0]), str(s[0]))] + list(s[1:])
                        for s in (ent.get("stats") or [])
                        if s and str(s[0]) not in _DROPPED_TECH_STATS
                        and not str(s[0]).startswith(("V20 波动层-日频", "V20波动层-月频",
                                                      "V20 日频", "V20 月频"))]
        if ent.get("summary"):
            parts = []
            for p in str(ent["summary"]).split("；"):
                p = p.strip()
                if not p or p.startswith(_DROPPED_TECH_STATS):
                    continue
                if p.startswith("总仓位前五 "):
                    p = "最优策略-日频-" + p
                elif p.startswith("本周前五"):
                    p = "最优策略-周频-" + p
                elif p.startswith("MACD+BOLL+波动层-今日仓位前五"):
                    p = ("V23×V20 叠加-今日仓位前五★"
                         + p[len("MACD+BOLL+波动层-今日仓位前五"):])
                elif p.startswith("V20 波动层："):
                    p = p.replace("V20 波动层：", "V20 波动层-日频：", 1)
                parts.append(p)
            ent["summary"] = "；".join(parts)
        if ent.get("name"):
            nm = str(ent["name"])
            if nm.startswith("技术指标"):
                nm = ("技术指标 · 最优策略日频/周频 + V23×V20 叠加"
                      " + 【v23*v20_7d_lock】重点（四行 · 重点标注）")
            ent["name"] = nm


def collect():
    global _DOC
    doc = json.loads(_read(CFG))
    _DOC = doc
    cfg = doc["strategies"]
    # 按板块顺序解析（板块内保持 json 注册顺序），看板与归档的卡片顺序因此稳定
    blocks = _blocks(doc)
    order = [k for b in blocks for k in b["keys"]]
    order += [k for k in cfg if k not in order]
    out = {}
    for key in order:
        meta = cfg[key]
        name = meta.get("name", key).split("（")[0]
        if (meta.get("daily") or {}).get("enabled") is False:
            print(f"[digest] {key:22s} 已停用(daily.enabled=false)，跳过")
            continue
        if (meta.get("daily") or {}).get("card") is False:
            print(f"[digest] {key:22s} 不单独出卡(daily.card=false)，数据由所属卡片内嵌展示")
            continue
        fn = PARSERS.get(key)
        if fn is None:
            print(f"[digest] {key:22s} 无解析器（未注册 PARSERS），卡片将显示「未支持」")
            out[key] = _entry(key, name, None, "未支持", "none",
                              "该策略尚无解析器（新增策略时补 PARSERS）", [],
                              error="no parser")
            continue
        try:
            ent = fn(meta)
            ent["name"] = ent.get("name") or name
            out[key] = ent
            print(f"[digest] {key:22s} {ent['as_of']}  {ent['badge']:12s} rows={len(ent['rows'])}")
        except Exception as exc:  # noqa: BLE001 - 单个策略失败不阻断汇总
            print(f"[digest] {key:22s} 解析失败: {type(exc).__name__}: {exc}")
            out[key] = _entry(key, name, None, "解析失败", "none",
                              f"{type(exc).__name__}: {exc}", [], error=str(exc))
    return out


def archive(entries, day):
    db = {"schema": 1, "runs": {}}
    if os.path.exists(DB):
        try:
            db = json.loads(_read(DB))
        except json.JSONDecodeError:
            print("[digest] 历史库损坏，重建")
    db.setdefault("schema", 1)
    db.setdefault("runs", {})
    db["runs"][day] = {"run_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "strategies": entries}
    _normalize_vol_history(db, entries)
    db["runs"] = dict(sorted(db["runs"].items()))
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    with open(DB, "w", encoding="utf-8") as fh:
        json.dump(db, fh, ensure_ascii=False, indent=1)
    print(f"[digest] 归档 {day} -> {_rel(DB)}（历史 {len(db['runs'])} 天）")
    return db


def _img_assets(runs):
    """把卡片声明的产物图内嵌成 data URI（只进 HTML，历史库仍只记路径）。

    IDE 预览 / 内嵌浏览器打开 ``data/digest/_daily_digest.html`` 时，页面的 base 路径常常不是
    仓库根，``../strategies/...`` 会 404，页面显示破图；内嵌后单文件自包含。
    按路径去重，同一张图只嵌一次，历史多天不会把 HTML 撑成多份大小。
    """
    assets = {}
    os.makedirs(_IMG_DIR, exist_ok=True)
    for run in runs.values():
        for key, ent in (run.get("strategies") or {}).items():
            ent = ent or {}
            rels = [ent.get("img") or ""] + [x.get("path") or "" for x in (ent.get("imgs") or [])]
            for rel in rels:
                if not rel or rel in assets:
                    continue
                full = os.path.join(_ROOT, rel.replace("/", os.sep))
                if not os.path.exists(full):
                    print(f"[digest] 卡片图缺失，退回路径引用: {rel}")
                    continue
                with open(full, "rb") as fh:
                    blob = fh.read()
                mime = mimetypes.guess_type(full)[0] or "image/png"
                assets[rel] = "data:%s;base64,%s" % (mime, base64.b64encode(blob).decode("ascii"))
                # 同目录副本：有些预览器只 serve 看板所在目录（不许 ../ 越界），或对超长
                # data URI 直接拒绝；卡片 onerror 会依次退到这份副本、再退到原产物路径。
                dst = os.path.join(_IMG_DIR, "%s__%s" % (key, os.path.basename(full)))
                # 判等用**内容哈希**，不能用文件大小：图重画后数据没变时字节完全相同（应跳过），
                # 而数据变了但 PNG 大小恰好相等时按大小判会漏更新，副本会一直停在旧图。
                if _file_sha(blob) != _file_sha(_read_bytes(dst)):
                    with open(dst, "wb") as fh:
                        fh.write(blob)
                print(f"[digest] 内嵌卡片图 {rel}（{len(assets[rel]) / 1024:.0f} KB base64）"
                      f" + 副本 {_rel(dst)}")
    return assets


def render(db):
    _normalize_vol_history(
        db, ((db.get("runs") or {}).get(max(db.get("runs") or {})) or {}).get("strategies") or {})
    _normalize_tech_history(db)
    dates = sorted(db.get("runs") or {})
    # 板块定义每次渲染都从 strategies.json 读：老归档（entry 里没有板块字段）也能按
    # 当前归属重新分节，不必重建历史库。
    doc = json.loads(_read(CFG))
    blocks = _blocks(doc)
    # 停用策略连历史归档也不渲染：看板是「当前每日操作」的视图，翻历史日期时看到
    # 早就撤掉的卡（如板块3 的 v2）只会让人以为它还在流程里。原始记录仍留在 json 里。
    disabled = {k for k, m in doc["strategies"].items() if not _card_on(m)}
    runs = {}
    for d in dates:
        run = db["runs"][d]
        runs[d] = {"run_at": run.get("run_at"),
                   "strategies": {k: v for k, v in (run.get("strategies") or {}).items()
                                  if k not in disabled}}
    payload = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "dates": dates,
               "blocks": blocks,
               # HTML 在 data/ 下，卡片里的图优先用内嵌 data URI，其次退回「仓库相对路径」
               "root": os.path.relpath(_ROOT, os.path.dirname(HTML)).replace("\\", "/"),
               "assets": _img_assets(runs),
               "runs": runs}
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = _HTML_TMPL.replace("__DATA__", data)
    with open(HTML, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"[digest] 看板 -> {_rel(HTML)}（{len(dates)} 天）")


# ---------------------------------------------------------------- HTML 模板
_HTML_TMPL = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>每日操作汇总 · XAlpha</title>
<style>
:root{
  --bg:#f4f6fb; --card:#fff; --ink:#1b2333; --muted:#77829a; --line:#e8edf6;
  --accent:#3a63f3; --buy:#e01e37; --sell:#0f9d58; --hold:#3a63f3;
  --watch:#c47f00; --avoid:#8a93a6; --none:#aab2c2;
  --buy-bg:#fdecef; --sell-bg:#e9f7f0; --hold-bg:#eceffe;
  --watch-bg:#fff6e5; --avoid-bg:#f1f3f7; --none-bg:#f4f6fa;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}
header.top{position:sticky;top:0;z-index:20;background:rgba(255,255,255,.92);
  backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.top-in{max-width:1440px;margin:0 auto;padding:14px 22px;display:flex;
  align-items:center;gap:18px;flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:12px;margin-right:auto}
.logo{width:36px;height:36px;border-radius:11px;background:linear-gradient(135deg,#3a63f3,#7b3ff2);
  color:#fff;display:grid;place-items:center;font-weight:700;font-size:17px}
h1{font-size:17px;margin:0;letter-spacing:.2px}
.sub{font-size:12px;color:var(--muted);margin:0}
.ctrl{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
select,input[type=text]{height:36px;border:1px solid var(--line);background:#fff;border-radius:10px;
  padding:0 12px;font-size:13px;color:var(--ink);outline:none}
input[type=text]{width:230px}
select:focus,input[type=text]:focus{border-color:#b9c7f7;box-shadow:0 0 0 3px #eef2ff}
.sw{display:flex;align-items:center;gap:7px;font-size:13px;color:var(--muted);cursor:pointer;
  user-select:none;padding:0 4px}
.sw input{accent-color:var(--accent);width:15px;height:15px}
main{max-width:1440px;margin:0 auto;padding:20px 22px 60px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-bottom:18px}
.kpi{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.kpi b{display:block;font-size:22px;line-height:1.25;font-variant-numeric:tabular-nums}
.kpi span{font-size:12px;color:var(--muted)}
.grid{display:grid;gap:14px}
.block{margin-bottom:26px}
.bhead{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:0 2px 8px}
.bhead h3{font-size:16px;margin:0;font-weight:700;letter-spacing:.2px}
.bno{font-size:12px;font-weight:700;color:#fff;border-radius:8px;padding:2px 9px;
  background:linear-gradient(135deg,#3a63f3,#7b3ff2);white-space:nowrap}
.bstat{font-size:12px;color:var(--muted);margin-left:auto;white-space:nowrap}
.bstat b{color:var(--ink);font-variant-numeric:tabular-nums}
.bdesc{margin:0 2px 12px;font-size:12.5px;color:#5f6b80;max-width:1180px}
.bnote{margin:10px 2px 0;font-size:12px;color:#a3abbd;max-width:1180px}
/* 默认隐藏的旧卡片组（daily.hidden=true 的卡）：只露一行摘要，点开才显示明细卡 */
.hidgroup{margin-top:10px}
.hidgroup>summary{cursor:pointer;font-size:12.5px;color:var(--muted);padding:6px 4px;
  user-select:none;list-style:none}
.hidgroup>summary::-webkit-details-marker{display:none}
.hidgroup>summary::before{content:"▸ ";display:inline-block;transition:transform .12s}
.hidgroup[open]>summary::before{transform:rotate(90deg)}
.hidgroup[open]>summary{color:var(--ink)}
.hidgroup>.grid{margin-top:8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:16px;overflow:hidden;
  box-shadow:0 1px 2px rgba(20,35,70,.04)}
.card>details>summary{list-style:none;cursor:pointer;padding:15px 18px;display:flex;gap:12px;
  align-items:flex-start;flex-wrap:wrap}
.card>details>summary::-webkit-details-marker{display:none}
.card>details[open]>summary{border-bottom:1px solid var(--line)}
.ttl{display:flex;align-items:center;gap:10px;flex-wrap:wrap;min-width:220px}
.ttl h2{font-size:15px;margin:0;font-weight:650}
.badge{font-size:12px;font-weight:650;padding:2.5px 10px;border-radius:999px;white-space:nowrap}
.badge.buy{color:var(--buy);background:var(--buy-bg)}
.badge.sell{color:var(--sell);background:var(--sell-bg)}
.badge.hold{color:var(--hold);background:var(--hold-bg)}
.badge.watch{color:var(--watch);background:var(--watch-bg)}
.badge.avoid{color:var(--avoid);background:var(--avoid-bg)}
.badge.none{color:var(--none);background:var(--none-bg)}
.sum{color:#4a5568;font-size:13px;flex:1;min-width:260px}
.meta{font-size:12px;color:var(--muted);white-space:nowrap}
.chips{display:flex;gap:8px;flex-wrap:wrap;padding:0 18px 6px}
/* 「预演版与正式版不一致」提示条：只由 intraday_preview 填 entry["diff"]，正式版永远没有这个字段 */
.diffbar{margin:6px 18px 2px;padding:8px 12px;border:1px solid #ff9c92;background:#fff1f0;
  border-radius:8px;color:#c62828;font-size:13px;font-weight:800;line-height:1.6}
.diffbar .ditem{display:inline-block;margin-right:14px;white-space:normal}
.chip{font-size:12px;color:#5b6478;background:#f7f9fd;border:1px solid var(--line);
  border-radius:8px;padding:2px 9px}
.chip b{color:var(--ink);font-variant-numeric:tabular-nums}
/* 表格不再限高: 原 max-height:420px 会在卡片内产生竖向滚动条, 截图截不全。
   现在整表铺开、跟页面一起滚; 表头仍 sticky, 长表滚动时贴住视口顶部。 */
.tbwrap{overflow:visible}
table{width:100%;border-collapse:collapse;font-size:13px}
thead th{position:sticky;top:0;background:#fafbfe;z-index:1;color:var(--muted);font-weight:600;
  text-align:left;padding:9px 14px;border-bottom:1px solid var(--line);white-space:nowrap;font-size:12px}
tbody td{padding:8px 14px;border-bottom:1px solid #f2f5fa;vertical-align:top}
tbody tr:last-child td{border-bottom:none}
tbody tr:hover{background:#fafcff}
/* 表内分组分隔行：一行空白，用于区分主表与副表 */
tbody tr.rowsep td{padding:0;border-bottom:none;height:12px}
tbody tr.rowsep:hover{background:none}
td.c{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12.5px;white-space:nowrap}
td.n{white-space:nowrap}
td.a{white-space:nowrap;font-weight:600;font-size:12.5px}
td.a.buy{color:var(--buy)} td.a.sell{color:var(--sell)} td.a.hold{color:var(--hold)}
td.a.watch{color:var(--watch)} td.a.avoid{color:var(--avoid)} td.a.none{color:var(--none)}
/* pre-line：明细里带 \n 的行（板块5 V17 四行）按行显示，单行文本不受影响 */
td.d{color:#5f6b80;font-size:12.5px;white-space:pre-line}
/* 板块5 重点标注行（★ 总仓位前五 / 本周前五）：琥珀底 + 左侧强调条 */
tbody td.hi{background:var(--watch-bg)}
tbody td.hi:first-child{box-shadow:inset 3px 0 0 var(--watch);font-weight:800;color:#8a5a00}
tbody td.hi.d{color:#4a5568;font-weight:400}
/* 数字列（entry["col_cls"] 指定）：右对齐 + 等宽数字，方便纵向对账 */
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td.num.buy{color:var(--buy);font-weight:600}
td.num.sell{color:var(--sell);font-weight:600}
/* 金额列（板块1「投入资金」）：右对齐 + 等宽数字；一行一个标的，\n 按行显示 */
td.mny,th.mny{text-align:right;font-variant-numeric:tabular-nums}
td.mny{white-space:pre-line;line-height:1.55;font-size:12.5px}
th.mny{white-space:normal;min-width:150px}
/* 扩充12标的 3 行 × 12 列横排卡（headless）：窄列允许折行，首列行标签加粗 */
td.u12{white-space:normal;font-size:12px;line-height:1.45;padding:8px 6px;text-align:center;
  font-variant-numeric:tabular-nums}
td.u12.lbl{white-space:nowrap;text-align:left;font-weight:650;color:var(--ink);background:#fafbfe;
  padding:8px 12px}
td.u12.name{font-weight:650;color:var(--ink)}
td.u12.pos{font-weight:650;color:var(--hold)}
code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;background:#f2f5fa;
  border-radius:4px;padding:0 4px;font-size:12px}
.empty{padding:26px;text-align:center;color:var(--muted);font-size:13px}
.fig{padding:4px 18px 14px;margin:0}
.fig img{display:block;width:100%;height:auto;border:1px solid var(--line);
  border-radius:12px;background:#fff}
.figcap{font-size:11.5px;color:var(--muted);padding-top:6px}
/* 多图卡片（板块2 的八张变种单腿图）：宽屏两列图墙，窄屏自动落成一列；
   图注写「是哪个标的的图」，不写变种名（变种已在表格行里）。
   图墙里是缩略图，点任意一张弹全屏（字太小）/ Esc 或再点关闭。 */
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));
  gap:10px 16px;padding:4px 18px 14px}
.figs .fig{padding:0;min-width:0}
.figs .figcap{text-align:center;padding-top:5px}
.figs .figcap b{color:var(--ink);font-weight:600}
.fig img{cursor:zoom-in}
/* 卡片图片默认折叠：点「查看图片」才展开（原生 details，不与外层卡片折叠冲突） */
.figbox{margin:4px 18px 12px;border:1px solid var(--line);border-radius:10px;
  overflow:hidden;background:#fafbfe}
.figbox>summary{list-style:none;cursor:pointer;padding:7px 12px;font-size:12.5px;
  font-weight:600;color:#5b6478;user-select:none}
.figbox>summary::-webkit-details-marker{display:none}
.figbox>summary:hover{background:#f2f5fa;color:var(--ink)}
.figbox>summary::before{content:'▸ ';font-size:11px}
.figbox[open]>summary::before{content:'▾ '}
.figbox[open]>summary{border-bottom:1px solid var(--line)}
.figbox .fign{font-weight:400;color:var(--muted);font-size:11.5px}
.figbox>.fig{padding:10px 12px 12px}
.figbox .figs{padding:10px 12px 4px}
.zoomwrap{position:fixed;inset:0;z-index:80;display:none;place-items:center;padding:18px;
  background:rgba(10,16,30,.88);cursor:zoom-out}
.zoomwrap.on{display:grid}
.zoomwrap img{max-width:100%;max-height:100%;border-radius:10px;background:#fff;
  box-shadow:0 18px 60px rgba(0,0,0,.55)}
.note{padding:9px 18px 14px;font-size:12px;color:var(--muted)}
.src{padding:0 18px 14px;font-size:11.5px;color:#a3abbd;font-family:ui-monospace,Consolas,monospace}
footer{max-width:1440px;margin:0 auto;padding:0 22px 40px;color:var(--muted);font-size:12px}
.err{border-color:#f5c2c7;background:#fff8f8}
@media(max-width:720px){
  input[type=text]{width:100%}
  .ctrl{width:100%}
  .sum{min-width:100%}
  td.d{display:none}
  thead th.h-d{display:none}
  /* 板块1 四列在窄屏收掉「最优策略」列（策略名在 README §9.1 也有一份），
     否则「基准*占比=总占比」与金额列会被挤到换行 */
  td.opt{display:none}
  thead th.opt{display:none}
}
</style>
</head>
<body>
<header class="top"><div class="top-in">
  <div class="brand"><div class="logo">X</div>
    <div><h1>每日操作汇总</h1><p class="sub" id="sub"></p></div></div>
  <div class="ctrl">
    <select id="dateSel" aria-label="日期"></select>
    <input type="text" id="q" placeholder="搜索代码 / 名称 / 说明">
    <label class="sw"><input type="checkbox" id="onlyAct" checked>只看有动作</label>
  </div>
</div></header>
<main>
  <div class="kpis" id="kpis"></div>
  <div class="grid" id="app"></div>
</main>
<footer>机械规则输出，非投资建议 · 数据源：各策略 <code>daily/</code> 产物 · 本页由 <code>pipeline/daily_digest.py</code> 生成</footer>
<div class="zoomwrap" id="zoomWrap"><img id="zoomImg" alt="放大查看"></div>
<script>window.__DIGEST__ = __DATA__;</script>
<script>
(function(){
  var D = window.__DIGEST__ || {dates:[],runs:{}};
  var dateSel = document.getElementById('dateSel');
  var qBox = document.getElementById('q');
  var onlyAct = document.getElementById('onlyAct');
  var app = document.getElementById('app');
  var kpis = document.getElementById('kpis');
  var sub = document.getElementById('sub');
  if(!D.dates.length){
    app.innerHTML = '<div class="card"><div class="empty">还没有归档数据，先跑 <code>python pipeline/daily_digest.py</code></div></div>';
    return;
  }
  var cur = D.dates[D.dates.length - 1];
  D.dates.slice().reverse().forEach(function(d){
    var o = document.createElement('option'); o.value = d; o.textContent = d; dateSel.appendChild(o);
  });
  dateSel.value = cur;

  // 图墙里是缩略图（单腿图的图注/刻度字很小）——点图弹全屏，Esc 或再点一次关闭。
  var zoomWrap = document.getElementById('zoomWrap');
  var zoomImg = document.getElementById('zoomImg');
  window.mfZoom = function(src){
    if (!src) return;
    zoomImg.src = src;
    zoomWrap.classList.add('on');
  };
  function zoomOff(){
    zoomWrap.classList.remove('on');
    zoomImg.removeAttribute('src');
  }
  zoomWrap.addEventListener('click', zoomOff);
  document.addEventListener('keydown', function(e){ if (e.key === 'Escape') zoomOff(); });

  function esc(s){
    return String(s == null ? '' : s).replace(/[&<>"]/g, function(c){
      return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c];
    });
  }
  function md(s){
    return esc(s).replace(/`([^`]+)`/g, '<code>$1</code>')
                .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  }
  function cellText(c){
    return (c && typeof c === 'object') ? String(c.v == null ? '' : c.v) : String(c == null ? '' : c);
  }
  function rowText(r){
    // 搜索口径：老 4 格行用 c/n/a/d，新 cells 行把每一格都算进来
    var base = (r.c || '') + ' ' + (r.n || '') + ' ' + (r.a || '') + ' ' + (r.d || '');
    if (r.cells && r.cells.length) base += ' ' + r.cells.map(cellText).join(' ');
    return base;
  }
  function visibleRows(s, q){
    var rows = (s.rows || []).filter(function(r){
      if(r.sep) return true;                  // 分组空行：不参与搜索与「只看有动作」，下面统一清理
      var hit = !q || rowText(r).toLowerCase().indexOf(q) >= 0;
      if(!hit) return false;
      if(q) return true;                      // 搜索时忽略「只看有动作」
      // 小表不筛选：池子固定的策略（7 腿 / 5 只红利 / 9 项基准）空仓行的读数本身就是
      // 决策依据，且一共才几行；老归档没有 all_rows 字段也按小表处理。
      // 大表（如全池逐只）才需要「只看有动作」把噪声收起来。
      if(onlyAct.checked && r.act === 'none' && !s.all_rows && (s.rows || []).length > 10) return false;
      return true;
    });
    // 分组空行只在前后都还有可见行时保留：首行 / 末行 / 被筛选挤成孤立的分隔行都会显出一条空带
    return rows.filter(function(r, i){ return !r.sep || (i > 0 && i < rows.length - 1); });
  }
  function card(key, s, q){
    var rows = visibleRows(s, q);
    var chips = (s.stats || []).map(function(kv){
      return '<span class="chip">' + esc(kv[0]) + ' <b>' + esc(kv[1]) + '</b></span>';
    }).join('');
    var cols = s.cols || ['代码', '名称', '动作', '说明'];
    var ccls = s.col_cls || [];
    var ths = cols.map(function(c, i){
      // 4 列老卡片沿用「末列在窄屏隐藏」；板块1 的四列由 col_cls 显式指定，不隐藏任何列
      var tc = ccls[i] || (i === cols.length - 1 && cols.length <= 4 ? 'h-d' : '');
      return '<th' + (tc ? ' class="' + esc(tc) + '"' : '') + '>' + esc(c) + '</th>';
    }).join('');
    var thead = s.headless ? '' : '<thead><tr>' + ths + '</tr></thead>';
    var body = rows.length ? '<div class="tbwrap"><table>' + thead + '<tbody>' +
        rows.map(function(r){
          if (r.sep) {   // 分组空行（板块4 红利 V9 的主表 / † 副表之间）
            return '<tr class="rowsep"><td colspan="' + cols.length + '"></td></tr>';
          }
          if (r.cells && r.cells.length) {   // 显式逐格（列数不限）
            return '<tr>' + r.cells.map(function(c){
              var cc = (c && typeof c === 'object') ? (c.cls || '') : '';
              return '<td' + (cc ? ' class="' + esc(cc) + '"' : '') + '>' +
                     md(cellText(c)) + '</td>';
            }).join('') + '</tr>';
          }
          return '<tr><td class="c">' + esc(r.c) + '</td><td class="n">' + esc(r.n) +
                 '</td><td class="a ' + esc(r.act) + '">' + esc(r.a) +
                 '</td><td class="d">' + md(r.d) + '</td></tr>';
        }).join('') + '</tbody></table></div>'
      : '<div class="empty">' + (s.rows && s.rows.length ? '当前筛选下无明细' : '无明细产物') + '</div>';
    // 卡片默认展开口径：搜索或有动作行；图片已收进「查看图片」折叠块，不再撑开卡片
    // file:// 下不能带查询串（Chrome 会拒绝加载 file 路径 + ?d=），所以只在 http 下做防缓存
    var bust = location.protocol === 'file:' ? '' : ('?d=' + encodeURIComponent(cur));
    // 图三级来源，任一可用即显示：
    //  ① data URI（内嵌，单文件自包含）
    //  ② data/digest/assets/<key>__<文件名>（相对看板 data/digest/_daily_digest.html 的 assets/）
    //  ③ 原产物路径 ../strategies/...
    // 不用 loading="lazy"：滚动容器 / 内嵌预览器里 IntersectionObserver 常不触发，
    // 图会停在占位破图。图数量少，直接加载。
    function imgTag(key, path, alt){
      var bn = String(path || '').split('/').pop();
      var local = 'assets/' + key + '__' + bn;
      var isrc = (D.assets && D.assets[path]) || local;
      return '<img alt="' + esc(alt) + '" title="点击放大" src="' + esc(isrc) +
        '" data-fb1="' + esc(local) + '" data-fb2="' + esc((D.root || '.') + '/' + path) +
        '" onclick="mfZoom(this.src)"' +
        ' onerror="var f=[this.dataset.fb1,this.dataset.fb2];var n=+(this.dataset.n||0);' +
        'if(n<2){this.dataset.n=n+1;this.src=f[n];}else{this.onerror=null;}">';
    }
    // 单图（img）与多图（imgs：板块2 的八张变种单腿图）统一处理；多图渲染成图墙，
    // 每张图下面一行小字标注是哪个标的。
    var figs = [];
    if (s.img) figs.push({path: s.img, cap: s.img_cap, alt: s.name});
    (s.imgs || []).forEach(function(x){
      if (x && x.path) figs.push({path: x.path, cap: x.cap, alt: x.cap || s.name});
    });
    var fig = figs.length ? figs.map(function(f){
      return '<figure class="fig">' + imgTag(s.key, f.path, f.alt) +
        (f.cap ? '<figcaption class="figcap">' + md(f.cap) + '</figcaption>' : '') +
        '</figure>';
    }).join('') : '';
    // 所有图片（单图 / 多图图墙）默认收在「查看图片」里，点一下才加载显示
    var figbox = figs.length
      ? '<details class="figbox"><summary>查看图片 <span class="fign">(' + figs.length +
        ' 张)</span></summary>' + (figs.length > 1 ? '<div class="figs">' + fig + '</div>' : fig) +
        '</details>'
      : '';
    var open = (q || (s.rows || []).some(function(r){ return r.act !== 'none'; }))
      ? ' open' : '';
    var cls = s.error ? ' card err' : ' card';
    // 预演版与正式版的**操作不一致**提示（只有 intraday_preview 会填 s.diff）
    var diffbar = (s.diff && s.diff.length)
      ? '<div class="diffbar">⚠ 与正式版不一致（' + s.diff.length + ' 处）：' +
        s.diff.map(function(x){ return '<span class="ditem">' + esc(x) + '</span>'; }).join('') +
        '</div>'
      : '';
    return '<div class="' + cls.trim() + '"><details' + open + '>' +
      '<summary><div class="ttl"><h2>' + esc(s.name) + '</h2>' +
      '<span class="badge ' + esc(s.tone) + '">' + esc(s.badge) + '</span></div>' +
      '<div class="sum">' + md(s.summary) + '</div>' + diffbar +
      '<div class="meta">' + (s.as_of ? ('数据日 ' + esc(s.as_of)) : '无数据') +
      (s.data ? (' · 源数据 ' + esc(s.data)) : '') +
      (s.rows ? (' · ' + s.rows.length + ' 行') : '') + '</div></summary>' +
      (chips ? '<div class="chips">' + chips + '</div>' : '') +
      body + figbox + (s.note ? '<div class="note">' + esc(s.note) + '</div>' : '') +
      (s.src ? '<div class="src">' + esc(s.src) + '</div>' : '') +
      '</details></div>';
  }
  function cnt(run, act){
    var n = 0;
    Object.keys(run.strategies).forEach(function(k){
      (run.strategies[k].rows || []).forEach(function(r){ if(r.act === act) n++; });
    });
    return n;
  }
  function blockStats(run, ks){
    var o = {buy:0, sell:0, watch:0};
    ks.forEach(function(k){
      (run.strategies[k].rows || []).forEach(function(r){
        if(o.hasOwnProperty(r.act)) o[r.act]++;
      });
    });
    return o;
  }
  function blockHTML(run, b, ks, q){
    var hid = b.hidden || [];
    var vis = ks.filter(function(k){ return hid.indexOf(k) < 0; });
    var hiddenKs = ks.filter(function(k){ return hid.indexOf(k) >= 0; });
    var cards = vis.map(function(k){ return card(k, run.strategies[k], q); }).join('');
    var s = blockStats(run, vis);
    var head = '<div class="bhead"><span class="bno">板块 ' + esc(b.no) + '</span>' +
      '<h3>' + esc(b.title) + '</h3>' +
      '<span class="bstat">买 <b>' + s.buy + '</b> · 卖 <b>' + s.sell +
      '</b> · 观察 <b>' + s.watch + '</b> · ' + vis.length + ' 个策略' +
      (hiddenKs.length ? '（另有 ' + hiddenKs.length + ' 张默认隐藏）' : '') + '</span></div>';
    // 旧卡默认隐藏在一个折叠组里，点开才显示；搜索时自动展开方便找
    var hidHtml = hiddenKs.length
      ? '<details class="hidgroup"' + (q ? ' open' : '') + '><summary>旧卡片 / 已折叠卡片（' +
        hiddenKs.length + ' 张，默认隐藏，点击展开）</summary><div class="grid">' +
        hiddenKs.map(function(k){ return card(k, run.strategies[k], q); }).join('') +
        '</div></details>'
      : '';
    return '<section class="block">' + head +
      (b.desc ? '<p class="bdesc">' + md(b.desc) + '</p>' : '') +
      (vis.length ? '<div class="grid">' + cards + '</div>' : '') + hidHtml +
      (b.note ? '<p class="bnote">' + md(b.note) + '</p>' : '') +
      '</section>';
  }
  function render(){
    var run = D.runs[cur]; if(!run) return;
    var q = qBox.value.trim().toLowerCase();
    var keys = Object.keys(run.strategies);
    // 板块顺序以 strategies.json 的 blocks 为准；未认领板块的策略归入「其他」，
    // 这样新增策略忘了填 daily.block 时不会静默消失。
    var blocks = (D.blocks && D.blocks.length)
      ? D.blocks : [{no:1, title:'全部策略', desc:'', note:'', keys:keys}];
    var used = {};
    var html = '';
    var nBlock = 0;
    blocks.forEach(function(b){
      var ks = (b.keys || []).filter(function(k){ return run.strategies[k]; });
      ks.forEach(function(k){ used[k] = 1; });
      if(!ks.length) return;
      nBlock++;
      html += blockHTML(run, b, ks, q);
    });
    var rest = keys.filter(function(k){ return !used[k]; });
    if(rest.length){
      html += blockHTML(run, {no:'+', title:'其他（未认领板块）', desc:'', note:''}, rest, q);
    }
    sub.textContent = '数据日 ' + cur + ' · 生成 ' + (run.run_at || '') + ' · ' + nBlock +
      ' 个板块 / ' + keys.length + ' 个策略 · 已归档 ' + D.dates.length + ' 天';
    kpis.innerHTML =
      '<div class="kpi"><b>' + nBlock + '</b><span>板块</span></div>' +
      '<div class="kpi"><b>' + keys.length + '</b><span>策略</span></div>' +
      '<div class="kpi"><b style="color:var(--buy)">' + cnt(run, 'buy') + '</b><span>买入 / 建仓</span></div>' +
      '<div class="kpi"><b style="color:var(--sell)">' + cnt(run, 'sell') + '</b><span>卖出 / 清仓</span></div>' +
      '<div class="kpi"><b style="color:var(--watch)">' + cnt(run, 'watch') + '</b><span>观察 / 差一步</span></div>' +
      '<div class="kpi"><b style="color:var(--avoid)">' + cnt(run, 'avoid') + '</b><span>规避</span></div>';
    app.innerHTML = html;
  }
  dateSel.addEventListener('change', function(){ cur = dateSel.value; render(); });
  qBox.addEventListener('input', render);
  onlyAct.addEventListener('change', render);
  render();
})();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description="每日操作汇总：归档各策略产物并渲染 HTML 看板")
    ap.add_argument("--html-only", action="store_true", help="只按已有历史重绘，不读产物不归档")
    ap.add_argument("--date", help="归档日期（默认今天），补录历史用")
    args = ap.parse_args()

    if args.html_only:
        if not os.path.exists(DB):
            sys.exit(f"历史库不存在：{DB}")
        render(json.loads(_read(DB)))
        return

    entries = collect()
    day = args.date or datetime.now().strftime("%Y-%m-%d")
    db = archive(entries, day)
    render(db)


if __name__ == "__main__":
    main()
