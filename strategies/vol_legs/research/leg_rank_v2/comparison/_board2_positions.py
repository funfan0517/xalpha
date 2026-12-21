# -*- coding: utf-8 -*-
"""为板块2「人工指定最终策略」卡生成全量 (口径, 策略) 今日仓位 + 指标目录。

data/digest/board2/_vol_board2_picks.md 是人类维护的指定表；本脚本把每腿的所有单策略（开层/关层）、
报告采纳组合、自适应波动层与两条基准统一算成同一口径的今日执行仓位与全期指标，落
data/digest/board2/_vol_board2_positions.json，供 pipeline/daily_digest.py::parse_vol_full 读取
（渲染期不导入研究引擎，保持看板轻量）；并在 MD 的「指定清单」表自动补上主策略数据列（口径 + 10 项指标），
在 AUTO-DATA 区块自动生成「各标涉及的策略数据对比（含恒持基准与自适应波动层基准）」。

目录键 = MD 里的策略写法：`开层v12` / `关层v2` / `开层组合SW+CAP_A_TV10` / `自适应波动层`
/ 基准键 `恒持基准`。单策略从 `_leg_rank_v2.evaluate_leg` 的同尺 `use[k]` 序列取末点与指标
（10pp 阈值 + 7 日锁仓，全期/选择段/留出段同报告口径）；组合与波动层直接取两份每日报告的
官方行；两条基准（恒持 / 自适应波动层）由同尺序列算出。

用法：python strategies/vol_legs/research/leg_rank_v2/comparison/_board2_positions.py
产物：data/digest/board2/_vol_board2_positions.json + data/digest/board2/_vol_board2_picks.md（指定清单表主策略数据列 + AUTO-DATA 区块）
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))            # .../leg_rank_v2/comparison
_ROOT = os.path.dirname(_HERE)                                 # .../leg_rank_v2
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", ".."))  # 仓库根
_CATALOG = os.path.join(_REPO, "data", "digest", "board2", "_vol_board2_positions.json")
_PICKS_MD = os.path.join(_REPO, "data", "digest", "board2", "_vol_board2_picks.md")
_ON_JSON = os.path.join(_ROOT, "layer_on", "_daily_report.json")
_OFF_JSON = os.path.join(_ROOT, "layer_off", "_daily_report_off.json")
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _leg_rank_v2 as M  # noqa: E402
import _combo as C  # noqa: E402

# 用户指定别名（2026-12-21）：科创50 关层组合 SW+CAP_A_TV10 在板块2 指定表里改名 sw_v2v23_TV10。
_ALIAS = {("kc50", "SW+CAP_A_TV10"): "sw_v2v23_TV10"}
_BH_KEY = "恒持基准"
_VOL_KEY = "自适应波动层"


def brief_pos(h, px):
    """执行仓位序列 -> 今日/前日/变动/最近调仓日（与报告 _pos_info 同口径）。"""
    return M._pos_info(h.reindex(px.index))


def metrics_of(h, ctx):
    """同尺指标：全期 ann/mdd/sharpe/calmar/expo/tpy + 选择/留出 ΔSharpe（同报告口径）。"""
    px, cut, hold = ctx["px"], ctx["cut"], ctx["hold"]
    bh = ctx["use"]["bh"]
    mf = M.mblock(h, px, 0, len(px))
    ms = M.mblock(h, px, 0, cut)
    mh = M.mblock(h, px, hold[0], hold[1])
    bs = M.mblock(bh, px, 0, cut)
    bho = M.mblock(bh, px, hold[0], hold[1])
    out = dict(ann=mf["ann"], mdd=mf["mdd"], sharpe=mf["sharpe"], calmar=mf["calmar"],
               expo=mf["expo"], tpy=mf["tpy"])
    out["delta_sel"] = ms["sharpe"] - bs["sharpe"]
    out["delta_hold"] = mh["sharpe"] - bho["sharpe"]
    return out


def parse_picks():
    """读 MD 指定清单 -> {leg: {name, main, aux, vol_star}}（与 daily_digest._vol_picks 同格式）。"""
    out = {}
    in_tbl = False
    for line in io.open(_PICKS_MD, encoding="utf-8"):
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
        aux_list = [] if aux in ("—", "-", "", "无") else [
            x.strip() for x in re.split(r"[、,，]", aux) if x.strip()]
        out[leg] = dict(name=name, main=main, aux=aux_list,
                        vol_star=("是" in vol_star or "★" in vol_star))
    return out


def run():
    eng = C.Engines()
    on = json.load(io.open(_ON_JSON, encoding="utf-8"))
    off = json.load(io.open(_OFF_JSON, encoding="utf-8"))
    off_by = {lg["leg"]: lg for lg in off.get("legs", [])}
    legs = {}
    cutoffs = set()
    for lg in on.get("legs", []):
        leg = lg["leg"]
        rows_on, rows_off = [], []
        ctx_on = M.evaluate_leg(leg, eng, rows_on, layer_on=True)
        ctx_off = M.evaluate_leg(leg, eng, rows_off, layer_on=False)
        px_on, px_off = ctx_on["px"], ctx_off["px"]
        d = {}

        # 基准：恒持（买入持有，两口径共用）+ 自适应波动层（两口径共用，下面报告行也会覆盖）
        bh_info = {**brief_pos(ctx_on["use"]["bh"], px_on), **metrics_of(ctx_on["use"]["bh"], ctx_on)}
        bh_info["delta_sel"] = 0.0
        bh_info["delta_hold"] = 0.0
        d[_BH_KEY] = {
            "label": "恒持基准（满仓买入持有）", "layer": "两口径共用", "kind": "bench", **bh_info,
        }
        if bh_info.get("cutoff"):
            cutoffs.add(bh_info["cutoff"])

        # 单策略：开层 / 关层全量（含未被报告选中的，如 ndx 开层 v12、hkt 开层 v2）
        for layer, ctx, px in (("开层", ctx_on, px_on), ("关层", ctx_off, px_off)):
            for k, series in ctx["use"].items():
                if k == "bh" or series is None:
                    continue
                info = {**brief_pos(series, px), **metrics_of(series, ctx)}
                if info.get("cutoff"):
                    cutoffs.add(info["cutoff"])
                d[f"{layer}{k}"] = {
                    "label": f"{layer}最优单体（{k}）", "layer": layer, "kind": "single",
                    **info,
                }

        # 用户指定组合（2026-12-21）：SW_v10v12 = MA200 上方用开层 v10、下方用开层 v12。
        # 口径与 strategies/vol_legs/research/combo_v10_v12/_combo_v10_v12.py 的 SW 底仓一致：
        # 两成分取开层 target_full（step 前目标），MA200 闸门滞后一期，融合后再过 step + 7 日锁仓。
        # 仅 ndx/spx 进入该组合研究，其余腿不列。
        if leg in ("ndx", "spx"):
            full = ctx_on["full"]
            a_s = ctx_on["target_full"]["v10"]
            b_s = ctx_on["target_full"]["v12"]
            gate = (full > full.rolling(200, min_periods=200).mean()).astype(float).shift(1).fillna(1.0)
            sw = (a_s * gate + b_s * (1.0 - gate)).reindex(full.index).fillna(0.0).clip(0.0, 1.0)
            h_sw = C.lock(C.step(sw), full).reindex(px_on.index)
            info = {**brief_pos(h_sw, px_on), **metrics_of(h_sw, ctx_on)}
            if info.get("cutoff"):
                cutoffs.add(info["cutoff"])
            d["SW_v10v12"] = {
                "label": "SW_v10v12（MA200 上方 v10、下方 v12）", "layer": "开层", "kind": "combo",
                **info,
            }

        # 波动层 + 采纳组合：取两份报告官方行（组合无需重跑阶段二）
        for lg2, tag in ((lg, "开层"), (off_by.get(leg) or {}, "关层")):
            for c in lg2.get("compare", []):
                role = c.get("role")
                if role == "波动层策略":
                    key = _VOL_KEY
                elif role == "最优组合策略" and not c.get("inherited"):
                    key = f"{tag}组合{c.get('short') or ''}"
                else:
                    continue
                info = {k: c.get(k) for k in (
                    "today", "prev", "diff", "last_change", "cutoff",
                    "ann", "mdd", "sharpe", "calmar", "expo", "tpy",
                    "delta_sel", "delta_hold")}
                if c.get("cutoff"):
                    cutoffs.add(c["cutoff"])
                d[key] = {
                    "label": "自适应波动层（叠加基准）" if role == "波动层策略"
                             else f"{tag}最优组合（{c.get('short')}）",
                    "layer": "两口径共用" if role == "波动层策略" else tag,
                    "kind": "vol" if role == "波动层策略" else "combo",
                    **info,
                }
                alias = _ALIAS.get((leg, c.get("short") or ""))
                if alias:
                    d[alias] = {**d[key], "label": alias}
        legs[leg] = d
        print(f"[board2_positions] {leg}: {len(d)} rows")

    catalog = dict(
        generated=str(date.today()), as_of=on.get("as_of"),
        cutoffs=sorted(cutoffs), source_md="data/digest/board2/_vol_board2_picks.md", legs=legs,
    )
    os.makedirs(os.path.dirname(_CATALOG), exist_ok=True)
    with io.open(_CATALOG, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[board2_positions] -> {_CATALOG}")
    render_md(catalog, parse_picks())


def _pct(x, d=2):
    return "—" if x is None else f"{float(x) * 100:.{d}f}%"


def _num(x, d=3):
    return "—" if x is None else f"{float(x):.{d}f}"


def _sgn(x, d=3):
    return "—" if x is None else f"{float(x):+.{d}f}"


def _mcell(d):
    return [
        _pct(d.get("today"), 1), str(d.get("last_change") or "—"),
        _pct(d.get("ann")), _pct(d.get("mdd")), _num(d.get("sharpe")),
        _num(d.get("calmar")), _pct(d.get("expo")),
        "—" if d.get("tpy") is None else f"{float(d['tpy']):.1f}",
        _sgn(d.get("delta_sel")), _sgn(d.get("delta_hold")),
    ]


_M_HEAD = ["口径", "今日持仓", "最近调仓日", "年化", "最大回撤", "夏普", "Calmar",
           "平均仓位", "换手/年", "选择Δ", "留出Δ"]
_M_ALIGN = ["---", "---:", "---"] + ["---:"] * 8


def _update_picks_table(txt, legs, picks):
    """刷新「## 指定清单」表：前 5 列人工维护，后 11 列主策略数据自动生成。"""
    lines = txt.splitlines()
    start = None
    for i, ln in enumerate(lines):
        if ln.strip() == "## 指定清单":
            start = i + 1
            break
    if start is None:
        raise RuntimeError("picks MD 缺失：找不到 `## 指定清单` 标题")
    end = len(lines)
    for i in range(start, len(lines)):
        s = lines[i].strip()
        if s.startswith("## ") or s.startswith("<!-- AUTO-DATA"):
            end = i
            break
    hi = None
    for i in range(start, end):
        s = lines[i].strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if len(cells) >= 5 and cells[1] == "leg":
                hi = i
                break
    if hi is None:
        raise RuntimeError("picks MD 缺失：`## 指定清单` 下找不到带 `leg` 列的 Markdown 表")
    hcells = [c.strip() for c in lines[hi].strip().strip("|").split("|")]
    lines[hi] = "| " + " | ".join(hcells[:5] + _M_HEAD) + " |"
    si = hi + 1
    if si < end and lines[si].strip().startswith("|"):
        scells = [c.strip() for c in lines[si].strip().strip("|").split("|")]
        sep = scells[:5] if len(scells) >= 5 else ["---"] * 5
        lines[si] = "|" + "|".join(sep + _M_ALIGN) + "|"
        ri = si + 1
    else:
        ri = si
    while ri < end and lines[ri].strip().startswith("|"):
        cells = [c.strip() for c in lines[ri].strip().strip("|").split("|")]
        if len(cells) >= 5 and not cells[1].startswith("-"):
            leg = cells[1]
            pk = picks.get(leg)
            d = ((legs.get(leg) or {}).get(pk["main"]) if pk else None)
            vals = ([d.get("layer") or "—"] + _mcell(d)) if d else ["—"] * len(_M_HEAD)
            lines[ri] = "| " + " | ".join(cells[:5] + vals) + " |"
        ri += 1
    return "\n".join(lines) + ("\n" if txt.endswith("\n") else "")


def render_md(catalog, picks):
    """刷新 MD 指定清单表的主策略数据列，并渲染「各标涉及的策略数据对比（含基准）」到 AUTO-DATA 区块。"""
    legs = catalog.get("legs") or {}
    as_of = catalog.get("as_of")

    L = ["<!-- AUTO-DATA:BEGIN 由 _board2_positions.py 生成，勿手改 -->",
         f"> 自动生成 {date.today()} · 行情截止 {as_of or '—'} · 数据源 `data/digest/board2/_vol_board2_positions.json` · "
         "同尺 = 7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓 1.40% 货基计息。", ""]

    # 各标涉及的策略数据对比（含恒持基准与自适应波动层基准）
    L += ["## 各标涉及的策略数据对比（含恒持基准与自适应波动层基准）", ""]
    for leg, pk in picks.items():
        dmap = legs.get(leg) or {}
        L += [f"### {pk['name']}（{leg}）", "",
              "| 角色 | 策略 | 口径 | 今日持仓 | 最近调仓日 | 年化 | 最大回撤 | 夏普 | Calmar | 平均仓位 | 换手/年 | 选择Δ | 留出Δ |",
              "|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        rows = []
        if _BH_KEY in dmap:
            rows.append(("基准", _BH_KEY, dmap[_BH_KEY]))
        if _VOL_KEY in dmap:
            star = " ★" if pk.get("vol_star") else ""
            rows.append(("辅（基准）" + star, "自适应波动层", dmap[_VOL_KEY]))
        if pk["main"] in dmap:
            rows.append(("主策略 ★", pk["main"], dmap[pk["main"]]))
        for sp in pk["aux"]:
            if sp in dmap and sp not in (_BH_KEY, _VOL_KEY):
                rows.append(("辅策略", sp, dmap[sp]))
        for role, name, d in rows:
            L.append(f"| {role} | {name} | {d.get('layer') or '—'} | "
                     + " | ".join(_mcell(d)) + " |")
        L.append("")
    L.append("<!-- AUTO-DATA:END -->")
    block = "\n".join(L)

    txt = io.open(_PICKS_MD, encoding="utf-8").read()
    txt = _update_picks_table(txt, legs, picks)
    pat = re.compile(r"<!-- AUTO-DATA:BEGIN.*?<!-- AUTO-DATA:END -->", re.S)
    if pat.search(txt):
        txt = pat.sub(lambda _m: block, txt)
    else:
        txt = txt.rstrip() + "\n\n" + block + "\n"
    with io.open(_PICKS_MD, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[board2_positions] MD AUTO-DATA -> {_PICKS_MD}")


if __name__ == "__main__":
    run()
