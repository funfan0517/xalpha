# -*- coding: utf-8 -*-
"""波动类 · 指定策略唯一执行口径（`research/specified_strategy/`）成员：按人工指定策略算今日仓位 + 指标目录。

`strategies/vol_legs/research/specified_strategy/` = `strategies/vol_legs/` 大策略每日操作的**唯一执行口径目录**：
  - `_vol_board2_picks.md`（人工维护的指定策略表）；
  - `_vol_board2_positions.json`（本脚本输出的今日仓位 + 指标目录，板块2/板块1 看板读它）；
  - `daily/`（本脚本 `_board2_positions.py` + 每日操作报告 `_daily_ops.py` / `_daily_ops.md`）。
本脚本**只按表里列出的策略**（每腿的主策略 + 辅策略 + 自适应波动层 + 恒持基准）独立计算今日执行
仓位与全期指标，落本目录 `_vol_board2_positions.json`，供
pipeline/daily_digest.py::parse_vol_full 读取（渲染期不导入研究引擎，保持看板轻量）；并在 MD 的
「指定清单」表自动补上主策略数据列（口径 + 10 项指标），在 AUTO-DATA 区块自动生成
「各标涉及的策略数据对比（含恒持基准与自适应波动层基准）」。

2026-12-22 用户要求：**不再每日重算 `_leg_rank_v2.py` 的全量开/关层对比报告**，每日只跑本表
指定的策略。单策略从 `_leg_rank_v2.evaluate_leg` 的同尺 `use[k]` 序列取末点与指标
（10pp 阈值 + 7 日锁仓，全期/选择段/留出段同报告口径）；用户在表里指定的人工组合
（`SW_v10v12`、`关层组合MIN2+CAP_A_TV15`、`Eq_v2v12v23_TV15`、旧别名 `sw_v2v23_TV10` 等）按 `_leg_rank_v2.evaluate_combo`
的候选口径独立算出执行序列，不依赖当天全量对比报告采纳了谁；两条基准（恒持 / 自适应波动层）
由同尺序列算出。

目录键 = MD 里的策略写法：`开层v12` / `关层v2` / `开层组合SW+CAP_A_TV10` / `自适应波动层`
/ 基准键 `恒持基准`。

用法：python strategies/vol_legs/research/specified_strategy/daily/_board2_positions.py
产物：strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json + 同目录 `_vol_board2_picks.md`（指定清单表主策略数据列 + AUTO-DATA 区块）；同时镜像一份纯展示副本到 `data/digest/board2/`（看板只读展示副本，执行仍以 `specified_strategy/` 为准）
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))            # .../research/specified_strategy/daily
_SPEC = os.path.dirname(_HERE)                                # .../research/specified_strategy（唯一执行口径目录）
_RES = os.path.dirname(_SPEC)                                 # .../vol_legs/research
_VL = os.path.dirname(_RES)                                   # .../vol_legs
_LR = os.path.join(_RES, "leg_rank_v2")                       # 同尺引擎 / evaluate_leg 所在目录
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", ".."))  # 仓库根
_CATALOG = os.path.join(_SPEC, "_vol_board2_positions.json")
_PICKS_MD = os.path.join(_SPEC, "_vol_board2_picks.md")
# 纯展示副本目录（与板块1/3/4/5/6 对称）：看板只读这里，执行/板块1 仍读上面的权威目录。
_DISPLAY_DIR = os.path.join(_REPO, "data", "digest", "board2")
_DISPLAY_CATALOG = os.path.join(_DISPLAY_DIR, "_vol_board2_positions.json")
_DISPLAY_PICKS_MD = os.path.join(_DISPLAY_DIR, "_vol_board2_picks.md")
_DISPLAY_NOTE = (
    "> **展示副本（勿在此编辑）**：本目录 `data/digest/board2/` 仅存放板块2 看板的纯展示产物，"
    "由 `strategies/vol_legs/research/specified_strategy/daily/_board2_positions.py` 每次运行时自动覆盖同步。\n"
    "> 权威执行口径与人工维护表在 `strategies/vol_legs/research/specified_strategy/`（本副本源文件）。\n\n"
)
for _p in (_HERE, _LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _leg_rank_v2 as M  # noqa: E402
import _combo as C  # noqa: E402

# 用户指定别名（2026-12-21）：科创50 关层组合 SW+CAP_A_TV10 在板块2 指定表里改名 sw_v2v23_TV10。
# key = (leg, 指定表写法里的完整策略键) -> 别名键。
_ALIAS = {("kc50", "关层组合SW+CAP_A_TV10"): "sw_v2v23_TV10"}
_BH_KEY = "恒持基准"
_VOL_KEY = "自适应波动层"
_CAP_TV = {"CAP_A_TV10": 0.10, "CAP_A_TV15": 0.15, "CAP_A_TV20": 0.20}
_BASES = {"A", "B", "C", "E2_AB", "E3_ABC", "MIN2", "MAX2", "ROT", "SW"}
_SPEC_SINGLE = re.compile(r"^(开层|关层)(v\d+)$")
_SPEC_COMBO = re.compile(r"^(开层|关层)组合(.+)$")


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


def _components(rows, leg):
    """阶段一成分池：配置/观察级，按（留出Δ+选择Δ）/2 降序取前 3（同 evaluate_combo）。"""
    comps = [r for r in rows if r["leg"] == leg and r["tier"] in ("配置", "观察")]
    comps.sort(key=lambda r: ((r["holdout"]["delta_sharpe"] + r["delta_full"]) / 2.0,
                              r["delta_full"]), reverse=True)
    return [r["key"] for r in comps[:3]]


def _combo_base(base_id, names, ctx):
    """按 evaluate_combo §11 口径构造组合底仓（step 之前的目标仓位序列）。"""
    full = ctx["full"]
    tf = ctx["target_full"]
    if not names:
        return None
    a_s = tf[names[0]]
    if base_id == "A":
        return a_s
    if len(names) < 2:
        return None
    b_s = tf[names[1]]
    if base_id == "B":
        return b_s
    if base_id == "E2_AB":
        return (a_s + b_s) / 2.0
    if len(names) >= 3:
        c_s = tf[names[2]]
        if base_id == "C":
            return c_s
        if base_id == "E3_ABC":
            return (a_s + b_s + c_s) / 3.0
    if base_id == "MIN2":
        return pd.Series(np.minimum(a_s, b_s), index=full.index)
    if base_id == "MAX2":
        return pd.Series(np.maximum(a_s, b_s), index=full.index)
    if base_id == "ROT":
        return M.rot_series(names, tf, ctx["exec_full"], full, 252)
    if base_id == "SW":
        px = ctx["px"]
        cm = {k: M.mblock(ctx["use"][k].reindex(px.index), px, 0, ctx["cut"])["expo"]
              for k in names}
        low_k = min(names, key=lambda k: cm[k])
        gate = (full > full.rolling(200, min_periods=200).mean()
                ).astype(float).shift(1).fillna(1.0)
        return (a_s * gate + tf[low_k] * (1.0 - gate)).clip(0.0, 1.0)
    return None


def combo_series(combo, ctx, rows, leg):
    """独立计算人工指定组合候选的执行序列（口径同 evaluate_combo 的三闸候选）。

    `combo` 写法同报告 candidate 字段：`<底仓>+<叠加层>`，如 `MIN2+CAP_A_TV15`、`SW+CAP_A_TV10`。
    """
    full, px = ctx["full"], ctx["px"]
    names = _components(rows, leg)
    if len(names) < 2:
        print(f"[board2_positions] WARN {leg} 无阶段一成分（配置/观察级），跳过组合 {combo}")
        return None
    toks = combo.split("+")
    base_id, ov_toks = toks[0], toks[1:]
    if base_id not in _BASES:
        raise ValueError(f"未知组合底仓 {base_id}（{leg}:{combo}）")
    base_s = _combo_base(base_id, names, ctx)
    if base_s is None:
        print(f"[board2_positions] WARN {leg} 组合 {combo} 底仓不可用（成分数 {len(names)}），跳过")
        return None
    tgt = base_s.reindex(full.index).fillna(0.0)
    for tok in ov_toks:
        if tok in _CAP_TV:
            coeff = M.vol_cap_coeff(full, _CAP_TV[tok])
        elif tok == "XC_A":
            coeff = M.golden_mask(full)
        else:
            raise ValueError(f"未知叠加层 {tok}（{leg}:{combo}）；支持 {'/'.join(_CAP_TV)}、XC_A")
        tgt = tgt * coeff.reindex(full.index).fillna(1.0)
    tgt = tgt.clip(0.0, 1.0)
    return C.lock(C.step(tgt), full).reindex(px.index)


def resolve_spec(leg, spec, ctx_on, ctx_off, rows_on, rows_off):
    """按 picks 表策略写法解析出同尺执行序列。

    返回 (series, ctx, layer, kind, label)；未识别或不适用返回 None。
    layer ∈ {开层, 关层}；kind ∈ {single, combo}。
    供 run() 与绘图脚本 `_plot_curves.py` 共用，保证口径唯一。
    """
    m = _SPEC_SINGLE.match(spec)
    if m:
        layer_s, k = m.group(1), m.group(2)
        ctx = ctx_on if layer_s == "开层" else ctx_off
        series = ctx["use"].get(k)
        if series is None:
            print(f"[board2_positions] WARN {leg} 无单策略 {spec}，跳过")
            return None
        return series, ctx, layer_s, "single", f"{layer_s}最优单体（{k}）"

    m = _SPEC_COMBO.match(spec)
    if m:
        layer_s, short = m.group(1), m.group(2)
        ctx = ctx_on if layer_s == "开层" else ctx_off
        rows = rows_on if layer_s == "开层" else rows_off
        h = combo_series(short, ctx, rows, leg)
        if h is None:
            return None
        return h, ctx, layer_s, "combo", f"{layer_s}最优组合（{short}）"

    # 用户指定组合（2026-12-21）：SW_v10v12 = MA200 上方用开层 v10、下方用开层 v12。
    # 口径与 strategies/vol_legs/research/combo_v10_v12/_combo_v10_v12.py 的 SW 底仓一致：
    # 两成分取开层 target_full（step 前目标），MA200 闸门滞后一期，融合后再过 step + 7 日锁仓。
    # 仅 ndx/spx 进入该组合研究，其余腿不列。
    if spec == "SW_v10v12":
        if leg not in ("ndx", "spx"):
            print(f"[board2_positions] WARN {leg} 不适用 SW_v10v12，跳过")
            return None
        full = ctx_on["full"]
        a_s = ctx_on["target_full"]["v10"]
        b_s = ctx_on["target_full"]["v12"]
        gate = (full > full.rolling(200, min_periods=200).mean()
                ).astype(float).shift(1).fillna(1.0)
        sw = (a_s * gate + b_s * (1.0 - gate)).reindex(full.index).fillna(0.0).clip(0.0, 1.0)
        h_sw = C.lock(C.step(sw), full).reindex(ctx_on["px"].index)
        return h_sw, ctx_on, "开层", "combo", "SW_v10v12（MA200 上方 v10、下方 v12）"

    # 用户指定（2026-12-23）：科创50 Eq_v2v12v23_TV15
    # = 关层 v2/v12/v23 等权均值再叠 TV15% 波动上限，与
    # strategies/vol_legs/research/kc50_v2v12v23_combo/ 关层采纳项 E3_ABC+CAP_A_TV15 同尺同口径。
    if spec == "Eq_v2v12v23_TV15":
        if leg != "kc50":
            print(f"[board2_positions] WARN {leg} 不适用 Eq_v2v12v23_TV15，跳过")
            return None
        full = ctx_off["full"]
        tf = ctx_off["target_full"]
        eq = (tf["v2"] + tf["v12"] + tf["v23"]) / 3.0
        coeff = M.vol_cap_coeff(full, 0.15).reindex(full.index).fillna(1.0)
        tgt = (eq * coeff).reindex(full.index).fillna(0.0).clip(0.0, 1.0)
        h_eq = C.lock(C.step(tgt), full).reindex(ctx_off["px"].index)
        return h_eq, ctx_off, "关层", "combo", "Eq_v2v12v23_TV15（关层 v2/v12/v23 等权 × TV15%）"

    print(f"[board2_positions] WARN {leg} 未识别的策略写法 '{spec}'，跳过")
    return None


def _make_row(series, ctx, layer, kind, label):
    info = {**brief_pos(series, ctx["px"]), **metrics_of(series, ctx)}
    return info, {
        "label": label, "layer": layer, "kind": kind, **info,
    }


def run():
    picks = parse_picks()
    eng = C.Engines()
    legs = {}
    cutoffs = set()
    for leg in M.LEGS:
        rows_on, rows_off = [], []
        ctx_on = M.evaluate_leg(leg, eng, rows_on, layer_on=True)
        ctx_off = M.evaluate_leg(leg, eng, rows_off, layer_on=False)
        d = {}

        # 基准：恒持（买入持有，两口径共用）
        info, row = _make_row(ctx_on["use"]["bh"], ctx_on, "两口径共用", "bench",
                              "恒持基准（满仓买入持有）")
        row["delta_sel"] = 0.0
        row["delta_hold"] = 0.0
        d[_BH_KEY] = row
        if info.get("cutoff"):
            cutoffs.add(info["cutoff"])

        # 自适应波动层（叠加基准，两口径共用）
        info, row = _make_row(ctx_on["vol_layer_px"], ctx_on, "两口径共用", "vol",
                              "自适应波动层（叠加基准）")
        d[_VOL_KEY] = row
        if info.get("cutoff"):
            cutoffs.add(info["cutoff"])

        pk = picks.get(leg)
        specs = ([pk["main"]] + list(pk["aux"])) if pk else []
        # 别名：picks 可能直接写别名键，也可能写完整 `关层组合XXX`；两者都补齐
        for (a_leg, full_spec), alias in _ALIAS.items():
            if a_leg == leg and (alias in specs or full_spec in specs):
                if alias not in specs:
                    specs.append(alias)
                if full_spec not in specs:
                    specs.append(full_spec)

        alias_specs = {alias: full_spec for (a_leg, full_spec), alias in _ALIAS.items()
                       if a_leg == leg}
        for spec in specs:
            if spec in (_BH_KEY, _VOL_KEY) or spec in d:
                continue
            if spec in alias_specs:
                continue  # 由完整策略键处理时同时写入别名键（下面已确保 full_spec 在 specs 中）
            res = resolve_spec(leg, spec, ctx_on, ctx_off, rows_on, rows_off)
            if res is None:
                continue
            series, ctx, layer_s, kind, label = res
            info, row = _make_row(series, ctx, layer_s, kind, label)
            d[spec] = row
            if info.get("cutoff"):
                cutoffs.add(info["cutoff"])
            mc = _SPEC_COMBO.match(spec)
            if mc:
                alias = _ALIAS.get((leg, spec))
                if alias:
                    d[alias] = {**row, "label": f"{alias}（{layer_s} {mc.group(2)}）"}

        legs[leg] = d
        print(f"[board2_positions] {leg}: {len(d)} rows")

    catalog = dict(
        generated=str(date.today()), as_of=(max(cutoffs) if cutoffs else None),
        cutoffs=sorted(cutoffs),
        source_md="strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md", legs=legs,
    )
    os.makedirs(os.path.dirname(_CATALOG), exist_ok=True)
    with io.open(_CATALOG, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    print(f"[board2_positions] -> {_CATALOG}")
    render_md(catalog, picks)
    sync_display()


def sync_display():
    """把权威产物镜像到 `data/digest/board2/`（纯展示副本，看板只读这里；执行仍读 `specified_strategy/`）。"""
    os.makedirs(_DISPLAY_DIR, exist_ok=True)
    shutil.copyfile(_CATALOG, _DISPLAY_CATALOG)
    txt = io.open(_PICKS_MD, encoding="utf-8").read()
    lines = txt.splitlines(keepends=True)
    if lines and lines[0].lstrip().startswith("# "):
        rest = "".join(lines[1:]).lstrip("\r\n")
        txt = lines[0].rstrip("\r\n") + "\n\n" + _DISPLAY_NOTE + rest
    else:
        txt = _DISPLAY_NOTE + txt
    with io.open(_DISPLAY_PICKS_MD, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"[board2_positions] 展示副本 -> {_DISPLAY_DIR}")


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
         f"> 自动生成 {date.today()} · 行情截止 {as_of or '—'} · 数据源 `strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json` · "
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
