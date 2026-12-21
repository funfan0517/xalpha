# -*- coding: utf-8 -*-
"""阶段二组合探究：纳指100(NDX) / 标普500(SPX)，以「开层v10、开层v12」为成分。

依据 doc/_strategy_rule.md 阶段二 §10~§13：
- 用户指定成分（2026-12-21）：两腿均强制以开层 v10、开层 v12 为 A/B 成分，按
  （留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序排 A/B。注意阶段一现行定级里
  v12 在 ndx/spx 均为「不参与」（闸1 未过），本次按用户指令纳入组合探究，
  属 §13「用户指定」口径，仅作研究，不构成上线/看板采纳；任何采纳仍需过闸。
- 固定候选集（2 成分、开层）：底仓 A / B / E2_AB / MIN2 / MAX2 / ROT / SW；
  因两成分本身已含 V10 自适应波动层，按 §11「禁止平方叠层」不再列
  CAP_A / LAYER_A / LAYER_XC_A，只叠加纯择时的 XC_A（金叉掩码）。
  每个底仓 × {无叠加, XC_A} = 14 个候选。
- 闸门与记账全部复用 leg_rank_v2 的同尺实现（_combo.py + _leg_rank_v2.py），
  不重写规则：300 根预热 → 70/30 切段（选择段内等长三段 + 5 日 embargo）→
  10pp 幅度阈值 + 7 日 FIFO 锁仓 → 三闸 + 留出段一次性验收 + 增量检验
  （选择段 Δ ≥ 最佳成分 +0.05，留出段 Δ ≥ 最佳成分）→ 至多采纳 1 项。
- ROT / SW 做 §11 邻域检验（换回看窗口 / 换 MA 是否翻号）。

产物（相对脚本自身，符合 AGENTS.md §8）：
- `_combo_v10_v12.md`：研究报告（口径/候选全集/逐候选闸门/增量/邻域/终局对比）。
- `_combo_v10_v12.jsonl`：机读记录（ledger + candidate + 用户指定成分标注）。
- `charts/_curves_ndx.png`、`charts/_curves_spx.png`：四策略同尺走势图
  （基准 / 波动层叠加基准 / 最优单体 / 最优组合，另叠加两成分曲线）。

重跑：python strategies/vol_legs/research/combo_v10_v12/_combo_v10_v12.py
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)              # .../vol_legs/research
_VL = os.path.dirname(_RES)                # .../vol_legs
_LR = os.path.join(_RES, "leg_rank_v2")    # 同尺引擎与闸门所在目录
for _p in (_LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo as C            # noqa: E402
import _leg_rank_v2 as LR     # noqa: E402

LEGS = ("ndx", "spx")
COMPONENTS = ("v10", "v12")   # 用户指定成分（开层口径）
LAYER_ON = True               # 用户明确「开层」

OUT_MD = os.path.join(_HERE, "_combo_v10_v12.md")
OUT_JSONL = os.path.join(_HERE, "_combo_v10_v12.jsonl")
CHART_DIR = os.path.join(_HERE, "charts")


def _pct(x, d=2):
    return LR.pct(x, d)


def _num(x, d=3):
    return LR.num(x, d)


def _sgn(x, d=3):
    return LR.sgn(x, d)


def _study_rows(rows_real, leg):
    """把 v10/v12 的阶段一记录复制成成分池（tier 置配置以便 evaluate_combo 取用），
    同时保留真实阶段一定级与用户指定标记，供报告与台账追溯。"""
    src = [r for r in rows_real if r["leg"] == leg and r["key"] in COMPONENTS]
    out = []
    for k in COMPONENTS:
        rec = next((r for r in src if r["key"] == k), None)
        if rec is None:
            raise RuntimeError(f"阶段一缺少成分记录：{leg}/{k}")
        c = copy.deepcopy(rec)
        c["real_tier"] = rec["tier"]
        c["user_designated"] = True
        c["tier"] = "配置"   # 仅用于让阶段二把它们纳入成分池；真实定级见 real_tier
        out.append(c)
    return out


def evaluate_combo_ordered(leg, rows, ctx, layer_on=True, order=COMPONENTS):
    """§10~§13 阶段二：成分顺序由用户指定（A=v10、B=v12，不按 Δ 排序）→ 固定候选 → 三闸+留出+增量。"""
    full, px, segs, hold, cut = ctx["full"], ctx["px"], ctx["segs"], ctx["hold"], ctx["cut"]
    weak = ctx["weak"]
    # 用户指定成分顺序：A=v10、B=v12（不按 Δ 排序）
    by_key = {r["key"]: r for r in rows if r["leg"] == leg and r["key"] in order}
    comps = [by_key[k] for k in order if k in by_key]
    ledger = dict(
        record_type="ledger", stage=2, leg=leg, leg_name=LR.NAMES[leg], layer_on=layer_on,
        round=str(date.today()), n_components=len(comps),
        components=[dict(key=r["key"], label=r["label"], tier=r["tier"],
                         delta_full=r["delta_full"],
                         holdout_delta=r["holdout"]["delta_sharpe"], sort_rank=i + 1)
                    for i, r in enumerate(comps)],
        frozen_tv=None, layer_scan=[], candidate_count=0, candidates=[],
        skipped=[], neighborhood={}, adopted=None, adopted_tier=None,
        n_pass_gates=0, qualified=[], final_compare=[],
    )
    if not comps:
        ledger["note"] = "无配置/观察级成分，不启动组合优化"
        ledger["final_compare"] = LR._final_compare(leg, rows, ctx, layer_on)
        return [], ledger

    names = [r["key"] for r in comps]
    has_layer = bool(layer_on)
    base_floor = ctx["expo_floor"]
    bh_full = ctx["exec_full"]["bh"]
    bh_px = bh_full.reindex(px.index)
    bh_seg = [LR.mblock(bh_px, px, s, e) for s, e in segs]
    bh_sel = LR.mblock(bh_px, px, 0, cut)
    bh_hold = LR.mblock(bh_px, px, hold[0], hold[1])
    if not (all(x is not None for x in bh_seg) and bh_sel is not None and bh_hold is not None):
        ledger["note"] = "基准样本不足"
        ledger["final_compare"] = LR._final_compare(leg, rows, ctx, layer_on)
        return [], ledger
    sample_ok = ctx["sample_ok"]

    comp_metrics = {}
    for k in names:
        hpx = ctx["use"][k]
        comp_metrics[k] = dict(
            seg=[LR.mblock(hpx, px, s, e) for s, e in segs],
            sel=LR.mblock(hpx, px, 0, cut), ho=LR.mblock(hpx, px, hold[0], hold[1]),
        )
    best = max(comps, key=lambda r: r["delta_full"])
    best_sel_d = best["delta_full"]
    best_ho_d = best["holdout"]["delta_sharpe"]

    A_s = ctx["target_full"][names[0]]
    bases = [("A", A_s)]
    low_k = None
    if len(names) >= 2:
        B_s = ctx["target_full"][names[1]]
        bases.append(("B", B_s))          # §11 底仓候选：成分 B 本身
        bases.append(("E2_AB", (A_s + B_s) / 2.0))
        if len(names) >= 3:
            C_s = ctx["target_full"][names[2]]
            bases.append(("C", C_s))      # §11 底仓候选：成分 C 本身
            bases.append(("E3_ABC", (A_s + B_s + C_s) / 3.0))
        bases.append(("MIN2", pd.Series(np.minimum(A_s, B_s), index=full.index)))
        bases.append(("MAX2", pd.Series(np.maximum(A_s, B_s), index=full.index)))
        bases.append(("ROT", LR.rot_series(names, ctx["target_full"], ctx["exec_full"], full, 252)))
        low_k = min(names, key=lambda k: comp_metrics[k]["sel"]["expo"])
        if low_k == names[0]:
            ledger["skipped"].append("SW：下方成分（平均暴露最低）即 A，与 A 重合不列")
        else:
            gate = (full > full.rolling(200, min_periods=200).mean()).astype(float).shift(1).fillna(1.0)
            sw = (A_s * gate + ctx["target_full"][low_k] * (1.0 - gate)).clip(0.0, 1.0)
            bases.append(("SW", sw))
    ledger["bases"] = [b[0] for b in bases]
    # 底仓里属于「成分本身」的候选（A/B/C），闸2 名次按已在池内的成分算，不当作新增候选
    base_comp = {"A": names[0]}
    if len(names) >= 2:
        base_comp["B"] = names[1]
    if len(names) >= 3:
        base_comp["C"] = names[2]

    # §5.2 两档 TV 事前扫描（只在选择段，留出段不参与）
    frozen_tv, layer_scale = None, None
    if not has_layer:
        scan_recs, winner = LR.scan_layer(A_s, bh_full, full, px, cut)
        ledger["layer_scan"] = [{k: v for k, v in rr.items() if k != "scale"} for rr in scan_recs]
        if winner is not None:
            layer_scale = winner["scale"]
            frozen_tv = [winner["hi"], winner["lo"]]
            ledger["frozen_tv"] = dict(
                hi=winner["hi"], lo=winner["lo"], allcut=winner["allcut"],
                path=winner["path"], platform_size=winner.get("platform_size", 1),
                delta_full=winner["delta_full"], expo=winner["expo"], tpy=winner["tpy"])
        else:
            ledger["skipped"].append("LAYER_A / LAYER_XC_A：35 对两档扫描全不通过，不进入候选")

    golden = LR.golden_mask(full)
    cap_coeffs = {tv: LR.vol_cap_coeff(full, tv) for tv in LR.CAP_TVS}

    def overlays_for(lyr):
        out = [("", [], None)]
        if lyr:
            out.append(("XC_A", ["XC_A"], [golden]))
            return out
        for tv in LR.CAP_TVS:
            tag = int(round(tv * 100))
            out.append((f"CAP_A_TV{tag}", [f"CAP_A({tag}%)"], [cap_coeffs[tv]]))
        if layer_scale is not None:
            out.append(("LAYER_A", ["LAYER_A"], [layer_scale]))
        out.append(("XC_A", ["XC_A"], [golden]))
        if layer_scale is not None:
            out.append(("LAYER_XC_A", ["LAYER_A", "XC_A"], [layer_scale, golden]))
        for tv in LR.CAP_TVS:
            tag = int(round(tv * 100))
            out.append((f"CAP_A_TV{tag}+XC_A", [f"CAP_A({tag}%)", "XC_A"], [cap_coeffs[tv], golden]))
        return out

    ov_sets = overlays_for(has_layer)
    recs = []
    qualified_series = {}
    for base_id, base_s in bases:
        for ov_id, ov_labels, ov_coeffs in ov_sets:
            tgt = base_s
            if ov_coeffs:
                for coeff in ov_coeffs:
                    tgt = tgt * coeff.reindex(full.index).fillna(1.0)
            tgt = tgt.reindex(full.index).fillna(0.0).clip(0.0, 1.0)
            is_component = (base_id in base_comp and not ov_labels)
            contains_layer = bool(has_layer) or any(
                x.startswith("CAP") or x.startswith("LAYER") for x in ov_labels)
            if has_layer or not contains_layer:
                floor = base_floor
            else:
                floor = LR.EXPO_WEAK_LAYER if weak else LR.EXPO_MIN_LAYER
            ev = LR._eval_target(tgt, full, px, segs, hold, cut,
                              bh_seg, bh_sel, bh_hold, floor, sample_ok)
            if ev is None:
                continue
            m_seg, m_sel, m_ho = ev["m_seg"], ev["m_sel"], ev["m_ho"]
            # 闸2：组合项作为新增候选加入成分池，三段名次按加入后候选数 N 重算
            rk = []
            if is_component:
                for i in range(3):
                    pool = [(k, comp_metrics[k]["seg"][i]["sharpe"],
                             comp_metrics[k]["seg"][i]["expo"]) for k in names]
                    pool.sort(key=lambda x: (-x[1], -x[2]))
                    rk.append(next(j for j, (k, _s, _e) in enumerate(pool, 1)
                                   if k == base_comp[base_id]))
                n_pool = len(names)
            else:
                for i in range(3):
                    pool = [(k, comp_metrics[k]["seg"][i]["sharpe"],
                             comp_metrics[k]["seg"][i]["expo"]) for k in names]
                    pool.append(("__cand__", m_seg[i]["sharpe"], m_seg[i]["expo"]))
                    pool.sort(key=lambda x: (-x[1], -x[2]))
                    rk.append(next(j for j, (k, _s, _e) in enumerate(pool, 1) if k == "__cand__"))
                n_pool = len(names) + 1
            top_m = min(max(2, math.ceil(n_pool / 3.0)), max(1, n_pool // 2))
            bottom = n_pool - math.ceil(n_pool / 3.0)
            hit = sum(1 for r_ in rk if r_ <= top_m)
            bottom_cnt = sum(1 for r_ in rk if r_ > bottom)
            no_bottom = bottom_cnt <= 1
            gate2 = hit >= 2 and no_bottom

            tpy_sel = m_sel["tpy"]
            tpy_ho = m_ho["tpy"]
            gate3 = (tpy_sel < LR.TPY_MAX) and (tpy_ho < LR.TPY_MAX)
            sel_gain = ev["dfull"] - best_sel_d
            ho_gain = ev["dg"] - best_ho_d
            inc_ok = (sel_gain >= LR.INC_SEL - 1e-12) and (ho_gain >= -1e-12)
            gates = ev["gate1"] and gate2 and gate3 and ev["holdout_ok"]
            if gates and inc_ok:
                tier = "采纳"
                qualified_series[base_id if not ov_id else f"{base_id}+{ov_id}"] = ev["h_px"]
            elif gates:
                tier = "观察"
            else:
                tier = "不参与"
            label = base_id if not ov_labels else (base_id + " × " + " × ".join(ov_labels))
            rec = dict(
                record_type="candidate", stage=2, leg=leg, leg_name=LR.NAMES[leg],
                layer_on=layer_on, component_names=names,
                component_tiers=[r["tier"] for r in comps],
                best_component=best["key"], best_component_label=best["label"],
                candidate=base_id if not ov_id else f"{base_id}+{ov_id}",
                base=base_id, overlays=ov_labels, label=label,
                is_component=is_component, contains_vol_layer=contains_layer,
                weak_leg=weak, expo_floor=floor, sample_ok=sample_ok,
                seg_lens=ctx["seg_lens"], hold_len=ctx["hold_len"],
                cur=dict(ann=m_sel["ann"], mdd=m_sel["mdd"], sharpe=m_sel["sharpe"],
                         expo=m_sel["expo"], calmar=m_sel["calmar"], tpy=tpy_sel),
                delta_sharpe=ev["dseg"], delta_full=ev["dfull"],
                adoption_score=(ev["dg"] + ev["dfull"]) / 2.0,   # §13：（留出Δ+选择Δ）/2
                delta_mdd=m_sel["mdd"] - bh_sel["mdd"],
                mdd_ok=ev["mdd_ok"], mdd_better=ev["mdd_better"], expo_ok=ev["expo_ok"],
                gate1=ev["gate1"], path=ev["path"],
                ranks=rk, top_m=top_m, bottom=bottom, hit=hit,
                bottom_cnt=bottom_cnt, no_bottom=no_bottom, gate2=gate2,
                tpy_sel=tpy_sel, turn_ok=tpy_sel < LR.TPY_MAX, gate3=gate3,
                holdout=dict(delta_sharpe=ev["dg"], delta_mdd=ev["dmdd"],
                             mdd=m_ho["mdd"], mdd_bench=bh_hold["mdd"],
                             mdd_ok=ev["ho_mdd_ok"], mdd_better=ev["ho_mdd_better"],
                             expo=m_ho["expo"], sharpe=m_ho["sharpe"],
                             tpy=tpy_ho, turn_ok=ev["ho_turn_ok"],
                             pass_=ev["holdout_ok"]),
                incremental=dict(sel_gain=sel_gain, hold_gain=ho_gain, pass_=inc_ok,
                                 best_sel=best_sel_d, best_hold=best_ho_d),
                gates=dict(g1=ev["gate1"], g2=gate2, g3=gate3,
                           holdout=ev["holdout_ok"], incremental=inc_ok),
                tier=tier, selected=False, demoted=False,
                frozen_tv=frozen_tv,
                start=str(px.index[0].date()), end=str(px.index[-1].date()),
                cut=str(px.index[cut].date()),
            )
            recs.append(rec)

    # §13 多个组合项同时达标：按（留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序排列，
    # 列出全部达标项；默认采纳排第 1 的组合项，每标的只采纳 1 个。
    qualified = [c for c in recs if c["tier"] == "采纳"]
    qualified.sort(key=lambda c: (c["adoption_score"], c["holdout"]["delta_sharpe"],
                                  c["delta_full"], -c["cur"]["tpy"]), reverse=True)
    ledger["qualified"] = [
        dict(adoption_rank=i + 1, candidate=c["candidate"], label=c["label"],
             delta_full=c["delta_full"], holdout_delta=c["holdout"]["delta_sharpe"],
             delta_sum=c["adoption_score"],
             sel_gain=c["incremental"]["sel_gain"],
             hold_gain=c["incremental"]["hold_gain"],
             tpy=c["cur"]["tpy"], expo=c["cur"]["expo"],
             gate1=c["gate1"], path=c["path"],
             selected=(i == 0))
        for i, c in enumerate(qualified)
    ]
    for i, c in enumerate(qualified):
        c["adoption_rank"] = i + 1
        if i > 0:
            c["tier"] = "观察"
            c["demoted"] = True
    for c in recs:
        if c["tier"] == "采纳":
            c["selected"] = True
        else:
            c["selected"] = False
            c.setdefault("adoption_rank", None)

    # §11 轮动/切换类候选邻域检验：换一个回看窗口是否翻号
    def _quick(tgt):
        ev = LR._eval_target(tgt, full, px, segs, hold, cut,
                          bh_seg, bh_sel, bh_hold, base_floor, sample_ok)
        if ev is None:
            return None
        return dict(
            delta_full=ev["dfull"], hold_delta=ev["dg"],
            gate1=ev["gate1"],
            gate3=bool(ev["m_sel"]["tpy"] < LR.TPY_MAX and ev["m_ho"]["tpy"] < LR.TPY_MAX),
            holdout_pass=ev["holdout_ok"],
            inc_pass=bool(ev["dfull"] - best_sel_d >= LR.INC_SEL - 1e-12
                          and ev["dg"] - best_ho_d >= -1e-12),
        )

    nb = {}
    if any(b[0] == "ROT" for b in bases):
        nb["ROT"] = []
        for look in (126, 189, 252, 315, 378):
            q = _quick(LR.rot_series(names, ctx["target_full"], ctx["exec_full"], full, look))
            if q:
                nb["ROT"].append(dict(look=look, **q))
    if any(b[0] == "SW" for b in bases) and len(names) >= 2:
        nb["SW"] = []
        for ma in (150, 180, 200, 220, 250):
            gate = (full > full.rolling(ma, min_periods=ma).mean()).astype(float).shift(1).fillna(1.0)
            sw = (A_s * gate + ctx["target_full"][low_k] * (1.0 - gate)).clip(0.0, 1.0)
            q = _quick(sw)
            if q:
                nb["SW"].append(dict(ma=ma, **q))

    ledger["neighborhood"] = nb
    ledger["candidate_count"] = len(recs)
    ledger["candidates"] = [c["candidate"] for c in recs]
    ledger["n_pass_gates"] = sum(
        1 for c in recs if c["gate1"] and c["gate2"] and c["gate3"] and c["holdout"]["pass_"])
    adopted_rec = qualified[0] if qualified else None
    ledger["adopted"] = adopted_rec["candidate"] if adopted_rec else None
    ledger["adopted_tier"] = "采纳" if ledger["adopted"] else "沿用阶段一成分"
    ledger["final_compare"] = LR._final_compare(
        leg, rows, ctx, layer_on, adopted_rec,
        qualified_series.get(adopted_rec["candidate"]) if adopted_rec else None)
    return recs, ledger


def _curves_png(leg, ctx, ledger, cut):
    """四策略同尺走势图（§14.3 口径），另叠加两成分曲线，起点归 1。"""
    plt = C._plt()
    px = ctx["px"]
    curves = {
        "买入持有基准": ctx["use"]["bh"],
        "自适应波动层(叠加基准)": ctx["vol_layer_px"],
        "开层v10": ctx["use"]["v10"],
        "开层v12": ctx["use"]["v12"],
    }
    adopted = ledger.get("adopted")
    combo = ctx.get("final_curves", {}).get("最优组合策略")
    curves["最优组合策略" if adopted else "最优单体(无组合采纳)"] = combo
    colors = ["#7b52ab", "#5b6b7a", "#2b7bba", "#d98c00", "#c0392b", "#1f7a5a"]
    styles = ["-", "-", "-", "-", "-", "--"]

    fig, ax = plt.subplots(figsize=(12, 6.4))
    for i, (name, h) in enumerate(curves.items()):
        if h is None:
            continue
        nav = C.nav_series(h, px)
        nav = (nav / nav.iloc[0]).clip(lower=1e-6)
        ax.plot(nav.index, nav.values, lw=1.4, color=colors[i % len(colors)],
                ls=styles[i % len(styles)], label=name, alpha=0.95)
    last = {n: float(pd.Series(h).reindex(px.index).ffill().iloc[-1])
            for n, h in curves.items() if h is not None}
    labels = [f"{n}（今日 {last[n]:.0%}）" if n in last else n for n in curves]
    ax.legend(labels, loc="upper left", fontsize=9, frameon=True)
    ax.set_title(f"{LR.NAMES[leg]}（{C.CODES[leg]}）阶段二组合探究 · 四策略同尺走势 · "
                 f"数据截止 {cut}")
    ax.set_ylabel("净值（起点归 1）")
    ax.grid(alpha=0.25)
    ax.text(0.01, 0.02,
            "7 日 FIFO 锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基；起点归 1；"
            "模拟结果非投资建议。两成分均为开层（含 V10 自适应波动层）。",
            transform=ax.transAxes, fontsize=8, color="#555555")
    fig.autofmt_xdate()
    fig.tight_layout()
    path = os.path.join(CHART_DIR, f"_curves_{leg}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _gate_flag(v):
    return "过" if v else "—"


def _cand_table(recs):
    hdr = ["候选", "选择年化", "选择回撤", "选择夏普", "闸1/路径", "闸2", "闸3", "留出",
           "增量", "选择Δ", "留出Δ", "均值(选+留)/2", "年均调仓", "暴露", "定级"]
    lines = []
    # 按 §13 排序口径（（选择Δ + 留出Δ）/2）降序展示
    for r in sorted(recs, key=lambda x: (x["delta_full"] + x["holdout"]["delta_sharpe"]) / 2.0,
                    reverse=True):
        g = r["gates"]
        lines.append([
            r["candidate"],
            _pct(r["cur"]["ann"]), _pct(r["cur"]["mdd"]), _num(r["cur"]["sharpe"]),
            f"{_gate_flag(g['g1'])}/{r['path'] or '—'}",
            _gate_flag(g["g2"]), _gate_flag(g["g3"]),
            _gate_flag(g["holdout"]), _gate_flag(g["incremental"]),
            _sgn(r["delta_full"]), _sgn(r["holdout"]["delta_sharpe"]),
            _sgn((r["delta_full"] + r["holdout"]["delta_sharpe"]) / 2.0),
            _num(r["cur"]["tpy"], 1), _pct(r["cur"]["expo"], 1),
            r["tier"],
        ])
    return LR.fmt_table(hdr, None, lines)


def _qual_table(ledger):
    hdr = ["排名", "候选", "选择Δ", "留出Δ", "(留出+选择)/2", "增量(选择/留出)",
           "年均调仓", "暴露", "采纳"]
    lines = []
    for q in ledger.get("qualified", []):
        lines.append([
            str(q["adoption_rank"]), q["candidate"],
            _sgn(q["delta_full"]), _sgn(q["holdout_delta"]), _sgn(q["delta_sum"]),
            f"{_sgn(q['sel_gain'])}/{_sgn(q['hold_gain'])}",
            _num(q["tpy"], 1), _pct(q["expo"], 1),
            "✓ 采纳" if q["selected"] else "观察（降级）",
        ])
    return LR.fmt_table(hdr, None, lines) if lines else "无全达标组合项。"


def _final_table(final_rows):
    hdr = ["角色", "策略", "年化", "MDD", "夏普", "Calmar", "暴露", "年均调仓", "选择Δ", "留出Δ"]
    lines = []
    for r in final_rows:
        lines.append([
            r["role"], r["name"], _pct(r["ann"]), _pct(r["mdd"]), _num(r["sharpe"]),
            _num(r["calmar"]), _pct(r["expo"], 1), _num(r["tpy"], 1),
            _sgn(r["delta_sel"]), _sgn(r["delta_hold"]),
        ])
    return LR.fmt_table(hdr, None, lines)


def _leg_section(leg, recs, ledger, ctx, rows_real, study_rows, chart_path):
    cut = str(ctx["px"].index[-1].date())
    chart_rel = os.path.relpath(chart_path, _HERE).replace("\\", "/")
    comps = ledger["components"]
    real = {r["key"]: r for r in rows_real if r["leg"] == leg and r["key"] in COMPONENTS}
    L = []
    L.append(f"### {leg.upper()} · {LR.NAMES[leg]}（{C.CODES[leg]}）")
    L.append("")
    L.append(f"- 数据截止：**{cut}**（同尺引擎来自 `data/market` 指数缓存；"
             f"{len(ctx['full'])} 根日线，预热 300 根后统计。）")
    L.append("- 成分（用户指定，开层口径）："
             + "；".join(
                 f"**{c['key']}**（{c['label']}）= A" if i == 0 else f"**{c['key']}** = B"
                 for i, c in enumerate(comps)))
    L.append("- 阶段一真实定级（仅作披露，本次按用户指令纳入探究）："
             + "；".join(
                 f"{k} = {real[k]['tier']}（选择Δ {_sgn(real[k]['delta_full'])}，"
                 f"留出Δ {_sgn(real[k]['holdout']['delta_sharpe'])}，"
                 f"路径 {real[k]['path'] or '—'}）"
                 for k in COMPONENTS))
    L.append(f"- 候选数：{ledger['candidate_count']}（底仓 {len(ledger['bases'])} × 叠加 {len(ledger.get('overlay_sets', ['无', 'XC_A']))}）；"
             f"过三闸+留出 {ledger['n_pass_gates']} 项；"
             f"最终采纳：**{ledger['adopted'] or '无（沿用阶段一成分）'}**。")
    L.append("")
    L.append("#### 2.1 候选逐项判定（三闸 + 留出 + 增量）")
    L.append("")
    L.append(_cand_table(recs))
    L.append("")
    L.append("#### 2.2 达标组合排名（（留出Δ+选择Δ）/2 降序，每标的至多采纳 1 项）")
    L.append("")
    L.append(_qual_table(ledger))
    L.append("")
    L.append("#### 2.3 邻域检验（ROT / SW，换窗口是否翻号）")
    L.append("")
    nb = ledger.get("neighborhood", {})
    if not nb:
        L.append("本次无 ROT / SW 候选（底仓集合未含轮动/切换类）。")
    else:
        for name, rows in nb.items():
            L.append(f"- **{name}**：")
            for q in rows:
                key = "look" if "look" in q else "ma"
                L.append(f"  - {key}={q[key]}：闸1={_gate_flag(q['gate1'])}，"
                         f"闸3={_gate_flag(q['gate3'])}，留出={_gate_flag(q['holdout_pass'])}，"
                         f"增量={_gate_flag(q['inc_pass'])}，"
                         f"选择Δ={_sgn(q['delta_full'])}，留出Δ={_sgn(q['hold_delta'])}")
    L.append("")
    L.append("#### 2.4 终局对比（基准 / 波动层 / 最优单体 / 最优组合，全样本同尺）")
    L.append("")
    L.append(_final_table(ledger.get("final_compare", [])))
    L.append("")
    L.append("> 注：此处「最优单体」是用户指定成分对（v10 / v12）内按选择段 Δ 取较优者，"
             "并非阶段一全候选池的定级结论；v12 在两腿的真实定级均为「不参与」，"
             "仅因本次用户指定才进入对照。")
    L.append("")
    L.append("#### 2.5 四策略同尺走势图")
    L.append("")
    L.append(f"![]({chart_rel})")
    L.append("")
    return "\n".join(L)


def build_report(results):
    today = str(date.today())
    cutoffs = sorted({r["cut"] for r in results})
    L = [
        "# 阶段二组合探究：纳指100 / 标普500 × 开层v10 + 开层v12",
        "",
        f"- 生成日期：{today}；数据截止：{', '.join(cutoffs)}（两腿同为最新已收盘交易日）。",
        "- 规则依据：`doc/_strategy_rule.md` 阶段二 §10~§13；闸门/记账复用 "
        "`strategies/vol_legs/research/leg_rank_v2/` 同尺实现（`_combo.py` + `_leg_rank_v2.py`）。",
        "- 来源行情：`data/market` 指数日线缓存（`series_for_leg`），300 根预热后统计。",
        "",
        "## 0. 口径与重要声明",
        "",
        "1. **成分由用户指定**：两腿均强制以「开层 v10 + 开层 v12」为 A/B 成分，"
        "按（留出Δ+选择Δ）/2 降序排 A/B。这与规则 §10「成分取配置/观察级」不同："
        "阶段一现行定级中 v12 在 ndx/spx 均为「不参与」（闸1 未过），"
        "本次纳入是 §13「用户指定项」的研究口径，**不构成上线/看板采纳**；"
        "任何采纳仍需按 §9 授权纪律另行确认。",
        "2. **禁止平方叠层（§11）**：两成分本身已含 V10 自适应波动层，"
        "故不列 CAP_A / LAYER_A / LAYER_XC_A；仅叠加纯择时的 XC_A（MA50/200 金叉掩码，无波动缩放）。",
        "3. **固定候选集，不做网格**：A / B / E2_AB / MIN2 / MAX2 / ROT / SW，"
        "各 × {无叠加, XC_A}；若最低暴露成分恰为 A，SW 与 A 重合按 §11 不列。"
        "叠加在 10pp 阈值前完成，与成分共用 7 日 FIFO 锁仓。",
        "4. **同尺记账**：`h[t]×ret[t] + (1−h[t])×1.40%^(1/252) − 1`，"
        "10pp 幅度阈值 + 7 日 FIFO 锁仓（正常路径零赎回费）；选择段三段 + 留出段一次性验收。",
        "5. **增量检验（§12.5）**：选择段 ΔSharpe ≥ 最佳成分 +0.05 且留出段 ΔSharpe ≥ 最佳成分，"
        "组合须证明优于最佳成分才替换；每标的至多采纳 1 项。",
        "6. **换手闸（§12.3）**：选择段与留出段年均调仓均须 < 50 次/年；"
        "ROT / SW 另做回看窗口邻域检验（§11）。",
        "",
        "## 1. 冻结超参（与 leg_rank_v2 一致，看结果前定好）",
        "",
        LR.fmt_table(
            ["项", "冻结值", "项", "冻结值"],
            None,
            [
                ["预热", "300 根", "选择段:留出段", "70:30"],
                ["选择段子段", "3（等长）", "embargo", "5 交易日"],
                ["最小样本", "子段/留出各 ≥250 根", "路径阈值", "A: 三段>−0.2 且≥2 段>0；B: ≥2 段>−0.1"],
                ["暴露下限", "开层叠波动层 5%（弱势 1%）", "MDD", "A: 恶化≤2pp；B: 压缩≥1/2"],
                ["闸3 换手", "<50 次/年（选择+留出）", "增量", "选择 Δ≥最佳成分+0.05，留出 Δ≥最佳成分"],
                ["金叉掩码", "MA50/MA200，滞后一期，纯 0/1", "切点", "主 70/30，邻域 60/40、80/20（仅 ROT/SW）"],
            ],
        ),
        "",
        "## 2. 逐标的阶段二结果",
        "",
    ]
    for r in results:
        L.append(_leg_section(r["leg"], r["recs"], r["ledger"], r["ctx"],
                              r["rows_real"], r["study_rows"], r["chart"]))
        L.append("")
    L += [
        "## 3. 结论与边界",
        "",
    ]
    for r in results:
        ledger = r["ledger"]
        if ledger["adopted"]:
            q = next((x for x in ledger["qualified"] if x["selected"]), None)
            extra = (f"（选择Δ {_sgn(q['delta_full'])}、留出Δ {_sgn(q['holdout_delta'])}、"
                     f"增量 {_sgn(q['sel_gain'])}/{_sgn(q['hold_gain'])}）") if q else ""
            L.append(f"- **{r['leg'].upper()}**：组合项 **{ledger['adopted']}** 全达标，"
                     f"为排名第一的采纳候选{extra}；按 §13 默认采纳 1 项，"
                     f"但用户指定成分本身属研究口径，是否替换单策略仍须显式授权。")
        else:
            L.append(f"- **{r['leg'].upper()}**：无组合项同时通过三闸 + 留出 + 增量检验，"
                     f"沿用阶段一成分（开层 v10 / v12 中较优者）。")
    L += [
        "",
        "- 组合只复用已选成分的仓位序列，不引入新参数/新因子/新数据源（§10）。",
        "- 标的相关性、账户总杠杆与同时持仓数量上限不在本规则内（§16.5）。",
        "- 样本截止 2026-12-17；数据未刷新到当前交易日时，结论以缓存最新已收盘 bar 为准。",
        "",
    ]
    return "\n".join(L)


def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    eng = C.Engines()   # 统一关闭各引擎自带波动层，开层由 evaluate_leg 显式叠加
    results, json_rows = [], []
    for leg in LEGS:
        rows_real = []
        ctx = LR.evaluate_leg(leg, eng, rows_real, layer_on=LAYER_ON)
        study_rows = _study_rows(rows_real, leg)
        recs, ledger = evaluate_combo_ordered(leg, study_rows, ctx, layer_on=LAYER_ON,
                                              order=COMPONENTS)
        # 补全用户指定/真实定级标注，便于台账追溯
        ledger["study"] = "combo_v10_v12"
        ledger["user_designated_components"] = list(COMPONENTS)
        ledger["user_designation_note"] = (
            "用户指定以开层v10、开层v12为成分；阶段一真实定级 v12 在 ndx/spx 均为不参与，"
            "本次仅作组合探究，不构成上线/看板采纳。")
        ledger["component_real_tiers"] = {
            r["key"]: dict(tier=r["real_tier"], delta_full=r["delta_full"],
                           holdout_delta=r["holdout"]["delta_sharpe"], path=r["path"])
            for r in study_rows}
        ledger["overlay_sets"] = ["无", "XC_A"]   # 开层禁止平方叠层
        for r in recs:
            r["user_designated_components"] = list(COMPONENTS)
            r["component_real_tiers"] = ledger["component_real_tiers"]
        chart = _curves_png(leg, ctx, ledger, str(ctx["px"].index[-1].date()))
        results.append(dict(leg=leg, recs=recs, ledger=ledger, ctx=ctx,
                            rows_real=rows_real, study_rows=study_rows, chart=chart,
                            cut=str(ctx["px"].index[-1].date())))
        # 阶段一真实定级（成分）
        for r in study_rows:
            json_rows.append(dict(record_type="phase1_component", leg=leg,
                                  key=r["key"], real_tier=r["real_tier"],
                                  user_designated=True, delta_full=r["delta_full"],
                                  holdout_delta=r["holdout"]["delta_sharpe"],
                                  path=r["path"]))
        json_rows.append(ledger)
        json_rows.extend(recs)
        print(f"[{leg}] 候选 {ledger['candidate_count']} · 过闸 {ledger['n_pass_gates']} · "
              f"采纳 {ledger['adopted'] or '无'}")
        for q in ledger.get("qualified", []):
            print(f"    #{q['adoption_rank']} {q['candidate']} score={q['delta_sum']:+.4f} "
                  f"inc={q['sel_gain']:+.4f}/{q['hold_gain']:+.4f} "
                  f"tpy={q['tpy']:.1f} {'SELECTED' if q['selected'] else ''}")
        print(f"    图：{chart}")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(build_report(results))
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in json_rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"报告：{OUT_MD}")
    print(f"台账：{OUT_JSONL}")


if __name__ == "__main__":
    main()
