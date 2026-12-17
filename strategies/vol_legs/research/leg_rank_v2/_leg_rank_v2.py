# -*- coding: utf-8 -*-
"""按 doc/_pick_rule.md 对七腿候选策略重新研究：统一开自适应波动层 + 70/30 切段三闸。

口径（2026-12-17 冻结，见本报告 §0）：
- 波动层：所有候选在 step 之前叠加 V10 自适应波动层 `clip(hold × adaptive_vol_layer, 0, 1)`；
  双基准 = ①原始满仓买入持有（不叠层）；②同层基准 = 原始基准只叠 V10 波动层（同叠法、同执行层）。
  开层候选须同时跑赢两条，并列报告 ΔSharpe(vs 同层)（选择段 / 三段 / 留出段）；关层只验①。
- 切段：300 根预热后，最早 70% = 选择段（内部等长三段，各约 1/3），最近 30% = 留出段（只用一次）；
  每子段与留出段均须 ≥ 250 根，否则该标的判样本不足（只描述、不参与定级）；段边界留 5 交易日 embargo。
- 三闸：§11 路径 A/B（三段 ΔSharpe + 全样本 + 回撤 + 暴露 + 开层同层 Δ>0）→ 一致性（过半段进 top_m）
  → 换手闸（年均换手 < 50 次/年，tpy 口径）。留出段另验同层 Δ>0 与换手。
- 弱势腿豁免：基准夏普 ≤ 0.05 的腿，暴露下限 20% → 10%；叠波动层的策略再减半（常规 10%、弱势腿 5%）。

产物（本目录）：
- 开层口径（默认）：`_leg_rank_v2.md` + `_leg_rank_v2.jsonl`
- 关层口径（`--off`）：`_leg_rank_v2_off.md` + `_leg_rank_v2_off.jsonl`
重跑：
- 开层：`python strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py`
- 关层：`python strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py --off`
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_VL = os.path.dirname(_RES)
_LR = os.path.join(_RES, "leg_rank")
for _p in (_LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rule  # noqa: E402
import _combo as C  # noqa: E402

OUT_MD = os.path.join(_HERE, "_leg_rank_v2.md")
OUT_JSONL = os.path.join(_HERE, "_leg_rank_v2.jsonl")

# ---------------------------------------------------------------- 冻结超参
SELECT_FRAC = 0.70
N_SEG = 3
EMBARGO = 5
MIN_SEG_BARS = 250
MIN_HOLD_BARS = 250
WEAK_SHARPE_MAX = 0.05       # 弱势腿判据：基准夏普 ≤ 0.05
EXPO_MIN = 0.20
EXPO_WEAK = 0.10
GAIN_MIN = 0.10
MDD_TOL = 0.02
MDD_IMPROVE = 0.05
PATHB_TOL = -0.10
TPY_MAX = 50                 # 闸3：年均换手 < 50 次/年（选择段 + 留出段，tpy 口径）
# 不打折（2026-12-17 用户定）：v12 阈值是沪深300 标定后铺七腿、各腿并非样本内调参，
# v13 参数有独立 walkforward；一律按原始 ΔSharpe 过闸，不作 ×0.8 折价。
# 原闸3「稳健」无判据，已改为换手闸门；rank 方差与样本内调参标记仅作记录。

LEGS = list(rule.LEG_ORDER)
NAMES = C.NAMES
LABELS = {
    "v1": "V1 MA20 穿越（下车）",
    "v2": "V2 BOLL(35,2) 上轨突破",
    "v3": "V3 MACD + BOLL 开口突破",
    "v5": "V5 黄金仓位（风险预算 × 利率闸门）",
    "v7": "V7 每周末定仓（金叉）",
    "v10": "V10 自适应波动层（ER10/20 + 死区）",
    "v12": "V12 八态趋势（许可上限）",
    "v13": "V13 趋势九宫格（回调加仓）",
    "v22": "V22 MACD + KDJ 波段",
    "v23": "V23 BOLL+KDJ+MACD 黄金三角",
    "bh": "买入持有（基准）",
}
# 原报告（关层同尺）★1~★3，仅作对照，不参与本次判定
OLD_TOP = {
    "a500": ["v12", "v2", "v23"],
    "hs300": ["v2", "v12", "v23"],
    "ndx": ["v13", "v12", "v7"],
    "spx": ["v12", "v13", "v7"],
    "kc50": ["v3", "v23", "v2"],
    "hkt": ["v2", "v1", "v3"],
    "gold": ["v5", "v7", "v12"],
}


def keys_for(leg):
    keys = [k for k in C.ENGINE_SPECS if k != "v5"]
    if leg == "gold":
        keys.append("v5")
    return keys + ["bh"]


def seg_edges(n):
    """预热后序列长度 n → 选择段等长三段 + 留出段（带 embargo 缺口）。"""
    a = int(n * SELECT_FRAC)
    cuts = [a * i // N_SEG for i in range(N_SEG + 1)]
    segs = [(cuts[i] + (EMBARGO if i else 0), cuts[i + 1]) for i in range(N_SEG)]
    hold = (a + EMBARGO, n)
    return segs, hold, a


def mblock(h, px, s, e):
    if e - s < 2:
        return None
    return C.metrics(h.iloc[s:e], px.iloc[s:e], locked=True)


def pct(x, digits=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{digits}f}%"


def num(x, digits=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{digits}f}"


def evaluate_leg(leg, eng, rows, layer_on=True):
    full = C.vdata.series_for_leg(leg).dropna().astype("float64")
    px = full.iloc[C.WARMUP:]
    n = len(px)
    segs, hold, cut = seg_edges(n)
    seg_lens = [e - s for s, e in segs]
    hold_len = hold[1] - hold[0]
    sample_ok = min(seg_lens) >= MIN_SEG_BARS and hold_len >= MIN_HOLD_BARS
    sc = C.adaptive_vol_layer(px, leg)

    # 两套仓位：off = 关层（引擎原始信号，不叠波动层）；on = 开层（统一叠 V10 波动层）
    off, on = {}, {}
    for k in keys_for(leg):
        if k == "bh":
            h = pd.Series(1.0, index=px.index)
            off[k] = C.lock(C.step(h), px)
            on[k] = off[k]                      # 基准不叠层（规则 §3 写死）
            continue
        raw = eng.hold(k, leg, px)
        off[k] = C.lock(C.step(raw), px)
        capped = (raw * sc).clip(lower=0.0, upper=1.0)
        on[k] = C.lock(C.step(capped), px)

    use = on if layer_on else off            # 本次判定口径
    bh_on = use["bh"]
    bh_seg = [mblock(bh_on, px, s, e) for s, e in segs]
    bh_sel = mblock(bh_on, px, 0, cut)
    bh_hold = mblock(bh_on, px, hold[0], hold[1])
    # 同层基准：原始满仓买入持有只叠 V10 波动层（与候选同叠法、同执行层）
    h_layer = C.lock(C.step(sc), px)
    lay_seg = [mblock(h_layer, px, s, e) for s, e in segs]
    lay_sel = mblock(h_layer, px, 0, cut)
    lay_hold = mblock(h_layer, px, hold[0], hold[1])
    weak = bh_sel is not None and bh_sel["sharpe"] <= WEAK_SHARPE_MAX
    expo_floor = EXPO_WEAK if weak else EXPO_MIN
    if layer_on:                              # 叠波动层的策略，暴露门槛减半（2026-12-17 用户定）
        expo_floor /= 2.0

    # 每段名次（按该段夏普降序，同分暴露高者优先）—— 名次口径与报告一致
    ranks = {i: {} for i in range(3)}
    for i, (s, e) in enumerate(segs):
        scored = []
        for k in keys_for(leg):
            m = mblock(use[k], px, s, e)
            if m is None:
                continue
            scored.append((k, m["sharpe"], m["expo"]))
        scored.sort(key=lambda t: (-t[1], -t[2]))
        for r, (k, _sh, _ex) in enumerate(scored, 1):
            ranks[i][k] = r
    n_cand = len(keys_for(leg))
    top_m = min(max(2, math.ceil(n_cand / 3.0)), n_cand // 2)
    bottom = n_cand - math.ceil(n_cand / 3.0)

    for k in keys_for(leg):
        h_cur = use[k]
        if k == "bh":
            continue
        m_seg = [mblock(h_cur, px, s, e) for s, e in segs]
        m_sel = mblock(h_cur, px, 0, cut)
        m_ho = mblock(h_cur, px, hold[0], hold[1])
        m_on = mblock(on[k], px, 0, cut)
        m_off = mblock(off[k], px, 0, cut)
        if not (all(x is not None for x in m_seg) and m_sel and m_ho and m_on and m_off
                and all(x is not None for x in bh_seg) and bh_sel and bh_hold):
            continue

        g_raw = [m_seg[i]["sharpe"] - bh_seg[i]["sharpe"] for i in range(3)]
        gf_raw = m_sel["sharpe"] - bh_sel["sharpe"]
        g = g_raw
        gf = gf_raw
        gl_seg = [m_seg[i]["sharpe"] - lay_seg[i]["sharpe"] for i in range(3)]
        gl_sel = m_sel["sharpe"] - lay_sel["sharpe"]
        gl_ho = m_ho["sharpe"] - lay_hold["sharpe"]
        mdd = m_sel["mdd"]
        mdd_b = bh_sel["mdd"]
        mdd_ok = mdd >= mdd_b - MDD_TOL
        mdd_better = mdd - mdd_b > MDD_IMPROVE
        expo = m_sel["expo"]
        expo_ok = expo >= expo_floor - 1e-9
        layer_ok = (not layer_on) or gl_sel > 0
        ok_a = all(x > 0 for x in g) and gf > GAIN_MIN and mdd_ok and expo_ok
        ok_b = (all(x > PATHB_TOL for x in g) and gf > PATHB_TOL and mdd_better and expo_ok)
        gate1 = sample_ok and (ok_a or ok_b) and layer_ok
        if not sample_ok:
            path = ""
        else:
            path = "A+B" if ok_a and ok_b else ("A" if ok_a else ("B" if ok_b else ""))

        rk = [ranks[i].get(k, n_cand) for i in range(3)]
        hit = sum(1 for r in rk if r <= top_m)
        no_bottom = all(r <= bottom for r in rk)
        gate2 = sample_ok and hit >= math.ceil(3 / 2.0) and no_bottom
        rstd = float(np.std(rk))

        # 闸3 换手闸门：选择段与留出段年均换手均须 < TPY_MAX 次
        tpy_sel = m_sel["tpy"]
        turn_ok = tpy_sel < TPY_MAX
        gate3 = sample_ok and turn_ok

        dg = m_ho["sharpe"] - bh_hold["sharpe"]
        dmdd = m_ho["mdd"] - bh_hold["mdd"]
        ho_exp_ok = m_ho["expo"] >= expo_floor - 1e-9
        ho_layer_ok = (not layer_on) or gl_ho > 0
        ho_turn_ok = m_ho["tpy"] < TPY_MAX
        if not sample_ok:
            holdout_ok = False
        elif ok_a:
            holdout_ok = (dg > 0 and dmdd >= -MDD_TOL and ho_exp_ok and ho_layer_ok
                          and ho_turn_ok)
        elif ok_b:
            holdout_ok = (dg > PATHB_TOL and dmdd > MDD_IMPROVE and ho_exp_ok
                          and ho_layer_ok and ho_turn_ok)
        else:
            holdout_ok = False

        if gate1 and gate2 and gate3 and holdout_ok and gf_raw > 0:
            tier = "配置"
        elif gate1 and gate2 and gate3:
            tier = "观察"
        else:
            tier = "不参与"

        rec = dict(
            leg=leg, leg_name=NAMES[leg], key=k, label=LABELS[k],
            old_rank=(OLD_TOP[leg].index(k) + 1) if k in OLD_TOP[leg] else None,
            layer_on=layer_on,
            weak_leg=weak, expo_floor=expo_floor,
            on=dict(ann=m_on["ann"], mdd=m_on["mdd"], sharpe=m_on["sharpe"],
                    expo=m_on["expo"], calmar=m_on["calmar"]),
            off=dict(ann=m_off["ann"], mdd=m_off["mdd"], sharpe=m_off["sharpe"],
                     expo=m_off["expo"], calmar=m_off["calmar"]),
            cur=dict(ann=m_sel["ann"], mdd=m_sel["mdd"], sharpe=m_sel["sharpe"],
                     expo=m_sel["expo"], calmar=m_sel["calmar"]),
            delta_sharpe=g_raw, delta_full=gf_raw, delta_used=gf,
            delta_layer_sharpe=gl_seg, delta_layer_full=gl_sel, layer_ok=layer_ok,
            delta_mdd=mdd - mdd_b, mdd_ok=mdd_ok, mdd_better=mdd_better,
            expo_ok=expo_ok, gate1=gate1, path=path,
            sample_ok=sample_ok, seg_lens=seg_lens, hold_len=hold_len,
            ranks=rk, top_m=top_m, bottom=bottom, hit=hit, no_bottom=no_bottom,
            rank_std=rstd, gate2=gate2,
            tpy_sel=tpy_sel, turn_ok=turn_ok, gate3=gate3,
            holdout=dict(delta_sharpe=dg, delta_mdd=dmdd, expo=m_ho["expo"],
                         sharpe=m_ho["sharpe"], delta_layer_sharpe=gl_ho,
                         layer_ok=ho_layer_ok, tpy=m_ho["tpy"], turn_ok=ho_turn_ok,
                         pass_=holdout_ok),
            tier=tier,
            start=str(px.index[0].date()), end=str(px.index[-1].date()),
            cut=str(px.index[cut].date()),
        )
        rows.append(rec)


def fmt_table(headers, _aligns, lines):
    # 分隔行按表头列数生成，避免硬编码 aligns 首尾缺 | 导致表格渲染成纯文本
    sep = "|" + "|".join("---" for _ in headers) + "|"
    out = ["| " + " | ".join(headers) + " |", sep]
    out.extend("| " + " | ".join(x) + " |" for x in lines)
    return "\n".join(out)


def fail_reason(r):
    """把未过闸的具体原因拼成一句（配置行返回 —）。"""
    if r["tier"] == "配置":
        return "—"
    if not r["sample_ok"]:
        bad = [f"段{i + 1}{ln}<{MIN_SEG_BARS}" for i, ln in enumerate(r["seg_lens"]) if ln < MIN_SEG_BARS]
        if r["hold_len"] < MIN_HOLD_BARS:
            bad.append(f"留出{r['hold_len']}<{MIN_HOLD_BARS}")
        return "样本不足[" + "，".join(bad) + "]"
    seg = r["delta_sharpe"]
    gf = r["delta_full"]
    bits = []
    if not r["gate1"]:
        # 路径 A 未过条件
        fa = []
        bad_a = [f"段{i + 1}Δ{v:.2f}≤0" for i, v in enumerate(seg) if v <= 0]
        if bad_a:
            fa.append("、".join(bad_a))
        if gf <= GAIN_MIN:
            fa.append(f"全样本Δ{gf:.2f}≤{GAIN_MIN}")
        if not r["mdd_ok"]:
            fa.append("回撤恶化>2pp")
        if not r["expo_ok"]:
            fa.append(f"暴露{r['cur']['expo']:.1%}<{r['expo_floor']:.0%}")
        if fa:
            bits.append("路径A[" + "，".join(fa) + "]")
        # 路径 B 未过条件
        fb = []
        bad_b = [f"段{i + 1}Δ{v:.2f}≤{PATHB_TOL}" for i, v in enumerate(seg) if v <= PATHB_TOL]
        if bad_b:
            fb.append("、".join(bad_b))
        if gf <= PATHB_TOL:
            fb.append(f"全样本Δ{gf:.2f}≤{PATHB_TOL}")
        if not r["mdd_better"]:
            fb.append("回撤改善≤5pp")
        if fb:
            bits.append("路径B[" + "，".join(fb) + "]")
        if r["layer_on"] and not r["layer_ok"]:
            bits.append(f"同层Δ{r['delta_layer_full']:.2f}≤0")
        if not bits:
            bits.append("闸1未过")
    if not r["gate2"]:
        g2 = []
        if r["hit"] < 2:
            g2.append(f"一致性{r['hit']}/3<2")
        if not r["no_bottom"]:
            bad_r = [f"段{i + 1}第{rn}名" for i, rn in enumerate(r["ranks"]) if rn > r["bottom"]]
            g2.append("掉后1/3(" + "、".join(bad_r) + ")")
        bits.append("闸2[" + "，".join(g2 or ["未过"]) + "]")
    if not r["gate3"]:
        bits.append(f"闸3[换手{r['tpy_sel']:.0f}次/年≥{TPY_MAX}]")
    if r["gate1"] and r["gate2"] and r["gate3"] and r["tier"] != "配置":
        h = r["holdout"]
        hh = []
        if r["path"] in ("A", "A+B"):
            if h["delta_sharpe"] <= 0:
                hh.append(f"留出Δ{h['delta_sharpe']:.2f}≤0")
            if h["delta_mdd"] < -MDD_TOL:
                hh.append(f"留出回撤恶化{-h['delta_mdd']:.1%}")
        else:
            if h["delta_sharpe"] <= PATHB_TOL:
                hh.append(f"留出Δ{h['delta_sharpe']:.2f}≤{PATHB_TOL}")
            if h["delta_mdd"] <= MDD_IMPROVE:
                hh.append("留出回撤改善≤5pp")
        if h["expo"] < r["expo_floor"] - 1e-9:
            hh.append(f"留出暴露{h['expo']:.1%}<{r['expo_floor']:.0%}")
        if r["layer_on"] and not h["layer_ok"]:
            hh.append(f"留出同层Δ{h['delta_layer_sharpe']:.2f}≤0")
        if not h["turn_ok"]:
            hh.append(f"留出换手{h['tpy']:.0f}次/年≥{TPY_MAX}")
        if r["delta_full"] <= 0:
            hh.append(f"全样本Δ{r['delta_full']:.2f}≤0")
        if not hh:
            hh.append("留出未过")
        bits.append("留出[" + "，".join(hh) + "]")
    return "；".join(bits) if bits else "—"


def build_md(rows, layer_on=True):
    tag = "统一开自适应波动层" if layer_on else "关自适应波动层（对照）"
    L = []
    L.append(f"# 波动资产 · 选规则重研（{tag}）")
    L.append("")
    L.append(f"> 生成 {date.today()} · 脚本 `strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py` · "
             "判定口径 `doc/_pick_rule.md` · 同尺引擎 `leg_rank/_combo.py`。")
    if layer_on:
        L.append("> 与原报告 `leg_rank/_leg_rank_pick_body.md` 的差异：**所有候选统一叠加 V10 自适应波动层后再排名**；"
                 "原报告是关层口径（V10 退化为买入持有）。模拟结果，非投资建议。")
    else:
        L.append("> 本次为**关层口径**（`XALPHA_VOL_LAYER_OFF=1`，不叠加波动层、用引擎原始信号）＋同一套选规则；"
                 "与同目录 `_leg_rank_v2.md`（开层口径）并列对照。模拟结果，非投资建议。")
    L.append("")
    L.append("## 0. 冻结超参（看结果前定好）")
    L.append("")
    L.append(fmt_table(
        ["项", "值", "项", "值"],
        ["|---|---|---|---"],
        [
            ["选择段:留出段", "70:30（预热 300 根后切）", "选择段内三段", "等长三段（各约 1/3）"],
            ["最小样本", f"子段≥{MIN_SEG_BARS} 根、留出段≥{MIN_HOLD_BARS} 根", "段边界 embargo", f"{EMBARGO} 交易日"],
            ["主基准", "原始满仓买入持有（不叠层）", "第二基准", "原始基准只叠 V10 波动层（同层）"],
            ["主口径", "Δ夏普 = 策略 − 原始基准", "并列口径", "Δ同层 = 策略 − 同层基准（开层候选须 >0）"],
            ["暴露下限", (f"开层减半：{EXPO_MIN/2:.0%}（弱势腿 {EXPO_WEAK/2:.0%}）"
                       if layer_on else f"{EXPO_MIN:.0%}（弱势腿 {EXPO_WEAK:.0%}）"),
             "换手闸（闸3）", f"年均换手 < {TPY_MAX} 次/年（选择段 + 留出段）"],
            ["弱势腿判据", f"基准夏普 ≤ {WEAK_SHARPE_MAX}", "路径 A", f"三段>0、全样本>{GAIN_MIN}、MDD 恶化≤{MDD_TOL:.0%}"],
            ["路径 B", f"三段/全样本>{PATHB_TOL}、MDD 改善>{MDD_IMPROVE:.0%}", "一致性", "过半段进 top_m；无后 1/3 段"],
            ["留出段", "只验收一次，不回头调参", "样本不足", "只描述、不参与定级"],
        ]))
    L.append("")
    L.append("> 不打折（2026-12-17 用户定）：所有策略按原始 ΔSharpe 过闸，不设 ×0.8 折价；"
             "rank 方差与样本内调参标记只作记录，闸3 已改为换手闸。")
    if layer_on:
        L.append("> 双基准（2026-12-17 用户定）：原始基准 = 满仓买入持有、不叠层；同层基准 = 原始基准只叠 V10 波动层"
                 "（同叠法、同一 `step`/锁仓执行层）。开层候选闸1 与留出段都要求 `Δ同层 > 0`，只赢波动层本身不算 alpha"
                 " —— V10 与同层基准同构、`Δ同层 = 0`，故不再因波动层贡献获配置。三段与留出段的 `Δ同层` "
                 "见机读产物 `delta_layer_sharpe` / `holdout.delta_layer_sharpe`。")
    else:
        L.append("> 关层口径：策略仓位用引擎原始信号（不乘波动层）；V10 整支规则就是波动层，关层后退化为买入持有、"
                 "与基准同表现，不参与定级。关层只验原始基准，不验同层 Δ。")
    L.append("> 「（豁免）」只表示该腿适用弱势腿规则（暴露门槛 20%→**10%**，不是取消）；"
             "叠波动层的策略暴露门槛**再减半**（常规 10%、弱势腿 5%，2026-12-17 用户定）；"
             "暴露仍低于门槛的策略闸1 判不过。")
    L.append("")

    L.append("## 1. 一页结论 · 按三闸定级")
    L.append("")
    for leg in LEGS:
        sub = [r for r in rows if r["leg"] == leg]
        if not sub:
            continue
        sub.sort(key=lambda r: (0 if r["tier"] == "配置" else 1 if r["tier"] == "观察" else 2,
                                -r["delta_full"]))
        L.append(f"### {NAMES[leg]}（{leg}）")
        L.append("")
        lines = []
        for r in sub:
            old = f"★{r['old_rank']}" if r["old_rank"] else "—"
            mark = "（豁免）" if r["weak_leg"] else ""
            lines.append([
                r["tier"], LABELS[r["key"]], old,
                num(r["delta_full"]),
                num(r["delta_layer_full"]) if layer_on else "—",
                num(r["cur"]["sharpe"]), pct(r["cur"]["mdd"]),
                pct(r["cur"]["expo"]) + mark, f"{r['tpy_sel']:.0f}",
                f"{'Y' if r['gate1'] else 'N'}/{r['path'] or '—'}",
                "Y" if r["gate3"] else "N",
                f"{r['hit']}/3", f"{r['rank_std']:.2f}",
                num(r["holdout"]["delta_sharpe"]),
                ("过" if r["holdout"]["pass_"] else "未过"),
                num(r["on"]["sharpe"]), num(r["off"]["sharpe"]),
                fail_reason(r),
            ])
        L.append(fmt_table(
            ["定级", "策略", "原名次", "Δ夏普", "Δ同层", "当前夏普", "回撤", "暴露", "换手/年", "闸1/路径", "闸3",
             "一致性", "名次σ", "留出Δ", "留出", "开层夏普", "关层夏普", "未过原因"],
            ["|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---"],
            lines))
        L.append("")

    L.append("## 2. 开层 vs 关层：同尺全样本夏普变化")
    L.append("")
    lines = []
    for leg in LEGS:
        sub = [r for r in rows if r["leg"] == leg]
        if not sub:
            continue
        on_best = max(sub, key=lambda r: r["on"]["sharpe"])
        off_best = max(sub, key=lambda r: r["off"]["sharpe"])
        lines.append([
            NAMES[leg], LABELS[on_best["key"]], num(on_best["on"]["sharpe"]),
            LABELS[off_best["key"]], num(off_best["off"]["sharpe"]),
            "是" if on_best["key"] != off_best["key"] else "否",
        ])
    L.append(fmt_table(["标的", "开层最优", "夏普", "关层最优", "夏普", "首位是否变化"],
                       ["|---|---|---:|---|---:|---"], lines))
    L.append("")
    L.append("> 波动层是风控不是 alpha：开层后年化普遍下降，评价看夏普/回撤/暴露，不看年化高低。"
             "首位若变化，说明波动层改变了风险调整后的排序。")
    L.append("")
    L.append("## 3. 口径与维护")
    L.append("")
    if layer_on:
        L.append("1. 仓位层叠法：`叠加仓位 = clip(原始目标仓位 × 波动层系数, 0, 1)`，在 `step`（10pp 幅度阈值）之前完成；"
                 "波动层系数由 `_combo.adaptive_vol_layer(px, leg)` 计算（逐腿两档 TV、ER20 滞回、10pp+5日死区、T+2 生效）。"
                 "与 `_combo` 既有叠加候选 `S1×V10波动层` 同叠法；0/1 仓位下与 `min` 等价，连续仓位下等比缩仓。")
    else:
        L.append("1. 本次为关层口径：策略仓位 = 引擎原始信号（`XALPHA_VOL_LAYER_OFF=1`），不叠加波动层；"
                 "V10 整支规则就是波动层，关层后退化为买入持有，不参与定级。")
    L.append(f"2. 切段：信号用全历史算、统计窗口另截（仓库惯例）；选择段内等长三段（各约 1/3），"
             f"embargo 只在统计段边界剔除，三段 + 留出段之间不重叠；每子段≥{MIN_SEG_BARS} 根、"
             f"留出段≥{MIN_HOLD_BARS} 根，不足则判样本不足、只描述不参与定级。"
             "留出段只在最终定级时用一次，不回头改超参。")
    L.append("3. 三闸独立判定，任一不过即淘汰：`配置` = 闸1（含开层同层 Δ>0）+闸2+闸3（换手<50 次/年）"
             "+留出段全过（含留出同层 Δ>0 与换手）且选择段整体 Δ夏普 > 0；`观察` = 三闸过但留出段未过；"
             "`不参与` = 三闸任一未过或样本不足。闸1、闸2 在计算上互不依赖，定级要求同时通过。")
    sfx = "" if layer_on else "_off"
    L.append(f"4. 机读产物 `_leg_rank_v2{sfx}.jsonl` 的 `tier` / `gate1` / `gate2` / `gate3` / `holdout.pass_` 为判定字段；"
             "`delta_layer_sharpe`（三段）/ `delta_layer_full`（选择段）/ `holdout.delta_layer_sharpe` 为同层基准 Δ夏普，"
             "`tpy_sel` / `holdout.tpy` 为年均换手次数。要引用本次结论请读这些字段，不要硬写策略名。")
    argv = "--off" if not layer_on else ""
    L.append("5. 重跑：任一引擎回测产物更新后执行 "
             f"`python strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py {argv}`。".replace("  ", " "))
    L.append("")
    return "\n".join(L)


def main(layer_on=True):
    eng = C.Engines()                      # 关层加载；叠加在脚本里显式完成
    rows = []
    for leg in LEGS:
        print(f"[leg_rank_v2] {leg} ...", flush=True)
        evaluate_leg(leg, eng, rows, layer_on)
    out_md = OUT_MD if layer_on else OUT_MD.replace(".md", "_off.md")
    out_jsonl = OUT_JSONL if layer_on else OUT_JSONL.replace(".jsonl", "_off.jsonl")
    with io.open(out_md, "w", encoding="utf-8") as f:
        f.write(build_md(rows, layer_on))
    with io.open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    n_conf = sum(1 for r in rows if r["tier"] == "配置")
    print(f"[leg_rank_v2] 记录 {len(rows)} 条，配置 {n_conf} 条 → {out_md}")
    return rows


if __name__ == "__main__":
    main(layer_on=("--off" not in sys.argv))
