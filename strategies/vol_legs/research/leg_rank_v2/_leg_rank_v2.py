# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md 对七腿候选策略重新研究（阶段一选取 + 阶段二组合优化）。

口径（2026-12-17 冻结，见本报告 §0）：
- 波动层：所有候选在 step 之前叠加 V10 自适应波动层 `clip(hold × adaptive_vol_layer, 0, 1)`；
  基准 = 原始满仓买入持有（不叠层），开层/关层候选均只与该单基准比较。
- 切段：300 根预热后，最早 70% = 选择段（内部等长三段，各约 1/3），最近 30% = 留出段（只用一次）；
  每子段与留出段均须 ≥ 250 根，否则该标的判样本不足（只描述、不参与定级）；段边界留 5 交易日 embargo。
  信号用全历史计算后再对齐统计窗口（避免窗口起点丢状态）；执行层（10pp 阈值 + 7 日 FIFO 锁仓）在全历史上跑完后切统计窗口。
- 阶段一三闸：§8 路径 A（三段 Δ>−0.2 且至少两段>0、整体 Δ>0、MDD 恶化≤2pp）/ 路径 B（三段 Δ>−0.2
  且至少两段>−0.1、整体 Δ>−0.1、ΔMDD≥0.5×|基准 MDD|）+ 暴露 → 闸2 一致性（≥2 段进 top_m，
  至多 1 段进后 1/3）→ 闸3 换手闸（年均换手 < 50 次/年，tpy 口径）。
  留出段口径与闸1一致（含留出段整体 Δ>−0.1）。暴露下限：常规 10%、弱势 5%；叠波动层再减半（5%、1%）。
- 阶段二（§10~§13）：成分池取阶段一「配置」/「观察」级，按（留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序取前 3（A/B/C，
  0 个不启动；底仓候选含每个成分本身 A/B/C 按实际成分数取用，再加 E2_AB/E3_ABC/MIN2/MAX2/ROT/SW）× 允许的叠加层组合
  （CAP_A(TV) 三档、LAYER_A、XC_A、LAYER_XC_A 及 CAP_A×XC_A），叠加层与底仓在 10pp 阈值前完成并统一执行；
  逐候选过三闸 + 留出 + 增量检验（选择段 Δ ≥ 最佳成分 + 0.05 且留出段 Δ ≥ 最佳成分），每标的至多采纳 1 项；
  多个组合项同时达标时按（留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序列出全部达标项，默认采纳排第 1 项。
  LAYER_A 两档 TV (hi,lo) 用 §5.2 的 35 对网格在选择段内事前扫描冻结（内部分切 70/30，另验 60/40、80/20）。
- 弱势腿豁免：基准夏普 ≤ 0.05 的腿，暴露下限 20% → 10%；叠波动层的策略再减半（常规 10%、弱势腿 5%）。

产物（按口径分子目录，脚本入口留本目录根）：
- `layer_on/`：开层口径（默认）`_leg_rank_v2.md` + `_leg_rank_v2.jsonl` + `_leg_rank_v2_combo.jsonl`
  + `_daily_report.md` / `_daily_report.json` + `charts/`（每标的四策略同尺图 + 七腿总图）。
- `layer_off/`：关层口径（`--off`）`_leg_rank_v2_off.*` + `_daily_report_off.*` + `charts/`（均带 `_off` 后缀）。
- `comparison/`：开/关层对照脚本 `_compare_on_off.py` 与 `charts/_compare_{leg}.png`。
  注：阶段一记录在 `.jsonl`；阶段二候选与台账记录在 `_combo.jsonl`；图路径在报告里相对本口径目录写成 `charts/xxx`。
重跑：
- 开层：`python strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py`
- 关层：`python strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py --off`
- 对照：`python strategies/vol_legs/research/leg_rank_v2/comparison/_compare_on_off.py [leg ...]`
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
# 同尺引擎 `_combo.py` / Holds 桥 `_holds.py` 已随旧 `leg_rank/` 目录删除迁入本目录
# （2026-12-20 用户要求），故与 `_HERE` 同路径；`rule` 仍在 vol_legs 根。
_LR = _HERE
for _p in (_LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rule  # noqa: E402
import _combo as C  # noqa: E402

_LAYER_ON = os.path.join(_HERE, "layer_on")
_LAYER_OFF = os.path.join(_HERE, "layer_off")


def _out_paths(layer_on=True):
    """开层/关层各自独立的产物目录；文件名保留 _off 后缀便于与外部引用对齐。"""
    d = _LAYER_ON if layer_on else _LAYER_OFF
    cdir = os.path.join(d, "charts")
    sfx = "" if layer_on else "_off"
    return dict(
        md=os.path.join(d, "_leg_rank_v2" + sfx + ".md"),
        jsonl=os.path.join(d, "_leg_rank_v2" + sfx + ".jsonl"),
        daily_md=os.path.join(d, "_daily_report" + sfx + ".md"),
        daily_json=os.path.join(d, "_daily_report" + sfx + ".json"),
        chart_dir=cdir,
    )


OUT_MD = _out_paths(True)["md"]
OUT_JSONL = _out_paths(True)["jsonl"]
OUT_DAILY_MD = _out_paths(True)["daily_md"]
OUT_DAILY_JSON = _out_paths(True)["daily_json"]
CHART_DIR = os.path.join(_LAYER_ON, "charts")   # 阶段三所有 PNG 统一落此目录（§14.3）

# ---------------------------------------------------------------- 冻结超参
SELECT_FRAC = 0.70
N_SEG = 3
EMBARGO = 5
MIN_SEG_BARS = 250
MIN_HOLD_BARS = 250
WEAK_SHARPE_MAX = 0.05       # 弱势腿判据：基准夏普 ≤ 0.05
EXPO_MIN = 0.10              # 常规暴露下限
EXPO_WEAK = 0.05             # 弱势腿暴露下限
EXPO_MIN_LAYER = 0.05        # 叠波动层再减半：常规 5%
EXPO_WEAK_LAYER = 0.01       # 叠波动层再减半：弱势腿 1%
GAIN_MIN = 0.0               # 路径 A：选择段整体 ΔSharpe > 0
MDD_TOL = 0.02               # 路径 A：MDD 恶化 ≤2pp
MDD_HALF = 0.5               # 路径 B：ΔMDD ≥ 0.5 × |MDD(基准)|
SEG_TOL = -0.20              # 路径 A/B：三段 ΔSharpe 均 > -0.2
PATHB_TOL = -0.10            # 路径 A：至少两段 >0；路径 B：至少两段 >-0.1 且整体 >-0.1
TPY_MAX = 50                 # 闸3：年均换手 < 50 次/年（选择段 + 留出段，tpy 口径）
# §12.5 组合增量检验
INC_SEL = 0.05               # 选择段 ΔSharpe(组合) ≥ ΔSharpe(最佳成分) + 0.05
# §5.2 自适应波动层（LAYER_A 叠加候选）两档 TV 事前扫描
ER_N, ER_HI, ER_LO = 20, 0.40, 0.30
VOL_WIN = 20
LAYER_DEAD, LAYER_GAP = 0.10, 5
HI_GRID = [i / 100.0 for i in range(0, 41, 5)]       # 0~40%，9 档
LO_GRID = [0.0, 0.05, 0.10, 0.15, 0.20]              # 5 档，约束 lo ≤ hi → 35 对
SCAN_EXPO_MIN = 0.20          # §5.2.4 两档扫描暴露门槛固定 ≥20%（不减半）
# §5.3 金叉掩码 / §5.1 波动上限
XC_FAST, XC_SLOW = 50, 200
CAP_TVS = (0.10, 0.15, 0.20)
CAP_DEAD, CAP_GAP = 0.05, 5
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


def sgn(x, digits=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{digits}f}"


def evaluate_leg(leg, eng, rows, layer_on=True):
    full = C.vdata.series_for_leg(leg).dropna().astype("float64")
    px = full.iloc[C.WARMUP:]
    n = len(px)
    segs, hold, cut = seg_edges(n)
    seg_lens = [e - s for s, e in segs]
    hold_len = hold[1] - hold[0]
    sample_ok = min(seg_lens) >= MIN_SEG_BARS and hold_len >= MIN_HOLD_BARS
    sc_full = C.adaptive_vol_layer(full, leg)
    vol_layer_px = C.lock(C.step(sc_full.clip(lower=0.0, upper=1.0)), full).reindex(px.index)

    # 信号用全历史算、执行层也在全历史上跑，再切到统计窗口（规则 §2「避免窗口起点丢失状态」）。
    # 两套仓位：off = 关层（引擎原始信号，不叠波动层）；on = 开层（统一叠 V10 波动层）；
    # target_full 保存「当前判定口径下 step 之前的目标仓位」，供阶段二组合融合/叠加使用。
    off, on, target_full, exec_full = {}, {}, {}, {}
    raw_bh = pd.Series(1.0, index=full.index)
    bh_full = C.lock(C.step(raw_bh), full)
    off["bh"] = bh_full.reindex(px.index)
    on["bh"] = off["bh"]                      # 基准不叠层（规则 §3 写死）
    target_full["bh"] = raw_bh
    exec_full["bh"] = bh_full
    for k in keys_for(leg):
        if k == "bh":
            continue
        r_full = eng.hold(k, leg, full)
        r_full = r_full.reindex(full.index).fillna(0.0).astype("float64").clip(0.0, 1.0)
        off_full = C.lock(C.step(r_full), full)
        off[k] = off_full.reindex(px.index)
        capped = (r_full * sc_full).clip(lower=0.0, upper=1.0).reindex(full.index).fillna(0.0)
        on_full = C.lock(C.step(capped), full)
        on[k] = on_full.reindex(px.index)
        target_full[k] = capped if layer_on else r_full
        exec_full[k] = on_full if layer_on else off_full

    use = on if layer_on else off            # 本次判定口径
    bh_on = use["bh"]
    bh_seg = [mblock(bh_on, px, s, e) for s, e in segs]
    bh_sel = mblock(bh_on, px, 0, cut)
    bh_hold = mblock(bh_on, px, hold[0], hold[1])
    weak = bh_sel is not None and bh_sel["sharpe"] <= WEAK_SHARPE_MAX
    expo_floor = EXPO_WEAK if weak else EXPO_MIN
    if layer_on:                              # 叠波动层的策略，暴露门槛再减半
        expo_floor = EXPO_WEAK_LAYER if weak else EXPO_MIN_LAYER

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
        mdd = m_sel["mdd"]
        mdd_b = bh_sel["mdd"]
        mdd_ok = mdd >= mdd_b - MDD_TOL
        mdd_better = (mdd - mdd_b) >= MDD_HALF * abs(mdd_b) - 1e-12
        expo = m_sel["expo"]
        expo_ok = expo >= expo_floor - 1e-9
        ok_a = (all(x > SEG_TOL for x in g) and sum(1 for x in g if x > 0) >= 2
                and gf > GAIN_MIN and mdd_ok and expo_ok)
        ok_b = (all(x > SEG_TOL for x in g) and sum(1 for x in g if x > PATHB_TOL) >= 2
                and gf > PATHB_TOL and mdd_better and expo_ok)
        gate1 = sample_ok and (ok_a or ok_b)
        if not sample_ok:
            path = ""
        else:
            path = "A+B" if ok_a and ok_b else ("A" if ok_a else ("B" if ok_b else ""))

        rk = [ranks[i].get(k, n_cand) for i in range(3)]
        hit = sum(1 for r in rk if r <= top_m)
        bottom_cnt = sum(1 for r in rk if r > bottom)
        no_bottom = bottom_cnt <= 1
        gate2 = sample_ok and hit >= math.ceil(3 / 2.0) and no_bottom
        rstd = float(np.std(rk))

        # 闸3 换手闸门：选择段与留出段年均换手均须 < TPY_MAX 次
        tpy_sel = m_sel["tpy"]
        turn_ok = tpy_sel < TPY_MAX
        gate3 = sample_ok and turn_ok

        dg = m_ho["sharpe"] - bh_hold["sharpe"]
        dmdd = m_ho["mdd"] - bh_hold["mdd"]
        ho_mdd_ok = m_ho["mdd"] >= bh_hold["mdd"] - MDD_TOL
        ho_mdd_better = (m_ho["mdd"] - bh_hold["mdd"]) >= MDD_HALF * abs(bh_hold["mdd"]) - 1e-12
        ho_exp_ok = m_ho["expo"] >= expo_floor - 1e-9
        ho_turn_ok = m_ho["tpy"] < TPY_MAX
        # §9：留出段口径与闸1一致（含留出段整体 Δ>-0.1），闸1通过即为通过
        ho_a = dg > GAIN_MIN and ho_mdd_ok and ho_exp_ok and ho_turn_ok
        ho_b = dg > PATHB_TOL and ho_mdd_better and ho_exp_ok and ho_turn_ok
        holdout_ok = sample_ok and dg > PATHB_TOL and (ho_a or ho_b)

        if gate1 and gate2 and gate3 and holdout_ok:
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
            delta_mdd=mdd - mdd_b, mdd_ok=mdd_ok, mdd_better=mdd_better,
            expo_ok=expo_ok, gate1=gate1, path=path,
            sample_ok=sample_ok, seg_lens=seg_lens, hold_len=hold_len,
            ranks=rk, top_m=top_m, bottom=bottom, hit=hit, no_bottom=no_bottom,
            bottom_cnt=bottom_cnt,
            rank_std=rstd, gate2=gate2,
            tpy_sel=tpy_sel, turn_ok=turn_ok, gate3=gate3,
            holdout=dict(delta_sharpe=dg, delta_mdd=dmdd, mdd=m_ho["mdd"],
                         mdd_bench=bh_hold["mdd"], mdd_ok=ho_mdd_ok,
                         mdd_better=ho_mdd_better, expo=m_ho["expo"],
                         sharpe=m_ho["sharpe"], tpy=m_ho["tpy"], turn_ok=ho_turn_ok,
                         pass_=holdout_ok),
            tier=tier,
            start=str(px.index[0].date()), end=str(px.index[-1].date()),
            cut=str(px.index[cut].date()),
        )
        rows.append(rec)

    return dict(
        leg=leg, full=full, px=px, segs=segs, hold=hold, cut=cut,
        sample_ok=sample_ok, seg_lens=seg_lens, hold_len=hold_len,
        weak=weak, expo_floor=expo_floor,
        target_full=target_full,
        exec_full=exec_full,
        use=use,
        vol_layer_px=vol_layer_px,
    )


# ---------------------------------------------------------------- 阶段二：§10~§13 组合优化
def _deadzone(s, dead, gap, init=1.0):
    """幅度 dead + 时间 gap 死区；`s` 已是「当日决策可用」序列（调用方先 shift）。"""
    g = pd.Series(s).astype("float64")
    a = g.to_numpy(dtype=float)
    out = np.empty(len(a))
    cur, last = float(init), -10 ** 9
    for i, v in enumerate(a):
        if np.isfinite(v) and (i - last) >= gap and abs(v - cur) >= dead - 1e-12:
            cur, last = float(v), i
        out[i] = cur
    return pd.Series(out, index=g.index, dtype="float64")


def vol_cap_coeff(px, tv, win=VOL_WIN, dead=CAP_DEAD, gap=CAP_GAP):
    """§5.1 波动率上限系数：clip(TV/vol20, 0, 1) → 滞后一期 → 5pp/5 日死区。"""
    vol = px.pct_change().rolling(win, min_periods=win).std() * math.sqrt(252.0)
    raw = (tv / vol).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0).shift(1)
    return _deadzone(raw, dead, gap, init=0.0)


def _er(px, n=ER_N):
    return (px - px.shift(n)).abs() / px.diff().abs().rolling(n).sum()


def _er_fast(px, hi=ER_HI, lo=ER_LO):
    er = _er(px)
    fast, out = False, []
    for v in er.to_numpy(dtype=float):
        if np.isfinite(v):
            if v >= hi:
                fast = True
            elif v <= lo:
                fast = False
        out.append(fast)
    return pd.Series(out, index=px.index, dtype=bool)


def adaptive_scale_full(px, hi, lo, fast=None, vol=None):
    """§5.2 自适应波动层系数：clip(TV(ER)/vol20, 0, 1) → 滞后一期 → 10pp/5 日死区。"""
    if fast is None:
        fast = _er_fast(px)
    if vol is None:
        vol = px.pct_change().rolling(VOL_WIN, min_periods=VOL_WIN).std() * math.sqrt(252.0)
    tv = pd.Series(np.where(fast, hi, lo), index=px.index, dtype="float64")
    raw = (tv / vol).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0).shift(1)
    return _deadzone(raw, LAYER_DEAD, LAYER_GAP, init=1.0)


def golden_mask(px, fast=XC_FAST, slow=XC_SLOW):
    """§5.3 金叉掩码：MA50 > MA200 可持有，纯 0/1，滞后一期，无波动缩放。"""
    ma_f = px.rolling(fast, min_periods=fast).mean()
    ma_s = px.rolling(slow, min_periods=slow).mean()
    return (ma_f > ma_s).astype("float64").shift(1).fillna(0.0)


def _scan_cut_metrics(h_px, bh_px, px, cut, frac):
    """选择段内部分切（前 frac / 后 1-frac），边界按 §2 留 5 日 embargo。"""
    spl = int(cut * frac)
    return [
        (mblock(bh_px, px, 0, spl), mblock(h_px, px, 0, spl)),
        (mblock(bh_px, px, spl + EMBARGO, cut), mblock(h_px, px, spl + EMBARGO, cut)),
        (mblock(bh_px, px, 0, cut), mblock(h_px, px, 0, cut)),
    ]


def _scan_pass(x0, x1, xm):
    """§5.2.4：前/后段 + 选择段整体，路径 A/B；暴露门槛固定 ≥20%。"""
    if not all(x is not None for x in (x0[0], x0[1], x1[0], x1[1], xm[0], xm[1])):
        return False, ""
    d0 = x0[1]["sharpe"] - x0[0]["sharpe"]
    d1 = x1[1]["sharpe"] - x1[0]["sharpe"]
    df = xm[1]["sharpe"] - xm[0]["sharpe"]
    dmdd = xm[1]["mdd"] - xm[0]["mdd"]
    expo = xm[1]["expo"]
    ok_a = (d0 > SEG_TOL and d1 > SEG_TOL and (d0 > 0 or d1 > 0)
            and df > GAIN_MIN and dmdd >= -MDD_TOL and expo >= SCAN_EXPO_MIN - 1e-9)
    ok_b = (d0 > SEG_TOL and d1 > SEG_TOL and (d0 > PATHB_TOL or d1 > PATHB_TOL)
            and df > PATHB_TOL and dmdd >= MDD_HALF * abs(xm[0]["mdd"]) - 1e-12
            and expo >= SCAN_EXPO_MIN - 1e-9)
    if ok_a and ok_b:
        return True, "A+B"
    return (True, "A") if ok_a else ((True, "B") if ok_b else (False, ""))


def scan_layer(raw_a_full, bh_full, full, px, cut):
    """§5.2 两档 TV 35 对事前扫描（只动 hi/lo，其余不变量固定）；平台邻接记录，留出段不参与。"""
    bh_px = bh_full.reindex(px.index)
    fast = _er_fast(full)
    vol = full.pct_change().rolling(VOL_WIN, min_periods=VOL_WIN).std() * math.sqrt(252.0)
    recs = []
    for hi in HI_GRID:
        for lo in LO_GRID:
            if lo > hi + 1e-12:
                continue
            scale = adaptive_scale_full(full, hi, lo, fast=fast, vol=vol)
            tgt = (raw_a_full * scale).reindex(full.index).fillna(0.0).clip(0.0, 1.0)
            h_px = C.lock(C.step(tgt), full).reindex(px.index)
            ms = {t: _scan_cut_metrics(h_px, bh_px, px, cut, f)
                  for t, f in (("main", 0.70), ("60", 0.60), ("80", 0.80))}
            x0, x1, xm = ms["main"]
            if not all(x is not None for x in (x0[0], x0[1], x1[0], x1[1], xm[0], xm[1])):
                continue
            ok, path = _scan_pass(x0, x1, xm)
            allcut = all(_scan_pass(*ms[t])[0] for t in ("main", "60", "80"))

            def _fin(v):
                return float(v) if v is not None and np.isfinite(v) else None

            recs.append(dict(
                hi=hi, lo=lo, pass_=ok, path=path, allcut=allcut,
                delta_front=_fin(x0[1]["sharpe"] - x0[0]["sharpe"]),
                delta_back=_fin(x1[1]["sharpe"] - x1[0]["sharpe"]),
                delta_full=_fin(xm[1]["sharpe"] - xm[0]["sharpe"]),
                delta_mdd=_fin(xm[1]["mdd"] - xm[0]["mdd"]),
                expo=_fin(xm[1]["expo"]), tpy=_fin(xm[1]["tpy"]),
                sharpe=_fin(xm[1]["sharpe"]), mdd=_fin(xm[1]["mdd"]),
                scale=scale,
            ))
    passing = [r for r in recs if r["pass_"]]
    winner = None
    if passing:
        for r in passing:
            r["platform_size"] = 1 + sum(
                1 for q in passing
                if q is not r and abs(q["hi"] - r["hi"]) <= 0.05 + 1e-9
                and abs(q["lo"] - r["lo"]) <= 0.05 + 1e-9)
        winner = sorted(passing, key=lambda r: (1 if r["allcut"] else 0,
                                                r["delta_full"], -r["tpy"]),
                        reverse=True)[0]
    return recs, winner


def rot_series(names, target_full, exec_full, full, look=252):
    """§11 ROT：月末切到过去 look 日同尺夏普最高的成分；决策日收盘已知 → 次日起生效。"""
    idx = full.index
    ret = full.pct_change().fillna(0.0)
    cre = {}
    for k in names:
        h = exec_full[k].reindex(idx).fillna(0.0).astype(float)
        cre[k] = h * ret + (1.0 - h) * C.CASH_D
    ends = set()
    for i in range(len(idx) - 1):
        if (idx[i].year, idx[i].month) != (idx[i + 1].year, idx[i + 1].month):
            ends.add(idx[i])
    cur = names[0]
    out = np.zeros(len(idx))
    arr = {k: target_full[k].reindex(idx).fillna(0.0).to_numpy(dtype=float) for k in names}
    for i, day in enumerate(idx):
        out[i] = float(arr[cur][i])
        if i >= look - 1 and day in ends:
            scores = {}
            for k in names:
                rr = cre[k].iloc[i - look + 1:i + 1]
                v = float(rr.std(ddof=1) * math.sqrt(252.0))
                ann = float((1.0 + rr).prod() ** (252.0 / look) - 1.0)
                scores[k] = (ann - C.CASH_ANNUAL) / v if v > 0 else -np.inf
            if any(np.isfinite(v) for v in scores.values()):
                cur = max(scores, key=scores.get)
    return pd.Series(out, index=idx, dtype="float64")


def fmt_table(headers, _aligns, lines):
    # 分隔行按表头列数生成，避免硬编码 aligns 首尾缺 | 导致表格渲染成纯文本
    sep = "|" + "|".join("---" for _ in headers) + "|"
    out = ["| " + " | ".join(headers) + " |", sep]
    out.extend("| " + " | ".join(x) + " |" for x in lines)
    return "\n".join(out)


def _eval_target(tgt_full, full, px, segs, hold, cut, bh_seg, bh_sel, bh_hold, floor, sample_ok):
    """把「step 之前的目标仓位」过 step+7日锁仓（全历史）→ 切统计窗口 → 三闸/留出判定字段。"""
    h_full = C.lock(C.step(tgt_full.reindex(full.index).fillna(0.0).clip(0.0, 1.0)), full)
    h_px = h_full.reindex(px.index)
    m_seg = [mblock(h_px, px, s, e) for s, e in segs]
    m_sel = mblock(h_px, px, 0, cut)
    m_ho = mblock(h_px, px, hold[0], hold[1])
    if not (all(x is not None for x in m_seg) and m_sel is not None and m_ho is not None
            and all(x is not None for x in bh_seg) and bh_sel is not None and bh_hold is not None):
        return None
    dseg = [m_seg[i]["sharpe"] - bh_seg[i]["sharpe"] for i in range(3)]
    dfull = m_sel["sharpe"] - bh_sel["sharpe"]
    mdd, mdd_b = m_sel["mdd"], bh_sel["mdd"]
    mdd_ok = mdd >= mdd_b - MDD_TOL
    mdd_better = (mdd - mdd_b) >= MDD_HALF * abs(mdd_b) - 1e-12
    expo_ok = m_sel["expo"] >= floor - 1e-9
    ok_a = (all(x > SEG_TOL for x in dseg) and sum(1 for x in dseg if x > 0) >= 2
            and dfull > GAIN_MIN and mdd_ok and expo_ok)
    ok_b = (all(x > SEG_TOL for x in dseg) and sum(1 for x in dseg if x > PATHB_TOL) >= 2
            and dfull > PATHB_TOL and mdd_better and expo_ok)
    gate1 = bool(sample_ok and (ok_a or ok_b))
    if not sample_ok:
        path = ""
    else:
        path = "A+B" if ok_a and ok_b else ("A" if ok_a else ("B" if ok_b else ""))
    dg = m_ho["sharpe"] - bh_hold["sharpe"]
    dmdd = m_ho["mdd"] - bh_hold["mdd"]
    ho_mdd_ok = m_ho["mdd"] >= bh_hold["mdd"] - MDD_TOL
    ho_mdd_better = (m_ho["mdd"] - bh_hold["mdd"]) >= MDD_HALF * abs(bh_hold["mdd"]) - 1e-12
    ho_exp_ok = m_ho["expo"] >= floor - 1e-9
    ho_turn_ok = m_ho["tpy"] < TPY_MAX
    ho_a = dg > GAIN_MIN and ho_mdd_ok and ho_exp_ok and ho_turn_ok
    ho_b = dg > PATHB_TOL and ho_mdd_better and ho_exp_ok and ho_turn_ok
    holdout_ok = bool(sample_ok and dg > PATHB_TOL and (ho_a or ho_b))
    return dict(
        h_px=h_px, m_seg=m_seg, m_sel=m_sel, m_ho=m_ho, dseg=dseg, dfull=dfull,
        mdd_ok=mdd_ok, mdd_better=mdd_better, expo_ok=expo_ok,
        gate1=gate1, path=path, dg=dg, dmdd=dmdd, ho_mdd_ok=ho_mdd_ok,
        ho_mdd_better=ho_mdd_better, ho_exp_ok=ho_exp_ok, ho_turn_ok=ho_turn_ok,
        holdout_ok=holdout_ok,
    )


def _pos_info(h):
    """今日持仓口径：最新已收盘 bar 对应的实际执行仓位（已含 10pp 阈值与 7 日锁仓）。"""
    if h is None:
        return dict(today=None, prev=None, diff=None, last_change=None, cutoff=None)
    s = pd.Series(h).dropna().astype("float64")
    if not len(s):
        return dict(today=None, prev=None, diff=None, last_change=None, cutoff=None)
    last = float(s.iloc[-1])
    prev = float(s.iloc[-2]) if len(s) >= 2 else None
    diff = (last - prev) if prev is not None else None
    chg = s.diff().fillna(0.0).abs()
    hit = chg[chg > 1e-9]
    last_change = str(hit.index[-1].date()) if len(hit) else None
    return dict(today=last, prev=prev, diff=diff, last_change=last_change,
                cutoff=str(s.index[-1].date()))


def _final_compare(leg, rows, ctx, layer_on=True, adopted_rec=None, adopted_series=None):
    """§15 终局对比记录：基准 / 波动层 / 最优单体 / 最优组合，同一全样本同尺口径。"""
    px, hold, cut = ctx["px"], ctx["hold"], ctx["cut"]
    bh = ctx["use"]["bh"]

    def _m(h):
        if h is None:
            return None, None, None
        h = pd.Series(h).reindex(px.index).fillna(0.0).astype("float64").clip(0.0, 1.0)
        return (mblock(h, px, 0, len(px)), mblock(h, px, 0, cut),
                mblock(h, px, hold[0], hold[1]))

    bh_f, bh_s, bh_h = _m(bh)

    def _fin(m, k):
        return (float(m[k]) if m is not None and np.isfinite(m.get(k, np.nan))
                else None)

    def _row(role, name, short, h, gate, path, note, inherited=False):
        mf, ms, mh = _m(h)
        dsel = None
        if ms is not None and bh_s is not None:
            dsel = float(ms["sharpe"] - bh_s["sharpe"])
        dho = None
        if mh is not None and bh_h is not None:
            dho = float(mh["sharpe"] - bh_h["sharpe"])
        rec = dict(
            role=role, name=name, short=short,
            ann=_fin(mf, "ann"), mdd=_fin(mf, "mdd"), sharpe=_fin(mf, "sharpe"),
            calmar=_fin(mf, "calmar"), expo=_fin(mf, "expo"), tpy=_fin(mf, "tpy"),
            delta_sel=dsel, delta_hold=dho,
            gate=gate, path=path, note=note, inherited=bool(inherited),
        )
        rec.update(_pos_info(h))
        return rec

    leg_rows = [r for r in rows if r["leg"] == leg]
    conf = [r for r in leg_rows if r["tier"] == "配置"]
    pool = conf if conf else [r for r in leg_rows if r["tier"] == "观察"]
    best_row = (max(pool, key=lambda r: (r["delta_full"], r["holdout"]["delta_sharpe"]))
                if pool else None)
    if best_row is not None:
        best_name = f"{best_row['key']}（{best_row['label']}）"
        best_short = best_row["key"]
        best_h = ctx["use"][best_row["key"]]
        best_gate, best_path = best_row["tier"], best_row["path"]
        best_note = f"阶段一{best_row['tier']}级最优（选择Δ {best_row['delta_full']:.3f}）"
    else:
        best_name = "—（无配置/观察级）"
        best_short = "沿用基准"
        best_h, best_gate, best_path = bh, "沿用基准", ""
        best_note = "阶段一无配置/观察级单体，沿用基准"

    if adopted_rec is not None and adopted_series is not None:
        combo_name = f"{adopted_rec['candidate']}（{adopted_rec['label']}）"
        combo_short = adopted_rec["candidate"]
        combo_h = adopted_series
        combo_gate, combo_path = "采纳", adopted_rec["path"]
        combo_note = (f"组合采纳（排序第 1；（留出Δ+选择Δ）/2 "
                      f"{adopted_rec['adoption_score']:.3f}）")
        combo_inherited = False
    else:
        combo_name = "—（沿用最优单体）"
        combo_short = "沿用单体"
        combo_h, combo_gate, combo_path = best_h, "沿用阶段一", best_path
        combo_note = "无组合项通过全闸，沿用最优单体"
        combo_inherited = True

    vol_h = ctx["vol_layer_px"]
    ctx["final_curves"] = {
        "基准策略": bh,
        "波动层策略": vol_h,
        "最优单体策略": best_h,
        "最优组合策略": combo_h,
    }
    return [
        _row("基准策略", "满仓买入持有（不叠层）", "bh", bh,
             "基准", "", "对照基准"),
        _row("波动层策略", "自适应波动层（叠加基准）", "vol_layer", vol_h,
             "对照", "", "仅作对照，不参与定级"),
        _row("最优单体策略", best_name, best_short, best_h,
             best_gate, best_path, best_note),
        _row("最优组合策略", combo_name, combo_short, combo_h,
             combo_gate, combo_path, combo_note, inherited=combo_inherited),
    ]


def evaluate_combo(leg, rows, ctx, layer_on=True, force_comps=None):
    """§10~§13 阶段二：成分池（配置/观察级，按（留出Δ+选择Δ）/2 降序取前 3）→ 固定候选 → 三闸+留出+增量。

    force_comps: 用户指定成分 key 列表（如 ['v2','v12','v23']），强制以这些策略为成分池，
    绕过阶段一定级过滤；排序与 A/B/C 指派仍按 §10/§11 口径。默认 None 保持原行为。
    """
    full, px, segs, hold, cut = ctx["full"], ctx["px"], ctx["segs"], ctx["hold"], ctx["cut"]
    weak = ctx["weak"]
    if force_comps is not None:
        comps = [r for r in rows if r["leg"] == leg and r["key"] in force_comps]
    else:
        comps = [r for r in rows if r["leg"] == leg and r["tier"] in ("配置", "观察")]
    # §10/§11：A/B/C 按（留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序，同分取选择段 ΔSharpe 高者
    comps.sort(key=lambda r: ((r["holdout"]["delta_sharpe"] + r["delta_full"]) / 2.0,
                              r["delta_full"]), reverse=True)
    comps = comps[:3]
    ledger = dict(
        record_type="ledger", stage=2, leg=leg, leg_name=NAMES[leg], layer_on=layer_on,
        round=str(date.today()), n_components=len(comps),
        forced_components=list(force_comps) if force_comps is not None else None,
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
        ledger["final_compare"] = _final_compare(leg, rows, ctx, layer_on)
        return [], ledger

    names = [r["key"] for r in comps]
    has_layer = bool(layer_on)
    base_floor = ctx["expo_floor"]
    bh_full = ctx["exec_full"]["bh"]
    bh_px = bh_full.reindex(px.index)
    bh_seg = [mblock(bh_px, px, s, e) for s, e in segs]
    bh_sel = mblock(bh_px, px, 0, cut)
    bh_hold = mblock(bh_px, px, hold[0], hold[1])
    if not (all(x is not None for x in bh_seg) and bh_sel is not None and bh_hold is not None):
        ledger["note"] = "基准样本不足"
        ledger["final_compare"] = _final_compare(leg, rows, ctx, layer_on)
        return [], ledger
    sample_ok = ctx["sample_ok"]

    comp_metrics = {}
    for k in names:
        hpx = ctx["use"][k]
        comp_metrics[k] = dict(
            seg=[mblock(hpx, px, s, e) for s, e in segs],
            sel=mblock(hpx, px, 0, cut), ho=mblock(hpx, px, hold[0], hold[1]),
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
        bases.append(("ROT", rot_series(names, ctx["target_full"], ctx["exec_full"], full, 252)))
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
        scan_recs, winner = scan_layer(A_s, bh_full, full, px, cut)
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

    golden = golden_mask(full)
    cap_coeffs = {tv: vol_cap_coeff(full, tv) for tv in CAP_TVS}

    def overlays_for(lyr):
        out = [("", [], None)]
        if lyr:
            out.append(("XC_A", ["XC_A"], [golden]))
            return out
        for tv in CAP_TVS:
            tag = int(round(tv * 100))
            out.append((f"CAP_A_TV{tag}", [f"CAP_A({tag}%)"], [cap_coeffs[tv]]))
        if layer_scale is not None:
            out.append(("LAYER_A", ["LAYER_A"], [layer_scale]))
        out.append(("XC_A", ["XC_A"], [golden]))
        if layer_scale is not None:
            out.append(("LAYER_XC_A", ["LAYER_A", "XC_A"], [layer_scale, golden]))
        for tv in CAP_TVS:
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
                floor = EXPO_WEAK_LAYER if weak else EXPO_MIN_LAYER
            ev = _eval_target(tgt, full, px, segs, hold, cut,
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
            gate3 = (tpy_sel < TPY_MAX) and (tpy_ho < TPY_MAX)
            sel_gain = ev["dfull"] - best_sel_d
            ho_gain = ev["dg"] - best_ho_d
            inc_ok = (sel_gain >= INC_SEL - 1e-12) and (ho_gain >= -1e-12)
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
                record_type="candidate", stage=2, leg=leg, leg_name=NAMES[leg],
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
                tpy_sel=tpy_sel, turn_ok=tpy_sel < TPY_MAX, gate3=gate3,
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
        ev = _eval_target(tgt, full, px, segs, hold, cut,
                          bh_seg, bh_sel, bh_hold, base_floor, sample_ok)
        if ev is None:
            return None
        return dict(
            delta_full=ev["dfull"], hold_delta=ev["dg"],
            gate1=ev["gate1"],
            gate3=bool(ev["m_sel"]["tpy"] < TPY_MAX and ev["m_ho"]["tpy"] < TPY_MAX),
            holdout_pass=ev["holdout_ok"],
            inc_pass=bool(ev["dfull"] - best_sel_d >= INC_SEL - 1e-12
                          and ev["dg"] - best_ho_d >= -1e-12),
        )

    nb = {}
    if any(b[0] == "ROT" for b in bases):
        nb["ROT"] = []
        for look in (126, 189, 252, 315, 378):
            q = _quick(rot_series(names, ctx["target_full"], ctx["exec_full"], full, look))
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
    ledger["final_compare"] = _final_compare(
        leg, rows, ctx, layer_on, adopted_rec,
        qualified_series.get(adopted_rec["candidate"]) if adopted_rec else None)
    return recs, ledger


def combo_fail_reason(r):
    """阶段二未采纳原因（采纳返回 —）。"""
    if r["tier"] == "采纳":
        return "—"
    if r.get("demoted"):
        return "达标但同标的已采纳其他项（每标的仅采纳 1 项）"
    bits = []
    if not r["gate1"]:
        fa, fb = [], []
        seg = r["delta_sharpe"]
        bad_a = [f"段{i + 1}Δ{v:.2f}≤{SEG_TOL}" for i, v in enumerate(seg) if v <= SEG_TOL]
        if bad_a:
            fa.append("、".join(bad_a))
        npos = sum(1 for v in seg if v > 0)
        if npos < 2:
            fa.append(f"正段{npos}/3<2")
        if r["delta_full"] <= GAIN_MIN:
            fa.append(f"选择Δ{r['delta_full']:.2f}≤{GAIN_MIN}")
        if not r["mdd_ok"]:
            fa.append("回撤恶化>2pp")
        if not r["expo_ok"]:
            fa.append(f"暴露{r['cur']['expo']:.1%}<{r['expo_floor']:.0%}")
        if fa:
            bits.append("路径A[" + "，".join(fa) + "]")
        bad_b = [f"段{i + 1}Δ{v:.2f}≤{SEG_TOL}" for i, v in enumerate(seg) if v <= SEG_TOL]
        if bad_b:
            fb.append("、".join(bad_b))
        n_ok_b = sum(1 for v in seg if v > PATHB_TOL)
        if n_ok_b < 2:
            fb.append(f"合格段{n_ok_b}/3<2")
        if r["delta_full"] <= PATHB_TOL:
            fb.append(f"选择Δ{r['delta_full']:.2f}≤{PATHB_TOL}")
        if not r["mdd_better"]:
            fb.append("回撤未压缩至基准一半")
        if not r["expo_ok"]:
            fb.append(f"暴露{r['cur']['expo']:.1%}<{r['expo_floor']:.0%}")
        if fb:
            bits.append("路径B[" + "，".join(fb) + "]")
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
        bits.append(f"闸3[换手选择{r['tpy_sel']:.0f}/留出{r['holdout']['tpy']:.0f}次/年≥{TPY_MAX}]")
    if r["gate1"] and r["gate2"] and r["gate3"]:
        if not r["holdout"]["pass_"]:
            h = r["holdout"]
            hh = []
            if h["delta_sharpe"] <= PATHB_TOL:
                hh.append(f"留出Δ{h['delta_sharpe']:.2f}≤{PATHB_TOL}")
            ho_a_mdd = h["delta_sharpe"] > GAIN_MIN and h["mdd_ok"]
            ho_b_mdd = h["delta_sharpe"] > PATHB_TOL and h["mdd_better"]
            if not (ho_a_mdd or ho_b_mdd):
                if h["delta_sharpe"] > GAIN_MIN and not h["mdd_ok"]:
                    hh.append("留出回撤恶化>2pp")
                elif not h["mdd_better"]:
                    hh.append("留出回撤未压缩至基准一半")
            if h["expo"] < r["expo_floor"] - 1e-9:
                hh.append(f"留出暴露{h['expo']:.1%}<{r['expo_floor']:.0%}")
            if not h["turn_ok"]:
                hh.append(f"留出换手{h['tpy']:.0f}次/年≥{TPY_MAX}")
            bits.append("留出[" + "，".join(hh or ["未过"]) + "]")
        elif not r["incremental"]["pass_"]:
            inc = r["incremental"]
            ii = []
            if inc["sel_gain"] < INC_SEL - 1e-12:
                ii.append(f"选择增量{inc['sel_gain']:+.3f}<+{INC_SEL}")
            if inc["hold_gain"] < -1e-12:
                ii.append(f"留出增量{inc['hold_gain']:+.3f}<0")
            bits.append("增量[" + "，".join(ii or ["未过"]) + "]")
    return "；".join(bits) if bits else "—"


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
        bad_a = [f"段{i + 1}Δ{v:.2f}≤{SEG_TOL}" for i, v in enumerate(seg) if v <= SEG_TOL]
        if bad_a:
            fa.append("、".join(bad_a))
        npos = sum(1 for v in seg if v > 0)
        if npos < 2:
            fa.append(f"正段{npos}/3<2")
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
        bad_b = [f"段{i + 1}Δ{v:.2f}≤{SEG_TOL}" for i, v in enumerate(seg) if v <= SEG_TOL]
        if bad_b:
            fb.append("、".join(bad_b))
        n_ok_b = sum(1 for v in seg if v > PATHB_TOL)
        if n_ok_b < 2:
            fb.append(f"合格段{n_ok_b}/3<2")
        if gf <= PATHB_TOL:
            fb.append(f"全样本Δ{gf:.2f}≤{PATHB_TOL}")
        if not r["mdd_better"]:
            fb.append("回撤未压缩至基准一半")
        if fb:
            bits.append("路径B[" + "，".join(fb) + "]")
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
        if h["delta_sharpe"] <= PATHB_TOL:
            hh.append(f"留出Δ{h['delta_sharpe']:.2f}≤{PATHB_TOL}")
        ho_a_mdd = h["delta_sharpe"] > GAIN_MIN and h["mdd_ok"]
        ho_b_mdd = h["delta_sharpe"] > PATHB_TOL and h["mdd_better"]
        if not (ho_a_mdd or ho_b_mdd):
            if h["delta_sharpe"] > GAIN_MIN and not h["mdd_ok"]:
                hh.append("留出回撤恶化>2pp")
            elif not h["mdd_better"]:
                hh.append("留出回撤未压缩至基准一半")
        if h["expo"] < r["expo_floor"] - 1e-9:
            hh.append(f"留出暴露{h['expo']:.1%}<{r['expo_floor']:.0%}")
        if not h["turn_ok"]:
            hh.append(f"留出换手{h['tpy']:.0f}次/年≥{TPY_MAX}")
        if not hh:
            hh.append("留出未过")
        bits.append("留出[" + "，".join(hh) + "]")
    return "；".join(bits) if bits else "—"


def build_md(rows, layer_on=True, combo_rows=None, ledgers=None):
    combo_rows = combo_rows or []
    ledgers = ledgers or []
    tag = "统一开自适应波动层" if layer_on else "关自适应波动层（对照）"
    L = []
    L.append(f"# 波动资产 · 选规则重研（{tag}）")
    L.append("")
    L.append(f"> 生成 {date.today()} · 脚本 `strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py` · "
             "判定口径 `doc/_strategy_rule.md`（阶段一策略选取 + 阶段二组合优化）· 同尺引擎 `leg_rank_v2/_combo.py`。")
    if layer_on:
        L.append("> 与原报告（旧 `leg_rank/_leg_rank_pick_body.md`，目录已删除）的差异：**所有候选统一叠加 V10 自适应波动层后再排名**；"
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
            ["基准", "原始满仓买入持有（不叠层）", "打分口径", "Δ夏普 = 策略 − 原始基准"],
            ["暴露下限", (f"开层减半：常规 {EXPO_MIN_LAYER:.0%}、弱势 {EXPO_WEAK_LAYER:.0%}"
                       if layer_on else f"常规 {EXPO_MIN:.0%}、弱势 {EXPO_WEAK:.0%}"),
             "换手闸（闸3）", f"年均换手 < {TPY_MAX} 次/年（选择段 + 留出段）"],
            ["弱势腿判据", f"基准夏普 ≤ {WEAK_SHARPE_MAX}", "路径 A",
             f"三段>{SEG_TOL}且≥2段>0、全样本>{GAIN_MIN}、MDD 恶化≤{MDD_TOL:.0%}"],
            ["路径 B", f"三段>{SEG_TOL}且≥2段>{PATHB_TOL}、全样本>{PATHB_TOL}、ΔMDD≥{MDD_HALF:.0%}×|基准MDD|",
             "一致性", "≥2 段进 top_m；至多 1 段进后 1/3"],
            ["留出段", f"与闸1一致（含整体 Δ>{PATHB_TOL}），只验收一次", "样本不足", "只描述、不参与定级"],
        ]))
    L.append("")
    L.append("> 不打折（2026-12-17 用户定）：所有策略按原始 ΔSharpe 过闸，不设 ×0.8 折价；"
             "rank 方差与样本内调参标记只作记录，闸3 已改为换手闸。")
    if layer_on:
        L.append("> 单一基准：满仓买入持有（不叠层）；开层候选只与该基准比较，不设同层对照。")
    else:
        L.append("> 关层口径：策略仓位用引擎原始信号（不乘波动层）；V10 整支规则就是波动层，关层后退化为买入持有、"
                 "与基准同表现，不参与定级。")
    L.append("> 「（豁免）」只表示该腿适用弱势腿规则（暴露门槛常规 10%→**5%**，不是取消）；"
             "叠波动层的策略暴露门槛**再减半**（常规 5%、弱势 1%）；"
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
            ["定级", "策略", "原名次", "Δ夏普", "当前夏普", "回撤", "暴露", "换手/年", "闸1/路径", "闸3",
             "一致性", "名次σ", "留出Δ", "留出", "开层夏普", "关层夏普", "未过原因"],
            ["|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---:|---"],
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
    # ------------------------------------------------------------ 阶段二
    L.append("## 3. 阶段二 · 组合优化（§10~§13）")
    L.append("")
    L.append("> 成分池 = 阶段一定级「配置」或「观察」的全部策略（「不参与」不得进池），"
             "按**（留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序**取前 3"
             "（同分取选择段 ΔSharpe 高者）记为 A/B/C；仅 0 个成分不启动。"
             "底仓候选含成分本身 A/B/C（有几个成分取几个）+ E2_AB/E3_ABC/MIN2/MAX2/ROT/SW，再枚举允许的叠加层。")
    L.append("> 成分仓位用阶段一同尺「当日收益对应仓位」的**原始目标**（step 之前、全历史计算后对齐统计窗口）；"
             "融合/叠加在 10pp 阈值之前完成，再统一过 10pp 阈值与 7 日 FIFO 锁仓；基准仍为满仓买入持有。")
    L.append("> 组合项作为新增候选加入成分池重算三段名次（N = 成分数 + 1）；判定 = 三闸（§8/§12）+ 留出段（§9）+ "
             "增量检验（选择段 ΔSharpe ≥ 最佳成分 + 0.05 且留出段 ΔSharpe ≥ 最佳成分）。")
    L.append("> 暴露下限：常规 10% / 弱势 5%；叠加含波动层因子（CAP_A(TV)、LAYER_A、LAYER_A×XC_A）再减半（常规 5% / 弱势 1%）。")
    L.append("> 固定候选集不做网格：CAP_A(TV) 三档 10%/15%/20% 并列；LAYER_A 两档 (hi,lo) 由 §5.2 的 35 对网格"
             "在选择段内事前扫描冻结（内部分切 70/30，另验 60/40 与 80/20），留出段只在最后验收一次。")
    L.append("> 多个组合项同时达标：按「（留出段 ΔSharpe + 选择段 ΔSharpe）/2」降序排列并列出全部达标项，"
             "默认采纳排第 1 项，每标的只采纳 1 个。")
    L.append("")
    if ledgers:
        L.append("### 3.1 成分与启动")
        L.append("")
        lines = []
        for lg in ledgers:
            comps = lg["components"]
            if not comps:
                lines.append([NAMES[lg["leg"]], "0", "—", "—", "不启动"])
                continue
            desc = "；".join(
                f"{x['key']}（{x['tier']}·选择{x['delta_full']:.2f}·留出{x['holdout_delta']:.2f}）"
                for x in comps)
            best = max(comps, key=lambda x: x["delta_full"])["key"]
            lines.append([NAMES[lg["leg"]], str(len(comps)), desc, best, "启动"])
        L.append(fmt_table(
            ["标的", "成分数", "成分（按（留出Δ+选择Δ）/2 降序 A/B/C）", "最佳成分（选择段 Δ 最高）", "组合优化"],
            ["|---|---:|---|---|---|"], lines))
        L.append("")
        L.append("### 3.2 组合候选结论（每标的至多采纳 1 项）")
        L.append("")
        for lg in ledgers:
            leg = lg["leg"]
            sub = [r for r in combo_rows if r["leg"] == leg]
            L.append(f"#### {NAMES[leg]}（{leg}）")
            L.append("")
            if not sub:
                L.append("- 无配置/观察级成分，组合优化未启动；沿用阶段一结论。")
                L.append("")
                continue
            comps = lg["components"]
            comp_desc = "、".join(f"{x['key']}（{x['tier']}）" for x in comps)
            adopted = [r for r in sub if r["tier"] == "采纳"]
            watch = [r for r in sub if r["tier"] == "观察" and not r.get("demoted")]
            demoted = [r for r in sub if r["tier"] == "观察" and r.get("demoted")]
            L.append(f"- 成分池（（留出Δ+选择Δ）/2 降序）：{comp_desc}")
            L.append(
                f"- 候选全集 {lg['candidate_count']} 个（底仓 {len(set(r['base'] for r in sub))} 种 × 允许叠加层组合，"
                f"三档 TV 分别计数）；三闸+留出全过 {lg.get('n_pass_gates', 0)} 个；"
                f"采纳 {len(adopted)} / 观察 {len(watch) + len(demoted)}（含同时达标未采纳 {len(demoted)}） / "
                f"不参与 {len(sub) - len(adopted) - len(watch) - len(demoted)}。")
            if lg.get("skipped"):
                L.append("- 条件候选跳过：" + "；".join(lg["skipped"]) + "。")
            if adopted:
                a = adopted[0]
                inc = a["incremental"]
                L.append(
                    f"- **采纳（达标项排序第 1）：`{a['candidate']}`（{a['label']}）** —— "
                    f"原成分 [{comp_desc}] → `{a['candidate']}`；"
                    f"选择段 ΔSharpe {a['delta_full']:.3f}（最佳成分 {inc['best_sel']:.3f}，增量 {inc['sel_gain']:+.3f}）、"
                    f"留出段 ΔSharpe {a['holdout']['delta_sharpe']:.3f}（最佳成分 {inc['best_hold']:.3f}，"
                    f"增量 {inc['hold_gain']:+.3f}）；换手 {a['cur']['tpy']:.1f} 次/年（留出 {a['holdout']['tpy']:.1f}），"
                    f"暴露 {a['cur']['expo']:.1%}，闸1 {a['path'] or '—'} / 闸2 {a['hit']}/3 / "
                    f"闸3 {'过' if a['gate3'] else '不过'} / 留出 {'过' if a['holdout']['pass_'] else '未过'} / "
                    f"增量 {'过' if inc['pass_'] else '未过'}。")
            else:
                L.append("- **无组合项通过三闸 + 留出 + 增量检验** —— 不替换单策略，沿用阶段一配置级最优"
                         "（无配置级则取观察级）。")
            qualified = lg.get("qualified") or []
            if qualified:
                L.append("")
                L.append("达标项完整排名（按「（留出段 ΔSharpe + 选择段 ΔSharpe）/2」降序；"
                         "默认采纳排第 1 项，每标的只采纳 1 项，其余标「达标未采纳」保留观察）：")
                L.append("")
                qlines = []
                for q in qualified:
                    qlines.append([
                        str(q["adoption_rank"]), q["candidate"], q["label"],
                        num(q["delta_full"]), num(q["holdout_delta"]), num(q["delta_sum"]),
                        f"{q['sel_gain']:+.3f}/{q['hold_gain']:+.3f}",
                        f"{q['tpy']:.1f}", pct(q["expo"]),
                        f"{'Y' if q['gate1'] else 'N'}/{q['path'] or '—'}",
                        "采纳（排序第 1）" if q.get("selected") else "达标未采纳",
                    ])
                L.append(fmt_table(
                    ["顺位", "候选", "定义", "选择Δ", "留出Δ", "（留出Δ+选择Δ）/2", "增量(选/留)",
                     "换手/年", "暴露", "闸1/路径", "结论"],
                    ["|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|"], qlines))
            if watch:
                wlines = []
                for r in watch:
                    wlines.append([
                        r["candidate"], r["label"], num(r["delta_full"]),
                        num(r["holdout"]["delta_sharpe"]),
                        f"{r['incremental']['sel_gain']:+.3f}/{r['incremental']['hold_gain']:+.3f}",
                        f"{r['cur']['tpy']:.0f}", pct(r["cur"]["expo"]),
                        f"{'Y' if r['gate1'] else 'N'}/{r['path'] or '—'}",
                        combo_fail_reason(r),
                    ])
                L.append("")
                L.append("观察候选（三闸与留出通过，但增量不足）：")
                L.append("")
                L.append(fmt_table(
                    ["候选", "定义", "选择Δ", "留出Δ", "增量(选/留)", "换手/年", "暴露", "闸1/路径", "未过原因"],
                    ["|---|---|---:|---:|---:|---:|---:|---|---|"], wlines))
            L.append("")
        # 邻域检验
        if any(lg.get("neighborhood") for lg in ledgers):
            L.append("### 3.3 轮动/切换类候选邻域检验（§11）")
            L.append("")
            L.append("> ROT 换回看窗口（126/189/252/315/378 日）、SW 换 MA 窗（150/180/200/220/250 日），"
                     "不叠叠加层，检验过闸/增量是否翻号。")
            L.append("")
            nlines = []
            for lg in ledgers:
                for kind, recs in (lg.get("neighborhood") or {}).items():
                    for rec in recs:
                        keyv = f"{rec['look']}日" if kind == "ROT" else f"MA{rec['ma']}"
                        nlines.append([
                            NAMES[lg["leg"]], kind, keyv, num(rec["delta_full"]),
                            num(rec["hold_delta"]),
                            "Y" if rec["gate1"] else "N",
                            "Y" if rec["holdout_pass"] else "N",
                            "Y" if rec["inc_pass"] else "N",
                        ])
            if nlines:
                L.append(fmt_table(
                    ["标的", "候选", "参数", "选择Δ", "留出Δ", "闸1", "留出", "增量"],
                    ["|---|---|---|---:|---:|---|---|---|"], nlines))
            L.append("")
        # 两档 TV 扫描全表
        L.append("### 3.4 自适应波动层两档 (hi, lo) 冻结与 35 对全表（§5.2）")
        L.append("")
        L.append("> 35 对（hi ∈ 0~40% 步长 5%，lo ∈ {0,5,10,15,20}%，lo ≤ hi）全部出数，不独占甜点；"
                 "判定用 §5.2.4 路径 A/B，暴露门槛固定 ≥20%；选择段内部分切 70/30（另验 60/40、80/20），"
                 "三个切点全过记为「三切全过」。胜出档按（三切全过 → 整体 ΔSharpe 降序 → 年均调仓升序）冻结，"
                 "留出段只验收一次；扫描只作用于 LAYER_A 叠加候选。")
        L.append("")
        for lg in ledgers:
            if not lg["layer_scan"]:
                continue
            nm = NAMES[lg["leg"]]
            fz = lg.get("frozen_tv")
            if fz:
                L.append(
                    f"**{nm}（{lg['leg']}）**：冻结 `hi={fz['hi']:.0%} / lo={fz['lo']:.0%}`"
                    f"（路径 {fz['path'] or '—'}，三切全过={'是' if fz['allcut'] else '否'}，"
                    f"平台邻点 {fz.get('platform_size', 1)}；整体 ΔSharpe {fz['delta_full']:.3f}，"
                    f"暴露 {fz['expo']:.1%}，换手 {fz['tpy']:.1f} 次/年）。")
            else:
                L.append(f"**{nm}（{lg['leg']}）**：35 对全部不通过 → 该自适应波动层候选不进入闸门，"
                         "不列 LAYER_A / LAYER_XC_A。")
            L.append("")
            slines = []
            for rr in lg["layer_scan"]:
                mark = " **★**" if (fz and abs(rr["hi"] - fz["hi"]) < 1e-12
                                    and abs(rr["lo"] - fz["lo"]) < 1e-12) else ""
                slines.append([
                    f"{rr['hi']:.0%}", f"{rr['lo']:.0%}",
                    f"{'Y' if rr['pass_'] else 'N'}{mark}", rr["path"] or "—",
                    sgn(rr["delta_front"]), sgn(rr["delta_back"]),
                    sgn(rr["delta_full"]), pct(rr["delta_mdd"], 1),
                    pct(rr["expo"], 1),
                    "—" if rr["tpy"] is None else f"{rr['tpy']:.1f}",
                    "Y" if rr["allcut"] else "N",
                ])
            L.append(fmt_table(
                ["hi", "lo", "通过", "路径", "前段Δ", "后段Δ", "整体Δ", "ΔMDD", "暴露", "换手/年", "三切全过"],
                ["|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|"], slines))
            L.append("")
    L.append("## 4. 口径与维护")
    L.append("")
    if layer_on:
        L.append("1. 仓位层叠法：`叠加仓位 = clip(原始目标仓位 × 波动层系数, 0, 1)`，在 `step`（10pp 幅度阈值）之前完成；"
                 "波动层系数由 `_combo.adaptive_vol_layer(full, leg)` 计算（逐腿两档 TV、ER20 滞回、10pp+5日死区、T+2 生效）。"
                 "与 `_combo` 既有叠加候选 `S1×V10波动层` 同叠法；0/1 仓位下与 `min` 等价，连续仓位下等比缩仓。")
    else:
        L.append("1. 本次为关层口径：策略仓位 = 引擎原始信号（`XALPHA_VOL_LAYER_OFF=1`），不叠加波动层；"
                 "V10 整支规则就是波动层，关层后退化为买入持有，不参与定级。"
                 "阶段二仍按规则枚举叠加层候选（CAP_A(TV)、LAYER_A、XC_A 及其组合），"
                 "其中 LAYER_A 的 (hi,lo) 由独立 35 对事前扫描冻结、与各引擎自带波动层无关。")
    L.append(f"2. 切段：信号用各自全历史计算后再对齐统计窗口（规则 §2）；执行层（10pp 阈值 + 7 日 FIFO 锁仓）"
             f"亦在全历史上运行后切统计窗口。选择段内等长三段（各约 1/3），embargo 只在统计段边界剔除，"
             f"三段 + 留出段之间不重叠；每子段≥{MIN_SEG_BARS} 根、留出段≥{MIN_HOLD_BARS} 根，"
             "不足则判样本不足、只描述不参与定级。留出段只在最终定级时用一次，不回头改超参。")
    L.append("3. 三闸独立判定，任一不过即淘汰：`配置` = 闸1+闸2+闸3（换手<50 次/年）"
             f"+留出段全过（与闸1 同口径，含留出段整体 Δ>{PATHB_TOL}）；"
             "`观察` = 三闸过但留出段未过；"
             "`不参与` = 三闸任一未过或样本不足。闸1、闸2 在计算上互不依赖，定级要求同时通过。"
             "阶段二 `采纳` = 三闸+留出+增量全过；多个组合项同时达标时按「（留出段 ΔSharpe + 选择段 ΔSharpe）/2」"
             "降序列出全部达标项，默认采纳排第 1 项，其余标「达标未采纳」并保留观察（`demoted=true`）；"
             "`观察` = 三闸+留出过但增量不足（或同标的已采纳其他项）；其余 `不参与`。")
    sfx = "" if layer_on else "_off"
    sub = "layer_on" if layer_on else "layer_off"
    L.append(f"4. 机读产物（在 `{sub}/` 下）：阶段一 `_leg_rank_v2{sfx}.jsonl` 的 `tier` / `gate1` / `gate2` / `gate3` / "
             "`holdout.pass_` 为判定字段，`tpy_sel` / `holdout.tpy` 为年均换手次数；"
             f"阶段二 `_leg_rank_v2{sfx}_combo.jsonl` 的 `record_type=candidate` 行含 `tier` / `gates` / "
             "`incremental` / `frozen_tv` / `adoption_score`（（留出Δ+选择Δ）/2）/ `adoption_rank`，"
             "`record_type=ledger` 行含成分排序、候选全集、35 对扫描全表"
             "（`layer_scan`）、邻域检验（`neighborhood`）、达标项排名（`qualified`）"
             "与终局对比（`final_compare`）。要引用结论请读这些字段，不要硬写策略名。")
    argv = "--off" if not layer_on else ""
    L.append("5. 重跑（两阶段同步，§15）：任一引擎回测产物更新后执行 "
             f"`python strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py {argv}`"
             "（同时重生成阶段三每日操作报告与四策略走势图）。".replace("  ", " "))
    L.append("")

    # ------------------------------------------------------------ §5 终局对比
    L.append("## 5. 终局对比记录（基准 / 波动层 / 最优单体 / 最优组合，同尺）")
    L.append("")
    L.append("> 同尺口径：全部过 7 日锁仓，预热后全样本统计年化/回撤/夏普/Calmar/平均仓位/换手；"
             "选择Δ、留出Δ = 该策略相对满仓买入持有基准的 ΔSharpe。"
             "「最优单体」= 阶段一定级最高者（配置级优先，同级别选择段 ΔSharpe 最高）；"
             "「最优组合」= 阶段二按（留出Δ+选择Δ）/2 降序排第 1 的达标项；"
             "该标的无达标组合项时沿用最优单体。")
    L.append("")
    flines = []
    for lg in ledgers:
        for rr in lg.get("final_compare") or []:
            gate_txt = rr.get("gate") or "—"
            if rr.get("path"):
                gate_txt = f"{gate_txt}/{rr['path']}"
            flines.append([
                NAMES[lg["leg"]], rr.get("role", ""), rr.get("name", ""),
                pct(rr.get("ann")), pct(rr.get("mdd")),
                num(rr.get("sharpe")), num(rr.get("calmar")),
                pct(rr.get("expo")),
                "—" if rr.get("tpy") is None else f"{rr['tpy']:.1f}",
                sgn(rr.get("delta_sel"), 3), sgn(rr.get("delta_hold"), 3),
                gate_txt, rr.get("note", ""),
            ])
    if flines:
        L.append(fmt_table(
            ["标的", "角色", "策略", "年化", "最大回撤", "夏普", "Calmar", "平均仓位", "换手/年",
             "选择Δ", "留出Δ", "级别/路径", "定性"],
            ["|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"], flines))
    else:
        L.append("（无终局对比数据）")
    L.append("")
    return "\n".join(L)


def _pct_pos(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.1f}%"


def _role_label(role, row):
    if role == "波动层策略":
        return "自适应波动层（叠加基准）"
    if role == "最优单体策略":
        return f"最优单体（{row.get('short', row.get('name', ''))}）"
    if role == "最优组合策略":
        if row.get("inherited"):
            return "最优组合（沿用最优单体）"
        return f"最优组合（{row.get('short', row.get('name', ''))}）"
    return role


# 四策略曲线统一样式（单腿图与总图共用，§14.3）
CURVE_ROLES = ("基准策略", "波动层策略", "最优单体策略", "最优组合策略")
CURVE_STYLES = {
    "基准策略": ("#8a8a8a", 1.25, "--"),
    "波动层策略": ("#2b7bba", 1.55, "-"),
    "最优单体策略": ("#d9822b", 1.70, "-"),
    "最优组合策略": ("#7b52ab", 1.95, "-"),
}
CURVE_LABELS = {
    "基准策略": "基准策略（买入持有）",
    "波动层策略": "自适应波动层（叠加基准）",
    "最优单体策略": "最优单体策略",
    "最优组合策略": "最优组合策略",
}


def _curve_nav(role, row, curves, px):
    """单策略同尺净值（起点归 1）→ (nav, color, lw, ls, label)；无数据返回 None。"""
    h = curves.get(role)
    if row is None or h is None:
        return None
    hs = pd.Series(h).reindex(px.index).fillna(0.0).astype("float64").clip(0.0, 1.0)
    nav = C.nav_series(hs, px)
    nav = nav / nav.iloc[0]
    color, lw, ls = CURVE_STYLES[role]
    if role == "最优组合策略" and row.get("inherited"):
        ls = ":"
    lab = CURVE_LABELS[role]
    if role == "最优单体策略":
        lab = f"{lab}（{row.get('short', '')}）"
    elif role == "最优组合策略" and not row.get("inherited"):
        lab = f"{lab}（{row.get('short', '')}）"
    elif role == "最优组合策略":
        lab = f"{lab}（沿用最优单体）"
    lab += f" · 今日 {_pct_pos(row.get('today'))}"
    return nav, color, lw, ls, lab


def _stage3_plt():
    """阶段三绘图统一样式（matplotlib Agg，中文字体）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def plot_leg_curves(leg, fc_rows, curves, px, out_png, layer_on=True):
    """阶段三：每标的一张四策略同尺净值图（基准 / 波动层叠加基准 / 最优单体 / 最优组合）。"""
    plt = _stage3_plt()
    import matplotlib.dates as mdates

    by_role = {r["role"]: r for r in fc_rows}
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    for role in ("基准策略", "波动层策略", "最优单体策略", "最优组合策略"):
        got = _curve_nav(role, by_role.get(role), curves, px)
        if got is None:
            continue
        nav, color, lw, ls, lab = got
        ax.plot(nav.index, nav.to_numpy(), color=color, lw=lw, ls=ls, label=lab)

    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    cutoff = max(((r.get("cutoff") or "") for r in fc_rows), default="") or "—"
    mode = "统一开自适应波动层口径" if layer_on else "关层对照口径"
    ax.set_title(f"{NAMES[leg]}（{leg}）· 四策略同尺净值走势（{mode}）\n"
                 f"行情截止 {cutoff} · 预热 300 根后的统计窗口 · 起点归 1",
                 fontsize=13, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    locator = mdates.AutoDateLocator(maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlim(px.index[0], px.index[-1])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.4, frameon=False, loc="upper left")
    foot = ("同尺口径：7 日锁仓 + 10pp 幅度阈值；空仓按年化 1.40% 货基计息；"
            "今日持仓 = 最新已收盘 bar 对应执行仓位。模拟结果，非投资建议。")
    fig.text(0.012, 0.015, foot, fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=130, facecolor="white")
    plt.close(fig)


def plot_grid_curves(grid_items, out_png, layer_on=True, head=None, ncol=4):
    """阶段三总图：七腿四策略同尺净值网格（版式参考 leg_rank_v2/layer_on/charts/_curves_grid.png）。

    grid_items: [(leg, fc_rows, curves, px), ...]，每腿四策略与单腿图完全同源同尺；
    末格留白放 Δ夏普排序（最优组合 vs 基准，选择段），与参考总图一致。
    """
    plt = _stage3_plt()
    import matplotlib.dates as mdates

    order = [it[0] for it in grid_items]
    nrow = int(np.ceil((len(order) + 1) / ncol))   # 额外 1 格给 Δ夏普排序
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.9 * nrow + 1.6))
    axes = np.atleast_1d(axes).ravel()
    codes = C.CODES

    rank, spans = [], []
    for ax, (leg, fc_rows, curves, px) in zip(axes, grid_items):
        by_role = {r["role"]: r for r in fc_rows}
        for role in CURVE_ROLES:
            got = _curve_nav(role, by_role.get(role), curves, px)
            if got is None:
                continue
            nav, color, lw, ls, _lab = got
            ax.plot(nav.index, nav.to_numpy(), color=color, lw=lw, ls=ls)
        ax.axhline(1.0, color="#cccccc", lw=0.7, ls=":")
        combo = by_role.get("最优组合策略") or {}
        base = by_role.get("基准策略") or {}
        dsh = combo.get("delta_sel")
        dsh = dsh if (dsh is not None and np.isfinite(dsh)) else float("nan")
        c_shp = "—" if combo.get("sharpe") is None else f"{combo['sharpe']:.2f}"
        b_shp = "—" if base.get("sharpe") is None else f"{base['sharpe']:.2f}"
        ax.set_title(f"{NAMES[leg]}（{codes.get(leg, leg)}）\n"
                     f"组合 {pct(combo.get('ann'))}/回撤 {pct(combo.get('mdd'))}/夏普 {c_shp}"
                     f" · Δ夏普 {sgn(dsh)}\n"
                     f"基准 {pct(base.get('ann'))}/回撤 {pct(base.get('mdd'))}/夏普 {b_shp}",
                     fontsize=8.3, loc="left", color="#1b2b3a")
        ax.set_ylabel("净值（起点 = 1）", fontsize=8.0)
        ax.grid(ls="--", lw=0.5, alpha=0.3)
        ax.tick_params(labelsize=7.4)
        span_y = (px.index[-1] - px.index[0]).days / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(
            base=5 if span_y > 15 else (2 if span_y > 8 else 1)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(px.index[0], px.index[-1])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        rank.append((leg, combo.get("short") or "—", dsh, combo.get("today")))
        spans.append((px.index[0], px.index[-1]))

    spare = list(axes[len(grid_items):])
    if spare:
        ax = spare[0]
        ax.axis("off")
        lines = ["Δ夏普排序（最优组合 vs 基准，选择段）", ""]
        for i, (leg, short, dsh, today) in enumerate(
                sorted(rank, key=lambda x: -x[2]), 1):
            verdict = "净增益" if dsh >= 0.10 else ("≈噪声" if dsh >= 0 else "负贡献")
            lines.append(f"{i}. {NAMES[leg]:6s} {dsh:+.2f}  今日 {_pct_pos(today)}  {verdict}")
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.0,
                color="#1b2b3a", linespacing=1.6, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")

    first = min(s[0] for s in spans)
    last = max(s[1] for s in spans)
    mode = "开层" if layer_on else "关层"
    fig.suptitle(f"{head or '七腿四策略同尺净值 · 总图'}（{mode}口径；"
                 f"{first.date()} ~ {last.date()}，各腿起点归 1；样本较短的腿从自身首根起）",
                 x=0.012, ha="left", y=0.985, fontsize=13.0,
                 color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.014,
             "口径：基准 / 自适应波动层叠加基准 / 最优单体 / 最优组合同尺对比；"
             "7 日锁仓 + 10pp 阈值 + 空仓 1.40% 货基；起点归 1；T+1 信号；"
             "模拟结果，非投资建议。",
             fontsize=7.4, color="#5b6b7a", linespacing=1.5, va="bottom")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.885, bottom=0.125,
                        hspace=0.52, wspace=0.24)
    # 总图图例（仅一处，避免每格重复）
    handles, labels = [], []
    grid_labels = {"基准策略": "基准（买入持有）", "波动层策略": "自适应波动层（叠加基准）",
                   "最优单体策略": "最优单体", "最优组合策略": "最优组合"}
    for role in CURVE_ROLES:
        color, lw, ls = CURVE_STYLES[role]
        handles.append(plt.Line2D([0], [0], color=color, lw=lw, ls=ls))
        labels.append(grid_labels[role])
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.052),
               fontsize=8.0, frameon=False, ncol=4)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=125, facecolor="white")
    plt.close(fig)


def build_daily_report(ledgers, layer_on=True, grid_chart=None):
    """阶段三：Markdown 每日操作报告。"""
    tag = "开层口径（统一叠加自适应波动层）" if layer_on else "关层口径（对照）"
    L = []
    L.append(f"# 阶段三 · 每日操作报告（{tag}）")
    L.append("")
    L.append(f"> 生成 {date.today()} · 口径 `doc/_strategy_rule.md` §14（阶段三）· "
             "由 `strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py` 同尺计算生成 · "
             "机械规则输出，非投资建议。")
    cutoffs = sorted({r.get("cutoff") for lg in ledgers
                      for r in lg.get("final_compare", []) if r.get("cutoff")})
    L.append(f"> 行情截止：**{'、'.join(cutoffs) if cutoffs else '—'}**。"
             "若行情未刷新到当前交易日，本文为缓存最新已收盘 bar 的机械结果；"
             "实际执行前请先更新行情并重跑。")
    L.append("")
    L.append("> 今日持仓 = 最新已收盘 bar 对应的实际执行仓位（`h[-1]`，已过 10pp 幅度阈值与 7 日锁仓）。"
             "每个标的给出三条推荐策略：自适应波动层（叠加基准）、最优单体策略、最优组合策略；"
             "基准策略（满仓买入持有）只作对照，不出推荐。")
    L.append("")
    L.append("## 0. 七腿总图")
    L.append("")
    L.append(f"![七腿四策略同尺净值总图]({grid_chart})")
    L.append("")
    L.append("> 七腿同尺对比总览（每格四条净值曲线 + 末格 Δ夏普排序），版式参考 "
             "同目录 `charts/_curves_grid.png`；各策略口径、今日持仓见下图与下表。")
    L.append("")
    L.append("## 1. 今日持仓一览（每标的 × 三条推荐策略）")
    L.append("")
    lines = []
    totals = {"波动层策略": 0.0, "最优单体策略": 0.0, "最优组合策略": 0.0}
    for lg in ledgers:
        fc = {r["role"]: r for r in lg.get("final_compare", [])}
        cells = []
        for role in ("波动层策略", "最优单体策略", "最优组合策略"):
            r = fc.get(role)
            if r is None:
                cells.append("—")
                continue
            if r.get("today") is not None:
                totals[role] += float(r["today"])
            if role == "波动层策略":
                nm = "叠加基准"
            elif r.get("inherited"):
                nm = "沿用最优单体"
            else:
                nm = r.get("short") or r.get("name") or ""
            cells.append(f"**{_pct_pos(r.get('today'))}**（{nm}）")
        leg_cut = "、".join(sorted({r.get("cutoff") for r in fc.values()
                                    if r.get("cutoff")})) or "—"
        lines.append([NAMES[lg["leg"]]] + cells + [leg_cut])
    L.append(fmt_table(
        ["标的", "自适应波动层（叠加基准）", "最优单体策略", "最优组合策略", "行情截止"],
        ["|---|---|---|---|---|"], lines))
    L.append("")
    L.append(f"> 单腿目标仓位简单合计：自适应波动层 {totals['波动层策略'] * 100:.1f}%、"
             f"最优单体 {totals['最优单体策略'] * 100:.1f}%、"
             f"最优组合 {totals['最优组合策略'] * 100:.1f}%"
             "（等权单腿口径、每腿上上限 100%，未做跨腿相关性约束，不是账户组合建议）。")
    L.append("")
    L.append("## 2. 逐标的三策略今日持仓明细")
    L.append("")
    for lg in ledgers:
        leg = lg["leg"]
        fc = lg.get("final_compare", [])
        fmap = {r["role"]: r for r in fc}
        L.append(f"### {NAMES[leg]}（{leg}）")
        L.append("")
        dlines = []
        for role in ("波动层策略", "最优单体策略", "最优组合策略"):
            r = fmap.get(role)
            if r is None:
                continue
            diff = r.get("diff")
            if diff is None:
                diff_txt = "—"
            elif abs(diff) < 1e-9:
                diff_txt = "0.0pp"
            else:
                diff_txt = f"{diff * 100:+.1f}pp"
            gate_txt = r.get("gate") or "—"
            if r.get("path"):
                gate_txt = f"{gate_txt}/{r['path']}"
            dlines.append([
                _role_label(role, r),
                _pct_pos(r.get("today")),
                diff_txt,
                r.get("last_change") or "—",
                pct(r.get("ann")), pct(r.get("mdd")),
                num(r.get("sharpe")), num(r.get("calmar")),
                pct(r.get("expo")),
                "—" if r.get("tpy") is None else f"{r['tpy']:.1f}",
                sgn(r.get("delta_sel"), 3), sgn(r.get("delta_hold"), 3),
                gate_txt, r.get("note", ""),
            ])
        L.append(fmt_table(
            ["策略", "今日持仓", "较前日", "最近调仓日", "年化", "最大回撤", "夏普",
             "Calmar", "平均仓位", "换手/年", "选择Δ", "留出Δ", "级别/路径", "说明"],
            ["|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"], dlines))
        b = fmap.get("基准策略")
        if b:
            L.append("")
            L.append(f"> 基准策略（满仓买入持有，不叠层）今日 {_pct_pos(b.get('today'))}，"
                     f"仅作对照；数据截止 {b.get('cutoff')}。")
        chart = lg.get("chart")
        if chart:
            L.append("")
            L.append(f"![{NAMES[leg]} 四策略同尺净值走势]({chart})")
        L.append("")
    L.append("## 3. 口径与边界")
    L.append("")
    L.append("1. **今日持仓口径**：最新已收盘 bar 对应的实际执行仓位（`h[-1]`，已过 10pp 幅度阈值与 7 日锁仓、"
             "空仓按年化 1.40% 货基计息）；报告已标注各标的行情截止日。")
    L.append("2. **三条策略来源**：自适应波动层（叠加基准）= 买入持有 × 第 5 节组件 2 的自适应波动层系数"
             "（逐腿冻结两档 TV），仅作对照；最优单体 = 阶段一定级最高者（配置优先，同级按选择段 ΔSharpe 最高）；"
             "最优组合 = 阶段二按（留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序排第 1 的达标项，"
             "无达标组合项时沿用最优单体并在表/图中标注。")
    L.append("3. **单腿目标不是账户组合**：各腿合计不等于账户整体风险敞口，跨腿相关性、总杠杆与同时持仓上限"
             "不在本规则内。")
    L.append("4. **口径隔离**：开层（默认）与关层（`--off`）各自出报告与图，文件名以 `_off` 区分，不得混用。")
    L.append("5. **四策略图**：每标的一张 PNG，同坐标系绘制基准、自适应波动层（叠加基准）、最优单体、最优组合四条净值曲线，"
             "起点归 1、预热 300 根后的统计窗口；最优组合沿用最优单体时曲线与最优单体重合（虚线标注）。")
    L.append("")
    return "\n".join(L)


def build_daily_payload(ledgers, layer_on=True, grid_chart=None):
    """阶段三机读产物（JSON）。"""
    legs = []
    for lg in ledgers:
        fc = lg.get("final_compare", [])
        fmap = {r["role"]: r for r in fc}
        recs = []
        for role in ("波动层策略", "最优单体策略", "最优组合策略"):
            r = fmap.get(role)
            if r is None:
                continue
            recs.append(dict(
                role=role, label=_role_label(role, r),
                strategy=r.get("short"), name=r.get("name"),
                today=r.get("today"), prev=r.get("prev"), diff=r.get("diff"),
                last_change=r.get("last_change"), inherited=bool(r.get("inherited")),
                ann=r.get("ann"), mdd=r.get("mdd"), sharpe=r.get("sharpe"),
                calmar=r.get("calmar"), expo=r.get("expo"), tpy=r.get("tpy"),
                delta_sel=r.get("delta_sel"), delta_hold=r.get("delta_hold"),
                gate=r.get("gate"), path=r.get("path"), note=r.get("note"),
            ))
        leg_cut = max((r.get("cutoff") or "" for r in fc), default="") or None
        legs.append(dict(
            leg=lg["leg"], name=NAMES[lg["leg"]], cutoff=leg_cut,
            chart=lg.get("chart"), recommendations=recs, compare=fc,
        ))
    all_cut = sorted({x["cutoff"] for x in legs if x.get("cutoff")})
    return dict(
        stage=3, mode="open" if layer_on else "off", layer_on=bool(layer_on),
        generated=str(date.today()), rule="doc/_strategy_rule.md",
        as_of=all_cut[-1] if all_cut else None, cutoffs=all_cut,
        grid_chart=grid_chart, legs=legs,
    )


def main(layer_on=True):
    eng = C.Engines()                      # 关层加载；叠加在脚本里显式完成
    rows, combo_rows, ledgers, grid_items = [], [], [], []
    sfx = "" if layer_on else "_off"
    P = _out_paths(layer_on)          # 开层/关层产物分目录
    for leg in LEGS:
        print(f"[leg_rank_v2] {leg} ...", flush=True)
        ctx = evaluate_leg(leg, eng, rows, layer_on)
        crows, ledger = evaluate_combo(leg, rows, ctx, layer_on)
        combo_rows += crows
        chart_name = f"_curves_{leg}{sfx}.png"
        plot_leg_curves(leg, ledger.get("final_compare", []),
                        ctx.get("final_curves", {}), ctx["px"],
                        os.path.join(P["chart_dir"], chart_name), layer_on)
        # 报告与 JSON 中的图路径相对报告所在目录（_HERE），统一用正斜杠
        ledger["chart"] = "charts/" + chart_name
        grid_items.append((leg, ledger.get("final_compare", []),
                           ctx.get("final_curves", {}), ctx["px"]))
        ledgers.append(ledger)
        print(f"[leg_rank_v2]   stage2 {leg}: {len(crows)} candidates, "
              f"adopted={ledger.get('adopted')}", flush=True)
    grid_name = f"_curves_grid{sfx}.png"
    plot_grid_curves(grid_items, os.path.join(P["chart_dir"], grid_name), layer_on,
                     head="七腿四策略同尺净值 · 总图")
    grid_chart = "charts/" + grid_name
    out_md, out_jsonl = P["md"], P["jsonl"]
    out_combo = out_jsonl.replace(".jsonl", "_combo.jsonl")
    out_daily_md, out_daily_json = P["daily_md"], P["daily_json"]
    with io.open(out_md, "w", encoding="utf-8") as f:
        f.write(build_md(rows, layer_on, combo_rows, ledgers))
    with io.open(out_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with io.open(out_combo, "w", encoding="utf-8") as f:
        for lg in ledgers:
            f.write(json.dumps(lg, ensure_ascii=False, sort_keys=True) + "\n")
        for r in combo_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with io.open(out_daily_md, "w", encoding="utf-8") as f:
        f.write(build_daily_report(ledgers, layer_on, grid_chart))
    with io.open(out_daily_json, "w", encoding="utf-8") as f:
        json.dump(build_daily_payload(ledgers, layer_on, grid_chart), f,
                  ensure_ascii=False, indent=1)
    n_conf = sum(1 for r in rows if r["tier"] == "配置")
    n_adopt = sum(1 for r in combo_rows if r["tier"] == "采纳")
    print(f"[leg_rank_v2] 阶段一 {len(rows)} 条（配置 {n_conf}）；"
          f"阶段二候选 {len(combo_rows)} 条（采纳 {n_adopt}）→ {out_md}")
    print(f"[leg_rank_v2] 阶段三每日操作报告 → {out_daily_md}")
    return rows, combo_rows


if __name__ == "__main__":
    main(layer_on=("--off" not in sys.argv))
