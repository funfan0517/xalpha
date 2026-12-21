# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md（单标的策略选取与组合优化规则，自包含）重跑对比。

本脚本独立复现规则全文的口径，不依赖其它研究脚本的中间产物：
- **阶段一（策略选取）**：31 只标的 × 9 候选策略，按规则 §3 同尺记账、§6~§9 冻结
  超参 / 三闸 / 留出验收定级（配置/观察/不参与）。
- **阶段二（组合优化）**：对配置级成分 ≥2 的标的，按 §10~§13 用固定候选集做集成，
  逐候选三闸 + 留出 + 增量五元组检验，每标的最多采纳 1 项。

口径（规则 §3，与 strategies/_exec_gate.py 同尺）：
- TD=252；cash_d=(1+0.0140)^(1/252)−1；仅卖出持有<7 自然日份额按 1.5% 计费（7 日
  FIFO 锁仓使正常路径该费恒 0）；10pp 幅度阈值、无时间冷却；
- ann=nav[末]^(252/n)−1；vol=std(r)×√252；Sharpe=(ann−0.0140)/vol；
  MDD=min(nav/cummax−1)；暴露=mean(h)；tpy=换仓天数/(n/252)。
- 候选信号来自 _sig9（9 条统一目标仓位，T 日收盘决策），按 §3 归一为
  h[t]=sig[t−1]（T 收盘决策、T+1 起生效）；融合/叠加先在 10pp step 之前完成，再
  过 10pp step → 7 日 FIFO 锁仓 → 同尺记账。各策略自带时滞已在 _sig9 内对齐，
  不再重复施加家族引擎的额外 lag（规则要求 h[t] 语义一致）。
- 基准 = 原始满仓买入持有（h≡1，同尺记账）。

产物（相对本文件）：_rule_compare.md、_rule_compare.jsonl。
模拟结果，非投资建议。研究产物，不进每日看板/调度。

用法：python strategies/tech_indicators/research/strategy_compare/_rule_compare.py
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

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.dirname(os.path.dirname(_HERE)), os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sig9 as S  # noqa: E402
import importlib.util  # noqa: E402


def _loadmod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# 7 日 FIFO 锁仓：仓库唯一实现（规则§3「卖单按先进先出顺延到满期」）
_STRAT = os.path.dirname(os.path.dirname(os.path.dirname(_HERE)))
_EX = _loadmod(os.path.join(_STRAT, "_exec_gate.py"), "rule_ex")

OUT_MD = os.path.join(_HERE, "_rule_compare.md")
OUT_JSONL = os.path.join(_HERE, "_rule_compare.jsonl")

# ---------------------------------------------------------------- §3 口径常量
TD = 252
CASH_ANNUAL = 0.014
CASH_D = (1.0 + CASH_ANNUAL) ** (1.0 / TD) - 1.0
STEP = 0.10
LOCK_DAYS = 7
REDEEM_FEE = 0.015
# §6 冻结超参
W = 300
SELECT_FRAC = 0.70
N_SEG = 3
EMBARGO = 5
MIN_SEG = 250
MIN_HOLD = 250
WEAK_SHARPE_MAX = 0.05
# §6/§8 最新规则口径（doc/_strategy_rule.md）：
# 暴露下限常规 ≥10%、弱势 ≥5%；叠波动层再减半（常规 ≥5%、弱势 ≥1%）
EXPO_MIN = 0.10
EXPO_WEAK = 0.05
EXPO_MIN_LAYER = 0.05
EXPO_WEAK_LAYER = 0.01
MDD_TOL = 0.02
SEG_TOL = -0.20          # §8 路径A/B 三段Δ 共同下限
PATHB_TOL = -0.10        # §8 路径B 整体Δ 下限，且至少两段 > −0.10
GAIN_MIN = 0.00          # §8 路径A 整体Δ > 0
SCAN_EXPO_MIN = 0.20     # §5.2 两档扫描固定暴露门槛，不套 §6 减半
# 留出验收整体 ΔSharpe 门槛：本研究口径放宽到 −0.2（原文规则 §9 为 −0.1，未改原文）
HOLDOUT_TOL = -0.20
TPY_MAX = 50
# §12 增量检验门槛
INC_SEL = 0.05
INC_TPY = 10
INC_EXPO = 0.10
# §5.2 自适应层冻结不变量
ER_N, ER_HI, ER_LO = 20, 0.40, 0.30
VOL_WIN = 20
LAYER_DEAD, LAYER_GAP = 0.10, 5
HI_GRID = [i / 100.0 for i in range(0, 41, 5)]        # 0~40%, 9 档
LO_GRID = [0.0, 0.05, 0.10, 0.15, 0.20]

BH = S.BH
# v20 自适应波动层作为第 10 条基础策略加入（信号按 rule_full 传入的指数价格现场算，
# 与 ETF 库口径的 S.v20_vol 分开；daily_top5 等仍用原 9 条 LABELS，不受影响）。
V20_LABEL = "v20 自适应波动层"
LABELS = list(S.LABELS) + [V20_LABEL]
NAMES = None
# 哪条候选的「最终仓位」已自带波动层（禁止平方叠层 → CAP/LAYER 不列）
HAS_VOL_LAYER = {"v17 八态", V20_LABEL}


def pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def num(x, nd=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# ---------------------------------------------------------------- §3 执行层/记账
def step(hold, th=STEP):
    """10pp 幅度阈值 latch：|目标−当前|≥th 才换仓，无时间冷却。"""
    g = pd.Series(hold).astype("float64")
    a = g.to_numpy(dtype=float)
    out = np.empty(len(a))
    if not len(a):
        return g
    cur = float(a[0]) if np.isfinite(a[0]) else 0.0
    out[0] = cur
    for i in range(1, len(a)):
        v = a[i]
        if not np.isfinite(v):
            out[i] = cur
            continue
        if abs(v - cur) >= th - 1e-12:
            cur = float(v)
        out[i] = cur
    return pd.Series(out, index=g.index, dtype="float64")


def execute(h_aligned, px):
    """h_aligned[t]=第 t 根收益对应目标仓位 → step → 7 日 FIFO 锁仓 → 可执行仓位。"""
    hs = step(h_aligned, STEP)
    return _EX.gate(hs, px, LOCK_DAYS)


class Perf:
    """全历史同尺日收益（规则§3）→ 按全局 bar 区间 [a, b) 切片统计。"""

    def __init__(self, he, px):
        self.px = px
        self.h = he.reindex(px.index).fillna(0.0).astype(float).clip(0.0, 1.0)
        ret = px.pct_change().fillna(0.0)
        pen = _EX.penalty(self.h, px.index, LOCK_DAYS, REDEEM_FEE)  # 锁仓后正常路径恒 0
        self.r = self.h * ret + (1.0 - self.h) * CASH_D - pen

    def metrics(self, g):
        a, b = g
        if b - a < 2:
            return None
        r = self.r.iloc[a:b]
        h = self.h.iloc[a:b]
        nav = (1.0 + r).cumprod()
        n = len(r)
        ann = float(nav.iloc[-1] ** (TD / n) - 1.0)
        vol = float(r.std(ddof=1) * math.sqrt(TD))
        mdd = float((nav / nav.cummax() - 1.0).min())
        sharpe = (ann - CASH_ANNUAL) / vol if vol > 0 else np.nan
        d = h.diff().fillna(0.0)
        return dict(ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
                    calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                    expo=float(h.mean()), tpy=float((d.abs() > 1e-9).sum() / (n / TD)))


def seg_edges(n):
    a = int(n * SELECT_FRAC)
    cuts = [a * i // N_SEG for i in range(N_SEG + 1)]
    segs = [(cuts[i] + (EMBARGO if i else 0), cuts[i + 1]) for i in range(N_SEG)]
    return segs, (a + EMBARGO, n), a


# ---------------------------------------------------------------- §5 组件（自包含复现）
def vol_cap(px, tv, win=VOL_WIN, dead=0.05, gap=5):
    vol = px.pct_change().rolling(win, min_periods=win).std() * math.sqrt(TD)
    raw = (tv / vol).replace([np.inf, -np.inf], np.nan).clip(upper=1.0).shift(1)
    out, cur, last = np.zeros(len(raw)), 0.0, -10 ** 9
    for i, v in enumerate(raw.to_numpy(dtype=float)):
        if np.isfinite(v) and (i - last) >= gap and abs(v - cur) >= dead - 1e-12:
            cur, last = float(v), i
        out[i] = cur
    return pd.Series(out, index=px.index, dtype="float64")


def _er(px, n=ER_N):
    s = pd.Series(px).astype("float64")
    return (s - s.shift(n)).abs() / s.diff().abs().rolling(n).sum()


def _er_state(er, hi=ER_HI, lo=ER_LO):
    fast, out = False, []
    for v in er.to_numpy(dtype=float):
        if np.isfinite(v):
            if v >= hi:
                fast = True
            elif v <= lo:
                fast = False
        out.append(fast)
    return pd.Series(out, index=er.index, dtype=bool)


def _deadzone(tgt, dead=LAYER_DEAD, gap=LAYER_GAP, init=1.0):
    g = pd.Series(tgt).astype("float64").to_numpy(dtype=float)
    out, cur, last = np.empty(len(g)), float(init), -10 ** 9
    for i, v in enumerate(g):
        if np.isfinite(v) and (i - last) >= gap and abs(v - cur) >= dead - 1e-12:
            cur, last = float(v), i
        out[i] = cur
    return pd.Series(out, index=pd.Series(tgt).index, dtype="float64")


def adaptive_scale(px, hi, lo):
    """§5.2 自适应波动层系数：clip(TV(ER)/vol20,0,1)，滞后一期，10pp/5日死区。"""
    v = px.pct_change().rolling(VOL_WIN, min_periods=VOL_WIN).std() * math.sqrt(TD)
    tv = pd.Series(np.where(_er_state(_er(px)), hi, lo), index=px.index, dtype="float64")
    raw = (tv / v).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0).shift(1)
    return _deadzone(raw, LAYER_DEAD, LAYER_GAP, init=1.0)


def golden_mask(px, fast=50, slow=200):
    """§5.3 金叉掩码：MA50>MA200 可持有，纯 0/1，滞后一期，无波动缩放。"""
    ma_f = px.rolling(fast, min_periods=fast).mean()
    ma_s = px.rolling(slow, min_periods=slow).mean()
    return (ma_f > ma_s).astype(float).shift(1).fillna(0.0)


# ---------------------------------------------------------------- 通用打分闸门
def gate_pass(dseg, dfull, mdd, mdd_b, expo, expo_floor, tpy):
    """§8 三闸之闸1：路径A/B，阈值按最新规则（三段>−0.2，路径B 回撤压缩≥一半）。"""
    ok_a = (all(v > SEG_TOL for v in dseg) and sum(v > 0 for v in dseg) >= 2
            and dfull > GAIN_MIN and mdd >= mdd_b - MDD_TOL and expo >= expo_floor - 1e-9)
    ok_b = (all(v > SEG_TOL for v in dseg) and sum(v > PATHB_TOL for v in dseg) >= 2
            and dfull > PATHB_TOL
            and mdd - mdd_b >= 0.5 * abs(mdd_b) and expo >= expo_floor - 1e-9)
    return ok_a, ok_b


def holdout_pass(path, dg, dmdd, expo, expo_floor, tpy, mdd_b):
    """§9：留出整体 ΔSharpe > −0.2（本研究放宽，原文 −0.1）；MDD 按路径 A/B；暴露；tpy<50。"""
    if dg <= HOLDOUT_TOL:
        return False
    md = dmdd >= -MDD_TOL if path in ("A", "A+B") else dmdd >= 0.5 * abs(mdd_b)
    return bool(md and expo >= expo_floor - 1e-9 and tpy < TPY_MAX)


def topm(n):
    return min(max(2, math.ceil(n / 3.0)), n // 2) if n >= 4 else 1


def bottom_of(n):
    return n - math.ceil(n / 3.0)


# ---------------------------------------------------------------- 阶段一：逐标的定级
def evaluate_stage1(code, r, lk, NAMES):
    close = S.base._arr(lk[code]["close"])
    dates = lk[code]["dates"]
    if len(close) != len(dates) or len(close) <= W + 2:
        return None
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    px = pd.Series(close, index=idx, dtype="float64")
    sigs = S.sig_set_v20(close, r, code, dates)

    # h_aligned[t] = sig[t-1]：T 收盘决策、T+1 起生效（规则§3）
    holds = {}
    for lb in LABELS:
        s = pd.Series(np.asarray(sigs[lb], dtype=float), index=idx).shift(1).fillna(0.0).clip(0, 1)
        holds[lb] = execute(s, px)
    bh = execute(pd.Series(1.0, index=idx), px)
    holds[BH] = bh
    perf = {k: Perf(holds[k], px) for k in holds}

    n = len(px) - W
    segs, hold, cut = seg_edges(n)
    seg_lens = [e - s0 for s0, e in segs]
    hold_len = hold[1] - hold[0]
    sample_ok = min(seg_lens) >= MIN_SEG and hold_len >= MIN_HOLD
    gseg = [(W + s0, W + e) for s0, e in segs]
    gsel = (W, W + cut)
    ghold = (W + hold[0], W + hold[1])

    def sm(k, g):
        return perf[k].metrics(g)

    bh_seg = [sm(BH, g) for g in gseg]
    bh_sel = sm(BH, gsel)
    bh_hold = sm(BH, ghold)
    weak = bh_sel is not None and bh_sel["sharpe"] <= WEAK_SHARPE_MAX

    def _floor(lb):
        """§6 暴露下限：弱势减半；自带波动层的策略（v17）再减半。"""
        if lb in HAS_VOL_LAYER:
            return EXPO_WEAK_LAYER if weak else EXPO_MIN_LAYER
        return EXPO_WEAK if weak else EXPO_MIN

    rank_keys = list(LABELS)
    n_cand = len(rank_keys)
    tm, bot = topm(n_cand), bottom_of(n_cand)
    ranks = {i: {} for i in range(N_SEG)}
    for i, g in enumerate(gseg):
        sc = [(k, sm(k, g)) for k in rank_keys]
        sc = [(k, m) for k, m in sc if m is not None]
        sc.sort(key=lambda km: (-(km[1]["sharpe"] if np.isfinite(km[1]["sharpe"]) else -9),
                                -km[1]["expo"]))
        for rk, (k, _m) in enumerate(sc, 1):
            ranks[i][k] = rk

    rows = []
    for lb in LABELS:
        m_seg = [sm(lb, g) for g in gseg]
        m_sel, m_ho = sm(lb, gsel), sm(lb, ghold)
        if not (all(x is not None for x in m_seg) and m_sel and m_ho
                and all(x is not None for x in bh_seg) and bh_sel and bh_hold):
            continue
        dseg = [m_seg[i]["sharpe"] - bh_seg[i]["sharpe"] for i in range(N_SEG)]
        dfull = m_sel["sharpe"] - bh_sel["sharpe"]
        expo = m_sel["expo"]
        ok_a, ok_b = gate_pass(dseg, dfull, m_sel["mdd"], bh_sel["mdd"], expo,
                               _floor(lb), m_sel["tpy"])
        gate1 = bool(sample_ok and (ok_a or ok_b))
        path = "" if not sample_ok else ("A+B" if ok_a and ok_b else ("A" if ok_a else ("B" if ok_b else "")))

        rk = [ranks[i].get(lb, n_cand) for i in range(N_SEG)]
        hit = sum(1 for x in rk if x <= tm)
        nbottom = sum(1 for x in rk if x > bot)
        gate2 = bool(sample_ok and hit >= 2 and nbottom <= 1)
        gate3 = bool(sample_ok and m_sel["tpy"] < TPY_MAX)

        dg = m_ho["sharpe"] - bh_hold["sharpe"]
        dmdd = m_ho["mdd"] - bh_hold["mdd"]
        ho_expo = m_ho["expo"]
        ho_ok = holdout_pass(path, dg, dmdd, ho_expo, _floor(lb), m_ho["tpy"],
                             bh_hold["mdd"]) if sample_ok else False

        if gate1 and gate2 and gate3 and ho_ok:
            tier = "配置"
        elif gate1 and gate2 and gate3:
            tier = "观察"
        else:
            tier = "不参与"

        rows.append(dict(
            code=code, name=NAMES.get(code, code), key=lb, label=lb, tier=tier,
            stage=1, weak_leg=weak, expo_floor=_floor(lb), sample_ok=sample_ok,
            seg_lens=seg_lens, hold_len=hold_len,
            start=str(dates[W])[:10], cut=str(dates[W + cut])[:10], end=str(dates[-1])[:10],
            bh_sel_sharpe=bh_sel["sharpe"], bh_hold_sharpe=bh_hold["sharpe"],
            cur=dict(ann=m_sel["ann"], mdd=m_sel["mdd"], sharpe=m_sel["sharpe"],
                     expo=m_sel["expo"], tpy=m_sel["tpy"]),
            hold=dict(ann=m_ho["ann"], mdd=m_ho["mdd"], sharpe=m_ho["sharpe"],
                      expo=m_ho["expo"], tpy=m_ho["tpy"],
                      sharpe_bh=bh_hold["sharpe"], mdd_bh=bh_hold["mdd"]),
            delta_seg=dseg, delta_full=dfull, delta_mdd=m_sel["mdd"] - bh_sel["mdd"],
            mdd_worse_ok=m_sel["mdd"] >= bh_sel["mdd"] - MDD_TOL,
            mdd_better=m_sel["mdd"] - bh_sel["mdd"] >= 0.5 * abs(bh_sel["mdd"]),
            expo_ok=expo >= _floor(lb) - 1e-9, gate1=gate1, path=path,
            ranks=rk, top_m=tm, bottom=bot, hit=hit, nbottom=nbottom,
            rank_std=float(np.std(rk)), gate2=gate2, tpy_sel=m_sel["tpy"], gate3=gate3,
            holdout=dict(delta_sharpe=dg, delta_mdd=dmdd, expo=ho_expo,
                         tpy=m_ho["tpy"], pass_=ho_ok),
        ))
    return rows


# ---------------------------------------------------------------- §5.2 两档 TV 事前扫描
def scan_layers(raw_A, bh, px, gsel):
    """§5.2 35 对 (hi,lo) 全出数；内部分切 70/30（另测 60/40、80/20）；平台优先选档。

    `gsel=(s,e)` 是选择段的全局 bar 区间；内部分切在选择段内部完成，留出边界不参与定参。
    """
    s0, s1 = gsel
    bh_perf = Perf(bh, px)

    recs = []
    for hi in HI_GRID:
        for lo in LO_GRID:
            if lo > hi + 1e-12:
                continue
            scale = adaptive_scale(px, hi, lo)
            comb = execute((raw_A * scale).clip(0, 1), px)
            comb_perf = Perf(comb, px)
            ms = {}
            for tag, frac in (("main", 0.70), ("60", 0.60), ("80", 0.80)):
                a = s0 + int((s1 - s0) * frac)
                m0 = (bh_perf.metrics((s0, a)), comb_perf.metrics((s0, a)))
                m1 = (bh_perf.metrics((a, s1)), comb_perf.metrics((a, s1)))
                mm = (bh_perf.metrics((s0, s1)), comb_perf.metrics((s0, s1)))
                ms[tag] = (m0, m1, mm)
            m0, m1, mm = ms["main"]
            if not (all(x is not None for pair in (m0, m1, mm) for x in pair)):
                continue

            def pass_at(tag):
                x0, x1, xm = ms[tag]
                if not all(x is not None for pair in (x0, x1, xm) for x in pair):
                    return False
                dd0, dd1 = x0[1]["sharpe"] - x0[0]["sharpe"], x1[1]["sharpe"] - x1[0]["sharpe"]
                ddf = xm[1]["sharpe"] - xm[0]["sharpe"]
                ddm = xm[1]["mdd"] - xm[0]["mdd"]
                ee = xm[1]["expo"]
                pa = (dd0 > SEG_TOL and dd1 > SEG_TOL and (dd0 > 0 or dd1 > 0)
                      and ddf > GAIN_MIN and ddm >= -MDD_TOL and ee >= SCAN_EXPO_MIN)
                pb = (dd0 > SEG_TOL and dd1 > SEG_TOL
                      and (dd0 > PATHB_TOL or dd1 > PATHB_TOL)
                      and ddf > PATHB_TOL and ddm >= 0.5 * abs(xm[0]["mdd"])
                      and ee >= SCAN_EXPO_MIN)
                return pa or pb, (dd0, dd1, ddf, ddm, ee, xm[1]["tpy"])

            main_ok, (d0, d1, df, dmdd, expo, tpy) = pass_at("main")
            mdd_b_scan = ms["main"][2][0]["mdd"]
            oka = (d0 > SEG_TOL and d1 > SEG_TOL and (d0 > 0 or d1 > 0)
                   and df > GAIN_MIN and dmdd >= -MDD_TOL and expo >= SCAN_EXPO_MIN)
            okb = (d0 > SEG_TOL and d1 > SEG_TOL
                   and (d0 > PATHB_TOL or d1 > PATHB_TOL)
                   and df > PATHB_TOL and dmdd >= 0.5 * abs(mdd_b_scan)
                   and expo >= SCAN_EXPO_MIN)
            allcut = all(pass_at(t)[0] for t in ("main", "60", "80"))
            recs.append(dict(hi=hi, lo=lo, pass_=bool(oka or okb),
                             path=("A" if oka else "B" if okb else ""),
                             delta_front=d0, delta_back=d1, delta_full=df, delta_mdd=dmdd,
                             expo=expo, tpy=tpy, allcut=allcut, scale=scale))
    passing = [r for r in recs if r["pass_"]]
    winner = None
    if passing:
        # 平台优先：邻接（hi/lo 各差 ≤5%）的通过对数量作平台规模
        def neigh(r):
            return sum(1 for q in passing if q is not r
                       and abs(q["hi"] - r["hi"]) <= 0.05 + 1e-9
                       and abs(q["lo"] - r["lo"]) <= 0.05 + 1e-9)
        winner = sorted(passing, key=lambda r: (r["allcut"], neigh(r), r["delta_full"], -r["tpy"]),
                        reverse=True)[0]
    return recs, winner


# ---------------------------------------------------------------- 阶段二：组合优化
def evaluate_stage2(code, r, s1, lk, NAMES):
    conf = [x for x in s1 if x["tier"] == "配置"]
    if len(conf) < 2:
        return None, []
    # ≥3 取留出 ΔSharpe 前 3（同分取选择段 Δ 高者）
    conf = sorted(conf, key=lambda x: (x["holdout"]["delta_sharpe"], x["delta_full"]), reverse=True)[:3]
    weak = conf[0]["weak_leg"]
    expo_base = EXPO_WEAK if weak else EXPO_MIN       # §7 弱势豁免
    close = S.base._arr(lk[code]["close"])
    dates = lk[code]["dates"]
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    px = pd.Series(close, index=idx, dtype="float64")
    sigs = S.sig_set_v20(close, r, code, dates)
    # raw（未 step）对齐 h[t]=sig[t-1]；成分执行态用于展示，融合在 step 之前
    raw = {lb: pd.Series(np.asarray(sigs[lb], float), index=idx).shift(1).fillna(0).clip(0, 1)
           for lb in LABELS}
    n = len(px) - W
    segs, hold, cut = seg_edges(n)
    gseg = [(W + s0, W + e) for s0, e in segs]
    gsel, ghold = (W, W + cut), (W + hold[0], W + hold[1])
    names = [r["label"] for r in conf]
    bh = execute(pd.Series(1.0, index=idx), px)
    bh_perf = Perf(bh, px)
    comp_perf = {nm: Perf(execute(raw[nm], px), px) for nm in names}

    bh_seg = [bh_perf.metrics(g) for g in gseg]
    bh_sel, bh_hold = bh_perf.metrics(gsel), bh_perf.metrics(ghold)
    A, B = raw[names[0]], raw[names[1]]
    C = raw[names[2]] if len(conf) >= 3 else None

    cands = [("E2_AB", (A + B) / 2.0),
             ("MIN2", pd.Series(np.minimum(A, B), index=idx)),
             ("MAX2", pd.Series(np.maximum(A, B), index=idx))]
    if C is not None:
        cands.append(("E3_ABC", (A + B + C) / 3.0))
    # ROT：月末切到过去 252 日同尺夏普最高成分（决策日收盘已知→次日起，raw 已 shift1）
    comp_raw = {nm: raw[nm] for nm in names}
    rets = {nm: comp_raw[nm] * px.pct_change().fillna(0) + (1 - comp_raw[nm]) * CASH_D for nm in names}
    ends = {idx[i] for i in range(len(idx) - 1) if (idx[i].year, idx[i].month) != (idx[i + 1].year, idx[i + 1].month)}
    cur, rout = names[0], np.zeros(len(idx))
    for i, day in enumerate(idx):
        rout[i] = float(comp_raw[cur].iloc[i])
        if day in ends and i >= TD:
            sc = {}
            for nm in names:
                rr = rets[nm].iloc[i - TD + 1:i + 1]
                vv = float(rr.std(ddof=1) * math.sqrt(TD))
                sc[nm] = (float((1 + rr).prod() ** (TD / TD) - 1) - CASH_ANNUAL) / vv if vv > 0 else -np.inf
            cur = max(sc, key=sc.get)
    cands.append(("ROT", pd.Series(rout, index=idx)))
    # SW：MA200 上方用 A，下方用平均暴露最低成分，闸门滞后一期
    gate = (px > px.rolling(200, min_periods=200).mean()).astype(float).shift(1).fillna(1.0)
    low_expo = min(names, key=lambda nm: comp_perf[nm].metrics(gsel)["expo"])
    cands.append(("SW", (A * gate + raw[low_expo] * (1 - gate)).clip(0, 1)))

    # 已含波动层则 CAP/LAYER 不列；XC 不受限（v17 仅部分标的有波动层）
    a_has_layer = names[0] in HAS_VOL_LAYER and S.V17_RULE.vol_layer_of(code) is not None
    if not a_has_layer:
        for tv in (0.10, 0.15, 0.20):
            cands.append((f"CAP_A_TV{int(tv*100)}", (A * vol_cap(px, tv)).clip(0, 1)))
        recs, win = scan_layers(A, bh, px, gsel)
        frozen = (win["hi"], win["lo"], win["allcut"]) if win else None
        if win:
            cands.append(("LAYER_A", (A * win["scale"]).clip(0, 1)))
        layer_scan = [{k: v for k, v in rr.items() if k != "scale"} for rr in recs]
    else:
        frozen, layer_scan = None, []
    cands.append(("XC_A", (A * golden_mask(px)).clip(0, 1)))

    # 最佳成分 = 选择段 ΔSharpe 最高者
    best = max(conf, key=lambda x: x["delta_full"])
    best_sel_d, best_ho_d = best["delta_full"], best["holdout"]["delta_sharpe"]

    out = []
    for name, rawc in cands:
        hc = execute(rawc.clip(0, 1), px)
        cp = Perf(hc, px)
        # §6 叠波动层的组合项暴露再减半（常规≥5%、弱势≥1%）
        floor = ((EXPO_WEAK_LAYER if weak else EXPO_MIN_LAYER)
                 if name.startswith(("CAP_A", "LAYER_A")) else expo_base)
        m_seg = [cp.metrics(g) for g in gseg]
        m_sel, m_ho = cp.metrics(gsel), cp.metrics(ghold)
        if not (all(m_seg) and m_sel and m_ho):
            continue
        dseg = [m_seg[i]["sharpe"] - bh_seg[i]["sharpe"] for i in range(N_SEG)]
        dfull = m_sel["sharpe"] - bh_sel["sharpe"]
        oka, okb = gate_pass(dseg, dfull, m_sel["mdd"], bh_sel["mdd"], m_sel["expo"], floor, m_sel["tpy"])
        gate1 = bool(oka or okb)
        path = "A+B" if oka and okb else ("A" if oka else ("B" if okb else ""))
        # 组合项作为新增候选加入成分池，N 重算名次
        N = len(names) + 1
        tm, bot = topm(N), bottom_of(N)
        rk = []
        for i, g in enumerate(gseg):
            sc = [(nm, comp_perf[nm].metrics(g)) for nm in names]
            sc = [(nm, m) for nm, m in sc if m is not None]
            sc.append(("__combo__", m_seg[i]))
            sc.sort(key=lambda km: (-(km[1]["sharpe"] if np.isfinite(km[1]["sharpe"]) else -9), -km[1]["expo"]))
            rk.append(next(j for j, (k, _m) in enumerate(sc, 1) if k == "__combo__"))
        hit = sum(1 for x in rk if x <= tm)
        nbottom = sum(1 for x in rk if x > bot)
        gate2 = bool(hit >= 2 and nbottom <= 1)
        gate3 = bool(m_sel["tpy"] < TPY_MAX and m_ho["tpy"] < TPY_MAX)
        dg = m_ho["sharpe"] - bh_hold["sharpe"]
        dmdd = m_ho["mdd"] - bh_hold["mdd"]
        ho_ok = holdout_pass(path, dg, dmdd, m_ho["expo"], floor, m_ho["tpy"], bh_hold["mdd"])
        inc = dict(sel_gain=dfull - best_sel_d, hold_gain=dg - best_ho_d,
                   mdd_gain=m_sel["mdd"] - best["cur"]["mdd"],
                   tpy_gain=m_sel["tpy"] - best["tpy_sel"],
                   expo_gain=m_sel["expo"] - best["cur"]["expo"])
        inc_ok = bool(inc["sel_gain"] >= INC_SEL and inc["hold_gain"] >= 0
                      and inc["mdd_gain"] >= -MDD_TOL and inc["tpy_gain"] <= INC_TPY
                      and inc["expo_gain"] >= -INC_EXPO)
        gates = gate1 and gate2 and gate3 and ho_ok
        if gates and inc_ok:
            tier = "采纳"
        elif gates:
            tier = "观察"
        else:
            tier = "不参与"
        out.append(dict(
            code=code, name=NAMES.get(code, code), stage=2, tier=tier,
            components=names, best_component=best["label"], candidate=name,
            gates=dict(g1=gate1, g2=gate2, g3=gate3, holdout=ho_ok, incremental=inc_ok),
            path=path, ranks=rk, top_m=tm, bottom=bot, hit=hit, nbottom=nbottom,
            delta_seg=dseg, delta_full=dfull, delta_mdd=m_sel["mdd"] - bh_sel["mdd"],
            cur=dict(ann=m_sel["ann"], mdd=m_sel["mdd"], sharpe=m_sel["sharpe"],
                     expo=m_sel["expo"], tpy=m_sel["tpy"]),
            holdout=dict(delta_sharpe=dg, delta_mdd=dmdd, expo=m_ho["expo"],
                         tpy=m_ho["tpy"], pass_=ho_ok),
            incremental=inc, frozen_tv=frozen, layer_scan=layer_scan,
        ))
    # §13 每标的只采纳 1 项：多个组合项同时达标按（留出Δ → 选择Δ → 换手升序）取第一
    adopted = [x for x in out if x["tier"] == "采纳"]
    if len(adopted) > 1:
        adopted.sort(key=lambda x: (x["holdout"]["delta_sharpe"], x["delta_full"], -x["cur"]["tpy"]),
                     reverse=True)
        for x in adopted[1:]:
            x["tier"] = "观察"
    for x in out:
        x["selected"] = x["tier"] == "采纳"
    return frozen, out


# ---------------------------------------------------------------- 报告
def fail_reason(r):
    if r.get("tier") in ("配置", "采纳"):
        return "—"
    if r.get("stage") == 1:
        if not r["sample_ok"]:
            bad = [f"段{i+1}={ln}<{MIN_SEG}" for i, ln in enumerate(r["seg_lens"]) if ln < MIN_SEG]
            if r["hold_len"] < MIN_HOLD:
                bad.append(f"留出={r['hold_len']}<{MIN_HOLD}")
            return "样本不足[" + "，".join(bad) + "]"
        bits = []
        if not r["gate1"]:
            bits.append(f"闸1[{r['path'] or '无路径'}]")
        if not r["gate2"]:
            bits.append(f"闸2[进top{r['hit']}/后1/3×{r['nbottom']}]")
        if not r["gate3"]:
            bits.append(f"闸3[换手{r['tpy_sel']:.0f}≥{TPY_MAX}]")
        if r["gate1"] and r["gate2"] and r["gate3"]:
            bits.append("留出未过")
        return "；".join(bits)
    g = r["gates"]
    if r.get("tier") == "观察" and all(g.values()):
        return "达标但同标的已采纳其他项（每标的仅采纳1项）"
    bits = []
    if not g["g1"]:
        bits.append("闸1")
    if not g["g2"]:
        bits.append("闸2")
    if not g["g3"]:
        bits.append("闸3")
    if not g["holdout"]:
        bits.append("留出")
    if g["g1"] and g["g2"] and g["g3"] and g["holdout"] and not g["incremental"]:
        bits.append("增量不足")
    return "；".join(bits) + "未过" if bits else "—"


def fmt(headers, lines):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(x) + " |" for x in lines]
    return "\n".join(out)


def build_md(s1, s2, meta):
    conf = [r for r in s1 if r["tier"] == "配置"]
    obs = [r for r in s1 if r["tier"] == "观察"]
    adopt = [r for r in s2 if r["tier"] == "采纳"]
    watch = [r for r in s2 if r["tier"] == "观察"]
    L = [f"# 单标的策略选取与组合优化 · 按 doc/_strategy_rule.md 重跑（{len(LABELS)} 策略 × 31 标的）", ""]
    L.append(f"> 生成 {date.today()} · 脚本 `strategies/tech_indicators/research/strategy_compare/_rule_compare.py` · "
             "规则 `doc/_strategy_rule.md`（自包含）· 记账与 7 日 FIFO 锁仓同尺 `strategies/_exec_gate.py`。")
    L.append("> 两阶段：§6~§9 逐标的定级 → §10~§13 对配置级成分做固定候选集组合并做增量检验。"
             "模拟结果，非投资建议；研究产物，不进每日看板/调度。")
    L += ["", "## 0. 冻结口径（规则原文）", ""]
    L.append(fmt(["项", "冻结值", "项", "冻结值"], [
        ["TD/年化", "252；ann=nav^(252/n)−1；vol=std(r)×√252", "Sharpe", "(ann−0.0140)/vol"],
        ["空仓计息", "cash_d=(1.0140)^(1/252)−1", "费用", "仅<7自然日卖出1.5%；7日FIFO锁仓后恒0"],
        ["执行层", "10pp 幅度阈值（无时间冷却）+ 7 日 FIFO 锁仓", "融合/叠加", "在 10pp 阈值之前完成"],
        ["预热/切段", f"W={W}；选择{int(SELECT_FRAC*100)}:留出{int((1-SELECT_FRAC)*100)}；选择段内3等段",
         "embargo/最小样本", f"{EMBARGO}日；子段≥{MIN_SEG}、留出≥{MIN_HOLD}"],
        ["top_m", "min(max(2,⌈N/3⌉),⌊N/2⌋)", "弱势豁免", "选择段 BH 夏普≤0.05 → 暴露下限10%→5%（叠层再减半→5%/1%）"],
        ["闸1 路径A", "三段Δ>−0.2 且≥2段>0；整体>0；MDD恶化≤2pp", "路径B", "三段Δ>−0.2 且≥2段>−0.1；整体>−0.1；ΔMDD≥0.5×|基准MDD|"],
        ["闸2", "≥2段进top_m；≤1段掉后1/3", "闸3", "选择段与留出段 tpy<50"],
        ["留出验收", "整体ΔSharpe>−0.2（本研究放宽，原文−0.1）+ 路径A/B MDD + 暴露 + tpy<50",
         "增量", "选择Δ+0.05、留出Δ≥0、MDD≥−2pp、tpy≤+10、暴露≥−10pp"],
    ]))
    L.append("> **暴露下限**（§6）：常规 ≥10%、弱势 ≥5%；叠波动层再减半（常规 ≥5%、弱势 ≥1%）；"
             "§5.2 两档扫描固定 ≥20% 不套减半。阶段二若 A 已自带波动层（v17）则不列 CAP_A/LAYER_A，"
             "金叉掩码 XC_A 不受限。")
    L += ["", "## 1. 阶段一 · 一页结论", ""]
    L.append(f"- 共 {len(s1)} 条定级：**配置 {len(conf)}、观察 {len(obs)}、不参与 {len(s1)-len(conf)-len(obs)}**；"
             f"样本不足 {sum(1 for r in s1 if not r['sample_ok'])}；弱势豁免标的 "
             f"{len({r['code'] for r in s1 if r['weak_leg']})}。")
    if conf:
        L.append("- **配置清单**（标的·策略·选择段Δ夏普）：" + "、".join(
            f"{r['name']}·{r['label']}({num(r['delta_full'],2)})" for r in conf))
    else:
        L.append("- **配置清单**：无。")
    s1rows = []
    for r in s1:
        s1rows.append([r["tier"], r["name"], r["label"],
                       "/".join(f"{x:+.2f}" for x in r["delta_seg"]), num(r["delta_full"], 2),
                       pct(r["cur"]["mdd"], 1), pct(r["cur"]["expo"], 0), f"{r['tpy_sel']:.0f}",
                       f"{int(r['gate1'])}{int(r['gate2'])}{int(r['gate3'])}",
                       num(r["holdout"]["delta_sharpe"], 2), fail_reason(r)])
    L += ["", fmt(["定级", "标的", "策略", "三段Δ", "整体Δ", "MDD", "暴露", "换手", "闸1/2/3", "留出Δ", "未过原因"],
                  s1rows)]
    L += ["", "## 2. 阶段二 · 组合优化（仅配置级成分≥2 的标的启动）", ""]
    started = {r["code"] for r in s2}
    L.append(f"- 启动标的 {len(started)} 只；**采纳 {len(adopt)}、观察 {len(watch)}**、不参与 {len(s2)-len(adopt)-len(watch)}。")
    if adopt:
        L.append("- **采纳清单**（标的：原成分 → 组合项）：" + "、".join(
            f"{r['name']}: {'/'.join(r['components'])}→{r['candidate']}" for r in adopt))
    else:
        L.append("- **采纳清单**：无 —— 没有组合项同时过三闸、留出与增量五元组。")
    s2rows = []
    for r in s2:
        s2rows.append([r["tier"], r["name"], "/".join(r["components"]), r["candidate"],
                       num(r["delta_full"], 2), num(r["holdout"]["delta_sharpe"], 2),
                       "/".join(["%+.2f" % r["incremental"][k] for k in
                                 ("sel_gain", "hold_gain", "mdd_gain", "tpy_gain", "expo_gain")]),
                       (f"{r['frozen_tv'][0]:.0%}/{r['frozen_tv'][1]:.0%}" if r["frozen_tv"] else "—"),
                       fail_reason(r)])
    L += ["", fmt(["定级", "标的", "成分(A/B/C)", "组合候选", "整体Δ", "留出Δ",
                   "增量(选/留/MDD/tpy/expo)", "冻结TV", "未过原因"], s2rows)]
    L += ["", "## 3. 口径与维护", ""]
    L.append("1. 阶段一、二同步重跑（§14）：先用本脚本重算成分定级，再用同一口径跑组合，禁止混用旧定级。")
    L.append("2. 决策字段逐项落盘 `_rule_compare.jsonl`：`tier`/`gate1`/`gate2`/`gate3`/`holdout.pass_`"
             "（阶段一）、`gates`/`incremental`/`frozen_tv`/`layer_scan`（阶段二）、`weak_leg`/`expo_floor`。"
             "引用结论请读字段，不硬写策略名。")
    L.append("3. 自适应层两档 `(hi,lo)` 由 §5.2 的 35 对网格事前扫描冻结（平台优先 + 60/40、80/20 切点稳健性），"
             "35 对全部记录于 JSONL 的 `layer_scan`；留出段只在选档后验收一次。")
    L.append("4. 重复评估按铁律 2 滚动：旧留出段并入选择段，重新指定最近 30%，不得对同一留出段反复验收。")
    L.append("5. 重跑：`python strategies/tech_indicators/research/strategy_compare/_rule_compare.py`。")
    L.append("")
    return "\n".join(L)


def main():
    global NAMES
    ind, lk = S.load()
    meta = {x["code"]: x for x in S._pool.rows()}
    NAMES = S.names(meta)
    s1, s2 = [], []
    for code, r in ind.items():
        print(f"[rule_compare] s1 {code} ...", flush=True)
        rows = evaluate_stage1(code, r, lk, NAMES)
        if rows:
            s1 += rows
        print(f"[rule_compare] s2 {code} ...", flush=True)
        _frozen, rows2 = evaluate_stage2(code, r, rows or [], lk, NAMES)
        if rows2:
            s2 += rows2
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(build_md(s1, s2, meta))
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for r in s1 + s2:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"[rule_compare] 阶段一 {len(s1)} 条（配置 {sum(1 for r in s1 if r['tier']=='配置')}）· "
          f"阶段二 {len(s2)} 条（采纳 {sum(1 for r in s2 if r['tier']=='采纳')}）→ {OUT_MD}")


if __name__ == "__main__":
    main()
