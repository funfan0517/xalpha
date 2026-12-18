# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule_simple.md 对七腿候选策略重研（阶段一选取 + 阶段二组合优化 + 阶段三每日报告）。

口径（2026-12-18 冻结）：
- **简单版规则**：选择段/留出段 70:30，(留出段 ΔSharpe + 选择段 ΔSharpe)/2 降序排名，
  两道双闸门（阶段一候选 vs 恒持、阶段二组合 vs ★1，各在选择段整体与留出段 +0.02）。
  三段一致性版见 doc/_strategy_rule.md / research/leg_rank_v2/，两版判定字段不可混用。
- 波动层：开层把 V10 自适应波动层在 step 前显式叠加到每个候选（基准恒为原始满仓买入持有、不叠层）；
  关层（--off）用引擎原始信号。两版只与各自单基准比较。
- 切段：300 根预热后取前 70% 选择段、后 30% 留出段；信号全历史算完再对齐窗口（窗口起点为延续仓位）；
  执行层 10pp 阈值 + 7 日 FIFO 锁仓在全历史跑完再切窗口；样本下限选择段 ≥ 3 年。
- 阶段一（§7）：候选过 vs 恒持双闸（选择段 ≥ BH+0.02 且留出段 ≥ BH+0.02），过闸候选 + 买入持有
  按 (留出Δ + 选择Δ)/2 降序取前三（★1/★2/★3，同分取选择段 Δ 高者）；无人过闸时 ★1 = 买入持有。
- 阶段二（§10~§13）：当轮前三（S1/S2/S3）构造固定候选集（成分本身/E2/E3/EQ13/MIN2/MAX2/ROT/SW +
  E2×TV10/15/20 + S1×自适应波动层 + S1×金叉），成分目标在 step 前融合/叠加、统一执行；
  逐候选过 vs ★1 双闸（选择段 ≥ ★1+0.02 且留出段 ≥ ★1+0.02），达标项按 (留出Δ+选择Δ)/2 降序取第 1；
  TV 三档并列不扫描，自适应波动层逐标冻结 20%/10%。
- 用户指定覆盖（§13）：中证A500 → E2_AB、标普500 → EQ_V12_V10，命中即采纳并标注。

产物（按口径分子目录，脚本入口/共享引擎/看板依赖留本目录根）：
- `layer_on/`：开层 `_leg_rank.{md,jsonl}` + `_leg_rank_combo.jsonl` + `_daily_report.{md,json}` + `charts/`。
- `layer_off/`：关层 `_leg_rank_off.{md,jsonl}` + `_leg_rank_off_combo.jsonl` + `_daily_report_off.{md,json}` + `charts/`。
- 根目录保留 `_combo.py`、`_holds.py`、`_daily_positions.py`、`_daily_positions.{md,json}`、
  `_leg_rank_adopted.jsonl`（看板/永久组合依赖，路径不变）。
重跑：开层 = `python strategies/vol_legs/research/leg_rank/_leg_rank.py`；关层 = 同命令加 `--off`。
模拟结果，非投资建议。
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

_LAYER_ON = os.path.join(_HERE, "layer_on")
_LAYER_OFF = os.path.join(_HERE, "layer_off")


def _out_paths(layer_on=True):
    """开层/关层各自独立的产物目录；文件名保留 _off 后缀便于与外部引用对齐。"""
    d = _LAYER_ON if layer_on else _LAYER_OFF
    cdir = os.path.join(d, "charts")
    sfx = "" if layer_on else "_off"
    return dict(
        md=os.path.join(d, "_leg_rank" + sfx + ".md"),
        jsonl=os.path.join(d, "_leg_rank" + sfx + ".jsonl"),
        daily_md=os.path.join(d, "_daily_report" + sfx + ".md"),
        daily_json=os.path.join(d, "_daily_report" + sfx + ".json"),
        chart_dir=cdir,
    )


OUT_MD = _out_paths(True)["md"]
OUT_JSONL = _out_paths(True)["jsonl"]
OUT_DAILY_MD = _out_paths(True)["daily_md"]
OUT_DAILY_JSON = _out_paths(True)["daily_json"]
CHART_DIR = os.path.join(_LAYER_ON, "charts")   # 阶段三所有 PNG 统一落此目录（§15）

# ---------------------------------------------------------------- 冻结超参（doc/_strategy_rule_simple.md）
SELECT_FRAC = 0.70                 # 选择段 70% / 留出段 30%
MIN_SEL_YEARS = 3.0                # 样本绝对下限：选择段 ≥ 3 年
MIN_YEAR_TOL = 0.15                # 近 5/3 年窗口的容差
GATE = 0.02                        # 两道双闸门：各段 ΔSharpe ≥ 基准 + 0.02
CASH_ANNUAL = 0.014                # 空仓货基（同尺引擎里也是这个）
# 用户指定覆盖（§13）
USER_OVERRIDE = {"a500": "E2_AB", "spx": "EQ_V12_V10"}
# §5.2 自适应波动层（逐标冻结，不扫描网格）：缺省 hi/lo = 20%/10%
ER_N, ER_HI, ER_LO = 20, 0.40, 0.30
VOL_WIN = 20
LAYER_DEAD, LAYER_GAP = 0.10, 5
# §5.1 波动上限 / §5.3 金叉掩码
XC_FAST, XC_SLOW = 50, 200
CAP_TVS = (0.10, 0.15, 0.20)
CAP_DEAD, CAP_GAP = 0.05, 5
NEIGH_LOOKS = (126, 189, 252, 315, 378)   # ROT 邻域检验
NEIGH_MAS = (150, 180, 200, 220, 250)     # SW 邻域检验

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
    """预热后长度 n → (选择段 [0,cut), 留出段 [cut,n))，简单版只有两段、无子段/embargo。"""
    cut = int(n * SELECT_FRAC)
    return (0, cut), (cut, n), cut


def years_span(idx):
    """统计段年数（自然日 / 365.25）。"""
    if len(idx) < 2:
        return 0.0
    return (idx[-1] - idx[0]).days / 365.25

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
    """阶段一：全历史算信号 → 对齐窗口 → 过 10pp/7 日锁仓 → 切 70/30 两段 → vs 恒持双闸门。"""
    full = C.vdata.series_for_leg(leg).dropna().astype("float64")
    px = full.iloc[C.WARMUP:]
    n = len(px)
    (s0, cut), (h0, h1), cut_i = seg_edges(n)
    sel_years = years_span(px.index[s0:cut])
    min_years = MIN_SEL_YEARS
    sample_ok = sel_years >= min_years
    # 全历史算好的自适应波动层 / 波动上限 / 金叉（都只用当日之前信息）
    sc_full = C.adaptive_vol_layer(full, leg)

    raw = {"bh": pd.Series(1.0, index=full.index)}
    for k in keys_for(leg):
        if k == "bh":
            continue
        r = eng.hold(k, leg, full)
        raw[k] = r.reindex(full.index).fillna(0.0).astype("float64").clip(0.0, 1.0)
    # 构造两套执行仓位：off = 引擎原始信号；on = 原始信号 × V10 自适应波动层
    off, on, target_full, exec_full = {}, {}, {}, {}
    for k, r_full in raw.items():
        layer = pd.Series(1.0, index=full.index) if k == "bh" else sc_full
        capped = (r_full * layer).clip(lower=0.0, upper=1.0)
        off[k] = C.lock(C.step(r_full), full).reindex(px.index)
        on[k] = C.lock(C.step(capped), full).reindex(px.index)
        target_full[k] = capped if layer_on else r_full
        exec_full[k] = (on[k] if layer_on else off[k])
    use = on if layer_on else off
    bh = use["bh"]

    def mb(h, a, b):
        if b - a < 2:
            return None
        return C.metrics(h.iloc[a:b], px.iloc[a:b], locked=True)

    bh_sel, bh_ho = mb(bh, s0, cut), mb(bh, h0, h1)
    if bh_sel is None or bh_ho is None:
        raise RuntimeError(f"leg_rank: {leg} 基准样本不足")

    for k in keys_for(leg):
        h = use[k]
        m_sel, m_ho = mb(h, s0, cut), mb(h, h0, h1)
        if m_sel is None or m_ho is None:
            continue
        m_on, m_off = mb(on[k], s0, cut), mb(off[k], s0, cut)
        dsel = m_sel["sharpe"] - bh_sel["sharpe"]
        dho = m_ho["sharpe"] - bh_ho["sharpe"]
        gate_sel = dsel >= GATE
        gate_ho = dho >= GATE
        if k == "bh":
            gate = "基准锚"
            tier = "配置"          # 买入持有恒留排名作兜底锚
        elif gate_sel and gate_ho:
            gate, tier = "过闸", "配置"
        elif gate_sel:
            gate, tier = "选择段↑·留出段↓", "观察"    # 过拟合：只过整体、留出不足
        else:
            gate, tier = "—", "不参与"
        d = C.step(raw[k]).diff().fillna(0.0)
        trades = int((d.abs() > 1e-9).sum())
        rec = dict(
            leg=leg, leg_name=NAMES[leg], key=k, label=LABELS[k],
            bench=(k == "bh"), layer_on=layer_on,
            gate=gate, gate_sel=(None if k == "bh" else float(dsel)),
            gate_hold=(None if k == "bh" else float(dho)),
            gate1=(k == "bh" or (gate_sel and gate_ho)),
            path=("BOTH" if gate_sel and gate_ho else ("SEL" if gate_sel else "")),
            holdout=dict(delta_sharpe=float(dho), delta_mdd=m_ho["mdd"] - bh_ho["mdd"],
                         mdd=m_ho["mdd"], mdd_bench=bh_ho["mdd"],
                         sharpe=m_ho["sharpe"], expo=m_ho["expo"], tpy=m_ho["tpy"],
                         pass_=(k == "bh" or gate_ho)),
            delta_full=float(dsel), delta_sharpe=[float(dsel)],
            adoption_score=(float(dsel) + float(dho)) / 2.0,
            cur=dict(ann=m_sel["ann"], mdd=m_sel["mdd"], sharpe=m_sel["sharpe"],
                     vol=m_sel["vol"], expo=m_sel["expo"], calmar=m_sel["calmar"],
                     tpy=m_sel["tpy"]),
            on=dict(ann=m_on["ann"], mdd=m_on["mdd"], sharpe=m_on["sharpe"],
                    expo=m_on["expo"], calmar=m_on["calmar"]),
            off=dict(ann=m_off["ann"], mdd=m_off["mdd"], sharpe=m_off["sharpe"],
                     expo=m_off["expo"], calmar=m_off["calmar"]),
            expo=m_sel["expo"], tpy_sel=m_sel["tpy"], turn_ok=True,
            gate2=True, gate3=True, hits=0, rank_std=0.0,
            trades=trades, weak_leg=False, sample_ok=sample_ok,
            sel_years=sel_years, seg_lens=[cut], hold_len=h1 - h0,
            start=str(px.index[0].date()), end=str(px.index[-1].date()),
            cut=str(px.index[cut].date()), rank=None, best_ann=False,
            tier=tier,
        )
        rows.append(rec)

    # ---- §7 排序：过闸候选 + 买入持有，按 (留出Δ+选择Δ)/2 降序，同分取选择段 Δ 高者
    mine = [r for r in rows if r["leg"] == leg]
    eligible = [r for r in mine if r["tier"] == "配置"]
    eligible.sort(key=lambda r: (r["adoption_score"], r["delta_full"], r["cur"]["ann"]),
                  reverse=True)
    for i, r in enumerate(eligible[:3], 1):
        r["rank"] = i
    ann_top = max(eligible, key=lambda r: r["cur"]["ann"]) if eligible else None
    if ann_top is not None:
        ann_top["best_ann"] = True
    for r in mine:
        r.setdefault("rank", None)
    return dict(
        leg=leg, full=full, px=px, cut=cut, seg=(s0, cut), hold=(h0, h1),
        sample_ok=sample_ok, sel_years=sel_years,
        target_full=target_full, exec_full=exec_full, use=use,
        vol_layer_px=C.lock(C.step(sc_full.clip(0.0, 1.0)), full).reindex(px.index),
        bh=bh, bh_sel=bh_sel, bh_hold=bh_ho,
        top=[r["key"] for r in eligible[:3]],
        best_key=(eligible[0]["key"] if eligible else "bh"),
        best_row=(eligible[0] if eligible else next((r for r in mine if r["key"] == "bh"), None)),
    )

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


def _eval_target(tgt_full, full, px, cut, bench_sel, bench_ho, sample_ok, hold):
    """目标仓位 → step+7日锁仓（全历史）→ 切两段 → 双闸门字段（基准由调用方给定：阶段一 BH / 阶段二 ★1）。"""
    h_full = C.lock(C.step(tgt_full.reindex(full.index).fillna(0.0).clip(0.0, 1.0)), full)
    h_px = h_full.reindex(px.index)
    h0, h1 = hold
    m_sel = C.metrics(h_px.iloc[:cut], px.iloc[:cut], locked=True)
    m_ho = C.metrics(h_px.iloc[h0:h1], px.iloc[h0:h1], locked=True)
    if m_sel is None or m_ho is None or bench_sel is None or bench_ho is None:
        return None
    dfull = m_sel["sharpe"] - bench_sel["sharpe"]
    dg = m_ho["sharpe"] - bench_ho["sharpe"]
    gate1 = bool(sample_ok and dfull >= GATE)
    gate_ho = bool(sample_ok and dg >= GATE)
    return dict(
        h_px=h_px, m_sel=m_sel, m_ho=m_ho, dfull=dfull, dg=dg,
        gate1=gate1, gate_ho=gate_ho, pass_both=(gate1 and gate_ho),
        dseg=[dfull], dmdd=m_ho["mdd"] - bench_ho["mdd"],
        mdd_ok=True, mdd_better=False, expo_ok=True,
        ho_mdd_ok=True, ho_mdd_better=False, ho_exp_ok=True, ho_turn_ok=True,
        holdout_ok=gate_ho, path=("BOTH" if gate1 and gate_ho else ("SEL" if gate1 else "")),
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


def evaluate_combo(leg, rows, ctx, layer_on=True):
    """§10~§13 阶段二：当轮前三构造固定候选集 → vs ★1 双闸门 → 用户指定覆盖 → 采纳。"""
    full, px, cut, hold = ctx["full"], ctx["px"], ctx["cut"], ctx["hold"]
    target_full, exec_full = ctx["target_full"], ctx["exec_full"]
    comps = sorted([r for r in rows if r["leg"] == leg and r["rank"]],
                   key=lambda r: r["rank"])
    best = ctx["best_row"]
    best_key = ctx["best_key"]
    bh_px = ctx["bh"]
    # ★1 为阶段二基准（双闸门基准），不是恒持
    if best_key in ctx["exec_full"]:
        base_px = ctx["exec_full"][best_key].reindex(px.index)
    else:
        base_px = ctx["use"].get(best_key, bh_px)
    base_sel = C.metrics(base_px.iloc[:cut], px.iloc[:cut], locked=True)
    base_ho = C.metrics(base_px.iloc[hold[0]:hold[1]], px.iloc[hold[0]:hold[1]], locked=True)

    ledger = dict(
        record_type="ledger", stage=2, leg=leg, leg_name=NAMES[leg], layer_on=layer_on,
        round=str(date.today()), rule="doc/_strategy_rule_simple.md",
        n_components=len(comps),
        components=[dict(key=r["key"], label=r["label"], tier=r["tier"],
                         rank=r["rank"], delta_full=r["delta_full"],
                         holdout_delta=r["holdout"]["delta_sharpe"])
                    for r in comps],
        base_key=best_key, base_label=(best["label"] if best else "买入持有"),
        frozen_tv=None, layer_scan=[], candidate_count=0, candidates=[],
        skipped=[], neighborhood={}, adopted=None, adopted_tier=None,
        n_pass_gates=0, qualified=[], final_compare=[],
    )
    if base_sel is None or base_ho is None:
        ledger["note"] = "★1 基准样本不足，组合优化跳过"
        ledger["final_compare"] = _final_compare(leg, rows, ctx, layer_on)
        return [], ledger
    if not comps or all(r["key"] == "bh" for r in comps):
        ledger["note"] = "阶段一仅买入持有基准，不构造组合"
        ledger["final_compare"] = _final_compare(leg, rows, ctx, layer_on)
        return [], ledger

    names = [r["key"] for r in comps]
    A = ctx["target_full"][names[0]]
    bases = [("S1", A)]
    if len(names) >= 2:
        B = ctx["target_full"][names[1]]
        bases += [("S2", B), ("E2_AB", (A + B) / 2.0),
                  ("MIN2", pd.Series(np.minimum(A, B), index=full.index)),
                  ("MAX2", pd.Series(np.maximum(A, B), index=full.index))]
    if len(names) >= 3:
        C3 = ctx["target_full"][names[2]]
        bases += [("S3", C3), ("E3_ABC", (A + B + C3) / 3.0),
                  ("EQ13", (A + C3) / 2.0)]
    if len(names) >= 2:
        bases.append(("ROT", rot_series(names, ctx["target_full"], ctx["exec_full"], full, 252)))
        low_k = min(names, key=lambda k: C.metrics(ctx["exec_full"][k].reindex(px.index).iloc[:cut],
                                                   px.iloc[:cut], locked=True)["expo"])
        gate_sw = (full > full.rolling(200, min_periods=200).mean()).astype(float).shift(1).fillna(1.0)
        sw = (A * gate_sw + ctx["target_full"][low_k] * (1 - gate_sw)).clip(0.0, 1.0)
        bases.append(("SW", sw))
    # §11 叠加层候选（TV 三档并列 + 显式重开自适应波动层 + 金叉掩码）
    for tv in CAP_TVS:
        tag = int(round(tv * 100))
        bases.append((f"E2_TV{tag}", ((A + B) / 2.0) * C.vol_cap(full, tv)) if len(names) >= 2
                     else (f"S1_TV{tag}", A * C.vol_cap(full, tv)))
    sc = C.adaptive_vol_layer(full, leg)
    bases.append(("S1_LAYER", A * sc))
    bases.append(("S1_XC", A * golden_mask(full)))
    # 用户指定覆盖候选：标普500 八态趋势 + 自适应波动层等权（直接从原生信号取）
    if leg == "spx" and "v12" in C.ENGINE_SPECS and "v10" in C.ENGINE_SPECS:
        eq = (A + ctx["target_full"].get("v10", A)) / 2.0
        bases.append(("EQ_V12_V10", eq))
    ledger["bases"] = [b[0] for b in bases]

    ov_sets = [("", [], None)]
    recs = []
    qualified_series = {}
    for base_id, base_s in bases:
        for ov_id, ov_labels, ov_coeffs in ov_sets:
            tgt = base_s.reindex(full.index).fillna(0.0).clip(0.0, 1.0)
            ev = _eval_target(tgt, full, px, cut, base_sel, base_ho, ctx["sample_ok"], ctx["hold"])
            if ev is None:
                continue
            is_component = base_id in ("S1", "S2", "S3")
            gates = ev["pass_both"]
            tier = "采纳" if gates else ("观察" if ev["gate1"] else "不参与")
            label = base_id
            rec = dict(
                record_type="candidate", stage=2, leg=leg, leg_name=NAMES[leg],
                layer_on=layer_on, component_names=names, best_component=best_key,
                candidate=base_id, base=base_id, overlays=ov_labels, label=label,
                is_component=is_component, contains_vol_layer=("LAYER" in base_id or "TV" in base_id),
                sample_ok=ctx["sample_ok"],
                cur=dict(ann=ev["m_sel"]["ann"], mdd=ev["m_sel"]["mdd"],
                         sharpe=ev["m_sel"]["sharpe"], expo=ev["m_sel"]["expo"],
                         calmar=ev["m_sel"]["calmar"], tpy=ev["m_sel"]["tpy"]),
                delta_sharpe=ev["dseg"], delta_full=ev["dfull"],
                adoption_score=(ev["dg"] + ev["dfull"]) / 2.0,
                holdout=dict(delta_sharpe=ev["dg"], delta_mdd=ev["dmdd"],
                             sharpe=ev["m_ho"]["sharpe"], expo=ev["m_ho"]["expo"],
                             tpy=ev["m_ho"]["tpy"], pass_=ev["gate_ho"]),
                gate1=ev["gate1"], path=ev["path"], gate2=True, gate3=True,
                gates=dict(g1=ev["gate1"], g2=True, g3=True, holdout=ev["gate_ho"],
                           incremental=True),
                tier=tier, selected=False,
                start=str(px.index[0].date()), end=str(px.index[-1].date()),
                cut=str(px.index[cut].date()),
            )
            recs.append(rec)
            if gates:
                qualified_series[base_id] = ev["h_px"]

    # §13 达标项按 (留出Δ+选择Δ)/2 降序，用户指定覆盖优先
    qualified = [c for c in recs if c["tier"] == "采纳"]
    qualified.sort(key=lambda c: (c["adoption_score"], c["holdout"]["delta_sharpe"],
                                  c["delta_full"]), reverse=True)
    override = USER_OVERRIDE.get(leg)
    adopted_rec = None
    if override:
        adopted_rec = next((c for c in recs if c["candidate"] == override), None)
        if adopted_rec is not None:
            adopted_rec["user_override"] = True
            adopted_rec["tier"] = "采纳"
            adopted_rec["gate_note"] = ("用户指定覆盖" + ("（过闸）" if adopted_rec["gate1"] and
                                        adopted_rec["holdout"]["pass_"] else "（未过闸，仍采纳）"))
            if override not in qualified_series:
                qualified_series[override] = _eval_target(
                    dict(bases)[override], full, px, cut, base_sel, base_ho,
                    ctx["sample_ok"], ctx["hold"])["h_px"]
    if adopted_rec is None and qualified:
        adopted_rec = qualified[0]
    ledger["qualified"] = [
        dict(adoption_rank=i + 1, candidate=c["candidate"], label=c["label"],
             delta_full=c["delta_full"], holdout_delta=c["holdout"]["delta_sharpe"],
             delta_sum=c["adoption_score"], selected=(c is adopted_rec),
             user_override=bool(c.get("user_override")))
        for i, c in enumerate(qualified)
    ]
    for c in recs:
        c["selected"] = (c is adopted_rec)
        if c is adopted_rec:
            c["adoption_rank"] = 1
    # ROT/SW 邻域检验（原报告不动，2026-12-16 口径保留）
    nb = {}
    if "ROT" in dict(bases):
        nb["ROT"] = []
        for look in NEIGH_LOOKS:
            ev = _eval_target(rot_series(names, ctx["target_full"], ctx["exec_full"], full, look),
                              full, px, cut, base_sel, base_ho, ctx["sample_ok"], ctx["hold"])
            if ev:
                nb["ROT"].append(dict(look=look, delta_full=ev["dfull"],
                                      hold_delta=ev["dg"], pass_both=ev["pass_both"]))
    if "SW" in dict(bases) and len(names) >= 2:
        nb["SW"] = []
        for ma in NEIGH_MAS:
            g = (full > full.rolling(ma, min_periods=ma).mean()).astype(float).shift(1).fillna(1.0)
            ev = _eval_target((A * g + ctx["target_full"][low_k] * (1 - g)).clip(0.0, 1.0),
                              full, px, cut, base_sel, base_ho, ctx["sample_ok"], ctx["hold"])
            if ev:
                nb["SW"].append(dict(ma=ma, delta_full=ev["dfull"],
                                     hold_delta=ev["dg"], pass_both=ev["pass_both"]))
    ledger["neighborhood"] = nb
    ledger["candidate_count"] = len(recs)
    ledger["candidates"] = [c["candidate"] for c in recs]
    ledger["n_pass_gates"] = sum(1 for c in recs if c["gate1"] and c["holdout"]["pass_"])
    ledger["adopted"] = adopted_rec["candidate"] if adopted_rec else None
    ledger["adopted_tier"] = "采纳" if adopted_rec else "沿用阶段一 ★1"
    ledger["final_compare"] = _final_compare(
        leg, rows, ctx, layer_on, adopted_rec,
        qualified_series.get(adopted_rec["candidate"]) if adopted_rec else None)
    return recs, ledger

def combo_fail_reason(r):
    """阶段二未采纳原因（采纳返回 —）。"""
    if r.get("tier") == "采纳":
        return "—"
    if r.get("user_override"):
        return "用户指定覆盖"
    if not r.get("gate1"):
        return f"选择段 ΔSharpe {r.get('delta_full'):+.3f} < +0.02"
    if not r.get("holdout", {}).get("pass_"):
        return f"留出段 ΔSharpe {r['holdout']['delta_sharpe']:+.3f} < +0.02"
    return "—"

def fail_reason(r):
    """阶段一未过闸原因（过闸/基准返回 —）。"""
    if r.get("bench") or r.get("gate") == "过闸":
        return "—"
    if r.get("gate") == "选择段↑·留出段↓":
        return "留出段 ΔSharpe < 基准 + 0.02（过拟合）"
    if r.get("gate_sel") is not None and r["gate_sel"] < GATE:
        return "选择段 ΔSharpe < 基准 + 0.02"
    return "样本不足 / 无同尺"

def build_md(rows, layer_on=True, combo_rows=None, ledgers=None):
    """简单版规则报告（阶段一双闸门 → 阶段二双闸门 → 终局对比）。"""
    combo_rows = combo_rows or []
    ledgers = ledgers or []
    sfx = "" if layer_on else "_off"
    tag = "开层口径（候选显式叠 V10 自适应波动层）" if layer_on else "关层口径（引擎原始信号）"
    L = ["# 波动资产 · 简单版选规则重研（" + tag + "）", ""]
    L.append("> 生成 " + str(date.today()) + " · 脚本 `strategies/vol_legs/research/leg_rank/_leg_rank.py` · "
             "判定口径 `doc/_strategy_rule_simple.md` · 同尺引擎 `leg_rank/_combo.py`。"
             "三段一致性版见 `research/leg_rank_v2/`，两版判定字段不可混用。模拟结果，非投资建议。")
    L.append("")
    L.append("## 0. 冻结口径")
    L.append("")
    L.append(fmt_table(["项", "值", "项", "值"], ["|---|---|---|---"], [
        ["选择段:留出段", "70:30（预热 300 根后按时间切）", "排名", "(留出Δ + 选择Δ)/2 降序"],
        ["阶段一闸门", "选择段 ≥ 恒持 +0.02 且留出段 ≥ 恒持 +0.02", "基准", "满仓买入持有（参赛且兜底）"],
        ["阶段二闸门", "选择段 ≥ ★1 +0.02 且留出段 ≥ ★1 +0.02", "样本下限", "选择段 ≥ 3 年"],
        ["执行层", "10pp 幅度阈值 + 7 日 FIFO 锁仓 + 空仓货基 1.40%", "TV 档", "10% / 15% / 20% 并列"],
        ["用户指定覆盖", "A500 → E2_AB、标普500 → EQ_V12_V10", "波动层", "开层叠 V10 ER20 20%/10%"],
    ]))
    L.append("")
    L.append("> 信号在标的全历史算完再对齐统计窗口（窗口起点是延续仓位）；执行层也在全历史跑完后切段。"
             "留出段每轮只判一次、不据此回头调参。")
    L.append("")
    L.append("## 1. 阶段一 · 逐腿前三（vs 恒持双闸门）")
    L.append("")
    for leg in LEGS:
        sub = [r for r in rows if r["leg"] == leg]
        if not sub:
            continue
        L.append("### " + NAMES[leg] + "（" + leg + "）")
        L.append("")
        lines = []
        for r in sorted(sub, key=lambda x: (0 if x["rank"] else 2, x["rank"] or 99)):
            lines.append([
                str(r["rank"] or "—"), r["label"],
                num(r["delta_full"]), num(r["holdout"]["delta_sharpe"]),
                pct(r["cur"]["ann"]), pct(r["cur"]["mdd"]),
                num(r["cur"]["sharpe"]), pct(r["cur"]["expo"]),
                r["gate"], "↑" if r.get("best_ann") else "", fail_reason(r),
            ])
        L.append(fmt_table(
            ["名次", "策略", "选择Δ", "留出Δ", "年化", "回撤", "夏普", "暴露", "闸门", "最高年化", "未过原因"],
            ["---:|---|---:|---:|---:|---:|---:|---:|---|---|:---:|---"], lines))
        L.append("")
    L.append("## 2. 开层 vs 关层 · 同尺全样本夏普变化")
    L.append("")
    lines = []
    for leg in LEGS:
        sub = [r for r in rows if r["leg"] == leg and not r.get("bench")]
        if not sub:
            continue
        ob = max(sub, key=lambda r: r["on"]["sharpe"])
        fb = max(sub, key=lambda r: r["off"]["sharpe"])
        lines.append([NAMES[leg], ob["label"], num(ob["on"]["sharpe"]),
                      fb["label"], num(fb["off"]["sharpe"]),
                      "是" if ob["key"] != fb["key"] else "否"])
    L.append(fmt_table(["标的", "开层最优", "夏普", "关层最优", "夏普", "首位是否变化"],
                       ["|---|---|---:|---|---:|---"], lines))
    L.append("")
    L.append("> 波动层是风控不是 alpha：开层后年化普遍下降，评价看夏普/回撤/暴露。"
             "开层/关层各自与同一基准比较，不设同层对照。")
    L.append("")
    L.append("## 3. 阶段二 · 组合优化（vs ★1 双闸门）")
    L.append("")
    L.append("> 成分池 = 阶段一前三（S1/S2/S3，顺序参与构造）；候选 = 成分本身 + E2_AB/E3_ABC/EQ13/"
             "MIN2/MAX2/ROT/SW + E2×TV10/15/20 + S1×自适应波动层 + S1×金叉 + 用户指定 EQ_V12_V10。"
             "融合/叠加在 10pp 阈值之前完成，再统一执行。达标项按 (留出Δ + 选择Δ)/2 降序取第 1；"
             "用户指定覆盖优先（即使未过闸门也采纳并标注）。")
    L.append("")
    lines = []
    for c in combo_rows:
        lines.append([
            NAMES.get(c["leg"], c["leg"]), c["candidate"],
            c.get("gate_note", "") if c.get("user_override") else "",
            num(c["delta_full"]), num(c["holdout"]["delta_sharpe"]),
            num(c["adoption_score"]), pct(c["cur"]["ann"]),
            pct(c["cur"]["mdd"]), num(c["cur"]["sharpe"]), pct(c["cur"]["expo"]),
            "是" if c.get("selected") else "否", combo_fail_reason(c),
        ])
    if lines:
        L.append(fmt_table(
            ["标的", "候选", "覆盖", "选择Δ", "留出Δ", "排序分", "年化", "回撤", "夏普", "暴露", "采纳", "未采纳原因"],
            ["|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|---"], lines))
    else:
        L.append("（无阶段二候选）")
    L.append("")
    L.append("## 4. 终局对比记录（基准 / 波动层 / 最优单体 / 最优组合，同尺）")
    L.append("")
    L.append("> 选择Δ、留出Δ = 相对满仓买入持有的 ΔSharpe；最优单体 = 阶段一 ★1；"
             "最优组合 = 阶段二采纳项（无达标项时沿用最优单体，虚线标注）。")
    L.append("")
    flines = []
    for lg in ledgers:
        for rr in lg.get("final_compare") or []:
            gate_txt = rr.get("gate") or "—"
            if rr.get("path"):
                gate_txt = gate_txt + "/" + rr["path"]
            flines.append([
                NAMES[lg["leg"]], rr.get("role", ""), rr.get("name", ""),
                pct(rr.get("ann")), pct(rr.get("mdd")), num(rr.get("sharpe")),
                num(rr.get("calmar")), pct(rr.get("expo")),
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
    L.append("## 5. 机读产物与重跑")
    L.append("")
    sub = "layer_on" if layer_on else "layer_off"
    L.append(f"机读产物（在 `{sub}/` 下）：阶段一 `_leg_rank{sfx}.jsonl` 的 `tier` / `gate_sel` / `gate_hold` / "
             f"`holdout.pass_` 为判定字段；阶段二 `_leg_rank{sfx}_combo.jsonl` 的 "
             "`record_type=candidate` 行含 `gates` / `adoption_score` / `adoption_rank` / `user_override`，"
             "`record_type=ledger` 行含成分/候选全集/邻域检验/达标排名/终局对比。")
    argv = "--off" if not layer_on else ""
    L.append(f"重跑：`python strategies/vol_legs/research/leg_rank/_leg_rank.py {argv}`（两阶段 + 阶段三同步）。")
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
    """阶段三总图：七腿四策略同尺净值网格（版式参考 research/leg_rank/_leg_rank_grid.png）。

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
    L.append(f"> 生成 {date.today()} · 口径 `doc/_strategy_rule_simple.md` §14（阶段三）· "
             "由 `strategies/vol_legs/research/leg_rank/_leg_rank.py` 同尺计算生成 · "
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
             "`research/leg_rank/_leg_rank_grid.png`；各策略口径、今日持仓见下图与下表。")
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
        generated=str(date.today()), rule="doc/_strategy_rule_simple.md",
        as_of=all_cut[-1] if all_cut else None, cutoffs=all_cut,
        grid_chart=grid_chart, legs=legs,
    )



# 候选 ID → _combo.py::candidates() 的展示标签（供 _daily_positions.py 精确匹配）
_KIND_BY_ID = {
    "S1": "BASE", "S2": "BASE", "S3": "BASE",
    "E2_AB": "E2", "E3_ABC": "E3", "EQ13": "E2",
    "EQ_V12_V10": "EQ_V12_V10", "MIN2": "MIN2", "MAX2": "MAX2",
    "ROT": "ROT", "SW": "SW",
    "E2_TV10": "E2×TV10", "E2_TV15": "E2×TV15", "E2_TV20": "E2×TV20",
    "S1_TV10": "E2×TV10", "S1_TV15": "E2×TV15", "S1_TV20": "E2×TV20",
    "S1_LAYER": "S1×V10波动层", "S1_XC": "S1×V7金叉",
}


def write_adopted(rows, ledgers, out_path):
    """写 _leg_rank_adopted.jsonl（兼容 _daily_positions.py / permanent combo_timed）。"""
    recs = []
    for lg in ledgers:
        leg = lg["leg"]
        top = [r for r in rows if r["leg"] == leg and r["rank"]]
        top = sorted(top, key=lambda r: r["rank"])
        if not top:
            continue
        fc = {r.get("role"): r for r in lg.get("final_compare", [])}
        best = fc.get("最优组合策略") or fc.get("最优单体策略") or {}
        cand = lg.get("adopted")
        kind = _KIND_BY_ID.get(cand or "", "BASE")
        if cand and cand.startswith("E2_TV"):
            label = "E2×TV" + cand[-2:] + " 波动上限"
        elif cand and cand.startswith("S1_TV"):
            label = "E2×TV" + cand[-2:] + " 波动上限"
        elif cand == "E2_AB":
            label = "E2 前二等权融合"
        elif cand == "E3_ABC":
            label = "E3 前三等权融合"
        elif cand == "EQ13":
            label = "EQ13 一三名等权（★1+★3）"
        elif cand == "EQ_V12_V10":
            label = "EQ_V12_V10 等权（V12+V10）"
        elif cand == "MIN2":
            label = "MIN2 双确认"
        elif cand == "MAX2":
            label = "MAX2 任一在场"
        elif cand == "ROT":
            label = "ROT 月末轮动(252d)"
        elif cand == "SW":
            label = "SW MA200→" + (top[1]["label"] if len(top) > 1 else top[0]["label"])
        elif cand == "S1_LAYER":
            label = "S1×V10波动层"
        elif cand == "S1_XC":
            label = "S1×V7金叉"
        elif cand and cand.startswith("S"):
            label = "S" + cand[1:] + " " + top[min(int(cand[1:]) - 1, len(top) - 1)]["label"]
        else:
            label = best.get("name") or top[0]["label"]
            kind = "BASE"
        base = top[0]
        recs.append(dict(
            leg=leg, leg_name=NAMES[leg],
            top3=[dict(key=r["key"], vx=r["key"], label=r["label"]) for r in top],
            base_key=base["key"], base_label=base["label"],
            base_sharpe=base["cur"]["sharpe"], base_post=base["holdout"]["sharpe"],
            adopted=label, adopted_kind=kind,
            adopted_idx=0, attr=None,
            sharpe=best.get("sharpe"), ann=best.get("ann"), mdd=best.get("mdd"),
            post=best.get("delta_hold"),
            start=base["start"], end=base["end"],
        ))
    with io.open(out_path, "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(recs)


def main(layer_on=True):
    eng = C.Engines()                      # 关层加载；叠加在脚本里显式完成
    rows, combo_rows, ledgers, grid_items = [], [], [], []
    sfx = "" if layer_on else "_off"
    P = _out_paths(layer_on)          # 开层/关层产物分目录
    for leg in LEGS:
        print(f"[leg_rank] {leg} ...", flush=True)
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
        print(f"[leg_rank]   stage2 {leg}: {len(crows)} candidates, "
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
    # 关层口径写落地清单（看板 _daily_positions.py 读它；开层仅在文件名区分）
    adopted_path = os.path.join(_HERE, "_leg_rank_adopted.jsonl")
    n_adopted = write_adopted(rows, ledgers, adopted_path)
    n_conf = sum(1 for r in rows if r["tier"] == "配置")
    n_adopt = sum(1 for r in combo_rows if r["tier"] == "采纳")
    print(f"[leg_rank] 阶段一 {len(rows)} 条（配置 {n_conf}）；"
          f"阶段二候选 {len(combo_rows)} 条（采纳 {n_adopt}）→ {out_md}")
    print(f"[leg_rank] 阶段三每日操作报告 → {out_daily_md}；落地清单 {n_adopted} 条 → {adopted_path}")
    return rows, combo_rows


if __name__ == "__main__":
    main(layer_on=("--off" not in sys.argv))
