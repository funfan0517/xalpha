# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md（单标的策略选取规则 v3）对技术指标家族 9 策略重新对比。

与同目录 compare.py / compare_all.py 的「全历史中位数」口径**不同**：本脚本按
§0 铁律「全历史最优只能当描述」，对每只标的独立做 70/30 切段 + 三闸 + 留出段
验收 + 三级定级（配置/观察/不参与）。判定逻辑对齐参考实现
`strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py`。

口径（2026-12-17 冻结，看结果前定好）：
- 候选 = v2/v3/v4/v6/v7/v11/v13/v17/v22（9 条，统一信号见 _sig9）；BH 只作主基准。
- **关层口径**：9 条都是独立方向策略，没有统一 V10 波动层叠加，故只验主基准
  （原始满仓买入持有），不设「同层基准」，也不做暴露门槛减半。
- 起点 max(W_i)=300 根对齐；选择段 = 最早 70%（内部等长三段），留出段 = 最近 30%；
  段边界 embargo=5 交易日；每子段/留出段 ≥ 250 根，不足判「样本不足、不参与」。
- 打分 ΔSharpe = 策略 − BH，Sharpe = (年化收益 − CASH_ANNUAL) / 年化波动
  （规则 §3；年化按本家族 365 bar 口径，Δ 两端同源、基本抵消）。
- 三闸：§11 路径 A/B（三段 Δ + 选择段整体 Δ + 回撤 + 暴露）→ 一致性（过半段进
  top_m 且无段掉后 1/3）→ 换手闸（tpy < 50 次/年，选择段 + 留出段）。
- 弱势腿：选择段 BH 夏普 ≤ 0.05 → 暴露下限 20%→10%（仍非零）。
- 留出段（最近 30%）只在最后验收一次，不回头调参。
- tpy 口径：本家族执行层（T+1 收盘、5bp、无场外锁仓/无 10pp step 闸），按实际
  成交仓位 |Δpos| 换仓天数 ÷ 年数（365 bar/年）；与 vol_legs 场外锁仓口径不同，
  如实标注。

净值/成本统一复用 base.backtest 的**全历史**曲线再按 bar 索引切片（与 compare.py /
compare_all.py 同源），不另写执行层。

产物（相对本文件）：_pick_compare.md、_pick_compare.jsonl。
模拟结果，非投资建议。研究产物，不进每日看板/调度。

用法：python strategies/tech_indicators/research/strategy_compare/_pick_compare.py
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
from datetime import date

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _sig9 as S  # noqa: E402
import _cost  # noqa: E402

OUT_MD = os.path.join(_HERE, "_pick_compare.md")
OUT_JSONL = os.path.join(_HERE, "_pick_compare.jsonl")

# ---------------------------------------------------------------- 冻结超参
W = 300                      # 起点对齐：max(W_i)，覆盖 v17 的 270 根
SELECT_FRAC = 0.70
N_SEG = 3
EMBARGO = 5
MIN_SEG_BARS = 250
MIN_HOLD_BARS = 250
WEAK_SHARPE_MAX = 0.05
EXPO_MIN = 0.20
EXPO_WEAK = 0.10
GAIN_MIN = 0.10
MDD_TOL = 0.02
MDD_IMPROVE = 0.05
PATHB_TOL = -0.10
TPY_MAX = 50
CASH_ANNUAL = _cost.CASH_ANNUAL
BARS_YEAR = _cost.DAYS_PER_YEAR

BH = S.BH
LABELS = S.LABELS
NAMES = None                 # 运行时由 meta 填充：code -> 名称


def pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def num(x, nd=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def seg_edges(n):
    """预热后长度 n → 选择段等长三段 + 留出段（带 embargo 缺口）。"""
    a = int(n * SELECT_FRAC)
    cuts = [a * i // N_SEG for i in range(N_SEG + 1)]
    segs = [(cuts[i] + (EMBARGO if i else 0), cuts[i + 1]) for i in range(N_SEG)]
    hold = (a + EMBARGO, n)
    return segs, hold, a


def slice_metrics(eq, pos, s, g0, g1):
    """全历史净值 eq（起点 bar=s）+ 成交仓位 pos，按全局 bar [g0,g1) 切片算指标。

    净值切片归 1 再复用 _cost.perf（365 bar 年化，与家族一致）；夏普按规则 §3
    扣 CASH_ANNUAL；expo = 平均实际仓位；tpy = |Δpos| 换仓天数 / 年数。
    """
    if g1 - g0 < 2 or g0 < s:
        return None
    seg = np.asarray(eq[g0 - s:g1 - s], dtype=float)
    if len(seg) < 2 or not np.all(np.isfinite(seg)):
        return None
    seg = seg / seg[0]
    m = _cost.perf(seg, periods=BARS_YEAR)
    vol = m["vol"]
    m["sharpe"] = (m["ann"] - CASH_ANNUAL) / vol if vol > 1e-8 else 0.0
    p = np.asarray(pos[g0:g1], dtype=float)
    m["expo"] = float(np.mean(p)) if len(p) else 0.0
    d = np.abs(np.diff(p, prepend=pos[g0 - 1] if g0 > 0 else 0.0))
    years = max((g1 - g0) / BARS_YEAR, 1e-9)
    m["tpy"] = float((d > 1e-9).sum() / years)
    return m


def evaluate_code(code, r, lk, meta, rows):
    close = S.base._arr(lk[code]["close"])
    dates = lk[code]["dates"]
    if len(close) != len(dates) or len(close) <= W + 2:
        return
    s = S.base.WARMUP
    sigs = S.sig_set(close, r, code, dates)      # 9 策略 + BH
    n = len(close)

    # 每条策略：复用 base.backtest 的全历史曲线；pos[t] = clip(sig[t-1])（T+1 收盘）
    series = {}
    for lb in LABELS:
        m, eq, _tr = S.base.backtest(close, sigs[lb], dates, code)
        pos = np.zeros(n, dtype=float)
        pos[s + 1:] = np.clip(np.asarray(sigs[lb], dtype=float).ravel()[s:n - 1], 0.0, 1.0)
        series[lb] = (eq, pos)
    # BH：满仓买入持有（base.backtest_bh 曲线），pos 恒 1
    _mbh, eq_bh = S.base.backtest_bh(close, dates, code)
    series[BH] = (eq_bh, np.ones(n, dtype=float))

    nav = n - W
    segs, hold, cut = seg_edges(nav)
    seg_lens = [e - s0 for s0, e in segs]
    hold_len = hold[1] - hold[0]
    sample_ok = (min(seg_lens) >= MIN_SEG_BARS and hold_len >= MIN_HOLD_BARS)
    gseg = [(W + s0, W + e) for s0, e in segs]     # 全局 bar 区间（加回预热 W）
    gsel = (W, W + cut)
    ghold = (W + hold[0], W + hold[1])

    def sm(lb, g):
        eq, pos = series[lb]
        return slice_metrics(eq, pos, s, g[0], g[1])

    bh_seg = [sm(BH, g) for g in gseg]
    bh_sel = sm(BH, gsel)
    bh_hold = sm(BH, ghold)
    weak = bh_sel is not None and bh_sel["sharpe"] <= WEAK_SHARPE_MAX
    expo_floor = EXPO_WEAK if weak else EXPO_MIN

    # 每段名次（含 BH 一起排，与参考实现一致）：夏普降序、暴露高者优先
    keys = list(LABELS) + [BH]
    ranks = {i: {} for i in range(N_SEG)}
    for i, g in enumerate(gseg):
        scored = []
        for k in keys:
            m = sm(k, g)
            if m is None:
                continue
            scored.append((k, m["sharpe"], m["expo"]))
        scored.sort(key=lambda t: (-t[1], -t[2]))
        for rk, (k, _sh, _ex) in enumerate(scored, 1):
            ranks[i][k] = rk
    n_cand = len(keys)
    top_m = min(max(2, math.ceil(n_cand / 3.0)), n_cand // 2)
    bottom = n_cand - math.ceil(n_cand / 3.0)

    for lb in LABELS:
        m_seg = [sm(lb, g) for g in gseg]
        m_sel = sm(lb, gsel)
        m_ho = sm(lb, ghold)
        if not (all(x is not None for x in m_seg) and m_sel and m_ho
                and all(x is not None for x in bh_seg) and bh_sel and bh_hold):
            continue

        dseg = [m_seg[i]["sharpe"] - bh_seg[i]["sharpe"] for i in range(N_SEG)]
        dfull = m_sel["sharpe"] - bh_sel["sharpe"]
        mdd, mdd_b = m_sel["mdd"], bh_sel["mdd"]
        mdd_ok = mdd >= mdd_b - MDD_TOL
        mdd_better = mdd - mdd_b > MDD_IMPROVE
        expo = m_sel["expo"]
        expo_ok = expo >= expo_floor - 1e-9
        ok_a = all(x > 0 for x in dseg) and dfull > GAIN_MIN and mdd_ok and expo_ok
        ok_b = (all(x > PATHB_TOL for x in dseg) and dfull > PATHB_TOL
                and mdd_better and expo_ok)
        gate1 = sample_ok and (ok_a or ok_b)
        path = "" if not sample_ok else ("A+B" if ok_a and ok_b else
                                         ("A" if ok_a else ("B" if ok_b else "")))

        rk = [ranks[i].get(lb, n_cand) for i in range(N_SEG)]
        hit = sum(1 for x in rk if x <= top_m)
        no_bottom = all(x <= bottom for x in rk)
        gate2 = sample_ok and hit >= math.ceil(N_SEG / 2.0) and no_bottom
        rank_std = float(np.std(rk))

        tpy_sel = m_sel["tpy"]
        gate3 = sample_ok and tpy_sel < TPY_MAX

        dg = m_ho["sharpe"] - bh_hold["sharpe"]
        dmdd = m_ho["mdd"] - bh_hold["mdd"]
        ho_expo_ok = m_ho["expo"] >= expo_floor - 1e-9
        ho_turn_ok = m_ho["tpy"] < TPY_MAX
        if not sample_ok:
            holdout_ok = False
        elif ok_a:
            holdout_ok = (dg > 0 and dmdd >= -MDD_TOL and ho_expo_ok and ho_turn_ok)
        elif ok_b:
            holdout_ok = (dg > PATHB_TOL and dmdd > MDD_IMPROVE
                          and ho_expo_ok and ho_turn_ok)
        else:
            holdout_ok = False

        if gate1 and gate2 and gate3 and holdout_ok and dfull > 0:
            tier = "配置"
        elif gate1 and gate2 and gate3:
            tier = "观察"
        else:
            tier = "不参与"

        rows.append(dict(
            code=code, name=NAMES.get(code, code), key=lb, label=lb,
            tier=tier, weak_leg=weak, expo_floor=expo_floor,
            sample_ok=sample_ok, seg_lens=seg_lens, hold_len=hold_len,
            start=str(dates[W])[:10], cut=str(dates[W + cut])[:10],
            end=str(dates[-1])[:10],
            bh_sel_sharpe=bh_sel["sharpe"], bh_hold_sharpe=bh_hold["sharpe"],
            cur=dict(ann=m_sel["ann"], mdd=m_sel["mdd"], sharpe=m_sel["sharpe"],
                     expo=m_sel["expo"], tpy=m_sel["tpy"]),
            hold=dict(ann=m_ho["ann"], mdd=m_ho["mdd"], sharpe=m_ho["sharpe"],
                      expo=m_ho["expo"], tpy=m_ho["tpy"],
                      sharpe_bh=bh_hold["sharpe"], mdd_bh=bh_hold["mdd"]),
            delta_seg=dseg, delta_full=dfull,
            delta_mdd=mdd - mdd_b, mdd_ok=mdd_ok, mdd_better=mdd_better,
            expo_ok=expo_ok, gate1=gate1, path=path,
            ranks=rk, top_m=top_m, bottom=bottom, hit=hit, no_bottom=no_bottom,
            rank_std=rank_std, gate2=gate2,
            tpy_sel=tpy_sel, gate3=gate3,
            holdout=dict(delta_sharpe=dg, delta_mdd=dmdd, expo=m_ho["expo"],
                         tpy=m_ho["tpy"], turn_ok=ho_turn_ok, pass_=holdout_ok),
        ))


def fail_reason(r):
    """未过闸的具体原因（配置行返回 —）。"""
    if r["tier"] == "配置":
        return "—"
    if not r["sample_ok"]:
        bad = [f"段{i + 1}={ln}<{MIN_SEG_BARS}" for i, ln in enumerate(r["seg_lens"])
               if ln < MIN_SEG_BARS]
        if r["hold_len"] < MIN_HOLD_BARS:
            bad.append(f"留出={r['hold_len']}<{MIN_HOLD_BARS}")
        return "样本不足[" + "，".join(bad) + "]"
    seg = r["delta_seg"]
    gf = r["delta_full"]
    bits = []
    if not r["gate1"]:
        fa = [f"段{i + 1}Δ{v:.2f}≤0" for i, v in enumerate(seg) if v <= 0]
        if gf <= GAIN_MIN:
            fa.append(f"选择段Δ{gf:.2f}≤{GAIN_MIN}")
        if not r["mdd_ok"]:
            fa.append("回撤恶化>2pp")
        if not r["expo_ok"]:
            fa.append(f"暴露{r['cur']['expo']:.0%}<{r['expo_floor']:.0%}")
        if fa:
            bits.append("路径A[" + "，".join(fa) + "]")
        fb = [f"段{i + 1}Δ{v:.2f}≤{PATHB_TOL}" for i, v in enumerate(seg) if v <= PATHB_TOL]
        if gf <= PATHB_TOL:
            fb.append(f"选择段Δ{gf:.2f}≤{PATHB_TOL}")
        if not r["mdd_better"]:
            fb.append("回撤改善≤5pp")
        if fb:
            bits.append("路径B[" + "，".join(fb) + "]")
        if not bits:
            bits.append("闸1未过")
    if not r["gate2"]:
        g2 = []
        if r["hit"] < 2:
            g2.append(f"一致性{r['hit']}/3<2")
        if not r["no_bottom"]:
            g2.append("掉后1/3(" + "、".join(f"段{i + 1}第{rn}名" for i, rn in
                                          enumerate(r["ranks"]) if rn > r["bottom"]) + ")")
        bits.append("闸2[" + "，".join(g2 or ["未过"]) + "]")
    if not r["gate3"]:
        bits.append(f"闸3[换手{r['tpy_sel']:.0f}≥{TPY_MAX}/年]")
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
            hh.append(f"留出暴露{h['expo']:.0%}<{r['expo_floor']:.0%}")
        if not h["turn_ok"]:
            hh.append(f"留出换手{h['tpy']:.0f}≥{TPY_MAX}/年")
        if r["delta_full"] <= 0:
            hh.append(f"选择段Δ{r['delta_full']:.2f}≤0")
        bits.append("留出[" + "，".join(hh or ["未过"]) + "]")
    return "；".join(bits) if bits else "—"


def fmt_table(headers, lines):
    sep = "|" + "|".join("---" for _ in headers) + "|"
    out = ["| " + " | ".join(headers) + " |", sep]
    out.extend("| " + " | ".join(x) + " |" for x in lines)
    return "\n".join(out)


def build_md(rows, meta):
    conf = [r for r in rows if r["tier"] == "配置"]
    obs = [r for r in rows if r["tier"] == "观察"]
    no_sample = [r for r in rows if not r["sample_ok"]]
    L = []
    L.append("# 技术指标家族 · 按选取规则 v3 重新对比（9 策略 × 31 标的）")
    L.append("")
    L.append(f"> 生成 {date.today()} · 脚本 `strategies/tech_indicators/research/strategy_compare/_pick_compare.py` · "
             "判定口径 `doc/_strategy_rule.md`（单标的策略选取规则 v3）· 同尺信号 `_sig9.py`。")
    L.append("> **与 compare.py / compare_all.py 的「全历史中位数」口径不同**：本表按规则 §0 铁律，"
             "全历史最优只作描述；每只标的独立做 70/30 切段 + 三闸 + 留出段验收 + 三级定级。"
             "模拟结果，非投资建议；研究产物，不进每日看板/调度。")
    L.append("")
    L.append("## 0. 冻结超参（看结果前定好）")
    L.append("")
    L.append(fmt_table(
        ["项", "值", "项", "值"],
        [
            ["候选", "v2/v3/v4/v6/v7/v11/v13/v17/v22（9 条）", "基准", "原始满仓买入持有（主基准，关层口径）"],
            ["选择段:留出段", f"70:30（预热 {W} 根后切）", "选择段内三段", "等长三段（各约 1/3）"],
            ["最小样本", f"子段≥{MIN_SEG_BARS}、留出≥{MIN_HOLD_BARS} 根", "段边界 embargo", f"{EMBARGO} 交易日"],
            ["主口径", "ΔSharpe = 策略 − BH；(年化−CASH)/波动", "年化基准", f"{int(BARS_YEAR)} bar/年（家族口径）"],
            ["暴露下限", f"常规 {EXPO_MIN:.0%}（弱势腿 {EXPO_WEAK:.0%}）", "换手闸（闸3）", f"tpy < {TPY_MAX} 次/年（选择段 + 留出段）"],
            ["弱势腿判据", f"选择段 BH 夏普 ≤ {WEAK_SHARPE_MAX}", "路径 A", f"三段>0、选择段>{GAIN_MIN}、MDD 恶化≤{MDD_TOL:.0%}"],
            ["路径 B", f"三段/选择段>{PATHB_TOL}、MDD 改善>{MDD_IMPROVE:.0%}", "一致性", "过半段进 top_m；无后 1/3 段"],
            ["留出段", "只验收一次，不回头调参", "样本不足", "只描述、不参与定级"],
        ]))
    L.append("")
    L.append("> **关层口径**：9 条候选都是独立方向策略，没有统一的 V10 波动层叠加层，"
             "故只验主基准（买入持有）、不设同层基准，暴露门槛**不减半**（常规 20%、弱势腿 10%）。"
             "这与 vol_legs 的「统一开波动层」研究不是同一课题。")
    L.append("> **tpy 口径**：本家族执行层 T+1 收盘、5bp、无场外锁仓/无 10pp step 闸，"
             "按实际成交仓位换仓天数 ÷ 年数（365 bar/年）计；与 vol_legs 场外锁仓的 tpy 不同，如实标注。")
    L.append("> **弱势腿豁免**：选择段 BH 夏普 ≤ 0.05 的标的，暴露下限 20%→10%（不是取消）；"
             "认定每轮用选择段重算、不事后回填，产物中标注 `·弱势腿豁免`。")
    L.append("")
    L.append("## 1. 一页结论 · 按三闸定级")
    L.append("")
    L.append(f"- 共 {len(rows)} 条（策略×标的）记录；**配置 {len(conf)}、观察 {len(obs)}、不参与 "
             f"{len(rows) - len(conf) - len(obs)}**；样本不足 {len(no_sample)}。")
    if conf:
        L.append("- **配置清单**：" + "、".join(
            f"{r['name']}·{r['label']}(Δ{num(r['delta_full'], 2)})" for r in conf))
    else:
        L.append("- **配置清单**：无。")
    L.append("")
    code_rank = {}
    for r in rows:
        v = 0 if r["tier"] == "配置" else 1 if r["tier"] == "观察" else 2
        code_rank[r["code"]] = min(code_rank.get(r["code"], 9), v)
    ordered_codes = sorted(code_rank, key=lambda c: (code_rank[c], c))
    for code in ordered_codes:
        sub = [r for r in rows if r["code"] == code]
        sub.sort(key=lambda r: (0 if r["tier"] == "配置" else 1 if r["tier"] == "观察" else 2,
                                -r["delta_full"]))
        nm = sub[0]["name"]
        weak = sub[0]["weak_leg"]
        L.append(f"### {nm}（{code}）" + (" · 弱势腿豁免" if weak else ""))
        L.append("")
        lines = []
        for r in sub:
            mark = "（豁免）" if r["weak_leg"] else ""
            lines.append([
                r["tier"], r["label"], num(r["delta_full"], 2),
                "/".join(f"{x:+.2f}" for x in r["delta_seg"]),
                num(r["cur"]["sharpe"], 2), pct(r["cur"]["mdd"], 1),
                pct(r["cur"]["expo"], 0) + mark, f"{r['tpy_sel']:.0f}",
                "Y" if r["gate1"] else "N", "Y" if r["gate2"] else "N",
                "Y" if r["gate3"] else "N",
                f"{r['hit']}/3", num(r["holdout"]["delta_sharpe"], 2),
                "过" if r["holdout"]["pass_"] else "未过",
                fail_reason(r),
            ])
        L.append(fmt_table(
            ["定级", "策略", "Δ夏普", "三段Δ", "夏普", "回撤", "暴露", "换手/年",
             "闸1", "闸2", "闸3", "一致性", "留出Δ", "留出", "未过原因"],
            lines))
        L.append("")

    L.append("## 2. 策略池级汇总")
    L.append("")
    srows = []
    for lb in LABELS:
        sub = [r for r in rows if r["label"] == lb]
        c = sum(1 for r in sub if r["tier"] == "配置")
        o = sum(1 for r in sub if r["tier"] == "观察")
        sampled = [r for r in sub if r["sample_ok"]]
        srows.append([lb, str(c), str(o), str(len(sub) - c - o),
                      num(float(np.median([r["delta_full"] for r in sampled]))) if sampled else "—",
                      f"{sum(1 for r in sampled if r['gate1'])}/{len(sampled)}",
                      f"{sum(1 for r in sampled if r['gate2'])}/{len(sampled)}",
                      f"{sum(1 for r in sampled if r['gate3'])}/{len(sampled)}"])
    L.append(fmt_table(["策略", "配置", "观察", "不参与", "抽样标的中位Δ夏普",
                        "闸1过", "闸2过", "闸3过"], srows))
    L.append("")
    L.append("> 与旧对比（compare_all.py 把 v22/v7/v6 列为「优秀/可用」）对照："
             "本规则加了分段一致性、暴露下限与留出段验收，靠长期空仓吃货基或全历史极值拿到的高夏普会被过滤；"
             "这是口径差异，不是对旧结论的否定。")
    L.append("")
    L.append("## 3. 口径与维护")
    L.append("")
    L.append(f"1. 切段：信号用全历史算、统计窗口另截（仓库惯例）；起点对齐第 {W} 根；"
             f"选择段内等长三段（各约 1/3），三段 + 留出段之间留 {EMBARGO} 交易日 embargo、不重叠；"
             f"每子段≥{MIN_SEG_BARS} 根、留出段≥{MIN_HOLD_BARS} 根，不足判样本不足、只描述不参与定级。")
    L.append("2. 三闸独立判定，任一不过即淘汰：`配置` = 三闸 + 留出段全过 + 选择段整体 Δ夏普>0；"
             "`观察` = 三闸过但留出段未过；`不参与` = 三闸任一未过或样本不足。留出段只在最后用一次。")
    L.append("3. 机读产物 `_pick_compare.jsonl` 的 `tier` / `gate1` / `gate2` / `gate3` / "
             "`holdout.pass_` 为判定字段，`delta_seg` / `delta_full` / `delta_mdd` / "
             "`tpy_sel` / `holdout.tpy` / `weak_leg` / `expo_floor` 为复核字段。要引用结论请读这些字段，"
             "不要硬写策略名。")
    L.append("4. 重跑：任一策略信号或行情更新后执行 "
             "`python strategies/tech_indicators/research/strategy_compare/_pick_compare.py`。"
             "季度/半年重跑；结构性变化提前重跑并写明原因。重复评估按规则 §0 滚动：旧留出段并入选择段，"
             "重新指定最近 30% 留出，不得对同一留出段反复验收。")
    L.append("")
    return "\n".join(L)


def main():
    global NAMES
    ind, lk = S.load()
    meta = {x["code"]: x for x in S._pool.rows()}
    NAMES = S.names(meta)
    rows = []
    for code, r in ind.items():
        print(f"[pick_compare] {code} ...", flush=True)
        evaluate_code(code, r, lk, meta, rows)
    if not rows:
        raise RuntimeError("没有可分析的标的，检查行情库/池")
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(build_md(rows, meta))
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for r in sorted(rows, key=lambda x: (x["code"], x["label"])):
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    n_conf = sum(1 for r in rows if r["tier"] == "配置")
    n_obs = sum(1 for r in rows if r["tier"] == "观察")
    print(f"[pick_compare] {len(rows)} 条 · 配置 {n_conf} / 观察 {n_obs} → {OUT_MD}")


if __name__ == "__main__":
    main()
