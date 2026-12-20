#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 候选温度算法选取 —— 严格按 doc/_strategy_rule.md 执行。

与 compare.py（全历史 Calmar/Sharpe 名次平均，属"全历史取 max"、有赢家诅咒）不同，
本脚本实现规则的核心纪律：

  1. 超参先看结果前冻结（§1）：选择段 70% / 留出段 30%（留出 = 最近 30%）；
     选择段内固定切 3 等长段（K_sel=3）；段间 embargo；top_m = max(2, ceil(N/3))；
     暴露 ≥20%；MDD 恶化 ≤2pp 或改善 >5pp；年均调仓 <50。
  2. 选择段与留出段物理隔离（§2/§0）：留出段每轮评估只用一次；重跑时上一轮留出段
     整体并入选择段并重新指定新的最近 30%（本脚本首轮口径，滚动规则写在报告里）。
  3. 打分唯一主口径（§3）：ΔSharpe = Sharpe(策略) − Sharpe(基准)，
     Sharpe = (年化收益 − CASH_ANNUAL)/年化波动；主基准 = 满仓买入持有（bench_ew_bh）；
     另记 Δ年化、ΔMDD（有符号）、暴露、tpy（年均调仓次数）。
  4. 三闸独立判定（§4）：闸1 有效性（路径A/路径B）、闸2 一致性（≥ceil(K_sel/2) 段进
     top_m 且无段掉进后 1/3）、闸3 调仓（<50 次/年）；任一不过即淘汰。
  5. 留出段一次性验收（§5）：只对过三闸的策略跑，口径同 §4，另要求选择段整体
     ΔSharpe > 0；不留出段反复验收，不重做相对排名。
  6. 三级定级（§5）：配置 / 观察 / 不参与；样本不足归"不参与"、只描述。
  7. 决策记录（§6）：标的、候选集、基准、切段边界、超参表、每段四元组、三闸结果、
     验收结果、豁免标记、级别、日期，全部落 JSON + MD。

频率适配说明（务必读）：规则原文以"日频根数"写（预热 W=300、最小样本 250 根、
embargo ≥5 交易日）。本策略是**月度再平衡**，故按频率折算：
  * 最小样本 250 日 ≈ 12 个月（250/21）；选择段每个子段与留出段均 ≥12 个月；
  * embargo ≥5 交易日 → 1 个月（保守取整月）；
  * 预热 W：温度分位在完整面板上算满 36 个月（rule.PCT_MIN_N），且 research 面板内
    PB/RSI/拥挤度分位再算一次需 36/12 个月；candidates 共同样本（_common）已保证
    所有候选 jointly 有效，即共同样本本身已是"预热后"样本，故不再额外砍 W。
  * tpy：月度下按"相邻月目标仓位任一标的变动 >2pp 记一次调仓"年化；另记
    10pp-step（仓位合计变动 >10pp）作记录项。月度策略 tpy 天然 <50。

本脚本只做"选哪个温度算法"的研究判定，不自动改生产参数/看板（AGENTS.md §9/§11）。

产物：research/v13_pick/_v13_pick.md · research/v13_pick/_v13_pick.json
重跑：python strategies/dividend/v13_divtemp/research/v13_pick/pick.py
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))          # research/v13_pick
_RES = os.path.dirname(_DIR)                               # research（candidates 所在）
_V13 = os.path.dirname(_RES)                               # v13_divtemp
_STRAT = os.path.dirname(_V13)                             # dividend
_ROOT = os.path.dirname(os.path.dirname(_STRAT))           # 仓库根
for p in (_DIR, _RES, _V13, _STRAT, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

# 先冻结超参（任何结果计算之前）
SEL_RATIO = 0.70       # 选择段 = 最早 70%，留出段 = 最近 30%
K_SEL = 3              # 选择段固定等长三段
EMBARGO_M = 1          # 段间/切段处分隔月数（≈5 交易日）
MIN_MONTHS = 12        # 最小有效样本（≈250 交易日）
EXPO_FLOOR = 0.20      # 平均仓位暴露硬下限
WEAK_EXPO_FLOOR = 0.10 # 弱势腿放宽下限
MDD_WORSE_PP = 2.0     # MDD 恶化上限（pp）
MDD_BETTER_PP = 5.0    # 路径B 要求 MDD 改善下限（pp）
TPY_MAX = 50.0         # 年均调仓上限
WEAK_SHARPE = 0.05     # 弱势腿判据：选择段买入持有夏普 ≤ 此值
TOP_M = None           # 运行时按 max(2, ceil(N/3)) 计算

import data as D  # noqa: E402
import factors as F  # noqa: E402
import rule  # noqa: E402
import strategy_backtest as S  # noqa: E402
import candidates as C  # noqa: E402

A4 = ["000922", "H30269", "000824", "000825"]
B5 = S.LONG5
C7 = rule.CODES
PRIMARY = "A股4指数（合成收益）"   # 最长、最可信样本，作为定级主样本

SAMPLES = [
    ("A股4指数（合成收益）", A4, "synth",
     "A 股价格收益 + 真实股息率/12；4 只全 A 股红利"),
    ("含港股5指数（合成收益）", B5, "synth",
     "A 股价格收益 + 真实股息率/12；港股仅价格收益（避免反推 dy 前视）"),
    ("7只基金净值", C7, "nav",
     "基金累计净值（含分红再投、已扣费用）"),
]


# ------------------------------------------------------------------ 工具
def _common(mats: dict, R: pd.DataFrame) -> pd.DatetimeIndex:
    common = None
    for T in mats.values():
        v = T.dropna(how="any").index
        common = v if common is None else common.intersection(v)
    return common.intersection(R.dropna(how="any").index).sort_values()


def _split(n: int):
    """返回 (选择段三段 [(a,b),...], 留出段 (a,b))，均为 [a,b) 行位切片。

    段间与选择段→留出段之间各留 EMBARGO_M 个隔离月。
    """
    n_sel = int(n * SEL_RATIO)
    room = n_sel - (K_SEL - 1) * EMBARGO_M
    base, rem = divmod(room, K_SEL)
    segs, pos = [], 0
    for j in range(K_SEL):
        length = base + (1 if j < rem else 0)
        segs.append((pos, pos + length))
        pos += length + (EMBARGO_M if j < K_SEL - 1 else 0)
    hold = (min(n_sel + EMBARGO_M, n), n)
    return segs, hold


def _tpy(T: pd.DataFrame, idx: pd.DatetimeIndex) -> dict:
    """月度调仓频率：相邻月目标权重任一标的变动 >2pp 计一次；>10pp-step 作记录。"""
    n = len(T.columns)
    W = pd.DataFrame({c: [S.mult(float(x), "base") for x in T[c]] for c in T.columns},
                     index=idx).astype(float) / n
    diff = W.diff().abs().max(axis=1)
    expo = W.sum(axis=1).diff().abs()
    years = (idx[-1] - idx[0]).days / 365.25 if len(idx) > 1 else np.nan
    tpy = float((diff > 0.02).sum()) / years if years and years > 0 else np.nan
    tpy10 = float((expo > 0.10).sum()) / years if years and years > 0 else np.nan
    return dict(tpy=tpy, tpy10=tpy10)


def _metrics(R: pd.DataFrame, T: pd.DataFrame, kind: str = "bh") -> dict:
    """在一个切片上同时评策略与基准，返回 Δ 口径指标。"""
    idx = R.index.intersection(T.index).sort_values()
    Rs, Ts = R.loc[idx], T.loc[idx]
    s = S.simulate(Rs, Ts, "base")                       # 温度折扣执行规则统一
    b = S.bench_ew_bh(Rs) if kind == "bh" else S.bench_ew_rebal(Rs)
    p, q = S.perf(s), S.perf(b)
    q_rebal = S.perf(S.bench_ew_rebal(Rs))
    d = dict(n=len(idx) - 1, start=idx[0], end=idx[-1],
             sharpe=p["sharpe"], bench_sharpe=q["sharpe"], d_sharpe=p["sharpe"] - q["sharpe"],
             d_sharpe_rebal=p["sharpe"] - q_rebal["sharpe"],
             cagr=p["cagr"], bench_cagr=q["cagr"], d_cagr=p["cagr"] - q["cagr"],
             mdd=p["mdd"], bench_mdd=q["mdd"], d_mdd=p["mdd"] - q["mdd"],
             calmar=p["calmar"], vol=p["vol"],
             exposure=s.attrs["exposure"], turnover=s.attrs["turnover"])
    d.update(_tpy(Ts, idx))
    return d


def _sg(v, digits=3):
    return round(float(v), digits) if isinstance(v, (int, float, np.floating)) and np.isfinite(v) else None


def _fmt(v, digits=2, plus=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{v:+.{digits}f}" if plus else f"{v:.{digits}f}"


# ------------------------------------------------------------------ 判定
def _gate1(segs, sel, floor) -> dict:
    """有效性（§11.1 路径A / 路径B）。MDD 用有符号口径：越接近 0 越浅。"""
    seg_ds = [s["d_sharpe"] for s in segs]
    expo_ok = sel["exposure"] >= floor
    a_seg = all(x > 0 for x in seg_ds)
    a_all = sel["d_sharpe"] > 0.1
    a_mdd = sel["mdd"] >= sel["bench_mdd"] - MDD_WORSE_PP
    b_seg = all(x > -0.1 for x in seg_ds)
    b_all = sel["d_sharpe"] > -0.1
    b_mdd = sel["mdd"] > sel["bench_mdd"] + MDD_BETTER_PP
    path = "A" if (a_seg and a_all and a_mdd and expo_ok) else (
        "B" if (b_seg and b_all and b_mdd and expo_ok) else None)
    return dict(path=path, ok=path is not None,
                a=dict(seg_gt0=a_seg, all_gt01=a_all, mdd_ok=a_mdd),
                b=dict(seg_gt_m01=b_seg, all_gt_m01=b_all, mdd_ok=b_mdd),
                exposure=sel["exposure"], expo_floor=floor, exposure_ok=expo_ok,
                seg_ds=seg_ds, sel_d_sharpe=sel["d_sharpe"],
                mdd=sel["mdd"], bench_mdd=sel["bench_mdd"])


def _gate2(ranks, top_m, n_cand) -> dict:
    """一致性：≥ceil(K_sel/2) 段进 top_m；任一段掉进后 1/3 直接淘汰。"""
    need = math.ceil(K_SEL / 2)
    n_top = sum(1 for r in ranks if r <= top_m)
    bottom_start = n_cand - math.ceil(n_cand / 3) + 1
    any_bottom = any(r >= bottom_start for r in ranks)
    return dict(ok=(n_top >= need and not any_bottom), n_top=n_top, need=need,
                ranks=ranks, top_m=top_m, bottom_start=bottom_start,
                any_bottom=any_bottom)


def _gate3(sel) -> dict:
    return dict(ok=sel["tpy"] < TPY_MAX, tpy=sel["tpy"], tpy10=sel["tpy10"],
                max_tpy=TPY_MAX)


def _holdout(sel, hold, path, floor) -> dict:
    """留出段一次性验收（§5）：不重做相对排名，口径同 §4 + 选择段整体 ΔSharpe>0。"""
    expo_ok = hold["exposure"] >= floor
    tpy_ok = hold["tpy"] < TPY_MAX and sel["tpy"] < TPY_MAX
    sel_all_ok = sel["d_sharpe"] > 0
    if path == "A":
        d_ok = hold["d_sharpe"] > 0
        mdd_ok = hold["mdd"] >= hold["bench_mdd"] - MDD_WORSE_PP
    elif path == "B":
        d_ok = hold["d_sharpe"] > -0.1
        mdd_ok = hold["mdd"] > hold["bench_mdd"] + MDD_BETTER_PP
    else:
        d_ok = mdd_ok = False
    ok = d_ok and mdd_ok and expo_ok and tpy_ok and sel_all_ok
    return dict(ok=ok, d_sharpe=hold["d_sharpe"], d_ok=d_ok,
                d_mdd=hold["d_mdd"], mdd=hold["mdd"], bench_mdd=hold["bench_mdd"], mdd_ok=mdd_ok,
                exposure=hold["exposure"], exposure_ok=expo_ok,
                tpy=hold["tpy"], tpy_ok=tpy_ok, sel_all_ok=sel_all_ok,
                n=hold["n"], start=hold["start"], end=hold["end"])


# ------------------------------------------------------------------ 主流程
def run_sample(name: str, codes, kind: str, desc: str, res: dict, raw: dict) -> dict:
    R = S.synthetic_tr(res, codes) if kind == "synth" else S.fund_nav(codes)
    mats = {k: pd.DataFrame({c: C.heat_by_code(res, c)[k] for c in codes}) for k in C.MAIN}
    common = _common(mats, R)
    Rs = R.loc[common]
    n = len(common)

    n_cand = len(C.MAIN)
    top_m = max(2, math.ceil(n_cand / 3))
    assert top_m <= n_cand / 2.0

    seg_bounds, hold_bounds = _split(n)
    seg_idx = [common[a:b] for a, b in seg_bounds]
    hold_idx = common[hold_bounds[0]:hold_bounds[1]]
    seg_ok = [len(x) - 1 >= MIN_MONTHS for x in seg_idx]
    hold_ok = len(hold_idx) - 1 >= MIN_MONTHS
    sufficient = all(seg_ok) and hold_ok

    # 弱势腿认定（每轮用选择段买入持有夏普重算；这里"标的"是合成篮子）
    sel_idx = common[:int(n * SEL_RATIO)]
    bh_sel = S.bench_ew_bh(Rs.loc[sel_idx])
    weak = S.perf(bh_sel)["sharpe"] <= WEAK_SHARPE
    floor = WEAK_EXPO_FLOOR if weak else EXPO_FLOOR

    # 基准（主口径 = 满仓买入持有；另记月再平衡）
    b_all = S.perf(S.bench_ew_bh(Rs))

    per = {}
    for cand in C.MAIN:
        T = mats[cand].loc[common]
        segs = [_metrics(Rs.loc[ix], T.loc[ix]) for ix in seg_idx] if sufficient else []
        sel = _metrics(Rs.loc[sel_idx], T.loc[sel_idx])
        hold = _metrics(Rs.loc[hold_idx], T.loc[hold_idx]) if hold_ok else None

        # 闸2 的相对排名只在选择段三段内做（交错：每段所有候选一起 rank）
        ranks = [None] * K_SEL

        if sufficient:
            g1 = _gate1(segs, sel, floor)
            g3 = _gate3(sel)
            # hold 验收先算，g2 排名稍后统一填
            hv = _holdout(sel, hold, g1["path"], floor) if hold is not None else None
        else:
            g1 = dict(path=None, ok=False, a={}, b={}, exposure=sel["exposure"],
                      expo_floor=floor, exposure_ok=False, seg_ds=[],
                      sel_d_sharpe=sel["d_sharpe"], mdd=sel["mdd"], bench_mdd=sel["bench_mdd"])
            g3 = dict(ok=False, tpy=sel["tpy"], tpy10=sel["tpy10"], max_tpy=TPY_MAX)
            hv = None

        per[cand] = dict(segs=segs, sel=sel, hold=hold, ranks=ranks,
                         g1=g1, g2=None, g3=g3, hold_val=hv, grade=None)

    # 统一计算闸2：每个选择段按 d_sharpe 对全部候选排名（大者靠前）
    if sufficient:
        for j in range(K_SEL):
            order = sorted(C.MAIN, key=lambda c: per[c]["segs"][j]["d_sharpe"], reverse=True)
            rank_map = {c: i + 1 for i, c in enumerate(order)}
            for c in C.MAIN:
                per[c]["ranks"][j] = rank_map[c]
        for c in C.MAIN:
            per[c]["g2"] = _gate2(per[c]["ranks"], top_m, n_cand)

    # 定级
    for cand in C.MAIN:
        p = per[cand]
        if not sufficient:
            p["grade"] = "不参与"
            p["grade_reason"] = f"样本不足：选择段三段或留出段 <{MIN_MONTHS} 有效月"
        else:
            g1, g2, g3, hv = p["g1"], p["g2"], p["g3"], p["hold_val"]
            if not (g1["ok"] and g2["ok"] and g3["ok"]):
                p["grade"] = "不参与"
                fails = []
                if not g1["ok"]:
                    fails.append("闸1有效性")
                if not g2["ok"]:
                    fails.append("闸2一致性")
                if not g3["ok"]:
                    fails.append("闸3调仓")
                p["grade_reason"] = "、".join(fails) + "未过"
            elif hv["ok"]:
                p["grade"] = "配置"
                p["grade_reason"] = "三闸通过 + 留出段验收通过"
            else:
                p["grade"] = "观察"
                p["grade_reason"] = "三闸通过但留出段未过，不配置、下期重验"

    return dict(name=name, codes=codes, kind=kind, desc=desc, primary=(name == PRIMARY),
                start=common[0], end=common[-1], n=n - 1, common_n=n,
                sel_bounds=[dict(start=str(seg_idx[j][0].date()), end=str(seg_idx[j][-1].date()),
                                 n=len(seg_idx[j]) - 1, ok=seg_ok[j]) for j in range(K_SEL)],
                hold_bound=dict(start=str(hold_idx[0].date()), end=str(hold_idx[-1].date()),
                                n=len(hold_idx) - 1, ok=hold_ok),
                embargo_m=EMBARGO_M, min_months=MIN_MONTHS, sufficient=sufficient,
                weak_leg=weak, expo_floor=floor, top_m=top_m, n_cand=n_cand,
                bench=b_all, per=per)


def main() -> None:
    raw = D.load()
    res = F.compute(raw)
    samples = [run_sample(n, cs, k, d, res, raw) for n, cs, k, d in SAMPLES]

    # 主样本定级 -> 跨样本一致性降级
    primary = next(s for s in samples if s["primary"])
    final = {}
    for c in C.MAIN:
        g = primary["per"][c]["grade"]
        reasons = [primary["per"][c]["grade_reason"]]
        # 另一个有效样本若判"不参与"，把主样本"配置"降级为"观察"
        for s in samples:
            if s["primary"] or not s["sufficient"]:
                continue
            og = s["per"][c]["grade"]
            if g == "配置" and og == "不参与":
                g = "观察"
                reasons.append(f"{s['name']} 判不参与（跨样本不一致，降级）")
            reasons.append(f"{s['name']}={og}")
        final[c] = dict(grade=g, reason="；".join(reasons),
                        by_sample={s["name"]: s["per"][c]["grade"] for s in samples})

    # ---------------------------------------------------------------- 报告
    L = []
    L.append("# V13 · 候选温度算法选取（按 `doc/_strategy_rule.md` v3）\n")
    L.append(f"> 生成 {pd.Timestamp.now():%Y-%m-%d %H:%M} · 数据截至 **{raw['asof'].date()}** · "
             f"统一执行：温度折扣 0.25/0.5/0.75/1，月再平衡，单边 0.10%，现金 1.5%/年\n")
    L.append("> 与 `_v13_research.md`（全历史 Calmar/Sharpe 名次平均）不同：本表用**选择段/留出段物理隔离**"
             "+ 三闸 + 一次性样本外验收，遵循「全历史最优只当描述、不能当预期」与「留出段每轮只用一次」。\n")

    L.append("## 0. 冻结超参（看结果前定好）\n")
    L.append("| 项 | 值 | 频率折算/说明 |")
    L.append("|---|---:|---|")
    L.append(f"| 选择段 : 留出段 | {SEL_RATIO*100:.0f} : {(1-SEL_RATIO)*100:.0f} | 留出 = 最近 30%，每轮只用一次；"
             "重跑时旧留出段并入选择段并重新指定新的最近 30% |")
    L.append(f"| 预热 W | 300 根（日频） | 月度下分位面板已算满 36 月、research 面板再算 36 月；"
             "共同样本已 post-warmup，不额外砍 W |")
    L.append(f"| 选择段数 K_sel | {K_SEL} | 选择段内按时间顺序固定等长三段 |")
    L.append(f"| 最小样本 | 250 根（日频）≈ {MIN_MONTHS} 月 | 每段与留出段均 ≥{MIN_MONTHS} 有效月；不足判样本不足 |")
    L.append(f"| embargo | ≥5 交易日 → {EMBARGO_M} 月 | 段间与切段处分隔 |")
    L.append(f"| top_m | max(2, ⌈N/3⌉) = {primary['top_m']} | N={primary['n_cand']}，≤前 50% |")
    L.append(f"| 仓位暴露 | ≥{EXPO_FLOOR*100:.0f}% | 弱势腿 ≥{WEAK_EXPO_FLOOR*100:.0f}%；"
             "本策略不叠波动层，不再减半 |")
    L.append(f"| 回撤 | 恶化 ≤{MDD_WORSE_PP}pp 或改善 >{MDD_BETTER_PP}pp | 有符号 MDD 口径 |")
    L.append(f"| 年均调仓 tpy | <{TPY_MAX:.0f} 次/年 | 选择段与留出段均验；月度下按相邻月任一权重变动 >2pp 计一次 |")
    L.append("")

    L.append("## 1. 样本与切段\n")
    L.append("| 样本 | 共同月（预热后） | 选择段三段（月数） | 留出段（月数） | 弱势腿 | 暴露下限 |")
    L.append("|---|---:|---|---|---|---:|")
    for s in samples:
        sg = "、".join(f"{b['start']}~{b['end']}({b['n']})" for b in s["sel_bounds"])
        L.append(f"| {s['name']}{'（主）' if s['primary'] else ''} | {s['start']:%Y-%m}~{s['end']:%Y-%m}（{s['n']}） | "
                 f"{sg} | {s['hold_bound']['start']}~{s['hold_bound']['end']}({s['hold_bound']['n']}) | "
                 f"{'是' if s['weak_leg'] else '否'} | {s['expo_floor']*100:.0f}% |")
    L.append(f"\n> `{primary['desc']}`。留出段采样本最近 30%，与选择段间留 {EMBARGO_M} 月 embargo；"
             f"样本不足（任一段 <{MIN_MONTHS} 月）只描述、不参与定级。\n")

    L.append("## 2. 打分口径\n")
    L.append("- 唯一主口径：`ΔSharpe = Sharpe(候选) − Sharpe(基准)`，`Sharpe = (年化 − 1.5%) / 年化波动`。"
             "主基准 = 满仓等权买入持有（`bench_ew_bh`）；月再平衡作更严格旁证。\n")
    L.append("- 每段输出四元组 `(Δ年化, ΔMDD, 暴露, tpy)` 并排名；辅助 `Δ年化`、`ΔMDD`（有符号，正=更浅）。\n")
    L.append("- 闸1 路径A：三段 ΔSharpe>0、选择段整体 >0.1、MDD 恶化 ≤2pp；"
             "路径B：三段 >−0.1、整体 >−0.1、MDD 改善 >5pp；两路径均要求暴露 ≥下限。\n")
    L.append("- 闸2：≥⌈3/2⌉=2 段进 top_m=3，任一段掉进后 1/3（rank≥7）淘汰。\n")
    L.append("- 闸3：选择段 tpy<50；留出段另验。\n")

    L.append("## 3. 选择段：三段 ΔSharpe 与闸1/闸2/闸3\n")
    for s in samples:
        L.append(f"### {s['name']}{'（主样本）' if s['primary'] else ''}\n")
        if not s["sufficient"]:
            L.append(f"- ⚠ 样本不足：选择段三段或留出段 <{MIN_MONTHS} 月，仅描述三闸读数、不参与定级。\n")
        L.append("| 候选 | 段1 ΔSh | 段2 ΔSh | 段3 ΔSh | 整体 ΔSh | ΔMDD(pp) | 暴露 | tpy | 路径 | 三闸 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for c in C.MAIN:
            p = s["per"][c]
            segs = p["segs"]
            ds = [_fmt(x["d_sharpe"], 2, True) for x in segs] if segs else ["—"] * K_SEL
            sel = p["sel"]
            g1, g2, g3 = p["g1"], p["g2"], p["g3"]
            path_label = g1["path"] or "—"
            gtxt = (f"{'✓' if g1['ok'] else '✗'}1 {'✓' if g2 and g2['ok'] else '✗'}2 "
                    f"{'✓' if g3['ok'] else '✗'}3")
            L.append(f"| {c} | {ds[0]} | {ds[1]} | {ds[2]} | {_fmt(sel['d_sharpe'],2,True)} | "
                     f"{_fmt(sel['d_mdd'],2,True)} | {sel['exposure']*100:.0f}% | {_fmt(sel['tpy'],1)} | "
                     f"{path_label} | {gtxt} |")
        L.append("")

    L.append("> ⚠ **近零分段的可解释性**：若某段所有候选都判「冷」（温度 <65 → 仓位系数 1.0 → 100% 持仓），"
             "则策略退化为满仓等权月再平衡，此时相对「买入持有」基准的 ΔSharpe 只反映再平衡小效应（≈0），"
             "且候选之间 ΔSharpe 几乎相同 → 闸2 的段内排名在该段近似随机。这类段不能当作「信号有效」的证据，"
             "只能说明该期温度信号未触发减仓。A 股 4 指数样本的段2(2020-01~2021-12)、段3(2022-02~2024-01) 即属此情形。\n")

    L.append("### 更严格基准旁证（满仓等权月再平衡）\n")
    L.append("| 候选 | 选择段整体 ΔSh(月再平衡) | 留出 ΔSh(月再平衡) |")
    L.append("|---|---:|---:|")
    for c in C.MAIN:
        p = primary["per"][c]
        hd = p["hold"]["d_sharpe_rebal"] if p["hold"] else None
        L.append(f"| {c} | {_fmt(p['sel'].get('d_sharpe_rebal'),2,True)} | "
                 f"{_fmt(hd,2,True)} |")
    L.append("")

    L.append("## 4. 留出段一次性验收（仅过三闸者）\n")
    for s in samples:
        if not s["sufficient"]:
            continue
        L.append(f"### {s['name']}\n")
        L.append("| 候选 | 留出 ΔSh | ΔMDD(pp) | 暴露 | tpy | 选择段整体ΔSh>0 | 验收 |")
        L.append("|---|---:|---:|---:|---:|---|---|")
        for c in C.MAIN:
            p = s["per"][c]
            if not (p["g1"]["ok"] and p["g2"]["ok"] and p["g3"]["ok"]):
                continue
            h = p["hold_val"]
            L.append(f"| {c} | {_fmt(h['d_sharpe'],2,True)} | {_fmt(h['d_mdd'],2,True)} | "
                     f"{h['exposure']*100:.0f}% | {_fmt(h['tpy'],1)} | "
                     f"{'✓' if h['sel_all_ok'] else '✗'} | {'通过' if h['ok'] else '未过'} |")
        L.append("")

    L.append("## 5. 定级（主样本 + 跨样本一致性）\n")
    L.append("| 候选 | 综合级别 | A4 | B5 | C7 | 依据 |")
    L.append("|---|---|---|---|---|---|")
    for c in C.MAIN:
        f = final[c]
        bs = f["by_sample"]
        L.append(f"| **{c}** | **{f['grade']}** | {bs.get('A股4指数（合成收益）','—')} | "
                 f"{bs.get('含港股5指数（合成收益）','—')} | {bs.get('7只基金净值','—')} | {f['reason']} |")
    L.append("")

    winners = [c for c in C.MAIN if final[c]["grade"] == "配置"]
    L.append("## 6. 结论与执行信号\n")
    if winners:
        L.append(f"- 按规则通过三闸 + 留出段验收、且跨样本一致的候选：**{', '.join(winners)}**。"
                 "这是「配置」级建议，但是否写入生产参数/看板仍需用户明确指令（AGENTS.md §9/§11）。")
    else:
        L.append("- **无候选达到「配置」级**：主样本三闸/留出段未全过，或跨样本不一致。"
                 "按规则应维持现状（当前 V13 执行信号为 `pe_pb`），把表现最好的候选列为「观察」、下期重验。")
    L.append("- 与 `_v13_research.md` 的差异：那份是全历史名次平均（赢家诅咒、留出段被反复看）；"
             "本表把留出段物理隔离且只用一次，若两者第一名不同，以本表的规则判定为准做研究记录，"
             "但同样不自动切换执行信号。\n")
    L.append("- 三段切分、超参、每段四元组、三闸明细、验收结果与豁免标记均已写入 `_v13_pick.json`，供季度/半年重跑比对。\n")

    L.append("## 7. 决策记录（规则 §6 必填项）\n")
    L.append(f"- 标的：A 股 4 红利合成 / 含港股 5 指数合成 / 7 只基金净值；候选集：{', '.join(C.MAIN)}"
             f"（abs_div、south 为参考行，不参与）。")
    L.append("- 基准：主 = 满仓等权买入持有；旁证 = 满仓等权月再平衡；开层策略不存在，故无第二同层基准。")
    L.append(f"- 切段边界与超参：见 §0/§1；每段四元组：见 §3 与 JSON。")
    L.append(f"- 三闸结果（含 tpy_sel / holdout.tpy）：见 §3/§4 与 JSON；豁免标记："
             + "、".join(f"{s['name']}={'弱势腿豁免' if s['weak_leg'] else '无'}" for s in samples) + "。")
    L.append(f"- 级别与日期：见 §5；生成 {pd.Timestamp.now():%Y-%m-%d}，数据截至 {raw['asof'].date()}。\n")

    L.append("## 8. 重跑\n")
    L.append("```powershell")
    L.append("python strategies/dividend/v13_divtemp/research/v13_pick/pick.py")
    L.append("```")

    md = os.path.join(_DIR, "_v13_pick.md")
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    def _clean(obj):
        if isinstance(obj, pd.Timestamp):
            return str(obj.date())
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        if isinstance(obj, (int, float, np.integer, np.floating)):
            return _sg(obj)
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        return obj

    def _jsonify(sample):
        out = dict(name=sample["name"], codes=sample["codes"], kind=sample["kind"],
                   desc=sample["desc"], primary=sample["primary"],
                   start=str(sample["start"].date()), end=str(sample["end"].date()),
                   n=sample["n"], common_n=sample["common_n"],
                   sel_bounds=sample["sel_bounds"], hold_bound=sample["hold_bound"],
                   embargo_m=sample["embargo_m"], min_months=sample["min_months"],
                   sufficient=sample["sufficient"], weak_leg=sample["weak_leg"],
                   expo_floor=sample["expo_floor"], top_m=sample["top_m"], n_cand=sample["n_cand"],
                   bench={k: _sg(v) for k, v in sample["bench"].items()},
                   per={})
        for c in C.MAIN:
            p = sample["per"][c]
            out["per"][c] = dict(
                segs=[{k: (str(v.date()) if isinstance(v, pd.Timestamp) else _sg(v))
                       for k, v in seg.items()} for seg in p["segs"]],
                sel={k: (str(v.date()) if isinstance(v, pd.Timestamp) else _sg(v))
                     for k, v in p["sel"].items()},
                hold=({k: (str(v.date()) if isinstance(v, pd.Timestamp) else _sg(v))
                       for k, v in p["hold"].items()} if p["hold"] else None),
                ranks=p["ranks"], g1=_clean(p["g1"]), g2=_clean(p["g2"]), g3=_clean(p["g3"]),
                hold_val=_clean(p["hold_val"]), grade=p["grade"], grade_reason=p["grade_reason"])
        return out

    payload = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
                   rule="doc/_strategy_rule.md",
                   frozen=dict(sel_ratio=SEL_RATIO, k_sel=K_SEL, embargo_m=EMBARGO_M,
                               min_months=MIN_MONTHS, expo_floor=EXPO_FLOOR,
                               weak_expo_floor=WEAK_EXPO_FLOOR, mdd_worse_pp=MDD_WORSE_PP,
                               mdd_better_pp=MDD_BETTER_PP, tpy_max=TPY_MAX,
                               weak_sharpe=WEAK_SHARPE, cash_annual=0.015,
                               cost_oneway=0.001, top_m=primary["top_m"]),
                   candidates=dict(main=C.MAIN, ref=C.REF, label=C.LABEL),
                   final=final,
                   samples=[_jsonify(s) for s in samples])
    jf = os.path.join(_DIR, "_v13_pick.json")
    with open(jf, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=float)

    print("wrote", md, jf)
    print("\n主样本定级:", {c: final[c]["grade"] for c in C.MAIN})
    for s in samples:
        print(f"\n[{s['name']}] n={s['n']} sufficient={s['sufficient']} weak={s['weak_leg']} top_m={s['top_m']}")
        for c in C.MAIN:
            p = s["per"][c]
            g1, g2, g3 = p["g1"], p["g2"], p["g3"]
            hv = p["hold_val"]
            print(f"  {c:12s} path={str(g1['path']):4s} segΔ={[round(x['d_sharpe'],2) for x in p['segs']]} "
                  f"g1={int(bool(g1['ok']))} g2={int(bool(g2 and g2['ok']))} g3={int(bool(g3['ok']))} "
                  f"hold={int(bool(hv and hv['ok']))} grade={p['grade']}")


if __name__ == "__main__":
    main()
