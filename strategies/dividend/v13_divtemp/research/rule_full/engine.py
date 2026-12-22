#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 候选温度算法 · 按 doc/_strategy_rule.md（两阶段）执行/判定引擎。

本模块作为 `rule_full/_rule_full.py` 的执行/判定逻辑来源。

阶段一（策略选取）：
  * 记账口径（规则 §3）：cash_d = (1+0.0140)^(1/12)−1（月频折算，代码按 0.0140/12 逐月计息），
    月频持有 >7 日，7 日锁仓/1.5% 赎回费不触发（cost=0）；
    Sharpe = (年化 − 0.0140)/年化波动；tpy = 发生持仓变动的月数 / 年（月度口径）。
    执行层 10pp 阈值：目标总暴露相对当前持仓偏离 ≥10pp 才换仓，否则维持原仓（月度调仓口径）。
  * 闸1 路径A（§8）：三段 ΔSharpe 均 > −0.2 且**至少两段 > 0**、选择段整体 > 0、MDD 恶化 ≤2pp；
    路径B：三段 ΔSharpe 均 > −0.2 且**至少两段 > −0.1**、选择段整体 > −0.1、MDD 较基准改善一半以上
    （ΔMDD ≥ 0.5 × |基准MDD|，等价于 |策略MDD| ≤ 0.5 × |基准MDD|）；两条路径均要求暴露 ≥ §6 下限
    （常规 10%、弱势 5%；阶段一候选均纯温度折扣，不减半）。
  * 闸2（§8）：≥2 段进 top_m=min(max(2,⌈N/3⌉),⌊N/2⌋)=3；**最多 1 段**掉进后 1/3；bottom = N − ⌈N/3⌉ = 6。
  * 留出验收（§9）：口径与闸1 一致（路径 A/B 任一通过）+ 留出整体 ΔSharpe > −0.1 + tpy<50。
  * 三级仍为 配置/观察/不参与；样本不足归不参与、只描述。

阶段二（组合优化，§10–13）：
  * 成分：阶段一「配置」或「观察」级；0 个 → 不启动；1~3 个按留出 ΔSharpe 降序记为 A/B/C
    （同分取选择段 ΔSharpe 高者），≥3 个截断前 3。
  * 底仓候选（§11）：A、E2_AB、E3_ABC、MIN2、MAX2、ROT、SW；对同一多标的样本，成分仓位以
    「各标的权重向量」表示，E2/E3 逐标的平均，MIN2/MAX2 逐标的取 min/max。
  * 叠加层候选（§11）：CAP_A(10/15/20%)、LAYER_A、XC_A、LAYER_XC_A，以及 CAP_A(TV)×XC_A；
    同一底仓最多叠一个含波动层因子（禁止平方叠层）；因子在 10pp 执行阈值之前乘法复合到 H。
    多标的样本把等权基准组合的日线序列当作「标的」计算组件 1–3（vol20/ER20/MA50/MA200 均为日线），
    在月末决策日取样后作用于底仓总仓位。
  * 两档 TV 事前扫描（§5 组件 2）：在每个样本的选择段内按 35 对 (hi,lo) 全量回测并列记录；
    以 70/30 为主切点、60/40 与 80/20 作切点稳健性，平台优先，按（切点全过优先 → 整体 ΔSharpe 降序 →
    年均调仓升序）冻结 hi/lo，再在留出段验收一次（暴露门槛固定 ≥20%）。
  * 组合项判定（§12）：作为新增候选加入成分候选池（池大小 N = 成分数 + 1，top_m/bottom 按 §8 重算）
    重算三段名次；闸1/闸2/闸3（选择段与留出段 tpy 均 <50）、留出段验收同 §9（路径 A/B 任一）；增量检验仅两条：
    ΔSharpe(组合,选择段) ≥ ΔSharpe(最佳成分,选择段)+0.05 且 ΔSharpe(组合,留出段) ≥ ΔSharpe(最佳成分,留出段)。
    叠加层含波动层（CAP_A/LAYER_A/其×XC_A/LAYER_XC_A）的暴露下限按 §6 再减半（常规 5%、弱势 1%）。
  * 定级与采纳（§13）：三闸+留出+增量全过 → 采纳；三闸与留出过但增量不足 → 观察；其余 → 不参与。
    多个采纳项按（留出 ΔSharpe 降序 → 选择段 ΔSharpe 降序 → 选择段 tpy 升序）取第一；每标的最多 1 项。

频率适配（写明，不掩盖）：规则原文以日频 300/250 根、5 交易日 embargo、252 年化写就；
v13 是**月度再平衡**，故按频率折算：最小样本 12 月（≈250 交易日）、embargo 1 月、年化用 √12/12；
温度分位面板在完整历史上算满 36 月，共同样本已 post-warmup；组件 1–3 保留日线窗口定义，在月末取样；
月度执行就对应 7 日锁仓天然不触发、10pp 阈值作用于总暴露偏离。

本脚本不自动改生产参数/看板（AGENTS.md §9/§11）。

由 `rule_full/_rule_full.py` 复用，不单独作为研究入口运行。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))          # research/rule_full
_RES = os.path.dirname(_DIR)                               # research（candidates 所在）
_V13 = os.path.dirname(_RES)                               # v13_divtemp
_STRAT = os.path.dirname(_V13)                             # dividend
_ROOT = os.path.dirname(os.path.dirname(_STRAT))           # 仓库根
_PICK = _DIR                                               # 同目录 pick.py
for p in (_DIR, _RES, _PICK, _V13, _STRAT, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

# ---- 冻结超参（看结果前定好）
CASH_ANNUAL = 0.0140
COST_ONEWAY = 0.0       # 月频持有 >7 日，1.5% 赎回费不触发（规则 §3）
EXEC_STEP = 0.10        # 10pp 幅度执行阈值（总暴露相对当前持仓偏离）
LOCK_DAYS = 7           # 7 个自然日锁仓（月频调仓天然满足）
SEL_RATIO = 0.70
K_SEL = 3
EMBARGO_M = 1
MIN_MONTHS = 12
EXPO_FLOOR = 0.10
WEAK_EXPO_FLOOR = 0.05
MDD_WORSE_PP = 2.0
MDD_HALF = 0.5          # 路径 B：MDD 较基准改善一半以上（|策略MDD| ≤ 0.5×|基准MDD|）
PATH_TOL = -0.10        # 路径 B 的 ΔSharpe 下限
PATH_A_TOL = -0.20      # 路径 A/B 的三段 ΔSharpe 底线（均 > −0.2）
PATH_A_MIN_POS = 2      # 路径 A 至少两段 >0；路径 B 至少两段 >−0.1
TPY_MAX = 50.0
WEAK_SHARPE = 0.05
INC_DELTA = 0.05        # 组合增量检验：组合 ΔSharpe ≥ 最佳成分 + 0.05（选择段）

# 两档 TV 事前扫描网格（§5 组件 2）
SCAN_HI = [0, 5, 10, 15, 20, 25, 30, 35, 40]
SCAN_LO = [0, 5, 10, 15, 20]
SCAN_CUTS = {"70/30": 0.70, "60/40": 0.60, "80/20": 0.80}
SCAN_EXPO_FLOOR = 0.20

import data as D  # noqa: E402
import factors as F  # noqa: E402
import rule  # noqa: E402
import strategy_backtest as S  # noqa: E402
import candidates as C  # noqa: E402
import pick as PK  # noqa: E402  复用 _common/_split/_fmt/_sg

A4 = ["000922", "H30269", "000824", "000825"]
B5 = S.LONG5
C7 = rule.CODES
PRIMARY = "A股4指数（合成收益）"
SAMPLES = [
    ("A股4指数（合成收益）", A4, "synth", "A 股价格收益 + 真实股息率/12；4 只全 A 股红利"),
    ("含港股5指数（合成收益）", B5, "synth", "A 股价格收益 + 真实股息率/12；港股仅价格收益"),
    ("7只基金净值", C7, "nav", "基金累计净值（含分红再投、已扣费用）"),
]

# 组合候选（§11 固定集合，不做网格）
BASE_ORDER = ["A", "E2_AB", "E3_ABC", "MIN2", "MAX2", "ROT", "SW"]
OVERLAY_ORDER = ["", "CAP_A(10%)", "CAP_A(15%)", "CAP_A(20%)", "LAYER_A", "XC_A",
                 "CAP_A(10%)×XC_A", "CAP_A(15%)×XC_A", "CAP_A(20%)×XC_A", "LAYER_XC_A"]
VOL_EXPO_FLOOR = 0.05       # §6 叠波动层：常规 ≥5%
VOL_WEAK_EXPO_FLOOR = 0.01  # §6 叠波动层：弱势 ≥1%


def _overlay_expo_floor(base_floor: float, weak: bool, overlay: str) -> float:
    """§6 暴露下限：叠加层含波动层（除空与纯 XC_A 外）再减半/按弱势档。"""
    if overlay in ("", "XC_A"):
        return base_floor
    return VOL_WEAK_EXPO_FLOOR if weak else VOL_EXPO_FLOOR


# ------------------------------------------------------------------ 目标权重 / 模拟
def _target_w(T: pd.DataFrame) -> pd.DataFrame:
    """温度矩阵 -> 目标权重矩阵：各标的 pos_mult(temp)/N（剩余现金）。"""
    n = len(T.columns)
    W = pd.DataFrame({c: [S.mult(float(x), "base") / n for x in T[c]] for c in T.columns},
                     index=T.index)
    return W.astype(float)


def _simulate_w(R: pd.DataFrame, W: pd.DataFrame, threshold: float = EXEC_STEP,
                cash_y: float = CASH_ANNUAL):
    """按 §3 同尺记账，目标权重矩阵 W -> (nav, tpy)。月度调仓 + 10pp 总暴露阈值。"""
    idx = R.index.intersection(W.index).sort_values()
    Rs, Ws = R.loc[idx], W.loc[idx]
    cols = Rs.columns
    rv = Rs.to_numpy(dtype=float)
    wv = Ws.to_numpy(dtype=float)
    n = len(idx)
    h_prev = np.zeros(len(cols), dtype=float)
    eq = 1.0
    curve = [(idx[0], 1.0)]
    tos, exps = [], []
    chg = 0
    for i in range(n - 1):
        w = wv[i].copy()
        if abs(float(w.sum()) - float(h_prev.sum())) >= threshold - 1e-12:
            h = w
        else:
            h = h_prev
        if np.max(np.abs(h - h_prev)) > 1e-12:
            chg += 1
        r = rv[i + 1] / rv[i] - 1.0
        cash_w = 1.0 - float(h.sum())
        eq *= 1.0 + float(h @ r) + cash_w * cash_y / 12.0
        curve.append((idx[i + 1], eq))
        tos.append(0.5 * float(np.abs(h - h_prev).sum()))
        exps.append(float(h.sum()))
        h_prev = h
    s = pd.Series(dict(curve)).sort_index()
    s.attrs.update(turnover=float(np.mean(tos)) if tos else 0.0,
                   exposure=float(np.mean(exps)) if exps else 0.0)
    years = (idx[-1] - idx[0]).days / 365.25 if n > 1 else np.nan
    tpy = float(chg) / years if years and years > 0 else np.nan
    return s, tpy


def _metrics_w(R: pd.DataFrame, W: pd.DataFrame) -> dict:
    """规则 §3 同尺度量：目标权重矩阵 W 在一个切片上 vs 满仓买入持有基准。"""
    idx = R.index.intersection(W.index).sort_values()
    Rs, Ws = R.loc[idx], W.loc[idx]
    s, tpy = _simulate_w(Rs, Ws)
    b = S.bench_ew_bh(Rs)
    bre = S.bench_ew_rebal(Rs)
    p = S.perf(s, cash_y=CASH_ANNUAL)
    q = S.perf(b, cash_y=CASH_ANNUAL)
    qre = S.perf(bre, cash_y=CASH_ANNUAL)
    return dict(n=len(idx) - 1, start=idx[0], end=idx[-1],
                sharpe=p["sharpe"], bench_sharpe=q["sharpe"], d_sharpe=p["sharpe"] - q["sharpe"],
                d_sharpe_rebal=p["sharpe"] - qre["sharpe"],
                cagr=p["cagr"], bench_cagr=q["cagr"], d_cagr=p["cagr"] - q["cagr"],
                mdd=p["mdd"], bench_mdd=q["mdd"], d_mdd=p["mdd"] - q["mdd"],
                calmar=p["calmar"], vol=p["vol"], exposure=s.attrs["exposure"],
                turnover=s.attrs["turnover"], tpy=tpy)


# ------------------------------------------------------------------ 闸门
def _gate1(segs, sel, floor):
    seg_ds = [x["d_sharpe"] for x in segs]
    expo_ok = sel["exposure"] >= floor
    a = (all(x > PATH_A_TOL for x in seg_ds)
         and sum(1 for x in seg_ds if x > 0) >= PATH_A_MIN_POS
         and sel["d_sharpe"] > 0
         and sel["mdd"] >= sel["bench_mdd"] - MDD_WORSE_PP
         and expo_ok)
    b = (all(x > PATH_A_TOL for x in seg_ds)
         and sum(1 for x in seg_ds if x > PATH_TOL) >= PATH_A_MIN_POS
         and sel["d_sharpe"] > PATH_TOL
         and sel["mdd"] >= sel["bench_mdd"] * MDD_HALF
         and expo_ok)
    path = "A+B" if a and b else ("A" if a else ("B" if b else ""))
    return dict(path=path, ok=bool(a or b), a=bool(a), b=bool(b),
                seg_ds=seg_ds, sel_d_sharpe=sel["d_sharpe"],
                mdd=sel["mdd"], bench_mdd=sel["bench_mdd"],
                exposure=sel["exposure"], expo_floor=floor, exposure_ok=expo_ok)


def _gate2(ranks, top_m, bottom, n_cand):
    hit = sum(1 for r in ranks if r <= top_m)
    not_bottom = sum(1 for r in ranks if r <= bottom)
    return dict(ok=(hit >= 2 and not_bottom >= 2), hit=hit, not_bottom=not_bottom,
                ranks=ranks, top_m=top_m, bottom=bottom,
                need_hit=2, need_not_bottom=2, n_cand=n_cand)


def _gate3(sel):
    return dict(ok=sel["tpy"] < TPY_MAX, tpy=sel["tpy"], max_tpy=TPY_MAX)


def _holdout(sel, hold, path, floor):
    """§9 留出验收：口径同闸1（路径 A/B 任一通过）+ 留出整体 ΔSharpe >−0.1 + 暴露≥下限 + tpy<50。"""
    if hold is None:
        return dict(ok=False, d_sharpe=np.nan, d_ok=False, d_mdd=np.nan, mdd=np.nan,
                    bench_mdd=np.nan, mdd_ok=False, exposure=np.nan, exposure_ok=False,
                    tpy=np.nan, tpy_ok=False, overall_ok=False, a_ok=False, b_ok=False,
                    path="", n=0, start=None, end=None)
    expo_ok = hold["exposure"] >= floor
    tpy_ok = hold["tpy"] < TPY_MAX
    a_d = hold["d_sharpe"] > 0
    a_m = hold["mdd"] >= hold["bench_mdd"] - MDD_WORSE_PP
    b_d = hold["d_sharpe"] > PATH_TOL
    b_m = hold["mdd"] >= hold["bench_mdd"] * MDD_HALF
    a_ok = bool(a_d and a_m)
    b_ok = bool(b_d and b_m)
    overall_ok = bool(hold["d_sharpe"] > PATH_TOL)
    path_ok = bool(a_ok or b_ok)
    ok = path_ok and expo_ok and tpy_ok and overall_ok
    if ok and a_ok and b_ok:
        hp = "A+B"
    elif ok and a_ok:
        hp = "A"
    elif ok and b_ok:
        hp = "B"
    else:
        hp = ""
    return dict(ok=bool(ok), d_sharpe=hold["d_sharpe"], d_ok=bool(a_ok or b_ok),
                d_mdd=hold["d_mdd"], mdd=hold["mdd"], bench_mdd=hold["bench_mdd"],
                mdd_ok=bool(a_m or b_m), exposure=hold["exposure"],
                exposure_ok=bool(expo_ok), tpy=hold["tpy"], tpy_ok=bool(tpy_ok),
                overall_ok=overall_ok, a_ok=a_ok, b_ok=b_ok, path=hp,
                n=hold["n"], start=hold["start"], end=hold["end"])


def _fail_reason(s, c):
    """阶段一逐候选逐样本列出未过原因（过了则 '—'）。"""
    p = s["per"][c]
    if p["grade"] == "配置":
        return "—"
    if not s["sufficient"]:
        bad = [f"段{i+1}={b['n']}<{MIN_MONTHS}" for i, b in enumerate(s["sel_bounds"])
               if b["n"] < MIN_MONTHS]
        if s["hold_bound"]["n"] < MIN_MONTHS:
            bad.append(f"留出={s['hold_bound']['n']}<{MIN_MONTHS}")
        return "样本不足[" + "，".join(bad or ["样本不足"]) + "]"
    g1, g2, g3, hv = p["g1"], p["g2"], p["g3"], p["hold_val"]
    bits = []
    if not g1["ok"]:
        segs = g1["seg_ds"]
        n_pos = sum(1 for v in segs if v > 0)
        fa = []
        bad_a = [(i + 1, v) for i, v in enumerate(segs) if v <= PATH_A_TOL]
        if bad_a:
            fa.append("段" + "/".join(f"{i}Δ{v:+.2f}" for i, v in bad_a) + f"≤{PATH_A_TOL}")
        if n_pos < PATH_A_MIN_POS:
            fa.append(f"仅{n_pos}段>0(需≥{PATH_A_MIN_POS})")
        if g1["sel_d_sharpe"] <= 0:
            fa.append(f"整体Δ{g1['sel_d_sharpe']:+.2f}≤0")
        if g1["mdd"] < g1["bench_mdd"] - MDD_WORSE_PP:
            fa.append("回撤恶化>2pp")
        if not g1["exposure_ok"]:
            fa.append(f"暴露{g1['exposure']*100:.0f}%<{g1['expo_floor']*100:.0f}%")
        bits.append("路径A[" + "，".join(fa or ["未过"]) + "]")
        fb = []
        bad_b_floor = [(i + 1, v) for i, v in enumerate(segs) if v <= PATH_A_TOL]
        if bad_b_floor:
            fb.append("段" + "/".join(f"{i}Δ{v:+.2f}" for i, v in bad_b_floor) + f"≤{PATH_A_TOL}")
        n_gt = sum(1 for v in segs if v > PATH_TOL)
        if n_gt < PATH_A_MIN_POS:
            bad_b = "/".join(f"段{i+1}Δ{v:+.2f}" for i, v in enumerate(segs) if v <= PATH_TOL)
            fb.append(f"仅{n_gt}段>{PATH_TOL}(需≥{PATH_A_MIN_POS}；{bad_b})")
        if g1["sel_d_sharpe"] <= PATH_TOL:
            fb.append(f"整体Δ{g1['sel_d_sharpe']:+.2f}≤{PATH_TOL}")
        if g1["mdd"] < g1["bench_mdd"] * MDD_HALF:
            fb.append(f"回撤改善不足一半(需MDD≥{g1['bench_mdd']*MDD_HALF:.1f}%)")
        if not g1["exposure_ok"]:
            fb.append(f"暴露{g1['exposure']*100:.0f}%<{g1['expo_floor']*100:.0f}%")
        bits.append("路径B[" + "，".join(fb or ["未过"]) + "]")
    if g2 is not None and not g2["ok"]:
        r2 = []
        if g2["hit"] < g2["need_hit"]:
            r2.append(f"进top_m仅{g2['hit']}/3(需≥{g2['need_hit']})")
        if g2["not_bottom"] < g2["need_not_bottom"]:
            bad_r = "、".join(f"段{i+1}第{r}名" for i, r in enumerate(g2["ranks"])
                              if r > g2["bottom"])
            r2.append("掉后1/3[" + bad_r + "]")
        bits.append("闸2[" + "，".join(r2 or ["未过"]) + "]")
    if not g3["ok"]:
        bits.append(f"闸3[换手{g3['tpy']:.0f}≥{TPY_MAX:.0f}/年]")
    if g1["ok"] and g2 is not None and g2["ok"] and g3["ok"] and hv is not None and not hv["ok"]:
        hr = []
        if not (hv["a_ok"] or hv["b_ok"]):
            hr.append(f"留出Δ{hv['d_sharpe']:+.2f}/MDD{hv['d_mdd']:+.2f}pp（路径A需Δ>0且恶化≤2pp、"
                      f"路径B需Δ>{PATH_TOL}且回撤改善一半，均未过）")
        if not hv["exposure_ok"]:
            hr.append(f"留出暴露{hv['exposure']*100:.0f}%<{g1['expo_floor']*100:.0f}%")
        if not hv["tpy_ok"]:
            hr.append(f"留出换手{hv['tpy']:.0f}≥{TPY_MAX:.0f}/年")
        if not hv["overall_ok"]:
            hr.append(f"留出整体ΔSharpe≤{PATH_TOL}")
        bits.append("留出[" + "，".join(hr or ["未过"]) + "]")
    return "；".join(bits) if bits else p.get("grade_reason", "未过")


# ------------------------------------------------------------------ 日线组件（§5 组件 1–3）
def _bench_daily(raw, codes, kind):
    """样本的等权基准组合日线（技术组件算在它上面）。"""
    asof = raw["asof"]
    if kind == "synth":
        df = pd.DataFrame({c: raw["indexes"][c]["close"].astype(float) for c in codes})
        df = df.loc[:asof].dropna(how="any").sort_index()
    else:
        import pool  # noqa: F401  (strategies/dividend/pool.py)
        navs = pool.load_navs([S.FUND_OF[c] for c in codes]).loc[:asof]
        df = pd.DataFrame({c: navs[S.FUND_OF[c]].astype(float) for c in codes})
        df = df.dropna(how="any").sort_index()
    df = df[df > 0].dropna(how="any")
    rebased = df / df.iloc[0]
    return rebased.mean(axis=1).astype(float)


def _sample_monthly(daily: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """日线序列取样到月末决策日：取 <= 该日的最近值（ffill）。"""
    d = daily.sort_index()
    d = d[~d.index.duplicated(keep="last")]
    return d.reindex(dates, method="ffill")


def _rolling_vol(px: pd.Series, n: int = 20) -> pd.Series:
    r = px.pct_change(fill_method=None)
    return r.rolling(n, min_periods=n).std() * np.sqrt(252.0)


def _deadzone(s: pd.Series, amp: float, days: int) -> pd.Series:
    """相对当前值变动 ≥ amp 且距上次变动 ≥ days 个交易日才更新，否则维持。"""
    out = []
    state = None
    last = None
    for i, v in enumerate(s.to_numpy(dtype=float)):
        if not np.isfinite(v):
            out.append(np.nan)
            continue
        if state is None:
            state, last = float(v), i
        elif abs(float(v) - state) >= amp - 1e-12 and (i - last) >= days:
            state, last = float(v), i
        out.append(state)
    return pd.Series(out, index=s.index, dtype=float)


def _vol_cap_daily(px: pd.Series, tv: float) -> pd.Series:
    """组件 1：clip(TV/vol20,0,1) 滞后一期 + 死区(5pp/5日)。tv 为小数（0.10/0.15/0.20）。"""
    vol = _rolling_vol(px, 20)
    raw = (tv / vol).clip(lower=0.0, upper=1.0)
    return _deadzone(raw.shift(1), 0.05, 5)


def _er20(px: pd.Series) -> pd.Series:
    net = (px - px.shift(20)).abs()
    path = px.diff().abs().rolling(20, min_periods=20).sum()
    er = net / path
    er = er.where(path > 0)
    return er


def _layer_daily(px: pd.Series, hi: float, lo: float) -> pd.Series:
    """组件 2：ER(20) 滞回（≥0.40 趋势 / ≤0.30 震荡，中间维持）+ clip(TV/vol20)+滞后+死区(10pp/5日)。"""
    er = _er20(px)
    vol = _rolling_vol(px, 20)
    prev = False
    states = []
    for e in er.to_numpy(dtype=float):
        if np.isfinite(e):
            if e >= 0.40:
                prev = True
            elif e <= 0.30:
                prev = False
        states.append(prev)
    regime = pd.Series(states, index=px.index, dtype=bool)
    tv = pd.Series(np.where(regime, hi, lo), index=px.index, dtype=float)
    raw = (tv / vol).clip(lower=0.0, upper=1.0)
    return _deadzone(raw.shift(1), 0.10, 5)


def _xc_daily(px: pd.Series) -> pd.Series:
    """组件 3：MA50>MA200 金叉掩码（纯 0/1），信号滞后一期。"""
    ma50 = px.rolling(50, min_periods=50).mean()
    ma200 = px.rolling(200, min_periods=200).mean()
    sig = (ma50 > ma200).astype(float)
    sig[ma50.isna() | ma200.isna()] = np.nan
    return sig.shift(1).fillna(0.0)


def _ma_above_daily(px: pd.Series, n: int = 200) -> pd.Series:
    """SW 闸门：px > MA(n) -> 1，滞后一期。"""
    ma = px.rolling(n, min_periods=n).mean()
    sig = (px > ma).astype(float)
    sig[ma.isna()] = np.nan
    return sig.shift(1).fillna(0.0)


# ------------------------------------------------------------------ 两档 TV 事前扫描
def _layer_scan(Rc: pd.DataFrame, bench_daily: pd.Series, dates: pd.DatetimeIndex,
                sel_idx: pd.DatetimeIndex, hold_idx: pd.DatetimeIndex):
    """§5 两档扫描：35 对全部出数 → 平台优先/切点稳健性 → 冻结 hi/lo → 留出验收一次。"""
    Rb = S.bench_ew_bh(Rc).to_frame("bench")
    pairs, fm_cache = [], {}
    for hi in SCAN_HI:
        for lo in SCAN_LO:
            if lo > hi:
                continue
            fd = _layer_daily(bench_daily, hi / 100.0, lo / 100.0)
            fm = _sample_monthly(fd, dates).fillna(0.0)
            fm_cache[(hi, lo)] = fm
            Wf = pd.DataFrame({"bench": fm}, index=dates)
            selm = _metrics_w(Rb.loc[sel_idx], Wf.loc[sel_idx])
            cuts = {}
            for cname, ratio in SCAN_CUTS.items():
                k = max(1, min(len(sel_idx) - 1, int(round(len(sel_idx) * ratio))))
                pre_idx, post_idx = sel_idx[:k], sel_idx[k:]
                mp = _metrics_w(Rb.loc[pre_idx], Wf.loc[pre_idx])
                mq = _metrics_w(Rb.loc[post_idx], Wf.loc[post_idx])
                a = (mp["d_sharpe"] > PATH_A_TOL and mq["d_sharpe"] > PATH_A_TOL
                     and (mp["d_sharpe"] > 0 or mq["d_sharpe"] > 0)
                     and selm["d_sharpe"] > 0
                     and selm["mdd"] >= selm["bench_mdd"] - MDD_WORSE_PP)
                b = (mp["d_sharpe"] > PATH_A_TOL and mq["d_sharpe"] > PATH_A_TOL
                     and (mp["d_sharpe"] > PATH_TOL or mq["d_sharpe"] > PATH_TOL)
                     and selm["d_sharpe"] > PATH_TOL
                     and selm["mdd"] >= selm["bench_mdd"] * MDD_HALF)
                expo_ok = selm["exposure"] >= SCAN_EXPO_FLOOR
                ok = (a or b) and expo_ok
                cuts[cname] = dict(
                    pre_dsh=mp["d_sharpe"], post_dsh=mq["d_sharpe"],
                    pre_mdd=mp["mdd"], post_mdd=mq["mdd"],
                    a=bool(a), b=bool(b), ok=bool(ok),
                    path=("A+B" if (a and b) else "A" if a else "B" if b else ""))
            pairs.append(dict(
                hi=hi, lo=lo, sel_dsh=selm["d_sharpe"], sel_mdd=selm["mdd"],
                bench_mdd=selm["bench_mdd"], sel_expo=selm["exposure"], sel_tpy=selm["tpy"],
                cuts=cuts, main_ok=cuts["70/30"]["ok"],
                all_cut_ok=all(v["ok"] for v in cuts.values()),
                path=cuts["70/30"]["path"]))

    # 平台：通过主切点的 (hi,lo) 网格邻接块（四邻域，步长 5pp）
    passing = {(p["hi"], p["lo"]) for p in pairs if p["main_ok"]}
    comp = {}
    cid = 0
    for node in sorted(passing):
        if node in comp:
            continue
        stack = [node]
        comp[node] = cid
        while stack:
            x = stack.pop()
            for nb in ((x[0] + 5, x[1]), (x[0] - 5, x[1]), (x[0], x[1] + 5), (x[0], x[1] - 5)):
                if nb in passing and nb not in comp:
                    comp[nb] = cid
                    stack.append(nb)
        cid += 1
    comp_size = {}
    for node, k in comp.items():
        comp_size[k] = comp_size.get(k, 0) + 1
    for p in pairs:
        node = (p["hi"], p["lo"])
        p["platform"] = bool(node in comp and comp_size[comp[node]] >= 2)
        p["platform_id"] = comp.get(node)

    cands = [p for p in pairs if p["main_ok"]]
    out = dict(grid=dict(hi=SCAN_HI, lo=SCAN_LO, pairs=len(pairs)),
               expo_floor=SCAN_EXPO_FLOOR, cuts=list(SCAN_CUTS), pairs=pairs)
    if not cands:
        out.update(ok=False, reason="35 对全不通过（主切点 70/30）→ 该自适应层候选判不通过")
        return out, None, None

    in_platform = [p for p in cands if p["platform"]]
    pool = in_platform if in_platform else cands
    pool.sort(key=lambda p: (0 if p["all_cut_ok"] else 1,
                             -(p["sel_dsh"] if np.isfinite(p["sel_dsh"]) else -1e9),
                             p["sel_tpy"] if np.isfinite(p["sel_tpy"]) else 1e9,
                             -(p["hi"] + p["lo"]), -p["hi"]))
    best = pool[0]
    hi, lo = best["hi"], best["lo"]
    fm = fm_cache[(hi, lo)]
    Wf = pd.DataFrame({"bench": fm}, index=dates)
    hm = _metrics_w(Rb.loc[hold_idx], Wf.loc[hold_idx])
    path = best["path"]
    h_a = hm["d_sharpe"] > 0 and hm["mdd"] >= hm["bench_mdd"] - MDD_WORSE_PP
    h_b = hm["d_sharpe"] > PATH_TOL and hm["mdd"] >= hm["bench_mdd"] * MDD_HALF
    h_dir = bool(h_a or h_b)
    h_expo = hm["exposure"] >= SCAN_EXPO_FLOOR
    h_tpy = hm["tpy"] < TPY_MAX
    h_overall = hm["d_sharpe"] > PATH_TOL
    h_ok = bool(h_dir and h_expo and h_tpy and h_overall)
    out.update(ok=True, frozen=dict(hi=hi, lo=lo), selected_path=path,
               platform_mode=("platform" if in_platform else "all_passing"),
               selection=dict(sel_dsh=best["sel_dsh"], sel_mdd=best["sel_mdd"],
                              bench_mdd=best["bench_mdd"], sel_expo=best["sel_expo"],
                              sel_tpy=best["sel_tpy"], all_cut_ok=best["all_cut_ok"],
                              platform=best["platform"], cuts=best["cuts"]),
               holdout=dict(ok=h_ok, d_sharpe=hm["d_sharpe"], mdd=hm["mdd"],
                            bench_mdd=hm["bench_mdd"], exposure=hm["exposure"],
                            tpy=hm["tpy"], d_dir_ok=bool(h_dir), d_expo_ok=bool(h_expo),
                            d_tpy_ok=bool(h_tpy), d_overall_ok=bool(h_overall),
                            n=hm["n"], start=hm["start"], end=hm["end"]),
               holdout_ok=h_ok)
    return out, fm, (hi, lo)


# ------------------------------------------------------------------ 阶段二
def _ewise(A: pd.DataFrame, B: pd.DataFrame, fn) -> pd.DataFrame:
    A, B = A.align(B, join="inner")
    return pd.DataFrame(fn(A.to_numpy(float), B.to_numpy(float)),
                        index=A.index, columns=A.columns)


def _rot_weights(Rc: pd.DataFrame, W_role: dict, roles, dates: pd.DatetimeIndex,
                 lookback: int = 12, min_obs: int = 3) -> pd.DataFrame:
    """ROT：月末按过去 12 个月成分策略夏普选成分，目标权重=T 日所选成分的权重（次月起生效）。"""
    rets = {}
    for role in roles:
        nav, _ = _simulate_w(Rc, W_role[role])
        rets[role] = nav.pct_change().dropna()
    cols = W_role["A"].columns
    rows = []
    for t in dates:
        best, best_val = roles[0], -np.inf
        for role in roles:
            r = rets[role].loc[:t].tail(lookback)
            if len(r) >= min_obs and r.std() > 1e-12:
                val = float((r.mean() - CASH_ANNUAL / 12.0) / r.std())
            else:
                val = -np.inf
            if val > best_val:
                best, best_val = role, val
        rows.append(W_role[best].loc[t].to_numpy(float))
    return pd.DataFrame(rows, index=dates, columns=cols)


def _sw_weights(Rc: pd.DataFrame, W_role: dict, roles, dates: pd.DatetimeIndex,
                bench_daily: pd.Series, sel_idx: pd.DatetimeIndex,
                ma_n: int = 200) -> tuple[pd.DataFrame, dict]:
    """SW：基准组合 MA200 上方用 A，下方用成分中平均暴露最低者；闸门滞后一期。"""
    sig = _sample_monthly(_ma_above_daily(bench_daily, ma_n), dates).fillna(0.0)
    exps = {}
    for role in roles:
        nav, _ = _simulate_w(Rc.loc[sel_idx], W_role[role].loc[sel_idx])
        exps[role] = nav.attrs["exposure"]
    low = min(roles, key=lambda r: (exps[r], r))
    cols = W_role["A"].columns
    rows = []
    for t in dates:
        role = "A" if sig.loc[t] > 0.5 else low
        rows.append(W_role[role].loc[t].to_numpy(float))
    W = pd.DataFrame(rows, index=dates, columns=cols)
    return W, dict(low_role=low, avg_exposure=exps, ma_n=ma_n)


def _stage2_sample(s: dict, raw: dict, res: dict) -> dict:
    ctx = s["_ctx"]
    common, R, mats = ctx["common"], ctx["R"], ctx["mats"]
    seg_idx, sel_idx, hold_idx = ctx["seg_idx"], ctx["sel_idx"], ctx["hold_idx"]

    ing = [c for c in C.MAIN if s["per"][c]["grade"] in ("配置", "观察")]
    ing.sort(key=lambda c: (-s["per"][c]["hold_val"]["d_sharpe"],
                            -s["per"][c]["sel"]["d_sharpe"], c))
    ing = ing[:3]
    out = dict(sample=s["name"], started=False, reason="", ingredients=[],
               layer_scan=None, bases=[], overlay_variants=[], candidates=[], adoption=None)
    for i, c in enumerate(ing):
        out["ingredients"].append(dict(role="ABC"[i], cand=c, grade=s["per"][c]["grade"],
                                       hold_dsh=s["per"][c]["hold_val"]["d_sharpe"],
                                       sel_dsh=s["per"][c]["sel"]["d_sharpe"]))
    if not ing:
        out["reason"] = ("样本不足，阶段一全部「不参与」→ 按 §10 不启动组合优化"
                         if not s["sufficient"] else
                         "阶段一无「配置/观察」级成分（0 个）→ 按 §10 不启动组合优化")
        return out
    out["started"] = True
    out["reason"] = f"成分 {len(ing)} 个：{', '.join(ing)}（配置/观察级；按留出ΔSharpe降序）"
    roles = list("ABC"[:len(ing)])
    W_role = {role: _target_w(mats[cand].loc[common]) for role, cand in zip(roles, ing)}

    bench_daily = _bench_daily(raw, s["codes"], s["kind"])
    scan, layer_fm, frozen = _layer_scan(R, bench_daily, common, sel_idx, hold_idx)
    out["layer_scan"] = scan
    layer_ok = bool(scan.get("ok") and scan.get("holdout_ok"))

    cap = {tv: _sample_monthly(_vol_cap_daily(bench_daily, tv / 100.0), common).fillna(1.0)
           for tv in (10, 15, 20)}
    xc = _sample_monthly(_xc_daily(bench_daily), common).fillna(0.0)
    layer = layer_fm.reindex(common).fillna(1.0) if (layer_ok and layer_fm is not None) else None
    ov = {"": pd.Series(1.0, index=common)}
    for tv in (10, 15, 20):
        ov[f"CAP_A({tv}%)"] = cap[tv]
    if layer is not None:
        ov["LAYER_A"] = layer
    ov["XC_A"] = xc
    for tv in (10, 15, 20):
        ov[f"CAP_A({tv}%)×XC_A"] = cap[tv] * xc
    if layer is not None:
        ov["LAYER_XC_A"] = layer * xc
    out["overlay_variants"] = list(ov.keys())
    out["layer_eligible"] = bool(layer is not None)

    WA = W_role["A"]
    bases = [("A", WA)]
    if len(ing) >= 2:
        WB = W_role["B"]
        bases.append(("E2_AB", (WA + WB) / 2.0))
        bases.append(("MIN2", _ewise(WA, WB, np.minimum)))
        bases.append(("MAX2", _ewise(WA, WB, np.maximum)))
        W_rot = _rot_weights(R, W_role, roles, common)
        bases.append(("ROT", W_rot))
        W_sw, sw_info = _sw_weights(R, W_role, roles, common, bench_daily, sel_idx)
        bases.append(("SW", W_sw))
        out["sw_meta"] = sw_info
        if len(ing) >= 3:
            WC = W_role["C"]
            bases.append(("E3_ABC", (WA + WB + WC) / 3.0))
    bmap = dict(bases)
    base_list = [(n, bmap[n]) for n in BASE_ORDER if n in bmap]
    out["bases"] = [n for n, _ in base_list]

    best_ing = max(ing, key=lambda c: (s["per"][c]["sel"]["d_sharpe"],
                                       s["per"][c]["hold_val"]["d_sharpe"], c))
    best_sel = s["per"][best_ing]["sel"]["d_sharpe"]
    best_hold = s["per"][best_ing]["hold_val"]["d_sharpe"]
    out["best_ingredient"] = dict(cand=best_ing, sel_dsh=best_sel, hold_dsh=best_hold)
    ing_seg_ds = {role: [x["d_sharpe"] for x in s["per"][cand]["segs"]]
                  for role, cand in zip(roles, ing)}
    N_pool = len(ing) + 1
    top_m = min(max(2, math.ceil(N_pool / 3)), N_pool // 2)
    bottom = N_pool - math.ceil(N_pool / 3)

    cands = []
    for base_name, Wb in base_list:
        for ov_label in OVERLAY_ORDER:
            if ov_label not in ov:
                continue
            f = ov[ov_label].reindex(common).astype(float)
            Wc = Wb.mul(f, axis=0)
            name = base_name if ov_label == "" else f"{base_name}×{ov_label}"
            cands.append(dict(name=name, base=base_name, overlay=ov_label, W=Wc))

    results = []
    for cd in cands:
        Wc = cd["W"]
        floor_c = _overlay_expo_floor(s["expo_floor"], s["weak_leg"], cd["overlay"])
        segs = [_metrics_w(R.loc[ix], Wc.loc[ix]) for ix in seg_idx]
        sel = _metrics_w(R.loc[sel_idx], Wc.loc[sel_idx])
        hold = _metrics_w(R.loc[hold_idx], Wc.loc[hold_idx])
        g1 = _gate1(segs, sel, floor_c)
        ranks = []
        for j in range(K_SEL):
            cdsh = segs[j]["d_sharpe"]
            ranks.append(1 + sum(1 for role in roles if ing_seg_ds[role][j] > cdsh + 1e-12))
        g2 = _gate2(ranks, top_m, bottom, N_pool)
        g3 = dict(ok=bool(sel["tpy"] < TPY_MAX and hold["tpy"] < TPY_MAX),
                  tpy_sel=sel["tpy"], tpy_hold=hold["tpy"], max_tpy=TPY_MAX)
        hv = _holdout(sel, hold, g1["path"], floor_c)
        inc = dict(best_ing=best_ing, best_sel_dsh=best_sel, best_hold_dsh=best_hold,
                   combo_sel_dsh=sel["d_sharpe"], combo_hold_dsh=hold["d_sharpe"],
                   need_delta=INC_DELTA,
                   sel_ok=bool(sel["d_sharpe"] >= best_sel + INC_DELTA - 1e-12),
                   hold_ok=bool(hold["d_sharpe"] >= best_hold - 1e-12))
        inc["ok"] = bool(inc["sel_ok"] and inc["hold_ok"])
        gates_ok = bool(g1["ok"] and g2["ok"] and g3["ok"])
        if gates_ok and hv["ok"] and inc["ok"]:
            grade = "采纳"
        elif gates_ok and (not hv["ok"] or not inc["ok"]):
            grade = "观察"
        else:
            grade = "不参与"
        fails = []
        if not g1["ok"]:
            fails.append("闸1")
        if not g2["ok"]:
            fails.append("闸2")
        if not g3["ok"]:
            fails.append("闸3")
        if not hv["ok"]:
            fails.append("留出")
        if not inc["ok"]:
            fails.append("增量")
        results.append(dict(name=cd["name"], base=cd["base"], overlay=cd["overlay"],
                            expo_floor=floor_c, segs=segs, sel=sel, hold=hold,
                            g1=g1, g2=g2, g3=g3, hold_val=hv, inc=inc, grade=grade,
                            fail=("" if grade == "采纳" else "、".join(fails))))

    out["candidates"] = results
    out["candidate_counts"] = dict(
        n_ingredients=len(ing), n_pool=N_pool, top_m=top_m, bottom=bottom,
        n_bases=len(base_list), n_overlays=len(ov),
        n_candidates=len(results), expected_full=len(base_list) * len(OVERLAY_ORDER),
        layer_excluded=(not out["layer_eligible"]),
        layer_scan_failed=(not bool(scan.get("ok"))),
        layer_holdout_failed=bool(scan.get("ok") and not scan.get("holdout_ok")))
    adopted_pool = [r for r in results if r["grade"] == "采纳"]
    adopted_pool.sort(key=lambda r: (-r["hold"]["d_sharpe"], -r["sel"]["d_sharpe"],
                                     r["sel"]["tpy"], r["name"]))
    adopted = adopted_pool[0] if adopted_pool else None
    out["adopted"] = adopted["name"] if adopted else None
    out["adoption"] = dict(
        item=(dict(name=adopted["name"], base=adopted["base"], overlay=adopted["overlay"],
                   sel_dsh=adopted["sel"]["d_sharpe"], hold_dsh=adopted["hold"]["d_sharpe"],
                   sel_tpy=adopted["sel"]["tpy"], hold_tpy=adopted["hold"]["tpy"],
                   inc=adopted["inc"], g1_path=adopted["g1"]["path"])
              if adopted else None),
        n_adopted=len(adopted_pool),
        sort_rule="留出ΔSharpe降序 → 选择段ΔSharpe降序 → 选择段tpy升序")
    # ROT/SW 邻域检验（采纳前）
    if adopted and adopted["base"] in ("ROT", "SW"):
        ov_label = adopted["overlay"]
        f = ov[ov_label]
        neigh = []
        if adopted["base"] == "ROT":
            variants = [("ROT lookback=6M", _rot_weights(R, W_role, roles, common, lookback=6)),
                        ("ROT lookback=18M", _rot_weights(R, W_role, roles, common, lookback=18)),
                        ("ROT lookback=24M", _rot_weights(R, W_role, roles, common, lookback=24))]
        else:
            variants = []
            for mn in (120, 300):
                wv, _ = _sw_weights(R, W_role, roles, common, bench_daily, sel_idx, ma_n=mn)
                variants.append((f"SW MA={mn}日", wv))
        for vname, Wb in variants:
            Wc = Wb.mul(f, axis=0)
            floor_v = _overlay_expo_floor(s["expo_floor"], s["weak_leg"], ov_label)
            vsegs = [_metrics_w(R.loc[ix], Wc.loc[ix]) for ix in seg_idx]
            vsel = _metrics_w(R.loc[sel_idx], Wc.loc[sel_idx])
            vhold = _metrics_w(R.loc[hold_idx], Wc.loc[hold_idx])
            vg1 = _gate1(vsegs, vsel, floor_v)
            vranks = [1 + sum(1 for role in roles if ing_seg_ds[role][j] > vsegs[j]["d_sharpe"] + 1e-12)
                      for j in range(K_SEL)]
            vg2 = _gate2(vranks, top_m, bottom, N_pool)
            vg3 = dict(ok=bool(vsel["tpy"] < TPY_MAX and vhold["tpy"] < TPY_MAX))
            vhv = _holdout(vsel, vhold, vg1["path"], floor_v)
            vinc = bool(vsel["d_sharpe"] >= best_sel + INC_DELTA - 1e-12
                        and vhold["d_sharpe"] >= best_hold - 1e-12)
            vgrade = ("采纳" if (vg1["ok"] and vg2["ok"] and vg3["ok"] and vhv["ok"] and vinc)
                      else "观察" if (vg1["ok"] and vg2["ok"] and vg3["ok"]) else "不参与")
            sign_flip = bool((vsel["d_sharpe"] > 0) != (adopted["sel"]["d_sharpe"] > 0))
            neigh.append(dict(variant=vname, sel_dsh=vsel["d_sharpe"], hold_dsh=vhold["d_sharpe"],
                              grade=vgrade, sign_flip=sign_flip,
                              grade_changed=bool(vgrade != adopted["grade"])))
        out["adoption"]["neighborhood"] = dict(
            base=adopted["base"], tests=neigh,
            any_sign_flip=any(x["sign_flip"] for x in neigh),
            any_grade_change=any(x["grade_changed"] for x in neigh))
    return out


# ------------------------------------------------------------------ 阶段一
def run_sample(name, codes, kind, desc, res, raw) -> dict:
    R = S.synthetic_tr(res, codes) if kind == "synth" else S.fund_nav(codes)
    mats = {k: pd.DataFrame({c: C.heat_by_code(res, c)[k] for c in codes}) for k in C.MAIN}
    common = PK._common(mats, R)
    Rs = R.loc[common]
    n = len(common)
    n_cand = len(C.MAIN)
    top_m = min(max(2, math.ceil(n_cand / 3)), n_cand // 2)
    bottom = n_cand - math.ceil(n_cand / 3)

    seg_bounds, hold_bounds = PK._split(n)
    seg_idx = [common[a:b] for a, b in seg_bounds]
    hold_idx = common[hold_bounds[0]:hold_bounds[1]]
    seg_ok = [len(x) - 1 >= MIN_MONTHS for x in seg_idx]
    hold_ok = len(hold_idx) - 1 >= MIN_MONTHS
    sufficient = all(seg_ok) and hold_ok

    sel_idx = common[:int(n * SEL_RATIO)]
    weak = S.perf(S.bench_ew_bh(Rs.loc[sel_idx]), cash_y=CASH_ANNUAL)["sharpe"] <= WEAK_SHARPE
    floor = WEAK_EXPO_FLOOR if weak else EXPO_FLOOR

    mats_c = {k: mats[k].loc[common] for k in C.MAIN}
    per = {}
    for cand in C.MAIN:
        W = _target_w(mats_c[cand])
        segs = [_metrics_w(Rs.loc[ix], W.loc[ix]) for ix in seg_idx] if sufficient else []
        sel = _metrics_w(Rs.loc[sel_idx], W.loc[sel_idx])
        hold = _metrics_w(Rs.loc[hold_idx], W.loc[hold_idx]) if hold_ok else None
        g1 = _gate1(segs, sel, floor) if sufficient else dict(
            path="", ok=False, a=False, b=False, seg_ds=[], sel_d_sharpe=sel["d_sharpe"],
            mdd=sel["mdd"], bench_mdd=sel["bench_mdd"], exposure=sel["exposure"],
            expo_floor=floor, exposure_ok=False)
        g3 = _gate3(sel) if sufficient else dict(ok=False, tpy=sel["tpy"], max_tpy=TPY_MAX)
        hv = _holdout(sel, hold, g1["path"], floor) if (sufficient and hold is not None) else None
        per[cand] = dict(segs=segs, sel=sel, hold=hold, ranks=[None] * K_SEL,
                         g1=g1, g2=None, g3=g3, hold_val=hv, grade=None)

    if sufficient:
        for j in range(K_SEL):
            order = sorted(C.MAIN, key=lambda c: per[c]["segs"][j]["d_sharpe"], reverse=True)
            rk = {c: i + 1 for i, c in enumerate(order)}
            for c in C.MAIN:
                per[c]["ranks"][j] = rk[c]
        for c in C.MAIN:
            per[c]["g2"] = _gate2(per[c]["ranks"], top_m, bottom, n_cand)

    for cand in C.MAIN:
        p = per[cand]
        if not sufficient:
            p["grade"] = "不参与"
            p["grade_reason"] = f"样本不足：子段或留出 <{MIN_MONTHS} 有效月"
        elif p["g1"]["ok"] and p["g2"]["ok"] and p["g3"]["ok"]:
            if p["hold_val"]["ok"]:
                p["grade"] = "配置"
                p["grade_reason"] = "三闸 + 留出段全过"
            else:
                p["grade"] = "观察"
                p["grade_reason"] = "三闸全过、留出段未过"
        else:
            p["grade"] = "不参与"
            fails = [n for n, ok in (("闸1有效性", p["g1"]["ok"]), ("闸2一致性", p["g2"]["ok"]),
                                     ("闸3调仓", p["g3"]["ok"])) if not ok]
            p["grade_reason"] = "、".join(fails) + "未过"

    return dict(name=name, codes=codes, kind=kind, desc=desc, primary=(name == PRIMARY),
                start=common[0], end=common[-1], n=n - 1, common_n=n,
                sel_bounds=[dict(start=str(seg_idx[j][0].date()), end=str(seg_idx[j][-1].date()),
                                 n=len(seg_idx[j]) - 1, ok=seg_ok[j]) for j in range(K_SEL)],
                hold_bound=dict(start=str(hold_idx[0].date()), end=str(hold_idx[-1].date()),
                                n=len(hold_idx) - 1, ok=hold_ok),
                embargo_m=EMBARGO_M, min_months=MIN_MONTHS, sufficient=sufficient,
                weak_leg=weak, expo_floor=floor, top_m=top_m, bottom=bottom, n_cand=n_cand,
                bench=S.perf(S.bench_ew_bh(Rs), cash_y=CASH_ANNUAL), per=per,
                _ctx=dict(common=common, R=Rs, mats=mats_c, seg_idx=seg_idx,
                          sel_idx=sel_idx, hold_idx=hold_idx))


# ------------------------------------------------------------------ 报告辅助
def _clean(obj):
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return PK._sg(obj)
    return obj


def _fmt(v, digits=2, plus=False):
    return PK._fmt(v, digits, plus)


def _js_stage1(s):
    def one(m):
        if m is None:
            return None
        return {k: (str(v.date()) if isinstance(v, pd.Timestamp) else PK._sg(v))
                for k, v in m.items()}
    per = {}
    for c, p in s["per"].items():
        per[c] = dict(segs=[one(x) for x in p["segs"]],
                      sel=one(p["sel"]), hold=one(p["hold"]),
                      ranks=p["ranks"], g1=_clean(p["g1"]), g2=_clean(p["g2"]),
                      g3=_clean(p["g3"]), hold_val=_clean(p["hold_val"]),
                      grade=p["grade"], grade_reason=p["grade_reason"],
                      fail_reason=p.get("fail_reason", ""))
    return dict(name=s["name"], codes=s["codes"], kind=s["kind"], desc=s["desc"],
                primary=s["primary"], start=str(s["start"].date()), end=str(s["end"].date()),
                n=s["n"], sufficient=s["sufficient"], sel_bounds=s["sel_bounds"],
                hold_bound=s["hold_bound"], weak_leg=s["weak_leg"], expo_floor=s["expo_floor"],
                top_m=s["top_m"], bottom=s["bottom"], n_cand=s["n_cand"],
                bench={k: PK._sg(v) for k, v in s["bench"].items()}, per=per,
                stage2=_clean(s.get("stage2")))
