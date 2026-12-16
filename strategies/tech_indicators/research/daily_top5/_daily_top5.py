# -*- coding: utf-8 -*-
"""技术指标策略 · 每日「最值得持有 top5」选标的规则研究（2026-12-11 新开）。

研究问题：结合 `research/strategy_compare`（9 策略 × 31 只横比）与
`research/combo_per_leg`（逐标的 top1/top3 组合探索）的结论，每天收盘后从池内
选出 ≤5 只「最值得持有」的标的，什么规则**可外推**？

每日流程（候选口径，检验见本报告）：
  1. 收盘后刷新行情；2. 每只标的用其「专属策略」算当日目标仓位；
  3. 看多（仓位 ≥0.5）的标的按排序维度取前 5（固定格 1/5，缺额持币）；
  4. 次日收盘执行（T+1 收盘成交口径）。

「专属策略」由**训练段 ≤2022-12-31** 的 Δ年化 排出（夏普次级），与 combo_per_leg 的
可外推口径一致 —— 选择步骤不未来函数；检验段 2023-01-01+ 只跑一次。

方案按「看多过滤 × 排序 × 资金」做完整矩阵（信号生成适配与 `_sig9.py` 同口径；
v7 分期 2023/2024、v17 预热 270 接家族库、v22 自算指标+3 年过滤的口径差异如实继承并标注）：
- 看多过滤：专属 top1（LONG）/ 逐标的训练段选出的专属最优组合（CB）；
- 排序：60 日动量 / 20 日动量 / 训练段回测夏普；
- 资金：固定格 1/5 / 梯度 40/20/20/10/10（缺额货基）。
2×3×2 = 12 个核心方案：
  A_mom60 / B_mom20 / E_sharpe / A_grad / B_grad / E_sharpe_grad /
  F_all_top3w_mom60 / F_all_top3w_mom20 / F_all_top3w_sharpe /
  F_all_top3w_mom60_grad / F_all_top3w_mom20_grad / F_all_top3w_sharpe_grad
单维对照：C_pmom60（无信号）、D_delta（Δ年化排序）、G_top3w（固定 TOP3_W）、
F_all / F_all_top3w（全持等权）、A_eq（等分 1/n）、BH（池等权基准）。

「专属最优组合」= 对每只标的，在 `combo_per_leg` 的 8 种组合里只用训练段回测夏普选一种
（年化作次级），检验段不再重选；Sharpe 排序只用训练段：专属策略方案用 top1 的训练段夏普，
组合方案用该标的被选中组合的训练段夏普 —— 都无未来函数。

产物（相对本文件）：_daily_top5_report.md、_daily_top5.jsonl。
模拟结果，非投资建议。研究产物，**不进每日看板/调度**；若采纳需另行固化 daily 脚本
（按 §9 纪律，须用户明确同意才上板）。

用法：python strategies/tech_indicators/research/daily_top5/_daily_top5.py
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))           # research/daily_top5
_RES = os.path.dirname(_HERE)                                # research
_TI = os.path.dirname(_RES)                                  # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_TI))                # 仓库根
for _p in (_ROOT, _TI, os.path.join(_RES, "strategy_compare")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pool  # noqa: E402
import _sig9 as S  # noqa: E402  strategy_compare 的 9 策略适配器（同一口径，勿另抄一份）

base = S.base
LABELS, BH = S.LABELS, S.BH
TRAIN_END, TEST_START = "2022-12-31", "2023-01-01"
FULL = ("1900-01-01", "9999-12-31")
TRAIN = ("1900-01-01", TRAIN_END)
TEST = (TEST_START, "9999-12-31")
TOP_N = 5
MOM_LONG, MOM_SHORT = 60, 20
MIN_DAYS = 60
FEE = base.FEE_SIDE
CASH = base.CASH_PER_BAR
WARMUP = base.WARMUP
OUT_MD = os.path.join(_HERE, "_daily_top5_report.md")
OUT_JSONL = os.path.join(_HERE, "_daily_top5.jsonl")
SCHEMES = ["A_mom60", "B_mom20", "C_pmom60", "D_delta", "G_top3w", "F_all",
           "F_all_top3w", "F_all_top3w_mom20", "F_all_top3w_mom60",
           "F_all_top3w_sharpe", "E_sharpe", "A_grad", "B_grad", "E_sharpe_grad",
           "F_all_top3w_mom20_grad", "F_all_top3w_mom60_grad", "F_all_top3w_sharpe_grad",
           "A_eq", "BH"]
COMBO_NAMES = ["TOP1", "TOP2_AVG", "TOP3_AVG", "TOP3_W", "TOP2_OR",
               "TOP3_POS", "TOP3_ALL", "TOP3_MAJ"]
GRAD_W = np.array([0.4, 0.2, 0.2, 0.1, 0.1])   # 梯度资金：第一 40%，二三各 20%，四五各 10%


def _win(eq, dates, trades, d0, d1):
    idx = [i for i, d in enumerate(dates) if d0 <= d <= d1]
    if len(idx) < MIN_DAYS:
        return None
    i0, i1 = idx[0], idx[-1]
    seg = np.asarray(eq[i0:i1 + 1], dtype=float)
    seg = seg / seg[0]
    tr = [t for t in trades if d0 <= t["entry_date"] <= d1]
    m = base._metrics(seg, tr, dates=dates[i0:i1 + 1])
    if m["vol"] < 1e-8:      # 与 combo_per_leg 同处理：纯货基直线的夏普无横比意义
        m["sharpe"] = 0.0
    return m


def _rank(res, bh, win):
    cand = []
    for lb in LABELS:
        m = res[lb].get(win)
        b = bh.get(win)
        if m is None or b is None:
            continue
        cand.append((lb, m["ann"] - b["ann"], m["sharpe"]))
    cand.sort(key=lambda x: (-x[1], -x[2]))
    return [x[0] for x in cand[:3]]


def _blend(sigs, top, delta):
    """与 combo_per_leg.py::_blend 同口径：对目标仓位序列合成，不在净值层合成。"""
    a, b, c = (sigs[x] for x in top)
    pos = [sigs[x] for x in top if delta.get(x, 0.0) > 0.0]
    n_pos = len(pos)
    if n_pos:
        votes = np.sum([(s > 0).astype(float) for s in pos], axis=0)
        all_vote = (votes >= n_pos).astype(float)
        maj_vote = (votes >= n_pos / 2.0).astype(float)
    else:
        all_vote = maj_vote = np.zeros(len(a), dtype=float)
    return {
        "TOP1": a,
        "TOP2_AVG": (a + b) / 2.0,
        "TOP3_AVG": (a + b + c) / 3.0,
        "TOP3_W": 0.5 * a + 0.25 * b + 0.25 * c,
        "TOP2_OR": np.maximum(a, b),
        "TOP3_POS": np.mean(pos, axis=0) if n_pos >= 2 else a,
        "TOP3_ALL": all_vote,
        "TOP3_MAJ": maj_vote,
    }


def prepare():
    """逐标的：9 策略 sig + 全历史回测（3 窗口）→ 训练段专属 top1/top3。"""
    ind, lk = base.load()
    meta = {x["code"]: x for x in _pool.rows()}
    items = []
    for code, r in ind.items():
        if code not in lk:
            continue
        close = base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= WARMUP + MIN_DAYS:
            continue
        sigs = S.sig_set(close, r, code, dates)
        res = {}
        for lb, sig in sigs.items():
            if lb == BH:
                m, eq = base.backtest_bh(close, dates, code)
                tr = []
            else:
                m, eq, tr = base.backtest(close, sig, dates, code)
            res[lb] = {"m": m, "eq": eq}
            for wn, (d0, d1) in (("full", FULL), ("train", TRAIN), ("test", TEST)):
                res[lb][wn] = _win(eq, dates, tr, d0, d1)
        top3 = _rank(res, res[BH], "train")
        if len(top3) < 3:
            continue                       # 训练段不足（2023 后上市），与 combo_per_leg 同过滤
        delta_top3 = {lb: res[lb]["train"]["ann"] - res[BH]["train"]["ann"] for lb in top3}
        blends = _blend(sigs, top3, delta_top3)

        # 逐标的专属最优组合：只用训练段回测夏普选（年化次级），检验段不重选
        combo_train = {}
        for name, sig in blends.items():
            m, eq, tr = base.backtest(close, np.asarray(sig, float), dates, code)
            combo_train[name] = _win(eq, dates, tr, *TRAIN)
        ranked = [(name, m["sharpe"], m["ann"]) for name, m in combo_train.items() if m]
        ranked.sort(key=lambda x: (-x[1], -x[2], COMBO_NAMES.index(x[0])))
        if not ranked:
            continue
        combo_best, combo_sharpe, _ = ranked[0]

        train_m = res[top3[0]]["train"]
        items.append(dict(
            code=code, name=meta.get(code, {}).get("inner_name", code),
            theme=meta.get(code, {}).get("theme", "其他"),
            dates=dates, close=close, sigs={k: np.asarray(v, float) for k, v in sigs.items()},
            top1=top3[0], top3=top3,
            tw=blends["TOP3_W"], combo_best=combo_best,
            combo_sig=np.asarray(blends[combo_best], float),
            combo_train={k: (round(v["sharpe"], 4), round(v["ann"], 4)) if v else None
                         for k, v in combo_train.items()},
            combo_sharpe_train=round(combo_sharpe, 4),
            sharpe_train=train_m["sharpe"] if train_m else 0.0,
            delta_train=res[top3[0]]["train"]["ann"] - res[BH]["train"]["ann"]))
    if not items:
        raise RuntimeError("没有可分析的标的，检查行情库/池")
    return items


def _port_eq(W, R):
    """组合净值。W[:, t] = t 日收盘目标权重；T+1 收盘成交（pos[:, t] = W[:, t-1]）。

    第 t 根收益 = Σ w_i·r_i + (1-Σw_i)·货基 − Σ|Δw|·5bp，与 base.backtest 同索引口径。
    标的未上市段 R=NaN：该份额自动划入货基（等权 BH 的上市前睡现金）。
    """
    n_codes, n_days = W.shape
    pos = np.zeros_like(W)
    if n_days > 1:
        pos[:, 1:] = W[:, :-1]
    eq = np.ones(n_days)
    for t in range(1, n_days):
        w = pos[:, t - 1]
        w_prev = pos[:, t - 2] if t >= 2 else np.zeros(n_codes)
        r = R[:, t]
        valid = np.isfinite(r)
        gross = float(np.dot(np.where(valid, w, 0.0), np.nan_to_num(r)))
        cash_w = 1.0 - float(w[valid].sum())
        fee = float(np.abs(w - w_prev).sum()) * FEE
        eq[t] = eq[t - 1] * (1.0 + gross + cash_w * CASH - fee)
    return eq, pos


def main():
    items = prepare()
    n_codes = len(items)
    cal = max(items, key=lambda x: len(x["dates"]))["dates"]
    cal_dt = pd.to_datetime(cal)
    n_days = len(cal)

    R = np.full((n_codes, n_days), np.nan)
    SIG = {lb: np.zeros((n_codes, n_days)) for lb in LABELS}
    TW = np.zeros((n_codes, n_days))     # 固定 TOP3_W，仅供 G_top3w 对照
    CB = np.zeros((n_codes, n_days))     # 逐标的训练段选出的专属最优组合
    MOM_L = np.full((n_codes, n_days), np.nan)
    MOM_S = np.full((n_codes, n_days), np.nan)
    for i, it in enumerate(items):
        dt = pd.to_datetime(it["dates"])
        sc = pd.Series(it["close"], index=dt).reindex(cal_dt)
        R[i] = sc.pct_change(fill_method=None).to_numpy()
        for lb in LABELS:
            SIG[lb][i] = pd.Series(it["sigs"][lb], index=dt).reindex(cal_dt).fillna(0.0).to_numpy()
        TW[i] = pd.Series(it["tw"], index=dt).reindex(cal_dt).fillna(0.0).to_numpy()
        CB[i] = pd.Series(it["combo_sig"], index=dt).reindex(cal_dt).fillna(0.0).to_numpy()
        MOM_L[i] = (sc / sc.shift(MOM_LONG) - 1.0).to_numpy()
        MOM_S[i] = (sc / sc.shift(MOM_SHORT) - 1.0).to_numpy()

    # 逐标的专属策略列（按标的取，不按策略取）：LONG[i, t] = 专属 top1 的当日仓位
    LONG = np.zeros((n_codes, n_days))
    for i, it in enumerate(items):
        LONG[i] = SIG[it["top1"]][i]
    delta = np.array([it["delta_train"] for it in items])
    sharpe = np.array([it["sharpe_train"] for it in items])        # 专属 top1 训练段夏普
    csharpe = np.array([it["combo_sharpe_train"] for it in items])  # 专属最优组合训练段夏普

    # 预展开「看多列」便于向量化筛选：LONG[i, t]
    def build_W(scheme):
        W = np.zeros((n_codes, n_days))
        grad = scheme.endswith("_grad")
        for t in range(n_days):
            if scheme == "C_pmom60":
                cand = [i for i in range(n_codes) if np.isfinite(MOM_L[i, t])]
                key = lambda i: (-MOM_L[i, t], i)
            elif scheme == "F_all":
                cand = [i for i in range(n_codes) if LONG[i, t] >= 0.5]
                key = lambda i: i
            elif scheme == "F_all_top3w":
                cand = [i for i in range(n_codes) if CB[i, t] >= 0.5]
                key = lambda i: i
            elif scheme.startswith("F_all_top3w_"):
                if "sharpe" in scheme:      # 专属组合自身的训练段夏普
                    cand = [i for i in range(n_codes) if CB[i, t] >= 0.5]
                    key = lambda i: (-csharpe[i], i)
                elif "mom20" in scheme:
                    cand = [i for i in range(n_codes)
                            if CB[i, t] >= 0.5 and np.isfinite(MOM_S[i, t])]
                    key = lambda i: (-MOM_S[i, t], i)
                else:                       # mom60
                    cand = [i for i in range(n_codes)
                            if CB[i, t] >= 0.5 and np.isfinite(MOM_L[i, t])]
                    key = lambda i: (-MOM_L[i, t], i)
            elif scheme.startswith("E_sharpe"):
                cand = [i for i in range(n_codes) if LONG[i, t] >= 0.5]
                key = lambda i: (-sharpe[i], i)
            else:
                base_c = TW if scheme == "G_top3w" else LONG
                cand = [i for i in range(n_codes)
                        if base_c[i, t] >= 0.5 and np.isfinite(MOM_L[i, t])]
                if scheme in ("B_mom20", "B_grad"):
                    key = lambda i: (-MOM_S[i, t], i)
                elif scheme == "D_delta":
                    key = lambda i: (-delta[i], i)
                else:
                    key = lambda i: (-MOM_L[i, t], i)
            cand.sort(key=key)
            if scheme in ("F_all", "F_all_top3w"):
                k = len(cand)
                if k:
                    W[cand, t] = 1.0 / k
            elif scheme == "A_eq":
                k = min(TOP_N, len(cand))   # 入选数等分：候选少时集中（n=1 即满仓单票）
                if k:
                    W[cand[:k], t] = 1.0 / k
            elif grad:
                k = min(TOP_N, len(cand))   # 梯度资金：缺额按货基处理
                if k:
                    W[cand[:k], t] = GRAD_W[:k]
            else:
                k = min(TOP_N, len(cand))
                if k:
                    W[cand[:k], t] = 1.0 / TOP_N   # 固定格：缺额持币
        return W

    schemes = {s: build_W(s) for s in SCHEMES if s != "BH"}
    schemes["BH"] = np.full((n_codes, n_days), 1.0 / n_codes)

    eqs, poss = {}, {}
    for s, W in schemes.items():
        eqs[s], poss[s] = _port_eq(W, R)

    test_idx = [i for i, d in enumerate(cal) if d >= TEST_START]
    seg_dates = [cal[i] for i in test_idx]

    def _metrics(s):
        eq = eqs[s][test_idx]
        eq = eq / eq[0]
        m = base._cost.perf(eq, dates=seg_dates, periods=365)
        pos_seg = poss[s][:, test_idx]
        w_sum = pos_seg.sum(axis=0)                     # 当日总仓位（权重和）
        n_hold = (pos_seg > 0).sum(axis=0)              # 当日持仓只数
        d_w = np.abs(np.diff(pos_seg, axis=1)).sum(axis=0)   # 每日总权重变化
        turnover = float(d_w.sum())
        yrs = max((pd.Timestamp(seg_dates[-1]) - pd.Timestamp(seg_dates[0])).days / 365.0, 1e-9)
        n_trade = int((d_w > 1e-12).sum())              # 发生调仓的交易日数
        return dict(ann=m["ann"], mdd=m["mdd"], sharpe=m["sharpe"], calmar=m["calmar"],
                    total=m["total"], avg_w=float(w_sum.mean()),
                    avg_n=float(n_hold.mean()),
                    cash_ratio=float((w_sum == 0).mean()),
                    turnover=turnover,
                    ann_trade_n=n_trade / yrs,          # 年换手次数
                    trade_7d=int((d_w[-7:] > 1e-12).sum()))  # 近 7 个交易日换手次数

    res = {s: _metrics(s) for s in schemes}
    years = sorted({d[:4] for d in seg_dates})
    yearly = {}
    for s in schemes:
        row = {}
        for y in years:
            idx_y = [i for i in test_idx if cal[i].startswith(y)]
            prev = idx_y[0] - 1
            row[y] = float(eqs[s][idx_y[-1]] / eqs[s][prev] - 1.0)
        yearly[s] = row

    # 当前推荐快照（最后交易日收盘信号 → 次日收盘执行）
    t_last = n_days - 1
    picks = {}
    for i, it in enumerate(items):
        picks[it["code"]] = dict(name=it["name"], theme=it["theme"], top1=it["top1"],
                                 top3=it["top3"], combo_best=it["combo_best"],
                                 combo_train=it["combo_train"],
                                 delta_train=round(it["delta_train"], 4),
                                 sharpe_train=round(it["sharpe_train"], 4),
                                 combo_sharpe_train=it["combo_sharpe_train"],
                                 sig_top1=round(float(LONG[i, t_last]), 3),
                                 sig_top3w=round(float(TW[i, t_last]), 3),
                                 sig_combo_best=round(float(CB[i, t_last]), 3),
                                 mom60=round(float(MOM_L[i, t_last]), 4) if np.isfinite(MOM_L[i, t_last]) else None,
                                 mom20=round(float(MOM_S[i, t_last]), 4) if np.isfinite(MOM_S[i, t_last]) else None)
    current = {}
    for s in SCHEMES:
        if s == "BH":
            continue
        W = schemes[s]
        current[s] = [items[i]["code"] for i in range(n_codes) if W[i, t_last] > 0]

    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(dict(asof=cal[-1], pool_n=n_codes,
                                test=[seg_dates[0], seg_dates[-1]],
                                picks=picks, schemes=res, yearly=yearly,
                                current=current, top_n=TOP_N,
                                mom=(MOM_LONG, MOM_SHORT)),
                           ensure_ascii=False) + "\n")

    def _pct(x, nd=2):
        return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"

    def _row(s):
        r = res[s]
        return (f"| {s} | {_pct(r['ann'])} | {_pct(r['mdd'])} | {r['sharpe']:.2f} | "
                f"{r['calmar']:.2f} | {r['avg_n']:.1f} | {r['avg_w']:.0%} | "
                f"{r['cash_ratio']:.0%} | {r['turnover']:.1f} | "
                f"{r['ann_trade_n']:.1f} | {r['trade_7d']} |")

    asof = cal[-1]
    best = max((s for s in SCHEMES if s != "BH"), key=lambda s: res[s]["sharpe"])
    L = [
        "# 技术指标策略 · 每日「最值得持有 top5」选标的规则研究", "",
        f"> 由 `strategies/tech_indicators/research/daily_top5/_daily_top5.py` 生成（{asof}）。",
        f"> {n_codes} 只标的（第三类池，2023 后上市无训练段的剔除）· 检验段 {seg_dates[0]} ~ {seg_dates[-1]} 只跑一次 · "
        "组合 T+1 收盘成交 · 单边 5bp + 空仓货基 1.40% · 年化 365 日历日、夏普 rf=0。", "",
        "## 0. 结论速览", "",
        f"- **检验段夏普最高的选标的规则是 {best}**"
        f"（年化 {_pct(res[best]['ann'])} / 回撤 {_pct(res[best]['mdd'])} / 夏普 {res[best]['sharpe']:.2f} / "
        f"平均持仓 {res[best]['avg_n']:.1f} 只、仓位 {res[best]['avg_w']:.0%}），"
        f"对比池等权买入持有（年化 {_pct(res['BH']['ann'])} / 回撤 {_pct(res['BH']['mdd'])} / "
        f"夏普 {res['BH']['sharpe']:.2f}）。",
        "- 每日流程：收盘后每只标的用**训练段专属策略/专属组合**算仓位 → 看多（≥0.5）→ "
        "按排序维度取前 5（F_all* 全持除外）→ 按资金方案分配 → 次日收盘执行。",
        "- **资金方式影响巨大**：同样的入选名单，固定格（缺额持币）、等分（候选少时集中）与"
        "梯度资金（40/20/20/10/10）是三种风险量级 —— 选标的规则与资金规则要一起定。",
        "- 专属策略/组合映射与逐日入选明细见 `_daily_top5.jsonl`；当前快照见 §5。", "",
        "## 1. 方法与每日流程", "",
        "- **专属策略**：每只标的用训练段 ≤2022-12-31 的 Δ年化 从 9 策略里排出 top1"
        "（夏普次级），与 `combo_per_leg` 的可外推口径一致 —— 选择步骤不未来函数。",
        "- **专属最优组合**：在 `combo_per_leg` 的 8 种组合里，只用**训练段回测夏普**为该标的选一种"
        "（年化次级），检验段不再重选 —— F_all_top3w 系列共用这条看多过滤。",
        "- **看多** = 专属策略或专属组合当日目标仓位 ≥0.5（v17 半仓档也算；0/1 策略即满仓）。",
        "- **排序**：动量 = t 日收盘的 60/20 交易日收益率（无未来函数）；静态 = 训练段 Δ年化；"
        "Sharpe = **训练段**回测夏普：专属策略方案用 top1 的，专属组合方案用被选中组合的"
        "（不看检验段，避免未来函数）。",
        "- **资金**：固定格 = 入选每只 1/5（缺额持币，进出只动 2 格，换手低）；等分 = 1/n_sel"
        "（n 变化全体调仓，换手高）；F_all 等权不限数；梯度 = 第 1/2/3/4/5 名各 40%/20%/20%/10%/10%，"
        "不满 5 只时其余额度按货基处理。",
        "- **换手统计**：`换手(Σ|Δw|)` 是检验段累计绝对权重变化；`年换手次数` = 检验段内发生调仓的"
        "交易日数 ÷ 检验段年数（365 日历日）；`7日内换手次数` = 截至 asof 的最近 7 个交易日中发生"
        "调仓的交易日数（阈值 1e-12，避免浮点噪声）。",
        "- **执行**：信号 T 日收盘出、T+1 日收盘成交、单边 5bp、空仓货基 1.40%、年化 365 日历日"
        "—— 与家族引擎同口径；组合层与单标的用同一索引规则（W[T] → T+2 段收益生效）。", "",
        "## 2. 方案定义", "",
        "| 方案 | 看多过滤 | 排序 | 资金 | 含义 |",
        "|---|---|---|---|---|",
        "| A_mom60 | 专属策略 ≥0.5 | 60 日动量 | 固定格 1/5 | 主方案：强动量优先 |",
        "| B_mom20 | 专属策略 ≥0.5 | 20 日动量 | 固定格 1/5 | 短动量版 |",
        "| C_pmom60 | 无 | 60 日动量 | 固定格 1/5 | 纯动量对照（不看策略信号） |",
        "| D_delta | 专属策略 ≥0.5 | 训练段 Δ年化 | 固定格 1/5 | 静态偏好对照 |",
        "| G_top3w | 固定 TOP3_W ≥0.5 | 60 日动量 | 固定格 1/5 | 呼应 combo_per_leg 的 TOP3_W |",
        "| F_all | 专属策略 ≥0.5 | — | 等分不限数 | 检验「限 5 只」的增量 |",
        "| F_all_top3w | 专属最优组合 ≥0.5 | — | 等分不限数 | 组合版 F_all：全部看多等权 |",
        "| F_all_top3w_mom20 | 专属最优组合 ≥0.5 | 20 日动量 | 固定格 1/5 | 组合看多 × 短动量前 5 |",
        "| F_all_top3w_mom60 | 专属最优组合 ≥0.5 | 60 日动量 | 固定格 1/5 | 组合看多 × 强动量前 5 |",
        "| F_all_top3w_sharpe | 专属最优组合 ≥0.5 | 专属组合训练段夏普 | 固定格 1/5 | 组合看多 × 组合稳定度前 5 |",
        "| E_sharpe | 专属策略 ≥0.5 | top1 训练段夏普 | 固定格 1/5 | 策略看多 × 稳定度前 5 |",
        "| A_grad | 专属策略 ≥0.5 | 60 日动量 | 梯度 40/20/20/10/10 | 名次加权资金 |",
        "| B_grad | 专属策略 ≥0.5 | 20 日动量 | 梯度 40/20/20/10/10 | 短动量 + 名次加权 |",
        "| E_sharpe_grad | 专属策略 ≥0.5 | top1 训练段夏普 | 梯度 40/20/20/10/10 | 稳定度 + 名次加权 |",
        "| F_all_top3w_mom20_grad | 专属最优组合 ≥0.5 | 20 日动量 | 梯度 40/20/20/10/10 | 组合 × 短动量 + 梯度 |",
        "| F_all_top3w_mom60_grad | 专属最优组合 ≥0.5 | 60 日动量 | 梯度 40/20/20/10/10 | 组合 × 强动量 + 梯度 |",
        "| F_all_top3w_sharpe_grad | 专属最优组合 ≥0.5 | 专属组合训练段夏普 | 梯度 40/20/20/10/10 | 组合 × 稳定度 + 梯度 |",
        "| A_eq | 专属策略 ≥0.5 | 60 日动量 | 等分 1/n | A 的资金对照（候选少时集中） |",
        "| BH | — | — | 等权恒持 | 基准 |", "",
        "## 2a. 完整组合覆盖（看多过滤 × 排序 × 资金）", "",
        "| 看多过滤 | 排序 | 固定格 1/5 | 梯度 40/20/20/10/10 |",
        "|---|---|---|---|",
        "| 专属策略 ≥0.5 | 60 日动量 | A_mom60 | A_grad |",
        "| 专属策略 ≥0.5 | 20 日动量 | B_mom20 | B_grad |",
        "| 专属策略 ≥0.5 | top1 训练段夏普 | E_sharpe | E_sharpe_grad |",
        "| 专属最优组合 ≥0.5 | 60 日动量 | F_all_top3w_mom60 | F_all_top3w_mom60_grad |",
        "| 专属最优组合 ≥0.5 | 20 日动量 | F_all_top3w_mom20 | F_all_top3w_mom20_grad |",
        "| 专属最优组合 ≥0.5 | 专属组合训练段夏普 | F_all_top3w_sharpe | F_all_top3w_sharpe_grad |",
        "",
        "> 其余为单维对照：C_pmom60（无信号）、D_delta（Δ年化）、G_top3w（固定 TOP3_W）、"
        "F_all / F_all_top3w（全持等权）、A_eq（等分 1/n）、BH（基准）。", "",
        "## 3. 检验段结果（2023-01-01 起，只跑一次）", "",
        "| 方案 | 年化 | 最大回撤 | 夏普 | 卡玛 | 平均只数 | 平均仓位 | 空仓日占比 | 换手(Σ|Δw|) | 年换手次数 | 7日内换手次数 |",
        "|---|" + "---:|" * 10,
    ]
    L += [_row(s) for s in SCHEMES]
    L += ["", "## 4. 年度累计收益（检验段分年；末年为年初至 " + asof + "）", "",
          "| 方案 | " + " | ".join(years) + " |",
          "|---|" + "---:|" * len(years)]
    for s in SCHEMES:
        L.append(f"| {s} | " + " | ".join(_pct(yearly[s][y]) for y in years) + " |")
    L += ["", "## 5. 当前快照（" + asof + " 收盘信号 → 次日收盘执行）", "",
          "| 方案 | 入选标的（F_all* 不限数，其余 ≤5） |", "|---|---|"]
    for s in SCHEMES:
        if s == "BH":
            continue
        cs = current[s]
        if s.startswith("F_all_top3w"):        # 组合方案显示该标的专属组合名
            lab = lambda c: picks[c]["combo_best"]
        elif s == "G_top3w":                   # 固定 TOP3_W 对照
            lab = lambda c: "TOP3_W"
        else:                                  # 其余为专属 top1 方案
            lab = lambda c: picks[c]["top1"]
        txt = "、".join(f"{picks[c]['name']}({c},{lab(c)})" for c in cs) if cs else "（空仓）"
        L.append(f"| {s} | {txt} |")
    L += ["", "## 6. 边界与读法", "",
          "- **口径差异继承**：v7 路由分期 2023/2024、v17 预热 270 根接家族行情库、v22 自算指标"
          "+3 年过滤 —— 与 `_sig9.py`/strategy_compare 相同，三条非严格同口径；"
          "专属策略落在它们身上的标的，其信号只作探索。",
          "- **三种资金口径是三种风险量级**：固定格缺额持币（仓位 = 入选数/5）、"
          "等分在候选少时集中（n=1 即满仓单票）、梯度资金把 40% 压在第一名。"
          "A_eq/A_grad 与 A_mom60 的差距全部来自资金方式，不是选标的规则 —— 落地时必须一起定。"
          "夏普提升若来自「挑到动量强的少数几只」，换一段样本可能反转 —— 检验段约 3.9 年、"
          f"{n_codes} 只，不要把 1~2pp 的差距当结论。",
          "- **前视检查**：MOM 与 sig 都只用 t 日及以前数据；专属策略、专属最优组合与 Sharpe 排序"
          "都只用训练段定，检验段不再调 —— 四层都无未来函数。但「方案挑哪个」本身是检验段后验"
          "（多重比较），真实增量以 A vs C vs F 的**相对关系**为准，不要只看绝对数字。",
          "- **F_all_top3w_* 名字沿用用户命名**：带 `mom20/mom60/sharpe` 后缀时是「组合看多 → "
          "对应维度前 5 → 固定格或梯度资金」，并非全持；无后缀的 F_all_top3w 才是组合版全持等权。",
          "- **快照括号里的标签**：F_all_top3w* 显示该标的训练段选出的**专属组合名**"
          "（如 TOP2_AVG / TOP3_MAJ），G_top3w 固定显示 TOP3_W，其余方案才显示专属 top1 —— "
          "不要再按 top1 读组合方案的入选理由。",
          "- **执行细节**：T+1 收盘成交意味着收盘后才成交，实盘按收盘价附近下单；"
          "组合换手费按 |Δw| 计，固定格方案每天最多动 2 格。",
          "- 机械规则输出，非投资建议。研究产物，**不进每日看板/调度**；"
          "若采纳为每日流程，需另行固化脚本并经用户同意上板（§9 纪律）。", ""]

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"[top5 研究] {n_codes} 只标的 · 检验段最佳 {best} "
          f"(年化 {res[best]['ann']:+.2%} / 夏普 {res[best]['sharpe']:.2f}) · 报告 -> {OUT_MD}")
    print(f"[top5 研究] 明细 -> {OUT_JSONL}")


if __name__ == "__main__":
    main()
