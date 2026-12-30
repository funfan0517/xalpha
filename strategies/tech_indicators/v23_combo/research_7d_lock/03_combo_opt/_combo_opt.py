#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 3 步：六单指标策略的组合层机制搜索。

参照 `strategies/dividend/v14_combo/research/04_combo_opt/_combo_opt.py` 的结构：
先定型机制网格与判据，再穷举，避免按结果反推阈值。全部评估沿用第 1 步冻结口径，
以第 1 步事前固定的锚定（MACD，不按全样本夏普改选）为 §11 参照基准。

机制网格（先定型，后看结果）：
  A. 仓位聚合族：C(6,k), k=2..6 共 57 个非空子集 ×
     `mean` / `min` / `max` / `vote_k`(k=2..|S|-1) / `pow05` / `pow2` /
     `hyst(enter,exit)` 三档 = 约 400 配置；
  B. 时间闸 / 横截面族：`mean` 与 `min` 聚合 × 板块宽度三档闸（gate2 / gate3）×
     动量横截面 top5/10/15（xs_mom5/10/15）= 57×2×5 = 570 配置；
  C. 净值层分仓对照：六策略等权分仓（sleeve_eq）、前三分仓（参考，含样本内偏差）、
     仓位层最优 × 分仓层 λ 集成；
  D. 跨层集成族：A 类前三 × B 类前三 × λ=0.20~0.80 = 45 配置；
  E. 打分制（投票法）：全 6 指标，买入票 > kb（kb=1..5）做多、卖出票 > ks（ks=1..5）
     卖出，共 25 配置；买卖条件同时成立或都不成立时维持上一状态（矛盾不动作），
     初始空仓。

准入判据（2026-12-30 用户指定改用 `doc/_strategy_rule.md` §8 三闸 + §9 留出验收）：
  前 70% 训练段排序不变（先过滤平均暴露 ≥ EXPO_FLOOR，按训练段 ΔSharpe 降序），
  候选须通过全样本三闸（闸1 有效性路径 A/B + 闸2 三段名次一致性 + 闸3 年均调仓 <50 次/年）
  且后 30% OOS 留出验收通过（accepted）才进第 4 步；其余步骤 01/02/05/06 仍沿用 §11 口径。
  全配置 ΔSharpe 多重比较分布（中位 / P90 / P95 / 超越锚定比例 + 经验分位 p 值）。

产物（相对本文件）：_combo_opt.md · _combo_opt.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/03_combo_opt/_combo_opt.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
for _p in (_HERE, _RES, _V23):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _locked_common as C  # noqa: E402
import _three_gate as TG  # noqa: E402

OUT_MD = os.path.join(_HERE, "_combo_opt.md")
OUT_JSON = os.path.join(_HERE, "_combo_opt.json")
GATE_FILE = os.path.join(_RES, "01_signal_gate", "_signal_gate.json")
SINGLE_FILE = os.path.join(_RES, "02_single_table", "_single_table.json")

HYST_GRID = ((0.50, 0.25), (0.67, 0.33), (0.75, 0.50))
GATE_MODES = ("gate2", "gate3")
XS_KS = (5, 10, 15)
LAMBDAS = (0.20, 0.35, 0.50, 0.65, 0.80)
MOM_WIN = 20
# 03 步准入（§8 三闸 + §9 留出）暴露下限：§6 常规 10%，弱势（选择段 BH 夏普 ≤0.05）5%
EXPO_FLOOR = TG.EXPO_NORMAL

FAMILY_META = {
    "single": ("对照 · 单指标", "六个单指标策略各自独立"),
    "sleeve": ("对照 · 净值层分仓", "资金等权分到多条单指标策略净值（非信号聚合）"),
    "agg": ("仓位聚合族", "子集内先算各信号，再按 mean/min/max/vote/pow/hyst 聚合成目标仓位"),
    "vote": (
        "打分制（投票法）",
        "6 指标各投 1 票（信号 1=买票、0=卖票）；买票 > kb 做多、卖票 > ks 卖出，"
        "冲突/不足时维持上一状态",
    ),
    "gate": ("板块宽度闸", "仓位聚合 × 全池宽度分档闸（仅用 t 日信号，无前视）"),
    "xs": ("横截面动量选择", "仓位聚合 × 过去20日动量 top5/10/15 等权持仓"),
    "ensemble": ("跨层集成", "仓位聚合前三 × 闸/横截面前三的信号矩阵凸组合"),
    "blend": ("净值层混合", "仓位聚合最优 × 六策略等权分仓的净值凸组合"),
}
FAMILIES = ("single", "sleeve", "agg", "vote", "gate", "xs", "ensemble", "blend")


def agg_signal(sig, subset, mode, param=None):
    """由子集信号矩阵聚合出 (D,C) 目标仓位（0~1）。"""
    M = np.stack([sig[k] for k in subset], axis=0)
    k = len(subset)
    s = M.sum(axis=0)
    score = s / k
    if mode == "mean":
        return score
    if mode == "min":
        return (s >= k).astype(float)
    if mode == "max":
        return (s >= 1).astype(float)
    if mode == "vote":
        return (s >= int(param)).astype(float)
    if mode == "pow05":
        return np.power(score, 0.5)
    if mode == "pow2":
        return np.power(score, 2.0)
    if mode == "hyst":
        enter, exit_ = param
        D, Cnum = score.shape
        out = np.zeros((D, Cnum), dtype=float)
        p = np.zeros(Cnum, dtype=float)
        for t in range(D):
            cur = p.copy()
            cur[score[t] >= enter] = 1.0
            cur[score[t] <= exit_] = 0.0
            p = cur
            out[t] = p
        return out
    raise ValueError(f"unknown agg mode: {mode}")


def vote_signal(sig, subset, kb, ks):
    """打分制（投票法）：买票 > kb 做多、卖票 > ks 卖出，冲突/不足时维持上一状态。

    每个指标的 0/1 信号视作一票（1=买票，0=卖票；卖出票数 = 指标数 - 买票数）。
    仅「买入条件成立且卖出条件不成立」置 1，「卖出条件成立且买入条件不成立」置 0，
    其余情形（都不成立或买卖同时成立）保持上一状态；初始空仓。逐日因果。
    """
    M = np.stack([sig[k] for k in subset], axis=0)
    buys = (M >= 0.5).sum(axis=0)
    sells = M.shape[0] - buys
    D, Cnum = buys.shape
    out = np.zeros((D, Cnum), dtype=float)
    p = np.zeros(Cnum, dtype=float)
    for t in range(D):
        buy_ok = buys[t] > kb
        sell_ok = sells[t] > ks
        cur = p.copy()
        cur[buy_ok & ~sell_ok] = 1.0
        cur[sell_ok & ~buy_ok] = 0.0
        p = cur
        out[t] = p
    return out


def breadth_gate(w, panel, mode):
    """全池宽度闸：b[t] = 活跃标的目标仓位均值（t 日信号，T+1 成交）。"""
    act = panel["active"]
    cnt = act.sum(axis=1)
    b = np.divide(np.where(act, w, 0.0).sum(axis=1), np.maximum(cnt, 1))
    if mode == "gate2":
        f = np.where(b >= 0.50, 1.0, 0.5)
    elif mode == "gate3":
        f = np.where(b >= 0.50, 1.0, np.where(b >= 0.25, 0.5, 0.0))
    else:
        raise ValueError(mode)
    return w * f[:, None]


def xs_mom(w, panel, k):
    """只在 w>0 的标的中按过去 MOM_WIN 日收益取 top k 等权（因果）。"""
    close = panel["close"]
    D, Cnum = close.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        mom = (
            close / np.vstack([np.full((MOM_WIN, Cnum), np.nan), close[:-MOM_WIN]])
            - 1.0
        )
    mom[~panel["prev_active"]] = np.nan
    # 只用 w>0 且动量有限的标的；勿用默认 nan_to_num（会把 -inf 变成有限大数，
    # 从而在全票 0 / 陈旧 bar 日仍按代码顺序硬选出前 k 只）
    score = np.where((w > 0) & np.isfinite(mom), mom, -np.inf)
    out = np.zeros((D, Cnum), dtype=float)
    for t in range(D):
        cand = np.flatnonzero(score[t] > -np.inf)
        if len(cand) == 0:
            continue
        top = cand[np.argsort(-score[t, cand])[:k]]
        # 家族口径：每只入选标的目标仓位 100%、禁止杠杆；选 k/C 只即投入 k/C 资金
        out[t, top] = 1.0
    return out


def sleeve_returns(panel, keys):
    """资金等权分到若干单指标策略的组合日收益与平均暴露。"""
    rs, es = [], []
    for k in keys:
        s = C.eval_signal(panel["sig"][k], panel)
        rs.append(s["ret"])
        es.append(s["exposure"])
    port_ret = np.mean(np.stack(rs, axis=0), axis=0)
    exposure = float(np.mean(es))
    padded = np.concatenate([np.zeros(panel["W"] + 1), port_ret])
    return C.eval_returns(padded, exposure, panel=panel)


def _win_metrics(s, anchor_w, is_anchor=False, holdout=False):
    """窗口（训练段 / 留出段）指标：doc/_strategy_rule.md §8 闸1 / §9 留出验收。"""
    g = (
        TG.holdout(s, anchor_w, EXPO_FLOOR, s.get("tpy"))
        if holdout
        else TG.gate1(s, anchor_w, EXPO_FLOOR, s.get("tpy"))
    )
    g["verdict"] = "基准" if is_anchor else g["tag"]
    return g


def _accepted(full_g, oos, is_anchor=False):
    """doc §8 三闸（闸2 名次在全部候选生成后回写）+ §9 留出验收全过。"""
    return bool(
        not is_anchor
        and full_g["gate1"]
        and full_g["gate3"]
        and oos is not None
        and oos.get("pass")
    )


def _emp_p(val, arr):
    """配置池经验分位 p 值（越大越显著的保守估计）。"""
    return float((np.sum(arr >= val) + 1.0) / (len(arr) + 1.0))


def evaluate(
    panel,
    sig_or_ret,
    anchor,
    bh,
    train_panel,
    anchor_train,
    oos_panel,
    anchor_oos,
    kind="signal",
    is_anchor=False,
):
    """统一评估：全样本三闸（§8）/ 留出验收（§9）/ 择时差 / 训练段 70% / OOS 30%。"""
    if kind == "signal":
        s = TG.eval_with_tpy(sig_or_ret, panel)
        t = TG.eval_with_tpy(sig_or_ret, train_panel)
        o = TG.eval_with_tpy(sig_or_ret, oos_panel)
    else:
        s = {**sig_or_ret, "tpy": None}
        t = None
        o = None
    g = TG.gate1(s, anchor, EXPO_FLOOR, s.get("tpy"))
    timing = g["d_sharpe"] - (s["const_sharpe"] - anchor["const_sharpe"])
    train = None if t is None else _win_metrics(t, anchor_train, is_anchor)
    oos = None if o is None else _win_metrics(o, anchor_oos, is_anchor, holdout=True)
    return {
        "sharpe": s["sharpe"],
        "ann": s["ann"],
        "mdd": s["mdd"],
        "vol": s["vol"],
        "exposure": s["exposure"],
        "turnover": s["turnover"],
        "seg": s["seg"],
        "const_sharpe": s["const_sharpe"],
        "d_sharpe": g["d_sharpe"],
        "d_mdd": g["d_mdd"],
        "d_seg": g["d_seg"],
        "timing": timing,
        "vs_bh": TG.gate1(s, bh, EXPO_FLOOR)["tag"],
        "verdict": "基准" if is_anchor else g["tag"],
        "path": g["path"],
        "gate1": g["gate1"],
        "gate3": g["gate3"],
        "tpy": g["tpy"],
        "expo_ok": g["expo_ok"],
        "train": train,
        "oos": oos,
        "accepted": _accepted(g, oos, is_anchor),
    }


def main():
    panel = C.load_panel()
    gate = json.load(open(GATE_FILE, encoding="utf-8"))
    anchor = gate["frozen"]["anchor"]
    start = panel["W"] + 1
    split = int(start + (panel["D"] - start) * C.WF_TRAIN)
    train_panel = C.slice_panel(panel, start, split)
    oos_panel = C.slice_panel(panel, split, panel["D"])
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)

    anchor_s = C.eval_signal(panel["sig"][anchor], panel)
    anchor_train = C.eval_signal(panel["sig"][anchor], train_panel)
    anchor_oos = C.eval_signal(panel["sig"][anchor], oos_panel)
    singles = {
        k: evaluate(
            panel,
            panel["sig"][k],
            anchor_s,
            bh,
            train_panel,
            anchor_train,
            oos_panel,
            anchor_oos,
            is_anchor=(k == anchor),
        )
        for k in C.KEYS
    }
    sleeve_eq = sleeve_returns(panel, C.KEYS)
    sleeve_row = evaluate(
        panel,
        sleeve_eq,
        anchor_s,
        bh,
        train_panel,
        anchor_train,
        oos_panel,
        anchor_oos,
        kind="ret",
    )
    sleeve_row["train"] = _win_metrics(
        sleeve_returns(train_panel, C.KEYS), anchor_train
    )
    sleeve_row["oos"] = _win_metrics(
        sleeve_returns(oos_panel, C.KEYS), anchor_oos
    )
    sleeve_row["accepted"] = _accepted(
        sleeve_row["verdict"], sleeve_row["exposure"], sleeve_row["oos"]
    )
    top3 = sorted(
        C.KEYS, key=lambda k: singles[k]["train"]["d_sharpe"], reverse=True
    )[:3]
    sleeve_top3 = sleeve_returns(panel, top3)
    sleeve_top3_row = evaluate(
        panel,
        sleeve_top3,
        anchor_s,
        bh,
        train_panel,
        anchor_train,
        oos_panel,
        anchor_oos,
        kind="ret",
    )
    sleeve_top3_row["train"] = _win_metrics(
        sleeve_returns(train_panel, top3), anchor_train
    )
    sleeve_top3_row["oos"] = _win_metrics(
        sleeve_returns(oos_panel, top3), anchor_oos
    )
    sleeve_top3_row["accepted"] = _accepted(
        sleeve_top3_row["verdict"], sleeve_top3_row["exposure"], sleeve_top3_row["oos"]
    )

    cands = []
    for k in C.KEYS:
        cands.append(
            {
                "label": k,
                "family": "single",
                "subset": [k],
                "mode": "single",
                "param": None,
                **singles[k],
            }
        )
    cands.append(
        {
            "label": "sleeve_eq(6)",
            "family": "sleeve",
            "subset": list(C.KEYS),
            "mode": "sleeve_eq",
            "param": None,
            **sleeve_row,
        }
    )
    cands.append(
        {
            "label": "sleeve_top3(参考)",
            "family": "sleeve",
            "subset": list(top3),
            "mode": "sleeve_top3",
            "param": None,
            **sleeve_top3_row,
        }
    )

    # A. 仓位聚合族（先定型网格）
    subsets = [
        list(s)
        for k in range(2, len(C.KEYS) + 1)
        for s in itertools.combinations(C.KEYS, k)
    ]
    agg_rows = []
    for sub in subsets:
        modes = ["mean", "min", "max", "pow05", "pow2"]
        modes += [("vote", v) for v in range(2, len(sub))]
        modes += [("hyst", h) for h in HYST_GRID]
        for m in modes:
            mode, param = m if isinstance(m, tuple) else (m, None)
            w = agg_signal(panel["sig"], sub, mode, param)
            label = "+".join(sub) + f"[{mode}"
            label += (
                f":{param[0]}/{param[1]}"
                if mode == "hyst"
                else (f":{param}" if param is not None else "")
            ) + "]"
            rec = evaluate(
                panel,
                w,
                anchor_s,
                bh,
                train_panel,
                anchor_train,
                oos_panel,
                anchor_oos,
            )
            cands.append(
                {
                    "label": label,
                    "family": "agg",
                    "subset": sub,
                    "mode": mode,
                    "param": param,
                    **rec,
                }
            )
            agg_rows.append((label, w, rec))

    # E. 打分制（投票法）：全 6 指标，买票阈值 kb=1..5 × 卖票阈值 ks=1..5
    vote_rows = []
    for kb in range(1, len(C.KEYS)):
        for ks in range(1, len(C.KEYS)):
            w = vote_signal(panel["sig"], C.KEYS, kb, ks)
            label = "+".join(C.KEYS) + f"[vote:{kb}/{ks}]"
            rec = evaluate(
                panel,
                w,
                anchor_s,
                bh,
                train_panel,
                anchor_train,
                oos_panel,
                anchor_oos,
            )
            cands.append(
                {
                    "label": label,
                    "family": "vote",
                    "subset": list(C.KEYS),
                    "mode": "vote",
                    "param": [kb, ks],
                    **rec,
                }
            )
            vote_rows.append((kb, ks, label, rec))

    # B. 宽度闸 / 横截面族（仅对 mean 与 min 两种基聚合，避免组合爆炸）
    rule_rows = []
    for sub in subsets:
        for base_mode in ("mean", "min"):
            w0 = agg_signal(panel["sig"], sub, base_mode)
            for mode in GATE_MODES:
                w = breadth_gate(w0, panel, mode)
                label = "+".join(sub) + f"[{base_mode}->{mode}]"
                rec = evaluate(
                    panel,
                    w,
                    anchor_s,
                    bh,
                    train_panel,
                    anchor_train,
                    oos_panel,
                    anchor_oos,
                )
                cands.append(
                    {
                        "label": label,
                        "family": "gate",
                        "subset": sub,
                        "mode": mode,
                        "param": base_mode,
                        **rec,
                    }
                )
                rule_rows.append((label, w, rec))
            for kxs in XS_KS:
                w = xs_mom(w0, panel, kxs)
                label = "+".join(sub) + f"[{base_mode}->xs{kxs}]"
                rec = evaluate(
                    panel,
                    w,
                    anchor_s,
                    bh,
                    train_panel,
                    anchor_train,
                    oos_panel,
                    anchor_oos,
                )
                cands.append(
                    {
                        "label": label,
                        "family": "xs",
                        "subset": sub,
                        "mode": f"xs{kxs}",
                        "param": base_mode,
                        **rec,
                    }
                )
                rule_rows.append((label, w, rec))

    # D. 跨层集成族：A 类前三 × B 类前三 × λ（按前 70% 训练段 ΔSharpe 选，先定 λ 网格）
    def top_train(rows, n=3):
        return sorted(
            [
                x
                for x in rows
                if x[2]["exposure"] >= C.EXPO_FLOOR and x[2]["train"] is not None
            ],
            key=lambda x: x[2]["train"]["d_sharpe"],
            reverse=True,
        )[:n]

    ens_rows = []
    for la, wa, _ra in top_train(agg_rows):
        for lb, wb, _rb in top_train(rule_rows):
            for lam in LAMBDAS:
                w = (1.0 - lam) * wa + lam * wb
                label = f"{la}×{lb}@{lam:.2f}"
                rec = evaluate(
                    panel,
                    w,
                    anchor_s,
                    bh,
                    train_panel,
                    anchor_train,
                    oos_panel,
                    anchor_oos,
                )
                cands.append(
                    {
                        "label": label,
                        "family": "ensemble",
                        "subset": sorted(
                            set(
                                next(x["subset"] for x in cands if x["label"] == la)
                                + next(x["subset"] for x in cands if x["label"] == lb)
                            )
                        ),
                        "mode": "blend",
                        "param": lam,
                        **rec,
                    }
                )
                ens_rows.append((label, w, rec))

    # C2. 净值层混合：仓位聚合最优（训练段）× 六策略等权分仓
    best_agg_label, best_agg_w, _ = top_train(agg_rows, 1)[0]
    s_agg = C.eval_signal(best_agg_w, panel)
    s_agg_train = C.eval_signal(best_agg_w, train_panel)
    s_agg_oos = C.eval_signal(best_agg_w, oos_panel)
    sleeve_train = sleeve_returns(train_panel, C.KEYS)
    sleeve_oos = sleeve_returns(oos_panel, C.KEYS)
    for lam in LAMBDAS:
        port_ret = (1.0 - lam) * s_agg["ret"] + lam * sleeve_eq["ret"]
        exposure = (1.0 - lam) * s_agg["exposure"] + lam * sleeve_eq["exposure"]
        # _stats_from_ret 从 W+1 起切片：此处补齐 W+1 个 0 前缀（与 sleeve_returns 同口径）
        ev = C.eval_returns(
            np.concatenate([np.zeros(panel["W"] + 1), port_ret]),
            exposure,
            panel=panel,
        )
        rec = evaluate(
            panel,
            ev,
            anchor_s,
            bh,
            train_panel,
            anchor_train,
            oos_panel,
            anchor_oos,
            kind="ret",
        )
        tr_ret = (1.0 - lam) * s_agg_train["ret"] + lam * sleeve_train["ret"]
        tr_exp = (1.0 - lam) * s_agg_train["exposure"] + lam * sleeve_train["exposure"]
        tr_ev = C.eval_returns(
            np.concatenate([[0.0], tr_ret]), tr_exp, panel=train_panel
        )
        o_ret = (1.0 - lam) * s_agg_oos["ret"] + lam * sleeve_oos["ret"]
        o_exp = (1.0 - lam) * s_agg_oos["exposure"] + lam * sleeve_oos["exposure"]
        o_ev = C.eval_returns(np.concatenate([[0.0], o_ret]), o_exp, panel=oos_panel)
        rec["train"] = _win_metrics(tr_ev, anchor_train)
        rec["oos"] = _win_metrics(o_ev, anchor_oos, holdout=True)
        rec["accepted"] = False
        cands.append(
            {
                "label": f"{best_agg_label}×sleeve_eq@{lam:.2f}",
                "family": "blend",
                "subset": list(C.KEYS),
                "mode": "sleeve_blend",
                "param": lam,
                **rec,
            }
        )

    # 闸2 一致性：三段名次按加入后的非对照候选池 N 重算，并汇总三闸 + 留出定级
    non_ctrl = ("agg", "vote", "gate", "xs", "ensemble", "blend")
    pool_c = [x for x in cands if x["family"] in non_ctrl]
    n_cand = len(pool_c)
    seg_mat = np.array([x["seg"] for x in pool_c])
    ranks = [[0, 0, 0] for _ in pool_c]
    for i in range(3):
        for r, idx in enumerate(np.argsort(-seg_mat[:, i], kind="stable"), 1):
            ranks[idx][i] = r
    for x, rk in zip(pool_c, ranks):
        x.update(TG.gate2(rk, n_cand))
        x["accepted"] = _accepted(x, x["oos"])

    # 多重比较分布：所有非对照配置相对锚定的 ΔSharpe（全样本 / 训练段 / OOS）
    ds_all = np.array([x["d_sharpe"] for x in pool_c])
    train_all = np.array([x["train"]["d_sharpe"] for x in pool_c])
    oos_all = np.array([x["oos"]["d_sharpe"] for x in pool_c if x["oos"]])
    pass_all = [x for x in pool_c if x["gate1"]]
    oos_win = [x for x in pass_all if x["oos"] and x["oos"]["d_sharpe"] > 0]
    accepted_all = [x for x in pool_c if x["accepted"]]
    # 排序口径不变：先过滤平均暴露 < EXPO_FLOOR（§6 下限），
    # 再按前 70% 训练段 ΔSharpe 降序；后 30% OOS 与三闸只作验收，不参与排序
    top20 = sorted(
        [
            x
            for x in cands
            if x["family"] not in ("single", "sleeve")
            and x["exposure"] >= EXPO_FLOOR
            and x["train"] is not None
        ],
        key=lambda x: (
            -x["train"]["d_sharpe"],
            -(x["oos"]["d_sharpe"] if x["oos"] else -1e9),
            -x["sharpe"],
        ),
    )[:20]
    top20 = [
        {
            **x,
            "emp_p_full": _emp_p(x["d_sharpe"], ds_all),
            "emp_p_train": _emp_p(x["train"]["d_sharpe"], train_all),
        }
        for x in top20
    ]

    fam_summary = {}
    for fam in FAMILIES:
        sub = [x for x in cands if x["family"] == fam]
        elig = [
            x
            for x in sub
            if x["exposure"] >= EXPO_FLOOR and x["train"] is not None
        ]
        pool = elig or sub
        best = max(
            pool,
            key=lambda x: (
                x["train"]["d_sharpe"] if x["train"] is not None else -1e9,
                x["oos"]["d_sharpe"] if x["oos"] else -1e9,
            ),
        )
        fam_summary[fam] = {
            "n": len(sub),
            "n_pass": sum(x["verdict"] in ("路径A通过", "路径B通过") for x in sub),
            "n_oos_win": sum(bool(x["oos"] and x["oos"]["d_sharpe"] > 0) for x in sub),
            "n_accepted": sum(bool(x.get("accepted")) for x in sub),
            "median_d_sharpe": float(np.median([x["d_sharpe"] for x in sub])),
            "best": best["label"],
            "best_sharpe": best["sharpe"],
            "best_verdict": best["verdict"],
            "best_train_d": (
                best["train"]["d_sharpe"] if best["train"] is not None else None
            ),
            "best_oos": best["oos"],
            "best_accepted": bool(best.get("accepted")),
        }
    result = {
        "anchor": anchor,
        "split_date": panel["dates"][split],
        "frozen": gate["frozen"],
        "total_configs": len(cands),
        "family_meta": FAMILY_META,
        "family_summary": fam_summary,
        "multiplicity": {
            "n": int(len(ds_all)),
            "median_d_sharpe": float(np.median(ds_all)),
            "p90": float(np.percentile(ds_all, 90)),
            "p95": float(np.percentile(ds_all, 95)),
            "max": float(np.max(ds_all)),
            "n_pass": len(pass_all),
            "n_pass_oos_win": len(oos_win),
            "n_accepted": len(accepted_all),
            "train_median_d_sharpe": float(np.median(train_all)),
            "train_p95": float(np.percentile(train_all, 95)),
            "oos_median_d_sharpe": float(np.median(oos_all)),
            "oos_p95": float(np.percentile(oos_all, 95)),
            "beat_anchor": int(np.sum(ds_all > 0)),
            "pass_rate": len(pass_all) / len(ds_all),
        },
        "top20": top20,
        "accepted_candidates": [
            x["label"]
            for x in top20
            if x.get("accepted") and x["family"] not in ("sleeve", "blend")
        ],
        "vote_grid": {
            "row": "kb (买入票阈值)",
            "col": "ks (卖出票阈值)",
            "cells": {
                f"{kb}/{ks}": {
                    "label": label,
                    "sharpe": rec["sharpe"],
                    "d_sharpe": rec["d_sharpe"],
                    "exposure": rec["exposure"],
                    "verdict": rec["verdict"],
                }
                for kb, ks, label, rec in vote_rows
            },
        },
        "cands": cands,
    }
    C.dump_json(OUT_JSON, result)

    def fmt_win(x, win="oos"):
        w = x.get(win)
        return "—" if not w else f"{w['d_sharpe']:+.3f}"

    def fmt_tag(x, win="oos"):
        w = x.get(win)
        return "—" if not w else w["verdict"]

    def by_label(lab):
        return next(x for x in cands if x["label"] == lab)

    acc_combos = [
        x
        for x in top20
        if x.get("accepted") and x["family"] not in ("sleeve", "blend")
    ]
    # 单因子前三：single 对照族按全样本夏普排序（仅作展示，锚定仍固定为 MACD）
    single_top3 = sorted(
        [x for x in cands if x["family"] == "single"],
        key=lambda x: -x["sharpe"],
    )[:3]

    # 组合策略前三：按训练段 Top 20 顺序，对数值完全等价的写法去重
    def _combo_sig(x):
        return (
            round(x["sharpe"], 9),
            round(x["d_sharpe"], 9),
            round(x["exposure"], 9),
            tuple(round(v, 9) for v in x["d_seg"]),
            round(x["train"]["d_sharpe"], 9) if x["train"] else None,
            round(x["oos"]["d_sharpe"], 9) if x["oos"] else None,
        )

    combo_top3 = []
    _seen_sig = set()
    for x in top20:
        sig = _combo_sig(x)
        if sig in _seen_sig:
            continue
        _seen_sig.add(sig)
        combo_top3.append(x)
        if len(combo_top3) == 3:
            break
    # 2026-12-29 用户指定：组合策略第 3 名展示 MACD+BOLL[mean->gate2]
    # （替换原第 3 名 VOL+MACD+BOLL+RSI[vote:3]×MACD+RSI[min->xs10]@0.35）
    _COMBO_TOP3_OVERRIDE = "MACD+BOLL[mean->gate2]"
    combo_top3 = combo_top3[:2] + [by_label(_COMBO_TOP3_OVERRIDE)]

    L = [
        "# V23 · 7日锁仓新研究线 · 流程第 3 步：六单指标组合层机制搜索",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/03_combo_opt/_combo_opt.py` · "
        f"数据截至 **{panel['dates'][-1]}** · 固定锚定 **{anchor}**（夏普 {anchor_s['sharpe']:+.3f}）· "
        f"共 **{len(cands)}** 个配置",
        "> 所有配置均施加 7 个自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其他免费」，无双边费用。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 0. 搜索空间与判据（先定型，后看结果）",
        "",
        "记账口径完全沿用 `01_signal_gate` 冻结件；锚定**事前固定**为 "
        f"`{anchor}`（不按全样本夏普改选）。**准入判据于 2026-12-30 改用 "
        "`doc/_strategy_rule.md` §8 三闸 + §9 留出验收**（01/02/05/06 步 §11 口径不变）："
        "闸1 有效性（路径 A/B：三段 ΔSharpe 均 > -0.2 且 ≥2 段 >0 / >-0.1、整体 >0 / >-0.1、"
        "MDD 恶化 ≤2pp / 回撤压缩 ≥ 一半）、闸2 一致性（≥2 段进 top_m 且 ≤1 段掉后 1/3，"
        f"按候选池 N={n_cand} 重算）、闸3 年均调仓 <{TG.TPY_MAX} 次/年；"
        f"闸1 暴露下限 {EXPO_FLOOR:.0%}（§6，选择段 BH 夏普 {bh['sharpe']:+.3f} > "
        f"{TG.WEAK_BH_SHARPE:.2f}，不触发 §7 弱势豁免）；"
        "闸3 的 tpy = 单个标的锁仓后执行仓位发生变化的交易日数按 252 交易日/年折算，"
        "再对 31 只标的取均值（每标的一年内平均调仓次数）。"
        f"前 70% 训练段（{panel['dates'][start]} ~ {panel['dates'][split - 1]}）仍用于排序，"
        f"后 30% 留出段（{panel['dates'][split]} ~ {panel['dates'][-1]}）只按 §9 验收一次；"
        "三闸 + 留出全过（accepted）才进入第 4 步复核。",
        "",
        C.md_table(
            [
                "机制族",
                "配置数",
                "闸1通过数",
                "三闸+留出数",
                "留出Δ>0数",
                "ΔSharpe 中位",
                "最优配置（训练段）",
                "训练Δ",
                "全样本夏普",
                "闸1(全样本)",
                "留出验收",
            ],
            [
                [
                    f"{FAMILY_META[f][0]}（{f}）",
                    fam_summary[f]["n"],
                    fam_summary[f]["n_pass"],
                    fam_summary[f]["n_accepted"],
                    fam_summary[f]["n_oos_win"],
                    f"{fam_summary[f]['median_d_sharpe']:+.3f}",
                    fam_summary[f]["best"],
                    (
                        f"{fam_summary[f]['best_train_d']:+.3f}"
                        if fam_summary[f]["best_train_d"] is not None
                        else "—"
                    ),
                    f"{fam_summary[f]['best_sharpe']:+.3f}",
                    fam_summary[f]["best_verdict"],
                    fmt_tag(by_label(fam_summary[f]["best"])),
                ]
                for f in FAMILIES
            ],
        ),
        "",
        f"## 1. 训练段排序 Top 20（先过滤平均暴露 < {EXPO_FLOOR:.0%}；"
        "排序=前 70% 训练段 ΔSharpe，后 30% 仅留出验收）",
        "",
        C.md_table(
            [
                "#",
                "配置",
                "族",
                "训练Δ",
                "OOS Δ",
                "全样本夏普",
                "ΔSharpe",
                "三段差",
                "MDD差",
                "暴露",
                "择时差",
                "闸1",
                "闸2(进top/后1/3)",
                "换手/年",
                "留出验收",
                "入选",
            ],
            [
                [
                    i + 1,
                    x["label"],
                    x["family"],
                    fmt_win(x, "train"),
                    fmt_win(x, "oos"),
                    f"{x['sharpe']:+.3f}",
                    f"{x['d_sharpe']:+.3f}",
                    "/".join(f"{v:+.2f}" for v in x["d_seg"]),
                    f"{x['d_mdd'] * 100:+.1f}pp",
                    f"{x['exposure']:.1%}",
                    f"{x['timing']:+.3f}",
                    x["verdict"],
                    f"{x['hit']}/{x['nbottom']}",
                    "—" if x["tpy"] is None or not np.isfinite(x["tpy"]) else f"{x['tpy']:.0f}",
                    fmt_tag(x, "oos"),
                    "✓" if x.get("accepted") else "",
                ]
                for i, x in enumerate(top20)
            ],
        ),
        "",
        "> 入选 = 三闸（闸1 有效性 + 闸2 一致性 + 闸3 换手 <50 次/年）+ §9 留出验收全过"
        "（accepted）；仅带 ✓ 且非净值层混合的配置进入第 4 步复核。",
        "",
        "## 2. 每机制族最优（按训练段 ΔSharpe 选，含对照组）",
        "",
        C.md_table(
            [
                "族",
                "最优配置",
                "全样本夏普",
                "训练Δ",
                "OOS Δ",
                "三段差",
                "ΔSharpe",
                "MDD差",
                "暴露",
                "择时差",
                "闸1(全样本)",
                "留出验收",
            ],
            [
                [
                    f,
                    fam_summary[f]["best"],
                    f"{by_label(fam_summary[f]['best'])['sharpe']:+.3f}",
                    fmt_win(by_label(fam_summary[f]["best"]), "train"),
                    fmt_win(by_label(fam_summary[f]["best"]), "oos"),
                    "/".join(
                        f"{v:+.2f}"
                        for v in by_label(fam_summary[f]["best"])["d_seg"]
                    ),
                    f"{by_label(fam_summary[f]['best'])['d_sharpe']:+.3f}",
                    f"{by_label(fam_summary[f]['best'])['d_mdd'] * 100:+.1f}pp",
                    f"{by_label(fam_summary[f]['best'])['exposure']:.1%}",
                    f"{by_label(fam_summary[f]['best'])['timing']:+.3f}",
                    fam_summary[f]["best_verdict"],
                    fmt_tag(by_label(fam_summary[f]["best"])),
                ]
                for f in FAMILIES
            ],
        ),
        "",
        "### 打分制（投票法）6 指标 5×5 阈值矩阵 — 全样本夏普 / 闸1",
        "",
        "行 = 买入票阈值 kb，列 = 卖出票阈值 ks；指标 1 信号计买入票、0 计卖出票。"
        "买票 > kb 且卖票 ≤ ks 置持仓，卖票 > ks 且买票 ≤ kb 置空仓，"
        "两者同时成立（矛盾）或都不成立时维持上一状态。",
        "",
        C.md_table(
            ["kb \\ ks"] + [f"ks={ks}" for ks in range(1, len(C.KEYS))],
            [
                [f"kb={kb}"]
                + [
                    f"{next(r['sharpe'] for k2, k3, _l, r in vote_rows if k2 == kb and k3 == ks):+.3f} / "
                    f"{next(r['verdict'] for k2, k3, _l, r in vote_rows if k2 == kb and k3 == ks)}"
                    for ks in range(1, len(C.KEYS))
                ]
                for kb in range(1, len(C.KEYS))
            ],
        ),
        "",
        "## 3. 单因子与组合策略前三",
        "",
        "### 单因子前三（single 对照族，按全样本夏普排序，仅作展示对照；锚定仍固定为 MACD）",
        "",
        C.md_table(
            ["排名", "指标", "全样本夏普", "训练Δ", "OOS Δ", "暴露", "闸1（相对锚定）"],
            [
                [
                    i + 1,
                    x["label"],
                    f"{x['sharpe']:+.3f}",
                    fmt_win(x, "train"),
                    fmt_win(x, "oos"),
                    f"{x['exposure']:.1%}",
                    x["verdict"],
                ]
                for i, x in enumerate(single_top3)
            ],
        ),
        "",
        "> 本步 single 族以固定锚定 MACD 为基准判定，仅 MACD 记“基准”，其余单指标均判不通过；"
        "全样本夏普前三仅作展示，不参与选优。",
        "",
        "### 组合策略前三（前两名按训练段 Top 20 去重排序，第 3 名按用户指定）",
        "",
        C.md_table(
            [
                "排名",
                "配置",
                "族",
                "训练Δ",
                "OOS Δ",
                "全样本夏普",
                "ΔSharpe",
                "三段差",
                "MDD差",
                "暴露",
                "闸1(全样本)",
                "留出验收",
                "入选",
            ],
            [
                [
                    i + 1,
                    x["label"],
                    x["family"],
                    fmt_win(x, "train"),
                    fmt_win(x, "oos"),
                    f"{x['sharpe']:+.3f}",
                    f"{x['d_sharpe']:+.3f}",
                    "/".join(f"{v:+.2f}" for v in x["d_seg"]),
                    f"{x['d_mdd'] * 100:+.1f}pp",
                    f"{x['exposure']:.1%}",
                    x["verdict"],
                    fmt_tag(x, "oos"),
                    "✓" if x.get("accepted") else "",
                ]
                for i, x in enumerate(combo_top3)
            ],
        ),
        "",
        "> 去重说明：`[vote:3]` 与 `[hyst:0.75/0.5]` 两种写法在所有指标上数值完全一致，"
        "属同一策略，前两名按等价签名去重；**第 3 名为 2026-12-29 用户指定替换**"
        "（原第 3 名 `VOL+MACD+BOLL+RSI[vote:3]×MACD+RSI[min->xs10]@0.35` 仍在 §1 Top 20 中）。"
        f"指定配置 `{_COMBO_TOP3_OVERRIDE}`（闸1 {combo_top3[2]['verdict']}，"
        f"留出验收 {fmt_tag(combo_top3[2], 'oos')}，留出暴露 "
        f"{combo_top3[2]['oos']['exposure']:.1%} "
        f"{'<' if combo_top3[2]['oos']['exposure'] < EXPO_FLOOR else '≥'} {EXPO_FLOOR:.0%}），"
        "仅按指定列入展示，不改变 §1 / §5 的筛选与结论。",
        "",
        "## 4. 过拟合防线：多重比较分布与样本外",
        "",
        f"- 搜索配置 {result['multiplicity']['n']} 个：全样本 ΔSharpe 中位 "
        f"{result['multiplicity']['median_d_sharpe']:+.3f} / P90 {result['multiplicity']['p90']:+.3f} / "
        f"P95 {result['multiplicity']['p95']:+.3f} / 最大 {result['multiplicity']['max']:+.3f}；"
        f"训练段 ΔSharpe 中位 {result['multiplicity']['train_median_d_sharpe']:+.3f} / "
        f"P95 {result['multiplicity']['train_p95']:+.3f}；"
        f"OOS ΔSharpe 中位 {result['multiplicity']['oos_median_d_sharpe']:+.3f} / "
        f"P95 {result['multiplicity']['oos_p95']:+.3f}。",
        f"- 超越锚定 {result['multiplicity']['beat_anchor']} 个，通过闸1（全样本）"
        f"{result['multiplicity']['n_pass']} 个（{result['multiplicity']['pass_rate']:.1%}），"
        f"其中留出段同样胜出锚定 {result['multiplicity']['n_pass_oos_win']} 个；"
        f"**三闸（闸1+闸2+闸3）+ 留出验收全过（accepted）{result['multiplicity']['n_accepted']} 个**。"
        "Top 20 每行附配置池经验分位 p 值（全样本 / 训练段，见 JSON `emp_p_full` / `emp_p_train`）"
        "与闸2 三段名次、闸3 年均调仓次数，用于衡量多重比较下该 ΔSharpe 的稀有程度。",
        f"- **净值层分仓对照**：六策略等权分仓夏普 {sleeve_row['sharpe']:+.3f}"
        f"（闸1 {sleeve_row['verdict']}、留出 Δ {fmt_win(sleeve_row, 'oos')}），"
        f"前三分仓（按训练段选、含样本内偏差，仅作参考）{sleeve_top3_row['sharpe']:+.3f}。",
        f"- 训练段排序仅使用前 70% 信息，后 30% 留出段与三闸只用于验收；"
        f"Top 20 先过滤平均暴露 < {EXPO_FLOOR:.0%}（§6 下限，排除低仓位货基伪影），"
        "入选配置仍需第 4 步置换 / 随机基线 / 邻域 / 逐年滚动 / 锁仓天数复核，不作为上线依据。",
        "",
        "## 5. 结论与下一步",
        "",
    ]
    if acc_combos:
        L.append(
            f"- 训练段 Top 20 中**三闸 + 留出验收全过（doc/_strategy_rule.md §8/§9）**的非对照配置 "
            f"{len(acc_combos)} 个："
            + "、".join(f"`{x['label']}`" for x in acc_combos)
            + "；进入第 4 步过置换检验、同 k 随机子集基线、参数邻域、逐年滚动与锁仓天数敏感性复核。"
        )
    else:
        L.append(
            "- 训练段 Top 20 中**无同时通过三闸（§8）与留出验收（§9）的非对照配置**（accepted = 0）；"
            "第 4 步无复核对象。"
        )
    L += [
        f"- 全配置池三闸拆解（N={n_cand}）：闸1 通过 {sum(x['gate1'] for x in pool_c)}、"
        f"闸2 通过 {sum(x['gate2'] for x in pool_c)}、闸3 通过 "
        f"{sum(bool(x['gate3']) for x in pool_c)}；三闸全过 "
        f"{sum(bool(x['gate1'] and x['gate2'] and x['gate3']) for x in pool_c)}；"
        "通过数最少的是 "
        + min(
            (
                ("闸1（有效性）", sum(x["gate1"] for x in pool_c)),
                ("闸2（一致性）", sum(x["gate2"] for x in pool_c)),
                ("闸3（年均调仓 <50 次/年）", sum(bool(x["gate3"]) for x in pool_c)),
            ),
            key=lambda t: t[1],
        )[0]
        + "。",
        "- 锚定固定为 MACD、选择段与验收段分离后，全样本夏普排序不再参与选优，"
        "准入改按 doc/_strategy_rule.md §8 三闸（有效性/一致性/调仓）+ §9 留出验收判定。",
        "- 按 AGENTS.md §9 / §11，本研究不进每日操作报告 / 调度，不改任何生产参数；"
        "单因子是否可上线仍以 v11~v16 各自生产口径的稳健性为准。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print(
        "总配置",
        len(cands),
        "闸1通过",
        len(pass_all),
        "三闸+留出",
        len(accepted_all),
        "留出胜出",
        len(oos_win),
    )
    for f in FAMILIES:
        fs = fam_summary[f]
        print(
            f"  {f:9s} n={fs['n']:4d} pass={fs['n_pass']:4d} acc={fs['n_accepted']:4d} "
            f"best={fs['best']} sharpe={fs['best_sharpe']:+.3f} {fs['best_verdict']}"
        )


if __name__ == "__main__":
    main()
