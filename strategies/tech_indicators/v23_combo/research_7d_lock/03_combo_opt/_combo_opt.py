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

核心机制（2026-12-30 用户口径，去重由 04 前置到本步）：
  03 步不再直接选前三，也不按族取前 1/3：单指标全选（6 个），组合策略先筛
  §8 三闸 + §9 留出验收通过（accepted），再过二段质量过滤（排除「训练段好、留出段差」：
  训练段 ΔSharpe > 0 且留出段 ΔSharpe > 0 且 ≥ 0.5 × 训练段 ΔSharpe），
  再按「权重矩阵精确去重（目标仓位矩阵 w 逐元素相同
  视为同一策略）+ 规范化机制 key（去 @λ / 宽度闸档位 gate2|3 / xs_k / hyst 阈值；两信号
  hyst:0.75/0.5 ≡ min）」去重得到核心机制（同机制保留训练段 ΔSharpe 最高者，并列优先非 hyst）。
  04 步只对这批核心机制做核心三证（置换 / 全搜索 P95 / 邻域）+ §11 全样本对账 + PBO 复核并选前三。
  务实口径：训练段 ΔSharpe 用于排序，全样本三闸与留出验收用于 accepted 筛选
  （留出信息已进入筛选，不再视为独立留出验收）。
  前 70% 训练段排序不变（先过滤平均暴露 ≥ AGENTS.md §11 的 13%，按训练段 ΔSharpe 降序；
  跨层集成族组件沿用首轮 ENS_EXPO_FLOOR=20% 冻结网格），
  候选须通过全样本三闸（闸1 有效性路径 A/B + 闸2 三段名次一致性 + 闸3 年均调仓 <50 次/年）
  且后 30% OOS 留出验收通过（accepted）；其余步骤 01/02/05/06 同步 AGENTS.md §11（2026-12-30 对齐 doc §8 闸1）。
  全配置 ΔSharpe 多重比较分布（中位 / P90 / P95 / 超越锚定比例 + 经验分位 p 值）。

产物（相对本文件）：_combo_opt.md · _combo_opt.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/03_combo_opt/_combo_opt.py
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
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
# 03 步准入（§8 三闸 + §9 留出）暴露下限：统一采用 AGENTS.md §11 的 13%（与 01/02/05/06 一致；本池未触发弱势豁免）
EXPO_FLOOR = TG.EXPO_NORMAL
# 跨层集成族组件预筛：沿用首轮冻结的 20% 搜索网格，不受 §11 暴露下限 13% 改动影响
ENS_EXPO_FLOOR = 0.20
# 二段质量过滤（2026-12-30 用户口径）：排除「训练段好、留出段差」的配置 ——
# 训练段 ΔSharpe > 0、留出段 ΔSharpe > 0，且留出段 ΔSharpe ≥ 50% × 训练段 ΔSharpe。
QUAL_TRAIN_MIN = 0.0
QUAL_HOLDOUT_MIN = 0.0
QUAL_HOLDOUT_RATIO = 0.5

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
    """doc §8 三闸（闸1 有效性 + 闸2 一致性 + 闸3 调仓）+ §9 留出验收全过。

    闸2 在全部候选生成后回写，因此调用方须传入已包含 gate2 字段的完整配置 dict；
    对照组（single/sleeve/blend）不参与三闸准入，一律返回 False。
    """
    return bool(
        not is_anchor
        and full_g.get("gate1")
        and full_g.get("gate2")
        and full_g.get("gate3")
        and oos is not None
        and oos.get("pass")
    )


def holdout_quality(x):
    """二段质量过滤：训练段与留出段均跑赢锚定，且留出段 ΔSharpe ≥ 50% × 训练段。

    2026-12-30 用户口径：排除「训练段好、留出段差」的配置。
    """
    tr = x["train"]["d_sharpe"] if x.get("train") is not None else float("-inf")
    oo = x["oos"]["d_sharpe"] if x.get("oos") else float("-inf")
    return bool(
        tr > QUAL_TRAIN_MIN
        and oo > QUAL_HOLDOUT_MIN
        and oo >= QUAL_HOLDOUT_RATIO * tr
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


def build_from_label(
    label,
    panel,
    mom_win=None,
    xs_k=None,
    lam=None,
    gate_mode=None,
    agg_mode=None,
    hyst=None,
    vote=None,
):
    """按配置标签重建目标仓位矩阵 (D,C)（支持邻域参数替换）；04/05/06 步共用。"""
    global MOM_WIN
    if label in panel["sig"]:
        return panel["sig"][label]
    if "×" in label:
        left, right = label.split("×")
        lam_s = right.rsplit("@", 1)[1]
        l_use = float(lam_s) if lam is None else lam
        return (1.0 - l_use) * build_from_label(
            left,
            panel,
            mom_win=mom_win,
            xs_k=xs_k,
            gate_mode=gate_mode,
            agg_mode=agg_mode,
            hyst=hyst,
            vote=vote,
        ) + l_use * build_from_label(
            right,
            panel,
            mom_win=mom_win,
            xs_k=xs_k,
            gate_mode=gate_mode,
            agg_mode=agg_mode,
            hyst=hyst,
            vote=vote,
        )
    if "->xs" in label:
        head, k_s = label.rsplit("->xs", 1)
        k = int(k_s.split("]")[0]) if xs_k is None else xs_k
        sub_s, base = head.split("[")
        sub = sub_s.split("+")
        w0 = agg_signal(panel["sig"], sub, agg_mode or base)
        old = MOM_WIN
        if mom_win is not None:
            MOM_WIN = mom_win
        try:
            return xs_mom(w0, panel, k)
        finally:
            MOM_WIN = old
    if "[pow2]" in label:
        sub = label.split("[")[0].split("+")
        return agg_signal(panel["sig"], sub, agg_mode or "pow2")
    if "[vote:" in label:
        sub = label.split("[")[0].split("+")
        ps = label.split("[vote:")[1].split("]")[0].split("/")
        if len(ps) == 1:  # 仓位聚合 vote_k（>=k 票即满仓）
            p = int(ps[0]) if vote is None else int(vote)
            return agg_signal(panel["sig"], sub, "vote", p)
        kb, ks = (int(ps[0]), int(ps[1]))
        if vote is not None:
            kb, ks = int(vote[0]), int(vote[1])
        return vote_signal(panel["sig"], sub, kb, ks)
    if "[hyst:" in label:
        sub = label.split("[")[0].split("+")
        ps = label.split("[hyst:")[1].split("]")[0].split("/")
        hp = tuple(hyst) if hyst is not None else (float(ps[0]), float(ps[1]))
        return agg_signal(panel["sig"], sub, "hyst", hp)
    if "[mean->gate" in label or "[min->gate" in label:
        head, mode = label.split("->")
        sub = head.split("[")[0].split("+")
        base = head.split("[")[1]
        return breadth_gate(
            agg_signal(panel["sig"], sub, agg_mode or base),
            panel,
            gate_mode or mode.split("]")[0],
        )
    m = re.match(r"^(.+)\[(mean|min|max|pow05|pow2)\]$", label)
    if m:
        sub = m.group(1).split("+")
        return agg_signal(panel["sig"], sub, agg_mode or m.group(2))
    raise ValueError(f"无法重建配置: {label}")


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
    sleeve_row["accepted"] = False  # 对照组不参与三闸准入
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
    sleeve_top3_row["accepted"] = False  # 对照组不参与三闸准入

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
                if x[2]["exposure"] >= ENS_EXPO_FLOOR and x[2]["train"] is not None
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
    # 排序口径不变：先过滤平均暴露 < EXPO_FLOOR（AGENTS.md §11 下限），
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

    # 核心机制去重（2026-12-30 用户口径，从 04 前置到 03）：
    # 组合层先筛 §8 三闸 + §9 留出验收通过（accepted），再按
    # ① 权重矩阵精确去重（目标仓位矩阵 w 逐元素相同视为同一策略）；
    # ② 规范化机制 key（去 @λ / 宽度闸档位 gate2|3 / xs_k / hyst 阈值；两信号 hyst:0.75/0.5≡min）；
    # 同 key 保留训练段 ΔSharpe 最高者（并列优先非 hyst 标签），得到核心机制；
    # 不再按族取前 1/3；03 步只出核心机制，04 步只做核心三证与 PBO 复核。
    def _mech_key(label):
        s = label.split("@")[0]
        s = re.sub(r"->gate[23]", "->gate", s)
        s = re.sub(r"->xs\d+", "->xs", s)

        def _rep(m):
            head, param = m.group(1), m.group(2)
            if len(head.split("+")) == 2 and param == "hyst:0.75/0.5":
                return head + "[min]"
            if param.startswith("hyst:"):
                return head + "[hyst]"
            return m.group(0)

        return re.sub(r"([A-Za-z0-9+]+)\[(hyst:[0-9.]+/[0-9.]+)\]", _rep, s)

    def _w_key(label):
        w = build_from_label(label, panel)
        return hashlib.md5(np.round(w, 6).astype(np.float32).tobytes()).hexdigest()

    def _pref(x):
        return (
            -(x["train"]["d_sharpe"] if x["train"] is not None else -1e9),
            -(x["oos"]["d_sharpe"] if x["oos"] else -1e9),
            -x["sharpe"],
            "hyst:" in x["label"],
            x["label"],
        )

    single_all = [x for x in cands if x["family"] == "single"]
    combo_all = [x for x in cands if x["family"] not in ("single", "sleeve")]
    NON_CTRL_FAMILIES = ("agg", "vote", "gate", "xs", "ensemble", "blend")
    accepted_combo_raw = [
        x
        for x in combo_all
        if x.get("accepted") and x["family"] in NON_CTRL_FAMILIES
    ]
    # 二段质量过滤（2026-12-30 用户口径）：排除训练段好、留出段差的配置
    accepted_combo = [x for x in accepted_combo_raw if holdout_quality(x)]
    quality_dropped = [x for x in accepted_combo_raw if not holdout_quality(x)]
    w_groups = {}
    for x in sorted(accepted_combo, key=_pref):
        w_groups.setdefault(_w_key(x["label"]), []).append(x)
    mech_groups = {}
    for wg in w_groups.values():
        mech_groups.setdefault(_mech_key(wg[0]["label"]), []).append(wg)
    core_rows, cores, core_merged = [], [], []
    for k, wlist in sorted(mech_groups.items(), key=lambda kv: _pref(kv[1][0][0])):
        rep = wlist[0][0]
        merged = [r["label"] for g in wlist for r in g if r["label"] != rep["label"]]
        core_rows.append(rep)
        cores.append(rep["label"])
        if merged:
            core_merged.append({"kept": rep["label"], "key": k, "merged": merged})
    fam_pool_stat = {}
    for f in NON_CTRL_FAMILIES:
        facc = [x for x in accepted_combo_raw if x["family"] == f]
        fqua = [x for x in accepted_combo if x["family"] == f]
        fcore = [x for x in core_rows if x["family"] == f]
        fam_pool_stat[f] = {
            "n_all": sum(x["family"] == f for x in combo_all),
            "n_accepted": len(facc),
            "n_quality": len(fqua),
            "n_core": len(fcore),
            "best_core": fcore[0]["label"] if fcore else None,
        }
    n_pool = len(cores)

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
        "candidate_pool": {
            "rule": "单指标全选 + 组合层先筛 §8 三闸 + §9 留出验收通过（accepted），再过二段质量过滤（训练段 ΔSharpe > 0 且留出段 ΔSharpe > 0 且 ≥0.5×训练段 ΔSharpe，排除训练段好/留出段差），再按权重矩阵精确去重 + 规范化机制 key（去 @λ / ->gate2|3 / ->xsN / hyst 阈值；两信号 hyst:0.75/0.5≡min）去重得到核心机制（同机制保留训练段 ΔSharpe 最高者，并列优先非 hyst）；不再按族取前 1/3；04 步只做核心三证与 PBO 复核",
            "single_all": [x["label"] for x in single_all],
            "combo_all_n": len(combo_all),
            "combo_accepted_n": len(accepted_combo_raw),
            "combo_quality_rule": (
                f"训练段 ΔSharpe > {QUAL_TRAIN_MIN:g} 且 留出段 ΔSharpe > {QUAL_HOLDOUT_MIN:g} "
                f"且 留出段 ΔSharpe ≥ {QUAL_HOLDOUT_RATIO:g} × 训练段 ΔSharpe"
            ),
            "combo_quality_n": len(accepted_combo),
            "combo_quality_dropped_n": len(quality_dropped),
            "combo_quality_dropped": [x["label"] for x in quality_dropped],
            "combo_pool_n": n_pool,
            "family_pool_stat": fam_pool_stat,
            "core_mechanisms": cores,
            "dedup": {
                "passed_n": len(accepted_combo),
                "accepted_n": len(accepted_combo_raw),
                "quality_n": len(accepted_combo),
                "unique_w_n": len(w_groups),
                "cores_n": len(cores),
                "merged": core_merged,
            },
        },
        "cands": cands,
    }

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
    C.dump_json(OUT_JSON, result)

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
        "`doc/_strategy_rule.md` §8 三闸 + §9 留出验收**（01/02/05/06 步同步 AGENTS.md §11 2026-12-30 口径）："
        "闸1 有效性（路径 A/B：三段 ΔSharpe 均 > -0.2 且 ≥2 段 >0 / >-0.1、整体 >0 / >-0.1、"
        "MDD 恶化 ≤2pp / 回撤压缩 ≥ 一半）、闸2 一致性（≥2 段进 top_m 且 ≤1 段掉后 1/3，"
        f"按候选池 N={n_cand} 重算）、闸3 年均调仓 <{TG.TPY_MAX} 次/年；"
        f"闸1 暴露下限 {EXPO_FLOOR:.0%}（AGENTS.md §11，与 01/02/05/06 统一；选择段 BH 夏普 {bh['sharpe']:+.3f} > "
        f"{TG.WEAK_BH_SHARPE:.2f}，不触发 §7 弱势豁免）；"
        "闸3 的 tpy = 单个标的锁仓后执行仓位发生变化的交易日数按 252 交易日/年折算，"
        "再对 31 只标的取均值（每标的一年内平均调仓次数）。"
        f"前 70% 训练段（{panel['dates'][start]} ~ {panel['dates'][split - 1]}）仍用于排序，"
        f"后 30% 留出段（{panel['dates'][split]} ~ {panel['dates'][-1]}）按 §9 参与验收筛选；"
        "务实口径：训练段 ΔSharpe 用于排序，全样本三闸与留出验收用于 accepted 筛选"
        "（留出信息已进入选择，不再视为独立留出验收）；accepted 之后追加二段质量过滤（2026-12-30 用户口径，"
        f"排除训练段好、留出段差：训练段 ΔSharpe > {QUAL_TRAIN_MIN:g} 且留出段 ΔSharpe > {QUAL_HOLDOUT_MIN:g} "
        f"且 ≥ {QUAL_HOLDOUT_RATIO:g} × 训练段 ΔSharpe）；第 4 步在核心机制候选池（§3）内进一步筛选并复核后再选出前三。",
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
        "（accepted）；带 ✓ 表示三闸 + 留出验收通过，第 4 步从 §3 多样性候选池中筛选并复核。",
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
        "## 3. 核心机制（单指标全选 + 组合层 accepted → 二段质量过滤 → 权重矩阵精确去重 + 规范化机制 key）",
        "",
        "> **2026-12-30 用户口径（去重由 04 前置到本步；同日追加二段质量过滤）**：本步不再直接选前三，也不按族截断前 1/3 —— "
        "单指标**全选 6 个**；组合策略先筛 §8 三闸 + §9 留出验收通过（accepted，全池共 "
        f"{len(accepted_combo_raw)} 个），再过二段质量过滤（训练段 ΔSharpe > {QUAL_TRAIN_MIN:g} "
        f"且留出段 ΔSharpe > {QUAL_HOLDOUT_MIN:g} 且 ≥ {QUAL_HOLDOUT_RATIO:g} × 训练段 ΔSharpe，"
        f"剔除「训练段好、留出段差」{len(quality_dropped)} 个，余 {len(accepted_combo)} 个），再按「权重矩阵精确去重（目标仓位矩阵 w 逐元素相同视为同一策略）"
        "+ 规范化机制 key（去 @λ / 宽度闸档位 gate2|3 / xs_k / hyst 阈值；两信号 hyst:0.75/0.5≡min）」"
        f"去重得到核心机制 **{n_pool} 个**（权重等价 {len(w_groups)} 个、同机制档位合并 "
        f"{len(w_groups) - n_pool} 个；同机制保留训练段 ΔSharpe 最高者，并列优先非 hyst 标签）。"
        "训练段 ΔSharpe 用于排序；全样本三闸与留出验收用于 accepted 定级"
        "（留出信息已进入筛选，不再视为独立留出验收）。"
        "核心三证（置换 / 全搜索 P95 / 邻域）+ §11 全样本对账 + PBO 复核与前三选取交由第 4 步"
        "（见 `../04_causal_verify/_causal_verify.md`）。",
        "",
        "### 单指标全选（6 个，按全样本夏普排序；锚定仍固定为 MACD）",
        "",
        C.md_table(
            [
                "指标",
                "全样本夏普",
                "年化",
                "最大回撤",
                "ΔSharpe",
                "三段差",
                "MDD差",
                "训练Δ",
                "OOS Δ",
                "暴露",
                "闸1（相对锚定）",
                "相对 BH",
            ],
            [
                [
                    x["label"],
                    f"{x['sharpe']:+.3f}",
                    f"{x['ann']:+.1%}",
                    f"{x['mdd']:+.1%}",
                    f"{x['d_sharpe']:+.3f}",
                    "/".join(f"{v:+.2f}" for v in x["d_seg"]),
                    f"{x['d_mdd'] * 100:+.1f}pp",
                    fmt_win(x, "train"),
                    fmt_win(x, "oos"),
                    f"{x['exposure']:.1%}",
                    x["verdict"],
                    x["vs_bh"],
                ]
                for x in sorted(single_all, key=lambda x: -x["sharpe"])
            ],
        ),
        "",
        "### 每机制族 accepted → 二段质量过滤 → 去重后核心机制分布",
        "",
        C.md_table(
            [
                "机制族",
                "全池配置数",
                "族内验收通过数",
                "双段质量通过数",
                "去重后核心机制数",
                "族内训练Δ最高核心机制",
            ],
            [
                [
                    f,
                    fam_pool_stat[f]["n_all"],
                    fam_pool_stat[f]["n_accepted"],
                    fam_pool_stat[f]["n_quality"],
                    fam_pool_stat[f]["n_core"],
                    fam_pool_stat[f]["best_core"] or "—",
                ]
                for f in NON_CTRL_FAMILIES
            ],
        ),
        "",
        f"**二段质量过滤剔除（accepted 内 {len(quality_dropped)} 个配置，规则：训练段 ΔSharpe > 0、"
        "留出段 ΔSharpe > 0 且 ≥ 0.5 × 训练段 ΔSharpe）：**",
        "",
        C.md_table(
            ["配置", "族", "训练Δ", "留出Δ", "留出/训练", "剔除原因"],
            [
                [
                    x["label"],
                    x["family"],
                    f"{x['train']['d_sharpe']:+.3f}",
                    f"{x['oos']['d_sharpe']:+.3f}",
                    (
                        f"{x['oos']['d_sharpe'] / x['train']['d_sharpe']:.2f}"
                        if x["train"]["d_sharpe"] > 0
                        else "—"
                    ),
                    (
                        "训练Δ≤0"
                        if x["train"]["d_sharpe"] <= QUAL_TRAIN_MIN
                        else (
                            "留出Δ≤0"
                            if x["oos"]["d_sharpe"] <= QUAL_HOLDOUT_MIN
                            else f"留出Δ<{QUAL_HOLDOUT_RATIO:g}×训练Δ"
                        )
                    ),
                ]
                for x in sorted(
                    quality_dropped,
                    key=lambda x: (x["family"], -x["train"]["d_sharpe"]),
                )
            ],
        ),
        "",
        "**去重合并明细**（保留代表 ← 被合并的等价/同机制标签）：",
        "",
        C.md_table(
            ["保留代表", "规范化 key", "合并标签"],
            [[m["kept"], m["key"], "、".join(m["merged"])] for m in core_merged],
        ),
        "",
        f"### 核心机制训练段 ΔSharpe Top 20（共 {n_pool} 个）",
        "",
        C.md_table(
            [
                "排名",
                "配置",
                "族",
                "训练Δ",
                "OOS Δ",
                "全样本夏普",
                "年化",
                "最大回撤",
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
                    f"{x['ann']:+.1%}",
                    f"{x['mdd']:+.1%}",
                    f"{x['d_sharpe']:+.3f}",
                    "/".join(f"{v:+.2f}" for v in x["d_seg"]),
                    f"{x['d_mdd'] * 100:+.1f}pp",
                    f"{x['exposure']:.1%}",
                    x["verdict"],
                    fmt_tag(x, "oos"),
                    "✓" if x.get("accepted") else "",
                ]
                for i, x in enumerate(core_rows[:20])
            ],
        ),
        "",
        "> 完整核心机制标签见 `_combo_opt.json` 的 `candidate_pool`（`single_all` / `core_mechanisms` / `dedup`），"
        "逐配置指标见 `cands`；本步不定前三，避免未过三闸/留出验收或未被防线复核的配置直接胜出。",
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
        f"- 务实口径：训练段排序仅使用前 70% 信息，全样本三闸与后 30% 留出段用于 accepted 筛选"
        "（留出信息已进入选择，不再视为独立留出验收）；"
        f"Top 20 先过滤平均暴露 < {EXPO_FLOOR:.0%}（AGENTS.md §11 暴露下限，排除低仓位货基伪影），"
        "入选配置仍需第 4 步置换 / 全搜索 P95 / 邻域复核，不作为上线依据。",
        "",
        "## 5. 结论与下一步",
        "",
    ]
    L.append(
        f"- 核心机制：单指标全选 {len(single_all)} 个 + 组合层 accepted（{len(accepted_combo_raw)} 个）"
        f"经二段质量过滤（训练段 Δ>0、留出段 Δ>0 且留出 ≥{QUAL_HOLDOUT_RATIO:g}×训练，余 {len(accepted_combo)} 个）"
        f"、权重矩阵精确去重（{len(w_groups)} 个）→ 规范化机制 key（{n_pool} 个）；"
        f"全池 {len(combo_all)} 个配置中三闸 + 留出验收全过 {len(accepted_all)} 个（按族分布见 §3）；"
        "交由第 4 步做置换检验、全搜索 P95、参数邻域、PBO 复核，"
        "按核心三证通过数 + 训练段 ΔSharpe 排序选出组合前三，并选出单指标前三。"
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
