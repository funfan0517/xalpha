#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 流程第 3 步：六单指标策略的组合层机制搜索。

参照 `strategies/dividend/v14_combo/research/04_combo_opt/_combo_opt.py` 的结构：
先定型机制网格与判据，再穷举，避免按结果反推阈值。全部评估沿用第 1 步冻结口径，
以第 2 步锚定（全样本组合夏普最高的单指标策略）为 §11 参照基准。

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

过拟合防线（内置）：
  同平均仓位恒定基准（择时差，分离「真实择时」与「降仓位」）、
  全配置 ΔSharpe 多重比较分布（中位 / P90 / P95 / 超越最强单指标比例）、
  70/30 前推样本外验证（后 30% 的夏普增量与超额）。

产物（相对本文件）：_combo_opt.md · _combo_opt.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research/03_combo_opt/_combo_opt.py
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

import _combo_common as C  # noqa: E402

OUT_MD = os.path.join(_HERE, "_combo_opt.md")
OUT_JSON = os.path.join(_HERE, "_combo_opt.json")
GATE_FILE = os.path.join(_RES, "01_signal_gate", "_signal_gate.json")
SINGLE_FILE = os.path.join(_RES, "02_single_table", "_single_table.json")

HYST_GRID = ((0.50, 0.25), (0.67, 0.33), (0.75, 0.50))
GATE_MODES = ("gate2", "gate3")
XS_KS = (5, 10, 15)
LAMBDAS = (0.20, 0.35, 0.50, 0.65, 0.80)
MOM_WIN = 20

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


def evaluate(
    panel, sig_or_ret, anchor, bh, oos_panel, anchor_oos, kind="signal", is_anchor=False
):
    """统一评估：全样本 / §11 相对锚定 / 择时差 / 70-30 样本外。"""
    if kind == "signal":
        s = C.eval_signal(sig_or_ret, panel)
        o = C.eval_signal(sig_or_ret, oos_panel)
    else:
        s = sig_or_ret
        o = None
    tag, dseg, dfull, dmdd = C.verdict(s, anchor)
    if is_anchor:
        tag = "基准"
    timing = dfull - (s["const_sharpe"] - anchor["const_sharpe"])
    oos = None
    if o is not None:
        oos = {
            "sharpe": o["sharpe"],
            "d_sharpe": o["sharpe"] - anchor_oos["sharpe"],
            "exposure": o["exposure"],
            "mdd": o["mdd"],
        }
    return {
        "sharpe": s["sharpe"],
        "ann": s["ann"],
        "mdd": s["mdd"],
        "vol": s["vol"],
        "exposure": s["exposure"],
        "turnover": s["turnover"],
        "seg": s["seg"],
        "const_sharpe": s["const_sharpe"],
        "d_sharpe": dfull,
        "d_mdd": dmdd,
        "d_seg": dseg,
        "timing": timing,
        "vs_bh": C.verdict(s, bh)[0],
        "verdict": tag,
        "oos": oos,
    }


def main():
    panel = C.load_panel()
    gate = json.load(open(GATE_FILE, encoding="utf-8"))
    anchor = gate["frozen"]["anchor"]
    start = panel["W"] + 1
    split = int(start + (panel["D"] - start) * C.WF_TRAIN)
    oos_panel = C.slice_panel(panel, split, panel["D"])
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)

    anchor_s = C.eval_signal(panel["sig"][anchor], panel)
    anchor_oos = C.eval_signal(panel["sig"][anchor], oos_panel)
    singles = {
        k: evaluate(
            panel,
            panel["sig"][k],
            anchor_s,
            bh,
            oos_panel,
            anchor_oos,
            is_anchor=(k == anchor),
        )
        for k in C.KEYS
    }
    sleeve_eq = sleeve_returns(panel, C.KEYS)
    sleeve_row = evaluate(
        panel, sleeve_eq, anchor_s, bh, oos_panel, anchor_oos, kind="ret"
    )
    sleeve_oos = sleeve_returns(oos_panel, C.KEYS)
    sleeve_row["oos"] = {
        "sharpe": sleeve_oos["sharpe"],
        "d_sharpe": sleeve_oos["sharpe"] - anchor_oos["sharpe"],
        "exposure": sleeve_oos["exposure"],
        "mdd": sleeve_oos["mdd"],
    }
    top3 = sorted(C.KEYS, key=lambda k: singles[k]["sharpe"], reverse=True)[:3]
    sleeve_top3 = sleeve_returns(panel, top3)
    sleeve_top3_row = evaluate(
        panel, sleeve_top3, anchor_s, bh, oos_panel, anchor_oos, kind="ret"
    )
    sleeve_top3_oos = sleeve_returns(oos_panel, top3)
    sleeve_top3_row["oos"] = {
        "sharpe": sleeve_top3_oos["sharpe"],
        "d_sharpe": sleeve_top3_oos["sharpe"] - anchor_oos["sharpe"],
        "exposure": sleeve_top3_oos["exposure"],
        "mdd": sleeve_top3_oos["mdd"],
    }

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
            rec = evaluate(panel, w, anchor_s, bh, oos_panel, anchor_oos)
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
            rec = evaluate(panel, w, anchor_s, bh, oos_panel, anchor_oos)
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
                rec = evaluate(panel, w, anchor_s, bh, oos_panel, anchor_oos)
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
                rec = evaluate(panel, w, anchor_s, bh, oos_panel, anchor_oos)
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

    # D. 跨层集成族：A 类前三 × B 类前三 × λ（按全样本夏普排序，先定 λ 网格）
    def top_valid(rows, n=3):
        return sorted(
            [x for x in rows if x[2]["exposure"] >= C.EXPO_FLOOR],
            key=lambda x: x[2]["sharpe"],
            reverse=True,
        )[:n]

    ens_rows = []
    for la, wa, _ra in top_valid(agg_rows):
        for lb, wb, _rb in top_valid(rule_rows):
            for lam in LAMBDAS:
                w = (1.0 - lam) * wa + lam * wb
                label = f"{la}×{lb}@{lam:.2f}"
                rec = evaluate(panel, w, anchor_s, bh, oos_panel, anchor_oos)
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

    # C2. 净值层混合：仓位聚合最优 × 六策略等权分仓
    best_agg_label, best_agg_w, _ = top_valid(agg_rows, 1)[0]
    for lam in LAMBDAS:
        s_agg = C.eval_signal(best_agg_w, panel)
        port_ret = (1.0 - lam) * s_agg["ret"] + lam * sleeve_eq["ret"]
        exposure = (1.0 - lam) * s_agg["exposure"] + lam * sleeve_eq["exposure"]
        ev = C.eval_returns(port_ret, exposure, panel=panel)
        rec = evaluate(panel, ev, anchor_s, bh, oos_panel, anchor_oos, kind="ret")
        o_agg = C.eval_signal(best_agg_w, oos_panel)
        o_ret = (1.0 - lam) * o_agg["ret"] + lam * sleeve_oos["ret"]
        o_exp = (1.0 - lam) * o_agg["exposure"] + lam * sleeve_oos["exposure"]
        o_ev = C.eval_returns(np.concatenate([[0.0], o_ret]), o_exp, panel=oos_panel)
        rec["oos"] = {
            "sharpe": o_ev["sharpe"],
            "d_sharpe": o_ev["sharpe"] - anchor_oos["sharpe"],
            "exposure": o_ev["exposure"],
            "mdd": o_ev["mdd"],
        }
        rec["timing"] = rec["d_sharpe"] - (
            rec["const_sharpe"] - anchor_s["const_sharpe"]
        )
        rec["verdict"] = C.verdict(ev, anchor_s)[0]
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

    # 多重比较分布：所有非对照配置相对锚定的 ΔSharpe
    ds_all = np.array(
        [
            x["d_sharpe"]
            for x in cands
            if x["family"] in ("agg", "vote", "gate", "xs", "ensemble", "blend")
        ]
    )
    pass_all = [
        x
        for x in cands
        if x["family"] in ("agg", "vote", "gate", "xs", "ensemble", "blend")
        and x["verdict"] != "不通过"
    ]
    oos_win = [x for x in pass_all if x["oos"] and x["oos"]["d_sharpe"] > 0]
    top20 = sorted(
        [x for x in cands if x["family"] not in ("single", "sleeve")],
        key=lambda x: (x["verdict"] == "不通过", -x["sharpe"]),
    )[:20]

    fam_summary = {}
    for fam in FAMILIES:
        sub = [x for x in cands if x["family"] == fam]
        best = max(sub, key=lambda x: (x["verdict"] != "不通过", x["sharpe"]))
        fam_summary[fam] = {
            "n": len(sub),
            "n_pass": sum(x["verdict"] in ("路径A通过", "路径B通过") for x in sub),
            "n_oos_win": sum(bool(x["oos"] and x["oos"]["d_sharpe"] > 0) for x in sub),
            "median_d_sharpe": float(np.median([x["d_sharpe"] for x in sub])),
            "best": best["label"],
            "best_sharpe": best["sharpe"],
            "best_verdict": best["verdict"],
            "best_oos": best["oos"],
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
            "beat_anchor": int(np.sum(ds_all > 0)),
            "pass_rate": len(pass_all) / len(ds_all),
        },
        "top20": top20,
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

    def fmt_oos(x):
        o = x.get("oos")
        return "—" if not o else f"{o['d_sharpe']:+.3f}"

    L = [
        "# V23 · 流程第 3 步：六单指标组合层机制搜索",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research/03_combo_opt/_combo_opt.py` · "
        f"数据截至 **{panel['dates'][-1]}** · 锚定 **{anchor}**（夏普 {anchor_s['sharpe']:+.3f}）· "
        f"共 **{len(cands)}** 个配置",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 0. 搜索空间与判据（先定型，后看结果）",
        "",
        "口径完全沿用 `01_signal_gate` 冻结件；所有候选以 **相对锚定** 的 AGENTS.md §11 "
        "路径 A/B 判定（平均暴露 ≥20%），另报：同平均仓位恒定基准择时差、"
        f"70/30 前推样本外（切点 {panel['dates'][split]}）夏普增量。",
        "",
        C.md_table(
            [
                "机制族",
                "配置数",
                "§11 通过数",
                "OOS 胜出数",
                "ΔSharpe 中位",
                "最优配置",
                "最优夏普",
                "最优 §11",
            ],
            [
                [
                    f"{FAMILY_META[f][0]}（{f}）",
                    fam_summary[f]["n"],
                    fam_summary[f]["n_pass"],
                    fam_summary[f]["n_oos_win"],
                    f"{fam_summary[f]['median_d_sharpe']:+.3f}",
                    fam_summary[f]["best"],
                    f"{fam_summary[f]['best_sharpe']:+.3f}",
                    fam_summary[f]["best_verdict"],
                ]
                for f in FAMILIES
            ],
        ),
        "",
        "## 1. 全样本 Top 20（§11 未通过者排后）",
        "",
        C.md_table(
            [
                "#",
                "配置",
                "族",
                "夏普",
                "ΔSharpe",
                "三段差",
                "MDD差",
                "暴露",
                "日换手",
                "择时差",
                "OOS Δ",
                "§11",
            ],
            [
                [
                    i + 1,
                    x["label"],
                    x["family"],
                    f"{x['sharpe']:+.3f}",
                    f"{x['d_sharpe']:+.3f}",
                    "/".join(f"{v:+.2f}" for v in x["d_seg"]),
                    f"{x['d_mdd'] * 100:+.1f}pp",
                    f"{x['exposure']:.1%}",
                    f"{x['turnover']:.1%}",
                    f"{x['timing']:+.3f}",
                    fmt_oos(x),
                    x["verdict"],
                ]
                for i, x in enumerate(top20)
            ],
        ),
        "",
        "## 2. 每机制族最优（含对照组）",
        "",
        C.md_table(
            ["族", "最优配置", "夏普", "三段差", "ΔSharpe", "MDD差", "暴露", "择时差", "OOS Δ", "§11"],
            [
                [
                    f,
                    fam_summary[f]["best"],
                    f"{next(x['sharpe'] for x in cands if x['label'] == fam_summary[f]['best']):+.3f}",
                    "/".join(
                        f"{v:+.2f}"
                        for v in next(
                            x["d_seg"]
                            for x in cands
                            if x["label"] == fam_summary[f]["best"]
                        )
                    ),
                    f"{next(x['d_sharpe'] for x in cands if x['label'] == fam_summary[f]['best']):+.3f}",
                    f"{next(x['d_mdd'] for x in cands if x['label'] == fam_summary[f]['best']) * 100:+.1f}pp",
                    f"{next(x['exposure'] for x in cands if x['label'] == fam_summary[f]['best']):.1%}",
                    f"{next(x['timing'] for x in cands if x['label'] == fam_summary[f]['best']):+.3f}",
                    fmt_oos(
                        next(x for x in cands if x["label"] == fam_summary[f]["best"])
                    ),
                    fam_summary[f]["best_verdict"],
                ]
                for f in FAMILIES
            ],
        ),
        "",
        "### 打分制（投票法）6 指标 5×5 阈值矩阵 — 全样本夏普（§11）",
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
        "## 3. 过拟合防线：多重比较分布与样本外",
        "",
        f"- 搜索配置 {result['multiplicity']['n']} 个：ΔSharpe 中位 "
        f"{result['multiplicity']['median_d_sharpe']:+.3f} / P90 {result['multiplicity']['p90']:+.3f} / "
        f"P95 {result['multiplicity']['p95']:+.3f} / 最大 {result['multiplicity']['max']:+.3f}；"
        f"超越锚定 {result['multiplicity']['beat_anchor']} 个，通过 §11 "
        f"{result['multiplicity']['n_pass']} 个（{result['multiplicity']['pass_rate']:.1%}），"
        f"其中 OOS 同样胜出锚定 {result['multiplicity']['n_pass_oos_win']} 个。",
        f"- **净值层分仓对照**：六策略等权分仓夏普 {sleeve_row['sharpe']:+.3f}"
        f"（§11 {sleeve_row['verdict']}、OOS Δ {sleeve_row['oos']['d_sharpe']:+.3f}），"
        f"前三分仓（含样本内偏差，仅作参考）{sleeve_top3_row['sharpe']:+.3f}。",
        "- 全样本排序含选择偏差；Top 20 仅为第 4 步复核候选池，不作为上线依据。",
        "",
        "## 4. 结论与下一步",
        "",
        f"- 组合层最优（§11 通过且 OOS 胜出者）见 §1，需在 `04_robust_verify` 过"
        "置换检验、同 k 随机子集基线、参数邻域、逐年滚动等防线后方可讨论研究候选地位。",
        "- 按 AGENTS.md §9 / §11，本研究不进每日操作报告 / 调度，不改任何生产参数。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print("总配置", len(cands), "§11通过", len(pass_all), "OOS胜出", len(oos_win))
    for f in FAMILIES:
        fs = fam_summary[f]
        print(
            f"  {f:9s} n={fs['n']:4d} pass={fs['n_pass']:4d} best={fs['best']} "
            f"sharpe={fs['best_sharpe']:+.3f} {fs['best_verdict']}"
        )


if __name__ == "__main__":
    main()
