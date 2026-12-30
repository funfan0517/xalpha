#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 4 步：过拟合防线复核（置换 / 随机配对 / 邻域 / 逐年滚动 / 锁仓天数）。

参照 `strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.py`
的四道防线，对第 3 步**训练段选优、doc/_strategy_rule.md §8 三闸 + §9 留出验收全过（accepted）**的
候选做复核：

  1. 置换检验：对候选的因果信号分量做循环平移（保留自相关、破坏与收益的同步性），
     200 次置换得 ΔSharpe 零分布与单侧 p 值；
  2. 同规模随机基线：同 k=2 子集 × 同机制的全部 15 对枚举，以及 200 组随机
     子集×机制配置的中位 / P95，看候选是否只是多重比较的幸运挑点；
  3. 参数邻域：横截面 top-k ∈ {4,5,6,7,8,10,12,15}、动量窗 ∈ {10,15,20,30,40}、
     集成 λ ∈ {0.20,...,0.80}，查邻域是中位平台还是尖峰；
  4. 逐年滚动前推：按自然年逐年检验（仅用截至上一年末的因果信号与当年的收益，
     相对锚定的 ΔSharpe 胜率、相对同平均仓位恒定基准的择时胜率）；
  5. 锁仓天数敏感性：0 / 3 / 7 / 14 自然日下是否仍通过 §11（主口径 7 日）。

产物（相对本文件）：_causal_verify.md · _causal_verify.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
_OPT = os.path.join(_RES, "03_combo_opt")
for _p in (_HERE, _RES, _V23, _OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _locked_common as C  # noqa: E402
import _combo_opt as CO  # noqa: E402

OUT_MD = os.path.join(_HERE, "_causal_verify.md")
OUT_JSON = os.path.join(_HERE, "_causal_verify.json")
OPT_JSON = os.path.join(_OPT, "_combo_opt.json")
N_PERM = 200
N_RANDOM = 200
XS_K_NEIGH = (4, 5, 6, 7, 8, 10, 12, 15)
MOM_NEIGH = (10, 15, 20, 30, 40)
LAM_NEIGH = CO.LAMBDAS
LOCK_NEIGH = (0, 3, 7, 14)      # 锁仓天数敏感性（主口径 7 自然日）
SEED = 20261228


def wrap_shift(x, shift, axis=0):
    """循环平移信号（保持自相关与仓位分布，破坏与同期收益的对齐）。"""
    return np.roll(x, shift, axis=axis)


def build_from_label(label, panel, mom_win=CO.MOM_WIN, xs_k=None, lam=None):
    """按 03 步的配置标签重建信号矩阵（支持邻域参数替换）。"""
    if "×" in label:
        left, right = label.split("×")
        lam_s = right.rsplit("@", 1)[1]
        l_use = float(lam_s) if lam is None else lam
        return (1.0 - l_use) * build_from_label(
            left, panel, mom_win, xs_k
        ) + l_use * build_from_label(right, panel, mom_win, xs_k)
    if "->xs" in label:
        head, k_s = label.rsplit("->xs", 1)
        k = int(k_s.split("]")[0]) if xs_k is None else xs_k
        sub_s, base = head.split("[")
        sub = sub_s.split("+")
        w0 = CO.agg_signal(panel["sig"], sub, base)
        old = CO.MOM_WIN
        CO.MOM_WIN = mom_win
        try:
            return CO.xs_mom(w0, panel, k)
        finally:
            CO.MOM_WIN = old
    if "[pow2]" in label:
        sub = label.split("[")[0].split("+")
        return CO.agg_signal(panel["sig"], sub, "pow2")
    if "[vote:" in label:
        sub = label.split("[")[0].split("+")
        ps = label.split("[vote:")[1].split("]")[0].split("/")
        if len(ps) == 1:      # 仓位聚合 vote_k（>=k 票即满仓）
            return CO.agg_signal(panel["sig"], sub, "vote", int(ps[0]))
        return CO.vote_signal(panel["sig"], sub, int(ps[0]), int(ps[1]))
    if "[hyst:" in label:
        sub = label.split("[")[0].split("+")
        ps = label.split("[hyst:")[1].split("]")[0].split("/")
        return CO.agg_signal(panel["sig"], sub, "hyst", (float(ps[0]), float(ps[1])))
    if "[mean->gate" in label or "[min->gate" in label:
        head, mode = label.split("->")
        sub = head.split("[")[0].split("+")
        base = head.split("[")[1]
        return CO.breadth_gate(
            CO.agg_signal(panel["sig"], sub, base), panel, mode.split("]")[0]
        )
    m = re.match(r"^(.+)\[(mean|min|max|pow05|pow2)\]$", label)
    if m:
        sub = m.group(1).split("+")
        return CO.agg_signal(panel["sig"], sub, m.group(2))
    raise ValueError(f"无法重建配置: {label}")


def eval_label(
    label, panel, anchor, bh, mom_win=CO.MOM_WIN, xs_k=None, lam=None, min_hold=None
):
    w = build_from_label(label, panel, mom_win=mom_win, xs_k=xs_k, lam=lam)
    s = C.eval_signal(w, panel, min_hold=min_hold)
    tag, dseg, dfull, dmdd = C.verdict(s, anchor)
    return {
        "sharpe": s["sharpe"],
        "d_sharpe": dfull,
        "d_seg": dseg,
        "mdd": s["mdd"],
        "d_mdd": dmdd,
        "exposure": s["exposure"],
        "turnover": s["turnover"],
        "timing": dfull - (s["const_sharpe"] - anchor["const_sharpe"]),
        "verdict": tag,
        "w": w,
    }


def perm_test(label, panel, anchor, bh, rng):
    """循环平移候选中的一个因果分量（xs5 平移动量排序，ensemble 平移第一分量）。"""
    base_label = label.split("×")[0] if "×" in label else label
    sub = base_label.split("[")[0].split("+")
    main_key = sub[0]
    shifts = rng.integers(20, panel["D"] - 20, size=N_PERM)
    null = []
    for sh in shifts:
        sig2 = dict(panel["sig"])
        sig2[main_key] = wrap_shift(panel["sig"][main_key], int(sh))
        p2 = dict(panel, sig=sig2)
        try:
            w = build_from_label(label, p2)
        except ValueError:
            w = build_from_label(label, panel)
            w = wrap_shift(w, int(sh))
        s = C.eval_signal(w, panel)
        null.append(s["sharpe"] - anchor["sharpe"])
    obs = eval_label(label, panel, anchor, bh)["d_sharpe"]
    null = np.asarray(null)
    p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    return {
        "obs": obs,
        "p": p,
        "z": float((obs - null.mean()) / (null.std() + 1e-12)),
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "shifted_component": main_key,
        "n": N_PERM,
    }


def random_pair_baseline(panel, anchor, bh, rng):
    """同 k=2 子集全枚举（15 对）× 同机制，及 200 组随机子集×机制配置。"""
    import itertools

    pairs = []
    for a, b in itertools.combinations(C.KEYS, 2):
        for mode in ("mean", "min", "max", "pow05", "pow2"):
            w = CO.agg_signal(panel["sig"], [a, b], mode)
            s = C.eval_signal(w, panel)
            pairs.append(
                {
                    "label": f"{a}+{b}[{mode}]",
                    "sharpe": s["sharpe"],
                    "d_sharpe": s["sharpe"] - anchor["sharpe"],
                    "exposure": s["exposure"],
                    "verdict": C.verdict(s, anchor)[0],
                }
            )
    # 随机机制族：2~4 子集 × 机制 × xs5/10/15
    modes = [
        "mean",
        "min",
        "max",
        "pow05",
        "pow2",
        ("hyst", (0.50, 0.25)),
        ("hyst", (0.67, 0.33)),
        ("hyst", (0.75, 0.50)),
    ]
    rand = []
    for _ in range(N_RANDOM):
        k = int(rng.integers(2, 5))
        sub = list(rng.choice(C.KEYS, size=k, replace=False))
        m = modes[int(rng.integers(0, len(modes)))]
        mode, param = m if isinstance(m, tuple) else (m, None)
        w0 = CO.agg_signal(panel["sig"], sub, mode, param)
        kxs = int(rng.choice([5, 10, 15]))
        w = CO.xs_mom(w0, panel, kxs)
        s = C.eval_signal(w, panel)
        rand.append(
            {
                "label": f"{'+'.join(sub)}[{mode}->xs{kxs}]",
                "sharpe": s["sharpe"],
                "d_sharpe": s["sharpe"] - anchor["sharpe"],
                "exposure": s["exposure"],
                "verdict": C.verdict(s, anchor)[0],
            }
        )
    vals = np.array([x["d_sharpe"] for x in rand])
    return {
        "pairs": pairs,
        "n_pairs": len(pairs),
        "random": rand,
        "random_median": float(np.median(vals)),
        "random_p95": float(np.percentile(vals, 95)),
        "random_pass": sum(x["verdict"] in ("路径A通过", "路径B通过") for x in rand),
    }


def neighborhood(label, panel, anchor, bh):
    """横截面 k / 动量窗 / 集成 λ 邻域稳健性（仅检验该配置实际使用的参数）。"""
    out = {"xs_k": [], "mom_win": [], "lam": []}
    if "->xs" in label:
        for k in XS_K_NEIGH:
            out["xs_k"].append(
                {
                    "k": k,
                    **{
                        kk: vv
                        for kk, vv in eval_label(label, panel, anchor, bh, xs_k=k).items()
                        if kk != "w"
                    },
                }
            )
        for win in MOM_NEIGH:
            out["mom_win"].append(
                {
                    "win": win,
                    **{
                        kk: vv
                        for kk, vv in eval_label(
                            label, panel, anchor, bh, mom_win=win
                        ).items()
                        if kk != "w"
                    },
                }
            )
    if "×" in label:
        for lam in LAM_NEIGH:
            out["lam"].append(
                {
                    "lam": lam,
                    **{
                        kk: vv
                        for kk, vv in eval_label(
                            label, panel, anchor, bh, lam=lam
                        ).items()
                        if kk != "w"
                    },
                }
            )
    return out


def rolling_year(label, panel, anchor, bh, base_label):
    """逐年扩展窗测试块：训练截至上一年、测试当年（机制无拟合参数，检验时间稳定性）。"""
    import pandas as pd

    dates = pd.DatetimeIndex(panel["dates"])
    years = sorted(set(dates.year))
    w = build_from_label(label, panel)
    out = []
    for y in years[2:]:
        te = np.flatnonzero(dates.year == y)
        if len(te) < 60:
            continue
        # 每年独立测试窗：信号已是全历史因果计算，测试窗只取当年的收益（无前视）
        te_panel = C.slice_panel(panel, int(te[0]), int(te[-1]) + 1)
        s = C.eval_signal(w, te_panel)
        b = C.eval_signal(panel["sig"][anchor], te_panel)
        _, _, dfull, dmdd = C.verdict(s, b)
        timing = dfull - (s["const_sharpe"] - b["const_sharpe"])
        out.append(
            {
                "year": int(y),
                "n": int(len(te)),
                "sharpe": s["sharpe"],
                "anchor_sharpe": b["sharpe"],
                "d_sharpe": dfull,
                "d_mdd": dmdd,
                "exposure": s["exposure"],
                "timing": timing,
            }
        )
    return out


def main():
    opt = json.load(open(OPT_JSON, encoding="utf-8"))
    panel = C.load_panel()
    anchor = opt["anchor"]
    anchor_s = C.eval_signal(panel["sig"][anchor], panel)
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    rng = np.random.default_rng(SEED)

    # 第 3 步短名单（训练段选优 Top 20）中，通过三闸 + 留出验收的
    # 信号层配置；净值层混合 / 分仓（blend / sleeve）无法还原为 (D,C) 目标仓位，排除
    passed = [
        x
        for x in opt["top20"]
        if x.get("accepted") and x["family"] not in ("sleeve", "blend")
    ]
    # 去重到核心机制（同一族的 λ 变体只保留最优与最差两端，避免重复统计）
    cores = []
    seen = set()
    for x in passed:
        key = x["label"].split("@")[0] if "×" in x["label"] else x["label"]
        if key not in seen:
            seen.add(key)
            cores.append(x["label"])
    if not cores:
        result = {
            "anchor": anchor,
            "seed": SEED,
            "n_perm": N_PERM,
            "n_random": N_RANDOM,
            "passed_candidates": [],
            "cores": [],
            "core": {},
            "random_baseline": None,
        }
        C.dump_json(OUT_JSON, result)
        L = [
            "# V23 · 流程第 4 步：过拟合防线复核",
            "",
            f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py` · "
            f"锚定 **{anchor}** · 第 3 步三闸 + 留出通过 0 个配置",
            "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
            "",
            "## 复核结论",
            "",
            f"- 第 3 步 {opt.get('total_configs', '')} 个配置经训练段选优、"
            f"无同时通过 doc/_strategy_rule.md §8 三闸与 §9 留出验收的非对照配置（锚定 `{anchor}`），"
            "无核心机制可进入置换 / 随机基线 / 邻域 / 逐年滚动 / 锁仓天数复核。",
            f"- 详见 `../03_combo_opt/_combo_opt.md`；锚定组合夏普 "
            f"{anchor_s['sharpe']:+.3f}、暴露 {anchor_s['exposure']:.1%}。",
            "",
            "> 研究产物，模拟结果，非投资建议。",
        ]
        C.write_text(OUT_MD, L)
        print(f"第 3 步无三闸 + 留出通过候选（锚定 {anchor}），04 复核为空")
        return

    core_res = {}
    for label in cores:
        ev = eval_label(label, panel, anchor_s, bh)
        perm = perm_test(label, panel, anchor_s, bh, rng)
        neigh = neighborhood(label, panel, anchor_s, bh)
        roll = rolling_year(label, panel, anchor, bh, label)
        lock_neigh = {
            f"{d}日": {
                kk: vv
                for kk, vv in eval_label(label, panel, anchor_s, bh, min_hold=d).items()
                if kk != "w"
            }
            for d in LOCK_NEIGH
        }
        core_res[label] = {
            "full": {kk: vv for kk, vv in ev.items() if kk != "w"},
            "perm": perm,
            "neighborhood": neigh,
            "rolling": roll,
            "lock": lock_neigh,
        }
    rand = random_pair_baseline(panel, anchor_s, bh, rng)
    best = cores[0]
    br = core_res[best]
    rvals = np.array([x["d_sharpe"] for x in rand["random"]])
    beat_random = float(np.mean(rvals < br["full"]["d_sharpe"]))

    result = {
        "anchor": anchor,
        "seed": SEED,
        "n_perm": N_PERM,
        "n_random": N_RANDOM,
        "passed_candidates": [x["label"] for x in passed],
        "cores": cores,
        "core": core_res,
        "random_baseline": {
            "n_pairs": rand["n_pairs"],
            "pairs": rand["pairs"],
            "random_median": rand["random_median"],
            "random_p95": rand["random_p95"],
            "random_pass": rand["random_pass"],
            "n_random": len(rand["random"]),
            "best_beat_random": beat_random,
            "best_d_sharpe": br["full"]["d_sharpe"],
        },
    }
    C.dump_json(OUT_JSON, result)

    L = [
        "# V23 · 7日锁仓新研究线 · 流程第 4 步：过拟合防线复核",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py` · "
        f"固定锚定 **{anchor}** · 第 3 步三闸 + 留出验收全过 {len(passed)} 个配置，"
        f"去重核心机制 {len(cores)} 个",
        "> 所有配置均施加 7 个自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其他免费」，无双边费用。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 1. 置换检验（循环平移因果分量，200 次）",
        "",
        C.md_table(
            ["核心机制", "实测 ΔSharpe", "零分布均值", "零分布 P95", "z", "p 值"],
            [
                [
                    lab,
                    f"{core_res[lab]['perm']['obs']:+.3f}",
                    f"{core_res[lab]['perm']['null_mean']:+.3f}",
                    f"{core_res[lab]['perm']['null_p95']:+.3f}",
                    f"{core_res[lab]['perm']['z']:+.2f}",
                    f"{core_res[lab]['perm']['p']:.3f}",
                ]
                for lab in cores
            ],
        ),
        "",
        "## 2. 同规模随机基线（排除多重比较挑点）",
        "",
        f"- 同 k=2 子集 × 5 种聚合机制全枚举 {rand['n_pairs']} 对，ΔSharpe 中位 "
        f"{np.median([x['d_sharpe'] for x in rand['pairs']]):+.3f}、"
        f"P95 {np.percentile([x['d_sharpe'] for x in rand['pairs']], 95):+.3f}；"
        f"§11 通过 {sum(x['verdict'] in ('路径A通过', '路径B通过') for x in rand['pairs'])} 对。",
        f"- 随机 2~4 子集 × 聚合机制 × xs5/10/15 共 {N_RANDOM} 组：ΔSharpe 中位 "
        f"{rand['random_median']:+.3f}、P95 {rand['random_p95']:+.3f}、"
        f"§11 通过 {rand['random_pass']} 组；核心最优实测 {br['full']['d_sharpe']:+.3f} "
        f"超越 {beat_random:.0%} 随机配置。",
        "",
        "## 3. 参数邻域（平台 vs 尖峰）",
        "",
    ]
    for lab in cores:
        nb = core_res[lab]["neighborhood"]
        L += [f"### {lab}", ""]
        if nb["xs_k"]:
            L += [
                C.md_table(
                    ["横截面 k", "夏普", "ΔSharpe", "暴露", "§11"],
                    [
                        [
                            x["k"],
                            f"{x['sharpe']:+.3f}",
                            f"{x['d_sharpe']:+.3f}",
                            f"{x['exposure']:.1%}",
                            x["verdict"],
                        ]
                        for x in nb["xs_k"]
                    ],
                ),
                "",
            ]
        if nb["mom_win"]:
            L += [
                C.md_table(
                    ["动量窗", "夏普", "ΔSharpe", "暴露", "§11"],
                    [
                        [
                            x["win"],
                            f"{x['sharpe']:+.3f}",
                            f"{x['d_sharpe']:+.3f}",
                            f"{x['exposure']:.1%}",
                            x["verdict"],
                        ]
                        for x in nb["mom_win"]
                    ],
                ),
                "",
            ]
        if nb["lam"]:
            L += [
                "",
                C.md_table(
                    ["集成 λ", "夏普", "ΔSharpe", "暴露", "§11"],
                    [
                        [
                            x["lam"],
                            f"{x['sharpe']:+.3f}",
                            f"{x['d_sharpe']:+.3f}",
                            f"{x['exposure']:.1%}",
                            x["verdict"],
                        ]
                        for x in nb["lam"]
                    ],
                ),
            ]
        L.append("")

    L += ["## 4. 逐年滚动前推（每年独立测试窗）", ""]
    for lab in cores:
        rr = core_res[lab]["rolling"]
        L += [
            f"### {lab}",
            "",
            C.md_table(
                ["年份", "组合夏普", "锚定夏普", "ΔSharpe", "MDD差", "暴露", "择时差"],
                [
                    [
                        x["year"],
                        f"{x['sharpe']:+.3f}",
                        f"{x['anchor_sharpe']:+.3f}",
                        f"{x['d_sharpe']:+.3f}",
                        f"{x['d_mdd'] * 100:+.1f}pp",
                        f"{x['exposure']:.1%}",
                        f"{x['timing']:+.3f}",
                    ]
                    for x in rr
                ],
            ),
            f"- 年度胜出锚定 {sum(x['d_sharpe'] > 0 for x in rr)}/{len(rr)}，"
            f"平均 ΔSharpe {np.mean([x['d_sharpe'] for x in rr]):+.3f}，"
            f"胜出同仓恒定基准 {sum(x['timing'] > 0 for x in rr)}/{len(rr)}。",
            "",
        ]

    L += [
        "## 5. 锁仓天数敏感性（0 / 3 / 7 / 14 自然日）",
        "",
        C.md_table(
            ["核心机制", "0日（无锁）", "3日", "7日（默认）", "14日", "14日 §11"],
            [
                [lab]
                + [
                    f"{core_res[lab]['lock'][f'{d}日']['sharpe']:+.3f}"
                    for d in LOCK_NEIGH
                ]
                + [core_res[lab]["lock"]["14日"]["verdict"]]
                for lab in cores
            ],
        ),
        "",
        "## 6. 复核结论",
        "",
    ]
    all_perm = [core_res[lab]["perm"]["p"] for lab in cores]
    all_roll = [
        sum(x["d_sharpe"] > 0 for x in core_res[lab]["rolling"])
        / len(core_res[lab]["rolling"])
        for lab in cores
    ]
    L += [
        f"- 置换检验 p 值区间 {min(all_perm):.3f} ~ {max(all_perm):.3f}；"
        f"逐年胜率区间 {min(all_roll):.0%} ~ {max(all_roll):.0%}。",
        f"- 随机基线 P95 {rand['random_p95']:+.3f} vs 核心最优 "
        f"{br['full']['d_sharpe']:+.3f}（超越 {beat_random:.0%}）。",
        f"- 第 3 步 {opt.get('total_configs', '—')} 个配置、"
        "锚定事前固定为 MACD 且选择（前 70% 训练段）与验收（后 30% OOS）分离；"
        "但配置数量大，全样本最优仍含选择偏差。",
        "按 AGENTS.md §9 / §11，复核结果仅作研究候选，**不进每日操作报告 / 调度，不改生产参数**。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    for lab in cores:
        p = core_res[lab]["perm"]
        print(f"  {lab[:60]:60s} Δ={p['obs']:+.3f} p={p['p']:.3f} z={p['z']:+.2f}")
    print("随机基线 P95", round(rand["random_p95"], 3), "超越", round(beat_random, 3))


if __name__ == "__main__":
    main()
