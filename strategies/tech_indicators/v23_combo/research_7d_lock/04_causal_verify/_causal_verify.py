#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 4 步：先筛后选前三 + 过拟合防线复核。

2026-12-30 用户口径：第 3 步只出多样性候选池（单指标全选 + 每非对照机制族内验收通过者前 1/3），
本步先筛选、再排序，从通过筛选的核心机制中选出单指标前三与组合策略前三，并显性列出各自表现：
  - 单指标：相对 BH §8 闸1 通过（暴露下限统一为 §11 的 13%，含锚定基准），按全样本夏普排序取前三，
    定位为对照展示，不要求相对锚定通过；
  - 组合策略：doc/_strategy_rule.md §8 三闸 + §9 留出验收全过（accepted），去重核心机制后全量做
    五道防线复核，按「六道复核证据通过数降序 → 训练段 ΔSharpe 降序」取前三。

务实口径：训练段 ΔSharpe 用于排序，全样本三闸与留出验收用于筛选（留出信息已进入选择，
不再视为独立留出验收）；六道检查统计（§11 全样本、置换 p<0.05、超越随机 P95、
邻域 ≥70% 通过、逐年 ≥6/10 胜出锚定、锁仓 0/3/7 日 ≥2/3 通过）作为排序证据强度，
不设单一 p<0.05 硬门槛。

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
import _three_gate as TG  # noqa: E402

OUT_MD = os.path.join(_HERE, "_causal_verify.md")
OUT_JSON = os.path.join(_HERE, "_causal_verify.json")
OPT_JSON = os.path.join(_OPT, "_combo_opt.json")
N_PERM = 200
N_RANDOM = 200
XS_K_NEIGH = (4, 5, 6, 7, 8, 10, 12, 15)
MOM_NEIGH = (10, 15, 20, 30, 40)
LAM_NEIGH = CO.LAMBDAS
GATE_NEIGH = CO.GATE_MODES
AGG_NEIGH = ("min", "mean", "pow05", "pow2")
LOCK_NEIGH = (0, 3, 7, 14)  # 锁仓天数敏感性（主口径 7 自然日）
SEED = 20261228
P_PASS = 0.05  # 置换检验单侧 p 值门槛（作证据强度，不作单一硬门槛）
NEIGH_PASS_MIN = 0.70  # 邻域表通过 §11 的最低占比
ROLL_WIN_MIN = 6  # 逐年胜出锚定的最低年数（共 10 年）


def wrap_shift(x, shift, axis=0):
    """循环平移信号（保持自相关与仓位分布，破坏与同期收益的对齐）。"""
    return np.roll(x, shift, axis=axis)


def build_from_label(
    label, panel, mom_win=CO.MOM_WIN, xs_k=None, lam=None, gate_mode=None, agg_mode=None
):
    """按 03 步配置标签重建信号矩阵（复用 _combo_opt 的唯一实现）。"""
    return CO.build_from_label(
        label,
        panel,
        mom_win=mom_win,
        xs_k=xs_k,
        lam=lam,
        gate_mode=gate_mode,
        agg_mode=agg_mode,
    )


def eval_label(
    label,
    panel,
    anchor,
    bh,
    mom_win=CO.MOM_WIN,
    xs_k=None,
    lam=None,
    min_hold=None,
    gate_mode=None,
    agg_mode=None,
):
    w = build_from_label(
        label,
        panel,
        mom_win=mom_win,
        xs_k=xs_k,
        lam=lam,
        gate_mode=gate_mode,
        agg_mode=agg_mode,
    )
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
    """循环平移最终 (D,C) 目标仓位（axis=0），保留自相关与平均暴露、破坏与收益对齐。

    平移单个因果分量会在 min/vote 等聚合下改变平均暴露，低暴露在「空仓 1.40% 计息 +
    夏普 rf=0」口径下会系统性抬高 ΔSharpe，且 ensemble 会漏掉主权重分量；整体平移
    后仍施加同一 7 日 FIFO 锁仓与费率，零分布与实测处在同口径、同暴露水平。
    """
    w = build_from_label(label, panel)
    obs_s = C.eval_signal(w, panel)
    obs = obs_s["sharpe"] - anchor["sharpe"]
    shifts = rng.integers(20, panel["D"] - 20, size=N_PERM)
    null, null_exp = [], []
    for sh in shifts:
        s = C.eval_signal(wrap_shift(w, int(sh)), panel)
        null.append(s["sharpe"] - anchor["sharpe"])
        null_exp.append(s["exposure"])
    null = np.asarray(null)
    p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    return {
        "obs": obs,
        "p": p,
        "z": float((obs - null.mean()) / (null.std() + 1e-12)),
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "exp_obs": float(obs_s["exposure"]),
        "null_exposure": float(np.mean(null_exp)),
        "shifted": "final_target_w",
        "n": N_PERM,
    }


def random_pair_baseline(panel, anchor, bh, rng):
    """同 k=2 子集 × 候选机制族全枚举，及 200 组随机子集×机制配置。

    候选核心均为 gate / ensemble（agg×gate），随机基线必须覆盖宽度闸族，否则
    拿不含 gate 的分布衡量 gate 候选无法排除机制族本身的选择偏差。
    """
    import itertools

    def _rec(label, w):
        s = C.eval_signal(w, panel)
        return {
            "label": label,
            "sharpe": s["sharpe"],
            "d_sharpe": s["sharpe"] - anchor["sharpe"],
            "exposure": s["exposure"],
            "verdict": C.verdict(s, anchor)[0],
        }

    pairs = []
    for a, b in itertools.combinations(C.KEYS, 2):
        for mode in ("mean", "min", "max", "pow05", "pow2"):
            pairs.append(
                _rec(f"{a}+{b}[{mode}]", CO.agg_signal(panel["sig"], [a, b], mode))
            )
        for am in ("min", "mean"):
            for gm in GATE_NEIGH:
                w0 = CO.agg_signal(panel["sig"], [a, b], am)
                pairs.append(
                    _rec(f"{a}+{b}[{am}->{gm}]", CO.breadth_gate(w0, panel, gm))
                )
    # 随机机制族：2~4 子集 × {聚合, 宽度闸, 横截面动量}（与候选机制族同分布）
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
        tag = f"{'+'.join(sub)}[{mode}"
        if isinstance(m, tuple):
            tag += f":{param[0]}/{param[1]}"
        fam = str(rng.choice(["agg", "gate", "xs"]))
        if fam == "gate":
            gm = str(rng.choice(GATE_NEIGH))
            w, tag = CO.breadth_gate(w0, panel, gm), f"{tag}->{gm}]"
        elif fam == "xs":
            kxs = int(rng.choice([5, 10, 15]))
            w, tag = CO.xs_mom(w0, panel, kxs), f"{tag}->xs{kxs}]"
        else:
            w, tag = w0, f"{tag}]"
        rand.append(_rec(tag, w))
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
    """横截面 k / 动量窗 / 集成 λ / 宽度闸档位 / 聚合模式邻域（仅检验实际使用的参数）。"""
    out = {"xs_k": [], "mom_win": [], "lam": [], "gate_mode": [], "agg_mode": []}

    def _row(key, val, **kw):
        return {
            key: val,
            **{
                kk: vv
                for kk, vv in eval_label(label, panel, anchor, bh, **kw).items()
                if kk != "w"
            },
        }

    if "->xs" in label:
        for k in XS_K_NEIGH:
            out["xs_k"].append(_row("k", k, xs_k=k))
        for win in MOM_NEIGH:
            out["mom_win"].append(_row("win", win, mom_win=win))
    if "×" in label:
        for lam in LAM_NEIGH:
            out["lam"].append(_row("lam", lam, lam=lam))
    if "->gate" in label:
        for gm in GATE_NEIGH:
            out["gate_mode"].append(_row("mode", gm, gate_mode=gm))
    if re.search(r"\[(mean|min|max|pow05|pow2)(\]|->)", label):
        for am in AGG_NEIGH:
            out["agg_mode"].append(_row("mode", am, agg_mode=am))
    return out


def core_screen(label, core, random_p95):
    """六道复核证据统计：仅作证据强度参考，不作硬门槛；仍仅作研究候选，不进生产。"""
    perm = core["perm"]
    roll = core["rolling"]
    lock = core["lock"]
    nb = [x for rows in core["neighborhood"].values() for x in rows]
    ok = lambda tag: tag in ("路径A通过", "路径B通过")  # noqa: E731
    checks = {
        "§11全样本": ok(core["full"]["verdict"]),
        "置换p<0.05": perm["p"] < P_PASS,
        "超越随机P95": perm["obs"] > random_p95,
        "邻域≥70%": bool(nb)
        and sum(ok(x["verdict"]) for x in nb) / len(nb) >= NEIGH_PASS_MIN,
        "逐年≥6/10": sum(x["d_sharpe"] > 0 for x in roll) >= ROLL_WIN_MIN
        and float(np.mean([x["d_sharpe"] for x in roll])) > 0,
        "锁仓0/3/7≥2/3": sum(ok(lock[f"{d}日"]["verdict"]) for d in LOCK_NEIGH if d <= 7)
        >= 2,
    }
    return {
        "checks": checks,
        "n_pass": sum(checks.values()),
        "n_total": len(checks),
        "passed": all(checks.values()),
    }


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

    # 第 3 步多样性候选池（单指标全选 + 每族验收通过者前 1/3）中先筛后选
    by_label = {x["label"]: x for x in opt["cands"]}
    cp = opt["candidate_pool"]
    # 单指标：相对 BH §8 闸1 筛选，暴露下限统一为 §11 的 13%（与 05/06 步一致）；
    # 相对锚定的判定并列展示，单指标前三定位为对照展示，不要求相对锚定通过
    single_passed = []
    for lab in cp["single_all"]:
        x = by_label[lab]
        g_bh = TG.gate1(x, bh, C.EXPO_FLOOR, x.get("tpy"))
        g_anchor = TG.gate1(x, anchor_s, C.EXPO_FLOOR, x.get("tpy"))
        if g_bh["gate1"] or lab == anchor:
            single_passed.append(
                {
                    **x,
                    "vs_bh": "基准" if lab == anchor else g_bh["tag"],
                    "verdict": "基准" if lab == anchor else g_anchor["tag"],
                }
            )
    # 组合策略：先按 §8 三闸 + §9 留出验收筛（accepted），剔除无法还原 (D,C) 目标仓位的净值层混合/分仓
    passed = [
        by_label[lab]
        for lab in cp["combo_top_third"]
        if by_label[lab].get("accepted")
        and by_label[lab]["family"] not in ("sleeve", "blend")
    ]
    # 去重到核心机制（同一 λ 族的变体只保留训练段 ΔSharpe 最高的一个，避免重复统计）
    core_rows, cores = [], []
    seen = set()
    for x in sorted(passed, key=lambda r: (-r["train"]["d_sharpe"], -r["sharpe"])):
        key = x["label"].split("@")[0] if "×" in x["label"] else x["label"]
        if key in seen:
            continue
        seen.add(key)
        core_rows.append(x)
        cores.append(x["label"])
    # 单指标前三（相对 BH 闸1 通过者，按全样本夏普排序）
    single_top3_rows = sorted(single_passed, key=lambda x: -x["sharpe"])[:3]
    cores_all = list(cores)  # 全部去重核心机制均做完整五道防线复核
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
    for i, label in enumerate(cores):
        ev = eval_label(label, panel, anchor_s, bh)
        perm = perm_test(label, panel, anchor_s, bh, np.random.default_rng(SEED + i))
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
    rand = random_pair_baseline(panel, anchor_s, bh, np.random.default_rng(SEED + 1000))
    for label in cores:
        core_res[label]["screen"] = core_screen(
            label, core_res[label], rand["random_p95"]
        )
    # 组合策略前三：按六道复核证据通过数降序，同档按训练段 ΔSharpe 降序
    combo_top3_rows = sorted(
        core_rows,
        key=lambda x: (
            -core_res[x["label"]]["screen"]["n_pass"],
            -x["train"]["d_sharpe"],
            -x["sharpe"],
        ),
    )[:3]
    best = cores[0]
    br = core_res[best]
    rvals = np.array([x["d_sharpe"] for x in rand["random"]])
    beat_random = float(np.mean(rvals < br["full"]["d_sharpe"]))

    result = {
        "anchor": anchor,
        "seed": SEED,
        "n_perm": N_PERM,
        "n_random": N_RANDOM,
        "screen_rules": {
            "p_pass": P_PASS,
            "neigh_pass_min": NEIGH_PASS_MIN,
            "roll_win_min": ROLL_WIN_MIN,
        },
        "candidate_pool_stats": {
            "single_all": cp["single_all"],
            "combo_all_n": cp["combo_all_n"],
            "combo_pool_n": cp["combo_pool_n"],
            "single_passed": [x["label"] for x in single_passed],
            "combo_pool_passed_n": len(passed),
        },
        "passed_candidates": [x["label"] for x in passed],
        "cores_all": cores_all,
        "cores": cores,
        "single_top3": [x["label"] for x in single_top3_rows],
        "combo_top3": [x["label"] for x in combo_top3_rows],
        "top3_detail": {
            "single": [
                {
                    k: x[k]
                    for k in (
                        "label",
                        "family",
                        "sharpe",
                        "ann",
                        "mdd",
                        "d_sharpe",
                        "d_seg",
                        "d_mdd",
                        "exposure",
                        "verdict",
                        "vs_bh",
                        "train",
                        "oos",
                    )
                    if k in x
                }
                for x in single_top3_rows
            ],
            "combo": [
                {
                    k: x[k]
                    for k in (
                        "label",
                        "family",
                        "sharpe",
                        "ann",
                        "mdd",
                        "d_sharpe",
                        "d_seg",
                        "d_mdd",
                        "exposure",
                        "verdict",
                        "train",
                        "oos",
                        "accepted",
                    )
                    if k in x
                }
                for x in combo_top3_rows
            ],
        },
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
        "# V23 · 7日锁仓新研究线 · 流程第 4 步：先筛后选前三 + 过拟合防线复核",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py` · "
        f"固定锚定 **{anchor}** · 候选池三闸 + 留出验收全过 {len(passed)} 个配置，"
        f"去重核心机制 {len(cores)} 个（全量做五道防线复核）",
        "> 所有配置均施加 7 个自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其他免费」，无双边费用。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 0. 候选池与先筛后选口径",
        "",
        f"- 第 3 步多样性候选池：单指标全选 {len(cp['single_all'])} 个 + 每非对照机制族验收通过者前 1/3 "
        f"共 {cp['combo_pool_n']} 个（全池 {cp['combo_all_n']} 个配置中 accepted {cp['combo_accepted_n']} 个）。",
        "- **务实口径**：训练段 ΔSharpe 用于排序，全样本三闸与留出验收用于 accepted 筛选"
        "（留出信息已进入选择，不再视为独立留出验收）。",
        f"- **单指标筛选**：相对 BH 达 §8 闸1（暴露下限统一为 §11 的 {C.EXPO_FLOOR:.0%}，"
        f"锚定 `{anchor}` 记基准）共 {len(single_passed)} 个，按全样本夏普排序取前三；"
        "定位为对照展示，不要求相对锚定通过。",
        f"- **组合策略筛选与排序**：§8 三闸 + §9 留出验收全过（accepted）共 {len(passed)} 个，"
        f"按 λ 族去重到核心机制 {len(cores)} 个并全量做五道防线复核，"
        "按「六道复核证据通过数降序 → 训练段 ΔSharpe 降序」取前三；不设单一 p<0.05 硬门槛。",
        "",
        "## 1. 置换检验（循环平移最终目标仓位，保持暴露分布，200 次）",
        "",
        "> 对候选 (D,C) 目标仓位做 axis=0 循环平移后再施加同一 7 日 FIFO 锁仓，"
        "零分布与实测维持同等平均暴露，避免单分量平移导致的低暴露夏普伪影；每个核心独立随机种子。",
        "",
        C.md_table(
            ["核心机制", "实测 ΔSharpe", "实测暴露", "零分布均值", "零分布暴露", "零分布 P95", "z", "p 值"],
            [
                [
                    lab,
                    f"{core_res[lab]['perm']['obs']:+.3f}",
                    f"{core_res[lab]['perm']['exp_obs']:.1%}",
                    f"{core_res[lab]['perm']['null_mean']:+.3f}",
                    f"{core_res[lab]['perm']['null_exposure']:.1%}",
                    f"{core_res[lab]['perm']['null_p95']:+.3f}",
                    f"{core_res[lab]['perm']['z']:+.2f}",
                    f"{core_res[lab]['perm']['p']:.3f}",
                ]
                for lab in cores
            ],
        ),
        "",
        "## 2. 同规模随机基线（含 gate 族，排除多重比较挑点）",
        "",
        f"- 同 k=2 子集 × 5 种聚合 + 4 种宽度闸全枚举 {rand['n_pairs']} 对，ΔSharpe 中位 "
        f"{np.median([x['d_sharpe'] for x in rand['pairs']]):+.3f}、"
        f"P95 {np.percentile([x['d_sharpe'] for x in rand['pairs']], 95):+.3f}；"
        f"§11 通过 {sum(x['verdict'] in ('路径A通过', '路径B通过') for x in rand['pairs'])} 对。",
        f"- 随机 2~4 子集 × 等概率 {{聚合, 宽度闸, 横截面动量}} 共 {N_RANDOM} 组：ΔSharpe 中位 "
        f"{rand['random_median']:+.3f}、P95 {rand['random_p95']:+.3f}、"
        f"§11 通过 {rand['random_pass']} 组；核心最优实测 {br['full']['d_sharpe']:+.3f} "
        f"超越 {beat_random:.0%} 随机配置。",
        "",
        "## 3. 参数邻域（平台 vs 尖峰）",
        "",
    ]
    nb_specs = (
        ("xs_k", "横截面 k", "k"),
        ("mom_win", "动量窗", "win"),
        ("lam", "集成 λ", "lam"),
        ("gate_mode", "宽度闸档位", "mode"),
        ("agg_mode", "聚合模式", "mode"),
    )
    for lab in cores:
        nb = core_res[lab]["neighborhood"]
        L += [f"### {lab}", ""]
        for key, title, col in nb_specs:
            if not nb[key]:
                continue
            L += [
                C.md_table(
                    [title, "夏普", "ΔSharpe", "暴露", "§11"],
                    [
                        [
                            x[col],
                            f"{x['sharpe']:+.3f}",
                            f"{x['d_sharpe']:+.3f}",
                            f"{x['exposure']:.1%}",
                            x["verdict"],
                        ]
                        for x in nb[key]
                    ],
                ),
                "",
            ]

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
            ["核心机制", "0日（无锁）", "3日", "7日（默认）", "14日", "7日 §11", "14日 §11"],
            [
                [lab]
                + [
                    f"{core_res[lab]['lock'][f'{d}日']['sharpe']:+.3f}"
                    for d in LOCK_NEIGH
                ]
                + [
                    core_res[lab]["lock"]["7日"]["verdict"],
                    core_res[lab]["lock"]["14日"]["verdict"],
                ]
                for lab in cores
            ],
        ),
        "",
        "## 6. 复核证据（六道门槛，作为组合前三主排序键）",
        "",
        f"> 证据项：§11 全样本通过、置换 p < {P_PASS:.2f}、ΔSharpe 超越随机基线 P95、"
        f"参数邻域 ≥{NEIGH_PASS_MIN:.0%} 通过 §11、逐年 ≥{ROLL_WIN_MIN}/10 胜出锚定且平均 ΔSharpe > 0、"
        "锁仓 0/3/7 日 ≥2/3 通过 §11；**不设单一硬门槛，按通过数降序作为组合前三主排序键，"
        "同档再按训练段 ΔSharpe 降序**。",
        "",
        C.md_table(
            ["核心机制"] + list(core_res[cores[0]]["screen"]["checks"].keys()) + ["通过"],
            [
                [lab]
                + [
                    "✓" if v else "✗"
                    for v in core_res[lab]["screen"]["checks"].values()
                ]
                + [
                    f"{core_res[lab]['screen']['n_pass']}/{core_res[lab]['screen']['n_total']}"
                ]
                for lab in cores
            ],
        ),
        "",
    ]
    all_perm = [core_res[lab]["perm"]["p"] for lab in cores]
    all_roll = [
        sum(x["d_sharpe"] > 0 for x in core_res[lab]["rolling"])
        / len(core_res[lab]["rolling"])
        for lab in cores
    ]
    winners = [lab for lab in cores if core_res[lab]["screen"]["passed"]]
    L += [
        f"- **通过复核 {len(winners)}/{len(cores)} 个**："
        + ("、".join(winners) if winners else "无"),
        f"- 置换检验 p 值区间 {min(all_perm):.3f} ~ {max(all_perm):.3f}；"
        f"逐年胜率区间 {min(all_roll):.0%} ~ {max(all_roll):.0%}。",
        f"- 随机基线 P95 {rand['random_p95']:+.3f} vs 核心最优 "
        f"{br['full']['d_sharpe']:+.3f}（超越 {beat_random:.0%}）。",
        f"- 第 3 步 {opt.get('total_configs', '—')} 个配置、"
        "锚定事前固定为 MACD 且选择（前 70% 训练段）与验收（后 30% OOS）分离；"
        "但配置数量大，全样本最优仍含选择偏差，逐年相对同仓恒定基准的择时胜率见 §4。",
        "按 AGENTS.md §9 / §11，复核结果仅作研究候选，**不进每日操作报告 / 调度，不改生产参数**。",
        "",
        "## 7. 单指标前三与组合策略前三及其表现（筛选后选出）",
        "",
        f"### 单指标前三（相对 BH 闸1 通过、暴露 ≥{C.EXPO_FLOOR:.0%}，按全样本夏普排序；对照展示）",
        "",
        C.md_table(
            [
                "排名",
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
                    i + 1,
                    x["label"],
                    f"{x['sharpe']:+.3f}",
                    f"{x['ann']:+.1%}",
                    f"{x['mdd']:+.1%}",
                    f"{x['d_sharpe']:+.3f}",
                    "/".join(f"{v:+.2f}" for v in x["d_seg"]),
                    f"{x['d_mdd'] * 100:+.1f}pp",
                    "—" if not x.get("train") else f"{x['train']['d_sharpe']:+.3f}",
                    "—" if not x.get("oos") else f"{x['oos']['d_sharpe']:+.3f}",
                    f"{x['exposure']:.1%}",
                    x["verdict"],
                    x["vs_bh"],
                ]
                for i, x in enumerate(single_top3_rows)
            ],
        ),
        "",
        "### 组合策略前三（三闸 + 留出验收通过的核心机制，按六道复核证据通过数 → 训练段 ΔSharpe 排序）",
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
                "复核证据(六道门槛)",
            ],
            [
                [
                    i + 1,
                    x["label"],
                    x["family"],
                    "—" if not x.get("train") else f"{x['train']['d_sharpe']:+.3f}",
                    "—" if not x.get("oos") else f"{x['oos']['d_sharpe']:+.3f}",
                    f"{x['sharpe']:+.3f}",
                    f"{x['ann']:+.1%}",
                    f"{x['mdd']:+.1%}",
                    f"{x['d_sharpe']:+.3f}",
                    "/".join(f"{v:+.2f}" for v in x["d_seg"]),
                    f"{x['d_mdd'] * 100:+.1f}pp",
                    f"{x['exposure']:.1%}",
                    x["verdict"],
                    "—" if not x.get("oos") else x["oos"]["verdict"],
                    f"{core_res[x['label']]['screen']['n_pass']}/{core_res[x['label']]['screen']['n_total']}",
                ]
                for i, x in enumerate(combo_top3_rows)
            ],
        ),
        "",
        f"> 本步显性结论 · 单指标前三：`{' / '.join(x['label'] for x in single_top3_rows)}`；"
        f"组合策略前三：`{' / '.join(x['label'] for x in combo_top3_rows)}`"
        "（表现见上表，完整指标见 `_causal_verify.json` 的 `single_top3` / `combo_top3` / `top3_detail`）。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    for lab in cores:
        p = core_res[lab]["perm"]
        sc = core_res[lab]["screen"]
        print(
            f"  {lab[:54]:54s} Δ={p['obs']:+.3f} p={p['p']:.3f} "
            f"z={p['z']:+.2f} 门槛={sc['n_pass']}/{sc['n_total']}"
        )
    print("随机基线 P95", round(rand["random_p95"], 3), "超越", round(beat_random, 3))
    print("通过复核", len(winners), "/", len(cores), winners)


if __name__ == "__main__":
    main()
