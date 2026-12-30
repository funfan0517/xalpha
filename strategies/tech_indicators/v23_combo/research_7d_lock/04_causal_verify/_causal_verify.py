#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 4 步：核心机制过拟合防线复核。

2026-12-30 用户口径（去重前置到 03 步）：第 3 步先筛 §8 三闸 + §9 留出验收（accepted），
再过二段质量过滤（训练段 ΔSharpe > 0 且留出段 ΔSharpe > 0 且 ≥0.5×训练段 ΔSharpe，排除训练段好/留出段差），
再按「权重矩阵精确去重 + 规范化机制 key」得到核心机制（单指标全选）；本步只做核心三证
复核并显性列出单指标前三与组合策略前三各自表现：
  - 单指标：相对 BH §8 闸1 通过（暴露下限统一为 §11 的 13%，含锚定基准），按全样本夏普排序取前三，
    定位为对照展示，不要求相对锚定通过；
  - 组合策略：03 步去重后的核心机制全量做核心三证复核，按「核心三证通过数降序 → 训练段
    ΔSharpe 降序」取前三。

核心三证（2026-12-30 优化）：
  1. 置换检验 p<0.05：循环平移**锁定后仓位与破锁费**（暴露/换手/费用与实测完全一致，仅时间错位）；
  2. 超越全搜索 P95：以 03 步全部非对照且**暴露 ≥13%** 的配置（964 个）ΔSharpe 经验 P95 为阈值
     （低暴露配置靠空仓计息抬高 ΔSharpe，会虚抬 P95；剔除后阈值 0.105，原全搜索 1173 个 P95=0.190
     仅作参考），另列 200 组随机机制配置 P95 作参考；
  3. 参数邻域 ≥70% 跑赢锚定：邻域点 ΔSharpe > 0 的占比 ≥70%（平台 vs 尖峰；不再要求邻域点本身
     过 §11 三段闸，避免「邻域仍跑赢锚定但某段略差」被误判为尖峰）。
已按用户要求删除不计票的辅助诊断：§11 全样本对账、PBO 复核、逐年滚动前推、锁仓天数敏感性。
2026-12-30 用户口径（过拟合防线移入本步）：03 步 §4「过拟合防线：多重比较分布与样本外」
移入本步 §2 —— 全配置池 ΔSharpe 多重比较分布（全样本 / 训练段 / OOS）、超越锚定 /
闸1 / 留出胜出 / accepted 计数、核心机制配置池经验分位 p 值（emp_p_full / emp_p_train）
与净值层分仓对照，均由本步基于 03 步 cands 计算并写入 _causal_verify.{md,json}。

产物（相对本文件）：_causal_verify.md · _causal_verify.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py
"""
from __future__ import annotations

import hashlib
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
SEED = 20261228
P_PASS = 0.05  # 置换检验单侧 p 值门槛（作证据强度，不作单一硬门槛）
NEIGH_PASS_MIN = 0.70  # 邻域点跑赢锚定（ΔSharpe>0）的最低占比


def build_from_label(
    label,
    panel,
    mom_win=CO.MOM_WIN,
    xs_k=None,
    lam=None,
    gate_mode=None,
    agg_mode=None,
    hyst=None,
    vote=None,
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
        hyst=hyst,
        vote=vote,
    )


def eval_label(
    label,
    panel,
    anchor,
    bh,
    mom_win=CO.MOM_WIN,
    xs_k=None,
    lam=None,
    gate_mode=None,
    agg_mode=None,
    hyst=None,
    vote=None,
):
    w = build_from_label(
        label,
        panel,
        mom_win=mom_win,
        xs_k=xs_k,
        lam=lam,
        gate_mode=gate_mode,
        agg_mode=agg_mode,
        hyst=hyst,
        vote=vote,
    )
    s = C.eval_signal(w, panel)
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


def _locked_port_ret(h_dec, pen, panel):
    """由锁定后仓位直接算组合日收益（与 eval_signal 收益口径逐行一致，不重锁仓）。"""
    w_ret, _w_exec = C._LC._lag_positions(h_dec, panel)
    pen_ret = np.zeros_like(pen)
    D, W, lag = panel["D"], panel["W"], panel["lag"]
    if D > W + lag:
        pen_ret[W + lag :] = pen[W : D - lag]
    step = np.where(
        panel["prev_active"],
        w_ret * panel["ret"] + (1.0 - w_ret) * panel["cash"] - pen_ret,
        0.0,
    )
    return np.nansum(np.where(panel["prev_active"], step, 0.0), axis=1) / panel["C"]


def _sharpe_of_ret(port_ret, panel, dates):
    start = panel["W"] + 1
    eq = np.cumprod(1.0 + port_ret[start:])
    return float(panel["cost"].perf(eq, dates=dates)["sharpe"])


def perm_test(label, panel, anchor, bh, rng):
    """循环平移**锁定后仓位（含破锁费）**，暴露/换手/费用与实测完全一致、仅时间错位。

    旧实现平移原始目标仓位后再施加 7 日 FIFO 锁仓，锁仓会改变平均暴露
    （零分布暴露仅为实测的约 2/3），在空仓 1.40% 计息 + 夏普 rf=0 口径下
    零分布 ΔSharpe 被系统性抬高、p 值偏乐观。现直接平移 `_locked_decision`
    的结果（仓位与破锁费同步平移），exposure/turnover 固定为实测值。
    """
    w = build_from_label(label, panel)
    obs_s = C.eval_signal(w, panel)
    obs = obs_s["sharpe"] - anchor["sharpe"]
    h_dec, pen = C._locked_decision(w, panel, ret_cost=True)
    exp_obs = float(obs_s["exposure"])
    dates = list(panel["idx"][panel["W"] + 1 :])
    shifts = rng.integers(20, panel["D"] - 20, size=N_PERM)
    null = []
    for sh in shifts:
        pr = _locked_port_ret(
            np.roll(h_dec, int(sh), axis=0), np.roll(pen, int(sh), axis=0), panel
        )
        null.append(_sharpe_of_ret(pr, panel, dates) - anchor["sharpe"])
    null = np.asarray(null)
    p = float((np.sum(null >= obs) + 1) / (len(null) + 1))
    return {
        "obs": obs,
        "p": p,
        "z": float((obs - null.mean()) / (null.std() + 1e-12)),
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "exp_obs": exp_obs,
        "null_exposure": exp_obs,
        "shifted": "locked_positions",
        "exposure_matched": True,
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
    """横截面 k / 动量窗 / 集成 λ / 宽度闸档位 / 聚合模式 / hyst / 投票阈值邻域。"""
    out = {
        "xs_k": [],
        "mom_win": [],
        "lam": [],
        "gate_mode": [],
        "agg_mode": [],
        "hyst": [],
        "vote": [],
    }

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
    if "[hyst:" in label:
        for h in CO.HYST_GRID:
            out["hyst"].append(
                _row("param", f"{h[0]:.2f}/{h[1]:.2f}", hyst=h)
            )
    if "[vote:" in label:
        head = label.split("[")[0]
        tokens = label.split("[vote:")[1].split("]")[0].split("/")
        if len(tokens) == 2:
            kb0, ks0 = int(tokens[0]), int(tokens[1])
            for kb in (kb0 - 1, kb0, kb0 + 1):
                for ks in (ks0 - 1, ks0, ks0 + 1):
                    if 1 <= kb <= 5 and 1 <= ks <= 5:
                        out["vote"].append(
                            _row("param", f"{kb}/{ks}", vote=(kb, ks))
                        )
        else:
            k0 = int(tokens[0])
            n_sub = len(head.split("+"))
            for k in range(2, n_sub):
                if abs(k - k0) <= 1:
                    out["vote"].append(_row("param", k, vote=k))
    return out


def core_screen(label, core, search_p95):
    """核心三证：置换 p<0.05、超越全搜索 P95（暴露≥13% 配置口径）、邻域 ≥70% 跑赢锚定。"""
    perm = core["perm"]
    nb = [x for rows in core["neighborhood"].values() for x in rows]
    core_checks = {
        "置换p<0.05": perm["p"] < P_PASS,
        "超越全搜索P95": perm["obs"] > search_p95,
        "邻域≥70%": bool(nb)
        and sum(x["d_sharpe"] > 0 for x in nb) / len(nb) >= NEIGH_PASS_MIN,
    }
    return {
        "core_checks": core_checks,
        "n_pass": sum(core_checks.values()),
        "n_total": len(core_checks),
        "passed": all(core_checks.values()),
    }


def _emp_p(val, arr):
    """配置池经验分位 p 值（越大越显著的保守估计）。"""
    return float((np.sum(arr >= val) + 1.0) / (len(arr) + 1.0))


def _fmt_win_oos(x, win="oos"):
    w = x.get(win)
    return "—" if not w else f"{w['d_sharpe']:+.3f}"


def main():
    opt = json.load(open(OPT_JSON, encoding="utf-8"))
    panel = C.load_panel()
    anchor = opt["anchor"]
    anchor_s = C.eval_signal(panel["sig"][anchor], panel)
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)

    # 第 3 步产出：单指标全选 + 组合层 accepted → 二段质量过滤 →「权重矩阵精确去重 +
    # 规范化机制 key」去重后的核心机制；去重与二段质量过滤均已在 03 步完成，
    # 本步只做核心三证复核，不再重复去重。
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
    # 组合 accepted 全量（03 步三闸 + 留出验收通过；要求暴露下限与可还原仓位层）
    passed = [
        x
        for x in opt["cands"]
        if x.get("accepted")
        and x.get("gate1")
        and x.get("gate2")
        and x.get("gate3")
        and x["exposure"] >= C.EXPO_FLOOR - 1e-9
        and x["family"] in ("agg", "vote", "gate", "xs", "ensemble")
    ]
    passed_by = {x["label"]: x for x in passed}
    cores = list(cp["core_mechanisms"])
    missing = [lab for lab in cores if lab not in passed_by]
    if missing:
        raise KeyError(
            f"03 步 core_mechanisms 不在 accepted 过滤集: {missing[:5]} (n={len(missing)})"
        )
    core_rows = [passed_by[lab] for lab in cores]

    # 过拟合防线（2026-12-30 用户口径，从 03 步 §4 移入本步）：
    # 非对照配置池 ΔSharpe 多重比较分布 / 样本外 / 准入计数
    non_ctrl = ("agg", "vote", "gate", "xs", "ensemble", "blend")
    pool_c = [x for x in opt["cands"] if x["family"] in non_ctrl]
    all_search_vals = np.array([x["d_sharpe"] for x in pool_c])
    train_all = np.array([x["train"]["d_sharpe"] for x in pool_c])
    oos_all = np.array([x["oos"]["d_sharpe"] for x in pool_c if x.get("oos")])
    pass_all = [x for x in pool_c if x.get("gate1")]
    oos_win = [x for x in pass_all if x.get("oos") and x["oos"]["d_sharpe"] > 0]
    accepted_all = [x for x in pool_c if x.get("accepted")]
    multiplicity = {
        "n": int(len(all_search_vals)),
        "median_d_sharpe": float(np.median(all_search_vals)),
        "p90": float(np.percentile(all_search_vals, 90)),
        "p95": float(np.percentile(all_search_vals, 95)),
        "max": float(np.max(all_search_vals)),
        "n_pass": len(pass_all),
        "n_pass_oos_win": len(oos_win),
        "n_accepted": len(accepted_all),
        "train_median_d_sharpe": float(np.median(train_all)),
        "train_p95": float(np.percentile(train_all, 95)),
        "oos_median_d_sharpe": float(np.median(oos_all)),
        "oos_p95": float(np.percentile(oos_all, 95)),
        "beat_anchor": int(np.sum(all_search_vals > 0)),
        "pass_rate": len(pass_all) / len(all_search_vals),
    }
    sleeve_eq_row = by_label["sleeve_eq(6)"]
    sleeve_top3_row = by_label["sleeve_top3(参考)"]
    sleeve_control = {
        "eq": {
            "label": sleeve_eq_row["label"],
            "sharpe": sleeve_eq_row["sharpe"],
            "d_sharpe": sleeve_eq_row["d_sharpe"],
            "verdict": sleeve_eq_row["verdict"],
            "oos_d_sharpe": (sleeve_eq_row.get("oos") or {}).get("d_sharpe"),
        },
        "top3": {
            "label": sleeve_top3_row["label"],
            "sharpe": sleeve_top3_row["sharpe"],
            "d_sharpe": sleeve_top3_row["d_sharpe"],
            "verdict": sleeve_top3_row["verdict"],
            "oos_d_sharpe": (sleeve_top3_row.get("oos") or {}).get("d_sharpe"),
        },
    }

    def _seed_of(label):
        w = CO.build_from_label(label, panel)
        h = hashlib.md5(np.round(w, 6).astype(np.float32).tobytes()).hexdigest()
        return int(h[:8], 16) % 1_000_000
    # 单指标前三（相对 BH 闸1 通过者，按全样本夏普排序）
    single_top3_rows = sorted(single_passed, key=lambda x: -x["sharpe"])[:3]
    cores_all = list(cores)  # 全部核心机制均做核心三证复核
    if not cores:
        result = {
            "anchor": anchor,
            "seed": SEED,
            "n_perm": N_PERM,
            "n_random": N_RANDOM,
            "multiplicity": multiplicity,
            "sleeve_control": sleeve_control,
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
            "无核心机制可进入置换 / 全搜索阈值 / 邻域复核。",
            f"- 全配置池多重比较分布（{multiplicity['n']} 个非对照配置）：全样本 ΔSharpe 中位 "
            f"{multiplicity['median_d_sharpe']:+.3f} / P95 {multiplicity['p95']:+.3f}；"
            f"超越锚定 {multiplicity['beat_anchor']} 个、通过闸1 {multiplicity['n_pass']} 个、"
            f"三闸 + 留出验收全过（accepted）{multiplicity['n_accepted']} 个。",
            f"- **净值层分仓对照**：六策略等权分仓夏普 {sleeve_eq_row['sharpe']:+.3f}"
            f"（闸1 {sleeve_eq_row['verdict']}、留出 Δ {_fmt_win_oos(sleeve_eq_row)}），"
            f"前三分仓（按训练段选、含样本内偏差，仅作参考）{sleeve_top3_row['sharpe']:+.3f}。",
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
        # 种子由目标仓位矩阵哈希派生：与核心列表顺序/数量无关，重复运行稳定
        perm = perm_test(label, panel, anchor_s, bh, np.random.default_rng(SEED + _seed_of(label)))
        neigh = neighborhood(label, panel, anchor_s, bh)
        core_res[label] = {
            "full": {kk: vv for kk, vv in ev.items() if kk != "w"},
            "perm": perm,
            "neighborhood": neigh,
            "emp_p_full": _emp_p(by_label[label]["d_sharpe"], all_search_vals),
            "emp_p_train": _emp_p(
                by_label[label]["train"]["d_sharpe"], train_all
            ),
        }
    rand = random_pair_baseline(panel, anchor_s, bh, np.random.default_rng(SEED + 1000))
    # 全搜索 P95 口径：非对照配置中**暴露 ≥13%** 的配置（与 accepted 暴露下限一致）。
    # 低暴露配置靠空仓计息抬高 ΔSharpe，会把阈值从 0.105 虚抬到 0.190，仅作参考。
    search_vals = np.array(
        [
            x["d_sharpe"]
            for x in pool_c
            if x["exposure"] >= C.EXPO_FLOOR - 1e-9
        ]
    )
    all_search_p95 = float(np.percentile(all_search_vals, 95))
    search_p95 = float(np.percentile(search_vals, 95))
    for label in cores:
        core_res[label]["screen"] = core_screen(label, core_res[label], search_p95)
    # 组合策略前三：按核心三证通过数降序，同档按训练段 ΔSharpe 降序
    combo_top3_rows = sorted(
        core_rows,
        key=lambda x: (
            -core_res[x["label"]]["screen"]["n_pass"],
            -x["train"]["d_sharpe"],
            -x["sharpe"],
        ),
    )[:3]
    best = combo_top3_rows[0]["label"]
    br = core_res[best]
    rvals = np.array([x["d_sharpe"] for x in rand["random"]])
    beat_random = float(np.mean(rvals < br["full"]["d_sharpe"]))
    beat_search = float(np.mean(search_vals < br["full"]["d_sharpe"]))

    result = {
        "anchor": anchor,
        "seed": SEED,
        "n_perm": N_PERM,
        "n_random": N_RANDOM,
        "screen_rules": {
            "core_checks": ["置换p<0.05", "超越全搜索P95", "邻域≥70%"],
            "p_pass": P_PASS,
            "neigh_pass_min": NEIGH_PASS_MIN,
            "neigh_rule": "邻域点 ΔSharpe > 0（跑赢锚定）占比 ≥70%",
            "search_p95": search_p95,
            "search_p95_scope": f"非对照且暴露≥{C.EXPO_FLOOR:.0%}",
            "search_n": int(len(search_vals)),
            "search_p95_all": all_search_p95,
            "search_n_all": int(len(all_search_vals)),
        },
        "candidate_pool_stats": {
            "single_all": cp["single_all"],
            "combo_all_n": cp["combo_all_n"],
            "combo_accepted_n": cp["combo_accepted_n"],
            "combo_quality_n": cp.get("combo_quality_n"),
            "combo_pool_n": cp["combo_pool_n"],
            "unique_w_n": cp.get("dedup", {}).get("unique_w_n"),
            "cores_n": len(cores),
            "single_passed": [x["label"] for x in single_passed],
            "combo_pool_passed_n": len(passed),
        },
        "multiplicity": multiplicity,
        "sleeve_control": sleeve_control,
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
            "search_n": int(len(search_vals)),
            "search_p95": search_p95,
            "search_p95_all": all_search_p95,
            "best_beat_random": beat_random,
            "best_beat_search": beat_search,
            "best_d_sharpe": br["full"]["d_sharpe"],
        },
    }
    C.dump_json(OUT_JSON, result)

    L = [
        "# V23 · 7日锁仓新研究线 · 流程第 4 步：核心三证 / 过拟合防线复核",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py` · "
        f"固定锚定 **{anchor}** · 03 步 accepted {len(passed)} 个配置 → 二段质量过滤 "
        f"{cp.get('combo_quality_n', '—')} 个 → 权重矩阵精确去重 "
        f"{cp.get('dedup', {}).get('unique_w_n', '—')} 个 → 规范化机制 key 核心机制 {len(cores)} 个"
        "（去重与二段质量过滤在 03 步完成；本步做核心三证复核 + 过拟合防线（多重比较分布 / 样本外 /"
        " 分仓对照，2026-12-30 从 03 步 §4 移入）；§11 全样本对账与 PBO 已按用户要求移除）",
        "> 所有配置均施加 7 个自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其他免费」，无双边费用。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 0. 候选池与复核范围（去重已在 03 步完成）",
        "",
        f"- 第 3 步：单指标全选 {len(cp['single_all'])} 个 + 组合层 §8 三闸 + §9 留出验收通过（accepted）"
        f"共 {cp['combo_accepted_n']} 个（全池 {cp['combo_all_n']} 个非对照配置），"
        f"再过二段质量过滤（训练段 ΔSharpe > 0 且留出段 ΔSharpe > 0 且 ≥0.5×训练段 ΔSharpe，"
        f"排除训练段好/留出段差）余 {cp.get('combo_quality_n', '—')} 个，"
        f"经「权重矩阵精确去重（w 逐元素相同视为同一策略）+ 规范化机制 key（去 @λ / 宽度闸档位 / "
        f"xs_k / hyst 阈值，两信号 hyst:0.75/0.5≡min）」去重后得到核心机制 {len(cores)} 个；"
        "本步读入该名单全量复核，不再重复去重（合并且明细见 `../03_combo_opt/_combo_opt.md` §3）。",
        "- **务实口径**：训练段 ΔSharpe 用于排序，全样本三闸与留出验收用于 accepted 筛选"
        "（留出信息已进入选择，不再视为独立留出验收）。",
        f"- **单指标筛选**：相对 BH 达 §8 闸1（暴露下限统一为 §11 的 {C.EXPO_FLOOR:.0%}，"
        f"锚定 `{anchor}` 记基准）共 {len(single_passed)} 个，按全样本夏普排序取前三；"
        "定位为对照展示，不要求相对锚定通过。",
        f"- **组合策略筛选与排序**：03 步核心机制 {len(cores)} 个全量做复核，"
        "按「核心三证通过数降序 → 训练段 ΔSharpe 降序」取前三；"
        "核心三证 = 置换 p<0.05 + 超越全搜索 P95（非对照且暴露≥13% 配置口径）"
        "+ 邻域 ≥70% 点跑赢锚定（ΔSharpe>0）；"
        "§11 全样本对账、PBO、逐年滚动、锁仓天数敏感性均已移除。",
        "",
        "## 1. 置换检验（循环平移锁定后仓位，暴露严格匹配，200 次）",
        "",
        "> 对 `_locked_decision` 得到的锁定后仓位与破锁费做 axis=0 循环平移（仅时间错位），"
        "暴露/换手/费用与实测完全一致；旧实现平移原始目标仓位再施加 7 日 FIFO 锁仓会改变平均暴露"
        "（零分布暴露仅实测的约 2/3），使 p 值偏乐观，已弃用。每个核心独立随机种子"
        "（由目标仓位矩阵哈希派生，与核心列表顺序/数量无关，重复运行稳定）。",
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
        "## 2. 过拟合防线：多重比较分布与样本外",
        "",
        f"- 搜索配置 {multiplicity['n']} 个：全样本 ΔSharpe 中位 "
        f"{multiplicity['median_d_sharpe']:+.3f} / P90 {multiplicity['p90']:+.3f} / "
        f"P95 {multiplicity['p95']:+.3f} / 最大 {multiplicity['max']:+.3f}；"
        f"训练段 ΔSharpe 中位 {multiplicity['train_median_d_sharpe']:+.3f} / "
        f"P95 {multiplicity['train_p95']:+.3f}；"
        f"OOS ΔSharpe 中位 {multiplicity['oos_median_d_sharpe']:+.3f} / "
        f"P95 {multiplicity['oos_p95']:+.3f}。",
        f"- 超越锚定 {multiplicity['beat_anchor']} 个，通过闸1（全样本）"
        f"{multiplicity['n_pass']} 个（{multiplicity['pass_rate']:.1%}），"
        f"其中留出段同样胜出锚定 {multiplicity['n_pass_oos_win']} 个；"
        f"**三闸（闸1+闸2+闸3）+ 留出验收全过（accepted）{multiplicity['n_accepted']} 个**。"
        "核心机制配置池经验分位 p 值（全样本 / 训练段，见 JSON `core[label].emp_p_full` / "
        "`emp_p_train`）与 03 步 Top 20 的闸2 三段名次、闸3 年均调仓次数，"
        "用于衡量多重比较下该 ΔSharpe 的稀有程度。",
        f"- **净值层分仓对照**：六策略等权分仓夏普 {sleeve_eq_row['sharpe']:+.3f}"
        f"（闸1 {sleeve_eq_row['verdict']}、留出 Δ {_fmt_win_oos(sleeve_eq_row)}），"
        f"前三分仓（按训练段选、含样本内偏差，仅作参考）{sleeve_top3_row['sharpe']:+.3f}。",
        "- 务实口径：训练段排序仅使用前 70% 信息，全样本三闸与后 30% 留出段用于 accepted 筛选"
        "（留出信息已进入选择，不再视为独立留出验收）；"
        f"Top 20 先过滤平均暴露 < {C.EXPO_FLOOR:.0%}（AGENTS.md §11 暴露下限，排除低仓位货基伪影），"
        "入选配置仍须通过本步置换 / 全搜索 P95 / 邻域复核，不作为上线依据。",
        f"- 同 k=2 子集 × 5 种聚合 + 4 种宽度闸全枚举 {rand['n_pairs']} 对，ΔSharpe 中位 "
        f"{np.median([x['d_sharpe'] for x in rand['pairs']]):+.3f}、"
        f"P95 {np.percentile([x['d_sharpe'] for x in rand['pairs']], 95):+.3f}；"
        f"§11 通过 {sum(x['verdict'] in ('路径A通过', '路径B通过') for x in rand['pairs'])} 对。",
        f"- 随机 2~4 子集 × 等概率 {{聚合, 宽度闸, 横截面动量}} 共 {N_RANDOM} 组：ΔSharpe 中位 "
        f"{rand['random_median']:+.3f}、P95 {rand['random_p95']:+.3f}、"
        f"§11 通过 {rand['random_pass']} 组；核心最优实测 {br['full']['d_sharpe']:+.3f} "
        f"超越 {beat_random:.0%} 随机配置。",
        f"- **全搜索多重比较阈值**：03 步全部非对照且**暴露 ≥{C.EXPO_FLOOR:.0%}** 的配置 "
        f"{len(search_vals)} 个 ΔSharpe 的 P95 = {search_p95:+.3f}（核心三证「超越全搜索 P95」"
        f"采用本阈值）；全部非对照配置 {len(all_search_vals)} 个（含暴露 <{C.EXPO_FLOOR:.0%} 者）"
        f"P95 = {all_search_p95:+.3f} 仅作参考 —— 低暴露配置靠空仓计息抬高 ΔSharpe，会虚抬阈值；"
        f"组合第 1 名 {br['full']['d_sharpe']:+.3f} 超越 {beat_search:.0%} 暴露达标配置。",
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
        ("hyst", "hyst 阈值(enter/exit)", "param"),
        ("vote", "投票阈值", "param"),
    )
    for lab in cores:
        nb = core_res[lab]["neighborhood"]
        L += [f"### {lab}", ""]
        for key, title, col in nb_specs:
            if not nb[key]:
                continue
            L += [
                C.md_table(
                    [title, "夏普", "ΔSharpe", "暴露", "跑赢锚定"],
                    [
                        [
                            x[col],
                            f"{x['sharpe']:+.3f}",
                            f"{x['d_sharpe']:+.3f}",
                            f"{x['exposure']:.1%}",
                            "✓" if x["d_sharpe"] > 0 else "✗",
                        ]
                        for x in nb[key]
                    ],
                ),
                "",
            ]

    L += [
        "## 4. 复核证据（核心三证）",
        "",
        f"> **核心三证（计票、主排序键）**：置换 p < {P_PASS:.2f}（暴露严格匹配）、"
        f"ΔSharpe 超越全搜索 P95（{search_p95:+.3f}，非对照且暴露 ≥{C.EXPO_FLOOR:.0%} 配置口径）、"
        f"参数邻域 ≥{NEIGH_PASS_MIN:.0%} 点跑赢锚定（ΔSharpe > 0）。"
        "按核心三证通过数降序 → 训练段 ΔSharpe 降序取前三。",
        "> §11 全样本对账、PBO、逐年滚动前推与锁仓天数敏感性已按用户要求移除。",
        "",
        C.md_table(
            ["核心机制"]
            + [f"核心·{k}" for k in core_res[cores[0]]["screen"]["core_checks"]]
            + ["核心通过"],
            [
                [lab]
                + [
                    "✓" if v else "✗"
                    for v in core_res[lab]["screen"]["core_checks"].values()
                ]
                + [f"{core_res[lab]['screen']['n_pass']}/{core_res[lab]['screen']['n_total']}"]
                for lab in cores
            ],
        ),
        "",
    ]
    all_perm = [core_res[lab]["perm"]["p"] for lab in cores]
    winners = [lab for lab in cores if core_res[lab]["screen"]["passed"]]
    L += [
        f"- **核心三证全过 {len(winners)}/{len(cores)} 个**："
        + ("、".join(winners) if winners else "无"),
        f"- 置换检验 p 值区间 {min(all_perm):.3f} ~ {max(all_perm):.3f}。",
        f"- 全搜索 P95 {search_p95:+.3f}（{len(search_vals)} 个暴露达标非对照配置；"
        f"含低暴露的全部 {len(all_search_vals)} 个配置 P95 = {all_search_p95:+.3f} 仅参考）/ "
        f"随机基线 P95 {rand['random_p95']:+.3f}（{N_RANDOM} 组）vs 组合第 1 名 "
        f"{br['full']['d_sharpe']:+.3f}（超越全搜索 {beat_search:.0%}、随机 {beat_random:.0%}）。",
        f"- 第 3 步 {opt.get('total_configs', '—')} 个配置、"
        "锚定事前固定为 MACD；务实口径下训练段排序 + 全样本三闸与后段验收均进入筛选，"
        "配置数量大，全样本最优仍含选择偏差。",
        "按 AGENTS.md §9 / §11，复核结果仅作研究候选，**不进每日操作报告 / 调度，不改生产参数**。",
        "",
        "## 5. 单指标前三与组合策略前三及其表现（筛选后选出）",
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
        "### 组合策略前三（三闸 + 留出验收 + 二段质量过滤通过、去重后的核心机制，按核心三证通过数 → 训练段 ΔSharpe 排序）",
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
                "核心证据(三证)",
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
    print(
        "全搜索P95(暴露达标)",
        round(search_p95, 3),
        "全搜索P95(全部)",
        round(all_search_p95, 3),
        "随机基线 P95",
        round(rand["random_p95"], 3),
        "组合第1名超越暴露达标搜索",
        round(beat_search, 3),
        "超越随机",
        round(beat_random, 3),
    )
    print(
        "去重来自 03 步：accepted",
        len(passed),
        "→ 二段质量过滤",
        cp.get("combo_quality_n"),
        "→ 核心机制",
        len(cores),
    )
    print("核心三证全过", len(winners), "/", len(cores), winners)


if __name__ == "__main__":
    main()
