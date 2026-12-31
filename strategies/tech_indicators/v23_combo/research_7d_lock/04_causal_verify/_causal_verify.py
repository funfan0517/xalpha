#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 4 步：过拟合防线复核（三硬闸预注册版，2026-12-31 用户口径）。

2026-12-30 用户口径（去重前置到 03 步）：第 3 步先筛 §8 三闸 + §9 留出验收（accepted），
再过二段质量过滤，再按「权重矩阵精确去重 + 规范化机制 key」得到核心机制（单指标全选）。
2026-12-31 用户口径（三硬闸改版，替代同日早些时候的双 p 值「诚实版」）：
旧「三证计票 → 训练段 ΔSharpe 取前三」退化为比夏普；而「23 个核心 + 锚定一起平移、
p_max 与 p_cnt 同时 <0.05」又存在锚定被平移、只测 23 个不测全搜索、双统计量无主次的问题。
现改为**预注册的三道硬闸，全过才出 `combo_top3`，任一不过即 `combo_top3=[]`（不计票、不抵消）**：

  - 闸 1（主闸，全池选择感知零分布 / White Reality Check 口径）：
    范围 = 03 步仓位层非对照族（agg/vote/gate/xs/ensemble）且平均暴露 ≥13% 的配置（本期 959 个；
    排除 5 个 blend 净值层混合标签：03 的 build_from_label 对 `×sleeve_eq@λ` 递归右支未去 @λ、
    无法还原仓位层权重，且本线不改 03）；锚定 MACD **不平移**，
    每次把各配置「相对固定锚定的日超额收益序列 e_i = r_i − r_anchor」做**同相位循环平移**
    （保持配置间相关性与锁仓后序列自相关），合成 r_sim = r_anchor + roll(e_i, s)，
    主统计量 T = 全池 max ΔSharpe（对整次搜索定价）；N_NULL=2000 次固定种子平移；
    判据：p_max_full < GATE1_P_MAX(0.05)。23 个核心在固定锚定下的条件 p_max 一并给出、仅作参考。
  - 闸 2（排序规则留出有效性）：排序规则事前唯一冻结为「训练段 ΔSharpe 降序取 top3」
    （平局按标签字典序）。同时跑 ① 5 折时间序列分块净化 CV（交界各净化 20 根）与
    ② 扩展窗口按自然年滚动样本外（至少 4 个训练年、训练末端净化 20 根，下一年留出）。
    每个口径判据：规则 top3 的留出 ΔSharpe 均值 > 同折随机抽 3 个基线均值（2000 次固定种子）
    且 > 0；闸 2 要求 CV 与滚动 OOS **两个子检验都通过**。
  - 闸 3（年份集中度 / 单年删除稳健性）：评估对象固定为「冻结规则在前 70% 训练窗口选出的
    top3 等权组合」（与是否过闸 1/2 无关，保证三闸独立可报）。判据：全期 ΔSharpe > 0，且
    剔除任意单一自然年后剩余时段 ΔSharpe 仍 > 0（min_i Δ_{−i} > 0）。

其他约定：
  - 三闸全过 → 按闸 2 冻结规则输出前三（不再用三证计票或平台衰减比排序）；
    未全过 → 写明未过的闸名、`combo_top3=[]`，`overfit_check.conclusion` 为「证据不足（过拟合检验未通过）」；
  - 单策略置换 p、全搜索 P95、训练窗口参数邻域（含 agg × gate 二维联合）全部仅作诊断展示、不计票；
  - 单指标前三保留为对照展示并标注非推荐；01~03 步不改，05 步空池守卫保持生效。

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
P_PASS = 0.05  # 置换检验单侧 p 值门槛（仅诊断参考，不作通过条件）
NEIGH_PASS_MIN = 0.70  # 旧邻域判据（仅保留常量供文档对照，不再计票）
PLATEAU_RATIO = 0.50  # 邻域中位 Δ / 自身训练 Δ 的平台参考线（仅诊断）
# ---- 预注册三硬闸参数（2026-12-31 冻结，勿看结果后调整） ----
N_NULL = 2000  # 闸 1 全池选择感知零分布平移次数
NULL_SEED = 20261231  # 闸 1 随机种子
GATE1_P_MAX = 0.05  # 闸 1 唯一主判据：全池 max ΔSharpe 的经验 p 值上限
CV_FOLDS = 5  # 闸 2 分块净化 CV 折数
CV_PURGE = 20  # 闸 2 CV 交界净化根数（交易日）
WF_MIN_TRAIN_YEARS = 4  # 闸 2 滚动 OOS 最少训练自然年数
WF_PURGE = 20  # 闸 2 滚动 OOS 训练末端净化根数
RANDOM_PICKS = 2000  # 闸 2 每折随机抽 3 个基线的抽样次数
RANDOM_SEED = 20261231  # 闸 2 随机基线种子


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
    eval_panel=None,
    eval_anchor=None,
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
    ep = panel if eval_panel is None else eval_panel
    ea = anchor if eval_anchor is None else eval_anchor
    s = C.eval_signal(w, ep)
    tag, dseg, dfull, dmdd = C.verdict(s, ea)
    return {
        "sharpe": s["sharpe"],
        "d_sharpe": dfull,
        "d_seg": dseg,
        "mdd": s["mdd"],
        "d_mdd": dmdd,
        "exposure": s["exposure"],
        "turnover": s["turnover"],
        "timing": dfull - (s["const_sharpe"] - ea["const_sharpe"]),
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


def neighborhood(label, panel, anchor, bh, eval_panel=None, eval_anchor=None):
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
                for kk, vv in eval_label(
                    label,
                    panel,
                    anchor,
                    bh,
                    eval_panel=eval_panel,
                    eval_anchor=eval_anchor,
                    **kw,
                ).items()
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


def joint_plateau(label, panel, anchor, bh, eval_panel, eval_anchor):
    """二维联合邻域（训练窗口）：标签同时含聚合轴与宽度闸轴时评估 agg × gate 网格。"""
    has_gate = "->gate" in label
    has_agg = bool(re.search(r"\[(mean|min|max|pow05|pow2)(\]|->)", label))
    if not (has_gate and has_agg):
        return []
    rows = []
    for gm in GATE_NEIGH:
        for am in AGG_NEIGH:
            ev = eval_label(
                label,
                panel,
                anchor,
                bh,
                gate_mode=gm,
                agg_mode=am,
                eval_panel=eval_panel,
                eval_anchor=eval_anchor,
            )
            rows.append(
                {
                    "gate_mode": gm,
                    "agg_mode": am,
                    **{kk: vv for kk, vv in ev.items() if kk != "w"},
                }
            )
    return rows


def plateau_summary(self_train_d, nb, joint):
    """训练窗口邻域汇总（诊断展示）：衰减比 = 邻域中位 Δ / 自身 Δ。"""
    rows = [r for rs in nb.values() for r in rs] + list(joint)
    ds = [float(r["d_sharpe"]) for r in rows]
    if not ds or self_train_d <= 0:
        return {
            "self_train_d": float(self_train_d),
            "n_points": len(ds),
            "median_neigh": None,
            "min_neigh": None,
            "max_neigh": None,
            "ratio": None,
            "share_pos": None,
            "flag": "无邻域数据",
        }
    med = float(np.median(ds))
    mn = float(np.min(ds))
    mx = float(np.max(ds))
    share = float(np.mean(np.array(ds) > 0))
    ratio = med / float(self_train_d)
    flag = "平台" if (ratio >= PLATEAU_RATIO and mn >= 0) else "尖峰/不达标"
    return {
        "self_train_d": float(self_train_d),
        "n_points": len(ds),
        "median_neigh": med,
        "min_neigh": mn,
        "max_neigh": mx,
        "ratio": ratio,
        "share_pos": share,
        "flag": flag,
    }


def _shp_series(arr, idxs, cost):
    """子样本（行索引数组 idxs，可非连续）组合日收益的夏普，按 bar 数 365 折算。"""
    r = arr[idxs]
    return float(cost.perf(np.cumprod(1.0 + r))["sharpe"])


def pool_selection_null(panel, pool_labels, core_labels, anchor_label, anchor_s):
    """闸 1 零分布：固定锚定，全池日超额收益序列同相位循环平移，统计全池 max ΔSharpe。

    返回 (统计字典, {核心标签: 全期组合日收益序列}, 锚定全期组合日收益序列)。
    每次平移 r_sim_i = r_anchor + roll(e_i, s)，锚定不动；同时顺带记录 23 个核心在该零分布下的
    条件 p_max（仅作参考，不作闸 1 判据）。Sharpe 用向量化几何年化公式，与 `_cost.perf(dates=...)` 同式。
    """
    D, W = panel["D"], panel["W"]
    start = W + 1
    dates = list(panel["idx"][start:])
    years = max((dates[-1] - dates[0]).days, 1) / 365.0

    def _locked_ret(label):
        if label == anchor_label:
            w = panel["sig"][label]
        else:
            w = build_from_label(label, panel)
        h, pen = C._locked_decision(w, panel, ret_cost=True)
        return _locked_port_ret(h, pen, panel)

    def _shp_mat(R):
        r1 = R[:, 1:]
        ann = np.exp(np.log1p(r1).sum(axis=1) / years) - 1.0
        vol = np.std(r1, axis=1, ddof=1) * np.sqrt(365.0)
        return np.where(vol > 0.0, ann / vol, 0.0)

    r_anc = _locked_ret(anchor_label)
    ra = r_anc[start:]
    sh_anc = float(_shp_mat(ra[None, :])[0])

    n_pool = len(pool_labels)
    r_mat = np.empty((n_pool, D), dtype=np.float64)
    for j, lab in enumerate(pool_labels):
        r_mat[j] = _locked_ret(lab)
        if (j + 1) % 200 == 0 or j + 1 == n_pool:
            print(f"  [闸1] 锁仓收益预计算 {j + 1}/{n_pool}", flush=True)

    obs_sh = _shp_mat(r_mat[:, start:])
    obs_d_vec = obs_sh - sh_anc
    # 抽样核对向量化 Sharpe 与 `_cost.perf` 的一致性（含前段日期口径）
    chk_idx = [0, n_pool // 2, n_pool - 1]
    ref_sh = [
        panel["cost"].perf(
            np.cumprod(1.0 + r_mat[i, start:]), dates=dates
        )["sharpe"]
        for i in chk_idx
    ]
    sharpe_check_diff = max(abs(float(obs_sh[i]) - float(r)) for i, r in zip(chk_idx, ref_sh))

    E = r_mat[:, start:] - ra[None, :]
    core_set = set(core_labels)
    missing_cores = [lab for lab in core_labels if lab not in set(pool_labels)]
    if missing_cores:
        raise ValueError(f"闸 1 全池未包含核心机制（core_labels 应为 pool_labels 子集）: {missing_cores[:3]}")
    rng = np.random.default_rng(NULL_SEED)
    shifts = rng.integers(60, D - 60, size=N_NULL)
    null_max = np.full(N_NULL, -np.inf)
    null_core_max = np.full(N_NULL, -np.inf)
    chunk = 128
    for a in range(0, n_pool, chunk):
        b = min(a + chunk, n_pool)
        Ec = np.ascontiguousarray(E[a:b])
        core_mask = np.array([lab in core_set for lab in pool_labels[a:b]])
        for k, s in enumerate(shifts):
            r_sim1 = (ra[None, :] + np.roll(Ec, int(s), axis=1))[:, 1:]
            ann = np.exp(np.log1p(r_sim1).sum(axis=1) / years) - 1.0
            vol = np.std(r_sim1, axis=1, ddof=1) * np.sqrt(365.0)
            ds = np.where(vol > 0.0, ann / vol, 0.0) - sh_anc
            m = float(ds.max())
            if m > null_max[k]:
                null_max[k] = m
            if core_mask.any():
                cm = float(ds[core_mask].max())
                if cm > null_core_max[k]:
                    null_core_max[k] = cm
        print(f"  [闸1] 零分布平移分块完成 {b}/{n_pool}", flush=True)

    core_pos = [pool_labels.index(lab) for lab in core_labels]
    core_obs = obs_d_vec[core_pos]
    obs_max_i = int(np.argmax(obs_d_vec))
    obs_core_max_i = int(np.argmax(core_obs))
    ret_map = {lab: r_mat[i].copy() for i, lab in zip(core_pos, core_labels)}
    stats = {
        "n": N_NULL,
        "seed": NULL_SEED,
        "pool_n": n_pool,
        "pool_scope": "仓位层非对照族（agg/vote/gate/xs/ensemble）且平均暴露≥13%（排除 blend 净值层混合：build_from_label 无法还原 ×sleeve_eq@λ）",
        "shift": "excess_returns_same_phase_anchor_fixed",
        "obs_max_d_sharpe": float(obs_d_vec[obs_max_i]),
        "obs_max_label": pool_labels[obs_max_i],
        "null_max_median": float(np.median(null_max)),
        "null_max_p95": float(np.percentile(null_max, 95)),
        "p_max": float((np.sum(null_max >= obs_d_vec[obs_max_i]) + 1) / (N_NULL + 1)),
        "core_cond_obs_max_d_sharpe": float(core_obs[obs_core_max_i]),
        "core_cond_obs_max_label": core_labels[obs_core_max_i],
        "core_cond_null_max_median": float(np.median(null_core_max)),
        "core_cond_null_max_p95": float(np.percentile(null_core_max, 95)),
        "core_cond_p_max": float(
            (np.sum(null_core_max >= core_obs[obs_core_max_i]) + 1) / (N_NULL + 1)
        ),
        "sh_anc_check_diff": float(abs(sh_anc - anchor_s["sharpe"])),
        "sharpe_check_diff": float(sharpe_check_diff),
        "obs_pool_top5": [
            {
                "label": pool_labels[i],
                "d_sharpe": float(obs_d_vec[i]),
            }
            for i in np.argsort(-obs_d_vec)[:5]
        ],
    }
    return stats, ret_map, r_anc


def _eval_rule_folds(cores, fold_specs, d_fn, rand_seed):
    """闸 2 通用评估：冻结规则（训练 ΔSharpe 前三）逐折留出 Δ vs 随机抽 3 个基线。"""
    n_cores = len(cores)
    fold_rows = []
    for spec in fold_specs:
        tr_idx, te_idx = spec["train_idx"], spec["test_idx"]
        tr_d = {lab: d_fn(lab, tr_idx) for lab in cores}
        te_d = {lab: d_fn(lab, te_idx) for lab in cores}
        top3 = sorted(cores, key=lambda l: (-tr_d[l], l))[:3]
        rule_m = float(np.mean([te_d[l] for l in top3]))
        te_arr = np.array([te_d[l] for l in cores])
        draws = np.random.default_rng(rand_seed + spec["num"]).random(
            (RANDOM_PICKS, n_cores)
        ).argpartition(3, axis=1)[:, :3]
        rand_fold_mean = float(te_arr[draws].mean(axis=1).mean())
        all_mean = float(te_arr.mean())
        fold_rows.append(
            {
                "fold": spec["num"],
                "meta": spec["meta"],
                "top3": top3,
                "rule_test_d_mean": rule_m,
                "rand_test_d_mean": rand_fold_mean,
                "all_test_d_mean": all_mean,
            }
        )
    rule_mean = float(np.mean([r["rule_test_d_mean"] for r in fold_rows]))
    rand_mean = float(np.mean([r["rand_test_d_mean"] for r in fold_rows]))
    return {
        "n_folds": len(fold_rows),
        "rule": "train_d_sharpe_top3（训练段 ΔSharpe 降序取前 3，平局按标签字典序）",
        "rule_mean": rule_mean,
        "rand_mean": rand_mean,
        "rule_minus_rand": rule_mean - rand_mean,
        "rand_picks_per_fold": RANDOM_PICKS,
        "cv_or_wf_pass": bool(rule_mean > rand_mean and rule_mean > 0.0),
        "folds": fold_rows,
    }


def gate2_rule_validity(panel, cores, anchor_label, anchor_ret, core_rets):
    """闸 2：5 折分块净化 CV + 扩展窗口自然年滚动 OOS，两个子检验都须通过。"""
    cost = panel["cost"]
    D = panel["D"]
    start0 = panel["W"] + 1

    def _shp(lab, idxs):
        arr = anchor_ret if lab == anchor_label else core_rets[lab]
        return _shp_series(arr, idxs, cost)

    # A. 5 折分块净化 CV（与 _cv_probe 分块一致，规则冻结为训练段 ΔSharpe top3）
    edges = np.linspace(start0, D, CV_FOLDS + 1).round().astype(int)
    blocks = [(int(edges[k]), int(edges[k + 1])) for k in range(CV_FOLDS)]
    cv_specs = []
    for k, (ta, tb) in enumerate(blocks):
        train_segs = []
        for j, (a, b) in enumerate(blocks):
            if j == k:
                continue
            aa = a + (CV_PURGE if j > k else 0)
            bb = b - (CV_PURGE if j < k else 0)
            if bb - aa >= 20:
                train_segs.append((aa, bb))
        tr_idx = np.concatenate([np.arange(a, b) for a, b in train_segs])
        cv_specs.append(
            {
                "num": k + 1,
                "train_idx": tr_idx,
                "test_idx": np.arange(ta, tb),
                "meta": {"test_range": [ta, tb]},
            }
        )
    cv_res = _eval_rule_folds(
        cores,
        cv_specs,
        lambda lab, idx: _shp(lab, idx) - _shp(anchor_label, idx),
        RANDOM_SEED + 100,
    )

    # B. 扩展窗口自然年滚动 OOS（至少 4 个训练年，训练末端净化 20 根，下一年为留出）
    yrs_arr = np.array([int(d.year) for d in panel["idx"]])
    ylist = sorted(set(int(y) for y in yrs_arr[start0:] if y is not None))
    ybound = {}
    for y in ylist:
        rows = np.where(yrs_arr == y)[0]
        rows = rows[rows >= start0]
        if len(rows):
            ybound[y] = (int(rows[0]), int(rows[-1]) + 1)
    ylist = [y for y in ylist if y in ybound]
    wf_specs = []
    for i in range(len(ylist) - 1):
        win_years = ylist[: i + 1]
        if len(win_years) < WF_MIN_TRAIN_YEARS:
            continue
        train_segs = []
        for j, y in enumerate(win_years):
            a, b = ybound[y]
            if j == len(win_years) - 1:
                b -= WF_PURGE
            if b - a >= 20:
                train_segs.append((a, b))
        na, nb = ybound[ylist[i + 1]]
        wf_specs.append(
            {
                "num": len(wf_specs) + 1,
                "train_idx": np.concatenate([np.arange(a, b) for a, b in train_segs]),
                "test_idx": np.arange(na, nb),
                "meta": {
                    "cutoff_year": win_years[-1],
                    "next_year": ylist[i + 1],
                    "n_train_years": len(win_years),
                },
            }
        )
    wf_res = _eval_rule_folds(
        cores,
        wf_specs,
        lambda lab, idx: _shp(lab, idx) - _shp(anchor_label, idx),
        RANDOM_SEED + 200,
    )
    return {
        "cv": cv_res,
        "wf": wf_res,
        "passed": bool(cv_res["cv_or_wf_pass"] and wf_res["cv_or_wf_pass"]),
    }


def gate3_year_robustness(panel, core_rets, anchor_ret, rule_top3_labels, start):
    """闸 3：冻结规则训练窗口 top3 等权组合的全期与 leave-one-year-out ΔSharpe 稳健性。"""
    cost = panel["cost"]
    D = panel["D"]
    r_combo = np.mean(np.stack([core_rets[l] for l in rule_top3_labels]), axis=0)
    all_idx = np.arange(start, D)
    yrs_all = np.array([int(d.year) for d in panel["idx"]])
    yrs_keep = yrs_all[all_idx]

    def _d(idxs):
        return float(
            _shp_series(r_combo, idxs, cost) - _shp_series(anchor_ret, idxs, cost)
        )

    d_full = _d(all_idx)
    years = sorted(set(int(y) for y in yrs_keep))
    yearly_d = {}
    loo_d = {}
    for y in years:
        in_y = all_idx[yrs_keep == y]
        out_y = all_idx[yrs_keep != y]
        yearly_d[str(y)] = _d(in_y)
        loo_d[str(y)] = _d(out_y)
    min_loo = min(loo_d.values())
    pos = [v for v in yearly_d.values() if v > 0.0]
    top3_pos_share = (sum(sorted(pos, reverse=True)[:3]) / sum(pos)) if pos else None
    return {
        "target_labels": list(rule_top3_labels),
        "combo_type": "三策略日收益等权平均（各策略自身已施加 7 日锁仓与破锁费）",
        "d_full": d_full,
        "yearly_d": yearly_d,
        "loo_d": loo_d,
        "min_loo_d": min_loo,
        "min_loo_year": min(loo_d, key=loo_d.get),
        "top3_pos_year_share": top3_pos_share,
        "passed": bool(d_full > 0.0 and min_loo > 0.0),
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
    start = panel["W"] + 1
    split = int(start + (panel["D"] - start) * C.WF_TRAIN)
    train_panel = C.slice_panel(panel, start, split)
    anchor_train = C.eval_signal(panel["sig"][anchor], train_panel)

    # 第 3 步产出：单指标全选 + 组合层 accepted → 二段质量过滤 →「权重矩阵精确去重 +
    # 规范化机制 key」去重后的核心机制；去重与二段质量过滤均已在 03 步完成，
    # 本步做选择感知零分布 + 诊断复核，不再重复去重、不再计票选前三。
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
    search_vals = np.array(
        [x["d_sharpe"] for x in pool_c if x["exposure"] >= C.EXPO_FLOOR - 1e-9]
    )
    all_search_p95 = float(np.percentile(all_search_vals, 95))
    search_p95 = float(np.percentile(search_vals, 95))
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
        ev_train = eval_label(
            label,
            panel,
            anchor_train,
            bh,
            eval_panel=train_panel,
            eval_anchor=anchor_train,
        )
        # 种子由目标仓位矩阵哈希派生：与核心列表顺序/数量无关，重复运行稳定
        perm = perm_test(label, panel, anchor_s, bh, np.random.default_rng(SEED + _seed_of(label)))
        neigh = neighborhood(
            label,
            panel,
            anchor_s,
            bh,
            eval_panel=train_panel,
            eval_anchor=anchor_train,
        )
        joint = joint_plateau(label, panel, anchor_s, bh, train_panel, anchor_train)
        plateau = plateau_summary(ev_train["d_sharpe"], neigh, joint)
        core_res[label] = {
            "full": {kk: vv for kk, vv in ev.items() if kk != "w"},
            "train_window": {kk: vv for kk, vv in ev_train.items() if kk != "w"},
            "perm": perm,
            "neighborhood": neigh,
            "joint": joint,
            "plateau": plateau,
            "indicators": {
                "perm_p_lt_005": perm["p"] < P_PASS,
                "delta_gt_search_p95": perm["obs"] > search_p95,
                "plateau_ratio_ge_05": (
                    plateau["ratio"] is not None
                    and plateau["ratio"] >= PLATEAU_RATIO
                ),
                "plateau_worst_ge_0": (
                    plateau["min_neigh"] is not None and plateau["min_neigh"] >= 0
                ),
            },
            "emp_p_full": _emp_p(by_label[label]["d_sharpe"], all_search_vals),
            "emp_p_train": _emp_p(by_label[label]["train"]["d_sharpe"], train_all),
        }
        print(f"  [诊断] 核心置换与邻域完成：{label}", flush=True)
    rand = random_pair_baseline(panel, anchor_s, bh, np.random.default_rng(SEED + 1000))

    # ---- 预注册三硬闸（全过才出组合前三；任一不过即空） ----
    pos_fams = ("agg", "vote", "gate", "xs", "ensemble")
    pool_labels = [
        x["label"]
        for x in opt["cands"]
        if x["family"] in pos_fams
        and x["exposure"] >= C.EXPO_FLOOR - 1e-9
    ]
    null_res, core_rets, anchor_ret = pool_selection_null(
        panel, pool_labels, cores, anchor, anchor_s
    )
    gate1_pass = bool(null_res["p_max"] < GATE1_P_MAX)
    print(
        f"  [闸1] 全池 p_max={null_res['p_max']:.4f}（门槛<{GATE1_P_MAX}）→ {'通过' if gate1_pass else '未通过'}",
        flush=True,
    )

    gate2 = gate2_rule_validity(panel, cores, anchor, anchor_ret, core_rets)
    cost = panel["cost"]
    tr_win_idx = np.arange(start, split)
    anc_tr_sh = _shp_series(anchor_ret, tr_win_idx, cost)
    rule_train_d = {
        lab: float(_shp_series(core_rets[lab], tr_win_idx, cost) - anc_tr_sh)
        for lab in cores
    }
    rule_top3_labels = sorted(cores, key=lambda l: (-rule_train_d[l], l))[:3]
    gate2["rule_full_train_window_d"] = rule_train_d
    gate2["rule_full_train_window_top3"] = list(rule_top3_labels)

    gate3 = gate3_year_robustness(
        panel, core_rets, anchor_ret, rule_top3_labels, start
    )
    gate2_pass = bool(gate2["passed"])
    gate3_pass = bool(gate3["passed"])
    print(
        f"  [闸2] CV 规则均值 {gate2['cv']['rule_mean']:+.3f} vs 随机 {gate2['cv']['rand_mean']:+.3f} "
        f"({'过' if gate2['cv']['cv_or_wf_pass'] else '未过'})；"
        f"滚动OOS {gate2['wf']['rule_mean']:+.3f} vs 随机 {gate2['wf']['rand_mean']:+.3f} "
        f"({'过' if gate2['wf']['cv_or_wf_pass'] else '未过'}) → {'通过' if gate2_pass else '未通过'}",
        flush=True,
    )
    print(
        f"  [闸3] 全期 Δ={gate3['d_full']:+.3f}，最差单年删除 Δ={gate3['min_loo_d']:+.3f} "
        f"（删 {gate3['min_loo_year']}）→ {'通过' if gate3_pass else '未通过'}",
        flush=True,
    )

    gates_flag = {"gate1": gate1_pass, "gate2": gate2_pass, "gate3": gate3_pass}
    failed_gates = [k for k, v in gates_flag.items() if not v]
    overfit_passed = bool(all(gates_flag.values()))
    if overfit_passed:
        combo_top3_rows = [passed_by[lab] for lab in rule_top3_labels]
    else:
        combo_top3_rows = []
    combo_top3_status = (
        "三闸全过（按冻结规则：前 70% 训练窗口 ΔSharpe 前三）"
        if overfit_passed
        else f"证据不足：未通过 {'、'.join(failed_gates)}，无推荐组合前三"
    )
    failed_desc = []
    if not gate1_pass:
        failed_desc.append(
            f"闸 1（全池选择感知零分布 p_max={null_res['p_max']:.3f} ≥ {GATE1_P_MAX:.2f}）"
        )
    if not gate2_pass:
        failed_desc.append("闸 2（排序规则留出表现未同时跑赢随机基线且为正）")
    if not gate3_pass:
        failed_desc.append(
            f"闸 3（年份集中度未过：剔除单年 {gate3['min_loo_year']} 后 Δ 降至 "
            f"{gate3['min_loo_d']:+.3f}）"
        )
    obs_max_label = max(cores, key=lambda l: by_label[l]["d_sharpe"])
    obs_max_d = float(by_label[obs_max_label]["d_sharpe"])
    rvals = np.array([x["d_sharpe"] for x in rand["random"]])
    beat_random = float(np.mean(rvals < obs_max_d))
    beat_search = float(np.mean(search_vals < obs_max_d))

    aux = {}
    sp_path = os.path.join(_HERE, "_scheme_probe.json")
    if os.path.exists(sp_path):
        d = json.load(open(sp_path, encoding="utf-8"))
        aux["rolling_oos"] = {
            k: {
                "top1_next_mean": v["top1_next_mean"],
                "top1_next_hit": v["top1_next_hit"],
                "top3_next_mean": v["top3_next_mean"],
                "top3_next_hit": v["top3_next_hit"],
                "n_cutoffs": v["n_cutoffs"],
            }
            for k, v in d.get("walkforward", {}).items()
        }
        aux["rolling_oos_random_baseline"] = d.get(
            "walkforward_next_year_label_mean_avg"
        )
        aux["rolling_oos_source"] = "_scheme_probe.json"
    cvp_path = os.path.join(_HERE, "_cv_probe.json")
    if os.path.exists(cvp_path):
        d = json.load(open(cvp_path, encoding="utf-8"))
        aux["blocked_cv"] = {
            k: {
                "test_d_mean": v["test_d"]["mean"],
                "test_d_median": v["test_d"]["median"],
                "test_rank_mean": (v.get("test_rank") or {}).get("mean"),
            }
            for k, v in d.get("summary", {}).items()
        }
        aux["blocked_cv_source"] = "_cv_probe.json"

    result = {
        "anchor": anchor,
        "seed": SEED,
        "n_perm": N_PERM,
        "n_random": N_RANDOM,
        "n_null": N_NULL,
        "overfit_check": {
            "passed": overfit_passed,
            "rule": (
                f"三硬闸全过才通过：①全池({null_res['pool_n']}个)选择感知零分布 p_max<{GATE1_P_MAX:.2f}"
                "（锚定固定不平移、同相位平移超额收益序列、max ΔSharpe）；"
                f"②冻结规则(训练ΔSharpe前三)在{CV_FOLDS}折净化CV与扩展窗口滚动OOS留出均值"
                "均 > 随机抽3基线且 >0；③冻结规则训练窗口前三等权组合全期 Δ>0 且剔除任意单一年度后 Δ>0。"
                "任一不过即证据不足、combo_top3=[]"
            ),
            "conclusion": "通过" if overfit_passed else "证据不足（过拟合检验未通过）",
            "gates": gates_flag,
            "failed_gates": failed_gates,
            "failed_reasons": failed_desc,
            "p_max": null_res["p_max"],
        },
        "gate1_null": null_res,
        "gate2_rule_validity": gate2,
        "gate3_year_robustness": gate3,
        "screen_rules": {
            "primary": ["gate1_full_pool_null", "gate2_frozen_rule_cv_wf", "gate3_leave_one_year_out"],
            "frozen_rank_rule": "train_d_sharpe_top3（前 70% 训练窗口 ΔSharpe 降序取前三，平局按标签字典序）",
            "gate1_p_max": GATE1_P_MAX,
            "gate1_pool_families": ["agg", "vote", "gate", "xs", "ensemble"],
            "gate1_pool_excludes": "blend（净值层混合 5 个标签 build_from_label 不可还原）",
            "n_null": N_NULL,
            "null_seed": NULL_SEED,
            "cv_folds": CV_FOLDS,
            "cv_purge": CV_PURGE,
            "wf_min_train_years": WF_MIN_TRAIN_YEARS,
            "wf_purge": WF_PURGE,
            "random_picks": RANDOM_PICKS,
            "diagnostics_only": [
                "置换检验（单策略，未校正多重比较）",
                "全搜索 P95 阈值（参考）",
                "训练窗口参数邻域（衰减比/最差邻域，不计票）",
                "23 核心条件版固定锚定 p_max（gate1_null.core_cond_p_max，仅参考）",
            ],
            "p_pass": P_PASS,
            "plateau_ratio": PLATEAU_RATIO,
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
        "single_top3_note": "对照展示（按全样本夏普排序），非推荐",
        "combo_top3": [x["label"] for x in combo_top3_rows],
        "combo_top3_status": combo_top3_status,
        "rule_top3_reference": {
            "labels": list(rule_top3_labels),
            "note": "闸 2/闸 3 评估用的冻结规则参考前三（前 70% 训练窗口 ΔSharpe 排序）；未过三闸时非推荐",
        },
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
            "best_d_sharpe": obs_max_d,
        },
        "obs_max_core": {"label": obs_max_label, "d_sharpe": obs_max_d},
        "aux_diagnostics": aux,
    }
    C.dump_json(OUT_JSON, result)
    print(f"  [完成] JSON 已写入 {OUT_JSON}", flush=True)

    def _flag(ok):
        return "✓ 通过" if ok else "✗ 未通过"

    cv_g = gate2["cv"]
    wf_g = gate2["wf"]
    L = [
        "# V23 · 7日锁仓新研究线 · 流程第 4 步：过拟合防线复核（三硬闸预注册版）",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py` · "
        f"固定锚定 **{anchor}** · 03 步 accepted {len(passed)} 个配置 → 二段质量过滤 "
        f"{cp.get('combo_quality_n', '—')} 个 → 权重矩阵精确去重 "
        f"{cp.get('dedup', {}).get('unique_w_n', '—')} 个 → 核心机制 {len(cores)} 个",
        "> 所有配置均施加 7 个自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其他免费」，无双边费用。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 0. 候选池与三硬闸总览（预注册，2026-12-31）",
        "",
        f"- 第 3 步：单指标全选 {len(cp['single_all'])} 个 + 组合层 §8 三闸 + §9 留出验收通过（accepted）"
        f"共 {cp['combo_accepted_n']} 个（全池 {cp['combo_all_n']} 个非对照配置），"
        f"二段质量过滤后余 {cp.get('combo_quality_n', '—')} 个，"
        f"去重后核心机制 {len(cores)} 个；本步不再重复去重（明细见 `../03_combo_opt/_combo_opt.md` §3）。",
        "- **过拟合判定规则（三硬闸、不计票、不可互相抵消）**：三闸**全过**才按冻结排序规则输出组合前三；"
        "任一不过 → 结论为「证据不足（过拟合检验未通过）」且 `combo_top3=[]`，05 步空池守卫不自动接新池。",
        f"- **当前显性结论：{result['overfit_check']['conclusion']}**。"
        + (
            "未通过原因：" + "；".join(result["overfit_check"]["failed_reasons"]) + "。"
            if failed_desc
            else "三闸全部通过。"
        ),
        "",
        C.md_table(
            ["硬闸", "审什么", "预注册通过门槛", "本次结果", "是否通过"],
            [
                [
                    "闸 1（主闸）",
                    "整次搜索是否超出多重比较噪声",
                    f"全池（{null_res['pool_n']} 个）同相位平移超额收益零分布 max ΔSharpe 经验 p < {GATE1_P_MAX:.2f}（锚定固定不平移）",
                    f"观测全池 max Δ {null_res['obs_max_d_sharpe']:+.3f}，零分布中位 {null_res['null_max_median']:+.3f} / P95 {null_res['null_max_p95']:+.3f}，p_max = {null_res['p_max']:.3f}",
                    _flag(gate1_pass),
                ],
                [
                    "闸 2（规则闸）",
                    "冻结排序规则在留出段能否选出比随机更好的机制",
                    f"{CV_FOLDS} 折净化 CV（净化 {CV_PURGE} 根）与扩展窗口滚动 OOS（训练末净化 {WF_PURGE} 根）**两个子检验都**满足：规则 top3 留出 Δ 均值 > 随机抽 3 基线且 > 0",
                    f"CV：{cv_g['rule_mean']:+.3f} vs 随机 {cv_g['rand_mean']:+.3f}（{cv_g['n_folds']} 折）；滚动 OOS：{wf_g['rule_mean']:+.3f} vs 随机 {wf_g['rand_mean']:+.3f}（{wf_g['n_folds']} 折）",
                    _flag(gate2_pass),
                ],
                [
                    "闸 3（稳健闸）",
                    "超额是否只靠个别年份撑起",
                    "冻结规则前 70% 训练窗口 top3 等权组合：全期 ΔSharpe > 0 且剔除任意单一自然年后 ΔSharpe 均 > 0",
                    f"全期 Δ {gate3['d_full']:+.3f}；最差单年删除 Δ {gate3['min_loo_d']:+.3f}（删 {gate3['min_loo_year']}）",
                    _flag(gate3_pass),
                ],
            ],
        ),
        "",
        f"- 闸 2 冻结排序规则：`train_d_sharpe_top3`（{gate2['cv']['rule']}）。"
        "闸 3 评估对象固定为该规则在前 70% 训练窗口选出的前三，与闸 1/2 是否通过无关，保证三闸独立可报。",
        "- **诊断不计票**：单策略置换 p、全搜索 P95、训练窗口参数邻域（含二维联合）、23 核心条件版 p_max、"
        "以及随机组合参考分布均只在 §4 / §1.1 展示，不进通过条件、不排序。",
        "",
        "## 1. 闸 1（主闸）：全池选择感知零分布（固定锚定，2000 次）",
        "",
        f"> 零分布构造：取 03 步仓位层非对照族（agg/vote/gate/xs/ensemble）且平均暴露 ≥{C.EXPO_FLOOR:.0%} 的配置（{null_res['pool_n']} 个；"
        "排除 5 个 blend 净值层混合配置——03 的 `build_from_label` 对 `×sleeve_eq@λ` 递归时未剥离 `@λ` 无法还原其仓位层权重，本线不改 03），"
        f"各算锁仓后组合日收益 r_i 与相对固定锚定 `{anchor}` 的日超额收益 e_i = r_i − r_anchor。"
        "每次随机抽一个共同位移 s∈[60, D−60]，对全部配置同步循环平移 e_i（保持截面相关性、自相关与锁仓后序列形态），"
        "合成 r_sim_i = r_anchor + roll(e_i, s)，减去固定不变的锚定全期夏普得到 ΔSharpe_i(s)。"
        "主统计量只取一个：**T = max_i ΔSharpe_i(s)**，自动给「从全池挑出最好者」的选择偏差定价（White Reality Check 口径）。",
        "",
        f"- 全池观测最大 ΔSharpe = **{null_res['obs_max_d_sharpe']:+.3f}**（`{null_res['obs_max_label']}`）；"
        f"{null_res['n']} 次平移下全池 max 零分布中位 {null_res['null_max_median']:+.3f}、P95 {null_res['null_max_p95']:+.3f}；"
        f"**p_max（闸 1 判据）= {null_res['p_max']:.4f}**（门槛 < {GATE1_P_MAX:.2f}）→ **{_flag(gate1_pass)}**。",
        f"- 参考（不计票）：若只在 {len(cores)} 个核心机制里取 max（固定锚定同一零分布），观测 max "
        f"{null_res['core_cond_obs_max_d_sharpe']:+.3f}（`{null_res['core_cond_obs_max_label']}`），"
        f"零分布中位 {null_res['core_cond_null_max_median']:+.3f} / P95 {null_res['core_cond_null_max_p95']:+.3f}，"
        f"条件 p_max = {null_res['core_cond_p_max']:.4f}。",
        f"- 口径核对：向量化几何年化夏普与 `cost.perf` 最大误差 {null_res['sharpe_check_diff']:.2e}，"
        f"锚定夏普差 {null_res['sh_anc_check_diff']:.2e}。注意：全池零分布只是对「配置池内的选择」定价，"
        "且 CV/滚动 OOS 仍基于已选出的 23 个核心，不能当成完全独立无前视的验收。",
        "",
        C.md_table(
            ["排名", "全池配置（零分布同口径实测 Δ）", "ΔSharpe"],
            [
                [i + 1, f"`{x['label']}`", f"{x['d_sharpe']:+.3f}"]
                for i, x in enumerate(null_res["obs_pool_top5"])
            ],
        ),
        "",
        "### 1.1 全配置池多重比较分布与样本外（参考）",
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
        f"三闸 + 留出验收全过（accepted）{multiplicity['n_accepted']} 个。",
        f"- **净值层分仓对照**：六策略等权分仓夏普 {sleeve_eq_row['sharpe']:+.3f}"
        f"（闸1 {sleeve_eq_row['verdict']}、留出 Δ {_fmt_win_oos(sleeve_eq_row)}），"
        f"前三分仓（按训练段选、含样本内偏差，仅作参考）{sleeve_top3_row['sharpe']:+.3f}。",
        f"- 随机 2~4 子集 × {{聚合, 宽度闸, 横截面动量}} 共 {N_RANDOM} 组：ΔSharpe 中位 "
        f"{rand['random_median']:+.3f}、P95 {rand['random_p95']:+.3f}；"
        f"全搜索暴露达标 P95 = {search_p95:+.3f}（{len(search_vals)} 个），全部非对照 P95 = "
        f"{all_search_p95:+.3f}（{len(all_search_vals)} 个）仅参考；核心最大实测 {obs_max_d:+.3f} "
        f"超越全搜索 {beat_search:.0%}、随机 {beat_random:.0%}。",
        "",
        "## 2. 闸 2：冻结排序规则的留出有效性",
        "",
        "> 只测一个事前冻结的规则（训练段 ΔSharpe 前三），不挑排序键。每个折的训练段与测试段都各自"
        "与**同段锚定**比较 ΔSharpe（段内按 bar 数 365 折算，拼接不重叠区间，与 `_cv_probe.py` 同口径）；"
        f"随机基线为每折从 {len(cores)} 个核心中无放回随机抽 3 个、重复 {RANDOM_PICKS} 次的留出 Δ 均值再对全折取平均。"
        "通过条件为两个子检验**同时**满足：规则留出均值 > 随机基线均值 且 > 0。",
        "",
        C.md_table(
            ["子检验", "折数", "规则 top3 留出 Δ 均值", "随机抽 3 基线均值", "差值", "是否通过"],
            [
                [
                    f"{CV_FOLDS} 折分块净化 CV（净化 {CV_PURGE} 根）",
                    cv_g["n_folds"],
                    f"{cv_g['rule_mean']:+.3f}",
                    f"{cv_g['rand_mean']:+.3f}",
                    f"{cv_g['rule_minus_rand']:+.3f}",
                    _flag(cv_g["cv_or_wf_pass"]),
                ],
                [
                    f"扩展窗口滚动 OOS（≥{WF_MIN_TRAIN_YEARS} 训练年、末端净化 {WF_PURGE} 根）",
                    wf_g["n_folds"],
                    f"{wf_g['rule_mean']:+.3f}",
                    f"{wf_g['rand_mean']:+.3f}",
                    f"{wf_g['rule_minus_rand']:+.3f}",
                    _flag(wf_g["cv_or_wf_pass"]),
                ],
            ],
        ),
        f"- **闸 2 结论：{_flag(gate2_pass)}**（CV 与滚动 OOS 须双过）。",
        "",
        "### 2.1 CV 逐折明细",
        "",
        C.md_table(
            ["折", "测试行区间", "规则选出的 top3", "规则留出 Δ", "随机基线 Δ"],
            [
                [
                    r["fold"],
                    f"{r['meta']['test_range'][0]}~{r['meta']['test_range'][1]}",
                    "<br>".join(r["top3"]),
                    f"{r['rule_test_d_mean']:+.3f}",
                    f"{r['rand_test_d_mean']:+.3f}",
                ]
                for r in cv_g["folds"]
            ],
        ),
        "",
        "### 2.2 滚动 OOS 逐折明细",
        "",
        C.md_table(
            ["折", "截止年 → 预测年（训练年数）", "规则选出的 top3", "下一年 Δ", "随机基线 Δ"],
            [
                [
                    r["fold"],
                    f"{r['meta']['cutoff_year']} → {r['meta']['next_year']}（{r['meta']['n_train_years']} 年）",
                    "<br>".join(r["top3"]),
                    f"{r['rule_test_d_mean']:+.3f}",
                    f"{r['rand_test_d_mean']:+.3f}",
                ]
                for r in wf_g["folds"]
            ],
        ),
        "",
        "## 3. 闸 3：年份集中度 / 单年删除稳健性（leave-one-year-out）",
        "",
        f"- 评估对象（冻结规则前 70% 训练窗口 ΔSharpe 前三）：`{'` / `'.join(rule_top3_labels)}`；"
        f"组合形式：{gate3['combo_type']}。",
        f"- 全期 ΔSharpe = {gate3['d_full']:+.3f}；剔除任意单一自然年后的最小 ΔSharpe = "
        f"**{gate3['min_loo_d']:+.3f}**（最脆弱年份 {gate3['min_loo_year']}）；"
        f"正贡献年份中前 3 大年份占比 = "
        + (
            f"{gate3['top3_pos_year_share']:.1%}。"
            if gate3["top3_pos_year_share"] is not None
            else "—（无正贡献年份）。"
        ),
        f"- **闸 3 结论：{_flag(gate3_pass)}**。",
        "",
        C.md_table(
            ["自然年", "该年 ΔSharpe", "剔除该年后剩余时段 ΔSharpe"],
            [
                [
                    y,
                    f"{gate3['yearly_d'][y]:+.3f}",
                    f"{gate3['loo_d'][y]:+.3f}",
                ]
                for y in sorted(gate3["yearly_d"])
            ],
        ),
        "",
        "## 4. 诊断展示（不计票、不作通过条件）",
        "",
        "### 4.1 单策略置换检验（200 次，仅参考）",
        "",
        "> 只平移单个机制的锁定后仓位、暴露严格匹配；未校正多重比较且与 ΔSharpe 高度共线，仅作分布展示。",
        "",
        C.md_table(
            ["核心机制", "实测 ΔSharpe", "实测暴露", "零分布均值", "零分布 P95", "z", "p 值"],
            [
                [
                    lab,
                    f"{core_res[lab]['perm']['obs']:+.3f}",
                    f"{core_res[lab]['perm']['exp_obs']:.1%}",
                    f"{core_res[lab]['perm']['null_mean']:+.3f}",
                    f"{core_res[lab]['perm']['null_p95']:+.3f}",
                    f"{core_res[lab]['perm']['z']:+.2f}",
                    f"{core_res[lab]['perm']['p']:.3f}",
                ]
                for lab in cores
            ],
        ),
        "",
        "### 4.2 参数邻域（训练窗口，平台 vs 尖峰）",
        "",
        "> 只在训练窗口（`slice_panel(panel, W+1, split)`）评估；衰减比 = 邻域中位 Δ / 自身训练 Δ；"
        f"参考「平台」= 衰减比 ≥ {PLATEAU_RATIO:.2f} 且最差邻域 ≥ 0，仅作诊断展示。",
        "",
        C.md_table(
            ["核心机制", "训练Δ", "邻域点数", "邻域中位Δ", "衰减比", "最差邻域", "最好邻域", "胜率", "形态"],
            [
                [
                    f"`{lab}`",
                    f"{core_res[lab]['plateau']['self_train_d']:+.3f}",
                    core_res[lab]["plateau"]["n_points"],
                    "—" if core_res[lab]["plateau"]["median_neigh"] is None
                    else f"{core_res[lab]['plateau']['median_neigh']:+.3f}",
                    "—" if core_res[lab]["plateau"]["ratio"] is None
                    else f"{core_res[lab]['plateau']['ratio']:.2f}",
                    "—" if core_res[lab]["plateau"]["min_neigh"] is None
                    else f"{core_res[lab]['plateau']['min_neigh']:+.3f}",
                    "—" if core_res[lab]["plateau"]["max_neigh"] is None
                    else f"{core_res[lab]['plateau']['max_neigh']:+.3f}",
                    "—" if core_res[lab]["plateau"]["share_pos"] is None
                    else f"{core_res[lab]['plateau']['share_pos']:.0%}",
                    core_res[lab]["plateau"]["flag"],
                ]
                for lab in cores
            ],
        ),
        "",
        "#### 逐机制邻域明细（训练窗口）",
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
        joint = core_res[lab]["joint"]
        if joint:
            L += [
                "二维联合邻域（agg × gate，训练窗口）：",
                "",
                C.md_table(
                    ["聚合模式", "宽度闸档位", "夏普", "ΔSharpe", "暴露"],
                    [
                        [
                            r["agg_mode"],
                            r["gate_mode"],
                            f"{r['sharpe']:+.3f}",
                            f"{r['d_sharpe']:+.3f}",
                            f"{r['exposure']:.1%}",
                        ]
                        for r in joint
                    ],
                ),
                "",
            ]

    all_perm = [core_res[lab]["perm"]["p"] for lab in cores]
    L += [
        "#### 4.3 诊断指标一览（不计票）",
        "",
        C.md_table(
            [
                "核心机制",
                "Δ全样本",
                "训练Δ",
                "perm p",
                "超P95",
                "邻域衰减比",
                "邻域最差",
                "平台?",
            ],
            [
                [
                    f"`{lab}`",
                    f"{by_label[lab]['d_sharpe']:+.3f}",
                    f"{by_label[lab]['train']['d_sharpe']:+.3f}",
                    f"{core_res[lab]['perm']['p']:.3f}",
                    "✓" if core_res[lab]["indicators"]["delta_gt_search_p95"] else "✗",
                    "—"
                    if core_res[lab]["plateau"]["ratio"] is None
                    else f"{core_res[lab]['plateau']['ratio']:.2f}",
                    "—"
                    if core_res[lab]["plateau"]["min_neigh"] is None
                    else f"{core_res[lab]['plateau']['min_neigh']:+.3f}",
                    core_res[lab]["plateau"]["flag"],
                ]
                for lab in cores
            ],
        ),
        "",
        f"- 置换检验 p 值区间 {min(all_perm):.3f} ~ {max(all_perm):.3f}；全搜索 P95（暴露达标）= "
        f"{search_p95:+.3f}（{len(search_vals)} 个配置）；随机基线 P95 {rand['random_p95']:+.3f}（{N_RANDOM} 组）。",
        "- 上述诊断**均不计票、不参与前三排序**；通过判定只看 §1~§3 三道硬闸。"
        "按 AGENTS.md §9 / §11，复核结果仅作研究记录，**不进每日操作报告 / 调度，不改生产参数**。",
        "",
        "## 5. 结论：单指标对照展示与组合策略",
        "",
        f"### 5.1 单指标前三（相对 BH 闸1 通过、暴露 ≥{C.EXPO_FLOOR:.0%}，按全样本夏普排序；对照展示、非推荐）",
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
        "### 5.2 组合策略",
        "",
    ]
    if combo_top3_rows:
        L += [
            C.md_table(
                [
                    "排名",
                    "配置",
                    "族",
                    "前 70% 训练窗口 Δ（闸 2 同口径）",
                    "OOS Δ",
                    "全样本夏普",
                    "ΔSharpe",
                    "暴露",
                    "邻域衰减比（仅参考）",
                ],
                [
                    [
                        i + 1,
                        x["label"],
                        x["family"],
                        f"{rule_train_d[x['label']]:+.3f}",
                        "—" if not x.get("oos") else f"{x['oos']['d_sharpe']:+.3f}",
                        f"{x['sharpe']:+.3f}",
                        f"{x['d_sharpe']:+.3f}",
                        f"{x['exposure']:.1%}",
                        "—"
                        if core_res[x["label"]]["plateau"]["ratio"] is None
                        else f"{core_res[x['label']]['plateau']['ratio']:.2f}",
                    ]
                    for i, x in enumerate(combo_top3_rows)
                ],
            ),
            "",
            "- 三闸全过，以上按冻结排序规则（训练窗口 ΔSharpe）输出，非三证计票或平台比排序。",
            "",
        ]
    else:
        L += [
            f"- **{result['overfit_check']['conclusion']}：无推荐组合前三，`combo_top3=[]`**。",
            f"- 状态说明：{combo_top3_status}。",
            "- 未通过项明细：",
            *["  - " + s for s in failed_desc],
            f"- 参考（**非推荐**）：冻结规则在前 70% 训练窗口选出的前三为 `{'` / `'.join(rule_top3_labels)}`"
            "（仅作为闸 2 / 闸 3 的固定评估对象；因三硬闸未全过，不进入 05/06 策略池）。",
            "- 23 个核心机制完整指标见 `_causal_verify.json` 的 `core`；三闸完整数值见 `gate1_null` / "
            "`gate2_rule_validity` / `gate3_year_robustness`。01~03 候选池未改，05 空池守卫保持生效。",
            "",
        ]
    L += [
        "## 6. 外部探索产物参考（`_cv_probe` / `_scheme_probe` 摘录，非本步闸判据）",
        "",
        "> 注意：以下文件是早前多规则探索产物，其 CV / walk-forward 口径与 §2 的闸 2 不完全相同"
        "（如 `_cv_probe` 同时比较 3 条规则、`_scheme_probe` 比较 5 条方案且未在训练末端净化 20 根），"
        "仅作旁证参考，闸 2 判定一律以 §2 本步自算结果为准。",
        "",
    ]
    if aux.get("blocked_cv"):
        L += [
            "### 6.1 外部 5 折分块/净化交叉验证摘录（`_cv_probe.md`）",
            "",
            C.md_table(
                ["规则", "留出Δ均值", "留出Δ中位", "留出均名次"],
                [
                    [
                        name,
                        f"{s['test_d_mean']:+.3f}",
                        f"{s['test_d_median']:+.3f}",
                        "—" if s.get("test_rank_mean") is None else f"{s['test_rank_mean']:.1f}",
                    ]
                    for name, s in aux["blocked_cv"].items()
                ],
            ),
            "",
        ]
    if aux.get("rolling_oos"):
        L += [
            "### 6.2 外部滚动样本外摘录（`_scheme_probe.md`）",
            "",
            C.md_table(
                ["排序方案", "top1 下年均Δ", "top1 命中率", "top3 下年均Δ", "top3 命中率"],
                [
                    [
                        name,
                        f"{s['top1_next_mean']:+.3f}",
                        f"{s['top1_next_hit']:.0%}",
                        f"{s['top3_next_mean']:+.3f}",
                        f"{s['top3_next_hit']:.0%}",
                    ]
                    for name, s in aux["rolling_oos"].items()
                ],
            ),
            "",
        ]
    L += [
        f"> 本步显性结论 · 过拟合检验 **{result['overfit_check']['conclusion']}**"
        f"（闸 1：{'过' if gate1_pass else '未过'} / 闸 2：{'过' if gate2_pass else '未过'} / "
        f"闸 3：{'过' if gate3_pass else '未过'}）；"
        f"单指标前三 `{' / '.join(x['label'] for x in single_top3_rows)}` 仅对照展示；"
        + (
            f"组合策略：`{' / '.join(x['label'] for x in combo_top3_rows)}`。"
            if combo_top3_rows
            else "组合策略无推荐前三（`combo_top3=[]`）。"
        ),
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print(
        "三硬闸结论:",
        {k: v for k, v in gates_flag.items()},
        "| p_max_full=",
        round(null_res["p_max"], 4),
        "| 结论:",
        result["overfit_check"]["conclusion"],
        flush=True,
    )
    print(
        "去重来自 03 步：accepted",
        len(passed),
        "→ 二段质量过滤",
        cp.get("combo_quality_n"),
        "→ 核心机制",
        len(cores),
        "| combo_top3:",
        [x["label"] for x in combo_top3_rows],
        flush=True,
    )


if __name__ == "__main__":
    main()
