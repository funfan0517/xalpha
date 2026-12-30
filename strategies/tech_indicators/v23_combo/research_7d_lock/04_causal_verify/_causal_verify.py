#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 4 步：先筛后选前三 + 过拟合防线复核。

2026-12-30 用户口径：第 3 步只出多样性候选池（单指标全选 + 每非对照机制族内验收通过者前 1/3），
本步先筛选、再排序，从通过筛选的核心机制中选出单指标前三与组合策略前三，并显性列出各自表现：
  - 单指标：相对 BH §8 闸1 通过（暴露下限统一为 §11 的 13%，含锚定基准），按全样本夏普排序取前三，
    定位为对照展示，不要求相对锚定通过；
  - 组合策略：doc/_strategy_rule.md §8 三闸 + §9 留出验收全过（accepted），去重核心机制后全量做
    复核，按「核心三证通过数降序 → 训练段 ΔSharpe 降序」取前三。

核心三证（2026-12-30 精简，去除与准入/彼此重复的票）：
  1. 置换检验 p<0.05：循环平移**锁定后仓位与破锁费**（暴露/换手/费用与实测完全一致，仅时间错位）；
  2. 超越全搜索 P95：以 03 步全部非对照配置（1173 个）的 ΔSharpe 经验 P95 为阈值，
     对搜索空间多重比较做真实修正（另列 200 组随机机制配置 P95 作参考）；
  3. 参数邻域 ≥70% 通过 §11：平台 vs 尖峰，与其余证据近乎正交（支持 hyst / vote / 聚合 / 闸 / xs / λ）。
辅助展示（不计票）：§11 全样本（与第 3 步 accepted 同闸1 口径；accepted 另含闸2/闸3/后段验收）。
已删除两道耗时且不计票的辅助诊断：逐年滚动前推、锁仓天数敏感性（2026-12-30 用户要求）。
另新增 PBO（Bailey & López de Prado CSCV 组合交叉验证，K=10 块、C(10,5)=252 组合、
每块丢弃头部 10 交易日隔离 7 日锁仓跨块结转），在 1168 个可重建配置的全搜索空间上给出
「样本内最优配置在样本外跌破中位数」的概率，直接量化多重选参过拟合程度。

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
import tempfile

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
NEIGH_PASS_MIN = 0.70  # 邻域表通过 §11 的最低占比
PBO_K = 10  # CSCV 时间块数
PBO_PURGE = 10  # 每块丢弃头部交易日数，隔离 7 日 FIFO 锁仓跨块结转
PBO_FAMS = ("agg", "vote", "gate", "xs", "ensemble")  # 可由 build_from_label 重建的搜索空间
PBO_CACHE = os.path.join(tempfile.gettempdir(), "xalpha_v23_7d_lock_pbo_ret.npz")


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


def _pbo_universe():
    """PBO 搜索空间：03 步中可由 `build_from_label` 重建的全部非对照配置（1168 个）。"""
    opt = json.load(open(OPT_JSON, encoding="utf-8"))
    return [x["label"] for x in opt["cands"] if x["family"] in PBO_FAMS]


def pbo_returns(panel, labels):
    """计算全搜索空间的预热后日收益矩阵 R (N, T)，按标签+口径指纹缓存到临时目录。"""
    key = hashlib.md5(
        (
            "v2|"
            + "|".join(labels)
            + f"|{panel['D']}|{panel['C']}|{panel['idx'][-1]}"
            + f"|lock={C.MIN_HOLD_DAYS}|fee={C.FEE_SIDE}|redeem={C.REDEEM_FEE_7D}"
            + f"|mom={CO.MOM_WIN}|caliber={C.CALIBER}"
        ).encode()
    ).hexdigest()
    if os.path.exists(PBO_CACHE):
        z = np.load(PBO_CACHE)
        if str(z["key"]) == key and z["R"].shape[0] == len(labels):
            return z["R"], key
    rows = []
    for lab in labels:
        w = build_from_label(lab, panel)
        rows.append(C.eval_signal(w, panel)["ret"])
    R = np.asarray(rows, dtype=np.float32)
    try:
        np.savez_compressed(PBO_CACHE, R=R, key=np.array(key))
    except OSError:
        pass
    return R, key


def pbo_cscv(R, K=PBO_K, purge=PBO_PURGE):
    """Bailey & López de Prado CSCV：K 块组合交叉验证估算 PBO。

    遍历 C(K, K/2) 个「半样本训练 / 其余测试」组合：每块丢弃头部 purge 个交易日
    （隔离 7 日 FIFO 锁仓跨块结转，即 purge/embargo），训练段 Sharpe 最优配置在
    测试段全配置中的分位转入 logit；PBO = P(logit < 0)，即样本内冠军样本外
    跌破中位数的概率。
    """
    import itertools

    N, T = R.shape
    edges = np.linspace(0, T, K + 1).astype(int)
    blocks = [np.arange(edges[i] + purge, edges[i + 1]) for i in range(K)]
    nb, sb, ssb = [], [], []
    for idx in blocks:
        x = R[:, idx].astype(np.float64)
        nb.append(x.shape[1])
        sb.append(x.sum(axis=1))
        ssb.append((x * x).sum(axis=1))

    def _sharpe(sel):
        n = sum(nb[b] for b in sel)
        s = sum(sb[b] for b in sel)
        ss = sum(ssb[b] for b in sel)
        mean = s / n
        var = np.maximum(ss / n - mean * mean, 1e-18)
        return mean / np.sqrt(var)

    combos = list(itertools.combinations(range(K), K // 2))
    logits, ranks = [], []
    for is_blocks in combos:
        oos_blocks = [b for b in range(K) if b not in is_blocks]
        sh_is = _sharpe(is_blocks)
        sh_oos = _sharpe(oos_blocks)
        winner = int(np.argmax(sh_is))
        order = np.argsort(sh_oos, kind="stable")
        rank_win = int(np.searchsorted(sh_oos[order], sh_oos[winner], side="right"))
        p_rank = min(max(rank_win / N, 1.0 / (N + 1)), 1.0 - 1.0 / (N + 1))
        logits.append(float(np.log(p_rank / (1.0 - p_rank))))
        ranks.append(p_rank)
    logits = np.asarray(logits)
    ranks = np.asarray(ranks)
    return {
        "method": "CSCV (Bailey & Lopez de Prado)",
        "n_configs": int(N),
        "n_days": int(T),
        "k_blocks": int(K),
        "purge_days": int(purge),
        "n_combos": int(len(combos)),
        "pbo": float(np.mean(logits < 0)),
        "median_logit": float(np.median(logits)),
        "median_oos_rank": float(np.median(ranks)),
        "mean_oos_rank": float(np.mean(ranks)),
        "share_oos_top_third": float(np.mean(ranks >= 2.0 / 3.0)),
        "share_oos_bottom_third": float(np.mean(ranks <= 1.0 / 3.0)),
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
    """核心三证（置换 p<0.05、超越全搜索 P95、邻域 ≥70% 通过 §11）+ §11 全样本对账展示。

    2026-12-30 用户要求删除两道耗时且不计票的辅助诊断（逐年滚动、锁仓天数敏感性）；
    §11 全样本保留为展示（与第 3 步 accepted 同闸1 口径；accepted 另含闸2/闸3/后段验收）。
    """
    perm = core["perm"]
    nb = [x for rows in core["neighborhood"].values() for x in rows]
    ok = lambda tag: tag in ("路径A通过", "路径B通过")  # noqa: E731
    core_checks = {
        "置换p<0.05": perm["p"] < P_PASS,
        "超越全搜索P95": perm["obs"] > search_p95,
        "邻域≥70%": bool(nb)
        and sum(ok(x["verdict"]) for x in nb) / len(nb) >= NEIGH_PASS_MIN,
    }
    aux_checks = {"§11全样本": ok(core["full"]["verdict"])}
    return {
        "core_checks": core_checks,
        "aux_checks": aux_checks,
        "n_pass": sum(core_checks.values()),
        "n_total": len(core_checks),
        "n_aux_pass": sum(aux_checks.values()),
        "n_aux_total": len(aux_checks),
        "passed": all(core_checks.values()),
    }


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
        and by_label[lab].get("gate1")
        and by_label[lab].get("gate2")
        and by_label[lab].get("gate3")
        and by_label[lab]["exposure"] >= C.EXPO_FLOOR - 1e-9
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
    cores_all = list(cores)  # 全部去重核心机制均做核心三证 + §11 全样本对账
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
            "无核心机制可进入置换 / 全搜索阈值 / 邻域复核。",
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
        core_res[label] = {
            "full": {kk: vv for kk, vv in ev.items() if kk != "w"},
            "perm": perm,
            "neighborhood": neigh,
        }
    rand = random_pair_baseline(panel, anchor_s, bh, np.random.default_rng(SEED + 1000))
    search_vals = np.array(
        [
            x["d_sharpe"]
            for x in opt["cands"]
            if x["family"] in ("agg", "vote", "gate", "xs", "ensemble", "blend")
        ]
    )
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
    pbo_labels = _pbo_universe()
    R_pbo, _pbo_key = pbo_returns(panel, pbo_labels)
    pbo_res = pbo_cscv(R_pbo)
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
            "aux_checks": ["§11全样本"],
            "p_pass": P_PASS,
            "neigh_pass_min": NEIGH_PASS_MIN,
            "search_p95": search_p95,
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
        "pbo": pbo_res,
        "random_baseline": {
            "n_pairs": rand["n_pairs"],
            "pairs": rand["pairs"],
            "random_median": rand["random_median"],
            "random_p95": rand["random_p95"],
            "random_pass": rand["random_pass"],
            "n_random": len(rand["random"]),
            "search_n": int(len(search_vals)),
            "search_p95": search_p95,
            "best_beat_random": beat_random,
            "best_beat_search": beat_search,
            "best_d_sharpe": br["full"]["d_sharpe"],
        },
    }
    C.dump_json(OUT_JSON, result)

    L = [
        "# V23 · 7日锁仓新研究线 · 流程第 4 步：先筛后选前三 + 过拟合防线复核",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py` · "
        f"固定锚定 **{anchor}** · 候选池三闸 + 留出验收全过 {len(passed)} 个配置，"
        f"去重核心机制 {len(cores)} 个（全量做核心三证 + §11 全样本对账 + PBO）",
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
        f"按 λ 族去重到核心机制 {len(cores)} 个并全量做复核，"
        "按「核心三证通过数降序 → 训练段 ΔSharpe 降序」取前三；"
        "核心三证 = 置换 p<0.05 + 超越全搜索 P95 + 邻域 ≥70% 通过 §11；"
        "§11 全样本降级为辅助展示（不计票）；逐年滚动、锁仓天数敏感性已移除。",
        "",
        "## 1. 置换检验（循环平移锁定后仓位，暴露严格匹配，200 次）",
        "",
        "> 对 `_locked_decision` 得到的锁定后仓位与破锁费做 axis=0 循环平移（仅时间错位），"
        "暴露/换手/费用与实测完全一致；旧实现平移原始目标仓位再施加 7 日 FIFO 锁仓会改变平均暴露"
        "（零分布暴露仅实测的约 2/3），使 p 值偏乐观，已弃用。每个核心独立随机种子。",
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
        "## 2. 多重比较与选参过拟合（全搜索 P95 + 随机基线参考 + PBO）",
        "",
        f"- 同 k=2 子集 × 5 种聚合 + 4 种宽度闸全枚举 {rand['n_pairs']} 对，ΔSharpe 中位 "
        f"{np.median([x['d_sharpe'] for x in rand['pairs']]):+.3f}、"
        f"P95 {np.percentile([x['d_sharpe'] for x in rand['pairs']], 95):+.3f}；"
        f"§11 通过 {sum(x['verdict'] in ('路径A通过', '路径B通过') for x in rand['pairs'])} 对。",
        f"- 随机 2~4 子集 × 等概率 {{聚合, 宽度闸, 横截面动量}} 共 {N_RANDOM} 组：ΔSharpe 中位 "
        f"{rand['random_median']:+.3f}、P95 {rand['random_p95']:+.3f}、"
        f"§11 通过 {rand['random_pass']} 组；核心最优实测 {br['full']['d_sharpe']:+.3f} "
        f"超越 {beat_random:.0%} 随机配置。",
        f"- **全搜索多重比较阈值**：03 步全部非对照配置 {len(search_vals)} 个 ΔSharpe 的 "
        f"P95 = {search_p95:+.3f}（核心三证「超越全搜索 P95」采用本阈值，而非 200 组随机基线）；"
        f"组合第 1 名 {br['full']['d_sharpe']:+.3f} 超越 {beat_search:.0%} 全搜索配置。",
        "",
        "### 2.1 PBO（CSCV 组合交叉验证）",
        "",
        f"- 搜索空间：03 步可重建的非对照配置 {pbo_res['n_configs']} 个；预热后 "
        f"{pbo_res['n_days']} 个交易日切 {pbo_res['k_blocks']} 块，每块丢弃头部 "
        f"{pbo_res['purge_days']} 交易日隔离 7 日 FIFO 锁仓跨块结转，遍历 "
        f"C({pbo_res['k_blocks']},{pbo_res['k_blocks'] // 2})={pbo_res['n_combos']} 个训练/测试半样组合。",
        f"- **PBO = {pbo_res['pbo']:.1%}**（样本内 Sharpe 冠军在样本外跌破中位数的组合占比）；"
        f"中位 logit {pbo_res['median_logit']:+.2f}，冠军样本外分位中位 "
        f"{pbo_res['median_oos_rank']:.1%}、均值 {pbo_res['mean_oos_rank']:.1%}；"
        f"进入前 1/3 占 {pbo_res['share_oos_top_third']:.1%}、后 1/3 占 "
        f"{pbo_res['share_oos_bottom_third']:.1%}。PBO 越高越说明样本内选优靠拟合噪声；"
        "该指标针对全搜索空间，与单配置的置换/邻域证据互补。",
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

    L += [
        "## 4. 复核证据（核心三证 + §11 全样本对账）",
        "",
        f"> **核心三证（计票、主排序键）**：置换 p < {P_PASS:.2f}（暴露严格匹配）、"
        f"ΔSharpe 超越全搜索 P95（{search_p95:+.3f}）、"
        f"参数邻域 ≥{NEIGH_PASS_MIN:.0%} 通过 §11。"
        "按核心三证通过数降序 → 训练段 ΔSharpe 降序取前三。",
        "> **辅助展示（不计票）**：§11 全样本（与第 3 步 accepted 同闸1 口径；accepted 另含闸2/闸3/后段验收）。"
        "逐年滚动前推与锁仓天数敏感性已按用户要求移除。",
        "",
        C.md_table(
            ["核心机制"]
            + [f"核心·{k}" for k in core_res[cores[0]]["screen"]["core_checks"]]
            + [f"辅助·{k}" for k in core_res[cores[0]]["screen"]["aux_checks"]]
            + ["核心通过", "辅助通过"],
            [
                [lab]
                + [
                    "✓" if v else "✗"
                    for v in core_res[lab]["screen"]["core_checks"].values()
                ]
                + [
                    "✓" if v else "✗"
                    for v in core_res[lab]["screen"]["aux_checks"].values()
                ]
                + [
                    f"{core_res[lab]['screen']['n_pass']}/{core_res[lab]['screen']['n_total']}",
                    f"{core_res[lab]['screen']['n_aux_pass']}/{core_res[lab]['screen']['n_aux_total']}",
                ]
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
        f"- 全搜索 P95 {search_p95:+.3f}（{len(search_vals)} 个非对照配置）/ 随机基线 P95 "
        f"{rand['random_p95']:+.3f}（{N_RANDOM} 组）vs 组合第 1 名 "
        f"{br['full']['d_sharpe']:+.3f}（超越全搜索 {beat_search:.0%}、随机 {beat_random:.0%}）。",
        f"- PBO（PBO 可重建搜索空间 {pbo_res['n_configs']} 个配置）= {pbo_res['pbo']:.1%}，"
        f"中位 logit {pbo_res['median_logit']:+.2f}。",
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
        "### 组合策略前三（三闸 + 留出验收通过的核心机制，按核心三证通过数 → 训练段 ΔSharpe 排序）",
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
        "全搜索P95",
        round(search_p95, 3),
        "随机基线 P95",
        round(rand["random_p95"], 3),
        "组合第1名超越全搜索",
        round(beat_search, 3),
        "超越随机",
        round(beat_random, 3),
    )
    print(
        "PBO",
        round(pbo_res["pbo"], 3),
        "中位 logit",
        round(pbo_res["median_logit"], 3),
        f"({pbo_res['n_configs']} 配置 × {pbo_res['n_combos']} 组合)",
    )
    print("核心三证全过", len(winners), "/", len(cores), winners)


if __name__ == "__main__":
    main()
