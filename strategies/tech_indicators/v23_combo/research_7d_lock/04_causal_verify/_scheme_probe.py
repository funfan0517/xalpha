#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 04 步探索：过拟合防线排序方案的多种候选对照（不改 01~03 产物）。

2026-12-30 用户口径：03 步候选池已冻结，问题变成「04 步的三证计票 → 训练段 ΔSharpe
排序退化成了比 ΔSharpe，且 8/23 通过偏多」。本脚本不改 03 步任何产物，只基于
03 步 `_combo_opt.json` 与 04 步 `_causal_verify.json` 对 23 个核心机制尝试多种
排序/验证方案并做对照，产出 `_scheme_probe.md` / `_scheme_probe.json`：

  A. 排序方案（同一份 23 个机制，比较各自选出的前三）：
     1. 现行：三证通过数 → 训练段 ΔSharpe
     2. 全样本 ΔSharpe（退化参照）
     3. OOS ΔSharpe（伪装成留出验收的参照）
     4. 年度最差 ΔSharpe（maximin）
     5. 年度胜率（正 Δ 年份占比）
     6. 2 年块最差 ΔSharpe
     7. 全样本三段最差 ΔSharpe（d_seg 最小值）
     8. 年度块 bootstrap 入选频率（稳定性选择）
     9. 邻域衰减比（邻域中位 Δ / 峰值 Δ）
  B. 验证诊断：
     - 选择感知零分布：所有 23 个机制 + 锚定同相位循环平移锁定后仓位（保持配置间
       相关性），看零分布下「最大 ΔSharpe」与「Δ > 全搜索 P95 的个数」的分布；
     - 基准事实：全池 1173 配置训练/OOS ΔSharpe 的分布与相关性。
  C. 排序方案的前向检验（walk-forward）：只用截止年及以前的窗口计算各方案的
     排序，看被选出的 top1 / top3 在下一年的 ΔSharpe —— 比较哪套排序（而非哪套
     数字）更稳。注意 23 个机制本身是用全样本选出来的，这项比较只用于排序方案间
     的相对对照。

不改 01/02/03 步，不改生产参数；研究产物，不进每日操作报告 / 调度（AGENTS §9/§11）。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_scheme_probe.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
_OPT = os.path.join(_RES, "03_combo_opt")
for _p in (_HERE, _RES, _V23, _OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _causal_verify as CV  # noqa: E402
import _locked_common as C  # noqa: E402
import _combo_opt as CO  # noqa: E402

OUT_MD = os.path.join(_HERE, "_scheme_probe.md")
OUT_JSON = os.path.join(_HERE, "_scheme_probe.json")
OPT_JSON = os.path.join(_OPT, "_combo_opt.json")
CV_JSON = os.path.join(_HERE, "_causal_verify.json")
SEED = 20261230
B_BOOT = 400
B_NULL = 300
B_WF = 200


def md_table(header, rows):
    lines = ["| " + " | ".join(str(h) for h in header) + " |"]
    lines.append("|" + "---|" * len(header))
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main():
    opt = json.load(open(OPT_JSON, encoding="utf-8"))
    cv = json.load(open(CV_JSON, encoding="utf-8"))
    panel = C.load_panel()
    cores = list(cv["cores"])
    anchor = opt["anchor"]
    by_label = {x["label"]: x for x in opt["cands"]}
    labels = [anchor] + cores

    # ---- 1. 日收益（7 日锁仓 → 组合日收益，与 eval_signal 逐行一致） ----
    ret = {}
    prep = {}
    for lab in labels:
        w = CO.build_from_label(lab, panel)
        h, pen = C._locked_decision(w, panel, ret_cost=True)
        ret[lab] = CV._locked_port_ret(h, pen, panel)
        W_ret, _w_exec = C._LC._lag_positions(h, panel)
        pen_ret = np.zeros_like(pen)
        D0, W0, lag0 = panel["D"], panel["W"], panel["lag"]
        if D0 > W0 + lag0:
            pen_ret[W0 + lag0 :] = pen[W0 : D0 - lag0]
        prep[lab] = (W_ret, pen_ret)

    def port_from_prep(wret, prent):
        step = np.where(
            panel["prev_active"],
            wret * panel["ret"] + (1.0 - wret) * panel["cash"] - prent,
            0.0,
        )
        return np.nansum(np.where(panel["prev_active"], step, 0.0), axis=1) / panel["C"]

    # 校验快速口径与 _locked_port_ret 一致
    for lab in labels[:3]:
        pr_fast = port_from_prep(*prep[lab])
        assert np.allclose(pr_fast, ret[lab], atol=1e-12), lab

    start0 = panel["W"] + 1
    D = panel["D"]
    idx = list(panel["idx"])
    ymask = np.array([d.year for d in idx])

    def shp(lab, a=start0, b=None):
        b = D if b is None else b
        r = ret[lab][a:b]
        if len(r) < 2:
            return 0.0
        eq = np.cumprod(1.0 + r)
        return float(panel["cost"].perf(eq, dates=idx[a:b])["sharpe"])

    # 年度有效区间（预热后且每年 >=60 根）
    yb = []
    for y in sorted(set(ymask[start0:])):
        rows = np.where((ymask == y) & (np.arange(D) >= start0))[0]
        if len(rows) >= 60:
            yb.append((int(y), int(rows[0]), int(rows[-1]) + 1))
    year_anchor = {y: shp(anchor, a, b) for y, a, b in yb}

    # 每个机制：年度 ΔSharpe
    yearly = {lab: {} for lab in cores}
    for lab in cores:
        for y, a, b in yb:
            yearly[lab][y] = shp(lab, a, b) - year_anchor[y]

    # 2 年块 Δ
    blocks2 = []
    for k in range(0, len(yb) - 1, 2):
        blocks2.append((yb[k][0], yb[k][1], yb[k + 1][2]))
    blk2 = {lab: [] for lab in cores}
    for lab in cores:
        for y0, a, b in blocks2:
            blk2[lab].append(shp(lab, a, b) - shp(anchor, a, b))

    # 频数/分位等特征
    feats = {}
    for lab in cores:
        x = by_label[lab]
        dy = yearly[lab]
        vals = list(dy.values())
        w2 = blk2[lab]
        nb_rows = [r for rows in cv["core"][lab]["neighborhood"].values() for r in rows]
        nb_ds = [r["d_sharpe"] for r in nb_rows]
        peak = x["d_sharpe"]
        feats[lab] = {
            "full_d": x["d_sharpe"],
            "train_d": x["train"]["d_sharpe"],
            "oos_d": x["oos"]["d_sharpe"],
            "n_pass": (cv["core"][lab].get("screen") or {}).get(
                "n_pass",
                int(sum((cv["core"][lab].get("indicators") or {}).values())),
            ),
            "perm_p": cv["core"][lab]["perm"]["p"],
            "seg3_min": min(x["d_seg"]),
            "year_win": sum(v > 0 for v in vals) / len(vals),
            "year_med": float(np.median(vals)),
            "year_min": float(np.min(vals)),
            "year_n": len(vals),
            "blk2_win": sum(v > 0 for v in w2) / len(w2),
            "blk2_med": float(np.median(w2)),
            "blk2_min": float(np.min(w2)),
            "nb_med": float(np.median(nb_ds)) if nb_ds else float("nan"),
            "nb_min": float(np.min(nb_ds)) if nb_ds else float("nan"),
            "nb_ratio": float(np.median(nb_ds) / peak) if nb_ds and peak > 0 else float("nan"),
            "nb_pass_share": sum(v > 0 for v in nb_ds) / len(nb_ds) if nb_ds else float("nan"),
        }

    # ---- 2. 年度块 bootstrap 稳定性选择（各年块有放回抽样，重排 top3） ----
    Rfull = np.vstack([ret[anchor]] + [ret[lab] for lab in cores])
    year_rows = [np.arange(a, b) for (_y, a, b) in yb]
    rng = np.random.default_rng(SEED + 1)
    freq_top3 = {lab: 0 for lab in cores}
    freq_top1 = {lab: 0 for lab in cores}
    boot_med = {lab: [] for lab in cores}
    ny = len(year_rows)
    for _ in range(B_BOOT):
        samp = rng.integers(0, ny, size=ny)
        cols = np.concatenate([year_rows[k] for k in samp])
        sub = Rfull[:, cols]
        mu = sub.mean(axis=1)
        sd = sub.std(axis=1, ddof=1)
        sh = mu / np.maximum(sd, 1e-12) * np.sqrt(252.0)
        d = sh[1:] - sh[0]
        order = np.argsort(-d)
        for j in order[:3]:
            freq_top3[cores[int(j)]] += 1
        freq_top1[cores[int(order[0])]] += 1
        for j, lab in enumerate(cores):
            boot_med[lab].append(float(d[j]))
    for lab in cores:
        feats[lab]["boot_top3"] = freq_top3[lab] / B_BOOT
        feats[lab]["boot_top1"] = freq_top1[lab] / B_BOOT
        feats[lab]["boot_med_d"] = float(np.median(boot_med[lab]))

    # ---- 3. 选择感知零分布：同相位循环平移全部机制 + 锚定 ----
    rng2 = np.random.default_rng(SEED + 2)
    shifts = rng2.integers(60, D - 60, size=B_NULL)
    prep_core = [prep[lab] for lab in cores]
    prep_anc = prep[anchor]
    null_max = []
    null_cnt_p95 = []
    null_cnt_pos = []
    search_p95 = cv["screen_rules"]["search_p95"]
    obs_ds = np.array([by_label[lab]["d_sharpe"] for lab in cores])
    obs_max = float(obs_ds.max())
    obs_cnt_p95 = int((obs_ds > search_p95).sum())
    obs_cnt_pos = int((obs_ds > 0).sum())
    for s in shifts:
        wa, pa = prep_anc
        anc_sh = shp_prep = None
        pr = port_from_prep(np.roll(wa, int(s), axis=0), np.roll(pa, int(s), axis=0))
        eq = np.cumprod(1.0 + pr[start0:D])
        anc_sh = float(panel["cost"].perf(eq, dates=idx[start0:D])["sharpe"])
        ds = []
        for w, p in prep_core:
            pr = port_from_prep(np.roll(w, int(s), axis=0), np.roll(p, int(s), axis=0))
            eq = np.cumprod(1.0 + pr[start0:D])
            sc = float(panel["cost"].perf(eq, dates=idx[start0:D])["sharpe"])
            ds.append(sc - anc_sh)
        ds = np.array(ds)
        null_max.append(float(ds.max()))
        null_cnt_p95.append(int((ds > search_p95).sum()))
        null_cnt_pos.append(int((ds > 0).sum()))
    null_max = np.array(null_max)
    null_cnt_p95 = np.array(null_cnt_p95)
    null_cnt_pos = np.array(null_cnt_pos)
    p_max = float((np.sum(null_max >= obs_max) + 1) / (len(null_max) + 1))
    p_cnt = float((np.sum(null_cnt_p95 >= obs_cnt_p95) + 1) / (len(null_cnt_p95) + 1))

    # ---- 4. 现有全池事实 ----
    non_ctrl = ("agg", "vote", "gate", "xs", "ensemble", "blend")
    pool = [x for x in opt["cands"] if x["family"] in non_ctrl]
    tr = np.array([x["train"]["d_sharpe"] for x in pool])
    oo = np.array([x["oos"]["d_sharpe"] for x in pool if x.get("oos")])
    fu = np.array([x["d_sharpe"] for x in pool])
    pool_fact = {
        "n": len(pool),
        "train_pos_share": float(np.mean(tr > 0)),
        "oos_pos_share": float(np.mean(oo > 0)),
        "train_median": float(np.median(tr)),
        "oos_median": float(np.median(oo)),
        "train_oos_spearman": float(
            np.corrcoef(
                np.argsort(np.argsort(tr[: len(oo)])),
                np.argsort(np.argsort(oo)),
            )[0, 1]
        ),
    }

    # ---- 5. 各排序方案 top3 ----
    def ranked(keyf, reverse=True):
        return sorted(cores, key=keyf, reverse=reverse)

    schemes = {}
    schemes["S0 现行(三证通过数→训练Δ)"] = ranked(
        lambda l: (feats[l]["n_pass"], feats[l]["train_d"])
    )
    schemes["S1 全样本ΔSharpe"] = ranked(lambda l: feats[l]["full_d"])
    schemes["S2 OOS ΔSharpe"] = ranked(lambda l: feats[l]["oos_d"])
    schemes["S3 年度最差Δ(maximin)"] = ranked(
        lambda l: (feats[l]["year_min"], feats[l]["year_med"])
    )
    schemes["S4 年度胜率"] = ranked(
        lambda l: (feats[l]["year_win"], feats[l]["year_med"])
    )
    schemes["S5 2年块最差Δ"] = ranked(
        lambda l: (feats[l]["blk2_min"], feats[l]["blk2_med"])
    )
    schemes["S6 三段最差Δ"] = ranked(
        lambda l: (feats[l]["seg3_min"], feats[l]["full_d"])
    )
    schemes["S7 bootstrap入选频率"] = ranked(
        lambda l: (feats[l]["boot_top3"], feats[l]["boot_top1"], feats[l]["year_med"])
    )
    schemes["S8 邻域衰减比"] = ranked(
        lambda l: (feats[l]["nb_ratio"], feats[l]["year_med"])
    )
    schemes["S9 年度胜率≥60%→最差Δ"] = ranked(
        lambda l: (
            1 if feats[l]["year_win"] >= 0.6 else 0,
            feats[l]["year_min"],
            feats[l]["year_med"],
        )
    )

    # ---- 6. 排序方案 walk-forward 前向检验 ----
    ylist = [y for y, _a, _b in yb]
    ybound = {y: (a, b) for y, a, b in yb}

    def seg3_worst(lab, a, b):
        n = b - a
        cuts = [0, int(n * 0.3), int(n * 0.6), n]
        vals = []
        for k in range(3):
            s0, s1 = a + cuts[k], a + cuts[k + 1]
            if s1 - s0 < 2:
                continue
            vals.append(shp(lab, s0, s1) - shp(anchor, s0, s1))
        return min(vals) if vals else -9.9

    cutoffs = []
    for i in range(len(ylist) - 1):
        win_years = ylist[: i + 1]
        if len(win_years) < 4:
            continue
        a = ybound[win_years[0]][0]
        b = ybound[win_years[-1]][1]
        cutoffs.append((ylist[i], win_years, a, b, ylist[i + 1]))

    wf = {}
    wf_records = {}
    scheme_fns_wf = {
        "W1 窗口ΔSharpe": lambda f: (f["win_d"],),
        "W2 窗口最差年Δ": lambda f: (f["min_year"], f["med_year"]),
        "W3 窗口年度胜率": lambda f: (f["year_win"], f["med_year"]),
        "W4 窗口三段最差Δ": lambda f: (f["seg3_min"], f["win_d"]),
        "W5 窗口bootstrap频率": lambda f: (f["boot_top3"], f["min_year"], f["med_year"]),
    }
    for name in scheme_fns_wf:
        wf[name] = {"top1": [], "top3": []}
        wf_records[name] = []

    all_next = {}
    for Y, win_years, a, b, next_y in cutoffs:
        R_win = np.vstack(
            [ret[anchor][a:b]] + [ret[lab][a:b] for lab in cores]
        )
        yrw = [ybound[y] for y in win_years]
        yr_rows = [np.arange(ya, yb_) for ya, yb_ in yrw]
        # 窗口内 bootstrap
        rngw = np.random.default_rng(SEED + 10 + Y)
        freq3 = {lab: 0 for lab in cores}
        nwy = len(yr_rows)
        for _ in range(B_WF):
            samp = rngw.integers(0, nwy, size=nwy)
            cols = np.concatenate([yr_rows[k] - a for k in samp])
            sub = R_win[:, cols]
            mu = sub.mean(axis=1)
            sd = sub.std(axis=1, ddof=1)
            sh = mu / np.maximum(sd, 1e-12) * np.sqrt(252.0)
            d = sh[1:] - sh[0]
            for j in np.argsort(-d)[:3]:
                freq3[cores[int(j)]] += 1
        wf_f = {}
        for lab in cores:
            dvals = [yearly[lab][y] for y in win_years]
            wf_f[lab] = {
                "win_d": shp(lab, a, b) - shp(anchor, a, b),
                "min_year": float(np.min(dvals)),
                "med_year": float(np.median(dvals)),
                "year_win": sum(v > 0 for v in dvals) / len(dvals),
                "seg3_min": seg3_worst(lab, a, b),
                "boot_top3": freq3[lab] / B_WF,
            }
        # 下一年 Δ（所有机制）
        next_vals = {lab: yearly[lab][next_y] for lab in cores}
        all_next.setdefault("means", []).append(float(np.mean(list(next_vals.values()))))
        for name, fn in scheme_fns_wf.items():
            order = sorted(cores, key=lambda l: fn(wf_f[l]), reverse=True)
            t1 = order[0]
            t3 = order[:3]
            top3_next = float(np.mean([next_vals[l] for l in t3]))
            wf[name]["top1"].append(next_vals[t1])
            wf[name]["top3"].append(top3_next)
            wf_records[name].append(
                {
                    "cutoff": Y,
                    "top1": t1,
                    "top1_next_d": next_vals[t1],
                    "top3": t3,
                    "top3_next_d_mean": top3_next,
                }
            )

    wf_summary = {}
    for name in scheme_fns_wf:
        v1 = np.array(wf[name]["top1"])
        v3 = np.array(wf[name]["top3"])
        wf_summary[name] = {
            "n_cutoffs": int(len(v1)),
            "top1_next_mean": float(v1.mean()),
            "top1_next_hit": float(np.mean(v1 > 0)),
            "top3_next_mean": float(v3.mean()),
            "top3_next_hit": float(np.mean(v3 > 0)),
            "records": wf_records[name],
        }
    next_base = float(np.mean(all_next["means"])) if all_next.get("means") else 0.0

    # ---- 7. 输出 ----
    result = {
        "seed": SEED,
        "bootstrap": B_BOOT,
        "null_shifts": B_NULL,
        "anchor": anchor,
        "cores": cores,
        "features": feats,
        "schemes_top3": {k: v[:3] for k, v in schemes.items()},
        "schemes_top5": {k: v[:5] for k, v in schemes.items()},
        "pool_fact": pool_fact,
        "null_calibration": {
            "obs_max_d": obs_max,
            "null_max_median": float(np.median(null_max)),
            "null_max_p95": float(np.percentile(null_max, 95)),
            "p_max": p_max,
            "search_p95": search_p95,
            "obs_cnt_gt_p95": obs_cnt_p95,
            "null_cnt_p95_median": float(np.median(null_cnt_p95)),
            "null_cnt_p95_p95": float(np.percentile(null_cnt_p95, 95)),
            "p_cnt": p_cnt,
            "obs_cnt_pos": obs_cnt_pos,
            "null_cnt_pos_median": float(np.median(null_cnt_pos)),
        },
        "walkforward": wf_summary,
        "walkforward_next_year_label_mean_avg": next_base,
    }
    json.dump(result, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    L = [
        "# V23 · 04 步 · 过拟合防线排序方案对照（探索，不改 01~03）",
        "",
        "> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_scheme_probe.py`"
        f" · 锚定 **{anchor}** · {len(cores)} 个核心机制来自已冻结的 03 步候选池种子 `{SEED}`",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS §9/§11）；模拟结果，非投资建议。",
        "",
        "## 1. 基准事实与诊断",
        "",
        f"- 全池非对照配置 {pool_fact['n']} 个：训练段 ΔSharpe > 0 占比 {pool_fact['train_pos_share']:.1%}"
        f"（中位 {pool_fact['train_median']:+.3f}）；OOS ΔSharpe > 0 占比 {pool_fact['oos_pos_share']:.1%}"
        f"（中位 {pool_fact['oos_median']:+.3f}）；训练/OOS Spearman 相关 {pool_fact['train_oos_spearman']:.3f}。",
        f"- 23 个核心机制全为正 ΔSharpe（{float(obs_ds.min()):+.3f} ~ {obs_max:+.3f}），"
        f"其中 {obs_cnt_pos}/{len(cores)} 个 Δ > 0、{obs_cnt_p95}/{len(cores)} 个 Δ > 全搜索 P95"
        f"({search_p95:+.3f})。",
        "",
        "### 选择感知零分布（同相位循环平移全部 23 个机制 + 锚定，保持配置间相关性，300 次）",
        "",
        f"- 观测最大 ΔSharpe = {obs_max:+.3f}；零分布最大 ΔSharpe：中位 "
        f"{np.median(null_max):+.3f} / P95 {np.percentile(null_max, 95):+.3f} → p = {p_max:.3f}。",
        f"- 观测「Δ > 全搜索 P95」个数 = {obs_cnt_p95}/{len(cores)}；零分布个数：中位 "
        f"{np.median(null_cnt_p95):.0f} / P95 {np.percentile(null_cnt_p95, 95):.0f} → p = {p_cnt:.3f}。",
        "",
        "## 2. 各排序方案选出的前三",
        "",
        "| 方案 | 第 1 | 第 2 | 第 3 |",
        "|---|---|---|---|",
    ]
    for name, order in schemes.items():
        L.append(f"| {name} | " + " | ".join(f"`{x}`" for x in order[:3]) + " |")
    L += [
        "",
        "## 3. 核心机制特征表（完整见 JSON `features`）",
        "",
        md_table(
            [
                "机制",
                "Δ全",
                "Δ训练",
                "ΔOOS",
                "三证",
                "p",
                "年度胜率",
                "年最差",
                "年Δ中位",
                "2y最差",
                "三段最差",
                "邻域衰减比",
                "bootTop3",
            ],
            [
                [
                    f"`{lab}`",
                    f"{feats[lab]['full_d']:+.3f}",
                    f"{feats[lab]['train_d']:+.3f}",
                    f"{feats[lab]['oos_d']:+.3f}",
                    feats[lab]["n_pass"],
                    f"{feats[lab]['perm_p']:.3f}",
                    f"{feats[lab]['year_win']:.0%}",
                    f"{feats[lab]['year_min']:+.3f}",
                    f"{feats[lab]['year_med']:+.3f}",
                    f"{feats[lab]['blk2_min']:+.3f}",
                    f"{feats[lab]['seg3_min']:+.3f}",
                    f"{feats[lab]['nb_ratio']:.2f}",
                    f"{feats[lab]['boot_top3']:.0%}",
                ]
                for lab in sorted(cores, key=lambda l: -feats[l]["full_d"])
            ],
        ),
        "",
        "## 4. 排序方案 walk-forward 前向检验",
        "",
        f"> 截止年 {cutoffs[0][0]} ~ {cutoffs[-1][0]}（共 {len(cutoffs)} 折）：只用窗口内数据按方案排序，"
        "看选出的 top1 / top3 在**下一年**的 ΔSharpe（vs 锚定）。"
        f"下一年全 23 个机制的平均 ΔSharpe（随机对照）= {next_base:+.3f}。"
        "23 个机制本身用全样本选出，此处只比较排序方案的相对好坏。",
        "",
        md_table(
            ["排序方案", "top1 下年均Δ", "top1 命中率", "top3 下年均Δ", "top3 命中率"],
            [
                [
                    name,
                    f"{s['top1_next_mean']:+.3f}",
                    f"{s['top1_next_hit']:.0%}",
                    f"{s['top3_next_mean']:+.3f}",
                    f"{s['top3_next_hit']:.0%}",
                ]
                for name, s in wf_summary.items()
            ],
        ),
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print("written", OUT_MD, OUT_JSON)
    print("pool fact", pool_fact)
    print("null", result["null_calibration"])
    print("top3 schemes:")
    for name, order in schemes.items():
        print(" ", name, "->", order[:3])
    print("walk-forward:")
    for name, s in wf_summary.items():
        print(
            f"  {name}: top1 {s['top1_next_mean']:+.3f} hit {s['top1_next_hit']:.0%} "
            f"| top3 {s['top3_next_mean']:+.3f} hit {s['top3_next_hit']:.0%}"
        )
    print("random baseline next-year mean", next_base)


if __name__ == "__main__":
    main()
