#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""04 步诊断探针：路线 A「跨族篮子」无前视滚动样本外验证（不改 01~03、不改 04 三硬闸）。

背景：`_hold_vs_rotate_probe` 显示在 03 的 23 个幸存者核心里，无论每年重选还是定死持有 1~3 年，
「按历史 Δ 挑前三」都跑输「23 个全等权不挑」；但 23 个核心本身含 03 全样本/留出筛选偏差。
本探针回到 03 全部仓位层候选池（agg/vote/gate/xs/ensemble，不限 23 核心），
在 8 个扩展窗口 cutoff 上**严格只用当时训练段信息**建篮子，拼接 2019~2026 连续样本外收益检验。

事前写死的 3 条篮子规则（训练段统一准入：训练 ΔSharpe > 0 且训练段平均暴露 ≥13%，训练末端净化 20 根）：
  - BA `family_quota`：族内所有准入配置日收益等权合成族组合，再在非空族之间等权（最多 5 族，
    避免 gate 家族靠数量挤占权重）；
  - BB `all_pass_equal`：所有准入配置直接等权（不设族配额，作 BA 的对照）；
  - BC `family_top3`：族内按训练 ΔSharpe 取前 3（平局按标签字典序），选出的全部配置等权（≤15 个）。
参考基线（非规则候选）：`BD_all_pool_equal`（全池所有配置无条件等权、完全不筛，零选择信息）、
以及 `RAND`（200 条随机路径：每个 cutoff 独立随机抽 K_t 个全池配置、每年换一批，给出随机拼接 OOS Δ 分布）。

组合口径：成员策略各自的锁仓后日收益按篮子权重加权平均（策略净值层组合、日度再平衡，
成员自身已含 7 日 FIFO 锁仓与破锁费），锚定为事前固定的 MACD（同一窗口夏普差）。

产物（相对本文件）：_basket_oos_probe.md · _basket_oos_probe.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_basket_oos_probe.py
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

OUT_JSON = os.path.join(_HERE, "_basket_oos_probe.json")
OUT_MD = os.path.join(_HERE, "_basket_oos_probe.md")
OPT_JSON = os.path.join(_OPT, "_combo_opt.json")

FAMILIES = ("agg", "gate", "xs", "ensemble", "vote")
MIN_TRAIN_YEARS = 4
PURGE = 20
EXPO_FLOOR = C.EXPO_FLOOR
RAND_PATHS = 200
RAND_SEED = 20261231


def _perf_sharpe(r, cost, dates=None):
    eq = np.cumprod(1.0 + r)
    return float(cost.perf(eq, dates=dates)["sharpe"])


def main():
    opt = json.load(open(OPT_JSON, encoding="utf-8"))
    panel = C.load_panel()
    anchor = opt["anchor"]
    cost = panel["cost"]
    D, W, lag, Cn = panel["D"], panel["W"], panel["lag"], panel["C"]
    start = W + 1
    pos_fams = ("agg", "vote", "gate", "xs", "ensemble")
    pool_rows = [x for x in opt["cands"] if x["family"] in pos_fams]
    labels = [x["label"] for x in pool_rows]
    fams = [x["family"] for x in pool_rows]
    n_pool = len(labels)
    print(f"全池仓位层配置（不限暴露）{n_pool} 个，开始预计算锁仓收益与暴露", flush=True)

    r_mat = np.empty((n_pool, D), dtype=np.float64)
    expo_mat = np.empty((n_pool, D), dtype=np.float32)
    act = panel["active"]
    cnt = act.sum(axis=1)
    for j, lab in enumerate(labels):
        w = CV.build_from_label(lab, panel)
        h, pen = C._locked_decision(w, panel, ret_cost=True)
        w_ret, w_exec = C._LC._lag_positions(h, panel)
        pen_ret = np.zeros_like(pen)
        if D > W + lag:
            pen_ret[W + lag :] = pen[W : D - lag]
        step = np.where(
            panel["prev_active"],
            w_ret * panel["ret"] + (1.0 - w_ret) * panel["cash"] - pen_ret,
            0.0,
        )
        r_mat[j] = np.nansum(np.where(panel["prev_active"], step, 0.0), axis=1) / Cn
        expo_mat[j] = np.divide(
            np.where(act, w_exec, 0.0).sum(axis=1), np.maximum(cnt, 1)
        )
        if (j + 1) % 200 == 0 or j + 1 == n_pool:
            print(f"  预计算 {j + 1}/{n_pool}", flush=True)

    w_anc = panel["sig"][anchor]
    h_a, pen_a = C._locked_decision(w_anc, panel, ret_cost=True)
    anc_ret = CV._locked_port_ret(h_a, pen_a, panel)

    # 自然年边界
    yrs_arr = np.array([int(d.year) for d in panel["idx"]])
    ylist = sorted(set(int(y) for y in yrs_arr[start:]))
    ybound = {}
    for y in ylist:
        rows = np.where(yrs_arr == y)[0]
        rows = rows[rows >= start]
        if len(rows):
            ybound[y] = (int(rows[0]), int(rows[-1]) + 1)
    ylist = [y for y in ylist if y in ybound]

    folds = []
    for i, y in enumerate(ylist):
        win_years = ylist[: i + 1]
        if len(win_years) < MIN_TRAIN_YEARS or i + 1 >= len(ylist):
            continue
        a_tr, b_tr = ybound[win_years[0]][0], ybound[win_years[-1]][1] - PURGE
        next_y = ylist[i + 1]
        a_te, b_te = ybound[next_y]
        folds.append(
            {
                "cutoff_year": y,
                "next_year": next_y,
                "train_idx": np.arange(a_tr, b_tr),
                "test_idx": np.arange(a_te, b_te),
            }
        )
    print(f"有效滚动折数 {len(folds)}（测试年 {folds[0]['next_year']}~{folds[-1]['next_year']}）", flush=True)

    # 预计算每折训练段指标：ΔSharpe 与训练段平均暴露
    fold_stats = []
    for f in folds:
        ti = f["train_idx"]
        s_anc_tr = _perf_sharpe(anc_ret[ti], cost)
        tr_d = np.array(
            [_perf_sharpe(r_mat[j, ti], cost) - s_anc_tr for j in range(n_pool)]
        )
        tr_expo = np.array(
            [float(expo_mat[j, ti][cnt[ti] > 0].mean()) for j in range(n_pool)]
        )
        eligible = (tr_d > 0.0) & (tr_expo >= EXPO_FLOOR - 1e-9)
        fold_stats.append({"tr_d": tr_d, "tr_expo": tr_expo, "eligible": eligible})
        print(f"  训练统计完成 cutoff {f['cutoff_year']}（准入 {int(eligible.sum())} 个）", flush=True)

    def weights_for(rule, fidx):
        st = fold_stats[fidx]
        elig = st["eligible"]
        w = np.zeros(n_pool)
        if rule == "BA_family_quota":
            present = []
            fam_w = {}
            for fam in FAMILIES:
                idx = np.where(elig & np.array([fm == fam for fm in fams]))[0]
                if len(idx):
                    fw = np.zeros(n_pool)
                    fw[idx] = 1.0 / len(idx)
                    fam_w[fam] = fw
                    present.append(fam)
            if present:
                for fam in present:
                    w += fam_w[fam] / len(present)
        elif rule == "BB_all_pass_equal":
            idx = np.where(elig)[0]
            if len(idx):
                w[idx] = 1.0 / len(idx)
        elif rule == "BC_family_top3":
            chosen = []
            for fam in FAMILIES:
                idx = np.where(elig & np.array([fm == fam for fm in fams]))[0]
                top = sorted(
                    (int(j) for j in idx),
                    key=lambda j: (-st["tr_d"][j], labels[j]),
                )[:3]
                chosen.extend(top)
            if chosen:
                w[chosen] = 1.0 / len(chosen)
        else:
            raise ValueError(rule)
        return w

    def build_oos_series(rule):
        rets, idxs = [], []
        meta = []
        for fidx, f in enumerate(folds):
            if rule == "BD_all_pool_equal":
                w = np.full(n_pool, 1.0 / n_pool)
            elif rule == "BA_family_quota_23cores":
                # 仅参考（幸存者偏差）：23 核心等权
                w = np.zeros(n_pool)
                cset = set(opt["candidate_pool"]["core_mechanisms"])
                pos = [j for j, l in enumerate(labels) if l in cset]
                w[pos] = 1.0 / len(pos)
            else:
                w = weights_for(rule, fidx)
            ti = f["test_idx"]
            r_te = w @ r_mat[:, ti]
            rets.append(r_te)
            idxs.append(ti)
            meta.append(
                {
                    "next_year": f["next_year"],
                    "selected_n": int(np.sum(w > 0)),
                    "family_counts": {
                        fam: int(sum(1 for j in np.where(w > 0)[0] if fams[j] == fam))
                        for fam in FAMILIES
                    },
                }
            )
        r_all = np.concatenate(rets)
        i_all = np.concatenate(idxs)
        return r_all, i_all, meta

    all_test_idx = np.concatenate([f["test_idx"] for f in folds])
    dates_all = [panel["idx"][int(i)] for i in all_test_idx]
    anc_all = anc_ret[all_test_idx]
    shp_anc_all = _perf_sharpe(anc_all, cost, dates_all)

    rules_order = ["BA_family_quota", "BB_all_pass_equal", "BC_family_top3", "BD_all_pool_equal"]
    results = {}
    for rule in rules_order:
        r_all, i_all, meta = build_oos_series(rule)
        # 用真实日历日期口径算全 OOS Sharpe / MDD（与 04 其余全段口径一致）
        eq = np.cumprod(1.0 + r_all)
        m_full = cost.perf(eq, dates=dates_all)
        m_anc = cost.perf(np.cumprod(1.0 + anc_all), dates=dates_all)
        n = len(r_all)
        cuts = [0, int(n * 0.3), int(n * 0.6), n]
        d_seg = []
        for k in range(3):
            s0, s1 = cuts[k], cuts[k + 1]
            # 段内夏普用同区间 dates 子集（与 cost.perf 一致）
            sub_d = _perf_sharpe(r_all[s0:s1], cost, dates_all[s0:s1])
            sub_a = _perf_sharpe(anc_all[s0:s1], cost, dates_all[s0:s1])
            d_seg.append(float(sub_d - sub_a))
        yr_d = []
        pos = 0
        for f in folds:
            ln = len(f["test_idx"])
            seg_r = r_all[pos : pos + ln]
            seg_d = dates_all[pos : pos + ln]
            yr_d.append(
                float(
                    _perf_sharpe(seg_r, cost, seg_d)
                    - _perf_sharpe(anc_ret[f["test_idx"]], cost, seg_d)
                )
            )
            pos += ln
        # 随机基线：仅对 3 条候选规则算（对齐各折有效持仓数 K_eff = 1/Σw²）
        if rule != "BD_all_pool_equal":
            rng = np.random.default_rng(RAND_SEED)
            ks = []
            for fidx in range(len(folds)):
                w = weights_for(rule, fidx)
                eff_n = int(round(1.0 / np.sum(w * w))) if np.sum(w * w) > 0 else 1
                ks.append(max(1, min(eff_n, n_pool)))
            rand_oos = []
            for _ in range(RAND_PATHS):
                parts = []
                for fidx, f in enumerate(folds):
                    pick = rng.choice(n_pool, size=ks[fidx], replace=False)
                    parts.append(r_mat[pick][:, f["test_idx"]].mean(axis=0))
                rr = np.concatenate(parts)
                rand_oos.append(
                    _perf_sharpe(rr, cost, dates_all) - shp_anc_all
                )
            rand_oos = np.array(rand_oos)
            d_obs = float(m_full["sharpe"] - m_anc["sharpe"])
            rand_summary = {
                "median": float(np.median(rand_oos)),
                "p95": float(np.percentile(rand_oos, 95)),
                "beat_random_frac": float(np.mean(rand_oos <= d_obs)),
                "align_note": "随机基线按各折有效持仓数 K_eff=1/sum(w^2) 抽取 K_eff 个全池配置（对齐等权集中度）",
            }
        else:
            d_obs = float(m_full["sharpe"] - m_anc["sharpe"])
            rand_summary = None
        results[rule] = {
            "oos_sharpe": float(m_full["sharpe"]),
            "anchor_oos_sharpe": float(m_anc["sharpe"]),
            "oos_d_sharpe": d_obs,
            "oos_ann": float(m_full["ann"]),
            "oos_mdd": float(m_full["mdd"]),
            "d_mdd": float(m_full["mdd"] - m_anc["mdd"]),
            "d_seg": d_seg,
            "seg_ok_s11": bool(
                all(x > -0.2 for x in d_seg) and sum(1 for x in d_seg if x > 0) >= 2
            ),
            "yearly_d": {str(f["next_year"]): float(v) for f, v in zip(folds, yr_d)},
            "year_hit_pos": float(np.mean(np.array(yr_d) > 0.0)),
            "random_baseline": rand_summary,
            "fold_meta": meta,
        }
        print(
            f"{rule}: OOS Δ={d_obs:+.3f} 夏普={m_full['sharpe']:+.3f} 三段差={[round(x,2) for x in d_seg]} "
            f"年胜率={results[rule]['year_hit_pos']:.0%} 随机中位="
            f"{'—' if not rand_summary else round(rand_summary['median'], 3)}"
            f" 超越随机={ '—' if not rand_summary else round(rand_summary['beat_random_frac'], 3) }",
            flush=True,
        )

    out = {
        "anchor": anchor,
        "pool_n": n_pool,
        "pool_families": list(FAMILIES),
        "oos_years": [f["next_year"] for f in folds],
        "caliber": "成员锁仓后日收益按篮子权重加权（策略层日再平衡），训练末端净化 20 根，只用训练段筛选与定权",
        "results": results,
        "note_23core_bias": "23 核心等权篮子因 03 已用全样本与留出筛选，不在主表作为无前视证据（另见 _hold_vs_rotate_probe）",
    }
    C.dump_json(OUT_JSON, out)

    L = [
        "# 04 步诊断探针：路线 A「跨族篮子」无前视滚动样本外验证",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_basket_oos_probe.py` · "
        f"固定锚定 **{anchor}** · 03 仓位层候选池 **{n_pool}** 个（不限 23 核心、不按全样本暴露预筛）",
        "> 训练末端净化 20 根，每折只用训练段计算准入与权重；测试拼接 "
        + "~".join([str(out["oos_years"][0]), str(out["oos_years"][-1])])
        + " 共 8 个连续自然年样本外序列。研究产物，不进每日报告 / 调度，非投资建议。",
        "",
        "## 1. 三条事前篮子规则 vs 全池无条件等权对照",
        "",
        "> 统一训练准入：训练 ΔSharpe > 0 且训练段平均暴露 ≥13%。BA 族内准入全取等权、族间非空族再等权；"
        "BB 全部准入直接等权；BC 每族按训练 Δ 取前 3 再整体等权；BD 全池无条件等权（不筛，零选择信息）。",
        "",
        C.md_table(
            [
                "规则",
                "OOS 夏普",
                "锚定 OOS 夏普",
                "OOS ΔSharpe",
                "OOS 年化",
                "OOS MDD(差)",
                "OOS 三段 Δ",
                "三段容差(§11)",
                "年胜率",
                "随机基线中位/P95",
                "超越随机比例",
            ],
            [
                [
                    f"`{k}`",
                    f"{v['oos_sharpe']:+.3f}",
                    f"{v['anchor_oos_sharpe']:+.3f}",
                    f"{v['oos_d_sharpe']:+.3f}",
                    f"{v['oos_ann']:+.1%}",
                    f"{v['oos_mdd']:.1%}({v['d_mdd'] * 100:+.1f}pp)",
                    "/".join(f"{x:+.2f}" for x in v["d_seg"]),
                    "✓" if v["seg_ok_s11"] else "✗",
                    f"{v['year_hit_pos']:.0%}",
                    "—"
                    if not v["random_baseline"]
                    else f"{v['random_baseline']['median']:+.3f}/{v['random_baseline']['p95']:+.3f}",
                    "—"
                    if not v["random_baseline"]
                    else f"{v['random_baseline']['beat_random_frac']:.1%}",
                ]
                for k, v in results.items()
            ],
        ),
        "",
        "## 2. 逐年样本外 ΔSharpe",
        "",
        C.md_table(
            ["规则"] + list(results["BA_family_quota"]["yearly_d"].keys()),
            [
                [f"`{k}`"] + [f"{x:+.2f}" for x in v["yearly_d"].values()]
                for k, v in results.items()
            ],
        ),
        "",
        "## 3. 每折入选数量与族分布",
        "",
    ]
    for k in results:
        L += [
            f"- `{k}`："
            + "；".join(
                f"{m['next_year']} 选 {m['selected_n']} 个（{m['family_counts']}）"
                for m in results[k]["fold_meta"]
            ),
            "",
        ]
    L += [
        "> 口径说明：随机基线按各折有效持仓数 K_eff = 1/Σw² 从全池抽 K_eff 个配置组成对照（对齐集中度）；"
        "BD 无筛选、无参数，作零选择信息的基准。所有策略自身均已含 7 日锁仓与破锁费。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print("报告:", OUT_MD, flush=True)


if __name__ == "__main__":
    main()
