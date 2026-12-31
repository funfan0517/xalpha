#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""04 步诊断探针：定死持有 vs 每年重选 vs 全篮子不挑（不改 01~03，不改 04 三硬闸结论）。

起因：2026-12-31 三硬闸重跑结果为「闸 1 全池零分布通过（p_max=0.0005）、闸 3 单年删除通过、
闸 2 排序规则留出未过」——闸 2 在「每年按训练 ΔSharpe 重选前三」假设下失败。本探针区分：
  (a) 失败主要来自「频繁按历史排名换策略」（轮动假设本身错），还是
  (b) 排序规则本身在更长持有期也没有前向区分能力（03 候选池结构问题）。

设计（事前写死，非闸判据，只作路线选择参考）：
  - 扩展窗口按自然年 cutoff（至少 4 个训练年，训练末端净化 20 根，t0 为下一年首个交易日）；
  - 两个事前规则（不做更多规则遍历，防止探针本身过拟合）：
      R1 `all_train_d`：全部可用训练历史 ΔSharpe 降序取前 3（与 04 闸 2 冻结规则一致）；
      R2 `recent_3y_d`：仅最近 3 个自然年（末端净化 20 根）ΔSharpe 降序取前 3；
  - 持有期 H ∈ {1, 2, 3} 个完整自然年（要求 cutoff 后完整 H 年都在面板内）：
      ① 定死持有：cutoff 选出 3 个后，整个 H 年等权持有不调策略名单；
      ② 每年重选：在同样这 H 年区间内，每年年初只用此前训练数据重选 3 个并持有一年；
      ③ 随机基线：每个 cutoff 在相同 H 年区间随机抽 3 个定死持有（2000 次）取平均 Δ；
      ④ 全篮子：23 个核心全部等权持有整个区间（不做选择）。
    组合收益均为成员策略日收益等权平均（各成员已含 7 日锁仓与破锁费），
    ΔSharpe = 组合夏普 − 同区间固定锚定 MACD 夏普（段内按 bar 数 365 折算，与 04 闸 2 一致）。
  - 另报训练 Δ 与未来 H 年 Δ 的横截面 Spearman 秩相关均值（衡量排名本身的持续性）。

产物（相对本文件）：_hold_vs_rotate_probe.md · _hold_vs_rotate_probe.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_hold_vs_rotate_probe.py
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

OUT_JSON = os.path.join(_HERE, "_hold_vs_rotate_probe.json")
OUT_MD = os.path.join(_HERE, "_hold_vs_rotate_probe.md")
OPT_JSON = os.path.join(_OPT, "_combo_opt.json")

HOLD_HORIZONS = (1, 2, 3)
MIN_TRAIN_YEARS = 4
PURGE = 20
RANDOM_DRAWS = 2000
SEED = 20261231
HORIZONS_RULES = ("all_train_d", "recent_3y_d")


def _rankdata(a):
    """升序名次（1=最小），无并列时与 argsort(argsort)+1 等价。"""
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(1, len(a) + 1, dtype=float)
    return r


def _spearman(x, y):
    rx, ry = _rankdata(np.asarray(x)), _rankdata(np.asarray(y))
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _stats(vals):
    a = np.asarray(vals, dtype=float)
    return {
        "n": int(len(a)),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "hit_pos": float(np.mean(a > 0.0)),
    }


def main():
    opt = json.load(open(OPT_JSON, encoding="utf-8"))
    panel = C.load_panel()
    anchor = opt["anchor"]
    cores = list(opt["candidate_pool"]["core_mechanisms"])
    D = panel["D"]
    start = panel["W"] + 1
    cost = panel["cost"]

    ret = {anchor: None}
    for lab in [anchor] + cores:
        w = panel["sig"][lab] if lab == anchor else CV.build_from_label(lab, panel)
        h, pen = C._locked_decision(w, panel, ret_cost=True)
        ret[lab] = CV._locked_port_ret(h, pen, panel)
    anc_ret = ret[anchor]

    def shp(r, idx):
        return float(cost.perf(np.cumprod(1.0 + r[idx]))["sharpe"])

    def d_of_series(r_full, idx):
        return shp(r_full, idx) - shp(anc_ret, idx)

    def basket_ret(labels):
        return np.mean(np.stack([ret[l] for l in labels]), axis=0)

    def concat_idx(segs):
        return np.concatenate([np.arange(a, b) for a, b in segs])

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

    cutoffs = []
    for i, y in enumerate(ylist):
        win_years = ylist[: i + 1]
        if len(win_years) < MIN_TRAIN_YEARS or i + 1 >= len(ylist):
            continue
        train_last_b = ybound[win_years[-1]][1] - PURGE
        train_start_a = ybound[win_years[0]][0]
        cutoffs.append(
            {
                "cutoff_year": y,
                "next_year": ylist[i + 1],
                "train_start": train_start_a,
                "train_end": train_last_b,
            }
        )

    def pick_top3(rule, cutoff, end_year_limit):
        """只用 end_year_limit 年末（减净化）之前的信息选前三。"""
        last_y = end_year_limit
        train_b = ybound[last_y][1] - PURGE
        if rule == "all_train_d":
            tr_idx = np.arange(cutoff["train_start"], train_b)
        elif rule == "recent_3y_d":
            recent_ys = [y for y in ylist if last_y - 2 <= y <= last_y]
            segs = [(ybound[y][0], ybound[y][1]) for y in recent_ys]
            segs[-1] = (segs[-1][0], segs[-1][1] - PURGE)
            tr_idx = concat_idx(segs)
        else:
            raise ValueError(rule)
        tr_d = {
            lab: d_of_series(ret[lab], tr_idx) for lab in cores
        }
        return sorted(cores, key=lambda l: (-tr_d[l], l))[:3]

    def yearly_picks(rule, cutoff, years):
        """每个持有年 y 用 y-1 年末（减净化）之前的数据重选。"""
        out = {}
        for y in years:
            out[y] = pick_top3(rule, cutoff, y - 1)
        return out

    rng = np.random.default_rng(SEED)
    result = {
        "anchor": anchor,
        "cores_n": len(cores),
        "rule": (
            "诊断探针，非过拟合闸判据；H 年完整持有窗口，"
            "各策略锁仓后日收益等权平均组合 vs 同段固定锚定 MACD 夏普差（bar 365 折算）"
        ),
        "params": {
            "hold_horizons": list(HOLD_HORIZONS),
            "min_train_years": MIN_TRAIN_YEARS,
            "purge": PURGE,
            "random_draws": RANDOM_DRAWS,
            "seed": SEED,
        },
        "rules": {},
        "basket23_by_horizon": {},
    }

    # 全篮子（23 个全等权、不挑）在同一批完整窗口的 Δ
    all_bask = basket_ret(cores)
    for h in HOLD_HORIZONS:
        segs_idx = []
        for c in cutoffs:
            end_y = c["cutoff_year"] + h
            if end_y not in ybound or c["next_year"] not in ybound:
                continue
            a = ybound[c["next_year"]][0]
            b = ybound[end_y][1]
            segs_idx.append((c, np.arange(a, b)))
        vals = [d_of_series(all_bask, idx) for _, idx in segs_idx]
        result["basket23_by_horizon"][str(h)] = {
            **_stats(vals),
            "per_cutoff": [
                {
                    "cutoff_year": c["cutoff_year"],
                    "window": f"{c['next_year']}~{c['cutoff_year'] + h}",
                    "d_sharpe": float(v),
                }
                for (c, _), v in zip(segs_idx, vals)
            ],
        }

    for rule in HORIZONS_RULES:
        r_out = {}
        for h in HOLD_HORIZONS:
            hold_list, rot_list, rand_list, ic_list = [], [], [], []
            records = []
            for c in cutoffs:
                end_y = c["cutoff_year"] + h
                if end_y not in ybound or c["next_year"] not in ybound:
                    continue
                win_years = list(range(c["next_year"], end_y + 1))
                a = ybound[win_years[0]][0]
                b = ybound[win_years[-1]][1]
                idx = np.arange(a, b)
                init3 = pick_top3(rule, c, c["cutoff_year"])
                yp = yearly_picks(rule, c, win_years)
                # 定死持有
                r_hold = basket_ret(init3)
                d_hold = d_of_series(r_hold, idx)
                # 每年重选（拼接各年所选组合的日收益）
                r_rot = np.concatenate(
                    [basket_ret(yp[y])[ybound[y][0] : ybound[y][1]] for y in win_years]
                )
                anc_cat = np.concatenate(
                    [anc_ret[ybound[y][0] : ybound[y][1]] for y in win_years]
                )
                # r_rot 拼接与 idx 对齐：由于 win_years 连续，直接用 arange(a,b) 索引长度一致
                d_rot = float(
                    cost.perf(np.cumprod(1.0 + r_rot))["sharpe"]
                    - cost.perf(np.cumprod(1.0 + anc_cat))["sharpe"]
                )
                # 随机定死持有基线
                draws = rng.random((RANDOM_DRAWS, len(cores))).argpartition(
                    3, axis=1
                )[:, :3]
                tr_arr = np.stack([ret[cores[j]][a:b] for j in range(len(cores))])
                rand_vals = []
                for dr in draws:
                    r_rand = tr_arr[dr].mean(axis=0)
                    rand_vals.append(
                        float(
                            cost.perf(np.cumprod(1.0 + r_rand))["sharpe"]
                            - cost.perf(np.cumprod(1.0 + anc_ret[a:b]))["sharpe"]
                        )
                    )
                d_rand = float(np.mean(rand_vals))
                # 训练排名 vs H 年排名的 Spearman
                tr_idx = np.arange(c["train_start"], c["train_end"])
                if rule == "recent_3y_d":
                    recent_ys = [y for y in ylist if c["cutoff_year"] - 2 <= y <= c["cutoff_year"]]
                    segs = [(ybound[y][0], ybound[y][1]) for y in recent_ys]
                    segs[-1] = (segs[-1][0], segs[-1][1] - PURGE)
                    tr_idx = concat_idx(segs)
                tr_vec = np.array([d_of_series(ret[l], tr_idx) for l in cores])
                te_vec = np.array([d_of_series(ret[l], idx) for l in cores])
                ic = _spearman(tr_vec, te_vec)

                hold_list.append(d_hold)
                rot_list.append(d_rot)
                rand_list.append(d_rand)
                ic_list.append(ic)
                records.append(
                    {
                        "cutoff_year": c["cutoff_year"],
                        "window": f"{win_years[0]}~{win_years[-1]}",
                        "init_top3": init3,
                        "hold_d": d_hold,
                        "rotate_d": d_rot,
                        "rand_hold_d": d_rand,
                        "rank_ic": ic,
                    }
                )
            hs, rs, rsamp = _stats(hold_list), _stats(rot_list), _stats(rand_list)
            r_out[str(h)] = {
                "hold": hs,
                "rotate": rs,
                "rand_hold": rsamp,
                "hold_minus_rand": float(np.mean(np.array(hold_list) - np.array(rand_list))),
                "hold_minus_rotate": float(np.mean(np.array(hold_list) - np.array(rot_list))),
                "rank_ic_mean": float(np.mean(ic_list)),
                "rank_ic_median": float(np.median(ic_list)),
                "records": records,
            }
        result["rules"][rule] = r_out

    C.dump_json(OUT_JSON, result)

    L = [
        "# 04 步诊断探针：定死持有 vs 每年重选 vs 全篮子不挑",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_hold_vs_rotate_probe.py` · "
        f"固定锚定 **{anchor}** · {len(cores)} 个核心机制 · 研究诊断，**不改变 04 步三硬闸结论**",
        "> 所有组合均为成员锁仓后日收益的等权平均（成员已含 7 日锁仓与破锁费），"
        "ΔSharpe = 组合夏普 − 同区间锚定夏普（段内按 bar 数 365 折算）。研究产物，不进每日报告 / 调度，非投资建议。",
        "",
        "## 1. 汇总对照（跨有效 cutoff 的均值 / 中位 / Δ>0 占比）",
        "",
    ]
    for rule in HORIZONS_RULES:
        L += [
            f"### 规则 `{rule}`",
            "",
            C.md_table(
                [
                    "持有期 H（年）",
                    "有效cutoff数",
                    "①定死持有 均/中位",
                    "①命中率",
                    "②每年重选 均/中位",
                    "②命中率",
                    "③随机定死 均值",
                    "④全23篮子 均值",
                    "①−②(均差)",
                    "①−③(均差)",
                    "训练vs持有 秩相关IC均值",
                ],
                [
                    [
                        h,
                        result["rules"][rule][str(h)]["hold"]["n"],
                        f"{result['rules'][rule][str(h)]['hold']['mean']:+.3f} / {result['rules'][rule][str(h)]['hold']['median']:+.3f}",
                        f"{result['rules'][rule][str(h)]['hold']['hit_pos']:.0%}",
                        f"{result['rules'][rule][str(h)]['rotate']['mean']:+.3f} / {result['rules'][rule][str(h)]['rotate']['median']:+.3f}",
                        f"{result['rules'][rule][str(h)]['rotate']['hit_pos']:.0%}",
                        f"{result['rules'][rule][str(h)]['rand_hold']['mean']:+.3f}",
                        f"{result['basket23_by_horizon'][str(h)]['mean']:+.3f}",
                        f"{result['rules'][rule][str(h)]['hold_minus_rotate']:+.3f}",
                        f"{result['rules'][rule][str(h)]['hold_minus_rand']:+.3f}",
                        f"{result['rules'][rule][str(h)]['rank_ic_mean']:+.3f}",
                    ]
                    for h in HOLD_HORIZONS
                ],
            ),
            "",
        ]
    L += [
        "## 2. 逐 cutoff 明细（规则 `all_train_d`）",
        "",
        C.md_table(
            ["规则", "cutoff", "持有区间", "初始前三", "定死持有Δ", "每年重选Δ", "随机定死Δ", "秩相关IC"],
            [
                [
                    rule,
                    r["cutoff_year"],
                    r["window"],
                    "<br>".join(r["init_top3"]),
                    f"{r['hold_d']:+.3f}",
                    f"{r['rotate_d']:+.3f}",
                    f"{r['rand_hold_d']:+.3f}",
                    f"{r['rank_ic']:+.3f}",
                ]
                for rule in HORIZONS_RULES
                for h in HOLD_HORIZONS
                for r in result["rules"][rule][str(h)]["records"]
            ],
        ),
        "",
        "> 注意：23 个核心机制本身是 03 步经全样本三闸与留出验收筛选后的幸存者池，"
        "因此「随机定死 / 全篮子」基准也带 03 预筛偏差；本对照用于比较**持有/轮动方式与排序规则**的相对效果，"
        "不构成独立于 03 的样本外证明。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print("报告:", OUT_MD)
    for rule in HORIZONS_RULES:
        for h in HOLD_HORIZONS:
            v = result["rules"][rule][str(h)]
            b = result["basket23_by_horizon"][str(h)]
            print(
                f"{rule} H={h} n={v['hold']['n']} | 定死 {v['hold']['mean']:+.3f}(中{v['hold']['median']:+.3f}) "
                f"| 每年换 {v['rotate']['mean']:+.3f} | 随机定死 {v['rand_hold']['mean']:+.3f} "
                f"| 全篮子 {b['mean']:+.3f} | 定死-换 {v['hold_minus_rotate']:+.3f} "
                f"| IC均值 {v['rank_ic_mean']:+.3f}"
            )


if __name__ == "__main__":
    main()
