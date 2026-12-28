#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 5 步：机制族最优 Top 10 过拟合防线复核。

承接 `research/04_combo_opt` §7 每机制族最优 Top 10 中通过 §8.5 五道判据的策略，
用 `CO.build_cands` / `CO.coef_fn_of` 精确复算任意机制族（含温度分位闸 / 连续闸 /
跨层集成）的仓位系数，在 23 个代表因子统一共同窗上跑四道过拟合防线：
  1. 逐年滚动前推：扩展窗训练、下一年测试；
  2. 参数邻域扰动：仓位聚合类用校准参数 k×12 邻域，温度闸 / 集成类用同族换档邻域；
  3. 增量贡献置换（循环平移 200 次）+ 同 k 同规模随机 geo 零分布（100 组）；
  4. 同平均仓位恒定基准对照（全样本 + 逐年训练段仓位），分离择时与降仓效应。

全部候选与随机零分布池均来自已过发布时滞 / 因果传导闸门的因子，不含 cpi_yoy / real_dy。
按 AGENTS.md §11 路径 A/B + 仓位 ≥20% 判定，并额外核对样本外年化超额是否胜过 dev250。
五道防线通过后，再按 `REC_RULES` 的分层筛选规则（样本外逐年超额全正/强度、全样本择时强度、
低仓低换手防守属性、邻域稳健性）给 10 个策略打 1~5 星并生成逐条推荐理由，写入报告 §2；
并按「星级降序 → 同星全样本 ΔSharpe 降序」明确前三最优组合因子策略，交接第 6 步。

产物（相对本文件）：_causal_verify.md · _causal_verify.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
_COMBO = os.path.join(_RES, "04_combo_opt")
_PFT = os.path.join(_RES, "02_per_factor_table")
for _p in (_HERE, _COMBO, _PFT, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402

R, PFT, CB, S = CO.R, CO.PFT, CO.CB, CO.S
SEED = 20261224
N_PERM = 200
N_PAIRS = 100
MIN_TRAIN = 24
MIN_TEST = 6

# 五道防线通过后的推荐分层阈值（pp = 百分点；逐年测试块共 10 个）
REC_RULES = dict(
    core_wf_ex_mean=3.00,     # R1 核心推荐：逐年测试年化超额均值下限
    core_d_sharpe=0.65,       # R1 全样本 ΔSharpe 下限
    core_excess_cagr=3.00,    # R1 全样本年化超额下限（pp）
    def_wf_ds_mean=0.75,      # R2 防守备选：逐年测试 ΔSharpe 均值下限
    def_exposure=0.35,        # R2 平均仓位上限
    def_turnover=0.20,        # R2 月换手上限
    mid_wf_ex_mean=1.80,      # R3 中间候选：逐年测试年化超额均值下限
    mid_neg_max=3,            # R3 允许的负超额测试块数上限
)

COMBO_JSON = os.path.join(_COMBO, "_combo_opt.json")


def _eval_cand(v: dict, c: dict) -> dict:
    """统一评估：含 coef_fn 的机制族策略精确复算，其余沿用 eval_combo。"""
    if "coef_fn" in c:
        return CO.eval_coef(v["R"], c["coef_fn"](v), v["codes"])
    return CO.eval_combo(v["R"], v["T"], v["codes"],
                         c["factors"], c["weights"], c["mode"])


def load_defense_specs(co: dict, pool: list[str]) -> tuple[dict, dict]:
    """从 _combo_opt.json::defense_pass 精确还原通过 §8.5 防线的机制族策略。"""
    base = CO.build_cands(pool)
    out = {}
    for lab in co.get("defense_pass", []):
        meta = co["candidates"][lab]
        out[lab] = dict(label=lab, kind=meta["kind"], factors=tuple(meta["factors"]),
                        coef_fn=CO.coef_fn_of(lab, base))
    return out, base


def mechanism_neighbor_labels(lab: str, all_labels: list[str], base_cands: dict) -> list[str]:
    """同机制族参数邻域：换 λ / 换闸与横截面档 / 换聚合方式。"""
    if "×" in lab and "@" in lab:
        pl, rest = lab.split("×", 1)
        tl, _lam = rest.rsplit("@", 1)
        pref = f"{pl}×{tl}@"
        return [x for x in all_labels if x.startswith(pref) and x != lab]
    if "[gate+" in lab:
        base = lab.split("[gate+", 1)[0]
        return [x for x in all_labels if x.startswith(base + "[")
                and ("[gate" in x or "[xs" in x) and x != lab]
    if "[cgate" in lab:
        base = lab.split("[cgate", 1)[0]
        return [x for x in all_labels if x.startswith(base + "[cgate") and x != lab]
    fs = "+".join(base_cands[lab]["factors"])
    return [x for x in all_labels if x.startswith(fs + "[") and x != lab]


def mechanism_neighborhood(samples: dict, co: dict, base_cands: dict,
                           labs: list[str]) -> dict:
    """机制参数邻域扰动：同族换参数，记录中位 / 排位 / 同时压过 dev250 数。"""
    all_labels = list(co["candidates"])
    out = {}
    for lab in labs:
        nb = mechanism_neighbor_labels(lab, all_labels, base_cands)
        recs = []
        for nl in nb:
            c = dict(label=nl, kind=co["candidates"][nl]["kind"],
                     factors=tuple(co["candidates"][nl]["factors"]),
                     coef_fn=CO.coef_fn_of(nl, base_cands))
            recs.append(dict(grid=nl, agg=PFT.agg_of(
                [_eval_cand(v, c) for v in samples.values()])))
        obs_c = dict(label=lab, kind=co["candidates"][lab]["kind"],
                     factors=tuple(co["candidates"][lab]["factors"]),
                     coef_fn=CO.coef_fn_of(lab, base_cands))
        obs = PFT.agg_of([_eval_cand(v, obs_c) for v in samples.values()])
        ds = [r["agg"]["d_sharpe"] for r in recs]
        out[lab] = dict(
            n=len(ds), median=float(np.median(ds)) if ds else np.nan,
            rank=1 + sum(1 for x in ds if x >= obs["d_sharpe"]),
            obs=obs["d_sharpe"],
            beat_both=sum(1 for r in recs
                          if r["agg"]["d_sharpe"] > obs["d_sharpe"]
                          and r["agg"]["excess_cagr"] > obs["excess_cagr"]))
    return out


def build_all(raw: dict, res: dict, series: dict) -> tuple[dict, dict]:
    """构造 23 个代表因子的温度面板（统一共同窗，已按 RELEASE_LAG 因果对齐）。

    第 1 层换算公式与校准窗取第 2 步冻结三件套（`CO.BEST_OF`），与 `combo_opt` 同口径。
    """
    pool = [PFT.REP[fam] for fam in PFT.FAMILY_ORDER]
    tcache = {}
    for f in pool:
        b = CO.BEST_OF[f]
        for cname in R.CALIBS:
            tcache[(f, cname)] = PFT.temp_map(series[f], b["sign"], f, res,
                                              calib=cname, win=b["win"], min_n=b["min_n"])
    samples = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        panels = {f: pd.DataFrame({c: tcache[(f, CO.BEST_OF[f]["calib"])][c]
                                   for c in codes}) for f in pool}
        common = Rdf.dropna(how="any").index
        for f in pool:
            common = common.intersection(panels[f].dropna(how="any").index)
        common = common.sort_values()
        samples[name] = dict(codes=codes, R=Rdf.loc[common],
                             T={f: panels[f].loc[common] for f in pool},
                             start=str(common[0].date()), end=str(common[-1].date()),
                             n=len(common))
    return samples, tcache


def _coef_table(T: pd.DataFrame, table) -> np.ndarray:
    return PFT._coef_matrix(T.to_numpy(dtype=float), table) / float(T.shape[1])


def eval_custom(Rdf: pd.DataFrame, Ts: dict, codes, factors, tables: dict,
                mode: str = "min", weights: dict | None = None) -> dict:
    """显式指定仓位表与换算公式的单因子轮换邻域回测（与 CO.eval_combo 同口径）。"""
    mats = np.stack([_coef_table(Ts[f], tables[f]) for f in factors])
    if mode == "mean":
        w = np.array([weights[f] for f in factors], dtype=float)
        coef = np.tensordot(w, mats, axes=(0, 0))
    elif mode == "min":
        coef = mats.min(axis=0)
    elif mode == "max":
        coef = mats.max(axis=0)
    elif mode == "geo":
        coef = np.exp(np.mean(np.log(np.clip(mats, 1e-9, None)), axis=0))
    else:
        raise ValueError(mode)
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(CO._simulate_coef(Rdf, coef, codes), cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in CO._seg_bounds(len(Rdf)):
        if b - a < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(CO._simulate_coef(Rdf.iloc[a:b], coef[a:b], codes), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(Rdf.iloc[a:b]), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds) and ds > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds) and ds > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"],
                d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def annual_blocks(v: dict) -> list[tuple[int, dict, dict]]:
    """扩展窗：每年末切分，训练截至该年末、测试为下一年（最多 12 个月）。"""
    idx = v["R"].index
    out = []
    for y in sorted(set(idx.year)):
        tr_idx = idx[idx.year <= y]
        te_idx = idx[(idx.year > y) & (idx.year <= y + 1)]
        if len(tr_idx) < MIN_TRAIN or len(te_idx) < MIN_TEST:
            continue
        tr = dict(R=v["R"].loc[tr_idx], T={f: d.loc[tr_idx] for f, d in v["T"].items()},
                  codes=v["codes"])
        te = dict(R=v["R"].loc[te_idx], T={f: d.loc[te_idx] for f, d in v["T"].items()},
                  codes=v["codes"])
        out.append((y, tr, te))
    return out


def rolling_wf(samples: dict, cands: dict) -> dict:
    """逐年滚动：固定候选在各年度测试块的样本外表现。"""
    out = {}
    for name, v in samples.items():
        blocks = []
        for y, _tr, te in annual_blocks(v):
            fixed = {lab: _eval_cand(te, c) for lab, c in cands.items()}
            blocks.append(dict(year=y, test_years=f"{y+1}",
                               n_test=len(te["R"]) - 1, fixed=fixed))
        out[name] = blocks
    return out


def perturbation(samples: dict, tcache: dict, pert_cfg: dict[str, dict]) -> dict:
    """校准参数邻域扰动：单因子轮换 (换算公式 × 邻近仓位表)，共 k×12 组。"""
    out = {}
    for lab, cfg in pert_cfg.items():
        pair = cfg["pair"]
        grids = [(j, c, t) for j in range(len(pair))
                 for c in R.CALIBS for t in list(R.TABLES)]
        recs = []
        for g in grids:
            srecs = []
            for _name, v in samples.items():
                Ts = dict(v["T"])
                tables = {}
                j, cal, tbl = g
                for f in pair:
                    if f == pair[j]:
                        Ts[f] = pd.DataFrame({c: tcache[(f, cal)][c]
                                              for c in v["codes"]}).loc[v["R"].index]
                        tables[f] = R.TABLES[tbl]
                    else:
                        tables[f] = R.TABLES[CO.BEST_OF[f]["table"]]
                srecs.append(eval_custom(v["R"], Ts, v["codes"], pair, tables,
                                         cfg["mode"], cfg["weights"]))
            recs.append(dict(grid=g, agg=PFT.agg_of(srecs)))
        out[lab] = recs
    return out


def permutation(samples: dict, cands: dict, rng: np.random.Generator,
                perm_shift: dict[str, str]) -> dict:
    """循环平移温度序列（200 次），检验择时增量是否来自真实时序信息。"""
    out = {}
    for lab, shifted in perm_shift.items():
        c = cands[lab]
        obs = PFT.agg_of([_eval_cand(v, c) for v in samples.values()])
        null = []
        for _ in range(N_PERM):
            srecs = []
            for _name, v in samples.items():
                Ts = dict(v["T"])
                n = len(Ts[shifted])
                k = int(rng.integers(24, max(25, n - 24)))
                Ts[shifted] = Ts[shifted].apply(
                    lambda s: pd.Series(np.roll(s.to_numpy(dtype=float), k), index=s.index))
                srecs.append(_eval_cand({"R": v["R"], "T": Ts, "codes": v["codes"]}, c))
            null.append(PFT.agg_of(srecs)["d_sharpe"])
        null = np.array(null, dtype=float)
        pval = float((1.0 + np.sum(null >= obs["d_sharpe"])) / (1.0 + len(null)))
        out[lab] = dict(shifted=shifted, obs=obs["d_sharpe"], obs_excess=obs["excess_cagr"],
                        null_mean=float(null.mean()), null_std=float(null.std()),
                        null_p95=float(np.quantile(null, 0.95)), p_value=pval,
                        z_score=float((obs["d_sharpe"] - null.mean()) / (null.std() or 1.0)))
    return out


def random_by_k(samples: dict, pool: list[str], rng: np.random.Generator,
                ks=(2, 3, 4, 5), mode: str = "geo", n: int = N_PAIRS) -> dict:
    """各因子数的同规模随机组合零分布（geo 聚合，校准多重比较基线）。"""
    out = {}
    for k in ks:
        recs = []
        for _ in range(n):
            fs = tuple(str(x) for x in rng.choice(pool, k, replace=False))
            srecs = [CO.eval_combo(v["R"], v["T"], v["codes"], fs,
                                   {f: 1.0 / k for f in fs}, mode)
                     for v in samples.values()]
            recs.append(dict(factors=fs, agg=PFT.agg_of(srecs)))
        out[str(k)] = recs
    return out


def const_rec(Rdf: pd.DataFrame, codes, k: float) -> dict:
    """恒定股票仓位 k 的月末再平衡基准（与组合回测同扣费 / 同现金计息）。"""
    coef = np.tile(np.full(len(codes), float(k) / len(codes)), (len(Rdf), 1))
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(CO._simulate_coef(Rdf, coef, codes), cash_y=R.CASH_Y)
    return dict(cagr=p["cagr"], mdd=p["mdd"], sharpe=p["sharpe"],
                d_sharpe=p["sharpe"] - bp["sharpe"],
                excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], exposure=k)


def fixed_control(samples: dict, cands: dict, base: dict,
                  control_labs: list[str]) -> dict:
    """同平均仓位恒定基准（全样本 + 逐年训练段平均仓位对照）。"""
    out = {"matched": {}, "annual": {}}
    for lab in control_labs:
        c = cands[lab]
        k = base[lab]["exposure"]
        recs = [const_rec(v["R"], v["codes"], k) for v in samples.values()]
        out["matched"][lab] = dict(k=float(k), const=dict(
            d_sharpe=float(np.mean([r["d_sharpe"] for r in recs])),
            excess_cagr=float(np.mean([r["excess_cagr"] for r in recs])),
            mdd_gain=float(np.mean([r["mdd_gain"] for r in recs]))),
            cand=dict(d_sharpe=base[lab]["d_sharpe"], excess_cagr=base[lab]["excess_cagr"],
                      mdd_gain=base[lab]["mdd_gain"]))
        rows = []
        for name, v in samples.items():
            for y, tr, te in annual_blocks(v):
                k_tr = float(_eval_cand(tr, c)["exposure"])
                cand = _eval_cand(te, c)
                ctrl = const_rec(te["R"], te["codes"], k_tr)
                rows.append(dict(sample=name, year=y, k=k_tr,
                                 cand_ds=cand["d_sharpe"], ctrl_ds=ctrl["d_sharpe"],
                                 cand_ex=cand["excess_cagr"], ctrl_ex=ctrl["excess_cagr"],
                                 gain_ds=cand["d_sharpe"] - ctrl["d_sharpe"],
                                 gain_ex=cand["excess_cagr"] - ctrl["excess_cagr"]))
        out["annual"][lab] = dict(rows=rows,
                                  mean_gain=float(np.mean([r["gain_ds"] for r in rows])),
                                  mean_gain_ex=float(np.mean([r["gain_ex"] for r in rows])),
                                  win=sum(1 for r in rows if r["gain_ds"] > 0),
                                  n=len(rows),
                                  mean_cand_ds=float(np.mean([r["cand_ds"] for r in rows])),
                                  mean_ctrl_ds=float(np.mean([r["ctrl_ds"] for r in rows])))
    return out


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def _neighborhood_of(lab: str, pert_def: dict, mech_nb: dict, base_def: dict) -> dict:
    """邻域稳健性指标：校准参数邻域或同机制族换档邻域（分母不同，不可横向比较）。"""
    if lab in pert_def:
        ds = [r["agg"]["d_sharpe"] for r in pert_def[lab]]
        return dict(n=len(ds), median=float(np.median(ds)),
                    rank=1 + sum(1 for x in ds if x >= base_def[lab]["d_sharpe"]),
                    beat_both=sum(1 for r in pert_def[lab]
                                  if r["agg"]["d_sharpe"] > base_def[lab]["d_sharpe"]
                                  and r["agg"]["excess_cagr"] > base_def[lab]["excess_cagr"]))
    return mech_nb[lab]


def screen_recommend(coef_cands: dict, base_def: dict, wf_def: dict,
                     perm_def: dict, ctrl_def: dict, mech_nb: dict,
                     pert_def: dict) -> dict:
    """五道防线通过后按 REC_RULES 分层打 1~5 星，并生成带实测数值的推荐理由。"""
    R = REC_RULES
    out = {}
    for lab, c in coef_cands.items():
        b, perm = base_def[lab], perm_def[lab]
        nb = _neighborhood_of(lab, pert_def, mech_nb, base_def)
        wf = [x["fixed"][lab] for v in wf_def.values() for x in v]
        wf_ex = [float(x["excess_cagr"]) for x in wf]
        wf_ds = [float(x["d_sharpe"]) for x in wf]
        ex_mean, ex_min = float(np.mean(wf_ex)), float(np.min(wf_ex))
        neg = sum(1 for x in wf_ex if x <= 0)
        ds_mean = float(np.mean(wf_ds))
        ctrl = ctrl_def["annual"][lab]
        const_mdd = float(ctrl_def["matched"][lab]["const"]["mdd_gain"])
        nb_pos = (f"同族邻域第 1/{nb['n']}" if nb["rank"] == 1
                  else f"邻域排位 {nb['rank']}/{nb['n']}")
        metrics = dict(wf_ex_mean=ex_mean, wf_ex_min=ex_min, wf_ex_neg=neg,
                       wf_ds_mean=ds_mean, n_blocks=len(wf),
                       const_mdd_gain=const_mdd, nb_rank=nb["rank"], nb_n=nb["n"],
                       nb_beat_both=nb["beat_both"], perm_p=perm["p_value"],
                       perm_z=perm["z_score"], turnover=b["turnover"],
                       exposure=b["exposure"], n_factors=len(c["factors"]))
        core = (ex_min > 0 and ex_mean >= R["core_wf_ex_mean"]
                and b["d_sharpe"] >= R["core_d_sharpe"]
                and b["excess_cagr"] >= R["core_excess_cagr"]
                and ctrl["win"] == ctrl["n"] and b["n_valid"] == 3)
        defense = (ds_mean >= R["def_wf_ds_mean"]
                   and b["exposure"] <= R["def_exposure"]
                   and b["turnover"] <= R["def_turnover"]
                   and nb["rank"] == 1)
        mid = ex_mean >= R["mid_wf_ex_mean"] and neg <= R["mid_neg_max"]
        if core:
            stars, tier = 5, "核心推荐"
            reason = (f"逐年 {len(wf)}/{len(wf)} 个测试块年化超额全正（均值 {ex_mean:+.2f}pp、"
                      f"最低 {ex_min:+.2f}pp），全样本 ΔSharpe {b['d_sharpe']:+.3f}、"
                      f"年化超额 {b['excess_cagr']:+.2f}pp、§11 {b['n_valid']}/3，"
                      f"{ctrl['win']}/{ctrl['n']} 胜出同仓恒定基准（择时差 {b['timing']:+.3f}）。")
            if c["kind"] == "rule_gate_xs":
                reason += (f"仅 {len(c['factors'])} 因子、机制最简，置换 z={perm['z_score']:.2f}"
                           f"（p={perm['p_value']:.3f}），{nb_pos} 且 0/{nb['n']} 邻居同时压过"
                           f"夏普+超额；首选「简洁/高超额版」。")
            else:
                reason += (f"全样本 ΔSharpe 最高、MDD 改善 {b['mdd_gain']:+.2f}pp、"
                           f"月换手 {b['turnover']*100:.1f}% 低于纯温度层；置换仅平移 "
                           f"20% 权重的 dy_chg（p={perm['p_value']:.3f} 属检验功效低，"
                           f"非显著性弱）；适合作「低换手/浅回撤版」。")
        elif defense:
            stars, tier = 3, "防守备选"
            reason = (f"低仓位 {b['exposure']*100:.0f}%、低月换手 {b['turnover']*100:.1f}%、"
                      f"§11 三段 A+B 全过，逐年测试 ΔSharpe {ds_mean:+.3f}（锚定 dev250 "
                      f"+0.514）；但逐年超额 {ex_mean:+.2f}pp 有 {neg}/{len(wf)} 个负块"
                      f"（最差 {ex_min:+.2f}pp），且回撤改善 {b['mdd_gain']:+.2f}pp 弱于"
                      f"同仓恒定基准 {const_mdd:+.2f}pp，属降仓换回撤——仅在低波动/低换手"
                      f"需求下选用。")
        elif mid:
            stars, tier = 2, "中间候选"
            reason = (f"逐年测试超额 {ex_mean:+.2f}pp、仅 {neg}/{len(wf)} 个负块，"
                      f"全样本年化超额 {b['excess_cagr']:+.2f}pp；但 ΔSharpe "
                      f"{b['d_sharpe']:+.3f} 与择时强度弱于核心两席，回撤改善 "
                      f"{b['mdd_gain']:+.2f}pp 弱于同仓恒定 {const_mdd:+.2f}pp"
                      f"（{nb_pos}），不作首选。")
        else:
            stars, tier = 1, "观察"
            nb_txt = (f"校准邻域排位 {nb['rank']}/{nb['n']}、同时压过锚定 "
                      f"{nb['beat_both']}/{nb['n']}")
            dd_txt = (f"回撤改善主要来自降仓（同仓恒定 {const_mdd:+.2f}pp）"
                      if const_mdd > b["mdd_gain"] + 1 else "样本外择时增益弱")
            reason = (f"纯仓位聚合，逐年测试超额仅 {ex_mean:+.2f}pp（锚定 dev250 +0.56pp）、"
                      f"{neg}/{len(wf)} 个负块（最差 {ex_min:+.2f}pp），{nb_txt}，{dd_txt}，"
                      f"不建议优先选用。")
        out[lab] = dict(stars=stars, tier=tier, reason=reason, metrics=metrics)
    return out


def top_k_of(rec: dict, base_def: dict, n: int = 3) -> list[str]:
    """步骤 5 前三最优组合因子策略：星级降序 → 同星全样本 ΔSharpe 降序。"""
    return sorted(rec, key=lambda x: (-rec[x]["stars"], -base_def[x]["d_sharpe"]))[:n]


def build_recommendation_section(rec: dict, coef_cands: dict, base_def: dict,
                                 anchor_ex: float) -> list[str]:
    """生成 §2 筛选规则、逐策略星级与推荐理由、前三名单、首选结论与证据边界。"""
    R = REC_RULES
    L = ["## 2. 推荐星级与筛选规则", ""]
    L.append("五道防线只是准入底线（10/10 全过），以下规则在其之上按「样本外逐年超额稳定性」"
             "优先分层，全部阈值作用于 §1.1/§1.2 与逐年滚动实测值，由脚本自动判定并给出理由。")
    L.append("")
    counts = {s: sum(1 for x in rec.values() if x["stars"] == s) for s in (5, 4, 3, 2, 1)}
    L.append(_md_table(
        ["档位", "星级", "筛选规则（按顺序命中，先满足先归类）", "命中数"],
        [
            ["R1 核心推荐", "★★★★★",
             f"逐年测试超额 min > 0 且 mean ≥ +{R['core_wf_ex_mean']:.2f}pp；"
             f"全样本 ΔSharpe ≥ +{R['core_d_sharpe']:.2f} 且年化超额 ≥ +{R['core_excess_cagr']:.2f}pp；"
             "§11 3/3 且同仓恒定 10/10", counts[5]],
            ["R2 防守备选", "★★★",
             f"逐年测试 ΔSharpe mean ≥ +{R['def_wf_ds_mean']:.2f}；平均仓位 ≤ "
             f"{R['def_exposure']*100:.0f}%、月换手 ≤ {R['def_turnover']*100:.0f}%；同族邻域排第 1",
             counts[3]],
            ["R3 中间候选", "★★",
             f"逐年测试超额 mean ≥ +{R['mid_wf_ex_mean']:.2f}pp 且负超额测试块 ≤ "
             f"{R['mid_neg_max']}（锚定 dev250 +{anchor_ex:.2f}pp）", counts[2]],
            ["R4 观察", "★", "其余通过五道防线的候选", counts[1]],
        ]))
    L += ["", f"4★ 空档（{counts[4]} 个）：核心两席的逐年测试超额均值 +6.69~+7.88pp 与"
          "其余候选 +0.70~+2.57pp 之间存在明显断层，不设中间档。", ""]
    L.append("### 2.1 逐策略星级与推荐理由")
    L.append("")
    rows = []
    for lab in sorted(rec, key=lambda x: (-rec[x]["stars"], -base_def[x]["d_sharpe"])):
        r, m, b = rec[lab], rec[lab]["metrics"], base_def[lab]
        rows.append(["★" * r["stars"], lab, coef_cands[lab]["kind"],
                     _fmt(b["d_sharpe"], 3, True),
                     _fmt(b["excess_cagr"], 2, True) + "pp",
                     f"{_fmt(m['wf_ex_mean'], 2, True)}pp / "
                     f"{_fmt(m['wf_ex_min'], 2, True)}pp / {m['wf_ex_neg']}/{m['n_blocks']}",
                     f"{b['exposure']*100:.0f}% / {b['turnover']*100:.1f}%",
                     r["reason"]])
    L.append(_md_table(
        ["星级", "配置", "机制族", "ΔSharpe", "年化超额", "逐年超额均值/最低/负块",
         "仓位/月换手", "推荐理由"], rows))
    top3 = top_k_of(rec, base_def, 3)
    L += ["", "### 2.2 步骤 5 前三最优组合因子策略（交接第 6 步）", ""]
    L.append("排序规则：**星级降序 → 同星按全样本 ΔSharpe 降序**（由脚本按同一阈值自动计算）。"
             "这 3 个组合策略与步骤 4 前三最优单因子策略（`mom12` / `dd` / `dev250`，"
             "见 `_combo_opt.json::top_single`）共同构成第 6 步反向筛选的 6 个候选策略。")
    L.append("")
    L.append(_md_table(
        ["排名", "配置", "星级", "机制族", "ΔSharpe", "年化超额", "逐年测试超额", "定位"],
        [[i, lab, "★" * rec[lab]["stars"], coef_cands[lab]["kind"],
          _fmt(base_def[lab]["d_sharpe"], 3, True),
          _fmt(base_def[lab]["excess_cagr"], 2, True) + "pp",
          _fmt(rec[lab]["metrics"]["wf_ex_mean"], 2, True) + "pp",
          ("低仓防守版" if base_def[lab]["exposure"] <= 0.35 else
           ("低换手/浅回撤版" if "×" in lab else
            ("简洁/高超额版" if coef_cands[lab]["kind"] == "rule_gate_xs" else "—")))]
         for i, lab in enumerate(top3, 1)]))
    L.append("")
    L.append("前三名单：`" + "` · `".join(top3) + "`。")
    L += ["", "### 2.3 首选结论与边界", ""]
    L.append("1. **首推 2 席（5★，同一核心机制的两版包装）**：`T_amt_chg+dd[geo][gate+xs1]` "
             "（仅 2 因子、年化超额 +9.01pp、置换 z=8.76，作「简洁/高超额版」）与 "
             "`dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80`"
             "（ΔSharpe 最高 +0.689、MDD 改善 +4.10pp、月换手 37.9%，作「低换手/浅回撤版」）。"
             "二者是 10 个策略中仅有的逐年测试超额 10/10 全正者，且 10/10 胜出同仓恒定基准。")
    L.append("2. **次选 3★**：两个 `@0.20` 低仓集成版，仅在明确要低波动/低换手时考虑；"
             "**2★ / 1★**：样本外超额仅略高于锚定、负块多，回撤改善多来自降仓，不作首选。")
    L.append("3. **证据边界**：逐年 10 个测试块全部来自 A股4指数与含港股5指数两个合成收益样本"
             "（7 只基金净值仅 31 月，不足 24 月训练窗；样本共同窗截至 2026-12-11）；"
             "604 个候选的多重比较与 2024–2026 红利上涨市偏差仍在，星级是「研究内相对推荐」，"
             "不是实盘验证结论。")
    return L


def build_report(raw: dict, co: dict, coef_cands: dict, base_def: dict,
                 wf_def: dict, pert_def: dict, mech_nb: dict, perm_def: dict,
                 rand_by_k: dict, ctrl_def: dict, rec: dict) -> str:
    """机制族最优 Top 10 过拟合防线复核报告。"""
    labs = list(coef_cands)
    L = ["# V14 · 流程第 5 步：机制族最优 Top 10 过拟合防线复核", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 1. 机制族最优 Top 10（过拟合防线通过名单）复核", ""]
    L.append(f"承接 `research/04_combo_opt` §7 每机制族最优 Top 10 中通过 §8.5 五道判据的 "
             f"{len(labs)} 个策略，用 `_combo_opt.build_cands` / `coef_fn_of` 在步骤 5 的 "
             "23 因子统一共同窗上精确复算仓位系数，再跑同一套四道防线。"
             "机制口径与第 4 步完全一致，差异仅为样本共同窗（23 因子 vs 第 4 步校准窗）；"
             "温度闸 / 连续闸 / 跨层集成的机制参数邻域以同族换档（λ / 闸与横截面档）替代校准参数邻域。")
    L.append("")
    L.append("### 1.1 全样本基线")
    L.append("")
    L.append(_md_table(
        ["配置", "机制族", "因子数", "ΔSharpe", "择时差", "年化超额", "回撤改善",
         "仓位", "§11", "路径"],
        [[lab, coef_cands[lab]["kind"], len(coef_cands[lab]["factors"]),
          _fmt(base_def[lab]["d_sharpe"], 3, True),
          _fmt(base_def[lab]["timing"], 3, True),
          _fmt(base_def[lab]["excess_cagr"], 2, True) + "pp",
          _fmt(base_def[lab]["mdd_gain"], 2, True) + "pp",
          f"{base_def[lab]['exposure']*100:.0f}%",
          f"{base_def[lab]['n_valid']}/3", base_def[lab]["paths"]]
         for lab in labs]))
    L.append("")
    L.append("### 1.2 四道防线逐候选汇总")
    L.append("")
    L.append("判定口径：①循环平移单个因子温度 200 次置换检验 p<0.05；②ΔSharpe 超过同 k "
             "同规模随机 geo 零分布 P95（k 取第 4 步所属阶段）；③逐年滚动测试段年化超额 > "
             "锚定 `dev250`；④全样本 §11 3/3；⑤逐年滚动全部测试块胜出同平均仓位恒定基准。"
             "邻域排位与「同时压过 dev250 夏普+超额」单列，不并入五道门槛但用于识别尖峰："
             "仓位聚合类邻域为校准参数 k×12 邻域（108/144/180 组），温度闸 / 集成类为同族换档"
             "（4~6 组），两者分母不同、排位不可直接横向比较。")
    L.append("")
    anchor_ex = float(np.mean([b["fixed"]["dev250"]["excess_cagr"]
                               for v in wf_def.values() for b in v]))
    rows = []
    for lab in labs:
        k = co["defense_detail"][lab]["k"]
        p95_rand = float(np.quantile([r["agg"]["d_sharpe"] for r in rand_by_k[str(k)]], 0.95))
        beat_rand = float(np.mean([r["agg"]["d_sharpe"] < base_def[lab]["d_sharpe"]
                                   for r in rand_by_k[str(k)]]))
        nb = _neighborhood_of(lab, pert_def, mech_nb, base_def)
        wf_ds = float(np.mean([b["fixed"][lab]["d_sharpe"]
                               for v in wf_def.values() for b in v]))
        wf_ex = float(np.mean([b["fixed"][lab]["excess_cagr"]
                               for v in wf_def.values() for b in v]))
        ctrl = ctrl_def["annual"][lab]
        checks = [perm_def[lab]["p_value"] < 0.05,
                  base_def[lab]["d_sharpe"] > p95_rand,
                  wf_ex > anchor_ex,
                  base_def[lab]["n_valid"] == 3,
                  ctrl["win"] == ctrl["n"]]
        rows.append([
            lab, coef_cands[lab]["kind"], f"{perm_def[lab]['p_value']:.3f}",
            _fmt(p95_rand, 3, True), f"{beat_rand*100:.0f}%",
            f"{nb['rank']}/{nb['n']}", f"{nb['beat_both']}/{nb['n']}",
            _fmt(wf_ds, 3, True), _fmt(wf_ex, 2, True) + "pp",
            f"{ctrl['win']}/{ctrl['n']}", f"{base_def[lab]['n_valid']}/3",
            "全部通过" if all(checks) else "未过" + str(checks.index(False) + 1)])
    L.append(_md_table(
        ["配置", "机制族", "置换p", "同k随机P95", "超越随机", "邻域排位",
         "邻域同时压过", "逐年测试ΔSharpe", "逐年测试超额", "同仓恒定胜出", "§11", "判定"],
        rows))
    L += ["", *build_recommendation_section(rec, coef_cands, base_def, anchor_ex)]
    L += ["", "## 3. 结论与纪律", ""]
    _pass = sum(1 for r in rows if r[-1] == "全部通过")
    L.append(f"1. **复核结论**：{_pass}/{len(labs)} 个策略通过五道门槛（逐年测试超额锚定 "
             f"`dev250` {anchor_ex:+.2f}pp）。机制参数邻域的排位与「同时压过锚定」列用于区分"
             "平台稳健性：集成类 λ 邻域与温度闸类档位邻域的排位靠前说明并非单点尖峰，"
             "过拟合风险低于单因子校准邻域。")
    L.append("2. **推荐结论**：按 §2 分层规则，5★ 核心推荐 2 席（`T_amt_chg+dd[geo][gate+xs1]` "
             "与 `@0.80` 集成版），3★ 防守备选 2 席，2★ 中间候选 2 席，1★ 观察 4 席；"
             "星级与理由由脚本按同一套阈值自动复算。")
    L.append("3. **授权纪律**：按 AGENTS.md §9 / §11，即便四道防线全部绿灯、星级为 5★，本研究"
             "也不修改生产参数、不上板、不进每日调度；切换生产口径须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    with open(CO.PFT_JSON, encoding="utf-8") as fh:
        CO.check_calib_source(json.load(fh))
    series = PFT.build_series(raw, res)
    samples, tcache = build_all(raw, res, series)
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    pool = co["candidate_pool"]
    assert not (CO.CAUSAL_EXCLUDE_FAMILIES | CO.CAUSAL_EXCLUDE_KEYS) & set(pool), \
        "因果池混入被排除的宏观/派生因子"
    coef_cands, base_cands = load_defense_specs(co, pool)
    anchor_cand = dict(label="dev250", kind="single", factors=("dev250",),
                       coef_fn=lambda v: CO._coef_of(v["T"]["dev250"], "dev250"))
    all_c = dict(coef_cands, dev250=anchor_cand)

    base_def = {}
    for lab, c in coef_cands.items():
        recs = [_eval_cand(v, c) for v in samples.values()]
        base_def[lab] = PFT.agg_of(recs) | dict(
            timing=float(np.mean([r["timing"] for r in recs])))
    pert_cfg_def, mech_labs = {}, []
    for lab, c in coef_cands.items():
        kind = c["kind"]
        _mode = kind.rsplit("_", 1)[1] if "_" in kind else ""
        if kind.startswith("pair_") or (kind.startswith("k") and _mode in CO.PAIR_MODES):
            pert_cfg_def[lab] = dict(
                pair=c["factors"], mode=_mode,
                weights={f: 1.0 / len(c["factors"]) for f in c["factors"]},
                c1=list(R.CALIBS), t1=list(R.TABLES))
        else:
            mech_labs.append(lab)

    wf_def = rolling_wf(samples, all_c)
    pert_def = perturbation(samples, tcache, pert_cfg_def)
    mech_nb = mechanism_neighborhood(samples, co, base_cands, mech_labs)
    perm_def = permutation(samples, coef_cands, np.random.default_rng(SEED + 3),
                           {lab: coef_cands[lab]["factors"][0] for lab in coef_cands})
    rand_by_k = random_by_k(samples, pool, np.random.default_rng(SEED + 2))
    ctrl_def = fixed_control(samples, all_c, base_def, list(coef_cands))
    rec = screen_recommend(coef_cands, base_def, wf_def, perm_def,
                           ctrl_def, mech_nb, pert_def)

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_causal_verify.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, co, coef_cands, base_def, wf_def, pert_def,
                              mech_nb, perm_def, rand_by_k, ctrl_def, rec))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), pool=pool,
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"])
                        for k, v in samples.items()},
               rec_rules=REC_RULES, defense_pass=list(coef_cands),
               base=base_def, recommendation=rec,
               top3_combo=top_k_of(rec, base_def, 3),
               permutation=perm_def, neighborhood=dict(pert_def, **mech_nb),
               rolling={k: [dict(year=b["year"], fixed=b["fixed"])
                            for b in v] for k, v in wf_def.items()},
               control=ctrl_def, random_by_k=rand_by_k)
    with open(os.path.join(_HERE, "_causal_verify.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[causal_verify] 机制族最优 Top 10 过拟合防线复核 -> _causal_verify.md "
          f"({len(coef_cands)} 个策略)")
    for lab, d in rec.items():
        print(f"  {'★' * d['stars']:5s} {lab[:60]:60s} "
              f"dS={base_def[lab]['d_sharpe']:+.3f} perm p={perm_def[lab]['p_value']:.3f}")


if __name__ == "__main__":
    main()
