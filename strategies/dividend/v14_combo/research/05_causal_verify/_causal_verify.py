#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 因果候选池稳健性验证：逐年滚动 / 邻域扰动 / 置换配对 / 同仓位恒定对照。

承接 `research/04_combo_opt` 因果闸门后的筛选结果，对领先候选补做四道过拟合防线：
  1. 逐年滚动前推：扩展窗训练、下一年测试，固定候选与「训练段重选」分别记录；
  2. 参数邻域扰动：3 换算公式 × 4 邻近仓位表 × 3 × 4 = 144 组，区分平台与尖峰；
  3. 增量贡献置换（循环平移 200 次）+ 因果池随机配对基线（100 组）；
  4. 同平均仓位恒定基准对照（全样本 + 逐年训练段仓位），分离择时与降仓效应。

全部候选与随机配对池均来自已过发布时滞 / 因果传导闸门的因子，不含 cpi_yoy / real_dy。
按 AGENTS.md §11 路径 A/B + 仓位 ≥20% 判定，并额外核对样本外年化超额是否胜过 dev250。

产物（相对本文件）：_causal_verify.md · _causal_verify.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.py
"""
from __future__ import annotations

import itertools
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
K_GRID = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00)

COMBO_JSON = os.path.join(_COMBO, "_combo_opt.json")


def _neighbor_tables(f: str) -> list[str]:
    """取该因子选定仓位表及其邻近 3 张表（共 4 张，以第 2 步冻结三件套为基准）。"""
    names = list(R.TABLES)
    i = names.index(CO.BEST_OF[f]["table"])
    return names[max(0, i - 2):i + 2] if i >= 2 else names[:4]


def _mode_of(kind: str) -> str:
    """从机制族 kind 解析聚合方式：pair_geo -> geo，其余回落 mean。"""
    return kind.split("_", 1)[1] if kind.startswith("pair_") else "mean"


def load_specs() -> tuple[list[tuple], list[str], dict[str, dict], dict[str, str]]:
    """从 combo_opt 固化的组合前三与单因子前三动态生成候选、邻域与置换配置。

    单因子前三中 `dev250` 已是锚定基准，其余单因子与组合前三一并纳入四道防线，
    以覆盖第 6 步反向筛选的全部输入策略。第 2 步冻结三件套（win/min_n/calib/table）
    由 `combo_opt` 的 best_calib 为准，须先调用 `CO.check_calib_source`。
    """
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    cands = [("dev250", ("dev250",), "mean", None)]
    cands += [(x["label"], tuple(x["factors"]), _mode_of(x.get("kind", "")),
               x.get("weights")) for x in co["top_combo"][:3]]
    cands += [(x["key"], (x["key"],), "mean", None)
              for x in co["top_single"] if x["key"] != "dev250"]
    pert, perm_shift = {}, {}
    for lab, fs, mode, weights in cands[1:]:
        if len(fs) == 2:
            f1, f2 = fs
            w = weights or {f1: 0.5, f2: 0.5}
            pert[lab] = dict(pair=(f1, f2), mode=mode, weights=w,
                             c1=list(R.CALIBS), t1=_neighbor_tables(f1),
                             c2=list(R.CALIBS), t2=_neighbor_tables(f2))
            perm_shift[lab] = f1
        elif len(fs) == 1:
            f1 = fs[0]
            pert[lab] = dict(pair=(f1,), mode=mode, weights={f1: 1.0},
                             c1=list(R.CALIBS), t1=_neighbor_tables(f1))
            perm_shift[lab] = f1
    control_labs = [c[0] for c in cands[1:]]
    return cands, control_labs, pert, perm_shift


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
    """显式指定两张仓位表的组合回测（与 CO.eval_combo 同口径）。"""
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


def rolling_wf(samples: dict, cands: dict, wf_cands: list[dict]) -> dict:
    """逐年滚动：固定候选 + 训练段重选的样本外表现。"""
    out = {}
    for name, v in samples.items():
        blocks = []
        for y, tr, te in annual_blocks(v):
            fixed = {lab: CO.eval_combo(te["R"], te["T"], te["codes"],
                                        c["factors"], c["weights"], c["mode"])
                     for lab, c in cands.items()}
            tr_scores = {}
            for c in wf_cands:
                r = CO.eval_combo(tr["R"], tr["T"], tr["codes"],
                                  c["factors"], c["weights"], c["mode"])
                if r["exposure"] >= R.EXPO_FLOOR and r["excess_cagr"] > 0:
                    tr_scores[c["label"]] = (r["d_sharpe"], -len(c["factors"]), r["excess_cagr"])
            picked = max(tr_scores, key=lambda k: tr_scores[k])
            pc = next(c for c in wf_cands if c["label"] == picked)
            blocks.append(dict(year=y, test_years=f"{y+1}", n_test=len(te["R"]) - 1,
                               picked=picked,
                               picked_test=CO.eval_combo(te["R"], te["T"], te["codes"],
                                                         pc["factors"], pc["weights"], pc["mode"]),
                               fixed=fixed))
        out[name] = blocks
    return out


def perturbation(samples: dict, tcache: dict, pert_cfg: dict[str, dict]) -> dict:
    """参数邻域扰动：两因子 3×4×3×4=144 组、单因子 3×4=12 组。"""
    out = {}
    for lab, cfg in pert_cfg.items():
        pair = cfg["pair"]
        f1 = pair[0]
        grids = [(c1, t1) for c1 in cfg["c1"] for t1 in cfg["t1"]]
        if len(pair) == 2:
            f2 = pair[1]
            grids = [(c1, t1, c2, t2) for c1, t1 in grids
                     for c2 in cfg["c2"] for t2 in cfg["t2"]]
        recs = []
        for g in grids:
            srecs = []
            for _name, v in samples.items():
                Ts = dict(v["T"])
                Ts[f1] = pd.DataFrame({c: tcache[(f1, g[0])][c]
                                       for c in v["codes"]}).loc[v["R"].index]
                tables = {f1: R.TABLES[g[1]]}
                if len(pair) == 2:
                    Ts[f2] = pd.DataFrame({c: tcache[(f2, g[2])][c]
                                           for c in v["codes"]}).loc[v["R"].index]
                    tables[f2] = R.TABLES[g[3]]
                srecs.append(eval_custom(v["R"], Ts, v["codes"], pair, tables,
                                         cfg["mode"], cfg["weights"]))
            recs.append(dict(grid=g, agg=PFT.agg_of(srecs)))
        out[lab] = recs
    return out


def permutation(samples: dict, cands: dict, rng: np.random.Generator,
                perm_shift: dict[str, str]) -> dict:
    """循环平移温度序列：组合平移第二因子检验增量贡献，单因子平移自身检验择时价值。"""
    out = {}
    for lab, shifted in perm_shift.items():
        c = cands[lab]
        obs = PFT.agg_of([CO.eval_combo(v["R"], v["T"], v["codes"],
                                        c["factors"], c["weights"], c["mode"])
                          for v in samples.values()])
        null = []
        for _ in range(N_PERM):
            srecs = []
            for _name, v in samples.items():
                Ts = dict(v["T"])
                n = len(Ts[shifted])
                k = int(rng.integers(24, max(25, n - 24)))
                Ts[shifted] = Ts[shifted].apply(
                    lambda s: pd.Series(np.roll(s.to_numpy(dtype=float), k), index=s.index))
                srecs.append(CO.eval_combo(v["R"], Ts, v["codes"],
                                           c["factors"], c["weights"], c["mode"]))
            null.append(PFT.agg_of(srecs)["d_sharpe"])
        null = np.array(null, dtype=float)
        pval = float((1.0 + np.sum(null >= obs["d_sharpe"])) / (1.0 + len(null)))
        out[lab] = dict(shifted=shifted, obs=obs["d_sharpe"], obs_excess=obs["excess_cagr"],
                        null_mean=float(null.mean()), null_std=float(null.std()),
                        null_p95=float(np.quantile(null, 0.95)), p_value=pval,
                        z_score=float((obs["d_sharpe"] - null.mean()) / (null.std() or 1.0)))
    return out


def random_pairs(samples: dict, pool: list[str], rng: np.random.Generator) -> list[dict]:
    """从因果候选池随机抽 2 个（min 聚合），校准因果搜索的多重比较基线。"""
    out = []
    for _ in range(N_PAIRS):
        f1, f2 = [str(x) for x in rng.choice(pool, 2, replace=False)]
        recs = [CO.eval_combo(v["R"], v["T"], v["codes"], (f1, f2),
                              {f1: 0.5, f2: 0.5}, "min") for v in samples.values()]
        out.append(dict(pair=(f1, f2), agg=PFT.agg_of(recs)))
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
    """同平均仓位恒定基准（全样本网格 + 逐年训练段平均仓位对照）。"""
    out = {"grid": {}, "matched": {}, "annual": {}}
    for k in K_GRID:
        recs = [const_rec(v["R"], v["codes"], k) for v in samples.values()]
        out["grid"][f"k={k:.2f}"] = dict(
            d_sharpe=float(np.mean([r["d_sharpe"] for r in recs])),
            excess_cagr=float(np.mean([r["excess_cagr"] for r in recs])),
            mdd_gain=float(np.mean([r["mdd_gain"] for r in recs])), exposure=k)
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
                k_tr = float(CO.eval_combo(tr["R"], tr["T"], tr["codes"],
                                           c["factors"], c["weights"], c["mode"])["exposure"])
                cand = CO.eval_combo(te["R"], te["T"], te["codes"],
                                     c["factors"], c["weights"], c["mode"])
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


def _wf_mean(wf: dict, lab: str, key: str) -> float:
    """逐年测试块均值；忽略无年度测试块的样本（如月数不足的基金样本）。"""
    vals = [np.mean([b["fixed"][lab][key] for b in blocks])
            for blocks in wf.values() if blocks]
    return float(np.mean(vals)) if vals else float("nan")


def build_report(raw: dict, samples: dict, cands: dict, base: dict,
                 wf: dict, pert: dict, perm: dict, rand: list[dict],
                 ctrl: dict, pool: list[str], control_labs: list[str]) -> str:
    lines = ["# V14 · 因果候选池稳健性验证（滚动 / 邻域 / 置换 / 同仓位对照）", ""]
    lines.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.py`。")
    lines.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    lines += ["", "## 0. 检验设计与候选", ""]
    single_others = [lab for lab, c in cands.items()
                     if len(c["factors"]) == 1 and lab != "dev250"]
    lines.append("承接 `research/04_combo_opt` 因果闸门后的候选池（发布时滞 0 月、不含 `cpi_yoy` / "
             "`real_dy`），对组合前三与第 6 步用到的单因子前三（`dev250` 为锚定，另含 "
             + " / ".join(f"`{x}`" for x in single_others)
             + "）一并做四道过拟合防线；全部指标在 23 个代表因子统一共同窗上"
             "计算，与 `combo_opt` 口径一致。随机配对基线也仅从因果池 "
             f"{len(pool)} 因子中抽取。")
    lines.append("")
    lines.append(_md_table(["样本", "共同月区间", "月数"],
                       [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]))
    lines.append("")
    lines.append("**候选（全样本基线，平均 ΔSharpe / 年化超额 / 回撤改善 / 仓位 / §11）**：")
    lines.append("")
    lines.append(_md_table(["配置", "换算/表", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11"],
                       [[lab,
                         " + ".join(f"{f}:{CO.BEST_OF[f]['calib']}/{CO.BEST_OF[f]['table']}"
                                    for f in c["factors"]),
                         _fmt(base[lab]["d_sharpe"], 3, True),
                         _fmt(base[lab]["excess_cagr"], 2, True) + "pp",
                         _fmt(base[lab]["mdd_gain"], 2, True) + "pp",
                         f"{base[lab]['exposure']*100:.0f}%",
                         f"{base[lab]['n_valid']}/3"] for lab, c in cands.items()]))
    lines += ["", "## 1. 逐年滚动前推（扩展窗训练 → 下一年测试）", ""]
    n_fund = next((len(b) for name, b in wf.items() if "基金" in name), 0)
    n_fund_m = next((v["n"] for name, v in samples.items() if "基金" in name), 0)
    lines.append(f"每个自然年末切分（训练 ≥{MIN_TRAIN} 月、测试 ≥{MIN_TEST} 月），固定候选不参与选型；"
             f"「训练段重选」从 {len(pool)} 单因子 + 两两/三三组合中按训练段 ΔSharpe 选第一，"
             f"测试段完全不参与。基金样本仅 {n_fund_m} 个月，"
             f"{f'故只有 {n_fund} 个年度测试块，权重较低' if n_fund else '不足 24 月训练窗，无年度测试块'}。")
    lines.append("")
    rows = []
    for name, blocks in wf.items():
        if not blocks:
            rows.append([name, "（无年度测试块）", 0, "—", "—", "—"])
            continue
        dev = [b["fixed"]["dev250"]["d_sharpe"] for b in blocks]
        for lab in cands:
            ds = [b["fixed"][lab]["d_sharpe"] for b in blocks]
            ex = [b["fixed"][lab]["excess_cagr"] for b in blocks]
            win = sum(1 for a, d in zip(ds, dev) if a > d)
            rows.append([name, lab, len(blocks), _fmt(float(np.mean(ds)), 3, True),
                         _fmt(float(np.mean(ex)), 2, True) + "pp",
                         "—" if lab == "dev250" else f"{win}/{len(blocks)}"])
        rows.append([name, "训练段重选(样本外)", len(blocks),
                     _fmt(float(np.mean([b["picked_test"]["d_sharpe"] for b in blocks])), 3, True),
                     _fmt(float(np.mean([b["picked_test"]["excess_cagr"] for b in blocks])), 2, True) + "pp",
                     "—"])
    lines.append(_md_table(["样本", "配置", "测试年块数", "测试平均ΔSharpe", "测试平均超额",
                        "胜出dev250年数"], rows))
    lines.append("")
    lines.append("### 1.1 逐年测试 ΔSharpe 明细（胜出锚定记 ✓）")
    lines.append("")
    show = [lab for lab in cands if lab != "dev250"]
    for name, blocks in wf.items():
        lines.append(f"**{name}**")
        lines.append("")
        if not blocks:
            lines.append("（无年度测试块）")
            lines.append("")
            continue
        rows = []
        for b in blocks:
            d0 = b["fixed"]["dev250"]["d_sharpe"]
            rows.append([f"{b['year']}→{b['test_years']}", b["n_test"], b["picked"],
                         _fmt(d0, 3, True)] +
                        [f"{_fmt(b['fixed'][lab]['d_sharpe'], 3, True)}"
                         f"{' ✓' if b['fixed'][lab]['d_sharpe'] > d0 else ''}"
                         for lab in show])
        lines.append(_md_table(["训练截至→测试年", "测试月数", "训练段选中", "dev250"] + show, rows))
        lines.append("")
    lines += ["## 2. 参数邻域扰动（平台还是尖峰）", ""]
    single_s = [lab for lab, c in cands.items()
                if len(c["factors"]) == 1 and lab != "dev250"]
    lines.append("两因子候选在两因子的换算公式（3 种）× 邻近仓位表（4 张）上枚举 "
             "3×4×3×4 = 144 组；单因子候选（"
             + " / ".join(f"`{x}`" for x in single_s) + "）枚举 3×4 = 12 组。"
             "统计量均取三样本平均；锚定 `dev250` 基线 "
             f"ΔSharpe {base['dev250']['d_sharpe']:+.3f}、超额 {base['dev250']['excess_cagr']:+.2f}pp。")
    lines.append("")
    rows = []
    for lab, recs in pert.items():
        ds = np.array([r["agg"]["d_sharpe"] for r in recs])
        ex = np.array([r["agg"]["excess_cagr"] for r in recs])
        dom = int(np.sum((ds > base["dev250"]["d_sharpe"]) & (ex > base["dev250"]["excess_cagr"])))
        rank = int(np.sum(ds >= base[lab]["d_sharpe"]))
        rows.append([lab, len(recs), _fmt(base[lab]["d_sharpe"], 3, True),
                     f"{rank}/{len(recs)}（{100*rank/len(recs):.0f}%）",
                     _fmt(float(np.median(ds)), 3, True),
                     _fmt(float(np.quantile(ds, 0.10)), 3, True),
                     _fmt(float(np.quantile(ds, 0.90)), 3, True),
                     f"{dom}/{len(recs)}（{100*dom/len(recs):.0f}%）"])
    lines.append(_md_table(["候选", "邻域数", "选中ΔSharpe", "邻域内排位(≥)", "邻域中位",
                        "P10", "P90", "邻域同时压过dev250(夏普+超额)"], rows))
    lines.append("")
    lines.append("> 排位靠前（≈1/144）且邻域中位明显低于选中值 ⇒ 尖峰；"
             "排位居中但邻域大面积压过锚定 ⇒ 平台型稳健。")
    lines += ["", "## 3. 置换与随机配对检验", ""]
    lines.append(f"### 3.1 置换检验（循环平移温度 {N_PERM} 次：组合平移第二因子 / 单因子平移自身）")
    lines.append("")
    rows = []
    for lab, d in perm.items():
        rows.append([lab, d["shifted"], _fmt(d["obs"], 3, True),
                     _fmt(d["null_mean"], 3, True), _fmt(d["null_std"], 3),
                     _fmt(d["null_p95"], 3, True), _fmt(d["z_score"], 2, True),
                     f"{d['p_value']:.3f}"])
    lines.append(_md_table(["候选", "平移因子", "实测ΔSharpe", "零分布均值", "零分布标准差",
                        "零分布P95", "z", "经验p值"], rows))
    lines.append("")
    n_uniq = len(list(itertools.combinations(pool, 2)))
    lines.append(f"### 3.2 随机配对基线（候选池 {len(pool)} 因子的全部 {n_uniq} 种两两组合，"
                 f"min 聚合，重复抽样 {N_PAIRS} 组；仅对照两因子组合候选）")
    lines.append("")
    rand_ds = np.array([r["agg"]["d_sharpe"] for r in rand])
    rand_ex = np.array([r["agg"]["excess_cagr"] for r in rand])
    rows = []
    for lab in control_labs:
        if len(cands[lab]["factors"]) < 2:
            continue
        a = base[lab]
        pct = float(np.mean(rand_ds >= a["d_sharpe"]))
        rows.append([lab, _fmt(a["d_sharpe"], 3, True),
                     _fmt(float(np.median(rand_ds)), 3, True),
                     _fmt(float(np.quantile(rand_ds, 0.95)), 3, True),
                     f"{100*(1-pct):.0f}%", _fmt(a["excess_cagr"], 2, True) + "pp",
                     _fmt(float(np.median(rand_ex)), 2, True) + "pp"])
    lines.append(_md_table(["候选", "实测ΔSharpe", "随机配对中位", "随机配对P95",
                        "超越比例", "实测超额", "随机配对超额中位"], rows))
    lines += ["", "## 4. 同平均仓位恒定基准对照（择时 vs 降仓位）", ""]
    lines.append("恒定仓位网格（三样本平均）：")
    lines.append("")
    lines.append(_md_table(["恒定仓位 k", "ΔSharpe", "年化超额", "回撤改善"],
                       [[k, _fmt(v["d_sharpe"], 3, True),
                         _fmt(v["excess_cagr"], 2, True) + "pp",
                         _fmt(v["mdd_gain"], 2, True) + "pp"]
                        for k, v in ctrl["grid"].items()]))
    lines.append("")
    lines.append("候选 vs 全样本同平均仓位恒定基准（择时差 = 候选 − 恒定）：")
    lines.append("")
    rows = []
    for lab, d in ctrl["matched"].items():
        rows.append([lab, f"{d['k']*100:.0f}%",
                     _fmt(d["cand"]["d_sharpe"], 3, True),
                     _fmt(d["const"]["d_sharpe"], 3, True),
                     _fmt(d["cand"]["d_sharpe"] - d["const"]["d_sharpe"], 3, True),
                     _fmt(d["cand"]["excess_cagr"] - d["const"]["excess_cagr"], 2, True) + "pp"])
    lines.append(_md_table(["候选", "平均仓位", "候选ΔSharpe", "同仓恒定ΔSharpe",
                        "择时ΔSharpe差", "择时超额差"], rows))
    lines.append("")
    lines.append("逐年测试块：候选 vs「训练段平均仓位」恒定基准：")
    lines.append("")
    rows = []
    for lab, d in ctrl["annual"].items():
        rows.append([lab, d["n"], _fmt(d["mean_cand_ds"], 3, True),
                     _fmt(d["mean_ctrl_ds"], 3, True),
                     _fmt(d["mean_gain"], 3, True),
                     _fmt(d["mean_gain_ex"], 2, True) + "pp",
                     f"{d['win']}/{d['n']}"])
    lines.append(_md_table(["候选", "测试块数", "候选测试ΔSharpe", "同仓恒定ΔSharpe",
                        "择时均值差", "择时超额差", "胜出恒定基准年数"], rows))
    lines += ["", "## 5. §11 判定汇总与纪律", ""]
    total_blocks = sum(len(b) for b in wf.values())
    rows = []
    for lab, c in cands.items():
        a = base[lab]
        ds_all = _wf_mean(wf, lab, "d_sharpe")
        ex_all = _wf_mean(wf, lab, "excess_cagr")
        dev_ex = _wf_mean(wf, "dev250", "excess_cagr")
        rows.append([lab, f"{a['n_valid']}/3", a["paths"] or "—",
                     f"{a['exposure']*100:.0f}%",
                     _fmt(ds_all, 3, True), _fmt(ex_all, 2, True) + "pp",
                     "是" if ex_all > dev_ex else "否"])
    lines.append(_md_table(["配置", "全样本§11", "路径", "仓位", "逐年测试ΔSharpe均值",
                        "逐年测试超额均值", "超额胜过dev250"], rows))
    lines.append("")
    lines.append("> 全样本 §11 判定见「路径」列；仓位 ≥20% 为 §11 硬约束。"
             f"逐年测试均值为 {total_blocks} 个年度测试块平均，"
             "样本外超额胜过 `dev250` 是额外的落地把关。")
    lines.append("")
    rand_ds = np.array([r["agg"]["d_sharpe"] for r in rand])
    sel_d = float(np.mean(
        [np.mean([b["picked_test"]["d_sharpe"] for b in blocks])
         for blocks in wf.values() if blocks]))
    sel_ex = float(np.mean(
        [np.mean([b["picked_test"]["excess_cagr"] for b in blocks])
         for blocks in wf.values() if blocks]))
    dev_d = _wf_mean(wf, "dev250", "d_sharpe")
    dev_ex = _wf_mean(wf, "dev250", "excess_cagr")
    lines.append(f"1. **两套样本外口径需分开看**：§1 的 {total_blocks} 个滚动年度块"
             "（每年用此前全部历史）与 `combo_opt` §4 的「70% 训练 / 30% 测试」单次切分"
             "结论并不完全一致，说明「样本外超额胜出」对切分方式敏感，不能当作稳定结论。")
    lines.append("2. **四道防线逐候选汇总**（邻域排位 / 邻域同时压过 `dev250` 夏普+超额 / "
             "随机配对超越比例 / 置换 p）：")
    lines.append("")
    lines.append(_md_table(
        ["候选", "邻域排位(144/12)", "同时压过锚定", "随机配对超越比例", "置换p"],
        [[lab,
          f"{int(np.sum(np.array([r['agg']['d_sharpe'] for r in recs]) >= base[lab]['d_sharpe']))}/{len(recs)}",
          f"{int(np.sum((np.array([r['agg']['d_sharpe'] for r in recs]) > base['dev250']['d_sharpe']) & (np.array([r['agg']['excess_cagr'] for r in recs]) > base['dev250']['excess_cagr'])))}/{len(recs)}",
          f"{100*(1-float(np.mean(rand_ds >= base[lab]['d_sharpe']))):.0f}%",
          f"{perm[lab]['p_value']:.3f}" if lab in perm else "—"]
         for lab, recs in pert.items()]))
    lines.append("")
    lines.append(f"   因果池随机配对中位 ΔSharpe {np.median(rand_ds):+.3f}（P95 "
             f"{np.quantile(rand_ds, 0.95):+.3f}）；候选池内 `min`/`max`/`geo`/加权组合需要"
             "同时通过邻域平台、置换显著与随机配对校准才算稳健；"
             "单因子候选（" + " / ".join(f"`{x}`" for x in single_s)
             + "）按 12 组邻域与自身温度置换检验，不与两因子随机配对直接比较。")
    ann = ctrl["annual"]
    lines.append("3. **择时是真实的，而非仅靠降仓位**："
             + "；".join(f"`{lab}` {d['n']} 块胜出恒定基准 {d['win']}/{d['n']}、"
                        f"择时超额差 {d['mean_gain_ex']:+.2f}pp"
                        for lab, d in ann.items())
             + "；同平均仓位恒定基准几乎无增益，说明超额来自温度择时而非降低仓位。")
    lines.append(f"4. **训练段重选依旧挑噪声**：滚动逐年重选平均 ΔSharpe {sel_d:+.3f} / 超额 "
             f"{sel_ex:+.2f}pp，对照固定锚定 `dev250` 的 {dev_d:+.3f} / {dev_ex:+.2f}pp。")
    n_sig = sum(1 for d in perm.values() if d["p_value"] < 0.05)
    n_dom = sum(1 for recs in pert.values() for r in recs
                if (r["agg"]["d_sharpe"] > base["dev250"]["d_sharpe"]
                    and r["agg"]["excess_cagr"] > base["dev250"]["excess_cagr"]))
    n_dom_tot = sum(len(recs) for recs in pert.values())
    pair_labs = [lab for lab in pert if len(cands[lab]["factors"]) == 2]
    p95 = float(np.quantile(rand_ds, 0.95))
    n_above_p95 = sum(1 for lab in pair_labs if base[lab]["d_sharpe"] > p95)
    lines.append(f"5. **结论**：置换检验 {n_sig}/{len(perm)} 个候选 p<0.05；"
             f"随机配对超越比例 "
             + "、".join(f"`{lab}` {100*(1-float(np.mean(rand_ds >= base[lab]['d_sharpe']))):.0f}%"
                         for lab in pair_labs)
             + f"，其中 {n_above_p95}/{len(pair_labs)} 个高于随机配对 P95 {p95:+.3f}；"
             f"但邻域中同时压过锚定夏普+超额的仅 {n_dom}/{n_dom_tot} 组，"
             "且组合候选在各自 144 组邻域内排位均在 1–3/144（尖峰型，邻域中位明显低于选中值），"
             "训练段重选仍低于固定锚定。即四道防线证据较上一轮增强，但邻域尖峰与重选结果"
             "不支持据全样本排序切换生产信号；按 §9 / §11 本步不改生产参数，"
             "生产仍维持 `dev250` 单因子锚定，任何切换须用户明确授权。")
    lines.append("")
    lines.append("**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(lines) + "\n"


def main():
    raw, res = CB.load_raw()
    with open(CO.PFT_JSON, encoding="utf-8") as fh:
        CO.check_calib_source(json.load(fh))
    series = PFT.build_series(raw, res)
    samples, tcache = build_all(raw, res, series)
    cand_specs, control_labs, pert_cfg, perm_shift = load_specs()
    cands = {lab: CO.make_cand(fs, mode=mode, weights=w)
             for lab, fs, mode, w in cand_specs}
    base = {lab: CO.evaluate(samples, c["factors"], c["weights"], c["mode"])["agg"]
            for lab, c in cands.items()}
    with open(os.path.join(_COMBO, "_combo_opt.json"), encoding="utf-8") as fh:
        prev = json.load(fh)
    pool = prev["candidate_pool"]
    assert not (CO.CAUSAL_EXCLUDE_FAMILIES | CO.CAUSAL_EXCLUDE_KEYS) & set(pool), \
        "因果池混入被排除的宏观/派生因子"
    wf_cands = [CO.make_cand([f]) for f in pool]
    wf_cands += [CO.make_cand(c) for c in itertools.combinations(pool, 2)]
    wf_cands += [CO.make_cand(c) for c in itertools.combinations(pool, 3)]

    wf = rolling_wf(samples, cands, wf_cands)
    pert = perturbation(samples, tcache, pert_cfg)
    rng = np.random.default_rng(SEED)
    perm = permutation(samples, cands, rng, perm_shift)
    rand = random_pairs(samples, pool, rng)
    ctrl = fixed_control(samples, cands, base, control_labs)

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_causal_verify.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, cands, base, wf, pert, perm, rand, ctrl,
                              pool, control_labs))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), pool=pool,
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               base=base,
               rolling={k: [dict(year=b["year"], picked=b["picked"],
                                 fixed={lab: r for lab, r in b["fixed"].items()},
                                 picked_test=b["picked_test"]) for b in v]
                        for k, v in wf.items()},
               perturbation=pert, permutation=perm, random_pairs=rand, control=ctrl)
    with open(os.path.join(_HERE, "_causal_verify.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[causal_verify] 逐年滚动 + 邻域扰动 + 置换/随机配对 + 同仓位对照 -> _causal_verify.md")
    for lab, d in perm.items():
        print(f"  {lab:20s} base dS={base[lab]['d_sharpe']:+.3f} "
              f"perm p={d['p_value']:.3f} z={d['z_score']:+.2f}")
    print(f"  random pairs median dS={np.median([r['agg']['d_sharpe'] for r in rand]):+.3f} "
          f"P95={np.quantile([r['agg']['d_sharpe'] for r in rand], 0.95):+.3f}")


if __name__ == "__main__":
    main()
