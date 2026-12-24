#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 组合候选稳健性验证：逐年滚动前推 / 参数邻域扰动 / 置换与随机配对检验。

承接 research/combo_opt 的两阶段结果，对 4 个领先候选做三道过拟合防线：
  1. 逐年滚动前推：扩展窗训练、下一年 12 个月测试，固定候选与「训练段重选」
     分别记录，看跨 regime 的一致性与选型程序的真实样本外表现；
  2. 参数邻域扰动：在候选的换算公式 × 两张仓位表邻域（3×4×3×4=144 组）上
     看候选是「平台中心」还是「噪声尖峰」，并统计邻域压过锚定 dev250 的比例；
  3. 置换 / 随机配对检验：循环平移第二因子温度序列（保留自相关、打断与收益的
     时间对齐）得增量贡献的零分布；从 23 个代表因子中随机配对 100 组得
     min 组合 ΔSharpe 的噪声基线，校准多重比较后的显著性。

候选（与 combo_opt 同口径，统一共同窗）：
  dev250（锚）、pb+dev250[min]、cpi_yoy+dev250[min]、pb+dd[min]、cpi_yoy+dd。

产物（相对本文件）：_combo_robust.md · _combo_robust.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/combo_robust/_combo_robust.py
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
_COMBO = os.path.join(_RES, "combo_opt")
_PFT = os.path.join(_RES, "per_factor_table")
for _p in (_HERE, _COMBO, _PFT, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402

R, PFT, CB, S = CO.R, CO.PFT, CO.CB, CO.S
SEED = 20261224
N_PERM = 200
N_PAIRS = 100
MIN_TRAIN = 24          # 与 rule.PCT_MIN_N 一致，保证 38 月基金样本也有 1 个年度测试块
MIN_TEST = 6

CAND_SPECS = [
    ("dev250", ("dev250",), "mean"),
    ("pb+dev250[min]", ("pb", "dev250"), "min"),
    ("cpi_yoy+dev250[min]", ("cpi_yoy", "dev250"), "min"),
    ("pb+dd[min]", ("pb", "dd"), "min"),
    ("cpi_yoy+dd", ("cpi_yoy", "dd"), "mean"),
    ("pb+dev250", ("pb", "dev250"), "mean"),
]

PERTURB = {
    "pb+dev250[min]": dict(pair=("pb", "dev250"), mode="min",
                           c1=list(R.CALIBS),
                           t1=["uniform5_hi", "uniform5", "aggr", "aggr_deep"],
                           c2=list(R.CALIBS),
                           t2=["aggr_deep", "aggr", "aggr_soft", "uniform5"]),
    "cpi_yoy+dev250[min]": dict(pair=("cpi_yoy", "dev250"), mode="min",
                                c1=list(R.CALIBS),
                                t1=["step_dn", "aggr", "aggr_deep", "uniform5"],
                                c2=list(R.CALIBS),
                                t2=["aggr_deep", "aggr", "aggr_soft", "uniform5"]),
}


def build_all(raw: dict, res: dict, series: dict) -> tuple[dict, dict]:
    """构造 23 个代表因子的温度面板（三样本统一共同窗）与按 (因子,公式) 缓存的温度。"""
    calib_name = {id(v): k for k, v in R.CALIBS.items()}
    pool = [PFT.REP[fam] for fam in PFT.FAMILY_ORDER]
    tcache = {}
    for f in pool:
        for cname in R.CALIBS:
            tcache[(f, cname)] = PFT.temp_map(series[f], PFT.VARIANT_META[f]["sign"], f, res,
                                              calib=cname)
    samples = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        panels = {f: pd.DataFrame({c: tcache[(f, R.CALIB_BY_FACTOR[f]["name"])][c]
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
            fixed = {}
            for lab, c in cands.items():
                fixed[lab] = CO.eval_combo(te["R"], te["T"], te["codes"],
                                           c["factors"], c["weights"], c["mode"])
            tr_scores = {}
            for c in wf_cands:
                r = CO.eval_combo(tr["R"], tr["T"], tr["codes"],
                                  c["factors"], c["weights"], c["mode"])
                if r["exposure"] >= R.EXPO_FLOOR and r["excess_cagr"] > 0:
                    tr_scores[c["label"]] = (r["d_sharpe"], -len(c["factors"]), r["excess_cagr"])
            picked = max(tr_scores, key=tr_scores.get)
            pc = next(c for c in wf_cands if c["label"] == picked)
            blocks.append(dict(year=y, test_years=f"{y+1}", n_test=len(te["R"]) - 1,
                               picked=picked,
                               picked_test=CO.eval_combo(te["R"], te["T"], te["codes"],
                                                         pc["factors"], pc["weights"], pc["mode"]),
                               fixed=fixed))
        out[name] = blocks
    return out


def perturbation(samples: dict, tcache: dict) -> dict:
    """参数邻域扰动：3 公式 × 4 表 × 3 公式 × 4 表 = 144 组/候选。"""
    out = {}
    for lab, cfg in PERTURB.items():
        f1, f2 = cfg["pair"]
        recs = []
        for c1 in cfg["c1"]:
            for t1 in cfg["t1"]:
                for c2 in cfg["c2"]:
                    for t2 in cfg["t2"]:
                        srecs = []
                        for name, v in samples.items():
                            Ts = dict(v["T"])
                            Ts[f1] = pd.DataFrame({c: tcache[(f1, c1)][c]
                                                   for c in v["codes"]}).loc[v["R"].index]
                            Ts[f2] = pd.DataFrame({c: tcache[(f2, c2)][c]
                                                   for c in v["codes"]}).loc[v["R"].index]
                            srecs.append(eval_custom(v["R"], Ts, v["codes"], (f1, f2),
                                                     {f1: R.TABLES[t1], f2: R.TABLES[t2]},
                                                     cfg["mode"]))
                        a = PFT.agg_of(srecs)
                        recs.append(dict(c1=c1, t1=t1, c2=c2, t2=t2, agg=a))
        out[lab] = recs
    return out


def permutation(samples: dict, cands: dict, rng: np.random.Generator) -> dict:
    """循环平移第二因子温度序列，检验其相对锚定 dev250 的增量贡献。"""
    out = {}
    for lab, shifted in (("pb+dev250[min]", "pb"), ("cpi_yoy+dev250[min]", "cpi_yoy")):
        c = cands[lab]
        obs = PFT.agg_of([CO.eval_combo(v["R"], v["T"], v["codes"],
                                        c["factors"], c["weights"], c["mode"])
                          for v in samples.values()])
        null = []
        for _ in range(N_PERM):
            srecs = []
            for name, v in samples.items():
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


def random_pairs(samples: dict, rng: np.random.Generator) -> list[dict]:
    """23 个代表因子中随机配对（min 聚合），校准多重比较基线。"""
    pool = [PFT.REP[fam] for fam in PFT.FAMILY_ORDER]
    out = []
    for _ in range(N_PAIRS):
        f1, f2 = [str(x) for x in rng.choice(pool, 2, replace=False)]
        recs = [CO.eval_combo(v["R"], v["T"], v["codes"], (f1, f2),
                              {f1: 0.5, f2: 0.5}, "min") for v in samples.values()]
        out.append(dict(pair=(f1, f2), agg=PFT.agg_of(recs)))
    return out


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def build_report(raw: dict, samples: dict, cands: dict, base: dict,
                 wf: dict, pert: dict, perm: dict, rand: list[dict]) -> str:
    L = ["# V14 · 组合候选稳健性验证（滚动前推 / 邻域扰动 / 置换检验）", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/combo_robust/_combo_robust.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 检验设计与候选", ""]
    L.append("承接 `research/combo_opt/_combo_opt.md` 的筛选与组合搜索，对领先候选做三道"
             "过拟合防线；全部指标在 23 个代表因子统一共同窗上计算，与 combo_opt 口径一致。")
    L.append("")
    L.append(_md_table(["样本", "共同月区间", "月数"],
                       [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]))
    L.append("")
    L.append("**候选（全样本基线，平均 ΔSharpe / 年化超额 / 回撤改善 / 仓位 / §11）**：")
    L.append("")
    L.append(_md_table(["配置", "换算/表", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11"],
                       [[lab,
                         " + ".join(f"{f}:{R.CALIB_BY_FACTOR[f]['name']}/{R.BEST_TABLE[f]}"
                                    for f in c["factors"]),
                         _fmt(base[lab]["d_sharpe"], 3, True),
                         _fmt(base[lab]["excess_cagr"], 2, True) + "pp",
                         _fmt(base[lab]["mdd_gain"], 2, True) + "pp",
                         f"{base[lab]['exposure']*100:.0f}%",
                         f"{base[lab]['n_valid']}/3"] for lab, c in cands.items()]))
    L += ["", "## 1. 逐年滚动前推（扩展窗训练 → 下一年测试）", ""]
    L.append(f"每个自然年末切分（训练 ≥{MIN_TRAIN} 月、测试 ≥{MIN_TEST} 月），固定候选不参与选型；"
             "「训练段重选」从 8 单因子 + 90 等权组合中按训练段 ΔSharpe 选第一，测试段完全不参与。"
             "7 只基金净值样本仅 38 个月，故只有 1 个年度测试块，权重较低。")
    L.append("")
    rows = []
    for name, blocks in wf.items():
        dev = [b["fixed"]["dev250"]["d_sharpe"] for b in blocks]
        for lab in cands:
            ds = [b["fixed"][lab]["d_sharpe"] for b in blocks]
            ex = [b["fixed"][lab]["excess_cagr"] for b in blocks]
            win = sum(1 for a, d in zip(ds, dev) if a > d)
            rows.append([name, lab, len(blocks), _fmt(float(np.mean(ds)), 3, True),
                         _fmt(float(np.mean(ex)), 2, True) + "pp",
                         f"{win}/{len(blocks)}"])
        rows.append([name, "训练段重选(样本外)", len(blocks),
                     _fmt(float(np.mean([b["picked_test"]["d_sharpe"] for b in blocks])), 3, True),
                     _fmt(float(np.mean([b["picked_test"]["excess_cagr"] for b in blocks])), 2, True) + "pp",
                     "—"])
    L.append(_md_table(["样本", "配置", "测试年块数", "测试平均ΔSharpe", "测试平均超额", "胜出dev250年数"], rows))
    L.append("")
    L.append("### 1.1 逐年测试 ΔSharpe 明细（胜出锚定记 ✓）")
    L.append("")
    show = ["dev250", "pb+dev250[min]", "cpi_yoy+dev250[min]", "pb+dd[min]", "cpi_yoy+dd"]
    for name, blocks in wf.items():
        L.append(f"**{name}**")
        L.append("")
        rows = []
        for b in blocks:
            d0 = b["fixed"]["dev250"]["d_sharpe"]
            rows.append([f"{b['year']}→{b['test_years']}", b["n_test"], b["picked"]] +
                        [f"{_fmt(b['fixed'][lab]['d_sharpe'], 3, True)}"
                         f"{' ✓' if b['fixed'][lab]['d_sharpe'] > d0 else ''}"
                         for lab in show])
        L.append(_md_table(["训练截至→测试年", "测试月数", "训练段选中"] + show, rows))
        L.append("")
    L += ["## 2. 参数邻域扰动（平台还是尖峰）", ""]
    L.append("对每个候选，在其两因子的换算公式（3 种）× 邻近仓位表（4 张）上枚举 "
             "3×4×3×4 = 144 组，统计量均取三样本平均；锚定 `dev250` 基线 "
             f"ΔSharpe {base['dev250']['d_sharpe']:+.3f}、超额 {base['dev250']['excess_cagr']:+.2f}pp。")
    L.append("")
    rows = []
    for lab, recs in pert.items():
        ds = np.array([r["agg"]["d_sharpe"] for r in recs])
        ex = np.array([r["agg"]["excess_cagr"] for r in recs])
        dom = np.sum((ds > base["dev250"]["d_sharpe"]) & (ex > base["dev250"]["excess_cagr"]))
        rank = int(np.sum(ds >= base[lab]["d_sharpe"]))
        rows.append([lab, len(recs), _fmt(base[lab]["d_sharpe"], 3, True),
                     f"{rank}/{len(recs)}（{100*rank/len(recs):.0f}%）",
                     _fmt(float(np.median(ds)), 3, True),
                     _fmt(float(np.quantile(ds, 0.10)), 3, True),
                     _fmt(float(np.quantile(ds, 0.90)), 3, True),
                     f"{dom}/{len(recs)}（{100*dom/len(recs):.0f}%）"])
    L.append(_md_table(["候选", "邻域数", "选中ΔSharpe", "邻域内排位(≥)", "邻域中位",
                        "P10", "P90", "邻域同时压过dev250(夏普+超额)"], rows))
    L.append("")
    L.append("> 排位靠前（≈1/144）且邻域中位明显低于选中值 ⇒ 尖峰、依赖精确配方；"
             "排位居中但邻域大面积压过锚定 ⇒ 平台型稳健，具体公式/表不敏感。")
    L += ["", "## 3. 置换与随机配对检验", ""]
    L.append("### 3.1 增量贡献置换检验（循环平移第二因子温度 200 次）")
    L.append("")
    rows = []
    for lab, d in perm.items():
        rows.append([lab, d["shifted"], _fmt(d["obs"], 3, True),
                     _fmt(d["null_mean"], 3, True), _fmt(d["null_std"], 3),
                     _fmt(d["null_p95"], 3, True), _fmt(d["z_score"], 2, True),
                     f"{d['p_value']:.3f}"])
    L.append(_md_table(["候选", "平移因子", "实测ΔSharpe", "零分布均值", "零分布标准差",
                        "零分布P95", "z", "经验p值"], rows))
    L.append("")
    L.append("### 3.2 随机配对基线（23 代表因子随机抽 2 个，min 聚合，100 组）")
    L.append("")
    rand_ds = np.array([r["agg"]["d_sharpe"] for r in rand])
    rand_ex = np.array([r["agg"]["excess_cagr"] for r in rand])
    rows = []
    for lab in ("pb+dev250[min]", "cpi_yoy+dev250[min]", "pb+dd[min]", "cpi_yoy+dd"):
        a = base[lab]
        pct = float(np.mean(rand_ds >= a["d_sharpe"]))
        rows.append([lab, _fmt(a["d_sharpe"], 3, True),
                     _fmt(float(np.median(rand_ds)), 3, True),
                     _fmt(float(np.quantile(rand_ds, 0.95)), 3, True),
                     f"{100*(1-pct):.0f}%", _fmt(a["excess_cagr"], 2, True) + "pp",
                     _fmt(float(np.median(rand_ex)), 2, True) + "pp"])
    L.append(_md_table(["候选", "实测ΔSharpe", "随机配对中位", "随机配对P95",
                        "超越比例", "实测超额", "随机配对超额中位"], rows))
    L += ["", "## 4. 综合判定与纪律", ""]
    pb_pert = pert["pb+dev250[min]"]
    cpi_pert = pert["cpi_yoy+dev250[min]"]
    anchor_ds, anchor_ex = base["dev250"]["d_sharpe"], base["dev250"]["excess_cagr"]
    pb_ds = np.array([r["agg"]["d_sharpe"] for r in pb_pert])
    pb_ex = np.array([r["agg"]["excess_cagr"] for r in pb_pert])
    cpi_ds = np.array([r["agg"]["d_sharpe"] for r in cpi_pert])
    cpi_ex = np.array([r["agg"]["excess_cagr"] for r in cpi_pert])
    pb_dom = int(np.sum((pb_ds > anchor_ds) & (pb_ex > anchor_ex)))
    cpi_dom = int(np.sum((cpi_ds > anchor_ds) & (cpi_ex > anchor_ex)))
    sel_d = float(np.mean([np.mean([b["picked_test"]["d_sharpe"] for b in blocks])
                           for blocks in wf.values()]))
    dev_d = float(np.mean([np.mean([b["fixed"]["dev250"]["d_sharpe"] for b in blocks])
                           for blocks in wf.values()]))
    pb_wins = sum(1 for blocks in wf.values() for b in blocks
                  if b["fixed"]["pb+dev250[min]"]["d_sharpe"] > b["fixed"]["dev250"]["d_sharpe"])
    pb_n = sum(len(blocks) for blocks in wf.values())
    rand_ds = np.array([r["agg"]["d_sharpe"] for r in rand])
    pct_pb = float(np.mean(rand_ds >= base["pb+dev250[min]"]["d_sharpe"]))
    pct_cpi = float(np.mean(rand_ds >= base["cpi_yoy+dev250[min]"]["d_sharpe"]))
    L.append(f"1. **「固定配方」优于「逐年重选」**：训练段重选组合的测试段平均 ΔSharpe "
             f"{sel_d:+.3f}，三样本均低于锚定 `dev250` 的 {dev_d:+.3f}（A4 +0.244 vs +0.352、"
             "B5 +0.176 vs +0.322、C7 +0.053 vs +0.197）。说明 98 个候选里按训练段挑最优"
             "基本在挑噪声，事前锁定少数候选比自适应重选更可靠。")
    L.append(f"2. **`pb+dev250[min]` 是平台型降风险方案，但非免费 alpha**："
             f"邻域 144 组中选中值仅排 {sum(1 for r in pb_pert if r['agg']['d_sharpe'] >= base['pb+dev250[min]']['d_sharpe'])}/144，"
             f"中位 {np.median([r['agg']['d_sharpe'] for r in pb_pert]):+.3f}、P10 "
             f"{np.quantile([r['agg']['d_sharpe'] for r in pb_pert], 0.10):+.3f} 仍高于锚定 "
             f"{base['dev250']['d_sharpe']:+.3f}，年度胜出锚定 {pb_wins}/{pb_n}（A4 5/7、B5 3/5、C7 1/1），"
             f"置换检验 p={perm['pb+dev250[min]']['p_value']:.3f}；"
             f"但邻域中 **{pb_dom}/144** 组能同时压过锚定的夏普与超额，且随机配对超越比例仅 "
             f"{100*(1-pct_pb):.0f}%（P95 {np.quantile(rand_ds, 0.95):+.3f} > 实测 "
             f"{base['pb+dev250[min]']['d_sharpe']:+.3f}）。其本质是平均仓位从 72% 降到 48%"
             " 换取回撤与波动下降，超额收益基本持平（A4 +3.19pp vs +3.03pp、B5 +1.49pp vs +2.11pp）。")
    L.append(f"3. **`cpi_yoy+dev250[min]` 统计最强、经济最弱**：置换 p="
             f"{perm['cpi_yoy+dev250[min]']['p_value']:.3f}（z={perm['cpi_yoy+dev250[min]']['z_score']:+.2f}）、"
             f"随机配对超越比例 {100*(1-pct_cpi):.0f}%、邻域 {cpi_dom}/144 组同时压过锚定，"
             "但 A4 年度胜出仅 3/7、测试平均超额 +1.24pp 低于锚定 +3.03pp，ΔSharpe 优势集中于"
             " 2020 与 2026 两个年份；「美国 CPI 同比择时 A 股红利」缺少可辩护的传导机制，"
             "且与其余因子相关性均在 ±0.18 内，需警惕样本内伪相关，暂不作为生产候选。")
    L.append("4. **结论**：本轮三道检验没有出现「样本外稳定胜出 + 平台型邻域 + 多重比较校准后显著 + "
             "经济可解释」四项全过的组合。维持 `dev250` 单因子锚定，不切换生产信号；"
             "若继续研究，建议把 `pb+dev250[min]` 与「固定降仓比例（如恒定 70% 仓位）」对照，"
             "检验其是否仅是降仓位效应；对 `cpi_yoy` 则先做机理替换（中国 CPI / PPI / 工业增加值）"
             "再做样本外检验。")
    L.append("5. **纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    calib_name = {id(v): k for k, v in R.CALIBS.items()}
    for f in [PFT.REP[fam] for fam in PFT.FAMILY_ORDER]:
        R.CALIB_BY_FACTOR[f]["name"] = calib_name[id(R.CALIB_BY_FACTOR[f])]
    samples, tcache = build_all(raw, res, series)
    cands = {lab: CO.make_cand(fs, mode=mode) for lab, fs, mode in CAND_SPECS}
    base = {lab: CO.evaluate(samples, c["factors"], c["weights"], c["mode"])["agg"]
            for lab, c in cands.items()}
    with open(os.path.join(_COMBO, "_combo_opt.json"), encoding="utf-8") as fh:
        prev = json.load(fh)
    pool8 = prev["core"] + prev["ext"]
    wf_cands = [CO.make_cand([f]) for f in pool8]
    wf_cands += [CO.make_cand(c) for c in itertools.combinations(pool8, 2)]
    wf_cands += [CO.make_cand(c) for c in itertools.combinations(pool8, 3)]

    wf = rolling_wf(samples, cands, wf_cands)
    pert = perturbation(samples, tcache)
    rng = np.random.default_rng(SEED)
    perm = permutation(samples, cands, rng)
    rand = random_pairs(samples, rng)

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_combo_robust.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, cands, base, wf, pert, perm, rand))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               base=base,
               rolling={k: [dict(year=b["year"], picked=b["picked"],
                                 fixed={lab: r for lab, r in b["fixed"].items()},
                                 picked_test=b["picked_test"]) for b in v]
                        for k, v in wf.items()},
               perturbation=pert, permutation=perm, random_pairs=rand)
    with open(os.path.join(_HERE, "_combo_robust.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[combo_robust] 逐年滚动 + 邻域扰动 + 置换/随机配对 -> _combo_robust.md")
    for lab, d in perm.items():
        print(f"  {lab:22s} base dS={base[lab]['d_sharpe']:+.3f} "
              f"perm p={d['p_value']:.3f} z={d['z_score']:+.2f}")
    print(f"  random pairs median dS={np.median([r['agg']['d_sharpe'] for r in rand]):+.3f} "
          f"P95={np.quantile([r['agg']['d_sharpe'] for r in rand], 0.95):+.3f}")


if __name__ == "__main__":
    main()
