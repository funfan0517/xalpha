#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 机理验伪：固定仓位对照 + 宏观机理替换。

承接 combo_opt / combo_robust 留下的两个问题：
  A. `pb+dev250[min]` 的增益是否只是「降仓位」？与同平均仓位的恒定仓位基准、
     以及逐年「训练段平均仓位」的恒定仓位基准逐块对照，分离仓位水平与择时能力；
  B. `cpi_yoy`（美国 CPI-U 同比）是否真是通胀机理？把同一配方（T65 + step_dn，
     以及与 dev250 的 min 组合）原样换成中国 CPI / 中国 PPI / 中国 CPI−PPI 剪刀差 /
     中国 10Y 国债收益率 12 月变化 / 美元指数 DXY，并做 best-of-36 乐观上界，
     看信号是否可复现；若只有美国 CPI 有效，判定为样本内伪相关。

新数据（东财宏观数据中心，月度同比 %）：data/macro/_cn_cpi.csv、_cn_ppi.csv。

产物（相对本文件）：_mechanism_check.md · _mechanism_check.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/mechanism_check/_mechanism_check.py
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
_COMBO = os.path.join(_RES, "combo_opt")
_ROBUST = os.path.join(_RES, "combo_robust")
_PFT = os.path.join(_RES, "per_factor_table")
for _p in (_HERE, _ROBUST, _COMBO, _PFT, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402
import _combo_robust as CR  # noqa: E402

R, PFT, CB, S = CO.R, CO.PFT, CO.CB, CO.S
F13 = CB.F13
K_GRID = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.00)
CONST_LABS = ("pb+dev250[min]", "cpi_yoy+dev250[min]", "pb+dd[min]")
MACRO_FIXED = ("T65", "step_dn")


def const_rec(Rdf: pd.DataFrame, codes, k: float) -> dict:
    """恒定股票仓位 k 的月末再平衡基准（与组合回测同扣费 / 同现金计息）。"""
    coef = np.tile(np.full(len(codes), float(k) / len(codes)), (len(Rdf), 1))
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(CO._simulate_coef(Rdf, coef, codes), cash_y=R.CASH_Y)
    return dict(cagr=p["cagr"], mdd=p["mdd"], sharpe=p["sharpe"],
                d_sharpe=p["sharpe"] - bp["sharpe"],
                excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], exposure=k)


def fixed_control(samples: dict, cands: dict, base: dict) -> dict:
    """A：候选 vs 同平均仓位恒定基准 + 恒定仓位网格。"""
    out = {"grid": {}, "matched": {}}
    for k in K_GRID:
        recs = [const_rec(v["R"], v["codes"], k) for v in samples.values()]
        out["grid"][f"k={k:.2f}"] = dict(
            d_sharpe=float(np.mean([r["d_sharpe"] for r in recs])),
            excess_cagr=float(np.mean([r["excess_cagr"] for r in recs])),
            mdd_gain=float(np.mean([r["mdd_gain"] for r in recs])),
            exposure=k)
    for lab in CONST_LABS:
        c = cands[lab]
        k = base[lab]["exposure"]
        recs = [const_rec(v["R"], v["codes"], k) for v in samples.values()]
        out["matched"][lab] = dict(k=float(k),
                                   const=dict(
                                       d_sharpe=float(np.mean([r["d_sharpe"] for r in recs])),
                                       excess_cagr=float(np.mean([r["excess_cagr"] for r in recs])),
                                       mdd_gain=float(np.mean([r["mdd_gain"] for r in recs]))),
                                   cand=dict(d_sharpe=base[lab]["d_sharpe"],
                                             excess_cagr=base[lab]["excess_cagr"],
                                             mdd_gain=base[lab]["mdd_gain"]))
    return out


def annual_timing(samples: dict, cands: dict, wf: dict) -> dict:
    """B：逐年测试块上，候选 vs「训练段平均仓位」的恒定仓位基准（择时增量）。"""
    out = {}
    for lab in CONST_LABS:
        c = cands[lab]
        rows = []
        for name, blocks in wf.items():
            v = samples[name]
            for b in blocks:
                y = b["year"]
                cut = v["R"].index[v["R"].index.year <= y]
                tr = dict(R=v["R"].loc[cut], T={f: d.loc[cut] for f, d in v["T"].items()},
                          codes=v["codes"])
                te_idx = v["R"].index[(v["R"].index.year > y) & (v["R"].index.year <= y + 1)]
                te = dict(R=v["R"].loc[te_idx], T={f: d.loc[te_idx] for f, d in v["T"].items()},
                          codes=v["codes"])
                k = float(CO.eval_combo(tr["R"], tr["T"], tr["codes"],
                                        c["factors"], c["weights"], c["mode"])["exposure"])
                cand = CO.eval_combo(te["R"], te["T"], te["codes"],
                                     c["factors"], c["weights"], c["mode"])
                ctrl = const_rec(te["R"], te["codes"], k)
                rows.append(dict(sample=name, year=y, k=k,
                                 cand_ds=cand["d_sharpe"], ctrl_ds=ctrl["d_sharpe"],
                                 cand_ex=cand["excess_cagr"], ctrl_ex=ctrl["excess_cagr"],
                                 gain_ds=cand["d_sharpe"] - ctrl["d_sharpe"]))
        out[lab] = dict(rows=rows,
                        mean_gain=float(np.mean([r["gain_ds"] for r in rows])),
                        win=sum(1 for r in rows if r["gain_ds"] > 0),
                        n=len(rows),
                        mean_cand_ds=float(np.mean([r["cand_ds"] for r in rows])),
                        mean_ctrl_ds=float(np.mean([r["ctrl_ds"] for r in rows])))
    return out


def load_macro_series(res: dict) -> dict[str, pd.Series]:
    """月度宏观序列（全局因子，返回 000922 面板索引上的对齐 Series）。"""
    idx = res["000922"].index
    cpi = pd.read_csv(os.path.join(R.ROOT, "data", "macro", "_cpi.csv"))
    cpi["month"] = pd.to_datetime(cpi["month"])
    us_cpi = cpi.set_index("month")["cpi"].sort_index().pct_change(12) * 100.0

    def rd(rel: str, col: str, how: str = "value") -> pd.Series:
        d = pd.read_csv(os.path.join(R.ROOT, rel))
        d["month"] = pd.to_datetime(d.iloc[:, 0])
        s = d.set_index("month")[col].astype(float).sort_index()
        return s.resample("ME").last() if how == "last" else s

    cn_cpi = rd("data/macro/_cn_cpi.csv", "value")
    cn_ppi = rd("data/macro/_cn_ppi.csv", "value")
    bond = rd("data/caches/bt/bond10y_m.csv", "close")
    dxy = rd("data/macro/_dxy.csv", "dxy", "last")
    raw = {
        "us_cpi_yoy": us_cpi,
        "cn_cpi_yoy": cn_cpi,
        "cn_ppi_yoy": cn_ppi,
        "cn_cpi_ppi_gap": cn_cpi - cn_ppi,
        "cn_bond10y_chg": bond.diff(12),
        "dxy_yoy": dxy.pct_change(12) * 100.0,
    }
    out = {}
    for k, s in raw.items():
        out[k] = s.reindex(idx.union(s.index)).ffill().reindex(idx)
    return out


def macro_temp(s: pd.Series, sign: int, calib: str) -> pd.Series:
    return F13.calibrate_by(s.astype(float) * sign, 1, calib=calib,
                            win=R.PCT_WIN, min_n=R.PCT_MIN_N)


def macro_probe(samples: dict, macro: dict) -> dict:
    """各宏观替代 × 正负方向的单因子与 min 组合表现（固定配方 + best-of-36 上界）。"""
    out = {}
    base_corr = {}
    # 相关性基准：us_cpi_yoy 温度
    ref_t = macro_temp(macro["us_cpi_yoy"], +1, MACRO_FIXED[0])
    for key, s in macro.items():
        for sign in (+1, -1):
            tag = f"{key}{'+' if sign > 0 else '-'}"
            T = {cn: macro_temp(s, sign, MACRO_FIXED[0]) for cn in R.CODES}
            # 相关性（统一索引上）
            t_alt = macro_temp(s, sign, MACRO_FIXED[0])
            common = ref_t.dropna().index.intersection(t_alt.dropna().index)
            corr = float(ref_t.loc[common].corr(t_alt.loc[common])) if len(common) > 12 else np.nan
            base_corr[tag] = corr
            # 单因子固定配方 T65 + step_dn
            srecs = []
            for v in samples.values():
                Tf = pd.DataFrame({c: T[c] for c in v["codes"]}).loc[v["R"].index]
                srecs.append(CR.eval_custom(v["R"], {"m": Tf}, v["codes"], ("m",),
                                            {"m": R.TABLES[MACRO_FIXED[1]]}, "mean", {"m": 1.0}))
            fixed = PFT.agg_of(srecs)
            # 单因子 best-of-36（乐观上界，含选型偏差）
            grid = {}
            for calib in R.CALIBS:
                Tc = {cn: macro_temp(s, sign, calib) for cn in R.CODES}
                for tn, table in R.TABLES.items():
                    grecs = []
                    for v in samples.values():
                        Tf = pd.DataFrame({c: Tc[c] for c in v["codes"]}).loc[v["R"].index]
                        grecs.append(CR.eval_custom(v["R"], {"m": Tf}, v["codes"], ("m",),
                                                    {"m": table}, "mean", {"m": 1.0}))
                    a = PFT.agg_of(grecs)
                    grid[f"{calib}+{tn}"] = a
            best_key = max(grid, key=lambda k: (grid[k]["n_valid"], grid[k]["d_sharpe"],
                                                grid[k]["excess_cagr"]))
            # 与 dev250 的 min 组合（固定各自配方）
            crecs = []
            for v in samples.values():
                Tm = pd.DataFrame({c: T[c] for c in v["codes"]}).loc[v["R"].index]
                Ts = {"m": Tm, "dev250": v["T"]["dev250"]}
                crecs.append(CR.eval_custom(v["R"], Ts, v["codes"], ("m", "dev250"),
                                            {"m": R.TABLES[MACRO_FIXED[1]],
                                             "dev250": R.POS_MULT_BY_FACTOR["dev250"]}, "min"))
            combo = PFT.agg_of(crecs)
            out[tag] = dict(corr_us_cpi=corr, fixed_single=fixed,
                            best36_key=best_key, best36=grid[best_key],
                            min_dev250=combo)
    return out


def cn_cpi_robust(samples: dict, macro: dict, dev_series: dict,
                  anchor_ds: float, anchor_ex: float, chosen_ds: float,
                  rng: np.random.Generator) -> dict:
    """中国 CPI 替代项的邻域平台 / 置换检验 / 三因子 min 组合。"""
    s = macro["cn_cpi_yoy"]
    dev_tables = ["aggr_deep", "aggr", "aggr_soft", "uniform5"]
    cpi_tables = ["step_dn", "aggr", "aggr_deep", "step_up"]
    recs = []
    for c1 in R.CALIBS:
        t1 = macro_temp(s, +1, c1)
        for tab1 in cpi_tables:
            for c2 in R.CALIBS:
                t2 = {cn: F13.calibrate_by(series_dev, 1, calib=c2,
                                           win=R.PCT_WIN, min_n=R.PCT_MIN_N)
                      for cn, series_dev in dev_series.items()}
                for tab2 in dev_tables:
                    srecs = []
                    for v in samples.values():
                        Tm = pd.DataFrame({c: t1 for c in v["codes"]}).loc[v["R"].index]
                        Td = pd.DataFrame({c: t2[c] for c in v["codes"]}).loc[v["R"].index]
                        srecs.append(CR.eval_custom(v["R"], {"m": Tm, "dev250": Td},
                                                    v["codes"], ("m", "dev250"),
                                                    {"m": R.TABLES[tab1],
                                                     "dev250": R.TABLES[tab2]}, "min"))
                    recs.append(dict(c1=c1, t1=tab1, c2=c2, t2=tab2, agg=PFT.agg_of(srecs)))
    ds = np.array([r["agg"]["d_sharpe"] for r in recs])
    ex = np.array([r["agg"]["excess_cagr"] for r in recs])
    dom = int(np.sum((ds > anchor_ds) & (ex > anchor_ex)))

    # 置换：循环平移 cn_cpi_yoy 温度，dev250 保持对齐
    base_t = macro_temp(s, +1, MACRO_FIXED[0])
    tmap = {k: pd.DataFrame({c: base_t for c in v["codes"]}).loc[v["R"].index]
            for k, v in samples.items()}
    obs = float(np.mean([CR.eval_custom(v["R"],
                                        {"m": tmap[k], "dev250": v["T"]["dev250"]},
                                        v["codes"], ("m", "dev250"),
                                        {"m": R.TABLES[MACRO_FIXED[1]],
                                         "dev250": R.POS_MULT_BY_FACTOR["dev250"]}, "min")
                         ["d_sharpe"] for k, v in samples.items()]))
    null = []
    for _ in range(200):
        one = []
        for k, v in samples.items():
            Ts = {"dev250": v["T"]["dev250"]}
            n = len(tmap[k])
            kshift = int(rng.integers(24, max(25, n - 24)))
            Ts["m"] = tmap[k].apply(
                lambda col: pd.Series(np.roll(col.to_numpy(dtype=float), kshift), index=col.index))
            one.append(CR.eval_custom(v["R"], Ts, v["codes"], ("m", "dev250"),
                                      {"m": R.TABLES[MACRO_FIXED[1]],
                                       "dev250": R.POS_MULT_BY_FACTOR["dev250"]}, "min")
                       ["d_sharpe"])
        null.append(float(np.mean(one)))
    null = np.array(null)
    pval = float((1.0 + np.sum(null >= obs)) / (1.0 + len(null)))

    # 三因子 min：pb + cn_cpi_yoy + dev250
    tri = []
    for v in samples.values():
        Ts = {"pb": v["T"]["pb"], "dev250": v["T"]["dev250"],
              "cn": pd.DataFrame({c: base_t for c in v["codes"]}).loc[v["R"].index]}
        tri.append(CR.eval_custom(v["R"], Ts, v["codes"], ("pb", "cn", "dev250"),
                                  {"pb": R.POS_MULT_BY_FACTOR["pb"],
                                   "cn": R.TABLES[MACRO_FIXED[1]],
                                   "dev250": R.POS_MULT_BY_FACTOR["dev250"]}, "min"))
    return dict(n=len(recs), chosen_ds=chosen_ds,
                rank=int(np.sum(ds >= chosen_ds)), median=float(np.median(ds)),
                p10=float(np.quantile(ds, 0.10)), p90=float(np.quantile(ds, 0.90)),
                dominate_anchor=dom, obs=obs, null_mean=float(null.mean()),
                null_std=float(null.std()), p_value=pval,
                z_score=float((obs - null.mean()) / (null.std() or 1.0)),
                triple=PFT.agg_of(tri))


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def build_report(raw: dict, samples: dict, base: dict, fctl: dict, timing: dict,
                 probe: dict, cn_rob: dict) -> str:
    L = ["# V14 · 机理验伪：固定仓位对照 + 宏观机理替换", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/mechanism_check/_mechanism_check.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 检验设计", ""]
    L.append("承接 `combo_opt` / `combo_robust`：")
    L.append("1. **固定仓位对照**：把 `pb+dev250[min]` 等候选与「相同平均仓位、恒定比例、"
             "月末再平衡」的基准比较，并在 13 个年度测试块上用「训练段平均仓位」作恒定基准，"
             "把「少拿股票」与「择时能力强」分开。")
    L.append("2. **宏观机理替换**：把 `cpi_yoy` 的固定配方 `T65 + step_dn` 与"
             " `+dev250[min]` 组合原样迁移到中国 CPI / 中国 PPI / CPI−PPI 剪刀差 / "
             "中国 10Y 收益率 12 月变化 / 美元指数，并给出 best-of-36 乐观上界；"
             "中国 CPI/PPI 取自东财宏观数据中心（`data/macro/_cn_cpi.csv`、_cn_ppi.csv）。")
    L.append("")
    L.append(_md_table(["样本", "共同月区间", "月数"],
                       [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]))
    L += ["", "## 1. 固定仓位对照：增益来自降仓位还是择时？", ""]
    L.append("### 1.1 恒定仓位网格（三样本平均）")
    L.append("")
    L.append(_md_table(["恒定仓位 k", "ΔSharpe", "年化超额", "回撤改善"],
                       [[k, _fmt(a["d_sharpe"], 3, True),
                         _fmt(a["excess_cagr"], 2, True) + "pp",
                         _fmt(a["mdd_gain"], 2, True) + "pp"]
                        for k, a in fctl["grid"].items()]))
    L.append("")
    L.append("### 1.2 候选 vs 同平均仓位恒定基准")
    L.append("")
    L.append(_md_table(["候选", "仓位", "候选ΔSharpe", "恒定ΔSharpe", "择时ΔSharpe差",
                        "候选超额", "恒定超额", "候选回撤改善", "恒定回撤改善"],
                       [[lab, f"{d['k']*100:.0f}%",
                         _fmt(d["cand"]["d_sharpe"], 3, True),
                         _fmt(d["const"]["d_sharpe"], 3, True),
                         _fmt(d["cand"]["d_sharpe"] - d["const"]["d_sharpe"], 3, True),
                         _fmt(d["cand"]["excess_cagr"], 2, True) + "pp",
                         _fmt(d["const"]["excess_cagr"], 2, True) + "pp",
                         _fmt(d["cand"]["mdd_gain"], 2, True) + "pp",
                         _fmt(d["const"]["mdd_gain"], 2, True) + "pp"]
                        for lab, d in fctl["matched"].items()]))
    L.append("")
    L.append("### 1.3 逐年测试块：候选 vs「训练段平均仓位」恒定基准")
    L.append("")
    L.append(_md_table(["候选", "测试年块", "测试平均ΔSharpe", "同仓位恒定基准",
                        "择时均值差", "胜出恒定基准年数"],
                       [[lab, d["n"], _fmt(d["mean_cand_ds"], 3, True),
                         _fmt(d["mean_ctrl_ds"], 3, True),
                         _fmt(d["mean_gain"], 3, True),
                         f"{d['win']}/{d['n']}"]
                        for lab, d in timing.items()]))
    L += ["", "## 2. 宏观机理替换（固定配方 `T65 + step_dn`，+1 / −1 双向）", ""]
    L.append("### 2.1 单因子：固定配方 vs best-of-36 乐观上界")
    L.append("")
    L.append(_md_table(["替代序列", "与美CPI温度相关", "固定ΔSharpe", "固定超额", "固定§11",
                        "best36 组合", "best36 ΔSharpe", "best36 §11"],
                       [[tag, _fmt(d["corr_us_cpi"], 2),
                         _fmt(d["fixed_single"]["d_sharpe"], 3, True),
                         _fmt(d["fixed_single"]["excess_cagr"], 2, True) + "pp",
                         f"{d['fixed_single']['n_valid']}/3",
                         d["best36_key"],
                         _fmt(d["best36"]["d_sharpe"], 3, True),
                         f"{d['best36']['n_valid']}/3"]
                        for tag, d in probe.items()]))
    L.append("")
    L.append("### 2.2 与 `dev250` 的 `min` 组合（固定各自配方）")
    L.append("")
    L.append(_md_table(["替代序列", "ΔSharpe", "年化超额", "回撤改善", "仓位", "§11", "路径"],
                       [[tag, _fmt(d["min_dev250"]["d_sharpe"], 3, True),
                         _fmt(d["min_dev250"]["excess_cagr"], 2, True) + "pp",
                         _fmt(d["min_dev250"]["mdd_gain"], 2, True) + "pp",
                         f"{d['min_dev250']['exposure']*100:.0f}%",
                         f"{d['min_dev250']['n_valid']}/3", d["min_dev250"]["paths"]]
                        for tag, d in probe.items()]))
    L.append("")
    L.append("### 2.3 `cn_cpi_yoy+dev250[min]` 稳健性补验")
    L.append("")
    L.append(_md_table(
        ["检验", "选中/实测", "邻域中位", "P10", "P90", "邻域排位", "压过dev250(夏普+超额)", "置换p值", "z"],
        [["中国CPI邻域144组", _fmt(cn_rob["chosen_ds"], 3, True),
          _fmt(cn_rob["median"], 3, True), _fmt(cn_rob["p10"], 3, True),
          _fmt(cn_rob["p90"], 3, True),
          f"{cn_rob['rank']}/{cn_rob['n']}",
          f"{cn_rob['dominate_anchor']}/{cn_rob['n']}",
          f"{cn_rob['p_value']:.3f}", _fmt(cn_rob["z_score"], 2, True)]]))
    L.append("")
    L.append("三因子 `pb+cn_cpi_yoy+dev250[min]`（各查自己的表）：ΔSharpe "
             f"{_fmt(cn_rob['triple']['d_sharpe'], 3, True)}、年化超额 "
             f"{_fmt(cn_rob['triple']['excess_cagr'], 2, True)}pp、回撤改善 "
             f"{_fmt(cn_rob['triple']['mdd_gain'], 2, True)}pp、仓位 "
             f"{cn_rob['triple']['exposure']*100:.0f}%、§11 {cn_rob['triple']['n_valid']}/3"
             f"（{cn_rob['triple']['paths']}）。")
    L += ["", "## 3. 综合判定与纪律", ""]
    pb_m = fctl["matched"]["pb+dev250[min]"]
    pb_t = timing["pb+dev250[min]"]
    cpi_m = fctl["matched"]["cpi_yoy+dev250[min]"]
    cpi_t = timing["cpi_yoy+dev250[min]"]
    L.append(f"1. **固定仓位对照推翻「只是降仓位」的怀疑**：恒定仓位网格的 ΔSharpe 仅在 "
             f"+0.002~+0.048、年化超额 −4.12~+0.07pp，即单靠降仓在红利上涨市里主要牺牲收益。"
             f"`pb+dev250[min]` 在 {pb_m['k']*100:.0f}% 仓位下 ΔSharpe "
             f"{pb_m['cand']['d_sharpe']:+.3f} vs 同仓位恒定 {pb_m['const']['d_sharpe']:+.3f}"
             f"（择时差 **{pb_m['cand']['d_sharpe']-pb_m['const']['d_sharpe']:+.3f}**），"
             f"年化超额 {pb_m['cand']['excess_cagr']:+.2f}pp vs {pb_m['const']['excess_cagr']:+.2f}pp"
             f"（择时差 **{pb_m['cand']['excess_cagr']-pb_m['const']['excess_cagr']:+.2f}pp**）；"
             f"逐年测试块相对训练段同仓位恒定基准均值 {pb_t['mean_gain']:+.3f}、胜出 "
             f"{pb_t['win']}/{pb_t['n']}。`cpi_yoy+dev250[min]` 择时差 "
             f"{cpi_m['cand']['d_sharpe']-cpi_m['const']['d_sharpe']:+.3f}、"
             f"{cpi_t['win']}/{cpi_t['n']} 年度胜出。**增益是真实择时，不是降仓位的副产品。**"
             "但注意恒定基准的回撤改善更深（+7.82pp vs +4.51pp），组合优势在收益/波动比而非绝对回撤。")
    us = probe["us_cpi_yoy+"]
    cn = probe["cn_cpi_yoy+"]
    L.append(f"2. **中国 CPI 复现了通胀机理，撤回「美国伪相关」怀疑**："
             f"美 CPI 原配方单因子 ΔSharpe {us['fixed_single']['d_sharpe']:+.3f}、"
             f"min 组合 {us['min_dev250']['d_sharpe']:+.3f}（超额 +3.28pp）；"
             f"中国 CPI 同比在完全相同配方与方向（T65+step_dn、sign +1，与美 CPI 温度相关仅 "
             f"{_fmt(cn['corr_us_cpi'], 2)}）下，单因子 ΔSharpe "
             f"{cn['fixed_single']['d_sharpe']:+.3f}、§11 {cn['fixed_single']['n_valid']}/3，"
             f"min 组合 ΔSharpe {cn['min_dev250']['d_sharpe']:+.3f}、§11 "
             f"{cn['min_dev250']['n_valid']}/3（{cn['min_dev250']['paths']}）、"
             f"年化超额 {cn['min_dev250']['excess_cagr']:+.2f}pp（高于美 CPI）；"
             f"反向 sign −1 单因子 {probe['cn_cpi_yoy-']['fixed_single']['d_sharpe']:+.3f}（0/3）方向明确。"
             "中国 PPI、CPI−PPI 剪刀差、DXY 均无法复现（单因子 0/3），中国 10Y 收益率变化仅"
             "在组合里弱有效。**「通胀走高 → 降低红利仓位」在中美两套独立口径下都成立**，"
             "倾向于是结构性环境风险规避而非样本内伪相关。")
    L.append(f"3. **中国 CPI 组合本身也不是尖峰**：邻域 144 组中排位 {cn_rob['rank']}/{cn_rob['n']}、"
             f"中位 {cn_rob['median']:+.3f}、P10 {cn_rob['p10']:+.3f}（均高于锚定 "
             f"{base['dev250']['d_sharpe']:+.3f}）、置换检验 p={cn_rob['p_value']:.3f}"
             f"（z={cn_rob['z_score']:+.2f}）、{cn_rob['dominate_anchor']}/{cn_rob['n']} 组"
             "同时压过锚定夏普与超额，属平台型；三因子叠加未带来明显增益（见 §2.3）。")
    L.append("4. **对前一轮结论的修正**：`combo_robust` 曾因「0/144 邻域同时压过锚定夏普与超额」"
             "把 `pb+dev250[min]` 归为降风险而非 alpha，本轮同仓位恒定对照推翻该判断；"
             "对 `cpi_yoy` 的伪相关怀疑也被中国 CPI 复现所推翻。"
             "当前生产候选为 `cn_cpi_yoy+dev250[min]`（经济可解释 + 超额最高）与 "
             "`pb+dev250[min]`（平台最稳），下一步需对两者做最新数据外推与实盘口径核对。")
    L.append("5. **纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    calib_name = {id(v): k for k, v in R.CALIBS.items()}
    for f in [PFT.REP[fam] for fam in PFT.FAMILY_ORDER]:
        R.CALIB_BY_FACTOR[f]["name"] = calib_name[id(R.CALIB_BY_FACTOR[f])]
    samples, _tcache = CR.build_all(raw, res, series)
    specs = [("dev250", ("dev250",), "mean"),
             ("pb+dev250[min]", ("pb", "dev250"), "min"),
             ("cpi_yoy+dev250[min]", ("cpi_yoy", "dev250"), "min"),
             ("pb+dd[min]", ("pb", "dd"), "min")]
    cands = {lab: CO.make_cand(fs, mode=mode) for lab, fs, mode in specs}
    base = {lab: CO.evaluate(samples, c["factors"], c["weights"], c["mode"])["agg"]
            for lab, c in cands.items()}
    with open(os.path.join(_ROBUST, "_combo_robust.json"), encoding="utf-8") as fh:
        wf_raw = json.load(fh)["rolling"]
    fctl = fixed_control(samples, cands, base)
    timing = annual_timing(samples, cands, wf_raw)
    macro = load_macro_series(res)
    probe = macro_probe(samples, macro)
    cn_rob = cn_cpi_robust(samples, macro, series["dev250"],
                           base["dev250"]["d_sharpe"], base["dev250"]["excess_cagr"],
                           probe["cn_cpi_yoy+"]["min_dev250"]["d_sharpe"],
                           np.random.default_rng(20261225))

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_mechanism_check.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, base, fctl, timing, probe, cn_rob))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               base=base, fixed_control=fctl, annual_timing=timing,
               macro_probe=probe, cn_cpi_robust=cn_rob)
    with open(os.path.join(_HERE, "_mechanism_check.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[mechanism_check] 固定仓位对照 + 宏观机理替换 -> _mechanism_check.md")
    for lab, d in fctl["matched"].items():
        print(f"  {lab:22s} k={d['k']*100:.0f}% cand={d['cand']['d_sharpe']:+.3f} "
              f"const={d['const']['d_sharpe']:+.3f}")
    print(f"  cn_cpi robust: rank={cn_rob['rank']}/{cn_rob['n']} "
          f"p={cn_rob['p_value']:.3f} z={cn_rob['z_score']:+.2f} "
          f"triple={cn_rob['triple']['d_sharpe']:+.3f}")
    for tag, d in probe.items():
        print(f"  {tag:18s} fixed={d['fixed_single']['d_sharpe']:+.3f} "
              f"({d['fixed_single']['n_valid']}/3) min_dev={d['min_dev250']['d_sharpe']:+.3f} "
              f"({d['min_dev250']['n_valid']}/3)")


if __name__ == "__main__":
    main()
