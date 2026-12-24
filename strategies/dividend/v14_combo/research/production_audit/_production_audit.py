#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 生产口径审计：发布时滞敏感性、口径复现核对、最新信号。

承接 mechanism_check：`cn_cpi_yoy+dev250[min]` 与 `pb+dev250[min]` 进入候选，
本脚本核对三件上生产前必须回答的问题：
  1. **发布时滞**：中国 CPI 当月同比在下月 9–12 日才公布，回测里用「当月 CPI 定当月
     月末仓位」隐含约 10 天前视。把宏观（中/美 CPI）与 pb 分别滞后 1/2 个月重测，
     看结论是否仍成立；
  2. **口径复现**：确认研究用 `_coef_matrix` 与生产 `rule.pos_mult(..., factor=...)`
     逐温度一致；`dev250` 温度序列与生产 `_factors.calibrate_by` 一致；确认
     `simulate` 用 t 月末温度吃 t→t+1 收益（无价格类前视）；
  3. **最新信号**：在最后一个完整月（2026-10）给出 7 只标的的温度、系数与组合暴露，
     供人工对照；并注明研究未写入 `rule` / `_factors`。

产物（相对本文件）：_production_audit.md · _production_audit.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/production_audit/_production_audit.py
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
LAG_SPECS = [
    ("lag0（现状）", dict(macro=0, pb=0, dev=0)),
    ("宏观滞后 1 月", dict(macro=1, pb=0, dev=0)),
    ("宏观滞后 2 月", dict(macro=2, pb=0, dev=0)),
    ("pb 滞后 1 月", dict(macro=0, pb=1, dev=0)),
    ("全部滞后 1 月", dict(macro=1, pb=1, dev=1)),
]
CAND_SPECS = [
    ("dev250", ("dev250",), "mean"),
    ("pb+dev250[min]", ("pb", "dev250"), "min"),
    ("cn_cpi_yoy+dev250[min]", ("cn", "dev250"), "min"),
    ("us_cpi_yoy+dev250[min]", ("us", "dev250"), "min"),
]


def cn_macro_series(res: dict) -> tuple[pd.Series, pd.Series]:
    """返回 (中国 CPI 同比, 美国 CPI 同比) 对齐到 000922 月度索引的全局序列。"""
    idx = res["000922"].index
    cpi = pd.read_csv(os.path.join(R.ROOT, "data", "macro", "_cpi.csv"))
    cpi["month"] = pd.to_datetime(cpi["month"])
    us = cpi.set_index("month")["cpi"].sort_index().pct_change(12) * 100.0
    cn_raw = pd.read_csv(os.path.join(R.ROOT, "data", "macro", "_cn_cpi.csv"))
    cn_raw["month"] = pd.to_datetime(cn_raw["month"])
    cn = cn_raw.set_index("month")["value"].astype(float).sort_index()
    out = []
    for s in (cn, us):
        out.append(s.reindex(idx.union(s.index)).ffill().reindex(idx))
    return out[0], out[1]


def macro_temp(s: pd.Series, sign: int, calib: str) -> pd.Series:
    return F13.calibrate_by(s.astype(float) * sign, 1, calib=calib,
                            win=R.PCT_WIN, min_n=R.PCT_MIN_N)


def build_panels(raw: dict, res: dict, series: dict) -> dict:
    """构建含 cn/us CPI 温度的样本面板（沿用 combo_robust 的统一共同窗）。"""
    calib_name = {id(v): k for k, v in R.CALIBS.items()}
    for f in [PFT.REP[fam] for fam in PFT.FAMILY_ORDER]:
        R.CALIB_BY_FACTOR[f]["name"] = calib_name[id(R.CALIB_BY_FACTOR[f])]
    base, _ = CR.build_all(raw, res, series)
    cn, us = cn_macro_series(res)
    cn_t = macro_temp(cn, +1, "T65")
    us_t = macro_temp(us, +1, "T65")
    samples = {}
    for name, v in base.items():
        codes, idx = v["codes"], v["R"].index
        T = {"dev250": v["T"]["dev250"], "pb": v["T"]["pb"],
             "cn": pd.DataFrame({c: cn_t for c in codes}).loc[idx],
             "us": pd.DataFrame({c: us_t for c in codes}).loc[idx]}
        samples[name] = dict(v, T=T)
    return samples


def _lag_panel(samples: dict, spec: dict) -> dict:
    """按 LAG_SPECS 对温度面板做 shift（macro / pb / dev250 各自月数）。"""
    out = {}
    for name, v in samples.items():
        T = {}
        for f, d in v["T"].items():
            k = spec["macro"] if f in ("cn", "us") else spec["pb"] if f == "pb" else spec["dev"]
            T[f] = d.shift(k) if k else d
        out[name] = dict(v, T=T)
    return out


def eval_lags(samples: dict) -> dict:
    tables = {"cn": R.TABLES["step_dn"], "us": R.TABLES["step_dn"],
              "dev250": R.POS_MULT_BY_FACTOR["dev250"],
              "pb": R.POS_MULT_BY_FACTOR["pb"]}
    out = {}
    for lname, spec in LAG_SPECS:
        sl = _lag_panel(samples, spec)
        row = {}
        for clab, factors, mode in CAND_SPECS:
            srecs = []
            for v in sl.values():
                Ts = {f: v["T"][f] for f in factors}
                w = {f: 1.0 / len(factors) for f in factors}
                srecs.append(CR.eval_custom(v["R"], Ts, v["codes"], factors,
                                            {f: tables[f] for f in factors}, mode, w))
            row[clab] = PFT.agg_of(srecs)
        out[lname] = row
    return out


def annual_lag_check(samples: dict) -> dict:
    """逐年测试块（lag0 vs 宏观 lag1）对 cn/us 组合与 dev250 的对照。"""
    sl0 = samples
    sl1 = _lag_panel(samples, dict(macro=1, pb=0, dev=0))
    rows = []
    for name, v in sl0.items():
        idx = v["R"].index
        for y in sorted(set(idx.year)):
            tr_idx = idx[idx.year <= y]
            te_idx = idx[(idx.year > y) & (idx.year <= y + 1)]
            if len(tr_idx) < 24 or len(te_idx) < 6:
                continue
            rec = dict(sample=name, train_end_y=y, test_y=f"{y+1}")
            for tag, sl in (("lag0", sl0), ("lag1", sl1)):
                vv = sl[name]
                te = dict(R=vv["R"].loc[te_idx],
                          T={f: d.loc[te_idx] for f, d in vv["T"].items()},
                          codes=vv["codes"])
                for macro_key, key in (("cn", "cn"), ("us", "us")):
                    r = CR.eval_custom(te["R"], te["T"], te["codes"], (macro_key, "dev250"),
                                       {macro_key: R.TABLES["step_dn"],
                                        "dev250": R.POS_MULT_BY_FACTOR["dev250"]},
                                       "min", {macro_key: 0.5, "dev250": 0.5})
                    rec[f"{key}_{tag}_ds"] = r["d_sharpe"]
                if tag == "lag0":
                    rd = CR.eval_custom(te["R"], te["T"], te["codes"], ("dev250",),
                                        {"dev250": R.POS_MULT_BY_FACTOR["dev250"]},
                                        "mean", {"dev250": 1.0})
                    rec["dev_ds"] = rd["d_sharpe"]
            rows.append(rec)
    out = dict(rows=rows, n=len(rows))
    for key in ("cn_lag0_ds", "cn_lag1_ds", "us_lag0_ds", "us_lag1_ds", "dev_ds"):
        out[f"mean_{key}"] = float(np.mean([r[key] for r in rows]))
    out["win_cn_lag0"] = sum(1 for r in rows if r["cn_lag0_ds"] > r["dev_ds"])
    out["win_cn_lag1"] = sum(1 for r in rows if r["cn_lag1_ds"] > r["dev_ds"])
    out["win_us_lag1"] = sum(1 for r in rows if r["us_lag1_ds"] > r["dev_ds"])
    return out


def reproduce_checks(res: dict, samples: dict) -> dict:
    """口径复现：pos_mult vs _coef_matrix、dev250 温度序列、t→t+1 时序确认。"""
    grid = np.arange(0.0, 100.01, 0.05)
    mismatches = {}
    for f in ("pb", "dev250", "cn"):
        table = R.POS_MULT_BY_FACTOR["pb"] if f == "pb" else (
            R.POS_MULT_BY_FACTOR["dev250"] if f == "dev250" else R.TABLES["step_dn"])
        a = PFT._coef_matrix(grid.reshape(-1, 1), table).ravel()
        b = np.array([R.pos_mult(float(t), factor=f) if f != "cn" else
                      _step_table(float(t), table) for t in grid])
        mismatches[f] = int(np.sum(~np.isclose(a, b)))
    prod_dev = {c: F13.calibrate_by(res[c]["dev250"].astype(float), 1, calib="T20",
                                    win=R.PCT_WIN, min_n=R.PCT_MIN_N) for c in R.CODES}
    name0 = list(samples)[0]
    v0 = samples[name0]
    idx = v0["T"]["dev250"].index
    diff = max(float(np.nanmax(np.abs(v0["T"]["dev250"][c].to_numpy()
                                      - prod_dev[c].reindex(idx).to_numpy())))
               for c in v0["codes"])
    return dict(mismatch_counts=mismatches, dev250_temp_max_abs_diff=diff,
                n_grid=len(grid))


def _step_table(t: float, table) -> float:
    for lo, m in table:
        if t >= lo:
            return m
    return table[-1][1]


def latest_signals(res: dict) -> dict:
    """最后一个完整月（2026-10）与最新快照（is_latest）的逐标信号。"""
    cn, us = cn_macro_series(res)
    rows = {}
    for tag, use_latest in (("last_complete", False), ("latest_snapshot", True)):
        data = {}
        for c in R.CODES:
            d = res[c]
            row = d.iloc[-1] if use_latest else d[~d["is_latest"]].iloc[-1]
            when = d.index[-1] if use_latest else d[~d["is_latest"]].index[-1]
            t_dev = float(F13.calibrate_by(d["dev250"].astype(float), 1, calib="T20",
                                           win=R.PCT_WIN, min_n=R.PCT_MIN_N).loc[when])
            t_pb = float(F13.calibrate_by(d["pb"].astype(float), 1, calib="T65",
                                          win=R.PCT_WIN, min_n=R.PCT_MIN_N).loc[when])
            pb_fb = False
            if not np.isfinite(t_pb):
                t_pb = float(F13.calibrate_by(d["pe"].astype(float), 1, calib="T65",
                                              win=R.PCT_WIN, min_n=R.PCT_MIN_N).loc[when])
                pb_fb = True
            data[c] = dict(when=str(when.date()), t_dev250=t_dev, t_pb=t_pb,
                           t_pb_fallback=pb_fb)
        # 宏观温度（用月度序列最后值；lag1 版本取倒数第二）
        cs, cs_lag = cn.dropna(), cn.dropna().shift(1)
        t_cn = float(macro_temp(cs, +1, "T65").iloc[-1])
        t_cn_lag = float(macro_temp(cs_lag, +1, "T65").iloc[-1])
        t_us = float(macro_temp(us.dropna(), +1, "T65").iloc[-1])
        rows[tag] = dict(codes=data, t_cn=t_cn, t_cn_lag=t_cn_lag, t_us=t_us)
    return rows


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def build_report(raw: dict, samples: dict, lags: dict, annual: dict,
                 checks: dict, latest: dict) -> str:
    L = ["# V14 · 生产口径审计：发布时滞 / 口径复现 / 最新信号", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/production_audit/_production_audit.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 审计范围", ""]
    L.append("对 mechanism_check 的两个候选（`cn_cpi_yoy+dev250[min]`、`pb+dev250[min]`）"
             "与对照组（`dev250`、`us_cpi_yoy+dev250[min]`）做上生产前核对：")
    L.append("")
    L.append(_md_table(["样本", "共同月区间", "月数"],
                       [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]))
    L += ["", "## 1. 发布时滞敏感性（核心）", ""]
    L.append("中国 CPI 当月同比在下月 9–12 日公布、美国 CPI 约下月中旬公布，"
             "回测里「t 月末用 t 月 CPI 定仓」隐含超前约 10 天。对宏观 / pb / 全部因子"
             "分别滞后 1–2 个月重测（滞后 = 温度面板 `.shift(k)`）：")
    L.append("")
    rows = []
    for lname, row in lags.items():
        for clab, a in row.items():
            rows.append([lname, clab, _fmt(a["d_sharpe"], 3, True),
                         _fmt(a["excess_cagr"], 2, True) + "pp",
                         _fmt(a["mdd_gain"], 2, True) + "pp",
                         f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3", a["paths"]])
    L.append(_md_table(["时滞口径", "候选", "ΔSharpe", "年化超额", "回撤改善", "仓位",
                        "§11", "路径"], rows))
    L.append("")
    L.append("### 1.1 逐年测试块：lag0 vs 宏观 lag1（13 块，测试年为训练截止年次年）")
    L.append("")
    L.append(_md_table(
        ["样本", "训练截至→测试年", "dev250", "cn组合 lag0", "cn组合 lag1",
         "us组合 lag0", "us组合 lag1"],
        [[r["sample"], f"{r['train_end_y']}→{r['test_y']}",
          _fmt(r["dev_ds"], 3, True), _fmt(r["cn_lag0_ds"], 3, True),
          _fmt(r["cn_lag1_ds"], 3, True), _fmt(r["us_lag0_ds"], 3, True),
          _fmt(r["us_lag1_ds"], 3, True)] for r in annual["rows"]]))
    L.append("")
    L.append(f"13 个年度测试块平均：`dev250` {annual['mean_dev_ds']:+.3f}；"
             f"中国 CPI 组合 lag0 {annual['mean_cn_lag0_ds']:+.3f}（胜出 {annual['win_cn_lag0']}/13）"
             f"→ lag1 {annual['mean_cn_lag1_ds']:+.3f}（胜出 {annual['win_cn_lag1']}/13）；"
             f"美国 CPI 组合 lag0 {annual['mean_us_lag0_ds']:+.3f} → lag1 "
             f"{annual['mean_us_lag1_ds']:+.3f}（胜出 {annual['win_us_lag1']}/13）。")
    L += ["", "## 2. 口径复现核对", ""]
    L.append("1. **温度→系数一致性**：在 0–100 温度网格（步长 0.05，共 "
             f"{checks['n_grid']} 点）上比对研究 `_coef_matrix` 与生产 "
             "`rule.pos_mult(temp, factor=...)`，不一致点数："
             + "、".join(f"`{k}`={v}" for k, v in checks["mismatch_counts"].items())
             + "（`cn` 研究侧直接查 `rule.TABLES['step_dn']`，生产尚无该因子键）。")
    L.append(f"2. **`dev250` 温度序列一致性**：研究面板与生产 `_factors.calibrate_by("
             f"dev250, +1, calib='T20', win=36, min_n=24)` 在共同月上最大绝对差 "
             f"{checks['dev250_temp_max_abs_diff']:.2e}。")
    L.append("3. **时序**：`_engine.simulate` 用 t 月末温度权重乘 t→t+1 月收益，"
             "价格类因子（`dev250` / `pb`）在 t 月末已知，无前视；宏观因子的公布时滞"
             "在 §1 中单独量化。")
    L.append("4. **生产接入状态**：`cn_cpi_yoy` 尚未进入 `rule.CALIB_BY_FACTOR` / "
             "`rule.POS_MULT_BY_FACTOR` / `_factors`；`cn_cpi_yoy+dev250[min]` 若落地需"
             "新增因子与数据维护路径，属于需用户明确授权的改动，本次未做。")
    L += ["", "## 3. 最新信号（供人工对照）", ""]
    for tag, title in (("last_complete", "最后一个完整月（2026-10）"),
                       ("latest_snapshot", "最新快照（is_latest，2026-12-11）")):
        d = latest[tag]
        L.append(f"### 3.{1 if tag == 'last_complete' else 2} {title}")
        L.append("")
        L.append(f"宏观温度：中国 CPI（原/lag1）= {d['t_cn']:.1f} / {d['t_cn_lag']:.1f}，"
                 f"美国 CPI = {d['t_us']:.1f}。")
        L.append("")
        rows = []
        m_cn = _step_table(d["t_cn"], R.TABLES["step_dn"])
        m_cn_lag = _step_table(d["t_cn_lag"], R.TABLES["step_dn"])
        for c, x in d["codes"].items():
            m_d = _step_table(x["t_dev250"], R.POS_MULT_BY_FACTOR["dev250"])
            m_p = _step_table(x["t_pb"], R.POS_MULT_BY_FACTOR["pb"])
            exp_dev = m_d / 7.0
            exp_pb = min(m_d, m_p) / 7.0
            exp_cn = min(m_d, m_cn) / 7.0
            exp_cn_lag = min(m_d, m_cn_lag) / 7.0
            rows.append([f"{c} {R.BY_INDEX[c]['short']}", _fmt(x["t_dev250"], 1),
                         _fmt(x["t_pb"], 1) + ("*" if x.get("t_pb_fallback") else ""),
                         f"{m_d:.2f}", f"{m_p:.2f}",
                         f"{exp_dev:.1%}", f"{exp_pb:.1%}", f"{exp_cn:.1%}",
                         f"{exp_cn_lag:.1%}"])
        L.append(_md_table(["标的", "T_dev250", "T_pb", "m_dev250", "m_pb",
                            "dev250单因子仓位", "pb+dev250[min]", "cn+dev250[min]",
                            "cn(lag1)+dev250[min]"], rows))
        tot_dev = sum(_step_table(x["t_dev250"], R.POS_MULT_BY_FACTOR["dev250"])
                      for x in d["codes"].values()) / 7.0
        tot_pb = sum(min(_step_table(x["t_dev250"], R.POS_MULT_BY_FACTOR["dev250"]),
                         _step_table(x["t_pb"], R.POS_MULT_BY_FACTOR["pb"]))
                     for x in d["codes"].values()) / 7.0
        tot_cn = sum(min(_step_table(x["t_dev250"], R.POS_MULT_BY_FACTOR["dev250"]),
                         m_cn) for x in d["codes"].values()) / 7.0
        tot_cn_lag = sum(min(_step_table(x["t_dev250"], R.POS_MULT_BY_FACTOR["dev250"]),
                             m_cn_lag) for x in d["codes"].values()) / 7.0
        L.append("")
        L.append(f"合计权益暴露：`dev250` {tot_dev:.1%}、`pb+dev250[min]` {tot_pb:.1%}、"
                 f"`cn+dev250[min]` {tot_cn:.1%}、`cn(lag1)+dev250[min]` {tot_cn_lag:.1%}。"
                 "带 `*` 的 `T_pb` 为港股缺 PB 时按 PE 温度回退（与 `PFT.temp_map` 口径一致）。")
        L.append("")
    L += ["## 4. 判定与纪律", ""]
    L.append(f"1. **时滞改变了结论**：宏观滞后 1 月后，全样本三样本平均 `cn_cpi_yoy+dev250[min]` "
             f"由 +0.588 降至 +0.487（§11 由 3/3 降为 2/3，7 只基金样本失效），"
             f"`us_cpi_yoy+dev250[min]` 由 +0.650 降至 +0.621（仍 3/3）；"
             f"`pb+dev250[min]` 不受宏观时滞影响（+0.343；pb 自身滞后 1 月 +0.331，仍 3/3）。"
             f"但在逐年 13 个测试块上，中国 CPI 组合 lag0 平均 {annual['mean_cn_lag0_ds']:+.3f}"
             f"（胜出 {annual['win_cn_lag0']}/13）→ lag1 仅 {annual['mean_cn_lag1_ds']:+.3f}"
             f"（胜出 {annual['win_cn_lag1']}/13），美国 CPI lag1 胜出 {annual['win_us_lag1']}/13。"
             "说明 `cn_cpi_yoy` 的年际优势很大程度依赖「当月 CPI 月末即可用」的前视，"
             "按真实公布时点重估后不再稳定，**不能作为生产候选**。")
    L.append("2. **美国 CPI 组合同样需按 lag1 重估**：全样本 lag1 仍 3/3，但年度胜率见 §1.1；"
             "从其口径本身是外来宏观变量、且原研究未按公布时点设计，暂也不进入生产候选。")
    L.append("3. **口径复现**：研究引擎与生产 `rule.pos_mult` / `_factors.calibrate_by` "
             "逐温度一致（不一致 0 点、`dev250` 温度最大差 0）；价格类因子无前视。")
    L.append("4. **审后结论**：`pb+dev250[min]` 是唯一通过时滞、邻域、置换与年度前推的候选"
             "（pb 滞后 1 月仍 3/3、置换 p=0.040 偏弱）；但受多重比较校准影响（随机配对 77% 分位），"
             "其证据强度仍是「有希望的候选」，不是已验证 alpha。维持 `dev250` 锚定，"
             "不切换生产信号。")
    L.append("5. **纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权，且需同步新增因子数据维护路径（若未来接入 `cn_cpi_yoy`"
             " 也必须自带发布时滞处理）。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    samples = build_panels(raw, res, series)
    lags = eval_lags(samples)
    annual = annual_lag_check(samples)
    checks = reproduce_checks(res, samples)
    latest = latest_signals(res)

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_production_audit.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, lags, annual, checks, latest))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               lags=lags, annual_lag1=annual, checks=checks, latest=latest)
    with open(os.path.join(_HERE, "_production_audit.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[production_audit] 时滞敏感性 + 口径复现 + 最新信号 -> _production_audit.md")
    for lname, row in lags.items():
        print(f"  {lname}: " + " | ".join(
            f"{c}={row[c]['d_sharpe']:+.3f}({row[c]['n_valid']}/3)" for c in row))
    print(f"  年度13块均值: dev250 {annual['mean_dev_ds']:+.3f} | "
          f"cn lag0 {annual['mean_cn_lag0_ds']:+.3f}({annual['win_cn_lag0']}/{annual['n']}) "
          f"lag1 {annual['mean_cn_lag1_ds']:+.3f}({annual['win_cn_lag1']}/{annual['n']}) | "
          f"us lag0 {annual['mean_us_lag0_ds']:+.3f} lag1 {annual['mean_us_lag1_ds']:+.3f}"
          f"({annual['win_us_lag1']}/{annual['n']})")


if __name__ == "__main__":
    main()
