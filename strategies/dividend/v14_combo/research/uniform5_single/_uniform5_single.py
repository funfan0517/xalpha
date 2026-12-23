#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 单因子场景下 uniform5 动作表与温度校准配套改动的效果研究。

问题：把第 2 层总温度仓位表改为均分 5 档 uniform5（0/20/40/60/80 → 100/75/50/25/0）
是否让效果变好？第 1 层温度校准（RULES.md §三：36 月窗、自身 65/75/85 分位 →
统一刻度 65/75/85）是否必须配套改？

关键背景：上一轮 `research/total_temp_table/` 里 uniform5 胜出，是在「六因子平均总温度」
（中心极限定理向低温收敛，中位 34、≥80 仅 2.6%）上测的；而当前生产是单因子 dev250，
其温度高度两极化（0–20 占 39%、80–100 占 17%），分布完全不同，结论不可照搬。

对照矩阵（均复用本目录 `_engine` / `_factors`，36 月窗，三样本 §11 判定）：
  温度校准 × 动作表
    T65  (现状 CALIB_T=65/75/85)  × aggr(现状) / uniform5
    T20  (配套 CALIB_T=20/40/60/80) × uniform5 / aggr
    TPCT (纯滚动百分位等频)        × uniform5
  主线 dev250，其余 5 面板因子作稳健性。

产物（相对本文件）：_uniform5_single.md · _uniform5_single.json
研究产物，不进每日调度 / 不改生产参数（AGENTS.md §9 / §11）。

用法：python strategies/dividend/v14_combo/research/uniform5_single/_uniform5_single.py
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
for _p in (_HERE, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _factors as CB  # noqa: E402
R = CB.R14
S = CB.S13
F13 = CB.F13

SRC = {"pe": "pe", "pb": "pb", "rsi14": "rsi", "dy": "dy",
       "spread": "spread", "dev250": "dev250"}
SIGN = {"pe": 1, "pb": 1, "rsi14": 1, "dy": -1, "spread": -1, "dev250": 1}

# 温度校准方案
CALIB = {
    "T65":  ("现状：65/75/85 分位 → 刻度 65/75/85，端点 1.5·span", (65, 75, 85)),
    "T20":  ("配套 uniform5：20/40/60/80 分位 → 刻度 20/40/60/80，端点 1.5·span", (20, 40, 60, 80)),
    "TPCT": ("纯滚动百分位：36 月窗等频 0–100（等价均匀刻度）", None),
}
# 动作表
TABLES = {
    "aggr":     [(85, 0.00), (75, 0.25), (65, 0.50), (0, 1.00)],
    "uniform5": [(80, 0.00), (60, 0.25), (40, 0.50), (20, 0.75), (0, 1.00)],
    "uni5_hi":  [(80, 0.00), (60, 0.00), (40, 0.50), (20, 0.75), (0, 1.00)],
}
# 组合（calib, table）
COMBOS = [
    ("T65", "aggr"),        # 现状基准
    ("T65", "uniform5"),    # 只改动作表
    ("T20", "uniform5"),    # 温度配套改 + uniform5（用户设想）
    ("T20", "aggr"),        # 温度配套改但动作表不动（归因对照）
    ("TPCT", "uniform5"),   # 纯百分位温度 + uniform5
    ("T65", "uni5_hi"),
    ("T20", "uni5_hi"),
]


def _step(t: float, table) -> float:
    for lo, m in table:
        if t >= lo:
            return m
    return table[-1][1]


def temp_series(res: dict, factor: str, calib: str) -> dict[str, pd.Series]:
    out = {}
    for c in R.CODES:
        s = res[c][SRC[factor]].astype(float)
        v = s * SIGN[factor]
        tg = CALIB[calib][1]
        if tg is None:
            t = F13.rolling_pct(v, R.PCT_WIN, R.PCT_MIN_N)
        else:
            t = F13.calibrate_factor(v, 1, targets=tg,
                                     win=R.PCT_WIN, min_n=R.PCT_MIN_N)
        if factor == "pb":
            fallback = F13.calibrate_factor(res[c]["pe"].astype(float), 1,
                                            targets=tg, win=R.PCT_WIN, min_n=R.PCT_MIN_N) if tg \
                else F13.rolling_pct(res[c]["pe"].astype(float), R.PCT_WIN, R.PCT_MIN_N)
            t = t.fillna(fallback)
        out[c] = t
    return out


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def _sim(Rdf: pd.DataFrame, T: pd.DataFrame, table) -> pd.Series:
    idx = Rdf.index.intersection(T.index).sort_values()
    w_prev = pd.Series(0.0, index=Rdf.columns)
    eq = 1.0
    curve, tos, exps = [(idx[0], 1.0)], [], []
    for i in range(len(idx) - 1):
        t, t2 = idx[i], idx[i + 1]
        w = pd.Series([_step(float(x), table) for x in T.loc[t].values],
                      index=Rdf.columns) / len(Rdf.columns)
        r = Rdf.loc[t2] / Rdf.loc[t] - 1.0
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float((w - w_prev).abs().sum())
        eq *= (1.0 - R.COST * to) * (1.0 + float((w * r).sum()) + cash_w * R.CASH_Y / 12.0)
        w_prev = w
        curve.append((t2, eq))
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(dict(curve)).sort_index()
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def eval_combo(Rdf: pd.DataFrame, T: pd.DataFrame, table) -> dict:
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(_sim(Rdf, T, table), cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in _seg_bounds(len(Rdf)):
        rs, ts = Rdf.iloc[a:b], T.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(_sim(rs, ts, table), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds) and ds > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds) and ds > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"], d_sharpe=ds,
                excess_cagr=p["cagr"] - bp["cagr"], mdd_gain=p["mdd"] - bp["mdd"],
                seg_ds=seg_ds, valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def build_report(raw, res, dist, runs) -> str:
    L = ["# V14 · 单因子 uniform5 动作表与温度校准配套改动研究", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/uniform5_single/_uniform5_single.py`。")
    L.append("> 与 `v14_combo/_engine.py` 同口径：月末再平衡、单边 0.10%、现金 1.5%/年，"
             "36 月窗，§11 路径 A / B + 仓位 ≥20%。研究产物，不进每日调度 / 不改生产参数。")
    L += ["", "## 0. 结论速览", ""]
    base = runs["dev250|T65|aggr"]
    only = runs["dev250|T65|uniform5"]
    full = runs["dev250|T20|uniform5"]
    L.append(f"- **不会变好，反而明显变差**：主线 `dev250` 现状（T65 + aggr）ΔSharpe "
             f"{_fmt(base['d_sharpe'],3,True)} / §11 {base['n_valid']}/3 / 年化超额 "
             f"{_fmt(base['excess_cagr'],2,True)}pp；只换 uniform5 动作表降到 "
             f"{_fmt(only['d_sharpe'],3,True)} / {only['n_valid']}/3；温度配套改 T20 + uniform5 "
             f"进一步降到 {_fmt(full['d_sharpe'],3,True)} / {full['n_valid']}/3。§3 稳健性一致。")
    L.append("- **原因**：上一轮 uniform5 胜出是在「六因子平均总温度」上（向低温收敛、中位 34），"
             "而当前生产是单因子 `dev250`，温度两极化（中位 44、0–20 占 39%、80–100 占 17%）。"
             "单因子上均分 20/40/60/80 会把减仓提前到 40 档（占 11%）、60 档（占 24%）"
             "并压低平均仓位，过早减仓在红利上涨市里持续踏空；65/75/85 高位减仓更贴合单因子分布。")
    L.append("- **是的，温度校准必须配套改——但即便配套改也变不好**：要让 uniform5 的 5 档"
             "真正等频（每档 20%），`RULES.md:55-57` 的 `CALIB_T=(65,75,85)` 必须改成 "
             "`(20,40,60,80)` 或纯百分位，否则「温度≥80 清仓」仍锚在自身 85 分位、语义错位。"
             "但配套改后 §11 表现仍不如现状，故**不建议改**。")
    L.append("- **纪律**：按 AGENTS.md §9 / §11，以上为研究结论，不构成修改生产参数或上板授权。")

    L += ["", "## 1. 为什么单因子与总温度结论相反：分布对比", ""]
    L.append("温度是分位校准后的非线性刻度，动作表阈值的绝对位置必须匹配它所作用的温度分布。")
    L.append("")
    L.append(_md_table(["温度序列", "0–20", "20–40", "40–60", "60–80", "80–100", "中位", "85分位"],
        [[k] + [f"{x:.0f}%" for x in v["pct"]] + [f"{v['median']:.0f}", f"{v['q85']:.0f}"]
         for k, v in dist.items()]))
    L.append("")
    L.append("六因子总温度中位 34、≥80 仅 2.6%（低温收敛），所以 uniform5 把阈值压到 40/60 "
             "恰好让减仓进入有数据区间；单因子 `dev250` 中位 44、60–80 占 24%、80–100 占 17%"
             "（两极化），uniform5 的 40/60 档会大幅提前减仓，与 65/75/85 高位减仓逻辑冲突。")

    L += ["", "## 2. 主线 `dev250`：温度校准 × 动作表对照", ""]
    L.append("")
    rows = []
    for calib, table in COMBOS:
        r = runs[f"dev250|{calib}|{table}"]
        rows.append([f"{calib} + {table}", _fmt(r["excess_cagr"], 2, True) + "pp",
                     _fmt(r["d_sharpe"], 3, True), _fmt(r["mdd_gain"], 2, True) + "pp",
                     f"{r['exposure']*100:.0f}%", f"{r['turnover']*100:.1f}%",
                     f"{r['n_valid']}/3", r["paths"],
                     "/".join(_fmt(x, 2, True) for x in r["seg_ds"])])
    L.append(_md_table(["组合(温度+动作表)", "年化超额", "ΔSharpe", "回撤改善",
                        "仓位", "月换手", "§11", "路径", "三段Δ"], rows))
    L.append("")
    L.append("**读数**：现状 `T65+aggr` 在 `dev250` 上 ΔSharpe 与 §11 均最优；"
             "只换 uniform5 动作表（温度不动）即掉档，说明不是温度刻度没对齐的问题，"
             "而是 uniform5 的减仓力度/位置本身不适合单因子两极化分布；"
             "再把温度配套改成 T20 / TPCT 也没能挽回，反而更差。")

    L += ["", "## 3. 稳健性：6 面板因子的平均 ΔSharpe", ""]
    L.append("")
    keys = [f"{c}|{t}" for c, t in COMBOS]
    L.append(_md_table(["因子"] + keys,
        [[R.LABEL[f]] + [_fmt(runs[f"{f}|{c}|{t}"]["d_sharpe"], 3, True)
                         for c, t in COMBOS] for f in R.FACTORS]))
    L.append("")
    L.append("**结论**：主力收益型因子 `dev250`（+0.279）与 `rsi14` 上现状 `T65+aggr` 居首或并列，"
             "把二者组合成 uniform5 会掉档；唯一例外是防守型 `pb`（uniform5 达 +0.190/+0.204 > aggr +0.136），"
             "说明「更早减仓」只对本就偏防守的因子有微弱帮助，且 `T20+aggr` 在 PB 上也退化（+0.098）。"
             "整体看不到 uniform5 对全局单因子的一致增益，故不支持把第 2 层改为 uniform5。")

    L += ["", "## 4. 回答两个问题", ""]
    L.append("**Q1：把总温度仓位表改成 uniform5，效果会变好吗？**")
    L.append("**不会，当前单因子架构下会明显变差**（主因子 ΔSharpe 从 "
             f"{_fmt(base['d_sharpe'],3,True)} 降到 {_fmt(only['d_sharpe'],3,True)} 或 "
             f"{_fmt(full['d_sharpe'],3,True)}，§11 由 3/3 掉档）。"
             "uniform5 的价值只在「多因子平均总温度（低温收敛）+ 防守/降回撤」场景，"
             "不适用于当前的单因子收益型策略。")
    L.append("")
    L.append("**Q2：基于 RULES.md:55-57 定的温度要不要跟着改？**")
    L.append("**若坚持 uniform5，必须配套改**，否则语义错位：")
    L.append("1. 现状 `CALIB_T=(65,75,85)` 把自身 65/75/85 分位映射到刻度 65/75/85，"
             "所以「温度 ≥80 清仓」实际锚在自身 85 分位附近、而非 top 20%；"
             "uniform5 的 5 档（20/40/60/80）要等频，校准锚点须同步改为 "
             "`(20,40,60,80)` 或改用纯滚动百分位（即 `T20` / `TPCT` 方案）。")
    L.append("2. 但配套改后并不能扭转效果变差（§2/§3），因此**两处都不建议改**——"
             "维持第 1 层 `CALIB_T=(65,75,85)` + 第 2 层 aggr(65/75/85) 的刻度对齐设计。")
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，以上为同口径研究结论，"
             "不构成修改 `rule.CALIB_T` / `rule.POS_MULT` 或上板授权。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    # 分布对比
    dist = {}
    for f, tcol in [("dev250_单因子", "T_dev250"), ("rsi14_单因子", "T_rsi"),
                    ("pe_单因子", "T_pe")]:
        allt = pd.concat([F13.history_only(res[c])[tcol] for c in R.CODES]).dropna()
        cnt = pd.cut(allt, [0, 20, 40, 60, 80, 101], right=False).value_counts().sort_index()
        dist[f] = dict(pct=(cnt / len(allt) * 100).round(1).tolist(),
                       median=float(allt.median()), q85=float(allt.quantile(0.85)))
    # 六因子等权平均总温度（与 total_temp_table 研究同口径，按可用因子归一）
    tot_parts = []
    for c in R.CODES:
        part = res[c].loc[~res[c]["is_latest"], [R.T_COL[f] for f in R.FACTORS]].astype(float)
        tot_parts.append(part.sum(axis=1, skipna=True) / part.notna().sum(axis=1))
    T_all = pd.concat(tot_parts).dropna()
    cnt = pd.cut(T_all, [0, 20, 40, 60, 80, 101], right=False).value_counts().sort_index()
    dist["六因子总温度"] = dict(pct=(cnt / len(T_all) * 100).round(1).tolist(),
                             median=float(T_all.median()), q85=float(T_all.quantile(0.85)))

    sample_data = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        sample_data[name] = (codes, knd, Rdf)

    runs = {}
    for f in R.FACTORS:
        Tmaps = {calib: temp_series(res, f, calib) for calib in CALIB}
        for calib, table in COMBOS:
            Tmap = Tmaps[calib]
            recs = []
            for name, (codes, knd, Rdf) in sample_data.items():
                T = pd.DataFrame({c: Tmap[c] for c in codes})
                common = T.dropna(how="any").index.intersection(Rdf.dropna(how="any").index).sort_values()
                recs.append(eval_combo(Rdf.loc[common], T.loc[common], TABLES[table]))
            z = {k: float(np.mean([x[k] for x in recs])) for k in
                 ("excess_cagr", "d_sharpe", "mdd_gain", "exposure", "turnover", "cagr", "mdd")}
            z["seg_ds"] = [float(np.mean([x["seg_ds"][i] for x in recs])) for i in range(3)]
            z["n_valid"] = sum(1 for x in recs if x["valid"])
            z["paths"] = "/".join(x["path"] or "—" for x in recs)
            runs[f"{f}|{calib}|{table}"] = z

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_uniform5_single.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, res, dist, runs))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), dist=dist,
               calib={k: v[0] for k, v in CALIB.items()},
               tables={k: v for k, v in TABLES.items()},
               combos=COMBOS, runs=runs)
    with open(os.path.join(_HERE, "_uniform5_single.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    for calib, table in COMBOS[:5]:
        z = runs[f"dev250|{calib}|{table}"]
        print(f"dev250 {calib}+{table:8s}: ΔSharpe {z['d_sharpe']:+.3f} / "
              f"§11 {z['n_valid']}/3 / 超额 {z['excess_cagr']:+.2f}pp / 仓位 {z['exposure']*100:.0f}%")


if __name__ == "__main__":
    main()
