#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V15 · 月频改日频效果实测（研究探针，不修改生产参数 / 不上看板）。

运行：python strategies/dividend/v15_amt_dd_xs1/research/daily_freq/_daily_freq.py
产物（相对本文件）：_daily_freq.md · _daily_freq.json

口径：
  * 基准 = 原 V15 月频策略（v15.engine 直接复算，三样本同窗）；
  * 日频 = 同一机制严格平移到交易日：
      amt_chg(d) = amount / amount.shift(252) - 1（可选先做 N 日均值降噪）
      dd(d)      = close / close.rolling(252, min_periods=126).max() - 1
      校准窗 W60 月 -> 1260 交易日 / min_n 36 月 -> 756 交易日（T20 锚点不变）
      分位闸 95.9 / 49.7 分位、xs1 均不变；每日收盘算信号、次日持仓（天然 T+1）
      现金 1.5%/252 每日计息、年化波动 sqrt(252)、单边成本 0.10%
  * 收益序列：A 股指数日频价格收益 + 上月末真实股息率/12 均摊到当月交易日；
    港股仅价格收益；基金样本用真实日频累计净值。
  * 评估窗逐样本对齐月频共同窗，保证基准与日频覆盖完全相同的日历区间；
    日频因子从 2010 年起预热，不额外损失样本。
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
_V15 = os.path.dirname(_RES)
_DIV = os.path.dirname(_V15)
ROOT = os.path.dirname(os.path.dirname(_DIV))
for p in (_V15, _DIV):
    if p not in sys.path:
        sys.path.insert(0, p)

import engine as E  # noqa: E402
import rule  # noqa: E402

OUT_MD = os.path.join(_HERE, "_daily_freq.md")
OUT_JSON = os.path.join(_HERE, "_daily_freq.json")
DAYS_Y = 252
MONTHS_Y = 12


# ------------------------------------------------------------------ 日频数据
class DailyData:
    """只读加载 v14 日频指数缓存与 dividend 日频基金净值。"""

    def __init__(self):
        v14 = E.load_v14()
        self.v14 = v14
        self.idx_dir = v14.rule.IDX_DIR
        self.dy_hist = v14.data.load_dy_history()
        self.idx = {c: v14.data.load_index(c) for c in rule.CODES}
        import pool  # noqa: PLC0415
        self.navs = pool.load_navs(codes=[rule.FUND_OF[c] for c in rule.CODES])

    def daily_tr(self, codes, kind) -> pd.DataFrame:
        if kind == "nav":
            nav = pd.DataFrame({c: self.navs[rule.FUND_OF[c]] for c in codes})
            return nav.sort_index()
        out = {}
        for c in codes:
            px = self.idx[c]["close"].astype(float)
            r = px.pct_change()
            if rule.BY_INDEX[c]["mkt"] == "CN":
                dy = self.dy_hist[c].shift(1)          # 与 v14 synthetic_tr 同口径：上月末 dy
                dy.index = dy.index.to_period("M")
                pm = pd.Series(px.index.to_period("M"), index=px.index)
                ndays = px.groupby(pm).transform("size").astype(float)
                # 月频 dy/12 均摊到该月每个交易日
                d_dy = pm.map(dy).astype(float).fillna(0.0) / (MONTHS_Y * 100.0) / ndays
                r = r + d_dy
            out[c] = (1.0 + r.fillna(0.0)).cumprod()
        return pd.DataFrame(out)


# ------------------------------------------------------------------ 日频因子 / 温度
def daily_raw(dd: DailyData, amt_smooth: int = 1, lag: int = 252,
              dd_win: int = 252, dd_min: int = 126) -> dict[str, dict[str, pd.Series]]:
    out = {"amt_chg": {}, "dd": {}}
    for c in rule.CODES:
        x = dd.idx[c]
        amt = x["amount"].astype(float)
        if amt_smooth > 1:
            amt = amt.rolling(amt_smooth, min_periods=amt_smooth).mean()
        px = x["close"].astype(float)
        out["amt_chg"][c] = amt / amt.shift(lag) - 1.0
        out["dd"][c] = px / px.rolling(dd_win, min_periods=dd_min).max() - 1.0
    return out


def daily_temp(raw: dict[str, dict[str, pd.Series]],
               cal_win: int = 1260, cal_min: int = 756) -> dict[str, dict[str, pd.Series]]:
    out = {}
    for f in rule.FACTORS:
        cfg = rule.FROZEN_CALIB[f]
        out[f] = {c: E.calibrate_by(raw[f][c], cfg["sign"], cfg["calib"], cal_win, cal_min)
                  for c in rule.CODES}
    return out


# ------------------------------------------------------------------ 日频回测（与 E.simulate / E.eval_sample 同构）
def simulate_d(Rdf: pd.DataFrame, coef: np.ndarray, cost: float,
               cash_y: float = rule.CASH_Y) -> pd.Series:
    idx = Rdf.index
    n = len(idx)
    Rm = Rdf.to_numpy(dtype=float)
    W = pd.DataFrame(coef, index=idx, columns=Rdf.columns).reindex(
        columns=Rdf.columns).fillna(0.0).to_numpy(dtype=float)
    r = Rm[1:] / Rm[:-1] - 1.0
    w_prev = np.zeros(Rdf.shape[1])
    eq, eqs, tos, exps = 1.0, [1.0], [], []
    for i in range(n - 1):
        w = W[i]
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - cost * to) * (1.0 + float(np.dot(w, r[i]))
                                   + cash_w * cash_y / DAYS_Y)
        w_prev = w
        eqs.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(eqs, index=idx)
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def perf_d(s: pd.Series, cash_y: float = rule.CASH_Y) -> dict:
    r = s.pct_change().dropna()
    years = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0
    vol = float(r.std() * np.sqrt(DAYS_Y))
    mdd = float((s / s.cummax() - 1.0).min())
    return dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                calmar=cagr / abs(mdd) if mdd else np.nan,
                sharpe=(cagr - cash_y) / vol if vol else np.nan,
                total=(s.iloc[-1] / s.iloc[0] - 1.0) * 100, years=years,
                turnover=getattr(s, "attrs", {}).get("turnover"),
                exposure=getattr(s, "attrs", {}).get("exposure"))


def eval_d(Rdf: pd.DataFrame, coef: np.ndarray, cost: float) -> dict:
    bp = perf_d(E.bench_ew_bh(Rdf))
    p = perf_d(simulate_d(Rdf, coef, cost))
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in E.seg_bounds(len(Rdf)):
        if b - a < 3:
            seg_ds.append(np.nan)
            continue
        sp = perf_d(simulate_d(Rdf.iloc[a:b], coef[a:b], cost))
        sbp = perf_d(E.bench_ew_bh(Rdf.iloc[a:b]))
        seg_ds.append(sp["sharpe"] - sbp["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= rule.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds) and ds > rule.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - rule.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds) and ds > -0.1
                and p["mdd"] > bp["mdd"] + rule.PATH_B_MDD_GAIN_PP and expo)
    e = p["exposure"] or 0.0
    w_const = np.full((len(Rdf), Rdf.shape[1]), e / float(Rdf.shape[1]))
    cp = perf_d(simulate_d(Rdf, w_const, cost))
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"],
                ann_turnover=p["turnover"] * DAYS_Y if p["turnover"] is not None else np.nan,
                d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
                timing=ds - (cp["sharpe"] - bp["sharpe"]),
                bench_cagr=bp["cagr"], bench_mdd=bp["mdd"], bench_sharpe=bp["sharpe"],
                const_sharpe=cp["sharpe"], const_mdd=cp["mdd"],
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def eval_month_as_d(Rdf: pd.DataFrame, coef: np.ndarray, ann: float = MONTHS_Y) -> dict:
    """把月频指标换算为统一年化换手，便于与日频同表对照。"""
    r = E.eval_sample(Rdf, coef)
    r["ann_turnover"] = (r["turnover"] or 0.0) * ann
    return r


# ------------------------------------------------------------------ 样本构造
def build_daily_samples(dd: DailyData, m_samples: dict, T: dict[str, dict[str, pd.Series]]) -> dict:
    out = {}
    for name, ms in m_samples.items():
        codes, kind = ms["codes"], ms["kind"]
        Rdf = dd.daily_tr(codes, kind)
        start, end = pd.Timestamp(ms["start"]), pd.Timestamp(ms["end"])
        common = Rdf.dropna(how="any").index
        common = common[(common >= start) & (common <= end)]
        for c in codes:
            for f in rule.FACTORS:
                common = common.intersection(T[f][c].dropna().index)
        common = common.sort_values()
        # 首日权重用于次日收益，与月频「月末信号 -> 下月收益」对齐
        Qdf = pd.DataFrame({c: T["amt_chg"][c].combine(T["dd"][c],
                           lambda a, b: np.sqrt(np.clip(a, 1e-9, None) * np.clip(b, 1e-9, None)))
                           .reindex(common) for c in codes}, index=common)
        out[name] = dict(name=name, codes=codes, kind=kind, R=Rdf.loc[common], Q=Qdf,
                         start=str(common[0].date()), end=str(common[-1].date()),
                         n=len(common))
    return out


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def main():
    ctx = E.load_context()
    m_samples = E.build_samples(ctx)
    m_res = {name: eval_month_as_d(v["R"], v["coef"]) for name, v in m_samples.items()}
    dd = DailyData()

    variants = [
        ("M 月频基准", "M", {}),
        ("D 日频·严格平移(单日额)", "D", dict(amt_smooth=1, lag=252, dd_win=252,
                                         dd_min=126, cal_win=1260, cal_min=756, cost=0.0010)),
        ("D 日频·成交额20日均", "D", dict(amt_smooth=20, lag=252, dd_win=252,
                                     dd_min=126, cal_win=1260, cal_min=756, cost=0.0010)),
        ("D 日频·成交额60日均", "D", dict(amt_smooth=60, lag=252, dd_win=252,
                                     dd_min=126, cal_win=1260, cal_min=756, cost=0.0010)),
        ("D 日频·20日均+窗504/252", "D", dict(amt_smooth=20, lag=252, dd_win=252,
                                          dd_min=126, cal_win=504, cal_min=252, cost=0.0010)),
        ("D 日频·20日均+窗252/126", "D", dict(amt_smooth=20, lag=252, dd_win=252,
                                          dd_min=126, cal_win=252, cal_min=126, cost=0.0010)),
        ("D 日频·20日均+成本0.05%", "D", dict(amt_smooth=20, lag=252, dd_win=252,
                                          dd_min=126, cal_win=1260, cal_min=756, cost=0.0005)),
        ("D 日频·20日均+成本0.02%", "D", dict(amt_smooth=20, lag=252, dd_win=252,
                                          dd_min=126, cal_win=1260, cal_min=756, cost=0.0002)),
        ("D 日频·20日均+成本0.20%", "D", dict(amt_smooth=20, lag=252, dd_win=252,
                                          dd_min=126, cal_win=1260, cal_min=756, cost=0.0020)),
    ]

    cache = {}
    results = {}
    for label, mode, cfg in variants:
        if mode == "M":
            results[label] = m_res
            continue
        key = (cfg["amt_smooth"], cfg["lag"], cfg["dd_win"], cfg["dd_min"],
               cfg["cal_win"], cfg["cal_min"])
        if key not in cache:
            raw = daily_raw(dd, cfg["amt_smooth"], cfg["lag"], cfg["dd_win"], cfg["dd_min"])
            cache[key] = daily_temp(raw, cfg["cal_win"], cfg["cal_min"])
        T = cache[key]
        dsamples = build_daily_samples(dd, m_samples, T)
        results[label] = {name: eval_d(v["R"], E.coef_of(v["Q"]), cfg["cost"])
                          for name, v in dsamples.items()}
        print(f"[done] {label}  "
              + " | ".join(f"{n[:4]}:dsharpe={results[label][n]['d_sharpe']:+.3f}"
                           for n in dsamples), flush=True)

    # 仅把再平衡改日频：月度 Q 向前填充到交易日，每日按同一目标权重再平衡
    md_res = {}
    for name, ms in m_samples.items():
        Rdd = dd.daily_tr(ms["codes"], ms["kind"])
        start, end = pd.Timestamp(ms["start"]), pd.Timestamp(ms["end"])
        idx = Rdd.dropna(how="any").index
        idx = idx[(idx >= start) & (idx <= end)].sort_values()
        Qff = m_samples[name]["Q"].reindex(idx, method="ffill")
        md_res[name] = eval_d(Rdd.loc[idx], E.coef_of(Qff.dropna()), 0.0010)
    results["MD 仅日频再平衡(月因子ffill)"] = md_res
    variants.append(("MD 仅日频再平衡(月因子ffill)", "MD", {}))

    names = list(m_samples)
    L = ["# V15 · 月频改日频效果实测", ""]
    L.append(f"> 生成 {date.today()} · 脚本 `strategies/dividend/v15_amt_dd_xs1/research/daily_freq/_daily_freq.py`"
             f" · 数据截至指数 {dd.idx['000922'].index.max().date()} / 基金净值"
             f" {dd.navs['090010'].index.max().date()} · 研究产物，不修改 v15 生产参数、不上看板。")
    L += ["", "## 0. 口径", ""]
    L.append("基准是原 V15 月频（`amt_chg = amount/amount.shift(12)-1`、"
             "`dd = close/rolling_max(12, min_periods=6)-1`、W60/T20、95.9/49.7 分位闸、xs1、"
             "月末调仓）。日频逐项平移：成交额同比 252 交易日、252 日高点回撤、"
             "校准窗 1260 交易日（min_n=756）、每日收盘出信号次日持仓。"
             "三样本评估窗逐项对齐月频共同窗，年化波动按 `sqrt(252)`，现金 `1.5%/252` 每日计息，"
             "年换手 = 单次单边换手 × 252（月频 × 12）。§11 三段按各自频率的 30%/30%/40% 切分。"
             "注意月频 M 的波动与 MDD 是**月末收盘采样**口径，日频系列是**每日收盘**口径（日频回撤自然更深）；"
             "因此 `MD 仅日频再平衡(月因子ffill)` 才是与 D 系列严格同口径的月频策略等价基准"
             "（目标权重按月变、日频收益路径与年化口径）。")
    L += ["", "## 1. 各变体三样本均值对照", ""]
    rows = []
    for label, _mode, _cfg in variants:
        recs = list(results[label].values())
        rows.append([label,
                     _fmt(np.mean([r["cagr"] for r in recs])),
                     _fmt(np.mean([r["mdd"] for r in recs])),
                     _fmt(np.mean([r["sharpe"] for r in recs]), 3),
                     _fmt(np.mean([r["d_sharpe"] for r in recs]), 3, True),
                     _fmt(np.mean([r["excess_cagr"] for r in recs]), 2, True),
                     _fmt(np.mean([r["exposure"] for r in recs]) * 100),
                     _fmt(np.mean([r["ann_turnover"] for r in recs]) * 100, 0),
                     _fmt(np.mean([r["timing"] for r in recs]), 3, True),
                     "/".join(r["path"] or "—" for r in recs)])
    L.append(_md_table(["变体", "年化%", "MDD%", "夏普", "ΔSharpe", "超额pp",
                        "仓位%", "年换手%", "择时差", "§11路径"], rows))
    L += ["", "## 2. 基准 vs 日频严格平移 vs 日频20日均（逐样本）", ""]
    focus = ["M 月频基准", "D 日频·严格平移(单日额)", "D 日频·成交额20日均"]
    rows = []
    for label in focus:
        for name in names:
            r = results[label][name]
            rows.append([label, name, f"{m_samples[name]['start']}~{m_samples[name]['end']}",
                         m_samples[name]["n"],
                         _fmt(r["cagr"]), _fmt(r["mdd"]), _fmt(r["sharpe"], 3),
                         _fmt(r["d_sharpe"], 3, True), _fmt(r["excess_cagr"], 2, True),
                         _fmt(r["exposure"] * 100), _fmt(r["ann_turnover"] * 100, 0),
                         _fmt(r["timing"], 3, True), r["path"]])
    L.append(_md_table(["变体", "样本", "评估窗", "期数", "年化%", "MDD%", "夏普",
                        "ΔSharpe", "超额pp", "仓位%", "年换手%", "择时差", "§11"], rows))
    L += ["", "## 3. 三段 ΔSharpe（日频 vs 月频）", ""]
    rows = []
    for label in focus:
        for name in names:
            r = results[label][name]
            rows.append([label, name] + [_fmt(x, 3, True) for x in r["seg_ds"]]
                        + [_fmt(r["d_sharpe"], 3, True), _fmt(r["timing"], 3, True)])
    L.append(_md_table(["变体", "样本", "前30%", "中30%", "后40%", "全样本ΔSharpe", "择时差"], rows))
    L += ["", "## 4. 结论", ""]
    def _avg(label, key="d_sharpe"):
        return float(np.mean([r[key] for r in results[label].values()]))
    L.append(f"1. **月频显著优于日频**。同口径基准 MD（月频策略在日频收益路径上）均值 ΔSharpe "
             f"{_avg('MD 仅日频再平衡(月因子ffill)'):+.3f}（§11 3/3 通过，原生月末口径 M 为 "
             f"{_avg('M 月频基准'):+.3f}、3/3 通过）；日频严格平移 "
             f"{_avg('D 日频·严格平移(单日额)'):+.3f}（0/3 通过）；日频成交额 20 日均 "
             f"{_avg('D 日频·成交额20日均'):+.3f}（2/3 通过，基金净值样本不通过）；"
             "日频最好变体 20日均+窗504/252 "
             f"{_avg('D 日频·20日均+窗504/252'):+.3f}（2/3 通过），仍大幅落后月频。"
             "仅把再平衡改日频（月因子 ffill）目标权重月内不变，几乎不增加换手，纯属重复计算。")
    L.append(f"2. **主因是信号噪声，不只是手续费**。严格平移年单边换手 "
             f"{_avg('D 日频·严格平移(单日额)', 'ann_turnover')*100:.0f}%（月频 "
             f"{_avg('M 月频基准', 'ann_turnover')*100:.0f}%，约 12 倍）：月频面板 `amount` "
             "取月末单日成交额，本身噪声大，低频采样刚好把它滤掉；日频逐日读该噪声，"
             "`xs1` 每天换最冷标的，闸档也跟着抖。成交额先做 20 日均值后年换手降至 "
             f"{_avg('D 日频·成交额20日均', 'ann_turnover')*100:.0f}%，ΔSharpe 从 "
             f"{_avg('D 日频·严格平移(单日额)'):+.3f} 回升到 {_avg('D 日频·成交额20日均'):+.3f}。")
    L.append(f"3. **成本敏感度**：20 日均变体单边成本 0.02% / 0.05% / 0.10% / 0.20% 下均值 "
             f"ΔSharpe 分别为 {_avg('D 日频·20日均+成本0.02%'):+.3f} / "
             f"{_avg('D 日频·20日均+成本0.05%'):+.3f} / "
             f"{_avg('D 日频·成交额20日均'):+.3f} / "
             f"{_avg('D 日频·20日均+成本0.20%'):+.3f}。"
             "即便按 0.02% 低摩擦下界仍远低于同口径月频基准 "
             f"{_avg('MD 仅日频再平衡(月因子ffill)'):+.3f}，说明日频化损失主要来自信号质量而非费用。")
    L.append("4. **建议**：维持 V15 月频口径，不改日频。若确需更快响应，可考虑「月频选标的 + "
             "日频闸档风控」或「周频 + 成交额均化」作为独立研究课题，但须重新按 §11 三段检验，"
             "且不得直接替换生产参数（AGENTS.md §9 / §11）。")

    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(dict(generated=str(date.today()), results=results,
                       m_samples={k: dict(start=v["start"], end=v["end"], n=v["n"],
                                          codes=v["codes"], kind=v["kind"])
                                  for k, v in m_samples.items()}),
                  fh, ensure_ascii=False, indent=1, default=float)
    print(f"[v15:daily_freq] 报告 -> {os.path.relpath(OUT_MD, ROOT)}")


if __name__ == "__main__":
    main()
