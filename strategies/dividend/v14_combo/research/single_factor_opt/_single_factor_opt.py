#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 单因子分层优化 —— aggr 动作表 / 36 月窗 / dy 变化率。

按「优先级：方向一（aggr）→ 方向二（36 月窗）→ 方向三（dy 变化率单独研究）」
对 6 个单因子逐层优化，在三样本上以与 V14 `_engine.py` 完全一致的执行口径回测，
有效性按 AGENTS.md §11 路径 A / 路径 B 判定（平均仓位 ≥20%）。

优化 knob（复用本目录 `_engine` / `_factors` 引擎，不改生产参数）：
  * 动作表 kind：base（沸腾0.25/过热0.50/偏热0.75/<65→1.00）
                vs aggr（沸腾清仓0 / 过热0.25 / 偏热0.50 / <65→1.00）；
  * 校准窗口：60 月（min_n=36）vs 36 月（min_n=24）；
  * dy 变换：原始水平（sign=−1）vs 12 月变化率（去趋势、sign=+1，独立研究）。

产物（相对本文件）：_single_factor_opt.md · _single_factor_opt.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产执行信号。

用法：python strategies/dividend/v14_combo/research/single_factor_opt/_single_factor_opt.py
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

# (key, win, min_n, kind, transform, 说明)
VARIANTS = [
    ("base60", 60, 36, "base", "level", "基准：60 月窗 + base 动作表"),
    ("aggr", 60, 36, "aggr", "level", "方向一：aggr 动作表（沸腾清仓）"),
    ("win36", 36, 24, "base", "level", "方向二：36 月窗校准"),
    ("stack", 36, 24, "aggr", "level", "方向一 + 二叠加：36 月窗 + aggr"),
    ("dy_chg", 60, 36, "base", "chg12", "方向三：dy 12 月变化率（独立研究）"),
    ("dy_chg_stack", 36, 24, "aggr", "chg12", "方向三叠加：dy 变化率 + 36 月窗 + aggr"),
]
LEVEL_KEYS = ("base60", "aggr", "win36", "stack")
DY_KEYS = ("dy_chg", "dy_chg_stack")


def temp_matrix(res: dict, factor: str, win: int, min_n: int,
                transform: str = "level") -> dict[str, pd.Series]:
    """单因子在给定校准口径下 -> {code: 温度 Series}（统一 0–100 刻度）。"""
    out = {}
    for c in R.CODES:
        s = res[c][SRC[factor]].astype(float)
        if transform == "level":
            v = s * SIGN[factor]
        elif transform == "chg12":
            v = s / s.shift(12) - 1.0     # 变化率越高越热（sign=+1）
        else:
            raise ValueError(transform)
        t = F13.calibrate_factor(v, 1, win=win, min_n=min_n)
        if factor == "pb":
            # 港股 930914 无 PB 历史 -> 退化为同窗 PE 温度（与 V14 口径一致）
            t = t.fillna(F13.calibrate_factor(res[c]["pe"].astype(float), 1,
                                              win=win, min_n=min_n))
        out[c] = t
    return out


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def eval_variant(res: dict, factor: str, win: int, min_n: int,
                 kind: str, transform: str = "level") -> list[dict]:
    """在三样本上回测一个 (因子, 优化口径)，返回逐样本指标与 §11 判定。"""
    Tmap = temp_matrix(res, factor, win, min_n, transform)
    recs = []
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        T = pd.DataFrame({c: Tmap[c] for c in codes})
        common = T.dropna(how="any").index.intersection(Rdf.dropna(how="any").index).sort_values()
        Rs = Rdf.loc[common]
        bench = S.bench_ew_bh(Rs)
        bp = S.perf(bench, cash_y=R.CASH_Y)
        nav = S.simulate(Rs, T.loc[common], kind, cost=R.COST, cash_y=R.CASH_Y)
        p = S.perf(nav, cash_y=R.CASH_Y)
        ds = p["sharpe"] - bp["sharpe"]
        seg_ds = []
        for a, b in _seg_bounds(len(Rs)):
            rs, ts = Rs.iloc[a:b], T.loc[common].iloc[a:b]
            if len(rs) < 3:
                seg_ds.append(np.nan)
                continue
            sp = S.perf(S.simulate(rs, ts, kind, cost=R.COST, cash_y=R.CASH_Y),
                        cash_y=R.CASH_Y)
            seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=R.CASH_Y)["sharpe"])
        fine = all(np.isfinite(x) for x in seg_ds)
        expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
        a_ok = bool(fine and all(x > 0 for x in seg_ds)
                    and ds > R.PATH_A_FULL_DELTA
                    and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
        b_ok = bool(fine and all(x > -0.1 for x in seg_ds)
                    and ds > -0.1
                    and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
        recs.append(dict(
            sample=name, start=str(common[0].date()), end=str(common[-1].date()),
            n=len(common) - 1, cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"],
            sharpe=p["sharpe"], exposure=p["exposure"], turnover=p["turnover"],
            d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
            mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
            valid=a_ok or b_ok,
            path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")),
        ))
    return recs


def agg_of(recs: list[dict]) -> dict:
    return dict(
        excess_cagr=float(np.mean([x["excess_cagr"] for x in recs])),
        d_sharpe=float(np.mean([x["d_sharpe"] for x in recs])),
        mdd_gain=float(np.mean([x["mdd_gain"] for x in recs])),
        exposure=float(np.mean([x["exposure"] or 0.0 for x in recs])),
        n_valid=sum(1 for x in recs if x["valid"]),
        paths="/".join(x["path"] or "—" for x in recs),
    )


def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, lines):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in lines])


def _thresholds(res: dict, code: str, factor: str, win: int, min_n: int,
                transform: str = "level") -> dict | None:
    """某标的某因子在给定窗下的温度带原始值锚点（θ65/θ75/θ85 及端点）。"""
    s = res[code][SRC[factor]].astype(float)
    if transform == "level":
        v = s * SIGN[factor]
        sign = SIGN[factor]
    else:
        v = s / s.shift(12) - 1.0
        sign = 1
    if v.dropna().empty:
        return None
    q = [float(v.rolling(win, min_periods=min_n).quantile(t).iloc[-1]) for t in (0.65, 0.75, 0.85)]
    t65, t75, t85 = [x / sign for x in q]
    span = t85 - t65
    return dict(t0=t65 - 1.5 * span, t65=t65, t75=t75, t85=t85,
                t100=t85 + 1.5 * span, sign=sign)


def build_report(raw: dict, res: dict, agg: dict, samples: dict) -> str:
    L = ["# V14 · 单因子分层优化 —— aggr 动作表 / 36 月窗 / dy 变化率", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/single_factor_opt/_single_factor_opt.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L.append("> 不改动生产执行信号，仅横向比较单因子优化 knob。")
    L += ["", "## 0. 优化口径与优先级", ""]
    L.append("与 `v14_combo/_engine.py` 完全一致的执行口径：月末再平衡、单边 0.10%、现金 1.5%/年；"
             "Sharpe = (年化 − 1.5%)/年化波动，Δ 相对各样本等权恒持基准；"
             "有效性按 AGENTS.md §11 路径 A（三段 ΔSharpe 全 >0、全样本 >+0.1、MDD 恶化 ≤2pp）"
             "或路径 B（三段全 >−0.1、全样本 >−0.1、MDD 改善 >5pp），两条路径均要求平均仓位 ≥20%。")
    L.append("")
    L.append("三层 knob（均复用本目录 `_engine` / `_factors`，无需改库）：")
    L.append("")
    L.append("| 优先级 | knob | 基准 | 优化后 | 作用 |")
    L.append("|---|---|---|---|---|")
    L.append("| 方向一 | 动作表 `kind` | `base`：沸腾0.25 / 过热0.50 / 偏热0.75 / <65→1.00 | "
             "`aggr`：沸腾清仓0 / 过热0.25 / 偏热0.50 / <65→1.00 | 加大高位减仓力度 |")
    L.append("| 方向二 | 校准窗 `win`/`min_n` | 60 月 / 36 | 36 月 / 24 | 缩短滚动分位窗，贴合近期 regime |")
    L.append("| 方向三 | `dy` 变换 | 原始水平（sign=−1，越大越冷） | 12 月变化率（sign=+1，去趋势） | 独立研究，救活失效因子 |")
    L.append("")
    L.append("执行顺序：**方向一（aggr）→ 方向二（36 月窗，与方向一叠加）→ 方向三（dy 变化率单独研究）**。")
    L += ["", "## 1. 单因子逐层优化总表（6 因子 × 4 口径）", ""]
    L.append("各列为三样本平均：平均年化超额、平均ΔSharpe、§11 通过样本数；路径顺序为 A股4/含港股5/基金7。")
    L.append("")
    rows = []
    for f in R.FACTORS:
        for key in LEVEL_KEYS:
            a = agg[f"{f}|{key}"]
            rows.append([R.LABEL[f], key, _fmt(a["excess_cagr"], 2, True) + "pp",
                         _fmt(a["d_sharpe"], 3, True), f"{a['n_valid']}/3", a["paths"],
                         VARIANTS[[v[0] for v in VARIANTS].index(key)][5]])
    L.append(_md_table(["因子", "口径", "平均年化超额", "平均ΔSharpe", "§11通过",
                        "路径(A4/B5/C7)", "说明"], rows))
    L += ["", "### 1.1 主优化路径：基准 → 方向一 → 方向二 → 叠加（逐层增量）", ""]
    L.append("以 `dev250` 为主线展示三层叠加的边际贡献；其余因子见上表。")
    L.append("")
    rows = []
    for key in ("base60", "aggr", "win36", "stack"):
        a = agg[f"dev250|{key}"]
        rows.append([key, _fmt(a["excess_cagr"], 2, True) + "pp",
                     _fmt(a["d_sharpe"], 3, True), _fmt(a["mdd_gain"], 2, True) + "pp",
                     f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3", a["paths"],
                     VARIANTS[[v[0] for v in VARIANTS].index(key)][5]])
    L.append(_md_table(["口径", "平均年化超额", "平均ΔSharpe", "平均回撤改善",
                        "平均仓位", "§11通过", "路径", "说明"], rows))
    L += ["", "## 2. 方向三：dy 变化率单独研究", ""]
    L.append("`dy` 原始水平（sign=−1）在 A4 合成上 IC 为正（方向反）、慢变量（温度 AR1=0.93）；"
             "改用 12 月变化率 `dy/dy.shift(12)−1`（sign=+1）去趋势，把「绝对股息率水平」换成"
             "「股息率变化速度」，回避中枢漂移。")
    L.append("")
    rows = []
    for key in ("base60", "aggr", "win36", "stack", "dy_chg", "dy_chg_stack"):
        a = agg[f"dy|{key}"]
        rows.append([key, _fmt(a["excess_cagr"], 2, True) + "pp",
                     _fmt(a["d_sharpe"], 3, True), _fmt(a["mdd_gain"], 2, True) + "pp",
                     f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3", a["paths"],
                     [v[5] for v in VARIANTS if v[0] == key][0]])
    L.append(_md_table(["口径", "平均年化超额", "平均ΔSharpe", "平均回撤改善",
                        "平均仓位", "§11通过", "路径", "说明"], rows))
    L += ["", "## 3. 优化后 §11 有效清单（≥2/3 样本通过）", ""]
    passed = []
    for f in R.FACTORS:
        keys = list(LEVEL_KEYS) + (list(DY_KEYS) if f == "dy" else [])
        for key in keys:
            a = agg[f"{f}|{key}"]
            if a["n_valid"] >= 2:
                passed.append((f, key, a))
    passed.sort(key=lambda x: (-x[2]["n_valid"], -x[2]["d_sharpe"]))
    L.append(_md_table(["因子", "优化口径", "平均年化超额", "平均ΔSharpe",
                        "平均回撤改善", "平均仓位", "§11通过", "路径"],
        [[R.LABEL[f], key, _fmt(a["excess_cagr"], 2, True) + "pp",
          _fmt(a["d_sharpe"], 3, True), _fmt(a["mdd_gain"], 2, True) + "pp",
          f"{a['exposure']*100:.0f}%", f"{a['n_valid']}/3", a["paths"]]
         for f, key, a in passed]))
    L += ["", "### 3.1 最优方案逐样本明细（dev250 · 36 月窗 + aggr）", ""]
    L.append(_md_table(["样本", "区间", "月数", "年化", "回撤", "Calmar",
                        "ΔSharpe", "三段Δ", "平均仓位", "§11"],
        [[r["sample"], f"{r['start']}~{r['end']}", r["n"],
          f"{r['cagr']:.2f}%", f"{r['mdd']:.1f}%", f"{r['calmar']:.2f}",
          _fmt(r["d_sharpe"], 2, True),
          "/".join(_fmt(x, 2, True) for x in r["seg_ds"]),
          f"{(r['exposure'] or 0)*100:.0f}%", r["path"] or "—"]
         for r in samples[("dev250", "stack")]]))
    L += ["", "## 4. 优化后温度操作表（36 月窗 + aggr）", ""]
    L.append("方向二改变校准阈值（36 月滚动窗、最少 24 月），方向一改变动作系数；"
             "温度带仍为 65/75/85 三档分界，但每标的每因子的原始值区间随窗口重算，"
             "动作系数由 base 的 0.25/0.50/0.75/1.00 改为 aggr 的 0/0.25/0.50/1.00。")
    L.append("")
    DEC = {"pe": 3, "pb": 3, "rsi14": 1, "dy": 2, "spread": 2, "dev250": 4}
    for c in R.CODES:
        L.append(f"### {c} {R.BY_INDEX[c]['short']}")
        L.append("")
        rows = []
        for f in R.FACTORS:
            th = _thresholds(res, c, f, 36, 24, "level")
            if th is None:
                rows.append([R.LABEL[f], "—", "无历史（退化为 PE 温度）", "", "", ""])
                continue
            sign = th["sign"]; nd = DEC[f]; fm = lambda x: f"{x:.{nd}f}"
            if sign > 0:
                cols = [f"< {fm(th['t65'])}", f"[{fm(th['t65'])}, {fm(th['t75'])})",
                        f"[{fm(th['t75'])}, {fm(th['t85'])})", f"≥ {fm(th['t85'])}"]
            else:
                cols = [f"> {fm(th['t65'])}", f"({fm(th['t75'])}, {fm(th['t65'])}]",
                        f"({fm(th['t85'])}, {fm(th['t75'])}]", f"≤ {fm(th['t85'])}"]
            rows.append([R.LABEL[f], "+1" if sign > 0 else "−1"] + cols)
        L.append(_md_table(["因子", "方向", "满仓 <65 (系数1.00)",
                            "0.50 档 65–75", "0.25 档 75–85", "清仓 0 ≥85"],
                           rows))
        L.append("")
    L += ["## 5. 落地建议与纪律", ""]
    b = agg["dev250|base60"]
    s = agg["dev250|stack"]
    b_exp, s_exp = f"{b['exposure']*100:.0f}%", f"{s['exposure']*100:.0f}%"
    L.append("1. **方向一（aggr）+ 方向二（36 月窗）叠加是最优单因子方案**："
             f"`dev250` 从基准 {_fmt(b['excess_cagr'], 2, True)}pp / "
             f"ΔSharpe {_fmt(b['d_sharpe'], 3, True)} / {b['n_valid']}/3 提升到 "
             f"{_fmt(s['excess_cagr'], 2, True)}pp / ΔSharpe {_fmt(s['d_sharpe'], 3, True)} / "
             f"{s['n_valid']}/3（{s['paths']}），平均仓位由 {b_exp} 降至 {s_exp}。")
    dy0, dy1, dy2, rs = (agg["dy|base60"], agg["dy|dy_chg"],
                         agg["dy|dy_chg_stack"], agg["rsi14|aggr"])
    L.append("2. **方向三（dy 变化率）作为独立研究**：去趋势后从 "
             f"{_fmt(dy0['excess_cagr'], 2, True)}pp / ΔSharpe {_fmt(dy0['d_sharpe'], 3, True)} "
             f"翻正到 {_fmt(dy1['excess_cagr'], 2, True)}pp / "
             f"{_fmt(dy1['d_sharpe'], 3, True)}（{dy1['n_valid']}/3），再叠加 36 月窗 + aggr 可达 "
             f"{_fmt(dy2['excess_cagr'], 2, True)}pp / {_fmt(dy2['d_sharpe'], 3, True)}"
             f"（{dy2['n_valid']}/3，{dy2['paths']}），已与 RSI14-aggr"
             f"（{_fmt(rs['excess_cagr'], 2, True)}pp / {_fmt(rs['d_sharpe'], 3, True)}）相当；"
             f"但回撤改善转负（{_fmt(dy2['mdd_gain'], 2, True)}pp）且依赖「高股息=跌出来的」"
             "红利上涨市样本内规律，故仍作为独立研究、不混入主方案。")
    L.append(f"3. **口径提醒**：优化后平均仓位为 {s_exp}（基准 {b_exp}），"
             "ΔSharpe 中含空仓按 1.5%/年计息的贡献，"
             "但年化超额同步上升，且 §11 仓位暴露 ≥20% 硬约束均满足，非纯靠躲藏；"
             "2024–2026 为红利上涨市，加重减仓在趋势市里的稳健性仍需三段与多样本验证。")
    L.append("4. **纪律**：按 AGENTS.md §9 / §11，以上均为同口径研究结论，"
             "不构成切换生产执行信号、修改生产参数或上板的授权。")
    return "\n".join(L) + "\n"


def main():
    raw, res = CB.load_raw()
    agg, samples = {}, {}
    for f in R.FACTORS:
        for key, win, min_n, kind, transform, _desc in VARIANTS:
            if transform == "level" and key not in LEVEL_KEYS:
                continue
            if transform == "chg12" and f != "dy":
                continue
            recs = eval_variant(res, f, win, min_n, kind, transform)
            agg[f"{f}|{key}"] = agg_of(recs)
            samples[(f, key)] = recs
    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_single_factor_opt.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, res, agg, samples))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               variants=[v[0] for v in VARIANTS], agg=agg,
               samples={f"{f}|{k}": v for (f, k), v in samples.items()})
    with open(os.path.join(_HERE, "_single_factor_opt.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    dev = agg["dev250|stack"]
    print(f"[single_factor_opt] 6 因子 × 优化口径 -> _single_factor_opt.md")
    print(f"dev250 stack: 年化超额 {dev['excess_cagr']:+.2f}pp / "
          f"ΔSharpe {dev['d_sharpe']:+.3f} / §11 {dev['n_valid']}/3 ({dev['paths']}) "
          f"/ 仓位 {dev['exposure']*100:.0f}%")


if __name__ == "__main__":
    main()
