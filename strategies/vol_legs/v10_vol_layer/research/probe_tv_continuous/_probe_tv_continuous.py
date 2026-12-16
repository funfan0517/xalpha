# -*- coding: utf-8 -*-
"""连续自适应 TV：把「两档 TV + 状态门」合并成一个连续函数（参数更少）。

用户命题：行情好 TV 放大增收益、行情差 TV 缩小躲回撤。能否不要固定两档、不要判好坏，
全用一个连续自适应参数表达？

设计：TV_t = lo + (hi-lo) × score_t，score_t ∈ [0,1] 是「行情好不好」的连续打分，
由某信号的滚动分位给出（只用 ≤t 的数据，无前视）。仓位仍 = min(1, TV_t/vol20)。

对比方案：
- BASE 固定 ER10/20（两档 + 状态门，4 参数）
- B 固定 ER5/10（best 两档）
- LOWQ vol25 分位自校准
- CONT-ER      score = ER(20) 的 3 年滚动分位
- CONT-MOM     score = 20 日收益的 3 年滚动分位
- CONT-VOL     score = 1 - vol20 的 3 年滚动分位（低波动=好）
- CONT-MA      score = (close - MA200)/MA200 的 3 年滚动分位
- CONT-ER+MOM  score = ER分位 与 MOM分位 的均值
- CONT-3SIG    score = ER/MOM/低vol 三个分位均值

TV 范围两档：(5%,10%) 与 (5%,20%)，看窄幅/宽幅哪个更稳。
其余口径：死区 10pp+5 日、T+1、成本 0.1%、空仓 1.40%、预热 300、后段 40%。
严格判定：后段夏普 > BASE 且全样本 ≥ BASE；双升 = 两者严格 >。
只做研究，不改生产代码。产物：`_probe_tv_continuous.md`（本目录）。
"""
import importlib.util
import io
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_PTVL = os.path.join(os.path.dirname(_HERE), "probe_tv_level")
_sf = importlib.util.spec_from_file_location("ptvl", os.path.join(_PTVL, "_probe_tv_level.py"))
pt = importlib.util.module_from_spec(_sf)
sys.modules["ptvl"] = pt
_sf.loader.exec_module(pt)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_tv_continuous.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W = 300
CUT = 0.60
PWIN = 756
PMIN = 252


def run_tv(px, sig, vol, tv_s):
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, 0.10, 5).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def pct_rank(s):
    """滚动分位（只用 ≤t 数据，无前视）。"""
    return s.rolling(PWIN, min_periods=PMIN).rank(pct=True)


def main():
    lines = [
        "# V10 · 连续自适应 TV：把两档 TV + 状态门合并成一个函数（7 腿实测）", "",
        "> 命题：行情好 TV 放大增收益、行情差 TV 缩小躲回撤；能否不要固定两档、不要判好坏，"
        "全在一个连续自适应参数里体现？", "",
        "## 0. 设计", "",
        "`TV_t = lo + (hi-lo) × score_t`，`score_t ∈ [0,1]` = 某信号的 3 年滚动分位；"
        "仓位仍 = `min(1, TV_t / vol20)`。死区 10pp + 5 日照旧。", "",
        "| 方案 | score 定义 | 参数个数 |",
        "|---|---|---:|",
        "| BASE 固定 ER10/20 | ER≥0.40/≤0.30 滞回 → 10%/20% | 4（两档 TV + 两阈值） |",
        "| CONT-ER | ER(20) 滚动分位 | 2（lo,hi） |",
        "| CONT-MOM | 20 日收益滚动分位 | 2 |",
        "| CONT-VOL | 1 − vol20 滚动分位（低波动=好） | 2 |",
        "| CONT-MA | (close−MA200)/MA200 滚动分位 | 2 |",
        "| CONT-ER+MOM | ER 分位与 MOM 分位均值 | 2 |",
        "| CONT-3SIG | ER / MOM / 低vol 三分位均值 | 2 |", "",
        "> TV 范围测两组：窄幅 5–10%、宽幅 5–20%。若窄幅赢，说明「连续的小幅调节」比「两档大跳」好。", "",
    ]
    summary = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        vol = pt.vol20_of(sig).reindex(px.index)
        er = pt.efficiency_ratio(px)
        fast = pt.er_state(er, 0.40, 0.30)
        ma200 = px.rolling(200, min_periods=200).mean()
        mom20 = px.pct_change(20)

        scores = {
            "CONT-ER": pct_rank(er),
            "CONT-MOM": pct_rank(mom20),
            "CONT-VOL": 1.0 - pct_rank(vol),
            "CONT-MA": pct_rank((px - ma200) / ma200),
            "CONT-ER+MOM": (pct_rank(er) + pct_rank(mom20)) / 2,
            "CONT-3SIG": (pct_rank(er) + pct_rank(mom20) + (1.0 - pct_rank(vol))) / 3,
        }

        n = len(px)
        cut = W + int((n - W) * CUT)
        schemes = []
        # 固定档基线
        schemes.append(("BASE ER10/20", pd.Series(np.where(fast, 0.20, 0.10), index=px.index)))
        schemes.append(("B ER5/10", pd.Series(np.where(fast, 0.10, 0.05), index=px.index)))
        lowq = vol.rolling(756, min_periods=252).quantile(0.25)
        schemes.append(("LOWQ vol25", pd.Series(np.where(fast, np.clip(lowq, .025, .60), np.clip(.5*lowq, .015, .30)),
                                            index=px.index).where(lowq.notna(), pd.Series(np.where(fast, .20, .10), index=px.index))))
        # 连续方案 × 两个 TV 范围
        for name, sc in scores.items():
            for lo, hi, tag in ((0.05, 0.10, "窄5-10"), (0.05, 0.20, "宽5-20")):
                tv = (lo + (hi - lo) * sc).clip(lo, hi)
                tv = tv.where(sc.notna(), pd.Series(np.where(fast, hi, lo), index=px.index))
                schemes.append((f"{name}·{tag}", tv))

        rows = []
        for lab, tv_s in schemes:
            nv, st = run_tv(px, sig, vol, tv_s)
            f, q = pt.perf(nv.iloc[W:]), pt.perf(nv.iloc[cut:])
            pos = st.shift(1).reindex(px.index).iloc[W:].mean()
            tr = int((st.diff().abs() > 1e-9).iloc[W:].sum())
            tv_w = tv_s.iloc[W:cut]
            rows.append(dict(lab=lab, f=f, q=q, pos=float(pos), tr=tr,
                             tv_mean=float(tv_w.mean()), tv_std=float(tv_w.std())))
        base = rows[0]
        for r in rows:
            r["both"] = (r["lab"] != base["lab"] and r["q"]["sharpe"] > base["q"]["sharpe"]
                         and r["f"]["sharpe"] > base["f"]["sharpe"])
        summary[leg] = dict(rows=rows, years=(px.index[-1]-px.index[W]).days/365.25)

        s = summary[leg]
        lines += [f"## {LEG_NAMES[leg]}（`{leg}` · {s['years']:.1f} 年）", "",
                  "| 方案 | TV均值 | TV标准差 | 全夏普 | 后夏普 | 年化 | 回撤 | 仓位 | 调仓 | 双升? |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
        for r in rows:
            f, q = r["f"], r["q"]
            lines.append(f"| {r['lab']} | {r['tv_mean']:.1%} | {r['tv_std']:.1%} | {f['sharpe']:.2f} | "
                         f"{q['sharpe']:.2f} | {f['ann']:+.2%} | {f['mdd']:.2%} | {r['pos']:.1%} | "
                         f"{r['tr']} | {'✓' if r['both'] else ''} |")
        lines.append("")

    picks = [r[0] for r in [("BASE ER10/20",), ("B ER5/10",), ("LOWQ vol25",),
                            ("CONT-ER·窄5-10",), ("CONT-ER·宽5-20",), ("CONT-MOM·窄5-10",),
                            ("CONT-MOM·宽5-20",), ("CONT-VOL·窄5-10",), ("CONT-VOL·宽5-20",),
                            ("CONT-MA·窄5-10",), ("CONT-ER+MOM·窄5-10",), ("CONT-ER+MOM·宽5-20",),
                            ("CONT-3SIG·窄5-10",), ("CONT-3SIG·宽5-20",)]]
    lines += ["## 总表：全夏普/后段夏普（7 腿）", "",
              "| 腿 | " + " | ".join(picks) + " |", "|---|" + "---:|"*len(picks)]
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        lines.append(f"| {LEG_NAMES[leg]} | " + " | ".join(
            f"{by[p]['f']['sharpe']:.2f}/{by[p]['q']['sharpe']:.2f}" for p in picks) + " |")
    counts = {p: 0 for p in picks}
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        for p in picks:
            counts[p] += int(by[p]["both"])
    lines += ["", "## 跨腿统计：双升腿数（7 腿）", "", "| 方案 | 双升 |", "|---|---:|"]
    for p in picks:
        lines.append(f"| {p} | {counts[p]}/7 |")

    def avg(p, key):
        return float(np.mean([next(r for r in summary[l]["rows"] if r["lab"]==p)[key]["sharpe"] for l in LEGS]))

    best_cont = max(counts, key=lambda p: counts[p] if p.startswith("CONT") else -1)
    lines += ["", "## 结论", "",
              f"1. **最佳连续方案：{best_cont} 双升 {counts[best_cont]}/7**；"
              f"对比固定 ER10/20 {counts['BASE ER10/20']}/7、ER5/10 {counts['B ER5/10']}/7、"
              f"LOWQ {counts['LOWQ vol25']}/7。",
              f"2. **跨腿平均后段夏普**：BASE {avg('BASE ER10/20','q'):.2f}、"
              f"B {avg('B ER5/10','q'):.2f}、LOWQ {avg('LOWQ vol25','q'):.2f}、"
              f"最佳连续 {avg(best_cont,'q'):.2f}。",
              "3. **连续 TV 的意义**：把「判断行情好坏 + 选两档 TV」合并为一个 score→TV 的连续映射，"
              "参数从 4 个降到 2 个（lo,hi），逻辑更干净；是否优于固定档看跨腿双升数。",
              "4. **信号选择**：若 ER 分位最好，说明 ER 的连续信息比离散状态门更充分；"
              "若 MOM/VOL/MA 更好，说明 ER 状态门本身判据不佳 —— 与 `probe_er_validity` 的审计结论呼应。", "",
              "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for p in picks:
        print(f"{p:26s} 双升 {counts[p]}/7")


if __name__ == "__main__":
    main()
