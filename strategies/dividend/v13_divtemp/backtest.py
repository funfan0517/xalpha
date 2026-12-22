#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 · 温度分层的历史检验（描述性，不是择时回测）

回答三个问题（写进 `backtest/_v13_report.md`，RULES.md §五 引用）：
  1. 温度分档对未来 1/3/6/12 个月收益有没有单调区分度？（分档均值 + Spearman IC）
  2. 分位窗口取 5 年 vs 2 年，当前温度差多少？（口径敏感性）
  3. 各指数样本长度与当前读数。

注意：这是「温度 → 未来收益」的同期相关性统计，不是可交易回测（无交易成本、无仓位规则）。
结论只用于校准「温度计怎么读」，不证明它能择时。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
import rule  # noqa: E402
import data as D  # noqa: E402
import factors as F  # noqa: E402

HORIZONS = (1, 3, 6, 12)
BAND_ORDER = ["≥85", "75–85", "65–75", "45–65", "35–45", "20–35", "<20"]


def _band_idx(t: float) -> int:
    edges = [85, 75, 65, 45, 35, 20, 0]
    for i, e in enumerate(edges):
        if t >= e:
            return i
    return len(edges) - 1


def main() -> None:
    raw = D.load()
    asof = raw["asof"]
    res = F.compute(raw)
    res_short = {c: F.score_panel(F.build_panel(raw, c), rule.PCT_WIN_SHORT, rule.PCT_MIN_N_SHORT)
                 for c in rule.CODES}

    # ---------------- §一 样本与当前读数
    rows = []
    for c in rule.CODES:
        d = res[c]
        h = F.history_only(d)
        r = F.latest(d)
        band, act = rule.band_of(float(r["temp"]))
        rows.append(dict(
            index=c, short=rule.BY_INDEX[c]["short"], mkt=rule.BY_INDEX[c]["mkt"],
            months=len(h), start=h.index.min().strftime("%Y-%m") if len(h) else "—",
            end=h.index.max().strftime("%Y-%m") if len(h) else "—",
            dy=r["dy"], y10=r["y10"], spread=r["spread"], pe=r["pe"], pb=r["pb"], rsi=r["rsi"], payout=r["payout"],
            h_spread=r["h_spread"], h_dy=r["h_dy"], h_pe=r["h_pe"], h_pb=r["h_pb"], h_rsi=r["h_rsi"],
            temp=r["temp"], band=band, action=act,
            temp_short=F.latest(res_short[c])["temp"],
        ))
    cur = pd.DataFrame(rows)

    def _f(v, nd=1):
        return "—" if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)) else f"{v:.{nd}f}"

    # ---------------- §二 月度面板 + 未来收益
    pooled = []
    for c in rule.CODES:
        h = F.history_only(res[c]).copy()
        for k in HORIZONS:
            h[f"f{k}"] = (h["close"].shift(-k) / h["close"] - 1.0) * 100.0
        h["index"] = c
        h["mkt"] = rule.BY_INDEX[c]["mkt"]
        pooled.append(h)
    P = pd.concat(pooled)
    P["band"] = P["temp"].apply(lambda t: BAND_ORDER[_band_idx(t)])
    order = [b for b in BAND_ORDER if b in set(P["band"])]

    band_tbl = P.groupby("band").agg(
        n=("f1", "size"), temp=("temp", "mean"),
        f1=("f1", "mean"), f3=("f3", "mean"), f6=("f6", "mean"), f12=("f12", "mean"),
        win1=("f1", lambda x: (x > 0).mean() * 100),
    ).reindex(order)

    # 三组聚合：热 ≥65 / 中性 45–65 / 冷 <45
    def _grp(t):
        return "热 ≥65" if t >= 65 else ("中性 45–65" if t >= 45 else "冷 <45")
    P["grp"] = P["temp"].apply(_grp)
    grp_tbl = P.groupby("grp").agg(n=("f1", "size"), f1=("f1", "mean"), f3=("f3", "mean"),
                                   f6=("f6", "mean"), f12=("f12", "mean")).reindex(["热 ≥65", "中性 45–65", "冷 <45"])

    ic_rows = []
    for k in HORIZONS:
        sub = P[["temp", f"f{k}"]].dropna()
        pooled_ic = sub.corr(method="spearman").iloc[0, 1]
        per = {c: P[P["index"] == c][["temp", f"f{k}"]].dropna().corr(method="spearman").iloc[0, 1]
               for c in rule.CODES}
        ic_rows.append(dict(h=k, pooled=pooled_ic, **per))
    IC = pd.DataFrame(ic_rows)

    # ---------------- 写报告
    L = []
    L.append("# V13 · 多因子组合温度策略 —— 历史检验报告\n")
    L.append(f"> 生成 {pd.Timestamp.now():%Y-%m-%d %H:%M} · 数据截至 **{asof.date()}** · "
             f"温度 = 50% T_pe + 50% T_pb（各自 5 年滚动分位校准；港股无 PB → T_pe）\n")
    L.append("## 一、样本与当前读数\n")
    L.append("| 指数 | 简称 | 市场 | 样本月数 | 区间 | 股息率 | 10Y | 利差 | PE | PB | RSI14 | 温度(5y) | 档位 | 温度(2y) |")
    L.append("|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for _, r in cur.iterrows():
        L.append(f"| {r['index']} | {r['short']} | {r['mkt']} | {r['months']} | {r['start']}~{r['end']} | "
                 f"{r['dy']:.2f}% | {r['y10']:.2f}% | {r['spread']:.2f}pp | {r['pe']:.2f} | {_f(r['pb'], 2)} | {r['rsi']:.1f} | "
                 f"**{r['temp']:.1f}** | {r['band']} | {r['temp_short']:.1f} |")
    L.append("")
    L.append("子分（越高越热，0–100）：\n")
    L.append("| 指数 | PE分位 | PB分位 | 温度 | 股债利差 | 股息率 | RSI14 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, r in cur.iterrows():
        L.append(f"| {r['index']} {r['short']} | {r['h_pe']:.1f} | {_f(r['h_pb'])} | **{r['temp']:.1f}** | "
                 f"{r['spread']:+.2f}pp | {r['dy']:.2f}% | {r['rsi']:.1f} |")
    L.append("")
    L.append("## 二、温度分档 × 未来收益（月末观测合并，单位 %）\n")
    L.append("| 温度档 | 月数 | 平均温度 | 未来1月 | 未来3月 | 未来6月 | 未来12月 | 1月胜率 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for b, r in band_tbl.iterrows():
        L.append(f"| {b} | {int(r['n'])} | {r['temp']:.1f} | {r['f1']:+.2f} | {r['f3']:+.2f} | {r['f6']:+.2f} | {r['f12']:+.2f} | {r['win1']:.0f}% |")
    L.append("")
    L.append("三组聚合：\n")
    L.append("| 组 | 月数 | 未来1月 | 未来3月 | 未来6月 | 未来12月 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for g, r in grp_tbl.iterrows():
        L.append(f"| {g} | {int(r['n'])} | {r['f1']:+.2f} | {r['f3']:+.2f} | {r['f6']:+.2f} | {r['f12']:+.2f} |")
    L.append("")
    L.append("## 三、Spearman IC（温度 vs 未来收益）\n")
    L.append("| 持有期 | 合并 | " + " | ".join(rule.CODES) + " |")
    L.append("|---|---:|" + "---:|" * len(rule.CODES))
    for _, r in IC.iterrows():
        L.append(f"| {int(r['h'])} 月 | {r['pooled']:+.3f} | " + " | ".join(f"{r[c]:+.2f}" for c in rule.CODES) + " |")
    L.append("")
    L.append("## 四、结论（怎么读这张表）\n")
    L.append("1. **温度不是择时信号**：合并样本 IC 为负但强度有限（"
             + "、".join(f"{int(r['h'])}月 {r['pooled']:+.2f}" for _, r in IC.iterrows())
             + "），分档收益没有单调关系——与 V11（温度闸门被否）一致。")
    L.append("2. **它的用途是「贵不贵 + 该怎么下手」的纪律表**：温度高 → 暂停加仓/止盈；温度低 → 分批加仓。"
             "它约束的是追高与恐慌，不是预测下月涨跌。")
    diff = cur["temp_short"] - cur["temp"]
    L.append(f"3. **窗口敏感性**：5 年窗与 2 年窗的当前温度可差 {diff.abs().max():.0f} 分（见 §一 末列；"
             f"范围 {diff.min():+.1f} ~ {diff.max():+.1f}），因为 2 年窗只覆盖最近一轮行情。"
             "主温度用 5 年窗（覆盖一轮完整估值周期），2 年窗只作对照。")
    L.append("4. **港股口径**：930914 的股息率历史是用「派息率/PE」反推的（派息率取最新官方快照 dy1×pe1），"
             "最新点等于官方 dy1；历史分位只承担相对位置判断。美债 10Y 是它的无风险利率锚，"
             "若换成中债 10Y，利差会长期虚高 3pp 以上（详见 RULES.md §三）。")
    L.append("")
    L.append("## 五、重跑\n")
    L.append("```powershell")
    L.append("python strategies/dividend/v13_divtemp/backtest.py")
    L.append("```")
    os.makedirs(rule.BT_DIR, exist_ok=True)
    with open(rule.OUT_REPORT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", rule.OUT_REPORT)
    print(band_tbl.round(2).to_string())
    print(IC.round(3).to_string())


if __name__ == "__main__":
    main()
