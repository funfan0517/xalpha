# -*- coding: utf-8 -*-
"""v14 回测：中证A500 · E2 前二等权融合（V3 + V12）。

产物：`backtest/_<v>_bt.md` / `.jsonl`。机械规则输出，非投资建议。
用法：`python strategies/vol_legs/v14_a500_e2_v12v9/backtest.py`
"""
import io
import json
import math
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import engine  # noqa: E402

OUTDIR = os.path.join(_HERE, "backtest")
MD = os.path.join(OUTDIR, "_v14_bt.md")
JSONL = os.path.join(OUTDIR, "_v14_bt.jsonl")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    px_full = engine.load()
    w_full = engine.weight(px_full)                       # 全样本算信号，避免状态层被截断重置
    start = px_full.index[min(engine.WARMUP, len(px_full) - 2)]
    px, w = px_full.loc[start:], w_full.loc[start:]
    nav = engine.run(px, w)
    bh = px / px.iloc[0]
    m, mb = engine.perf(nav), engine.perf(bh)
    hold = w.shift(1).fillna(0.0)
    dw = hold.diff().fillna(hold)
    years = len(px) / 252.0
    acts = int((dw.abs() > 1e-9).sum())

    row = dict(leg=engine.LEG, name=engine.LABEL, status=engine.STATUS,
               code="023299", strategy="v14",
               start=str(px.index[0].date()), end=str(px.index[-1].date()),
               years=round(years, 2), bars=len(px),
               ann=round(m["ann"], 4), vol=round(m["vol"], 4),
               mdd=round(m["mdd"], 4), sharpe=round(m["sharpe"], 3),
               calmar=round(m["calmar"], 3), expo=round(float(hold.mean()), 4),
               acts=acts, acts_py=round(acts / years, 2),
               bh_ann=round(mb["ann"], 4), bh_mdd=round(mb["mdd"], 4),
               bh_sharpe=round(mb["sharpe"], 3),
               fee_side=engine.FEE_SIDE, cash_annual=engine.CASH_ANNUAL,
               note="2026-12-16 起 E2 成分由 V9 换成最新 V10（V9 目录删除）：(V12 八态 + V10 波动层)"
                    "等权，执行层 10pp 阈值。换 V10 前的研究出处 _beat_best_top3.md（2026-12-03）："
                    "E2 前二等权（V3+V12）★超越最佳，夏普 0.65→0.85、后段 0.32→0.43。")
    with io.open(JSONL, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    cut = px.index[int(len(px) * 0.60)]
    # 后段必须先把净值归 1 再算：直接切 nav 会让年化沿用起点之前累积的涨幅，后段夏普被系统性放大
    post = engine.perf(nav.loc[cut:] / float(nav.loc[cut:].iloc[0]))
    L = [
        "# v14 回测报告 · 中证A500", "",
        f"> 由 `strategies/vol_legs/v14_a500_e2_v12v9/backtest.py` 生成。**★ 研究超越项（最佳）**。", "",
        "## 规则", "",
        f"{engine.RULE_TXT}。", "",
        f"逐日权重来自原生引擎（`_top3_bridge.py`），t 日收盘决策 → T+1 收益；"
        f"统一单边 {engine.FEE_SIDE:.2%}、空仓 {engine.CASH_ANNUAL:.2%}；预热 {engine.WARMUP} 根。", "",
        "> 研究出处：`research/beat_best/_beat_best_top3.md`（2026-12-10 重跑，含执行层 10pp 阈值）。"
        "**★1 已由 V3 换成 V12**（`best_by_leg` §0：V12 0.90 > V3 0.88），同尺基线随之升到 "
        "**0.84 / 后段 0.47**；E2 前二等权（V3+V12）为 **0.87 / 后段 0.48**、年化 +8.87%、"
        "回撤 −14.02%、换手 32.1 次/年 —— 全样本 +0.03 过线，**后段只 +0.004、未达 +0.02 门槛，"
        "双闸门不再通过**（换序前基线是 V3 0.65，故当时判为超越项）。是否继续用 E2 待用户决定。", "",
        "> ⚠ **口径差异要看清**：本表 E2 夏普见上表，旧 E3 在本表口径下与之相差 0.01 量级且**方向相反**。"
        "原因是本回测**先在全样本算信号再截预热窗**，研究报告是**先截窗再算信号** —— "
        "选 E2 的依据是研究报告（九个候选同一把尺），不是本表。两者都落在噪声内，"
        "要改回去只需把 `engine.weight()` 的 `bridge.v2(px, LEG)` 加回并 `/3`。", "",
        "## 结果", "",
        "| 口径 | 年化 | 波动 | 最大回撤 | 夏普 | Calmar | 平均仓位 | 调仓/年 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| v14 择时 | {m['ann']:+.2%} | {m['vol']:.2%} | {m['mdd']:.2%} | "
        f"{m['sharpe']:.2f} | {m['calmar']:.2f} | {hold.mean():.0%} | {acts / years:.1f} |",
        f"| 买入持有 | {mb['ann']:+.2%} | {mb['vol']:.2%} | {mb['mdd']:.2%} | "
        f"{mb['sharpe']:.2f} | {mb['calmar']:.2f} | 100% | 0.0 |", "",
        f"样本 {px.index[0].date()} ~ {px.index[-1].date()}（{len(px)} 根 / {years:.1f} 年）；"
        f"后段（自 {cut.date()}）夏普 **{post['sharpe']:.2f}**。", "",
        "## 口径与边界", "",
        "- 单一标的策略，**不做跨腿配权**；与其他版本同尺比较时先看费率列。",
        "- 成本为研究口径单边 10bp，与该腿原生费率（如 A 类 60bp 往返 / 场内 16bp）不同，"
        "绝对数不可与 `best_by_leg.md` 直接对账。",
        "- 图中长期与近三年两张 PNG 由 `research/_plot_leg.py` 生成；"
        "近三年窗口仍用全样本算信号，只截末端并把净值归 1。",
        "", "> 机械规则输出，非投资建议。",
    ]
    with io.open(MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", MD)
    print("WROTE", JSONL)


if __name__ == "__main__":
    main()
