#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""变种 23 · 默认执行口径 `MACD+BOLL[pow2]` 的全池回测（非生产策略）。

规则本体与参数在 `rule.py`（默认口径 `MACD+BOLL[pow2]` = `((MACD信号+BOLL信号)/2)²`，
用户 2026-12-29 决定，全池 52 只统一套用）；与 `research/05_daily_exec_opt/daily/_default_daily.py` 同源。
评估口径与家族完全一致（`_cost.py` / `backtest.py`）：
0~1 仓位、T 日收盘出信号 T+1 日收盘成交、单边 5bp、空仓货基 1.40%、365 日历日、夏普 rf=0。

产物（相对本文件）：
  research/05_daily_exec_opt/backtest/_v23_report.md · research/05_daily_exec_opt/backtest/_v23_results.jsonl

研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），模拟结果，非投资建议。

用法：python strategies/tech_indicators/v23_combo/backtest.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.join(_HERE, "research")
for _p in (_HERE, _RES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import rule as R  # noqa: E402


def main():
    panel = C.load_panel()
    anchor = R.ANCHOR
    W = R.signal_panel(panel)
    port = C.eval_signal(W, panel)
    anch = C.eval_signal(panel["sig"][anchor], panel)
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    tag, _dseg, dfull, dmdd = C.verdict(port, anch)

    lk = panel["bars"]
    rows = []
    for j, code in enumerate(panel["codes"]):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = lk[code]["dates"]
        cl = panel["base"]._arr(lk[code]["close"])
        m, _eq, _tr = panel["base"].backtest(cl, W[ridx, j], d0, code)
        am, _aeq, _atr = panel["base"].backtest(
            cl, panel["sig"][anchor][ridx, j], d0, code
        )
        bm, _beq = panel["base"].backtest_bh(cl, d0, code)
        rows.append(
            {
                "code": code,
                "ann": m["ann"],
                "dd": m["dd"],
                "sharpe": m["sharpe"],
                "exposure": m["exposure"],
                "n_trades": m["n"],
                "anchor_sharpe": am["sharpe"],
                "bh_sharpe": bm["sharpe"],
                "d_sharpe": m["sharpe"] - am["sharpe"],
            }
        )
    outdir = os.path.join(_RES, "05_daily_exec_opt", "backtest")
    os.makedirs(outdir, exist_ok=True)
    opt_p = os.path.join(_RES, "03_combo_opt", "_combo_opt.json")
    opt = json.load(open(opt_p, encoding="utf-8")) if os.path.exists(opt_p) else None
    ver_p = os.path.join(_RES, "04_causal_verify", "_causal_verify.json")
    ver = json.load(open(ver_p, encoding="utf-8")) if os.path.exists(ver_p) else None
    jpath = os.path.join(outdir, "_v23_results.jsonl")
    with open(jpath, "w", encoding="utf-8") as f:
        for x in rows:
            f.write(
                json.dumps(
                    {
                        k: (round(v, 6) if isinstance(v, float) else v)
                        for k, v in x.items()
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    L = [
        f"# V23 · 默认执行口径 `{R.DEFAULT_STRATEGY}` · 全池回测",
        "",
        f"> 数据截至 **{panel['dates'][-1]}** · {len(rows)} 只标的"
        f"（第三类 {len(panel['etf_codes'])} 只行业主题 ETF + 第一/二类 "
        f"{len(panel['index_codes'])} 条真实指数，与 `v20_vol_layer` 标的池一致）· "
        "WARMUP=60 · T+1 日收盘成交 · 单边 5bp + 空仓货基 1.40% · 365 日历日 · 夏普 rf=0",
        "> ⚠ 研究产物，`daily.enabled=false`，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；"
        "模拟结果，非投资建议。",
        "",
        "## 1. 默认执行口径规则（`rule.py`）",
        "",
        f"`{R.DEFAULT_STRATEGY}` = `(({'信号 + '.join(R.DEFAULT_KEYS)}信号) / 2)²`："
        "MACD 与 BOLL 同时看多时按两信号均值平方给出 0~1 连续仓位"
        "（用户 2026-12-29 决定，全池 52 只标的统一套用，与 `research/05_daily_exec_opt/daily/_default_daily.py` 同源）；"
        "历史研究主候选 `MA+MACD[pow2]×MA+RSI[min->xs5]@0.65` 仅保留在 "
        "`rule.py::research_primary_panel` 供旧研究产物复现。",
        "",
        f"## 2. 全池等权组合绩效（§11 相对固定锚定 {anchor}）",
        "",
        C.md_table(
            [
                "口径",
                "夏普",
                "前/中/后段",
                "年化",
                "最大回撤",
                "暴露",
                "日换手",
                "ΔSharpe",
                "MDD差",
                "择时差",
                "§11",
            ],
            [
                [
                    f"V23 默认口径·{R.DEFAULT_STRATEGY}",
                    f"{port['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in port["seg"]),
                    C.pct(port["ann"], 1, True),
                    C.pct(port["mdd"]),
                    f"{port['exposure']:.1%}",
                    f"{port['turnover']:.1%}",
                    f"{dfull:+.3f}",
                    f"{dmdd * 100:+.1f}pp",
                    f"{dfull - (port['const_sharpe'] - anch['const_sharpe']):+.3f}",
                    tag,
                ],
                [
                    f"锚定 {anchor}",
                    f"{anch['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in anch["seg"]),
                    C.pct(anch["ann"], 1, True),
                    C.pct(anch["mdd"]),
                    f"{anch['exposure']:.1%}",
                    f"{anch['turnover']:.1%}",
                    "—",
                    "—",
                    "—",
                    "基准",
                ],
                [
                    "买入持有",
                    f"{bh['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in bh["seg"]),
                    C.pct(bh["ann"], 1, True),
                    C.pct(bh["mdd"]),
                    "100%",
                    "—",
                    "—",
                    "—",
                    "—",
                    "—",
                ],
            ],
        ),
        "",
        "## 3. 逐标的表现（中位数与胜率）",
        "",
        f"- 逐标的夏普中位 {np.median([x['sharpe'] for x in rows]):+.2f}；"
        f"跑赢锚定 {sum(x['sharpe'] > x['anchor_sharpe'] for x in rows)}/{len(rows)} 只；"
        f"逐标的明细见 `_v23_results.jsonl`。",
        "",
        C.md_table(
            ["代码", "夏普", "锚定夏普", "年化", "回撤", "暴露", "交易数"],
            [
                [
                    x["code"],
                    f"{x['sharpe']:+.2f}",
                    f"{x['anchor_sharpe']:+.2f}",
                    C.pct(x["ann"], 1, True),
                    C.pct(x["dd"]),
                    f"{x['exposure']:.0%}",
                    x["n_trades"],
                ]
                for x in rows
            ],
        ),
        "",
        "## 4. 研究定位",
        "",
        f"- 默认口径 `{R.DEFAULT_STRATEGY}` 相对固定锚定 `{anchor}` 的 §11 判定："
        f"**{tag}**（ΔSharpe {dfull:+.3f}、三段差 "
        + "/".join(f"{x:+.2f}" for x in C.verdict(port, anch)[1])
        + f"、MDD 差 {dmdd * 100:+.1f}pp、平均暴露 {port['exposure']:.1%}），"
        "为 2026-12-29 用户指定的 V23 默认执行口径；按用户指令跳过第 4 步因果复核，"
        "仍为研究候选，**不构成生产切换依据**。",
        (
            f"- 现行选型口径（2026-12-28 修订）：锚定事前固定为 `{anchor}`（不按全样本夏普改选）；"
            f"第 3 步 {opt['total_configs']} 个配置在前 70% 训练段排序（先过滤暴露 ≥20%）、"
            "后 30% 仅作 OOS 验收，全样本 §11 + OOS §11 双通过 "
            f"{opt['multiplicity'].get('n_accepted', 0)} 个；第 4 步复核 "
            f"{len((ver or {}).get('cores', []))} 个核心"
            "（见 `research/03_combo_opt/_combo_opt.md`、`research/04_causal_verify/_causal_verify.md`）。"
            if opt
            else "- 第 3 步产物尚未生成（先跑 `research/03_combo_opt/_combo_opt.py`）。"
        ),
        "- 旧 31 只 ETF 池下的历史证据（置换 p=0.134 / 邻域 xs5 尖峰 / 10bp 不通过等）见 "
        "`research/_lessons.md`。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    rpt = os.path.join(outdir, "_v23_report.md")
    with open(rpt, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("报告:", rpt)
    print("明细:", jpath)
    print("V23", R.DEFAULT_STRATEGY, f"{port['sharpe']:+.3f}", "§11", tag, "vs锚定", f"{dfull:+.3f}")


if __name__ == "__main__":
    main()
