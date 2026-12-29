#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 流程第 2 步：六条单指标策略全景表（逐标的中位数 + 组合 + 年度分解）。

参照 `strategies/dividend/v14_combo/research/02_per_factor_table/` 的定位：
把各单策略在同一口径下的表现、相关性、择时增量与年度稳定性摊开，作为第 3 步
组合搜索的候选池与对照基线；口径沿用steps 01 冻结件，不重新选型、不改 rule.py。

输出：
  - 逐标的ield中位数（年化/回撤/夏普/曝光/跑赢 BH/回撤更小/交易数）；
  - 全池等权组合绩效、§11 路径 A/B（相对 BH 与相对锚定，锚定取 01 冻结件的事前固定锚定
    MACD，不随全样本夏普改选）、择时差；
  - 年度分解（组合相对 BH 的年度超额与夏普差）；
  - 成本敏感性（单边 0 / 5 / 10bp，验证组合排序不是成本口径的产物）。

产物（相对本文件）：_single_table.md · _single_table.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/tech_indicators/v23_combo/research/02_single_table/_single_table.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
for _p in (_HERE, _RES, _V23):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402

OUT_MD = os.path.join(_HERE, "_single_table.md")
OUT_JSON = os.path.join(_HERE, "_single_table.json")
GATE_FILE = os.path.join(_RES, "01_signal_gate", "_signal_gate.json")
FEE_GRID = (0.0, 0.0005, 0.0010)


def load_ind_lk(panel):
    return panel["ind"], panel["bars"]


def yearly_breakdown(panel, port_ret, exposure):
    """按自然年分解组合与 BH 的年化/夏普差（仅统计预热后完整区间）。"""
    dates = pd.DatetimeIndex(panel["idx"][panel["W"] + 1 :])
    ret = np.asarray(port_ret)
    bh = panel["bh_ret"][panel["W"] + 1 :]
    years = sorted(set(dates.year))
    out = []
    for y in years:
        m = dates.year == y
        if m.sum() < 30:
            continue
        eq = np.cumprod(1.0 + ret[m])
        beq = np.cumprod(1.0 + bh[m])
        p = panel["cost"].perf(eq, dates=list(dates[m]))
        b = panel["cost"].perf(beq, dates=list(dates[m]))
        out.append(
            {
                "year": int(y),
                "n": int(m.sum()),
                "sharpe": p["sharpe"],
                "bh_sharpe": b["sharpe"],
                "d_sharpe": p["sharpe"] - b["sharpe"],
                "ann": p["ann"],
                "bh_ann": b["ann"],
                "excess": p["ann"] - b["ann"],
            }
        )
    return out


def fee_sensitivity(panel, key, fee):
    """改动单边成本重算组合净值（仅影响换手费，不改信号与择时）。"""
    p = dict(panel)
    p["fee"] = fee
    sig = panel["sig"][key]
    Wr, We = C._lag_positions(sig, p)
    step = np.where(
        p["prev_active"],
        Wr * p["ret"]
        + (1.0 - Wr) * p["cash"]
        - np.abs(Wr - np.vstack([np.zeros((1, p["C"])), Wr[:-1]])) * fee,
        0.0,
    )
    port_ret = np.nansum(np.where(p["prev_active"], step, 0.0), axis=1) / p["C"]
    cnt = p["active"].sum(axis=1)
    exposure = float(
        np.divide(np.where(p["active"], We, 0.0).sum(axis=1), np.maximum(cnt, 1))[
            cnt > 0
        ].mean()
    )
    return C.eval_returns(port_ret, exposure, panel=p)


def main():
    panel = C.load_panel()
    gate = (
        dict(json.load(open(GATE_FILE, encoding="utf-8")))
        if os.path.exists(GATE_FILE)
        else {}
    )
    anchor = gate.get("frozen", {}).get("anchor", "MACD")
    base = panel["base"]
    _, lk = load_ind_lk(panel)
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)

    rows, ports, yearly, fee_res = {}, {}, {}, {}
    active_rows = [np.where(panel["active"][:, j])[0] for j in range(panel["C"])]
    for k in C.KEYS:
        # 逐标的独立回测（家族引擎口径，与 backtest/<key>_results.jsonl 一致）
        per = []
        for j, code in enumerate(panel["codes"]):
            ridx = active_rows[j]
            d0 = lk[code]["dates"]
            if len(d0) <= panel["W"] + 2:
                continue
            cl = base._arr(lk[code]["close"])
            m, _eq, _tr = base.backtest(cl, panel["sig"][k][ridx, j], d0, code)
            bh_m, _ = base.backtest_bh(cl, d0, code)
            per.append(
                {
                    "code": code,
                    "ann": m["ann"],
                    "dd": m["dd"],
                    "sharpe": m["sharpe"],
                    "exposure": m["exposure"],
                    "n_trades": m["n"],
                    "win_rate": m["win_rate"],
                    "bh_ann": bh_m["ann"],
                    "bh_dd": bh_m["dd"],
                }
            )
        med = lambda name: float(np.median([x[name] for x in per]))
        rows[k] = {
            "n_funds": len(per),
            "ann": med("ann"),
            "dd": med("dd"),
            "sharpe": med("sharpe"),
            "exposure": med("exposure"),
            "n_trades": med("n_trades"),
            "beat_ret": float(np.mean([x["ann"] > x["bh_ann"] for x in per])),
            "beat_dd": float(np.mean([abs(x["dd"]) < abs(x["bh_dd"]) for x in per])),
            "win_rate": float(np.mean([x["win_rate"] for x in per])),
        }
        s = C.eval_signal(panel["sig"][k], panel)
        ports[k] = s
        yearly[k] = yearly_breakdown(panel, s["ret"], s["exposure"])
        fee_res[k] = {
            f"{fee * 1e4:.0f}bp": fee_sensitivity(panel, k, fee)["sharpe"]
            for fee in FEE_GRID
        }
    ports["BH"] = bh

    result = {
        "anchor": anchor,
        "frozen": gate.get("frozen", {}),
        "per_code_median": rows,
        "portfolio": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("eq", "dates", "ret")}
            for k, v in ports.items()
        },
        "verdict_vs_bh": {k: C.verdict(ports[k], bh) for k in C.KEYS},
        "verdict_vs_anchor": {k: C.verdict(ports[k], ports[anchor]) for k in C.KEYS},
        "yearly": yearly,
        "fee_sensitivity": fee_res,
    }
    C.dump_json(OUT_JSON, result)

    # §11 相对锚定的判定（锚定自身记「基准」）
    v_anchor = {
        k: ("基准" if k == anchor else C.verdict(ports[k], ports[anchor])[0])
        for k in C.KEYS
    }
    L = [
        "# V23 · 流程第 2 步：六单指标策略全景表",
        "",
        "> 脚本 `strategies/tech_indicators/v23_combo/research/02_single_table/_single_table.py` · "
        f"口径完全沿用第 1 步冻结件（{len(panel['codes'])} 只标的 = 第三类 "
        f"{len(panel['etf_codes'])} 只行业 ETF + 第一/二类 {len(panel['index_codes'])} 条真实指数，"
        "WARMUP=60、T+1 收盘、单边 5bp、货基 1.40%、365 日）。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 1. 全池逐标的中位数（与家族 `backtest/_*_results.jsonl` 同口径）",
        "",
        C.md_table(
            [
                "策略",
                "标的数",
                "中位年化",
                "中位回撤",
                "中位夏普",
                "中位曝光",
                "中位交易数",
                "跑赢BH",
                "回撤更小",
                "胜率",
            ],
            [
                [
                    k,
                    rows[k]["n_funds"],
                    C.pct(rows[k]["ann"], 1, True),
                    C.pct(rows[k]["dd"]),
                    f"{rows[k]['sharpe']:+.2f}",
                    f"{rows[k]['exposure']:.0%}",
                    f"{rows[k]['n_trades']:.0f}",
                    f"{rows[k]['beat_ret']:.0%}",
                    f"{rows[k]['beat_dd']:.0%}",
                    f"{rows[k]['win_rate']:.1%}",
                ]
                for k in C.KEYS
            ],
        ),
        "",
        "## 2. 全池等权组合 · §11 检验（相对 BH 与相对锚定）",
        "",
        C.md_table(
            [
                "策略",
                "组合夏普",
                "前/中/后段夏普",
                "年化",
                "最大回撤",
                "暴露",
                "日换手",
                "择时差",
                "相对BH §11",
                "相对锚定 §11",
            ],
            [
                [
                    k + (" ★锚定" if k == anchor else ""),
                    f"{ports[k]['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in ports[k]["seg"]),
                    C.pct(ports[k]["ann"], 1, True),
                    C.pct(ports[k]["mdd"]),
                    f"{ports[k]['exposure']:.1%}",
                    f"{ports[k]['turnover']:.1%}",
                    f"{C.verdict(ports[k], bh)[2] - (ports[k]['const_sharpe'] - bh['sharpe']):+.3f}",
                    C.verdict(ports[k], bh)[0],
                    v_anchor[k],
                ]
                for k in C.KEYS
            ]
            + [
                [
                    "BH",
                    f"{bh['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in bh["seg"]),
                    C.pct(bh["ann"], 1, True),
                    C.pct(bh["mdd"]),
                    "100%",
                    "—",
                    "—",
                    "基准",
                    "—",
                ]
            ],
        ),
        "",
        "## 3. 年度分解（组合相对 BH 的年度夏普差 / 年化超额）",
        "",
        C.md_table(
            ["年份"] + [k + ("★" if k == anchor else "") for k in C.KEYS],
            [
                [str(y)]
                + [
                    f"{next(x['d_sharpe'] for x in yearly[k] if x['year'] == y):+.2f} / "
                    f"{next(x['excess'] for x in yearly[k] if x['year'] == y) * 100:+.1f}pp"
                    for k in C.KEYS
                ]
                for y in sorted({x["year"] for x in yearly[anchor]})
            ],
        ),
        "",
        "## 4. 成本敏感性（单边 0 / 5 / 10bp，组合夏普）",
        "",
        C.md_table(
            ["策略", "0bp", "5bp（默认）", "10bp", "5→10bp 衰减"],
            [
                [k]
                + [f"{fee_res[k][f'{f:.0f}bp']:+.3f}" for f in (0.0, 0.0005, 0.001)]
                + [f"{fee_res[k]['10bp'] - fee_res[k]['5bp']:+.3f}"]
                for k in C.KEYS
            ],
        ),
        "",
        "## 5. 候选池定位（供第 3 步组合搜索）",
        "",
        f"- 锚定 = **{anchor}**（01 冻结的事前固定锚定，不随全样本夏普改选；"
        f"夏普 {ports[anchor]['sharpe']:+.3f}、暴露 "
        f"{ports[anchor]['exposure']:.1%}、择时差 "
        f"{C.verdict(ports[anchor], bh)[2] - (ports[anchor]['const_sharpe'] - bh['sharpe']):+.3f}）。",
        "- 六条单指标全部入池（包括相对 BH 未过 §11 的 VOL / KDJ）：它们与趋势类信号相关较低，"
        "可能在组合层提供增量；是否入选由第 3 步训练段排序 + 后 30% 样本外验收 + 全样本 §11 决定。",
        "- 信号相关矩阵见 `01_signal_gate/_signal_gate.md` §2；本步不淘汰任何单指标，"
        "保留 C(6,2)+...+C(6,6)=57 个非空子集的全量搜索空间。",
        "",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    for k in C.KEYS:
        print(
            f"  {k:5s} 组合 {ports[k]['sharpe']:+.3f} 逐标的夏普 {rows[k]['sharpe']:+.2f} "
            f"相对锚定 {v_anchor[k]}"
        )


if __name__ == "__main__":
    main()
