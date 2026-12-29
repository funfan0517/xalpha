#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 指定候选池（单因子前三 + 组合前三）的逐标的最佳策略与今日操作。

用户 2026-12-28 指定：跳过第 4 步因果复核，直接把以下 4 个候选代入第 5 步口径
（已按要求移除 RSI 单因子与 MACD+RSI[min]）：
  - 单因子：BOLL / MACD
  - 组合：
      1. MACD+BOLL[pow2]×MACD+RSI[min->gate2]@0.35  （03 Top1 / 双通过）
      2. MACD+BOLL[pow2]                           （03 Top5 / agg 族最优）

逐标的取全样本（各标的自身活跃区间）夏普最高者作为「最佳策略」；每个标的的
「今日操作」按该标的**各自末根有效交易日**的最新目标仓位相对前一根活跃日的变化判定
（动作阈值 |Δw| > `rule.THRESHOLD` = 1%）；陈旧标的（末根早于全局最新日）按其实有末根
计算并在产物中标注数据日期，避免把缺行情误读成清仓信号。

全部评估口径沿用 `_combo_common`（52 只标的、WARMUP=60、T+1 收盘成交、单边 5bp、
空仓货基 1.40%、365 日历日、夏普 rf=0）。逐标的最佳策略使用全样本夏普选优，
含样本内选择偏差，仅作上界参照，不是可执行的事前规则。

研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

产物（相对本文件）：_top3_daily.md · _top3_daily.json
用法：python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_top3_daily.py
"""
from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
_VERIFY = os.path.join(_RES, "04_causal_verify")
_OPT = os.path.join(_RES, "03_combo_opt")
for _p in (_HERE, _RES, _V23, _VERIFY, _OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import _causal_verify as CV  # noqa: E402
import rule as R  # noqa: E402

OUT_MD = os.path.join(_HERE, "_top3_daily.md")
OUT_JSON = os.path.join(_HERE, "_top3_daily.json")

SINGLES = ("BOLL", "MACD")
COMBO_SPECS = (
    (
        "MACD+BOLL[pow2]×MACD+RSI[min->gate2]@0.35",
        "组合·跨层集成",
        "03 Top1（训练段排序第一、全样本+OOS 双通过）",
    ),
    (
        "MACD+BOLL[pow2]",
        "组合·仓位聚合",
        "03 Top5（agg 族最优）",
    ),
)
ACTION_ORDER = {"买入": 0, "卖出": 1, "持有": 2, "空仓": 3}


def action_of(w, wp, thr=R.THRESHOLD):
    if w - wp > thr:
        return "买入"
    if wp - w > thr:
        return "卖出"
    return "持有" if w > thr else "空仓"


def main():
    panel = C.load_panel()
    codes = panel["codes"]
    names = panel["names"]
    bars = panel["bars"]
    base = panel["base"]
    asof = panel["dates"][-1]

    signals = {k: panel["sig"][k] for k in SINGLES}
    for label, _kind, _src in COMBO_SPECS:
        signals[label] = CV.build_from_label(label, panel)
    cands = list(SINGLES) + [x[0] for x in COMBO_SPECS]
    kind_of = {k: "单因子" for k in SINGLES}
    src_of = {k: "01/02 单指标（相对 BH §11 通过；本报告取 BOLL / MACD）" for k in SINGLES}
    for label, kind, src in COMBO_SPECS:
        kind_of[label] = kind
        src_of[label] = src

    # 候选全样本组合绩效（相对固定锚定 MACD 与买入持有）
    anchor_s = C.eval_signal(panel["sig"][R.ANCHOR], panel)
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    cand_stats = {}
    for lab in cands:
        s = C.eval_signal(signals[lab], panel)
        tag, dseg, dfull, dmdd = C.verdict(s, anchor_s)
        if lab == R.ANCHOR:
            tag = "基准"
        cand_stats[lab] = {
            "kind": kind_of[lab],
            "source": src_of[lab],
            "sharpe": s["sharpe"],
            "ann": s["ann"],
            "mdd": s["mdd"],
            "exposure": s["exposure"],
            "turnover": s["turnover"],
            "d_sharpe_vs_macd": dfull,
            "d_seg_vs_macd": dseg,
            "d_mdd_vs_macd": dmdd,
            "verdict_vs_macd": tag,
            "verdict_vs_bh": C.verdict(s, bh)[0],
        }

    # 逐标的独立回测（家族引擎口径），选全样本夏普最高者
    per_code = {lab: {} for lab in cands}
    for lab in cands:
        W = signals[lab]
        for j, code in enumerate(codes):
            ridx = np.where(panel["active"][:, j])[0]
            d0 = bars[code]["dates"]
            cl = base._arr(bars[code]["close"])
            m, _eq, _tr = base.backtest(cl, W[ridx, j], d0, code)
            per_code[lab][code] = {
                "sharpe": m["sharpe"],
                "ann": m["ann"],
                "dd": m["dd"],
                "exposure": m["exposure"],
                "n_trades": m["n"],
            }

    # 逐标的最佳策略与今日动作（按各自末根有效交易日，避免陈旧 bar 误判清仓）
    rows = []
    best_by_code = {}
    for j, code in enumerate(codes):
        best = max(cands, key=lambda lab: per_code[lab][code]["sharpe"])
        best_by_code[code] = best
        m = per_code[best][code]
        act_rows = np.where(panel["active"][:, j])[0]
        t = int(act_rows[-1])
        tp = int(act_rows[-2]) if len(act_rows) > 1 else t
        w = float(signals[best][t, j])
        wp = float(signals[best][tp, j])
        rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "best": best,
                "sharpe": m["sharpe"],
                "ann": m["ann"],
                "dd": m["dd"],
                "exposure": m["exposure"],
                "n_trades": m["n_trades"],
                "data_date": panel["dates"][t],
                "stale": panel["dates"][t] != asof,
                "weight": w,
                "prev_weight": wp,
                "action": action_of(w, wp),
            }
        )
    rows.sort(
        key=lambda x: (ACTION_ORDER[x["action"]], -x["weight"], x["code"])
    )

    win_count = Counter(r["best"] for r in rows)
    by_action = {a: [r for r in rows if r["action"] == a] for a in ACTION_ORDER}
    target_exposure = float(np.mean([r["weight"] for r in rows]))
    prev_exposure = float(np.mean([r["prev_weight"] for r in rows]))
    stale_rows = [r for r in rows if r["stale"]]

    def fmt_ops(items, show_prev=False):
        if not items:
            return "—"
        out = []
        for r in sorted(items, key=lambda x: (-x["weight"], x["code"])):
            tag = f"{r['code']} {r['name']}"
            if show_prev:
                tag += f"({r['prev_weight']:.2f}→{r['weight']:.2f}"
            else:
                tag += f"({r['weight']:.2f}"
            if r["stale"]:
                tag += f",数据{r['data_date']}"
            out.append(tag + ")")
        return "、".join(out)

    result = {
        "asof": asof,
        "anchor": R.ANCHOR,
        "threshold": R.THRESHOLD,
        "candidates": cands,
        "singles": list(SINGLES),
        "combos": [x[0] for x in COMBO_SPECS],
        "candidate_stats": cand_stats,
        "win_count": dict(win_count),
        "best_by_code": best_by_code,
        "summary": {
            "n_codes": len(codes),
            "target_exposure": target_exposure,
            "prev_exposure": prev_exposure,
            "n_buy": len(by_action["买入"]),
            "n_sell": len(by_action["卖出"]),
            "n_hold": len(by_action["持有"]),
            "n_empty": len(by_action["空仓"]),
            "stale_codes": [r["code"] for r in stale_rows],
        },
        "rows": rows,
    }
    C.dump_json(OUT_JSON, result)

    L = [
        f"# V23 · 指定 {len(cands)} 候选池：逐标的最佳策略与今日操作",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_top3_daily.py` · "
        f"全局最新交易日 **{asof}** · {len(codes)} 只标的（与 `v20_vol_layer` 池一致）",
        "> 用户指定：跳过第 4 步，单因子取 BOLL / MACD，组合取 03 表第 1 / 5 行"
        "（已按要求移除 RSI 单因子与 MACD+RSI[min]）；"
        "逐标的按全样本夏普选最佳策略，并按各自末根有效交易日信号给今日操作。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；"
        "逐标的最佳策略含样本内选择偏差，仅作上界参照；模拟结果，非投资建议。",
        "",
        "## 0. 候选池与全样本组合绩效（相对固定锚定 MACD）",
        "",
        C.md_table(
            ["候选", "类型", "来源", "组合夏普", "年化", "最大回撤", "暴露", "ΔSharpe", "§11"],
            [
                [
                    lab,
                    cand_stats[lab]["kind"],
                    cand_stats[lab]["source"],
                    f"{cand_stats[lab]['sharpe']:+.3f}",
                    C.pct(cand_stats[lab]["ann"], 1, True),
                    C.pct(cand_stats[lab]["mdd"]),
                    f"{cand_stats[lab]['exposure']:.1%}",
                    f"{cand_stats[lab]['d_sharpe_vs_macd']:+.3f}",
                    cand_stats[lab]["verdict_vs_macd"],
                ]
                for lab in cands
            ],
        ),
        "",
        f"> 固定锚定 MACD 夏普 {anchor_s['sharpe']:+.3f}、买入持有 {bh['sharpe']:+.3f}；"
        "组合候选在 03 步的双通过状态仅作参考，本报告按用户指令直接进入第 5 步、不再过第 4 步复核。",
        "",
        "## 1. 逐标的最佳策略分布",
        "",
        C.md_table(
            ["最佳策略", "类型", "胜出标的数", "占比"],
            [
                [
                    lab,
                    kind_of[lab],
                    win_count.get(lab, 0),
                    f"{win_count.get(lab, 0) / len(codes):.0%}",
                ]
                for lab in sorted(cands, key=lambda k: (-win_count.get(k, 0), k))
            ],
        ),
        "",
        "## 2. 今日操作汇总（逐标的最佳策略口径）",
        "",
        f"- 全局最新交易日 **{asof}**；逐标按各自末根有效交易日信号计算"
        f"（陈旧标的 {len(stale_rows)}/{len(codes)} 只，已在括号内标注数据日期）。",
        f"- 目标仓位均值 **{target_exposure:.1%}**（前一根活跃日均值 {prev_exposure:.1%}）；"
        f"买入 {len(by_action['买入'])} 只、卖出 {len(by_action['卖出'])} 只、"
        f"持有 {len(by_action['持有'])} 只、空仓 {len(by_action['空仓'])} 只。",
        f"- **买入**：{fmt_ops(by_action['买入'])}",
        f"- **卖出**：{fmt_ops(by_action['卖出'], show_prev=True)}",
        f"- **持有**：{fmt_ops(by_action['持有'])}",
        f"- **空仓**：{fmt_ops(by_action['空仓'])}",
        "",
        "> 动作阈值 |Δw| > 1%；买入/卖出为前一根活跃日 → 各自末根有效交易日的目标仓位变化；"
        "陈旧标的（如海外指数/缺失最新 bar）按其最后有效信号处理，不代表当日真实成交价。",
        "",
        "## 3. 逐标的最佳策略与今日操作明细",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "最佳策略",
                "最佳夏普",
                "数据日期",
                "前日仓位",
                "今日仓位",
                "今日动作",
            ],
            [
                [
                    r["code"],
                    r["name"],
                    r["best"],
                    f"{r['sharpe']:+.2f}",
                    r["data_date"] + (" ⚠" if r["stale"] else ""),
                    f"{r['prev_weight']:.2f}",
                    f"{r['weight']:.2f}",
                    r["action"],
                ]
                for r in rows
            ],
        ),
        "",
        "## 4. 口径与限制",
        "",
        "- 逐标的最佳策略 = 该标的在 "
        f"{len(cands)} 个候选中**全样本逐标的夏普最高**者，存在样本内选择偏差，"
        "不是事前可执行规则；组合层面仍应按固定规则执行。",
        "- 2 个组合候选来自 03 步搜索表（第 1 / 5 行），本次按要求跳过第 4 步复核；"
        "二者在 03 步均为全样本 §11 路径 A 通过，但未经置换 / 随机基线 / 逐年滚动 / 成本复核。",
        "- 标的池 52 只（第三类 31 只行业 ETF + 第一/二类 21 条真实指数），"
        "真实指数无成交量、VOL 信号恒为 0；面板 T 日收盘出信号、T+1 日收盘成交。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print("asof", asof, "候选", len(cands))
    print("最佳策略分布:", dict(win_count))
    print(
        f"今日: 仓位均值 {target_exposure:.1%} 买入{len(by_action['买入'])} "
        f"卖出{len(by_action['卖出'])} 持有{len(by_action['持有'])} 空仓{len(by_action['空仓'])}"
    )


if __name__ == "__main__":
    main()
