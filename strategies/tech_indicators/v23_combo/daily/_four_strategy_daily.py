#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 双口径每日操作对照（V23 主候选 / 逐标的最优策略）。

按用户要求，在同一面板（52 只标的 = 第三类 31 只行业主题 ETF + 第一/二类 21 条
真实指数，与 `v20_vol_layer` 标的池一致，家族统一口径）上只输出两个口径：
  1. MA+MACD[pow2]×MA+RSI[min->xs5]@0.65 — V23 主候选（连续 0~1）
  2. 逐标的最优策略                     — 与 `_v23_daily_signal.md` 的「逐标的适配」同候选集
     （6 单指标 + V23 主候选 + 第 4 步通过复核的核心等权集成），各标的取全样本夏普最高者；
     **含样本内选择偏差，仅作上界参考**，不是可执行的事前规则。

买入 / 持有 / 卖出列表均按目标仓位降序排列，并带上 ETF 名称与仓位数值。
动作口径：目标仓位相对前一交易日 Δw > THRESHOLD 为买入，Δw < −THRESHOLD 为卖出，
其余为持有（w>0「持有」/ w=0「空仓」）；信号 T 日收盘出、T+1 日收盘成交。

研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。

产物（相对本文件）：_four_strategy_daily.md · _four_strategy_daily.json
用法：python strategies/tech_indicators/v23_combo/daily/_four_strategy_daily.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_V23 = os.path.dirname(_HERE)
_RES = os.path.join(_V23, "research")
_VERIFY = os.path.join(_RES, "04_causal_verify")
for _p in (_HERE, _RES, _V23, _VERIFY):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import _causal_verify as CV  # noqa: E402
import rule as R  # noqa: E402

OUT_MD = os.path.join(_HERE, "_four_strategy_daily.md")
OUT_JSON = os.path.join(_HERE, "_four_strategy_daily.json")
DAILY_OPT_JSON = os.path.join(_RES, "05_daily_exec_opt", "_daily_exec_opt.json")
VERIFY_JSON = os.path.join(_VERIFY, "_causal_verify.json")
THR = R.THRESHOLD
STRATS = (
    ("V23", "V23 主候选 · MA+MACD[pow2]×MA+RSI[min->xs5]@0.65"),
    ("BEST", "逐标的最优策略（候选集见 best_pool·含样本内偏差）"),
)


def action(w, wp):
    if w - wp > THR:
        return "买入"
    if wp - w > THR:
        return "卖出"
    return "持有" if w > THR else "空仓"


def op_list(rows, k, act):
    """按目标仓位降序返回 [{code, name, weight, prev_weight}]，供汇总与明细共用。"""
    sel = [r for r in rows if r["s"][k]["act"] == act]
    sel.sort(key=lambda r: (-r["s"][k]["w"], r["code"]))
    return [
        {
            "code": r["code"],
            "name": r["name"],
            "weight": r["s"][k]["w"],
            "prev_weight": r["s"][k]["wp"],
        }
        for r in sel
    ]


def op_text(items, show_prev=False):
    if show_prev:
        return (
            "、".join(
                f"{x['code']} {x['name']}({x['prev_weight']:.2f}→{x['weight']:.2f})"
                for x in items
            )
            or "—"
        )
    return "、".join(f"{x['code']} {x['name']}({x['weight']:.2f})" for x in items) or "—"


def main():
    panel = C.load_panel()
    names = panel["names"]
    codes = panel["codes"]
    W = {"V23": R.signal_panel(panel)}

    # 逐标的最优策略：与 _v23_daily_signal.md 的「逐标的适配」严格同候选集
    verify = json.load(open(VERIFY_JSON, encoding="utf-8"))
    pool_sig = {k: panel["sig"][k] for k in C.KEYS}
    pool_sig["V23_primary"] = W["V23"]
    cores = verify.get("cores") or []
    if cores:
        pool_sig["V23_eq"] = np.mean(
            [CV.build_from_label(lab, panel) for lab in cores], axis=0
        )
    lk = panel["bars"]
    best_name, best_sharpe = {}, {}
    best_w = np.zeros_like(W["V23"])
    for j, code in enumerate(codes):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = lk[code]["dates"]
        cl = panel["base"]._arr(lk[code]["close"])
        sh = {
            k: panel["base"].backtest(cl, sig[ridx, j], d0, code)[0]["sharpe"]
            for k, sig in pool_sig.items()
        }
        kbest = max(sh, key=sh.get)
        best_name[code] = kbest
        best_sharpe[code] = sh[kbest]
        best_w[:, j] = pool_sig[kbest][:, j]
    if os.path.exists(DAILY_OPT_JSON):
        prev_best = json.load(open(DAILY_OPT_JSON, encoding="utf-8"))["per_code_best"]
        if prev_best != best_name:
            raise AssertionError("逐标的适配与 _daily_exec_opt.json 不一致")
    W["BEST"] = best_w

    anchor = C.eval_signal(panel["sig"][R.ANCHOR], panel)
    stats = {k: C.eval_signal(w, panel) for k, w in W.items()}

    date, prev_date = panel["dates"][-1], panel["dates"][-2]
    rows = []
    for j, code in enumerate(codes):
        cells = {}
        for k, _lab in STRATS:
            w, wp = float(W[k][-1, j]), float(W[k][-2, j])
            cells[k] = {"w": w, "wp": wp, "act": action(w, wp)}
        rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "single": {s: float(panel["sig"][s][-1, j]) for s in C.KEYS},
                "best_strategy": best_name[code],
                "best_sharpe": best_sharpe[code],
                "s": cells,
            }
        )
    # 明细表按两口径最大仓位降序（有仓位的在前），空仓按代码升序
    rows.sort(key=lambda r: (-max(r["s"][k]["w"] for k, _l in STRATS), r["code"]))

    summary = {}
    for k, lab in STRATS:
        buys, sells, holds = (op_list(rows, k, a) for a in ("买入", "卖出", "持有"))
        empty = [r["code"] for r in rows if r["s"][k]["act"] == "空仓"]
        summary[k] = {
            "label": lab,
            "date": date,
            "prev_date": prev_date,
            "target_exposure": float(np.mean([r["s"][k]["w"] for r in rows])),
            "prev_exposure": float(np.mean([r["s"][k]["wp"] for r in rows])),
            "buys": buys,
            "sells": sells,
            "holds": holds,
            "empty": empty,
            "buys_txt": op_text(buys),
            "sells_txt": op_text(sells, show_prev=True),
            "holds_txt": op_text(holds),
            "sharpe": stats[k]["sharpe"],
            "mdd": stats[k]["mdd"],
            "full_exposure": stats[k]["exposure"],
            "verdict_vs_macd": C.verdict(stats[k], anchor)[0],
        }
    stale = [codes[j] for j in range(panel["C"]) if not panel["active"][-1, j]]
    out = {
        "date": date,
        "prev_date": prev_date,
        "n_codes": len(codes),
        "stale_codes": stale,
        "threshold": THR,
        "exec_lag": panel["lag"],
        "best_pool": list(pool_sig),
        "strats": summary,
        "rows": rows,
    }
    C.dump_json(OUT_JSON, out)

    L = [
        "# V23 · 双口径每日操作（V23 主候选 / 逐标的最优策略）",
        "",
        f"> 行情截至 **{date}**（对比前一日 {prev_date}）· {len(codes)} 只标的"
        f"（第三类 {len(panel['etf_codes'])} 只行业 ETF + 第一/二类 "
        f"{len(panel['index_codes'])} 条真实指数，与 `v20_vol_layer` 标的池一致）· "
        f"T 日收盘出信号、**T+1 日收盘成交** · 动作阈值 |Δw|>{THR:.2f}",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 1. 操作汇总（买入 / 持有按目标仓位降序，带名称）",
        "",
        C.md_table(
            [
                "策略",
                "今日目标仓位",
                "前日仓位",
                "买入（降序）",
                "卖出（降序）",
                "持有（降序）",
                "空仓",
                "全样本夏普",
                "全样本暴露",
                "相对" + R.ANCHOR + " §11",
            ],
            [
                [
                    lab,
                    f"{summary[k]['target_exposure']:.1%}",
                    f"{summary[k]['prev_exposure']:.1%}",
                    summary[k]["buys_txt"],
                    summary[k]["sells_txt"],
                    summary[k]["holds_txt"],
                    f"{len(summary[k]['empty'])} 只",
                    f"{summary[k]['sharpe']:+.3f}",
                    f"{summary[k]['full_exposure']:.1%}",
                    summary[k]["verdict_vs_macd"],
                ]
                for k, lab in STRATS
            ],
        ),
        "",
        f"> 目标仓位 = {len(codes)} 只标的目标仓位均值（等权日再平衡下即投入资金占比）；"
        "括号内为单只标的的目标仓位（卖出列示 `前日→今日`），V23 主候选为连续仓位。",
        (
            f"> ⚠ 行情新鲜度：{len(stale)}/{len(codes)} 只标的末根仍停留在 {panel['dates'][-2]}，"
            f"当日横截面比较含陈旧 bar（{'、'.join(stale)}）。"
            if stale
            else f"> 行情新鲜度：{len(codes)}/{len(codes)} 只标的均更新至当日。"
        ),
        f"> ⚠ 「逐标的最优策略」= 每只标的在 6 单指标 + V23 主候选"
        + (f" + 核心等权集成（{len(cores)} 个核心）" if cores else "")
        + f"（共 {len(pool_sig)} 个）中"
        "按**全样本夏普**选出的最高者，与 `_v23_daily_signal.md` 的「逐标的适配」列一致；"
        "该方法使用事后信息，仅作各标的潜在上限参考，**不具备事前可执行性**，"
        "实盘按此操作会有明显样本内选择偏差。",
        "",
        "## 2. 逐标的仓位与动作明细（按两口径最大仓位降序）",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "MA",
                "VOL",
                "MACD",
                "KDJ",
                "BOLL",
                "RSI",
                "V23仓",
                "V23动作",
                "最优仓",
                "最优动作",
                "逐标的最优策略",
            ],
            [
                [r["code"], r["name"]]
                + [f"{r['single'][s]:.0f}" for s in C.KEYS]
                + [
                    f"{r['s']['V23']['w']:.2f}",
                    r["s"]["V23"]["act"],
                    f"{r['s']['BEST']['w']:.2f}",
                    r["s"]["BEST"]["act"],
                    r["best_strategy"],
                ]
                for r in rows
            ],
        ),
        "",
        "## 3. 规则速查",
        "",
        "- **V23 主候选**：0.35×`((MA+MACD)/2)²` + "
        "0.65×「MA 与 RSI 同时看多者按 20 日动量前 5 只各 100%」。",
        "- **逐标的最优策略**：按 `_v23_daily_signal.md` 的「逐标的适配」逐票套用对应策略的 "
        "当日目标仓位；仅作事后上限参照，非可执行规则。",
        "",
        "> 机械规则输出，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    for k, _lab in STRATS:
        s = summary[k]
        print(
            f"{k:6s} 仓位 {s['target_exposure']:.1%} (前 {s['prev_exposure']:.1%}) "
            f"买 {s['buys_txt']} 卖 {s['sells_txt']} 持有 {s['holds_txt']}"
        )


if __name__ == "__main__":
    main()
