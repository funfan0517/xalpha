#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 5 步（跳过第 4 步因果复核）：
基于第 3 步选出的 6 个策略，重新研究每日执行口径（默认执行策略 / 逐标的最优执行策略）与每日操作。

6 个策略（冻结，见 `../03_combo_opt/_combo_opt.md` §3）：
  单因子前三：BOLL · MACD（锚定） · RSI
  组合前三  ：VOL+MACD+BOLL+RSI[vote:3]（03 步训练段排序第 1）
              VOL+MACD+BOLL+RSI[vote:3]×MACD+RSI[min->xs10]@0.20
              MACD+BOLL[mean->gate2]（2026-12-29 用户指定替换原第 3 名）

执行口径：
  - v23 默认执行策略 = 6 个策略中按 03 步既定选择口径（训练段 ΔSharpe 第 1、全样本+OOS §11
    双通过）取 `VOL+MACD+BOLL+RSI[vote:3]`，不按全样本夏普改选；
  - 逐标的最优执行策略 = 每只标的在 6 个策略中全样本夏普最高者（含严重选择偏差，仅作上界参照）；
  - 两个执行策略都按 01 冻结口径回测：7 自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其余免费」、
    T 日收盘信号 T+1 日收盘成交、空仓货基 1.40% 年化、WARMUP=60、全池等权日再平衡；
  - 每日操作按锁仓后的可执行仓位给出下一交易日动作（|Δw| > 1%），并标注被 7 日锁仓拦住的顺延减仓。

产物：
  `_daily_exec_opt.md` · `_daily_exec_opt.json` · `_daily_bt.jsonl`（相对本文件）
  `daily/_v23_daily_ops.md` · `daily/_v23_daily_ops.json`（每日操作目录，在本步目录下）

研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。模拟结果，非投资建议。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/_daily_exec_opt.py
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
_OPT = os.path.join(_RES, "03_combo_opt")
for _p in (_HERE, _RES, _V23, _OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _locked_common as C  # noqa: E402
import _combo_opt as CO  # noqa: E402

OUT_MD = os.path.join(_HERE, "_daily_exec_opt.md")
OUT_JSON = os.path.join(_HERE, "_daily_exec_opt.json")
OUT_BT = os.path.join(_HERE, "_daily_bt.jsonl")

DAILY_DIR = os.path.join(_HERE, "daily")
os.makedirs(DAILY_DIR, exist_ok=True)
OPS_MD = os.path.join(DAILY_DIR, "_v23_daily_ops.md")
OPS_JSON = os.path.join(DAILY_DIR, "_v23_daily_ops.json")

SINGLES = ("BOLL", "MACD", "RSI")
COMBO_VOTE = "VOL+MACD+BOLL+RSI[vote:3]"
COMBO_ENS = "VOL+MACD+BOLL+RSI[vote:3]×MACD+RSI[min->xs10]@0.20"
COMBO_GATE = "MACD+BOLL[mean->gate2]"
COMBOS = (COMBO_VOTE, COMBO_ENS, COMBO_GATE)
STRATS = SINGLES + COMBOS
DEFAULT_STRATEGY = COMBO_VOTE
ANCHOR = "MACD"
THRESHOLD = 0.01
ACTIONS = ("买入", "卖出", "持有", "空仓")
ACTION_ORDER = {a: i for i, a in enumerate(ACTIONS)}
ROLE = {
    "BOLL": "单因子·1",
    "MACD": "单因子·2（§11 锚定）",
    "RSI": "单因子·3",
    COMBO_VOTE: "组合·1（默认执行）",
    COMBO_ENS: "组合·2",
    COMBO_GATE: "组合·3（用户指定）",
}
STRATEGY_NOTE = {
    "BOLL": "单指标布林带信号（01 步相对买入持有 §11 通过）",
    "MACD": "单指标 MACD 信号（01 步相对买入持有 §11 通过；事前固定 §11 锚定）",
    "RSI": "单指标 RSI 信号（01 步相对买入持有 §11 通过）",
    COMBO_VOTE: "6 指标中 VOL+MACD+BOLL+RSI 四信号 ≥3 票即满仓（agg 族 vote:3；"
    "03 步展示组合·1）",
    COMBO_ENS: "0.8 × `VOL+MACD+BOLL+RSI[vote:3]` + 0.2 × `MACD+RSI[min→xs10]`"
    "（跨层集成族；03 步展示组合·2）",
    COMBO_GATE: "MACD+BOLL 均值聚合 × 全池宽度闸 gate2（宽度<50% 时仓位减半；"
    "gate 族；2026-12-29 用户指定替换原组合第 3 名）",
}


def build_signal(label, panel):
    """按 03 步配置标签重建 6 策略中的信号矩阵 (D,C)。"""
    if label in panel["sig"]:
        return panel["sig"][label]
    if label == COMBO_VOTE:
        return CO.agg_signal(panel["sig"], ["VOL", "MACD", "BOLL", "RSI"], "vote", 3)
    if label == COMBO_ENS:
        w1 = CO.agg_signal(panel["sig"], ["VOL", "MACD", "BOLL", "RSI"], "vote", 3)
        w2 = CO.xs_mom(CO.agg_signal(panel["sig"], ["MACD", "RSI"], "min"), panel, 10)
        return 0.8 * w1 + 0.2 * w2
    if label == COMBO_GATE:
        return CO.breadth_gate(
            CO.agg_signal(panel["sig"], ["MACD", "BOLL"], "mean"), panel, "gate2"
        )
    raise ValueError(f"未知策略: {label}")


def action_of(h_t, h_prev, thr=THRESHOLD):
    if h_t - h_prev > thr:
        return "买入"
    if h_prev - h_t > thr:
        return "卖出"
    return "持有" if h_t > thr else "空仓"


def locked_tail(sig_col, dates):
    """逐标的按自身交易日序列算 7 日 FIFO 锁仓，返回最后两根的可执行目标仓位。"""
    h = C.lock_matrix(
        np.asarray(sig_col, dtype=float).reshape(-1, 1),
        pd.DatetimeIndex(pd.to_datetime(dates)),
        C.MIN_HOLD_DAYS,
        C.REDEEM_FEE_7D,
    )[:, 0]
    if len(h) < 2:
        return float(h[-1]), 0.0
    return float(h[-1]), float(h[-2])


def stats_brief(s):
    return {k: v for k, v in s.items() if k not in ("eq", "dates", "ret")}


def stat_row(label, s, tag, dseg, dfull, dmdd):
    return [
        label,
        f"{s['sharpe']:+.3f}",
        "/".join(f"{x:+.2f}" for x in s["seg"]),
        C.pct(s["ann"], 1, True),
        C.pct(s["mdd"]),
        f"{s['exposure']:.1%}",
        f"{s['turnover']:.1%}",
        f"{dfull:+.3f}" if np.isfinite(dfull) else "—",
        f"{dmdd * 100:+.1f}pp" if np.isfinite(dmdd) else "—",
        tag,
    ]


def fmt_ops(items, kind, key):
    if not items:
        return "—"
    out = []
    for r in items:
        d = r[key]
        if kind == "buy":
            tag = f"{r['code']} {r['name']}（买入至 {d['exec']:.2f}"
        elif kind == "sell":
            tag = f"{r['code']} {r['name']}（{d['prev_exec']:.2f}→{d['exec']:.2f}"
        else:
            tag = f"{r['code']} {r['name']}（{d['exec']:.2f}"
        if d["locked"]:
            tag += f"，锁仓顺延，信号目标 {d['signal']:.2f}"
        if r["stale"]:
            tag += f"，数据 {r['data_date']}"
        out.append(tag + "）")
    return "、".join(out)


def summarize(rows, key):
    by = {a: [r for r in rows if r[key]["action"] == a] for a in ACTIONS}
    return by


def main():
    panel = C.load_panel()
    base = panel["base"]
    codes = panel["codes"]
    names = panel["names"]
    asof = str(panel["dates"][-1])
    sig = {lab: build_signal(lab, panel) for lab in STRATS}
    anchor_s = C.eval_signal(sig[ANCHOR], panel)
    bh_s = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)

    # 1. 组合回测（6 策略各自，相对固定锚定 MACD）
    port = {}
    for lab in STRATS:
        s = C.eval_signal(sig[lab], panel)
        tag, dseg, dfull, dmdd = C.verdict(s, anchor_s)
        if lab == ANCHOR:
            tag, dseg, dfull, dmdd = "基准", [], np.nan, np.nan
        port[lab] = {
            "stats": stats_brief(s),
            "verdict": tag,
            "d_seg": dseg,
            "d_sharpe": float(dfull) if np.isfinite(dfull) else None,
            "d_mdd": float(dmdd) if np.isfinite(dmdd) else None,
        }

    # 2. 逐标回测（7 日锁仓；每只标的 6 策略 + 买入持有）
    bt_rows = []
    per_code = {}
    for j, code in enumerate(codes):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = panel["bars"][code]["dates"]
        cl = base._arr(panel["bars"][code]["close"])
        if not (len(ridx) == len(d0) == len(cl)):
            raise ValueError(
                f"{code}: 面板活跃行 {len(ridx)} / 行情 {len(d0)} / 收盘 {len(cl)} 不等长"
            )
        rec = {}
        for lab in STRATS:
            m, _eq, _tr = C.backtest_code(cl, sig[lab][ridx, j], d0, panel, code)
            rec[lab] = {
                "sharpe": float(m["sharpe"]),
                "dd": float(m["dd"]),
                "ann": float(m["ann"]),
                "exposure": float(m["exposure"]),
                "n_trades": float(m.get("n", np.nan)),
            }
        bm, _beq = C.backtest_bh(cl, d0, panel)
        best = max(STRATS, key=lambda lab: rec[lab]["sharpe"])
        per_code[code] = {"best": best, "by_strat": rec, "bh_sharpe": float(bm["sharpe"])}
        bt_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "best_strategy": best,
                "sharpe": {lab: round(rec[lab]["sharpe"], 6) for lab in STRATS},
                "dd": {lab: round(rec[lab]["dd"], 6) for lab in STRATS},
                "exposure": {lab: round(rec[lab]["exposure"], 6) for lab in STRATS},
                "default_sharpe": round(rec[DEFAULT_STRATEGY]["sharpe"], 6),
                "best_sharpe": round(rec[best]["sharpe"], 6),
                "anchor_sharpe": round(rec[ANCHOR]["sharpe"], 6),
                "bh_sharpe": round(float(bm["sharpe"]), 6),
                "best_minus_default": round(
                    rec[best]["sharpe"] - rec[DEFAULT_STRATEGY]["sharpe"], 6
                ),
            }
        )
    with open(OUT_BT, "w", encoding="utf-8") as f:
        for x in bt_rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    best_by_code = {c: per_code[c]["best"] for c in codes}
    win_count = {lab: 0 for lab in STRATS}
    for c in codes:
        win_count[best_by_code[c]] += 1

    # 3. 逐标的最优执行策略拼接组合（逐列取各自最优策略信号）
    W_best = np.zeros((panel["D"], panel["C"]), dtype=float)
    for j, code in enumerate(codes):
        W_best[:, j] = sig[best_by_code[code]][:, j]
    best_s = C.eval_signal(W_best, panel)
    best_tag, best_dseg, best_dfull, best_dmdd = C.verdict(best_s, anchor_s)

    default_vs_anchor = {
        "beat_anchor": sum(
            per_code[c]["by_strat"][DEFAULT_STRATEGY]["sharpe"]
            > per_code[c]["by_strat"][ANCHOR]["sharpe"]
            for c in codes
        ),
        "sharpe_lift_median": float(
            np.median(
                [
                    per_code[c]["by_strat"][DEFAULT_STRATEGY]["sharpe"]
                    - per_code[c]["by_strat"][ANCHOR]["sharpe"]
                    for c in codes
                ]
            )
        ),
        "dd_shallower": sum(
            abs(per_code[c]["by_strat"][DEFAULT_STRATEGY]["dd"])
            < abs(per_code[c]["by_strat"][ANCHOR]["dd"])
            for c in codes
        ),
    }
    best_vs_default = {
        "beat_default": sum(
            per_code[c]["by_strat"][best_by_code[c]]["sharpe"]
            > per_code[c]["by_strat"][DEFAULT_STRATEGY]["sharpe"] + 1e-12
            for c in codes
        ),
        "lift_median": float(
            np.median(
                [
                    per_code[c]["by_strat"][best_by_code[c]]["sharpe"]
                    - per_code[c]["by_strat"][DEFAULT_STRATEGY]["sharpe"]
                    for c in codes
                ]
            )
        ),
    }

    # 4. 每日操作（逐标的自身末根有效交易日；锁仓后的可执行目标）
    ops_rows = []
    for j, code in enumerate(codes):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = panel["bars"][code]["dates"]
        data_date = str(d0[-1])
        w_t = {lab: float(sig[lab][ridx[-1], j]) for lab in STRATS}

        h_def_t, h_def_p = locked_tail(sig[DEFAULT_STRATEGY][ridx, j], d0)
        w_def_t = w_t[DEFAULT_STRATEGY]
        act_def = action_of(h_def_t, h_def_p)
        gap_def = max(0.0, h_def_t - w_def_t)

        best = best_by_code[code]
        if best == DEFAULT_STRATEGY:
            h_best_t, h_best_p = h_def_t, h_def_p
        else:
            h_best_t, h_best_p = locked_tail(sig[best][ridx, j], d0)
        w_best_t = w_t[best]
        act_best = action_of(h_best_t, h_best_p)
        gap_best = max(0.0, h_best_t - w_best_t)

        ops_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "data_date": data_date,
                "stale": data_date != asof,
                "best_strategy": best,
                "signals": {lab: round(w_t[lab], 6) for lab in STRATS},
                "default": {
                    "strategy": DEFAULT_STRATEGY,
                    "signal": round(w_def_t, 6),
                    "exec": round(h_def_t, 6),
                    "prev_exec": round(h_def_p, 6),
                    "action": act_def,
                    "lock_gap": round(gap_def, 6),
                    "locked": bool(gap_def > 0.005),
                },
                "best": {
                    "strategy": best,
                    "signal": round(w_best_t, 6),
                    "exec": round(h_best_t, 6),
                    "prev_exec": round(h_best_p, 6),
                    "action": act_best,
                    "lock_gap": round(gap_best, 6),
                    "locked": bool(gap_best > 0.005),
                },
            }
        )

    ops_by_default = summarize(ops_rows, "default")
    ops_by_best = summarize(ops_rows, "best")
    rows_def_sorted = sorted(
        ops_rows,
        key=lambda r: (
            ACTION_ORDER[r["default"]["action"]],
            -r["default"]["exec"],
            r["code"],
        ),
    )
    rows_best_sorted = sorted(
        ops_rows,
        key=lambda r: (
            ACTION_ORDER[r["best"]["action"]],
            -r["best"]["exec"],
            r["code"],
        ),
    )
    stale_codes = [r["code"] for r in ops_rows if r["stale"]]
    summary_ops = {
        "asof": asof,
        "n_codes": len(codes),
        "stale_codes": stale_codes,
        "default": {
            "target_exposure_mean": float(np.mean([r["default"]["signal"] for r in ops_rows])),
            "exec_exposure_mean": float(np.mean([r["default"]["exec"] for r in ops_rows])),
            "n_buy": len(ops_by_default["买入"]),
            "n_sell": len(ops_by_default["卖出"]),
            "n_hold": len(ops_by_default["持有"]),
            "n_empty": len(ops_by_default["空仓"]),
            "locked_codes": [r["code"] for r in ops_rows if r["default"]["locked"]],
        },
        "best": {
            "target_exposure_mean": float(np.mean([r["best"]["signal"] for r in ops_rows])),
            "exec_exposure_mean": float(np.mean([r["best"]["exec"] for r in ops_rows])),
            "n_buy": len(ops_by_best["买入"]),
            "n_sell": len(ops_by_best["卖出"]),
            "n_hold": len(ops_by_best["持有"]),
            "n_empty": len(ops_by_best["空仓"]),
            "locked_codes": [r["code"] for r in ops_rows if r["best"]["locked"]],
        },
    }

    # 5. 写 JSON
    stats_json = {
        "asof": asof,
        "anchor": ANCHOR,
        "default_strategy": DEFAULT_STRATEGY,
        "strategies": list(STRATS),
        "roles": ROLE,
        "strategy_note": STRATEGY_NOTE,
        "threshold": THRESHOLD,
        "lock_days": C.MIN_HOLD_DAYS,
        "redeem_fee": C.REDEEM_FEE_7D,
        "caliber": C.CALIBER,
        "portfolio": {
            "by_strategy": port,
            "anchor_stats": stats_brief(anchor_s),
            "default_stats": stats_brief(C.eval_signal(sig[DEFAULT_STRATEGY], panel)),
            "best_by_code_stats": {
                "stats": stats_brief(best_s),
                "verdict": best_tag,
                "d_seg": best_dseg,
                "d_sharpe": float(best_dfull),
                "d_mdd": float(best_dmdd),
            },
            "bh_stats": stats_brief(bh_s),
        },
        "per_code_best": best_by_code,
        "win_count": win_count,
        "default_vs_anchor": default_vs_anchor,
        "best_vs_default": best_vs_default,
        "per_code": {
            c: {
                "best_strategy": per_code[c]["best"],
                "sharpe": {lab: round(per_code[c]["by_strat"][lab]["sharpe"], 6) for lab in STRATS},
                "bh_sharpe": round(per_code[c]["bh_sharpe"], 6),
            }
            for c in codes
        },
        "ops_summary": summary_ops,
        "paths": {
            "ops_md": "strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/daily/_v23_daily_ops.md",
            "ops_json": "strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/daily/_v23_daily_ops.json",
            "per_code_bt": "strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/_daily_bt.jsonl",
        },
    }
    C.dump_json(OUT_JSON, stats_json)

    ops_json = {
        "asof": asof,
        "default_strategy": DEFAULT_STRATEGY,
        "anchor": ANCHOR,
        "strategies": list(STRATS),
        "roles": ROLE,
        "threshold": THRESHOLD,
        "lock_days": C.MIN_HOLD_DAYS,
        "redeem_fee": C.REDEEM_FEE_7D,
        "caliber": C.CALIBER,
        "summary": summary_ops,
        "backtest": {
            "default": {
                "label": f"默认执行策略·{DEFAULT_STRATEGY}",
                **{k: v for k, v in stats_brief(C.eval_signal(sig[DEFAULT_STRATEGY], panel)).items()},
                "verdict": port[DEFAULT_STRATEGY]["verdict"],
                "d_sharpe": port[DEFAULT_STRATEGY]["d_sharpe"],
                "d_mdd": port[DEFAULT_STRATEGY]["d_mdd"],
                "d_seg": port[DEFAULT_STRATEGY]["d_seg"],
            },
            "best_by_code": {
                "label": "逐标的最优执行策略（拼接）",
                **stats_brief(best_s),
                "verdict": best_tag,
                "d_sharpe": float(best_dfull),
                "d_mdd": float(best_dmdd),
                "d_seg": best_dseg,
            },
            "anchor": {
                "label": f"锚定·{ANCHOR}",
                **stats_brief(anchor_s),
            },
            "bh": {"label": "买入持有", **stats_brief(bh_s)},
        },
        "ops_default": {a: [r["code"] for r in ops_by_default[a]] for a in ACTIONS},
        "ops_best": {a: [r["code"] for r in ops_by_best[a]] for a in ACTIONS},
        "rows": ops_rows,
        "source": "strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/_daily_exec_opt.json",
    }
    C.dump_json(OPS_JSON, ops_json)

    # 6. 05 研究 md
    port_table = [
        stat_row(
            f"{ROLE[lab]} · {lab}",
            C.eval_signal(sig[lab], panel),
            port[lab]["verdict"],
            port[lab]["d_seg"] if port[lab]["d_seg"] else [],
            np.nan if port[lab]["d_sharpe"] is None else port[lab]["d_sharpe"],
            np.nan if port[lab]["d_mdd"] is None else port[lab]["d_mdd"],
        )
        for lab in STRATS
    ]
    port_table.append(
        stat_row(
            "逐标的最优执行策略（拼接，上界参照）",
            best_s,
            best_tag,
            best_dseg,
            best_dfull,
            best_dmdd,
        )
    )
    port_table.append(
        [
            "买入持有",
            f"{bh_s['sharpe']:+.3f}",
            "/".join(f"{x:+.2f}" for x in bh_s["seg"]),
            C.pct(bh_s["ann"], 1, True),
            C.pct(bh_s["mdd"]),
            f"{bh_s['exposure']:.1%}",
            "—",
            "—",
            "—",
            "—",
        ]
    )

    L = [
        "# V23 · 7日锁仓新研究线 · 流程第 5 步：基于 6 个选定策略的每日执行口径重研（跳过第 4 步）",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/_daily_exec_opt.py` · "
        f"最新交易日 **{asof}** · §11 锚定 **{ANCHOR}** · {len(codes)} 只标的",
        "> 口径：7 自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其余免费」；T 日收盘信号、T+1 日收盘成交；"
        "空仓货基 1.40% 年化、WARMUP=60、全池等权日再平衡。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数；模拟结果，非投资建议。",
        "",
        "## 0. 策略池（冻结为 03 步 §3 的 6 个策略）",
        "",
        C.md_table(
            ["角色", "策略", "说明"],
            [[ROLE[lab], f"`{lab}`", STRATEGY_NOTE[lab]] for lab in STRATS],
        ),
        "",
        f"- **v23 默认执行策略** = `{DEFAULT_STRATEGY}`（组合·1）：沿用 52 只全池 03 步训练段 ΔSharpe 排序第 1 "
        "所选定的默认执行策略，本次仅更换标的池、不重选策略（全样本夏普 "
        f"{port[DEFAULT_STRATEGY]['stats']['sharpe']:+.3f}、§11 {port[DEFAULT_STRATEGY]['verdict']}；"
        f"`{COMBO_ENS}` 全样本夏普 {port[COMBO_ENS]['stats']['sharpe']:+.3f}）。",
        "- **逐标的最优执行策略** = 每只标的在以上 6 个策略中全样本夏普最高者；"
        "按全样本逐标选优，含严重选择偏差，仅作上界参照，见 §2。",
        "- 沿用 03 步展示约定：组合第 3 名 `MACD+BOLL[mean->gate2]` 为 2026-12-29 用户指定替换"
        "（原第 3 名 `VOL+MACD+BOLL+RSI[vote:3]×MACD+RSI[min->xs10]@0.35` 仍在 03 步 Top 20 中）。",
        "",
        "## 1. 组合回测（全池等权日再平衡，7 日锁仓口径）",
        "",
        "> 前/中/后段为各段夏普；ΔSharpe / MDD差相对固定锚定 `MACD`；§11 要求平均暴露 ≥20%。",
        "",
        C.md_table(
            ["口径", "夏普", "前/中/后段", "年化", "最大回撤", "暴露", "日换手", "ΔSharpe", "MDD差", "§11"],
            port_table,
        ),
        "",
        f"- 默认执行策略 `{DEFAULT_STRATEGY}`：夏普 **{port[DEFAULT_STRATEGY]['stats']['sharpe']:+.3f}**、"
        f"暴露 {port[DEFAULT_STRATEGY]['stats']['exposure']:.1%}、"
        f"相对 `{ANCHOR}` 判定 **{port[DEFAULT_STRATEGY]['verdict']}**。",
        f"- 逐标的最优执行策略（拼接）夏普 **{best_s['sharpe']:+.3f}**、暴露 {best_s['exposure']:.1%}、"
        f"相对 `{ANCHOR}` 判定 **{best_tag}**；逐标选优直接看全样本夏普，"
        f"该数字含选择偏差，**不能当作可实现收益**。",
        "",
        f"## 2. 逐标的最优执行策略（{len(codes)} 只标的）",
        "",
        C.md_table(
            ["策略", "逐标夏普最优只数", "占比"],
            [
                [lab, win_count[lab], f"{win_count[lab] / len(codes):.1%}"]
                for lab in sorted(STRATS, key=lambda x: (-win_count[x], STRATS.index(x)))
            ],
        ),
        "",
        f"- 默认执行策略 `{DEFAULT_STRATEGY}` 逐标夏普跑赢锚定 `{ANCHOR}`："
        f"**{default_vs_anchor['beat_anchor']}/{len(codes)}** 只，逐标夏普差中位 "
        f"{default_vs_anchor['sharpe_lift_median']:+.3f}，回撤更浅 "
        f"{default_vs_anchor['dd_shallower']}/{len(codes)} 只。",
        f"- 逐标最优相对默认执行策略提升只数：**{best_vs_default['beat_default']}/{len(codes)}** 只，"
        f"逐标夏普差中位 {best_vs_default['lift_median']:+.3f}。",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "逐标最优执行策略",
                "最优夏普",
                "默认夏普",
                "锚定夏普",
                "买入持有夏普",
                "最优−默认",
            ],
            [
                [
                    c,
                    names.get(c, c),
                    best_by_code[c],
                    f"{per_code[c]['by_strat'][best_by_code[c]]['sharpe']:+.2f}",
                    f"{per_code[c]['by_strat'][DEFAULT_STRATEGY]['sharpe']:+.2f}",
                    f"{per_code[c]['by_strat'][ANCHOR]['sharpe']:+.2f}",
                    f"{per_code[c]['bh_sharpe']:+.2f}",
                    f"{per_code[c]['by_strat'][best_by_code[c]]['sharpe'] - per_code[c]['by_strat'][DEFAULT_STRATEGY]['sharpe']:+.2f}",
                ]
                for c in codes
            ],
        ),
        "",
        "> 逐标回测明细（6 策略逐标夏普 / 回撤 / 暴露）见 `_daily_bt.jsonl`，机器可读汇总见 `_daily_exec_opt.json`。",
        "",
        "## 3. 每日操作（产物在 `daily/`）",
        "",
        f"- 最新交易日 **{asof}**；{len(codes) - len(stale_codes)}/{len(codes)} 只标的更新至 {asof}，"
        f"{len(stale_codes)} 只陈旧标的按各自末根有效交易日计算并标注数据日期（不代表当日真实成交价）。",
        f"- **默认执行策略 `{DEFAULT_STRATEGY}`**：目标仓位均值 "
        f"{summary_ops['default']['exec_exposure_mean']:.1%}（锁仓后可执行均值；"
        f"信号均值 {summary_ops['default']['target_exposure_mean']:.1%}）；"
        f"买入 {summary_ops['default']['n_buy']} 只、卖出 {summary_ops['default']['n_sell']} 只、"
        f"持有 {summary_ops['default']['n_hold']} 只、空仓 {summary_ops['default']['n_empty']} 只。",
        f"  - 买入：{fmt_ops(ops_by_default['买入'], 'buy', 'default')}",
        f"  - 卖出：{fmt_ops(ops_by_default['卖出'], 'sell', 'default')}",
        f"  - 持有：{fmt_ops(ops_by_default['持有'], 'hold', 'default')}",
        f"- **逐标的最优执行策略**：可执行仓位均值 {summary_ops['best']['exec_exposure_mean']:.1%}；"
        f"买入 {summary_ops['best']['n_buy']} 只、卖出 {summary_ops['best']['n_sell']} 只、"
        f"持有 {summary_ops['best']['n_hold']} 只、空仓 {summary_ops['best']['n_empty']} 只。",
        f"  - 买入：{fmt_ops(ops_by_best['买入'], 'buy', 'best')}",
        f"  - 卖出：{fmt_ops(ops_by_best['卖出'], 'sell', 'best')}",
        "- 动作按**锁仓后的可执行目标仓位**相对前一根交易日的变化判定（|Δw| > 1%），对应下一交易日（T+1 收盘）执行；"
        "信号目标低于锁仓可执行目标时标注「锁仓顺延」（7 日锁仓拦住的部分卖单在满期后再卖）。",
        "- 每日操作明细、六策略信号总表与回测摘要见 `daily/_v23_daily_ops.md` / `.json`。",
        "",
        "## 4. 执行口径结论",
        "",
        f"- v23 默认执行策略取 `{DEFAULT_STRATEGY}`（全样本夏普 {port[DEFAULT_STRATEGY]['stats']['sharpe']:+.3f}、"
        f"§11 {port[DEFAULT_STRATEGY]['verdict']}）；其逐标最优胜出 "
        f"{win_count[DEFAULT_STRATEGY]}/{len(codes)} 只。",
        f"- 逐标最优执行策略中 `{max(STRATS, key=lambda x: (win_count[x], -STRATS.index(x)))}` "
        f"胜出最多（{max(win_count.values())} 只）；逐标最优拼接组合"
        f"（夏普 {best_s['sharpe']:+.3f}）含全样本选择偏差，只作上界参照。",
        "- 本步跳过 04 步因果复核（用户 2026-12-29 指令）；按 AGENTS.md §9 / §11，"
        "本研究不进每日操作报告 / 调度，不改生产参数。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)

    # 7. 每日操作目录 md
    def _ops_table(table_rows, key):
        return C.md_table(
            [
                "代码",
                "名称",
                "数据日期",
                "策略",
                "信号目标",
                "锁仓执行",
                "前日执行",
                "动作",
                "锁仓顺延",
                "逐标最优策略",
            ],
            [
                [
                    r["code"],
                    r["name"],
                    r["data_date"] + (" ⚠" if r["stale"] else ""),
                    r[key]["strategy"],
                    f"{r[key]['signal']:.2f}",
                    f"{r[key]['exec']:.2f}",
                    f"{r[key]['prev_exec']:.2f}",
                    r[key]["action"],
                    f"{r[key]['lock_gap']:.2f}" if r[key]["locked"] else "—",
                    r["best_strategy"],
                ]
                for r in table_rows
            ],
        )

    Lops = [
        "# V23 · 7日锁仓新研究线 · 每日操作（6 策略口径）",
        "",
        f"> 由 `strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/_daily_exec_opt.py` 生成 · "
        f"最新交易日 **{asof}** · 锚定 **{ANCHOR}**",
        f"> 6 策略池：{'、'.join(f'`{x}`' for x in STRATS)}。",
        f"> **v23 默认执行策略**：`{DEFAULT_STRATEGY}`（全池统一）；"
        "**逐标的最优执行策略**：每只标的在 6 策略中全样本夏普最高者（含选择偏差，上界参照）。",
        "> 口径：7 自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其余免费」；最新交易日收盘信号 → "
        "下一交易日（T+1）收盘成交；动作阈值 |Δw| > 1%，按**锁仓后可执行目标仓位**的前后变化判定。",
        "> ⚠ 研究产物，`daily.enabled=false`，**不进每日操作报告 / 调度，非投资建议**。",
        "",
        "## 0. 今日操作汇总",
        "",
        f"- 行情新鲜度：{len(codes) - len(stale_codes)}/{len(codes)} 只标的更新至 {asof}；"
        f"{len(stale_codes)} 只陈旧标的按各自末根有效交易日计算并标注数据日期。",
        f"- **默认执行策略 `{DEFAULT_STRATEGY}`**：可执行仓位均值 "
        f"{summary_ops['default']['exec_exposure_mean']:.1%}（信号均值 "
        f"{summary_ops['default']['target_exposure_mean']:.1%}）；"
        f"买入 {summary_ops['default']['n_buy']} 只、卖出 {summary_ops['default']['n_sell']} 只、"
        f"持有 {summary_ops['default']['n_hold']} 只、空仓 {summary_ops['default']['n_empty']} 只。",
        f"  - **买入**：{fmt_ops(ops_by_default['买入'], 'buy', 'default')}",
        f"  - **卖出**：{fmt_ops(ops_by_default['卖出'], 'sell', 'default')}",
        f"  - **持有**：{fmt_ops(ops_by_default['持有'], 'hold', 'default')}",
        f"- **逐标的最优执行策略**：可执行仓位均值 {summary_ops['best']['exec_exposure_mean']:.1%}"
        f"（信号均值 {summary_ops['best']['target_exposure_mean']:.1%}）；"
        f"买入 {summary_ops['best']['n_buy']} 只、卖出 {summary_ops['best']['n_sell']} 只、"
        f"持有 {summary_ops['best']['n_hold']} 只、空仓 {summary_ops['best']['n_empty']} 只。",
        f"  - **买入**：{fmt_ops(ops_by_best['买入'], 'buy', 'best')}",
        f"  - **卖出**：{fmt_ops(ops_by_best['卖出'], 'sell', 'best')}",
        f"  - **持有**：{fmt_ops(ops_by_best['持有'], 'hold', 'best')}",
        "",
        "## 1. 默认执行策略逐标操作（`{}`）".format(DEFAULT_STRATEGY),
        "",
        _ops_table(rows_def_sorted, "default"),
        "",
        "> 「信号目标」= 最新交易日收盘算出的原始目标仓位；「锁仓执行」= 叠加 7 日 FIFO 锁仓后的"
        "可执行目标仓位（次日 T+1 收盘执行）；「前日执行」= 前一交易日的可执行目标；"
        "「锁仓顺延」= 锁仓执行 − 信号目标（信号想减仓但未满 7 日的份额被锁住，满期后再卖）。",
        "",
        "## 2. 逐标的最优执行策略逐标操作",
        "",
        _ops_table(rows_best_sorted, "best"),
        "",
        "## 3. 六策略今日信号目标仓位总表",
        "",
        C.md_table(
            ["代码", "名称", "数据日期"]
            + [f"{lab}" for lab in STRATS]
            + ["默认动作", "逐标最优策略"],
            [
                [r["code"], r["name"], r["data_date"] + (" ⚠" if r["stale"] else "")]
                + [f"{r['signals'][lab]:.2f}" for lab in STRATS]
                + [r["default"]["action"], r["best_strategy"]]
                for r in sorted(ops_rows, key=lambda x: x["code"])
            ],
        ),
        "",
        "> 六策略信号目标为 0~1 目标仓位（单指标为 0/1；组合为聚合/闸门后的连续仓位）。"
        "逐标最优策略由 6 策略逐标全样本夏普最高者决定（含选择偏差）。",
        "",
        "## 4. 基于两个执行策略的回测表现（全池等权日再平衡，7 日锁仓口径）",
        "",
        C.md_table(
            ["口径", "夏普", "前/中/后段", "年化", "最大回撤", "暴露", "日换手", "ΔSharpe", "MDD差", "§11"],
            [
                stat_row(
                    f"默认执行策略·{DEFAULT_STRATEGY}",
                    C.eval_signal(sig[DEFAULT_STRATEGY], panel),
                    port[DEFAULT_STRATEGY]["verdict"],
                    port[DEFAULT_STRATEGY]["d_seg"],
                    float(port[DEFAULT_STRATEGY]["d_sharpe"]),
                    float(port[DEFAULT_STRATEGY]["d_mdd"]),
                ),
                stat_row(
                    "逐标的最优执行策略（拼接，上界参照）",
                    best_s,
                    best_tag,
                    best_dseg,
                    best_dfull,
                    best_dmdd,
                ),
                [
                    f"锚定·{ANCHOR}",
                    f"{anchor_s['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in anchor_s["seg"]),
                    C.pct(anchor_s["ann"], 1, True),
                    C.pct(anchor_s["mdd"]),
                    f"{anchor_s['exposure']:.1%}",
                    f"{anchor_s['turnover']:.1%}",
                    "+0.000",
                    "+0.0pp",
                    "基准",
                ],
                [
                    "买入持有",
                    f"{bh_s['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in bh_s["seg"]),
                    C.pct(bh_s["ann"], 1, True),
                    C.pct(bh_s["mdd"]),
                    f"{bh_s['exposure']:.1%}",
                    "—",
                    "—",
                    "—",
                    "—",
                ],
            ],
        ),
        "",
        f"- 默认执行策略 `{DEFAULT_STRATEGY}` 相对锚定 `{ANCHOR}`："
        f"ΔSharpe {port[DEFAULT_STRATEGY]['d_sharpe']:+.3f}、"
        f"三段差 {'/'.join(f'{x:+.2f}' for x in port[DEFAULT_STRATEGY]['d_seg'])}、"
        f"MDD差 {port[DEFAULT_STRATEGY]['d_mdd'] * 100:+.1f}pp → **{port[DEFAULT_STRATEGY]['verdict']}**。",
        f"- 逐标的最优执行策略拼接夏普 {best_s['sharpe']:+.3f}，仅作事后上界参照（严重选择偏差），"
        "不可当作可实现收益。",
        "",
        "## 5. 补充说明",
        "",
        "- 6 策略逐标回测明细见 `../_daily_bt.jsonl`；机器可读每日操作见 `_v23_daily_ops.json`；"
        "研究结论见 `../_daily_exec_opt.md`。",
        "- 逐标最优策略按全样本逐标夏普选优（"
        + "、".join(
            f"`{lab}` {win_count[lab]} 只"
            for lab in sorted(STRATS, key=lambda x: (-win_count[x], STRATS.index(x)))
        )
        + f"）；默认执行策略 `{DEFAULT_STRATEGY}` "
        "按 03 步训练段排序第 1 选定，不按全样本夏普改选。",
        "- 行情陈旧标的按各自末根有效交易日计算并标 ⚠，不代表当日真实成交价；"
        "7 日锁仓下，卖出只能卖已满 7 个自然日的份额，未满期部分顺延。",
        "- 研究产物，未注册 `pipeline/strategies.json`，不进每日操作报告 / 调度（AGENTS.md §9 / §11）。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OPS_MD, Lops)
    print(
        "asof",
        asof,
        "默认执行策略",
        DEFAULT_STRATEGY,
        "组合夏普",
        f"{port[DEFAULT_STRATEGY]['stats']['sharpe']:+.3f}",
        port[DEFAULT_STRATEGY]["verdict"],
        "逐标最优拼接夏普",
        f"{best_s['sharpe']:+.3f}",
        best_tag,
    )
    print("逐标最优胜出", sorted(win_count.items(), key=lambda x: -x[1]))
    print(
        "默认今日动作",
        {a: len(ops_by_default[a]) for a in ACTIONS},
        "逐标最优今日动作",
        {a: len(ops_by_best[a]) for a in ACTIONS},
    )


if __name__ == "__main__":
    main()
