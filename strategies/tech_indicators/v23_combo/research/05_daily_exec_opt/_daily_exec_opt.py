#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 流程第 5 步：每日操作口径、通过候选等权集成与逐标的反向映射。

参照 `strategies/dividend/v14_combo/research/07_daily_exec_opt/` 与
`06_target_reverse/` 的职责：
  1. 历史研究主候选（`rule.py::research_primary_panel`）最新交易日的逐标的目标仓位与买入/卖出/持有动作；
     （V23 默认执行口径已改为 `MACD+BOLL[pow2]`，见 `daily/_default_daily.py`，本脚本保留旧口径复现研究产物）；
  2. 第 4 步通过复核的核心候选的等权信号集成 vs 主候选（能否降波动/提稳健）；
  3. 逐标的反向映射：52 只标的（第三类 31 只行业 ETF + 第一/二类 21 条真实指数，
     与 `v20_vol_layer` 标的池一致）各自在 6 个单指标 + 2 个核心组合中表现最优者，
     核对主候选的普适性边界（哪些标的不适合）。

研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

产物：
  _daily_exec_opt.md · _daily_exec_opt.json（相对本文件）
  ../daily/_v23_daily_signal.md · ../daily/_v23_daily_signal.json（每日推荐操作目录）

用法：python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_daily_exec_opt.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
_VERIFY = os.path.join(_RES, "04_causal_verify")
for _p in (_HERE, _RES, _V23, _VERIFY):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import _causal_verify as CV  # noqa: E402
import rule as R  # noqa: E402

OUT_MD = os.path.join(_HERE, "_daily_exec_opt.md")
OUT_JSON = os.path.join(_HERE, "_daily_exec_opt.json")
_DAILY = os.path.join(_V23, "daily")
os.makedirs(_DAILY, exist_ok=True)
SIG_MD = os.path.join(_DAILY, "_v23_daily_signal.md")
SIG_JSON = os.path.join(_DAILY, "_v23_daily_signal.json")


def main():
    panel = C.load_panel()
    anchor = R.ANCHOR
    anchor_s = C.eval_signal(panel["sig"][anchor], panel)
    verify = json.load(
        open(os.path.join(_VERIFY, "_causal_verify.json"), encoding="utf-8")
    )
    cores = verify["cores"]
    W = R.research_primary_panel(panel)
    prim = C.eval_signal(W, panel)
    prim_tag, prim_dseg, prim_dfull, prim_dmdd = C.verdict(prim, anchor_s)

    # 2. 通过候选等权集成（信号矩阵平均）；第 4 步无核心候选时跳过
    W_eq = None
    if cores:
        Ws = np.stack([CV.build_from_label(lab, panel) for lab in cores], axis=0)
        W_eq = Ws.mean(axis=0)
        eq_s = C.eval_signal(W_eq, panel)
        eq_tag, eq_dseg, eq_dfull, eq_dmdd = C.verdict(eq_s, anchor_s)
    else:
        eq_s = None
        eq_tag, eq_dseg, eq_dfull, eq_dmdd = "无通过候选", [], np.nan, np.nan

    # 3. 逐标的反向映射（6 单指标 + 主候选 [+ 等权集成]）
    lk = panel["bars"]
    candidates = list(C.KEYS) + ["V23_primary"] + (["V23_eq"] if cores else [])
    sig_by_code = {k: {} for k in candidates}
    for j, code in enumerate(panel["codes"]):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = lk[code]["dates"]
        cl = panel["base"]._arr(lk[code]["close"])
        for k in candidates:
            w = (
                W[:, j]
                if k == "V23_primary"
                else (W_eq[:, j] if k == "V23_eq" else panel["sig"][k][:, j])
            )
            sig_by_code[k][code] = panel["base"].backtest(cl, w[ridx], d0, code)[0]
    best_by_code = {}
    win_count = {k: 0 for k in candidates}
    for code in panel["codes"]:
        best = max(candidates, key=lambda k: sig_by_code[k][code]["sharpe"])
        best_by_code[code] = best
        win_count[best] += 1
    primary_vs_anchor = {
        "beat_anchor": sum(
            sig_by_code["V23_primary"][c]["sharpe"] > sig_by_code[anchor][c]["sharpe"]
            for c in panel["codes"]
        ),
        "sharpe_lift_median": float(
            np.median(
                [
                    sig_by_code["V23_primary"][c]["sharpe"]
                    - sig_by_code[anchor][c]["sharpe"]
                    for c in panel["codes"]
                ]
            )
        ),
        "dd_shallower": sum(
            abs(sig_by_code["V23_primary"][c]["dd"]) < abs(sig_by_code[anchor][c]["dd"])
            for c in panel["codes"]
        ),
    }

    # 1. 最新交易日目标仓位与动作
    lw = R.research_primary_weights(panel)
    names = panel["names"]
    code_rows = []
    for j, code in enumerate(panel["codes"]):
        w, wp = lw["weights"][j], lw["prev_weights"][j]
        act = "买入" if w - wp > R.THRESHOLD else ("卖出" if wp - w > R.THRESHOLD else "持有")
        code_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "weight": w,
                "prev_weight": wp,
                "action": act,
                "single": {k: lw["single_signals"][k][j] for k in C.KEYS},
                "best_strategy": best_by_code[code],
                "primary_sharpe": sig_by_code["V23_primary"][code]["sharpe"],
                "anchor_sharpe": sig_by_code[anchor][code]["sharpe"],
            }
        )
    code_rows.sort(key=lambda x: (-x["weight"], x["code"]))
    _fmt = lambda x: f"{x['code']} {x['name']}({x['weight']:.2f})"
    buys = [_fmt(x) for x in code_rows if x["action"] == "买入"]
    sells = [_fmt(x) for x in code_rows if x["action"] == "卖出"]
    holds = [_fmt(x) for x in code_rows if x["action"] == "持有" and x["weight"] > 0]

    sig_out = {
        "date": lw["date"],
        "prev_date": lw["prev_date"],
        "rule": R.VARIANT,
        "daily_enabled": R.DAILY_ENABLED,
        "anchor": anchor,
        "portfolio": {
            "sharpe": prim["sharpe"],
            "mdd": prim["mdd"],
            "exposure": prim["exposure"],
            "verdict": prim_tag,
        },
        "buys": buys,
        "sells": sells,
        "holds": holds,
        "rows": code_rows,
    }
    C.dump_json(SIG_JSON, sig_out)

    Lsig = [
        "# V23 研究候选 · 每日目标仓位快照（非生产信号）",
        "",
        f"> 日期 **{lw['date']}**（对比前一日 {lw['prev_date']}）· 主候选 `MA+MACD[pow2]×MA+RSI[min->xs5]@0.65`",
        "> ⚠ 研究产物，`daily.enabled=false`，**不进每日操作报告 / 调度，非投资建议**。",
        "",
        f"- 买入（{'、'.join(buys) if buys else '无'}）",
        f"- 卖出（{'、'.join(sells) if sells else '无'}）",
        f"- 持有（{'、'.join(holds) if holds else '无'}）",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "目标仓位",
                "前日仓位",
                "动作",
                "MA",
                "VOL",
                "MACD",
                "KDJ",
                "BOLL",
                "RSI",
                "逐标的适配",
            ],
            [
                [
                    x["code"],
                    x["name"],
                    f"{x['weight']:.2f}",
                    f"{x['prev_weight']:.2f}",
                    x["action"],
                ]
                + [f"{x['single'][k]:.0f}" for k in C.KEYS]
                + [x["best_strategy"]]
                for x in code_rows
            ],
        ),
        "",
        "> 逐标的适配 = 该标的在 6 单指标 + V23 主候选"
        + (" + 核心等权集成" if cores else "")
        + f"（共 {len(candidates)} 个）中全样本夏普最高者，见 `_daily_exec_opt.md`。",
    ]
    C.write_text(SIG_MD, Lsig)

    result = {
        "anchor": anchor,
        "primary": "rule.py 主候选",
        "cores": cores,
        "primary_stats": {
            k: v for k, v in prim.items() if k not in ("eq", "dates", "ret")
        },
        "primary_verdict": prim_tag,
        "primary_dseg": prim_dseg,
        "eq_stats": (
            {k: v for k, v in eq_s.items() if k not in ("eq", "dates", "ret")}
            if eq_s is not None
            else None
        ),
        "eq_verdict": eq_tag,
        "eq_dseg": eq_dseg,
        "per_code_best": best_by_code,
        "win_count": win_count,
        "primary_vs_anchor": primary_vs_anchor,
        "daily_signal": sig_out,
    }
    C.dump_json(OUT_JSON, result)

    L = [
        "# V23 · 流程第 5 步：每日操作口径与逐标的反向映射",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_daily_exec_opt.py` · "
        f"最新交易日 **{lw['date']}** · 锚定 **{anchor}**",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 1. 主候选"
        + (" vs 核心通过候选的等权集成" if cores else "（§11 相对锚定）"),
        "",
        C.md_table(
            ["口径", "夏普", "ΔSharpe", "三段差", "MDD差", "暴露", "日换手", "择时差", "§11"],
            [
                [
                    "主候选（rule.py）",
                    f"{prim['sharpe']:+.3f}",
                    f"{prim_dfull:+.3f}",
                    "/".join(f"{x:+.2f}" for x in prim_dseg),
                    f"{prim_dmdd * 100:+.1f}pp",
                    f"{prim['exposure']:.1%}",
                    f"{prim['turnover']:.1%}",
                    f"{prim_dfull - (prim['const_sharpe'] - anchor_s['const_sharpe']):+.3f}",
                    prim_tag,
                ],
            ]
            + (
                [
                    [
                        f"核心等权集成（{len(cores)} 个）",
                        f"{eq_s['sharpe']:+.3f}",
                        f"{eq_dfull:+.3f}",
                        "/".join(f"{x:+.2f}" for x in eq_dseg),
                        f"{eq_dmdd * 100:+.1f}pp",
                        f"{eq_s['exposure']:.1%}",
                        f"{eq_s['turnover']:.1%}",
                        f"{eq_dfull - (eq_s['const_sharpe'] - anchor_s['const_sharpe']):+.3f}",
                        eq_tag,
                    ],
                ]
                if eq_s is not None
                else []
            ),
        ),
        "",
        (
            f"> 等权集成 = 第 4 步复核通过的 {len(cores)} 个核心候选的目标仓位矩阵逐点平均"
            "（无参数拟合）。"
            if cores
            else "> 第 4 步无通过复核的核心候选（全样本 §11 + OOS §11 双通过为 0），等权集成不可用。"
        ),
        "",
        "## 2. 最新交易日操作口径",
        "",
        f"- 买入：{'、'.join(buys) if buys else '无'}；"
        f"卖出：{'、'.join(sells) if sells else '无'}；"
        f"持有：{'、'.join(holds) if holds else '无'}。",
        "- 逐标的目标仓位与六条单指标信号明细见 `../daily/_v23_daily_signal.md` / `.json`。",
        "",
        "## 3. 逐标的反向映射（"
        f"{len(panel['codes'])} 只标的各自最优策略）",
        "",
        C.md_table(
            ["策略", "逐标的夏普最优只数"],
            [
                [k, win_count[k]]
                for k in sorted(candidates, key=lambda k: -win_count[k])
            ],
        ),
        "",
        f"- 主候选相对锚定 `{anchor}`：跑赢 **{primary_vs_anchor['beat_anchor']}/{len(panel['codes'])}** "
        f"只，逐标的夏普差中位 {primary_vs_anchor['sharpe_lift_median']:+.3f}，"
        f"回撤更浅 {primary_vs_anchor['dd_shallower']}/{len(panel['codes'])} 只。",
        "",
        C.md_table(
            ["代码", "主候选夏普", "锚定夏普", "差", "逐标的适配"],
            [
                [
                    c,
                    f"{sig_by_code['V23_primary'][c]['sharpe']:+.2f}",
                    f"{sig_by_code[anchor][c]['sharpe']:+.2f}",
                    f"{sig_by_code['V23_primary'][c]['sharpe'] - sig_by_code[anchor][c]['sharpe']:+.2f}",
                    best_by_code[c],
                ]
                for c in panel["codes"]
            ],
        ),
        "",
        "## 4. 执行口径结论",
        "",
        f"- 主候选相对固定锚定 `{anchor}` 的 §11 判定为 **{prim_tag}**"
        + (
            f"，等权集成判定为 **{eq_tag}**。"
            if eq_s is not None
            else "；第 4 步无通过复核的核心候选，等权集成不可用。"
        ),
        "- 逐标的最优策略含全样本选择偏差（仅作上界参考）；按 AGENTS.md §9 / §11，"
        "本研究不进每日操作报告 / 调度，不改生产参数。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print(
        "主候选",
        prim_tag,
        f"{prim['sharpe']:+.3f}",
        "等权集成",
        eq_tag,
        f"{eq_s['sharpe']:+.3f}" if eq_s is not None else "",
    )
    print("逐标的适配", sorted(win_count.items(), key=lambda x: -x[1]))


if __name__ == "__main__":
    main()
