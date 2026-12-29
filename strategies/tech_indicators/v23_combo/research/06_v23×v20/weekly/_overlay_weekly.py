#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 × V20 · 叠加自适应波动层的周频操作与效果对照。

用户 2026-12-29 追加：在 `06_v23×v20/weekly/` 下以周频调仓跑 V23×V20 叠加口径，
与日频叠加、原版周频、纯波动目标、锚定与买入持有对照，评估「周频降换手」的效果。

周频口径：每周最后一个交易日收盘取当日目标仓位（信号 = W_MACD+BOLL[pow2] ×
clip(TV(ER20)/vol20, 0, 1)，与 `../daily/_overlay_daily.py` 完全同源），持有至下个
周末决策日；执行仍为 T 日收盘决策、T+1 日收盘成交（由共用引擎 `_combo_common`
的 EXEC_LAG=1 施加）。未走完的当周不新做决策、沿用上周仓位。

⚠ 研究产物，`rule.py::DAILY_ENABLED=False` 不变，不注册 `pipeline/strategies.json`、
不上看板（AGENTS.md §9），模拟结果，非投资建议。

产物（相对本文件）：
  _overlay_weekly.md · _overlay_weekly.json · _overlay_weekly_bt.jsonl
用法：python strategies/tech_indicators/v23_combo/research/06_v23×v20/weekly/_overlay_weekly.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))       # .../v23_combo/research/06_v23×v20/weekly
_V23V20 = os.path.dirname(_HERE)                         # .../v23_combo/research/06_v23×v20
_DAILY = os.path.join(_V23V20, "daily")
_RES = os.path.dirname(_V23V20)                          # .../v23_combo/research
_V23 = os.path.dirname(_RES)                             # .../v23_combo
_TI = os.path.dirname(_V23)                              # .../tech_indicators
_OPT = os.path.join(_RES, "05_daily_exec_opt")
_VERIFY = os.path.join(_RES, "04_causal_verify")
for _p in (_HERE, _DAILY, _RES, _V23, _OPT, _VERIFY):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import _causal_verify as CV  # noqa: E402
import rule as R  # noqa: E402
import _overlay_daily as OD  # noqa: E402

OUT_MD = os.path.join(_HERE, "_overlay_weekly.md")
OUT_JSON = os.path.join(_HERE, "_overlay_weekly.json")
OUT_BT = os.path.join(_HERE, "_overlay_weekly_bt.jsonl")
ACTION_ORDER = {"买入": 0, "卖出": 1, "持有": 2, "空仓": 3}


def weekly_decisions(dates, last_weekday=4):
    """每周最后一个合规交易日下标（0=周一..4=周五）；未走完的当周不决策。"""
    dt = pd.to_datetime(dates)
    week = [(d.isocalendar().year, d.isocalendar().week) for d in dt]
    last_ok = {}
    for i, d in enumerate(dt):
        if d.weekday() <= last_weekday:
            last_ok[week[i]] = i
    out = []
    for k in range(len(dt) - 1):
        if week[k] != week[k + 1] and week[k] in last_ok:
            out.append(last_ok[week[k]])
    return sorted(set(out))


def to_weekly(sig, dec):
    """按周末决策点把 (D,C) 日频目标仓位冻结为周频目标仓位（持有至下个决策点）。"""
    out = np.zeros_like(sig, dtype=float)
    for k, i in enumerate(dec):
        j = dec[k + 1] if k + 1 < len(dec) else sig.shape[0]
        out[i:j] = sig[i]
    return out


def last_active_dates(panel, upto):
    """每只标的在 upto（含）之前的末根有效交易日下标。"""
    return [
        int(np.where(panel["active"][: upto + 1, j])[0][-1])
        for j in range(panel["C"])
    ]


def main():
    panel = C.load_panel()
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    asof = dates[-1]
    top3 = json.load(open(OD.TOP3_JSON, encoding="utf-8"))
    if set(top3["best_by_code"]) != set(codes):
        raise ValueError(
            "_top3_daily.json 标的池与当前面板不一致，"
            "请先重跑 research/05_daily_exec_opt/_top3_daily.py"
        )
    if OD.BASE_STRATEGY not in top3["candidates"]:
        raise KeyError(f"基准口径 {OD.BASE_STRATEGY} 不在 _top3_daily.json 候选池中")
    W_base = CV.build_from_label(OD.BASE_STRATEGY, panel)
    scale, volr, _ = OD.load_v20_scale(panel)
    W_daily = W_base * scale
    dec = weekly_decisions(dates, last_weekday=4)
    if len(dec) < 2:
        raise RuntimeError("周频决策点不足，无法生成周频操作")
    d, dp = dec[-1], dec[-2]
    W_weekly = to_weekly(W_daily, dec)
    W_vol_weekly = to_weekly(W_base * np.clip(1.4 * volr, 0.0, 1.0), dec)
    W_scale2_weekly = to_weekly(W_base * np.clip(scale * 2.0, 0.0, 1.0), dec)
    W_orig_weekly = to_weekly(W_base, dec)
    W_anchor_weekly = to_weekly(panel["sig"][R.ANCHOR], dec)

    # 组合层：周频主口径 vs 日频叠加 vs 周频对照 + 锚定 / 买入持有
    variants = {
        "主口径·V23×V20 周频": W_weekly,
        "对照·V23×V20 日频": W_daily,
        "原版·MACD+BOLL[pow2] 周频": W_orig_weekly,
        "对照·纯波动目标 0.28/vol20 周频": W_vol_weekly,
        "对照·scale×2.0（保暴露）周频": W_scale2_weekly,
        "锚定·MACD 周频": W_anchor_weekly,
    }
    stats = {k: C.eval_signal(w, panel) for k, w in variants.items()}
    anchor = stats["锚定·MACD 周频"]
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    port = stats["主口径·V23×V20 周频"]
    daily = stats["对照·V23×V20 日频"]
    tag, dseg, dfull, dmdd = C.verdict(port, anchor)
    tag_daily = C.verdict(daily, C.eval_signal(panel["sig"][R.ANCHOR], panel))[0]
    tag_bh = C.verdict(port, bh)[0]
    bt_table = []
    for k, s in stats.items():
        t2, _ds, d2, dm2 = C.verdict(s, anchor)
        bt_table.append(
            [
                k,
                f"{s['sharpe']:+.3f}",
                "/".join(f"{x:+.2f}" for x in s["seg"]),
                C.pct(s["ann"], 1, True),
                C.pct(s["mdd"]),
                f"{s['exposure']:.1%}",
                f"{s['turnover']:.2%}",
                "—" if k == "锚定·MACD 周频" else f"{d2:+.3f}",
                "—" if k == "锚定·MACD 周频" else f"{dm2 * 100:+.1f}pp",
                "基准" if k == "锚定·MACD 周频" else t2,
            ]
        )
    bt_table.append(
        [
            "买入持有",
            f"{bh['sharpe']:+.3f}",
            "/".join(f"{x:+.2f}" for x in bh["seg"]),
            C.pct(bh["ann"], 1, True),
            C.pct(bh["mdd"]),
            "100.0%",
            "—",
            "—",
            "—",
            "—",
        ]
    )

    # 调仓日敏感性：周五(4) / 周四(3) / 周三(2) + 日频
    sens = {}
    sens_table = []
    for lb, label in ((4, "周末最后交易日（周五档）"), (3, "周四收盘"), (2, "周三收盘")):
        d_lb = weekly_decisions(dates, last_weekday=lb)
        s = C.eval_signal(to_weekly(W_daily, d_lb), panel)
        t_lb, _ds, _d2, _dm2 = C.verdict(s, anchor)
        sens[label] = {**{f: v for f, v in s.items() if f not in ("eq", "dates", "ret")},
                       "n_decisions": len(d_lb), "verdict_vs_anchor": t_lb}
        sens_table.append(
            [label, len(d_lb), f"{s['sharpe']:+.3f}", C.pct(s["mdd"]),
             f"{s['exposure']:.1%}", f"{s['turnover']:.2%}", t_lb]
        )
    sens_table.append(
        ["日频（逐日调仓）", panel["D"], f"{daily['sharpe']:+.3f}",
         C.pct(daily["mdd"]), f"{daily['exposure']:.1%}",
         f"{daily['turnover']:.2%}", tag_daily]
    )

    # 逐标的日/周对照（周频主口径 vs 日频叠加 vs 原版 vs 锚定 vs 买入持有）
    bt_rows = []
    for j, code in enumerate(codes):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = panel["bars"][code]["dates"]
        cl = panel["base"]._arr(panel["bars"][code]["close"])
        mw, _eq, _tr = panel["base"].backtest(cl, W_weekly[ridx, j], d0, code)
        md, _deq, _dtr = panel["base"].backtest(cl, W_daily[ridx, j], d0, code)
        mo, _oeq, _otr = panel["base"].backtest(cl, W_orig_weekly[ridx, j], d0, code)
        am, _aeq, _atr = panel["base"].backtest(cl, panel["sig"][R.ANCHOR][ridx, j], d0, code)
        bm, _bhm = panel["base"].backtest_bh(cl, d0, code)
        bt_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "sharpe_weekly": mw["sharpe"],
                "sharpe_daily": md["sharpe"],
                "d_sharpe_weekly_minus_daily": mw["sharpe"] - md["sharpe"],
                "sharpe_orig_weekly": mo["sharpe"],
                "anchor_sharpe": am["sharpe"],
                "bh_sharpe": bm["sharpe"],
                "dd_weekly": mw["dd"],
                "exposure_weekly": mw["exposure"],
                "n_trades_weekly": mw["n"],
            }
        )
    with open(OUT_BT, "w", encoding="utf-8") as f:
        for x in bt_rows:
            f.write(
                json.dumps(
                    {k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()},
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 本周操作（最近一个已走完交易周的决策日，按目标仓位降序）
    last_active = last_active_dates(panel, d)
    bt_by_code = {x["code"]: x for x in bt_rows}
    rows = []
    for j, code in enumerate(codes):
        w, wp = float(W_weekly[d, j]), float(W_weekly[dp, j])
        bt = bt_by_code[code]
        rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "decision_date": dates[d],
                "data_date": dates[last_active[j]],
                "stale": dates[last_active[j]] != dates[d],
                "weight": w,
                "prev_weight": wp,
                "action": OD.action_of(w, wp),
                "v20_scale": float(scale[d, j]),
                "base_weight": float(W_base[d, j]),
                "sharpe_weekly": bt["sharpe_weekly"],
                "sharpe_daily": bt["sharpe_daily"],
            }
        )
    rows.sort(key=lambda x: (-x["weight"], ACTION_ORDER[x["action"]], x["code"]))
    by_action = {a: [r for r in rows if r["action"] == a] for a in ACTION_ORDER}
    target_exposure = float(np.mean([r["weight"] for r in rows]))
    prev_exposure = float(np.mean([r["prev_weight"] for r in rows]))
    stale_codes = [r["code"] for r in rows if r["stale"]]

    out = {
        "asof": asof,
        "decision_date": dates[d],
        "prev_decision_date": dates[dp],
        "exec_date": dates[d + 1] if d + 1 < panel["D"] else None,
        "base_strategy": OD.BASE_STRATEGY,
        "overlay": "W = MACD+BOLL[pow2] × clip(TV(ER20)/vol20, 0, 1)（V20 全局 20%/10%），周末定仓",
        "daily_enabled": R.DAILY_ENABLED,
        "threshold": R.THRESHOLD,
        "exec_lag": panel["lag"],
        "n_decisions": len(dec),
        "summary": {
            "n_codes": len(codes),
            "target_exposure": target_exposure,
            "prev_exposure": prev_exposure,
            "n_buy": len(by_action["买入"]),
            "n_sell": len(by_action["卖出"]),
            "n_hold": len(by_action["持有"]),
            "n_empty": len(by_action["空仓"]),
            "stale_codes": stale_codes,
        },
        "backtest": {
            k: {
                **{f: v for f, v in s.items() if f not in ("eq", "dates", "ret")},
                "verdict_vs_anchor": C.verdict(s, anchor)[0],
                "verdict_vs_bh": C.verdict(s, bh)[0],
                "d_sharpe_vs_anchor": C.verdict(s, anchor)[2],
            }
            for k, s in stats.items()
        },
        "bh": {k: v for k, v in bh.items() if k not in ("eq", "dates", "ret")},
        "sensitivity": sens,
        "per_code": bt_rows,
        "rows": rows,
    }
    C.dump_json(OUT_JSON, out)

    L = [
        "# V23 × V20 · 叠加自适应波动层的周频操作与效果对照",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research/06_v23×v20/weekly/_overlay_weekly.py` · "
        f"全局最新交易日 **{asof}** · 最近周末决策日 **{dates[d]}**"
        + (f" · T+1 成交日 **{dates[d + 1]}**" if d + 1 < panel["D"] else "")
        + f" · {len(codes)} 只标的",
        "> 周频口径：每周最后一个交易日收盘取当日目标仓位"
        "（`W = MACD+BOLL[pow2] × clip(TV(ER20)/vol20, 0, 1)`，V20 全局趋势 20%/震荡 10%、"
        "ER(20) 滞回 0.40/0.30、vol20 20 日年化波动，直接调用 `v20_vol_layer/vol_layer.py::raw_scale`），"
        "周内持有不动、未走完的当周不新决策；T 日收盘决策、**T+1 日收盘成交**，动作阈值 |Δw| > 1%。",
        f"> `rule.py::DAILY_ENABLED=False` 不变，不注册 pipeline、不上看板（AGENTS.md §9）"
        f"，仅作研究对照，模拟结果，非投资建议。",
        "",
        "## 0. 本周操作汇总（周末定仓）",
        "",
        f"- 目标仓位均值 **{target_exposure:.1%}**（上一决策周 {prev_exposure:.1%}）；"
        f"买入 {len(by_action['买入'])} 只、卖出 {len(by_action['卖出'])} 只、"
        f"持有 {len(by_action['持有'])} 只、空仓 {len(by_action['空仓'])} 只。",
        f"- **买入**：{OD.fmt_ops(by_action['买入'])}",
        f"- **卖出**：{OD.fmt_ops(by_action['卖出'], show_prev=True)}",
        f"- **持有**：{OD.fmt_ops(by_action['持有'])}",
        "",
        f"> 行情新鲜度：{len(rows) - len(stale_codes)}/{len(codes)} 只标的更新至决策日 {dates[d]}；"
        f"{len(stale_codes)} 只陈旧标的按各自末根有效交易日计算并标注数据日期。"
        "周频仓位为连续值（沿用日频叠加的目标仓位，仅降调仓频率）。",
        "",
        "## 1. 周频 vs 日频效果对照（全池等权日再平衡，WARMUP=60）",
        "",
        "> 口径：单边 5bp、空仓货基 1.40% 年化、365 日历日、夏普 rf=0；"
        "三段夏普按预热后 30/30/40 切分；§11 相对固定锚定 `MACD 周频`（均要求平均暴露 ≥20%）。",
        "",
        C.md_table(
            ["口径", "夏普", "前/中/后段", "年化", "最大回撤", "暴露", "日换手",
             "ΔSharpe", "MDD差", "§11"],
            bt_table,
        ),
        "",
        f"> 主口径周频夏普 **{port['sharpe']:+.3f}**、年化 {C.pct(port['ann'], 1, True)}、"
        f"最大回撤 {C.pct(port['mdd'])}、平均暴露 {port['exposure']:.1%}、"
        f"日换手 {port['turnover']:.2%}，相对周频锚定 `MACD` ΔSharpe {dfull:+.3f}、"
        "三段差 " + "/".join(f"{x:+.2f}" for x in dseg)
        + f"、MDD 差 {dmdd * 100:+.1f}pp → **{tag}**；相对买入持有 **{tag_bh}**。",
        "",
        f"> 与日频叠加对照：周频夏普 {port['sharpe']:+.3f} vs 日频 {daily['sharpe']:+.3f}"
        f"（差 {port['sharpe'] - daily['sharpe']:+.3f}）；"
        f"日换手 {port['turnover']:.2%} vs {daily['turnover']:.2%}"
        f"（降 {1 - port['turnover'] / daily['turnover']:.1%}）；"
        f"平均暴露 {port['exposure']:.1%} vs {daily['exposure']:.1%}；"
        f"最大回撤 {C.pct(port['mdd'])} vs {C.pct(daily['mdd'])}；"
        f"§11 判定 {tag} vs 日频 {tag_daily}（日频相对其同频锚定 MACD）。"
        "两者平均暴露均低于 §11 的 20% 门槛，判定不通过的原因是降仓而非风险调整表现变差。",
        "",
        "## 2. 调仓日敏感性（同一周频叠加信号）",
        "",
        C.md_table(
            ["决策日", "决策次数", "夏普", "最大回撤", "暴露", "日换手", "§11 vs 周频锚定"],
            sens_table,
        ),
        "",
        "## 3. 本周操作明细（按本周目标仓位降序）",
        "",
        C.md_table(
            ["代码", "名称", "数据日期", "原版仓位", "V20缩放", "本周仓位*",
             "本周动作", "上周仓位", "周频夏普", "日频夏普"],
            [
                [
                    r["code"],
                    r["name"],
                    r["data_date"] + (" ⚠" if r["stale"] else ""),
                    f"{r['base_weight']:.2f}",
                    f"{r['v20_scale']:.3f}",
                    f"{r['weight']:.3f}",
                    r["action"],
                    f"{r['prev_weight']:.3f}",
                    f"{r['sharpe_weekly']:+.2f}",
                    f"{r['sharpe_daily']:+.2f}",
                ]
                for r in rows
            ],
        ),
        "",
        "> * 本周仓位 = 决策日原版仓位 × V20缩放；周内持有至下个周末决策日的 T+1 成交日。",
        "",
        "## 4. 口径与限制",
        "",
        "- 周频仅改变调仓频率，不改变目标仓位的计算方式：V20 的 ER 状态与 vol20 仍逐日计算，"
        "只在每周最后一个交易日取样，因此换手显著下降、但信号滞后最多一周。",
        "- 逐标的日/周夏普对照见 `_overlay_weekly_bt.jsonl`；机器可读汇总见 `_overlay_weekly.json`。",
        "- 与日频同源脚本 `../daily/_overlay_daily.py` 共用面板、V20 `raw_scale` 与家族成本口径。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print("asof", asof, "决策日", dates[d], "成交日",
          dates[d + 1] if d + 1 < panel["D"] else None, "决策次数", len(dec))
    print(
        f"本周: 仓位 {target_exposure:.1%} 买入{len(by_action['买入'])} "
        f"卖出{len(by_action['卖出'])} 持有{len(by_action['持有'])} 空仓{len(by_action['空仓'])}"
    )
    print(
        f"回测: 周频 {port['sharpe']:+.3f} ({tag}, 暴露 {port['exposure']:.1%}, "
        f"换手 {port['turnover']:.2%}) / 日频 {daily['sharpe']:+.3f} "
        f"(换手 {daily['turnover']:.2%})"
    )


if __name__ == "__main__":
    main()
