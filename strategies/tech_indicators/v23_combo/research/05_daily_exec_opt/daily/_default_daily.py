#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 默认执行口径 `MACD+BOLL[pow2]` 的每日推荐操作与回测。

用户 2026-12-29 决定：以 4 候选池中 §11 路径 A 通过的 `MACD+BOLL[pow2]`
（组合·仓位聚合，03 步 Top5 / agg 族最优）作为 V23 `daily/` 的默认执行口径，
全池 52 只标的统一套用该固定规则，**不再逐标的按全样本夏普选策略**
（逐标的最优策略仅作事后上界参照，列在对照表中）。

规则：`W = ((MACD信号 + BOLL信号) / 2)²`（0~1 连续仓位，与
`research/04_causal_verify/_causal_verify.py::build_from_label` 同实现）。

口径（与 `_top3_daily.py` 及家族权威源完全一致）：
  - 52 只标的（第三类 31 只行业 ETF + 第一/二类 21 条真实指数，同 `v20_vol_layer` 池）；
  - WARMUP=60、T 日收盘出信号 T+1 日收盘成交、单边 5bp、空仓货基 1.40%、
    365 日历日、夏普 rf=0（家族 `_cost.py`）；
  - 逐标按各自末根有效交易日的目标仓位变化判定动作（|Δw| > `rule.THRESHOLD` = 1%），
    陈旧标的标注数据日期，避免把缺行情误读成清仓信号；
  - 组合回测 = 全池等权日再平衡，附 §11 相对固定锚定 `MACD` 与买入持有的判定，
    以及 4 候选横向对照和事后逐标最优上界对照。

⚠ `rule.py::DAILY_ENABLED = False` 不变：研究产物，不进每日操作报告 / 调度
（AGENTS.md §9 / §11），不改任何生产参数。模拟结果，非投资建议。

产物（相对本文件）：
  _default_daily.md · _default_daily.json · _default_bt.jsonl
用法：python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/daily/_default_daily.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_OPT = os.path.dirname(_HERE)
_RES = os.path.dirname(_OPT)
_V23 = os.path.dirname(_RES)
_VERIFY = os.path.join(_RES, "04_causal_verify")
for _p in (_HERE, _RES, _V23, _OPT, _VERIFY):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import _causal_verify as CV  # noqa: E402
import rule as R  # noqa: E402

DEFAULT_STRATEGY = "MACD+BOLL[pow2]"
TOP3_JSON = os.path.join(_OPT, "_top3_daily.json")
OUT_MD = os.path.join(_HERE, "_default_daily.md")
OUT_JSON = os.path.join(_HERE, "_default_daily.json")
OUT_BT = os.path.join(_HERE, "_default_bt.jsonl")
ACTION_ORDER = {"买入": 0, "卖出": 1, "持有": 2, "空仓": 3}


def action_of(w, wp, thr=R.THRESHOLD):
    if w - wp > thr:
        return "买入"
    if wp - w > thr:
        return "卖出"
    return "持有" if w > thr else "空仓"


def fmt_ops(items, show_prev=False):
    if not items:
        return "—"
    out = []
    for r in items:
        tag = f"{r['code']} {r['name']}"
        if show_prev:
            tag += f"({r['prev_weight']:.2f}→{r['weight']:.2f}"
        else:
            tag += f"({r['weight']:.2f}"
        if r["stale"]:
            tag += f",数据{r['data_date']}"
        out.append(tag + ")")
    return "、".join(out)


def main():
    panel = C.load_panel()
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    asof = dates[-1]
    top3 = json.load(open(TOP3_JSON, encoding="utf-8"))
    if top3["asof"] != asof or set(top3["best_by_code"]) != set(codes):
        raise ValueError(
            f"_top3_daily.json 与当前面板不一致（{top3['asof']} vs {asof}），"
            "请先重跑 research/05_daily_exec_opt/_top3_daily.py"
        )
    if DEFAULT_STRATEGY not in top3["candidates"]:
        raise KeyError(f"默认执行口径 {DEFAULT_STRATEGY} 不在 _top3_daily.json 候选池中")
    cands = top3["candidates"]
    signals = {k: panel["sig"][k] for k in top3["singles"]}
    for lab in top3["combos"]:
        signals[lab] = CV.build_from_label(lab, panel)
    W = signals[DEFAULT_STRATEGY]
    base = panel["base"]

    # 逐标回测：默认执行口径 vs MACD 锚定 vs 买入持有（另附事后逐标最优作参照）
    bt_rows = []
    for j, code in enumerate(codes):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = panel["bars"][code]["dates"]
        cl = base._arr(panel["bars"][code]["close"])
        m, _eq, _tr = base.backtest(cl, W[ridx, j], d0, code)
        am, _aeq, _atr = base.backtest(cl, panel["sig"][R.ANCHOR][ridx, j], d0, code)
        bm, _beq = base.backtest_bh(cl, d0, code)
        bt_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "sharpe": m["sharpe"],
                "ann": m["ann"],
                "dd": m["dd"],
                "exposure": m["exposure"],
                "n_trades": m["n"],
                "anchor_sharpe": am["sharpe"],
                "bh_sharpe": bm["sharpe"],
                "d_sharpe_vs_anchor": m["sharpe"] - am["sharpe"],
                "best_ref": top3["best_by_code"][code],
            }
        )
    with open(OUT_BT, "w", encoding="utf-8") as f:
        for x in bt_rows:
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

    # 今日操作：按各自末根有效交易日信号，逐行与 _top3_daily.json 的候选绩效交叉校验
    rows = []
    for j, code in enumerate(codes):
        act_rows = np.where(panel["active"][:, j])[0]
        t = int(act_rows[-1])
        tp = int(act_rows[-2]) if len(act_rows) > 1 else t
        w, wp = float(W[t, j]), float(W[tp, j])
        bt = next(x for x in bt_rows if x["code"] == code)
        rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "data_date": dates[t],
                "stale": dates[t] != asof,
                "weight": w,
                "prev_weight": wp,
                "action": action_of(w, wp),
                "sharpe": bt["sharpe"],
                "anchor_sharpe": bt["anchor_sharpe"],
                "best_ref": bt["best_ref"],
            }
        )
    rows.sort(key=lambda x: (-x["weight"], ACTION_ORDER[x["action"]], x["code"]))
    by_action = {a: [r for r in rows if r["action"] == a] for a in ACTION_ORDER}
    target_exposure = float(np.mean([r["weight"] for r in rows]))
    prev_exposure = float(np.mean([r["prev_weight"] for r in rows]))
    stale_codes = [r["code"] for r in rows if r["stale"]]

    # 组合回测：默认执行口径 + 其余候选 + 事后逐标最优上界 + 锚定 / BH
    port = C.eval_signal(W, panel)
    anchor = C.eval_signal(panel["sig"][R.ANCHOR], panel)
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    tag, dseg, dfull, dmdd = C.verdict(port, anchor)
    tag_bh = C.verdict(port, bh)[0]
    W_best = np.zeros((panel["D"], panel["C"]), dtype=float)
    for j, code in enumerate(codes):
        W_best[:, j] = signals[top3["best_by_code"][code]][:, j]
    best_ref = C.eval_signal(W_best, panel)

    def stat_row(label, s, d_sh, d_mdd, verdict):
        return [
            label,
            f"{s['sharpe']:+.3f}",
            "/".join(f"{x:+.2f}" for x in s["seg"]),
            C.pct(s["ann"], 1, True),
            C.pct(s["mdd"]),
            f"{s['exposure']:.1%}",
            f"{s['turnover']:.1%}",
            f"{d_sh:+.3f}" if np.isfinite(d_sh) else "—",
            f"{d_mdd * 100:+.1f}pp" if np.isfinite(d_mdd) else "—",
            verdict,
        ]

    bt_table = [
        stat_row(f"默认执行口径·{DEFAULT_STRATEGY}", port, dfull, dmdd, tag),
    ]
    for lab in cands:
        if lab == DEFAULT_STRATEGY:
            continue
        s = C.eval_signal(signals[lab], panel)
        t2, _ds, d2, dm2 = C.verdict(s, anchor)
        bt_table.append(
            stat_row(
                f"固定·{lab}" + ("（锚定）" if lab == R.ANCHOR else ""),
                s,
                0.0 if lab == R.ANCHOR else d2,
                0.0 if lab == R.ANCHOR else dm2,
                "基准" if lab == R.ANCHOR else t2,
            )
        )
    bt_table += [
        stat_row("事后逐标最优（上界参照）", best_ref, np.nan, np.nan, "含选择偏差"),
        stat_row("买入持有", bh, np.nan, np.nan, "—"),
    ]

    out = {
        "asof": asof,
        "default_strategy": DEFAULT_STRATEGY,
        "formula": "((MACD + BOLL) / 2)^2",
        "source": "strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_top3_daily.json",
        "daily_enabled": R.DAILY_ENABLED,
        "candidates": cands,
        "threshold": R.THRESHOLD,
        "exec_lag": panel["lag"],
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
            "default": {
                **{k: v for k, v in port.items() if k not in ("eq", "dates", "ret")},
                "verdict_vs_anchor": tag,
                "verdict_vs_bh": tag_bh,
                "d_seg_vs_anchor": dseg,
                "d_sharpe_vs_anchor": dfull,
                "d_mdd_vs_anchor": dmdd,
            },
            "anchor": {
                k: v for k, v in anchor.items() if k not in ("eq", "dates", "ret")
            },
            "bh": {k: v for k, v in bh.items() if k not in ("eq", "dates", "ret")},
            "best_ref": {
                k: v for k, v in best_ref.items() if k not in ("eq", "dates", "ret")
            },
            "per_code": bt_rows,
        },
        "rows": rows,
    }
    C.dump_json(OUT_JSON, out)

    L = [
        "# V23 · 默认执行口径 `MACD+BOLL[pow2]` 每日推荐操作与回测",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/daily/_default_daily.py` · "
        f"全局最新交易日 **{asof}** · {len(codes)} 只标的"
        f"（第三类 {len(panel['etf_codes'])} 只行业 ETF + 第一/二类 "
        f"{len(panel['index_codes'])} 条真实指数，与 `v20_vol_layer` 池一致）",
        "> 用户 2026-12-29 决定：全池 52 只标的统一以固定规则 "
        "`MACD+BOLL[pow2]` = `((MACD信号+BOLL信号)/2)²` 作为默认执行口径，"
        "不再逐标的按全样本夏普选策略；逐标的最优策略仅作事后上界参照。",
        "> T 日收盘出信号、**T+1 日收盘成交**，动作阈值 |Δw| > 1%；"
        "`rule.py::DAILY_ENABLED=False` 不变，研究产物，不进每日操作报告 / 调度"
        "（AGENTS.md §9 / §11），模拟结果，非投资建议。",
        "",
        "## 0. 今日操作汇总",
        "",
        f"- 目标仓位均值 **{target_exposure:.1%}**（前一根活跃日均值 {prev_exposure:.1%}）；"
        f"买入 {len(by_action['买入'])} 只、卖出 {len(by_action['卖出'])} 只、"
        f"持有 {len(by_action['持有'])} 只、空仓 {len(by_action['空仓'])} 只。",
        f"- **买入**：{fmt_ops(by_action['买入'])}",
        f"- **卖出**：{fmt_ops(by_action['卖出'], show_prev=True)}",
        f"- **持有**：{fmt_ops(by_action['持有'])}",
        "",
        f"> 行情新鲜度：{len(rows) - len(stale_codes)}/{len(codes)} 只标的更新至 {asof}；"
        f"{len(stale_codes)} 只陈旧标的按各自末根有效交易日计算并标注数据日期，"
        "不代表当日真实成交价。",
        "",
        "## 1. 组合回测结果（全池等权日再平衡，WARMUP=60）",
        "",
        "> 口径：单边 5bp、空仓货基 1.40% 年化、365 日历日、夏普 rf=0；"
        "三段夏普按预热后 30/30/40 切分；§11 相对固定锚定 `MACD`（均要求平均暴露 ≥20%）。",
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
                "§11",
            ],
            bt_table,
        ),
        "",
        f"> 默认执行口径夏普 **{port['sharpe']:+.3f}**、年化 "
        f"{C.pct(port['ann'], 1, True)}、最大回撤 {C.pct(port['mdd'])}、"
        f"平均暴露 {port['exposure']:.1%}、日换手 {port['turnover']:.1%}，"
        f"相对锚定 `{R.ANCHOR}` ΔSharpe {dfull:+.3f}、三段差 "
        + "/".join(f"{x:+.2f}" for x in dseg)
        + f"、MDD 差 {dmdd * 100:+.1f}pp → **{tag}**；"
        f"相对买入持有（{bh['sharpe']:+.3f}）**{tag_bh}**。",
        "",
        f"> 事后逐标最优上界夏普 {best_ref['sharpe']:+.3f}（暴露 {best_ref['exposure']:.1%}），"
        "由全样本逐标的夏普选优得到，含严重选择偏差，仅用于衡量默认固定规则的差距；"
        "逐标适配分布见 `research/05_daily_exec_opt/_top3_daily.md`。",
        "",
        "## 2. 今日操作明细（默认执行口径 `MACD+BOLL[pow2]`）",
        "",
        C.md_table(
            ["代码", "名称", "数据日期", "前日仓位", "今日仓位", "今日动作", "本策略夏普", "MACD夏普", "事后最优参照",],
            [
                [
                    r["code"],
                    r["name"],
                    r["data_date"] + (" ⚠" if r["stale"] else ""),
                    f"{r['prev_weight']:.2f}",
                    f"{r['weight']:.2f}",
                    r["action"],
                    f"{r['sharpe']:+.2f}",
                    f"{r['anchor_sharpe']:+.2f}",
                    r["best_ref"],
                ]
                for r in rows
            ],
        ),
        "",
        "## 3. 口径与限制",
        "",
        "- 默认执行口径 `MACD+BOLL[pow2]` 是 `_top3_daily.json` 的 4 个候选之一，"
        "在 03 步为 agg 族最优、全样本 §11 路径 A 通过；按用户指令跳过第 4 步因果复核。",
        "- 逐标的明细回测见 `_default_bt.jsonl`；机器可读汇总见 `_default_daily.json`。",
        "- 标的池 52 只（31 只行业 ETF + 21 条真实指数），真实指数无成交量、VOL 信号恒为 0；"
        "面板 T 日收盘出信号、T+1 日收盘成交。",
        "- 本目录为 V23 研究候选的每日操作口径，未注册 `pipeline/strategies.json`，"
        "不进每日操作报告 / 调度（AGENTS.md §9 / §11）。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print("asof", asof, "默认执行口径", DEFAULT_STRATEGY)
    print(
        f"今日: 仓位 {target_exposure:.1%} 买入{len(by_action['买入'])} "
        f"卖出{len(by_action['卖出'])} 持有{len(by_action['持有'])} 空仓{len(by_action['空仓'])}"
    )
    print(
        f"回测: 默认 {port['sharpe']:+.3f} ({tag}) / 锚定 {anchor['sharpe']:+.3f} "
        f"/ BH {bh['sharpe']:+.3f} / 事后逐标最优 {best_ref['sharpe']:+.3f}"
    )


if __name__ == "__main__":
    main()
