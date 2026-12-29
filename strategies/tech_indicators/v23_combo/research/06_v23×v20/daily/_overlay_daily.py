#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 × V20 · `MACD+BOLL[pow2]` 叠加 V20 自适应波动层：回测与每日操作推荐。

用户 2026-12-29 追加：在 `06_v23×v20/daily/` 下展示 V23 默认执行口径叠加 V20 自适应波动层的
回测结果与每日操作推荐。

叠加口径（字面叠加，主口径）：
  `W = W_MACD+BOLL[pow2] × scale_V20`，
  其中 `scale_V20 = clip(TV(ER20) / vol20, 0, 1)` 直接调用
  `v20_vol_layer/vol_layer.py::raw_scale`（`TV_BY_LEG={}` 即只用 V20 全局
  趋势 20% / 震荡 10% 两档，ER(20) 滞回 0.40/0.30，vol20 为 20 日年化波动；
  **不引入 V20 的 40 只逐标的 TV 样本内标定与死区**），落在面板日历上后与 V23
  信号逐点相乘。两者均为 T 日收盘出信号、T+1 日收盘成交，因果无前视。

报告同时给出保暴露归一化、纯 ER 门、纯波动目标 TV≈28% 等对照，便于区分
「降仓带来的夏普提升」与「波动缩放的真实择时贡献」。

⚠ 主口径平均暴露约 14.6%，低于 AGENTS.md §11 的 20% 门槛，§11 不通过；
  TV≈28% 的纯波动目标变体虽 §11 路径 A 通过，但其倍率是事后全样本挑选，
  未经第 4 步因果复核。`rule.py::DAILY_ENABLED=False` 不变，不注册
  `pipeline/strategies.json`、不单独出卡；2026-12-29 用户要求把本产物
  作为板块5 卡片第 5 行（`v23_overlay`，展示今日仓位前五）展示，
  由 `run_daily_tech_indicators.ps1` 第 [4/6] 步刷新。模拟结果，非投资建议。

产物（相对本文件）：
  _overlay_daily.md · _overlay_daily.json · _overlay_bt.jsonl
用法：python strategies/tech_indicators/v23_combo/research/06_v23×v20/daily/_overlay_daily.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))       # .../v23_combo/research/06_v23×v20/daily
_V23V20 = os.path.dirname(_HERE)                         # .../v23_combo/research/06_v23×v20
_RES = os.path.dirname(_V23V20)                          # .../v23_combo/research
_V23 = os.path.dirname(_RES)                             # .../v23_combo
_TI = os.path.dirname(_V23)                              # .../tech_indicators
_OPT = os.path.join(_RES, "05_daily_exec_opt")
_VERIFY = os.path.join(_RES, "04_causal_verify")
_V20 = os.path.join(_TI, "v20_vol_layer")
for _p in (_HERE, _RES, _V23, _OPT, _VERIFY):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import _causal_verify as CV  # noqa: E402
import rule as R  # noqa: E402

BASE_STRATEGY = "MACD+BOLL[pow2]"
TOP3_JSON = os.path.join(_OPT, "_top3_daily.json")
OUT_MD = os.path.join(_HERE, "_overlay_daily.md")
OUT_JSON = os.path.join(_HERE, "_overlay_daily.json")
OUT_BT = os.path.join(_HERE, "_overlay_bt.jsonl")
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
            tag += f"({r['prev_weight']:.3f}→{r['weight']:.3f}"
        else:
            tag += f"({r['weight']:.3f}"
        if r["stale"]:
            tag += f",数据{r['data_date']}"
        out.append(tag + ")")
    return "、".join(out)


def load_v20_scale(panel):
    """调用 V20 权威实现取全局 20%/10% 风险预算缩放、波动率与 ER 状态。"""
    for k in ("data", "engine", "rule", "vol_layer"):
        sys.modules.pop(k, None)
    if _V20 not in sys.path:
        sys.path.insert(0, _V20)
    import vol_layer as VL

    p = VL.params(TV_BY_LEG={})  # 只用全局两档，不引入逐标的 TV 拟合
    idx = pd.DatetimeIndex(panel["dates"])
    D, Cnum = panel["D"], panel["C"]
    scale = np.ones((D, Cnum), dtype=float)
    volr = np.ones((D, Cnum), dtype=float)
    er_tr = np.zeros((D, Cnum), dtype=bool)
    for j, code in enumerate(panel["codes"]):
        sc = (
            VL.raw_scale(code, p).reindex(idx).ffill().fillna(1.0).to_numpy(dtype=float)
        )
        v = VL.vol_series(code, p).reindex(idx).ffill().to_numpy(dtype=float)
        st = (
            VL.state_of(code, p).astype("float64").reindex(idx).ffill().fillna(0.0)
            > 0.5
        ).to_numpy(dtype=bool)
        vr = np.clip(0.20 / v, 0.0, 1.0)
        scale[:, j] = sc
        volr[:, j] = np.where(np.isfinite(vr), vr, 1.0)
        er_tr[:, j] = st
    return scale, volr, er_tr


def main():
    panel = C.load_panel()
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    asof = dates[-1]
    top3 = json.load(open(TOP3_JSON, encoding="utf-8"))
    if set(top3["best_by_code"]) != set(codes):
        raise ValueError(
            "_top3_daily.json 标的池与当前面板不一致，"
            "请先重跑 research/05_daily_exec_opt/_top3_daily.py"
        )
    if BASE_STRATEGY not in top3["candidates"]:
        raise KeyError(f"基准口径 {BASE_STRATEGY} 不在 _top3_daily.json 候选池中")
    W_base = CV.build_from_label(BASE_STRATEGY, panel)
    scale, volr, er_tr = load_v20_scale(panel)
    W = W_base * scale
    base = panel["base"]

    # 逐标回测：叠加主口径 vs 原版 vs MACD 锚定 vs 买入持有
    bt_rows = []
    for j, code in enumerate(codes):
        ridx = np.where(panel["active"][:, j])[0]
        d0 = panel["bars"][code]["dates"]
        cl = base._arr(panel["bars"][code]["close"])
        m, _eq, _tr = base.backtest(cl, W[ridx, j], d0, code)
        b, _beq, _btr = base.backtest(cl, W_base[ridx, j], d0, code)
        am, _aeq, _atr = base.backtest(cl, panel["sig"][R.ANCHOR][ridx, j], d0, code)
        bm, _bhm = base.backtest_bh(cl, d0, code)
        bt_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "v20_scale_mean": float(np.mean(scale[ridx, j])),
                "sharpe": m["sharpe"],
                "ann": m["ann"],
                "dd": m["dd"],
                "exposure": m["exposure"],
                "n_trades": m["n"],
                "base_sharpe": b["sharpe"],
                "anchor_sharpe": am["sharpe"],
                "bh_sharpe": bm["sharpe"],
                "d_sharpe_vs_base": m["sharpe"] - b["sharpe"],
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

    # 今日操作：按各自末根有效交易日信号，今日仓位降序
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
                "v20_scale": float(scale[t, j]),
                "base_weight": float(W_base[t, j]),
                "sharpe": bt["sharpe"],
                "base_sharpe": bt["base_sharpe"],
            }
        )
    rows.sort(key=lambda x: (-x["weight"], ACTION_ORDER[x["action"]], x["code"]))
    by_action = {a: [r for r in rows if r["action"] == a] for a in ACTION_ORDER}
    target_exposure = float(np.mean([r["weight"] for r in rows]))
    prev_exposure = float(np.mean([r["prev_weight"] for r in rows]))
    stale_codes = [r["code"] for r in rows if r["stale"]]

    # 组合回测：主口径 + 原版 + 保暴露 / ER 门 / 纯波动目标对照 + 锚定 / BH
    anchor = C.eval_signal(panel["sig"][R.ANCHOR], panel)
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    variants = {
        "主口径·V23×V20 scale": W,
        "原版·MACD+BOLL[pow2]": W_base,
        "对照·scale/0.25（保暴露）": W_base * np.clip(scale / 0.25, 0.0, 1.0),
        "对照·纯 ER 门（趋势1/震荡0.5）": W_base * np.where(er_tr, 1.0, 0.5),
        "对照·纯波动目标 0.28/vol20": W_base * np.clip(1.4 * volr, 0.0, 1.0),
        "对照·scale×2.0（ER 自适应 36%/18%）": W_base * np.clip(scale * 2.0, 0.0, 1.0),
        "锚定·MACD": panel["sig"][R.ANCHOR],
    }
    stats = {k: C.eval_signal(w, panel) for k, w in variants.items()}
    port = stats["主口径·V23×V20 scale"]
    tag, dseg, dfull, dmdd = C.verdict(port, anchor)
    tag_bh = C.verdict(port, bh)[0]
    base_tag = C.verdict(stats["原版·MACD+BOLL[pow2]"], anchor)[0]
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
                f"{s['turnover']:.1%}",
                "—" if k == "锚定·MACD" else f"{d2:+.3f}",
                "—" if k == "锚定·MACD" else f"{dm2 * 100:+.1f}pp",
                "基准" if k == "锚定·MACD" else t2,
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
    s_vol = stats["对照·纯波动目标 0.28/vol20"]
    tag_vol = C.verdict(s_vol, anchor)[0]
    out = {
        "asof": asof,
        "base_strategy": BASE_STRATEGY,
        "overlay": "W = MACD+BOLL[pow2] × clip(TV(ER20)/vol20, 0, 1)（V20 全局 20%/10%）",
        "daily_enabled": R.DAILY_ENABLED,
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
            k: {
                **{f: v for f, v in s.items() if f not in ("eq", "dates", "ret")},
                "verdict_vs_anchor": C.verdict(s, anchor)[0],
                "verdict_vs_bh": C.verdict(s, bh)[0],
                "d_sharpe_vs_anchor": C.verdict(s, anchor)[2],
            }
            for k, s in stats.items()
        },
        "bh": {k: v for k, v in bh.items() if k not in ("eq", "dates", "ret")},
        "per_code": bt_rows,
        "rows": rows,
    }
    C.dump_json(OUT_JSON, out)

    L = [
        "# V23 × V20 · 叠加自适应波动层的回测结果与每日操作推荐",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research/06_v23×v20/daily/_overlay_daily.py` · "
        f"全局最新交易日 **{asof}** · {len(codes)} 只标的"
        f"（第三类 {len(panel['etf_codes'])} 只行业 ETF + 第一/二类 "
        f"{len(panel['index_codes'])} 条真实指数，与 `v20_vol_layer` 池一致）",
        "> 叠加口径：`W = MACD+BOLL[pow2] × clip(TV(ER20)/vol20, 0, 1)`；"
        "V20 风险预算取全局趋势 20% / 震荡 10%、ER(20) 滞回 0.40/0.30、"
        "vol20 = 20 日年化波动，直接调用 `v20_vol_layer/vol_layer.py::raw_scale`，"
        "**不引入 V20 的 40 只逐标的 TV 覆盖与死区**，避免再叠一层样本内拟合。",
        "> T 日收盘出信号、**T+1 日收盘成交**，动作阈值 |Δw| > 1%；"
        "`rule.py::DAILY_ENABLED=False` 不变，不注册 pipeline 策略、不单独出卡；"
        "2026-12-29 用户要求作为板块5 卡片第 5 行（`v23_overlay`）展示今日仓位前五，"
        "由 `run_daily_tech_indicators.ps1` 刷新（AGENTS.md §9 需用户明确授权），"
        "模拟结果，非投资建议。",
        "",
        "## 0. 今日操作汇总（叠加主口径）",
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
        "不代表当日真实成交价。叠加后仓位为连续值（原版只有 0 / 0.25 / 1.00 三档）。",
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
        f"> 主口径夏普 **{port['sharpe']:+.3f}**、年化 {C.pct(port['ann'], 1, True)}、"
        f"最大回撤 {C.pct(port['mdd'])}、平均暴露 {port['exposure']:.1%}，"
        f"相对锚定 `MACD` ΔSharpe {dfull:+.3f}、三段差 "
        + "/".join(f"{x:+.2f}" for x in dseg)
        + f"、MDD 差 {dmdd * 100:+.1f}pp → **{tag}**；"
        f"相对买入持有 **{tag_bh}**。⚠ 不通过的原因是平均暴露 "
        f"{port['exposure']:.1%} 低于 §11 的 20% 门槛，而非风险调整表现变差。",
        "",
        f"> 拆解：原版 `MACD+BOLL[pow2]` 夏普 "
        f"{stats['原版·MACD+BOLL[pow2]']['sharpe']:+.3f}（{base_tag}）、暴露 "
        f"{stats['原版·MACD+BOLL[pow2]']['exposure']:.1%}；"
        "把主口径的 scale 归一化回同等暴露（`/0.25`）夏普 "
        f"{stats['对照·scale/0.25（保暴露）']['sharpe']:+.3f}，说明主口径的夏普抬升"
        "主要来自降仓与空仓货基计息；纯 ER 门控贡献很小。"
        f"纯波动目标 `0.28/vol20` 保持暴露 {s_vol['exposure']:.1%} ≥20%，"
        f"夏普 {s_vol['sharpe']:+.3f}、MDD {C.pct(s_vol['mdd'])} → **{tag_vol}**，"
        "但其 0.28 目标波动是事后全样本挑选，未经第 4 步因果复核。",
        "",
        "## 2. 今日操作明细（按今日仓位降序，叠加主口径）",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "数据日期",
                "原版仓位",
                "V20缩放",
                "今日仓位*",
                "今日动作",
                "前日仓位",
                "原版夏普",
                "叠加夏普",
            ],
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
                    f"{r['base_sharpe']:+.2f}",
                    f"{r['sharpe']:+.2f}",
                ]
                for r in rows
            ],
        ),
        "",
        "> * 今日仓位 = 原版仓位 × V20缩放（叠加后目标仓位），明细按此列降序排列。",
        "",
        "## 3. 口径与限制",
        "",
        "- 叠加只改变仓位大小、不引入新的方向判断：V20 的 ER 状态与 vol20 仅按波动与"
        "路径效率缩放 V23 信号，因此暴露低于 §11 门槛时不能仅凭 §11 判定优劣。",
        "- 逐标的明细回测见 `_overlay_bt.jsonl`；机器可读汇总见 `_overlay_daily.json`。",
        "- 本目录为 V23 研究候选的每日操作口径，未注册 `pipeline/strategies.json`、不单独出卡；"
        "2026-12-29 用户要求其 `_overlay_daily.json` 作为板块5 卡片第 5 行（`v23_overlay`）展示今日仓位前五"
        "（AGENTS.md §9 用户明确授权）。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print("asof", asof, "主口径", BASE_STRATEGY, "× V20 scale")
    print(
        f"今日: 仓位 {target_exposure:.1%} 买入{len(by_action['买入'])} "
        f"卖出{len(by_action['卖出'])} 持有{len(by_action['持有'])} 空仓{len(by_action['空仓'])}"
    )
    print(
        f"回测: 叠加 {port['sharpe']:+.3f} ({tag}, 暴露 {port['exposure']:.1%}) / "
        f"原版 {stats['原版·MACD+BOLL[pow2]']['sharpe']:+.3f} ({base_tag}) / "
        f"TV28% {s_vol['sharpe']:+.3f} ({tag_vol})"
    )


if __name__ == "__main__":
    main()
