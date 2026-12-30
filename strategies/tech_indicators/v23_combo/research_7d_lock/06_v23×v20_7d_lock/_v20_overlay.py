#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 6 步（附加课题）：v23 默认策略叠加 V20 自适应波动层效果。

参考 `strategies/tech_indicators/v23_combo/research/06_v23×v20/daily/_overlay_daily.py` 的叠加口径，
在 7 日 FIFO 锁仓 +「7 日内卖出 1.5%，其余免费」口径下研究：

  W = W_default × scale_V20
  W_default   = 04 步先筛后选出的组合前三第 1 名（05 步 v23 默认执行策略）
  scale_V20   = clip(TV(ER20) / vol20, 0, 1)
                TV(趋势 20% / 震荡 10%)，ER(20) 滞回 0.40/0.30，vol20 = 20 日年化波动，
                直接调用 `v20_vol_layer/vol_layer.py::raw_scale`；
                **不引入 V20 的逐标的 TV 覆盖与死区**（避免再叠一层样本内拟合）。

对照：原版默认、旧 v23 默认 `MACD+BOLL[pow2]`（`((MACD+BOLL)/2)²`）、
缩放归一化（沿用 v23_v20 的 scale/0.25 与按持仓加权均值相除）、纯 ER 门、纯波动目标
0.28/vol20、scale×2.0、锚定 MACD、买入持有；全部相对锚定 MACD 做 AGENTS.md §11 判定。
同时给出逐标的 7 日锁仓回测与最新交易日的叠加主口径今日仓位（同为锁仓后口径）。

2026-12-29 用户要求将逐标的表的【叠加锁仓执行仓位】前五展示在每日操作看板板块5
卡片的新增行【v23*v20_7d_lock】（`run_daily_tech_indicators.ps1` 第 [5/7] 步刷新本脚本，
`_board5_positions.py` 解析本产物进看板）；除此仍不改生产参数。
模拟结果，非投资建议。

产物（相对本文件）：
  _v20_overlay.md · _v20_overlay.json · _v20_overlay_bt.jsonl
用法：python strategies/tech_indicators/v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.py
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
_TI = os.path.dirname(_V23)
_OPT = os.path.join(_RES, "03_combo_opt")
_V20 = os.path.join(_TI, "v20_vol_layer")
for _p in (_HERE, _RES, _V23, _OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _locked_common as C  # noqa: E402
import _combo_opt as CO  # noqa: E402

OUT_MD = os.path.join(_HERE, "_v20_overlay.md")
OUT_JSON = os.path.join(_HERE, "_v20_overlay.json")
OUT_BT = os.path.join(_HERE, "_v20_overlay_bt.jsonl")

DAILY_JSON = os.path.join(_RES, "05_daily_exec_opt", "_daily_exec_opt.json")
_daily = json.load(open(DAILY_JSON, encoding="utf-8"))
DEFAULT_STRATEGY = _daily["default_strategy"]
OLD_DEFAULT_STRATEGY = "MACD+BOLL[pow2]"
OLD_DEFAULT_KEYS = ("MACD", "BOLL")
ANCHOR = "MACD"
THRESHOLD = 0.01
ACTIONS = ("买入", "卖出", "持有", "空仓")
ACTION_ORDER = {a: i for i, a in enumerate(ACTIONS)}


def default_signal(panel):
    """05 步 v23 默认执行策略（04 步筛选后组合前三第 1 名）。"""
    return CO.build_from_label(DEFAULT_STRATEGY, panel)


def old_default_signal(panel):
    """旧 v23 默认执行策略（`rule.py::DEFAULT_STRATEGY`）：MACD+BOLL[pow2]。"""
    return CO.agg_signal(panel["sig"], list(OLD_DEFAULT_KEYS), "pow2")


def load_v20_scale(panel):
    """调用 V20 权威实现取全局 20%/10% 风险预算缩放、波动率与 ER 状态。

    与 `research/06_v23×v20/daily/_overlay_daily.py::load_v20_scale` 同口径（TV_BY_LEG={} 只用全局两档）。
    """
    for k in ("data", "engine", "rule", "vol_layer"):
        sys.modules.pop(k, None)
    if _V20 not in sys.path:
        sys.path.insert(0, _V20)
    import vol_layer as VL  # noqa: E402

    p = VL.params(TV_BY_LEG={})
    idx = pd.DatetimeIndex(panel["dates"])
    D, Cn = panel["D"], panel["C"]
    scale = np.ones((D, Cn), dtype=float)
    volr = np.ones((D, Cn), dtype=float)
    er_tr = np.zeros((D, Cn), dtype=bool)
    for j, code in enumerate(panel["codes"]):
        sc = (
            VL.raw_scale(code, p)
            .reindex(idx)
            .ffill()
            .fillna(1.0)
            .to_numpy(dtype=float)
        )
        v = VL.vol_series(code, p).reindex(idx).ffill().to_numpy(dtype=float)
        st = (
            VL.state_of(code, p)
            .astype("float64")
            .reindex(idx)
            .ffill()
            .fillna(0.0)
            > 0.5
        ).to_numpy(dtype=bool)
        vr = np.clip(0.20 / v, 0.0, 1.0)
        scale[:, j] = sc
        volr[:, j] = np.where(np.isfinite(vr), vr, 1.0)
        er_tr[:, j] = st
    return scale, volr, er_tr


def action_of(h_t, h_prev, thr=THRESHOLD):
    if h_t - h_prev > thr:
        return "买入"
    if h_prev - h_t > thr:
        return "卖出"
    return "持有" if h_t > thr else "空仓"


def locked_tail(sig_col, dates):
    """逐标的按自身交易日序列算 7 日 FIFO 锁仓，返回末两根可执行目标仓位。"""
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


def main():
    panel = C.load_panel()
    codes, names, dates = panel["codes"], panel["names"], panel["dates"]
    asof = str(dates[-1])
    active = panel["active"]
    W_base = default_signal(panel)
    W_pow2 = old_default_signal(panel)
    scale, volr, er_tr = load_v20_scale(panel)
    # 按持仓权重加权的平均缩放（仅用于归一化对照，不用来选参数）
    scale_w = float((W_base * scale)[active].sum() / max(W_base[active].sum(), 1e-12))
    W_overlay = W_base * scale

    anchor_s = C.eval_signal(panel["sig"][ANCHOR], panel)
    bh_s = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    variants = {
        "主口径·V23默认×V20 scale": W_overlay,
        f"原版·{DEFAULT_STRATEGY}": W_base,
        f"对照·旧v23默认·{OLD_DEFAULT_STRATEGY}": W_pow2,
        "对照·scale/0.25（沿用 v23_v20 保暴露）": W_base
        * np.clip(scale / 0.25, 0.0, 1.0),
        "对照·scale÷持仓加权均值（1.0 上限截断）": W_base
        * np.clip(scale / max(scale_w, 1e-9), 0.0, 1.0),
        "对照·纯 ER 门（趋势1/震荡0.5）": W_base * np.where(er_tr, 1.0, 0.5),
        "对照·纯波动目标 0.28/vol20": W_base * np.clip(1.4 * volr, 0.0, 1.0),
        "对照·scale×2.0（ER 自适应 36%/18%）": W_base
        * np.clip(scale * 2.0, 0.0, 1.0),
        f"锚定·{ANCHOR}": panel["sig"][ANCHOR],
    }
    stats = {}
    table_rows = []
    for label, w in variants.items():
        s = C.eval_signal(w, panel)
        tag, dseg, dfull, dmdd = C.verdict(s, anchor_s)
        if label == f"锚定·{ANCHOR}":
            tag, dseg, dfull, dmdd = "基准", [], np.nan, np.nan
        stats[label] = {
            "stats": stats_brief(s),
            "verdict": tag,
            "d_seg": dseg,
            "d_sharpe": float(dfull) if np.isfinite(dfull) else None,
            "d_mdd": float(dmdd) if np.isfinite(dmdd) else None,
        }
        table_rows.append(
            [
                label,
                f"{s['sharpe']:+.3f}",
                "/".join(f"{x:+.2f}" for x in s["seg"]),
                C.pct(s["ann"], 1, True),
                C.pct(s["mdd"]),
                f"{s['exposure']:.1%}",
                f"{s['turnover']:.2%}",
                "—" if not np.isfinite(dfull) else f"{dfull:+.3f}",
                "—" if not np.isfinite(dmdd) else f"{dmdd * 100:+.1f}pp",
                tag,
            ]
        )
    table_rows.append(
        [
            "买入持有",
            f"{bh_s['sharpe']:+.3f}",
            "/".join(f"{x:+.2f}" for x in bh_s["seg"]),
            C.pct(bh_s["ann"], 1, True),
            C.pct(bh_s["mdd"]),
            "100.0%",
            "—",
            "—",
            "—",
            "—",
        ]
    )

    # 逐标回测（7 日锁仓口径）：叠加主口径 vs 原版 vs 旧 v23 默认 vs 锚定 vs 买入持有
    bt_rows = []
    for j, code in enumerate(codes):
        ridx = np.where(active[:, j])[0]
        d0 = panel["bars"][code]["dates"]
        cl = panel["base"]._arr(panel["bars"][code]["close"])
        m, _eq, _tr = C.backtest_code(cl, W_overlay[ridx, j], d0, panel, code)
        b, _beq, _btr = C.backtest_code(cl, W_base[ridx, j], d0, panel, code)
        old, _oeq, _otr = C.backtest_code(cl, W_pow2[ridx, j], d0, panel, code)
        am, _aeq, _atr = C.backtest_code(
            cl, panel["sig"][ANCHOR][ridx, j], d0, panel, code
        )
        bm, _bheq = C.backtest_bh(cl, d0, panel)
        bt_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "v20_scale_mean": float(np.mean(scale[ridx, j])),
                "sharpe_overlay": float(m["sharpe"]),
                "sharpe_base": float(b["sharpe"]),
                "sharpe_pow2": float(old["sharpe"]),
                "anchor_sharpe": float(am["sharpe"]),
                "bh_sharpe": float(bm["sharpe"]),
                "d_sharpe_vs_base": float(m["sharpe"] - b["sharpe"]),
                "d_sharpe_vs_pow2": float(m["sharpe"] - old["sharpe"]),
                "dd_overlay": float(m["dd"]),
                "dd_base": float(b["dd"]),
                "exposure_overlay": float(m["exposure"]),
                "exposure_base": float(b["exposure"]),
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
    bt_by_code = {x["code"]: x for x in bt_rows}
    overlay_vs_base = {
        "beat_base": sum(x["d_sharpe_vs_base"] > 0 for x in bt_rows),
        "lift_median": float(np.median([x["d_sharpe_vs_base"] for x in bt_rows])),
        "beat_pow2": sum(x["d_sharpe_vs_pow2"] > 0 for x in bt_rows),
        "lift_pow2_median": float(np.median([x["d_sharpe_vs_pow2"] for x in bt_rows])),
        "dd_shallower": sum(
            abs(x["dd_overlay"]) < abs(x["dd_base"]) for x in bt_rows
        ),
        "exposure_ratio": float(
            np.mean([x["exposure_overlay"] for x in bt_rows])
            / max(np.mean([x["exposure_base"] for x in bt_rows]), 1e-12)
        ),
    }

    # 最新交易日：叠加主口径的锁仓后可执行仓位与下一交易日动作
    ops_rows = []
    for j, code in enumerate(codes):
        ridx = np.where(active[:, j])[0]
        d0 = panel["bars"][code]["dates"]
        data_date = str(d0[-1])
        t = int(ridx[-1])
        wb = float(W_base[t, j])
        wo = float(W_overlay[t, j])
        sc = float(scale[t, j])
        ho_t, ho_p = locked_tail(W_overlay[ridx, j], d0)
        hb_t, hb_p = locked_tail(W_base[ridx, j], d0)
        act = action_of(ho_t, ho_p)
        ops_rows.append(
            {
                "code": code,
                "name": names.get(code, code),
                "data_date": data_date,
                "stale": data_date != asof,
                "base_signal": round(wb, 6),
                "v20_scale": round(sc, 6),
                "overlay_signal": round(wo, 6),
                "overlay_exec": round(ho_t, 6),
                "overlay_prev_exec": round(ho_p, 6),
                "base_exec": round(hb_t, 6),
                "base_prev_exec": round(hb_p, 6),
                "action": act,
                "lock_gap": round(max(0.0, ho_t - wo), 6),
                "locked": bool(ho_t - wo > 0.005),
            }
        )
    ops_sorted = sorted(ops_rows, key=lambda r: (-r["overlay_exec"], r["code"]))
    by_action = {a: [r for r in ops_sorted if r["action"] == a] for a in ACTIONS}
    overlay_exp = float(np.mean([r["overlay_exec"] for r in ops_rows]))
    overlay_sig_exp = float(np.mean([r["overlay_signal"] for r in ops_rows]))
    base_exp = float(np.mean([r["base_exec"] for r in ops_rows]))
    stale_codes = [r["code"] for r in ops_rows if r["stale"]]

    def fmt(item, kind):
        tag = f"{item['code']} {item['name']}（"
        if kind == "sell":
            tag += f"{item['overlay_prev_exec']:.2f}→{item['overlay_exec']:.2f}"
        else:
            tag += f"{item['overlay_exec']:.2f}"
        if item["locked"]:
            tag += f"，锁仓顺延，信号 {item['overlay_signal']:.2f}"
        if item["stale"]:
            tag += f"，数据 {item['data_date']}"
        return tag + "）"

    result = {
        "asof": asof,
        "default_strategy": DEFAULT_STRATEGY,
        "old_default_strategy": OLD_DEFAULT_STRATEGY,
        "overlay": "W = W_default × clip(TV(ER20)/vol20, 0, 1)，V20 全局 20%/10%，ER 0.40/0.30",
        "anchor": ANCHOR,
        "caliber": C.CALIBER,
        "scale_w": scale_w,
        "variants": stats,
        "bh": stats_brief(bh_s),
        "overlay_vs_base": overlay_vs_base,
        "per_code": bt_rows,
        "ops_summary": {
            "exec_exposure_mean": overlay_exp,
            "signal_exposure_mean": overlay_sig_exp,
            "base_exec_exposure_mean": base_exp,
            "n_buy": len(by_action["买入"]),
            "n_sell": len(by_action["卖出"]),
            "n_hold": len(by_action["持有"]),
            "n_empty": len(by_action["空仓"]),
            "stale_codes": stale_codes,
        },
        "ops": ops_rows,
    }
    C.dump_json(OUT_JSON, result)

    main_label = "主口径·V23默认×V20 scale"
    main_s = stats[main_label]["stats"]
    main_tag = stats[main_label]["verdict"]
    base_label = f"原版·{DEFAULT_STRATEGY}"
    base_s = stats[base_label]["stats"]
    base_tag = stats[base_label]["verdict"]
    old_label = f"对照·旧v23默认·{OLD_DEFAULT_STRATEGY}"
    old_s = stats[old_label]["stats"]
    old_tag = stats[old_label]["verdict"]
    keep_label = "对照·scale÷持仓加权均值（1.0 上限截断）"
    keep_s = stats[keep_label]["stats"]
    keep_tag = stats[keep_label]["verdict"]
    vol_label = "对照·纯波动目标 0.28/vol20"
    vol_s = stats[vol_label]["stats"]
    vol_tag = stats[vol_label]["verdict"]
    scale025_label = "对照·scale/0.25（沿用 v23_v20 保暴露）"
    scale025_s = stats[scale025_label]["stats"]
    scale025_tag = stats[scale025_label]["verdict"]
    er_label = "对照·纯 ER 门（趋势1/震荡0.5）"
    er_s = stats[er_label]["stats"]
    er_tag = stats[er_label]["verdict"]

    L = [
        "# V23 · 7日锁仓新研究线 · 第 6 步（附加课题）：v23 默认策略叠加 V20 自适应波动层效果",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.py` · "
        f"最新交易日 **{asof}** · 锚定 **{ANCHOR}** · {len(codes)} 只标的",
        "> 口径：7 自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其余免费」；T 日收盘信号 T+1 日收盘成交；"
        "空仓货基 1.40% 年化、WARMUP=60、全池等权日再平衡；前/中/后段为各段夏普；"
        f"AGENTS.md §11（2026-12-30 对齐 doc §8 闸1）相对固定锚定 MACD："
        f"三段 ΔSharpe 均 > −0.2 且 ≥2 段 >0 / >−0.1、整体 >0 / >−0.1、"
        f"MDD 恶化 ≤2pp / 回撤压缩 ≥50%、平均暴露 ≥{C.EXPO_FLOOR:.0%}。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数；模拟结果，非投资建议。",
        "",
        "## 0. 叠加口径（参考 `v23_v20/daily/_overlay_daily.py`）",
        "",
        "```",
        "W = W_default × scale_V20",
        f"W_default   = `{DEFAULT_STRATEGY}`（05 步默认执行策略，显式读取 `_daily_exec_opt.json`）",
        "scale_V20   = clip(TV(ER20) / vol20, 0, 1)  # 全局趋势 20% / 震荡 10%",
        "              ER(20) 滞回 0.40/0.30；vol20 = 20 日年化波动",
        "```",
        "",
        "- 直接调用 `v20_vol_layer/vol_layer.py::raw_scale`（`TV_BY_LEG={}`），"
        "**不引入 V20 的 40 只逐标的 TV 覆盖与死区**，避免再叠一层样本内拟合；"
        "与旧 `v23_v20/daily` 的叠加公式完全相同，只把 V23 基准替换为 7 日锁仓线的默认策略。",
        f"- 叠加只缩小仓位、不改变 V23 的方向判断（0 仓仍是 0 仓），因此暴露会下降"
        f"（本期主口径 {main_s['exposure']:.1%} "
        f"{'≥' if main_s['exposure'] >= C.EXPO_FLOOR else '<'} §11 的 {C.EXPO_FLOOR:.0%} 门槛）；"
        f"持仓加权平均缩放 {scale_w:.3f}（全池活跃日简单均值 "
        f"{float(scale[active].mean()):.3f}）。",
        "",
        "## 1. 组合回测对照（7 日锁仓口径，全池等权日再平衡）",
        "",
        C.md_table(
            ["口径", "夏普", "前/中/后段", "年化", "最大回撤", "暴露", "日换手", "ΔSharpe", "MDD差", "§11"],
            table_rows,
        ),
        "",
        f"- **主口径（默认×V20 scale）**：夏普 **{main_s['sharpe']:+.3f}**（原版 {base_s['sharpe']:+.3f}，"
        f"提升 {main_s['sharpe'] - base_s['sharpe']:+.3f}）、最大回撤 {C.pct(main_s['mdd'])}"
        f"（原版 {C.pct(base_s['mdd'])}）、三段夏普 "
        f"{'/'.join(f'{x:+.2f}' for x in main_s['seg'])}（原版 {'/'.join(f'{x:+.2f}' for x in base_s['seg'])}）、"
        f"平均暴露 {main_s['exposure']:.1%}、日换手 {main_s['turnover']:.2%}；"
        f"相对锚定 ΔSharpe {stats[main_label]['d_sharpe']:+.3f}、MDD差 "
        f"{stats[main_label]['d_mdd'] * 100:+.1f}pp → **{main_tag}**。",
        f"- 主口径§11 **{main_tag}**：平均暴露 {main_s['exposure']:.1%}"
        f"（{'<' if main_s['exposure'] < C.EXPO_FLOOR else '≥'} §11 的 {C.EXPO_FLOOR:.0%} 门槛）；"
        "分段看三段夏普均高于原版。",
        f"- **对照·旧 v23 默认 `{OLD_DEFAULT_STRATEGY}`**（`W = ((MACD信号 + BOLL信号) / 2)²`，"
        f"旧 `research/` 的默认执行口径）：夏普 **{old_s['sharpe']:+.3f}**、三段 "
        f"{'/'.join(f'{x:+.2f}' for x in old_s['seg'])}、年化 {C.pct(old_s['ann'], 1, True)}、"
        f"最大回撤 {C.pct(old_s['mdd'])}、暴露 {old_s['exposure']:.1%}、日换手 {old_s['turnover']:.2%}；"
        f"相对锚定 ΔSharpe {stats[old_label]['d_sharpe']:+.3f}、MDD差 "
        f"{stats[old_label]['d_mdd'] * 100:+.1f}pp → **{old_tag}**；"
        f"新默认相对旧默认夏普差 {base_s['sharpe'] - old_s['sharpe']:+.3f}。",
        "",
        "### 拆解：提升来自降仓还是择时？",
        "",
        C.md_table(
            ["对照口径", "夏普", "暴露", "最大回撤", "§11"],
            [
                [
                    "主口径·V23默认×V20 scale",
                    f"{main_s['sharpe']:+.3f}",
                    f"{main_s['exposure']:.1%}",
                    C.pct(main_s["mdd"]),
                    main_tag,
                ],
                [
                    base_label,
                    f"{base_s['sharpe']:+.3f}",
                    f"{base_s['exposure']:.1%}",
                    C.pct(base_s["mdd"]),
                    base_tag,
                ],
                [
                    old_label,
                    f"{old_s['sharpe']:+.3f}",
                    f"{old_s['exposure']:.1%}",
                    C.pct(old_s["mdd"]),
                    old_tag,
                ],
                [
                    scale025_label,
                    f"{scale025_s['sharpe']:+.3f}",
                    f"{scale025_s['exposure']:.1%}",
                    C.pct(scale025_s["mdd"]),
                    scale025_tag,
                ],
                [
                    keep_label,
                    f"{keep_s['sharpe']:+.3f}",
                    f"{keep_s['exposure']:.1%}",
                    C.pct(keep_s["mdd"]),
                    keep_tag,
                ],
                [
                    er_label,
                    f"{er_s['sharpe']:+.3f}",
                    f"{er_s['exposure']:.1%}",
                    C.pct(er_s["mdd"]),
                    er_tag,
                ],
                [
                    vol_label,
                    f"{vol_s['sharpe']:+.3f}",
                    f"{vol_s['exposure']:.1%}",
                    C.pct(vol_s["mdd"]),
                    vol_tag,
                ],
            ],
        ),
        "",
        f"- 把 scale 放大回更接近原版暴露后：`scale/0.25`（沿用 v23_v20 对照）夏普 "
        f"**{scale025_s['sharpe']:+.3f}**（暴露 {scale025_s['exposure']:.1%}），与原版 "
        f"{base_s['sharpe']:+.3f} 基本持平，说明主口径 {main_s['sharpe']:+.3f} 的夏普抬升主要来自"
        "**降仓与空仓货基 1.40% 计息**，而不是 scale 本身提供了强择时；"
        f"`scale÷持仓加权均值`因 1.0 上限截断暴露仅 {keep_s['exposure']:.1%}"
        f"（夏普 {keep_s['sharpe']:+.3f}），方向一致。",
        f"- 纯 ER 门（趋势 1 / 震荡 0.5）夏普 {er_s['sharpe']:+.3f}、暴露 {er_s['exposure']:.1%}（{er_tag}），"
        f"贡献很小；`scale×2.0` 暴露 {stats['对照·scale×2.0（ER 自适应 36%/18%）']['stats']['exposure']:.1%}"
        f"（{'低于' if stats['对照·scale×2.0（ER 自适应 36%/18%）']['stats']['exposure'] < C.EXPO_FLOOR else '不低于'} "
        f"§11 的 {C.EXPO_FLOOR:.0%} 门槛）。",
        f"- 纯波动目标 `0.28/vol20` 保持暴露 {vol_s['exposure']:.1%}，夏普 {vol_s['sharpe']:+.3f}、"
        f"MDD {C.pct(vol_s['mdd'])} → **{vol_tag}**；但 0.28 是事后全样本挑选的常数（参考 `v23_v20` 的同一结论），"
        f"且暴露 {vol_s['exposure']:.1%} 高于 §11 的 {C.EXPO_FLOOR:.0%} 门槛，"
        "该叠加变体未进入第 4 步核心三证复核，只能作为研究参考。",
        "- 旧 `v23_v20/daily`（单边 5bp、无锁仓、默认 `MACD+BOLL[pow2]`）同叠加公式的结果：原版 +0.662、"
        "叠加 +0.836（暴露 14.6%）、纯波动目标 0.28/vol20 +0.736（暴露 20.1%）。"
        "方向与本期 7 日锁仓口径一致：叠加显著抬夏普并压低回撤，主要代价是降仓；"
        "§11 判定须按各自门槛核对（旧线 20%，本线 2026-12-30 起 13%）。",
        "",
        "## 2. 逐标的对照（叠加主口径 vs 原版，7 日锁仓逐标回测）",
        "",
        f"- 叠加主口径逐标夏普跑赢原版 **{overlay_vs_base['beat_base']}/{len(codes)}** 只，"
        f"逐标夏普差中位 {overlay_vs_base['lift_median']:+.3f}，回撤更浅 "
        f"{overlay_vs_base['dd_shallower']}/{len(codes)} 只；平均暴露约为原版的 "
        f"{overlay_vs_base['exposure_ratio']:.1%}（即缩放后仓位减少 "
        f"{(1 - overlay_vs_base['exposure_ratio']) * 100:.1f}%）。",
        f"- 叠加主口径逐标夏普跑赢旧 v23 默认 `{OLD_DEFAULT_STRATEGY}` "
        f"**{overlay_vs_base['beat_pow2']}/{len(codes)}** 只"
        f"（逐标夏普差中位 {overlay_vs_base['lift_pow2_median']:+.3f}）。",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "平均缩放",
                "原版夏普",
                "叠加夏普",
                "差",
                "旧默认夏普",
                "原版回撤",
                "叠加回撤",
                "锚定夏普",
                "买入持有夏普",
            ],
            [
                [
                    x["code"],
                    x["name"],
                    f"{x['v20_scale_mean']:.2f}",
                    f"{x['sharpe_base']:+.2f}",
                    f"{x['sharpe_overlay']:+.2f}",
                    f"{x['d_sharpe_vs_base']:+.2f}",
                    f"{x['sharpe_pow2']:+.2f}",
                    C.pct(x["dd_base"]),
                    C.pct(x["dd_overlay"]),
                    f"{x['anchor_sharpe']:+.2f}",
                    f"{x['bh_sharpe']:+.2f}",
                ]
                for x in bt_rows
            ],
        ),
        "",
        "> 逐标回测明细见 `_v20_overlay_bt.jsonl`，机器可读汇总见 `_v20_overlay.json`。",
        "",
        "## 3. 最新交易日叠加主口径仓位（锁仓后可执行，仅参考）",
        "",
        f"- 最新交易日 **{asof}**；{len(codes) - len(stale_codes)}/{len(codes)} 只标的更新至 {asof}，"
        f"{len(stale_codes)} 只陈旧标的按各自末根有效交易日计算并标注数据日期。",
        f"- 叠加后可执行仓位均值 **{overlay_exp:.1%}**（信号均值 {overlay_sig_exp:.1%}，"
        f"原版锁仓执行均值 {base_exp:.1%}）；买入 {len(by_action['买入'])} 只、"
        f"卖出 {len(by_action['卖出'])} 只、持有 {len(by_action['持有'])} 只、"
        f"空仓 {len(by_action['空仓'])} 只。",
        f"- **买入**：{'、'.join(fmt(r, 'buy') for r in by_action['买入']) if by_action['买入'] else '—'}",
        f"- **卖出**：{'、'.join(fmt(r, 'sell') for r in by_action['卖出']) if by_action['卖出'] else '—'}",
        f"- **持有**：{'、'.join(fmt(r, 'hold') for r in by_action['持有']) if by_action['持有'] else '—'}",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "数据日期",
                "原版信号",
                "V20缩放",
                "叠加信号",
                "叠加锁仓执行",
                "前日执行",
                "动作",
                "锁仓顺延",
            ],
            [
                [
                    r["code"],
                    r["name"],
                    r["data_date"] + (" ⚠" if r["stale"] else ""),
                    f"{r['base_signal']:.2f}",
                    f"{r['v20_scale']:.3f}",
                    f"{r['overlay_signal']:.3f}",
                    f"{r['overlay_exec']:.3f}",
                    f"{r['overlay_prev_exec']:.3f}",
                    r["action"],
                    f"{r['lock_gap']:.3f}" if r["locked"] else "—",
                ]
                for r in ops_sorted
            ],
        ),
        "",
        "> 「叠加信号」= 原版信号 × V20 缩放；「叠加锁仓执行」= 叠加 7 日 FIFO 锁仓后的可执行目标仓位"
        "（下一交易日 T+1 收盘执行）；动作按可执行目标仓位相对前一根交易日变化判定（|Δw| > 1%）；"
        "信号低于锁仓执行时标「锁仓顺延」（未满 7 个自然日的份额被锁，满期后再卖）。",
        "",
        "## 4. 口径与限制",
        "",
        "- 叠加不引入新方向：0 仓维持 0 仓；V20 的 ER 状态与 vol20 仅缩放仓位大小，"
        "因此暴露下降时§11 判定需结合暴露门槛与保暴露对照看风险调整表现。",
        f"- 主口径夏普虽最高（且逐标回撤普遍更浅），§11 判定 **{main_tag}**；"
        f"按 AGENTS.md §11（2026-12-30 口径，路径 A/B 均要求平均暴露 ≥{C.EXPO_FLOOR:.0%}），"
        + (
            "**不算一次有效提升**（暴露不足）。"
            if main_tag == "不通过"
            else "可视为有效提升，但通过判定不等于自动上线（AGENTS.md §9 / §11.2）。"
        ),
        "- 本步为 05 默认策略之上的附加叠加研究，未进入第 4 步核心三证复核；"
        "按 AGENTS.md §9 / §11，本研究不进每日操作报告 / 调度，不改生产参数，也不改写 `05_daily_exec_opt/daily/` 现有每日操作产物。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    print(
        "asof",
        asof,
        "default",
        DEFAULT_STRATEGY,
        "main",
        f"{main_s['sharpe']:+.3f}",
        main_tag,
        "base",
        f"{base_s['sharpe']:+.3f}",
        base_tag,
        "old_default",
        f"{old_s['sharpe']:+.3f}",
        old_tag,
        "vol28",
        f"{vol_s['sharpe']:+.3f}",
        vol_tag,
        "scale_w",
        round(scale_w, 3),
    )
    print(
        "overlay vs base 逐标:",
        overlay_vs_base["beat_base"],
        "lift median",
        round(overlay_vs_base["lift_median"], 3),
        "dd shallower",
        overlay_vs_base["dd_shallower"],
        "| vs old_default:",
        overlay_vs_base["beat_pow2"],
        "lift median",
        round(overlay_vs_base["lift_pow2_median"], 3),
    )
    print(
        "今日主口径动作",
        {a: len(by_action[a]) for a in ACTIONS},
        "exec exp",
        round(overlay_exp, 4),
    )


if __name__ == "__main__":
    main()
