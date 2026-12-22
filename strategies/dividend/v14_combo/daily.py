#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 六因子全组合温度策略 —— 今日读数与档位操作（63 个策略）

每个策略 = 6 个单因子的一个非空等权子集，在 7 只红利指数上各算一个组合温度（0–100，越高越热），
统一进 V13 的 BANDS/POS_MULT 动作表给出今日操作。

产物：
  * daily/_v14_signal.md   人读（每策略组合温度 + 今日操作；每策略 × 每标的温度矩阵）
  * daily/_v14_signal.json 结构化

用法：
  python strategies/dividend/v14_combo/daily.py
  python strategies/dividend/v14_combo/daily.py --refresh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import combo as CB  # noqa: E402
R = CB.R14

NAMES = [CB.name_of(cb) for cb in CB.COMBOS]
K_OF = {CB.name_of(cb): len(cb) for cb in CB.COMBOS}


def collect(refresh: bool = False, asof: str | None = None) -> dict:
    raw = CB.D13.load(refresh=refresh, asof=asof)
    res = CB.F13.compute(raw)
    # 每只指数在最新 asof 行上的 63 个策略温度
    t_by_code = {}
    for c in R.CODES:
        panel = res[c]
        latest = panel[panel["is_latest"]].iloc[-1]
        t_by_code[c] = {}
        for cb in CB.COMBOS:
            nm = CB.name_of(cb)
            cols = [R.T_COL[f] for f in cb]
            part = latest[cols].astype(float)
            if cb == ("pb",):
                v = part["T_pb"]
                if not np.isfinite(v):
                    v = latest[R.T_COL[R.PB_FALLBACK]]
            else:
                v = part.dropna().mean() if part.notna().any() else np.nan
            t_by_code[c][nm] = float(v) if np.isfinite(v) else None

    codes = R.CODES
    strategies = []
    for nm in NAMES:
        temps = {c: t_by_code[c][nm] for c in codes}
        valid = [v for v in temps.values() if v is not None]
        mean_t = float(np.mean(valid)) if valid else None
        band, act = R.band_of(mean_t) if mean_t is not None else ("—", "样本不足，暂不给出动作")
        mults = [R.pos_mult(v) for v in valid]
        equity = float(np.mean(mults)) * 100.0 if mults else None
        # 逐标的档位（简写）
        bands_by_code = {c: (R.band_of(temps[c])[0] if temps[c] is not None else "—") for c in codes}
        strategies.append(dict(
            combo=nm, k=K_OF[nm],
            label="+".join(R.LABEL[f] for f in nm.split("+")),
            mean_temp=None if mean_t is None else round(mean_t, 1),
            _mean_raw=mean_t,
            band=band, action=act,
            equity_pct=None if equity is None else round(equity, 1),
            cash_pct=None if equity is None else round(100.0 - equity, 1),
            temp_by_code={c: (None if temps[c] is None else round(temps[c], 1)) for c in codes},
            band_by_code=bands_by_code,
        ))
    for s in strategies:
        s.pop("_mean_raw")
    return dict(asof=raw["asof"].strftime("%Y-%m-%d"),
                generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
                codes=codes,
                indexes=[dict(index=c, short=R.BY_INDEX[c]["short"], mkt=R.BY_INDEX[c]["mkt"])
                         for c in codes],
                bands=[dict(lo=lo, name=nm, action=ac) for lo, nm, ac in R.BANDS],
                strategies=strategies)


def _fmt(v):
    return "—" if v is None else f"{v:.1f}"


def render_md(out: dict) -> str:
    codes = out["codes"]
    indexes = out["indexes"]
    short = {x["index"]: x["short"] for x in indexes}
    L = ["# V14 · 六因子全组合温度策略 —— 今日读数与档位操作\n"]
    L.append(f"> 生成 {out['generated_at']} · 数据截至 **{out['asof']}** · "
             f"63 个策略（6 单因子 + 57 组合）× 7 只红利指数 · 温度 0–100，越高越热。\n")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9）；模拟结果，非投资建议。\n")
    L.append("## 一、每个策略的组合温度与今日操作\n")
    L.append("组合温度 = 该策略在 7 只指数上温度的等权平均；建议权益仓位 = 各标的 `POS_MULT` 的均值，"
             "剩余为现金（不加杠杆）。按因子个数 k 分组。\n")
    L.append("| 策略 | k | 组合温度 | 档位 | 今日操作 | 建议权益 | 现金 |")
    L.append("|---|---:|---:|---|---|---:|---:|")
    for s in out["strategies"]:
        L.append(f"| {s['combo']} | {s['k']} | {_fmt(s['mean_temp'])} | {s['band']} | {s['action']} | "
                 f"{_fmt(s['equity_pct'])}% | {_fmt(s['cash_pct'])}% |")
    L.append("")
    L.append("## 二、逐策略 × 逐标的温度矩阵\n")
    L.append("每格为该策略在对应指数上的组合温度（括号内为档位）：\n")
    head = ["策略", "k"] + [f"{short[c]}（{c}）" for c in codes]
    L.append("| " + " | ".join(head) + " |")
    L.append("|" + "|".join(["---"] + ["---:"] + ["---:"] * len(codes)) + "|")
    for s in out["strategies"]:
        cells = [f"{_fmt(s['temp_by_code'][c])}（{s['band_by_code'][c]}）" for c in codes]
        L.append("| " + " | ".join([s["combo"], str(s["k"])] + cells) + " |")
    L.append("")
    L.append("## 三、档位 → 操作（温度 0–100，越高越热）\n")
    L.append("| 温度 | 状态 | 建议操作 |")
    L.append("|---|---|---|")
    rng_map = {85: "≥85", 75: "75–85", 65: "65–75", 45: "45–65", 35: "35–45", 20: "20–35", 0: "<20"}
    for b in out["bands"]:
        L.append(f"| {rng_map.get(b['lo'], str(b['lo']))} | {b['name']} | {b['action']} |")
    L.append("")
    L.append("## 四、口径与边界\n")
    L.append("- 6 个单因子先各自按自身历史分位频率校准到统一 0–100 温度刻度（滚动 60 月、最少 36 月，"
             "PE/PB/RSI14/年线乖离 sign=+1，股息率/股债利差 sign=−1），子集内等权平均；"
             "港股 930914 无 PB，含 PB 组合按可用因子归一，单因子 `pb` 退化为 PE 温度。")
    L.append("- 温度统一进 `rule.POS_MULT` 动作表（≥85→0.25 / 75–85→0.50 / 65–75→0.75 / <65→1.00），"
             "目标权重 = 系数/N。与 V13 执行信号 `pe_pb` 的行（即 `pe+pb`）逐位一致。")
    L.append("- **温度是纪律表，不是择时信号**：历史检验中 IC 偏负但弱、分档收益不单调（见 `backtest/_v14_report.md`）。"
             "63 个候选的横向排名见该报告，其中 `dev250` / `rsi14+dev250` / `pe+dev250` 综合最好；"
             "本读数只展示各策略当下温度与对应纪律动作，不构成切换执行信号或下单的授权。")
    L.append("- 单批 ≤ 计划总资金 15%，单轮最多 6 批；用 3–5 年闲钱；不设止损，基本面/分红恶化才换基。")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--asof", default=None, help="指定 as-of 日期（YYYY-MM-DD），默认取指数数据最新共同交易日")
    args = ap.parse_args()
    out = collect(refresh=args.refresh, asof=args.asof)
    os.makedirs(R.DAILY_DIR, exist_ok=True)
    md = render_md(out)
    with open(R.OUT_SIGNAL_MD, "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(R.OUT_SIGNAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"wrote {R.OUT_SIGNAL_MD} · asof {out['asof']} · {len(out['strategies'])} 策略")
    # 控制台打印每策略一行摘要
    for s in out["strategies"]:
        print(f"{s['combo']:<34} k={s['k']} temp={_fmt(s['mean_temp']):>5} {s['band']:<3} "
              f"权益={_fmt(s['equity_pct']):>5}%  {s['action']}")


if __name__ == "__main__":
    main()
