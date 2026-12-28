#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · 年线乖离单因子温度策略 —— 今日读数与档位操作。

在 7 只红利指数上各算一个年线乖离（dev250）温度（0–100，越高越热；`T20` 换算公式，
36 月窗），进 `rule.BANDS/POS_MULT`（aggr_deep）动作表给出今日操作；与 `v14_combo`
静态生产口径 `dev250`（`P_dev250`）的读数逐位一致。

产物：
  * daily/_v2_signal.md   人读（组合温度 + 今日操作 + 逐标的温度/档位）
  * daily/_v2_signal.json 结构化

用法：
  python strategies/dividend/v2_dev250/daily.py
  python strategies/dividend/v2_dev250/daily.py --refresh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import factor as FC  # noqa: E402
R = FC.R2


def collect(refresh: bool = False, asof: str | None = None) -> dict:
    raw = FC.load_raw(refresh=refresh, asof=asof)
    res = FC.compute(raw)
    codes = R.CODES
    temps = {}
    for c in codes:
        panel = res[c]
        t = FC.factor_temp(panel)
        latest_mask = panel["is_latest"]
        v = float(t[latest_mask].iloc[-1])
        temps[c] = v if np.isfinite(v) else None
    valid = [v for v in temps.values() if v is not None]
    mean_t = float(np.mean(valid)) if valid else None
    band, act = R.band_of(mean_t) if mean_t is not None else ("—", "样本不足，暂不给出动作")
    mults = [R.pos_mult(v) for v in valid]
    equity = float(np.mean(mults)) * 100.0 if mults else None
    return dict(
        asof=raw["asof"].strftime("%Y-%m-%d"),
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        factor=R.FACTOR, label=R.LABEL, title=R.TITLE,
        calib=R.CALIB, pos_mult=R.POS_MULT,
        codes=codes,
        indexes=[dict(index=c, short=R.BY_INDEX[c]["short"], mkt=R.BY_INDEX[c]["mkt"])
                 for c in codes],
        mean_temp=None if mean_t is None else round(mean_t, 1),
        band=band, action=act,
        equity_pct=None if equity is None else round(equity, 1),
        cash_pct=None if equity is None else round(100.0 - equity, 1),
        temp_by_code={c: (None if temps[c] is None else round(temps[c], 1)) for c in codes},
        band_by_code={c: (R.band_of(temps[c])[0] if temps[c] is not None else "—") for c in codes},
        bands=[dict(lo=lo, name=nm, action=ac) for lo, nm, ac in R.BANDS],
    )


def _fmt(v):
    return "—" if v is None else f"{v:.1f}"


def render_md(out: dict) -> str:
    codes = out["codes"]
    short = {x["index"]: x["short"] for x in out["indexes"]}
    L = [f"# {out['title']} —— 今日读数与档位操作\n"]
    L.append(f"> 生成 {out['generated_at']} · 数据截至 **{out['asof']}** · "
             f"单因子 {out['label']} × 7 只红利指数 · 温度 0–100，越高越热。\n")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9）；模拟结果，非投资建议。\n")
    L.append("## 一、组合温度与今日操作\n")
    L.append("组合温度 = 7 只指数年线乖离温度的等权平均；建议权益仓位 = 各标的 `POS_MULT` 的均值，"
             "剩余为现金（不加杠杆）。\n")
    L.append("| 组合温度 | 档位 | 今日操作 | 建议权益 | 现金 |")
    L.append("|---|---|---|---:|---:|")
    L.append(f"| {_fmt(out['mean_temp'])} | {out['band']} | {out['action']} | "
             f"{_fmt(out['equity_pct'])}% | {_fmt(out['cash_pct'])}% |")
    L.append("")
    L.append("## 二、逐标的年线乖离温度与档位\n")
    L.append("| 标的 | 温度 | 档位 |")
    L.append("|---|---:|---|")
    for c in codes:
        L.append(f"| {short[c]}（{c}） | {_fmt(out['temp_by_code'][c])} | {out['band_by_code'][c]} |")
    L.append("")
    L.append("## 三、档位 → 操作（温度 0–100，越高越热）\n")
    L.append("| 温度 | 状态 | 建议操作 |")
    L.append("|---|---|---|")
    rng_map = {85: "≥85", 75: "75–85", 65: "65–75", 45: "45–65", 35: "35–45", 20: "20–35", 0: "<20"}
    for b in out["bands"]:
        L.append(f"| {rng_map.get(b['lo'], str(b['lo']))} | {b['name']} | {b['action']} |")
    L.append("")
    L.append("## 四、口径与边界\n")
    L.append("- 年线乖离 `close / MA250 − 1`（日频滚动、满 250 根才给值）由 "
             "`v14_combo._factors.calibrate_by` 按 v14 静态生产口径校准到统一 0–100 温度刻度"
             "（`T20`：20/40/60/80 分位锚点；滚动 36 月、最少 24 月），进 `rule.POS_MULT` "
             "（aggr_deep：≥85→0.00 / 75–85→0.15 / 65–75→0.35 / <65→1.00），目标权重 = 系数/N。")
    L.append("- 温度读数与 `v14_combo` 生产锚定 `dev250`（`P_dev250`）逐位一致；"
             "回测结论见 `backtest/_v2_report.md`。")
    L.append("- **温度是纪律表，不是择时信号**：单批 ≤ 计划总资金 15%，单轮最多 6 批；"
             "用 3–5 年闲钱；不设止损，基本面/分红恶化才换基。")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--asof", default=None, help="指定 as-of 日期（YYYY-MM-DD），默认取指数数据最新共同交易日")
    args = ap.parse_args()
    out = collect(refresh=args.refresh, asof=args.asof)
    os.makedirs(R.DAILY_DIR, exist_ok=True)
    with open(R.OUT_SIGNAL_MD, "w", encoding="utf-8") as fh:
        fh.write(render_md(out))
    with open(R.OUT_SIGNAL_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(f"wrote {R.OUT_SIGNAL_MD} · asof {out['asof']} · "
          f"温度 {_fmt(out['mean_temp'])} {out['band']} · 权益 {_fmt(out['equity_pct'])}%")
    for c in out["codes"]:
        short = R.BY_INDEX[c]["short"]
        print(f"  {c} {short:<8} 温度={_fmt(out['temp_by_code'][c]):>5} {out['band_by_code'][c]}")


if __name__ == "__main__":
    main()
