#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 · 红利双估值温度 —— 今日读数与档位操作

产物：
  * daily/_v13_signal.md   人读
  * daily/_v13_signal.json 结构化

用法：
  python strategies/dividend/v13_divtemp/daily.py            # 用缓存
  python strategies/dividend/v13_divtemp/daily.py --refresh  # 先抓指数/官方估值快照/美债10Y
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
import data as D  # noqa: E402
import factors as F  # noqa: E402
import rule  # noqa: E402

CHAIN = "指数 PE(中证官网) + PB(etf.run，仅A股) → 滚动5年分位 → 双估值温度 → 档位动作；股息率/利差/RSI 作红利旁证"


def collect(refresh: bool = False, asof: str | None = None) -> dict:
    raw = D.load(refresh=refresh, asof=asof)
    res = F.compute(raw)
    res_short = {c: F.score_panel(F.build_panel(raw, c), rule.PCT_WIN_SHORT, rule.PCT_MIN_N_SHORT)
                 for c in rule.CODES}
    rows = []
    for c in rule.CODES:
        meta = rule.BY_INDEX[c]
        r = F.latest(res[c])
        temp = float(r["temp"]) if np.isfinite(r["temp"]) else None
        band, act = rule.band_of(temp) if temp is not None else ("—", "样本不足，暂不给出动作")
        after_tax = None
        if meta["mkt"] == "HK":
            after_tax = float(r["dy"]) * (1.0 - rule.TAX_HK_DIV) - float(r["y10"])
        rows.append(dict(
            index=c, short=meta["short"], mkt=meta["mkt"], fund=meta["fund"],
            anchor=rule.MKT_ANCHOR[meta["mkt"]],
            temp=None if temp is None else round(temp, 1),
            _temp_raw=temp,     # 定档位用未四舍五入的原始温度，展示才用一位小数
            temp_short=None if not np.isfinite(F.latest(res_short[c])["temp"]) else round(float(F.latest(res_short[c])["temp"]), 1),
            band=band, action=act,
            close=round(float(r["close"]), 2),
            dy=round(float(r["dy"]), 2), y10=round(float(r["y10"]), 2),
            spread=round(float(r["spread"]), 2),
            spread_after_tax=None if after_tax is None else round(after_tax, 2),
            pe=round(float(r["pe"]), 2), rsi=round(float(r["rsi"]), 1),
            payout=round(float(r["payout"]), 1),
            dy_src=r["dy_src"],
            heat={k: (None if not np.isfinite(r[f"h_{k}"]) else round(float(r[f"h_{k}"]), 1)) for k in rule.FACTORS},
        ))
    # 组合层目标权重（V13-T 温度折扣）：等权底仓 × 档位系数，剩余现金
    port = []
    for r in rows:
        t_raw = r["_temp_raw"]
        m = 1.0 if t_raw is None else rule.pos_mult(t_raw)
        port.append(dict(index=r["index"], short=r["short"], temp=r["temp"], mult=m,
                         weight=round(m / len(rows) * 100.0, 2)))
    for r in rows:
        r.pop("_temp_raw")          # 结构化产物只留展示字段
    cash = round(100.0 - sum(p["weight"] for p in port), 2)
    return dict(asof=raw["asof"].strftime("%Y-%m-%d"),
                generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
                chain=CHAIN, rows=rows,
                portfolio=dict(rows=port, cash_pct=cash),
                bands=[dict(lo=lo, name=nm, action=ac) for lo, nm, ac in rule.BANDS])


def render_md(out: dict) -> str:
    rows = out["rows"]
    L = []
    L.append("# V13 · 红利双估值温度读数\n")
    L.append(f"> 生成 {out['generated_at']} · 数据截至 **{out['asof']}** · {out['chain']}\n")
    L.append("## 一、逐只温度与档位动作\n")
    L.append("| 标的（指数） | 市场 | 温度 | 档位 | 建议操作 | 股息率 | 10Y | 股债利差 | PE | RSI14 | 派息率(估) |")
    L.append("|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        t = "—" if r["temp"] is None else f"**{r['temp']:.1f}**"
        L.append(f"| {r['short']}（{r['index']}） | {'A股' if r['mkt'] == 'CN' else '港股'} | {t} | {r['band']} | {r['action']} | "
                 f"{r['dy']:.2f}% | {r['y10']:.2f}% | {r['spread']:+.2f}pp | {r['pe']:.2f} | {r['rsi']:.1f} | {r['payout']:.0f}% |")
    L.append("")
    L.append("温度分与红利旁证（0–100，越高越热）：\n")
    L.append("| 指数 | PE 分位 | PB 分位 | 温度（5年窗） | 温度（2年窗） | 股债利差 | 股息率 | RSI14 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        h = r["heat"]
        fmt = lambda v: "—" if v is None else f"{v:.0f}"
        L.append(f"| {r['index']} {r['short']} | {fmt(h['pe'])} | {fmt(h['pb'])} | "
                 f"{'—' if r['temp'] is None else format(r['temp'], '.1f')} | "
                 f"{'—' if r['temp_short'] is None else format(r['temp_short'], '.1f')} | "
                 f"{r['spread']:+.2f}pp | {r['dy']:.2f}% | {r['rsi']:.1f} |")
    L.append("")
    L.append("> 温度为 PE/PB 分位各 50%；港股 930914 无 PB 历史，温度为 PE 分位（100%）。"
             "股息率、利差、RSI 只作红利/位置旁证，不进温度。\n")
    L.append("## 二、档位 → 操作（温度 0–100，越高越热）\n")
    L.append("| 温度 | 状态 | 建议操作 |")
    L.append("|---|---|---|")
    rng_map = {85: "≥85", 75: "75–85", 65: "65–75", 45: "45–65", 35: "35–45", 20: "20–35", 0: "<20"}
    for b in out["bands"]:
        L.append(f"| {rng_map.get(b['lo'], str(b['lo']))} | {b['name']} | {b['action']} |")
    L.append("")
    L.append("## 三、组合目标权重（V13-T 温度折扣）\n")
    L.append("按档位系数 × 等权底仓计算，剩余为现金（不加杠杆；温度缺失按 1.0 暂列）：\n")
    L.append("| 标的 | 温度 | 仓位系数 | 目标权重 |")
    L.append("|---|---:|---:|---:|")
    for p in out["portfolio"]["rows"]:
        t = "—" if p["temp"] is None else f"{p['temp']:.1f}"
        L.append(f"| {p['short']}（{p['index']}） | {t} | {p['mult']:.2f} | {p['weight']:.1f}% |")
    L.append(f"| **现金** | — | — | **{out['portfolio']['cash_pct']:.1f}%** |")
    L.append("")
    L.append("> 这是月度目标权重，实际执行按「单批 ≤ 计划总资金 15%」分批调，不建议一次性调平；"
             "回测（vs 等权恒持）见 `backtest/_v13_strategy.md`：长样本略输、基金样本回撤浅 2.8pp。\n")
    L.append("## 四、港股红利口径提醒\n")
    hk = [r for r in rows if r["mkt"] == "HK"]
    for r in hk:
        L.append(f"- **{r['short']}（{r['index']}）**：无风险利率锚用 **美债 10Y**（{r['y10']:.2f}%），不是中债。"
                 f"官方股息率 {r['dy']:.2f}% 为税前；按港股通个人 H 股 20% 红利税估算，税后股息率约 "
                 f"{r['dy'] * (1 - rule.TAX_HK_DIV):.2f}%，税后利差约 **{r['spread_after_tax']:+.2f}pp**（税前 {r['spread']:+.2f}pp）。")
    L.append("- 港股无 PB 历史，温度为 **PE 分位（100%）**，不与 A 股 PE+PB 温度直接比大小；"
             "股息率历史用「派息率 / PE」反推，最新点等于官方 dy1。")
    L.append("")
    L.append("## 五、口径与边界\n")
    L.append("- 温度 = 50%·PE 分位 + 50%·PB 分位（港股无 PB → 100% PE）；分位窗口为滚动 60 个月（最少 36 个月），含当前点。")
    L.append("- PE 取中证官网 `peg`（加权静态）；PB 取 etf.run 等权日频（仅 A 股 6 只）；股息率取官方 `dy1`；RSI14 为 Wilder RSI。")
    L.append("- **温度是纪律表，不是择时信号**：历史检验中 Spearman IC 为 1 月 −0.07、6 月 −0.21（偏负但弱），分档收益不单调（见 `backtest/_v13_report.md`）。它约束追高与恐慌，不预测下月涨跌。")
    L.append("- 单批 ≤ 计划总资金 15%，单轮最多 6 批；最大权益仓位 ≤ 个人风险上限；用 3–5 年闲钱；不设止损，基本面/分红恶化才换基。")
    L.append("- 温度突然跳变常见于指数调样/官方盈利口径更新（如 PE 与 dy 同日跳变），先核对官方数据再执行。")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--asof", default=None, help="指定 as-of 日期（YYYY-MM-DD），默认取指数数据最新共同交易日")
    args = ap.parse_args()
    out = collect(refresh=args.refresh, asof=args.asof)
    os.makedirs(rule.DAILY_DIR, exist_ok=True)
    md = render_md(out)
    with open(rule.OUT_MD, "w", encoding="utf-8") as fh:
        fh.write(md)
    with open(rule.OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(md)


if __name__ == "__main__":
    main()
