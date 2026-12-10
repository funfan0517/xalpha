# -*- coding: utf-8 -*-
"""v19 每日操作：恒生科技 · E2(V3+V2)×TV15 波动上限。

T 日盘后算决策 → T+1 收盘前执行。只读本地缓存，不联网刷新（与 v2/v13 同纪律）。
产物：`daily/_<v>_daily.md` / `.json`。机械规则输出，非投资建议。
"""
import io
import json
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_HERE)
if _STRAT not in sys.path:
    sys.path.insert(0, _STRAT)

import engine  # noqa: E402

_STRAT_ROOT = os.path.dirname(_STRAT)      # strategies/：场外执行门槛的唯一实现在这里
if _STRAT_ROOT not in sys.path:
    sys.path.insert(0, _STRAT_ROOT)
import _exec_gate as _EXEC  # noqa: E402

OUT_MD = os.path.join(_HERE, "_v19_daily.md")
OUT_JSON = os.path.join(_HERE, "_v19_daily.json")
RECENT = 20


def act_of(cur, prev):
    if cur - prev > 1e-9:
        return f"买入 → {cur:.0%}"
    if prev - cur > 1e-9:
        return f"卖出 → {cur:.0%}"
    return "买入并持有" if cur > 1e-9 else "空仓"


def main():
    px = engine.load()
    w = engine.weight(px).reindex(px.index).fillna(0.0).clip(0.0, 1.0)
    cur, prev = float(w.iloc[-1]), float(w.iloc[-2])
    # 场外执行口径：不满 7 个自然日的份额不许卖（`strategies/_exec_gate.py`）
    pos_exec = float(_EXEC.gate(w, px).iloc[-1])
    stuck = pos_exec - cur                  # >0 = 卖不掉、可执行仓位仍高于目标
    action = act_of(cur, prev)
    date = str(px.index[-1].date())

    recent = []
    for i in range(max(1, len(w) - RECENT), len(w)):
        a, b = float(w.iloc[i]), float(w.iloc[i - 1])
        if abs(a - b) > 1e-9:
            recent.append(dict(date=str(px.index[i].date()),
                               action="买入" if a > b else "卖出",
                               from_pct=round(b, 4), to_pct=round(a, 4)))
    leg = dict(leg=engine.LEG, name=engine.LABEL, code="012805",
               action=action, state=round(prev, 4), pending=round(cur, 4),
               pos=round(prev, 4), pos_exec=round(pos_exec, 4), stuck=round(stuck, 4),
               level_txt=f"当前 {prev:.0%} → 目标 {cur:.0%}",
               level_exec=(f"场外可执行 {pos_exec:.0%}"
                           + (f"（锁 {stuck * 100:.0f}pp）" if stuck > 1e-9 else "")),
               date=date, close=round(float(px.iloc[-1]), 4))

    snap = dict(strategy="v19", name=engine.LABEL, status=engine.STATUS,
                leg=engine.LEG, as_of=date, generated=str(pd.Timestamp.now().date()),
                rule=dict(rule="E2 前二等权（V3 MACD+BOLL + V2 BOLL 突破）+ 波动上限 TV15%", trade_at="T 日收盘信号 → T+1 收盘成交",
                          fee_side=engine.FEE_SIDE, cash_annual=engine.CASH_ANNUAL),
                current_position=round(prev, 4), next_target=round(cur, 4),
                action=action, legs=[leg], recent_flow=recent,
                note="_beat_best_top3.md（2026-12-03 重跑，含执行层 10pp 阈值）：候选夏普都趴在基线附近；"
                     "E2×TV15 同尺夏普 0.33→**0.51**、后段 0.17→**0.30**，过双闸门（2026-12-10 重跑）。")
    with io.open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)

    L = ["# v19 每日操作 · 恒生科技", "",
         f"> **★ 双闸门超越项（E2×TV15）** · 数据截至 {date} · T 日盘后出信号、T+1 收盘前执行。", "",
         "## 今日动作", "",
         f"- 当前持仓：**{prev:.0%}**；次日目标仓位：**{cur:.0%}**；动作：**{action}**。",
         f"- 场外可执行：**{pos_exec:.0%}**"
         + (f"（锁 {stuck * 100:.0f}pp：有份额未满 {_EXEC.MIN_HOLD_DAYS} 天，卖单顺延）"
            if stuck > 1e-9 else "（与目标一致）") + "。",
         f"- 标的：恒生科技（`012805`，真实指数口径）；策略：E2 前二等权（V3 + V2）/ 2 × 波动上限 TV15%。", "",
         "## 规则", "", "E2 前二等权（V3 MACD+BOLL + V2 BOLL 突破）/ 2，再乘波动上限 TV15%（σ20，5 日冷却 / 5pp 死区）。", "",
         f"> {engine.STATUS}。2026-12-10 重跑：`research/leg_rank/_leg_rank.md` §7 采用 E2×TV15 "
        "（恒科前三 = V3 / V2 / V1，E2 取前二）。", "",
         "## 近期信号流水", "",
         "| 日期 | 动作 | 仓位变化 |", "|---|---|---:|"]
    if recent:
        for x in recent:
            L.append(f"| {x['date']} | {x['action']} | {x['from_pct']:.0%} → {x['to_pct']:.0%} |")
    else:
        L.append("| — | 近 20 日无仓位变化 | — |")
    L += ["", f"成本口径：统一单边 {engine.FEE_SIDE:.2%}（研究同尺），空仓货基 "
          f"{engine.CASH_ANNUAL:.2%}。机械规则输出，非投资建议。"]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT_MD)
    print("WROTE", OUT_JSON)
    print(f"  {engine.LEG}: {prev:.0%} -> {cur:.0%}  {action}")


if __name__ == "__main__":
    main()
