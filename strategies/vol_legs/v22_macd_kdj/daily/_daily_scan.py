# -*- coding: utf-8 -*-
"""波动资产 · V22 · 每日信号扫描（七腿 MACD+KDJ 波段）。

七腿逐条给出：最新读数（DIF/DEA/K/D/MA20/量比）、环境判断、KDJ 金叉状态、目标仓位、
待执行动作、最近 5 次调仓；产物 `daily/_v22_macd_kdj_daily.{md,json}`。

口径：信号 = 该腿真实指数收盘（黄金 = 场内 518880），`t` 日收盘决策 → 次日承担收益。
运行：`python strategies/vol_legs/v22_macd_kdj/daily/_daily_scan.py [--no-refresh]`
"""
import argparse
import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))              # v22_macd_kdj/daily
_V22 = os.path.dirname(_HERE)
sys.path.insert(0, _V22)

import macd_kdj as mk  # noqa: E402

OUT_MD = os.path.join(_HERE, "_v22_macd_kdj_daily.md")
OUT_JSON = os.path.join(_HERE, "_v22_macd_kdj_daily.json")


def _act_txt(sig):
    if sig["pending"] is None:
        return "—"
    return "买入（建仓满仓）" if sig["pending"] > sig["state"] else "卖出（清仓）"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true", help="跳过指数行情刷新（离线/回放用）")
    args = ap.parse_args()

    fails = []
    if not args.no_refresh:
        latest, fails = mk.idx.refresh(legs=list(mk.POOL))

    sigs = [mk.signal_now(leg) for leg in mk.POOL]
    for s in sigs:
        px, st, dec = mk.build(s["leg"])
        s["start"] = px.index[0].date().isoformat()
        s["nav_ann"] = mk.perf(mk.run_leg(px, st))["ann"]
        s["expo"] = mk.exposure(st)
        s["trades"] = mk.n_trades(st)
        s["recent"] = [dict(date=d["date"].date().isoformat(), kind=d["kind"],
                            to=d["to"]) for d in dec[-5:]]
        s["bars"] = int(len(px))

    p0 = mk.params()
    buy_desc, sell_desc = mk.describe(p0)
    L = [
        "# V22 · 七腿 MACD+KDJ 波段 · 每日信号",
        f"> 信号日 {max(s['date'] for s in sigs)} · 规则：{buy_desc}；{sell_desc}",
        f"> 仓位 0/1 信号 × 自适应波动层（开关 `mk.VOL_LAYER_ON` 默认开，" 
        f"`min(1, TV(ER)/σ20)` 按腿 ER20 两档 + 5pp/5 日死区） · "
        f"`t` 日收盘决策 → 次日承担收益 · 单边 {p0['COST']:.1%} · "
        f"空仓 {p0['CASH_ANNUAL']:.2%} · 预热 {p0['WARMUP']} 根",
        "> 标的表见 `strategies/vol_legs/README.md` §2.1；"
        "**机械信号，非投资建议**。",
        "",
    ]
    if fails:
        L.append(f"> ⚠ 行情刷新失败：{', '.join(fails)}（以下用库内最新数据）")
        L.append("")

    L += [
        "## 一、今日读数",
        "",
        "| 腿 | 执行标的 | 信号日 | 收盘 | DIF | DEA | K | D | MA20 | 量比(5/20) | 环境 | 金叉 | 信号 | 波动层 | 实际仓位 | 动作 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for s in sigs:
        vr = "—" if s["v_ratio"] != s["v_ratio"] else f"{s['v_ratio']:.2f}"
        cap = s.get("cap", 1.0)
        eff = s["state"] * cap     # 叠加波动层后的实际仓位
        L.append(f"| {s['name']} | {s['exec_name']}({s['exec_code']}) | {s['date']} | "
                 f"{s['close']:.2f} | {s['dif']:.2f} | {s['dea']:.2f} | {s['k']:.1f} | "
                 f"{s['d']:.1f} | {s['ma']:.2f} | {vr} | "
                 f"{'水上 ✅' if s['water'] else '水下 🚫'} | "
                 f"{'金叉 ✅' if s['golden'] else '—'} | {s['state']:.0%} | {cap:.0%} | "
                 f"{eff:.0%} | {_act_txt(s)} |")

    L += [
        "",
        "> 读法：**环境=水上** 才允许持仓；**金叉** 只是入场三条件之一（另需 环境水上 且 收盘>MA20）；"
        "**现仓**是已生效仓位，**目标**是今日收盘决策，若二者不同则次日收盘执行（`动作` 列）。",
        "> 持仓中水上死叉**不动**（视为回调）；只有 `DIF` 跌破 0 才清仓。",
        "",
        "## 二、逐腿状态带（样本内）",
        "",
        "| 腿 | 样本 | 根数 | 年化 | 曝光 | 调仓 | 最近 5 次调仓 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for s in sigs:
        rec = "；".join(f"{r['date']} {'买' if r['kind'] == 'buy' else '卖'}"
                       f"→{r['to']:.0%}" for r in s["recent"]) or "—"
        L.append(f"| {s['name']} | {s['start']}~{s['date']} | {s['bars']} | {mk.fmt_pct(s['nav_ann'])} | "
                 f"{s['expo']:.0%} | {s['trades']} | {rec} |")

    L += [
        "",
        "> 年化 / 曝光 / 调仓为**样本内**口径（默认档），仅供量级参考；"
        "完整档位对照见 `backtest/_v22_macd_kdj_bt.md`。",
        "> v22 是**研究变种**，未接入每日调度（`strategies.json` 里无条目），需要时手动运行本脚本。",
        "",
        "> 机械规则输出，**非投资建议**。",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"date": max(s["date"] for s in sigs),
                   "rule": {"buy": buy_desc, "sell": sell_desc,
                            "params": {k: v for k, v in p0.items()}},
                   "refresh_fails": fails, "legs": sigs}, f, ensure_ascii=False,
                  indent=1, default=float)

    print("日报:", OUT_MD)
    print("JSON:", OUT_JSON)
    if fails:
        print("刷新失败:", ", ".join(fails))
    for s in sigs:
        act = _act_txt(s)
        print(f"  {s['name']:8s} {s['date']} 信号 {s['state']:.0%} 波动层 {s.get('cap',1.0):.0%} "
              f"实际 {s['state'] * s.get('cap',1.0):.0%} 目标 {s['target']:.0%} "
              f"{'环境水上' if s['water'] else '环境水下'} {act}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
