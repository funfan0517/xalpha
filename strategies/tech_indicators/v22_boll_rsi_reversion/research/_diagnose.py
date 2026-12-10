# -*- coding: utf-8 -*-
"""v22（第三类行业主题 ETF）「效果/为什么」诊断。

量化：A. 逐票曝光与空仓拖累；B. 退出原因分布；C. 卖出时点（继续持有 K 根是否更好）；
D. 全池平均曝光。产物：`research/_diagnose.md`。机械规则输出，非投资建议。
"""
import io
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V22 = os.path.dirname(_HERE)
if _V22 not in sys.path:
    sys.path.insert(0, _V22)

import data as _data      # noqa: E402
import engine             # noqa: E402

OUT = os.path.join(_HERE, "_diagnose.md")
KS = [60, 90, 120, 250]
REASON = {"signal": "信号卖出（%b>0.9 或 RSI>70）", "stop": "止损（-10%）", "timeout": "超时（90 根）"}


def hold_k(close, entry_px, entry_date, k, p):
    idx = close.index
    ei = idx.get_loc(entry_date)
    bj = min(ei + k, len(idx) - 1)
    px = float(close.iloc[bj]) * (1.0 - p["slip"]) * (1.0 - p["fee"] - p["stamp"])
    return px / entry_px - 1.0


def main():
    # 诊断的是「优化前的视频原版口径」——它正是 _optimize.py 的动机来源。
    p = dict(engine.PARAMS_BASE)
    d = _data.load()
    tr, nav = engine.simulate(d, p=p)

    # A. 逐票曝光（从各自可交易起点起算）
    rows = []
    for code in d:
        tk = [t for t in tr if t["code"] == code]
        _, nk = engine.simulate({code: d[code]}, p=p)
        if len(nk) and tk:
            d0 = min(pd.Timestamp(t["entry_date"]) for t in tk)
            span = d[code].loc[d[code].index >= max(d0, d[code].index[0])]
        else:
            span = d[code]
        pos = sum(t["hold"] for t in tk)
        rows.append(dict(theme=_data.META[code]["theme"], code=code, n=len(tk),
                         pos=pos, tot=len(span), expo=(pos / len(span) if len(span) else 0.0)))
    combo_expo = float(np.mean([r["expo"] for r in rows]))

    # B. 退出原因
    by = defaultdict(list)
    for t in tr:
        by[t["exit_reason"]].append(t)
    rs = []
    for k in ("signal", "stop", "timeout"):
        g = by.get(k, [])
        if not g:
            rs.append(dict(k=k, n=0, share=0.0, win=0.0, avg=0.0, hold=0.0)); continue
        r = np.array([x["ret"] for x in g])
        rs.append(dict(k=k, n=len(g), share=len(g) / len(tr), win=(r > 0).mean(),
                       avg=r.mean(), hold=np.mean([x["hold"] for x in g])))

    # C. 卖出时点
    Kstat = {}
    for k in KS:
        vals, better = [], 0
        for t in tr:
            rk = hold_k(d[t["code"]], t["entry_px"], t["entry_date"], k, p)
            vals.append(rk)
            if rk > t["ret"]:
                better += 1
        Kstat[k] = (float(np.mean(vals)), better / len(tr))
    base = np.array([t["ret"] for t in tr])
    mf = np.array([t["max_fav"] for t in tr])

    L = [
        "# v22（第三类 ETF）效果诊断", "",
        f"> 由 `research/_diagnose.py` 生成。全池 {len(d)} 只、{len(tr)} 笔。", "",
        "## A. 逐票曝光（全池平均 %.1f%%）" % (combo_expo * 100), "",
        "| 主题 | 代码 | 笔数 | 持仓天数 | 可交易天数 | 曝光率 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda z: z["expo"], reverse=True):
        L.append(f"| {r['theme']} | `{r['code']}` | {r['n']} | {int(r['pos'])} | "
                 f"{r['tot']} | {r['expo']:.1%} |")
    L += [
        "", "## B. 退出原因（策略靠什么离场）", "",
        "| 退出原因 | 笔数 | 占比 | 胜率 | 平均收益 | 平均持仓(根) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rs:
        L.append(f"| {REASON[r['k']]} | {r['n']} | {r['share']:.0%} | {r['win']:.1%} | "
                 f"{r['avg']:+.2%} | {r['hold']:.0f} |")
    L += [
        "", "## C. 卖出时点（入场后继续持有 K 根 vs 策略实际）", "",
        "| 继续持有 | 平均收益 | 跑赢策略的笔数占比 |", "|---|---:|---:|",
    ]
    for k in KS:
        avg, better = Kstat[k]
        L.append(f"| {k} 根 | {avg:+.2%} | {better:.0%} |")
    L += [
        "", f"策略实际平均 **{base.mean():+.2%}**、中位 **{np.median(base):+.2%}**；"
        f"入场后最大浮盈中位 **{np.median(mf):+.2%}**。", "",
        "## 结论", "",
        f"1. **行业主题 ETF 的曝光远高于宽基**：全池平均约 {combo_expo:.0%}（宽基七腿版只有约 16%），"
        "波动大、超跌更频繁，所以组合能真正赚到「回撤浅 + 超额」而不只是空仓。",
        f"2. **离场结构**：信号卖出占 {rs[0]['share']:.0%}（平均 {rs[0]['avg']:+.2%}），"
        f"止损占 {rs[1]['share']:.0%}（平均 {rs[1]['avg']:+.2%}），超时占 {rs[2]['share']:.0%}。",
        "3. **卖出时点**：见 C 表，继续持有 60~250 根的平均收益与「跑赢策略占比」，"
        "用来判断 %b>0.9 卖出是否过早。",
        "4. **与个股/宽基的区别**：行业 ETF 有主题 beta，超跌反弹比宽基快、比个股稳，"
        "是这条规则最合适的载体。",
        "", "> 机械规则输出，非投资建议。",
    ]
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT)
    print(f"  曝光 {combo_expo:.1%} | 退出 signal/stop/timeout = "
          f"{rs[0]['share']:.0%}/{rs[1]['share']:.0%}/{rs[2]['share']:.0%}")
    for k in KS:
        print(f"  持有{k}根 平均 {Kstat[k][0]:+.2%} vs 策略跑赢占比 {Kstat[k][1]:.0%}")


if __name__ == "__main__":
    main()
