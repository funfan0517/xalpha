# -*- coding: utf-8 -*-
"""v22（**旧池：第三类 31 只行业主题**）口径扫描；2026-12-11 主回测已扩到前四类 54 只，本产物未重算。

把视频「你要重点验证」的变量逐条拨一遍。

  1. 不开 RSI 门控（只 %b < 0.1）→ 胜率变化；
  2. RSI 周期 6 / 10 / 14 / 20；
  3. 止损 / 滑点 / 超时 / %b 阈值 / 上市≥3年 的敏感性；
  4. 样本外汇总（逐年表在主报告里）。

产物：`research/_sweep.md`。机械规则输出，非投资建议。
"""
import io
import os
import sys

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

OUT = os.path.join(_HERE, "_sweep.md")
SPLIT = "2018-01-01"

VARIANTS = [
    ("主口径 · RSI14 门控 + 上市≥3年 + 10%止损 + 10bp滑点", {}),
    ("① 去掉 RSI 门控（只 %b < 0.1）", dict(rsi_gate=False)),
    ("② RSI 周期 6", dict(rsi_win=6)),
    ("② RSI 周期 10", dict(rsi_win=10)),
    ("② RSI 周期 20", dict(rsi_win=20)),
    ("③ 上市≥3年改为 0（不过滤）", dict(list_years=0)),
    ("③ 去掉止损", dict(stop_on=False)),
    ("③ 止损 8%", dict(stop_pct=0.08)),
    ("③ 止损 12%", dict(stop_pct=0.12)),
    ("③ 零滑点", dict(slip=0.0)),
    ("③ 滑点 0.20%", dict(slip=0.002)),
    ("③ 超时 60 日", dict(timeout=60)),
    ("③ 超时 120 日", dict(timeout=120)),
    ("③ %b 买阈值 0.05", dict(pctb_buy=0.05)),
    ("③ %b 买阈值 0.15", dict(pctb_buy=0.15)),
]


def _pct(x):
    return f"{x:+.2%}" if np.isfinite(x) else "—"


def _trim(nav, tr):
    if tr:
        d0 = min(pd.Timestamp(t["entry_date"]) for t in tr)
        return nav.loc[nav.index >= d0]
    return nav


def main():
    # 本脚本是「优化前的视频原版口径」敏感度，作为 _optimize.py 的依据；
    # 用 PARAMS_BASE 做基准，避免 engine.PARAMS 已切到优化版后把主口径弄混。
    BASE = dict(engine.PARAMS_BASE)
    data = _data.load()
    rows = []
    for name, ov in VARIANTS:
        p = dict(BASE, **ov)
        tr, nav = engine.simulate(data, p=p)
        st = engine.trade_stats(tr)
        full = engine.perf(_trim(nav, tr))
        tr_o, nav_o = engine.simulate(data, p=p, start=SPLIT)
        sto = engine.trade_stats(tr_o)
        mo = engine.perf(nav_o)
        rows.append(dict(name=name, st=st, full=full, sto=sto, oos=mo))
        print(f"  {name[:34]:34s} n={st['n']:4d} win={st['win']:.1%} "
              f"OOS={_pct(mo['cum'])} mdd={_pct(mo['mdd'])}", flush=True)

    b = rows[0]
    L = [
        "# v22 口径扫描 · 第三类 A 股行业主题 ETF · BOLL+RSI 超跌均值回归", "",
        f"> 由 `strategies/tech_indicators/v22_boll_rsi_reversion/research/_sweep.py` 生成。"
        f"标的池 = `_universe.md` 第三类场内 ETF；有效样本自首笔成交起，样本外 2018-01 起。"
        f"成本单边 0.05% + 空仓货基 1.40%，年化按 365 日历日，ETF 无印花税。", "",
        "## 逐项对照", "",
        "> 口径为**视频原版**（RSI14 / 10% 止损）做基准的敏感度，是 `_optimize.py` 的依据；"
        "优化后推荐口径（RSI20 / 无止损）见 `_optimize.md` 与 `backtest/_v22_bt.md`。", "",
        "| 变体 | 笔数 | 胜率 | 中位收益 | 配对胜率 | 有效样本累计/回撤 | 样本外累计/回撤 | 样本外胜率 |",
        "|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for r in rows:
        s, f, o = r["st"], r["full"], r["oos"]
        L.append(f"| {r['name']} | {s['n']} | {s['win']:.1%} | {_pct(s['med'])} | "
                 f"{s['pair_win']:.1%} | {_pct(f['cum'])} / {_pct(f['mdd'])} | "
                 f"{_pct(o['cum'])} / {_pct(o['mdd'])} | {r['sto']['win']:.1%} |")

    L += [
        "", "## 读法", "",
        f"- **① 去 RSI 门控**：胜率 {b['st']['win']:.1%} → {rows[1]['st']['win']:.1%}、"
        f"笔数 {b['st']['n']} → {rows[1]['st']['n']}。单靠 `%b<0.1` 把「跌得多但没超卖」的也买进来，"
        "方向与视频一致；行业主题 ETF 波动大，掉幅比宽基版更明显。",
        f"- **② RSI 周期**：6/10/14/20 的胜率分别为 "
        f"{rows[2]['st']['win']:.1%}/{rows[3]['st']['win']:.1%}/"
        f"{b['st']['win']:.1%}/{rows[4]['st']['win']:.1%}，样本外累计分别为 "
        f"{_pct(rows[2]['oos']['cum'])}/{_pct(rows[3]['oos']['cum'])}/"
        f"{_pct(b['oos']['cum'])}/{_pct(rows[4]['oos']['cum'])}。**本池 RSI20 全面更优**"
        f"（样本外 {_pct(rows[4]['oos']['cum'])}、回撤 {_pct(rows[4]['oos']['mdd'])}、胜率 "
        f"{rows[4]['st']['win']:.1%}，均优于 RSI14）—— 周期越短，越容易在下跌中途接刀。",
        f"- **③ 上市≥3年**：去掉后笔数 {b['st']['n']} → {rows[5]['st']['n']}，但胜率与样本外"
        "收益都会变差 —— 新 ETF 上市初期的超跌更多是「建仓砸盘 / 主题退潮」，不是可回归的超跌。",
        f"- **③ 止损**：去掉止损后胜率 {rows[6]['st']['win']:.1%}（主口径 {b['st']['win']:.1%}）、"
        f"样本外 {_pct(rows[6]['oos']['cum'])} / 回撤 {_pct(rows[6]['oos']['mdd'])}"
        f"（主口径 {_pct(b['oos']['cum'])} / {_pct(b['oos']['mdd'])}）—— **去掉止损反而收益更高、"
        "回撤更浅**：-10% 止损在行业 ETF 上常被噪声触发、砍在阶段低点，之后 ETF 又反弹回去。"
        "止损只在极端单边下跌有用，本池是负贡献。",
        f"- **③ 滑点**：0 → 0.2% 把样本外累计从 {_pct(rows[9]['oos']['cum'])} 砍到 "
        f"{_pct(rows[10]['oos']['cum'])}，高频小仓位对成本敏感。",
        "- **结论**：RSI 门控、上市≥3年 是收益的主要来源；**止损在本池是负贡献**；"
        "**RSI20 优于视频的 RSI14**（样本外更高、回撤更浅）；换手/滑点对成本敏感。"
        "这些只说明「哪些层有用」，不构成参数优选。", "",
        "> 机械规则输出，非投资建议。",
    ]
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
