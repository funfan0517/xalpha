# -*- coding: utf-8 -*-
"""V16 横截面口径：同一个 TRIN 信号逐票套到家族 54 只池（供 A 表对比）。

v16 原本是**市场级信号**（一个 TRIN 序列），执行标的只有 510300 或「池内选 3 只组合」，
所以进不了 A 表（A 表要求「每只标的一行」）。本脚本不改信号，只把同一个买卖时点
**逐票**套到 54 只：

- 同一 `buy` 序列，每只标的各跑一份 0/1 状态机（T+1 收盘成交、持有 20 日、-8% 止损）；
- 单票满仓、单边 5bp、空仓货基 1.40%、365 日历日、第 61 根起；
- 输出逐票一行，`compare_all.py` 的 A 表读它。

⚠ 口径提醒：这不是「选股」，而是「同一市场级择时 × 不同标的」的横截面；
它回答的是「这个市场信号在每个标的上是否跑赢该标的买入持有」，不是「v16 会选哪只」。

产物：`backtest/_v16_xs_bt.jsonl`、`backtest/_v16_xs_bt.md`。
用法：`python strategies/tech_indicators/v16_trin/backtest_xs.py --no-refresh`
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import backtest as bt          # noqa: E402  eval_single / aligned
import data as _data           # noqa: E402

OUTDIR = os.path.join(_HERE, "backtest")
JSONL = os.path.join(OUTDIR, "_v16_xs_bt.jsonl")
MD = os.path.join(OUTDIR, "_v16_xs_bt.md")
WARM = 60                      # 与家族一致：第 61 根起


def _pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    breadth = _data.load_breadth(refresh=False)
    panels = _data.load_pool(refresh=False)
    close = panels["close"]
    end = _data.complete_end(close.index)
    close = close.loc[:end]

    rows, fails = [], {}
    for code in close.columns:
        try:
            s = close[code].dropna()
            if len(s) <= WARM + 20:
                raise ValueError(f"有效 {len(s)} 根，不足预热")
            veh = pd.DataFrame({"open": s, "close": s}).iloc[WARM:]
            m, *_ = bt.eval_single(breadth, veh)
            rows.append(dict(
                kind="row", strategy="v16", code=code,
                name=_data.NAMES.get(code, code),
                start=str(veh.index[0].date()), end=str(veh.index[-1].date()),
                ann=m["ann"], dd=m["mdd"], sharpe=m["sharpe"],
                expo=m["exposure"], trades=m["trades"],
                win=m["t_stats"]["win_rate"],
                bh_ann=m["base_ann"], bh_dd=m["base_mdd"]))
        except Exception as exc:  # noqa: BLE001
            fails[code] = f"{type(exc).__name__}: {exc}"

    with io.open(JSONL, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    anns = [r["ann"] for r in rows]
    win_bh = [r["ann"] > r["bh_ann"] for r in rows]
    L = ["# V16 横截面（同一 TRIN 信号 × 54 只逐票）", "",
         "> 由 `backtest_xs.py` 生成。同一个市场级 `buy` 序列逐票套用：T+1 收盘、"
         "持 20 日、-8% 止损、单票满仓、5bp + 货基 + 365、第 61 根起。", "",
         f"> 有效 {len(rows)} 只 · 中位年化 {np.median(anns) * 100:+.2f}% · "
         f"跑赢自身买入持有 {np.mean(win_bh):.0%} · 失败 {len(fails)} 只", "",
         "| 代码 | 名称 | 区间 | 年化 | 回撤 | 夏普 | 曝光 | 笔数 | 胜率 | 买入持有 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: -x["ann"]):
        L.append(f"| `{r['code']}` | {r['name']} | {r['start']}~{r['end']} | "
                 f"{_pct(r['ann'])} | {_pct(r['dd'])} | {r['sharpe']:.2f} | "
                 f"{_pct(r['expo'], 0)} | {r['trades']} | {_pct(r['win'], 1)} | "
                 f"{_pct(r['bh_ann'])} / {_pct(r['bh_dd'])} |")
    L += ["", "**模拟结果，非投资建议。**"]
    with io.open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print(f"有效 {len(rows)} 只 · 中位年化 {np.median(anns) * 100:+.2f}% · "
          f"跑赢BH {np.mean(win_bh):.0%} · 失败 {len(fails)}")
    for c, e in sorted(fails.items()):
        print(f"  [失败] {c}: {e}")
    print(f"-> {JSONL}")
    print(f"-> {MD}")


if __name__ == "__main__":
    main()
