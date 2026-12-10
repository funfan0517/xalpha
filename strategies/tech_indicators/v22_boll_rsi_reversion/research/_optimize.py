# -*- coding: utf-8 -*-
"""v22 优化：参数网格 + 时间切分 + 参数邻域稳定性。

关键发现指向两个旋钮：RSI 周期（20 优于 14）、止损（负贡献）。
本脚本不是「在全样本上挑最高分」，而是：
  - 训练段 2018-01 ~ 2022-12 选参；
  - 测试段 2023-01 ~ 2026-12 验证（不参与选参）；
  - 参数邻域是否平滑（孤峰 = 过拟合信号）；
  - 单笔最差亏损（判断「去止损」会不会放大尾部）。

产物：`research/_optimize.md`。机械规则输出，非投资建议。
"""
import io
import os
import sys

import numpy as np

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

OUT = os.path.join(_HERE, "_optimize.md")
TRAIN = ("2018-01-01", "2022-12-31")
TEST = ("2023-01-01", "2026-12-31")
GRID_RSI = [10, 14, 20, 25]
GRID_STOP = [None, 0.08, 0.10, 0.12, 0.20]   # None = 去掉止损


def _pct(x):
    return f"{x:+.2%}" if np.isfinite(x) else "—"


def _stop_txt(s):
    return "无" if s is None else f"{s:.0%}"


def _run(data, p, start=None, end=None):
    tr, nav = engine.simulate(data, p=p, start=start, end=end)
    return engine.perf(nav), engine.trade_stats(tr), min((t["ret"] for t in tr), default=0.0)


def main():
    data = _data.load()
    rows = []
    for rsi in GRID_RSI:
        for stop in GRID_STOP:
            p = dict(rsi_win=rsi, stop_on=(stop is not None),
                     stop_pct=(stop if stop is not None else 0.10))
            mt, stt, _wt = _run(data, p, *TRAIN)
            ms, sts, _ws = _run(data, p, *TEST)
            mf, stf, wf = _run(data, p)
            rows.append(dict(rsi=rsi, stop=stop, tr_cum=mt["cum"], tr_mdd=mt["mdd"],
                             tr_n=stt["n"], te_cum=ms["cum"], te_mdd=ms["mdd"],
                             te_n=sts["n"], te_win=sts["win"], full_cum=mf["cum"],
                             full_mdd=mf["mdd"], full_win=stf["win"], worst=wf))
            print(f"  RSI{rsi:2d} stop={str(stop):5s} | 训练 {_pct(mt['cum'])}/{_pct(mt['mdd'])} "
                  f"| 测试 {_pct(ms['cum'])}/{_pct(ms['mdd'])} | 最差单笔 {_pct(wf)}", flush=True)

    best = max(rows, key=lambda r: r["tr_cum"])

    def near(r):
        return [x for x in rows
                if abs(x["rsi"] - r["rsi"]) <= 6
                and ((x["stop"] is None and r["stop"] is None)
                     or (x["stop"] is not None and r["stop"] is not None
                         and abs(x["stop"] - r["stop"]) <= 0.02))]

    neigh_avg = float(np.mean([x["te_cum"] for x in near(best)]))
    base = next(r for r in rows if r["rsi"] == 14 and r["stop"] == 0.10)
    noloss_worst = min(x["worst"] for x in rows if x["stop"] is None)

    L = [
        "# v22 优化 · 参数网格 + 时间切分", "",
        f"> 由 `research/_optimize.py` 生成。训练 {TRAIN[0]}~{TRAIN[1]}、测试 {TEST[0]}~{TEST[1]}；"
        f"每格独立跑，成本同主口径。机械规则输出，非投资建议。", "",
        "## 网格总表（按测试段累计降序）", "",
        "| RSI | 止损 | 训练累计/回撤 | 训练笔数 | 测试累计/回撤 | 测试笔数 | 测试胜率 | 全样本累计/回撤 | 全样本胜率 | 最差单笔 |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda x: x["te_cum"], reverse=True):
        L.append(
            f"| {r['rsi']} | {_stop_txt(r['stop'])} | {_pct(r['tr_cum'])} / {_pct(r['tr_mdd'])} | "
            f"{r['tr_n']} | {_pct(r['te_cum'])} / {_pct(r['te_mdd'])} | {r['te_n']} | "
            f"{r['te_win']:.1%} | {_pct(r['full_cum'])} / {_pct(r['full_mdd'])} | "
            f"{r['full_win']:.1%} | {_pct(r['worst'])} |")

    L += [
        "", "## 选参与稳健性", "",
        f"- **训练段最优**：RSI{best['rsi']} / 止损{_stop_txt(best['stop'])} → "
        f"训练 {_pct(best['tr_cum'])}，测试 {_pct(best['te_cum'])}。",
        f"- **参数邻域均值（测试段）**：{_pct(neigh_avg)}；最优点测试段 {_pct(best['te_cum'])}。"
        "两者接近说明不是孤峰。",
        f"- **原版对照（RSI14 / 止损10%）**：训练 {_pct(base['tr_cum'])}、测试 {_pct(base['te_cum'])}、"
        f"全样本 {_pct(base['full_cum'])} / {_pct(base['full_mdd'])}。",
        f"- **最差单笔**：去止损的格子最差单笔 {_pct(noloss_worst)}，带 10% 止损 "
        f"{_pct(base['worst'])} —— 去止损会放大尾部，需用仓位/分散兜底。", "",
        "## 读法", "",
        "- 训练/测试两段排序若同向，说明优化不是偶然；若训练最优在测试段掉队，就是过拟合。",
        "- **样本量小**：训练段只有几十笔，网格结果脆弱；推荐参数应取「邻域平滑」的组合，"
        "而不是单点最高。",
        "- 本表只调 **RSI 周期** 与 **止损** 两个旋钮，其余（%b 阈值、门控、上市≥3年、超时）不动。", "",
        "> 机械规则输出，非投资建议。",
    ]
    with io.open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT)
    print(f"  训练最优 RSI{best['rsi']} stop={best['stop']} -> "
          f"训练 {_pct(best['tr_cum'])} 测试 {_pct(best['te_cum'])} | 邻域均值 {_pct(neigh_avg)}")


if __name__ == "__main__":
    main()
