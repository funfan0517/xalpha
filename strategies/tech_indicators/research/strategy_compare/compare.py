# -*- coding: utf-8 -*-
"""技术指标策略 · 9 策略横向对比（同一引擎统一重算，口径一致）。

候选：v2 MACD+KDJ / v3 MACD+BOLL / v4 BOLL_KDJ_MACD / v6 打分制 / v7 风格路由 /
v11 MA / v13 MACD / v17 八态 / v22 布林+RSI（2026-12-11 用户指定；v20 已于 2026-12-16 移出）。
全部在同一引擎、同一窗口（各自全历史、第 61 交易日起）、同一口径下逐标的回测，
取全池中位数对照；买入持有仅作基准。

口径差异（用户 2026-12-11 要求强行统一接口，如实标注）：
v7 路由表官方分期 2023/2024、v17 八态预热 270 根且接到家族行情库、v22 买卖点自算
且要求上市 ≥3 年
—— 信号生成口径与其余候选不同，见报告 §读法。

产物（相对本文件）：_comparison_report.md、_comparison_{REF}.png。
模拟结果，非投资建议。研究产物，不进每日看板/调度。

用法：python strategies/tech_indicators/research/strategy_compare/compare.py
"""
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _sig9 as S  # noqa: E402


def _row(label, a, style, note):
    return (f"| {label} | {style} | {S.pct(a['ann'])} | {S.pct(a['dd'])} | {a['sharpe']:.2f} | "
            f"{a['expo']:.0%} | {S.pct(a['beat_bh'])} | {a['trades']} | "
            f"{a['profit_factor']:.2f} | {note} |")


def _agg(m, label):
    rows = list(m[label].values())
    med = lambda k: float(np.median([r[k] for r in rows if r.get(k) is not None]))
    return dict(
        ann=med("ann"), dd=med("dd"), sharpe=med("sharpe"), expo=med("expo"),
        beat_bh=float(np.mean([r["ann"] > r["bh_ann"] for r in rows])),
        trades=int(sum(r["trades"] for r in rows)),
    )


def main():
    m, curves, dates_ref, ref, meta = S.matrix()
    names = S.names(meta)
    labels = S.LABELS
    n = len(m[labels[0]])

    bh_rows = []
    for c, r in m[labels[0]].items():
        bh_rows.append(dict(ann=r["bh_ann"], dd=r["bh_dd"], expo=1.0))
    bh_agg = dict(ann=float(np.median([r["ann"] for r in bh_rows])),
                  dd=float(np.median([r["dd"] for r in bh_rows])))
    aggs = {lb: _agg(m, lb) for lb in labels}

    L = [
        f"# 技术指标策略 · {len(labels)} 策略横向对比", "",
        f"> 由 `strategies/tech_indicators/research/strategy_compare/compare.py` 生成。",
        f"> {n} 只场内 ETF（_universe.md 第三类）· 各自最长可用历史（指标预热后）· 仓位比例 0%~100% · "
        "信号 T 日收盘出、**T+1 日收盘成交** · 单边 5bp + 空仓货基 1.40% · 年化按 365 日历日 · 夏普 rf=0 · 同一引擎统一重算。",
        "> 候选 = v2/v3/v4/v6/v7/v11/v13/v17/v22，买入持有只作基准。", "",
        f"## 全池中位数对照（{n} 只）", "",
        "| 策略 | 风格 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 跑赢买入持有 | 交易 | 备注 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for lb in labels:
        a = aggs[lb]
        L.append(f"| {lb} | {S.STYLE[lb]} | {S.pct(a['ann'])} | {S.pct(a['dd'])} | {a['sharpe']:.2f} | "
                 f"{a['expo']:.0%} | {S.pct(a['beat_bh'])} | {a['trades']} | {S.NOTE[lb]} |")
    L.append(f"| 买入持有(基准) | 基准 | {S.pct(bh_agg['ann'])} | {S.pct(bh_agg['dd'])} | "
             "— | 100% | — | 1 | 全程持有 |")

    L += [
        "",
        f"## 代表标的 {names.get(ref, ref)}（{ref}，池内第一只）",
        "",
        "| 策略 | 年化 | 最大回撤 | 夏普 | 交易 | 跑赢买入持有 |",
        "|---|---|---|---|---|---|",
    ]
    r0 = m[labels[0]][ref]
    L.append(f"| 买入持有 | {S.pct(r0['bh_ann'])} | {S.pct(r0['bh_dd'])} | — | 1 | — |")
    for lb in labels:
        r = m[lb][ref]
        L.append(f"| {lb} | {S.pct(r['ann'])} | {S.pct(r['dd'])} | {r['sharpe']:.2f} | "
                 f"{r['trades']} | {S.pct(r['ann'] - r['bh_ann'])} |")

    best_ann = max(labels, key=lambda lb: aggs[lb]["ann"])
    best_sh = max(labels, key=lambda lb: aggs[lb]["sharpe"])
    best_dd = min(labels, key=lambda lb: abs(aggs[lb]["dd"]))
    L += [
        "",
        "## 结论", "",
        f"- **中位年化最高 = {best_ann}**（{S.pct(aggs[best_ann]['ann'])}）；"
        f"**中位夏普最高 = {best_sh}**（{aggs[best_sh]['sharpe']:.2f}）；"
        f"**中位回撤最小 = {best_dd}**（{S.pct(aggs[best_dd]['dd'])}）。",
        "- 低回撤通常靠低曝光换来，需结合「中位曝光」列一起读；跑赢买入持有在多数行业主题 ETF "
        "上并非难事（恒持中位年化常为负）。",
        "",
        "> 口径（2026-12-11 统一）：仓位 0%~100%、单边 5bp（按 |Δw| 计）、空仓货基 1.40%、"
        "年化/波动/夏普按 365 日历日、夏普 rf=0。",
        "> **口径差异（用户要求强行统一接口，如实标注）**：v7 路由表官方分期 2023/2024 "
        "（本研究不重推映射）；v17 八态预热 270 根、前 270 根 sig=0，且判定接到家族行情库而非其自有库；"
        "v22 指标自算、上市 3 年内空仓、90 根超时。这三条与其它候选**不是严格同口径**，数字只作探索。",
        "> **模拟结果，非投资建议。** 研究产物，不进每日操作看板。",
    ]

    out_md = os.path.join(_HERE, "_comparison_report.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("报告:", out_md)
    _plot(dates_ref, curves, os.path.join(_HERE, f"_comparison_{ref}.png"), ref, names)


def _plot(dates, curves, path, code, names):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    x = pd.to_datetime(dates)
    fig, ax = plt.subplots(figsize=(13, 7))
    order = [S.BH] + list(S.LABELS)
    for lb in order:
        if lb in curves:
            lw = 2.2 if lb == S.BH else 1.3
            ax.plot(x, curves[lb], label=lb, linewidth=lw,
                    color="#888" if lb == S.BH else None)
    ax.set_title(f"{names.get(code, code)}（{code}） · {len(S.LABELS)} 策略净值对比（起=1）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("图:", path)


if __name__ == "__main__":
    main()
