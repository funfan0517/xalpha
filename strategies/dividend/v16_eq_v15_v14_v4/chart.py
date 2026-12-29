#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V16 · 与恒持基准 / V4 / V15 / V14 的统一口径净值 + 回撤对比图

统一口径（不同口径的不加入对比）：
* 同窗同尺：同一 32 个月窗口、同一 10 只基金累计净值、月末信号次月生效、
  单边 0.10%、空仓 1.5%/年；
* 同资金口径：总资金 100%，任一月末权重之和 ≤ 100%（无杠杆、可直接执行）；
* 各自完整规则：V16 为可执行归一化 `(v15 + v14/7 + v4_base) / 3 × v4_mult`，
  其余各策略（V4 / V15 / V14 各 1/7 资金 / 10 只等权恒持）均按自身原生规则运行。

输出双面板 PNG：上图归一化累计净值（起点 = 1），下图回撤（underwater，%）。

用法：python strategies/dividend/v16_eq_v15_v14_v4/chart.py
产物：backtest/_v16_compare.png
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import backtest as B  # noqa: E402  pylint: disable=wrong-import-position
import rule  # noqa: E402  pylint: disable=wrong-import-position

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# 统一口径的 5 条曲线；顺序即绘图层次（V16 最后画，压在最上层）
STYLE = [
    ("10 只等权买入持有", "#555555", "--", 1.6, "恒持基准（10 只等权）"),
    ("V14", "#e67e22", "-.", 1.8, "V14（7 标的各 1/7 资金）"),
    ("V15", "#2e86c1", "-.", 1.8, "V15（双因子温度闸）"),
    ("V4", "#1e8449", "-", 2.0, "V4（RSI14 择时）"),
    ("V16", "#c0392b", "-", 2.8, "V16（三等权 × V4 档位 · 可执行归一化）"),
]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    b = B.build()
    curves, perfs = b["curves"], b["perfs"]
    start, end = str(b["Rdf"].index[0].date()), str(b["Rdf"].index[-1].date())

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13, 9), sharex=True,
        gridspec_kw=dict(height_ratios=[2.0, 1.0], hspace=0.10))
    fig.patch.set_facecolor("white")

    for key, color, ls, lw, label in STYLE:
        s = curves[key]
        nav = s / s.iloc[0]
        dd = s / s.cummax() - 1.0
        if key == "V16":
            ax2.fill_between(dd.index, dd.to_numpy() * 100, 0,
                             color=color, alpha=0.12, linewidth=0)
        p = perfs.get(key)
        if p is not None:
            leg = f"{label}　年化 {p['cagr']:.1f}% · 夏普 {p['sharpe']:.2f} · MDD {p['mdd']:.1f}%"
        else:
            leg = (f"{label}　年化 {b['ev']['bench_cagr']:.1f}% · "
                   f"夏普 {b['ev']['bench_sharpe']:.2f} · MDD {b['ev']['bench_mdd']:.1f}%")
        ax1.plot(nav.index, nav.to_numpy(), color=color, linestyle=ls,
                 linewidth=lw, label=leg, zorder=6 if key == "V16" else 2)
        ax2.plot(dd.index, dd.to_numpy() * 100, color=color, linestyle=ls,
                 linewidth=lw, zorder=6 if key == "V16" else 2)

    ax1.axhline(1.0, color="#999999", linewidth=0.8, linestyle=":")
    ax1.set_title("V16 vs 恒持 / V4 / V15 / V14（统一口径 · 总资金 100% · 无杠杆）",
                  fontsize=15, fontweight="bold", pad=12)
    ax1.set_ylabel("归一化累计净值（起点 = 1）", fontsize=11)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", fontsize=9.5, framealpha=0.94,
               edgecolor="#cccccc", labelspacing=0.6)
    ax1.text(0.99, 0.03,
             "V16 = (v15 + v14/7 + v4_base) / 3 × v4_mult（档位只乘一次）\n"
             f"窗口 {start} ~ {end} · {len(b['Rdf'])} 个月 · 权重和 ≤ 100%",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=9,
             color="#444444", bbox=dict(boxstyle="round,pad=0.4", fc="#fafafa",
                                        ec="#dddddd", alpha=0.9))

    ax2.set_ylabel("回撤（%）", fontsize=11)
    ax2.axhline(0, color="#999999", linewidth=0.8)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.set_xlim(b["Rdf"].index[0], b["Rdf"].index[-1])
    plt.setp(ax2.get_xticklabels(), rotation=30, ha="right", fontsize=9)

    fig.text(0.5, 0.012,
             "统一口径：月末信号次月生效 · 单边 0.10% · 空仓 1.5%/年 · 总资金 100%、权重和 ≤ 100% · "
             "V14 按 7 标的各 1/7 资金独立执行；不同口径（总卡片原公式峰值 263.3%、V14 原样相加 590% 杠杆）不加入对比 · "
             "模拟结果，非投资建议",
             ha="center", fontsize=8.5, color="#666666")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.92, bottom=0.115)

    out = os.path.join(rule.BACKTEST_DIR, "_v16_compare.png")
    os.makedirs(rule.BACKTEST_DIR, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"[v16] 对比图 -> {os.path.relpath(out, rule.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
