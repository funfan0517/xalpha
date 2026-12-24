# -*- coding: utf-8 -*-
"""七腿目标带权重下三组合对比图（与 _portfolio_compare.md 同源同尺）。

两张图（相对脚本自身）：
  - `_portfolio_compare.png`：三格共享 x 轴 —— 累计净值（起点归 1）、回撤、加权实际仓位；
  - `_portfolio_compare_annual.png`：分年度收益分组柱 + 逐腿夏普分组柱。

口径完全复用 `_portfolio_compare.py`（build_ctx / perf / STRATS / W）：
7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓 1.40% 货基计息，并集交易日历。

用法：python strategies/vol_legs/research/specified_strategy/research/portfolio_compare/_plot_compare.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.dates as mdates
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _portfolio_compare as PC  # noqa: E402

_C = PC.C
_COLORS = ["#555555", "#7b52ab", "#2c6fbb"]
_LABELS = ["基准策略（恒定持有）", "指定策略（人工指定主策略）", "全按波动层策略（自适应波动层）"]
_SHORT = ["基准持有", "指定策略 ★", "全波动层"]
_HFIELDS = ("bh", "main", "vol")


def _build():
    ctx = PC.build_ctx()
    dates, _common = PC.build_dates(ctx)
    out = {}
    for key, hfield in zip(PC.STRATS, _HFIELDS):
        r_by_leg, h_by_leg = PC.sleeve_frames(ctx, hfield)
        r, h = PC.port_returns(r_by_leg, h_by_leg, dates, PC.W)
        m = PC.perf(r)
        m.update(r=r, h=h)
        out[key] = m
    return ctx, dates, out


def _style(ax):
    ax.grid(ls="--", lw=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelsize=8.5)


def _plot_main(plt, dates, res):
    fig, axes = plt.subplots(3, 1, figsize=(13.2, 10.6), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.1, 1.0]})
    for i, (key, color) in enumerate(zip(PC.STRATS, _COLORS)):
        m = res[key]
        nav = (1.0 + m["r"]).cumprod()
        dd = nav / nav.cummax() - 1.0
        lw = 1.9 if i == 1 else 1.5
        ls = "--" if i == 0 else "-"
        lab = (f"{_LABELS[i]}  年化 {m['ann']:+.2%} · 回撤 {m['mdd']:.2%} · "
               f"夏普 {m['sharpe']:+.3f} · Calmar {m['calmar']:+.3f}")
        axes[0].plot(nav.index, nav.values, color=color, lw=lw, ls=ls, label=lab, alpha=0.95)
        axes[1].plot(dd.index, dd.values * 100.0, color=color, lw=lw, ls=ls, alpha=0.95)
        axes[2].plot(m["h"].index, m["h"].values * 100.0, color=color, lw=lw, ls=ls, alpha=0.95)

    axes[0].axhline(1.0, color="#bbb", lw=0.8, ls=":")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.10),
                   ncol=1, fontsize=9.2, frameon=False, labelspacing=0.45)
    axes[0].set_ylabel("累计净值（起点 = 1）", fontsize=9.5)
    axes[1].axhline(0.0, color="#bbb", lw=0.8, ls=":")
    axes[1].set_ylabel("回撤（%）", fontsize=9.5)
    axes[2].set_ylabel("加权实际仓位（%）", fontsize=9.5)
    axes[2].set_ylim(0, 105)
    for ax in axes:
        _style(ax)
    cut = str(dates[-1].date())
    fig.suptitle(f"七腿目标带权重（平摊 100 仓位）· 三组合收益对比 · 数据截止 {cut}",
                 x=0.012, ha="left", y=0.992, fontsize=14.0,
                 color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.008,
             "同尺口径：7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓 1.40% 货基计息；并集交易日历，"
             "某腿休市日维持前日仓位并计货基。权重取 rule.py 目标带 2.5/2.5/10/10/2.5/2.5/10 平摊到 100；"
             "日度恒定配比、未计跨腿再平衡成本；模拟结果非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.024, 1.0, 0.965), h_pad=1.2)
    out = os.path.join(_HERE, "_portfolio_compare.png")
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def _plot_breakdown(plt, ctx, dates, res):
    fig, axes = plt.subplots(2, 1, figsize=(13.2, 9.2))
    yrs = sorted(set(dates.year))
    x = np.arange(len(yrs))
    w = 0.26
    for i, key in enumerate(PC.STRATS):
        vals = []
        for y in yrs:
            rr = res[key]["r"]
            vals.append(float((1.0 + rr[rr.index.year == y]).prod() - 1.0) * 100.0)
        axes[0].bar(x + (i - 1) * w, vals, width=w, color=_COLORS[i],
                    label=_SHORT[i], alpha=0.92)
    axes[0].axhline(0.0, color="#888", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([str(y) for y in yrs])
    axes[0].set_ylabel("年度收益（%）", fontsize=9.5)
    axes[0].set_title("分年度收益（固定权重，日度再平衡口径）", fontsize=10.5, loc="left",
                      color="#1b2b3a")
    axes[0].legend(loc="upper right", fontsize=9, frameon=False, ncol=3)
    axes[0].grid(axis="y", ls="--", lw=0.6, alpha=0.4)
    axes[0].set_axisbelow(True)
    for s in ("top", "right"):
        axes[0].spines[s].set_visible(False)

    legs = list(PC.W)
    names = [PC.rule.LEGS[lg]["name"] for lg in legs]
    x2 = np.arange(len(legs))
    for i, hfield in enumerate(_HFIELDS):
        # 与 _portfolio_compare.md §5 同源：单腿夏普不受权重影响
        vals = [_C.metrics(ctx[lg][hfield], ctx[lg]["px"], locked=True)["sharpe"]
                for lg in legs]
        axes[1].bar(x2 + (i - 1) * w, vals, width=w, color=_COLORS[i],
                    label=_SHORT[i], alpha=0.92)
    axes[1].axhline(0.0, color="#888", lw=0.8)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels([f"{nm}\n({PC.W[lg]:.2%})" for nm, lg in zip(names, legs)], fontsize=8.6)
    axes[1].set_ylabel("单腿夏普", fontsize=9.5)
    axes[1].set_title("逐腿夏普贡献（括号内为平摊权重；与 _portfolio_compare.md §5 同口径）",
                      fontsize=10.5, loc="left", color="#1b2b3a", pad=28)
    axes[1].legend(loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.10),
                   fontsize=9, frameon=False, ncol=3)
    axes[1].grid(axis="y", ls="--", lw=0.6, alpha=0.4)
    axes[1].set_axisbelow(True)
    for s in ("top", "right"):
        axes[1].spines[s].set_visible(False)

    cut = str(dates[-1].date())
    fig.suptitle(f"三组合分年度与逐腿贡献拆解 · 数据截止 {cut}",
                 x=0.012, ha="left", y=0.992, fontsize=14.0,
                 color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.008,
             "夏普 = (年化 − 1.40%) / 年化波动，与 leg_rank_v2 同口径；单腿权重为 rule.py 目标带平摊。"
             "仅统计回测，模拟结果非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.024, 1.0, 0.965), h_pad=1.6)
    out = os.path.join(_HERE, "_portfolio_compare_annual.png")
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def build():
    plt = _C._plt()
    ctx, dates, res = _build()
    out1 = _plot_main(plt, dates, res)
    out2 = _plot_breakdown(plt, ctx, dates, res)
    print(f"[portfolio_compare] -> {out1}")
    print(f"[portfolio_compare] -> {out2}")
    return [out1, out2]


if __name__ == "__main__":
    build()
