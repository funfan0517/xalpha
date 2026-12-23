# -*- coding: utf-8 -*-
"""板块2 人工指定策略 · 各标的对比图（每腿一张）。

按 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md`
指定清单逐腿绘制同尺净值曲线，包含：
- 恒持基准（满仓买入持有，两口径共用，灰虚线）
- 自适应波动层（叠加基准，两口径共用）
- 辅策略（观察，按表内顺序）
- 主策略 ★（执行，加粗红线）

口径完全复用 `_board2_positions.py`（`resolve_spec` + `C.nav_series`）：
7 日 FIFO 锁仓 + 10pp 幅度阈值 + 300 根预热 + 空仓 1.40% 货基计息，起点归 1。
曲线风格参考 `kc50_v2v12v23_combo/_plot_compare.py` 与 `combo_v10_v12/_curves_ndx.png`。

产物（相对脚本自身）：`../charts/_curves_{leg}.png`（七腿共 7 张）+
`../charts/_curves_grid.png`（七腿整体总览图；板块2 卡片引用）。
用法：python strategies/vol_legs/research/specified_strategy/daily/_plot_curves.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))            # .../research/specified_strategy/daily
_SPEC = os.path.dirname(_HERE)                                # .../research/specified_strategy
_RES = os.path.dirname(_SPEC)                                 # .../vol_legs/research
_VL = os.path.dirname(_RES)                                   # .../vol_legs
_LR = os.path.join(_RES, "leg_rank_v2")
for _p in (_HERE, _LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _board2_positions as BP  # noqa: E402
import _combo as C  # noqa: E402
import _leg_rank_v2 as M  # noqa: E402

CHART_DIR = os.path.join(_SPEC, "charts")

# 颜色语义：基准=灰虚线，波动层=steel，辅=蓝/橙/绿…，主=红加粗
_C_BENCH = "#8a8a8a"
_C_VOL = "#5b6b7a"
_AUX_COLORS = ["#2b7bba", "#d98c00", "#1f7a5a", "#7b52ab", "#6a9fb5", "#b8860b"]
_C_MAIN = "#c0392b"


def _today(h, px):
    return float(pd.Series(h).reindex(px.index).ffill().fillna(0.0).iloc[-1])


def _curves_for_leg(leg, pk, ctx_on, ctx_off, rows_on, rows_off):
    """返回 [(role, name, series, color, ls, lw)]，顺序：基准/波动层/辅策略/主策略。"""
    px = ctx_on["px"]
    out = [(("基准", "恒持基准", ctx_on["use"]["bh"], _C_BENCH, "--", 1.2))]
    vol_name = "自适应波动层" + (" ★" if pk.get("vol_star") else "")
    out.append(("辅（基准）", vol_name, ctx_on["vol_layer_px"], _C_VOL, "-", 1.4))

    aux = [s for s in pk.get("aux", []) if s not in (BP._BH_KEY, BP._VOL_KEY)]
    for i, spec in enumerate(aux):
        res = BP.resolve_spec(leg, spec, ctx_on, ctx_off, rows_on, rows_off)
        if res is None:
            continue
        series, _ctx, _layer, _kind, _label = res
        out.append(("辅策略", spec, series, _AUX_COLORS[i % len(_AUX_COLORS)], "-", 1.4))

    main_spec = pk.get("main")
    if main_spec and main_spec not in (BP._BH_KEY, BP._VOL_KEY):
        res = BP.resolve_spec(leg, main_spec, ctx_on, ctx_off, rows_on, rows_off)
        if res is not None:
            series, _ctx, _layer, _kind, _label = res
            out.append(("主策略 ★", main_spec, series, _C_MAIN, "-", 2.0))
    return out, px


def _draw(ax, curves, px, legend_font=9):
    """在 ax 上画一组曲线并设图例（返回标签列表）。"""
    labels = []
    for role, name, h, color, ls, lw in curves:
        nav = C.nav_series(h, px)
        nav = (nav / nav.iloc[0]).clip(lower=1e-6)
        ax.plot(nav.index, nav.values, lw=lw, color=color, ls=ls, label=name, alpha=0.95)
        t = _today(h, px)
        if role == "基准":
            labels.append(f"恒持基准（今日 {t:.0%}）")
        elif role == "辅（基准）":
            labels.append(f"{name}（今日 {t:.0%}）")
        else:
            labels.append(f"{role} {name}（今日 {t:.0%}）")
    ax.legend(labels, loc="upper left", fontsize=legend_font, frameon=True)
    ax.set_ylabel("净值（起点归 1）")
    ax.grid(alpha=0.25)
    return labels


def _plot_leg(plt, leg, curves, px):
    fig, ax = plt.subplots(figsize=(12, 6.4))
    _draw(ax, curves, px)
    cut = str(px.index[-1].date())
    ax.set_title(f"{M.NAMES[leg]}（{C.CODES[leg]}）指定策略对比 · 数据截止 {cut}")
    ax.text(0.01, 0.02,
            "7 日 FIFO 锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基；起点归 1；模拟结果非投资建议。"
            "主策略 ★ 执行，辅策略与自适应波动层仅参考；来源 _vol_board2_picks.md。",
            transform=ax.transAxes, fontsize=8, color="#555555")
    fig.autofmt_xdate()
    fig.tight_layout()
    os.makedirs(CHART_DIR, exist_ok=True)
    out = os.path.join(CHART_DIR, f"_curves_{leg}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _plot_grid(plt, items):
    """七腿总览图：2 列 × 4 行（7 格曲线 + 末格「主策略今日仓位」汇总）。"""
    import numpy as np

    ncol = 2
    nrow = int(np.ceil((len(items) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(8.6 * ncol, 4.6 * nrow + 1.4))
    axes = np.atleast_1d(axes).ravel()
    main_lines = ["主策略（★ 执行）今日仓位", ""]
    for ax, (leg, curves, px) in zip(axes, items):
        _draw(ax, curves, px, legend_font=6.2)
        cut = str(px.index[-1].date())
        ax.set_title(f"{M.NAMES[leg]}（{C.CODES[leg]}）· 数据截止 {cut}", fontsize=9.2, loc="left")
        ax.tick_params(labelsize=7.4)
        main = next((c for c in curves if c[0] == "主策略 ★"), None)
        if main is not None:
            main_lines.append(
                f"{M.NAMES[leg]}  {main[1]}  {_today(main[2], px):.0%}")
    spare = list(axes[len(items):])
    if spare:
        ax = spare[0]
        ax.axis("off")
        ax.text(0.0, 1.0, "\n".join(main_lines), va="top", ha="left",
                fontsize=9.5, color="#1b2b3a", linespacing=1.9, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")
    cut = str(max(px.index[-1] for _lg, _c, px in items).date())
    fig.suptitle(f"板块2 波动类 · 人工指定策略对比总图（七腿，各腿起点归 1）· 数据截止 {cut}",
                 x=0.012, ha="left", y=0.992, fontsize=14.0,
                 color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.008,
             "7 日 FIFO 锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基；起点归 1；模拟结果非投资建议。"
             "主策略 ★ 执行，辅策略与自适应波动层仅参考；来源 _vol_board2_picks.md。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.018, 1.0, 0.978))
    out = os.path.join(CHART_DIR, "_curves_grid.png")
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    return out


def build():
    plt = C._plt()
    picks = BP.parse_picks()
    eng = C.Engines()
    outs, items = [], []
    for leg, pk in picks.items():
        rows_on, rows_off = [], []
        ctx_on = M.evaluate_leg(leg, eng, rows_on, layer_on=True)
        ctx_off = M.evaluate_leg(leg, eng, rows_off, layer_on=False)
        curves, px = _curves_for_leg(leg, pk, ctx_on, ctx_off, rows_on, rows_off)
        out = _plot_leg(plt, leg, curves, px)
        outs.append(out)
        items.append((leg, curves, px))
        print(f"[specified_curves] {leg} -> {out}", flush=True)
    grid = _plot_grid(plt, items)
    print(f"[specified_curves] grid -> {grid}", flush=True)
    print(f"[specified_curves] {len(outs)} charts -> {CHART_DIR}")
    return outs


if __name__ == "__main__":
    build()
