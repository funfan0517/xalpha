# -*- coding: utf-8 -*-
"""把开层 / 关层两份每日操作报告的单腿净值曲线画到同一张图。

实线 = 开层（`_daily_report.md`），虚线 = 关层（`_daily_report_off.md`）。
曲线直接复用 `_leg_rank_v2.py` 的 `evaluate_leg` / `evaluate_combo` 产物
（`ctx["final_curves"]`），与两张原图完全同源同尺。

开层一律实线、关层一律虚线；同一策略在开/关两口径用不同颜色（见 COLORS）。
基准满仓买入持有一开始就不叠层，开/关两口径完全相同 → 只画一条；
自适应波动层是显式叠加的同一条序列，两口径也重合 → 两种颜色叠画。
每个标的共 8 个策略条目、7 条可见曲线（基准共用）；组合沿用单体时用半透明实线/虚线，
让下方被重合的单体曲线仍能透出。

用法：
    python strategies/vol_legs/research/leg_rank_v2/comparison/_compare_on_off.py [leg ...]
不给 leg 时默认 `a500`；可一次传多个，如 `a500 ndx gold`。
产物：`comparison/charts/_compare_{leg}.png`（本脚本已移入 comparison/ 子目录）。
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))            # .../leg_rank_v2/comparison
_ROOT = os.path.dirname(_HERE)                                 # .../leg_rank_v2（主脚本所在）
_CHART_DIR = os.path.join(_HERE, "charts")
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _leg_rank_v2 as M  # noqa: E402  (导入时会补好 leg_rank_v2 / vol_legs 的 sys.path)
import _combo as C  # noqa: E402  (同尺引擎已从 leg_rank/ 迁入 leg_rank_v2/)

# 开/关层同策略用不同颜色；基准两口径共用一条灰线
COLORS = {
    "基准策略": "#8a8a8a",
    "波动层·开": "#2b7bba",
    "波动层·关": "#7fb3d5",
    "最优单体·开": "#d9822b",
    "最优单体·关": "#c0392b",
    "最优组合·开": "#7b52ab",
    "最优组合·关": "#16a085",
}


def compute(leg, eng, layer_on):
    """跑一遍单腿两阶段，取回与每日报告同尺的四策略曲线 + 终局对比行。"""
    rows = []
    ctx = M.evaluate_leg(leg, eng, rows, layer_on)
    _, ledger = M.evaluate_combo(leg, rows, ctx, layer_on)
    return ctx["final_curves"], ledger["final_compare"], ctx["px"]


def nav_of(curves, role, px):
    """终局曲线 → 起点归 1 的同尺净值序列。"""
    h = curves.get(role)
    if h is None:
        return None
    hs = pd.Series(h).reindex(px.index).fillna(0.0).astype("float64").clip(0.0, 1.0)
    nav = C.nav_series(hs, px)
    return nav / nav.iloc[0]


def _short(row, role):
    if role == "最优组合策略" and row.get("inherited"):
        return "沿用最优单体"
    return row.get("short") or "—"


def plot(leg, eng):
    plt = M._stage3_plt()
    import matplotlib.dates as mdates

    curves_on, fc_on, px_on = compute(leg, eng, True)
    curves_off, fc_off, px_off = compute(leg, eng, False)
    if list(px_on.index) != list(px_off.index):
        raise RuntimeError(f"{leg}: 开/关层行情轴不一致，停止绘图")
    px = px_on
    on = {r["role"]: r for r in fc_on}
    off = {r["role"]: r for r in fc_off}
    cutoff = max(on.get("基准策略", {}).get("cutoff") or "",
                 off.get("基准策略", {}).get("cutoff") or "") or "—"

    fig, ax = plt.subplots(figsize=(13.6, 7.4))

    # 基准：两口径完全相同，只画一条
    nav = nav_of(curves_on, "基准策略", px)
    if nav is not None:
        ax.plot(nav.index, nav.to_numpy(), color=COLORS["基准策略"], lw=1.35,
                label="基准（买入持有，开/关层共用）")

    # 波动层：同一条显式叠加序列，两口径重合 → 两种颜色实线 + 虚线叠画
    nav = nav_of(curves_on, "波动层策略", px)
    if nav is not None:
        ax.plot(nav.index, nav.to_numpy(), color=COLORS["波动层·开"], lw=1.75,
                label="自适应波动层·开（叠加基准）")
        ax.plot(nav.index, nav.to_numpy(), color=COLORS["波动层·关"], lw=2.2,
                ls="--", alpha=0.85, label="自适应波动层·关（与开重合）")

    # 最优单体 / 最优组合：开层实线、关层虚线；同策略开/关不同颜色
    for role, short_role in (("最优单体策略", "最优单体"), ("最优组合策略", "最优组合")):
        _color, lw, _ls = M.CURVE_STYLES[role]
        for layer_on, fmap, curves in ((True, on, curves_on), (False, off, curves_off)):
            nav = nav_of(curves, role, px)
            row = fmap.get(role)
            if nav is None or row is None:
                continue
            tag = "开层" if layer_on else "关层"
            inherited = bool(row.get("inherited"))
            color = COLORS[f"{short_role}·{tag[0]}"]  # 开/关层不同色
            # 开层一律实线（含沿用单体的组合）；沿用导致重合时用半透明让下方单体透出
            ls = "-" if layer_on else "--"
            suffix = "，与单体重合" if inherited else ""
            lab = (f"{short_role}·{tag}（{_short(row, role)}）"
                   f"今日 {M._pct_pos(row.get('today'))}{suffix}")
            ax.plot(nav.index, nav.to_numpy(), color=color,
                    lw=lw + (0.3 if inherited else 0), ls=ls,
                    alpha=0.55 if inherited else 1.0, label=lab)

    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"{M.NAMES[leg]}（{leg}）· 开层（实线）vs 关层（虚线）四策略同尺净值\n"
                 f"行情截止 {cutoff} · 预热 300 根后的统计窗口 · 起点归 1；"
                 f"8 个策略条目 / 7 条曲线（基准两口径共用）",
                 fontsize=13, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    locator = mdates.AutoDateLocator(maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlim(px.index[0], px.index[-1])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.0, frameon=False, loc="upper left", ncol=2)
    fig.text(0.012, 0.014,
             "同尺口径：7 日锁仓 + 10pp 幅度阈值；空仓按年化 1.40% 货基计息；"
             "实线=开层、虚线=关层，同策略开/关层用不同颜色；"
             "波动层两口径为同一序列，组合沿用单体时半透明叠画。机械规则输出，非投资建议。",
             fontsize=7.8, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    out = os.path.join(_CHART_DIR, f"_compare_{leg}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"[compare_on_off] {leg} -> {out}")


def main():
    legs = [a.lower() for a in sys.argv[1:]] or ["a500"]
    unknown = [x for x in legs if x not in M.LEGS]
    if unknown:
        raise SystemExit(f"未知标的 {unknown}；可选：{list(M.LEGS)}")
    eng = C.Engines()
    for leg in legs:
        plot(leg, eng)


if __name__ == "__main__":
    main()
