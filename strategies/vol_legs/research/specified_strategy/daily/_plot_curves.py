# -*- coding: utf-8 -*-
"""板块2 人工指定策略 · 各标的对比图（每腿一张）。

按 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md`
指定清单逐腿绘制同尺净值曲线，包含：
- 恒持基准（满仓买入持有，灰线）
- 恒持货基基准（全程空仓按 1.40%/年逐日复利，青色虚线）
- 自适应波动层（叠加基准，灰蓝线）
- 辅策略（观察，按表内顺序）
- 主策略 ★（执行，紫线加粗）

版式与配色参考 `strategies/vol_legs/_plot_leg_core.py` 的单腿图（即看板
`data/digest/assets/vol_variants___v14_a500.png`）：上下两格共享 x 轴，上格 =
累计净值（起点归 1）+ 顶部图例 + 右下角最新日期/仓位标注，下格 = 主策略实际仓位
（蓝线 + 面积，右轴 σ20 年化），底部图注；**不绘制买卖点标记**（用户要求）。

口径完全复用 `_board2_positions.py`（`resolve_spec` + `C.nav_series`）：
7 日 FIFO 锁仓 + 10pp 幅度阈值 + 300 根预热 + 空仓 1.40% 货基计息，起点归 1。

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
import data as vdata  # noqa: E402

CHART_DIR = os.path.join(_SPEC, "charts")

# 颜色语义（对齐 _plot_leg_core.py 单腿图）：基准=灰、货基=青虚线、波动层=灰蓝、辅=蓝/橙/绿…，主=紫加粗
_C_BENCH = "#555555"
_C_CASH = "#2f9e8f"
_C_VOL = "#5b6b7a"
_AUX_COLORS = ["#2b7bba", "#d98c00", "#1f7a5a", "#6a9fb5", "#b8860b", "#8c564b"]
_C_MAIN = "#7b52ab"
_C_POS = "#2c6fbb"
_C_SIG = "#e07b39"


def _today(h, px):
    return float(pd.Series(h).reindex(px.index).ffill().fillna(0.0).iloc[-1])


def _curves_for_leg(leg, pk, ctx_on, ctx_off, rows_on, rows_off):
    """返回 [(role, name, series, color, ls, lw)]，顺序：基准/货基/波动层/辅策略/主策略。"""
    px = ctx_on["px"]
    out = [(("基准", "恒持基准", ctx_on["use"]["bh"], _C_BENCH, "-", 1.15))]
    # 恒持货基基准：全程空仓（h=0），C.nav_series 逐日按 CASH_D 复利，起点归 1 后即 1.40%/年趋势线
    out.append(("货基基准", "恒持货基",
                pd.Series(0.0, index=px.index), _C_CASH, "--", 1.25))
    vol_name = "自适应波动层" + (" ★" if pk.get("vol_star") else "")
    out.append(("辅（基准）", vol_name, ctx_on["vol_layer_px"], _C_VOL, "-", 1.3))

    aux = [s for s in pk.get("aux", []) if s not in (BP._BH_KEY, BP._VOL_KEY)]
    for i, spec in enumerate(aux):
        res = BP.resolve_spec(leg, spec, ctx_on, ctx_off, rows_on, rows_off)
        if res is None:
            continue
        series, _ctx, _layer, _kind, _label = res
        out.append(("辅策略", spec, series, _AUX_COLORS[i % len(_AUX_COLORS)], "-", 1.3))

    main_spec = pk.get("main")
    if main_spec and main_spec not in (BP._BH_KEY, BP._VOL_KEY):
        res = BP.resolve_spec(leg, main_spec, ctx_on, ctx_off, rows_on, rows_off)
        if res is not None:
            series, _ctx, _layer, _kind, _label = res
            out.append(("主策略 ★", main_spec, series, _C_MAIN, "-", 1.8))
    return out, px


def _line_label(role, name, h, px):
    """图例标签：名称 + 年化/回撤/夏普（主/辅策略再补曝光、往返/年）。"""
    m = M.mblock(pd.Series(h).reindex(px.index).fillna(0.0), px, 0, len(px))
    if not m:
        return name
    base = (f"{name}  {m['ann']:+.1%}/年 · 回撤 {m['mdd']:.1%} · 夏普 {m['sharpe']:.2f}")
    if role == "基准":
        return f"{base}（买入持有）"
    if role == "货基基准":
        return f"{name}  {m['ann']:+.1%}/年 · 回撤 {m['mdd']:.1%} · 全程空仓"
    d = pd.Series(h).reindex(px.index).diff().fillna(0.0).to_numpy()
    yrs = (px.index[-1] - px.index[0]).days / 365.25
    n_round = ((d > 1e-9).sum() + (d < -1e-9).sum()) / 2.0 / max(yrs, 1e-9)
    return f"{base} · 曝光 {m['expo']:.0%} · {n_round:.1f} 往返/年"


def _draw(ax, curves, px, legend_font=8.6, show_legend=True, legend_ncol=2,
          legend_above=True, legend_frame=False):
    """在 ax 上画一组曲线并设图例（返回标签列表）。"""
    labels = []
    for role, name, h, color, ls, lw in curves:
        nav = C.nav_series(h, px)
        nav = (nav / nav.iloc[0]).clip(lower=1e-6)
        ax.plot(nav.index, nav.values, lw=lw, color=color, ls=ls, alpha=0.95, zorder=3)
        labels.append(_line_label(role, name, h, px))
    if show_legend:
        if legend_above:
            ax.legend(labels, loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.10),
                      ncol=legend_ncol, mode="expand", fontsize=legend_font,
                      frameon=legend_frame, columnspacing=1.0, handletextpad=0.4)
        else:
            ax.legend(labels, loc="upper left", fontsize=legend_font, frameon=legend_frame)
    return labels


def ctx_vol_layer(curves):
    return next((c[2] for c in curves if c[0] == "辅（基准）"), None)


def _plot_leg(plt, leg, pk, curves, px):
    import matplotlib.dates as mdates
    import numpy as np

    fig = plt.figure(figsize=(13.5, 9.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.55, 1.25], hspace=0.09)
    ax = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1], sharex=ax)
    _draw(ax, curves, px, legend_font=8.2, legend_ncol=2)
    ax.axhline(1.0, color="#aaa", lw=0.8, ls=":")
    ax.set_ylabel("累计净值（起点 = 1）", fontsize=10)
    ax.grid(ls="--", lw=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    yrs = (px.index[-1] - px.index[0]).days / 365.25
    if yrs < 3:
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    else:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.tick_params(labelbottom=False)

    # ---- 下格：主策略实际仓位（左轴）+ σ20 年化（右轴）
    main = next((c for c in curves if c[0] == "主策略 ★"), None)
    pos_h = main[2] if main else ctx_vol_layer(curves)
    pos = (pd.Series(pos_h).reindex(px.index).fillna(0.0).clip(0.0, 1.0)
           if pos_h is not None else pd.Series(0.0, index=px.index))
    x = px.index
    pe_v = pos.to_numpy() * 100.0
    axp.fill_between(x, 0.0, pe_v, color=_C_POS, alpha=0.13, lw=0, zorder=1)
    axp.plot(x, pe_v, color=_C_POS, lw=1.25, zorder=4)
    axp.set_ylim(-6.0, 112.0)
    axp.set_yticks([0, 25, 50, 75, 100])
    axp.set_yticklabels([f"{t}%" for t in (0, 25, 50, 75, 100)], fontsize=8.2, color=_C_POS)
    axp.set_ylabel("实际仓位", fontsize=9, color=_C_POS)
    axp.grid(ls="--", lw=0.55, alpha=0.28)
    axp.set_axisbelow(True)
    axp.tick_params(axis="y", length=2)
    axp.spines["top"].set_visible(False)
    axp.set_xlabel("成交日 = 信号次日（T+1 净值）｜下格蓝线/面积 = 主策略实际仓位"
                   "（7 日 FIFO 锁仓 + 10pp 幅度阈值）", fontsize=9, color="#5b6b7a")

    vol = (px.astype(float).pct_change().rolling(20, min_periods=20).std()
           * float(np.sqrt(252.0)))
    axv = axp.twinx()
    vol_v = vol.to_numpy(dtype=float) * 100.0
    axv.plot(x, vol_v, color=_C_SIG, lw=0.95, alpha=0.85, zorder=3)
    _vmax = float(np.nanmax(vol_v)) if np.isfinite(vol_v).any() else 70.0
    axv.set_ylim(0.0, max(70.0, _vmax * 1.05))
    axv.set_ylabel("σ20（年化）", fontsize=9, color=_C_SIG)
    axv.tick_params(axis="y", colors=_C_SIG, labelsize=8.2, length=2)
    axv.spines["top"].set_visible(False)

    # ---- 最新一根 bar：日期 + 主策略实际仓位（右下角白底红字标注）
    _last_d = px.index[-1]
    _last_pos = float(pos.iloc[-1])
    for _a in (ax, axp):
        _a.axvline(_last_d, color="#c62828", lw=0.9, ls=":", alpha=0.5, zorder=3)
    axp.plot([_last_d], [_last_pos * 100.0], marker="o", ms=5.0, color="#c62828",
             mec="white", mew=0.8, zorder=7)
    _chg = M._pos_info(pos)["last_change"]
    _m = M.mblock(pos, px, 0, len(px))
    _tag = f"最新 {_last_d.date()}　实际仓位 {_last_pos:.0%}"
    if _chg:
        _tag += f"\n最近调仓 {_chg}"
    if _m:
        _tag += f"　平均仓位 {_m['expo']:.0%}"
    ax.annotate(_tag, xy=(1.0, 0.0), xycoords="axes fraction", xytext=(-8, 8),
                textcoords="offset points", ha="right", va="bottom",
                fontsize=9.5, color="#c62828", weight="bold", zorder=8,
                linespacing=1.5,
                bbox=dict(fc="white", ec="#f0c0bc", lw=0.9, alpha=0.93,
                          boxstyle="round,pad=0.35"))

    _code = vdata.IDX[leg][1]
    fig.suptitle(f"{pk['name']}（{_code}, {vdata.price_short(leg=leg)}）· "
                 f"指定策略（主 {pk['main']}）择时 vs 买入持有"
                 f"    |    {px.index[0].date()} ~ {px.index[-1].date()}",
                 x=0.055, ha="left", y=0.965, fontsize=14, color="#1b2b3a", weight="bold")
    note = [
        f"各线同起点归 1：灰 = {vdata.price_desc_plain()}（买入持有），"
        f"青虚线 = 恒持货基（{C.CASH_ANNUAL:.2%}/年逐日复利、全程空仓的无风险基准），"
        "其余 = 指定策略的组合净值；成交日 = 信号次日（T+1），空仓按货基 1.40% 计息。",
        "执行层另有 10pp 幅度阈值（`leg_rank_v2/_combo.py::step`）+ 7 日 FIFO 锁仓："
        "与当前持仓偏离不足阈值不改仓、锁仓未满份额不卖，故仓位台阶比裸信号更粗。",
        "下格：蓝线/面积 = 主策略实际生效仓位，右轴橙线 = σ20 年化；"
        "指定清单与今日仓位见 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md`。",
        "模拟结果，非投资建议。",
    ]
    txt = fig.text(0.055, 0.012, "\n".join(note), fontsize=8.6, color="#5b6b7a",
                   linespacing=1.55, va="bottom")
    gs.update(left=0.065, right=0.945, top=0.855, bottom=0.12)
    fig.canvas.draw()
    bb = txt.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted())
    gs.update(left=0.065, right=0.945, top=0.855, bottom=bb.y1 + 0.045)

    os.makedirs(CHART_DIR, exist_ok=True)
    out = os.path.join(CHART_DIR, f"_curves_{leg}.png")
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def _plot_grid(plt, items):
    """七腿总览图：2 列 × 4 行（7 格净值曲线 + 末格「主策略今日仓位」汇总）。

    每格与单腿图的上格同风格（配色 / 恒持货基基准 / 顶部图例 / 标题 / 末日竖虚线与
    仓位标注），但**不画下格的仓位与 σ20 年化波动**（用户要求）。
    """
    import matplotlib.dates as mdates
    import numpy as np

    ncol = 2
    nrow = int(np.ceil((len(items) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9.2 * ncol, 5.2 * nrow + 1.6))
    axes = np.atleast_1d(axes).ravel()
    main_lines = ["主策略（★ 执行）今日仓位", ""]
    for ax, (leg, curves, px) in zip(axes, items):
        l_ncol = 2 if len(curves) >= 6 else 3
        _draw(ax, curves, px, legend_font=6.2, legend_ncol=l_ncol, legend_above=True)
        l_rows = int(np.ceil(len(curves) / l_ncol))
        l_pad = 42 + max(0, l_rows - 2) * 16
        ax.axhline(1.0, color="#aaa", lw=0.8, ls=":")
        ax.set_ylabel("累计净值（起点 = 1）", fontsize=8.2)
        ax.grid(ls="--", lw=0.6, alpha=0.4)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        yrs = (px.index[-1] - px.index[0]).days / 365.25
        if yrs < 3:
            ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 4, 7, 10)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        else:
            ax.xaxis.set_major_locator(mdates.YearLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(labelsize=7.8)

        # 末根红色竖虚线 + 主策略今日仓位标注（与单腿图上格一致）
        _last_d = px.index[-1]
        ax.axvline(_last_d, color="#c62828", lw=0.9, ls=":", alpha=0.5, zorder=3)
        main = next((c for c in curves if c[0] == "主策略 ★"), None)
        if main is not None:
            _last_pos = _today(main[2], px)
            _chg = M._pos_info(pd.Series(main[2]).reindex(px.index).fillna(0.0))["last_change"]
            _tag = f"最新 {_last_d.date()}　实际仓位 {_last_pos:.0%}"
            if _chg:
                _tag += f"\n最近调仓 {_chg}"
            ax.annotate(_tag, xy=(1.0, 0.0), xycoords="axes fraction", xytext=(-6, 6),
                        textcoords="offset points", ha="right", va="bottom",
                        fontsize=7.6, color="#c62828", weight="bold", zorder=8,
                        linespacing=1.4,
                        bbox=dict(fc="white", ec="#f0c0bc", lw=0.8, alpha=0.93,
                                  boxstyle="round,pad=0.3"))
            main_lines.append(f"{M.NAMES[leg]}  {main[1]}  {_last_pos:.0%}")
        cut = str(_last_d.date())
        ax.set_title(f"{M.NAMES[leg]}（{vdata.IDX[leg][1]}, {vdata.price_short(leg=leg)}）"
                     f"· 截止 {cut}", fontsize=9.8, loc="left", color="#1b2b3a", pad=l_pad)
    spare = list(axes[len(items):])
    if spare:
        ax = spare[0]
        ax.axis("off")
        ax.text(0.0, 1.0, "\n".join(main_lines), va="top", ha="left",
                fontsize=10.0, color="#1b2b3a", linespacing=1.9, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")
    cut = str(max(px.index[-1] for _lg, _c, px in items).date())
    fig.suptitle(f"板块2 波动类 · 人工指定策略对比总图（七腿，各腿起点归 1）· 数据截止 {cut}",
                 x=0.012, ha="left", y=0.992, fontsize=14.0,
                 color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.008,
             f"各线同起点归 1：灰 = 真实指数买入持有，青虚线 = 恒持货基（{C.CASH_ANNUAL:.2%}/年、"
             "全程空仓的无风险基准），其余 = 指定策略组合净值；成交日 = 信号次日（T+1），"
             "空仓按货基 1.40% 计息；7 日 FIFO 锁仓 + 10pp 幅度阈值；主策略 ★ 执行，"
             "辅策略与自适应波动层仅参考；来源 _vol_board2_picks.md；模拟结果非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.022, 1.0, 0.978), h_pad=2.6)
    out = os.path.join(CHART_DIR, "_curves_grid.png")
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    return out


def build():
    plt = C._plt()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    picks = BP.parse_picks()
    eng = C.Engines()
    outs, items = [], []
    for leg, pk in picks.items():
        rows_on, rows_off = [], []
        ctx_on = M.evaluate_leg(leg, eng, rows_on, layer_on=True)
        ctx_off = M.evaluate_leg(leg, eng, rows_off, layer_on=False)
        curves, px = _curves_for_leg(leg, pk, ctx_on, ctx_off, rows_on, rows_off)
        out = _plot_leg(plt, leg, pk, curves, px)
        outs.append(out)
        items.append((leg, curves, px))
        print(f"[specified_curves] {leg} -> {out}", flush=True)
    grid = _plot_grid(plt, items)
    print(f"[specified_curves] grid -> {grid}", flush=True)
    print(f"[specified_curves] {len(outs)} charts -> {CHART_DIR}")
    return outs


if __name__ == "__main__":
    build()
