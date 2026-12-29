# -*- coding: utf-8 -*-
"""12 只扩充标的 · 最终执行策略对比曲线（每标的 1 张 + 总览网格图）。

版式与配色参考 `strategies/vol_legs/research/specified_strategy/daily/_plot_curves.py`
（板块2 人工指定策略对比图 `vol_full___curves_grid.png`）：
- 上格：累计净值（各线同起点归 1）。
  - 灰实线 = 真实指数买入持有（基准）；
  - 青虚线 = 恒持货基（1.40%/年逐日复利、全程空仓）；
  - 灰蓝实线 = 自适应波动层（叠加基准，对照）；
  - 蓝/橙/绿 = 最终执行的组合所用到的基础策略组件（仅组合项展示，参考）；
  - 紫加粗 ★ = 最终执行策略（`comparison/_final_selection.json` 逐腿选定；
    样本不足的 #205/#206/#207 = 买入持有）。
- 下格：最终执行策略实际仓位（蓝线 + 面积，左轴）+ σ20 年化（右轴橙线）。
- 网格总图：12 格净值曲线 + 末格「最终执行（★）今日仓位」汇总；
  并同步一份到 `data/digest/assets/vol_universe12___curves_grid.png`
  （命名约定同 `vol_full___curves_grid.png`：`<卡片key>__<图名>`）。

口径复用 `_leg_rank_universe12.U12Engines` + `_leg_rank_v2.evaluate_leg/evaluate_combo`
（同尺：300 根预热、7 日 FIFO 锁仓 + 10pp 幅度阈值、空仓 1.40% 货基计息、T+1）。
不重写任何阶段一/二产物，只按 `_final_selection.json` 选定的策略取曲线。

产物（相对脚本自身）：
- `charts/_curves_{leg}.png`（12 张单腿图）
- `charts/_curves_grid.png`（12 腿总览图）
- `data/digest/assets/vol_universe12___curves_grid.png`（总览图副本，看板资产名约定）
用法：
    python strategies/vol_legs/research/leg_rank_universe12/daily/_plot_curves.py
    python strategies/vol_legs/research/leg_rank_universe12/daily/_plot_curves.py u104 u208
模拟结果，非投资建议。
"""
from __future__ import annotations

import io
import json
import math
import os
import shutil
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))            # .../leg_rank_universe12/daily
_ROOT = os.path.dirname(_HERE)                                # .../leg_rank_universe12
_RES = os.path.dirname(_ROOT)                                 # .../vol_legs/research
_VL = os.path.dirname(_RES)                                   # .../vol_legs
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", ".."))  # 仓库根
for _p in (_ROOT, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _leg_rank_universe12 as D  # noqa: E402
import _universe12 as U  # noqa: E402

M, C = D.LR, D.C

_SEL = os.path.join(_ROOT, "comparison", "_final_selection.json")
CHART_DIR = os.path.join(_HERE, "charts")
ASSET_GRID = os.path.join(_REPO, "data", "digest", "assets",
                          "vol_universe12___curves_grid.png")

# 颜色语义（与 specified_strategy/daily/_plot_curves.py 一致）：
# 基准=灰、货基=青虚线、波动层=灰蓝、组件=蓝/橙/绿…，最终执行=紫加粗
_C_BENCH = "#555555"
_C_CASH = "#2f9e8f"
_C_VOL = "#5b6b7a"
_AUX_COLORS = ["#2b7bba", "#d98c00", "#1f7a5a", "#6a9fb5", "#b8860b", "#8c564b"]
_C_MAIN = "#7b52ab"
_C_POS = "#2c6fbb"
_C_SIG = "#e07b39"


def _today(h, px):
    return float(pd.Series(h).reindex(px.index).ffill().fillna(0.0).iloc[-1])


def _load_selections():
    with io.open(_SEL, encoding="utf-8") as f:
        payload = json.load(f)
    return {s["leg"]: s for s in payload.get("selections", [])}


def _main_series(leg, sel, ctx, ledger):
    """按 `_final_selection.json` 取最终执行序列，并校验与重算的角色一致。"""
    kind, short = sel.get("kind"), sel.get("short")
    if kind == "基准":
        return ctx["use"]["bh"]
    role = "最优组合策略" if kind == "最优组合" else "最优单体策略"
    rec = next((r for r in ledger.get("final_compare", [])
                if r.get("role") == role), {})
    got = rec.get("short") or ""
    if got != short:
        raise RuntimeError(
            f"{leg}: 重算的{role} short={got!r} 与 _final_selection.json 的 "
            f"{short!r} 不一致，请先重跑 comparison/_final_selection.py")
    h = (ctx.get("final_curves") or {}).get(role)
    if h is None:
        raise KeyError(f"{leg}: final_curves 缺少 {role}")
    return pd.Series(h).reindex(ctx["px"].index).fillna(0.0).astype("float64").clip(0.0, 1.0)


def _base_keys(sel):
    raw = sel.get("base_strategies") or "—"
    for ch in ("，", ",", "、", " "):
        raw = raw.replace(ch, "|")
    return [k.strip() for k in raw.split("|") if k.strip() and k.strip() != "—"]


def _curves_for_leg(leg, sel, ctx, ledger):
    """返回 [(role, name, series, color, ls, lw)]，顺序：基准/货基/波动层/组件/主策略。"""
    px = ctx["px"]
    bh = pd.Series(ctx["use"]["bh"]).reindex(px.index).fillna(0.0)
    kind, short = sel.get("kind"), sel.get("short")
    out = []
    if kind != "基准":
        out.append(("基准", "恒持基准", bh, _C_BENCH, "-", 1.15))
    out += [
        ("货基基准", "恒持货基", pd.Series(0.0, index=px.index), _C_CASH, "--", 1.25),
        ("辅（基准）", "自适应波动层", ctx["vol_layer_px"], _C_VOL, "-", 1.3),
    ]
    if kind != "基准":
        for i, k in enumerate(_base_keys(sel)):
            if k == short:
                continue
            h = ctx["use"].get(k)
            if h is None:
                continue
            out.append(("辅策略", f"{sel.get('mode')}{k}", h,
                        _AUX_COLORS[i % len(_AUX_COLORS)], "-", 1.3))
    main_h = _main_series(leg, sel, ctx, ledger)
    main_name = f"{sel.get('mode')}{short}" if kind != "基准" else "买入持有"
    out.append(("主策略 ★", main_name, main_h, _C_MAIN, "-", 1.8))
    return out, px, main_h


def _line_label(role, name, h, px):
    """图例标签：名称 + 年化/回撤/夏普（主/组件策略再补曝光、往返/年）。"""
    m = M.mblock(pd.Series(h).reindex(px.index).fillna(0.0), px, 0, len(px))
    if not m:
        return name
    base = f"{name}  {m['ann']:+.1%}/年 · 回撤 {m['mdd']:.1%} · 夏普 {m['sharpe']:.2f}"
    if role == "基准":
        return f"{base}（买入持有）"
    if role == "货基基准":
        return f"{name}  {m['ann']:+.1%}/年 · 回撤 {m['mdd']:.1%} · 全程空仓"
    d = pd.Series(h).reindex(px.index).diff().fillna(0.0).to_numpy()
    yrs = (px.index[-1] - px.index[0]).days / 365.25
    n_round = ((d > 1e-9).sum() + (d < -1e-9).sum()) / 2.0 / max(yrs, 1e-9)
    return f"{base} · 曝光 {m['expo']:.0%} · {n_round:.1f} 往返/年"


def _grid_label(role, name, h, px):
    """网格总图用精简标签（省略曝光/往返，避免多条曲线两列 legend 横向重叠）。"""
    m = M.mblock(pd.Series(h).reindex(px.index).fillna(0.0), px, 0, len(px))
    if not m:
        return name
    if role == "货基基准":
        return f"{name}  {m['ann']:+.1%}/年 · 全程空仓"
    sh = m.get("sharpe")
    sh_txt = "—" if sh is None or not math.isfinite(sh) else f"{sh:.2f}"
    tag = "（买入持有）" if role == "基准" else ""
    return (f"{name}  {m['ann']:+.1%}/年 · 回撤 {m['mdd']:.1%} · "
            f"夏普 {sh_txt}{tag}")


def _draw(ax, curves, px, legend_font=8.6, show_legend=True, legend_ncol=2,
          legend_above=True, legend_frame=False, label_fn=None):
    """在 ax 上画一组曲线并设图例（返回标签列表）。"""
    label_fn = label_fn or _line_label
    labels = []
    for role, name, h, color, ls, lw in curves:
        nav = C.nav_series(h, px)
        nav = (nav / nav.iloc[0]).clip(lower=1e-6)
        ax.plot(nav.index, nav.values, lw=lw, color=color, ls=ls, alpha=0.95, zorder=3)
        labels.append(label_fn(role, name, h, px))
    if show_legend:
        if legend_above:
            ax.legend(labels, loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.10),
                      ncol=legend_ncol, mode="expand", fontsize=legend_font,
                      frameon=legend_frame, columnspacing=1.0, handletextpad=0.4)
        else:
            ax.legend(labels, loc="upper left", fontsize=legend_font, frameon=legend_frame)
    return labels


def _title_of(leg, sel, px):
    code = U.CODES.get(leg, "")
    name = U.NAMES.get(leg, leg)
    span = f"{px.index[0].date()} ~ {px.index[-1].date()}"
    if sel.get("kind") == "基准":
        return (f"{name}（{code}, 真实指数）· 最终执行：基准（买入持有，不启用择时）"
                f"    |    {span}")
    return (f"{name}（{code}, 真实指数）· 最终执行策略"
            f"（{sel.get('mode')} {sel.get('kind')} {sel.get('short')}） vs 买入持有"
            f"    |    {span}")


def _plot_leg(plt, leg, sel, curves, px, pos_h):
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

    # ---- 下格：最终执行策略实际仓位（左轴）+ σ20 年化（右轴）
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
    axp.set_xlabel("成交日 = 信号次日（T+1 净值）｜下格蓝线/面积 = 最终执行策略实际仓位"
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

    # ---- 最新一根 bar：日期 + 最终执行策略实际仓位（右下角白底红字标注）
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

    fig.suptitle(_title_of(leg, sel, px),
                 x=0.055, ha="left", y=0.965, fontsize=14, color="#1b2b3a", weight="bold")
    if sel.get("kind") == "基准":
        note = [
            f"各线同起点归 1：紫 = 真实指数收盘买入持有（最终执行基准，不含分红再投、"
            f"溢价与汇率），青虚线 = 恒持货基（{C.CASH_ANNUAL:.2%}/年复利、全程空仓），"
            "灰蓝 = 自适应波动层（对照）。",
            "成交日 = 信号次日（T+1），空仓按货基 1.40% 计息；下格蓝线/面积 = 最终执行策略"
            "实际仓位，右轴橙线 = σ20 年化。",
            "样本不足（子段/留出段 <250 根），按 `comparison/_final_selection.json` "
            "冻结口径不启用择时（买入持有）。模拟结果，非投资建议。",
        ]
    else:
        note = [
            f"各线同起点归 1：灰 = 真实指数收盘买入持有（不含分红再投、溢价与汇率），"
            f"青虚线 = 恒持货基（{C.CASH_ANNUAL:.2%}/年复利、全程空仓）。",
            "其余 = 最终执行策略与组合组件净值；成交日 = 信号次日（T+1），空仓按货基 1.40% 计息；"
            "下格蓝线/面积 = 最终执行策略实际仓位，右轴橙线 = σ20 年化。",
            "执行层另有 10pp 幅度阈值（`leg_rank_v2/_combo.py::step`）+ 7 日 FIFO 锁仓："
            "偏离不足阈值不改仓、锁仓未满份额不卖，故仓位台阶比裸信号更粗。",
            "最终执行策略来自 `comparison/_final_selection.json`。模拟结果，非投资建议。",
        ]
    rows = int(np.ceil(len(curves) / 2.0))
    top = 0.855 - max(0, rows - 3) * 0.042
    txt = fig.text(0.055, 0.012, "\n".join(note), fontsize=8.5, color="#5b6b7a",
                   linespacing=1.55, va="bottom")
    gs.update(left=0.065, right=0.945, top=top, bottom=0.12)
    fig.canvas.draw()
    bb = txt.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted())
    gs.update(left=0.065, right=0.945, top=top, bottom=bb.y1 + 0.045)

    os.makedirs(CHART_DIR, exist_ok=True)
    out = os.path.join(CHART_DIR, f"_curves_{leg}.png")
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


def _plot_grid(plt, items, ncol=3):
    """12 腿总览图：每腿一格净值曲线 + 末格「最终执行（★）今日仓位」汇总。

    与 `specified_strategy/daily/_plot_curves.py::_plot_grid` 同风格
    （配色 / 恒持货基基准 / 顶部图例 / 标题 / 末日竖虚线与仓位标注），
    不画下格的仓位与 σ20 年化波动。
    """
    import matplotlib.dates as mdates
    import numpy as np

    nrow = int(np.ceil((len(items) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.4 * ncol, 4.5 * nrow + 1.6))
    axes = np.atleast_1d(axes).ravel()
    main_lines = ["最终执行（★）今日仓位", ""]
    for ax, (leg, sel, curves, px) in zip(axes, items):
        l_ncol = 2
        _draw(ax, curves, px, legend_font=6.0, legend_ncol=l_ncol, legend_above=True,
              label_fn=_grid_label)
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

        # 末根红色竖虚线 + 最终执行策略今日仓位标注（与单腿图上格一致）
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
            main_lines.append(f"{U.NAMES[leg]}  {main[1]}  {_last_pos:.0%}")
        cut = str(_last_d.date())
        ax.set_title(f"{U.NAMES[leg]}（{U.CODES[leg]}, 真实指数）· 截止 {cut}",
                     fontsize=9.2, loc="left", color="#1b2b3a", pad=l_pad)
    spare = list(axes[len(items):])
    if spare:
        ax = spare[0]
        ax.axis("off")
        ax.text(0.0, 1.0, "\n".join(main_lines), va="top", ha="left",
                fontsize=8.8, color="#1b2b3a", linespacing=1.75, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")
    cut = str(max(px.index[-1] for _lg, _sel, _c, px in items).date())
    fig.suptitle(f"板块2 波动类 · 扩充12标的最终执行策略对比总图（12 腿，各腿起点归 1）"
                 f"· 数据截止 {cut}",
                 x=0.012, ha="left", y=0.992, fontsize=14.0,
                 color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.008,
             f"各线同起点归 1：灰 = 真实指数买入持有，青虚线 = 恒持货基（{C.CASH_ANNUAL:.2%}/年、"
             "全程空仓的无风险基准），其余 = 最终执行策略 / 组合组件净值；成交日 = 信号次日（T+1），"
             "空仓按货基 1.40% 计息；7 日 FIFO 锁仓 + 10pp 幅度阈值；主策略 ★ = 最终执行"
             "（comparison/_final_selection.json），组合组件与自适应波动层仅参考；"
             "样本不足 3 只取买入持有；模拟结果非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.022, 1.0, 0.978), h_pad=2.4)
    os.makedirs(CHART_DIR, exist_ok=True)
    out = os.path.join(CHART_DIR, "_curves_grid.png")
    fig.savefig(out, dpi=120, facecolor="white")
    plt.close(fig)
    return out


def build(legs=None):
    plt = C._plt()
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    sels = _load_selections()
    eng = D.U12Engines()
    todo = list(legs) if legs else list(U.LEGS)
    outs, items = [], []
    for leg in todo:
        sel = sels.get(leg)
        if sel is None:
            raise KeyError(f"_final_selection.json 缺少 {leg} 的最终执行策略")
        rows = []
        layer_on = sel.get("mode") != "关层"
        ctx = M.evaluate_leg(leg, eng, rows, layer_on=layer_on)
        ledger = {}
        if sel.get("kind") != "基准":
            _, ledger = M.evaluate_combo(leg, rows, ctx, layer_on=layer_on)
        curves, px, main_h = _curves_for_leg(leg, sel, ctx, ledger)
        pos = pd.Series(main_h).reindex(px.index).fillna(0.0).clip(0.0, 1.0)
        got_today = float(pos.iloc[-1])
        if sel.get("today") is not None and abs(got_today - float(sel["today"])) > 1e-4:
            print(f"[universe12_curves] WARN {leg}: 今日仓位重算 {got_today:.4f} "
                  f"≠ _final_selection.json {sel['today']:.4f}（行情已刷新？请重跑选型）",
                  flush=True)
        out = _plot_leg(plt, leg, sel, curves, px, pos)
        outs.append(out)
        items.append((leg, sel, curves, px))
        print(f"[universe12_curves] {leg} -> {os.path.relpath(out, _REPO)}", flush=True)
    if legs:
        print(f"[universe12_curves] 仅绘制指定腿 {len(outs)} 张，跳过总览图", flush=True)
        return outs
    grid = _plot_grid(plt, items)
    os.makedirs(os.path.dirname(ASSET_GRID), exist_ok=True)
    shutil.copyfile(grid, ASSET_GRID)
    print(f"[universe12_curves] grid -> {os.path.relpath(grid, _REPO)}", flush=True)
    print(f"[universe12_curves] asset -> {os.path.relpath(ASSET_GRID, _REPO)}", flush=True)
    print(f"[universe12_curves] {len(outs)} charts -> {CHART_DIR}", flush=True)
    return outs


if __name__ == "__main__":
    build(sys.argv[1:] or None)
