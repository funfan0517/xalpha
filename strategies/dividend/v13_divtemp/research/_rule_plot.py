# -*- coding: utf-8 -*-
"""阶段三绘图：V13 完整版规则（rule_full）专用。

按 doc/_strategy_rule.md §14.3：四策略同尺净值（起点归 1）——基准策略(灰虚线) /
波动层策略(蓝) / 最优单体策略(橙) / 最优组合策略(紫，沿用单体时虚线)；每样本一张
单图 + 一张三样本总览网格（末格放「Δ夏普排序：最优组合 vs 基准，选择段」）。
图例每条曲线两行：第 1 行策略名，第 2 行「选择段(70%) 夏普 / 年化 / 最大回撤 / 今日收益」。

「标的」在 v13 语境下是三样本（A股4指数 / 含港股5指数 / 7只基金），每个样本是多标的
等权组合；故曲线用权重矩阵逐月记账（_v13_rule_common.simulate），与阶段一/二完全同尺。
组合项按 JSONL 的 candidate + components 用 common.rebuild_combo_weights 重建。

数据来源：rule_full/_rule_full.jsonl（判定字段）+ 冻结快照（D.load 缓存，asof 一致）。
产物（相对 rule_full/ 目录 charts/）：_curves_1.png / _curves_2.png / _curves_3.png /
_curves_grid.png（均为开层口径）。
并在 rule_full/_rule_full.md 末尾追加「## 阶段三 · 四策略同尺图」一节。

用法：由 rule_full/_rule_full.py 在 main() 末尾调用
      plot_stage3(s1, s2, raw, res, append_md=True)。
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))            # research
for _p in (_HERE,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _v13_rule_common as E  # noqa: E402

CURVE_ROLES = ("基准策略", "波动层策略", "最优单体策略", "最优组合策略")
CURVE_STYLES = {
    "基准策略": ("#8a8a8a", 1.25, "--"),
    "波动层策略": ("#2b7bba", 1.55, "-"),
    "最优单体策略": ("#d9822b", 1.70, "-"),
    "最优组合策略": ("#7b52ab", 1.95, "-"),
}


def _stage3_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _pct_pos(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.1f}%"


def _sgn(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _all_full_w(R: pd.DataFrame, idx) -> pd.DataFrame:
    """满仓等权目标权重：每标的 1/N（不是 1.0，否则合成 4 倍仓位变成隐含杠杆）。"""
    n = len(R.columns)
    return pd.DataFrame({c: [1.0 / n] * len(idx) for c in R.columns}, index=idx)


def build_curves(ctx: dict, s1: list, s2: list) -> dict:
    """返回 dict(roles={role: dict(nav, today, sharpe, ann, mdd)}, dsel, cutoff, name)。

    图例指标与 dsel 同口径：均取选择段（前 70%），避免图例夏普与 Δ夏普两套口径。
    """
    common = ctx["common"]
    R = ctx["R"].loc[common]
    n = len(common)
    cut = int(n * 0.70)
    sel_idx, hold_idx = common[:cut], common[cut:]
    Wfull = _all_full_w(ctx["R"], common)

    # 基准：满仓等权买入持有
    nav_bh = E.bench_nav(R)

    # 波动层叠加基准：基准 × 自适应波动层(20/10)
    ov = E.overlay_factors(ctx)
    fac = ov.get("LAYER_A", pd.Series(1.0, index=common)).reindex(common).fillna(1.0)
    W_vol = Wfull.mul(fac, axis=0)
    nav_vol, _ = E.simulate(R, W_vol)
    vol_short = "TV20/10"

    # 最优单体：完整版配置级选择段 ΔSharpe 最高
    conf = [x for x in s1 if x["tier"] == "配置"]
    srow = max(conf, key=lambda x: x["delta_full"]) if conf else None
    single_label = srow["label"] if srow else E.BH
    W_single = (E.weights_of(ctx["mats"][single_label].loc[common])
                if single_label != E.BH else Wfull)
    nav_single, _ = E.simulate(R, W_single)

    # 最优组合：阶段二采纳项；无则沿用最优单体（虚线）
    arow = next((x for x in s2 if x["tier"] in ("采纳", "超越（最佳）")), None)
    inherited = arow is None
    if inherited:
        nav_combo, combo_short = nav_single, single_label
    else:
        Wc = E.rebuild_combo_weights(ctx, arow["candidate"], arow.get("components", []))
        nav_combo, _ = E.simulate(R, Wc.astype(float).clip(0.0, 1.0))
        combo_short = arow["candidate"]

    navs = {"基准策略": nav_bh, "波动层策略": nav_vol,
            "最优单体策略": nav_single, "最优组合策略": nav_combo}
    roles = {}
    for role, nav in navs.items():
        nav0 = (nav / nav.iloc[0]).dropna()
        r = nav0.pct_change().dropna()
        rs = r.loc[r.index.isin(sel_idx)]
        if len(rs) > 1:
            years = (rs.index[-1] - rs.index[0]).days / 365.25
            ann = float(nav0.loc[rs.index[-1]] ** (1.0 / years) - 1.0) if years > 0 else np.nan
            vol = float(rs.std(ddof=1) * np.sqrt(12.0))
            sharpe = (ann - E.CASH_ANNUAL) / vol if vol > 0 else np.nan
        else:
            ann = sharpe = np.nan
        nav_sel = nav0.reindex(sel_idx)
        mdd = (float((nav_sel / nav_sel.cummax() - 1.0).min())
               if nav_sel.notna().sum() > 1 else np.nan)
        roles[role] = dict(nav=nav0, today=float(nav0.iloc[-1]) - 1.0,
                           sharpe=sharpe, ann=ann, mdd=mdd)
    roles["最优组合策略"]["inherited"] = inherited
    roles["最优组合策略"]["short"] = combo_short
    roles["最优单体策略"]["short"] = single_label
    roles["波动层策略"]["short"] = vol_short
    dsel = float(roles["最优组合策略"]["sharpe"] - roles["基准策略"]["sharpe"])
    return dict(roles=roles, dsel=dsel, cutoff=str(common[-1].date()), name=ctx["name"])


def _curve_series(b: dict, role: str):
    rd = b["roles"][role]
    color, lw, ls = CURVE_STYLES[role]
    if role == "最优组合策略" and rd.get("inherited"):
        ls = ":"
    head = role
    if role in ("最优单体策略", "最优组合策略"):
        head += f"（{rd.get('short', '')}）"
    if role == "最优组合策略" and rd.get("inherited"):
        head += "·沿用单体"
    # 第 2 行：选择段(70%) 夏普 / 年化 / 最大回撤 / 今日收益（今日为全样本末值）
    stat = (f"夏普 {_sgn(rd.get('sharpe'))} · 年化 {_pct_pos(rd.get('ann'))} · "
            f"最大回撤 {_pct_pos(rd.get('mdd'))} · 今日 {_pct_pos(rd.get('today'))}")
    return rd["nav"], color, lw, ls, f"{head}\n{stat}"


def plot_single(name, b, out_png):
    plt = _stage3_plt()
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    for role in CURVE_ROLES:
        nav, color, lw, ls, lab = _curve_series(b, role)
        ax.plot(nav.index, nav.values, color=color, lw=lw, ls=ls, label=lab)
    ax.axhline(1.0, color="#bbbbbb", lw=0.8, ls=":")
    ax.set_title(f"{name} · 四策略同尺净值（起点归 1）· 数据截至 {b['cutoff']}\n"
                 f"口径：doc/_strategy_rule.md · 月度温度折扣 · 10pp 阈值 · 现金 1.40%（开层）",
                 fontsize=12)
    ax.set_xlabel("日期")
    ax.set_ylabel("净值（起点=1）")
    ax.legend(loc="best", fontsize=9, labelspacing=0.6, framealpha=0.92)
    ax.grid(alpha=0.25)
    fig.text(0.01, 0.01,
             "7 日锁仓（破锁才收 1.5%，月频持有>7日故成本 0）· 10pp 幅度阈值 · 空仓货基 1.40% · "
             "T 日收盘决策→次日起收益 · 灰线=同窗口基准 · 图例指标为选择段(70%) · 模拟结果非投资建议",
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_grid(blocks, out_png):
    plt = _stage3_plt()
    import matplotlib.dates as mdates
    n = len(blocks)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 12.5))
    axes = axes.ravel()
    for ax, b in zip(axes[:n], blocks):
        for role in CURVE_ROLES:
            nav, color, lw, ls, lab = _curve_series(b, role)
            ax.plot(nav.index, nav.values, color=color, lw=lw, ls=ls, label=lab)
        ax.axhline(1.0, color="#bbbbbb", lw=0.8, ls=":")
        ax.set_title(f"{b['name']} · 截至 {b['cutoff']} · Δ夏普 {_sgn(b['dsel'])}", fontsize=10)
        ax.legend(loc="best", fontsize=7.5, labelspacing=0.5, framealpha=0.92)
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    if n < 4:
        ax = axes[n]
        ax.axis("off")
        lines = [f"Δ夏普排序（最优组合 vs 基准，选择段）", ""]
        for b in sorted(blocks, key=lambda x: -x["dsel"]):
            d = b["dsel"]
            verdict = "净增益" if d >= 0.10 else "≈噪声" if d >= 0 else "负贡献"
            lines.append(f"  {b['name']}: {d:+.2f}  [{verdict}]")
        ax.text(0.02, 0.95, "\n".join(lines), va="top", ha="left", fontsize=11,
                transform=ax.transAxes)
    fig.suptitle("V13 三样本 · 四策略同尺总览 · doc/_strategy_rule.md（开层）", fontsize=14)
    fig.text(0.01, 0.01,
             "起点归 1 · 月度温度折扣 · 7 日锁仓 · 10pp 阈值 · 空仓货基 1.40% · "
             "图例指标为选择段(70%) · 模拟结果非投资建议",
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def plot_stage3(s1, s2, raw, res, append_md=True):
    """为完整版规则生成四策略图（开层），并可选追加 MD 小节。"""
    rule_dir = os.path.join(_HERE, "rule_full")
    charts = os.path.join(rule_dir, "charts")
    os.makedirs(charts, exist_ok=True)
    out_md = os.path.join(rule_dir, "_rule_full.md")

    ctxs = []
    for name, codes, kind, desc in E.SAMPLES:
        ctx = E.sample_ctx(name, codes, kind, res)
        ctxs.append(ctx)

    blocks = [build_curves(ctx, s1, s2) for ctx in ctxs]
    made = []
    for i, (ctx, b) in enumerate(zip(ctxs, blocks), 1):
        png = os.path.join(charts, f"_curves_{i}.png")
        plot_single(ctx["name"], b, png)
        made.append(os.path.relpath(png, _HERE).replace("\\", "/"))
    grid = os.path.join(charts, "_curves_grid.png")
    plot_grid(blocks, grid)
    made.append(os.path.relpath(grid, _HERE).replace("\\", "/"))

    if append_md and os.path.exists(out_md):
        with open(out_md, "r", encoding="utf-8") as fh:
            txt = fh.read()
        note = ["", "## 阶段三 · 四策略同尺图", ""]
        note.append("四曲线（基准策略灰虚线 / 波动层策略蓝 / 最优单体策略橙 / 最优组合策略紫）"
                    "起点归 1、同尺记账；每样本一图 + 三样本总览网格，开层口径。"
                    "图例两行：第 1 行策略名，第 2 行为选择段(70%)夏普 / 年化 / 最大回撤 / "
                    "今日收益（今日为全样本末值）。文件（相对 `research/`）：")
        for p in made:
            note.append(f"- `{p}`")
        note.append("")
        with open(out_md, "w", encoding="utf-8") as fh:
            fh.write(txt.rstrip() + "\n" + "\n".join(note))
    print(f"[rule_full] 阶段三图 {len(made)} 张 → {charts}")
    return made
