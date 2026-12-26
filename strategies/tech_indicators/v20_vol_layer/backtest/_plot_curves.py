# -*- coding: utf-8 -*-
"""V20 回测口径 · 逐标的四档同尺净值曲线图（参考 research/rule_full/daily/charts/ 样式）。

全池 {len(vl.POOL)} 只标的，每只一张单图 + 一张 4 列网格总览图，落在 `backtest/charts/`：
- `_curves_<代码>_<标的名>.png`：四条曲线同尺、起点归 1，右下表给出四档
  年化 / 最大回撤 / 夏普 / 平均仓位 / Calmar；
- `_curves_grid.png`：每格标题标出「最优档 vs 基准」的年化 / 回撤 / 夏普 / 暴露与 Δ夏普，
  末格放 Δ夏普排序清单；
- `_v20_curves.md`：总图链接 + 逐标的四档最优档与基准对照排名表。

四档 = 基准（买入持有，灰虚线）/ 日频（蓝）/ 周频（橙）/ 月频（紫）；
各腿费率口径与 `backtest.py` 完全一致（场外基金持有不足 7 个自然日卖出 1.5%，其余 0；
空仓按货基 1.40% 计息；T 日收盘决策 → 次一交易日成交）。

用法：python strategies/tech_indicators/v20_vol_layer/backtest/_plot_curves.py
机械规则输出，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import math
import os
import re
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V20 = os.path.dirname(_HERE)
for _p in (_V20, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# 清同名模块，确保 `import data` 解析到 v20_vol_layer/data.py（仓库有 5 个同名 data.py）
for _k in ("data", "rule", "engine", "vol_layer"):
    sys.modules.pop(_k, None)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vol_layer as vl  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CHART_DIR = os.path.join(_HERE, "charts")
OUT_MD = os.path.join(_HERE, "_v20_curves.md")
GRID_PNG = os.path.join(CHART_DIR, "_curves_grid.png")
NCOL = 4

# 顺序与配色对齐 research/rule_full/daily/charts/ 的 CURVE_STYLES
SPECS = [
    ("基准", "bh", "#8a8a8a", 1.25, "--"),
    ("日频", "daily", "#2b7bba", 1.55, "-"),
    ("周频", "week", "#d9822b", 1.70, "-"),
    ("月频", "month", "#7b52ab", 1.95, "-"),
]
PCT_KEYS = ("ann", "mdd", "expo")


def _safe_fn(s):
    return re.sub(r'[\\/:*?"<>|\s]+', "_", str(s)).strip("_")


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def leg_fee(leg):
    """与 `backtest.py::leg_fee` 完全一致。"""
    otc = "场外" in str(vl.rule.LEGS[leg].get("venue", ""))
    return dict(cost=0.0,
                redeem_fee=vl.OTC_REDEEM_FEE if otc else None,
                redeem_days=vl.OTC_REDEEM_DAYS if otc else None)


def build_one(leg):
    """-> dict(nav={档位: Series}, metrics={档位: dict}, cutoff, name)。"""
    nav = vl.load_nav(leg)
    fee = leg_fee(leg)
    navs, metrics = {}, {}
    for label, trig, _color, _lw, _ls in SPECS:
        if trig == "bh":
            nv = nav / nav.iloc[0]
            st = pd.Series(1.0, index=nav.index, dtype="float64")
        else:
            _nav, st, _dec = vl.build(leg, TRIGGER=trig)
            nv = vl.run_leg(st, nav, cost=fee["cost"],
                            redeem_fee=fee["redeem_fee"], redeem_days=fee["redeem_days"])
            nv = nv / nv.iloc[0]
        m = vl.perf(nv)
        m["calmar"] = vl.calmar(nv)
        m["expo"] = float(st.mean())
        navs[label] = nv
        metrics[label] = m
    return dict(leg=leg, name=vl.rule.LEGS[leg]["name"],
                nav=navs, m=metrics, cutoff=str(nav.index[-1])[:10])


def best_label(m):
    """四档中夏普最高者（同夏普按 基准 < 日频 < 周频 < 月频 顺序取先者）。"""
    return max((lab for lab, *_ in SPECS), key=lambda lab: m[lab]["sharpe"])


def _metric_line(m, tag):
    return (f"{tag} {_pct(m['ann'])}/回撤 {_pct(m['mdd'])}/"
            f"夏普 {_num(m['sharpe'])}/暴露 {_pct(m['expo'])}")


def plot_single(b, out_png):
    """单标的四档同尺净值图 + 右下角四档指标表。"""
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    for label, _trig, color, lw, ls in SPECS:
        nv = b["nav"][label]
        ax.plot(nv.index, nv.to_numpy(), color=color, lw=lw, ls=ls, label=label, zorder=1)
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"{b['name']}（{b['leg']}）· V20 四档同尺净值走势\n"
                 f"行情截止 {b['cutoff']} · 起点归 1 · 费率同 backtest.py"
                 f"（场外 7 日内赎回 {vl.OTC_REDEEM_FEE:.1%}，其余 0）",
                 fontsize=13, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    with np.errstate(all="ignore"):
        loc = mdates.AutoDateLocator(maxticks=10)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.6, frameon=False, loc="upper left", ncol=4)

    tbl = ax.table(
        cellText=[
            [lab, _pct(b["m"][lab]["ann"]), _pct(b["m"][lab]["mdd"]),
             _num(b["m"][lab]["sharpe"]), _pct(b["m"][lab]["expo"]),
             _num(b["m"][lab]["calmar"])]
            for lab, *_ in SPECS
        ],
        colLabels=["档位", "年化", "最大回撤", "夏普", "平均仓位", "Calmar"],
        colWidths=[0.17, 0.16, 0.19, 0.15, 0.18, 0.15],
        cellLoc="center", bbox=[0.585, 0.04, 0.40, 0.33], loc="lower right",
    )
    tbl.set_zorder(10)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d8dee5")
        cell.set_linewidth(0.6)
        cell.set_zorder(10)
        cell.get_text().set_zorder(11)
        if r == 0:
            cell.set_facecolor("#efe9f6")
            cell.get_text().set_color("#3a2a52")
            cell.get_text().set_weight("bold")
        else:
            cell.set_facecolor("#ffffff" if r % 2 else "#f7f7f7")
            cell.get_text().set_color("#1b2b3a")
            if c == 0:
                cell.get_text().set_weight("bold")

    fig.text(0.012, 0.014,
             "同尺口径：基准 = 买入持有 / 日频 / 周频 / 月频；价格指数与 ETF 前复权收盘不含分红再投；"
             f"空仓按货基 {vl.CASH_ANNUAL:.2%} 计息；T 日收盘决策 → 次一交易日成交；"
             "模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    fig.savefig(out_png, dpi=130, facecolor="white")
    plt.close(fig)


def plot_grid(rows, out_png):
    """4 列网格总览，末格放 Δ夏普排序（最优档 vs 基准）。"""
    n = len(rows)
    nrow = int(math.ceil((n + 1) / NCOL))
    fig, axes = plt.subplots(nrow, NCOL, figsize=(4.5 * NCOL, 3.9 * nrow + 1.6))
    axes = np.atleast_1d(axes).ravel()
    rank = []
    for ax, b in zip(axes, rows):
        for label, _trig, color, lw, ls in SPECS:
            nv = b["nav"][label]
            ax.plot(nv.index, nv.to_numpy(), color=color, lw=lw, ls=ls)
        ax.axhline(1.0, color="#cccccc", lw=0.7, ls=":")
        best = best_label(b["m"])
        mb, m0 = b["m"][best], b["m"]["基准"]
        dsh = mb["sharpe"] - m0["sharpe"]
        ax.set_title(f"{b['name']}（{b['leg']}）\n"
                     f"{_metric_line(mb, f'最优·{best}')} · Δ {_num(dsh)}\n"
                     f"{_metric_line(m0, '基准')}",
                     fontsize=7.6, loc="left", color="#1b2b3a")
        ax.set_ylabel("净值（起点=1）", fontsize=7.8)
        ax.grid(ls="--", lw=0.5, alpha=0.3)
        ax.tick_params(labelsize=7.0)
        span_y = (b["nav"]["基准"].index[-1] - b["nav"]["基准"].index[0]).days / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(
            base=5 if span_y > 15 else (2 if span_y > 8 else 1)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        rank.append((b["name"], dsh, best, m0["sharpe"], mb["sharpe"]))

    spare = list(axes[n:])
    if spare:
        sr = sorted(rank, key=lambda x: -x[1])
        half = (len(sr) + 1) // 2
        for ci, subset in enumerate((sr[:half], sr[half:])):
            if ci >= len(spare):
                break
            ax = spare[ci]
            ax.axis("off")
            head = (f"Δ夏普排序（最优档 vs 基准 · 1~{len(subset)}）" if ci == 0
                    else f"Δ夏普排序（续 · {half + 1}~{len(sr)}）")
            lines = [head, ""]
            for i, (name, dsh, best, bsh, msh) in enumerate(subset, ci * half + 1):
                verdict = "净增益" if dsh >= 0.10 else ("≈噪声" if dsh >= 0 else "负贡献")
                lines.append(f"{i}. {name:12s} {best} Δ{_num(dsh)} "
                             f"({_num(bsh)}→{_num(msh)}) {verdict}")
            ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=6.8,
                    color="#1b2b3a", linespacing=1.28, transform=ax.transAxes)
        for a in spare[2:]:
            a.axis("off")

    cutoff = max(b["cutoff"] for b in rows)
    fig.suptitle("V20 ER 自适应波动层 · 四档同尺净值总图（基准 / 日频 / 周频 / 月频 · "
                 f"全池 {n} 只 · 行情截至 {cutoff}）",
                 x=0.012, ha="left", y=0.985, fontsize=12.5, color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.014,
             "口径：基准=买入持有 / 日频=ER10/20 逐标的覆盖 + 10pp/5日死区 / "
             "周频=TV_BY_LEG_WEEK / 月频=TV_BY_LEG_MONTH；"
             f"场外 7 日内赎回 {vl.OTC_REDEEM_FEE:.1%}，空仓货基 {vl.CASH_ANNUAL:.2%}；"
             "各腿按自身历史起点归 1；T+1 成交；模拟结果，非投资建议。",
             fontsize=7.2, color="#5b6b7a", linespacing=1.5, va="bottom")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.935, bottom=0.125,
                        hspace=0.52, wspace=0.24)
    labels = {"基准": "基准（买入持有）", "日频": "日频（默认档）",
              "周频": "周频（周末定仓）", "月频": "月频（月末定仓）"}
    handles = [plt.Line2D([0], [0], color=c, lw=lw, ls=ls)
               for _lab, _t, c, lw, ls in SPECS]
    fig.legend(handles, [labels[lab] for lab, *_ in SPECS],
               loc="lower center", bbox_to_anchor=(0.5, 0.052),
               fontsize=8.0, frameon=False, ncol=4)
    fig.savefig(out_png, dpi=125, facecolor="white")
    plt.close(fig)


def write_md(rows):
    sorted_rows = sorted(rows, key=lambda b: -(b["m"][best_label(b["m"])]["sharpe"]
                                               - b["m"]["基准"]["sharpe"]))
    L = [
        "# V20 回测 · 逐标的四档同尺曲线图",
        "",
        f"> 生成 {date.today()}；全池 {len(rows)} 只；"
        f"总图 `charts/_curves_grid.png`，每标的单图 `charts/_curves_<代码>_<标的名>.png`。",
        "> 四档 = 基准（买入持有）/ 日频 / 周频 / 月频，各腿按 `backtest.py` 费率口径"
        f"（场外持有不足 {vl.OTC_REDEEM_DAYS} 个自然日卖出 {vl.OTC_REDEEM_FEE:.1%}，"
        f"其余 0；空仓货基 {vl.CASH_ANNUAL:.2%}），起点归 1、T+1 成交；"
        "各腿样本起点独立，跨标的绝对值不可直接比。模拟结果，非投资建议。",
        "",
        f"![V20 四档同尺净值总图](charts/{os.path.basename(GRID_PNG)})",
        "",
        "## 逐标的四档最优 vs 基准（按 Δ夏普降序）",
        "",
        "> 每格 = 年化 / 最大回撤 / 夏普 / 平均仓位；最优档 = 四档中夏普最高者；"
        "完整四档逐标的表见 `_v20_vol_layer_bt.md`。",
        "",
        "| 标的 | 最优档 | 最优(年化/回撤/夏普/暴露) | 基准(年化/回撤/夏普/暴露) | Δ夏普 |",
        "|---|---|---|---|---:|",
    ]
    for b in sorted_rows:
        best = best_label(b["m"])
        mb, m0 = b["m"][best], b["m"]["基准"]
        fmt = lambda m: " / ".join([_pct(m["ann"]), _pct(m["mdd"]),
                                    _num(m["sharpe"]), _pct(m["expo"])])
        L.append(f"| {b['name']}（`{b['leg']}`） | {best} | {fmt(mb)} | {fmt(m0)} | "
                 f"{_num(mb['sharpe'] - m0['sharpe'])} |")
    L += ["", "> 机械规则输出，**非投资建议**。", ""]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))


def main():
    os.makedirs(CHART_DIR, exist_ok=True)
    legs = [leg for cat in vl.rule.CAT_ORDER
            for leg in vl.rule.LEG_ORDER if vl.rule.LEGS[leg].get("cat") == cat]
    assert len(legs) == len(vl.POOL), "分类排序遗漏标的"
    rows = []
    for leg in legs:
        b = build_one(leg)
        rows.append(b)
        out_png = os.path.join(CHART_DIR, f"_curves_{leg}_{_safe_fn(b['name'])}.png")
        plot_single(b, out_png)
    plot_grid(rows, GRID_PNG)
    write_md(rows)
    n_win = sum(1 for b in rows
                if b["m"][best_label(b["m"])]["sharpe"] > b["m"]["基准"]["sharpe"])
    print(f"[v20_curves] {len(rows)} 只单图 + 1 张总图 → {CHART_DIR}")
    print("总图:", GRID_PNG)
    print("索引:", OUT_MD)
    print(f"四档最优夏普高于基准：{n_win}/{len(rows)}")


if __name__ == "__main__":
    main()
