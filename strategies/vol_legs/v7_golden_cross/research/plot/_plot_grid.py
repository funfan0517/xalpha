# -*- coding: utf-8 -*-
"""V7（自适应波动 + 金叉）· 七腿总览网格图。

版式对齐 `v10_vol_layer/research/plot/_plot_vl.py::grid`（`_v10_grid_all.png` /
`_v10_grid_all_5y.png`）：4×2 网格，每腿一格，本策略净值 vs 同窗口恒持
（都从窗口首日归 1），标题写年化 / 回撤 / 夏普 / Δ夏普，空格放 Δ夏普排序。

产物（本目录）：
- `_v7_grid_all.png`      全样本（各腿自首根起）
- `_v7_grid_all_5y.png`   近 5 年（末端 5 个自然年，样本不足则整段）

用法：
- `python _plot_grid.py`              → 两张都画
- `python _plot_grid.py --years 5`    → 只画近 5 年
- `python _plot_grid.py --grid-only`  → 只画全样本

机械规则输出，非投资建议。
"""
import argparse
import os
import sys
import textwrap

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V7 = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _V7)

import us_gate as ug  # noqa: E402

C_GRID_NAV, C_GRID_HOLD = "#7b52ab", "#8a8a8a"   # 对齐 v10 参考图配色
LABEL = "V7 自适应波动+金叉"


def _slice_start(idx, years=None):
    """绘图窗口起始 bar：全样本 = 首根；`years` > 0 = 末端 N 年（按自然日，不早于首根）。"""
    idx = pd.DatetimeIndex(idx)
    if not years:
        return idx[0]
    from_ = idx[-1] - pd.DateOffset(days=int(round(float(years) * 365.25)))
    pos = min(int(idx.searchsorted(from_)), max(len(idx) - 2, 0))
    return idx[max(pos, 0)]


def _win_note(years, first, last):
    """-> (标题前缀, 图注补句 | None)；样本不足 N 年时不再说「近 N 年」。"""
    if not years:
        return "", None
    yrs = (last - first).days / 365.25
    if yrs < float(years) * 0.95:
        return "", f"该腿可用样本只有 {yrs:.1f} 年（不足 {years:g} 年），本图即全部样本。"
    return (f"近 {years:g} 年 · ",
            f"本图只画末端 {yrs:.1f} 年（{first.date()} 起），窗口首日净值归 1；"
            "更早的历史见同目录里无该后缀的那张。")


def grid(results, years=None, out_dir=_HERE):
    """七腿总览：每腿一格，本策略净值 vs 同窗口恒持（都从窗口首日归 1）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    legs = [l for l in ug.POOL if l in results]
    if not legs:
        return
    ncol = 4
    nrow = int(np.ceil(len(legs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.9 * nrow + 1.6))
    axes = np.atleast_1d(axes).ravel()

    rows, spans = [], []
    for ax, leg in zip(axes, legs):
        nav_full, st_full, nv_full, hold_full = results[leg]
        st0 = _slice_start(nav_full.index, years)
        nv = nv_full.loc[st0:]
        hold = hold_full.loc[st0:]
        nv = nv / nv.iloc[0]
        hold = hold / hold.iloc[0]
        w_win = st_full.loc[st0:]
        p1, p2 = ug.perf(nv), ug.perf(hold)
        expo = float(w_win.mean())
        dsh = p1["sharpe"] - p2["sharpe"]
        rows.append((leg, p1, p2, dsh, expo))
        spans.append((st0, nv.index[-1]))

        ax.plot(hold.index, hold.to_numpy(), color=C_GRID_HOLD, lw=1.05, label="恒持")
        ax.plot(nv.index, nv.to_numpy(), color=C_GRID_NAV, lw=1.45, label="V7")
        ax.axhline(1.0, color="#cccccc", lw=0.7, ls=":")
        cfg = ug.rule.LEGS[leg]
        ax.set_title(f"{cfg['name']}（{cfg['idx']}）\n"
                     f"V7 {p1['ann']:+.1%} / 回撤 {p1['mdd']:.0%} / 夏普 {p1['sharpe']:.2f}\n"
                     f"恒持 {p2['ann']:+.1%} / 回撤 {p2['mdd']:.0%} / 夏普 {p2['sharpe']:.2f}"
                     f" · Δ夏普 {dsh:+.2f}",
                     fontsize=8.6, loc="left", color="#1b2b3a")
        ax.set_ylabel("净值（起点 = 1）", fontsize=8.2)
        ax.grid(ls="--", lw=0.5, alpha=0.3)
        ax.tick_params(labelsize=7.6)
        span_y = (nv.index[-1] - nv.index[0]).days / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(
            base=5 if span_y > 15 else (2 if span_y > 8 else 1)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(nv.index[0], nv.index[-1])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if leg == legs[0]:
            ax.legend(fontsize=7.6, frameon=False, loc="upper left")

    spare = [a for a in axes[len(legs):]]
    if spare:
        ax = spare[0]
        ax.axis("off")
        rank = sorted(rows, key=lambda x: -x[3])
        lines = ["Δ夏普排序（V7 vs 恒持，同窗口）", ""]
        for i, (l, _p1, _p2, dsh, expo) in enumerate(rank, 1):
            verdict = "净增益" if dsh >= 0.10 else ("≈噪声" if dsh >= 0 else "负贡献")
            lines.append(f"{i}. {ug.rule.LEGS[l]['name']:6s} {dsh:+.2f}  仓位 {expo:>3.0%}  {verdict}")
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.2,
                color="#1b2b3a", linespacing=1.75, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")

    first = min(s[0] for s in spans)
    last = max(s[1] for s in spans)
    win_pre, _ = _win_note(years, first, last)
    fig.suptitle(f"{LABEL} · 七腿总览（{win_pre}{first.date()} ~ {last.date()}，"
                 "各腿起点归 1；样本较短的腿从自身首根起）",
                 x=0.012, ha="left", y=0.985, fontsize=13.5,
                 color="#1b2b3a", weight="bold")
    pair_txt = " · ".join(
        f"{ug.rule.LEGS[l]['name']} TV{ug.av.tv_pair(l)[0]:.0%}/{ug.av.tv_pair(l)[1]:.0%}"
        for l in legs)
    txt = "\n".join(textwrap.wrap(
        "生效口径（按腿）：" + pair_txt
        + f" ｜ ER≥{ug.av.ER_HI:.2f}/≤{ug.av.ER_LO:.2f} 滞回 · "
        f"周末看盘 min(1, TV/vol{ug.VOL_WIN}) · 死区 {float(ug.VOL_DEAD):.0%} · "
        f"MA{ug.EXIT_FAST}/{ug.EXIT_SLOW} 日频金叉离场 · 单边 {ug.COST:.1%} · "
        f"空仓 {ug.CASH_ANNUAL:.2%} · T+1 起承担仓位 ｜ 机械规则输出，非投资建议", 190))
    fig.text(0.012, 0.014, txt, fontsize=7.4, color="#5b6b7a", linespacing=1.5, va="bottom")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.885, bottom=0.125,
                        hspace=0.52, wspace=0.24)
    sfx = f"_{float(years):g}y" if years else ""
    out = os.path.join(out_dir, f"_v7_grid_all{sfx}.png")
    fig.savefig(out, dpi=125, facecolor="white")
    plt.close(fig)
    print("图:", out)
    for l, p1, p2, dsh, expo in sorted(rows, key=lambda x: -x[3]):
        print(f"  {ug.rule.LEGS[l]['name']:8s} V7 {p1['ann']:+7.2%}/年 夏普 {p1['sharpe']:5.2f}"
              f"  恒持 {p2['ann']:+7.2%}/年 夏普 {p2['sharpe']:5.2f}  Δ夏普 {dsh:+.2f}"
              f"  仓位 {expo:.0%}")


def main():
    ap = argparse.ArgumentParser(description="V7 自适应波动+金叉：七腿总览网格图")
    ap.add_argument("--years", type=float, metavar="N",
                    help="只画末端 N 年（如 5）：文件名加 _Ny 后缀；默认同时画全样本与近 5 年")
    ap.add_argument("--grid-only", action="store_true",
                    help="兼容参数：本脚本只画总览，默认即此模式")
    args = ap.parse_args()

    results = {}
    for leg in ug.POOL:
        nav, st, _dec = ug.build(leg)
        results[leg] = (nav, st,
                        ug.run_leg(st, nav, cost=ug.COST),
                        ug.run_leg(pd.Series(1.0, index=nav.index), nav, cost=ug.COST))
    if args.years:
        grid(results, years=args.years)
    else:
        grid(results)
        grid(results, years=5)


if __name__ == "__main__":
    main()
