# -*- coding: utf-8 -*-
"""V20（第三类 31 只 ETF · ER 自适应波动层）· 单腿图 + 全池总览（复制自 V10）。

单腿图（上净值 / 下仓位双格版式）：
- **上格青色实线** = 本策略净值（起点 = 1，ER 自适应仓位）；
- **上格浅灰实线** = 恒持满仓的净值（同起点，基准），用来直观看「降仓有没有帮上忙」；
- **下格实线** = 带内仓位（0~100% 的阶梯，由 `min(1, TV(ER)/vol20)` 决定）；
- **下格右轴红线** = `vol20`，虚线阶梯 = `TV(ER)`（逐腿趋势档/震荡档，见 `vol_layer.TV_BY_LEG`）；
  vol 线在 TV 之上 → 仓位 < 100%；
- **▲/▼** = 单次仓位变动 ≥ 20pp 的大动作（小动作太多，全画会糊）。

全池总览（版式对齐 `v12_octo_trend/research/plot/_plot_state.py::grid` 的 `plot/_v12_grid_all.png`）：
- 4×2 网格，每腿一格：本策略净值 vs 同窗口恒持（都从窗口首日归 1），标题写年化/回撤/夏普/Δ夏普；
- 空格放 Δ夏普排序，横向看「哪条腿的波动层真的赚到了」。

产物（本目录）：
- `_v20_vl_<leg>.png`（全样本）/ `_v20_vl_<leg>_3y.png`（近 3 年）
- `_v20_grid_all.png`（全样本）/ `_v20_grid_all_Ny.png`（近 N 年）

用法：
- `python v20_vol_layer/research/plot/_plot_vl.py`                        → 全 31 只 ETF 单腿图（全样本 + 近 3 年）+ 全样本总览
- `python v20_vol_layer/research/plot/_plot_vl.py --leg 512800`              → 只画指定标的单腿图（不足两腿则不出总览）
- `python v20_vol_layer/research/plot/_plot_vl.py --grid-only`            → 只出全样本总览 `_v20_grid_all.png`
- `python v20_vol_layer/research/plot/_plot_vl.py --grid-only --years 5`  → 只出近 5 年总览 `_v20_grid_all_5y.png`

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
_V10 = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _V10)

import vol_layer as vl  # noqa: E402

C_PRICE, C_BH, C_STEP, C_VOL = "#0f766e", "#94a3b8", "#1f77b4", "#d62728"
C_UP, C_DOWN = "#d33", "#1f8a4c"
C_GRID_NAV, C_GRID_HOLD = "#7b52ab", "#8a8a8a"   # 总览配色，对齐 v12 参考图
BIG = 0.20          # 只标注 |Δ仓位| ≥ 20pp 的动作


def plot(leg, out_dir=_HERE, years=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.lines import Line2D

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cfg = vl.rule.LEGS[leg]
    p = vl.params()
    nav, st, dec = vl.build(leg)
    vol = vl.vol_series(leg).reindex(nav.index).ffill()
    tv = vl.tv_series(leg).reindex(nav.index).ffill()
    suffix = f"_{years}y" if years else ""
    period = f" · 近{years}年" if years else ""
    if years:
        cut_n = int(252 * years)
        nav, st = nav.iloc[-cut_n:], st.iloc[-cut_n:]
        vol, tv = vol.iloc[-cut_n:], tv.iloc[-cut_n:]

    nv = vl.run_leg(st, nav, cost=vl.COST)
    hold = vl.run_leg(pd.Series(1.0, index=nav.index), nav, cost=vl.COST)
    pn, ph = vl.perf(nv), vl.perf(hold)
    ops = [o for o in vl.actions(st) if abs(o["to"] - o["frm"]) >= BIG - 1e-9]
    idx = nav.index
    yrs = (idx[-1] - idx[0]).days / 365.25

    lo = float(min(nv.min(), hold.min())) * 0.94
    hi = float(max(nv.max(), hold.max())) * 1.06

    fig = plt.figure(figsize=(13.2, 8.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1.5], hspace=0.10,
                          left=0.082, right=0.915, top=0.780, bottom=0.172)
    ax = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1], sharex=ax)

    ax.plot(idx, hold.to_numpy(), color=C_BH, lw=1.1, ls="-", zorder=2)
    ax.plot(idx, nv.to_numpy(), color=C_PRICE, lw=1.35, zorder=3)
    ax.set_ylim(lo, hi)
    if hi / lo > 4.0:
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(mticker.LogLocator(
            base=10.0, subs=(1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _p: f"{v:g}"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_ylabel("净值（起点 = 1，对数轴）", fontsize=10)
    else:
        ax.set_ylabel("净值（起点 = 1）", fontsize=10)
    ax.grid(ls="--", lw=0.6, alpha=0.30, zorder=1)
    ax.tick_params(labelbottom=False)

    if ops:
        bd = [o["date"] for o in ops if o["kind"] == "buy"]
        sd = [o["date"] for o in ops if o["kind"] == "sell"]
        ax.plot(bd, [float(nv.loc[d]) for d in bd], ls="none", marker="^", ms=7,
                mfc="none", mec=C_UP, mew=1.3, zorder=6)
        ax.plot(sd, [float(nv.loc[d]) for d in sd], ls="none", marker="v", ms=7,
                mfc="none", mec=C_DOWN, mew=1.3, zorder=6)

    # 下格：仓位（左轴）+ vol20（右轴）
    axp.step(idx, st.to_numpy(), where="post", color=C_STEP, lw=1.3, zorder=3)
    axp.fill_between(idx, 0, st.to_numpy(), step="post", color=C_STEP, alpha=0.16, lw=0, zorder=2)
    axp.set_ylim(0, 1.08)
    axp.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axp.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=8.2, color=C_STEP)
    axp.set_ylabel("带内仓位", fontsize=9, color=C_STEP)
    axp.grid(ls="--", lw=0.55, alpha=0.30)

    axv = axp.twinx()
    axv.plot(idx, vol.to_numpy(), color=C_VOL, lw=0.9, alpha=0.85, zorder=4)
    axv.step(idx, tv.to_numpy(), where="post", color=C_VOL, lw=0.9, ls="--", alpha=0.65, zorder=4)
    tv_hi, tv_lo = vl.tv_pair(leg)
    axv.set_ylim(0, max(float(vol.max()) * 1.08, tv_hi * 2))
    axv.set_yticks([0, tv_lo, tv_hi, 0.4, 0.6, 0.8])
    axv.set_yticklabels(["0%", f"TV {tv_lo:.0%}", f"TV {tv_hi:.0%}",
                         "40%", "60%", "80%"], fontsize=8.2, color=C_VOL)
    axv.set_ylabel(f"vol{vl.VOL_WIN}（年化，右轴）· TV(ER)", fontsize=9, color=C_VOL)
    for a in (ax, axp):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    axv.spines["top"].set_visible(False)
    axp.xaxis.set_major_locator(mdates.YearLocator())
    axp.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axp.set_xlabel("成交日 = 信号日的次一交易日（T+1 净值）", fontsize=9, color="#5b6b7a")

    handles = [
        Line2D([], [], color=C_PRICE, lw=1.35, label="本策略净值（ER 仓位）"),
        Line2D([], [], color=C_BH, lw=1.1, ls="-", label="恒持满仓（基准）"),
        Line2D([], [], ls="none", marker="^", ms=7, mfc="none", mec=C_UP,
               label=f"仓位上调 ≥ {BIG:.0%} ▲（{sum(1 for o in ops if o['kind'] == 'buy')}）"),
        Line2D([], [], ls="none", marker="v", ms=7, mfc="none", mec=C_DOWN,
               label=f"仓位下调 ≥ {BIG:.0%} ▼（{sum(1 for o in ops if o['kind'] == 'sell')}）"),
        Line2D([], [], color=C_STEP, lw=1.3, label=f"带内仓位（下格左轴）"),
        Line2D([], [], color=C_VOL, lw=0.9, label=f"vol{vl.VOL_WIN}（下格右轴）"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.005, 1.0, 0.09),
              ncol=3, mode="expand", fontsize=8.4, frameon=False,
              columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2)

    fig.text(0.045, 0.968,
             f"{cfg['name']}（{cfg['idx']}）ER 自适应波动层 TV{tv_hi:.0%}/{tv_lo:.0%}"
             f" · 日频 · 无涨跌方向判断{period}",
             ha="left", fontsize=13.6, color="#1b2b3a", weight="bold")
    fig.text(0.045, 0.937,
             f"{idx[0].date()} ~ {idx[-1].date()}（{yrs:.1f} 年）· 本策略 {pn['ann']:+.2%}/年、"
             f"回撤 日频 {pn['mdd']:.2%} / 月末 {vl.mdd_sampled(nv):.2%}、夏普 {pn['sharpe']:.2f}、"
             f"平均仓位 {vl.exposure(st):.0%}、最低 {float(st.min()):.0%}、调仓 {vl.n_trades(st)} 次",
             ha="left", fontsize=10, color="#3d4f5f")
    fig.text(0.045, 0.910,
             f"恒持满仓 {ph['ann']:+.2%}/年、回撤 日频 {ph['mdd']:.2%} / 月末 "
             f"{vl.mdd_sampled(hold):.2%}、夏普 {ph['sharpe']:.2f}"
             f"   ｜   仓位 = min(1, TV(ER)/vol)：趋势态敢持、震荡态压仓，不判涨跌",
             ha="left", fontsize=9.4, color="#5b6b7a")

    note = [
        f"规则：仓位 = min(1, TV(ER)/vol{vl.VOL_WIN})，ER≥{vl.ER_HI:.2f} → TV {tv_hi:.0%}、"
        f"ER≤{vl.ER_LO:.2f} → TV {tv_lo:.0%}；幅度死区 {vl.DEAD:.0%} + "
        f"时间死区 {vl.DEAD_DAYS} 日；信号 = 真实指数（{cfg['idx']}）日频，成交 = 次一交易日收盘净值。",
        f"扣费按单边 {vl.COST:.1%}；空仓按货基 {vl.CASH_ANNUAL:.2%} 计息。"
        "下格 vol 线在 TV 虚线之上 → 仓位必然低于 100%。",
        f"ER 只判路径效率、不判涨跌：慢熊里会切 TV{tv_lo:.0%} 档，但仍非价格方向门。"
        "机械规则输出，非投资建议。",
    ]
    fig.text(0.045, 0.012, "\n".join(note), fontsize=8.4, color="#5b6b7a", linespacing=1.5,
             va="bottom")

    out = os.path.join(out_dir, f"_v20_vl_{leg}{suffix}.png")
    fig.savefig(out, dpi=135, facecolor="white")
    plt.close(fig)

    print(f"图: {out}")
    print(f"  {cfg['name']} {idx[0].date()} ~ {idx[-1].date()}（{yrs:.1f} 年）· 调仓 "
          f"{vl.n_trades(st)} 次 · {pn['ann']:+.2%}/年 回撤(日){pn['mdd']:.2%} 夏普 {pn['sharpe']:.2f} "
          f"仓位均值 {vl.exposure(st):.0%} 最低 {float(st.min()):.0%} | "
          f"恒持 {ph['ann']:+.2%}/年 回撤(日){ph['mdd']:.2%}")
    return out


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
    """全池总览：每只标的一格，本策略净值 vs 同窗口恒持（都从窗口首日归 1）。

    版式对齐 v12 的 `plot/_v12_grid_all.png`（含近 5 年版 `plot/_v12_grid_all_5y.png`）：
    每格标题写年化/回撤/夏普与 Δ夏普，空格放 Δ夏普排序；副轴不放仓位（那是单腿图的活）。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    legs = [l for l in vl.POOL if l in results]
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
        p1, p2 = vl.perf(nv), vl.perf(hold)
        expo = float(w_win.mean())
        dsh = p1["sharpe"] - p2["sharpe"]
        rows.append((leg, p1, p2, dsh, expo))
        spans.append((st0, nv.index[-1]))

        ax.plot(hold.index, hold.to_numpy(), color=C_GRID_HOLD, lw=1.05, label="恒持")
        ax.plot(nv.index, nv.to_numpy(), color=C_GRID_NAV, lw=1.45, label="V10")
        ax.axhline(1.0, color="#cccccc", lw=0.7, ls=":")
        cfg = vl.rule.LEGS[leg]
        ax.set_title(f"{cfg['name']}（{cfg['idx']}）\n"
                     f"V10 {p1['ann']:+.1%} / 回撤 {p1['mdd']:.0%} / 夏普 {p1['sharpe']:.2f}\n"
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
        lines = ["Δ夏普排序（V10 vs 恒持，同窗口）", ""]
        for i, (l, _p1, _p2, dsh, expo) in enumerate(rank, 1):
            verdict = "净增益" if dsh >= 0.10 else ("≈噪声" if dsh >= 0 else "负贡献")
            lines.append(f"{i}. {vl.rule.LEGS[l]['name']:6s} {dsh:+.2f}  仓位 {expo:>3.0%}  {verdict}")
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.2,
                color="#1b2b3a", linespacing=1.75, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")

    first = min(s[0] for s in spans)
    last = max(s[1] for s in spans)
    win_pre, _ = _win_note(years, first, last)
    fig.suptitle(f"V20 ER 自适应波动层 · 全池总览（{win_pre}{first.date()} ~ {last.date()}，"
                 "各腿起点归 1；样本较短的腿从自身首根起）",
                 x=0.012, ha="left", y=0.985, fontsize=13.5,
                 color="#1b2b3a", weight="bold")
    pair_txt = " · ".join(
        f"{vl.rule.LEGS[l]['name']} TV{vl.tv_pair(l)[0]:.0%}/{vl.tv_pair(l)[1]:.0%}"
        for l in legs)
    txt = "\n".join(textwrap.wrap(
        "生效口径（按腿）：" + pair_txt
        + f" ｜ ER≥{vl.ER_HI:.2f}/≤{vl.ER_LO:.2f} 滞回 · 幅度死区 {vl.DEAD:.0%} + "
        f"{vl.DEAD_DAYS} 日 · 单边 {vl.COST:.1%} · 空仓 {vl.CASH_ANNUAL:.2%} · "
        "T+1 起承担仓位 ｜ 机械规则输出，非投资建议", 190))
    fig.text(0.012, 0.014, txt, fontsize=7.4, color="#5b6b7a", linespacing=1.5, va="bottom")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.885, bottom=0.125,
                        hspace=0.52, wspace=0.24)
    sfx = f"_{float(years):g}y" if years else ""
    out = os.path.join(out_dir, f"_v20_grid_all{sfx}.png")
    fig.savefig(out, dpi=125, facecolor="white")
    plt.close(fig)
    print("图:", out)
    for l, p1, p2, dsh, expo in sorted(rows, key=lambda x: -x[3]):
        print(f"  {vl.rule.LEGS[l]['name']:8s} V10 {p1['ann']:+7.2%}/年 夏普 {p1['sharpe']:5.2f}"
              f"  恒持 {p2['ann']:+7.2%}/年 夏普 {p2['sharpe']:5.2f}  Δ夏普 {dsh:+.2f}"
              f"  仓位 {expo:.0%}")


def main():
    ap = argparse.ArgumentParser(description="V20 ER 自适应波动层：单腿图 + 全池总览")
    ap.add_argument("--leg", choices=list(vl.POOL), action="append",
                    help="只画指定标的（可重复）；默认全池都画")
    ap.add_argument("--grid-only", action="store_true",
                    help="只画全池总览（不画逐标的图）")
    ap.add_argument("--years", type=float, metavar="N",
                    help="总览只画末端 N 年（如 5）：文件名加 _Ny 后缀，不覆盖全样本那张")
    args = ap.parse_args()

    picks = args.leg or list(vl.POOL)
    results = {}
    for leg in picks:
        nav, st, _dec = vl.build(leg)
        results[leg] = (nav, st,
                        vl.run_leg(st, nav, cost=vl.COST),
                        vl.run_leg(pd.Series(1.0, index=nav.index), nav, cost=vl.COST))
        if not args.grid_only:
            plot(leg)
            plot(leg, years=3)
    if len(results) > 1:
        grid(results, years=args.years)


if __name__ == "__main__":
    main()
