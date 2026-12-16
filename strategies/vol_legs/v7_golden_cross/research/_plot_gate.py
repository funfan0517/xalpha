# -*- coding: utf-8 -*-
"""V7（自适应波动 + 金叉）· 单腿操作点图。

图的读法：
- **上格深色线** = 该腿真实指数收盘（黄金 518880）；
- **橙线 / 灰线** = MA200 / MA50（日频金叉/离场依据）；
- **底色** = 日频离场状态：浅绿可持有（MA50 > MA200）/ 浅红已离场（MA50 < MA200）；
- **▼/▲ 标在价格线上** = 调仓成交日（周末决策 → 次一交易日成交）；
  只有 `|Δ仓位| ≥ 30pp` 的大动作才标文字（波动层每周微调，全标会糊成一片）；
- **中格** = 实际仓位（看盘目标叠加日频离场）；
- **下格** = 右轴 vol20（橙线，日频）与目标波动 TV(ER20)（虚线，随 ER 滞回按腿切两档）：
  `仓位 ≈ min(1, TV / vol20)` 的镜像关系一眼可见。

产物（本目录）：
- `_v7_gate_<leg>.png`（leg = a500 / hs300 / ndx / spx / kc50 / hkt / gold）

用法：
- `python _plot_gate.py`              → 七腿都画
- `python _plot_gate.py --leg ndx`    → 只画纳指

机械规则输出，非投资建议。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V7 = os.path.dirname(_HERE)
sys.path.insert(0, _V7)

import us_gate as ug  # noqa: E402

C_PRICE, C_MA, C_BUY, C_SELL, C_STEP = "#1b2b3a", "#e07b39", "#d33", "#1f8a4c", "#7b8794"
C_UP, C_DOWN = "#2e7d32", "#c62828"
C_VOL = "#b5651d"
C_TV = "#6a3d9a"


def plot(leg, out_dir=_HERE):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cfg = ug.rule.LEGS[leg]
    p = ug.params()
    nav, st, dec = ug.build(leg)
    sig = ug.load_signal(leg)
    idx = nav.index
    sig_r = sig.reindex(idx).ffill()

    ma_fast = sig_r.rolling(int(p["EXIT_FAST"]), min_periods=int(p["EXIT_FAST"])).mean()
    ma_slow = sig_r.rolling(int(p["EXIT_SLOW"]), min_periods=int(p["EXIT_SLOW"])).mean()
    m = ug.exit_mask(idx, sig, p)
    holding = (m.fillna(True) if m is not None else pd.Series(True, index=idx)).to_numpy()

    nv = ug.run_leg(st, nav, cost=ug.COST)
    hold_nav = ug.run_leg(pd.Series(1.0, index=idx), nav, cost=ug.COST)
    pn, ph = ug.perf(nv), ug.perf(hold_nav)
    ops = ug.actions(st)
    yrs = (idx[-1] - idx[0]).days / 365.25

    lo = float(nav.min()) * 0.94
    hi = float(nav.max()) * 1.06

    fig = plt.figure(figsize=(13.2, 9.0))
    gs = fig.add_gridspec(3, 1, height_ratios=[4.0, 0.95, 0.78], hspace=0.13,
                          left=0.082, right=0.952, top=0.792, bottom=0.175)
    ax = fig.add_subplot(gs[0])
    axp = fig.add_subplot(gs[1], sharex=ax)
    axv = fig.add_subplot(gs[2], sharex=ax)
    ax.tick_params(labelbottom=False)
    axp.tick_params(labelbottom=False)

    # ---- 上格：价格 + 均线 + 离场底色 + 操作点
    ax.fill_between(idx, lo, hi, where=holding, color=C_UP, alpha=0.09, lw=0, zorder=0)
    ax.fill_between(idx, lo, hi, where=~holding, color=C_DOWN, alpha=0.09, lw=0, zorder=0)
    ax.plot(idx, ma_slow.to_numpy(), color=C_MA, lw=1.25, zorder=2)
    ax.plot(idx, ma_fast.to_numpy(), color=C_TV, lw=0.85, alpha=0.75, zorder=2)
    ax.plot(idx, nav.to_numpy(), color=C_PRICE, lw=1.3, zorder=3)
    ax.set_ylim(lo, hi)
    if hi / lo > 4.0:
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        ticks = [t for t in (0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12, 15)
                 if lo <= t <= hi]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        ax.set_ylabel(f"{ug.vdata.price_short()}（对数轴）", fontsize=10)
    else:
        ax.set_ylabel(f"{ug.vdata.price_short()}", fontsize=10)
    ax.grid(ls="--", lw=0.6, alpha=0.30, zorder=1)

    if ops:
        bd = [o["date"] for o in ops if o["kind"] == "buy"]
        sd = [o["date"] for o in ops if o["kind"] == "sell"]
        ax.plot(bd, [float(nav.loc[d]) for d in bd], ls="none", marker="^", ms=7.5,
                mfc="none", mec=C_BUY, mew=1.4, zorder=6)
        ax.plot(sd, [float(nav.loc[d]) for d in sd], ls="none", marker="v", ms=7.5,
                mfc="none", mec=C_SELL, mew=1.4, zorder=6)
        for o in ops:                                   # 小动作（<30pp）不标字，免得糊成一片
            if abs(o["to"] - o["frm"]) < 0.30:
                continue
            up_o = o["kind"] == "buy"
            ax.annotate(f"{ug.level_name(o['to'])}",
                        (o["date"], float(nav.loc[o["date"]])), textcoords="offset points",
                        xytext=(0, 10 if up_o else -16), ha="center", fontsize=7.2,
                        color=C_BUY if up_o else C_SELL, zorder=7)

    # ---- 中格：实际仓位
    axp.step(idx, st.to_numpy(), where="post", color=C_STEP, lw=1.15)
    axp.fill_between(idx, 0, st.to_numpy(), step="post", color=C_STEP, alpha=0.14, lw=0)
    axp.set_ylim(-0.05, 1.12)
    axp.set_yticks([0.0, 0.5, 1.0])
    axp.set_yticklabels(["0%", "50%", "100%"], fontsize=8.2, color="#6b7a8c")
    axp.set_ylabel("")
    axp.grid(ls="--", lw=0.55, alpha=0.30)
    axp.tick_params(axis="y", colors="#6b7a8c", length=2)
    for a in (ax, axp):
        for s in ("top", "right"):
            a.spines[s].set_visible(False)

    # ---- 下格：vol20 vs 目标波动 TV(ER20)
    v = ug.vol_series(sig, p).reindex(idx).ffill()
    tvs = ug.target_vol(sig, leg, p)
    axv.plot(idx, v.to_numpy(), color=C_VOL, lw=1.0, alpha=0.9, zorder=3)
    if tvs is not None:
        tv_r = tvs.reindex(idx).ffill()
        axv.step(idx, tv_r.to_numpy(), where="post", color=C_TV, lw=1.05, ls="--",
                 alpha=0.95, zorder=2)
    vmax = float(np.nanmax(v.to_numpy())) if np.isfinite(np.nanmax(v.to_numpy())) else 0.6
    axv.set_ylim(0.0, max(0.45, vmax * 1.15))
    tk = [t for t in (0.0, 0.2, 0.4, 0.6) if t <= axv.get_ylim()[1]]
    axv.set_yticks(tk)
    axv.set_yticklabels([f"{t:.0%}" for t in tk], fontsize=8.0, color=C_VOL)
    axv.yaxis.tick_right()
    axv.yaxis.set_label_position("right")
    axv.set_ylabel(f"vol{ug.VOL_WIN} / TV（年化）", fontsize=8.4, color=C_VOL, labelpad=2)
    axv.grid(ls="--", lw=0.55, alpha=0.25)
    axv.tick_params(axis="y", colors=C_VOL, length=2)
    for s in ("top", "right"):
        axv.spines[s].set_visible(False)
    axv.xaxis.set_major_locator(mdates.YearLocator())
    axv.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axv.set_xlabel("成交日 = 周末决策的次一交易日（T+1 净值）", fontsize=9, color="#5b6b7a")

    # ---- 图例
    handles = [
        Line2D([], [], color=C_PRICE, lw=1.3, label=f"{cfg['name']} 价格"),
        Line2D([], [], color=C_MA, lw=1.25, label=f"MA{ug.EXIT_SLOW}"),
        Line2D([], [], color=C_TV, lw=0.85, label=f"MA{ug.EXIT_FAST}"),
        Line2D([], [], ls="none", marker="^", ms=8, mfc="none", mec=C_BUY,
               label=f"加仓 ▲（{sum(1 for o in ops if o['kind'] == 'buy')}）"),
        Line2D([], [], ls="none", marker="v", ms=8, mfc="none", mec=C_SELL,
               label=f"减仓 ▼（{sum(1 for o in ops if o['kind'] == 'sell')}）"),
        Patch(facecolor=C_UP, alpha=0.30, label=f"可持有（MA{ug.EXIT_FAST} > MA{ug.EXIT_SLOW}）"),
        Patch(facecolor=C_DOWN, alpha=0.30, label=f"离场（MA{ug.EXIT_FAST} < MA{ug.EXIT_SLOW}）"),
        Line2D([], [], color=C_VOL, lw=1.0, label=f"vol{ug.VOL_WIN}（下格右轴）"),
        Line2D([], [], color=C_TV, lw=1.0, ls="--", label="TV(ER20)"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.005, 1.0, 0.10),
              ncol=5, mode="expand", fontsize=8.4, frameon=False,
              columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2)

    fig.text(0.045, 0.972,
             f"{cfg['name']}（{cfg['idx']}）{ug.LABEL} · 周末目标 = min(1, TV(ER20) / vol20)"
             f" · 死区 {float(p['VOL_DEAD']):.0%} · MA{ug.EXIT_FAST}/{ug.EXIT_SLOW} 日频金叉/离场",
             ha="left", fontsize=13.2, color="#1b2b3a", weight="bold")
    fig.text(0.045, 0.941,
             f"{idx[0].date()} ~ {idx[-1].date()}（{yrs:.1f} 年）· {pn['ann']:+.2%}/年、"
             f"回撤 日频 {pn['mdd']:.2%} / 月末采样 {ug.mdd_sampled(nv):.2%}、夏普 {pn['sharpe']:.2f}、"
             f"平均仓位 {ug.exposure(st):.0%}、调仓 {len(ops)} 笔",
             ha="left", fontsize=10, color="#3d4f5f")
    fig.text(0.045, 0.914,
             f"恒持满仓 {ph['ann']:+.2%}/年、回撤 日频 {ph['mdd']:.2%} / 月末采样 "
             f"{ug.mdd_sampled(hold_nav):.2%}、夏普 {ph['sharpe']:.2f}",
             ha="left", fontsize=9.4, color="#5b6b7a")

    note = [
        f"规则：每周末最后一个交易日收盘，用该腿真实指数算 vol{ug.VOL_WIN} 与 ER(20)，"
        f"TV 随 ER 滞回切两档（{ug.av.TV_BY_LEG.get(leg, (ug.av.TV, ug.av.TV_LOW))[0]:.0%} / "
        f"{ug.av.TV_BY_LEG.get(leg, (ug.av.TV, ug.av.TV_LOW))[1]:.0%}），"
        f"目标 = min(1, TV / vol20)，相对现仓变动 < {float(p['VOL_DEAD']):.0%} 不动手。",
        f"**日频金叉/离场**：MA{ug.EXIT_FAST} < MA{ug.EXIT_SLOW} → 次日清仓；"
        f"重新金叉 → 次日回到最近一次周末目标（只减不加）。",
        "底色 = 日频离场状态（浅绿可持有 / 浅红离场）；下格橙线 = vol20，紫虚线 = TV(ER20)。",
        f"空仓按货基 {ug.CASH_ANNUAL:.2%} 计息；单边成本 {ug.COST:.1%}。"
        "机械规则输出，非投资建议。",
    ]
    fig.text(0.045, 0.014, "\n".join(note), fontsize=8.4, color="#5b6b7a", linespacing=1.5,
             va="bottom")

    out = os.path.join(out_dir, f"_v7_gate_{leg}.png")
    fig.savefig(out, dpi=135, facecolor="white")
    plt.close(fig)

    print(f"图: {out}")
    print(f"  {cfg['name']} {idx[0].date()} ~ {idx[-1].date()}（{yrs:.1f} 年）· 调仓 {len(ops)} 笔 · "
          f"{pn['ann']:+.2%}/年 回撤(日){pn['mdd']:.2%} 夏普 {pn['sharpe']:.2f} 仓位均值 "
          f"{ug.exposure(st):.0%} | 恒持 {ph['ann']:+.2%}/年 回撤(日){ph['mdd']:.2%}")
    return out


def main():
    ap = argparse.ArgumentParser(description="V7 自适应波动+金叉单腿图")
    ap.add_argument("--leg", choices=list(ug.POOL), action="append",
                    help="只画指定腿（可重复）；默认七腿都画")
    args = ap.parse_args()
    for leg in (args.leg or list(ug.POOL)):
        plot(leg)


if __name__ == "__main__":
    main()
