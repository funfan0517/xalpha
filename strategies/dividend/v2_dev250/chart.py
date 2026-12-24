#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V2 · 逐标的「累计净值 + dev250 分数」走势图（对齐 `../v4_rsi/chart.py`）

每只池内标的输出一张 PNG（左轴累计净值、右轴 dev250 分数），背景按分数档位着色并标注对应操作：
**分数 < 50 满仓 / 50–70 减半 / ≥70 清仓**（`rule.Q_HALF` / `rule.Q_OUT`）。

口径（同 V2 回测）：
* 累计净值取 `pool.load_navs` 的 `totvalue`（含分红再投），分数 = clip(50 + 200×dev250, 0, 100)；
* **档位本是按「板块分数均值」判定**，图上是把单只自己的分数套用同一组阈值，仅作读图参考，
  真实仓位请以 `daily.py` 的板块均值为准；
* 月末圆点是 V2 真正做决策的时点（日频分数只用于读图）。

产物：`v2_dev250/daily/_v2_<code>_chart[_all][_index].png`
      `v2_dev250/daily/_v2_ops_all.png`（`--ops`：全部标的的操作标注总图）

用法::

    python strategies/dividend/v2_dev250/chart.py                # 池内各只 · 近一年
    python strategies/dividend/v2_dev250/chart.py --all          # 全样本
    python strategies/dividend/v2_dev250/chart.py --code 090010  # 只画一只
    python strategies/dividend/v2_dev250/chart.py --basis index  # 左轴改指数点位
    python strategies/dividend/v2_dev250/chart.py --refresh      # 先抓最新净值
    python strategies/dividend/v2_dev250/chart.py --ops          # 全部标的的操作标注总图
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)
for _p in (_DIR, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import factor as FC  # noqa: E402  pylint: disable=wrong-import-position
import pool  # noqa: E402  pylint: disable=wrong-import-position
import rule as V2  # noqa: E402  pylint: disable=wrong-import-position

CACHE = os.path.join(S.ROOT, "data", "caches", "bt")
OUT_DIR = os.path.join(_DIR, "daily")
WINDOW_DAYS = 250          # 近一年（约 250 个交易日）

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BLUE, RED, AMBER, GREEN = "#1f4e79", "#c0504d", "#e8a33d", "#5c8a4a"

# 分数档位：满仓 / 减半 / 清仓（低分 = 便宜 = 满仓）
BANDS = [
    (0.0, V2.Q_HALF * 100, "满仓 100%（<50）", "#e4efe0", GREEN),
    (V2.Q_HALF * 100, V2.Q_OUT * 100, "减半 50%（50–70）", "#fbeccf", AMBER),
    (V2.Q_OUT * 100, 100.0, "清仓 0%（≥70）", "#f7dcd9", RED),
]


def _index_series(code: str) -> tuple[pd.Series, str]:
    ent = next((d for d in pool.POOL if d["code"] == code), None)
    if ent is None:
        raise SystemExit(f"池内没有 {code}，可选：{[d['code'] for d in pool.POOL]}")
    idx = ent.get("csi") or ""
    path = os.path.join(CACHE, f"csi_{idx}.csv")
    if not idx or not os.path.exists(path):
        raise SystemExit(f"{code} 的指数 {idx!r} 没有本地日线缓存：{path}")
    df = pd.read_csv(path, parse_dates=["date"])
    return df.set_index("date")["close"].astype(float).dropna(), idx


def _nav_series(code: str) -> pd.Series:
    return pool.load_navs(codes=[code])[code].dropna()


def _tier(score: float) -> str:
    if score >= V2.Q_OUT * 100:
        return "清仓"
    if score >= V2.Q_HALF * 100:
        return "减半"
    return "满仓"


def plot(code: str, nav: pd.Series | None = None, full: bool = False,
         basis: str = "nav") -> str:
    name = V2.NAME.get(code, code)
    if basis == "index":
        src, idx = _index_series(code)
        left_label = f"指数点位（{idx}）"
    else:
        src = (nav if nav is not None else _nav_series(code)).dropna()
        left_label = "累计净值（含分红再投）"

    score = FC.score_series(src)
    start = src.index[0] if full else src.index[-WINDOW_DAYS]
    p, sc = src.loc[start:], score.loc[start:]

    fig, ax1 = plt.subplots(figsize=(5.6, 2.85), dpi=175)
    ax2 = ax1.twinx()

    # 档位背景 + 操作图例
    band_handles = []
    for lo, hi, lab, face, edge in BANDS:
        ax2.axhspan(lo, hi, color=face, alpha=0.9, zorder=0, ec="none")
        band_handles.append(Patch(facecolor=face, edgecolor=edge, label=lab))
    ax2.axhline(V2.Q_OUT * 100, color=RED, ls="--", lw=1.0, alpha=0.75)
    ax2.axhline(V2.Q_HALF * 100, color=AMBER, ls="--", lw=1.0, alpha=0.75)

    # 累计净值（左轴）
    ax1.plot(p.index, p.to_numpy(), color=BLUE, lw=1.4, label="累计净值", zorder=6)
    # 分数（右轴）—— 全样本日频会糊成一片，改画月末值（正好是 V2 决策口径）
    sc_plot = sc.resample("ME").last().dropna() if full else sc
    ax2.plot(sc_plot.index, sc_plot.to_numpy(), color=RED, lw=1.2, alpha=0.92,
             label=f"dev250 分数{'·月末' if full else ''}", zorder=5)

    # 月末决策点
    me = sc_plot if full else sc.resample("ME").last().dropna()
    ax2.scatter(me.index, me.to_numpy(), s=14, color=RED, zorder=5, alpha=0.8,
                edgecolor="white", linewidth=0.4)

    # 末值标注
    last_d = sc.index[-1]
    last_p = float(p.iloc[-1])
    last_s = float(sc.iloc[-1])
    tier = _tier(last_s)
    ax1.scatter([last_d], [last_p], s=40, facecolor="white", edgecolor=BLUE, zorder=7)
    ax2.scatter([last_d], [last_s], s=40, facecolor="white", edgecolor=RED, zorder=7)
    ax1.annotate(f"{last_p:.4f}", (last_d, last_p), textcoords="offset points",
                 xytext=(6, 3), color=BLUE, fontsize=7, fontweight="bold")
    ax2.annotate(f"{last_s:.1f}", (last_d, last_s), textcoords="offset points",
                 xytext=(6, -10), color=RED, fontsize=7, fontweight="bold")

    ax1.set_ylabel(left_label, color=BLUE, fontsize=7.5)
    ax2.set_ylabel("dev250 分数（0–100）", color=RED, fontsize=7.5)
    ax1.tick_params(axis="y", colors=BLUE, labelsize=6.8)
    ax2.tick_params(axis="y", colors=RED, labelsize=6.8)
    ax2.set_ylim(0, 100)
    ax1.grid(axis="x", ls=":", color="#cccccc", alpha=0.7)
    ax1.set_axisbelow(True)
    for sp in ("top",):
        ax1.spines[sp].set_visible(False)
        ax2.spines[sp].set_visible(False)

    if full:
        ax1.xaxis.set_major_locator(mdates.YearLocator())
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    else:
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%y-%m"))
    ax1.tick_params(axis="x", labelsize=6.5)
    ax1.set_xlim(p.index[0], p.index[-1] + pd.Timedelta(days=40 if full else 16))

    span_txt = "全样本" if full else "近一年"
    ax1.set_title(f"{name}（{code}）· 净值与 dev250 分数 · {span_txt}\n"
                  f"分数 {last_s:.1f} → 单只档位「{tier}」"
                  f"（板块均值 ≥{int(V2.Q_OUT * 100)} 清仓 / ≥{int(V2.Q_HALF * 100)} 减半）",
                  fontsize=8, fontweight="bold", pad=6, loc="left")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6, framealpha=0.9, handlelength=1.2)
    ax2.legend(handles=band_handles, loc="center left", bbox_to_anchor=(1.08, 0.5),
               fontsize=5.6, title="分数档位 / 操作", title_fontsize=6, framealpha=0.92,
               handlelength=1.0, borderpad=0.5, labelspacing=0.35)

    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    fig.subplots_adjust(left=0.10, right=0.73, top=0.83, bottom=0.15)
    os.makedirs(OUT_DIR, exist_ok=True)
    suffix = "" if basis == "nav" else f"_{basis}"
    out = os.path.join(OUT_DIR, f"_v2_{code}_chart{'_all' if full else ''}{suffix}.png")
    fig.savefig(out, facecolor="#fbf8f1")
    plt.close(fig)
    return out


# ==================================================================== 操作标注总图
def v2_state(navs: pd.DataFrame | None = None) -> tuple:
    """V2 的「逐标的月末权重」全套状态（与 backtest.py 完全同源同参数）。"""
    navs = pool.load_navs(codes=V2.CODES) if navs is None else navs
    rets = S.load_rets(navs)
    raw = FC.load_signal(navs).reindex(rets.index)
    q = (raw / 100.0).loc[S.START:]
    xs = raw.loc[S.START:]
    rets = rets.loc[S.START:]
    ok = S.available(q, rets)
    bq = S.board_q(q, ok)                                   # 分数均值（×100 才是刻度）
    mult = S.time_mult(bq, V2.Q_OUT, V2.Q_HALF)
    W = S.top_w(xs, ok, V2.TOP_K).mul(mult, axis=0)
    return (navs, rets, q, xs, W, W.shift(1).fillna(0.0),
            mult.shift(1).fillna(1.0), bq * 100.0)


def _band_spans(ax, mult_eff: pd.Series, alpha=0.13, half=False) -> None:
    """把板块档位的生效区间铺成底色。"""
    idx = mult_eff.index
    for i in range(len(idx) - 1):
        m = float(mult_eff.iloc[i])
        if m >= 0.99:
            continue
        if m > 0.01 and not half:
            continue
        ax.axvspan(idx[i], idx[i + 1], color=AMBER if m > 0.01 else RED,
                   alpha=alpha, lw=0, zorder=0)


def plot_ops(navs: pd.DataFrame | None = None) -> str:
    """池内每只标的各一格：累计净值走势 + 该标的实际持仓 + **▲▼ 操作点**；末格画板块分数均值。"""
    navs_all, rets, _q, _xs, W_sig, W_eff, mult_eff, bq = v2_state(navs)
    idx = W_eff.index

    n = len(V2.CODES)
    ncol = 2
    nrow = (n + 1 + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(14.4, 2.45 * nrow + 1.2), sharex=True,
                             gridspec_kw=dict(hspace=0.34, wspace=0.22))
    axes = np.atleast_2d(axes)
    flat = list(axes.ravel())
    cells = flat[:n]
    axb = flat[n]
    for ax in flat[n + 1:]:
        ax.set_visible(False)
    nav_m = {c: navs_all[c].resample("ME").last() for c in V2.CODES}

    for k, (ax, code) in enumerate(zip(cells, V2.CODES)):
        nav = navs_all[code].dropna()
        nav = nav.loc[idx[0]:]
        w = W_eff[code].reindex(idx).fillna(0.0)
        name = V2.NAME.get(code, code)

        _band_spans(ax, mult_eff)
        axw = ax.twinx()
        axw.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)
        axw.step(idx, w.to_numpy(), where="post", color=GREEN, lw=1.0, alpha=0.55, zorder=1)
        axw.set_ylim(0, 0.55)
        axw.set_yticks([0.0, 0.25, 0.5])
        axw.set_yticklabels(["0%", "25%", "50%"], fontsize=7, color="#3f6b2f")
        axw.set_ylabel("该标的仓位（右轴）", fontsize=7.5, color="#3f6b2f")
        axw.tick_params(axis="y", colors="#3f6b2f", length=2, labelsize=7)

        ax.plot(nav.index, nav.to_numpy(), color=BLUE, lw=1.25, zorder=4,
                label="累计净值（含分红再投）")

        d = w.diff().fillna(0.0)
        up, dn = d[d > 1e-9], d[d < -1e-9]
        y = nav_m[code].reindex(idx).ffill()
        for sel, mk, color, lab in ((up, "^", "#2e7d32", "加仓 ▲"),
                                    (dn, "v", "#c0392b", "减仓 ▼")):
            if len(sel):
                ax.plot(sel.index, y.reindex(sel.index).to_numpy(), ls="none", marker=mk,
                        ms=5.6, mfc=color, mec="white", mew=0.5, zorder=6, alpha=0.92,
                        label=f"{lab}（{len(sel)} 次）")

        ax.set_ylabel("累计净值", fontsize=7.5, color=BLUE)
        ax.tick_params(axis="y", colors=BLUE, labelsize=7)
        ax.grid(axis="x", ls=":", color="#cccccc", alpha=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if k == 0:
            ax.legend(loc="upper left", fontsize=6.3, framealpha=0.9, handlelength=1.3,
                      labelspacing=0.3)
        ax.set_title(f"{name}（{code}）· 平均仓位 {w.mean():.0%}、当前 {w.iloc[-1]:.0%}"
                     f" · 加 {len(up)} / 减 {len(dn)}", fontsize=8.2, fontweight="bold",
                     loc="left", pad=5)

    # ---- 末格：板块分数均值 ----
    _band_spans(axb, mult_eff, alpha=0.22, half=True)
    axb.plot(bq.index, bq.to_numpy(), color=RED, lw=1.3, zorder=4,
             label=f"板块分数均值（{len(V2.CODES)} 只）")
    axb.axhline(V2.Q_OUT * 100, color=RED, ls="--", lw=1.1, alpha=0.85)
    axb.axhline(V2.Q_HALF * 100, color=AMBER, ls="--", lw=1.1, alpha=0.85)
    axb.text(idx[0], V2.Q_OUT * 100, f" ≥{V2.Q_OUT * 100:.0f} 清仓", va="bottom", ha="left",
             fontsize=7, color=RED)
    axb.text(idx[0], V2.Q_HALF * 100, f" ≥{V2.Q_HALF * 100:.0f} 减半", va="bottom", ha="left",
             fontsize=7, color="#a3761f")
    axb.scatter([bq.index[-1]], [bq.iloc[-1]], s=26, facecolor="white", edgecolor=RED, zorder=6)
    axb.annotate(f"{bq.iloc[-1]:.1f}", (bq.index[-1], bq.iloc[-1]), textcoords="offset points",
                 xytext=(5, 4), color=RED, fontsize=7, fontweight="bold")
    axb.set_ylabel("dev250 分数均值", fontsize=7.5, color=RED)
    axb.tick_params(axis="y", colors=RED, labelsize=7)
    axb.set_ylim(35, 85)
    axb.grid(axis="x", ls=":", color="#cccccc", alpha=0.6)
    axb.set_axisbelow(True)
    for sp in ("top", "right"):
        axb.spines[sp].set_visible(False)
    axb.legend(loc="upper left", fontsize=6.6, framealpha=0.9)
    last_m = float(mult_eff.iloc[-1])
    axb.annotate(f"当前 {bq.iloc[-1]:.1f} → "
                 f"{'清仓' if last_m <= 0.01 else '减半' if last_m < 0.99 else '满仓'}"
                 f"（组合 ×{last_m:.2f}）",
                 xy=(0.985, 0.05), xycoords="axes fraction", ha="right", va="bottom",
                 fontsize=7.2, color="#8a2b20",
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#e0c9c4", lw=0.6))
    axb.set_title("板块分数均值 → 总仓位档位（底色：黄 = 减半、红 = 清仓）",
                  fontsize=8.2, fontweight="bold", loc="left", pad=5)

    bottom = [ax for ax in flat[-ncol:] if ax.get_visible()]
    for ax in bottom:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.tick_params(axis="x", labelsize=7.5)
    for ax in flat:
        if ax.get_visible():
            ax.set_xlim(idx[0], idx[-1])

    fig.suptitle(f"{V2.TITLE} · 各标的净值走势与操作标注"
                 f"    {idx[0]:%Y-%m} ~ {idx[-1]:%Y-%m}（{len(idx)} 月）",
                 x=0.035, ha="left", y=0.975, fontsize=13.5, color="#1b2b3a", fontweight="bold")
    note = (
        "操作口径：每月末算信号、**下月生效**。逐标的权重 = 「dev250 分数最低的 "
        f"{V2.TOP_K} 只等权（各 {100 / V2.TOP_K:.0f}%）」"
        f" × 板块档位（分数均值 ≥{V2.Q_OUT * 100:.0f} 清仓 0、≥{V2.Q_HALF * 100:.0f} 减半 ×0.5），"
        "所以台阶只有 0 / 25% / 50%。\n"
        "▲ = 该标的当月被加仓（被选进 top2 或板块档位恢复）／▼ = 被减仓（被挤出 top2 或板块降档）；"
        "红底 = 板块清仓期（各格共用，减半期不铺底以免糊成条纹，看右轴 25% 台阶即可）。\n"
        "成本单边 0.03%/次；净值与信号同源（基金累计净值，含分红再投）。模拟结果，非投资建议。")
    fig.text(0.035, 0.012, note, fontsize=8.2, color="#5b6b7a", linespacing=1.55, va="bottom")
    fig.subplots_adjust(left=0.055, right=0.945, top=0.925, bottom=0.115)

    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "_v2_ops_all.png")
    fig.savefig(out, facecolor="#fbf8f1")
    plt.close(fig)
    return out


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    full = "--all" in args
    refresh = "--refresh" in args
    basis = args[args.index("--basis") + 1] if "--basis" in args else "nav"
    codes = [args[args.index("--code") + 1]] if "--code" in args else list(V2.CODES)

    navs = pool.load_navs(codes=V2.CODES, refresh=refresh) if basis == "nav" else None

    if "--ops" in args:
        out = plot_ops(navs=navs)
        print(f"[chart] 操作标注总图 -> {os.path.relpath(out, _DIR)}")
        return 0

    n = 0
    for code in codes:
        nav = navs[code].dropna() if navs is not None and code in navs else None
        out = plot(code, nav=nav, full=full, basis=basis)
        n += 1
        print(f"[chart] {code} {V2.NAME.get(code, code):<14s} -> {os.path.relpath(out, _DIR)}")
    print(f"[chart] 共 {n} 张 · 目录 {os.path.relpath(OUT_DIR, _DIR)}")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
