# -*- coding: utf-8 -*-
"""V20：全部标的「恒持基准 vs V20 策略」趋势线对比图（一张图，三类小多图）。

- 每格一只标的，净值各自起点归 1；**灰线** = 恒持基准（`nav/nav[0]`，零费，与
  `backtest.py` 的「vs 买入持有」同口径），**青线** = V20 策略（含单边 0.1% 成本、
  空仓 1.40% 货基计息，逐标的 ER 两档见 `vol_layer.TV_BY_LEG`）；
- 按 `rule.CAT_ORDER` 分三类排列（一：宽基/另类 13；二：全球/QDII 8；三：A 股行业主题 31），
  左侧彩色边条区分类别，标题标出年化 / 回撤 / Δ夏普，`*` = 有 `TV_BY_LEG` 逐标的覆盖；
- 全部 52 只 × 4 档（买入持有 / V20 默认 / 周末定仓 / 月末定仓）的完整数字见 `backtest/_v20_vol_layer_bt.md`；本图只画默认档。

产物（本目录）：`_v20_all_compare.png`。
用法：python strategies/tech_indicators/v20_vol_layer/research/plot/_plot_all_compare.py
机械规则输出，非投资建议。
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V20 = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _V20)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import vol_layer as vl  # noqa: E402

OUT = os.path.join(_HERE, "_v20_all_compare.png")
C_STRAT, C_HOLD = "#0f766e", "#94a3b8"
CAT_MARK = {"宽基/另类": "一", "全球/QDII": "二", "A股行业": "三"}
CAT_COLOR = {"宽基/另类": "#2563eb", "全球/QDII": "#d97706", "A股行业": "#0f766e"}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    legs = []
    for cat in vl.rule.CAT_ORDER:
        legs += [l for l in vl.rule.LEG_ORDER if vl.rule.LEGS[l].get("cat") == cat]
    assert len(legs) == len(vl.POOL), "分类排序遗漏标的"

    data = {}
    for leg in legs:
        nav, st, _dec = vl.build(leg)
        nv = vl.run_leg(st, nav, cost=vl.COST)
        nv, bh = nv / nv.iloc[0], nav / nav.iloc[0]
        p1, p2 = vl.perf(nv), vl.perf(bh)
        data[leg] = (nv, bh, p1, p2, p1["sharpe"] - p2["sharpe"])

    ncol = 4
    nrow = int(np.ceil(len(legs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 2.65 * nrow + 1.5))
    axes = np.atleast_1d(axes).ravel()

    for ax, leg in zip(axes, legs):
        nv, bh, p1, p2, dsh = data[leg]
        cfg = vl.rule.LEGS[leg]
        cat = cfg.get("cat", "")
        col = CAT_COLOR.get(cat, "#64748b")
        ax.plot(bh.index, bh.to_numpy(), color=C_HOLD, lw=1.05)
        ax.plot(nv.index, nv.to_numpy(), color=C_STRAT, lw=1.45)
        ax.axhline(1.0, color="#cbd5e1", lw=0.6, ls=":")
        mark = CAT_MARK.get(cat, "")
        cov = "*" if leg in vl.TV_BY_LEG else ""
        ax.set_title(f"[{mark}] {cfg['name']}（{leg}）{cov}\n"
                     f"V20 {p1['ann']:+.1%}/回撤{p1['mdd']:.0%} · "
                     f"恒持 {p2['ann']:+.1%}/回撤{p2['mdd']:.0%} · Δ夏普 {dsh:+.2f}",
                     fontsize=7.4, loc="left", color="#1b2b3a", pad=2.5)
        ax.set_ylim(bottom=0)
        ax.grid(ls="--", lw=0.4, alpha=0.3)
        ax.tick_params(labelsize=6.4, length=2, pad=1)
        span_y = (nv.index[-1] - nv.index[0]).days / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(
            base=5 if span_y > 12 else (3 if span_y > 6 else 2)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(nv.index[0], nv.index[-1])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(col)
        ax.spines["left"].set_linewidth(1.8)
    for a in axes[len(legs):]:
        a.axis("off")

    first = min(data[l][0].index[0] for l in legs)
    last = max(data[l][0].index[-1] for l in legs)
    counts = {c: sum(1 for l in legs if vl.rule.LEGS[l].get("cat") == c)
              for c in vl.rule.CAT_ORDER}
    cat_txt = " · ".join(
        f"[{CAT_MARK[c]}] {vl.rule.CAT_TITLE[c]} {counts[c]} 只"
        for c in vl.rule.CAT_ORDER)
    fig.suptitle(f"V20 ER 自适应波动层 · 全部 {len(legs)} 只标的趋势线对比"
                 f"（{first.date()} ~ {last.date()} · 各腿起点归 1）",
                 x=0.012, ha="left", y=0.992, fontsize=14, color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.972, cat_txt, fontsize=9.2, color="#334155")
    fig.legend(handles=[Line2D([0], [0], color=C_HOLD, lw=1.4, label="恒持基准（零费）"),
                        Line2D([0], [0], color=C_STRAT, lw=1.8, label="V20 策略")],
               loc="upper right", bbox_to_anchor=(0.99, 0.978), ncol=2,
               fontsize=8.6, frameon=False)
    fig.text(0.012, 0.955,
             f"灰线 = 恒持基准（零费） · 青线 = V20 策略（单边 {vl.COST:.1%}，空仓 {vl.CASH_ANNUAL:.2%} 货基）"
             f" · 标题 * = 有 TV_BY_LEG 逐标的覆盖（{len(vl.TV_BY_LEG)}/{len(legs)} 只）"
             f" · ER ≥ {vl.ER_HI:.2f} / ≤ {vl.ER_LO:.2f} 滞回 · 幅度死区 {vl.DEAD:.0%} + {vl.DEAD_DAYS} 日 · T+1 成交",
             fontsize=8.2, color="#475569")
    fig.text(0.012, 0.012,
             "样本起点按各标的自身最长可用历史（行业 ETF 普遍晚于宽基，英/德/日指数约 4 年）；"
             "跨标的绝对值不可直接比。完整逐标的数字见 backtest/_v20_vol_layer_bt.md。"
             "机械规则输出，非投资建议。",
             fontsize=7.6, color="#64748b")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.935, bottom=0.035,
                        hspace=0.58, wspace=0.20)
    fig.savefig(OUT, dpi=130, facecolor="white")
    plt.close(fig)
    print("图:", OUT)
    print(f"{len(legs)} 只标的 · 覆盖 {len(vl.TV_BY_LEG)} 只 · "
          f"V20 夏普胜出 {sum(1 for l in legs if data[l][4] >= 0)}/{len(legs)}")


if __name__ == "__main__":
    main()
