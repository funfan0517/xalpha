# -*- coding: utf-8 -*-
"""波动资产 · V22 · 七腿净值图（默认档 vs 买入持有）。

每个腿两张：全样本 + 近 3 年；上图净值、下图 0/1 仓位带。
产物：`research/plot/_v22_mk_<leg>.png` / `_v22_mk_<leg>_3y.png`
运行：`python strategies/vol_legs/v22_macd_kdj/research/plot/_plot_mk.py [--legs a500,hs300]`
"""
import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))     # research/plot
_V22 = os.path.dirname(os.path.dirname(_HERE))         # v22_macd_kdj
sys.path.insert(0, _V22)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import macd_kdj as mk  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_leg(leg, years=None):
    px, st, dec = mk.build(leg, vol_on=False)   # 研究图看原始 0/1 信号，不叠波动层
    if years:
        cut = px.index[-1] - pd.DateOffset(years=years)
        px, st = px.loc[cut:], st.loc[cut:]
    nv = mk.run_leg(px, st)
    bh = px / px.iloc[0]
    m, mb = mk.perf(nv), mk.perf(bh)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                   gridspec_kw={"height_ratios": [3.2, 1]})
    ax1.plot(nv.index, nv.to_numpy(), color="#0a7", lw=1.5,
             label=f"V22 默认（年化 {m['ann']:+.2%} / 回撤 {m['mdd']:+.2%} / 夏普 {m['sharpe']:.2f}）")
    ax1.plot(bh.index, bh.to_numpy(), color="#999", lw=1.2, ls="--",
             label=f"买入持有（{mb['ann']:+.2%} / {mb['mdd']:+.2%} / {mb['sharpe']:.2f}）")
    ax1.set_yscale("log")
    ax1.set_ylabel("净值（对数轴）")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.set_title(f"{mk.rule.LEGS[leg]['name']} · 信号={mk.rule.LEGS[leg]['idx']} · "
                  f"{'近 %d 年' % years if years else '全样本'}"
                  f"（{px.index[0].date()} ~ {px.index[-1].date()}）", fontsize=11)

    ax2.fill_between(st.index, 0, st.to_numpy(), step="post", color="#0a7", alpha=0.35)
    ax2.set_ylim(-0.1, 1.1)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(["空仓", "满仓"])
    ax2.grid(alpha=0.3)
    ax2.set_ylabel("仓位")
    for d in dec:
        ax1.axvline(d["date"], color="#e33" if d["kind"] == "sell" else "#28a",
                    lw=0.6, alpha=0.45)
    fig.tight_layout()
    suffix = f"_{years}y" if years else ""
    out = os.path.join(_HERE, f"_v22_mk_{leg}{suffix}.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print("图:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", default="", help="逗号分隔的腿代码，默认七腿全跑")
    args = ap.parse_args()
    legs = [x.strip() for x in args.legs.split(",") if x.strip()] or list(mk.POOL)
    for leg in legs:
        if leg not in mk.rule.LEGS:
            raise SystemExit(f"未知腿: {leg}（可选 {', '.join(mk.POOL)}）")
        plot_leg(leg)
        plot_leg(leg, years=3)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
