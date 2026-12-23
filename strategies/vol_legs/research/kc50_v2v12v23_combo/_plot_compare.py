# -*- coding: utf-8 -*-
"""科创50 策略对比图（参考 combo_v10_v12/_curves_ndx.png 风格）。

对比五条同尺净值曲线：
- 开层v2 / 开层v12 / 开层v23：开层口径单策略（`evaluate_leg(layer_on=True)["use"][k]`）；
- Eq_v2v12v23_TV15：关层 v2/v12/v23 等权均值 × TV15% 波动率上限（即
  kc50_v2v12v23_combo 专题关层采纳项 E3_ABC+CAP_A_TV15，板块2 主策略）；
- Eq_v2v12_TV15：关层 v2/v12 等权均值 × TV15% 波动率上限；
另叠加买入持有基准作对照。同尺 = 7 日 FIFO 锁仓 + 10pp 幅度阈值 + 300 根预热
+ 空仓 1.40% 货基计息，起点归 1。

产物（相对脚本自身）：`charts/_curves_kc50_compare.png`。
用法：python strategies/vol_legs/research/kc50_v2v12v23_combo/_plot_compare.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_LR = os.path.join(_RES, "leg_rank_v2")
_VL = os.path.dirname(_RES)
for _p in (_LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo as C  # noqa: E402
import _leg_rank_v2 as LR  # noqa: E402

CHART_DIR = os.path.join(_HERE, "charts")
OUT_PNG = os.path.join(CHART_DIR, "_curves_kc50_compare.png")


def _eq_cap(ctx_off, names, tv):
    """关层成分等权均值 × TV 波动率上限系数 -> 过 step + 7 日锁仓的同尺执行序列。"""
    full, tf = ctx_off["full"], ctx_off["target_full"]
    base = sum(tf[k] for k in names) / float(len(names))
    cap = LR.vol_cap_coeff(full, tv).reindex(full.index).fillna(1.0)
    tgt = (base * cap).clip(0.0, 1.0)
    return C.lock(C.step(tgt), full).reindex(ctx_off["px"].index)


def build():
    plt = C._plt()

    eng = C.Engines()
    ron, roff = [], []
    ctx_on = LR.evaluate_leg("kc50", eng, ron, True)
    ctx_off = LR.evaluate_leg("kc50", eng, roff, False)
    px = ctx_on["px"]

    curves = {
        "买入持有基准": ctx_on["use"]["bh"],
        "开层v2": ctx_on["use"]["v2"],
        "开层v12": ctx_on["use"]["v12"],
        "开层v23": ctx_on["use"]["v23"],
        "Eq_v2v12v23_TV15": _eq_cap(ctx_off, ("v2", "v12", "v23"), 0.15),
        "Eq_v2v12_TV15": _eq_cap(ctx_off, ("v2", "v12"), 0.15),
    }
    colors = ["#8a8a8a", "#2b7bba", "#d98c00", "#1f7a5a", "#c0392b", "#7b52ab"]
    styles = ["--", "-", "-", "-", "-", "-"]
    lws = [1.2, 1.4, 1.4, 1.4, 1.9, 1.4]

    fig, ax = plt.subplots(figsize=(12, 6.4))
    for i, (name, h) in enumerate(curves.items()):
        nav = C.nav_series(h, px)
        nav = (nav / nav.iloc[0]).clip(lower=1e-6)
        ax.plot(nav.index, nav.values, lw=lws[i], color=colors[i],
                ls=styles[i], label=name, alpha=0.95)
    last = {n: float(pd.Series(h).reindex(px.index).ffill().fillna(0.0).iloc[-1])
            for n, h in curves.items()}
    labels = [f"{n}（今日 {last[n]:.0%}）" for n in curves]
    ax.legend(labels, loc="upper left", fontsize=9, frameon=True)
    cut = str(px.index[-1].date())
    ax.set_title(f"科创50（{C.CODES['kc50']}）策略对比 · 五策略同尺走势 · 数据截止 {cut}")
    ax.set_ylabel("净值（起点归 1）")
    ax.grid(alpha=0.25)
    ax.text(0.01, 0.02,
            "7 日 FIFO 锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基；起点归 1；模拟结果非投资建议。"
            "开层v2/v12/v23 为开层口径；Eq_v2v12v23_TV15 / Eq_v2v12_TV15 为关层等权均值 × TV15%。",
            transform=ax.transAxes, fontsize=8, color="#555555")
    fig.autofmt_xdate()
    fig.tight_layout()
    os.makedirs(CHART_DIR, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"[kc50_compare] -> {OUT_PNG}")
    return OUT_PNG


if __name__ == "__main__":
    build()
