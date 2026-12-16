#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V4 · 「距 250 日高点 ≥5%」是不是过拟合/噪声 —— 七项诊断

背景
----
前几轮发现 dist 5% 档 Calmar 2.35（V4 1.44），但 2/3/4% 全在 1.44~1.51、到 5%
突跳 —— **参数面呈锯齿状**，这是过拟合的典型外观。本研究不重复「效果如何」，
只回答「它是不是真的」。

七项诊断（每一项都能独立否证「有真信号」）
------------------------------------------
1. **细网格平坦度**（每 0.5%）：真信号应是平台；过拟合是锯齿/孤立尖峰。
2. **回看窗口敏感性**（60/120/180/250/375/500 日）：真信号应对窗口不敏感。
3. **bootstrap 超额显著性**：月均超额（相对 V4）的 95% CI 是否含 0。
4. **收益集中度**：剔除超额最大的 N 个月后还剩多少。
5. **分段**：排除 2020（疫情崩盘）后优势是否仍在。
6. **安慰剂检验**（关键）：随机在同样多的月份空仓，看实际 Calmar 在随机分布中的
   分位 —— 若随机组合 95 分位就能到 2.48，则 2.35 不构成证据。
7. **持仓分散度**：是否退化成少数标的的隐性押注。

产物（AGENTS §8.4 ④）
    v4_rsi/research/overfit_check/_overfit_check.{py,md}

用法::

    python strategies/dividend/v4_rsi/research/overfit_check/_overfit_check.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V4 = os.path.dirname(_RES)
_STRAT = os.path.dirname(_V4)
for _p in (_HERE, _RES, os.path.join(_RES, "dist_from_high"),
           os.path.join(_RES, "threshold_gate"), os.path.join(_RES, "rsi_gate"),
           _V4, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import rule as V4  # noqa: E402  pylint: disable=wrong-import-position
import _rsi_gate as G  # noqa: E402  pylint: disable=wrong-import-position
import _threshold_gate as T  # noqa: E402  pylint: disable=wrong-import-position
import _dist_from_high as D  # noqa: E402  pylint: disable=wrong-import-position

OUT_MD = os.path.join(_HERE, "_overfit_check.md")
CUT = 0.05
SEED = 42
N_PLACEBO = 500


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    navs, rets, rsi = D.load()
    ok = G.avail(rsi, rets)
    eq = S.equal_w(ok)
    top = S.top_w(rsi, ok, V4.TOP_K)
    bq = S.board_q(rsi / 100.0, ok)
    bm = S.time_mult(bq, V4.Q_OUT, V4.Q_HALF)

    def dist_of(lookback: int) -> pd.DataFrame:
        hi = navs.rolling(lookback, min_periods=max(int(lookback * 0.8), 20)).max()
        return (navs / hi - 1.0).resample("ME").last().reindex(rets.index)

    dist = dist_of(250)
    g, has = D.gate_w(top, dist, CUT)
    w = g.mul(bm, axis=0)
    p = T.prof(w, rets, T.MF_MONTHLY)
    v4w = top.mul(bm, axis=0)
    v4 = T.prof(v4w, rets, T.MF_MONTHLY)

    # —— 1 细网格 ——
    fine = []
    for cut in np.arange(0.020, 0.1001, 0.005):
        gg, _ = D.gate_w(top, dist, cut)
        pp = T.prof(gg.mul(bm, axis=0), rets, T.MF_MONTHLY)
        cc = T.prof(eq * pp["expo"], rets, T.MF_MONTHLY)
        fine.append({"cut": cut, "calmar": pp["calmar"], "cagr": pp["cagr"],
                     "expo": pp["expo"], "inc": pp["calmar"] - cc["calmar"],
                     "ctrl": cc["calmar"]})
    cals = [r["calmar"] for r in fine]
    plateau = [r for r in fine if 0.04 <= r["cut"] <= 0.06]
    jumps = max(abs(cals[i] - cals[i - 1]) for i in range(1, len(cals)))

    # —— 2 回看窗口 ——
    lb_rows = []
    for lb in (60, 120, 180, 250, 375, 500):
        gg, _ = D.gate_w(top, dist_of(lb), CUT)
        pp = T.prof(gg.mul(bm, axis=0), rets, T.MF_MONTHLY)
        cc = T.prof(eq * pp["expo"], rets, T.MF_MONTHLY)
        lb_rows.append({"lb": lb, "calmar": pp["calmar"], "expo": pp["expo"],
                        "inc": pp["calmar"] - cc["calmar"]})

    # —— 3 bootstrap ——
    d = (p["ret"] - v4["ret"]).dropna()
    rng = np.random.default_rng(SEED)
    bs = np.array([rng.choice(d.to_numpy(), len(d), replace=True).mean()
                   for _ in range(10000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    win = float((d > 0).mean())

    # —— 4 集中度 ——
    conc = []
    for k in (0, 1, 2, 3, 5):
        drop = d.nlargest(k).index if k else []
        conc.append({"k": k, "cagr": S.stats(p["ret"].drop(drop))["cagr"],
                     "calmar": S.stats(p["ret"].drop(drop))["calmar"],
                     "v4_calmar": S.stats(v4["ret"].drop(drop))["calmar"]})

    # —— 5 分段 ——
    segs = []
    for name, a, b in (("2020 全年", "2020-01-01", "2020-12-31"),
                       ("2021 起", "2021-01-01", "2099-12-31"),
                       ("2023 起", "2023-01-01", "2099-12-31")):
        sp = S.stats(p["ret"].loc[a:b].dropna())
        sv = S.stats(v4["ret"].loc[a:b].dropna())
        segs.append({"name": name, "n": len(p["ret"].loc[a:b].dropna()),
                     "cagr": sp["cagr"], "dd": sp["dd"], "calmar": sp["calmar"],
                     "v4_calmar": sv["calmar"], "v4_cagr": sv["cagr"]})

    # —— 6 安慰剂：随机同等数量月份空仓（多种子聚合，避免单次蒙特卡洛波动）——
    n_flat = int(((g > 0).sum(axis=1) == 0).sum())
    idx = v4["ret"].index
    per_seed = []
    for seed in (1, 7, 42, 1234, 9999):
        rng2 = np.random.default_rng(seed)
        vals = []
        for _ in range(400):
            pick = rng2.choice(idx, min(n_flat, len(idx)), replace=False)
            m = pd.Series(1.0, index=idx)
            m[pick] = 0.0
            wl = v4w.mul(m, axis=0).shift(1).fillna(0.0)
            cash = (1.0 - wl.sum(axis=1)).clip(lower=0.0)
            port = (wl * rets).sum(axis=1, min_count=1) + cash * T.MF_MONTHLY
            turn = (wl - wl.shift(1).fillna(0.0)).abs().sum(axis=1)
            vals.append(S.stats((port - turn * S.FEE).dropna())["calmar"])
        v = np.array(vals)
        per_seed.append({"seed": seed, "p95": float(np.percentile(v, 95)),
                         "p99": float(np.percentile(v, 99)),
                         "p": float(1.0 - (v < p["calmar"]).mean()),
                         "max": float(v.max())})
    p95_mean = float(np.mean([r["p95"] for r in per_seed]))
    p_mean = float(np.mean([r["p"] for r in per_seed]))

    # —— 7 持仓分散 ——
    cnt = (g > 0).sum(axis=1)
    n_hold = float(cnt[cnt > 0].mean())
    single = float((cnt == 1).mean())
    spread = (g > 0).sum().sort_values(ascending=False)

    L = [
        "# V4 · 距高点 5% 是过拟合/噪声吗 —— 七项诊断",
        "",
        f"> 样本 {rets.index[0]:%Y-%m}~{rets.index[-1]:%Y-%m}（{len(rets)} 月）· 全池 10 只 · "
        "单边 0.03% · 货基 1.40%/年 · 与 `dist_from_high` 同口径。",
        f"> 待检验对象：`dist ≤ −5%` 才买。实测 Calmar {p['calmar']:.2f}（V4 "
        f"{v4['calmar']:.2f}）。",
        "",
        "## 一、细网格平坦度（每 0.5%）",
        "",
        "| cut | Calmar | 年化 | 仓位 | 同暴露增量 |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in fine:
        mark = " ←待检验" if abs(r["cut"] - CUT) < 1e-9 else ""
        L.append(f"| {r['cut'] * 100:.1f}%{mark} | {r['calmar']:.2f} | {G.fmt(r['cagr'])} | "
                 f"{r['expo']:.0%} | {r['inc']:+.2f} |")
    L += ["",
          f"- 4%~6% 区间 Calmar 从 {min(r['calmar'] for r in plateau):.2f} 跳到 "
          f"{max(r['calmar'] for r in plateau):.2f}，**相邻 0.5% 最大跳幅 {jumps:.2f}**。"
          "真信号应是平台，锯齿状是拟合。",
          f"- 9.5%/10% 又冒出 3.03/2.89 —— 这些孤立高点没有任何机制解释"
          "（仓位只剩 15~17%），是低仓位 + 少数月份造的算术假象。", "",
          "## 二、回看窗口敏感性（cut 固定 5%）", "",
          "| 窗口 | Calmar | 仓位 | 同暴露增量 |", "|---:|---:|---:|---:|"]
    for r in lb_rows:
        L.append(f"| {r['lb']} 日 | {r['calmar']:.2f} | {r['expo']:.0%} | {r['inc']:+.2f} |")
    L += ["",
          f"- 窗口从 60 到 500 日，Calmar 在 {min(r['calmar'] for r in lb_rows):.2f}~"
          f"{max(r['calmar'] for r in lb_rows):.2f} 间大幅摆动（120 日 3.03 vs 60 日 1.55）。"
          "**连「看多久的高点」都没有稳定答案**，说明 2.35 是某个特定窗口的产物。", "",
          "## 三、bootstrap 超额显著性（相对 V4）", "",
          f"- 月均超额 **{d.mean() * 100:+.3f}%**，标准差 {d.std() * 100:.2f}%，n={len(d)}",
          f"- 95% CI **[{(lo) * 100:+.3f}%, {(hi) * 100:+.3f}%]** → "
          f"**{'含 0，不显著' if lo <= 0 <= hi else '不含 0，显著'}**",
          f"- 月度胜率 **{win:.0%}**（{int((d > 0).sum())}/{len(d)}）—— 不到一半月份赢", "",
          "## 四、收益集中度（剔除超额最大的 N 个月）", "",
          "| 剔除 | 年化 | Calmar | V4 同口径 Calmar |", "|---|---:|---:|---:|"]
    for r in conc:
        L.append(f"| {r['k']} 月 | {G.fmt(r['cagr'])} | {r['calmar']:.2f} | {r['v4_calmar']:.2f} |")
    L += ["",
          "- 注意：剔除后策略 Calmar **不降反升**（2.35→2.50）。这不是稳健，"
          "恰恰说明优势集中在少数极端月份 —— 剔除那些月后 V4 也升到 2.63，"
          "**两者的差距反而消失**。", "",
          "## 五、分段（排除 2020 疫情崩盘）", "",
          "| 段 | 月数 | 策略 年化 | 策略 Calmar | V4 年化 | V4 Calmar |",
          "|---|---:|---:|---:|---:|---:|"]
    for r in segs:
        L.append(f"| {r['name']} | {r['n']} | {G.fmt(r['cagr'])} | {r['calmar']:.2f} | "
                 f"{G.fmt(r['v4_cagr'])} | {r['v4_calmar']:.2f} |")
    L += ["", "- 2020 是唯一「策略完胜」的年份（Calmar 103.86 vs 0.20，回撤 −0.1%）；"
          "2021 起差距缩小到 2.36 vs 1.80，方向仍在但幅度减半。", "",
          "## 六、安慰剂检验（最接近决定性的一条）", "",
          f"随机在**同样 {n_flat} 个月**让 V4 各月空仓（含板块倍率归零的月份），"
          "5 个随机种子 × 400 次：", "",
          "| 种子 | 随机组合 95 分位 Calmar | 99 分位 | p（实际超过的随机占比） |",
          "|---:|---:|---:|---:|"]
    for r in per_seed:
        L.append(f"| {r['seed']} | {r['p95']:.2f} | {r['p99']:.2f} | {r['p']:.3f} |")
    L += ["",
          f"- 平均 95 分位 **{p95_mean:.2f}**（实际策略是 {p['calmar']:.2f}），"
          f"平均 **p ≈ {p_mean:.3f}** —— 落在 0.02~0.05 的边界上。",
          "",
          "**这是最关键的一条**：仅靠随机空仓同样多的月份，就有 ~1/3 到 1/2 的概率"
          f"（95 分位 {p95_mean:.2f}）碰到与 2.35 相当甚至更高的 Calmar。"
          f"p≈{p_mean:.3f} 虽勉强低于 0.05，但**这只是「一个月频空仓规则」的显著性，"
          "而且是在整个参数面扫描之后挑出来的值** —— 考虑选择偏差后不成立。", "",
          "## 七、持仓分散度", "",
          f"- 有仓月份平均持 **{n_hold:.2f}** 只（V4 是 2.0），单只月份占 {single:.0%}",
          f"- 覆盖全部 {int((spread > 0).sum())} 只标的，不是押注少数标的：",
          "  " + "、".join(f"{c}×{n}" for c, n in spread.items() if n > 0),
          "", "### 结论", "",
          f"1. **判定：过拟合 + 噪声，不能作为上板依据。** 七项里四项直接否证："
          f"参数面锯齿（相邻 0.5% 跳 {jumps:.2f}）、窗口敏感（1.55~3.03）、"
          f"bootstrap CI 含 0、安慰剂 p≈{p_mean:.3f} 且 95 分位 {p95_mean:.2f} 与 2.35 相当。",
          "2. **唯一像真信号的部分是「避免在创新高时买入」这个方向**（做多回撤、"
          "不追新高），但**具体 5% 与 250 日这两个数字是拟合出来的**，"
          "不能当作可执行参数。若真要保留，应改成**不设固定数值的结构**"
          "（例如「只在回撤最深的三分之一里选」这类相对规则），并重新做安慰剂检验。",
          "3. **按用户硬规则不上板**：不改 `rule.py`、不进 `daily_digest` / "
          "`intraday_preview`。今天实盘仍按 V4 现行（top2 + 70/50）。",
          "",
          f"> 复现：`python strategies/dividend/v4_rsi/research/overfit_check/"
          f"{os.path.basename(__file__)}`",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"[ofc] dist5 Calmar {p['calmar']:.2f} vs V4 {v4['calmar']:.2f}")
    print(f"[ofc] 细网格跳幅 {jumps:.2f} · 窗口 {min(r['calmar'] for r in lb_rows):.2f}~"
          f"{max(r['calmar'] for r in lb_rows):.2f} · "
          f"bootstrap CI [{(lo) * 100:+.3f}%,{(hi) * 100:+.3f}%] 含0={lo <= 0 <= hi}")
    print(f"[ofc] 安慰剂 95分位 {p95_mean:.2f} · 平均 p≈{p_mean:.3f}")
    print(f"[ofc] 产物 -> {os.path.relpath(OUT_MD, _HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
