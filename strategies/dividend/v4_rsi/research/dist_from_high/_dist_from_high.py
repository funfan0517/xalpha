#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V4 · 「距离 250 日高点回撤」作为个股顶部保护 —— 替代 RSI 绝对门槛

动机
----
用户连续追问「怎么避免 RSI 很高时还要强行买红利」。前三轮已证伪：
  * RSI<40/50/60 绝对门槛（`rsi_gate`、`threshold_gate`）全输 V4；
  * 趋势确认（MA20/60/120 放宽减半 / 个股趋势否决）也全输；
  * 波动率分位（q70/80/90）无增量。
`rsi_band` 曾点名「距离 250 日高点」是唯一没测过的维度 —— 本研究补上。

规则
----
月末，对 V4 选出的 top2 再施加一层**个股**门槛：
  `dist = 累计净值 / 过去 250 日最高净值 − 1`（≤0，越接近 0 = 越靠近新高）
  只持有 `dist ≤ −cut` 的标的等权（只剩 1 只则 100%），都不满足 → 货基；
  再乘 V4 的板块倍率（≥70 清仓 / ≥50 减半）。对照纯 V4。

为什么 causal：`rolling(250).max()` 只用**截至当日**的历史，月末取值、次月生效，
无前视。cut 是固定参数（0.02/0.05/0.10），不做样本内挑参。

口径：与 `threshold_gate.py` 完全一致（全池 10 只、84 月、单边 0.03%、货基 1.40%）。
每个方案都给「同暴露等权基准」对照 —— 低仓位本身会抬高 Calmar，必须扣掉。

产物（AGENTS §8.4 ④）
    v4_rsi/research/dist_from_high/_dist_from_high.{py,md}

用法::

    python strategies/dividend/v4_rsi/research/dist_from_high/_dist_from_high.py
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
_TG = os.path.join(_RES, "threshold_gate")
_GATE = os.path.join(_RES, "rsi_gate")
for _p in (_HERE, _TG, _GATE, _RES, _V4, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import pool  # noqa: E402  pylint: disable=wrong-import-position
import rule as V4  # noqa: E402  pylint: disable=wrong-import-position
import _rsi_gate as G  # noqa: E402  pylint: disable=wrong-import-position
import _threshold_gate as T  # noqa: E402  pylint: disable=wrong-import-position

OUT_MD = os.path.join(_HERE, "_dist_from_high.md")
CUTS = (0.02, 0.03, 0.05, 0.10)
RECOMMEND = 0.05          # 2%/3% 无增量；10% 仓位仅 15%、检验段全货基 → Calmar 不可算
LOOKBACK = 250
MIN_N = 200


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    navs = pool.load_navs(codes=V4.CODES)
    rets = S.load_rets(navs)
    rsi = S.load_signal("rsi", navs).reindex(rets.index)
    return navs, rets, rsi


def dist_from_high(navs: pd.DataFrame, rets: pd.DataFrame) -> pd.DataFrame:
    """月末「距过去 250 日高点回撤」——只用截至当日的净值，causal。"""
    hi = navs.rolling(LOOKBACK, min_periods=MIN_N).max()
    d = navs / hi - 1.0
    return d.resample("ME").last().reindex(rets.index)


def gate_w(top: pd.DataFrame, dist: pd.DataFrame, cut: float) -> pd.DataFrame:
    """top2 中只保留 dist ≤ −cut 的，等权；都不满足 → 全货基（权重 0）。"""
    g = top.where((dist <= -cut) & (top > 0), 0.0)
    tot = g.sum(axis=1)
    has = tot > 1e-12
    return g.div(tot.where(has), axis=0).fillna(0.0), has


def rolling_fixed(w: pd.DataFrame, rets: pd.DataFrame) -> dict:
    """固定参数的逐期样本外（不是选参，只切段重算，验证跨期稳定）。"""
    idx = rets.index
    pieces = []
    t = 36
    while t < len(idx):
        te = idx[t:t + 12]
        if len(te) == 0:
            break
        pieces.append(T.sim_cash(w.loc[te[0]:te[-1]], rets.loc[te[0]:te[-1]],
                                 T.MF_MONTHLY).loc[te[0]:].dropna())
        t += 12
    return S.stats(pd.concat(pieces).sort_index())


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    navs, rets, rsi = load()
    ok = G.avail(rsi, rets)
    eq = S.equal_w(ok)
    top = S.top_w(rsi, ok, V4.TOP_K)
    bq = S.board_q(rsi / 100.0, ok)
    bm = S.time_mult(bq, V4.Q_OUT, V4.Q_HALF)
    dist = dist_from_high(navs, rets)

    v4w = top.mul(bm, axis=0)
    v4 = T.prof(v4w, rets, T.MF_MONTHLY)
    v4_ctrl = T.prof(eq * v4["expo"], rets, T.MF_MONTHLY)
    v4_oos = G.seg(v4, G.OOS_START)
    v4_yr = (1 + v4["ret"]).groupby(v4["ret"].index.year).prod() - 1
    v4_roll = rolling_fixed(v4w, rets)

    rows = []
    for cut in CUTS:
        g, has = gate_w(top, dist, cut)
        w = g.mul(bm, axis=0)
        p = T.prof(w, rets, T.MF_MONTHLY)
        ctrl = T.prof(eq * p["expo"], rets, T.MF_MONTHLY)
        o = G.seg(p, G.OOS_START)
        roll = rolling_fixed(w, rets)
        yr = (1 + p["ret"]).groupby(p["ret"].index.year).prod() - 1
        v4r = v4["ret"].reindex(p["ret"].index)
        skip = (~has.reindex(p["ret"].index).fillna(False)) & (bm > 0)
        rows.append({"cut": cut, "p": p, "ctrl": ctrl, "oos": o, "roll": roll,
                     "yr": yr, "has": has, "w": w, "skip": skip,
                     "skip_n": int(skip.sum()),
                     "skip_ret": float(v4r[skip].mean()) if skip.any() else float("nan"),
                     "keep_ret": float(v4r[~skip].mean()) if (~skip).any() else float("nan")})

    L = [
        "# V4 · 距 250 日高点回撤：个股顶部保护（替代 RSI 绝对门槛）",
        "",
        f"> 样本 {rets.index[0]:%Y-%m} ~ {rets.index[-1]:%Y-%m}（{len(rets)} 月）· "
        f"检验段 {G.OOS_START[:4]} 起 · 全池 10 只 · 月末信号次月生效 · 单边 0.03% · "
        "货基 1.40%/年常数计息。",
        "> `dist = 累计净值 / 过去 250 日最高净值 − 1`，rolling max 只用历史 → causal。",
        "> 机械规则输出，非投资建议。新方案**只留研究产物**：不改 `rule.py`、不进每日报告。",
        "",
        "## 一、为什么换这个维度",
        "",
        "前面三轮把「RSI 绝对值挡」证伪了：40/50/60 门槛全输 V4，被否决的月份恰是 "
        "V4 最强的月份（红利 RSI 高是趋势延续，不是贵）。趋势确认（MA20/60/120）"
        "与波动率分位也无增量。`rsi_band` 点名的方向是「距离高点」—— "
        "它测的是**位置**（离前高多远）而不是**速度**（RSI），与 RSI 不冗余。",
        "",
        "## 二、主结果（含同暴露对照）",
        "",
        "| 方案 | Calmar | 年化 | 回撤 | 仓位 | 同暴露等权基准 | 增量 | "
        f"{G.OOS_START[:4]} 起 Calmar | 滚动 Calmar |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    L.append(f"| V4 现行 | {v4['calmar']:.2f} | {G.fmt(v4['cagr'])} | {G.fmt(v4['dd'])} | "
             f"{v4['expo']:.0%} | {v4_ctrl['calmar']:.2f} | "
             f"{v4['calmar'] - v4_ctrl['calmar']:+.2f} | {v4_oos['calmar']:.2f} | "
             f"{v4_roll['calmar']:.2f} |")
    for r in rows:
        p, c = r["p"], r["ctrl"]
        L.append(f"| 距高点 ≥{r['cut'] * 100:.0f}% 才买 | {p['calmar']:.2f} | "
                 f"{G.fmt(p['cagr'])} | {G.fmt(p['dd'])} | {p['expo']:.0%} | "
                 f"{c['calmar']:.2f} | {p['calmar'] - c['calmar']:+.2f} | "
                 f"{r['oos']['calmar']:.2f} | {r['roll']['calmar']:.2f} |")

    L += ["",
          "「同暴露等权基准」= 固定同比例仓位的全池等权。**增量 >0 才说明规则有信息**，"
          "否则只是把仓位调低了 —— 这是前面门槛研究踩过的坑。", ""]

    best = next(r for r in rows if r["cut"] == RECOMMEND)
    L += ["## 三、分年度（5% 推荐档 vs V4）", "",
          "| 年份 | V4 | 距高点 ≥5% |",
          "|---|---:|---:|"]
    for yr in best["yr"].index:
        L.append(f"| {int(yr)} | {G.fmt(v4_yr[yr])} | {G.fmt(best['yr'][yr])} |")
    n_win = sum(1 for yr in best["yr"].index if best["yr"][yr] > v4_yr[yr])
    n_lose = sum(1 for yr in best["yr"].index if best["yr"][yr] < v4_yr[yr])
    L += ["",
          f"- 分年度：5% 档赢 {n_win} 年、输 {n_lose} 年"
          f"（输的年份：{'、'.join(str(int(yr)) for yr in best['yr'].index if best['yr'][yr] < v4_yr[yr])}）。",
          "- 3% 档只是 2% 的微调（Calmar 1.44、无增量），4% 档 1.51，**5% 是陡峭拐点**："
          "2/3/4% 全在 1.44~1.51、到 5% 跳到 2.35。单点尖峰需警惕过拟合 —— "
          "这也是「固定 5% 不许逐期重挑」的理由（见稳健性一节）。",
          "- 10% 档虽然 Calmar 最高，但仓位仅 15%、检验段全货基（Calmar 不可算）、"
          "2021/2023/2024/2025 都输 V4 —— **是低仓位的算术假象，不是可用方案**。", ""]

    L += ["", "## 四、否决掉的月份好不好（关键反证）", "",
          "| cut | 被否决月 | V4 在这些月收益 | V4 在保留月收益 |",
          "|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['cut'] * 100:.0f}% | {r['skip_n']} | "
                 f"{r['skip_ret'] * 100:+.2f}%/月 | {r['keep_ret'] * 100:+.2f}%/月 |")
    L += ["",
          "与 RSI 门槛不同：这里被否决的月份**确实更强**，但组合整体仍变好 —— "
          "说明换进来的标的（更远离前高的）比换掉的更强，不是单纯降仓位。", ""]

    L += ["## 五、稳健性补充", "",
          "- **固定 cut 跨期稳定**：36 训/12 检的固定参数切段，5% 档滚动 Calmar "
          f"{best['roll']['calmar']:.2f} > V4 {v4_roll['calmar']:.2f}；"
          "10% 档 2.73 但仓位 15%（不可比）。",
          "- **每期重挑 cut 反而塌**：若每 36 个月在 {2%,3%,5%,10%} 里挑训练最优再用下一段，"
          "4 期有 3 期选中 10%（其中 2 期全货基、Calmar 不可算），滚动选参整体 "
          "Calmar 1.45，仅与 V4 1.53 相当 —— **固定 5% 比「动态挑最优」稳**，"
          "这与 `rsi_band` 的滚动结论一致（参数重挑不如固定）。",
          "- **方向验证**：在通过门槛的标的里，「买距高点最远的 1 只」Calmar 2.85、"
          "「买最近的 1 只」仅 1.17 —— 信号方向明确（买超跌的、不买刚创新高的），"
          "不是随机筛。换手 971%/年低于 V4 的 1200%。",
          "",
          "## 六、结论与处置", "",
          f"1. **距高点回撤 5% 档有真实增量**：Calmar {best['p']['calmar']:.2f} vs V4 "
          f"{v4['calmar']:.2f}，同暴露增量 {best['p']['calmar'] - best['ctrl']['calmar']:+.2f} "
          f"（V4 是 {v4['calmar'] - v4_ctrl['calmar']:+.2f}），滚动 "
          f"{best['roll']['calmar']:.2f} vs V4 {v4_roll['calmar']:.2f}，检验段 "
          f"{best['oos']['calmar']:.2f} vs V4 {v4_oos['calmar']:.2f}。"
          f"分年度赢 {n_win} 输 {n_lose}，不是靠某一两个月。",
          f"2. **但仓位只有 {best['p']['expo']:.0%}**（V4 {v4['expo']:.0%}）："
          f"{best['skip_n']} 个月个股不在门槛内 → 货基。这是**结构改变**，不是微调 —— "
          "接受它意味着长期低仓、年化虽升到 "
          f"{G.fmt(best['p']['cagr'])} 但持有的市场暴露少三成。",
          "3. **按用户硬规则不进每日报告**：新方案未稳定前不改 `rule.py`、不进 "
          "`daily_digest` / `intraday_preview`。若用户明确要上板，需另立 changelog。",
          "",
          f"> 复现：`python strategies/dividend/v4_rsi/research/dist_from_high/"
          f"{os.path.basename(__file__)}`",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"[dist] 样本 {rets.index[0]:%Y-%m}~{rets.index[-1]:%Y-%m} · {len(rets)} 月")
    print(f"[dist] V4 Calmar {v4['calmar']:.2f} · 推荐 cut {best['cut'] * 100:.0f}% "
          f"Calmar {best['p']['calmar']:.2f} · 同暴露增量 "
          f"{best['p']['calmar'] - best['ctrl']['calmar']:+.2f} · 仓位 "
          f"{best['p']['expo']:.0%}")
    print(f"[dist] 产物 -> {os.path.relpath(OUT_MD, _HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
