# -*- coding: utf-8 -*-
"""V20（ER 自适应波动层）口径：每周末按现仓取前五、信号加权，对比全标的等权恒持。

口径（完全复用 v20_vol_layer/vol_layer.py，与该家族 daily 报告同源）：
- 价格：场内 ETF 前复权收盘（data/market/_long_klines.json，已收盘 bar）；
- 仓位：V20 state = min(1, TV(ER)/vol20)，ER(20) 趋势 20%/震荡 10%（40 只逐标覆盖：22 ETF + 18 真实指数），
  幅度死区 10pp + 5 日时间死区；d 日收盘决策 → d+1 收盘成交 → 收益自 d+2 起（state 再 shift1）；
- 现仓 = `vl.build(leg)` 的 state 末值，即该家族每日报告「仓位前五」的排序依据；
- 成本：单边 0.1%（组合层换手），空仓按 1.40% 货基计息（与 vl 单腿口径一致）；
- 每周末按现仓降序取前 TOP_N，权重 = 20%×现仓，其余货基；下个交易日起持有到本周末；
- 基准：同期固定池全部标的等权恒持（买入持有、不再平衡）。

近三年固定池：截至 2023-12-22 已上市的 28 只 ETF（剔除卫星/电网设备/储能三只新标的），
避免强制用 31 只交集把区间压到 1.5 年，也避免动态池造成基准漂移。

产物（相对本文件）：_v20_weekly_top5.md、_v20_weekly_top5.png。
用法：python strategies/tech_indicators/v20_vol_layer/daily/_v20_weekly_top5.py
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import math
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))       # v20_vol_layer/daily
_V20 = os.path.dirname(_HERE)                             # v20_vol_layer
_PARENT = os.path.dirname(_V20)                           # tech_indicators
_STRAT = os.path.dirname(_PARENT)                         # strategies
_ROOT = os.path.dirname(_STRAT)                           # 仓库根
for _p in (_V20, _HERE, _PARENT, _STRAT, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# 清同名模块，确保 import data 解析到 v20_vol_layer/data.py
for _k in ("data", "rule", "engine", "vol_layer"):
    sys.modules.pop(_k, None)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vol_layer as vl  # noqa: E402

OUT_MD = os.path.join(_HERE, "_v20_weekly_top5.md")
OUT_PNG = os.path.join(_HERE, "_v20_weekly_top5.png")
TOP_N = 5
NEAR3_START = pd.Timestamp("2023-12-22")
CASH_D = (1.0 + vl.CASH_ANNUAL) ** (1.0 / 252.0) - 1.0
COST = vl.COST


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _metrics(r):
    r = r.dropna()
    if len(r) < 2:
        return None
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (252.0 / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(252.0))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - vl.CASH_ANNUAL) / vol if vol > 0 else np.nan
    return dict(nav=nav, ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                total=float(nav.iloc[-1] - 1.0), n=n)


def _yearly(r):
    return {int(y): float((1.0 + g).prod() - 1.0) for y, g in r.groupby(r.index.year)}


def main():
    # 近三年固定池
    pool = [k for k in vl.POOL if vl.load_nav(k).index[0] <= NEAR3_START]
    excluded = [k for k in vl.POOL if k not in pool]
    calendar = sorted(set.intersection(*[set(vl.load_nav(k).index) for k in pool]))
    idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    idx = idx[idx >= NEAR3_START]
    codes = list(pool)
    pos = {c: k for k, c in enumerate(codes)}

    names = {c: vl.rule.LEGS[c]["name"] for c in codes}
    px = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    state = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    for k in codes:
        nav, st, _dec = vl.build(k)
        px[k] = nav.reindex(idx).astype(float)
        state[k] = st.reindex(idx).astype(float)

    ret = px.pct_change().fillna(0.0)

    # 周末调仓点：共同日历上「本周最后一根」
    iso = [d.isocalendar()[:2] for d in idx]
    rebal = [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]

    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for kk, i in enumerate(rebal):
        j = rebal[kk + 1] if kk + 1 < len(rebal) else len(idx) - 1
        cur = state.iloc[i].dropna().sort_values(ascending=False)
        top = list(cur.index[:TOP_N])
        cols = [pos[c] for c in top]
        w.iloc[i + 1:j + 1, cols] = [float(cur[c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(cur[c]) for c in top]))

    # 组合层换手成本：每周权重变动 × 单边成本
    dw = w.diff().abs().sum(axis=1).fillna(0.0)
    r_top = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D - dw * COST

    # 基准：固定池等权恒持（买入持有、不再平衡）
    nav_bh = (1.0 + ret).cumprod().mean(axis=1)
    r_bh = nav_bh.pct_change().fillna(0.0)

    start = rebal[0] + 1
    m_top = _metrics(r_top.iloc[start:])
    m_bh = _metrics(r_bh.iloc[start:])
    yr_top, yr_bh = _yearly(r_top.iloc[start:]), _yearly(r_bh.iloc[start:])
    years = sorted(yr_bh)

    # 入选频次（近三年 / 近1年 / 近半年）
    windows = [("近3年", 365 * 3), ("近1年", 365), ("近半年", 182)]
    wsets = {lb: [p for p in picks if p[0] >= idx[-1] - pd.Timedelta(days=d)]
             for lb, d in windows}
    freq = {}
    for lb, plist in wsets.items():
        for _d, top, sigs in plist:
            for c, s in zip(top, sigs):
                acc = freq.setdefault(c, {}).setdefault(lb, [0, 0.0])
                acc[0] += 1
                acc[1] += s

    avg_expo = float(w.sum(axis=1).iloc[start:].mean())
    L = []
    L.append("# V20 口径 · 每周末仓位前五（信号加权）vs 全标的等权恒持")
    L.append("")
    L.append(f"> 生成 {date.today()}；价格与仓位完全复用 `v20_vol_layer/vol_layer.py`，"
             f"行情截至 {str(idx[-1])[:10]}（场内 ETF 前复权收盘）。")
    L.append("> 每周末按该家族 daily 报告的「现仓」（`vl.build` 的 state）降序取前五，"
             f"每只按 {100.0/TOP_N:.0f}%×现仓持有，其余按 1.40% 货基计息；"
             "组合层换手按单边 0.1% 扣费；基准为同期固定池全部标的等权恒持（不再平衡）。")
    L.append("> V20 本身无涨跌方向判断（ER 只判趋势纯度），成交为 T 日收盘决策→T+1 收盘成交→收益自 T+2 起；"
             "组合层在此之上按周选前五。模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **固定池**：近三年起点 {str(NEAR3_START)[:10]} 已上市的 {len(pool)} 只 ETF；"
             f"剔除 {len(excluded)} 只后上市新标的（"
             + "、".join(vl.rule.LEGS[c]["name"] for c in excluded) + "），避免动态池基准漂移。")
    L.append("2. **现仓**：V20 state（幅度死区 10pp + 5 日时间死区后的可执行仓位），"
             "与 `v20_vol_layer/daily/_v20_vol_layer_daily.md` 的「仓位前五」同源。")
    L.append(f"3. **区间**：{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}"
             f"（{m_top['n']} 个交易日、{len(picks)} 次调仓），起点归 1；"
             "近三年为主窗口。")
    L.append("")
    L.append("![V20 周度前五信号加权 vs 全标的等权恒持](./_v20_weekly_top5.png)")
    L.append("")
    L.append("## 一、核心指标对比（近三年）")
    L.append("")
    L.append("| 组合 | 累计收益 | 年化 | 年化波动 | 夏普 | 最大回撤 | Calmar | 平均权益仓位 |")
    L.append("|---|---|---|---|---|---|---|---|")
    L.append("| " + " | ".join(["周度前五·信号加权（V20）", _pct(m_top["total"]),
              _pct(m_top["ann"]), _pct(m_top["vol"]), _num(m_top["sharpe"]),
              _pct(m_top["mdd"]), _num(m_top["calmar"]), _pct(avg_expo)]) + " |")
    L.append("| " + " | ".join([f"全标的·等权恒持（{len(codes)} 只基准）", _pct(m_bh["total"]),
              _pct(m_bh["ann"]), _pct(m_bh["vol"]), _num(m_bh["sharpe"]),
              _pct(m_bh["mdd"]), _num(m_bh["calmar"]), "100%"]) + " |")
    L.append("")
    L.append(f"- 信号加权 vs 基准：年化 {_pct(m_top['ann'])} vs {_pct(m_bh['ann'])}，"
             f"夏普 {_num(m_top['sharpe'])} vs {_num(m_bh['sharpe'])}，"
             f"MDD {_pct(m_top['mdd'])} vs {_pct(m_bh['mdd'])}。")
    L.append("")
    L.append("## 二、分年收益")
    L.append("")
    L.append("| 年份 | 前五信号加权（V20） | 全标的恒持（基准） | 超额 |")
    L.append("|---|---|---|---|")
    for y in years:
        L.append("| " + " | ".join([str(y), _pct(yr_top[y]), _pct(yr_bh[y]),
                  _pct(yr_top[y] - yr_bh[y])]) + " |")
    L.append("")
    L.append("## 三、入选频次：近3年 / 近1年 / 近半年")
    L.append("")
    L.append("| 标的 | 近3年(周/占比) | 近1年(周/占比) | 近半年(周/占比) | 近半年平均现仓 |")
    L.append("|---|---|---|---|---|")
    def _sk(c):
        return (-freq[c].get("近3年", [0, 0])[0], -freq[c].get("近1年", [0, 0])[0])
    for c in sorted(freq, key=_sk):
        cells = [f"{freq[c].get(lb, [0, 0])[0]}/{_pct(freq[c].get(lb, [0, 0])[0] / len(wsets[lb]), 0)}"
                 for lb, _d in windows]
        a = freq[c].get("近半年", [0, 0.0])
        avg = _pct(a[1] / a[0]) if a[0] else "—"
        L.append("| " + " | ".join([names[c]] + cells + [avg]) + " |")
    L.append("")
    L.append("> 窗口：近3年 " + f"{len(wsets['近3年'])} 周、近1年 {len(wsets['近1年'])} 周、"
             f"近半年 {len(wsets['近半年'])} 周（均自共同日历末根倒推）。")
    L.append("")
    L.append("## 四、最近 8 周持仓")
    L.append("")
    L.append("| 周末 | 前五标的（现仓） |")
    L.append("|---|---|")
    for d, top, sigs in picks[-8:]:
        L.append(f"| {str(d)[:10]} | " + "、".join(
            f"{names[c]} {_pct(s)}" for c, s in zip(top, sigs)) + " |")
    L.append("")
    L.append("> 组合层换手单边 0.1% + 空仓 1.40% 货基；信号日 T 收盘决策→T+1 收盘成交→收益自 T+2 起；"
             "模拟结果，非投资建议。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    _plot(idx[start:], m_top["nav"], m_bh["nav"])
    print(f"[v20_weekly_top5] pool={len(codes)} {str(idx[start])[:10]}~{str(idx[-1])[:10]} · "
          f"{len(picks)} 次调仓 · 前五 {_pct(m_top['ann'])}/{_num(m_top['sharpe'])} vs "
          f"基准 {_pct(m_bh['ann'])}/{_num(m_bh['sharpe'])} → {OUT_MD}")


def _plot(idx, nav_top, nav_bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    ax.plot(idx, nav_top.to_numpy(), color="#7b52ab", lw=1.9, label="周度前五·信号加权（V20）")
    ax.plot(idx, nav_bh.to_numpy(), color="#8a8a8a", lw=1.5, ls="--", label="全标的·等权恒持（基准）")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"V20 口径 · 周度仓位前五信号加权 vs 全标的等权恒持（近三年 · 行情截至 {str(idx[-1])[:10]}）\n"
                 "每周末按现仓取前五、每只 20%×现仓 · 单边成本 0.1% · 起点归 1 · 模拟结果，非投资建议",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：ETF 前复权；V20 state（ER 自适应波动层）；周度前五信号加权；"
             "空仓货基 1.40%；换手单边 0.1%；固定池 28 只；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
