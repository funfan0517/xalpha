# -*- coding: utf-8 -*-
"""V20（ER 自适应波动层）口径：总榜前五（全池按现仓降序）信号加权 vs 全标的等权恒持。

按调仓频率参数化：
- `daily`：每日收盘按「全池现仓」取总榜前五（对应每日操作看板板块5 卡片「V20 波动层 仓位前五」）；
- `weekly`：每周最后一个交易日按「周末定仓档现仓」取总榜前五（`TRIGGER="week"` +
  `TV_BY_LEG_WEEK`，不上板，见 `weekly/_v20_weekly_top5.py`）；
- `monthly`：每月最后一个交易日按「月末定仓档现仓」取总榜前五（`TRIGGER="month"` +
  `TV_BY_LEG_MONTH`，不上板，见 `monthly/_v20_monthly_top5.py`）。

口径（完全复用 `v20_vol_layer/vol_layer.py`）：
- 固定池：近三年起点 2023-12-22 已上市的 28 只 ETF（避免动态池基准漂移；
  报告「总榜前五」是全池 52 只，本图为近三年可比性固定取 28 只 ETF 子池）；
- 权重：每次调仓日 T 按现仓降序取前 TOP_N，每只 20%×现仓，T+1 起持有到下次调仓，其余货基；
- 成本：组合层权重变动 × 单边 0.1%，空仓按 1.40% 货基计息；
- 基准：同期固定池全部标的等权恒持（买入持有、不再平衡）；起点归 1。

产物：
- daily  → `daily/_v20_daily_top5.{md,png}`
- weekly → `weekly/_v20_weekly_top5.{md,png}`
- monthly→ `monthly/_v20_monthly_top5.{md,png}`

用法：
```powershell
python strategies/tech_indicators/v20_vol_layer/daily/_v20_daily_top5.py
python strategies/tech_indicators/v20_vol_layer/weekly/_v20_weekly_top5.py
python strategies/tech_indicators/v20_vol_layer/monthly/_v20_monthly_top5.py
```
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

TOP_N = 5
NEAR3_START = pd.Timestamp("2023-12-22")
CASH_D = (1.0 + vl.CASH_ANNUAL) ** (1.0 / 252.0) - 1.0
COST = vl.COST

FREQ_META = {
    "daily": dict(
        tag="v20_daily_top5", label="日度", unit="交易日", trigger="日频档（TV_BY_LEG，10pp/5日死区）",
        board="对应每日操作看板板块5 卡片「V20 波动层 仓位前五」",
        legend="日度总榜前五·信号加权（V20）",
        title="V20 口径 · 日度总榜前五信号加权 vs 全标的等权恒持",
        subtitle="每日按现仓取前五、每只 20%×现仓 · 单边成本 0.1% · 起点归 1 · 模拟结果，非投资建议",
    ),
    "weekly": dict(
        tag="v20_weekly_top5", label="周末", unit="周末", trigger="周末定仓档（TRIGGER=week，TV_BY_LEG_WEEK，无周中加减仓）",
        board="与每日操作看板板块5 卡片「全池按现仓降序取前五」展示口径同源；周末定仓档本身不上板、不进每日调度",
        legend="周末总榜前五·信号加权（V20 周末定仓）",
        title="V20 口径 · 周末定仓总榜前五信号加权 vs 全标的等权恒持",
        subtitle="每周末按现仓取前五、每只 20%×现仓 · 单边成本 0.1% · 起点归 1 · 模拟结果，非投资建议",
    ),
    "monthly": dict(
        tag="v20_monthly_top5", label="月末", unit="月末", trigger="月末定仓档（TRIGGER=month，TV_BY_LEG_MONTH，无月中加减仓）",
        board="与每日操作看板板块5 卡片「V20 波动层 仓位前五」展示口径同源；月末定仓档本身不上板",
        legend="月末总榜前五·信号加权（V20 月末定仓）",
        title="V20 口径 · 月末定仓总榜前五信号加权 vs 全标的等权恒持",
        subtitle="每月末按现仓取前五、每只 20%×现仓 · 单边成本 0.1% · 起点归 1 · 模拟结果，非投资建议",
    ),
}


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


def _rebal_points(idx, freq):
    """调仓点下标：日频每个交易日；周末/月末取每周/每月最后一个交易日（不含末根后的空段）。"""
    if freq == "daily":
        return list(range(len(idx) - 1))
    if freq == "weekly":
        ends = vl.week_ends(idx)
        return [int(idx.get_loc(d)) for d in ends[:-1]]
    if freq == "monthly":
        ends = vl.month_ends(idx)
        return [int(idx.get_loc(d)) for d in ends[:-1]]
    raise ValueError(f"unknown freq: {freq}")


def run(freq="daily", here=None):
    m = FREQ_META[freq]
    out_dir = here or _HERE
    out_md = os.path.join(out_dir, f"_{m['tag']}.md")
    out_png = os.path.join(out_dir, f"_{m['tag']}.png")

    # 近三年固定池（与周度图一致：仅 31 只 ETF 中截至起点已上市者，不含 2026-12-24 接入的真实指数）
    pool = [k for k in vl.rule.ETF_ORDER if vl.load_nav(k).index[0] <= NEAR3_START]
    excluded = [k for k in vl.rule.ETF_ORDER if k not in pool]
    calendar = sorted(set.intersection(*[set(vl.load_nav(k).index) for k in pool]))
    idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    idx = idx[idx >= NEAR3_START]
    codes = list(pool)
    pos = {c: k for k, c in enumerate(codes)}
    names = {c: vl.rule.LEGS[c]["name"] for c in codes}

    px = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    state = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    trig = {"daily": "daily", "weekly": "week", "monthly": "month"}[freq]
    for k in codes:
        nav, st, _dec = vl.build(k, TRIGGER=trig)
        px[k] = nav.reindex(idx).astype(float)
        state[k] = st.reindex(idx).astype(float)
    ret = px.pct_change().fillna(0.0)

    rebal = _rebal_points(idx, freq)
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for kk, i in enumerate(rebal):
        j = rebal[kk + 1] if kk + 1 < len(rebal) else len(idx) - 1
        cur = state.iloc[i].dropna().sort_values(ascending=False)
        top = list(cur.index[:TOP_N])
        cols = [pos[c] for c in top]
        w.iloc[i + 1:j + 1, cols] = [float(cur[c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(cur[c]) for c in top]))

    # 组合层换手成本：权重变动 × 单边成本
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

    # 入选频次（近3年 / 近1年 / 近半年）
    windows = [("近3年", 365 * 3), ("近1年", 365), ("近半年", 182)]
    wsets = {lb: [p for p in picks if p[0] >= idx[-1] - pd.Timedelta(days=d)]
             for lb, d in windows}
    freq_cnt = {}
    for lb, plist in wsets.items():
        for _d, top, sigs in plist:
            for c, s in zip(top, sigs):
                acc = freq_cnt.setdefault(c, {}).setdefault(lb, [0, 0.0])
                acc[0] += 1
                acc[1] += s

    avg_expo = float(w.sum(axis=1).iloc[start:].mean())
    src_md = {"daily": "daily/_v20_vol_layer_daily.md",
              "weekly": "weekly/_v20_vol_layer_weekly.md",
              "monthly": "monthly/_v20_vol_layer_monthly.md"}[freq]
    L = [
        f"# V20 口径 · {m['label']}总榜前五（信号加权）vs 全标的等权恒持",
        "",
        f"> 生成 {date.today()}；价格与仓位完全复用 `v20_vol_layer/vol_layer.py`，"
        f"行情截至 {str(idx[-1])[:10]}（场内 ETF 前复权收盘）。",
        f"> {m['board']}：按 `vl.build` 的现仓降序取全池前五，每只按 {100.0 / TOP_N:.0f}%×现仓持有，"
        f"其余按 {vl.CASH_ANNUAL:.2%} 货基计息；组合层换手按单边 {COST:.1%} 扣费；"
        "基准为同期固定池全部标的等权恒持（不再平衡）。",
        f"> 档位 = {m['trigger']}；V20 本身无涨跌方向判断（ER 只判趋势纯度），"
        "T 日收盘按现仓选前五 → T+1 起持有。模拟结果，非投资建议。",
        "",
        "## 口径说明",
        "",
        f"1. **固定池**：近三年起点 {str(NEAR3_START)[:10]} 已上市的 {len(pool)} 只 ETF；"
        f"剔除 {len(excluded)} 只后上市新标的（"
        + "、".join(vl.rule.LEGS[c]["name"] for c in excluded) + "），避免动态池基准漂移；"
        f"（报告「总榜前五」为全池 {len(vl.POOL)} 只，"
        "本图为近三年横向可比固定取 ETF 子池）。",
        f"2. **现仓**：V20 state，与 `v20_vol_layer/{src_md}` 的「总榜前五」同源。",
        f"3. **区间**：{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}"
        f"（{m_top['n']} 个交易日、{len(picks)} 次调仓），起点归 1；近三年为主窗口。",
        "",
        f"![V20 {m['label']}总榜前五信号加权 vs 全标的等权恒持](./_{m['tag']}.png)",
        "",
        "## 一、核心指标对比（近三年）",
        "",
        "| 组合 | 累计收益 | 年化 | 年化波动 | 夏普 | 最大回撤 | Calmar | 平均权益仓位 |",
        "|---|---|---|---|---|---|---|---|",
        "| " + " | ".join([f"{m['label']}总榜前五·信号加权（V20）", _pct(m_top["total"]),
                          _pct(m_top["ann"]), _pct(m_top["vol"]), _num(m_top["sharpe"]),
                          _pct(m_top["mdd"]), _num(m_top["calmar"]), _pct(avg_expo)]) + " |",
        "| " + " | ".join([f"全标的·等权恒持（{len(codes)} 只基准）", _pct(m_bh["total"]),
                          _pct(m_bh["ann"]), _pct(m_bh["vol"]), _num(m_bh["sharpe"]),
                          _pct(m_bh["mdd"]), _num(m_bh["calmar"]), "100%"]) + " |",
        "",
        f"- 信号加权 vs 基准：年化 {_pct(m_top['ann'])} vs {_pct(m_bh['ann'])}，"
        f"夏普 {_num(m_top['sharpe'])} vs {_num(m_bh['sharpe'])}，"
        f"MDD {_pct(m_top['mdd'])} vs {_pct(m_bh['mdd'])}。",
        "",
        "## 二、分年收益",
        "",
        f"| 年份 | {m['label']}前五信号加权（V20） | 全标的恒持（基准） | 超额 |",
        "|---|---|---|---|",
    ]
    for y in years:
        L.append("| " + " | ".join([str(y), _pct(yr_top[y]), _pct(yr_bh[y]),
                                    _pct(yr_top[y] - yr_bh[y])]) + " |")
    L += [
        "",
        "## 三、入选频次：近3年 / 近1年 / 近半年",
        "",
        f"| 标的 | 近3年({m['unit']}/占比) | 近1年({m['unit']}/占比) | "
        f"近半年({m['unit']}/占比) | 近半年平均现仓 |",
        "|---|---|---|---|---|",
    ]

    def _sk(c):
        return (-freq_cnt[c].get("近3年", [0, 0])[0], -freq_cnt[c].get("近1年", [0, 0])[0])

    for c in sorted(freq_cnt, key=_sk):
        cells = [f"{freq_cnt[c].get(lb, [0, 0])[0]}/"
                 f"{_pct(freq_cnt[c].get(lb, [0, 0])[0] / len(wsets[lb]), 0)}"
                 for lb, _d in windows]
        a = freq_cnt[c].get("近半年", [0, 0.0])
        avg = _pct(a[1] / a[0]) if a[0] else "—"
        L.append("| " + " | ".join([names[c]] + cells + [avg]) + " |")
    L += [
        "",
        "> 窗口：近3年 " + f"{len(wsets['近3年'])} {m['unit']}、近1年 {len(wsets['近1年'])} {m['unit']}、"
        f"近半年 {len(wsets['近半年'])} {m['unit']}（均自共同日历末根倒推）。",
        "",
        f"## 四、最近 8 {m['unit']}持仓",
        "",
        f"| {m['label']} | 前五标的（现仓） |",
        "|---|---|",
    ]
    for d, top, sigs in picks[-8:]:
        L.append(f"| {str(d)[:10]} | " + "、".join(
            f"{names[c]} {_pct(s)}" for c, s in zip(top, sigs)) + " |")
    L += [
        "",
        f"> 组合层换手单边 {COST:.1%} + 空仓 {vl.CASH_ANNUAL:.2%} 货基；"
        "T 日收盘按现仓取前五 → T+1 起持有；模拟结果，非投资建议。",
        "",
    ]

    with io.open(out_md, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    _plot(idx[start:], m_top["nav"], m_bh["nav"], m, len(codes), out_png,
          m_top, m_bh, avg_expo)
    print(f"[v20_{freq}_top5] pool={len(codes)} {str(idx[start])[:10]}~{str(idx[-1])[:10]} · "
          f"{len(picks)} 次调仓 · 前五 {_pct(m_top['ann'])}/{_num(m_top['sharpe'])} vs "
          f"基准 {_pct(m_bh['ann'])}/{_num(m_bh['sharpe'])} → {out_md}, {out_png}")


def _plot(idx, nav_top, nav_bh, meta, n_pool, out_png,
          m_top=None, m_bh=None, avg_expo=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(12.5, 6.4))
    ax.plot(idx, nav_top.to_numpy(), color="#7b52ab", lw=1.9, label=meta["legend"])
    ax.plot(idx, nav_bh.to_numpy(), color="#8a8a8a", lw=1.5, ls="--", label="全标的·等权恒持（基准）")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"{meta['title']}（近三年 · 行情截至 {str(idx[-1])[:10]}）\n"
                 f"{meta['subtitle']}",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left")
    if m_top is not None and m_bh is not None:
        # 右上角指标对照表：年化 / 最大回撤 / 夏普 / 平均权益仓位 / Calmar
        tbl = ax.table(
            cellText=[
                ["前五信号加权", _pct(m_top["ann"]), _pct(m_top["mdd"]),
                 _num(m_top["sharpe"]), _pct(avg_expo), _num(m_top["calmar"])],
                ["全标的等权恒持", _pct(m_bh["ann"]), _pct(m_bh["mdd"]),
                 _num(m_bh["sharpe"]), "100%", _num(m_bh["calmar"])],
            ],
            colLabels=["组合", "年化", "最大回撤", "夏普", "平均仓位", "Calmar"],
            colWidths=[0.30, 0.14, 0.17, 0.12, 0.15, 0.12],
            cellLoc="center", bbox=[0.585, 0.05, 0.40, 0.23], loc="lower right",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(8.0)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#d8dee5")
            cell.set_linewidth(0.6)
            if r == 0:
                cell.set_facecolor("#efe9f6")
                cell.get_text().set_color("#3a2a52")
                cell.get_text().set_weight("bold")
            else:
                cell.set_facecolor("#ffffff" if r == 1 else "#f7f7f7")
                cell.get_text().set_color("#1b2b3a")
                if c == 0:
                    cell.get_text().set_weight("bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             f"口径：ETF 前复权；V20 state（ER 自适应波动层）；{meta['label']}总榜前五信号加权；"
             f"空仓货基 {vl.CASH_ANNUAL:.2%}；换手单边 {COST:.1%}；固定池 {n_pool} 只；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    fig.savefig(out_png, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    run("daily", _HERE)
