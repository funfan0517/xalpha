# -*- coding: utf-8 -*-
"""各标的最优策略 · 日频 / 周频 / 月频 / 买入持有基准 四档对比（参考 v20_vol_layer/backtest/_plot_freq_compare.py）。

**两面板（同池同口径：rule_full 31 只行业主题 ETF 对应场内指数）**：
1. 上图 = 31 只标的在各档下的**等权组合净值曲线**（每只标的按 `rule_compare.execute`
   逐只过 10pp 幅度阈值 + 7 日 FIFO 锁仓，再按 `rule_compare.Perf` 计日收益，
   预热 300 根后各自起点归 1，在共同日历交集上等权平均、再归 1）；
   右下表给出组合层累计 / 年化 / 最大回撤 / 夏普 / 平均仓位 / Calmar；
2. 下图 = 四档**逐标的指标均值**（年化 / 最大回撤 / 夏普 / 平均仓位）分组柱状图，
   与 `_freq_compare.md` 逐标的表同源。

四档口径（每只标的的「最优策略」= `rule_plot.build_curves()` 中的「最优组合策略」）：
- 日频：直接取最优组合策略逐日可执行仓位（10pp step + 7 日锁仓后）；
- 周频：每周最后一个交易日收盘取次一交易日最优策略仓位定仓，持有至下个周末，
  再过与日频相同的 10pp step + 7 日 FIFO 锁仓执行层；
- 月频：每月最后一个交易日收盘取次一交易日最优策略仓位定仓，持有至下个季末，
  再过与日频相同的执行层（末月未到月末则剔除）；
- 基准：指数买入持有（恒满仓，零费）。

空仓按 1.40% 货基计息，破锁卖出 1.5% 赎回费，252 交易日年化，价格指数不含分红。
⚠ 含前视偏差（筛选与最优策略均由全样本选择段确定），本表非样本外表现。

产物（相对本文件）：_freq_compare.png、_freq_compare.md、_freq_compare.jsonl。
用法：python strategies/tech_indicators/research/rule_full/freq_compare/_freq_compare.py
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))                 # rule_full/freq_compare
_RULE = os.path.dirname(_HERE)                                      # rule_full
_RES = os.path.dirname(_RULE)                                       # research
_MONTHLY = os.path.join(_RULE, "monthly")
for _p in (_HERE, _RULE, _RES, _MONTHLY, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import build_curves  # noqa: E402
from _monthly_ops import monthly_rebal  # noqa: E402

OUT_PNG = os.path.join(_HERE, "_freq_compare.png")
OUT_MD = os.path.join(_HERE, "_freq_compare.md")
OUT_JSONL = os.path.join(_HERE, "_freq_compare.jsonl")

SPEC = [
    ("日频", "daily", "#7b52ab", "-"),
    ("周频", "week", "#0f766e", "-"),
    ("月频", "month", "#d97706", "-"),
    ("基准", "bh", "#8a8a8a", "--"),
]
FIELDS = [
    ("ann", "年化", "pct"),
    ("mdd", "最大回撤", "pct"),
    ("sharpe", "夏普", "num"),
    ("expo", "平均仓位", "pct"),
]
WARMUP = RC.W


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"

def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"

def _fmt(x, kind):
    return _pct(x) if kind == "pct" else _num(x)


def _stat(r, h=None):
    """与 rule_compare.Perf.metrics 同口径的收益/仓位统计（含累计收益）。"""
    r = r.dropna()
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (RC.TD / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(RC.TD))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan
    return dict(cum=float(nav.iloc[-1] - 1.0), ann=ann, vol=vol, mdd=mdd,
                sharpe=sharpe, calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                expo=float(h.mean()) if h is not None else np.nan)


def _weekly_decisions(idx):
    """每周最后一个交易日下标（当前未走完的周剔除）。"""
    iso = [d.isocalendar()[:2] for d in idx]
    return [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]


def _hold_from_decisions(h_aligned, idx, dec):
    """按 dec 决策点取次一交易日的最优策略仓位并持有至下个决策点（T 日收盘决策→T+1 生效）。"""
    out = pd.Series(0.0, index=idx, dtype="float64")
    for kk, i in enumerate(dec):
        j = dec[kk + 1] if kk + 1 < len(dec) else len(idx)
        val = float(h_aligned.iloc[min(i + 1, len(h_aligned) - 1)])
        out.iloc[i + 1:j] = val
    return out


def _leg_curves(code, r, lk, s1, s2):
    """单只标的四档收益/仓位序列与最优策略名（按自身预热 WARMUP 根后起点归 1）。"""
    b = build_curves(code, r, lk, s1, s2)
    px = b["px"]
    idx = px.index
    combo = b["roles"]["最优组合策略"]
    h_opt = combo["h"].reindex(idx).fillna(0.0).clip(0, 1)
    dec_w = _weekly_decisions(idx)
    dec_m = monthly_rebal(idx, day=-1)
    target = {
        "daily": h_opt,
        "week": _hold_from_decisions(h_opt, idx, dec_w),
        "month": _hold_from_decisions(h_opt, idx, dec_m),
        "bh": pd.Series(1.0, index=idx, dtype="float64"),
    }
    out = {}
    for tag, h_raw in target.items():
        h = h_raw if tag == "bh" else RC.execute(h_raw, px)
        perf = RC.Perf(h, px)
        out[tag] = dict(r=perf.r, h=perf.h, m=_stat(perf.r.iloc[WARMUP:], perf.h.iloc[WARMUP:]))
    short = combo.get("short", "")
    if combo.get("inherited"):
        short += "（沿用单体）"
    return out, short


def main():
    ind, lk, _meta = index_load()
    with io.open(os.path.join(_RULE, "_rule_full.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]
    names = S.names({x["code"]: x for x in S._pool.rows()})

    calendar = sorted(set.intersection(*[set(lk[c]["dates"]) for c in ind]))
    idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    codes = list(ind.keys())

    legs = {}
    for code in codes:
        curves, short = _leg_curves(code, ind[code], lk, s1, s2)
        legs[code] = dict(curves=curves, short=short, name=names.get(code, code))

    # 组合层：共同日历上逐腿等权平均（起点各自归 1，再按共同日历预热后归 1）
    ret_px = {tag: pd.DataFrame(index=idx, columns=codes, dtype="float64")
              for _label, tag, _c, _ls in SPEC}
    expo_px = {tag: pd.DataFrame(index=idx, columns=codes, dtype="float64")
               for _label, tag, _c, _ls in SPEC}
    for code in codes:
        for _label, tag, _c, _ls in SPEC:
            c = legs[code]["curves"][tag]
            ret_px[tag][code] = c["r"].reindex(idx)
            expo_px[tag][code] = c["h"].reindex(idx)
    start = WARMUP
    curves = {}
    for label, tag, _color, _ls in SPEC:
        r_port = ret_px[tag].iloc[start:].mean(axis=1)
        h_port = expo_px[tag].iloc[start:].mean(axis=1)
        curves[label] = _stat(r_port, h_port)
        curves[label]["nav"] = (1.0 + r_port.fillna(0.0)).cumprod()

    # 逐标的均值（各腿自身样本等权平均，与组合层口径不同）
    means = {}
    for label, tag, _color, _ls in SPEC:
        ms = [legs[c]["curves"][tag]["m"] for c in codes]
        means[label] = {k: float(np.mean([float(m[k]) for m in ms]))
                        for k in ("cum", "ann", "mdd", "sharpe", "expo", "calmar")}

    # 逐标的 jsonl（与 v20_vol_layer_bt.jsonl 同构，便于复核）
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for code in codes:
            d = legs[code]
            for label, tag, _color, _ls in SPEC:
                m = dict(d["curves"][tag]["m"])
                rec = dict(code=code, name=d["name"], strategy=d["short"],
                           variant=label, trigger=tag, **m)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    _plot(curves, means, len(codes))
    _write_md(curves, means)
    print(f"[freq_compare] {len(codes)} 标的 · 共同日历 {str(idx[start])[:10]}~{str(idx[-1])[:10]} · "
          f"行情截至 {CUTOFF}")
    for label, *_ in SPEC:
        c = curves[label]
        print(f"  组合层 {label}: 年化 {_pct(c['ann'])} · 回撤 {_pct(c['mdd'])} · "
              f"夏普 {_num(c['sharpe'])} · 仓位 {_pct(c['expo'])} · Calmar {_num(c['calmar'])}")
    return 0


def _plot(curves, means, n_codes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(14.0, 10.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.34,
                          left=0.055, right=0.985, top=0.885, bottom=0.075)
    ax = fig.add_subplot(gs[0])
    sub_gs = gs[1].subgridspec(1, len(FIELDS), wspace=0.24)
    sub = [fig.add_subplot(sub_gs[i]) for i in range(len(FIELDS))]

    for label, _tag, color, ls in SPEC:
        nav = curves[label]["nav"]
        ax.plot(nav.index, nav.to_numpy(), color=color, lw=1.9 if label != "基准" else 1.5,
                ls=ls, label=label)
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left", ncol=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("四档等权组合净值（全池 31 只 · 共同日历交集 · 执行层同 rule_compare）",
                 fontsize=10.5, loc="left", color="#1b2b3a", pad=8)

    tbl = ax.table(
        cellText=[
            [label, _pct(curves[label]["ann"]), _pct(curves[label]["mdd"]),
             _num(curves[label]["sharpe"]), _pct(curves[label]["expo"]),
             _num(curves[label]["calmar"]), _pct(curves[label]["cum"])]
            for label, *_ in SPEC
        ],
        colLabels=["组合", "年化", "最大回撤", "夏普", "平均仓位", "Calmar", "累计"],
        colWidths=[0.17, 0.135, 0.165, 0.13, 0.16, 0.14, 0.14],
        cellLoc="center", bbox=[0.585, 0.04, 0.405, 0.33], loc="lower right",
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
            cell.set_facecolor("#eef2f5" if r == len(SPEC) else ("#ffffff" if r % 2 else "#f7f7f7"))
            cell.get_text().set_color("#1b2b3a")
            if c == 0 or r == len(SPEC):
                cell.get_text().set_weight("bold")

    x = np.arange(len(SPEC))
    for a, (key, title, kind) in zip(sub, FIELDS):
        vals = [means[label][key] for label, *_ in SPEC]
        colors = [c for _l, _t, c, _ls in SPEC]
        a.bar(x, vals, color=colors, width=0.58, alpha=0.9)
        a.axhline(0.0, color="#94a3b8", lw=0.7)
        a.set_xticks(x, [label for label, *_ in SPEC], fontsize=8.5)
        a.set_title(title, fontsize=9.5, loc="left", color="#1b2b3a")
        a.grid(axis="y", ls="--", lw=0.4, alpha=0.3)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        lo, hi = min(0.0, min(vals)), max(0.0, max(vals))
        span = max(hi - lo, 1e-6)
        a.set_ylim(lo - span * 0.28, hi + span * 0.28)
        for xi, v in zip(x, vals):
            a.text(xi, v + (span * 0.04 if v >= 0 else -span * 0.04), _fmt(v, kind),
                   ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0, color="#334155")
        if kind == "pct":
            a.yaxis.set_major_formatter(FuncFormatter(lambda y, _p: f"{y:.0%}"))

    idx = curves["日频"]["nav"].index
    fig.text(0.012, 0.968,
             f"rule_full 各标的最优策略 · 日频 / 周频 / 月频 / 买入持有基准 对比"
             f"（全池 {n_codes} 只 · {str(idx[0])[:10]} ~ {str(idx[-1])[:10]}）",
             fontsize=14, color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.941,
             "日频 = 最优组合策略逐日可执行仓位；周/月频 = 周末/月末收盘取次一交易日最优策略仓位定仓持有，"
             "过同一 10pp step + 7 日 FIFO 锁仓；空仓货基 1.40%，破锁 1.5%，252 交易日年化；"
             "下图 = 四档 31 只逐标的指标均值（各腿样本起点独立）。",
             fontsize=8.2, color="#475569")
    fig.text(0.012, 0.014,
             "注意：含前视偏差（最优策略与标的池由全样本选择段确定），本图只比较调仓频率效应，非样本外表现；"
             "价格指数（不含分红）；模拟结果，非投资建议。",
             fontsize=7.8, color="#64748b")
    fig.savefig(OUT_PNG, dpi=130, facecolor="white")
    plt.close(fig)


def _write_md(curves, means):
    L = [
        "# rule_full 各标的最优策略 · 日频 / 周频 / 月频 / 基准对比",
        "",
        f"> 生成 {date.today()}；全池 31 只行业主题 ETF 对应场内指数，行情截至 {CUTOFF}（指数口径）；"
        "四档执行层同 `rule_compare.execute`（10pp 幅度阈值 + 7 日 FIFO 锁仓）与 `rule_compare.Perf`"
        "（空仓 1.40% 货基、破锁 1.5% 赎回费、252 交易日年化）。",
        "> 日频 = 最优组合策略逐日可执行仓位；周/月频 = 周末/月末收盘取次一交易日最优策略仓位定仓持有，"
        "再过同一执行层；基准 = 指数买入持有（恒满仓、零费）。"
        "⚠ 含前视偏差（最优策略与筛选均由全样本选择段确定），非样本外表现；模拟结果，非投资建议。",
        "",
        f"![四档对比](./{os.path.basename(OUT_PNG)})",
        "",
        "## 一、组合层（全池 31 只等权 · 共同日历预热 300 根后）",
        "",
        "| 档位 | 累计收益 | 年化 | 最大回撤 | 夏普 | 平均仓位 | Calmar |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, *_ in SPEC:
        c = curves[label]
        L.append(f"| {label} | {_pct(c['cum'])} | {_pct(c['ann'])} | {_pct(c['mdd'])} | "
                 f"{_num(c['sharpe'])} | {_pct(c['expo'])} | {_num(c['calmar'])} |")
    L += [
        "",
        "## 二、全池逐标的均值（31 只 · `_freq_compare.jsonl`）",
        "",
        "| 档位 | 累计 | 年化 | 最大回撤 | 夏普 | 平均仓位 | Calmar |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, *_ in SPEC:
        m = means[label]
        L.append(f"| {label} | {_pct(m['cum'])} | {_pct(m['ann'])} | {_pct(m['mdd'])} | "
                 f"{_num(m['sharpe'])} | {_pct(m['expo'])} | {_num(m['calmar'])} |")
    L += [
        "",
        "> 逐标的均值按各腿自身样本（预热 300 根后，起点独立）等权平均，与组合层口径不同；"
        "完整逐标明细见 `_freq_compare.jsonl`。",
        "",
        "## 三、各标的最优策略四档夏普明细",
        "",
        "> 统计区间为各腿预热 300 根后**全样本**，四档同尺，与 `_rule_full.md`「选择段」指标口径不同。",
        "",
        "| 标的 | 最优策略 | 日频 | 周频 | 月频 | 基准 | 最优档 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    by_code = {}
    with io.open(OUT_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            by_code.setdefault(d["code"], dict(name=d["name"], strategy=d["strategy"], m={}))["m"][d["variant"]] = d
    for code, d in by_code.items():
        ms = d["m"]
        best = max(("日频", "周频", "月频"), key=lambda lb: ms[lb]["sharpe"])
        L.append(f"| {d['name']} | {d['strategy']} | "
                 + " | ".join(_num(ms[lb]["sharpe"]) for lb, *_ in SPEC)
                 + f" | {best} |")
    wins = {lb: sum(1 for d in by_code.values()
                    if max(("日频", "周频", "月频"), key=lambda x: d["m"][x]["sharpe"]) == lb)
            for lb, *_ in SPEC}
    L += [
        "",
        f"- 逐标的夏普最优档计数：日频 {wins['日频']} / 周频 {wins['周频']} / 月频 {wins['月频']}"
        f"（共 {len(by_code)} 只）。",
        "> 「最优档」按日/周/月三档中逐标的夏普最高者判定（不含基准）；模拟结果，非投资建议。",
        "",
    ]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
