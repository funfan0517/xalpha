# -*- coding: utf-8 -*-
"""V20 回测口径 · 日频 / 周频 / 月频 / 买入持有基准 四档对比图。

**两面板（同池同口径：近三年固定池 49 只，剔除 2023-12-22 后上市的 3 只新标的）**：
1. 上图 = 固定池 49 只标的在四档下的**等权组合净值曲线**（各腿按 `backtest.py` 完全相同的
   费率口径逐只跑 `vl.run_leg` → 起点归 1 → 共同日历交集上等权平均，起点归 1）；
   右下表给出组合层年化 / 最大回撤 / 夏普 / 平均仓位 / Calmar / 累计收益；
2. 下图 = `backtest/_v20_vol_layer_bt.jsonl` 中四档**同池逐标的指标均值**
   （年化 / 最大回撤 / 夏普 / 平均仓位）分组柱状图，与 `_v20_vol_layer_bt.md` 逐标的表同源。

四档对应 jsonl 的 `variant`：
- 日频 = `**V20 默认：ER10/20 逐标的覆盖（40 只）+ 5日死区**`（`TRIGGER="daily"`）
- 周频 = `周末定仓`（`TRIGGER="week"`，`TV_BY_LEG_WEEK`）
- 月频 = `月末定仓`（`TRIGGER="month"`，`TV_BY_LEG_MONTH`）
- 基准 = `买入持有`（零费、恒满仓）

产物（相对本文件）：`_v20_freq_compare.png` / `_v20_freq_compare.md`。
用法：python strategies/tech_indicators/v20_vol_layer/backtest/_plot_freq_compare.py
机械规则输出，非投资建议。
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date
from functools import lru_cache

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V20 = os.path.dirname(_HERE)
for _p in (_V20, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# 清同名模块，确保 `import data` 解析到 v20_vol_layer/data.py（仓库有 5 个同名 data.py）
for _k in ("data", "rule", "engine", "vol_layer"):
    sys.modules.pop(_k, None)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vol_layer as vl  # noqa: E402

OUT_PNG = os.path.join(_HERE, "_v20_freq_compare.png")
OUT_MD = os.path.join(_HERE, "_v20_freq_compare.md")
BT_JSONL = os.path.join(_HERE, "_v20_vol_layer_bt.jsonl")

SPEC = [
    ("日频", "**V20 默认：ER10/20 逐标的覆盖（40 只）+ 5日死区**", "daily", "#7b52ab", "-"),
    ("周频", "周末定仓", "week", "#0f766e", "-"),
    ("月频", "月末定仓", "month", "#d97706", "-"),
    ("基准", "买入持有", "bh", "#8a8a8a", "--"),
]
FIELDS = [
    ("ann", "年化", "pct"),
    ("mdd", "最大回撤", "pct"),
    ("sharpe", "夏普", "num"),
    ("expo", "平均仓位", "pct"),
]
FIXED_START = pd.Timestamp("2023-12-22")
EXCLUDED = ("159218", "159326", "159566")   # 卫星 / 电网设备 / 储能电池：后上市，不足近三年


@lru_cache(maxsize=1)
def fixed_pool():
    """近三年可比固定池（49 只）= 全池 52 只剔除 3 只后上市新标的。"""
    return [k for k in vl.POOL if k not in EXCLUDED]


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _fmt(x, kind):
    return _pct(x) if kind == "pct" else _num(x)


def leg_fee(leg):
    """与 `backtest.py::leg_fee` 完全一致：场外基金腿 7 日内赎回 1.5%，其余 0。"""
    otc = "场外" in str(vl.rule.LEGS[leg].get("venue", ""))
    return dict(cost=0.0,
                redeem_fee=vl.OTC_REDEEM_FEE if otc else None,
                redeem_days=vl.OTC_REDEEM_DAYS if otc else None)


def bt_means():
    """读回测 jsonl 四档，返回 {档位标签: {指标: 近三年固定池逐标的均值}}。"""
    pool = set(fixed_pool())
    by_variant = {v: [] for _, v, _, _, _ in SPEC}
    with open(BT_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("variant") in by_variant and d.get("leg") in pool:
                by_variant[d["variant"]].append(d)
    out = {}
    for label, variant, _, _, _ in SPEC:
        rows = by_variant[variant]
        assert len(rows) == len(pool), (label, len(rows), len(pool))
        out[label] = {k: float(np.mean([float(r[k]) for r in rows]))
                      for k, _nm, _kind in FIELDS}
        out[label]["calmar"] = float(np.mean([float(r["calmar"]) for r in rows]))
    return out


def portfolio_curves():
    """按四档重算近三年固定池等权组合净值（共同日历交集，起点归 1）。"""
    pool = fixed_pool()
    navs = {leg: vl.load_nav(leg) for leg in pool}
    idx = pd.DatetimeIndex(sorted(set.intersection(*[set(s.index) for s in navs.values()])))
    idx = idx[idx >= FIXED_START]
    px = {lab: pd.DataFrame(index=idx, columns=pool, dtype="float64")
          for lab, _v, _t, _c, _ls in SPEC}
    st = {lab: pd.DataFrame(index=idx, columns=pool, dtype="float64")
          for lab, _v, _t, _c, _ls in SPEC}
    for leg in pool:
        nav = navs[leg]
        fee = leg_fee(leg)
        for label, _variant, trig, _color, _ls in SPEC:
            if trig == "bh":
                nv = nav / nav.iloc[0]
                s = pd.Series(1.0, index=nav.index, dtype="float64")
            else:
                _nav, s, _dec = vl.build(leg, TRIGGER=trig)
                nv = vl.run_leg(s, nav, cost=fee["cost"],
                                redeem_fee=fee["redeem_fee"], redeem_days=fee["redeem_days"])
                nv = nv / nv.iloc[0]
            px[label][leg] = nv.reindex(idx).astype(float)
            st[label][leg] = s.reindex(idx).astype(float)
    out = {}
    for label, _variant, _trig, _color, _ls in SPEC:
        nav = px[label].mean(axis=1)
        nav = nav / nav.iloc[0]      # 共同起点归 1（各腿在各自完整历史上已先归一）
        m = vl.perf(nav)
        m["calmar"] = vl.calmar(nav)
        m["expo"] = float(st[label].to_numpy().mean())
        out[label] = dict(nav=nav, **m)
    return idx, out


def _plot(idx, curves, means):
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

    for label, _variant, _trig, color, ls in SPEC:
        ax.plot(idx, curves[label]["nav"].to_numpy(), color=color, lw=1.9 if label != "基准" else 1.5,
                ls=ls, label=label)
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=9.0, frameon=False, loc="upper left", ncol=4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"四档等权组合净值（近三年固定池 {len(fixed_pool())} 只 · 共同日历交集 · 费率同 backtest.py）",
                 fontsize=10.5, loc="left", color="#1b2b3a", pad=8)

    # 右下角：四档组合层指标对照表
    tbl = ax.table(
        cellText=[
            [label, _pct(curves[label]["ann"]), _pct(curves[label]["mdd"]),
             _num(curves[label]["sharpe"]), _pct(curves[label]["expo"]),
             _num(curves[label]["calmar"]), _pct(curves[label]["cum"])]
            for label, _v, _t, _c, _ls in SPEC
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
            cell.set_facecolor("#ffffff" if r % 2 else "#f7f7f7")
            cell.get_text().set_color("#1b2b3a")
            if c == 0:
                cell.get_text().set_weight("bold")

    # 下排：jsonl 同池逐标的指标均值（四档对比）
    x = np.arange(len(SPEC))
    for a, (key, title, kind) in zip(sub, FIELDS):
        vals = [means[label][key] for label, *_ in SPEC]
        colors = [c for _l, _v, _t, c, _ls in SPEC]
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

    fig.text(0.012, 0.968,
             f"V20 ER 自适应波动层 · 日频 / 周频 / 月频 / 买入持有基准 对比"
             f"（近三年固定池 {len(fixed_pool())} 只 · {str(idx[0])[:10]} ~ {str(idx[-1])[:10]}）",
             fontsize=14, color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.941,
             "上图 = 固定池等权组合净值（费率同 backtest.py：场外 7 日内赎回 "
             f"{vl.OTC_REDEEM_FEE:.1%}，其余 0；空仓货基 {vl.CASH_ANNUAL:.2%}；252 交易日年化）；"
             f"下图 = backtest/_v20_vol_layer_bt.jsonl 四档同池 {len(fixed_pool())} 只逐标的均值"
             "（剔除 3 只后上市标的）。",
             fontsize=8.2, color="#475569")
    fig.text(0.012, 0.014,
             "V20 无涨跌方向判断（ER 只判趋势纯度）；逐标的独立，不存在单一组合仓位；"
             "组合层曲线为本图观察口径，完整逐标的表见 backtest/_v20_vol_layer_bt.md。"
             "模拟结果，非投资建议。",
             fontsize=7.8, color="#64748b")
    fig.savefig(OUT_PNG, dpi=130, facecolor="white")
    plt.close(fig)


def _write_md(idx, curves, means):
    L = [
        "# V20 回测 · 日频 / 周频 / 月频 / 基准对比",
        "",
        f"> 生成 {date.today()}；近三年固定池 {len(fixed_pool())} 只标的"
        f"（全池 {len(vl.POOL)} 只剔除 3 只后上市新标的："
        + "、".join(vl.rule.LEGS[k]["name"] for k in EXCLUDED) + "）；上图组合净值共同日历 "
        f"{str(idx[0])[:10]} ~ {str(idx[-1])[:10]}；费率口径同 `backtest.py`"
        f"（场外基金持有不足 {vl.OTC_REDEEM_DAYS} 个自然日卖出 {vl.OTC_REDEEM_FEE:.1%}，"
        f"其余买卖 0；空仓按货基 {vl.CASH_ANNUAL:.2%} 计息，252 交易日年化）。",
        "> 组合层净值 = 各腿按对应档位跑 `vl.run_leg` 后起点归 1、在共同日历上等权平均"
        "（观察口径，非策略生产组合）；下图与逐标的均值直接读 `_v20_vol_layer_bt.jsonl`。"
        "模拟结果，非投资建议。",
        "",
        f"![V20 四档对比](./{os.path.basename(OUT_PNG)})",
        "",
        "## 一、组合层（固定池等权 · 共同日历）",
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
        f"## 二、同池逐标的均值（`_v20_vol_layer_bt.jsonl` · {len(fixed_pool())} 只）",
        "",
        "| 档位 | 年化 | 最大回撤 | 夏普 | 平均仓位 | Calmar |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, *_ in SPEC:
        m = means[label]
        L.append(f"| {label} | {_pct(m['ann'])} | {_pct(m['mdd'])} | {_num(m['sharpe'])} | "
                 f"{_pct(m['expo'])} | {_num(m['calmar'])} |")
    L += [
        "",
        "> 逐标的均值按各腿自身样本（起点参差，英/德/日指数约 4 年、部分行业 ETF 约 5 年）"
        "等权平均，与组合层口径不同；跨标的绝对值不可直接比。",
        "> 机械规则输出，**非投资建议**。",
        "",
    ]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))


def main():
    means = bt_means()
    idx, curves = portfolio_curves()
    _plot(idx, curves, means)
    _write_md(idx, curves, means)
    print("图:", OUT_PNG)
    print("报告:", OUT_MD)
    print(f"组合层（{str(idx[0])[:10]}~{str(idx[-1])[:10]}）：")
    for label, *_ in SPEC:
        c = curves[label]
        print(f"  {label}: 年化 {_pct(c['ann'])} · 回撤 {_pct(c['mdd'])} · "
              f"夏普 {_num(c['sharpe'])} · 仓位 {_pct(c['expo'])} · Calmar {_num(c['calmar'])}")


if __name__ == "__main__":
    main()
