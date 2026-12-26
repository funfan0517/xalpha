# -*- coding: utf-8 -*-
"""阶段三绘图：doc/_strategy_rule.md（完整版/新版对比规则）四策略同尺图。

按 doc/_strategy_rule.md §14.3：四策略同尺净值（起点归 1）——
基准策略(灰虚线) / 波动层策略(蓝) / 最优单体策略(橙) / 最优组合策略(紫，沿用单体时点线)；
每标的一张单图 + 一张多标的总览网格（末格放「Δ夏普排序：最优组合 vs 基准，选择段」）。
样式与 strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py 一致。

口径：只出**开波动层**口径（自适应波动层叠加基准）。

数据来源：rule_full/_rule_full.jsonl（判定字段）+ _frozen_load_index 指数口径最新已收盘快照（每日刷新，不冻结）。
行情与信号均为 31 只行业主题 ETF 对应的场内指数（价格指数，不含分红；成交量=成分股合计口径），
非 ETF 实盘口径。四条曲线的逐日仓位由同一批 _sig9 信号 + _rule_compare 的 step/7日FIFO 执行层重算，
与阶段一、二完全同尺；组合项按 JSONL 的 candidate + components 重建。

产物（相对 rule_full/daily 目录 charts/）：_curves_{code}_{行业}.png、_curves_grid.png；
并在 rule_full/_rule_full.md 末尾追加「## 阶段三 · 四策略同尺图」一节。

用法：由 rule_full/_rule_full.py 在 main() 末尾调用；也可单独 python _rule_plot.py。
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", message="AutoDateLocator was unable to pick")

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))            # research
_RULE = os.path.join(_HERE, "rule_full")
for _p in (_HERE, _RULE, os.path.dirname(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import index_load  # noqa: E402

BH = S.BH
CURVE_ROLES = ("基准策略", "波动层策略", "最优单体策略", "最优组合策略")
CURVE_STYLES = {
    "基准策略": ("#8a8a8a", 1.25, "--"),
    "波动层策略": ("#2b7bba", 1.55, "-"),
    "最优单体策略": ("#d9822b", 1.70, "-"),
    "最优组合策略": ("#7b52ab", 1.95, "-"),
}
CURVE_LABELS = {
    "基准策略": "基准策略（指数买入持有）",
    "波动层策略": "波动层策略（叠加基准）",
    "最优单体策略": "最优单体策略",
    "最优组合策略": "最优组合策略",
}


def _stage3_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _pct_pos(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.1f}%"


def _sgn(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _safe_fn(s):
    """行业名落到文件名：空白/斜杠等非法字符压成下划线，避免文件名歧义。"""
    return re.sub(r'[\\/:*?"<>|\s]+', "_", str(s)).strip("_")


# ---------------------------------------------------------------- 组合仓位重建
def _rot(raw, px, comps):
    """月末切到过去 252 日同尺夏普最高成分；决策收盘已知 → 次日起生效（完整版口径）。"""
    idx = px.index
    n = len(idx)
    hs = [RC.execute(raw[nm], px) for nm in comps]
    ret = px.pct_change().fillna(0.0)
    comp_r = [h * ret + (1.0 - h) * RC.CASH_D for h in hs]
    me = {i for i in range(n - 1)
          if (idx[i].year, idx[i].month) != (idx[i + 1].year, idx[i + 1].month)}
    cur, out = 0, pd.Series(0.0, index=idx)
    for i in range(n):
        if (i - 1) in me and i >= RC.TD:
            sc = []
            for rr in comp_r:
                w = rr.iloc[i - RC.TD:i]
                v = w.std(ddof=1) * math.sqrt(RC.TD)
                ann = float((1.0 + w).prod() - 1.0)
                sc.append((ann - RC.CASH_ANNUAL) / v if v > 0 else -np.inf)
            cur = int(np.argmax(sc))
        out.iloc[i] = raw[comps[cur]].iloc[i]
    return out


def _sw(raw, px, comps, gsel):
    """MA200 上方用 A，下方用选择段平均仓位最低成分；闸门滞后一期。"""
    perf = {nm: RC.Perf(RC.execute(raw[nm], px), px) for nm in comps}
    lo = min(comps, key=lambda nm: perf[nm].metrics(gsel)["expo"])
    gate = (px > px.rolling(200, min_periods=200).mean()).astype(float).shift(1).fillna(1.0)
    return (raw[comps[0]] * gate + raw[lo] * (1.0 - gate)).clip(0, 1)


def _combo_raw(cand, comps, raw, px, s2row, gsel):
    """完整版组合候选的逐日仓位（成分已过 10pp step + 7 日锁仓，此处融合在 step 之前）。"""
    A = raw[comps[0]]
    B = raw[comps[1]] if len(comps) > 1 else A
    C = raw[comps[2]] if len(comps) > 2 else A
    if cand in ("E2", "E2_AB"):
        return (A + B) / 2.0
    if cand in ("E3", "E3_ABC"):
        return (A + B + C) / 3.0
    if cand == "MIN2":
        return pd.Series(np.minimum(A, B), index=px.index)
    if cand == "MAX2":
        return pd.Series(np.maximum(A, B), index=px.index)
    if cand == "ROT":
        return _rot(raw, px, comps)
    if cand == "SW":
        return _sw(raw, px, comps, gsel)
    if cand.startswith("CAP_A_TV"):
        tv = int(cand[-2:]) / 100.0
        return (A * RC.vol_cap(px, tv)).clip(0, 1)
    if cand == "LAYER_A":
        ft = s2row.get("frozen_tv") or (0.20, 0.10)
        hi, lo = float(ft[0]), float(ft[1])
        return (A * RC.adaptive_scale(px, hi, lo)).clip(0, 1)
    if cand == "XC_A":
        return (A * RC.golden_mask(px)).clip(0, 1)
    return A


# ---------------------------------------------------------------- 四曲线构建（开波动层）
def build_curves(code, r, lk, s1, s2):
    """返回 dict(px, roles={role: (h, nav, meta)}, dsel, cutoff)；波动层恒为开层叠加基准。"""
    close = S.base._arr(lk[code]["close"])
    dates = lk[code]["dates"]
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    px = pd.Series(close, index=idx, dtype="float64")
    sigs = S.sig_set_v20(close, r, code, dates)
    raw = {lb: pd.Series(np.asarray(v, float), index=idx).shift(1).fillna(0).clip(0, 1)
           for lb, v in sigs.items()}
    n = len(px) - RC.W
    _segs, hold, cut = RC.seg_edges(n)
    gsel = (RC.W, RC.W + cut)

    # 基线（恒持）
    h_bh = RC.execute(pd.Series(1.0, index=idx), px)

    # 波动层叠加基准：TV 参数与 v20 同源（TV_BY_LEG 逐标权威配置，2026-12-21 用户指定）
    hi, lo = S.V20_VL.tv_pair(code, S.V20_VL.params())
    h_vol = RC.execute((pd.Series(1.0, index=idx) * RC.adaptive_scale(px, hi, lo)).clip(0, 1), px)

    # 最优单体：本标的配置级按选择段 ΔSharpe 最高（无配置级则买入持有）
    conf = [x for x in s1 if x.get("code") == code and x["tier"] == "配置"]
    srow = max(conf, key=lambda x: x["delta_full"]) if conf else None
    single_label = srow["label"] if srow else BH
    h_single = RC.execute(raw[single_label], px)

    # 最优组合：本标的阶段二采纳项；无则沿用最优单体（虚线）
    arow = next((x for x in s2 if x.get("code") == code and x["tier"] == "采纳"), None)
    inherited = arow is None
    if inherited:
        h_combo, combo_short = h_single, single_label
    else:
        comps = arow["components"]
        cr = _combo_raw(arow["candidate"], comps, raw, px, arow, gsel)
        h_combo, combo_short = RC.execute(cr.clip(0, 1), px), arow["candidate"]

    role_h = {"基准策略": h_bh, "波动层策略": h_vol,
              "最优单体策略": h_single, "最优组合策略": h_combo}
    roles = {}
    for role, h in role_h.items():
        perf = RC.Perf(h, px)
        nav = (1.0 + perf.r).cumprod()
        nav = nav.iloc[RC.W:] / nav.iloc[RC.W]
        m = perf.metrics(gsel)
        roles[role] = dict(h=h, nav=nav, today=float(h.iloc[-1]), metrics=m)
    roles["最优组合策略"]["inherited"] = inherited
    roles["最优组合策略"]["short"] = combo_short
    roles["最优单体策略"]["short"] = single_label
    roles["波动层策略"]["short"] = f"TV{int(hi*100)}/{int(lo*100)}"
    for role in roles:
        roles[role]["cutoff"] = str(dates[-1])[:10]
    dsel = (roles["最优组合策略"]["metrics"]["sharpe"]
            - roles["基准策略"]["metrics"]["sharpe"])
    return dict(px=px, roles=roles, dsel=dsel, cutoff=str(dates[-1])[:10])


# ---------------------------------------------------------------- 绘图
def _curve_nav(role, rd, px):
    nav = rd["nav"].reindex(px.index[RC.W:]).ffill()
    if nav is None or len(nav) == 0:
        return None
    color, lw, ls = CURVE_STYLES[role]
    if role == "最优组合策略" and rd.get("inherited"):
        ls = ":"
    lab = CURVE_LABELS[role]
    if role in ("最优单体策略", "最优组合策略"):
        lab += f"（{rd.get('short', '')}）"
    if role == "最优组合策略" and rd.get("inherited"):
        lab += "·沿用最优单体"
    lab += f" · 今日 {_pct_pos(rd.get('today'))}"
    m = rd.get("metrics") or {}
    shp = m.get("sharpe")
    shp_s = "—" if shp is None or not np.isfinite(shp) else f"{shp:.2f}"
    lab += (f"\n夏普 {shp_s} / 年化 {_pct_pos(m.get('ann'))} / "
            f"回撤 {_pct_pos(m.get('mdd'))}")
    return nav, color, lw, ls, lab


def plot_single(name, code, b, out_png):
    plt = _stage3_plt()
    import matplotlib.dates as mdates
    px = b["px"]
    fig, ax = plt.subplots(figsize=(12.8, 6.8))
    for role in CURVE_ROLES:
        got = _curve_nav(role, b["roles"][role], px)
        if got:
            nav, color, lw, ls, lab = got
            ax.plot(nav.index, nav.to_numpy(), color=color, lw=lw, ls=ls, label=lab)
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title(f"{name}（{code}）· 四策略同尺净值走势（开波动层 · 指数口径）\n"
                 f"行情截止 {b['cutoff']} · 预热 300 根后的统计窗口 · 起点归 1 · 选择段70%/留出段30%",
                 fontsize=13, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # 短样本窗口 AutoDateLocator 选 interval 告警，无碍
        loc = mdates.AutoDateLocator(maxticks=10)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_xlim(px.index[RC.W], px.index[-1])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8.2, frameon=False, loc="upper left")
    fig.text(0.012, 0.015,
             "同尺口径：7 日锁仓 + 10pp 幅度阈值；空仓按年化 1.40% 货基计息；"
             "T 日收盘决策→次日收益；灰线=同窗口指数买入持有基准（价格指数，不含分红）；"
             "模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=130, facecolor="white")
    plt.close(fig)


def plot_grid(items, out_png, ncol=4):
    """items: [(code, name, b), ...]；末格放 Δ夏普排序。"""
    plt = _stage3_plt()
    import matplotlib.dates as mdates
    nrow = int(math.ceil((len(items) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.9 * nrow + 1.6))
    axes = np.atleast_1d(axes).ravel()
    rank = []
    for ax, (code, name, b) in zip(axes, items):
        px = b["px"]
        for role in CURVE_ROLES:
            got = _curve_nav(role, b["roles"][role], px)
            if got:
                nav, color, lw, ls, _lab = got
                ax.plot(nav.index, nav.to_numpy(), color=color, lw=lw, ls=ls)
        ax.axhline(1.0, color="#cccccc", lw=0.7, ls=":")
        cb = b["roles"]["最优组合策略"]["metrics"]
        bs = b["roles"]["基准策略"]["metrics"]
        dsh = b["dsel"]
        csh = "—" if cb["sharpe"] is None or not np.isfinite(cb["sharpe"]) else f"{cb['sharpe']:.2f}"
        bsh = "—" if bs["sharpe"] is None or not np.isfinite(bs["sharpe"]) else f"{bs['sharpe']:.2f}"
        ax.set_title(f"{name}（{code}）\n"
                     f"组合 {_pct_pos(cb['ann'])}/回撤 {_pct_pos(cb['mdd'])}/夏普 {csh}"
                     f" · Δ {_sgn(dsh)}\n"
                     f"基准 {_pct_pos(bs['ann'])}/回撤 {_pct_pos(bs['mdd'])}/夏普 {bsh}",
                     fontsize=8.1, loc="left", color="#1b2b3a")
        ax.set_ylabel("净值（起点=1）", fontsize=7.8)
        ax.grid(ls="--", lw=0.5, alpha=0.3)
        ax.tick_params(labelsize=7.0)
        span_y = (px.index[-1] - px.index[RC.W]).days / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(
            base=5 if span_y > 15 else (2 if span_y > 8 else 1)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(px.index[RC.W], px.index[-1])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        today = b["roles"]["最优组合策略"]["today"]
        rank.append((name, dsh, today))

    spare = list(axes[len(items):])
    if spare:
        ax = spare[0]
        ax.axis("off")
        lines = ["Δ夏普排序（最优组合 vs 基准，选择段）", ""]
        for i, (name, dsh, today) in enumerate(sorted(rank, key=lambda x: -x[1]), 1):
            verdict = "净增益" if dsh >= 0.10 else ("≈噪声" if dsh >= 0 else "负贡献")
            lines.append(f"{i}. {name:8s} {_sgn(dsh)}  今日 {_pct_pos(today)}  {verdict}")
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=7.6,
                color="#1b2b3a", linespacing=1.5, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")

    fig.suptitle("四策略同尺净值 · 总图（开波动层 · 指数口径；完整版规则；"
                 "各标的预热 300 根后起点归 1；短样本标的从自身首根起）",
                 x=0.012, ha="left", y=0.985, fontsize=12.5, color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.014,
             "口径：基准=指数买入持有 / 波动层叠加基准 / 最优单体 / 最优组合同尺对比；"
             "指数口径（价格指数，不含分红）；7 日锁仓 + 10pp 阈值 + 空仓 1.40% 货基；"
             "起点归 1；T+1 信号；模拟结果，非投资建议。",
             fontsize=7.2, color="#5b6b7a", linespacing=1.5, va="bottom")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.885, bottom=0.125,
                        hspace=0.52, wspace=0.24)
    handles, labels = [], []
    grid_labels = {"基准策略": "基准（指数买入持有）", "波动层策略": "波动层（叠加基准）",
                   "最优单体策略": "最优单体", "最优组合策略": "最优组合"}
    for role in CURVE_ROLES:
        color, lw, ls = CURVE_STYLES[role]
        handles.append(plt.Line2D([0], [0], color=color, lw=lw, ls=ls))
        labels.append(grid_labels[role])
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.052),
               fontsize=8.0, frameon=False, ncol=4)
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=125, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- 入口
def plot_stage3(s1, s2, ind, lk, names, append_md=True):
    """给 rule_full 补阶段三：每标的单图 + 总览网格（仅开波动层口径）。"""
    rule_dir = os.path.join(_HERE, "rule_full")
    chart_dir = os.path.join(rule_dir, "daily", "charts")
    meta = {x["code"]: x for x in S._pool.rows()}
    name_of = names or S.names(meta)
    theme_of = {c: meta.get(c, {}).get("theme", "") or name_of.get(c, c) for c in meta}
    built = {}
    for code in ind:
        try:
            b = build_curves(code, ind[code], lk, s1, s2)
        except Exception as e:  # noqa: BLE001
            print(f"[rule_plot] skip {code}: {type(e).__name__}: {e}")
            continue
        built[code] = b
        nm = name_of.get(code, code)
        theme = theme_of.get(code, nm)
        plot_single(nm, code, b,
                    os.path.join(chart_dir, f"_curves_{code}_{_safe_fn(theme)}.png"))

    items = [(c, name_of.get(c, c), b) for c, b in built.items()]
    gname = "_curves_grid.png"
    plot_grid(items, os.path.join(chart_dir, gname))

    if append_md:
        md = os.path.join(rule_dir, "_rule_full.md")
        L = ["", "## 阶段三 · 四策略同尺图", ""]
        L.append(f"![四策略同尺净值总图](daily/charts/{gname})")
        L.append("")
        L.append(f"> 开波动层口径总图 `daily/charts/{gname}`；每标的单图 `daily/charts/_curves_<代码>_<行业>.png`。"
                 "四条曲线与阶段一、二同尺同源，起点归 1。"
                 "**指数口径**：行情与信号取对应行业指数（价格指数，不含分红）；灰线=指数买入持有基准。")
        L.append("")
        L.append("| 标的 | 基准今日 | 波动层今日 | 最优单体今日 | 最优组合今日 | 组合Δ夏普(选择段) |")
        L.append("|---|---|---|---|---|---|")
        for code, nm, b in items:
            rr = b["roles"]
            L.append("| " + " | ".join([nm,
                      _pct_pos(rr["基准策略"]["today"]), _pct_pos(rr["波动层策略"]["today"]),
                      _pct_pos(rr["最优单体策略"]["today"]), _pct_pos(rr["最优组合策略"]["today"]),
                      _sgn(b["dsel"])]) + " |")
        L.append("")
        L.append("图注：7 日锁仓（破锁才收 1.5%）+ 10pp 幅度阈值 + 空仓 1.40% 货基；"
                 "灰线=同窗口指数买入持有基准；T 日收盘决策→次日收益；"
                 "「最优组合」沿用最优单体时用点线标注；模拟结果，非投资建议。")
        L.append("")

        # 按最优策略总夏普（选择段绝对夏普）降序的逐标的汇总：恒持基准 / 波动层基准 / 最优策略
        def _mcell(m):
            return "/".join([_sgn(m["sharpe"]), _pct_pos(m["ann"]), _pct_pos(m["mdd"]),
                             _pct_pos(m["expo"]), f"{m['tpy']:.0f}"])

        ranked = sorted(items, key=lambda t: t[2]["roles"]["最优组合策略"]["metrics"]["sharpe"],
                        reverse=True)
        srows = []
        for code, nm, b in ranked:
            rr = b["roles"]
            hi = rr["最优组合策略"]
            srows.append([nm, hi["short"],
                          _mcell(rr["基准策略"]["metrics"]),
                          _mcell(rr["波动层策略"]["metrics"]),
                          _mcell(hi["metrics"]),
                          _sgn(hi["metrics"]["sharpe"] - rr["基准策略"]["metrics"]["sharpe"])])
        L += ["", "### 逐标的策略总览（按最优策略总夏普降序）", ""]
        L.append("> 每格口径 = 夏普/年化/MDD/暴露/换手（年）；夏普为选择段**绝对**夏普，"
                 "非 Δ（基准的 Δ 恒为 0，无法据之排序）。最优策略 = 阶段二采纳项，无则沿用最优单体。")
        L.append("")   # 引用块与表格间必须空行，否则整表被 markdown 吞进引用块
        L.append("| 标的 | 最优策略 | 恒持基准(夏普/年化/MDD/暴露/换手) | 波动层基准(同口径) | "
                 "最优策略(同口径) | 最优−基准夏普 |")
        L.append("|---|---|---|---|---|---|")
        for row in srows:
            L.append("| " + " | ".join(row) + " |")
        L.append("")

        with io.open(md, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(L) + "\n")

    print(f"[rule_plot] {len(built)} 标的开波动层单图 + 1 张总图 → {chart_dir}")
    return built


def _cli():
    ind, lk, _meta = index_load()
    jl = os.path.join(_HERE, "rule_full", "_rule_full.jsonl")
    with io.open(jl, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]
    meta = {x["code"]: x for x in S._pool.rows()}
    plot_stage3(s1, s2, ind, lk, S.names(meta), append_md=False)


if __name__ == "__main__":
    _cli()
