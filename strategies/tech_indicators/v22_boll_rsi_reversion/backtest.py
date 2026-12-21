# -*- coding: utf-8 -*-
"""v22 回测入口 · 家族全池 ETF（优化版为主口径，视频原版做对照）。

标的池 = 家族统一池 `../_pool.py`（`data/reference/_universe.md` 第三类 A 股行业主题，2026-12-11 起 31 只）。
默认口径 = `engine.PARAMS`（RSI20 + 无止损，见 `research/_optimize.md`）；
对照 = `engine.PARAMS_BASE`（视频原版 RSI14 + 10% 止损）。

用法：`python strategies/tech_indicators/v22_boll_rsi_reversion/backtest.py`
产物：`backtest/_v22_bt.md` / `.jsonl`。机械规则输出，非投资建议。
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import data as _data      # noqa: E402
import engine             # noqa: E402

OUTDIR = os.path.join(_HERE, "backtest")
MD = os.path.join(OUTDIR, "_v22_bt.md")
JSONL = os.path.join(OUTDIR, "_v22_bt.jsonl")
SPLIT = "2018-01-01"
YEARS = list(range(2018, 2027))   # _long_klines.json 自 2015 起，逐年表从 2018 起


def bh_nav(data):
    """第三类 ETF 等权买入持有：每只 1/n，上市前该份睡现金。"""
    codes = [k for k in data]
    n = len(codes)
    idx = sorted({x for k in codes for x in data[k].index})
    acc = pd.Series(0.0, index=pd.DatetimeIndex(idx))
    for k in codes:
        s = data[k].astype("float64").dropna()
        norm = s / s.iloc[0]
        acc = acc.add(norm.reindex(acc.index).ffill().fillna(1.0), fill_value=0.0)
    return (acc / n).rename("bh")


def _pct(x):
    return f"{x:+.2%}" if np.isfinite(x) else "—"


def _trim(nav, trades):
    """把净值裁到「首笔成交起」：3 年上市过滤 + 2015 数据起点会让前面空仓多年，
    不裁的话年化被无意义的 0 收益期稀释。"""
    if trades:
        d0 = min(pd.Timestamp(t["entry_date"]) for t in trades)
        return nav.loc[nav.index >= d0]
    return nav


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    data = _data.load()
    codes = list(data)
    print(f"loaded {len(codes)} 只家族全池 ETF", flush=True)

    # ---- 主口径（优化版）
    tr, nav = engine.simulate(data)
    nav_eff = _trim(nav, tr)
    bh = bh_nav(data).reindex(nav_eff.index).ffill()
    m, mb = engine.perf(nav_eff), engine.perf(bh)
    ts = engine.trade_stats(tr)

    # ---- 对照（视频原版）
    tr_b, nav_b = engine.simulate(data, p=engine.PARAMS_BASE)
    nav_b_eff = _trim(nav_b, tr_b)
    mb_b, ts_b = engine.perf(nav_b_eff), engine.trade_stats(tr_b)

    # ---- 逐票（优化版）
    rows = []
    for k in codes:
        # 逐票横截面口径：max_pos=1（单票满仓），与家族「每标的一行」一致；
        # 组合层仍用 PARAMS.max_pos=15（见下方 simulate 全池）。
        tk, nk = engine.simulate({k: data[k]}, p=dict(engine.PARAMS, max_pos=1))
        # 横截面口径（2026-12-11 与家族统一）：全历史、第 61 根起，不裁到首笔成交。
        # 报告里的逐票表仍用 _trim（首笔成交起），避免空仓期稀释年化。
        nk_full = nk.iloc[60:] if len(nk) > 61 else nk
        bh_full = (data[k] / data[k].iloc[0]).reindex(nk_full.index).ffill()
        mk_full, bk_full = engine.perf(nk_full), engine.perf(bh_full)
        if tk:
            nk = _trim(nk, tk)
            bh_k = (data[k] / data[k].iloc[0]).reindex(nk.index).ffill()
            mk, bk = engine.perf(nk), engine.perf(bh_k)
            s0, s1 = nk.index[0], nk.index[-1]
        else:
            bh_k = (data[k] / data[k].iloc[0])
            mk = dict(ann=0.0, mdd=0.0, cum=0.0, sharpe=0.0)
            bk = engine.perf(bh_k)
            s0, s1 = data[k].index[0], data[k].index[-1]
        rows.append(dict(code=k, theme=_data.META[k]["theme"], name=_data.META[k]["name"],
                         start=str(s0.date()), end=str(s1.date()),
                         m=mk, b=bk, st=engine.trade_stats(tk),
                         m_full=mk_full, b_full=bk_full))

    # ---- 样本外
    tr_o, nav_o = engine.simulate(data, start=SPLIT)
    m_o, ts_o = engine.perf(nav_o), engine.trade_stats(tr_o)
    tr_bo, nav_bo = engine.simulate(data, p=engine.PARAMS_BASE, start=SPLIT)
    m_bo = engine.perf(nav_bo)
    bh_o = bh_nav(data)
    bh_o = bh_o.loc[bh_o.index >= pd.Timestamp(SPLIT)]
    mb_o = engine.perf(bh_o)

    # ---- 逐年（优化版 + 原版）
    year_rows = []
    for y in YEARS:
        ty, ny = engine.simulate(data, start=f"{y}-01-01", end=f"{y}-12-31")
        s = engine.trade_stats(ty)
        if not s["n"]:
            year_rows.append(dict(year=y, n=0, ret=np.nan, bh=np.nan, base=np.nan,
                                  win=np.nan, pair=np.nan))
            continue
        bhy = bh_nav(data)
        bhy = bhy.loc[(bhy.index >= pd.Timestamp(f"{y}-01-01")) &
                      (bhy.index <= pd.Timestamp(f"{y}-12-31"))]
        _, ny_b = engine.simulate(data, p=engine.PARAMS_BASE,
                                  start=f"{y}-01-01", end=f"{y}-12-31")
        year_rows.append(dict(year=y, n=s["n"], ret=engine.perf(ny)["cum"],
                              bh=engine.perf(bhy)["cum"], base=engine.perf(ny_b)["cum"],
                              win=s["win"], pair=s["pair_win"]))
    good = [r for r in year_rows if np.isfinite(r["ret"]) and np.isfinite(r["bh"])]
    year_win = float(np.mean([r["ret"] > 0 for r in good])) if good else 0.0
    year_pair = float(np.mean([r["ret"] > r["bh"] for r in good])) if good else 0.0

    # ---- JSONL
    row = dict(
        strategy="v22", name="家族全池 ETF · BOLL20/2 + RSI20 超跌均值回归（优化版）",
        status="用户视频口径 + 2026-12-10 优化 · 未稳定 · 只回测",
        pool=f"家族统一池（_pool.py 第三类，{len(codes)} 只）",
        caliber="优化版 RSI20 / 无止损（PARAMS）；对照视频原版 RSI14 / 10% 止损（PARAMS_BASE）",
        start=str(nav_eff.index[0].date()), end=str(nav_eff.index[-1].date()), codes=len(codes),
        ann=round(m["ann"], 4), mdd=round(m["mdd"], 4), sharpe=round(m["sharpe"], 3),
        cum=round(m["cum"], 4), trades=ts["n"], win=round(ts["win"], 4), med=round(ts["med"], 4),
        pair_win=round(ts["pair_win"], 4), excess_med=round(ts["excess"], 4),
        bh_ann=round(mb["ann"], 4), bh_mdd=round(mb["mdd"], 4), bh_cum=round(mb["cum"], 4),
        base_ann=round(mb_b["ann"], 4), base_mdd=round(mb_b["mdd"], 4),
        base_cum=round(mb_b["cum"], 4), base_win=round(ts_b["win"], 4),
        oos_ann=round(m_o["ann"], 4), oos_mdd=round(m_o["mdd"], 4), oos_cum=round(m_o["cum"], 4),
        oos_bh_ann=round(mb_o["ann"], 4), oos_bh_mdd=round(mb_o["mdd"], 4),
        oos_bh_cum=round(mb_o["cum"], 4), oos_trades=ts_o["n"],
        oos_win=round(ts_o["win"], 4), oos_pair_win=round(ts_o["pair_win"], 4),
        base_oos_cum=round(m_bo["cum"], 4), base_oos_mdd=round(m_bo["mdd"], 4),
        year_win=round(year_win, 4), year_pair=round(year_pair, 4),
        params={k: v for k, v in engine.PARAMS.items()},
        base_params={k: v for k, v in engine.PARAMS_BASE.items()},
        note="家族全池 ETF、最多 15 只等权、逐票独立、T+1 收盘成交。优化=RSI20+去止损。",
    )
    with io.open(JSONL, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for r in rows:                       # 逐票行：供 compare_all.py 做横截面（全历史口径）
            mm, bb, ss = r["m_full"], r["b_full"], r["st"]
            f.write(json.dumps(dict(
                kind="row", strategy="v22", code=r["code"], name=r["name"],
                theme=r["theme"], start=r["start"], end=r["end"],
                ann=round(mm["ann"], 4), mdd=round(mm["mdd"], 4),
                sharpe=round(mm.get("sharpe", 0.0), 3),
                trades=ss["n"], win=round(ss["win"], 4),
                bh_ann=round(bb["ann"], 4), bh_mdd=round(bb["mdd"], 4),
            ), ensure_ascii=False) + "\n")

    # ---- Markdown
    L = [
        "# v22 回测报告 · 家族全池 ETF · BOLL20/2 + RSI20 超跌均值回归（优化版）", "",
        f"> 由 `strategies/tech_indicators/v22_boll_rsi_reversion/backtest.py` 生成。"
        f"**用户视频口径 + 2026-12-10 参数优化，未稳定，只回测。**标的池 = 家族统一池 "
        f"`../_pool.py`（`_universe.md` 第三类行业主题，{len(codes)} 只）；"
        f"默认口径 = RSI20 / 无止损（`research/_optimize.md`）。非投资建议。", "",
        "## 规则（优化版）", "",
        "| 环节 | 落定口径 |", "|---|---|",
        f"| 标的池 | 家族统一池 `../_pool.py`（`_universe.md` 第三类，{len(codes)} 只；`_long_klines.json`） |",
        "| 买入 | T 日收盘 `%b < 0.1` 且 **`RSI20` < 30** → T+1 收盘成交 |",
        "| 卖出 | `%b > 0.9` 或 **`RSI20` > 70**，或持仓 ≥ 90 日 → T+1 收盘成交 |",
        "| 风控 | **不设止损**（优化后）；持仓 ≥ 90 根超时 |",
        "| 静态过滤 | 只保留上市 ≥ 3 年（ETF 无 ST/板块/强周期；5~100 元价格过滤不适用） |",
        "| 仓位 | 全池最多 15 只等权（单票 6.67% ≤ 10%），逐票独立超时，不共用资金池 |",
        "| 成本 | 单边 5bp（家族统一，含佣金、不另计滑点）；ETF 无印花税；空仓按货基 1.40% 计息 |",
        "| 年化 | 收益 / 波动 / 夏普统一按 365 日历日；仓位比例 0%~100% |",
        "| 指标 | BOLL(20,2) 总体标准差；RSI20 Wilder；`%b=(C−下轨)/(上轨−下轨)` |", "",
        "## 组合层 · 有效样本（首笔成交起）", "",
        "| 口径 | 年化 | 最大回撤 | 累计 | 夏普 |",
        "|---|---:|---:|---:|---:|",
        f"| **v22 优化版（{ts['n']} 笔）** | {_pct(m['ann'])} | {_pct(m['mdd'])} | "
        f"{_pct(m['cum'])} | {m['sharpe']:.2f} |",
        f"| 对照：视频原版（{ts_b['n']} 笔） | {_pct(mb_b['ann'])} | {_pct(mb_b['mdd'])} | "
        f"{_pct(mb_b['cum'])} | {mb_b['sharpe']:.2f} |",
        f"| {len(codes)} 只等权买入持有 | {_pct(mb['ann'])} | {_pct(mb['mdd'])} | "
        f"{_pct(mb['cum'])} | {mb['sharpe']:.2f} |", "",
        f"优化版逐笔胜率 **{ts['win']:.1%}**、中位收益 **{_pct(ts['med'])}**、"
        f"配对胜率（vs 固定 60 根持有）**{ts['pair_win']:.1%}**、超额中位数 **{_pct(ts['excess'])}**。", "",
        "## 逐票（优化版；各 ETF 自身成形日起，按年化差排序）", "",
        "| 主题 | 代码 | 样本 | 策略年化 | 策略回撤 | 持有年化 | 持有回撤 | 年化差 | 笔数 | 胜率 | 配对胜率 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(rows, key=lambda z: z["m"]["ann"] - z["b"]["ann"], reverse=True):
        L.append(f"| {r['theme']} | `{r['code']}` | {r['start']}~{r['end']} | "
                 f"{_pct(r['m']['ann'])} | {_pct(r['m']['mdd'])} | {_pct(r['b']['ann'])} | "
                 f"{_pct(r['b']['mdd'])} | {(r['m']['ann'] - r['b']['ann']) * 100:+.2f}pp | "
                 f"{r['st']['n']} | {r['st']['win']:.1%} | {r['st']['pair_win']:.1%} |")
    L += [
        "", "## 样本外 · 2018 至今", "",
        "| 口径 | 年化 | 最大回撤 | 累计 | 夏普 | 笔数 | 胜率 | 配对胜率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **v22 优化版** | {_pct(m_o['ann'])} | {_pct(m_o['mdd'])} | {_pct(m_o['cum'])} | "
        f"{m_o['sharpe']:.2f} | {ts_o['n']} | {ts_o['win']:.1%} | {ts_o['pair_win']:.1%} |",
        f"| 对照：视频原版 | {_pct(m_bo['ann'])} | {_pct(m_bo['mdd'])} | {_pct(m_bo['cum'])} | "
        f"{m_bo['sharpe']:.2f} | {ts_b['n']} | — | — |",
        f"| {len(codes)} 只等权买入持有 | {_pct(mb_o['ann'])} | {_pct(mb_o['mdd'])} | "
        f"{_pct(mb_o['cum'])} | {mb_o['sharpe']:.2f} | — | — | — |", "",
        "## 逐年独立（优化版 vs 原版 vs 持有）", "",
        "| 年份 | 笔数 | 优化版 | 视频原版 | 持有 | 优化超额 | 逐笔胜率 | 配对胜率 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in year_rows:
        if not r["n"]:
            L.append(f"| {r['year']} | 0 | — | — | — | — | — | — |")
            continue
        L.append(f"| {r['year']} | {r['n']} | {_pct(r['ret'])} | {_pct(r['base'])} | "
                 f"{_pct(r['bh'])} | {_pct(r['ret'] - r['bh'])} | {r['win']:.1%} | {r['pair']:.1%} |")
    L += [
        "", f"**年度胜率 {year_win:.1%}**（{sum(r['ret'] > 0 for r in good)}/{len(good)} 年为正）；"
        f"年度配对胜率（优化版 vs 31 只等权持有）**{year_pair:.1%}**。", "",
        "## 优化依据（`research/_optimize.md`）", "",
        "- 训练 2018-01~2022-12、测试 2023-01~2026-12；**RSI20 + 去止损**是训练段最优，",
        "  测试段同向（+25.6%）、参数邻域均值 +22.9%（非孤峰）、回撤 −5.4%、最差单笔 −13.0%。",
        "- 视频原版（RSI14 + 10% 止损）测试段 +15.6%、回撤 −15.8% —— 优化后收益与回撤同时改善。",
        "", "## 读法与边界", "",
        "- **不是通用策略**：熊市少亏、牛市踏空（2019/2020/2025 明显跑输持有），逐年表直接看。",
        "- **去止损的尾部**：优化版最差单笔 −13.0%（本样本），但历史极值不可外推；"
        "实盘建议保留仓位上限/分散，不要因为回测好看就完全放弃风控。",
        "- **样本量小**：训练段仅 25 笔，参数搜索脆弱；推荐值取「邻域平滑」而非单点最高，"
        "仍是**样本内调参**，不是严格样本外验证。",
        "- **上市 ≥ 3 年过滤**：`_long_klines.json` 自 2015 起，故 2018 年前无可交易信号。",
        "- **T+1 收盘成交**：只有收盘价；场内 ETF 实际可 T+1 开盘成交，实盘略优于回测。", "",
        "> 机械规则输出，非投资建议。",
    ]
    with io.open(MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    print("WROTE", MD)
    print("WROTE", JSONL)
    print(f"  优化 {_pct(m['cum'])} / {_pct(m['mdd'])} | 原版 {_pct(mb_b['cum'])} / {_pct(mb_b['mdd'])} "
          f"| BH {_pct(mb['cum'])} / {_pct(mb['mdd'])}")
    print(f"  样本外 优化 {_pct(m_o['cum'])}/{_pct(m_o['mdd'])} | 原版 {_pct(m_bo['cum'])}/{_pct(m_bo['mdd'])}")
    print(f"  逐笔 {ts['n']} 胜率 {ts['win']:.1%} 配对 {ts['pair_win']:.1%} | "
          f"年度胜率 {year_win:.1%} 配对 {year_pair:.1%}")


if __name__ == "__main__":
    main()
