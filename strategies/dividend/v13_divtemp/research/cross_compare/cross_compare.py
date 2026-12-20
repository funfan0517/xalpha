#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 research · 跨策略对比：v13 双估值温度 / v9 五因子温度 / v0 选品打分。

统一口径
--------
* 标的：6 只 A 股红利（v9 主表，也是 v0 池内对应基金），**不含港股 930914**——
  v9 因无 etf.run 等权估值已把港股剔出；为让三种信号在同一批标的上比，主对比只用这 6 只。
* 收益：基金累计净值（含分红再投、已扣费用），三者共用同一条序列。
* 执行：V13-T 温度折扣（≥85×0.25 / 75-85×0.5 / 65-75×0.75 / <65×1），月再平衡，
  单边 0.10%，现金 1.5%/年——与 `compare.py` 完全一致。
* 信号方向统一为「越高越热」：v13 / v9 本身即温度；v0 是选品分（越高越值得买），
  取 `100 - 总分` 作热度代理。

v0 的历史分数**无法精确回放**（`pool.valuation()` 只给最新快照），这里做**可回溯代理复刻**：
  * 业绩分：`rank.perf_raw/perf_score` 在每月末因果计算（3/5/10 年净值横截面分位）；
  * 价值分：用 v13 月度面板的 pe / pe_pct（**5 年窗，非原版 10 年**）/ dy / dy÷y10 / rsi
    复刻 `rank.value_parts_raw` 的五项各 20 分；
  * 总分 = 0.6×业绩分 + 0.4×价值分（与原版一致），缺业绩分时退化为价值分（原版同样逻辑）。
故 v0 一列应读作「v0 信号的可回溯代理」，不是原版历史值。

产物：research/cross_compare/_cross_compare.md · research/cross_compare/_cross_compare.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))          # research/cross_compare
_RES = os.path.dirname(_DIR)                               # research
_V13 = os.path.dirname(_RES)                               # v13_divtemp
_STRAT = os.path.dirname(_V13)                             # dividend
_ROOT = os.path.dirname(os.path.dirname(_STRAT))           # 仓库根
for p in (_DIR, _RES, _V13, os.path.join(_STRAT, "v0_rank"), _STRAT, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import rule  # noqa: E402
import data as D  # noqa: E402
import factors as F  # noqa: E402
import strategy_backtest as S  # noqa: E402
import pool  # noqa: E402
import rank as V0  # noqa: E402

V9_PANEL = os.path.join(_STRAT, "v9_temp5", "backtest", "_v9_panel.jsonl")

# 6 只 A 股（v13 指数代码）与其基金代码、v9 指数代码的对应。
# v9 五因子温度面板按基金代码索引，需映射回 v13 的指数代码才能共用收益序列。
SIX = ["000922", "H30269", "930955", "931468", "000824", "000825"]
IDX2FUND = {
    "000922": "090010", "H30269": "007467", "930955": "008115",
    "931468": "016441", "000824": "561060", "000825": "561580",
}
FUND2IDX = {v: k for k, v in IDX2FUND.items()}

LABELS = {
    "v13_pe_pb": "V13 双估值温度（PE+PB，5 年月末分位）",
    "v9_temp5": "V9 五因子温度（利差/PE/PB/乖离/位置，2 年日频分位）",
    "v0_rank": "V0 选品打分（业绩 60%+价值 40%，热度=100−总分·代理）",
}


# ------------------------------------------------------------------ 信号桥接
def heat_v13(raw: dict) -> pd.DataFrame:
    """v13 的 pe_pb 温度，6 只 A 股月末宽表。"""
    res = F.compute(raw)
    return pd.DataFrame({c: F.history_only(res[c])["temp"] for c in SIX}).dropna(how="any")


def heat_v9() -> pd.DataFrame:
    """从 v9 已产出的历史 panel 读五因子温度，基金代码 -> 指数代码。"""
    if not os.path.exists(V9_PANEL):
        raise FileNotFoundError(f"缺少 {V9_PANEL}，先跑 python strategies/dividend/v9_temp5/backtest.py")
    rows = [json.loads(line) for line in open(V9_PANEL, encoding="utf-8") if line.strip()]
    d = pd.DataFrame(rows)
    d = d[d["code"].isin(FUND2IDX)].copy()
    d["index"] = d["code"].map(FUND2IDX)
    d["date"] = pd.to_datetime(d["date"])
    d = d[d["temp_kind"] == "五因子温度"]      # 排除 † 价格温度（本就不在 v9 回测池）
    out = d.pivot_table(index="date", columns="index", values="temp", aggfunc="last")
    return out.reindex(columns=SIX)


def heat_v0(raw: dict, res: dict) -> pd.DataFrame:
    """v0 打分的可回溯代理：每月末因果算业绩分 + 用 v13 面板复刻价值分，热度 = 100 - 总分。"""
    navs = pool.load_navs(codes=[IDX2FUND[c] for c in SIX])
    dates = F.history_only(res["000922"]).index
    rows = []
    for dt in dates:
        pr = V0.perf_raw(navs, dt)
        ps = V0.perf_score(pr)
        rec = {"date": dt}
        for c in SIX:
            fund = IDX2FUND[c]
            p_score = ps.get(fund, (None, {}))[0]
            panel = res[c]
            if dt not in panel.index:
                rec[c] = np.nan
                continue
            r = panel.loc[dt]
            pe = float(r["pe"]) if pd.notna(r["pe"]) else None
            pe_pct = float(r["pct_pe"]) / 100.0 if pd.notna(r["pct_pe"]) else None
            dy = float(r["dy"]) if pd.notna(r["dy"]) else None
            y10 = float(r["y10"]) if pd.notna(r["y10"]) else None
            rsi = float(r["rsi"]) if pd.notna(r["rsi"]) else None
            ratio = round(dy / y10, 3) if (dy is not None and y10) else None
            parts = V0.value_parts_raw(pe, pe_pct, dy, ratio, rsi)
            avail = [v for v in parts.values() if v is not None]
            v_score = sum(avail) if len(avail) >= V0.MIN_VALUE_DIMS else None
            if p_score is None and v_score is None:
                total = None
            elif p_score is None:
                total = v_score
            elif v_score is None:
                total = p_score
            else:
                total = V0.W_PERF * p_score + V0.W_VALUE * v_score
            rec[c] = 100.0 - total if total is not None else np.nan
        rows.append(rec)
    out = pd.DataFrame(rows).set_index("date").reindex(columns=SIX)
    return out.dropna(how="all")


# ------------------------------------------------------------------ 主流程
def main() -> None:
    raw = D.load()
    res = F.compute(raw)
    R = S.fund_nav(SIX)                     # 6 只基金累计净值月末序列

    heats = {
        "v13_pe_pb": heat_v13(raw),
        "v9_temp5": heat_v9(),
        "v0_rank": heat_v0(raw, res),
    }

    rows, detail = [], {}
    for name, T in heats.items():
        common = R.index.intersection(T.dropna(how="any").index).sort_values()
        if len(common) < 3:
            raise RuntimeError(f"{name} 与收益序列共同样本不足: {len(common)} 月")
        s = S.simulate(R.loc[common], T.loc[common], "base")
        p = S.perf(s)
        rows.append(dict(signal=name, label=LABELS[name], start=common[0], end=common[-1],
                         n=len(common) - 1, perf=p))
        detail[name] = dict(exposure=s.attrs["exposure"], turnover=s.attrs["turnover"])
        print(f"{name}: {common[0]:%Y-%m}~{common[-1]:%Y-%m}, {len(common)-1} 月, "
              f"cagr={p['cagr']:.2f}% mdd={p['mdd']:.2f}% calmar={p['calmar']:.2f}")

    bench = S.bench_ew_bh(R)
    bp = S.perf(bench)
    ewr = S.perf(S.bench_ew_rebal(R))

    # 报告
    L = []
    L.append("# V13 research · 跨策略对比：v13 温度 / v9 温度 / v0 打分\n")
    L.append(f"> 生成 {pd.Timestamp.now():%Y-%m-%d %H:%M} · 数据截至 **{raw['asof'].date()}** · "
             f"6 只 A 股红利，基金累计净值；统一执行：温度折扣 0.25/0.5/0.75/1，"
             f"月再平衡，单边 0.10%，现金 1.5%/年\n")
    L.append("## 一、统一口径与不可比项\n")
    L.append("- **同标的、同收益**：主对比只用 6 只 A 股红利（v9 主表）。v9 已把港股 930914 剔出主表"
             "（无 etf.run 等权估值），故港股不进本次对比；这不是遗漏，是三方可比的最大交集。\n")
    L.append("- **同执行规则**：三者都套 V13-T 温度折扣，比较的只是「信号」，不是各自的动作设计。\n")
    L.append("- **v0 方向翻转**：v0 总分越高越值得买，与温度反向；这里取 `100 − 总分` 当热度，"
             "以使 `pos_mult`（越热越减仓）语义一致。\n")
    L.append("- **v0 是代理复刻**：`pool.valuation()` 只给最新快照，原版历史打分无法回放。"
             "业绩分用净值横截面分位因果重算，价值分用 v13 面板的 **5 年** PE 分位（原版 10 年）复刻，"
             "RSI 用指数价（原版用基金净值）。故 v0 一列是按原版权重重建的代理序列，不是原版历史值。\n")
    L.append("- **v9 用已产出 panel**：直接读 `v9_temp5/backtest/_v9_panel.jsonl` 的月度五因子温度，"
             "未重算、未改权重（35/20/16/15/14 原样保留）。\n")

    L.append("## 二、统一执行规则下的结果\n")
    L.append("| 信号 | 样本 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 平均仓位 | 月均换手 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        p = r["perf"]
        d = detail[r["signal"]]
        L.append(f"| {r['label']} | {r['start']:%Y-%m}~{r['end']:%Y-%m}（{r['n']}月） | "
                 f"{p['cagr']:.2f}% | {p['vol']:.1f}% | {p['mdd']:.1f}% | {p['calmar']:.2f} | "
                 f"{p['sharpe']:.2f} | {d['exposure']*100:.0f}% | {d['turnover']*100:.1f}% |")
    L.append(f"| 基准：6 只等权恒持 | — | {bp['cagr']:.2f}% | {bp['vol']:.1f}% | {bp['mdd']:.1f}% | "
             f"{bp['calmar']:.2f} | {bp['sharpe']:.2f} | 100% | — |")
    L.append(f"| 基准：6 只等权月再平衡 | — | {ewr['cagr']:.2f}% | {ewr['vol']:.1f}% | {ewr['mdd']:.1f}% | "
             f"{ewr['calmar']:.2f} | {ewr['sharpe']:.2f} | 100% | — |")
    L.append("")

    L.append("## 三、结论\n")
    ok = [r for r in rows if r["n"] >= 24]
    if ok:
        best = max(ok, key=lambda r: r["perf"]["calmar"])
        L.append(f"- 在可比样本上，**{best['label']}** 的 Calmar 最高（{best['perf']['calmar']:.2f}）；"
                 f"三者的平均仓位见上表，差异主要来自各信号把多少月份判成「热」。")
    short = [r for r in rows if r["n"] < 24]
    for r in short:
        L.append(f"- ⚠ {r['label']} 只有 {r['n']} 个共同月，不足以和另外两者并列比较。")
    better = [r for r in rows if r["perf"]["calmar"] > bp["calmar"]]
    if better:
        L.append(f"- 相对 6 只等权恒持（Calmar {bp['calmar']:.2f}）："
                 + "、".join(f"{r['signal']} {r['perf']['calmar']:.2f}" for r in better)
                 + " 更高；其余持平或更差。")
    else:
        L.append(f"- 三者都没有跑赢 6 只等权恒持（Calmar {bp['calmar']:.2f}），"
                 "再次说明这套折扣是降风险工具，不是收益引擎。")
    L.append("- 三种信号口径不同（5 年月末分位 / 2 年日频分位 / 横截面打分代理），"
             "本对比回答「同一执行规则下谁的信号更可用」，不回答「哪个策略原版更好」。")
    L.append("")

    L.append("## 四、重跑\n")
    L.append("```powershell")
    L.append("python strategies/dividend/v13_divtemp/research/cross_compare/cross_compare.py")
    L.append("```")

    out_md = os.path.join(_DIR, "_cross_compare.md")
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    out_json = os.path.join(_DIR, "_cross_compare.json")
    payload = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
                   universe=SIX, execution=dict(cost=0.001, cash_y=0.015, bands=rule.POS_MULT),
                   ew_bh=bp, ew_rebal=ewr,
                   signals=[dict(signal=r["signal"], label=r["label"],
                                 start=r["start"].strftime("%Y-%m-%d"), end=r["end"].strftime("%Y-%m-%d"),
                                 n=r["n"], perf=r["perf"], **detail[r["signal"]]) for r in rows])
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=float)
    print("wrote", out_md, out_json)


if __name__ == "__main__":
    main()
