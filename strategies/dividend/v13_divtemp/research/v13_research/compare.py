#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 研究：候选温度算法在同一执行规则下的横向比较。

温度口径统一为“分项先标准化 → 加权合成 → 固定 0–100 温度与固定阈值”：
  * 分项先用滚动 60 个月分位标准化（最少 36 个月，含当前点）；
  * 按候选权重加权合成 0–100 热度（PB 缺失按可用权重归一）；
  * RSI14 也使用分位标准化；
  * 直接套固定阈值（`rule.pos_mult`：≥85×0.25 / 75-85×0.5 / 65-75×0.75 / <65×1）；
  * 不再对最终温度做二次 expanding 分位重排。

执行规则统一为 V13-T 温度折扣，月度再平衡、单边 0.10%、现金 1.5%/年。
这样比较的是“温度信号”，不是各自的动作设计。

三个样本：
  A. A 股 4 指数合成收益，2017-12 ~ 2026-10（最长，含 2018/2022 回撤）
  B. 含港股 5 指数合成收益，2019-10 ~ 2026-10（港股腿只用价格收益，见下）
  C. 7 只真实基金累计净值，2023-09 ~ 2026-10

排名：每个样本分别对 Calmar / Sharpe 排名（候选之间），再对 3 个样本取平均；
      综合名次最低者胜出，若并列看平均 Sharpe。
`south` 因拥挤度/情绪只能用代理且需要 12 个月分位，样本更短；`abs_div` 的绝对股息率
在港股上依赖「期末快照派息率/PE」反推值（前视）——两者都**不参与排名**，单列参考。

产物：research/v13_research/_v13_research.md · research/v13_research/_v13_choice.json
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))     # research/v13_research
_RES = os.path.dirname(_DIR)                          # research（candidates 所在）
_V13 = os.path.dirname(_RES)                          # v13_divtemp
_STRAT = os.path.dirname(_V13)                        # dividend
_ROOT = os.path.dirname(os.path.dirname(_STRAT))      # 仓库根
for p in (_DIR, _RES, _V13, _STRAT, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
import data as D  # noqa: E402
import factors as F  # noqa: E402
import rule  # noqa: E402
import strategy_backtest as S  # noqa: E402
import candidates as C  # noqa: E402

A4 = ["000922", "H30269", "000824", "000825"]
B5 = S.LONG5
C7 = rule.CODES


def _common(mats: dict, R: pd.DataFrame):
    common = None
    for T in mats.values():
        valid = T.dropna(how="any").index
        common = valid if common is None else common.intersection(valid)
    return common.intersection(R.dropna(how="any").index).sort_values()


def run_sample(name: str, codes, R: pd.DataFrame, res: dict, cands=None, ref=True):
    cands = cands or C.MAIN
    mats = {k: pd.DataFrame({c: C.heat_by_code(res, c)[k] for c in codes}) for k in cands}
    common = _common(mats, R)
    R2 = R.loc[common]
    ew = S.bench_ew_bh(R2)
    ewr = S.bench_ew_rebal(R2)
    rows = []
    for k in cands:
        s = S.simulate(R2, mats[k].loc[common], "base")
        p = S.perf(s)
        p["cand"] = k
        p["exposure"] = s.attrs["exposure"]
        p["turnover"] = s.attrs["turnover"]
        rows.append(p)
    out = dict(name=name, codes=codes, start=common[0], end=common[-1], n=len(common) - 1,
               ew=S.perf(ew), ewr=S.perf(ewr), rows=rows)
    if ref:
        ref_rows = []
        for k in C.REF:
            rmat = pd.DataFrame({c: C.heat_by_code(res, c)[k] for c in codes})
            rc = _common({k: rmat}, R)
            if len(rc) < 2:
                continue
            rs = S.simulate(R.loc[rc], rmat.loc[rc], "base")
            rp = S.perf(rs)
            rp["cand"] = k
            rp["exposure"] = rs.attrs["exposure"]
            rp["turnover"] = rs.attrs["turnover"]
            ref_rows.append(dict(cand=k, start=rc[0], end=rc[-1], n=len(rc) - 1, perf=rp))
        out["ref"] = ref_rows
    return out


def _rank(rows, key):
    vals = sorted(rows, key=lambda r: r[key], reverse=True)
    return {r["cand"]: i + 1 for i, r in enumerate(vals)}


def _composite(samples, key):
    totals = {k: {"calmar": [], "sharpe": [], "cagr_ex": [], "mdd_ex": []} for k in C.MAIN}
    for s in samples:
        rc, rs = _rank(s[key], "calmar"), _rank(s[key], "sharpe")
        for r in s[key]:
            k = r["cand"]
            totals[k]["calmar"].append(rc[k])
            totals[k]["sharpe"].append(rs[k])
            totals[k]["cagr_ex"].append(r["cagr"] - s["ew"]["cagr"])
            totals[k]["mdd_ex"].append(abs(r["mdd"]) - abs(s["ew"]["mdd"]))
    comp = []
    for k, v in totals.items():
        comp.append(dict(cand=k, calmar_rank=np.mean(v["calmar"]), sharpe_rank=np.mean(v["sharpe"]),
                         total=np.mean(v["calmar"]) + np.mean(v["sharpe"]),
                         cagr_ex=np.mean(v["cagr_ex"]), mdd_ex=np.mean(v["mdd_ex"])))
    comp.sort(key=lambda x: (x["total"], x["sharpe_rank"]))
    return comp


def main() -> None:
    raw = D.load()
    res = F.compute(raw)
    samples = [
        run_sample("A股4指数（合成收益）", A4, S.synthetic_tr(res, A4), res),
        run_sample("含港股5指数（合成收益）", B5, S.synthetic_tr(res, B5), res),
        run_sample("7只基金净值", C7, S.fund_nav(C7), res),
    ]

    comp = _composite(samples, "rows")
    winner = comp[0]["cand"]

    L = []
    L.append("# V13 · 红利温度候选横向研究\n")
    L.append(f"> 生成 {pd.Timestamp.now():%Y-%m-%d %H:%M} · 数据截至 **{raw['asof'].date()}** · "
             f"统一执行：温度折扣 0.25/0.5/0.75/1，月再平衡，单边 0.10%，现金 1.5%/年\n")

    L.append("## 一、候选清单\n")
    L.append("| 代号 | 算法（分项均已滚动分位标准化） | 数据可行性 / 排名资格 |")
    L.append("|---|---|---|")
    L.append("| **v13_4d**（旧四维） | 30%利差 + 15%股息率 + 25%PE + 30%RSI14分位 | 7 只全可用，参与排名；非当前 V13 执行信号（后者是 pe_pb） |")
    L.append("| **pe_pb** | 50% PE 分位 + 50% PB 分位 | A 股有 PB；港股无 PB → 仅 PE；参与排名 |")
    L.append("| **div61** | 30% PE + 30% PB + 40%(100−股息率分位) | 同上，港股按 30/40 归一；参与排名 |")
    L.append("| **pe_only** | 纯 PE 分位 | 全可用，参与排名 |")
    L.append("| **spread_only** | 100 − 利差分位 | 全可用（港股用美债），参与排名 |")
    L.append("| **dy_only** | 100 − 股息率分位 | 全可用（港股为派息率/PE 反推，仅供分位），参与排名 |")
    L.append("| **pe_pb_rsi14**（新增） | 35% PE + 35% PB + 30% RSI14分位 | 港股无 PB → 按 35/30 归一；参与排名 |")
    L.append("| **v13_4d_opt**（优化） | 25%PE + 25%PB + 25%RSI14分位 + 25%股债利差（等权，高利差=冷） | 参考 `v5_spread`；港股按可用权重归一；参与排名 |")
    L.append("| **div61_opt**（优化） | 40%PE + 40%PB + 20%股债利差（高利差=冷） | 参考 `v5_spread`；港股按可用权重归一；参与排名 |")
    L.append("| abs_div（参考） | 绝对股息率 + 利差阈值 | 港股 dy 为期末快照反推值，绝对阈值含前视 → 不参与排名 |")
    L.append("| south（参考） | 40%利差 + 30%拥挤度 + 30%情绪（代理） | 成交额/QVIX 非原版，样本短 → 不参与排名 |")
    L.append("")
    L.append("> 温度口径：所有分项先做滚动 60 个月分位标准化（最少 36 个月，含当前点），"
             "再按候选权重加权合成 0–100 热度（港股无 PB 按可用权重归一），"
             "直接套固定阈值 85/75/65；不再对最终温度做二次分位重排。\n")

    for si, s in enumerate(samples, start=2):
        L.append(f"## {'二三四'[si-2]}、{s['name']}（{s['start']:%Y-%m} ~ {s['end']:%Y-%m}，{s['n']} 个月收益）\n")
        ret_desc = ("A 股价格收益 + 真实股息率/12；港股无真实股息率历史，只用价格收益"
                    if s["name"] != "7只基金净值" else "基金累计净值（含分红再投、已扣费用）")
        L.append(f"样本：{'、'.join(s['codes'])}；{ret_desc}。\n")
        L.append("| 候选 | 年化 | 波动 | 最大回撤 | Calmar | Sharpe | 平均仓位 | 相对等权年化 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        L.append(f"| 基准：等权恒持 | {s['ew']['cagr']:.2f}% | {s['ew']['vol']:.2f}% | {s['ew']['mdd']:.2f}% | "
                 f"{s['ew']['calmar']:.2f} | {s['ew']['sharpe']:.2f} | 100% | — |")
        L.append(f"| 基准：等权月再平衡 | {s['ewr']['cagr']:.2f}% | {s['ewr']['vol']:.2f}% | {s['ewr']['mdd']:.2f}% | "
                 f"{s['ewr']['calmar']:.2f} | {s['ewr']['sharpe']:.2f} | 100% | — |")
        for r in s["rows"]:
            L.append(f"| {r['cand']} | {r['cagr']:.2f}% | {r['vol']:.2f}% | {r['mdd']:.2f}% | {r['calmar']:.2f} | "
                     f"{r['sharpe']:.2f} | {r['exposure']*100:.0f}% | {r['cagr']-s['ew']['cagr']:+.2f}pp |")
        for rr in s.get("ref", []):
            sp = rr["perf"]
            L.append(f"| {rr['cand']}（参考，{rr['start']:%Y-%m}~{rr['end']:%Y-%m}） | {sp['cagr']:.2f}% | "
                     f"{sp['vol']:.2f}% | {sp['mdd']:.2f}% | {sp['calmar']:.2f} | {sp['sharpe']:.2f} | "
                     f"{sp['exposure']*100:.0f}% | — |")
        L.append("")

    def _comp_tbl(title, comp):
        L.append(title)
        L.append("| 候选 | Calmar 平均名次 | Sharpe 平均名次 | 合计 | 平均年化超额 | 回撤改善（正=更浅） |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for c in comp:
            L.append(f"| **{c['cand']}** | {c['calmar_rank']:.2f} | {c['sharpe_rank']:.2f} | {c['total']:.2f} | "
                     f"{c['cagr_ex']:+.2f}pp | {-c['mdd_ex']:+.2f}pp |")
        L.append("")

    _comp_tbl("## 五、综合排名（3 个样本，Calmar/Sharpe 名次平均）\n", comp)

    L.append("## 六、结论\n")
    L.append(f"- **综合第一名：`{winner}`（{C.LABEL[winner]}）**。三个样本的 Calmar/Sharpe 名次、"
             "平均年化超额与回撤差见上表。")
    L.append("- 温度口径统一为：分项先滚动分位标准化（60 月窗、最少 36 月）→ 按候选权重加权合成 0–100 热度"
             "（港股无 PB 按可用权重归一）→ 直接套固定阈值 85/75/65；RSI14 也用分位标准化，不再对最终温度做二次分位重排。")
    L.append("- 本轮新增/优化由上一轮因子诊断驱动：RSI14 的 pooled Spearman IC 约 −0.20，与 PE/PB 相关仅"
             " 0.19/0.35，提供独立信息；两个优化版按 `v5_spread` 口径改用股债利差（高利差=冷），不再使用股息率方向。")
    L.append("- `v13_4d_opt` 四因子等权：PE/PB/RSI14分位/股债利差各 25%（热度 = 100 − 利差分位）；`div61_opt`"
             " 把 20% 股息率项换成利差项；`pe_pb_rsi14` 在双估值上加 30% RSI14分位。")
    L.append("- `pe_pb` 的优势主要来自 PB 与 PE 的背离：A 股 PE 分位已到 5 年高位，但银行/公用等权重的 PB 分位仍低，"
             "两者平均后不会像纯 PE 那样一边倒地判“过热”。")
    L.append("- **当前 V13 执行信号仍是 `pe_pb`**；"
             + ("本次统一口径第一名就是 `pe_pb`，执行信号无需切换。"
                if winner == "pe_pb"
                else "本表第一名只代表研究候选在本样本内胜出，是否切换需另行确认。")
             + " 研究口径已统一，不再保留两套排名。")
    L.append("- `abs_div` 因港股股息率为期末快照反推、绝对阈值直接承担该前视，已退出排名，仅作参考行；"
             "`south` 因代理口径与短样本同样只作参考。")
    L.append("- 所有候选的月度超额都不大（见各样本表），本质仍是“降波动/降回撤”的纪律工具，而不是收益引擎。")
    L.append("")

    L.append("## 七、局限\n")
    L.append("1. 样本 C 只有 3 年、样本 B 从 2019-10 起；A 股 4 指数样本最长（106 个月），但港股只有 2019 年后。")
    L.append("2. 港股 930914 没有 PB 历史，`pe_pb`/`pe_pb_rsi14`/`div61` 及两个优化版在港股上按可用权重归一"
             "（等价于 PE/PE+RSI/PE+利差，高利差=冷）；港股利差锚为美债 10Y，`v5_spread` 用中债 10Y，"
             "方向一致但锚不同。其股息率历史是「派息率/PE」反推（派息率取期末快照），分位可用但绝对水平含前视，"
             "故合成收益的港股腿只用价格收益，不叠加反推股息。")
    L.append("3. `south` 的拥挤度（成交额/250 日均值）与情绪（波动率+MA60 偏离）是代理，不是南方原版的 ETF 份额占比与 QVIX。")
    L.append("4. 排名是多候选、多指标的样本内比较，存在选择偏差；结论应作为“默认方案”，不是不可质疑的最优。")
    L.append("5. 分项标准化仍是历史相对位置（滚动 60 月），固定阈值会受窗口选择影响；三个样本高度重叠（A⊂B，C 与 B 时间重叠）。")
    L.append("6. 本表只比较「温度算法」。与 V9 五因子温度、V0 选品打分的跨策略对比见 "
             "`../cross_compare/_cross_compare.md`（同标的、同收益、同执行规则，v0 为可回溯代理）。")
    L.append("")

    out = os.path.join(_DIR, "_v13_research.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(_DIR, "_v13_choice.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(winner=winner, label=C.LABEL[winner],
                       method="component_rolling_pct_60m_min36 -> weighted_composite_0_100 -> fixed_thresholds",
                       composite=comp,
                       samples=[dict(name=s["name"], start=str(s["start"].date()), end=str(s["end"].date()),
                                     n=s["n"], ew={k: float(v) for k, v in s["ew"].items() if isinstance(v, (int, float))},
                                     rows=[{k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                            for k, v in r.items()} for r in s["rows"]],
                                     ref=[dict(cand=r["cand"], start=str(r["start"].date()), end=str(r["end"].date()),
                                               n=r["n"], perf={k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                                                               for k, v in r["perf"].items()})
                                          for r in s.get("ref", [])])
                                for s in samples]),
                  fh, ensure_ascii=False, indent=1)
    print("wrote", out)
    print("winner:", winner)
    print(pd.DataFrame(comp).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
