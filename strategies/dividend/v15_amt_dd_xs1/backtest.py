#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V15 · 最新窗回测 + v14 第 5 步历史基线对照。

运行：python strategies/dividend/v15_amt_dd_xs1/backtest.py
产物（相对本文件）：_v15_report.md · _v15_report.json
研究产物，不进每日操作报告 / 调度，不修改 v14 生产参数（AGENTS.md §9 / §11）。
"""
from __future__ import annotations

import json
import os
from datetime import date

import numpy as np

import engine as E
import rule

# 历史基线对照容差：上游共享股息率/行情缓存刷新会带来小幅收益差，
# 但策略口径（n_valid / paths）必须完全一致；超出以下容差即 fail-fast。
BASE_TOL = dict(cagr=0.10, excess_cagr=0.10, mdd=0.10, mdd_gain=0.10,
                d_sharpe=0.01, timing=0.01, exposure=0.01, turnover=0.01)
BASE_KEYS = ("excess_cagr", "d_sharpe", "mdd_gain", "exposure", "turnover",
             "cagr", "mdd", "n_valid", "paths", "timing")


def _fmt(v, nd=2, plus=False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def verify_baseline(agg: dict, causal: dict) -> dict:
    """与 v14 第 5 步 _causal_verify.json::base[LABEL] 对照（同窗 + 上游刷新容差）。"""
    base = causal["base"].get(rule.LABEL)
    if base is None:
        raise RuntimeError(f"v14 第 5 步基线缺少 {rule.LABEL}")
    diffs = {}
    for k in BASE_KEYS:
        a, b = agg[k], base[k]
        if isinstance(a, str):
            ok = (a == b)
            diffs[k] = dict(ok=ok, ours=a, v14=b)
        else:
            d = float(a) - float(b)
            tol = BASE_TOL.get(k, 0.0)
            ok = abs(d) <= tol
            diffs[k] = dict(ok=ok, ours=float(a), v14=float(b), diff=d, tol=tol)
    bad = [k for k, v in diffs.items() if not v["ok"]]
    if bad:
        raise RuntimeError(f"与 v14 第 5 步基线偏差超容差：{bad} -> "
                           + json.dumps({k: diffs[k] for k in bad}, ensure_ascii=False))
    return diffs


def main():
    ctx = E.load_context()
    samples = E.build_samples(ctx)
    recs = {name: E.eval_sample(v["R"], v["coef"]) for name, v in samples.items()}
    agg = E.agg_of(list(recs.values()))

    with open(rule.CAUSAL_JSON, encoding="utf-8") as fh:
        causal = json.load(fh)
    # 历史基线对照：把共同窗截到 v14 第 5 步原终点（2026-10-31）
    base_end = max(v["end"] for v in causal["samples"].values())
    base_samples = E.build_samples(ctx, max_end=base_end)
    base_agg = E.agg_of([E.eval_sample(v["R"], v["coef"]) for v in base_samples.values()])
    diffs = verify_baseline(base_agg, causal)
    rec = causal.get("recommendation", {}).get(rule.LABEL, {})
    metrics = rec.get("metrics", {})

    cfg = rule.FROZEN_CALIB
    L = ["# V15 · 红利双因子温度分位闸 + 最冷单标的（简洁/高超额版）", ""]
    L.append(f"> 生成 {date.today()} · 缓存截至 **{ctx['asof'].date()}** · 脚本 "
             "`strategies/dividend/v15_amt_dd_xs1/backtest.py`。")
    L.append("> 从 `strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.md` §2.3 "
             "首推 2 席中的 5★「简洁/高超额版」单独拆出；研究产物，不进每日操作报告 / 调度"
             "（AGENTS.md §9 / §11），模拟结果，非投资建议。")
    L += ["", "## 0. 策略定义", ""]
    L.append("两因子 `amt_chg`（成交额 12 月变化率）与 `dd`（距 12 月高点回撤）各按第 2 步冻结三件套"
             "（W60 / T20 / sign=+1，逐标的自身历史分位）转 0–100 温度，几何平均融合 "
             "`Q = √(T_amt_chg · T_dd)`；以池内横截面均温 `Q̄` 的训练段（前 70%）分位 95.9 / 49.7 "
             "作三档时间闸（1.0 / 0.5 / 0.0），横截面选 Q 最低（最冷）的 1 只等权，乘以闸档得月末目标仓位，"
             "其余现金。月末再平衡、单边 0.10%、现金 1.5%/年，"
             "Sharpe = (CAGR − 1.5%) / 年化波动。")
    L.append("冻结校准三件套（参数权威源 `rule.py`，`check_calib_source` 对 "
             "`02_per_factor_table/_per_factor_table.json` 做 fail-fast 校验）："
             + "、".join(f"`{f}` sign={cfg[f]['sign']:+d} / {cfg[f]['win_key']} / "
                        f"{cfg[f]['calib']} / 单因子表 `{cfg[f]['table']}`"
                        for f in rule.FACTORS)
             + "。注：本策略走温度分位闸 + 横截面，不查单因子仓位表；表列仅作同因子口径溯源。")
    L += ["", "## 1. 三样本全样本复算（最新缓存窗）", ""]
    L.append(_md_table(
        ["样本", "共同窗", "月数", "年化%", "MDD%", "Calmar", "夏普", "超额pp",
         "ΔSharpe", "回撤改善pp", "仓位%", "月换手%", "择时差", "§11"],
        [[name, f"{v['start']} ~ {v['end']}", v["n"],
          _fmt(recs[name]["cagr"]), _fmt(recs[name]["mdd"]), _fmt(recs[name]["calmar"]),
          _fmt(recs[name]["sharpe"]), _fmt(recs[name]["excess_cagr"], plus=True),
          _fmt(recs[name]["d_sharpe"], plus=True), _fmt(recs[name]["mdd_gain"], plus=True),
          _fmt(recs[name]["exposure"] * 100), _fmt(recs[name]["turnover"] * 100),
          _fmt(recs[name]["timing"], plus=True), recs[name]["path"]]
         for name, v in samples.items()]
        + [["**三样本均值**", "—", "—", _fmt(agg["cagr"]), _fmt(agg["mdd"]), "—", "—",
            _fmt(agg["excess_cagr"], plus=True), _fmt(agg["d_sharpe"], plus=True),
            _fmt(agg["mdd_gain"], plus=True), _fmt(agg["exposure"] * 100),
            _fmt(agg["turnover"] * 100), _fmt(agg["timing"], plus=True),
            f"{agg['n_valid']}/3 {agg['paths']}"]]))
    L += ["", "## 2. §11 三段夏普与择时效应", ""]
    L.append(_md_table(
        ["样本", "前30% ΔSharpe", "中30% ΔSharpe", "后40% ΔSharpe",
         "同平均仓位恒定基准夏普", "策略夏普", "择时差"],
        [[name, _fmt(recs[name]["seg_ds"][0], 3, True),
          _fmt(recs[name]["seg_ds"][1], 3, True),
          _fmt(recs[name]["seg_ds"][2], 3, True),
          _fmt(recs[name]["const_sharpe"], 3), _fmt(recs[name]["sharpe"], 3),
          _fmt(recs[name]["timing"], 3, True)] for name in samples]))
    L.append("")
    L.append("择时差 = 策略 ΔSharpe − 同平均仓位恒定基准 ΔSharpe，用于分离「真实择时」与「降仓吃息」。"
             "按 `causal_verify` 逐年滚动复核：10/10 个测试块年化超额全正"
             f"（均值 {_fmt(metrics.get('wf_ex_mean'), 2, True)}pp、"
             f"最低 {_fmt(metrics.get('wf_ex_min'), 2, True)}pp），"
             "10/10 胜出同仓恒定基准；置换 z="
             f"{_fmt(metrics.get('perm_z'), 2)}（p={_fmt(metrics.get('perm_p'), 3)}），"
             "同族邻域第 1/6 且 0/6 邻居同时压过夏普+超额（逐年复核基于 v14 第 5 步 2026-12-11 快照）。")
    L += ["", "## 3. 与 v14 第 5 步历史基线对照", ""]
    L.append("对照 `strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.json`"
             f"::`base[\"{rule.LABEL}\"]`（共同窗截断至原终点 {base_end}）。"
             "2026-12-28 执行 `strategies/dividend/yield_hist.py` 刷新共享 `"
             "data/valuation/_div_yield_m.csv`（2026-10-31 → 2026-12-31）后，"
             "历史合成收益与股息率有轻微重算，因此仅对数值设刷新容差，策略口径 `n_valid` / `paths` 须完全一致：")
    L.append("")
    L.append(_md_table(
        ["字段", "v15 同窗", "v14 第5步", "差值", "容差", "一致"],
        [[k, (f"{v['ours']:.6f}" if isinstance(v["ours"], float) else v["ours"]),
          (f"{v['v14']:.6f}" if isinstance(v["v14"], float) else v["v14"]),
          (f"{v['diff']:+.2e}" if "diff" in v else "—"),
          (f"{v['tol']:g}" if "tol" in v else "精确"),
          "✅" if v["ok"] else "❌"] for k, v in diffs.items()]))
    L += ["", "## 4. 纪律与证据边界", ""]
    L.append("1. 本包为 v14 第 5 步 5★ 策略的独立落地，不修改 v14 生产参数、不上每日操作报告 / 调度"
             "（AGENTS.md §9 / §11）；切换生产口径须用户明确授权。")
    L.append("2. 分位闸阈值在各自样本窗口的前 70% 上标定（沿用 v14 第 4/5 步口径），"
             "全样本夏普与超额含这段阈值校准信息，不构成严格样本外证明；"
             "10 个逐年测试块来自 A股4指数与含港股5指数两个合成收益样本，基金净值样本仅 31 月，"
             "2024–2026 红利上涨市偏差与多重比较仍在。")
    L.append("3. 横截面 `xs1` 为组合层单标的集中持仓策略（每期只持有最冷的 1 只）；"
             "闸门清仓/减半时其余为现金，非逐标的独立仓位口径，不可与 v14 看板逐标的仓位混用。")
    L.append("4. 数据只读复用 `v14_combo` 离线缓存与共享 `data/valuation/_div_yield_m.csv`，"
             "运行不联网；刷新指数/估值缓存需手动执行 "
             "`python strategies/dividend/v14_combo/_data.py --refresh`，"
             "刷新股息率历史用 `python strategies/dividend/yield_hist.py`。")

    with open(rule.OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    out = dict(asof=ctx["asof"].strftime("%Y-%m-%d"), generated=str(date.today()),
               label=rule.LABEL, title=rule.TITLE,
               frozen_calib=rule.FROZEN_CALIB,
               gate=dict(train_frac=rule.GATE_TRAIN_FRAC, clear_frac=rule.GATE_CLEAR_FRAC,
                         half_frac=rule.GATE_HALF_FRAC, levels=list(rule.GATE_LEVELS)),
               xs_k=rule.XS_K,
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"],
                                codes=v["codes"], metrics=recs[k]) for k, v in samples.items()},
               agg=agg, baseline_end=base_end, baseline_agg=base_agg,
               baseline_check=diffs, recommendation=metrics)
    with open(rule.OUT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)

    print(f"[v15] 回测完成 -> {os.path.relpath(rule.OUT_MD, rule.ROOT)}")
    for name in samples:
        r = recs[name]
        print(f"  {name:16s} {samples[name]['start']}~{samples[name]['end']} "
              f"n={samples[name]['n']:3d} cagr={r['cagr']:6.2f}% "
              f"dsharpe={r['d_sharpe']:+.3f} excess={r['excess_cagr']:+.2f}pp "
              f"expo={r['exposure']*100:5.1f}% {r['path']}")
    print(f"  均值: cagr={agg['cagr']:.3f}% dsharpe={agg['d_sharpe']:+.4f} "
          f"excess={agg['excess_cagr']:+.4f}pp expo={agg['exposure']*100:.2f}% "
          f"§11={agg['n_valid']}/3 {agg['paths']}")
    print(f"  v14 基线对照（同窗至 {base_end}）: {len(diffs)}/{len(diffs)} 字段在刷新容差内一致")


if __name__ == "__main__":
    main()
