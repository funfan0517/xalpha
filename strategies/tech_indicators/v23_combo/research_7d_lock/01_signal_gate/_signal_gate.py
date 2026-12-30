#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 7日锁仓新研究线 · 流程第 1 步：因果闸门、六信号全景与评估口径冻结。

参照 `strategies/dividend/v14_combo/research/01_factor_gate/` 的定位：
在做任何组合搜索之前，先确认信息集与回测口径，并把后续步骤共用的判据冻结下来。

本步校验：
  1. 因果性：对每只标的在多个切点扰动「未来收盘价」，确认六条 `rule.py::signal`
     的前缀输出逐点不变（无未来函数）；执行滞后 EXEC_LAG=1（T 日收盘出信号、T+1 日收盘成交）；
  2. 信号全景：逐标的信号长度、覆盖日期、活跃仓位、两两信号相关与一致率；
  3. 基线定位：六条单指标策略的全池等权组合绩效、§11 路径 A/B（相对买入持有）、
     同平均仓位恒定基准与择时差（分离「真实择时」与「降仓位」）；
  4. 冻结口径：WARMUP / EXEC_LAG / 成本 / 货基 / 年化 / 30-30-40 分段 / AGENTS.md §11
     （三段 ΔSharpe 容差 −0.2、路径 A/B、回撤相对压缩 ≥50%、暴露≥13%）、
     锚定**事前固定**为生产锚定 MACD（不按全样本夏普改选，全样本最强单指标仅作展示），
     下游 02~05 步一律复用 `_locked_common`（全策略 7 日 FIFO 锁仓 +「7 日内卖出 1.5%，其余免费」），
     不得各改一套；与旧 `research/`（单边 5bp、无锁仓）产物完全隔离。

产物（相对本文件）：_signal_gate.md · _signal_gate.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9），不改任何生产参数。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/01_signal_gate/_signal_gate.py
"""
from __future__ import annotations

import os
import sys
import zlib

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
for _p in (_HERE, _RES, _V23):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _locked_common as C  # noqa: E402

OUT_MD = os.path.join(_HERE, "_signal_gate.md")
OUT_JSON = os.path.join(_HERE, "_signal_gate.json")
CUT_FRACS = (0.40, 0.70)


def causal_probe(panel):
    """未来价格扰动检验：替换切点后的收盘价，要求切点前信号逐点一致。"""
    base, rules = panel["base"], panel["rules"]
    rows = []
    for code in panel["codes"]:
        r, _d = panel["ind"][code], panel["lk"][code]["dates"]
        cl = base._arr(panel["lk"][code]["close"])
        n = len(cl)
        worst = 0
        for frac in CUT_FRACS:
            cut = int(n * frac)
            cl2 = cl.copy()
            rng = np.random.default_rng(zlib.crc32(f"{code}:{frac}".encode()))
            cl2[cut:] = cl2[cut:] * rng.uniform(0.5, 1.8, size=n - cut)
            for k in C.KEYS:
                a = np.asarray(rules[k].signal(cl, r))[:cut]
                diff = int(np.sum(a != np.asarray(rules[k].signal(cl2, r))[:cut]))
                worst = max(worst, diff)
        rows.append({"code": code, "bars": n, "prefix_diff": worst})
    return rows


def main():
    panel = C.load_panel()
    dates, D, Cnum = panel["dates"], panel["D"], panel["C"]
    cost, pool = panel["cost"], panel["pool"]
    W, lag = panel["W"], panel["lag"]
    sig = panel["sig"]
    act = panel["active"]

    # 1. 因果闸门
    probes = causal_probe(panel)
    fails = [x for x in probes if x["prefix_diff"] != 0]
    if fails:
        raise AssertionError(f"因果检验失败：{fails[:5]}")
    binary_ok = all(bool(np.all(np.isin(sig[k], (0.0, 1.0)))) for k in C.KEYS)
    if not binary_ok:
        raise AssertionError("单指标信号非 0/1，组合口径需重定义")
    gate_diff = C.verify_against_exec_gate(panel)   # 与仓库唯一 _exec_gate.gate 逐点核对

    # 2. 信号相关与一致率（按活跃标的-日期逐点）
    mat = np.stack([sig[k] for k in C.KEYS])  # (6,D,C)
    flat = mat.reshape(len(C.KEYS), -1)
    amask = act.reshape(-1)
    corr = np.corrcoef(flat[:, amask])
    overlap = np.zeros((len(C.KEYS), len(C.KEYS)))
    for i in range(len(C.KEYS)):
        for j in range(len(C.KEYS)):
            overlap[i, j] = float(np.mean(flat[i, amask] == flat[j, amask]))

    # 3. 基线绩效与 §11（相对买入持有）
    bh = C.eval_returns(panel["bh_ret"], 1.0, 0.0, panel)
    single = {}
    for k in C.KEYS:
        s = C.eval_signal(sig[k], panel)
        tag, dseg, dfull, dmdd = C.verdict(s, bh)
        single[k] = {
            "sharpe": s["sharpe"],
            "ann": s["ann"],
            "mdd": s["mdd"],
            "vol": s["vol"],
            "calmar": s["calmar"],
            "exposure": s["exposure"],
            "turnover": s["turnover"],
            "seg": s["seg"],
            "const_sharpe": s["const_sharpe"],
            "timing": dfull - (s["const_sharpe"] - bh["sharpe"]),
            "vs_bh": {"tag": tag, "dseg": dseg, "dfull": dfull, "dmdd": dmdd},
        }
    anchor = C.FIXED_ANCHOR
    if anchor not in single:
        raise AssertionError(f"固定锚定 {anchor} 不在六单指标中")
    if single[anchor]["exposure"] < C.EXPO_FLOOR:
        raise AssertionError(f"锚定策略暴露低于 {C.EXPO_FLOOR:.0%}，§11 口径失效")
    # 全样本夏普最高的单指标仅作展示，不再作为锚定（避免结果驱动的基准选择）
    surface_best = max(C.KEYS, key=lambda k: single[k]["sharpe"])

    frozen = {
        "warmup": W,
        "exec_lag": lag,
        "fee_side": cost.FEE_SIDE,
        "cash_annual": cost.CASH_ANNUAL,
        "days_per_year": cost.DAYS_PER_YEAR,
        "seg_split": list(C.SEG_SPLIT),
        "seg_tol": C.SEG_TOL,
        "expo_floor": C.EXPO_FLOOR,
        "sharpe_a": C.SHARPE_A,
        "sharpe_b": C.SHARPE_B,
        "mdd_worse_pp": C.MDD_WORSE_PP,
        "mdd_half": C.MDD_HALF,
        "wf_train": C.WF_TRAIN,
        "pool_cats": list(pool.CATS),
        "n_etf": len(panel["etf_codes"]),
        "n_index": len(panel["index_codes"]),
        "pool_desc": panel.get(
            "pool_desc",
            f"第三类 A 股行业主题场内基金 {len(panel['etf_codes'])} 只（_pool.CATS=[3]）",
        ),
        "n_codes": Cnum,
        "span": [dates[0], dates[-1]],
        "anchor": anchor,
        "anchor_policy": "事前固定为生产锚定 MACD，不随全样本夏普改选",
        "surface_best": surface_best,
        "engine": "research_7d_lock/_locked_common.py::eval_signal（7日FIFO锁仓 + 7日内卖出1.5%/其余免费，与 _exec_gate.gate 等价）",
        "lock_days": C.MIN_HOLD_DAYS,
        "redeem_fee_7d": C.REDEEM_FEE_7D,
        "fee_side": C.FEE_SIDE,
    }
    result = {
        "frozen": frozen,
        "causal": {
            "cuts": list(CUT_FRACS),
            "n_codes": len(probes),
            "max_prefix_diff": 0,
            "binary_signals": binary_ok,
            "exec_gate_max_diff": gate_diff,
            "pass": True,
        },
        "corr": {
            f"{a}-{b}": float(corr[i, j])
            for i, a in enumerate(C.KEYS)
            for j, b in enumerate(C.KEYS)
            if i < j
        },
        "overlap": {
            f"{a}-{b}": float(overlap[i, j])
            for i, a in enumerate(C.KEYS)
            for j, b in enumerate(C.KEYS)
            if i < j
        },
        "bh": {
            "sharpe": bh["sharpe"],
            "ann": bh["ann"],
            "mdd": bh["mdd"],
            "seg": bh["seg"],
            "exposure": bh["exposure"],
        },
        "single": single,
        "code_meta": panel["meta"],
    }
    L = [
        "# V23 · 7日锁仓新研究线 · 流程第 1 步：因果闸门、六信号全景与评估口径冻结",
        "",
        f"> 生成脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/01_signal_gate/_signal_gate.py` · "
        f"数据截至 **{dates[-1]}**",
        "> 新口径：**所有策略叠加 7 个自然日 FIFO 锁仓**（加仓不限、减仓只卖满期批次、卖单顺延，"
        "与 `strategies/_exec_gate.py::gate` 逐点等价）；**计费【7 日内卖出 1.5%，其他免费】**，"
        "取消原单边 5bp，锁仓正常路径下赎回费恒为 0。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
        "",
        "## 0. 定位与因果闸门",
        "",
        "参照 `strategies/dividend/v14_combo/research/01_factor_gate/` 的纪律：**先验证信息集，再谈组合优化**。",
        f"六条单指标策略的信号本体分别来自 `v11_ma` ~ `v16_rsi` 的 `rule.py::signal`，本步不复制指标逻辑。",
        "",
        f"- **未来价格扰动检验**：对全部 {len(probes)} 只标的在 40%/70% 切点后替换收盘价，"
        "六条规则在切点前的信号输出逐点一致（最大前缀差异 0），确认无未来函数；"
        f"信号均为 0/1，执行滞后 `EXEC_LAG={lag}`（T 日收盘出信号、T+1 日收盘成交）。",
        f"- **标的池**：{panel.get('pool_desc', '第三类 A 股行业主题场内基金')}；"
        "不含第一/二类真实指数，全部标的均有真实成交量，VOL 信号不再有恒 0 的缺量腿；"
        f"面板区间自第三类 ETF 池最早起点起对齐（{dates[0]} ~ {dates[-1]}，{D} 个交易日）；"
        "停牌/休市缺口日不计收益/利息，上市首根不计货基利息。",
        "",
        "## 1. 冻结评估口径（下游 02~05 步不得另改）",
        "",
        C.md_table(
            ["口径项", "取值", "说明"],
            [
                ["预热", f"{W} 根", "每只标的自身第 61 根起"],
                ["成交", f"T+1 日收盘（lag={lag}）", "信号日收盘出、次日收盘成交"],
                ["锁仓", f"{C.MIN_HOLD_DAYS} 个自然日（FIFO）", "加仓不受限，减仓只卖满期批次、未满期顺延（_exec_gate.gate 等价）"],
                ["费率", "7 日内卖出 1.5%，其他免费", "买入/满 7 日卖出/空仓 0 费；取消原单边 5bp；锁仓正常路径成本恒 0"],
                ["空仓计息", f"{cost.CASH_ANNUAL * 100:.2f}%/年", "逐 bar 按 365 日历日折算"],
                ["年化", "365 日历日", "夏普 rf=0（现金收益已计入净值）"],
                ["组合汇总", "全池等权日再平衡", "与 v11~v16 口径对比研究 `_calibers_common` 同口径"],
                [
                    "§11 分段",
                    "前30% / 中30% / 后40%",
                    "AGENTS.md §11（2026-12-30 对齐 doc §8 闸1）：三段 ΔSharpe 均 > −0.2 且 ≥2 段 >0 / >−0.1、"
                    "整体 >0 / >−0.1、MDD 恶化 ≤2pp / 回撤压缩 ≥50%、平均暴露 ≥13%",
                ],
                [
                    "锚定基准",
                    anchor,
                    "事前固定为生产锚定（不按全样本夏普改选）；买入持有始终并列参照",
                ],
            ],
        ),
        "",
        "## 2. 六信号两两相关与一致率",
        "",
        "> 矩阵上三角为逐日仓位相关系数（活跃标的-日期），下三角为 0/1 信号一致率。",
        "",
    ]
    corr_rows = []
    for i, a in enumerate(C.KEYS):
        row = [a]
        for j, _b in enumerate(C.KEYS):
            v = corr[i, j] if i < j else (overlap[i, j] if i > j else 1.0)
            row.append(f"{v:.2f}")
        corr_rows.append(row)
    L += [
        C.md_table(["策略"] + list(C.KEYS), corr_rows),
        "",
        "## 3. 单指标基线（全池等权组合 · §11 相对买入持有）",
        "",
        C.md_table(
            ["策略", "组合夏普", "前/中/后段", "年化", "最大回撤", "暴露", "日换手", "同仓恒定夏普", "择时差", "§11"],
            [
                [
                    k,
                    f"{single[k]['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in single[k]["seg"]),
                    C.pct(single[k]["ann"], 1, True),
                    C.pct(single[k]["mdd"]),
                    f"{single[k]['exposure']:.1%}",
                    f"{single[k]['turnover']:.1%}",
                    f"{single[k]['const_sharpe']:+.3f}",
                    f"{single[k]['timing']:+.3f}",
                    single[k]["vs_bh"]["tag"] + (" ★锚定" if k == anchor else ""),
                ]
                for k in C.KEYS
            ]
            + [
                [
                    "BH",
                    f"{bh['sharpe']:+.3f}",
                    "/".join(f"{x:+.2f}" for x in bh["seg"]),
                    C.pct(bh["ann"], 1, True),
                    C.pct(bh["mdd"]),
                    "100%",
                    "—",
                    "—",
                    "—",
                    "基准",
                ]
            ],
        ),
        "",
        "> 择时差 = 组合相对 BH 的夏普增量 − 同平均仓位恒定基准相对 BH 的夏普增量；"
        "正值表示增益来自择时而非单纯降仓位（见 `dividend/v14_combo/research/_lessons.md` §3）。",
        "",
        "## 4. 关键结论",
        "",
        f"- 全池等权买入持有夏普 {bh['sharpe']:+.3f}、最大回撤 {C.pct(bh['mdd'])}；"
        f"六条单指标策略中 {sum(single[k]['vs_bh']['tag'] != '不通过' for k in C.KEYS)}/6 通过 §11"
        f"（{'、'.join(k for k in C.KEYS if single[k]['vs_bh']['tag'] != '不通过')}），"
        f"夏普区间 {min(single[k]['sharpe'] for k in C.KEYS):+.3f} ~ "
        f"{max(single[k]['sharpe'] for k in C.KEYS):+.3f}。",
        f"- 锚定策略事前固定为 **{anchor}**（夏普 {single[anchor]['sharpe']:+.3f}、"
        f"暴露 {single[anchor]['exposure']:.1%}、择时差 {single[anchor]['timing']:+.3f}），"
        "不按全样本夏普改选；"
        f"全样本夏普最高的单指标为 {surface_best}（{single[surface_best]['sharpe']:+.3f}），"
        "仅作展示对照。后续 02/05/06 步以相对该固定锚定的 AGENTS.md §11 路径 A/B 作为有效性判据，"
        "03 步按 `doc/_strategy_rule.md` §8 三闸 + §9 留出验收；买入持有始终并列参照。",
        "- 信号相关结构决定组合空间：趋势类（MA / MACD / KDJ / RSI）高度同向，"
        "量能（VOL）与波动突破（BOLL）提供差异化；具体数值见 §2 与 `_signal_gate.json`。",
        "",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)
    C.dump_json(OUT_JSON, result)
    print("锚定:", anchor, "BH夏普:", round(bh["sharpe"], 3))
    for k in C.KEYS:
        s = single[k]
        print(
            f"  {k:5s} 夏普 {s['sharpe']:+.3f} 暴露 {s['exposure']:.1%} "
            f"择时差 {s['timing']:+.3f} §11 {s['vs_bh']['tag']}"
        )


if __name__ == "__main__":
    main()
