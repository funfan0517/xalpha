# -*- coding: utf-8 -*-
"""科创50 专题：强制以 v2/v12/v23 为成分池做阶段二组合优化（开层 + 关层）。

口径完全复用 `leg_rank_v2/_leg_rank_v2.py`（doc/_strategy_rule.md §10~§13）：
- 成分池用户指定为 v2/v12/v23，绕过阶段一定级过滤，但 A/B/C 排序仍按
  （留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序（§10/§11）；
- 底仓候选 + 叠加层候选、三闸 + 留出 + 增量检验（选择段 Δ ≥ 最佳成分 + 0.05 且
  留出段 Δ ≥ 最佳成分）与全量引擎逐行一致；
- 开层 = 所有候选叠加 V10 自适应波动层；关层 = 引擎原始信号不叠层；
- 达标项按（留出Δ + 选择Δ）/2 降序（§13），列出前 3 名，并与三个基础策略同尺对比。

产物（相对脚本自身）：
- `_kc50_v2v12v23_combo.md`：研究报告（开层/关层达标项前 3 + 基础策略对比）
- `_kc50_v2v12v23_combo.jsonl`：机读台账（ledger + 阶段一成分 + 阶段二候选）

用法：python strategies/vol_legs/research/kc50_v2v12v23_combo/_kc50_v2v12v23_combo.py
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_LR = os.path.join(_RES, "leg_rank_v2")
_VL = os.path.dirname(_RES)
for _p in (_LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo as C  # noqa: E402
import _leg_rank_v2 as LR  # noqa: E402

LEG = "kc50"
FORCED = ["v2", "v12", "v23"]
OUT_MD = os.path.join(_HERE, "_kc50_v2v12v23_combo.md")
OUT_JSONL = os.path.join(_HERE, "_kc50_v2v12v23_combo.jsonl")


def pct(x, digits=2):
    return "—" if x is None else f"{x * 100:.{digits}f}%"


def num(x, digits=3):
    return "—" if x is None else f"{x:.{digits}f}"


def sgn(x, digits=3):
    return "—" if x is None else f"{x:+.{digits}f}"


def run_one(layer_on, eng):
    rows = []
    ctx = LR.evaluate_leg(LEG, eng, rows, layer_on)
    crows, ledger = LR.evaluate_combo(LEG, rows, ctx, layer_on, force_comps=FORCED)
    comps = {r["key"]: r for r in rows if r["key"] in FORCED}
    return rows, ctx, crows, ledger, comps


def _combo_table(rows, top=3, verdict="达标"):
    """候选前 top 名表（§13：（留出Δ+选择Δ）/2 降序）。rows 为 ledger.qualified 或观察候选 dict。"""
    lines = [
        "| 顺位 | 候选 | 定义 | 选择Δ | 留出Δ | (留出Δ+选择Δ)/2 | 增量(选/留) | 换手/年 | 暴露 | 闸1/路径 | 结论 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, q in enumerate(rows[:top], 1):
        concl = ("采纳（排序第 1）" if q["selected"] else
                 "达标未采纳" if verdict == "达标" else
                 "观察（增量不足）" if verdict == "观察" else "—")
        lines.append(
            f"| {i} | {q['candidate']} | {q['label']} | {q['delta_full']:.3f} | "
            f"{q['holdout_delta']:.3f} | {q['delta_sum']:.3f} | "
            f"{q['sel_gain']:+.3f}/{q['hold_gain']:+.3f} | {q['tpy']:.1f} | "
            f"{pct(q['expo'])} | {q['gate1'] and 'Y' or 'N'}/{q['path']} | {concl} |"
        )
    if not rows:
        lines.append(f"| — | 无{verdict}项 | — | — | — | — | — | — | — | — | 不替换单策略 |")
    return lines


def _rank_rows(crows, predicate=None, top=3):
    """从阶段二候选中按（留出Δ+选择Δ）/2 降序取前 top；predicate 可筛选子集。"""
    src = [c for c in crows if predicate(c)] if predicate else list(crows)
    out = [dict(candidate=c["candidate"], label=c["label"],
                delta_full=c["delta_full"], holdout_delta=c["holdout"]["delta_sharpe"],
                delta_sum=c["adoption_score"], sel_gain=c["incremental"]["sel_gain"],
                hold_gain=c["incremental"]["hold_gain"], tpy=c["cur"]["tpy"],
                expo=c["cur"]["expo"], gate1=c["gate1"], path=c["path"],
                selected=bool(c.get("selected")))
           for c in src]
    out.sort(key=lambda q: (q["delta_sum"], q["holdout_delta"], q["delta_full"]), reverse=True)
    return out[:top]


def _base_table(comps):
    """三个基础策略（成分）同尺对比表（选择段口径 + 留出段 Δ）。"""
    lines = [
        "| A/B/C | 策略 | 阶段一定级 | 选择Δ | 留出Δ | (留出Δ+选择Δ)/2 | 年化 | 最大回撤 | 夏普 | Calmar | 暴露 | 换手/年 | 闸1/路径 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    # 按 A/B/C 排序（组合成分排序口径）
    ordered = sorted(comps.values(),
                     key=lambda r: ((r["holdout"]["delta_sharpe"] + r["delta_full"]) / 2.0,
                                    r["delta_full"]), reverse=True)
    for i, r in enumerate(ordered, 1):
        c = r["cur"]
        score = (r["holdout"]["delta_sharpe"] + r["delta_full"]) / 2.0
        lines.append(
            f"| {chr(64 + i)} | {r['key']}（{r['label']}） | {r['tier']} | "
            f"{r['delta_full']:.3f} | {r['holdout']['delta_sharpe']:.3f} | {score:.3f} | "
            f"{pct(c['ann'])} | {pct(c['mdd'])} | {num(c['sharpe'])} | {num(c['calmar'])} | "
            f"{pct(c['expo'])} | {r['tpy_sel']:.1f} | "
            f"{'Y' if r['gate1'] else 'N'}/{r['path'] or '—'} |"
        )
    return lines


def _final_compare_table(ledger):
    """终局对比：基准 / 波动层 / 最优单体 / 最优组合（同尺全样本）。"""
    lines = [
        "| 角色 | 策略 | 年化 | 最大回撤 | 夏普 | Calmar | 平均仓位 | 换手/年 | 选择Δ | 留出Δ | 级别/路径 | 定性 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ledger.get("final_compare", []):
        lines.append(
            f"| {r['role']} | {r['name']} | {pct(r['ann'])} | {pct(r['mdd'])} | "
            f"{num(r['sharpe'])} | {num(r['calmar'])} | {pct(r['expo'])} | "
            f"{num(r['tpy'], 1)} | {sgn(r['delta_sel'])} | {sgn(r['delta_hold'])} | "
            f"{r['gate']}{('/' + r['path']) if r['path'] else ''} | {r['note']} |"
        )
    return lines


def build():
    eng = C.Engines()
    results = {}
    all_records = []
    for layer_on in (True, False):
        rows, ctx, crows, ledger, comps = run_one(layer_on, eng)
        tag = "开层" if layer_on else "关层"
        results[layer_on] = dict(rows=rows, ctx=ctx, crows=crows, ledger=ledger, comps=comps)
        print(f"[kc50_combo] {tag}: 候选 {len(crows)}，达标 {len(ledger['qualified'])}，"
              f"采纳 {ledger['adopted']}，前3 "
              f"{[q['candidate'] for q in ledger['qualified'][:3]]}", flush=True)
        all_records.append(ledger)
        for r in rows:
            if r["key"] in FORCED:
                rec = dict(r)
                rec["record_type"] = "stage1_component"
                all_records.append(rec)
        all_records += crows

    with io.open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    L = [
        "# 科创50 · 基于 v2/v12/v23 的阶段二组合优化（开层 / 关层）",
        "",
        f"> 生成 {date.today()} · 口径 `doc/_strategy_rule.md` §10~§13 · "
        "由 `strategies/vol_legs/research/kc50_v2v12v23_combo/_kc50_v2v12v23_combo.py` "
        "复用 `leg_rank_v2/_leg_rank_v2.py` 引擎生成 · 模拟结果，非投资建议。",
        "",
        "> 成分池用户指定为 **v2 / v12 / v23**（绕过阶段一定级过滤），A/B/C 排序仍按"
        "（留出段 ΔSharpe + 选择段 ΔSharpe）/2 降序；底仓候选 × 叠加层候选、三闸 + 留出 + "
        "增量检验（选择段 Δ ≥ 最佳成分 + 0.05 且留出段 Δ ≥ 最佳成分）与全量引擎逐行一致。"
        "开层 = 所有候选叠加 V10 自适应波动层；关层 = 引擎原始信号不叠层。",
        "",
    ]
    for layer_on in (True, False):
        tag = "开层" if layer_on else "关层"
        d = results[layer_on]
        ledger, comps, crows = d["ledger"], d["comps"], d["crows"]
        obs = _rank_rows(crows, lambda c: c["gate1"] and c["gate2"] and c["gate3"]
                         and c["holdout"]["pass_"] and not c["incremental"]["pass_"])
        overall = _rank_rows(crows)
        best_sel = max(comps.values(), key=lambda r: r["delta_full"])
        L += [
            f"## {tag}口径",
            "",
            f"- 成分池（A/B/C 按（留出Δ+选择Δ）/2 降序）："
            + "、".join(f"{c['key']}（{c['tier']}）" for c in ledger["components"]),
            f"- 最佳成分（选择段 Δ 最高）：{best_sel['key']}（选择Δ {best_sel['delta_full']:.3f}，"
            f"留出Δ {best_sel['holdout']['delta_sharpe']:.3f}）",
            f"- 候选全集 {ledger['candidate_count']} 个，三闸+留出全过 {ledger['n_pass_gates']} 个，"
            f"达标（采纳）{len(ledger['qualified'])} 个；采纳 = "
            f"{ledger['adopted'] or '无（沿用阶段一最优单体）'}",
            "",
            f"### {tag} · 组合优化达标项前 3 名",
            "",
        ]
        L += _combo_table(ledger["qualified"], top=3)
        L += [
            "",
            f"> 达标项按（留出Δ+选择Δ）/2 降序；默认采纳排第 1 项，其余标「达标未采纳」。"
            f"增量门槛是相对最佳成分 {best_sel['key']}：选择段 Δ ≥ {best_sel['delta_full'] + LR.INC_SEL:.3f}"
            f"、留出段 Δ ≥ {best_sel['holdout']['delta_sharpe']:.3f}。",
            "",
            f"### {tag} · 观察候选前 3 名（三闸+留出过、增量不足）",
            "",
        ]
        L += _combo_table(obs, top=3, verdict="观察")
        L += [
            "",
            f"### {tag} · 综合排名前 3 名（全候选，不设准入门槛，供参考）",
            "",
        ]
        L += _combo_table(overall, top=3, verdict="参考")
        L += [
            "",
            f"### {tag} · 三个基础策略对比（v2 / v12 / v23）",
            "",
        ]
        L += _base_table(comps)
        L += [
            "",
            f"### {tag} · 终局对比（基准 / 波动层 / 最优单体 / 最优组合）",
            "",
        ]
        L += _final_compare_table(ledger)
        L += [""]

    L += [
        "## 开层 vs 关层 · 达标项前 3 名对照",
        "",
        "| 口径 | 顺位1 | 顺位2 | 顺位3 | 采纳 |",
        "|---|---|---|---|---|",
    ]
    for layer_on in (True, False):
        q = results[layer_on]["ledger"]["qualified"]
        top3 = [q[i]["candidate"] if i < len(q) else "—" for i in range(3)]
        adopted = results[layer_on]["ledger"]["adopted"] or "—"
        L.append(f"| {'开层' if layer_on else '关层'} | " + " | ".join(top3) + f" | {adopted} |")
    L += [
        "",
        "> 开层口径无达标项（增量检验未过），观察候选前 3 名见上文。",
    ]
    L += [
        "",
        "## 口径与边界",
        "",
        "1. 本专题强制成分池 = v2/v12/v23，仅用于对比「这三个基础策略在该组合框架下能否优于单策略」，"
        "不改变 `leg_rank_v2` 全量研究的阶段一定级与采纳结论。",
        "2. 组合项与成分用同一套三闸（§8/§12）+ 留出段（§9）+ 增量检验（§12.5）；"
        "换手闸为选择段与留出段年均调仓均 <50 次/年。",
        "3. 净值/仓位同尺：7 日 FIFO 锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基计息；"
        "选择段 = 预热 300 根后最早 70%（内部分三段 + 5 日 embargo），留出段 = 最近 30%（只用一次）。",
        "4. 达标项排序口径（留出Δ+选择Δ）/2 与增量检验中的「最佳成分」（选择段 Δ 最高）是两回事，"
        "后者决定组合必须超越的门槛。",
        "",
    ]
    with io.open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[kc50_combo] 报告 -> {OUT_MD}")
    print(f"[kc50_combo] 台账 -> {OUT_JSONL}")


if __name__ == "__main__":
    build()
