#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md（完整版规则）重跑 V13 候选温度算法（9 候选 × 3 样本）。

口径继承 research/v13_research/_v13_research.md：9 个温度候选（abs_div/south 仅参考）、
A股4指数 / 含港股5指数 / 7只基金三样本，月度再平衡。

实现复用（禁止再抄一份判定逻辑以免口径漂移）：
  * 阶段一（三段一致性 + top_m + 换手闸 + 留出验收）与阶段二（成分 + 固定底仓/叠加层
    + 三闸 + 留出 + 增量检验）完全复用 research/v13_select/select.py 的
    run_sample / _stage2_sample；本脚本只切输出路径、把结果压成 JSONL
    （stage/tier/label/candidate/components/delta_sel/delta_hold ...）并重写报告抬头。
  * 执行层与组件同样来自 research/_v13_rule_common.py（与 select.py 同源）。

产物（相对本文件）：_rule_full.md、_rule_full.jsonl、charts/ 下四策略同尺图。
模拟结果，非投资建议；研究产物，不进每日看板/调度。

用法：python strategies/dividend/v13_divtemp/research/rule_full/_rule_full.py
"""
from __future__ import annotations

import os
import sys
from datetime import date

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))            # research/rule_full
_RES = os.path.dirname(_HERE)                                  # research
for _p in (_HERE, _RES):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _v13_rule_common as E  # noqa: E402
SL = E.SL  # 完整版判定权威实现（经 importlib 加载，避开标准库 select）

OUT_MD = os.path.join(_HERE, "_rule_full.md")
OUT_JSONL = os.path.join(_HERE, "_rule_full.jsonl")

BH = E.BH
LABELS = E.LABELS


def _rows_from_sample(s: dict) -> tuple:
    """把 select.py 的 sample 结果压成 stage1 / stage2 行。"""
    per = s["per"]
    s1 = []
    for c in LABELS:
        p = per[c]
        sel, hold = p["sel"], p["hold"]
        g1, g2, g3 = p["g1"], p["g2"], p["g3"]
        hv = p.get("hold_val") or {}
        segl = p.get("segs") or []
        s1.append(dict(
            code=s["name"], name=s["name"], label=c, stage=1,
            tier=p["grade"], sample_ok=s["sufficient"],
            passed=bool(g1["ok"] and g2 is not None and g2["ok"] and g3["ok"]),
            gate=("配置" if p["grade"] == "配置" else "观察" if p["grade"] == "观察" else "—"),
            path=g1["path"], ranks=g2["ranks"] if g2 else [], top_m=s["top_m"], bottom=s["bottom"],
            start=str(s["start"].date()), end=str(s["end"].date()),
            seg_delta=[x["d_sharpe"] for x in segl],
            bh_sel_sharpe=sel["bench_sharpe"],
            bh_hold_sharpe=(hold["bench_sharpe"] if hold else np.nan),
            cur=dict(ann=sel["cagr"], vol=sel["vol"], mdd=sel["mdd"], sharpe=sel["sharpe"],
                     calmar=sel["calmar"], expo=sel["exposure"], tpy=sel["tpy"]),
            bh_full=dict(ann=s["bench"]["cagr"], mdd=s["bench"]["mdd"],
                         sharpe=s["bench"]["sharpe"]),
            gross=dict(ann=np.nan, vol=np.nan, sharpe=np.nan),  # 完整版基线不单独出毛夏普
            hold=dict(ann=hold["cagr"] if hold else np.nan, mdd=hold["mdd"] if hold else np.nan,
                      sharpe=hold["sharpe"] if hold else np.nan,
                      expo=hold["exposure"] if hold else np.nan, tpy=hold["tpy"] if hold else np.nan),
            delta_sel=sel["d_sharpe"], delta_hold=hold["d_sharpe"] if hold else np.nan,
            delta_full=sel["d_sharpe"], delta_mdd=sel["d_mdd"],
            gate1=g1["ok"], gate2=(g2["ok"] if g2 else False), gate3=g3["ok"],
            hold_ok=bool(hv.get("ok")), holdout=hv,
        ))

    st2 = s.get("stage2") or {}
    s2 = []
    cands = st2.get("candidates") or []
    for r in cands:
        sel, hold = r["sel"], r["hold"]
        s2.append(dict(
            code=s["name"], name=s["name"], stage=2, tier=r["grade"],
            candidate=r["name"], base=r["base"], overlay=r["overlay"],
            components=[x["cand"] for x in st2.get("ingredients", [])],
            baseline=(st2.get("best_ingredient") or {}).get("cand", ""),
            gates=dict(g1=r["g1"]["ok"], g2=r["g2"]["ok"], g3=r["g3"]["ok"],
                       holdout=r["hold_val"]["ok"], incremental=r["inc"]["ok"]),
            path=r["g1"]["path"],
            delta_sel=sel["d_sharpe"], delta_hold=hold["d_sharpe"], delta_full=sel["d_sharpe"],
            cur=dict(ann=sel["cagr"], mdd=sel["mdd"], sharpe=sel["sharpe"],
                     expo=sel["exposure"], tpy=sel["tpy"]),
            hold=dict(sharpe=hold["sharpe"], mdd=hold["mdd"], expo=hold["exposure"]),
            inc=r["inc"], fail=r["fail"],
        ))
    if not cands:
        s2.append(dict(code=s["name"], name=s["name"], stage=2, tier="不启动",
                       candidate="—", components=[], baseline="", gates=dict(),
                       delta_sel=np.nan, delta_hold=np.nan, delta_full=np.nan,
                       cur=dict(ann=np.nan, mdd=np.nan, sharpe=np.nan, expo=np.nan, tpy=np.nan),
                       hold=dict(sharpe=np.nan, mdd=np.nan, expo=np.nan),
                       reason=st2.get("reason", "")))
    info = dict(sample=s["name"], started=st2.get("started", False),
                components=[x["cand"] for x in st2.get("ingredients", [])],
                adopted=st2.get("adopted"), reason=st2.get("reason", ""))
    return s1, s2, info


def build_md(raw, samples, infos) -> str:
    n_config = sum(1 for s in samples for c in LABELS if s["per"][c]["grade"] == "配置")
    n_obs = sum(1 for s in samples for c in LABELS if s["per"][c]["grade"] == "观察")
    n_adopt = sum(1 for s in samples if (s.get("stage2") or {}).get("adopted"))
    L = ["# V13 候选温度算法 · 按 doc/_strategy_rule.md 重跑（完整版，9 候选 × 3 样本）", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v13_divtemp/research/rule_full/_rule_full.py` · "
             "规则 `doc/_strategy_rule.md`。口径继承 `research/v13_research/_v13_research.md`"
             "（9 温度候选 / 3 样本 / 月度温度折扣）；判定逻辑复用 `research/v13_select/select.py`。")
    L.append("> 模拟结果，非投资建议；研究产物，不进每日看板/调度。")
    L += ["", "## 0. 冻结口径（完整版规则）", ""]
    L.append(E._md_table(["项", "冻结值", "项", "冻结值"], [
        ["切段", "选择段 70% / 留出段 30%（三等段 + 1 月 embargo）", "预热", "300 根(日频)→12 月；分位面板算满 36 月"],
        ["top_m / bottom", f"{samples[0]['top_m']} / rank>{samples[0]['bottom']}（N={samples[0]['n_cand']}）", "暴露下限", "常规 10%（弱势 5%）；叠波动层再减半"],
        ["闸1 有效性", "路径A：三段>−0.2且≥2段>0、整体>0、MDD恶化≤2pp；路径B：MDD改善≥基准一半", "闸2 一致性", "≥2 段进 top_m、最多 1 段掉后 1/3"],
        ["闸3 调仓", "tpy<50 次/年（选择段与留出段均验）", "留出验收", "口径同闸1 + 留出整体 ΔSharpe>−0.1"],
        ["阶段二增量", "选择段 ΔSharpe≥最佳成分+0.05 且 留出段 ΔSharpe≥最佳成分", "组合候选", "A/E2_AB/E3_ABC/MIN2/MAX2/ROT/SW × CAP_A(10/15/20)/LAYER_A/XC_A"],
        ["三级定级", "配置 / 观察 / 不参与；样本不足归不参与", "记账", "cash 1.40%/年、月频、10pp 阈值、成本 0"],
    ]))
    L += ["", "## 1. 样本与切段", ""]
    L.append(E._md_table(["样本", "共同月", "选择段三段", "留出段", "弱势", "top_m/bottom",
                          "恒持年化(全样本)", "恒持回撤(全样本)", "恒持夏普(全样本)"],
        [[s["name"], f"{s['start']:%Y-%m}~{s['end']:%Y-%m}({s['n']})",
          "、".join(f"{b['start']}~{b['end']}({b['n']})" for b in s["sel_bounds"]),
          f"{s['hold_bound']['start']}~{s['hold_bound']['end']}({s['hold_bound']['n']})",
          "是" if s["weak_leg"] else "否", f"{s['top_m']}/{s['bottom']}",
          f"{s['bench']['cagr']:.2f}%", f"{s['bench']['mdd']:.2f}%",
          f"{s['bench']['sharpe']:.2f}"] for s in samples]))
    L.append("")
    L.append("> 恒持基准 = 满仓等权买入持有（规则 §4 单一基准）；年化/回撤/夏普为样本全区间口径，"
             "现金 1.40%/年、成本 0；回撤为负值，越接近 0 越浅。")
    L += ["", "## 2. 阶段一 · 三闸 + 留出验收", ""]
    L.append(f"- 定级：**配置 {n_config}** / 观察 {n_obs}；样本不足 "
             f"{sum(1 for s in samples if not s['sufficient'])} 个样本。")
    rows1 = []
    for s in samples:
        for c in LABELS:
            p = s["per"][c]
            segs = [E.num(x["d_sharpe"], 2) for x in p["segs"]] if p["segs"] else ["—"] * 3
            cur = p["sel"]
            rows1.append([s["name"], c, *segs, E.num(cur["d_sharpe"], 2),
                          f"{cur['cagr']:.2f}%", f"{cur['mdd']:.2f}%", f"{cur['sharpe']:.2f}",
                          "√" if p["g1"]["ok"] else "×", "√" if (p["g2"] and p["g2"]["ok"]) else "×",
                          "√" if p["g3"]["ok"] else "×",
                          "√" if (p.get("hold_val") or {}).get("ok") else "×", p["grade"]])
    L += ["", E._md_table(["样本", "候选", "段1Δ", "段2Δ", "段3Δ", "整体Δ",
                           "年化(选择段)", "回撤(选择段)", "夏普(选择段)",
                           "闸1", "闸2", "闸3", "留出", "级别"], rows1)]
    L.append("")
    L.append("> 候选年化/回撤/夏普为选择段(70%)口径，与整体Δ同段；回撤为负值，越接近 0 越浅。")
    L += ["", "## 3. 阶段二 · 组合优化", ""]
    L.append(f"- 采纳 **{n_adopt}** 项（其余沿用阶段一定级或阶段一单策略）。")
    rows2 = []
    for s in samples:
        st2 = s.get("stage2") or {}
        for r in st2.get("candidates") or []:
            if r["grade"] == "采纳":
                rows2.append([s["name"], r["name"], "/".join(x["cand"] for x in st2.get("ingredients", [])),
                              E.num(r["sel"]["d_sharpe"], 2), E.num(r["hold"]["d_sharpe"], 2),
                              "√" if r["inc"]["ok"] else "×", r["grade"]])
    L += ["", E._md_table(["样本", "组合候选", "成分", "选择Δ", "留出Δ", "增量", "定级"], rows2)]
    L += ["", "## 4. 口径与维护", ""]
    L.append("1. 判定逻辑全部来自 `research/v13_select/select.py`，本文件只切输出路径与报告抬头，避免口径漂移。")
    L.append("2. 判定字段逐项落盘 `_rule_full.jsonl`：`tier`/`passed`/`gate1/2/3`/`holdout`/`cur`（选择段年化/回撤/夏普）/`bh_full`（全样本恒持基准年化/回撤/夏普）（阶段一）、"
             "`gates`/`inc`/`adopted`/`components`（阶段二）。引用结论请读字段，不硬写策略名。")
    L.append("3. 重跑：`python strategies/dividend/v13_divtemp/research/rule_full/_rule_full.py`。")
    L.append("")
    return "\n".join(L)


def main():
    raw, res = E.load_raw()
    E.set_raw(raw, res)
    samples = []
    for name, codes, kind, desc in E.SAMPLES:
        print(f"[rule_full] {name} ...", flush=True)
        s = SL.run_sample(name, codes, kind, desc, res, raw)
        s["stage2"] = SL._stage2_sample(s, raw, res)
        samples.append(s)

    all_s1, all_s2, infos = [], [], []
    for s in samples:
        a, b, info = _rows_from_sample(s)
        all_s1 += a
        all_s2 += b
        infos.append(info)

    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_md(raw, samples, infos))
    E.write_jsonl(OUT_JSONL, all_s1 + all_s2)
    n_config = sum(1 for s in samples for c in LABELS if s["per"][c]["grade"] == "配置")
    n_adopt = sum(1 for s in samples if (s.get("stage2") or {}).get("adopted"))
    print(f"[rule_full] 阶段一配置 {n_config} · 阶段二采纳 {n_adopt} → {OUT_MD}")

    from _rule_plot import plot_stage3
    plot_stage3(all_s1, all_s2, raw, res, append_md=True)


if __name__ == "__main__":
    main()
