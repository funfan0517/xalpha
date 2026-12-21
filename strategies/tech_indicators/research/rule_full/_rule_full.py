# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md（新版对比规则）重跑 9 策略 × 31 行业指数对比（两阶段 + 阶段三绘图）。

数据口径：**指数口径** —— 31 只行业主题 ETF 对应的场内指数（复用
research/strategy_compare/_rule_compare_index.py 的取数与指标口径；冻结截至 2026-12-17；
本地快照 rule_full/_index_klines.json）。非 ETF 实盘口径：价格指数不含分红，成交量为
成分股合计口径，v4/v6/v17 量能判断与 v17 按 ETF 代码配置的参数未按指数重标。

实现复用 research/strategy_compare/_rule_compare.py 的 evaluate_stage1/evaluate_stage2
（它本身就是 doc/_strategy_rule.md 的忠实实现，禁止再抄一份判定逻辑以免口径漂移）；
本脚本只负责：切到本目录的输出路径、按本目录署名重写报告抬头、落盘 MD + JSONL，
并在末尾调用 _rule_plot.plot_stage3 出开波动层口径的四策略同尺图。

产物（相对本文件）：_rule_full.md、_rule_full.jsonl、_index_klines.json（指数快照）、
charts/（开波动层四策略图）。模拟结果，非投资建议；研究产物，不进每日看板/调度。

用法：python strategies/tech_indicators/research/rule_full/_rule_full.py
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))            # research/rule_full
_RES = os.path.dirname(_HERE)                                  # research
for _p in (_HERE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import plot_stage3  # noqa: E402

OUT_MD = os.path.join(_HERE, "_rule_full.md")
OUT_JSONL = os.path.join(_HERE, "_rule_full.jsonl")


def build_md(s1, s2, meta):
    """复用完整版报告正文（口径/表格/闸门字段完全一致），只改抬头为 rule_full 指数口径。"""
    txt = RC.build_md(s1, s2, meta)
    txt = txt.replace("strategies/tech_indicators/research/strategy_compare/_rule_compare.py",
                      "strategies/tech_indicators/research/rule_full/_rule_full.py")
    txt = txt.replace("_rule_compare.jsonl", "_rule_full.jsonl")
    txt = txt.replace("（9 策略 × 31 标的）", "（9 策略 × 31 行业指数 · 指数口径）")
    txt = txt.replace(
        f"> 生成 {date.today()}",
        f"> 生成 {date.today()}（本目录 `_rule_full.py` 复跑；判定逻辑 imports `_rule_compare.py`；"
        f"指数口径：行情与信号取 31 只行业主题 ETF 对应的场内指数，冻结截至 {CUTOFF}）")
    txt = txt.replace(
        "模拟结果，非投资建议；研究产物，不进每日看板/调度。",
        "模拟结果，非投资建议；研究产物，不进每日看板/调度。\n"
        "> **指数口径边界**：指数为价格指数（不含分红），成交量为成分股合计口径；"
        "v4/v6/v17 量能判断与 v17 按 ETF 代码配置的参数未按指数重标；非 ETF 实盘口径。")
    # 各指数数据来源与样本区间
    src_rows, seen = [], set()
    for r in s1:
        c = r["code"]
        if c in seen or "index_code" not in r:
            continue
        seen.add(c)
        src_rows.append([
            c, r.get("etf_name", r["name"]), r.get("index_code", ""),
            r.get("index_name", ""), r.get("index_source", ""),
            str(r.get("index_bars", "")),
            f"{r.get('index_first', '')}~{r.get('index_last', '')}",
        ])
    if src_rows:
        block = ["### 0.1 指数数据来源（指数口径）", "",
                 RC.fmt(["ETF代码", "标的", "跟踪指数", "指数名称", "数据源", "bars", "区间"], src_rows), ""]
        txt = txt.replace("## 1. 阶段一 · 一页结论",
                          "\n".join(block) + "\n## 1. 阶段一 · 一页结论", 1)
    return txt


def main():
    ind, lk, idx_meta = index_load()
    meta = {x["code"]: x for x in S._pool.rows()}
    names = S.names(meta)
    RC.NAMES = names

    s1, s2 = [], []
    for code, r in ind.items():
        print(f"[rule_full] s1 {code} ...", flush=True)
        rows = RC.evaluate_stage1(code, r, lk, names)
        print(f"[rule_full] s2 {code} ...", flush=True)
        _frozen, rows2 = RC.evaluate_stage2(code, r, rows or [], lk, names)
        proxym = idx_meta.get(code, {})
        if rows:
            for row in rows:
                row.update(proxym)
            s1 += rows
        if rows2:
            for row in rows2:
                row.update(proxym)
            s2 += rows2

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(build_md(s1, s2, meta))
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for r in s1 + s2:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")

    n_conf = sum(1 for r in s1 if r["tier"] == "配置")
    n_obs = sum(1 for r in s1 if r["tier"] == "观察")
    n_adopt = sum(1 for r in s2 if r["tier"] == "采纳")
    print(f"[rule_full] 阶段一 {len(s1)} 条（配置 {n_conf} / 观察 {n_obs}）· "
          f"阶段二 {len(s2)} 条（采纳 {n_adopt}）→ {OUT_MD}")
    print("=" * 60 + f"\n完整版定级结论：配置 {n_conf}、观察 {n_obs}、不参与 {len(s1)-n_conf-n_obs}；"
          f"组合采纳 {n_adopt} 项。\n" + "=" * 60)

    # 阶段三：开波动层口径四策略同尺图（每标的单图 + 总览网格）
    plot_stage3(s1, s2, ind, lk, names, append_md=True)


if __name__ == "__main__":
    main()
