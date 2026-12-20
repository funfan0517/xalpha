# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md（新版对比规则）重跑 9 策略 × 31 标的对比（两阶段 + 阶段三绘图）。

实现复用 research/strategy_compare/_rule_compare.py 的 evaluate_stage1/evaluate_stage2
（它本身就是 doc/_strategy_rule.md 的忠实实现，禁止再抄一份判定逻辑以免口径漂移）；
本脚本只负责：切到本目录的输出路径、按本目录署名重写报告抬头、落盘 MD + JSONL，
并在末尾调用 _rule_plot.plot_stage3 出开波动层口径的四策略同尺图。

产物（相对本文件）：_rule_full.md、_rule_full.jsonl、charts/（开波动层四策略图）。
模拟结果，非投资建议；研究产物，不进每日看板/调度。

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
_SC = os.path.join(_RES, "strategy_compare")                   # 完整版规则的实现所在
for _p in (_HERE, _SC, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load import frozen_load  # noqa: E402
from _rule_plot import plot_stage3  # noqa: E402

OUT_MD = os.path.join(_HERE, "_rule_full.md")
OUT_JSONL = os.path.join(_HERE, "_rule_full.jsonl")


def build_md(s1, s2, meta):
    """复用完整版报告正文（口径/表格/闸门字段完全一致），只改抬头署名与产物名。"""
    txt = RC.build_md(s1, s2, meta)
    txt = txt.replace("strategies/tech_indicators/research/strategy_compare/_rule_compare.py",
                      "strategies/tech_indicators/research/rule_full/_rule_full.py")
    txt = txt.replace("_rule_compare.jsonl", "_rule_full.jsonl")
    txt = txt.replace(f"> 生成 {date.today()}",
                      f"> 生成 {date.today()}（本目录 `_rule_full.py` 复跑；判定逻辑 imports `_rule_compare.py`）")
    return txt


def main():
    ind, lk = frozen_load()
    meta = {x["code"]: x for x in S._pool.rows()}
    names = S.names(meta)
    RC.NAMES = names

    s1, s2 = [], []
    for code, r in ind.items():
        print(f"[rule_full] s1 {code} ...", flush=True)
        rows = RC.evaluate_stage1(code, r, lk, names)
        if rows:
            s1 += rows
        print(f"[rule_full] s2 {code} ...", flush=True)
        _frozen, rows2 = RC.evaluate_stage2(code, r, rows or [], lk, names)
        if rows2:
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
