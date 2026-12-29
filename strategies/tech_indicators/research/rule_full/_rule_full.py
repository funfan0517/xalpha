# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md（新版对比规则）重跑 9 策略 × 31 行业指数对比（两阶段 + 阶段三绘图）。

数据口径：**指数口径** —— 31 只行业主题 ETF 对应的场内指数（复用
research/strategy_compare/_rule_compare_index.py 的取数与指标口径；每日取最新已收盘日，
不冻结；快照 rule_full/_index_klines.json 落后时自动联网补齐）。非 ETF 实盘口径：价格指数不含分红，成交量为
成分股合计口径，v4/v6/v17 量能判断与 v17 按 ETF 代码配置的参数未按指数重标。

实现复用 research/strategy_compare/_rule_compare.py 的 evaluate_stage1/evaluate_stage2
（它本身就是 doc/_strategy_rule.md 的忠实实现，禁止再抄一份判定逻辑以免口径漂移）；
本脚本只负责：切到本目录的输出路径、按本目录署名重写报告抬头、落盘 MD + JSONL，
并在末尾调用 _rule_plot.plot_stage3 出开波动层口径的四策略同尺图。

产物（相对本文件）：_rule_full.md、_rule_full.jsonl、_index_klines.json（指数快照）、
daily/charts/（开波动层四策略图）。模拟结果，非投资建议；研究产物，不进每日看板/调度。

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

# 用户指定定级覆盖（用户明确指令）：(标的, 策略) -> (目标定级, 指令日期)
# 仅改定级用于展示与阶段二成分；闸门/留出字段一律保留原值，便于复核是否过闸。
USER_TIER_OVERRIDE = {
    ("基建ETF广发", "v3 MACD+BOLL"): ("配置", "2026-12-21"),
    ("消费ETF汇添富", "v20 自适应波动层"): ("配置", "2026-12-21"),
    ("白酒基金LOF", "v4 BOLL_KDJ_MACD"): ("配置", "2026-12-29"),
}


def apply_user_override(rows):
    """按用户指定把目标策略改为配置级，留 user_override 字段；返回被覆盖的行。"""
    changed = []
    for r in rows:
        key = (r.get("name"), r.get("label"))
        if key in USER_TIER_OVERRIDE and r.get("stage") == 1:
            tier, dt = USER_TIER_OVERRIDE[key]
            r["tier_original"] = r["tier"]
            r["tier"] = tier
            r["user_override"] = f"{dt} 用户指定升为配置级"
            changed.append(r)
    return changed


def build_md(s1, s2, meta):
    """复用完整版报告正文（口径/表格/闸门字段完全一致），只改抬头为 rule_full 指数口径。"""
    txt = RC.build_md(s1, s2, meta)
    txt = txt.replace("strategies/tech_indicators/research/strategy_compare/_rule_compare.py",
                      "strategies/tech_indicators/research/rule_full/_rule_full.py")
    txt = txt.replace("_rule_compare.jsonl", "_rule_full.jsonl")
    txt = txt.replace("（10 策略 × 31 标的）", "（10 策略 × 31 行业指数 · 指数口径）")
    txt = txt.replace(
        f"> 生成 {date.today()}",
        f"> 生成 {date.today()}（本目录 `_rule_full.py` 复跑；判定逻辑 imports `_rule_compare.py`；"
        f"指数口径：行情与信号取 31 只行业主题 ETF 对应的场内指数，行情截至 {CUTOFF}）")
    txt = txt.replace(
        "模拟结果，非投资建议；研究产物，不进每日看板/调度。",
        "模拟结果，非投资建议；研究产物，不进每日看板/调度。\n"
        "> **指数口径边界**：指数为价格指数（不含分红），成交量为成分股合计口径；"
        "v4/v6/v17 量能判断与 v17 按 ETF 代码配置的参数未按指数重标；非 ETF 实盘口径。\n"
        "> **本研究两处口径偏离原文规则**（`doc/_strategy_rule.md` 未改）："
        "①留出验收整体 ΔSharpe 门槛由 −0.1 放宽到 −0.2；"
        "②新增第 10 条基础策略「v20 自适应波动层」（逐标的 TV_BY_LEG + ER20 滞回 + 10pp/5日死区），"
        "信号按本报告的指数价格现场计算，非 ETF 库口径。")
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
        apply_user_override(rows or [])          # 用户指定覆盖：让阶段二也见到新配置级成分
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

    overrides = [r for r in s1 if r.get("user_override")]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(build_md(s1, s2, meta))
    if overrides:
        with io.open(OUT_MD, "a", encoding="utf-8", newline="\n") as f:
            f.write("\n## 用户指定定级覆盖\n\n")
            f.write("> 按用户明确指令覆盖定级；闸门/留出字段保留原值，便于复核是否过闸。\n\n")
            f.write(RC.fmt(["标的", "策略", "原定级", "覆盖后", "三闸", "留出Δ", "是否自然过闸", "指令日期"], [
                [r["name"], r["label"], r.get("tier_original", "—"), r["tier"],
                 f"{int(r['gate1'])}{int(r['gate2'])}{int(r['gate3'])}",
                 RC.num(r["holdout"]["delta_sharpe"], 2),
                 "是" if (r["gate1"] and r["gate2"] and r["gate3"] and r["holdout"]["pass_"]) else "否",
                 r["user_override"].split()[0]]
                for r in overrides
            ]) + "\n")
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
