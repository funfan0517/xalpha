# -*- coding: utf-8 -*-
"""今日操作：rule_full 阶段三衍生的「最优策略夏普 ≥ 0.6」标的仓位排序表。

口径（完全复用 rule_full/_rule_plot.build_curves，指数口径取最新已收盘日，不冻结）：
1. 先移除「最优策略夏普 < 0.6」的标的 —— 夏普为选择段**绝对**夏普，
   与 _rule_full.md「逐标的策略总览」同口径（非 Δ）。
2. 剩余标的列出：最优策略数据表现（夏普/年化/MDD/暴露/换手）、
   今日仓位（最优组合策略末根信号）、波动层仓位（波动层叠加基准末根信号）、
   总仓位：最优策略已自带波动层时 = 今日仓位（不重复叠层），
   否则 = 今日仓位 × 波动层仓位。
3. 按总仓位降序排序，前 5 名以 ★ 标注。

「今日仓位」为最新已收盘末根（见抬头「行情截至」）信号，非实时当日，非 ETF 实盘口径。

产物（相对本文件）：_daily_ops.md。
模拟结果，非投资建议；前五及仓位已列入每日操作看板板块5（由 research/_board5_positions.py 解析）。

用法：python strategies/tech_indicators/research/rule_full/daily/_daily_ops.py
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

_HERE = os.path.dirname(os.path.abspath(__file__))            # rule_full/daily
_RULE = os.path.dirname(_HERE)                                  # rule_full
_RES = os.path.dirname(_RULE)                                   # research
for _p in (_HERE, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import build_curves  # noqa: E402

OUT_MD = os.path.join(_HERE, "_daily_ops.md")
SHARPE_MIN = 0.60
TOP_N = 5


def _pct(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.1f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _label_has_layer(label, code):
    """单条策略仓位是否已自带波动层（口径同 _rule_compare.HAS_VOL_LAYER）。

    v20 恒含层；v17 八态逐标看 vol_layer_of 是否配置（无配置则不含层）。
    """
    if label not in RC.HAS_VOL_LAYER:
        return False
    if label == "v17 八态":
        return S.V17_RULE.vol_layer_of(code) is not None
    return True


def _has_vol_layer(short, inherited, arow, code):
    """最优策略是否已含波动层；含层则总仓位不再叠乘独立波动层。

    - 沿用单体：v20 恒含层 / v17 八态按逐标 vol_layer_of。
    - 采纳项：CAP_A_TV*/LAYER_A 内嵌层；或主成分已含层（如 SW 主成分为 v20）。
    返回 (是否含层, 判定依据)。
    """
    if inherited:
        ok = _label_has_layer(short, code)
        return ok, ("单体自带层" if ok else "")
    cand = (arow or {}).get("candidate", "")
    comps = (arow or {}).get("components") or []
    if cand.startswith(("CAP_A", "LAYER_A")):
        return True, f"{cand} 内嵌层"
    if comps and _label_has_layer(comps[0], code):
        return True, f"主成分 {comps[0]} 含层"
    return False, ""


def main():
    ind, lk, idx_meta = index_load()
    n_extended = sum(1 for x in idx_meta.values() if x.get("tail_extended"))
    jl = os.path.join(_RULE, "_rule_full.jsonl")
    with io.open(jl, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]

    adopt_by_code = {r["code"]: r for r in s2 if r.get("tier") == "采纳"}
    meta = {x["code"]: x for x in S._pool.rows()}
    names = S.names(meta)

    records, dropped = [], []
    for code in ind:
        b = build_curves(code, ind[code], lk, s1, s2)
        rr = b["roles"]
        combo = rr["最优组合策略"]
        shp = combo["metrics"]["sharpe"]
        today = combo["today"]
        vol = rr["波动层策略"]["today"]
        nm = names.get(code, code)
        if shp is None or not np.isfinite(shp) or shp < SHARPE_MIN:
            dropped.append((nm, shp))
            continue
        inherited = combo.get("inherited", False)
        has_layer, layer_reason = _has_vol_layer(
            combo.get("short", ""), inherited,
            None if inherited else adopt_by_code.get(code), code)
        records.append(dict(
            name=nm, code=code, short=combo.get("short", ""),
            inherited=inherited, has_layer=has_layer, layer_reason=layer_reason,
            m=combo["metrics"], today=today, vol=vol,
            total=today if has_layer else today * vol,
        ))

    records.sort(key=lambda r: -r["total"])

    L = []
    L.append("# 今日操作 · 最优策略夏普 ≥ 0.6 标的仓位排序")
    L.append("")
    L.append(f"> 生成 {date.today()}；判定取自 `rule_full/_rule_full.jsonl`，"
             f"仓位复用 `rule_full/_rule_plot.build_curves()`，指数口径行情截至 {CUTOFF}。")
    L.append("> **指数口径**：行情与信号取 31 只行业主题 ETF 对应的场内指数（价格指数，不含分红）；"
             "非 ETF 实盘口径。「今日仓位」= 最新已收盘末根信号，非实时当日。"
             + (f"其中 {n_extended} 只指数官方源更新滞后，末根按对应 ETF 日收益率外推补齐到 "
                f"{CUTOFF}（volume 沿用末根）。" if n_extended else ""))
    L.append("> 模拟结果，非投资建议；前五及仓位已列入每日操作看板板块5（由 research/_board5_positions.py 解析）。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **筛选**：先移除「最优策略夏普 < {SHARPE_MIN:.2f}」的标的；夏普为选择段**绝对**夏普，"
             "与 `_rule_full.md`「逐标的策略总览」同口径（非 Δ）。"
             f"31 标的中保留 {len(records)} 个、剔除 {len(dropped)} 个。")
    L.append("2. **最优策略**：阶段二采纳项，无则沿用最优单体（列内标「沿用单体」）；"
             "数据表现 = 夏普/年化/MDD/暴露/换手（年），同为选择段口径。")
    L.append("3. **今日仓位** = 最优组合策略末根信号；**波动层仓位** = 波动层叠加基准末根信号（逐标 TV）；"
             "**总仓位**：最优策略已自带波动层时 = 今日仓位（不重复叠层），否则 = 今日仓位 × 波动层仓位。")
    L.append(f"4. **排序**：按总仓位降序；前 {TOP_N} 名以 ★ 标注。")
    L.append("")
    L.append("| 排名 | 标的 | 最优策略 | 夏普 | 年化 | MDD | 暴露 | 换手(年) | 今日仓位 | 波动层仓位 | 总仓位口径 | 总仓位 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(records, 1):
        m = r["m"]
        rank = f"★{i}" if i <= TOP_N else str(i)
        nm = f"**{r['name']}**" if i <= TOP_N else r["name"]
        short = r["short"] + ("（沿用单体）" if r["inherited"] else "")
        basis = "已含层·不叠" if r["has_layer"] else "今日×波动层"
        cells = [rank, nm, short, _num(m["sharpe"]), _pct(m["ann"]), _pct(m["mdd"]),
                 _pct(m["expo"]), f"{m['tpy']:.0f}", _pct(r["today"]), _pct(r["vol"]),
                 basis, _pct(r["total"])]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")
    L.append("> 7 日锁仓（破锁才收 1.5%）+ 10pp 幅度阈值 + 空仓 1.40% 货基；T 日收盘决策→次日收益；"
             "模拟结果，非投资建议。")
    L.append("")
    L.append("### 含波动层标的（总仓位直接取策略今日仓位，不叠乘）")
    L.append("")
    layered = [r for r in records if r["has_layer"]]
    if layered:
        L.append("| 标的 | 最优策略 | 今日仓位 | 波动层仓位(不参与计算) | 判定依据 |")
        L.append("|---|---|---|---|---|")
        for r in sorted(layered, key=lambda x: -x["total"]):
            L.append(f"| {r['name']} | {r['short']} | {_pct(r['today'])} | "
                     f"{_pct(r['vol'])} | {r['layer_reason']} |")
    else:
        L.append("无。")
    L.append("")
    L.append("### 剔除标的（最优策略夏普 < 0.6）")
    L.append("")
    L.append("| 标的 | 最优策略夏普 |")
    L.append("|---|---|")
    for nm, shp in sorted(dropped, key=lambda x: (-(x[1] if x[1] is not None and np.isfinite(x[1]) else -np.inf))):
        L.append(f"| {nm} | {_num(shp)} |")
    L.append("")

    # 附加展示：按「今日仓位」降序（仅展示，不影响主表排序与看板解析）
    L.append("## 附：按今日仓位降序排序（仅展示）")
    L.append("")
    L.append("> 仅作展示对照，不改变上方主表的「总仓位降序」排序，也不影响每日看板前五。"
             "「今日仓位」= 最优组合策略末根信号（不含独立波动层叠加）；"
             "「总仓位」仍按口径说明第 3 条计算。")
    L.append("")
    L.append("| 展示序 | 标的 | 最优策略 | 今日仓位 | 波动层仓位 | 总仓位口径 | 总仓位 |")
    L.append("|---|---|---|---|---|---|---|")
    by_today = sorted(records, key=lambda r: -r["today"])
    for i, r in enumerate(by_today, 1):
        short = r["short"] + ("（沿用单体）" if r["inherited"] else "")
        basis = "已含层·不叠" if r["has_layer"] else "今日×波动层"
        cells = [str(i), r["name"], short, _pct(r["today"]), _pct(r["vol"]),
                 basis, _pct(r["total"])]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")

    # 附加展示：按「波动层仓位」降序（仅展示，不影响主表排序与看板解析）
    L.append("## 附：按波动层仓位降序排序（仅展示）")
    L.append("")
    L.append("> 仅作展示对照，不改变上方主表的「总仓位降序」排序，也不影响每日看板前五。"
             "「波动层仓位」= 波动层叠加基准末根信号（逐标 TV），与主表同口径；"
             "「总仓位」仍按口径说明第 3 条计算。")
    L.append("")
    L.append("| 展示序 | 标的 | 最优策略 | 波动层仓位 | 今日仓位 | 总仓位口径 | 总仓位 |")
    L.append("|---|---|---|---|---|---|---|")
    by_vol = sorted(records, key=lambda r: -r["vol"])
    for i, r in enumerate(by_vol, 1):
        short = r["short"] + ("（沿用单体）" if r["inherited"] else "")
        basis = "已含层·不叠" if r["has_layer"] else "今日×波动层"
        cells = [str(i), r["name"], short, _pct(r["vol"]), _pct(r["today"]),
                 basis, _pct(r["total"])]
        L.append("| " + " | ".join(cells) + " |")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print(f"[daily_ops] 保留 {len(records)} / 剔除 {len(dropped)} 标的（夏普≥{SHARPE_MIN:.2f}）"
          f"· 含波动层 {len(layered)} → {OUT_MD}")
    for i, r in enumerate(records[:TOP_N], 1):
        basis = "含层不叠" if r["has_layer"] else f"今日×波动层"
        print(f"  ★{i} {r['name']} {r['short']} 总仓位 {_pct(r['total'])} "
              f"[{basis}] (今日 {_pct(r['today'])} / 波动层 {_pct(r['vol'])})")


if __name__ == "__main__":
    main()
