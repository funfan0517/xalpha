# -*- coding: utf-8 -*-
"""生成开层 / 关层对比报告（每标的 6 行：基准、波动层、开层单体/组合、关层单体/组合）。

另设「各标的基础策略汇总」章节，按标的去重列出表内出现过的 v1~v23 基础策略。
数据源为两份每日操作报告的机读产物（同尺计算，机械规则输出，非投资建议）：
- `../layer_on/_daily_report.json`
- `../layer_off/_daily_report_off.json`
基准与自适应波动层在两口径下完全相同 → 各只列一行并标注「两口径共用」；
其余四行按开层 / 关层分别列出最优单体与最优组合（沿用单体的组合会标注）。

用法：python strategies/vol_legs/research/leg_rank_v2/comparison/_report.py
产物：同目录 `_comparison_report.md`（图引用 `charts/_compare_{leg}.png`）。
"""
from __future__ import annotations

import io
import json
import os
import re
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_ON_JSON = os.path.join(_ROOT, "layer_on", "_daily_report.json")
_OFF_JSON = os.path.join(_ROOT, "layer_off", "_daily_report_off.json")
_ON_COMBO = os.path.join(_ROOT, "layer_on", "_leg_rank_v2_combo.jsonl")
_OFF_COMBO = os.path.join(_ROOT, "layer_off", "_leg_rank_v2_off_combo.jsonl")
_OUT = os.path.join(_HERE, "_comparison_report.md")


def pct(x, digits=2):
    return "—" if x is None else f"{float(x) * 100:.{digits}f}%"


def num(x, digits=3):
    return "—" if x is None else f"{float(x):.{digits}f}"


def sgn(x, digits=3):
    return "—" if x is None else f"{float(x):+.{digits}f}"


def pos(x):
    return "—" if x is None else f"{float(x) * 100:.1f}%"


def diff(x):
    return "—" if x is None else f"{float(x) * 100:+.1f}pp"


def cell(x):
    return str(x).replace("|", "\\|") if x is not None else "—"


HEADERS = ["口径", "策略", "基础策略", "今日持仓", "较前日", "最近调仓日", "年化", "最大回撤",
           "夏普", "Calmar", "平均仓位", "换手/年", "选择Δ", "留出Δ", "级别/路径", "说明"]
SEP = ["|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|"]


def load_components(path):
    """阶段二 combo ledger -> {leg: [A, B, C 对应的 v-key]}（按成分排序）。"""
    out = {}
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        o = json.loads(line)
        if o.get("record_type") == "ledger" and o.get("stage") == 2:
            out[o["leg"]] = [c["key"] for c in o.get("components", [])]
    return out


# 组合候选的底仓 id -> 用到了成分池 A/B/C 里的哪几条（索引 0/1/2）。
# SW = A（MA200 上方）+ 池内平均暴露最低的一条，其具体是哪条不落盘，列全池。
COMBO_BASES = {
    "A": (0,), "B": (1,), "C": (2,),
    "E2_AB": (0, 1), "MIN2": (0, 1), "MAX2": (0, 1),
    "E3_ABC": (0, 1, 2), "ROT": (0, 1, 2),
    "SW": (0, 1, 2),
}


def base_strategy(r, m, comps):
    """返回该策略的「基础策略」：v1~v23 中的编号（多个用 、 连接）。"""
    if r.get("role") in ("基准策略", "波动层策略"):
        return "—"
    if r.get("inherited"):  # 沿用最优单体：基础策略与单体一致
        solo = (m.get("最优单体策略") or {}).get("short")
        return cell(solo) if solo else "—"
    short = r.get("short") or ""
    if re.fullmatch(r"v\d+", short):
        return short
    idxs = COMBO_BASES.get(short.split("+")[0])
    if not idxs:
        return "—"
    keys = dict.fromkeys(comps[i] for i in idxs if i < len(comps))
    return "、".join(keys) if keys else "—"


def make_row(tag, label, r, base):
    gate = r.get("gate") or "—"
    path = r.get("path")
    grade = f"{gate}/{path}" if path else gate
    return [
        tag, cell(label), cell(base), pos(r.get("today")), diff(r.get("diff")),
        cell(r.get("last_change")), pct(r.get("ann")), pct(r.get("mdd")),
        num(r.get("sharpe")), num(r.get("calmar")), pct(r.get("expo")),
        "—" if r.get("tpy") is None else f"{float(r['tpy']):.1f}",
        sgn(r.get("delta_sel")), sgn(r.get("delta_hold")),
        cell(grade), cell(r.get("note")),
    ]


def role_map(leg_json):
    return {r["role"]: r for r in leg_json.get("compare", [])}


def strategy_label(role, r):
    short = r.get("short") or "—"
    if role == "最优组合策略" and r.get("inherited"):
        return "最优组合（沿用最优单体）"
    return f"{'最优单体' if role == '最优单体策略' else '最优组合'}（{short}）"


def fmt_table(rows):
    out = ["|" + "|".join(HEADERS) + "|"] + SEP
    out += ["|" + "|".join(row) + "|" for row in rows]
    return "\n".join(out)


def build():
    on = json.load(io.open(_ON_JSON, encoding="utf-8"))
    off = json.load(io.open(_OFF_JSON, encoding="utf-8"))
    off_by_leg = {lg["leg"]: lg for lg in off["legs"]}
    comps_on = load_components(_ON_COMBO)
    comps_off = load_components(_OFF_COMBO)

    cutoffs = sorted({lg.get("cutoff") for lg in on["legs"] if lg.get("cutoff")})
    L = [
        "# 阶段三 · 开层 / 关层对比报告",
        "",
        f"> 生成 {date.today()} · 口径 `doc/_strategy_rule.md` §14（阶段三）· "
        "由 `strategies/vol_legs/research/leg_rank_v2/comparison/_report.py` "
        "读取两份同尺计算的每日操作报告机读产物生成 · 机械规则输出，非投资建议。",
        f"> 行情截止：**{'、'.join(cutoffs) if cutoffs else '—'}**。"
        "若行情未刷新到当前交易日，本文为缓存最新已收盘 bar 的机械结果。",
        "",
        "> 每标的 6 行：基准、自适应波动层（两口径共用，各一行）+ 开层/关层的最优单体与最优组合（各两行）。"
        "基准 = 满仓买入持有不叠层；波动层 = 显式叠加基准的同一序列；"
        "最优组合沿用最优单体时单列并标注。今日持仓取最新已收盘 bar 的执行仓位"
        "（已过 10pp 幅度阈值与 7 日锁仓，空仓按 1.40% 货基计息）。",
        "> 净值图见 `charts/_compare_{leg}.png`：实线 = 开层、虚线 = 关层，"
        "同策略开/关层用不同颜色；基准两口径共用一条。",
        "",
    ]
    leg_bases = {}
    blocks = []
    for lg in on["legs"]:
        leg = lg["leg"]
        name = lg.get("name") or leg
        a = role_map(lg)
        b = role_map(off_by_leg.get(leg, {}))
        rows = []
        if "基准策略" in a:
            rows.append(make_row("两口径共用", "基准（买入持有）", a["基准策略"],
                                 base_strategy(a["基准策略"], a, comps_on.get(leg, []))))
        if "波动层策略" in a:
            rows.append(make_row("两口径共用", "自适应波动层（叠加基准）", a["波动层策略"],
                                 base_strategy(a["波动层策略"], a, comps_on.get(leg, []))))
        for tag, m, comps in (("开层", a, comps_on.get(leg, [])),
                              ("关层", b, comps_off.get(leg, []))):
            for role in ("最优单体策略", "最优组合策略"):
                r = m.get(role)
                if r is not None:
                    rows.append(make_row(tag, strategy_label(role, r), r,
                                         base_strategy(r, m, comps)))
        bases = set()
        for row in rows:
            for tok in row[2].split("、"):
                if re.fullmatch(r"v\d+", tok.strip()):
                    bases.add(tok.strip())
        leg_bases[leg] = bases
        blocks += [
            f"### {name}（{leg}）",
            "",
            f"![{name} 开/关层对比](charts/_compare_{leg}.png)",
            "",
            fmt_table(rows),
            "",
        ]

    L += [
        "## 各标的基础策略汇总",
        "",
        "> 汇总下文各标的对比表「基础策略」列并按标的去重（含开层/关层的最优单体、"
        "最优组合及其沿用关系），编号按数值升序。",
        "",
        "|标的|基础策略|个数|",
        "|---|---|---:|",
    ]
    for lg in on["legs"]:
        leg = lg["leg"]
        name = lg.get("name") or leg
        bl = sorted(leg_bases.get(leg, set()), key=lambda x: int(x[1:]))
        L.append(f"|{name}（{leg}）|{'、'.join(bl) if bl else '—'}|{len(bl)}|")
    L += ["", "## 逐标的对比（每标的 6 行）", ""]
    L += blocks
    L += [
        "## 口径与边界",
        "",
        "1. **两口径共用**：基准与自适应波动层在开层 / 关层下数值完全相同"
        "（基准本就不叠层；波动层为显式重开的同一序列），故各只列一行。",
        "2. **开层 / 关层**：最优单体与最优组合分别来自 "
        "`../layer_on/_daily_report.json` 与 `../layer_off/_daily_report_off.json`，"
        "同一标的同尺计算，仅自适应波动层开关不同。",
        "3. **沿用最优单体**：无组合项通过全闸时组合沿用单体，表中单列一行并标注，"
        "其业绩与对应最优单体一致。",
        "4. **基础策略列**：取该策略用到的 v1~v23 单体编号。最优单体即其自身；"
        "组合拆到成分池 A/B/C 对应的 v（`A`→第 1、`MIN2`/`E2_AB`/`MAX2`→前 2、"
        "`E3_ABC`/`ROT`→前 3；`SW`= A + 池内最低暴露腿，其具体哪条不落盘，列成分全池）；"
        "沿用单体的组合与对应单体同值；基准 / 波动层不是单体，记「—」。",
        "5. **非账户组合**：各腿目标仓位简单相加不等于账户整体风险敞口，"
        "跨腿相关性、总杠杆与同时持仓上限不在本规则内。",
        "",
    ]
    with io.open(_OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[comparison_report] {len(on['legs'])} legs -> {_OUT}")


if __name__ == "__main__":
    build()
