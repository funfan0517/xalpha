# -*- coding: utf-8 -*-
"""开层 / 关层对比 + 为每个标的选取每日操作的最终执行策略。

数据源（两份同尺计算的每日操作报告机读产物 + 阶段一/二 ledger）：
- `../layer_on/_daily_report.json`、`../layer_on/_leg_rank_universe12.jsonl`
- `../layer_on/_leg_rank_universe12_combo.jsonl`
- `../layer_off/_daily_report_off.json`、`../layer_off/_leg_rank_universe12_off.jsonl`
- `../layer_off/_leg_rank_universe12_off_combo.jsonl`

**最终执行策略选取规则（机械、样本外优先，冻结后不回头调参）**：
1. 样本不足（冻结口径「子段≥250 根且留出段≥250 根」未过）或开/关层都没有
   「配置 / 采纳」级候选 → 最终执行 = **基准（买入持有，不启用择时）**；
   若存在「观察」级候选，另列「备选观察」并注明留出段 Δ<0。
2. 候选池 = 开/关层各自的「最优单体」「最优组合」去重（沿用单体的组合与单体同一条，不重复计；
   沿用基准的不是候选）。只保留「配置 / 采纳」级。
3. 择优主判据 = **留出段 ΔSharpe**（选择段用于层内挑参，留出段只用一次做样本外验收）；
   若最高两名留出段 Δ 差 ≤ 0.02（噪声带），再比选择段 ΔSharpe，仍接近则比换手低、暴露高者。
4. 平均仓位暴露 < 20% 的选中项标注「低暴露（§11）」，不自动否决：
   冻结闸1 已按开层减半门槛（5%/1%）验收，且夏普已扣除空仓 1.40% 货基计息，
   低暴露不等于靠吃货基抬夏普；是否按 §11 的 20% 硬门槛降档由用户决定。

产物：
- 同目录 `_comparison_report.md`：6 行对比表 + 一页最终执行总表 + 选择理由 + 图（`charts/_compare_{leg}.png`）；
- 同目录 `_final_selection.json`：机读最终执行策略（含今日仓位、基础策略、暴露标记、选择依据）。

按 AGENTS.md §9，本报告**不自动上板**：不改 `pipeline/strategies.json` 与任何每日调度脚本。
用法：python strategies/vol_legs/research/leg_rank_universe12/comparison/_final_selection.py
"""
from __future__ import annotations

import io
import json
import os
import re
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_ON = os.path.join(_ROOT, "layer_on")
_OFF = os.path.join(_ROOT, "layer_off")
_OUT_MD = os.path.join(_HERE, "_comparison_report.md")
_OUT_JSON = os.path.join(_HERE, "_final_selection.json")
QUALIFIED = {"配置", "采纳"}
NOISE_BAND = 0.02
EXPO_FLOOR = 0.20

# 用户明确指定的最终执行策略（覆盖自动择优；AGENTS.md §9 凭据行）
USER_OVERRIDE = {
    "u208": ("开层", "v13", "2026-12-29 用户指定：恒生指数采用开层 v13（观察级，留出Δ<0）"),
    "u210": ("开层", "v12", "2026-12-29 用户指定：港股银行采用开层 v12（观察级，留出Δ<0）"),
}

HEADERS = ["口径", "策略", "基础策略", "今日持仓", "较前日", "最近调仓日", "年化", "最大回撤",
           "夏普", "Calmar", "平均仓位", "换手/年", "选择Δ", "留出Δ", "级别/路径", "说明"]
SEP = ["|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---|"]

COMBO_BASES = {
    "A": (0,), "B": (1,), "C": (2,),
    "E2_AB": (0, 1), "MIN2": (0, 1), "MAX2": (0, 1),
    "E3_ABC": (0, 1, 2), "ROT": (0, 1, 2), "SW": (0, 1, 2),
}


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


def _load(path):
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def _jsonl(path):
    with io.open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def load_components(path):
    return {o["leg"]: [c["key"] for c in o.get("components", [])]
            for o in _jsonl(path)
            if o.get("record_type") == "ledger" and o.get("stage") == 2}


def load_stage1(path):
    out = {}
    for r in _jsonl(path):
        out.setdefault(r["leg"], []).append(r)
    return out


def base_strategy(r, solo_short, comps):
    """候选用到的 v1~v23 基础策略编号（多个用 、 连接）。"""
    if r.get("role") in ("基准策略", "波动层策略"):
        return "—"
    short = r.get("short") or ""
    if short in ("沿用基准", "沿用单体"):
        return solo_short if short == "沿用单体" else "—"
    if re.fullmatch(r"v\d+", short):
        return short
    idxs = COMBO_BASES.get(short.split("+")[0])
    if not idxs:
        return "—"
    keys = list(dict.fromkeys(comps[i] for i in idxs if i < len(comps)))
    return "、".join(keys) if keys else "—"


def make_row(tag, label, r, base):
    gate = r.get("gate") or "—"
    grade = f"{gate}/{r['path']}" if r.get("path") else gate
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
    return "\n".join(["|" + "|".join(HEADERS) + "|"] + SEP
                     + ["|" + "|".join(row) + "|" for row in rows])


def _cand(tag, role, r, short, comps):
    return dict(
        mode="开层" if tag == "开层" else "关层",
        mode_key="on" if tag == "开层" else "off",
        kind="最优组合" if role == "最优组合策略" else "最优单体",
        role=role, short=short, gate=r.get("gate"), path=r.get("path") or "",
        base_strategies=base_strategy(r, r.get("short"), comps),
        ann=r.get("ann"), mdd=r.get("mdd"), sharpe=r.get("sharpe"),
        calmar=r.get("calmar"), expo=r.get("expo"), tpy=r.get("tpy"),
        delta_sel=r.get("delta_sel"), delta_hold=r.get("delta_hold"),
        today=r.get("today"), prev=r.get("prev"), diff=r.get("diff"),
        last_change=r.get("last_change"), cutoff=r.get("cutoff"),
        note=r.get("note"), inherited=bool(r.get("inherited")),
    )


def pick(qualified):
    """留出段 ΔSharpe 优先；噪声带内比选择段 Δ，再比换手低、暴露高。"""
    if not qualified:
        return None
    ordered = sorted(qualified, key=lambda c: (-c["delta_hold"], -c["delta_sel"],
                                               c["tpy"] if c["tpy"] is not None else 1e9,
                                               -(c["expo"] or 0.0)))
    top = ordered[0]
    band = [c for c in ordered if top["delta_hold"] - c["delta_hold"] <= NOISE_BAND]
    if len(band) > 1:
        band.sort(key=lambda c: (-c["delta_sel"],
                                 c["tpy"] if c["tpy"] is not None else 1e9,
                                 -(c["expo"] or 0.0)))
    return band[0], ordered


def build():
    on = _load(os.path.join(_ON, "_daily_report.json"))
    off = _load(os.path.join(_OFF, "_daily_report_off.json"))
    off_by = {lg["leg"]: lg for lg in off["legs"]}
    s1_on = load_stage1(os.path.join(_ON, "_leg_rank_universe12.jsonl"))
    s1_off = load_stage1(os.path.join(_OFF, "_leg_rank_universe12_off.jsonl"))
    comps_on = load_components(os.path.join(_ON, "_leg_rank_universe12_combo.jsonl"))
    comps_off = load_components(os.path.join(_OFF, "_leg_rank_universe12_off_combo.jsonl"))

    cutoffs = sorted({lg.get("cutoff") for lg in on["legs"] if lg.get("cutoff")})
    final_rows, selections, blocks = [], [], []

    for lg in on["legs"]:
        leg = lg["leg"]
        name = lg.get("name") or leg
        a, b = role_map(lg), role_map(off_by.get(leg, {}))
        co, cf = comps_on.get(leg, []), comps_off.get(leg, [])
        rows = []
        solo_on = (a.get("最优单体策略") or {}).get("short")
        solo_off = (b.get("最优单体策略") or {}).get("short")
        for role in ("基准策略", "波动层策略"):
            r = a.get(role)
            if r is not None:
                rows.append(make_row("两口径共用",
                                     "基准（买入持有）" if role == "基准策略"
                                     else "自适应波动层（叠加基准）",
                                     r, base_strategy(r, solo_on, co)))
        cands = []
        for tag, m, comps in (("开层", a, co), ("关层", b, cf)):
            for role in ("最优单体策略", "最优组合策略"):
                r = m.get(role)
                if r is None:
                    continue
                if role == "最优组合策略" and r.get("inherited"):
                    continue                       # 沿用单体，不重复计候选
                short = r.get("short") or ""
                if short == "沿用基准":
                    continue                       # 基准兜底，不是择时候选
                cands.append(_cand(tag, role, r, short, comps))
                rows.append(make_row(tag, strategy_label(role, r), r,
                                     base_strategy(r, (m.get("最优单体策略") or {}).get("short"),
                                                   comps)))
        # 非基准/波动层的行按「开层单体、开层组合、关层单体、关层组合」顺序已就位
        sample_ok = all(r.get("sample_ok", False) for r in s1_on.get(leg, []))
        qualified = [c for c in cands if c["gate"] in QUALIFIED]
        watch = [c for c in cands if c["gate"] == "观察"]
        watch = max(watch, key=lambda c: c["delta_hold"]) if watch else None
        best_on = pick([c for c in qualified if c["mode"] == "开层"])
        best_off = pick([c for c in qualified if c["mode"] == "关层"])
        best_on = best_on[0] if best_on else None
        best_off = best_off[0] if best_off else None

        if leg in USER_OVERRIDE:
            mode_w, short_w, note = USER_OVERRIDE[leg]
            found = next((c for c in cands
                          if c["mode"] == mode_w and c["short"] == short_w), None)
            if found is None:
                raise KeyError(f"{leg} 的用户指定策略 {mode_w} {short_w} 不在候选中")
            chosen = dict(found)
            chosen.update(status="最终执行（用户指定）", override=True,
                          expo_ge_20=bool((chosen["expo"] or 0.0) >= EXPO_FLOOR),
                          sample_ok=bool(sample_ok), watch=None, reason=note)
            pick_reason = (f"{note}；留出Δ{chosen['delta_hold']:+.3f}、选择Δ{chosen['delta_sel']:+.3f}"
                           + (f"；平均仓位 {chosen['expo'] * 100:.1f}% < 20%（§11 低暴露标记）"
                              if not chosen["expo_ge_20"] else ""))
            choice_note = f"{chosen['mode']} {chosen['kind']}（{chosen['short']}）· 用户指定"
        elif not sample_ok or not qualified:
            bench = a.get("基准策略", {})
            chosen = dict(
                leg=leg, name=name, index_code=(on.get("universe") or [{}])[0].get("index_code", ""),
                status="不启用择时（样本不足）" if not sample_ok else "不启用择时（无配置/采纳级候选）",
                mode="两口径一致", strategy="基准（买入持有）", kind="基准", short="买入持有",
                gate="—", path="", base_strategies="—",
                ann=bench.get("ann"), mdd=bench.get("mdd"), sharpe=bench.get("sharpe"),
                calmar=bench.get("calmar"), expo=bench.get("expo"), tpy=bench.get("tpy"),
                delta_sel=0.0, delta_hold=0.0,
                today=bench.get("today"), prev=bench.get("prev"), diff=bench.get("diff"),
                last_change=bench.get("last_change"), cutoff=bench.get("cutoff"),
                expo_ge_20=True, sample_ok=bool(sample_ok),
                watch=({k: watch[k] for k in ("mode", "short", "gate", "delta_hold", "today")}
                       if watch else None),
                reason=("样本不足（子段/留出段 <250 根），按冻结口径只描述不参与定级"
                        if not sample_ok else
                        "开/关层均无通过三闸+留出的配置/采纳级候选，留出段 Δ 为负，买入持有更稳妥"),
            )
            choice_note = chosen["status"]
            pick_reason = chosen["reason"]
            if watch:
                pick_reason += (f"；备选观察 {watch['mode']} {watch['short']}"
                                f"（留出Δ{watch['delta_hold']:+.3f}，今日 {pos(watch['today'])}）")
        else:
            got, ordered = pick(qualified)
            chosen = dict(got)
            runner = next((c for c in ordered if c is not got), None)
            chosen["status"] = "最终执行"
            chosen["expo_ge_20"] = bool((chosen["expo"] or 0.0) >= EXPO_FLOOR)
            chosen["sample_ok"] = bool(sample_ok)
            chosen["watch"] = None
            chosen["runner_up"] = ({k: runner[k] for k in ("mode", "short", "delta_hold", "delta_sel")}
                                   if runner else None)
            if runner:
                r_txt = f"{runner['mode']} {runner['short']}（Δ{runner['delta_hold']:+.3f}）"
                if abs(chosen["delta_hold"] - runner["delta_hold"]) <= NOISE_BAND:
                    pick_reason = (f"留出段 Δ{chosen['delta_hold']:+.3f} 与备选 {r_txt} 在 "
                                   f"{NOISE_BAND:.2f} 噪声带内，按选择段 Δ{chosen['delta_sel']:+.3f} 决出")
                else:
                    pick_reason = f"留出段 Δ{chosen['delta_hold']:+.3f} 优于备选 {r_txt}"
            else:
                pick_reason = f"留出段 Δ{chosen['delta_hold']:+.3f}，无第二候选"
            if not chosen["expo_ge_20"]:
                pick_reason += f"；平均仓位 {chosen['expo'] * 100:.1f}% < 20%（§11 低暴露标记）"
            choice_note = (f"{chosen['mode']} {chosen['kind']}（{chosen['short']}）"
                           + ("" if chosen["expo_ge_20"] else " ⚠低暴露"))

        # 补指数代码 / 场外执行代码
        meta = next((x for x in (on.get("universe") or []) if x["code"] == leg), {})
        chosen.setdefault("override", False)
        chosen["leg"] = leg
        chosen["name"] = name
        chosen["num"] = meta.get("num")
        chosen["index_code"] = meta.get("index_code", "")
        chosen["off_code"] = meta.get("off_code", "")
        chosen["off_name"] = meta.get("off_name", "")
        chosen["inner_code"] = meta.get("inner_code", "")
        chosen["reason"] = pick_reason
        chosen["best_on"] = ({k: best_on[k] for k in ("short", "kind", "delta_hold", "delta_sel")}
                             if best_on else None)
        chosen["best_off"] = ({k: best_off[k] for k in ("short", "kind", "delta_hold", "delta_sel")}
                              if best_off else None)
        selections.append(chosen)

        final_rows.append([
            f"#{meta.get('num', '')}", name, f"`{chosen['index_code']}`",
            chosen["mode"], f"{chosen['kind']}（{chosen['short']}）",
            chosen["gate"] or "—", chosen["base_strategies"],
            pct(chosen["ann"]), pct(chosen["mdd"]), num(chosen["sharpe"]),
            pct(chosen["expo"]), "—" if chosen["tpy"] is None else f"{chosen['tpy']:.1f}",
            sgn(chosen["delta_sel"]), sgn(chosen["delta_hold"]),
            pos(chosen["today"]), "✓" if chosen["expo_ge_20"] else "⚠<20%",
        ])

        blocks += [
            f"### {name}（{leg}）",
            "",
            f"![{name} 开/关层对比](charts/_compare_{leg}.png)",
            "",
            fmt_table(rows),
            "",
            (f"> **最终执行**：{choice_note} · 今日 {pos(chosen['today'])}"
             f"（数据截止 {chosen['cutoff']}）。{pick_reason}。"),
            "",
        ]

    n_on = sum(1 for s in selections if s["mode"] == "开层")
    n_off = sum(1 for s in selections if s["mode"] == "关层")
    n_bench = len(selections) - n_on - n_off
    L = [
        "# 12 只扩充标的 · 开层 / 关层对比与每日操作最终执行策略",
        "",
        f"> 生成 {date.today()} · 由 `strategies/vol_legs/research/leg_rank_universe12/comparison/_final_selection.py`"
        " 读取两份同尺机读产物生成 · 机械规则输出，非投资建议。",
        f"> 行情截止：**{'、'.join(cutoffs) if cutoffs else '—'}**；"
        "若行情未刷新到当前交易日，本文为缓存最新已收盘 bar 的机械结果。",
        "",
        "## 0. 最终执行策略选取规则（先定规则，再看结果）",
        "",
        "1. **样本不足**（冻结口径「子段≥250 根且留出段≥250 根」未过）或开/关层皆无「配置 / 采纳」级候选"
        " → 最终执行 = **基准（买入持有，不启用择时）**；有「观察」级则另列备选观察。",
        "2. 候选池 = 开/关层各自的「最优单体」「最优组合」去重（沿用单体的组合不重计，沿用基准不是候选），"
        "只留「配置 / 采纳」级。",
        "3. **主判据 = 留出段 ΔSharpe**（样本外验收，只用一次）；若最高两名留出段差 ≤ 0.02 噪声带，"
        "再比选择段 ΔSharpe，仍接近则比换手低、暴露高者。",
        "4. 平均仓位暴露 < 20% 的选中项标 `⚠<20%`（§11 暴露约束），不自动否决："
        "冻结闸1 已按开层减半门槛（5%/1%）验收、夏普已扣除 1.40% 货基计息，是否按 §11 硬门槛降档由用户决定。",
        "5. **用户指定覆盖（2026-12-29）**：#208 恒生指数采用开层 `v13`、#210 港股银行采用开层 `v12`"
        "（均为观察级、留出Δ<0，按用户明确指令执行；凭据见 `USER_OVERRIDE`）。",
        "",
        f"**选型统计**：开层胜出 **{n_on}** 只、关层胜出 **{n_off}** 只、"
        f"不启用择时（买入持有）**{n_bench}** 只。",
        "",
        "## 1. 一页最终执行总表（每日操作）",
        "",
        "|#|标的|指数|最终口径|最终执行策略|级别|基础策略|年化|回撤|夏普|平均仓位|换手/年|选择Δ|留出Δ|今日仓位|§11暴露|",
        "|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    L += ["|" + "|".join(r) + "|" for r in final_rows]
    L += [
        "",
        "> 「今日仓位」= 最新已收盘 bar 对应执行仓位（10pp 幅度阈值 + 7 日锁仓，空仓按 1.40% 货基计息）；"
        "「基础策略」= 组合用到的 v1~v23 单体编号；「§11暴露」列 `⚠<20%` 表示平均仓位低于 20%。",
        "> 执行标的：权益指数腿按 `_universe.md` 场外基金申赎（`off_code`），"
        "具体代码见 `comparison/_final_selection.json`；价格指数不含分红再投，对账需折算。",
        "",
        "## 2. 逐标的开 / 关层对比（每标的 2~6 行）",
        "",
        "> 基准与自适应波动层两口径完全相同，各只列一行；开层 = 实线、关层 = 虚线，见各标的对比图。"
        "组合沿用单体的不再重复列行（最终执行表已去重）。",
        "",
    ]
    L += blocks
    L += [
        "## 3. 口径与边界",
        "",
        "1. **同尺**：两口径均用真实指数收盘、300 根预热、70:30 选择/留出切分、"
        "7 个自然日锁仓（FIFO 顺延）+ 10pp 幅度阈值 + 空仓 1.40% 货基计息，T+1 信号。",
        "2. **开层 vs 关层**：开层 = 所有候选在进阶段一前叠加 V10 自适应波动层"
        "（`clip(hold × adaptive_vol_layer, 0, 1)`，`ER10/20` 全局两档）；关层 = 不叠层。",
        "3. **留出段 ΔSharpe**：以满仓买入持有（不叠层）为唯一基准；两口径同尺，可直接横向比较。",
        "4. **未上板声明（AGENTS.md §9）**：本报告仅为研究选型，未改 `pipeline/strategies.json`、"
        "`run_daily_all.ps1` 与任何看板配置；若需接入每日操作报告，须用户明确指令后按 §9.1 流程办理。",
        "",
    ]
    with io.open(_OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    payload = dict(
        generated=str(date.today()), cutoffs=cutoffs,
        rule="留出段 ΔSharpe 优先（噪声带 0.02 内比选择段 Δ → 换手 → 暴露）；样本不足或无配置/采纳级 → 买入持有",
        noise_band=NOISE_BAND, expo_floor=EXPO_FLOOR,
        stats=dict(layer_on=n_on, layer_off=n_off, benchmark=n_bench),
        selections=selections,
    )
    with io.open(_OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"[final_selection] 开层 {n_on} / 关层 {n_off} / 买入持有 {n_bench}"
          f" → {os.path.relpath(_OUT_MD, os.path.dirname(_ROOT))}")
    print(f"[final_selection] 机读产物 → {os.path.relpath(_OUT_JSON, os.path.dirname(_ROOT))}")
    return selections


if __name__ == "__main__":
    build()
