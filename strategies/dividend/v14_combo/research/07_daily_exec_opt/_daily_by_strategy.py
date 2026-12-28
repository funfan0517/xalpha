#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 7 步：研究最优每日操作执行口径（一）按 6 个候选策略逐策略展开。

复用第 8 步 `daily.py` 完全一致的仓位口径（第 2 步冻结三件套 + 单标的共同月窗 +
「缓存最新已收盘行接入月末窗尾部」下次预演），对 6 个候选策略（步骤 4 单因子前三
+ 步骤 5 组合前三）逐一给出 7 只红利标的的每日操作：最新已确认月末目标仓位 / 上月末 /
Δ / 操作（±0.05）、下次预演仓位 / 预演Δ / 预演动作、主因子温度带、板块闸状态，
并附第 6 步逐标的回测表现与稳健适配标记，供第 7 步对照选型（与 `_weighted_blend.*`
同为「研究最优每日操作执行口径」的两份输入）。

产物（相对本文件）：_daily_by_strategy.md · _daily_by_strategy.json。
研究产物，不修改生产参数、不上板、不进每日调度（AGENTS.md §9 / §11）。

用法：python strategies/dividend/v14_combo/research/07_daily_exec_opt/_daily_by_strategy.py
"""
from __future__ import annotations

import calendar
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
for _p in (_HERE, _V14, os.path.join(_RES, "06_target_reverse"),
           os.path.join(_RES, "02_per_factor_table"),
           os.path.join(_RES, "04_combo_opt"), os.path.join(_RES, "05_causal_verify")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rule as R  # noqa: E402
import _data as D  # noqa: E402
import _combo_opt as CO  # noqa: E402
import _target_reverse as TR  # noqa: E402
import daily as DL  # noqa: E402

PFT, CB, S = CO.PFT, CO.CB, CO.S
TARGET_JSON = os.path.join(_RES, "06_target_reverse", "_target_reverse.json")
COMBO_JSON = os.path.join(_RES, "04_combo_opt", "_combo_opt.json")
CAUSAL_JSON = os.path.join(_RES, "05_causal_verify", "_causal_verify.json")
PFT_JSON = os.path.join(_RES, "02_per_factor_table", "_per_factor_table.json")
ACT_THRESH = 0.05


def _fmt(v, nd=2, plus=False) -> str:
    return DL._fmt(v, nd=nd, plus=plus)


def _short_lab(lab: str) -> str:
    return TR.short_lab(lab)


def _preview_coef(p: pd.DataFrame, Rdf: pd.DataFrame, tmap: dict, pool: list[str],
                  c: str, spec: dict, base_m: float) -> tuple[float, float, str]:
    """与 daily.py 同口径：把缓存最新已收盘行接到共同月窗尾部，复算「若该日即为月末」的仓位。"""
    last = p.index[-1]
    common = Rdf.index
    if last <= common[-1]:
        return base_m, 0.0, "维持"
    ext = common.union(pd.DatetimeIndex([last])).sort_values()
    Rdf_ext = Rdf.reindex(ext)
    r_last = float(p.loc[last, "close"]) / float(p.loc[common[-1], "close"]) - 1.0
    if R.BY_INDEX[c]["mkt"] == "CN":
        dy_prev = float(p.loc[common[-1], "dy"])
        dim = calendar.monthrange(last.year, last.month)[1]
        r_last += dy_prev / 1200.0 * last.day / dim
    Rdf_ext.loc[last] = float(Rdf_ext.loc[common[-1]].iloc[0]) * (1.0 + r_last)
    tm_ext = {f: pd.DataFrame({c: tmap[f][c].reindex(ext)}) for f in pool}
    w_ext = TR.coef_of_spec(Rdf_ext[[c]], tm_ext, pool, c, spec)[:, 0]
    preview_m = float(w_ext[-1])
    preview_delta = preview_m - base_m
    return preview_m, preview_delta, DL._action(preview_delta)


def build_chapter(spec: dict, order: int, group: str, ctx: dict, tr: dict,
                  co: dict, cv: dict, pft: dict, raw: dict, res: dict,
                  pool: list[str]) -> dict:
    lab = spec["label"]
    rank_map = {r["code"]: r for r in tr["ranking"]}
    rows = []
    for c in R.CODES:
        Rdf, common, tmap = ctx[c]["Rdf"], ctx[c]["common"], ctx[c]["tmap"]
        coef = TR.coef_of_spec(Rdf, tmap, pool, c, spec)[:, 0]
        m, prev = float(coef[-1]), float(coef[-2])
        delta = m - prev
        preview_m, preview_delta, preview_action = _preview_coef(
            res[c], Rdf, tmap, pool, c, spec, m)
        temps = {f: float(tmap[f][c].loc[common[-1]]) for f in pool}
        focus_pool = (spec["factors"] if spec["kind"] == "combo"
                      else (spec["factor"],))
        hot = max(focus_pool, key=lambda f: temps[f])
        band, band_action = R.band_of(temps[hot])
        rk = rank_map[c]
        det = tr["details"][c][lab]
        seg = tr["segments"][c][lab]
        rows.append(dict(
            code=c, short=R.BY_INDEX[c]["short"], mkt=R.BY_INDEX[c]["mkt"],
            rank=rk["rank"], fit=(rk["best_lab"] == lab),
            fit_score=rk["best_score"] if rk["best_lab"] == lab else None,
            asof=str(common[-1].date()), prev=str(common[-2].date()), n=len(common),
            focus=hot, t_focus=temps[hot], band=band, band_action=band_action,
            gate_state=DL.gate_state(tmap, c, lab, common),
            m=m, m_prev=prev, delta=delta, action=DL._action(delta),
            preview_asof=str(res[c].index[-1].date()),
            preview_m=preview_m, preview_delta=preview_delta,
            preview_action=preview_action,
            sharpe=det["sharpe"], d_sharpe=det["d_sharpe"],
            excess_cagr=det["excess_cagr"], mdd_gain=det["mdd_gain"],
            exposure=det["exposure"], seg=seg,
            stab=tr["stability"][c][lab]["score"]))
    # 每日操作仓位表按最新目标仓位降序（与第 7 步 daily.py 一致），并列按第 6 步排名
    rows.sort(key=lambda x: (-x["m"], x["rank"]))
    fit_codes = [r["code"] for r in rows if r["fit"]]
    act_cnt = {k: sum(1 for r in rows if r["action"] == k)
               for k in ("加仓", "减仓", "维持")}
    prev_cnt = {k: sum(1 for r in rows if r["preview_action"] == k)
                for k in ("加仓", "减仓", "维持")}
    summary = dict(
        n_fit=len(fit_codes), fit_codes=fit_codes,
        mean_sharpe=float(np.mean([r["sharpe"] for r in rows])),
        mean_d_sharpe=float(np.mean([r["d_sharpe"] for r in rows])),
        mean_excess=float(np.mean([r["excess_cagr"] for r in rows])),
        mean_mdd_gain=float(np.mean([r["mdd_gain"] for r in rows])),
        mean_exposure=float(np.mean([r["exposure"] for r in rows])),
        action_counts=act_cnt, preview_counts=prev_cnt)
    # 章节元信息
    if spec["kind"] == "single":
        f = spec["factor"]
        b = pft["best"][f]
        top = next((x for x in co["top_single"] if x["key"] == f), {})
        meta = (f"步骤 4 单因子前三第 {order} 名（平均 ΔSharpe "
                f"{_fmt(top.get('d_sharpe', 0), 3, True)}）· "
                f"b = {b['label']}，校准 {b['win_key']}/{b['calib']}，"
                f"仓位表 {b['table']} · 因子池 {spec['factor']}")
    else:
        rec = cv["recommendation"][lab]
        meta = (f"步骤 5 组合前三第 {order - 3} 名（{'★' * rec['stars']} · {rec['tier']}，"
                f"逐年平均 ΔSharpe {_fmt(rec['metrics']['wf_ds_mean'], 3, True)}，"
                f"逐年平均超额 {_fmt(rec['metrics']['wf_ex_mean'], 2, True)}pp）· "
                f"维度 {'+'.join(spec['factors'])}")
    return dict(label=lab, order=order, group=group, kind=spec["kind"],
                meta=meta, stars=spec.get("stars"),
                factors=(spec["factors"] if spec["kind"] == "combo"
                         else (spec["factor"],)),
                summary=summary, rows=rows)


def build_weighted_rows(chapters: list[dict], tr: dict) -> list[dict]:
    """逐标的 6 策略最新目标仓位 + 按第 6 步稳健分归一加权的平均仓位（附等权对照）。"""
    labs = [ch["label"] for ch in chapters]
    pos = {(ch["label"], r["code"]): r["m"] for ch in chapters for r in ch["rows"]}
    stab = {(ch["label"], r["code"]): r["stab"] for ch in chapters for r in ch["rows"]}
    out = []
    for r in sorted(tr["ranking"], key=lambda x: x["rank"]):
        c = r["code"]
        scores = {lab: stab[(lab, c)] for lab in labs}
        tot = sum(scores.values())
        weights = {lab: scores[lab] / tot for lab in labs}
        positions = {lab: pos[(lab, c)] for lab in labs}
        out.append(dict(
            code=c, short=R.BY_INDEX[c]["short"], rank=r["rank"],
            positions=positions, stability=scores, weights=weights,
            weighted=float(sum(weights[lab] * positions[lab] for lab in labs)),
            equal=float(np.mean([positions[lab] for lab in labs])),
            best_lab=r["best_lab"]))
    return out


def render_md(chapters: list[dict], tr: dict, raw: dict, res: dict,
              labs: list[str]) -> str:
    L = ["# V14 · 流程第 7 步 · 研究最优每日操作执行口径（一）：单因子前三 × 组合前三逐策略展开", ""]
    snap_dates = sorted({(D.snapshot_at(raw["snapshot"], c, raw["asof"]) or {}).get("date")
                         for c in R.CODES} - {None})
    L.append(f"> 生成 {date.today()} · 缓存截至 **{raw['asof'].date()}**"
             f"（A 股指数至 {max(raw['indexes'][c].index.max().date() for c in R.CODES if R.BY_INDEX[c]['mkt']=='CN')}、"
             f"港股指数至 {max(raw['indexes'][c].index.max().date() for c in R.CODES if R.BY_INDEX[c]['mkt']=='HK')}、"
             f"官方估值快照至 {snap_dates[-1] if snap_dates else '—'}；"
             "快照口径，非当日实时信号）· 脚本 "
             "`strategies/dividend/v14_combo/research/07_daily_exec_opt/_daily_by_strategy.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 口径与总览", ""]
    L.append("以步骤 4 `_combo_opt.json::top_single` 前三最优单因子策略"
             "（" + "、".join(f"`{x}`" for x in tr["single"]) + "）与步骤 5 "
             "`_causal_verify.json::top3_combo` 前三最优组合因子策略"
             "（" + "、".join(f"`{x}`" for x in tr["combo"]) + "）为 6 个候选，"
             "各自独立对 7 类红利标的给出每日操作。各标的仓位系数按第 6 步 / 第 7 步同口径"
             "（自身共同月窗 + 第 2 步冻结三件套，因果对齐）精确复算；"
             "`Δ` = 最新已确认月末 − 上一有效观测月末，阈值 ±0.05 判加仓 / 减仓 / 维持。"
             "「下次预演」把缓存最新已收盘行接到月末窗尾部复算，非确认信号。")
    L.append("")
    L.append("**第 6 步「标的 → 稳健最适配策略」映射**（★ 为该标的最终推荐执行口径）：")
    L.append("")
    circled = ("①", "②", "③", "④", "⑤", "⑥")
    short_map = {ch["label"]: circled[ch["order"] - 1] + _short_lab(ch["label"])
                 for ch in chapters}
    L.append(DL._md_table(
        ["排名", "标的"] + [f"`{short_map[x]}`" for x in labs] + ["最适配策略"],
        [[r["rank"], f"{r['code']} {r['short']}"]
         + ["★" if r["best_lab"] == x else "—" for x in labs]
         + [f"`{short_map[r['best_lab']]}`"]
         for r in sorted(tr["ranking"], key=lambda x: x["rank"])]))
    L.append("")
    L.append("**6 策略操作总览**（各 7 标的动作计数 / 平均目标仓位）：")
    L.append("")
    L.append(DL._md_table(
        ["章节", "策略", "组", "第6步适配标的", "加/减/维持", "预演加/减/维持", "平均目标仓位", "7标的平均ΔSharpe"],
        [[ch["order"], f"`{ch['label']}`",
          "单因子" if ch["kind"] == "single" else "组合",
          f"{ch['summary']['n_fit']}/7" + ("（" + "、".join(c for c in ch["summary"]["fit_codes"]) + "）"
                                      if ch["summary"]["fit_codes"] else ""),
          "/".join(str(ch["summary"]["action_counts"][k]) for k in ("加仓", "减仓", "维持")),
          "/".join(str(ch["summary"]["preview_counts"][k]) for k in ("加仓", "减仓", "维持")),
          f"{np.mean([r['m'] for r in ch['rows']])*100:.1f}%",
          _fmt(ch["summary"]["mean_d_sharpe"], 3, True)]
         for ch in chapters]))
    L.append("")
    L.append("> **横截面策略提醒**：组合策略中的 `gate+xs1` / `@0.80` / `@0.20` 在第 6 步是按"
             "「单标的独立运行」回测与复算的（横截面选最冷 1 只退化为该标的自身，闸阈值按该标的"
             "自身历史前 70% 分位标定）；若把 7 只标的作为同一个组合同时执行，横截面选股只会落在"
             "最冷的 1 只上，不能把逐标的仓位直接相加当作组合权重。")
    L.append("")
    L.append("> **与第 8 步的关系**：第 8 步 `daily/_v14_daily_signal.md` 是按 §0 映射把每只标的"
             "交给其「稳健最适配策略」执行；本章把 6 个策略各自独立展开，是第 7 步「研究最优每日操作"
             "执行口径」的输入之一（另一份为 `_weighted_blend.md`）。两处公式同口径；第 8 步产物随"
             "每日调度刷新，若其生成时点早于本次缓存刷新，共同月窗与预演时点会以各文件生成时为准"
             "（本次估值快照已刷新，共同月窗推进至 2026-11-30）。")
    L.append("")
    for ch in chapters:
        tag = "单因子" if ch["kind"] == "single" else "组合"
        idx = ("①" if ch["order"] in (1, 4) else
               "②" if ch["order"] in (2, 5) else "③")
        L += ["", f"## {ch['order']}. {tag}{idx} `{ch['label']}`", ""]
        L.append(f"> {ch['meta']}。")
        sm = ch["summary"]
        fit_txt = ("、".join(f"`{c} {R.BY_INDEX[c]['short']}`" for c in sm["fit_codes"])
                   if sm["fit_codes"] else "无")
        L.append(f"> 第 6 步最适配标的（{sm['n_fit']}/7）：{fit_txt}；"
                 f"7 标的平均总夏普 {_fmt(sm['mean_sharpe'], 3)}、"
                 f"平均 ΔSharpe {_fmt(sm['mean_d_sharpe'], 3, True)}、"
                 f"平均年化超额 {_fmt(sm['mean_excess'], 2, True)}pp、"
                 f"平均回撤改善 {_fmt(sm['mean_mdd_gain'], 2, True)}pp、"
                 f"平均仓位 {sm['mean_exposure']*100:.0f}%。")
        L.append("")
        L.append(f"### {ch['order']}.1 每日操作仓位（按最新目标仓位降序；★ 为本策略适配）")
        L.append("")
        L.append(DL._md_table(
            ["第6步排名", "标的", "适配", "主因子温度", "温度带", "板块闸",
             "最新目标仓位", "上月末", "Δ", "操作",
             "下次预演仓位", "预演Δ", "下次预演动作"],
            [[f"{r['rank']}" + (" ★" if r["fit"] else ""),
              f"{r['code']} {r['short']}", f"`{r['focus']}`",
              _fmt(r["t_focus"], 1), r["band"], r["gate_state"],
              f"{r['m']*100:.1f}%", f"{r['m_prev']*100:.1f}%",
              f"{r['delta']*100:+.1f}pp", r["action"],
              f"{r['preview_m']*100:.1f}%", f"{r['preview_delta']*100:+.1f}pp",
              r["preview_action"]] for r in ch["rows"]]))
        L.append("")
        L.append(f"### {ch['order']}.2 温度带操作文案")
        L.append("")
        L.append(DL._md_table(
            ["标的", "主因子", "温度", "温度带", "操作建议"],
            [[f"{r['code']} {r['short']}", f"`{r['focus']}`",
              _fmt(r["t_focus"], 1), r["band"], r["band_action"]]
             for r in ch["rows"]]))
        L.append("")
        L.append(f"### {ch['order']}.3 本策略逐标的回测表现（第 6 步同口径，用于核验推荐力度）")
        L.append("")
        L.append(DL._md_table(
            ["标的", "总夏普", "ΔSharpe", "年化超额", "回撤改善", "仓位",
             "前30%夏普", "中30%夏普", "后40%夏普", "6策略稳健分"],
            [[f"{r['code']} {r['short']}" + (" ★" if r["fit"] else ""),
              _fmt(r["sharpe"], 3), _fmt(r["d_sharpe"], 3, True),
              _fmt(r["excess_cagr"], 2, True) + "pp",
              _fmt(r["mdd_gain"], 2, True) + "pp",
              f"{r['exposure']*100:.0f}%",
              _fmt(r["seg"][0], 3), _fmt(r["seg"][1], 3), _fmt(r["seg"][2], 3),
              _fmt(r["stab"], 3)] for r in ch["rows"]]))
        L.append("")
        adds = [f"`{r['code']} {r['short']}`（{r['delta']*100:+.1f}pp）"
                for r in ch["rows"] if r["action"] == "加仓"]
        cuts = [f"`{r['code']} {r['short']}`（{r['delta']*100:+.1f}pp）"
                for r in ch["rows"] if r["action"] == "减仓"]
        p_adds = [f"`{r['code']} {r['short']}`" for r in ch["rows"] if r["preview_action"] == "加仓"]
        p_cuts = [f"`{r['code']} {r['short']}`" for r in ch["rows"] if r["preview_action"] == "减仓"]
        L.append("**本章操作要点**：" + "；".join([
            "加仓 " + "、".join(adds) if adds else "无加仓",
            "减仓 " + "、".join(cuts) if cuts else "无减仓",
            f"其余 {sm['action_counts']['维持']} 只维持",
        ]) + "。下次预演：" + "；".join([
            "拟加仓 " + "、".join(p_adds) if p_adds else "无拟加仓",
            "拟减仓 " + "、".join(p_cuts) if p_cuts else "无拟减仓",
        ]) + "（当月未走完，非确认信号）。各标的共同月窗最新月末："
            + "、".join(f"`{r['code']}` {r['asof']}（{r['n']} 月）" for r in ch["rows"]) + "。")
    wrows = build_weighted_rows(chapters, tr)
    L += ["", "## 7. 各标的逐策略最新目标仓位与加权平均", ""]
    L.append("加权权重 = 第 6 步该标的在各策略上的**稳健分归一化**（`w_i = score_i / Σ score_j`，"
             "稳健分取 `_target_reverse.json::stability`，见第 6 步 §0：0.30×全样本总夏普百分位 + "
             "0.35×三段夺冠率百分位 + 0.20×三段总夏普为正率百分位 + 0.15×分段夏普离散度百分位）；"
             "加权平均仓位 = `Σ w_i × 该策略最新目标仓位`。同时列出等权平均作对照。"
             "列头 ①~③ 为单因子前三、④~⑥ 为组合前三，对应各章。")
    L.append("")
    L.append(DL._md_table(
        ["排名", "标的"] + [f"`{short_map[x]}`" for x in labs]
        + ["加权平均仓位", "等权平均仓位", "最适配策略"],
        [[r["rank"], f"{r['code']} {r['short']}"]
         + [f"{r['positions'][x]*100:.1f}%" for x in labs]
         + [f"{r['weighted']*100:.1f}%", f"{r['equal']*100:.1f}%",
            f"`{short_map[r['best_lab']]}`"]
         for r in wrows]
        + [["—", "**7 标的均值**"]
           + [f"{np.mean([r['positions'][x] for r in wrows])*100:.1f}%" for x in labs]
           + [f"{np.mean([r['weighted'] for r in wrows])*100:.1f}%",
              f"{np.mean([r['equal'] for r in wrows])*100:.1f}%", "—"]]))
    L.append("")
    L.append("> 加权平均仅用于横向对照各策略的仓位分歧（稳健分越高、该策略意见权重越大），"
             "不是第 8 步的执行口径；组合策略的横截面提醒仍适用（见 §0），"
             "不能把 7 只标的的仓位当作一个组合的权重直接相加。")
    L += ["", "## 8. 纪律", ""]
    L.append("按 AGENTS.md §9 / §11，本文件为第 7 步静态缓存快照研究产物（最优执行口径判定见 "
             "`_weighted_blend.md`，最优口径的每日推荐见第 8 步 "
             "`strategies/dividend/v14_combo/daily/_v14_daily_signal.md`），不修改生产参数、"
             "不上板、不进每日调度；任何生产落地须经用户明确授权。需推进预演时点请盘后手动跑 "
             "`python strategies/dividend/v14_combo/_data.py --refresh`。")
    return "\n".join(L) + "\n"


def main():
    with open(TARGET_JSON, encoding="utf-8") as fh:
        tr = json.load(fh)
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    with open(CAUSAL_JSON, encoding="utf-8") as fh:
        cv = json.load(fh)
    with open(PFT_JSON, encoding="utf-8") as fh:
        pft = json.load(fh)
    specs, _base, pool = TR.load_specs(co, cv)
    single = [s for s in specs if s["kind"] == "single"]
    combo = [s for s in specs if s["kind"] == "combo"]
    assert [s["label"] for s in single] == tr["single"]
    assert [s["label"] for s in combo] == tr["combo"]
    keys = sorted(set(pool) | {s["factor"] for s in single})

    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    tmap = TR.build_factors(raw, res, series, keys)
    ctx = {}
    for c in R.CODES:
        Rdf = S.synthetic_tr(res, [c])
        common = Rdf.dropna(how="any").index
        for f in keys:
            common = common.intersection(tmap[f][c].dropna().index)
        common = common.sort_values()
        ctx[c] = dict(Rdf=Rdf.loc[common], common=common, tmap=tmap)

    chapters = []
    for i, spec in enumerate(single + combo, 1):
        chapters.append(build_chapter(
            spec, i, "single" if spec["kind"] == "single" else "combo",
            ctx, tr, co, cv, pft, raw, res, pool))
    labs = [ch["label"] for ch in chapters]
    md = render_md(chapters, tr, raw, res, labs)
    with open(os.path.join(_HERE, "_daily_by_strategy.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(md)
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               generated=str(date.today()),
               single=tr["single"], combo=tr["combo"],
               strategies=chapters,
               weighted_rows=build_weighted_rows(chapters, tr))
    with open(os.path.join(_HERE, "_daily_by_strategy.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[daily_by_strategy] 6 策略 × {len(R.CODES)} 标的 -> _daily_by_strategy.md/.json")
    for ch in chapters:
        sm = ch["summary"]
        print(f"  {ch['order']}. {ch['label'][:52]:52s} "
              f"fit={sm['n_fit']}/7 加/减/维="
              f"{sm['action_counts']['加仓']}/{sm['action_counts']['减仓']}/{sm['action_counts']['维持']} "
              f"预演={sm['preview_counts']['加仓']}/{sm['preview_counts']['减仓']}/{sm['preview_counts']['维持']}")


if __name__ == "__main__":
    main()
