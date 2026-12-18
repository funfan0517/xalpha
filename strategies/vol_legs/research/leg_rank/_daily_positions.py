# -*- coding: utf-8 -*-
"""按「全历史各标的最优组合」给出**当日各标的目标仓位**（板块2 全期卡）。

落地清单不在这里维护：读同目录 `_leg_rank_adopted.jsonl`（由 `_leg_rank.py` 生成），
每腿取 `adopted` 指向的候选，然后用**同一套组合公式**在**决策层**重算最后一根 bar
的仓位。本卡不做人工覆盖（`_OVERRIDE` 为空），完全按全历史研究结论。

## 三个仓位概念，别混

| 列 | 含义 | 什么时候用 |
|---|---|---|
| `当前生效` | 最新一根 bar 收益所对应的仓位（= 决策 shift 1 天） | 看「账户现在应该是多少」 |
| `今日目标` | 最新一根 bar **收盘做出**的决策（T+1 起生效） | 明天开盘要调到的仓位 |
| `调整` | 今日目标 − 当前生效 | 正数加仓、负数减仓、0 不动 |

- **执行层 10pp 幅度阈值**（与研究报告同一函数 `bb.step`）：目标与当前持仓偏离不足 10pp
  时**不动手**，`调整` 列会出现「策略目标变了、但实际应保持原仓」的情况 ——
  那正是阈值在起作用，不是数据错误。
- 对 V9/V10 参与的腿，引擎是 **T+2** 语义：今日目标自**后天**起生效。
- 若当日尚未收盘，脚本读到的最新 bar 是上一交易日 —— 那 `当前生效` 就是「今天全天持有」，
  `今日目标` 是「上一交易日收盘做出的决策」，两者都成立，看数据截止日即可。

## 口径备注（2026-12-16 研究重跑）

- 研究对比时关闭各引擎自带的自适应波动层（`XALPHA_VOL_LAYER_OFF=1`），让原始信号同尺比较；
- 组合段新增两条叠加候选：`S1×V10波动层`（在 ★1 上叠 v10 自适应波动层）与
  `S1×V7金叉`（在 ★1 上叠 v7 日频 MA50/200 金叉闸门，v7 自身波动层关闭）。

用法：`python strategies/vol_legs/research/leg_rank/_daily_positions.py`

> 模拟结果，非投资建议。
"""
import importlib.util
import io
import json
import os
import re
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT_MD = os.path.join(_HERE, "_daily_positions.md")
# 机读版：`pipeline/daily_digest.py::parse_vol_full` 读它渲染板块2 的全期卡；
# `_PERM_BEST` 也读同一份 json 取各腿仓位。产物结构变更要同步那边的字段名。
OUT_JSON = os.path.join(_HERE, "_daily_positions.json")
REC_JSONL = os.path.join(_HERE, "_leg_rank_adopted.jsonl")
_HOLDS_PY = os.path.join(_HERE, "_holds.py")

# 全期卡不做人工覆盖。完全按 `_leg_rank_adopted.jsonl` 的采用项出仓位。
_OVERRIDE = {}


def _load_holds():
    """加载 `leg_rank/_holds.py` 的 Holds 桥（只取纯函数/Holds，不跑其它入口）。"""
    spec = importlib.util.spec_from_file_location("_holds_full", _HOLDS_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pct(x):
    return "—" if x is None or pd.isna(x) else f"{x * 100:.0f}%"


def _last(s):
    s = s.dropna()
    return float(s.iloc[-1]) if len(s) else None


def explain(rec, legs_dec, px, LAST):
    """把组合拆成分项，给出「为什么是这个仓位」。"""
    kind = rec["adopted_kind"]
    ks = [t["key"] for t in rec["top3"]]
    lab = {t["key"]: t["label"] for t in rec["top3"]}
    part = " / ".join(f"{lab[k]} {_pct(LAST[k])}" for k in ks)

    if kind == "BASE":
        return f"{lab[ks[0]]} 单支：{_pct(LAST[ks[0]])}"
    if kind == "E2":
        return f"{lab[ks[0]]} + {lab[ks[1]]} 等权 → {part}"
    if kind == "E3":
        return f"前三等权 → {part}"
    if kind == "MIN2":
        return f"取两者较低 → {part}"
    if kind == "MAX2":
        hi = max(ks[:2], key=lambda k: LAST[k])
        return f"任一在场（取较高：{lab[hi]}） → {part}"
    if kind == "SW":
        ma = px.rolling(200).mean()
        above = bool((px > ma).shift(1).iloc[-1])
        used = ks[0] if above else ks[1]
        return (f"MA200 **{'上方' if above else '下方'}**（前一日判断）→ 用 {lab[used]}；"
                f"{part}")
    if kind.startswith("E2×TV"):
        avg = (LAST[ks[0]] + LAST[ks[1]]) / 2.0
        mm = re.search(r"TV(\d+)", str(rec["adopted"]))
        tv = int(mm.group(1)) if mm else 20
        cap = _last(legs_dec.get(f"__tv{tv}__"))
        if avg is None or cap is None:
            return part
        return (f"{lab[ks[0]]} + {lab[ks[1]]} 等权 {_pct(avg)} × TV{tv} 上限系数 "
                f"{_pct(cap)} = {_pct(avg * cap)}；{part}")
    if kind == "ROT":
        return f"月末 252 日动量轮动 → {part}"
    if kind == "EQ_V12_V10":
        return (f"V12 + V10 等权：V12 {_pct(LAST.get('v12'))} / "
                f"V10 {_pct(LAST.get('v10'))}")
    if kind == "S1×V10波动层":
        base = LAST.get(ks[0])
        cap = _last(legs_dec.get("__v10ov__"))
        if base is None or cap is None:
            return part
        return (f"{lab[ks[0]]} {_pct(base)} × V10 自适应波动层 {_pct(cap)} "
                f"= {_pct(base * cap)}；{part}")
    if kind == "S1×V7金叉":
        base = LAST.get(ks[0])
        gate = _last(legs_dec.get("__v7gc__"))
        if base is None or gate is None:
            return part
        return (f"{lab[ks[0]]} {_pct(base)} × V7 MA50/200 金叉闸门 {_pct(gate)} "
                f"= {_pct(base * gate)}；{part}")
    return part


def main():
    if not os.path.exists(REC_JSONL):
        raise SystemExit(f"缺落地清单：{REC_JSONL}\n先跑 "
                         "`python strategies/vol_legs/research/leg_rank/_leg_rank.py`")
    m = _load_holds()
    bb = m._load_bb()
    holds = m.Holds(bb)

    # 黄金的当日 bar 来自 `_long_klines.json`，盘中跑流程时写进去的是**盘中快照**。
    # 这里先兜底一次（幂等：已是最新时只读文件日期，不联网）。
    try:
        _dd = os.path.join(m._ROOT, "data")
        if _dd not in sys.path:
            sys.path.insert(0, _dd)
        import _refresh_data                        # noqa: PLC0415
        _refresh_data.ensure_fresh(verbose=False)
    except Exception as exc:                        # noqa: BLE001
        print(f"  [warn] 行情兜底刷新跳过：{type(exc).__name__}: {exc}")

    with io.open(REC_JSONL, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]

    rows = []
    for rec in recs:
        leg = rec["leg"]
        # 盘中会带出当天半成品 bar —— 必须截掉，否则「今日目标」随盘中价乱跳
        px = m.closed_series(bb.vdata.series_for_leg(leg).dropna().astype("float64"), leg)
        dec, hold = {}, {}
        for t in rec["top3"]:
            hold[t["key"]] = holds.get(t["key"], leg, px, lag=True)
            dec[t["key"]] = holds.get(t["key"], leg, px, lag=False)
        bb.TOP3_LABEL = {t["key"]: t["label"] for t in rec["top3"]}

        # 执行层 10pp 幅度阈值（与全历史研究同一函数 `bb.step`）：
        # `now` 取「今日收益对应持仓」的 latch 结果，`tgt` 取「今日收盘决策」的 latch 结果。
        if len(rec["top3"]) < 3:
            # 阶段一双闸门后可能只剩 1~2 条可参赛策略（如纳指只剩恒持、黄金只剩 2 条）：
            # 研究侧不构造组合、沿用 ★1；`candidates()` 固定解包三条腿，这里不能调它。
            _t0 = rec["top3"][0]
            cands_h = [(f"S1 {_t0['label']}", bb.step(hold[_t0["key"]]))]
            cands_d = [(f"S1 {_t0['label']}", bb.step(dec[_t0["key"]]))]
            idx = 0
        else:
            cands_h = [(lab, bb.step(h)) for lab, h in bb.candidates(hold, px, eng=holds.eng, leg=leg)]
            cands_d = [(lab, bb.step(h)) for lab, h in bb.candidates(dec, px, eng=holds.eng, leg=leg)]
            # 按 adopted 标签在候选里精确匹配（候选顺序依赖前三均值，可能与环境/窗口差细位）；
            # 匹配不到再退回 adopted_idx。
            idx = int(rec.get("adopted_idx") or 0)
            hit = [i for i, item in enumerate(cands_d) if item[0] == rec.get("adopted")]
            if hit:
                idx = hit[0]
        ov = _OVERRIDE.get(leg)
        if ov:
            hit = [i for i, item in enumerate(cands_d) if item[0].startswith(ov["label"])]
            if not hit:
                raise SystemExit(
                    f"{rec['leg_name']} 找不到采用项 {ov['label']}；候选："
                    + " / ".join(x[0] for x in cands_d))
            idx = hit[0]
            rec["adopted"] = cands_d[idx][0].strip()
            rec["adopted_kind"] = ov["kind"]
            rec["attr"] = ov.get("attr")
        # TV 三档上限各算一次，供 explain 按采用项的刻度取用（TV10/15/20 并列候选）
        for _tv in (0.20, 0.15, 0.10):
            dec[f"__tv{int(_tv * 100)}__"] = bb.vol_cap(px, _tv)
        # 标普/纳指的 EQ_V12_V10 候选可能用到未进前三的 V10，补进决策层供解释
        if leg in ("ndx", "spx"):
            if "v10" not in dec:
                dec["v10"] = holds.get("v10", leg, px, lag=False)
        # 两条叠加候选的最新系数（仅用于 explain，不参与候选重算）
        dec["__v10ov__"] = bb.adaptive_vol_layer(px, leg)
        dec["__v7gc__"] = bb.golden_cross_layer(px, leg, holds.eng)

        LAST = {k: _last(dec[k]) for k in dec}

        def _final(now_s, tgt_s):
            """取「当前生效 / 今日目标」末值，最后一步过 10pp 执行层阈值。"""
            a, b = _last(now_s), _last(tgt_s)
            if a is not None and b is not None and abs(b - a) < bb.STEP:
                b = a
            return a, b, (None if a is None or b is None else b - a)

        # ---- 三策略今日持仓（规则阶段三 §14）----
        # ① 波动层策略：买入持有基准 × 逐标冻结的自适应波动层系数（显式重开、对照基准）
        lay_h = bb.step(bb.adaptive_vol_layer(px, leg))
        lay_d = bb.step(bb.adaptive_vol_layer(px, leg, decision=True))
        lay_now, lay_tgt, lay_diff = _final(lay_h, lay_d)
        # ② 最优单体策略：阶段一 ★1 = 前三第 0 项（S1），可能是买入持有
        solo_label = rec["top3"][0]["label"]
        solo_now, solo_tgt, solo_diff = _final(cands_h[0][1], cands_d[0][1])
        # ③ 最优组合策略：阶段二采纳项（用户指定优先，否则过闸最佳超越项；无则沿用 ★1）
        comb_label = rec["adopted"]
        comb_now, comb_tgt, comb_diff = _final(cands_h[idx][1], cands_d[idx][1])

        strategies = [
            dict(name="波动层策略（叠加基准）", label="买入持有 × 自适应波动层",
                 now=lay_now, target=lay_tgt, diff=lay_diff, lag="T+2",
                 note="对照基准，不参与阶段一/二定级；逐标冻结两档 TV"),
            dict(name="最优单体策略", label=solo_label,
                 now=solo_now, target=solo_tgt, diff=solo_diff,
                 lag=("T+2" if any(t["key"] == "v10" for t in rec["top3"][:1]) else "T+1"),
                 note="阶段一 ★1（vs 恒持双闸门，选择段同尺夏普第一）"),
            dict(name="最优组合策略", label=comb_label,
                 now=comb_now, target=comb_tgt, diff=comb_diff,
                 lag=("T+2" if (any(t["key"] == "v10" for t in rec["top3"])
                                or "V10" in str(rec["adopted"])) else "T+1"),
                 note=("沿用最优单体" if rec["adopted_kind"] == "BASE"
                       else "阶段二采纳项（含用户指定覆盖）")),
        ]

        # 看板兼容：主字段仍取「最优组合策略」（= 原 adopted 口径）
        now, tgt = comb_now, comb_tgt
        rows.append(dict(
            leg=leg, name=rec["leg_name"], adopted=rec["adopted"],
            kind=rec["adopted_kind"], attr=rec.get("attr"),
            now=now, tgt=tgt,
            ret5=(float(px.iloc[-1] / px.iloc[-6] - 1) if len(px) > 6 else None),
            diff=(tgt - now) if (tgt is not None and now is not None) else None,
            last_date=px.index[-1].date(),
            lag=("T+2" if (any(t["key"] == "v10" for t in rec["top3"])
                          or "V10" in str(rec["adopted"])) else "T+1"),
            why=explain(rec, dec, px, LAST),
            strategies=strategies,
        ))
        print(f"  {rec['leg_name']:8s} 组合 {_pct(comb_now):>5s} → {_pct(comb_tgt):>5s}"
              f" | 单体 {_pct(solo_tgt):>5s} | 波动层 {_pct(lay_tgt):>5s}"
              f"  ({rec['adopted']})")

    dates = sorted({r["last_date"] for r in rows})
    starts = sorted(rec.get("start") for rec in recs if rec.get("start"))
    ends = sorted(rec.get("end") for rec in recs if rec.get("end"))

    # ---------------- 机读产物（看板卡片读它，不解析 md）
    try:
        if m._VL not in sys.path:
            sys.path.insert(0, m._VL)
        import rule as _rule                       # noqa: PLC0415
        codes = {lg: (_rule.LEGS.get(lg) or {}).get("exec", "") for lg in _rule.LEGS}
    except Exception:                              # noqa: BLE001
        codes = {}
    payload = dict(
        as_of=str(max(dates)) if dates else None,
        generated=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        window=[starts[0], ends[-1]] if (starts and ends) else [],
        total_target=round(float(sum(r["tgt"] for r in rows if r["tgt"] is not None)), 4),
        legs=[dict(leg=r["leg"], name=r["name"], code=codes.get(r["leg"], ""),
                   adopted=r["adopted"], kind=r["kind"], attr=r.get("attr"),
                   now=r["now"], target=r["tgt"], diff=r["diff"], ret5=r["ret5"],
                   lag=r["lag"], last_date=str(r["last_date"]), why=r["why"],
                   strategies=r["strategies"])
              for r in rows],
    )
    with io.open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)

    held = [r for r in rows if (r["tgt"] or 0) > 0]
    worst = sorted([r for r in rows if r["ret5"] is not None], key=lambda r: r["ret5"])[:3]
    brief = ""
    if held:
        brief = ("七条腿里仍有仓位的是 " + "、".join(
            f"**{r['name']} {r['tgt'] * 100:.0f}%**" for r in held) + "，其余全部 0%——")
    if worst:
        brief += ("近 5 日 " + "、".join(f"{r['name']} {r['ret5'] * 100:+.1f}%" for r in worst)
                  + "，多数单腿策略仍在减仓防守。这**不是脚本没跑出数**，是规则在防守。")
    L = ["# 按「全历史各标的最优组合」给出的当日目标仓位（三策略）", "",
         f"> 由 `research/leg_rank/_daily_positions.py` 生成（{pd.Timestamp.now():%Y-%m-%d %H:%M}）。"
         f"行情截止：**{'、'.join(str(d) for d in dates)}**。"
         "每标的给出**波动层策略 / 最优单体策略 / 最优组合策略**三条今日持仓"
         "（规则阶段三 §14）；四条净值同尺图见 `_leg_rank_grid.png`。", ""]
    if brief:
        L += [f"> **一句话**：{brief}", ""]
    L += ["## 0. 怎么读这三列", "",
         "- **当前生效** = 最新一根 bar 收益所对应的仓位（决策已滞后 1 天）→ 看账户现在应该是多少；",
         "- **今日目标** = 最新一根 bar **收盘做出**的决策 → 下一交易日开盘要调到的仓位；",
         "- **调整** = 今日目标 − 当前生效（正数加仓 / 负数减仓 / 0 不动）。", "",
         "> 若行情只更新到上一交易日（如周五），那么「当前生效」就是**今天全天**应持有的仓位，"
         "「今日目标」是该收盘做出的决策 —— 两个都成立，看「行情截止」列即可。", "",
         "## 1. 今日目标仓位", "",
         "| 标的 | 采用策略 | 当前生效 | **今日目标** | 调整 | 近 5 日 | 生效 | 行情截止 |",
         "|---|---|---:|---:|---:|---:|---|---|"]
    for r in rows:
        diff = ("—" if r["diff"] is None else
                "0" if abs(r["diff"]) < 0.005 else f"{r['diff'] * 100:+.0f}%")
        r5 = "—" if r["ret5"] is None else f"{r['ret5'] * 100:+.1f}%"
        L.append(f"| **{r['name']}** | {r['adopted']} | {_pct(r['now'])} | "
                 f"**{_pct(r['tgt'])}** | {diff} | {r5} | "
                 f"{r['lag']} | {r['last_date']} |")
    tot = sum(r["tgt"] for r in rows if r["tgt"] is not None)
    L += ["", f"> 上表「今日目标」= **最优组合策略**（看板采用口径）；"
              f"七条腿组合策略目标仓位合计 **{tot * 100:.0f}%**（等权口径下每腿上限 100%，"
              "未做跨品种相关性约束，不是组合建议）。", "",
          "## 1b. 三策略今日持仓（波动层 / 最优单体 / 最优组合）", "",
          "| 标的 | 策略 | 当前生效 | **今日目标** | 调整 | 生效 | 说明 |",
          "|---|---|---:|---:|---:|---|---|"]
    for r in rows:
        for s in r["strategies"]:
            d = ("—" if s["diff"] is None else
                 "0" if abs(s["diff"]) < 0.005 else f"{s['diff'] * 100:+.0f}%")
            L.append(f"| {r['name']} | **{s['name']}**：{s['label']} | {_pct(s['now'])} | "
                     f"**{_pct(s['target'])}** | {d} | {s['lag']} | {s['note']} |")
    L += ["", "> 三条策略各自独立给出目标仓位，不是三选一，也不相加："
              "波动层是对照基准、最优单体是阶段一 ★1、最优组合是阶段二采纳项；"
              "沿用最优单体时组合项与单体项同值。", "",
          "## 2. 每个仓位是怎么来的", "",
          "| 标的 | 组合构成（分项为各支的今日决策） |", "|---|---|"]
    for r in rows:
        L.append(f"| {r['name']} | {r['why']} |")

    L += ["", "## 3. 边界（必读）", "",
          "1. **这是全历史窗口的筛选结果**：各腿窗口起点因标的不同（A500/沪深300 2006 年起，"
          "科创50 2021-03 起，恒生科技 2021-10 起，黄金 2014-10 起）。选择段 70% 打分排名、"
          "留出段 30% 作第二道闸门（阶段一 vs 恒持、阶段二 vs ★1，各 +0.02），"
          "★1 与采纳项用同一段数据，仍需看留出段能否复现与跨窗口一致性。",
          "2. **口径**：全历史算信号再对齐窗口 + 7 个自然日锁仓 + 10pp 阈值 + 300 根预热 + "
          "空仓货基 1.40%；研究对比时各引擎自带自适应波动层统一关闭（`XALPHA_VOL_LAYER_OFF=1`），"
          "三策略里的波动层策略是显式重开的逐标冻结层（对照基准，不参与定级）。",
          "3. **仓位是「单腿目标」，不是组合权重**：七条腿合计不等于账户整体风险敞口，"
          "空仓部分只拿货基（1.40%），未计跨腿相关性。",
          "> 机械规则输出，非投资建议。"]
    with io.open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("WROTE", OUT_MD)


if __name__ == "__main__":
    main()
