# -*- coding: utf-8 -*-
"""技术指标家族 · 9 策略综合对比（A/C/D/E 统一重算 + B 表 v22 组合层）。

覆盖范围（2026-12-11 用户指定 9 策略；2026-12-16 加入 v20 后又按要求移出）：
候选 = v2/v3/v4/v6/v7/v11/v13/v17/v22。
- **A 表（逐标的横截面）**：9 策略取各自「全池逐标的中位数」，同一把尺子：
  年化 / 回撤 / 夏普 / 曝光 / 跑赢买入持有，**按中位夏普从高到低排序**。
  全部在统一引擎上重算，与 `research/combo_per_leg` 同口径。
- **B 表（组合 / 市场级）**：只保留 v22 组合层产物一行（读产物，口径不同，标注）。
- **C 表（策略 → 标的）**：每个策略在哪些标的上真正跑赢「买入持有」。
- **D 表（标的 → 策略）**：每个标的在同一窗口内最好的三个策略（只这 9 条）。
- **E 节（结论）**：按「适用面 × 中位 Δ年化」给策略分层，并给每个标的操作建议。

口径差异（用户 2026-12-11 要求强行统一接口，如实标注）：v7 路由表官方分期 2023/2024、
v17 八态预热 270 根且接家族行情库、v22 买卖点自算且上市 ≥3 年过滤 —— 这三条信号生成
口径与其余候选不同；
B 表 v22 组合层读自有产物（T+1 收盘、逐票分仓），不与 A 表中位数混读。

产物（相对本文件）：_comparison_all.md。
模拟结果，非投资建议。研究产物，不进每日看板/调度。

用法：python strategies/tech_indicators/research/strategy_compare/compare_all.py
"""
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)                     # research
_PARENT = os.path.dirname(_RES)                   # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_PARENT)) # 仓库根
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sig9 as S  # noqa: E402
import _pool  # noqa: E402

POOL_N = len(_pool.rows())
LABELS = S.LABELS
OUT = os.path.join(_HERE, "_comparison_all.md")
EXEC_NOTE = "T+1 收盘"


def _jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def _pp(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}pp"


def _sr(x):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x:.2f}" + ("⚠" if x < 0 else "")


# ---------------------------------------------------------------- B 表：v22 组合层（读产物）
def _v22_combo():
    path = os.path.join(_PARENT, "v22_boll_rsi_reversion", "backtest", "_v22_bt.jsonl")
    out = []
    for r in _jsonl(path):
        if r.get("kind") is None and r.get("strategy") == "v22":
            out.append(dict(label="v22 组合层 · 最多 15 只等权（T+1 收盘）",
                            pool=f"{POOL_N} 只池 · 逐票独立分仓",
                            ann=r.get("ann"), dd=r.get("mdd"), sharpe=r.get("sharpe"),
                            trades=r.get("trades"), win=r.get("win"),
                            bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_mdd")))
    return out


def _combo_row(x):
    return (f"| {x['label']} | {x['pool']} | {S.pct(x['ann'])} | {S.pct(x['dd'])} | "
            f"{S.num(x['sharpe'])} | {x['trades'] if x['trades'] is not None else '—'} | "
            f"{S.pct(x['win'], 1) if x['win'] is not None else '—'} | "
            f"{S.pct(x['bh_ann'])} / {S.pct(x['bh_dd'])} |")


# ---------------------------------------------------------------- C/D/E 分析
def _dann(r):
    if r.get("ann") is None or r.get("bh_ann") is None:
        return None
    return r["ann"] - r["bh_ann"]


def _fit(r):
    d = _dann(r)
    if d is None:
        return "—"
    dd, bh = r.get("dd"), r.get("bh_dd")
    ok_dd = dd is None or bh is None or abs(dd) <= abs(bh) + 1e-12
    if d >= 0.03 and ok_dd:
        return "适用"
    if d > 0:
        return "勉强"
    return "不适用"


def _grade(rows):
    fits = [r for r in rows.values() if _fit(r) == "适用"]
    dmed = _med([_dann(r) for r in rows.values()])
    smed = _med([r.get("sharpe") for r in rows.values()])
    amed = _med([r.get("ann") for r in rows.values()])
    if (len(fits) >= POOL_N / 3 and dmed is not None and dmed >= 0.03
            and smed is not None and smed >= 0.35):
        g = "★★ 优秀"
    elif (len(fits) >= max(6, POOL_N / 4) and dmed is not None and dmed >= 0.02
          and smed is not None and smed >= 0.15):
        g = "★ 可用"
    elif dmed is not None and dmed > 0:
        g = "△ 观察"
    else:
        g = "✗ 淘汰"
    return dict(grade=g, fits=len(fits), dmed=dmed, smed=smed, amed=amed)


def _summ(rows):
    vals = list(rows.values())
    tr = sum(r["trades"] for r in vals if r.get("trades") is not None)
    wins = [(r["trades"], r["win"]) for r in vals
            if r.get("trades") and r.get("win") is not None]
    win_all = (sum(t * w for t, w in wins) / sum(t for t, _ in wins)) if wins else None
    return dict(
        n=len(vals), ann=_med([r["ann"] for r in vals]), dd=_med([r["dd"] for r in vals]),
        sharpe=_med([r["sharpe"] for r in vals]), expo=_med([r["expo"] for r in vals]),
        beat_bh=(float(np.mean([r["ann"] > r["bh_ann"] for r in vals])) if vals else None),
        beat_dd=(float(np.mean([abs(r["dd"]) < abs(r["bh_dd"]) for r in vals])) if vals else None),
        trades=tr, win=win_all)


def main():
    m, _, _, _, meta = S.matrix()
    names = S.names(meta)
    codes = [x["code"] for x in _pool.rows()]

    a = [(lb, f"{POOL_N} 只全池", "各自最长", EXEC_NOTE,
          _summ(m[lb])) for lb in LABELS]
    # A 表按中位夏普从高到低排序（2026-12-16 用户要求）；缺值排最后
    a.sort(key=lambda x: (x[4]["sharpe"] is not None, -(x[4]["sharpe"] or -9)))
    combos = _v22_combo()
    grades = {lb: _grade(m[lb]) for lb in LABELS}
    order = {"★★ 优秀": 0, "★ 可用": 1, "△ 观察": 2, "✗ 淘汰": 3}
    ranked = sorted(grades, key=lambda x: (order[grades[x]["grade"]],
                                          -(grades[x]["dmed"] if grades[x]["dmed"] is not None else -9)))
    best = [x for x in ranked if grades[x]["grade"] == "★★ 优秀"]
    usable = [x for x in ranked if grades[x]["grade"] == "★ 可用"]
    bh_med = _med([r.get("bh_ann") for r in m[LABELS[0]].values()])

    L = [f"# 技术指标家族 · {len(LABELS)} 策略综合对比", "",
         f"> 由 `strategies/tech_indicators/research/strategy_compare/compare_all.py` 生成。",
         f"> A 表 = {POOL_N} 只逐标的横截面（各策略全池中位数，统一重算，按中位夏普排序）；"
         "B 表 = v22 组合层产物（口径不同，单独看）；C/D/E 基于 A 表同一矩阵。",
         f"> 候选 = v2/v3/v4/v6/v7/v11/v13/v17/v22，买入持有作基准。",
         "> 统一口径：单边 5bp、空仓货基 1.40%、仓位 0%~100%、年化/波动/夏普按 365 日历日；"
         "样本起点按各标的最长可用历史（第 61 根起）。", "",
         "## 0. 结论速览", "",
         f"- 池基准：{POOL_N} 只买入持有的**中位年化 {S.pct(bh_med)}**"
         "（多数行业主题 ETF 的买入持有是负收益，「跑赢恒持」并非难事）。",
         f"- **优秀（{len(best)} 个）**："
         + ("、".join(f"{x}（适用 {grades[x]['fits']}/{POOL_N}，中位 Δ{_pp(grades[x]['dmed'])}，"
                      f"夏普 {_sr(grades[x]['smed'])}）" for x in best) if best else "无") + "。",
         f"- **可用（{len(usable)} 个）**："
         + ("、".join(f"{x}（{grades[x]['fits']}/{POOL_N}，Δ{_pp(grades[x]['dmed'])}）"
                      for x in usable) if usable else "无") + "。",
         "- **淘汰**："
         + ("、".join(x for x in ranked if grades[x]["grade"] == "✗ 淘汰")
            + " —— 全池中位 Δ年化为负，不作为独立策略使用。"
            if any(grades[x]["grade"] == "✗ 淘汰" for x in ranked) else f"无（本期 {len(LABELS)} 策略中位 Δ年化均为正）。"),
         "- 往下看：C 表给「策略 → 适用标的」，D 表给「标的 → top3 策略」，E 节给分层与逐标的建议。", "",
         f"## A. 逐标的横截面（{POOL_N} 只池 · 中位数 · 统一重算）", "",
         "| 策略 | 池 | 样本 | 成交 | 中位年化 | 中位回撤 | 中位夏普 | 中位曝光 | 跑赢BH | 回撤更小 | 交易 | 合并胜率 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, pool, samp, exec_at, s in a:
        L.append(f"| {name} | {pool} | {samp} | {exec_at} | {S.pct(s['ann'])} | {S.pct(s['dd'])} | "
                 f"{S.num(s['sharpe'])} | {S.pct(s['expo'], 0)} | "
                 f"{S.pct(s['beat_bh'], 0)} | {S.pct(s['beat_dd'], 0)} | "
                 f"{s['trades'] if s['trades'] is not None else '—'} | "
                 f"{S.pct(s['win'], 1)} |")

    L += ["", "## B. 组合 / 市场级（读产物，口径与 A 表不同，勿直接比大小）", "",
          "| 策略 / 口径 | 池 | 年化 | 回撤 | 夏普 | 交易 | 胜率 | 同窗口买入持有 |",
          "|---|---|---|---|---|---|---|---|"]
    for x in combos:
        L.append(_combo_row(x))
    if not combos:
        L.append("| — | v22 组合层产物缺失 | — | — | — | — | — | — |")

    L += ["", f"> 读法：A 表 {len(LABELS)} 条除 v7/v17/v22 外为统一口径；"
              "v17 是仓位比例制（看 Δ夏普），v22 逐票信号口径自算、B 表那行才是它的组合层资金曲线。", ""]

    # ---------------- C. 策略 → 适用标的
    L += ["## C. 每个策略适用的标的", "",
          "判定：**适用** = 该标的年化跑赢恒持 ≥3pp **且** 最大回撤不深于恒持；"
          "**勉强** = 跑赢 0~3pp；其余不适用。Δ年化 = 策略年化 − 同窗口买入持有年化。", "",
          "| 策略 | 适用 | 勉强 | 中位Δ年化 | 中位夏普 | 适用标的（Δ年化 · 夏普）前四 |",
          "|---|---|---|---|---|---|"]
    for label in LABELS:
        vals = list(m[label].values())
        fits = [r for r in vals if _fit(r) == "适用"]
        weak = [r for r in vals if _fit(r) == "勉强"]
        top = sorted(fits, key=lambda r: -(_dann(r) if _dann(r) is not None else -9))[:4]
        cell = " · ".join(
            f"{names.get(r['code'], r['code'])} {_pp(_dann(r))}·SR{_sr(r['sharpe'])}" for r in top) or "—"
        L.append(f"| {label} | {len(fits)} | {len(weak)} | "
                 f"{_pp(_med([_dann(r) for r in vals]))} | "
                 f"{S.num(_med([r.get('sharpe') for r in vals]))} | {cell} |")

    # ---------------- D. 标的 → top3 策略
    L += ["", "## D. 每个标的的 top3 策略（同一标的，按 Δ年化 排）", "",
          f"「恒持」= 该标的在 {len(LABELS)} 策略里同窗口买入持有（各候选预热长度不同，"
          "v17 预热 270 根、v22 还要求上市 ≥3 年，故单看某一行的 bh 会不一致）；"
          "Δ年化用的是每一行自己的恒持基准。", "",
          "| 标的 | 恒持 年化/回撤 | 1st | 2nd | 3rd |", "|---|---|---|---|---|"]
    for code in codes:
        recs = [(lb, m[lb][code]) for lb in LABELS if code in m[lb]]
        if not recs:
            continue
        bh_ann = _med([r.get("bh_ann") for _, r in recs])
        bh_dd = _med([r.get("bh_dd") for _, r in recs])
        ranked_c = sorted(recs, key=lambda kv: -(_dann(kv[1]) if _dann(kv[1]) is not None else -9))
        cells = [f"{lb} {_pp(_dann(r))}·SR{_sr(r['sharpe'])}"
                 + ("（低曝光）" if (r.get("expo") is not None and r["expo"] < 0.2) else "")
                 for lb, r in ranked_c[:3]]
        while len(cells) < 3:
            cells.append("—")
        L.append(f"| {names.get(code, code)} | {S.pct(bh_ann)} / {S.pct(bh_dd)} | "
                 + " | ".join(cells) + " |")

    # ---------------- E. 结论
    L += ["", "## E. 结论：真正值得用的策略，与它该用在哪只标的上", "",
          "> 分层只看**适用面**与**中位 Δ年化**，不看单只最漂亮的格子 —— "
          f"那是 {len(LABELS)}×{POOL_N} 个格子里多重比较的产物。", "",
          "### E1 策略分层", "",
          "分层规则：**优秀** = 适用 ≥1/3 池 且 中位 Δ≥+3pp 且 中位夏普 ≥0.35；"
          "**可用** = 适用 ≥1/4 池 且 中位 Δ≥+2pp 且 中位夏普 ≥0.15；"
          "中位 Δ>0 但不够线 = 观察；中位 Δ≤0 = 淘汰。", "",
          "| 分层 | 策略 | 适用/31 | 中位年化 | 中位Δ年化 | 中位夏普 |", "|---|---|---|---|---|---|"]
    for lb in ranked:
        g = grades[lb]
        L.append(f"| {g['grade']} | {lb} | {g['fits']} | {S.pct(g['amed'])} | "
                 f"{_pp(g['dmed'])} | {_sr(g['smed'])} |")

    keep = [x for x in ranked if grades[x]["grade"] in ("★★ 优秀", "★ 可用")]
    L += ["", "### E2 这些策略的完整适用标的", ""]
    if not keep:
        L += ["（本期没有策略达到「优秀 / 可用」，全部按观察处理。）"]
    for lb in keep:
        fits = sorted([r for r in m[lb].values() if _fit(r) == "适用"],
                      key=lambda r: -(_dann(r) if _dann(r) is not None else -9))
        L.append(f"- **{lb}**（{grades[lb]['grade']}，适用 {len(fits)}/{POOL_N}，"
                 f"中位 Δ{_pp(grades[lb]['dmed'])}）："
                 + "、".join(f"{names.get(r['code'], r['code'])} {_pp(_dann(r))}" for r in fits))

    L += ["", "### E3 每个标的该怎么办（反向结论）", "",
          "> 「淘汰」只代表**全池中位**不合格；某只标的上它仍可能是最优 —— "
          f"这是 {len(LABELS)} 选 1 的极值效应，换一段样本大概率换人，按此单点选策略要打折看待。", "",
          "| 标的 | 恒持年化（该行窗口） | 最佳策略 | Δ年化 | 建议 |", "|---|---|---|---|---|"]
    for code in codes:
        recs = [(lb, m[lb][code]) for lb in LABELS if code in m[lb]]
        if not recs:
            continue
        lb, r = max(recs, key=lambda kv: (_dann(kv[1]) if _dann(kv[1]) is not None else -9))
        d = _dann(r)
        tag = "（低曝光，实际是「躲跌」而不是长期持有）" if (
            r.get("expo") is not None and r["expo"] < 0.2) else ""
        if d is not None and d >= 0.03:
            adv = f"用 {lb}{tag}"
        elif d is not None and d > 0:
            adv = "优势不明显，等权持有即可"
        else:
            adv = "**没有策略跑赢躺平** → 只做持有 / 不参与"
        L.append(f"| {names.get(code, code)} | {S.pct(r.get('bh_ann'))} | {lb} | {_pp(d)} | {adv} |")

    L += ["", f"> 样本 = {len(LABELS)} 个策略 × {POOL_N} 只标的 = {len(LABELS) * POOL_N} 个格子。"
              "多重比较下「某策略在某只上很漂亮」是常态，**只有同一策略在多数标的上同向才算信号**。",
              "> **口径差异（用户 2026-12-11 要求强行统一接口，如实标注）**：v7 路由表官方分期 "
              "2023/2024（本研究不重推）；v17 八态预热 270 根、前 270 根 sig=0 且判定接到家族行情库；"
              "v22 买卖点自算、上市 3 年内空仓、90 根超时，B 表组合层读自有产物。三条不算严格同口径。",
              "> v6/v22 的参数在样本内选过，仍有乐观偏差。机械回测，非投资建议；研究产物，不进每日看板。"]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
