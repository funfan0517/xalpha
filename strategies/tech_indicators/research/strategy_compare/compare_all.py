# -*- coding: utf-8 -*-
"""技术指标家族 · 全策略综合对比（读各自回测产物，不重算）。

覆盖范围：
- **A 表（逐标的横截面 · 家族池，2026-12-11 起 = 第三类 31 只）**：基线五 + v1~v7 + v9 + v10 + v17 + v22
  取各策略「全池逐标的中位数」，同一把尺子：年化 / 回撤 / 夏普 / 曝光 / 跑赢买入持有。
- **B 表（组合 / 市场级）**：v16 主口径（510300）、v16 池内 3 只等权、v18 上线 3 腿、
  v22 组合层。这些是单条净值，不能与 A 表的「逐标的中位数」混读。
- **C 表（策略 → 标的）**：每个策略在哪些标的上真正跑赢「买入持有」。
- **D 表（标的 → 策略）**：每个标的在同一窗口内最好的三个策略。
- **E 节（结论）**：按「适用面 × 中位 Δ年化」给策略分层，并给每个标的的操作建议。

口径（2026-12-11 统一）：单边 5bp、空仓货基 1.40%、仓位 0%~100%、
年化/波动/夏普按 365 日历日；样本起点按各标的最长可用历史（第 61 根起）。
v16 主口径与 v18 的成交时点仍是 T+1 开盘（策略自身需要），已在表中标注。

产物（相对本文件）：`_comparison_all.md`。
用法：`python strategies/tech_indicators/compare_all.py`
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
_ROOT = os.path.dirname(os.path.dirname(_HERE))
for _p in (_ROOT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import _pool                                    # noqa: E402

POOL_N = len(_pool.rows())                      # 当前家族池只数（2026-12-11 起 = 31）
OUT = os.path.join(_HERE, "_comparison_all.md")


def _jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else None


def _pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


# ---------------------------------------------------------------- 逐标的适配器
def _family():
    """基线五 + v1~v7（根引擎产物）。"""
    rows = _jsonl(os.path.join(_HERE, "backtest", "_tech_indicators_results.jsonl"))
    out = {}
    for r in rows:
        out.setdefault(r["strategy"], []).append(dict(
            code=r.get("code"), ann=r.get("ann"), dd=r.get("dd"),
            sharpe=r.get("sharpe"), expo=r.get("exposure"),
            trades=r.get("n_trades"), win=r.get("win_rate"),
            bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_dd")))
    return out


_VARIANTS = [
    ("v1_kdj_ma10", "v1 KDJ+MA10"),
    ("v2_macd_kdj", "v2 MACD+KDJ"),
    ("v3_macd_boll", "v3 MACD+BOLL"),
    ("v4_boll_kdj_macd", "v4 BOLL_KDJ_MACD"),
    ("v5_regime_switch", "v5 Regime切换"),
    ("v6_score_wf", "v6 打分制(WF)"),
    ("v7_style_route", "v7 风格路由"),
]


def _variant(d):
    """v1~v7：各自 backtest/ 下的 results.jsonl（字段已与根引擎同构）。"""
    rows = _jsonl(os.path.join(_HERE, d, "backtest", f"_{d}_results.jsonl"))
    return [dict(code=r.get("code"), ann=r.get("ann"), dd=r.get("dd"),
                 sharpe=r.get("sharpe"), expo=r.get("exposure"),
                 trades=r.get("n_trades", r.get("trades")),
                 win=r.get("win_rate", r.get("win")),
                 bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_dd")) for r in rows]


def _v9_v10(name, path):
    rows = [r for r in _jsonl(path) if r.get("ok", True)]
    return [dict(code=r.get("code"), ann=r.get("st_ann"), dd=r.get("st_mdd"),
                 sharpe=r.get("sharpe"), expo=r.get("exposure", r.get("pos_ratio")),
                 trades=r.get("trades"), win=(r.get("t_stats") or {}).get("win_rate"),
                 bh_ann=r.get("base_ann"), bh_dd=r.get("base_mdd")) for r in rows]


def _v17():
    rows = [r for r in _jsonl(os.path.join(
        _HERE, "v17_octo_trend", "backtest", "_v17_octo_bt.jsonl"))
        if str(r.get("scope")) == "执行"]
    return [dict(code=r.get("leg"), ann=r.get("ann"), dd=r.get("mdd"),
                 sharpe=r.get("sharpe"), expo=r.get("expo"),
                 trades=r.get("acts"), win=None,
                 bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_mdd")) for r in rows]


def _v16_xs():
    """同一 TRIN 信号 × 全池逐票（backtest_xs.py）。"""
    rows = [r for r in _jsonl(os.path.join(
        _HERE, "v16_trin", "backtest", "_v16_xs_bt.jsonl")) if r.get("kind") == "row"]
    return [dict(code=r.get("code"), ann=r.get("ann"), dd=r.get("dd"),
                 sharpe=r.get("sharpe"), expo=r.get("expo"),
                 trades=r.get("trades"), win=r.get("win"),
                 bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_dd")) for r in rows]


def _v18_pool():
    rows = [r for r in _jsonl(os.path.join(
        _HERE, "v18_volume_notes", "backtest", "_v18_pool_bt.jsonl"))
        if r.get("kind") == "row"]
    return [dict(code=r.get("code"), ann=r.get("ann"), dd=r.get("mdd"),
                 sharpe=r.get("sharpe"), expo=r.get("expo"),
                 trades=r.get("trades"), win=r.get("win"),
                 bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_mdd")) for r in rows]


def _v22():
    rows = [r for r in _jsonl(os.path.join(
        _HERE, "v22_boll_rsi_reversion", "backtest", "_v22_bt.jsonl"))
        if r.get("kind") == "row"]
    return [dict(code=r.get("code"), ann=r.get("ann"), dd=r.get("mdd"),
                 sharpe=r.get("sharpe"), expo=None,
                 trades=r.get("trades"), win=r.get("win"),
                 bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_mdd")) for r in rows]


def _summ(rows):
    n = len(rows)
    tr = [r["trades"] for r in rows if r.get("trades")]
    wins = [(r["trades"], r["win"]) for r in rows
            if r.get("trades") and r.get("win") is not None]
    win_all = (sum(t * w for t, w in wins) / sum(t for t, _ in wins)) if wins else None
    return dict(
        n=n,
        ann=_med([r["ann"] for r in rows]),
        dd=_med([r["dd"] for r in rows]),
        sharpe=_med([r["sharpe"] for r in rows]),
        expo=_med([r["expo"] for r in rows]),
        beat_bh=(float(np.mean([r["ann"] > r["bh_ann"] for r in rows
                                if r.get("ann") is not None and r.get("bh_ann") is not None]))
                 if rows else None),
        beat_dd=(float(np.mean([abs(r["dd"]) < abs(r["bh_dd"]) for r in rows
                                if r.get("dd") is not None and r.get("bh_dd") is not None]))
                 if rows else None),
        trades=sum(tr) if tr else None,
        win=win_all,
    )


# ---------------------------------------------------------------- 组合层适配器
def _v16_combo():
    rows = _jsonl(os.path.join(_HERE, "v16_trin", "backtest", "_v16_bt.jsonl"))
    out = []
    for r in rows:
        if r.get("kind") == "index":
            out.append(dict(label="v16 主口径 · 510300（T+1 收盘）",
                            pool="单一 510300（市场级信号）",
                            ann=r.get("ann"), dd=r.get("mdd"), sharpe=r.get("sharpe"),
                            expo=r.get("pos_ratio"), trades=r.get("trades"),
                            win=(r.get("t_stats") or {}).get("win_rate"),
                            bh_ann=r.get("base_ann"), bh_dd=r.get("base_mdd")))
        elif r.get("kind") == "pool":
            out.append(dict(label=f"v16 池内口径 · {POOL_N} 只选 3 等权（T+1 收盘）",
                            pool=f"{POOL_N} 只池内选 3 只",
                            ann=r.get("ann"), dd=r.get("mdd"), sharpe=r.get("sharpe"),
                            expo=r.get("pos_ratio"), trades=r.get("trades"),
                            win=(r.get("t_stats") or {}).get("win_rate"),
                            bh_ann=r.get("base_ann"), bh_dd=r.get("base_mdd")))
    return out


def _v18_combo():
    out = []
    for rec in _jsonl(os.path.join(_HERE, "v18_volume_notes", "backtest",
                                   "_v18_pool_bt.jsonl")):
        if rec.get("kind") == "pool_all":
            out.append(dict(label=f"v18 全池 {POOL_N} 只等权（T+1 开盘）",
                            pool=f"{POOL_N} 只 OHLCV", ann=rec.get("ann"), dd=rec.get("mdd"),
                            sharpe=rec.get("sharpe"), expo=None, trades=None, win=None,
                            bh_ann=None, bh_dd=None))
    for rec in _jsonl(os.path.join(_HERE, "v18_volume_notes", "backtest",
                                   "_v18_volume_bt.jsonl")):
        p = rec.get("pool")
        if not p:
            continue
        m, b = p.get("v18") or {}, p.get("bh") or {}
        out.append(dict(label="v18 上线池 3 腿组合（T+1 开盘）",
                        pool="7 腿 OHLCV（上线 3 腿）",
                        ann=m.get("ann"), dd=m.get("mdd"), sharpe=m.get("sharpe"),
                        expo=p.get("invested"), trades=None, win=None,
                        bh_ann=b.get("ann"), bh_dd=b.get("mdd")))
    return out


def _v22_combo():
    rows = [r for r in _jsonl(os.path.join(
        _HERE, "v22_boll_rsi_reversion", "backtest", "_v22_bt.jsonl"))
        if r.get("kind") is None and r.get("strategy") == "v22"]
    out = []
    for r in rows:
        out.append(dict(label="v22 组合层 · 最多 15 只等权（T+1 收盘）",
                        pool=f"{POOL_N} 只池 · 逐票独立分仓",
                        ann=r.get("ann"), dd=r.get("mdd"), sharpe=r.get("sharpe"),
                        expo=None, trades=r.get("trades"), win=r.get("win"),
                        bh_ann=r.get("bh_ann"), bh_dd=r.get("bh_mdd")))
    return out


def _combo_row(x):
    return (f"| {x['label']} | {x['pool']} | {_pct(x['ann'])} | {_pct(x['dd'])} | "
            f"{_num(x['sharpe'])} | {_pct(x['expo'], 0) if x['expo'] is not None else '—'} | "
            f"{x['trades'] if x['trades'] is not None else '—'} | "
            f"{_pct(x['win'], 1) if x['win'] is not None else '—'} | "
            f"{_pct(x['bh_ann'])} / {_pct(x['bh_dd'])} |")


# ---------------------------------------------------------------- 交叉分析（C/D/E）
_EXEC = {"v18 量价笔记": "T+1 开盘"}


def _matrix():
    """{策略标签: {代码: 逐标的指标}}，插入顺序 = A 表顺序。"""
    fam = _family()
    out = {}
    for s in ["MA", "VOL", "MACD", "KDJ", "BOLL"]:
        if s in fam:
            out[s] = {r["code"]: r for r in fam[s]}
    for d, label in _VARIANTS:
        out[label] = {r["code"]: r for r in _variant(d)}
    out["v9 右侧买入"] = {r["code"]: r for r in _v9_v10(
        "v9", os.path.join(_HERE, "v9_right_side", "backtest", "_right_side_bt.jsonl"))}
    out["v10 亮灯"] = {r["code"]: r for r in _v9_v10(
        "v10", os.path.join(_HERE, "v10_lights", "backtest", "_lights_bt.jsonl"))}
    out["v16 TRIN横截面"] = {r["code"]: r for r in _v16_xs()}
    out["v17 八态趋势"] = {r["code"]: r for r in _v17()}
    out["v18 量价笔记"] = {r["code"]: r for r in _v18_pool()}
    out["v22 BOLL+RSI"] = {r["code"]: r for r in _v22()}
    return out


def _names():
    return {x["code"]: x["inner_name"] for x in _pool.rows()}


def _dann(r):
    """策略年化 − 同窗口买入持有年化（小数）。"""
    if r.get("ann") is None or r.get("bh_ann") is None:
        return None
    return r["ann"] - r["bh_ann"]


def _pp(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}pp"


def _fit(r):
    """适用度：跑赢恒持 ≥3pp 且回撤不深于恒持 = 适用；小幅跑赢 = 勉强。"""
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
    """策略分层：适用面 + 中位 Δ年化 + 中位夏普。

    光看「跑赢恒持」不够 —— 池里多数标的 2018-2026 的买入持有是负年化，
    任何能躲跌的策略都能「跑赢」，但夏普仍可能为负。所以「优秀」额外要求中位夏普 ≥0.35。
    """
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


def _sr(r):
    """夏普单元格：负夏普打 ⚠（跑赢恒持但风险调整后仍差 = 靠暴露/运气）。"""
    s = r.get("sharpe")
    if s is None or not np.isfinite(s):
        return "—"
    return f"{s:.2f}" + ("⚠" if s < 0 else "")


def main():
    m = _matrix()
    names = _names()
    codes = [x["code"] for x in _pool.rows()]

    a = [(label, f"{POOL_N} 只全池", "各自最长", _EXEC.get(label, "T+1 收盘"),
          _summ(list(rows.values()))) for label, rows in m.items()]

    combos = _v16_combo() + _v18_combo() + _v22_combo()

    grades = {label: _grade(rows) for label, rows in m.items()}
    order = {"★★ 优秀": 0, "★ 可用": 1, "△ 观察": 2, "✗ 淘汰": 3}
    ranked_labels = sorted(
        grades, key=lambda x: (order[grades[x]["grade"]],
                               -(grades[x]["dmed"] if grades[x]["dmed"] is not None else -9)))
    best = [x for x in ranked_labels if grades[x]["grade"] == "★★ 优秀"]
    usable = [x for x in ranked_labels if grades[x]["grade"] == "★ 可用"]
    bh_med = _med([r.get("bh_ann") for r in m[ranked_labels[0]].values()])

    L = ["# 技术指标家族 · 全策略综合对比", "",
         f"> A 表 = {POOL_N} 只逐标的横截面（各策略全池中位数）；B 表 = 组合/市场级单条净值。",
         "> 统一口径（2026-12-11）：单边 5bp、空仓货基 1.40%、仓位 0%~100%、"
         "年化/波动/夏普按 365 日历日；样本起点按各标的最长可用历史（第 61 根起）。",
         "> 成交时点：除 v18 仍为 T+1 开盘外，其余均为 T+1 收盘。", "",
         "## 0. 结论速览", "",
         f"- 池基准：{POOL_N} 只等权买入持有的**中位年化 {_pct(bh_med)}**"
         "（多数行业主题 ETF 的 2018-2026 买入持有是负收益，所以「跑赢恒持」并非难事）。",
         f"- **真正优秀（{len(best)} 个）**："
         + ("、".join(f"{x}（适用 {grades[x]['fits']}/{POOL_N}，中位 Δ{_pp(grades[x]['dmed'])}，"
                      f"夏普 {grades[x]['smed']:.2f}）" for x in best) if best else "无")
         + "。",
         f"- **可用（{len(usable)} 个）**："
         + ("、".join(f"{x}（{grades[x]['fits']}/{POOL_N}，Δ{_pp(grades[x]['dmed'])}）"
                      for x in usable) if usable else "无")
         + "。",
         "- **淘汰**："
         + "、".join(x for x in ranked_labels if grades[x]["grade"] == "✗ 淘汰")
         + " —— 全池中位 Δ年化为负，不要作为独立策略使用"
           "（v10 与 v18 是门槛/量价层，v9 属观察层，都只宜当仓位管理配件）。",
         "- 往下看：C 表给「策略 → 适用标的」，D 表给「标的 → top3 策略」，E 节给分层与逐标的建议。", "",
         f"## A. 逐标的横截面（{POOL_N} 只池 · 中位数）", "",
         "| 策略 | 池 | 样本 | 成交 | 中位年化 | 中位回撤 | 中位夏普 | 中位曝光 | 跑赢BH | 回撤更小 | 交易 | 合并胜率 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, pool, samp, exec_at, s in a:
        L.append(f"| {name} | {pool} | {samp} | {exec_at} | {_pct(s['ann'])} | {_pct(s['dd'])} | "
                 f"{_num(s['sharpe'])} | {_pct(s['expo'], 0) if s['expo'] is not None else '—'} | "
                 f"{_pct(s['beat_bh'], 0) if s['beat_bh'] is not None else '—'} | "
                 f"{_pct(s['beat_dd'], 0) if s['beat_dd'] is not None else '—'} | "
                 f"{s['trades'] if s['trades'] is not None else '—'} | "
                 f"{_pct(s['win'], 1) if s['win'] is not None else '—'} |")

    L += ["", "## B. 组合 / 市场级（单条净值，不能与 A 表中位数直接比大小）", "",
          "| 策略 / 口径 | 池 | 年化 | 回撤 | 夏普 | 曝光 | 交易 | 胜率 | 同窗口买入持有 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in combos:
        L.append(_combo_row(x))

    L += ["", "> 读法：A 表里 v9/v10 是低暴露择时层（持仓约 10%/16%），年化天然低于满仓，"
              "看回撤压缩与择时边际；v17 是仓位比例制，看 Δ夏普；"
              f"v18 的 A 表是 {POOL_N} 只逐票、B 表同时给七腿组合与 {POOL_N} 只等权；"
              "v22 是逐票独立分仓的组合层，B 表那一行才是它的真实资金曲线。"]

    # ---------------- C. 策略 → 适用标的
    L += ["", "## C. 每个策略适用的标的", "",
          "判定：**适用** = 该标的年化跑赢恒持 ≥3pp **且** 最大回撤不深于恒持；"
          "**勉强** = 跑赢 0~3pp；其余不适用。Δ年化 = 策略年化 − 同窗口买入持有年化。", "",
          "⚠ 池里多数标的的恒持是负收益，所以低曝光策略（v9/v10/v16，持仓 10%~16%）"
          "的 Δ 为正多半是「躲跌」而不是「赚到」——判它们要看同表的中位夏普与中位年化，"
          "不要只看适用只数。", "",
          "| 策略 | 适用 | 勉强 | 中位Δ年化 | 中位夏普 | 适用标的（Δ年化 · 夏普）前四 |",
          "|---|---|---|---|---|---|"]
    for label, rows in m.items():
        vals = list(rows.values())
        fits = [r for r in vals if _fit(r) == "适用"]
        weak = [r for r in vals if _fit(r) == "勉强"]
        top = sorted(fits, key=lambda r: -(_dann(r) if _dann(r) is not None else -9))[:4]
        cell = " · ".join(
            f"{names.get(r['code'], r['code'])} {_pp(_dann(r))}·SR{_sr(r)}" for r in top) or "—"
        L.append(f"| {label} | {len(fits)} | {len(weak)} | "
                 f"{_pp(_med([_dann(r) for r in vals]))} | "
                 f"{_num(_med([r.get('sharpe') for r in vals]))} | {cell} |")

    # ---------------- D. 标的 → top3 策略
    L += ["", "## D. 每个标的的 top3 策略（同一标的，按 Δ年化 排）", "",
          "「恒持」= 该标的在其各策略同窗口买入持有的**中位数**（各变种预热长度不同，窗口差几十根，"
          "v17 预热 120 根、v22 还要求上市 ≥3 年，所以单看某一行的 bh 会不一致）；"
          "Δ年化用的是**每一行自己的**恒持基准。标「低曝光」的是持仓中位数 <20% 的择时层，"
          "Δ年化为负属正常（钱大部分在货基）。", "",
          "| 标的 | 恒持 年化/回撤 | 1st | 2nd | 3rd |", "|---|---|---|---|---|"]
    for code in codes:
        recs = [(label, rows[code]) for label, rows in m.items() if code in rows]
        if not recs:
            continue
        bh_ann = _med([r.get("bh_ann") for _, r in recs])
        bh_dd = _med([r.get("bh_dd") for _, r in recs])
        ranked = sorted(recs, key=lambda kv: -(_dann(kv[1]) if _dann(kv[1]) is not None else -9))
        cells = [f"{label} {_pp(_dann(r))}·SR{_sr(r)}"
                 + ("（低曝光）" if (r.get("expo") is not None and r["expo"] < 0.2) else "")
                 for label, r in ranked[:3]]
        while len(cells) < 3:
            cells.append("—")
        L.append(f"| {names.get(code, code)} | {_pct(bh_ann)} / {_pct(bh_dd)} | "
                 + " | ".join(cells) + " |")

    # ---------------- E. 结论
    L += ["", "## E. 结论：真正值得用的策略，与它该用在哪只标的上", "",
          "> 分层只看**适用面**（31 只里有多少只真的跑赢恒持且回撤更浅）与**中位 Δ年化**，"
          "不看单只最漂亮的格子 —— 那是 17×31 个格子里多重比较的产物。", "",
          "### E1 策略分层", "",
          "分层规则：**优秀** = 适用 ≥1/3 池 且 中位 Δ≥+3pp 且 中位夏普 ≥0.35；"
          "**可用** = 适用 ≥1/4 池 且 中位 Δ≥+2pp 且 中位夏普 ≥0.15；"
          "中位 Δ>0 但不够线 = 观察；中位 Δ≤0 = 淘汰。", "",
          "| 分层 | 策略 | 适用/31 | 中位年化 | 中位Δ年化 | 中位夏普 |", "|---|---|---|---|---|---|"]
    for label in ranked_labels:
        g = grades[label]
        L.append(f"| {g['grade']} | {label} | {g['fits']} | {_pct(g['amed'])} | "
                 f"{_pp(g['dmed'])} | {_sr({'sharpe': g['smed']})} |")

    keep = [x for x in ranked_labels if grades[x]["grade"] in ("★★ 优秀", "★ 可用")]
    L += ["", "### E2 这些策略的完整适用标的", ""]
    if not keep:
        L += ["（本期没有策略达到「优秀 / 可用」，全部按观察处理。）"]
    for label in keep:
        fits = sorted([r for r in m[label].values() if _fit(r) == "适用"],
                      key=lambda r: -(_dann(r) if _dann(r) is not None else -9))
        L.append(f"- **{label}**（{grades[label]['grade']}，适用 {len(fits)}/{POOL_N}，"
                 f"中位 Δ{_pp(grades[label]['dmed'])}）："
                 + "、".join(f"{names.get(r['code'], r['code'])} {_pp(_dann(r))}" for r in fits))

    L += ["", "### E3 每个标的该怎么办（反向结论）", "",
          "> 「淘汰」只代表**全池中位**不合格；某只标的上它仍可能是最优（BOLL 就出现在"
          "房地产/基建/军工/创新药/电力上）—— 这是 18 选 1 的极值效应，换一段样本大概率换人，"
          "按此单点选策略要打折看待。", "",
          "| 标的 | 恒持年化（该行窗口） | 最佳策略 | Δ年化 | 建议 |", "|---|---|---|---|---|"]
    for code in codes:
        recs = [(label, rows[code]) for label, rows in m.items() if code in rows]
        if not recs:
            continue
        label, r = max(recs, key=lambda kv: (_dann(kv[1]) if _dann(kv[1]) is not None else -9))
        d = _dann(r)
        tag = "（低曝光，实际是「躲跌」而不是长期持有）" if (
            r.get("expo") is not None and r["expo"] < 0.2) else ""
        if d is not None and d >= 0.03:
            adv = f"用 {label}{tag}"
        elif d is not None and d > 0:
            adv = "优势不明显，等权持有即可"
        else:
            adv = "**没有策略跑赢躺平** → 只做持有 / 不参与"
        L.append(f"| {names.get(code, code)} | {_pct(r.get('bh_ann'))} | {label} | "
                 f"{_pp(d)} | {adv} |")

    L += ["", f"> 样本 = {len(m)} 个策略 × {POOL_N} 只标的 = {len(m) * POOL_N} 个格子。"
              "多重比较下「某策略在某只上很漂亮」是常态，**只有同一策略在多数标的上同向才算信号**。"
              "v9/v10 是低曝光择时层，Δ年化天然为负、不要按单标的判它们死刑；"
              "v18 是 T+1 开盘成交、与其余 T+1 收盘不完全同口径；"
              "v6/v22 的参数在样本内选过（v22 已做训练/测试切分），仍有乐观偏差；"
              "v7 的「风格→策略」映射由全样本归纳，其自己的 OOS 检验（≤2023 推导、2024+ 测试）"
              "为夏普 0.49 vs 最佳统一策略 0.43，增量真实但不大。"
              "全部为 mechanical 回测，非投资建议。"]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print("\n".join(L))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
