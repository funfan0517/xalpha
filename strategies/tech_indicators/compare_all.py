# -*- coding: utf-8 -*-
"""技术指标家族 · 全策略综合对比（读各自回测产物，不重算）。

覆盖范围：
- **A 表（逐标的横截面 · 54 只池）**：基线五 + v1~v7 + v9 + v10 + v17 + v22
  取各策略「全池逐标的中位数」，同一把尺子：年化 / 回撤 / 夏普 / 曝光 / 跑赢买入持有。
- **B 表（组合 / 市场级）**：v16 主口径（510300）、v16 池内 3 只等权、v18 上线 3 腿、
  v22 组合层。这些是单条净值，不能与 A 表的「逐标的中位数」混读。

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
    """同一 TRIN 信号 × 54 只逐票（backtest_xs.py）。"""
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
            out.append(dict(label="v16 池内口径 · 54 只选 3 等权（T+1 收盘）",
                            pool="54 只池内选 3 只",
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
            out.append(dict(label="v18 全池 54 只等权（T+1 开盘）",
                            pool="54 只 OHLCV", ann=rec.get("ann"), dd=rec.get("mdd"),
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
                        pool="54 只池 · 逐票独立分仓",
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


def main():
    fam = _family()
    a = []
    for s in ["MA", "VOL", "MACD", "KDJ", "BOLL"]:
        if s in fam:
            a.append((s, "54 只全池", "各自最长", "T+1 收盘", _summ(fam[s])))
    for d, label in _VARIANTS:
        a.append((label, "54 只全池", "各自最长", "T+1 收盘", _summ(_variant(d))))

    a.append(("v9 右侧买入", "54 只全池", "各自最长", "T+1 收盘",
              _summ(_v9_v10("v9", os.path.join(_HERE, "v9_right_side", "backtest",
                                               "_right_side_bt.jsonl")))))
    a.append(("v10 亮灯", "54 只全池", "各自最长", "T+1 收盘",
              _summ(_v9_v10("v10", os.path.join(_HERE, "v10_lights", "backtest",
                                                "_lights_bt.jsonl")))))
    a.append(("v16 TRIN横截面", "54 只全池", "各自最长", "T+1 收盘", _summ(_v16_xs())))
    a.append(("v17 八态趋势", "54 只全池", "各自最长", "T+1 收盘", _summ(_v17())))
    a.append(("v18 量价笔记", "54 只全池", "各自最长", "T+1 开盘", _summ(_v18_pool())))
    a.append(("v22 BOLL+RSI", "54 只全池", "各自最长", "T+1 收盘", _summ(_v22())))

    combos = _v16_combo() + _v18_combo() + _v22_combo()

    L = ["# 技术指标家族 · 全策略综合对比", "",
         "> A 表 = 54 只逐标的横截面（各策略全池中位数）；B 表 = 组合/市场级单条净值。",
         "> 统一口径（2026-12-11）：单边 5bp、空仓货基 1.40%、仓位 0%~100%、"
         "年化/波动/夏普按 365 日历日；样本起点按各标的最长可用历史（第 61 根起）。",
         "> 成交时点：除 v18 仍为 T+1 开盘外，其余均为 T+1 收盘。", "",
         "## A. 逐标的横截面（54 只池 · 中位数）", "",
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

    L += ["", "> 读法：A 表里 v9/v10 是低暴露择时层（持仓约 9%/15%），年化天然低于满仓，"
              "看回撤压缩与择时边际；v17 是仓位比例制，看 Δ夏普；v18 的 A 表是 54 只逐票、"
              "B 表同时给七腿组合与 54 只等权；v22 是逐票独立分仓的组合层，"
              "B 表那一行才是它的真实资金曲线。**模拟结果，非投资建议。**"]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print("\n".join(L))
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
