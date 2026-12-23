# -*- coding: utf-8 -*-
"""调仓时点敏感性：周五/周四/周三/周二/周一收盘调仓 × 次日生效 / 隔日生效。

主口径对照 _weekly_top5.py：周五收盘信号 → 下一交易日（周一）起收益计入 = lag 1。
用户口径「周五收盘选标的、按周一收盘净值调仓、周二起才有收益」= lag 2：
  信号在周五收盘产生，周一收盘成交，周二起收益计入；周一继续持有上一期仓位。

调仓日定义：每周 weekday <= 目标日的最后一个交易日（周五=每周最后一根，与 _weekly_top5 一致）。
持仓权重连续：信号日 i 的仓位从 i+lag 生效，到下个调仓点的 i+lag 为止（中间不断仓）。

筛选/信号/加权与 _weekly_top5.py 完全一致（信号加权主口径，夏普≥0.60 筛选）。
产物（相对本文件）：_weekly_timing.md。
用法：python strategies/tech_indicators/research/rule_full/daily/_weekly_timing.py
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RULE = os.path.dirname(_HERE)
_RES = os.path.dirname(_RULE)
for _p in (_HERE, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import build_curves  # noqa: E402
from _daily_ops import SHARPE_MIN, TOP_N, _has_vol_layer  # noqa: E402

OUT_MD = os.path.join(_HERE, "_weekly_timing.md")
WARMUP = RC.W
CASH_D = RC.CASH_D
DAYS = [(5, "周五"), (4, "周四"), (3, "周三"), (2, "周二"), (1, "周一")]
LAGS = [(1, "次日生效"), (2, "隔日生效")]


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _metrics(r):
    r = r.dropna()
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (RC.TD / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(RC.TD))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan
    return dict(nav=nav, ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                total=float(nav.iloc[-1] - 1.0), n=n)


def _yearly(r):
    return {int(y): float((1.0 + g).prod() - 1.0) for y, g in r.groupby(r.index.year)}


def _panel():
    ind, lk, _meta = index_load()
    with io.open(os.path.join(_RULE, "_rule_full.jsonl"), encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]
    adopt = {r["code"]: r for r in s2 if r.get("tier") == "采纳"}
    names = S.names({x["code"]: x for x in S._pool.rows()})

    calendar = sorted(set.intersection(*[set(lk[c]["dates"]) for c in ind]))
    idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    codes = list(ind.keys())
    pos = {c: k for k, c in enumerate(codes)}
    px = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    total = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    shp_map = {}
    for code in codes:
        b = build_curves(code, ind[code], lk, s1, s2)
        px[code] = b["px"].reindex(idx).astype(float)
        combo = b["roles"]["最优组合策略"]
        shp = combo["metrics"]["sharpe"]
        shp_map[code] = shp
        if shp is None or not np.isfinite(shp) or shp < SHARPE_MIN:
            total[code] = np.nan
            continue
        inherited = combo.get("inherited", False)
        has_layer, _ = _has_vol_layer(
            combo.get("short", ""), inherited,
            None if inherited else adopt.get(code), code)
        hc = combo["h"].reindex(idx).fillna(0.0).clip(0, 1)
        hv = b["roles"]["波动层策略"]["h"].reindex(idx).fillna(0.0).clip(0, 1)
        total[code] = hc if has_layer else hc * hv
    pool = [c for c in codes
            if shp_map[c] is not None and np.isfinite(shp_map[c])
            and shp_map[c] >= SHARPE_MIN]
    ret = px.pct_change().fillna(0.0)
    return idx, codes, pos, pool, total, ret, names


def _run(idx, codes, pos, pool, total, ret, wd, lag):
    """每周 wd 收盘信号 → lag 个交易日后生效；返回 (metrics, picks, start)。"""
    weeks = {}
    for k, d in enumerate(idx):
        iso = d.isocalendar()
        if iso[2] <= wd:
            weeks[iso[:2]] = k
    rebal = sorted(v for v in weeks.values() if v >= WARMUP)
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for k, i in enumerate(rebal):
        sig = total.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        eff, eff_next = i + lag, (rebal[k + 1] + lag if k + 1 < len(rebal) else len(idx))
        w.iloc[eff:eff_next, cols] = [float(sig[c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(sig[c]) for c in top]))
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D
    start = rebal[0] + lag
    return _metrics(r.iloc[start:]), picks, start, r.iloc[start:]


def main():
    idx, codes, pos, pool, total, ret, names = _panel()
    results = {}
    for wd, wd_name in DAYS:
        for lag, lag_name in LAGS:
            key = (wd, lag)
            results[key] = _run(idx, codes, pos, pool, total, ret, wd, lag)

    base = results[(5, 1)]
    nav_bh = (1.0 + ret).cumprod().mean(axis=1)
    r_bh = nav_bh.pct_change().fillna(0.0)
    m_bh = _metrics(r_bh.iloc[base[2]:])
    yr_bh = _yearly(r_bh.iloc[base[2]:])

    L = []
    L.append("# 调仓时点敏感性：周几收盘调仓 × 生效时滞")
    L.append("")
    L.append(f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
             "筛选/信号/signal weighting 与 `_weekly_top5.md` 完全一致，只改调仓日与生效时滞。")
    L.append("> **主口径**：周五收盘信号 → 下一交易日（周一）收益计入 = 周五·次日生效。")
    L.append("> **用户口径**：周五收盘选标的 → 按周一收盘净值调仓 → 周二起才有收益 = 周五·隔日生效；"
             "周一继续持有上一期仓位（权重连续、不断仓）。")
    L.append("> ⚠ 含前视偏差（策略与标的池由全样本定稿）；本表只比较时点差异，不代表样本外表现。模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append("1. **调仓日**：每周 weekday ≤ 目标日的最后一根交易日（周五 = 每周最后一根，与主报告一致）；"
             "休市周自动取该周更早的交易日。")
    L.append(f"2. **持仓**：每周末取总仓位前 {TOP_N}，每只按 {100.0/TOP_N:.0f}%×总仓位持有，"
             "其余按 1.40% 货基计息；信号日 i 的仓位从 i+lag 起生效，到下个调仓日的 i+lag 为止。")
    L.append(f"3. **区间**：共同日历预热 {WARMUP} 根后，各配置起点略有差异"
             f"（{str(base[2] and idx[base[2]])[:10]} 起），均截至 {str(idx[-1])[:10]}。")
    L.append("")
    L.append("## 一、全时点对比（信号加权口径）")
    L.append("")
    L.append("| 调仓日 | 生效 | 累计 | 年化 | 波动 | 夏普 | MDD | Calmar | 相对主口径年化差 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for wd, wd_name in DAYS:
        for lag, lag_name in LAGS:
            m = results[(wd, lag)][0]
            delta_pp = (m["ann"] - base[0]["ann"]) * 100.0
            mark = "（主口径）" if (wd, lag) == (5, 1) else ("（用户口径）" if (wd, lag) == (5, 2) else "")
            L.append("| " + " | ".join([wd_name + mark, lag_name, _pct(m["total"]),
                      _pct(m["ann"]), _pct(m["vol"]), _num(m["sharpe"]),
                      _pct(m["mdd"]), _num(m["calmar"]), f"{delta_pp:+.1f}pp"]) + " |")
    L.append("")
    L.append(f"| 基准（全部标的等权恒持） | — | {_pct(m_bh['total'])} | {_pct(m_bh['ann'])} | "
             f"{_pct(m_bh['vol'])} | {_num(m_bh['sharpe'])} | {_pct(m_bh['mdd'])} | "
             f"{_num(m_bh['calmar'])} | — |")
    L.append("")
    L.append("## 二、关键问题解答")
    L.append("")
    L.append("- **周五→周四（同为次日生效）**：年化 "
             f"{_pct(base[0]['ann'])} → {_pct(results[(4, 1)][0]['ann'])}，"
             f"夏普 {_num(base[0]['sharpe'])} → {_num(results[(4, 1)][0]['sharpe'])}，"
             f"MDD {_pct(base[0]['mdd'])} → {_pct(results[(4, 1)][0]['mdd'])}。")
    L.append("- **周五·次日 → 周五·隔日（用户口径）**：年化 "
             f"{_pct(base[0]['ann'])} → {_pct(results[(5, 2)][0]['ann'])}，"
             f"夏普 {_num(base[0]['sharpe'])} → {_num(results[(5, 2)][0]['sharpe'])}，"
             f"MDD {_pct(base[0]['mdd'])} → {_pct(results[(5, 2)][0]['mdd'])}。")
    all_ann = [results[k][0]["ann"] for k in results]
    L.append(f"- **十个时点的年化区间**：{_pct(min(all_ann))} ~ {_pct(max(all_ann))}，"
             f"极差 {_pct(max(all_ann) - min(all_ann))}；"
             f"夏普区间 {_num(min(results[k][0]['sharpe'] for k in results))} ~ "
             f"{_num(max(results[k][0]['sharpe'] for k in results))}。")
    L.append("")
    L.append("## 三、分年收益（主口径 vs 用户口径 vs 周四·次日）")
    L.append("")
    yr_a = _yearly(base[3])
    yr_b = _yearly(results[(5, 2)][3])
    yr_c = _yearly(results[(4, 1)][3])
    L.append("| 年份 | 周五·次日（主） | 周五·隔日（用户） | 周四·次日 | 基准 |")
    L.append("|---|---|---|---|---|")
    for y in sorted(yr_bh):
        L.append("| " + " | ".join([str(y), _pct(yr_a[y]), _pct(yr_b[y]),
                  _pct(yr_c[y]), _pct(yr_bh[y])]) + " |")
    L.append("")
    L.append("> 7 日锁仓 + 10pp 幅度阈值 + 空仓 1.40% 货基；T 日收盘决策→次日收益（隔日口径为 T+2 收益）；"
             "模拟结果，非投资建议。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    m2 = results[(5, 2)][0]
    m4 = results[(4, 1)][0]
    print(f"[weekly_timing] 主 周五·次日 {_pct(base[0]['ann'])}/{_num(base[0]['sharpe'])} | "
          f"周五·隔日 {_pct(m2['ann'])}/{_num(m2['sharpe'])} | "
          f"周四·次日 {_pct(m4['ann'])}/{_num(m4['sharpe'])} → {OUT_MD}")


if __name__ == "__main__":
    main()
