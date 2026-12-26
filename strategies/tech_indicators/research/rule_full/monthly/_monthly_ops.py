# -*- coding: utf-8 -*-
"""每月操作清单：按「波动层仓位」降序选前五，按「总仓位」定权（20%×总仓位）。

即周频 `_weekly_ops.py` 的月频版本，调仓日定为**每月最后一个交易日收盘**
（末月若距自然月末超过 5 个自然日则视为尚未到月末，剔除，不把月中当月末），
成交时滞与 `_weekly_ops.py` 一致：**T 日收盘决策 → T+1 净值成交 → T+2 起算收益**：
- 选股排序依据 = 波动层仓位（波动层叠加基准逐日仓位，逐标 TV）；
- 权重依据 = 总仓位（含层策略直接取今日仓位、否则 今日仓位 × 波动层）；
- 每月最后一个交易日收盘决策，前五各按 20% × 总仓位持有至下个调仓决策的 T+2
  （中间不断仓），其余按 1.40% 货基计息；总仓位为 0 的标的当月实际不买入（留现金）。

口径与 `rule_full/daily/_daily_ops.py`、`rule_full/weekly/_weekly_ops.py` 完全同源
（夏普≥0.60 筛选、共同日历、T+2 收益、指数口径行情）。⚠ 含前视偏差（策略由全样本定稿），非样本外。

产物（相对本文件）：_monthly_ops.md。
用法：python strategies/tech_indicators/research/rule_full/monthly/_monthly_ops.py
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

_HERE = os.path.dirname(os.path.abspath(__file__))            # rule_full/monthly
_RULE = os.path.dirname(_HERE)                                  # rule_full
_RES = os.path.dirname(_RULE)                                   # research
_DAILY = os.path.join(_RULE, "daily")                           # rule_full/daily
for _p in (_HERE, _DAILY, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import build_curves  # noqa: E402
from _daily_ops import SHARPE_MIN, TOP_N, _has_vol_layer  # noqa: E402

OUT_MD = os.path.join(_HERE, "_monthly_ops.md")
WARMUP = RC.W
CASH_D = RC.CASH_D
LOCK_DAYS = RC.LOCK_DAYS  # 7 自然日（仓库唯一实现，供频率对照研究复用）
LAG = 2       # T 日收盘决策 → T+1 净值成交 → T+2 起算收益（同 _weekly_ops.py）
MONTH_END_TOL = 5  # 末月最后一根距自然月末 ≤ 5 自然日才视作已完成的月末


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


def _month_complete(y, m, last_ts):
    """末根是否可视为该月已收盘的最后一根交易日（距自然月末 ≤ MONTH_END_TOL 天）。"""
    month_end = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
    return (month_end - last_ts).days <= MONTH_END_TOL


def monthly_rebal(idx, warmup=WARMUP, day=-1):
    """月频调仓点（预热后的决策下标）。

    day=-1：每月最后一个交易日（月末）；末月若尚未到月末（距自然月末 > 5 天）则剔除。
    day=n>0：每月第 n 根交易日（不足 n 根且该月未结束则剔除）；用于月内时点敏感性。
    """
    months = {}
    for k, d in enumerate(idx):
        months.setdefault((d.year, d.month), []).append(k)
    out = []
    for (y, m), ks in sorted(months.items()):
        last_ts = idx[ks[-1]]
        complete = _month_complete(y, m, last_ts)
        if day < 0:
            if not complete:
                continue
            i = ks[day]
        else:
            if len(ks) < day and not complete:
                continue
            i = ks[min(day - 1, len(ks) - 1)]
        if i >= warmup:
            out.append(i)
    return sorted(out)


def _panel():
    """构建月频研究共用的信号面板。

    返回 (idx, codes, pos, pool, hc, vol, total, ret, name_map)：
    hc=今日仓位（不含波动层）、vol=波动层仓位、total=总仓位（含层直接取今日、否则 今日×波动层）。
    """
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
    hc = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    vol = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    total = pd.DataFrame(index=idx, columns=codes, dtype="float64")
    shp_map, name_map = {}, {}
    for code in codes:
        b = build_curves(code, ind[code], lk, s1, s2)
        px[code] = b["px"].reindex(idx).astype(float)
        combo = b["roles"]["最优组合策略"]
        shp = combo["metrics"]["sharpe"]
        shp_map[code], name_map[code] = shp, names.get(code, code)
        if shp is None or not np.isfinite(shp) or shp < SHARPE_MIN:
            hc[code] = np.nan
            vol[code] = np.nan
            total[code] = np.nan
            continue
        inherited = combo.get("inherited", False)
        has_layer, _ = _has_vol_layer(
            combo.get("short", ""), inherited,
            None if inherited else adopt.get(code), code)
        h = combo["h"].reindex(idx).fillna(0.0).clip(0, 1)
        hv = b["roles"]["波动层策略"]["h"].reindex(idx).fillna(0.0).clip(0, 1)
        hc[code] = h
        vol[code] = hv
        total[code] = h if has_layer else h * hv
    pool = [c for c in codes
            if shp_map[c] is not None and np.isfinite(shp_map[c])
            and shp_map[c] >= SHARPE_MIN]
    ret = px.pct_change().fillna(0.0)
    return idx, codes, pos, pool, hc, vol, total, ret, name_map


def main():
    idx, codes, pos, pool, hc, vol, total, ret, names = _panel()
    rebal = monthly_rebal(idx, day=-1)
    start = rebal[0] + LAG

    # 每月操作：vol 排序选前五、total/5 定权；T 日决策 → T+2 生效，中间持有上一期仓位（不断仓）
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    ops = []  # (决策日, 生效日, [(code, vol_sig, total_sig, weight)], buy_sum, cash)
    for kk, i in enumerate(rebal):
        sig = vol.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        weights = [float(total.iloc[i][c]) / TOP_N for c in top]
        eff = i + LAG
        eff_next = rebal[kk + 1] + LAG if kk + 1 < len(rebal) else len(idx)
        w.iloc[eff:eff_next, cols] = weights
        rows = [(c, float(vol.iloc[i][c]), float(total.iloc[i][c]), wt)
                for c, wt in zip(top, weights)]
        buy_sum = sum(weights)
        ops.append((idx[i], idx[min(eff, len(idx) - 1)], rows, buy_sum, 1.0 - buy_sum))
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D
    m = _metrics(r.iloc[start:])

    nav_all = (1.0 + ret).cumprod()
    r_bh = nav_all.mean(axis=1).pct_change().fillna(0.0)
    m_bh = _metrics(r_bh.iloc[start:])

    L = []
    L.append("# 每月操作 · 波动层选前五 + 总仓位定权")
    L.append("")
    L.append(f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
             "选股排序与权重口径与 `_weekly_ops.md` 一致，调仓日定为**每月最后一个交易日收盘**"
             "（末月未到月末则沿用上月末决策），成交时滞同 `_weekly_ops.md`："
             "**T 日收盘决策 → T+1 净值成交 → T+2 起算收益**"
             f"（累计 {_pct(m['total'])}、年化 {_pct(m['ann'])}、夏普 {_num(m['sharpe'])}、MDD {_pct(m['mdd'])}）。")
    L.append("> **操作规则**：每月最后一个交易日（休市日取更早交易日）收盘，按 **波动层仓位** 降序取前 5；"
             f"每只实际买入仓位 = {100.0/TOP_N:.0f}% × 该标的 **总仓位**，其余现金按 1.40% 货基计息；"
             "T+2 起算收益、持有至下个调仓决策的 T+2（中间不断仓）。总仓位为 0 的标的当月实际不买入（留现金）。")
    L.append("> ⚠ 前视偏差：筛选与最优策略均由全样本选择段确定，历史每月操作带未来信息；"
             "本文件是「按当前规则的历史复现」，不是样本外可复制结果。模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **筛选**：最优组合策略选择段绝对夏普 ≥ {SHARPE_MIN:.2f}；"
             f"共同日历内 {len(codes)} 标的保留 {len(pool)} 只、剔除 {len(codes)-len(pool)} 只。")
    L.append("2. **波动层仓位**（排序依据）：波动层叠加基准逐日仓位（逐标 TV）。")
    L.append("3. **总仓位**（权重依据）：含层策略直接取今日仓位、否则 今日仓位 × 波动层。")
    L.append(f"4. **持仓**：每月最后一个交易日（月末未到则剔除末月）收盘按波动层仓位取前 {TOP_N}，"
             f"T 日决策→T+1 净值成交→T+2 起算收益，每只按 {100.0/TOP_N:.0f}%×总仓位持有至下个调仓决策的 T+2，"
             f"其余按 1.40% 货基计息；区间 {str(idx[start])[:10]} ~ {str(idx[-1])[:10]}"
             f"（{m['n']} 交易日、{len(ops)} 次调仓）；价格指数收益（不含分红），不含锁仓费。")
    L.append("")

    # 本月操作（最新一期，对应最近一次已完成的月末决策）
    d, d1, rows, buy_sum, cash = ops[-1]
    L.append(f"## 本月操作（{str(d)[:10]} 收盘决策 → {str(d1)[:10]} T+2 起算收益）")
    L.append("")
    L.append("| 排名 | 标的 | 波动层仓位（排序） | 总仓位（权重依据） | 实际买入仓位 |")
    L.append("|---|---|---|---|---|")
    for rk, (c, vs, ts, wt) in enumerate(rows, 1):
        note = "" if ts > 0 else "（不买入）"
        L.append(f"| {rk} | {names[c]} | {_pct(vs)} | {_pct(ts)} | {_pct(wt)}{note} |")
    L.append("")
    L.append(f"- 合计买入 **{_pct(buy_sum)}**，其余 **{_pct(cash)}** 按 1.40% 货基计息。")
    L.append("")

    # 近一年逐月操作
    recent = [o for o in ops if o[0] >= idx[-1] - pd.Timedelta(days=365)]
    L.append(f"## 逐月操作（近一年 {len(recent)} 月）")
    L.append("")
    L.append("| 决策日 | T+2 起算收益日 | 前五标的（实际买入仓位 = 20%×总仓位） | 合计买入 | 现金 |")
    L.append("|---|---|---|---|---|")
    for d, d1, rows, buy_sum, cash in recent:
        txt = "、".join(
            (f"{names[c]} {_pct(wt, 0)}" if wt > 1e-12 else f"{names[c]}(不买入)")
            for c, _vs, _ts, wt in rows)
        L.append(f"| {str(d)[:10]} | {str(d1)[:10]} | {txt} | {_pct(buy_sum)} | {_pct(cash)} |")
    L.append("")
    L.append("> 标的后数值为实际买入仓位（20%×总仓位，取整显示）；`(不买入)` 表示该标的波动层仓位虽高、"
             "但最优策略今日仓位为 0，总仓位=0，当月不买入。合计买入/现金按精确值统计，空仓部分按 1.40% 货基计息。")
    L.append("")
    L.append(f"## 表现对照（同期 {str(idx[start])[:10]} ~ {str(idx[-1])[:10]}）")
    L.append("")
    L.append("| 口径 | 累计 | 年化 | 波动 | 夏普 | MDD |")
    L.append("|---|---|---|---|---|---|")
    for label, mm in (("本操作口径（月末调仓 · 波动层选前五 + 总仓位定权）", m),
                      ("全标的等权恒持（基准）", m_bh)):
        L.append("| " + " | ".join([label, _pct(mm["total"]), _pct(mm["ann"]),
                  _pct(mm["vol"]), _num(mm["sharpe"]), _pct(mm["mdd"])]) + " |")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    print(f"[monthly_ops] {str(idx[start])[:10]}~{str(idx[-1])[:10]} · {len(ops)} 次调仓 · "
          f"累计 {_pct(m['total'])}/夏普 {_num(m['sharpe'])}/MDD {_pct(m['mdd'])} → {OUT_MD}")
    print(f"本月({str(d)[:10]}→{str(d1)[:10]})买入 {_pct(buy_sum)}："
          + "、".join(f"{names[c]} {_pct(wt)}" for c, _vs, _ts, wt in rows))
    return 0


if __name__ == "__main__":
    main()
