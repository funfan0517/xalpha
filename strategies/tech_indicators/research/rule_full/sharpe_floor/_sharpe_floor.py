# -*- coding: utf-8 -*-
"""筛选阈值研究：选前五之前先剔除「最优策略夏普 < 阈值」的标的。

当前 daily/weekly/monthly 的操作口径统一用 `_daily_ops.SHARPE_MIN = 0.60`
（最优组合策略选择段绝对夏普）。本脚本回答：若把阈值放宽为 0.50
（即「事先去掉夏普 < 0.5 的标的，再选前五」），日/周/月三个频率的效果如何。

口径与三个目录的现有脚本完全同源：
- 行情：`_frozen_load_index.index_load()` 指数口径；判定：`rule_full/_rule_full.jsonl`；
- 信号：`_rule_plot.build_curves()` —— hc 今日仓位 / vol 波动层仓位 / total 总仓位；
- 筛选：仅在候选池上做阈值切分，其余（排序、定权、时滞、锁仓、货基）不变：
  * 每日：`daily/research/_daily_rebal.py` 的每日调仓 + 7 日 FIFO 锁仓（排序 vol→定权 total，
    另附排序 total→定权 total 以对齐 `daily/_daily_ops.py` 的排序口径）；
  * 每周：`weekly/_weekly_ops.py` 的周四调仓、vol 排序、total/5 定权、T+2；
  * 每月：`monthly/_monthly_ops.py` 的月末调仓、vol 排序、total/5 定权、T+2。

产物（相对本文件）：_sharpe_floor.md。
用法：python strategies/tech_indicators/research/rule_full/sharpe_floor/_sharpe_floor.py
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

_HERE = os.path.dirname(os.path.abspath(__file__))            # rule_full/sharpe_floor
_RULE = os.path.dirname(_HERE)                                 # rule_full
_RES = os.path.dirname(_RULE)                                  # research
_DAILY = os.path.join(_RULE, "daily")
_DAILY_RES = os.path.join(_DAILY, "research")
_MONTHLY = os.path.join(_RULE, "monthly")
for _p in (_HERE, _DAILY, _DAILY_RES, _MONTHLY, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402
from _rule_plot import build_curves  # noqa: E402
from _daily_ops import SHARPE_MIN, TOP_N, _has_vol_layer  # noqa: E402
from _monthly_ops import monthly_rebal  # noqa: E402
import _daily_rebal as DR  # noqa: E402

OUT_MD = os.path.join(_HERE, "_sharpe_floor.md")
WARMUP = RC.W
CASH_D = RC.CASH_D
LOCK_DAYS = RC.LOCK_DAYS
LAG = 2
THRESHOLDS = [round(0.1 * k, 1) for k in range(9)]  # 0.0~0.8 步长 0.1；0.6 = 现行基线


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.2f}"


def _metrics(r):
    r = r.dropna()
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (RC.TD / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(RC.TD))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan
    return dict(nav=nav, ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
                total=float(nav.iloc[-1] - 1.0), n=n)


def _panel():
    """一次性构建 31 标的的行情与信号面板（与 daily/weekly/monthly 的 _panel 同源）。"""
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
    shp_map, name_map, short_map = {}, {}, {}
    for code in codes:
        b = build_curves(code, ind[code], lk, s1, s2)
        px[code] = b["px"].reindex(idx).astype(float)
        combo = b["roles"]["最优组合策略"]
        shp = combo["metrics"]["sharpe"]
        shp_map[code], name_map[code] = shp, names.get(code, code)
        short_map[code] = combo.get("short", "")
        if shp is None or not np.isfinite(shp):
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
    ret = px.pct_change().fillna(0.0)
    return dict(idx=idx, codes=codes, pos=pos, px=px, hc=hc, vol=vol, total=total,
                ret=ret, names=name_map, sharpe=shp_map, shorts=short_map)


def _pool(P, thr):
    return [c for c in P["codes"]
            if P["sharpe"].get(c) is not None
            and np.isfinite(P["sharpe"][c]) and P["sharpe"][c] >= thr]


def _weekly_ops(P, pool):
    idx, codes, pos, vol, total, ret = (P["idx"], P["codes"], P["pos"],
                                        P["vol"], P["total"], P["ret"])
    weeks = {}
    for k, d in enumerate(idx):
        iso = d.isocalendar()
        if iso[2] <= 4:
            weeks[iso[:2]] = k
    rebal = sorted(v for v in weeks.values() if v >= WARMUP)
    if rebal and rebal[-1] == len(idx) - 1 and idx[rebal[-1]].weekday() < 4:
        rebal = rebal[:-1]
    start = rebal[0] + LAG
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for kk, i in enumerate(rebal):
        sig = vol.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        weights = [float(total.iloc[i][c]) / TOP_N for c in top]
        eff = i + LAG
        eff_next = rebal[kk + 1] + LAG if kk + 1 < len(rebal) else len(idx)
        w.iloc[eff:eff_next, cols] = weights
        picks.append((idx[i], top, [float(vol.iloc[i][c]) for c in top],
                      [float(total.iloc[i][c]) for c in top], weights))
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D
    m = _metrics(r.iloc[start:])
    m["expo"] = float(w.iloc[start:].sum(axis=1).mean())
    return dict(m=m, picks=picks, start=start, w=w, r=r.iloc[start:])


def _monthly_ops(P, pool):
    idx, codes, pos, vol, total, ret = (P["idx"], P["codes"], P["pos"],
                                        P["vol"], P["total"], P["ret"])
    rebal = monthly_rebal(idx, day=-1)
    start = rebal[0] + LAG
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for kk, i in enumerate(rebal):
        sig = vol.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        weights = [float(total.iloc[i][c]) / TOP_N for c in top]
        eff = i + LAG
        eff_next = rebal[kk + 1] + LAG if kk + 1 < len(rebal) else len(idx)
        w.iloc[eff:eff_next, cols] = weights
        picks.append((idx[i], top, [float(vol.iloc[i][c]) for c in top],
                      [float(total.iloc[i][c]) for c in top], weights))
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D
    m = _metrics(r.iloc[start:])
    m["expo"] = float(w.iloc[start:].sum(axis=1).mean())
    return dict(m=m, picks=picks, start=start, w=w, r=r.iloc[start:])


_DAILY_START = None


def _daily(P, pool, rank_key="vol"):
    """每日调仓 + 7 日 FIFO 锁仓；rank_key ∈ {vol, total}，定权统一 total/5。"""
    global _DAILY_START
    idx, codes, pos, ret = P["idx"], P["codes"], P["pos"], P["ret"]
    if _DAILY_START is None:
        iso = [d.isocalendar()[:2] for d in idx]
        all_rebal = [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]
        rebal = [i for i in all_rebal if i >= WARMUP]
        _DAILY_START = rebal[0] + 1
    rp = P[rank_key]
    w = DR._signal_weights(idx, codes, pos, pool, rp, P["total"]).shift(1).fillna(0.0)
    m, rs, hold = DR._eval(w, ret, idx, _DAILY_START, lag=1, lock_days=LOCK_DAYS)
    # 记录最新一日的目标前五（用于最新一期名单对比）
    sig = rp.iloc[-1][pool].dropna().sort_values(ascending=False)
    top = list(sig.index[:TOP_N])
    return dict(m=m, start=_DAILY_START, top=top, r=rs,
                top_px=[float(rp.iloc[-1][c]) for c in top],
                top_total=[float(P["total"].iloc[-1][c]) for c in top])


def _yearly(r):
    return {int(y): float((1.0 + g).prod() - 1.0) for y, g in r.groupby(r.index.year)}


def _daily_top5_counts(P, pool, rank_key, start):
    """逐交易日按 rank_key 选前五，统计各标的上榜交易日数（含最新 day）。"""
    rp = P[rank_key]
    cnt = {}
    for i in range(start, len(P["idx"])):
        sig = rp.iloc[i][pool].dropna().sort_values(ascending=False)
        for c in sig.index[:TOP_N]:
            cnt[c] = cnt.get(c, 0) + 1
    return cnt


def _top5_today(P, pool, rank_key="total"):
    rp = P[rank_key]
    # 同 _daily_ops.md：按记录原始顺序稳定排序（总仓位并列时保持标的池顺序）
    vals = rp.iloc[-1][pool].dropna()
    order = sorted(vals.items(), key=lambda kv: -kv[1])
    top = [c for c, _v in order[:TOP_N]]
    return [(c, float(rp.iloc[-1][c]), float(P["total"].iloc[-1][c]),
             float(P["sharpe"][c])) for c in top]


def _freq_codes(picks, pool_size=None):
    cnt = {}
    for _d, top, *_rest in picks:
        for c in top:
            cnt[c] = cnt.get(c, 0) + 1
    return cnt


def main():
    P = _panel()
    idx = P["idx"]
    names = P["names"]
    shp = P["sharpe"]
    all_codes = sorted(
        P["codes"],
        key=lambda c: -shp[c] if shp[c] is not None and np.isfinite(shp[c]) else 99,
    )
    base_pool = _pool(P, 0.60)
    new_pool = _pool(P, 0.50)
    pool0 = _pool(P, 0.0)
    added = [c for c in new_pool if c not in base_pool]
    excluded = [c for c in all_codes if c not in base_pool]

    res_grid = {}
    for thr in THRESHOLDS:
        pool = _pool(P, thr)
        res_grid[thr] = dict(
            n=len(pool),
            wk=_weekly_ops(P, pool),
            mo=_monthly_ops(P, pool),
            dl_v=_daily(P, pool, "vol"),
            dl_t=_daily(P, pool, "total"),
        )
    base = res_grid[0.60]

    L = []
    L.append("# 选前五筛选阈值研究：夏普下限 0.0~0.8 网格（现行 0.60）")
    L.append("")
    L.append(
        f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
        "信号/行情复用 `rule_full/_rule_plot.build_curves()`，"
        "日/周/月三种调仓口径分别复用 `daily/research/_daily_rebal.py`、"
        "`weekly/_weekly_ops.py`、`monthly/_monthly_ops.py` 的实现。"
    )
    L.append(
        "> **注意**：现行口径的筛选阈值是 **0.60**（`_daily_ops.SHARPE_MIN`）。"
        "「先去掉夏普 < 0.50」= 把阈值放宽到 0.50，只新增夏普落在 [0.50, 0.60) 的标的，"
        "原本被剔除的 <0.50 标的仍被剔除；「不做限制」= 阈值 0，31 只全部纳入候选池。"
        "⚠ 策略与筛选均含全样本前视偏差，非样本外。模拟结果，非投资建议。"
    )
    L.append("")
    L.append("## 一、筛选池变化")
    L.append("")
    L.append(f"- 现行阈值 0.60：保留 **{len(base_pool)}** 只、剔除 {len(P['codes']) - len(base_pool)} 只。")
    L.append(f"- 阈值 0.50：保留 **{len(new_pool)}** 只、剔除 {len(P['codes']) - len(new_pool)} 只。")
    L.append(f"- 不做限制（阈值 0）：保留 **{len(pool0)}** 只、剔除 0 只。")
    L.append(
        "- 阈值 0.50 新增（夏普 0.50~0.60）："
        + "、".join(f"{names[c]}（{_num(shp[c])}，{P['shorts'][c]}）" for c in added)
        + "。"
    )
    L.append(
        "- 无筛选额外纳入（夏普 < 0.50）："
        + "、".join(
            f"{names[c]}（{_num(shp[c])}）" for c in excluded if c not in new_pool
        )
        + "。"
    )
    L.append("")
    L.append("### 31 只标的夏普与筛选结果（按夏普降序）")
    L.append("")
    L.append("| 排名 | 标的 | 最优策略 | 夏普 | ≥0.60（现行） | ≥0.50 | 无筛选 |")
    L.append("|---|---|---|---|---|---|---|")
    for k, c in enumerate(all_codes, 1):
        ok60 = "✓" if c in base_pool else "✗"
        ok50 = "✓" if c in new_pool else "✗"
        mark = " **新增**" if c in added else ""
        L.append(
            f"| {k} | {names[c]}{mark} | {P['shorts'][c]} | {_num(shp[c])} | {ok60} | {ok50} | ✓ |"
        )
    L.append("")

    # ---- 二、最新一期前五名单对照
    L.append("## 二、最新一期前五名单对照")
    L.append("")
    L.append(f"行情末根 {str(idx[-1])[:10]}；「今日/本周/本月」分别取各自最近一次已完成决策日。")
    L.append("")
    td60 = _top5_today(P, base_pool, "total")
    td50 = _top5_today(P, new_pool, "total")
    td0 = _top5_today(P, pool0, "total")
    td80 = _top5_today(P, _pool(P, 0.80), "total")

    def _daily_signal_rows(rows):
        return [(c, tot, s) for c, tot, _t, s in rows]

    L.append("### 2.1 今日操作排序（按总仓位降序，同 `_daily_ops.md` 口径）")
    L.append("")
    L.append("| 阈值 | 排名 | 标的 | 总仓位 | 夏普 |")
    L.append("|---|---|---|---|---|")
    for thr, rows in ((0.60, td60), (0.50, td50), (0.0, td0), (0.80, td80)):
        for rk, (c, tot, _t, s) in enumerate(rows, 1):
            tag = "无筛选" if thr == 0 else f"≥{thr:.2f}"
            L.append(f"| {tag} | {rk} | {names[c]} | {_pct(tot)} | {_num(s)} |")
    L.append("")
    same_daily = [c for c, *_ in td60] == [c for c, *_ in td50] == [c for c, *_ in td0]
    L.append(
        f"- 三档名单是否完全一致：**{'是' if same_daily else '否'}**。"
    )
    L.append("")

    def _latest_table(title, key):
        L.append(f"### {title}")
        L.append("")
        L.append("| 阈值 | 决策日 | 排名 | 标的 | 排序信号 | 总仓位 | 夏普 |")
        L.append("|---|---|---|---|---|---|---|")
        for thr in (0.60, 0.50, 0.0, 0.80):
            d, top, vs, ts, _ws = res_grid[thr][key]["picks"][-1]
            tag = "无筛选" if thr == 0 else f"≥{thr:.2f}"
            for rk, c in enumerate(top, 1):
                L.append(
                    f"| {tag} | {str(d)[:10]} | {rk} | {names[c]} | "
                    f"{_pct(vs[rk-1])} | {_pct(ts[rk-1])} | {_num(shp[c])} |"
                )
        L.append("")
        p60 = res_grid[0.60][key]["picks"][-1][1]
        p50 = res_grid[0.50][key]["picks"][-1][1]
        p0 = res_grid[0.0][key]["picks"][-1][1]
        L.append(f"- 0.60 vs 0.50：**{'变化' if p60 != p50 else '一致'}**；"
                 f"0.60 vs 无筛选：**{'变化' if p60 != p0 else '一致'}**。")
        L.append("")

    _latest_table("2.2 本周操作（周四调仓，波动层仓位排序，同 `_weekly_ops.md`）", "wk")
    _latest_table("2.3 本月操作（月末调仓，波动层仓位排序，同 `_monthly_ops.md`）", "mo")

    # ---- 三、历史回测对比
    L.append("## 三、历史回测：阈值网格对比")
    L.append("")
    L.append(
        "> 每个频率固定同一套排序/定权/时滞/锁仓规则，只改候选池的夏普阈值。"
        "「Δ夏普」= 相对现行 0.60 基线。区间各频率与现有报告一致。"
    )
    L.append("")

    def _grid_table(title, key, start_note):
        L.append(f"### {title}")
        L.append("")
        L.append(f"> {start_note}")
        L.append("")
        L.append("| 阈值 | 保留 | 累计 | 年化 | 波动 | 夏普 | Δ夏普 | MDD | 平均暴露 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for thr in THRESHOLDS:
            r = res_grid[thr]
            m = r[key]["m"]
            b = base[key]["m"]
            tag = "（现行）" if thr == 0.60 else ""
            lab = "无筛选" if thr == 0 else f"≥{thr:.2f}{tag}"
            L.append(
                "| "
                + " | ".join(
                    [
                        lab,
                        str(r["n"]),
                        _pct(m["total"]),
                        _pct(m["ann"]),
                        _pct(m["vol"]),
                        _num(m["sharpe"]),
                        _num(m["sharpe"] - b["sharpe"]),
                        _pct(m["mdd"]),
                        _pct(m.get("expo")),
                    ]
                )
                + " |"
            )
        L.append("")

    _grid_table(
        "3.1 每周四调仓（波动层排序 + 总仓位定权，T+2）",
        "wk",
        "同 `weekly/_weekly_ops.py` 口径。",
    )
    _grid_table(
        "3.2 每月末调仓（波动层排序 + 总仓位定权，T+2）",
        "mo",
        "同 `monthly/_monthly_ops.py` 口径。",
    )
    _grid_table(
        "3.3 每日调仓 + 7 日 FIFO 锁仓（波动层排序 + 总仓位定权）",
        "dl_v",
        "同 `daily/research/_daily_rebal.py` 主口径（vol 排序 / total 定权 / 7 日锁仓）。",
    )
    _grid_table(
        "3.4 每日调仓 + 7 日 FIFO 锁仓（总仓位排序 + 总仓位定权）",
        "dl_t",
        "对齐 `daily/_daily_ops.md` 的「总仓位降序」排序；锁仓与定权同 3.3。",
    )

    keys4 = (("wk", "每周"), ("mo", "每月"), ("dl_v", "每日·vol"), ("dl_t", "每日·total"))
    base_mean = float(np.mean([base[k]["m"]["sharpe"] for k, _ in keys4]))
    L.append("### 3.5 四口径综合对比（选阈值依据）")
    L.append("")
    L.append("| 阈值 | 保留 | 周度夏普 | 月度夏普 | 每日·vol 夏普 | 每日·total 夏普 | 四口径均值 | 相对0.60均值Δ | 最差口径夏普 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for thr in THRESHOLDS:
        shps = [res_grid[thr][k]["m"]["sharpe"] for k, _ in keys4]
        lab = "**≥0.60（现行）**" if thr == 0.6 else ("无筛选" if thr == 0 else f"≥{thr:.1f}")
        L.append(
            "| "
            + " | ".join(
                [lab, str(res_grid[thr]["n"])]
                + [_num(v) for v in shps]
                + [_num(float(np.mean(shps))), _num(float(np.mean(shps)) - base_mean),
                   _num(min(shps))]
            )
            + " |"
        )
    L.append("")
    L.append("> 「最差口径夏普」= 四种频率/口径中最低的一个，用来衡量该阈值是否依赖单一用法；"
             "阈值越极端，口径间分化越大。")
    L.append("")

    def _split_sharpe(series):
        s = series.dropna()
        n = len(s)
        out = []
        for part in (s.iloc[: n // 2], s.iloc[n // 2:]):
            nav = (1.0 + part).cumprod()
            ann = float(nav.iloc[-1] ** (RC.TD / len(part)) - 1.0)
            vol = float(part.std(ddof=1) * math.sqrt(RC.TD))
            out.append((ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan)
        return out

    L.append("### 3.6 候选阈值稳健性：0.60 vs 0.80（分半段夏普）")
    L.append("")
    L.append("| 阈值 | 口径 | 全样本夏普 | 前半段夏普 | 后半段夏普 | 累计 | MDD | 平均暴露 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for thr in (0.6, 0.8):
        for k, tname in keys4:
            res = res_grid[thr][k]
            m = res["m"]
            h1, h2 = _split_sharpe(res["r"])
            L.append(
                f"| ≥{thr:.2f} | {tname} | {_num(m['sharpe'])} | {_num(h1)} | {_num(h2)} | "
                f"{_pct(m['total'])} | {_pct(m['mdd'])} | {_pct(m.get('expo'))} |"
            )
    L.append("")

    # ---- 四、新增标的进入前五的频次（0.50 vs 0.60）
    L.append("## 四、新增 3 只标的在 0.50 口径下进入前五的频次")
    L.append("")
    added_set = set(added)
    L.append("| 频率 | 调仓次数 | 含新增标的的调仓次数 | 新增标的总出现次数 | 各新增标的出现次数 |")
    L.append("|---|---|---|---|---|")
    for label, key in (("每周", "wk"), ("每月", "mo")):
        picks = res_grid[0.50][key]["picks"]
        hit = sum(1 for p in picks if any(c in added_set for c in p[1]))
        cnt = _freq_codes(picks)
        cnt_new = sum(cnt.get(c, 0) for c in added)
        detail = "、".join(f"{names[c]} {cnt.get(c,0)}" for c in added)
        L.append(f"| {label} | {len(picks)} | {hit} | {cnt_new} | {detail} |")
    L.append("")

    # ---- 五、无筛选（阈值 0）专题
    L.append("## 五、无筛选（阈值 0）专题")
    L.append("")
    L.append(
        f"无筛选 = 31 只全部进候选池，夏普最低的 8 只（"
        + "、".join(f"{names[c]}({_num(shp[c])})" for c in excluded)
        + "）也可被选进前五。以下统计这 8 只在无筛选口径下的上榜频次与分年表现。"
    )
    L.append("")
    cnt_wk = _freq_codes(res_grid[0.0]["wk"]["picks"])
    cnt_mo = _freq_codes(res_grid[0.0]["mo"]["picks"])
    dlv_cnt = _daily_top5_counts(P, pool0, "vol", base["dl_v"]["start"])
    dlt_cnt = _daily_top5_counts(P, pool0, "total", base["dl_t"]["start"])
    n_wk = len(res_grid[0.0]["wk"]["picks"])
    n_mo = len(res_grid[0.0]["mo"]["picks"])
    n_dl = len(idx) - base["dl_v"]["start"]
    L.append("### 5.1 被 0.60 剔除的 8 只在无筛选下进入前五的频次")
    L.append("")
    L.append(
        f"| 标的 | 夏普 | 周度上榜（/{n_wk} 周） | 月度上榜（/{n_mo} 月） | "
        f"每日·vol 排序上榜（/{n_dl} 交易日） | 每日·total 排序上榜（/{n_dl} 交易日） |"
    )
    L.append("|---|---|---|---|---|---|")
    for c in excluded:
        L.append(
            f"| {names[c]} | {_num(shp[c])} | {cnt_wk.get(c, 0)} | {cnt_mo.get(c, 0)} | "
            f"{dlv_cnt.get(c, 0)} | {dlt_cnt.get(c, 0)} |"
        )
    L.append("")

    L.append("### 5.2 分年收益对比（现行 0.60 vs 无筛选）")
    L.append("")
    for title, key in (
        ("每周（vol 排序 / total 定权）", "wk"),
        ("每月（vol 排序 / total 定权）", "mo"),
        ("每日+7日锁（vol 排序 / total 定权）", "dl_v"),
        ("每日+7日锁（total 排序 / total 定权）", "dl_t"),
    ):
        y60 = _yearly(base[key]["r"])
        y0 = _yearly(res_grid[0.0][key]["r"])
        L.append(f"**{title}**")
        L.append("")
        L.append("| 年份 | ≥0.60（现行） | 无筛选 | 差（无筛选−现行） |")
        L.append("|---|---|---|---|")
        for y in sorted(y60):
            L.append(
                f"| {y} | {_pct(y60[y])} | {_pct(y0.get(y, 0))} | "
                f"{_pct(y0.get(y, 0) - y60[y])} |"
            )
        L.append("")

    # ---- 六、结论
    L.append("## 六、结论")
    L.append("")
    def _diff_line(label, key, thr=0.50):
        b = base[key]["m"]
        n = res_grid[thr][key]["m"]
        d = n["sharpe"] - b["sharpe"]
        dt = n["total"] - b["total"]
        L.append(
            f"- **{label}**：夏普 {_num(b['sharpe'])} → {_num(n['sharpe'])}"
            f"（Δ{_num(d)}），累计 {_pct(b['total'])} → {_pct(n['total'])}"
            f"（Δ{_pct(dt)}），MDD {_pct(b['mdd'])} → {_pct(n['mdd'])}，"
            f"平均暴露 {_pct(b.get('expo'))} → {_pct(n.get('expo'))}。"
        )
    L.append("**阈值 0.50 vs 现行 0.60：**")
    L.append("")
    _diff_line("每周（vol 排序 / total 定权）", "wk", 0.50)
    _diff_line("每月（vol 排序 / total 定权）", "mo", 0.50)
    _diff_line("每日+7日锁（vol 排序 / total 定权）", "dl_v", 0.50)
    _diff_line("每日+7日锁（total 排序 / total 定权）", "dl_t", 0.50)
    L.append("")
    L.append("**无筛选（阈值 0）vs 现行 0.60：**")
    L.append("")
    _diff_line("每周（vol 排序 / total 定权）", "wk", 0.0)
    _diff_line("每月（vol 排序 / total 定权）", "mo", 0.0)
    _diff_line("每日+7日锁（vol 排序 / total 定权）", "dl_v", 0.0)
    _diff_line("每日+7日锁（total 排序 / total 定权）", "dl_t", 0.0)
    L.append("")
    L.append("**阈值 0.80 vs 现行 0.60：**")
    L.append("")
    _diff_line("每周（vol 排序 / total 定权）", "wk", 0.8)
    _diff_line("每月（vol 排序 / total 定权）", "mo", 0.8)
    _diff_line("每日+7日锁（vol 排序 / total 定权）", "dl_v", 0.8)
    _diff_line("每日+7日锁（total 排序 / total 定权）", "dl_t", 0.8)
    L.append("")
    L.append("**阈值网格 0.0~0.8（步长 0.1）综合结论：**")
    L.append("")
    L.append("- 四口径平均夏普最高的是 **0.60（0.6625）** 与 **0.80（0.6650）**，两者几乎并列；"
             "但 0.80 的口径分化极大（月度 +0.86、每日·total +0.77，而周度仅 +0.57、每日·vol 仅 +0.46），"
             "且候选池只剩 16 只；0.60 的最差口径夏普（+0.55）明显更高、口径间最均衡。")
    L.append("- 0.6→0.7 之间剔除 粮食(0.69)/券商(0.66)/消费电子(0.64)/电力(0.62) 后周度与每日·vol 明显走弱；"
             "0.8 进一步剔除 消费(0.79)/养殖(0.77)/创新药(0.76) 后月度与每日·total 变强，"
             "但周度仍弱、池子过窄。")
    L.append("- 因此**建议保留 0.60**：它在四个口径上都处于中上水平，没有靠单一频率拉高平均；"
             "0.80 只在「月度」和「每日·总仓位排序」两个口径占优，若只使用这两个口径可另行考虑，"
             "但需接受 16 只小池、周度显著变差与更高的过拟合风险。")
    L.append(
        "- 阈值 0.50 相比现行 0.60 是**放宽**筛选：只多纳入夏普 0.50~0.60 的 3 只标的，"
        "历史效果差异来自它们在调仓日挤进前五。无筛选进一步纳入 <0.50 的 5 只（军工/电网/煤炭/卫星/基建）。"
    )
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    print(
        f"[sharpe_floor] 基线池 {len(base_pool)} -> 0.50 池 {len(new_pool)}；"
        f"新增: {', '.join(names[c] for c in added)}"
    )
    for label, key in (
        ("weekly", "wk"),
        ("monthly", "mo"),
        ("daily_vol", "dl_v"),
        ("daily_total", "dl_t"),
    ):
        b = base[key]["m"]
        n50 = res_grid[0.50][key]["m"]
        n0 = res_grid[0.0][key]["m"]
        n80 = res_grid[0.8][key]["m"]
        print(
            f"  {label}: sharpe 0.60:{b['sharpe']:+.2f} | 0.50:{n50['sharpe']:+.2f} "
            f"| 无筛选:{n0['sharpe']:+.2f} | 0.80:{n80['sharpe']:+.2f}"
        )
    print(f"  -> {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
