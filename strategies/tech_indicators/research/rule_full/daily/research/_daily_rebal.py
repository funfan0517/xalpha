# -*- coding: utf-8 -*-
"""每日调仓（+7 日 FIFO 锁仓）· 选前五信号对比，对照 weekly/research 的周调仓研究。

与 `_weekly_rank_signal.py` 同源（夏普≥0.60 筛选、共同日历、指数口径行情、
空仓 1.40% 货基、T 日收盘决策→T+1 生效），只把「每周末调仓」
改为「每个交易日调仓」，并叠加仓库唯一执行门槛 `strategies/_exec_gate.py::gate`
（7 自然日 FIFO 锁仓：加仓不受限，减仓只卖满期批次、未满期卖单顺延，正常路径零赎回费）。

- 五组口径 × 三种调仓/锁仓（每日 7 日锁、每日无锁、周度无锁）：
  ① 按今日仓位 hc 排序 / 总仓位 total 定权（同 `_weekly_rank_signal.py`）；
  ② 按波动层仓位 vol 排序 / 总仓位 total 定权（同上）；
  ③ 按总仓位 total 排序 + 定权（同上，原口径）；
  ④ 按今日仓位 hc 排序 + hc 定权（同信号定权）；
  ⑤ 按波动层仓位 vol 排序 + vol 定权（同信号定权）；
- 每日调仓：每日收盘按选股信号降序取前 5、按定权信号/5 定权，其余货基；
- 锁仓：逐标的对目标仓位序列施加 7 日 FIFO 锁仓，抑制每日换手；
- 对照：无锁仓（0 日）、锁仓天数敏感性（0/3/7/14/30 自然日）、
  时滞 lag=1/2、周调仓（周五 lag=1，同 `_weekly_rank_signal.md`）、全标的等权恒持基准。

⚠ 含前视偏差（策略与标的池由全样本定稿），本表只比较调仓频率与锁仓效应，非样本外。

产物（相对本文件）：_daily_rebal.md、_daily_rebal.png。
用法：python strategies/tech_indicators/research/rule_full/daily/research/_daily_rebal.py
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

_HERE = os.path.dirname(os.path.abspath(__file__))       # rule_full/daily/research
_DAILY = os.path.dirname(_HERE)                           # rule_full/daily
_RULE = os.path.dirname(_DAILY)                           # rule_full
_RES = os.path.dirname(_RULE)                             # research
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
import _plot_compare as PC  # noqa: E402

OUT_MD = os.path.join(_HERE, "_daily_rebal.md")
OUT_PNG = os.path.join(_HERE, "_daily_rebal.png")
WARMUP = RC.W
CASH_D = RC.CASH_D
LOCK_DAYS = RC.LOCK_DAYS   # 7 自然日（仓库唯一实现）


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _metrics(r, hold=None):
    r = r.dropna()
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (RC.TD / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(RC.TD))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan
    d = dict(nav=nav, ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
             calmar=ann / abs(mdd) if mdd < 0 else np.nan,
             total=float(nav.iloc[-1] - 1.0), n=n)
    if hold is not None:
        h = hold.reindex(r.index).fillna(0.0)
        # 年化单边换手 = 日均 Σ|Δw| × 252；调仓天数占比 = 任一标的仓位变动的交易日占比
        d["turn"] = float(h.diff().abs().sum(axis=1).mean() * RC.TD)
        d["chg_rate"] = float((h.diff().abs().sum(axis=1) > 1e-9).mean())
        d["expo"] = float(h.sum(axis=1).mean() / TOP_N)  # 平均每只标的仓位（0~1）
        d["expo_all"] = float(h.sum(axis=1).mean())      # 组合平均仓位暴露（0~1）
    return d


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


def _signal_weights(idx, codes, pos, pool, rank_panel, weight_panel):
    """每个交易日按 rank_panel 选前五、按 weight_panel/5 定权 → 逐日目标仓位矩阵。"""
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    for i in range(len(idx)):
        sig = rank_panel.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        w.iloc[i, cols] = [float(weight_panel.iloc[i][c]) / TOP_N for c in top]
    return w


def _weekly_weights(idx, codes, pos, pool, rank_panel, weight_panel):
    """每周末按 rank_panel 选前五、按 weight_panel/5 定权，持有至下周末（对照周调仓）。"""
    iso = [d.isocalendar()[:2] for d in idx]
    all_rebal = [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]
    rebal = [i for i in all_rebal if i >= WARMUP]
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    for kk, i in enumerate(rebal):
        j = rebal[kk + 1] if kk + 1 < len(rebal) else len(idx) - 1
        sig = rank_panel.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        w.iloc[i + 1:j + 1, cols] = [float(weight_panel.iloc[i][c]) / TOP_N for c in top]
    return w, rebal[0] + 1


def _apply_lock(w, idx, lock_days):
    """逐标的施加 FIFO 锁仓（复用仓库唯一实现 _exec_gate.gate）。"""
    if lock_days <= 0:
        return w.copy()
    dummy = pd.Series(0.0, index=idx)
    out = pd.DataFrame(0.0, index=idx, columns=w.columns)
    for c in w.columns:
        out[c] = RC._EX.gate(w[c], dummy, min_hold=lock_days)
    return out


def _eval(hold_target, ret, idx, start, lag=1, lock_days=0):
    """目标持仓序列（已按决策→生效对齐）→ 锁仓 → 时滞 → 收益。

    - `hold_target[t]` = 第 t 日收益对应的目标持仓（每日：T-1 决策；周度：已含 T+1 生效）；
    - 锁仓 `gate` 作用于目标持仓序列（逐标的 FIFO），再按 lag 时滞 shift(lag-1)：
      lag=1 不额外滞后（与 `_weekly_rank_signal.md` 一致），lag=2 再滞后 1 日。
    """
    hold = _apply_lock(hold_target, idx, lock_days) if lock_days > 0 else hold_target
    if lag > 1:
        hold = hold.shift(lag - 1).fillna(0.0)
    r = (hold * ret).sum(axis=1) + (1.0 - hold.sum(axis=1)) * CASH_D
    rs = r.iloc[start:]
    return _metrics(rs, hold), rs, hold


def main():
    idx, codes, pos, pool, hc, vol, total, ret, names = _panel()
    iso = [d.isocalendar()[:2] for d in idx]
    all_rebal = [i for i in range(len(idx) - 1) if iso[i] != iso[i + 1]]
    rebal = [i for i in all_rebal if i >= WARMUP]
    start = rebal[0] + 1  # 与周调仓 `_weekly_rank_signal.md` 统一起点

    # (key, 展示名, 排序信号, 定权信号, 定权标签)
    # 前 3 组定权均为 total（与 `_weekly_rank_signal.md` 同源）；后 2 组排序与定权同信号
    sigs = [
        ("hc", "按今日仓位", hc, total, "总仓位 total"),
        ("vol", "按波动层仓位", vol, total, "总仓位 total"),
        ("total", "按总仓位", total, total, "总仓位 total"),
        ("hc_hc", "按今日仓位（排序+定权）", hc, hc, "今日仓位 hc"),
        ("vol_vol", "按波动层仓位（排序+定权）", vol, vol, "波动层仓位 vol"),
    ]

    # 每日调仓：T 日收盘决策 → T+1 生效，故把决策目标仓位 shift(1) 作为「目标持仓序列」
    w_daily = {k: _signal_weights(idx, codes, pos, pool, rp, wp).shift(1).fillna(0.0)
               for k, _t, rp, wp, _wl in sigs}
    # 周调仓目标持仓序列（已含 i+1 生效，对照 `_weekly_rank_signal.md` lag=1）
    w_weekly = {k: _weekly_weights(idx, codes, pos, pool, rp, wp)[0]
                for k, _t, rp, wp, _wl in sigs}

    # 主对照：五组口径 × (日无锁 / 日7日锁 / 周无锁)
    res = {}
    for k, _t, _rp, _wp, _wl in sigs:
        res[(k, "d0")] = _eval(w_daily[k], ret, idx, start, lag=1, lock_days=0)
        res[(k, "d7")] = _eval(w_daily[k], ret, idx, start, lag=1, lock_days=LOCK_DAYS)
        res[(k, "w")] = _eval(w_weekly[k], ret, idx, start, lag=1, lock_days=0)

    # 锁仓天数敏感性（主口径：按波动层排序 / 总仓位定权）：0 / 3 / 7 / 14 / 30 自然日
    lock_grid = [0, 3, 7, 14, 30]
    res_lock = {d: _eval(w_daily["vol"], ret, idx, start, lag=1, lock_days=d)
                for d in lock_grid}
    # 时滞敏感性（主口径 vol + 7 日锁）：lag=1 / 2
    res_lag = {lg: _eval(w_daily["vol"], ret, idx, start, lag=lg, lock_days=LOCK_DAYS)
               for lg in (1, 2)}

    nav_all = (1.0 + ret).cumprod()
    r_bh = nav_all.mean(axis=1).pct_change().fillna(0.0)
    m_bh = _metrics(r_bh.iloc[start:])
    yr_bh = _yearly(r_bh.iloc[start:])

    L = []
    L.append("# 每日调仓（+7 日 FIFO 锁仓）· 选前五排序/定权对比")
    L.append("")
    L.append(f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
             "与 `_weekly_rank_signal.md` 同源（夏普≥0.60 筛选、共同日历、空仓 1.40% 货基、"
             "T 日收盘决策→T+1 生效），把「每周末调仓」改为「每个交易日调仓」，"
             "并叠加仓库唯一执行门槛 `strategies/_exec_gate.py::gate`（7 自然日 FIFO 锁仓）。"
             "在前三组「排序变、定权不变（total/5）」之外，新增两组「排序与定权同信号」口径。")
    L.append("> ⚠ 含前视偏差（策略与标的池由全样本定稿），本表只比较调仓频率与锁仓效应，非样本外表现。"
             "模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **筛选**：最优组合策略选择段绝对夏普 ≥ {SHARPE_MIN:.2f}；"
             f"共同日历内 {len(codes)} 标的保留 {len(pool)} 只、剔除 {len(codes)-len(pool)} 只。")
    L.append("2. **三种仓位信号**：今日仓位 hc（不含波动层）、波动层仓位 vol（逐标 TV）、"
             "总仓位 total（含层直接取今日、否则 今日×波动层）。")
    L.append("3. **五组排序/定权口径**：前三组只换排序信号、定权统一 total/5（今日仓位排序、"
             "波动层仓位排序、总仓位排序）；后两组排序与定权同信号（hc/hc、vol/vol，定权分别为 hc/5、vol/5）。")
    L.append("4. **每日调仓**：每日收盘按选股信号降序取前 5、每只 20%×定权信号，其余 1.40% 货基；"
             "T 日决策→T+1 生效。周调仓对照为每周最后一根交易日决策、持有至下周末（同 `_weekly_rank_signal.md`）。")
    L.append("5. **7 日 FIFO 锁仓**：逐标的对目标仓位序列施加 `gate(min_hold=7)` —— 加仓不限，"
             "减仓只卖已满 7 自然日的批次、未满期卖单顺延；正常路径零赎回费（破锁才收 1.5%）。"
             "「日无锁」即 lock_days=0（每日可自由买卖）。")
    L.append(f"6. **区间**：共同日历预热 {WARMUP} 根后，"
             f"{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}（{res[('vol', 'd7')][0]['n']} 交易日）；"
             "价格指数收益（不含分红）。换手列「年化单边换手」= 日均 Σ|Δw|×252；"
             "「调仓天数占比」= 仓位发生变动的交易日占比。")
    L.append("")
    L.append("![每日调仓+7日锁仓 vs 周调仓](./_daily_rebal.png)")
    L.append("")

    def _row(label, m, weight=None):
        cells = [label] + ([weight] if weight is not None else [])
        return "| " + " | ".join(cells + [_pct(m["total"]), _pct(m["ann"]), _pct(m["vol"]),
                        _num(m["sharpe"]), _pct(m["mdd"]), _pct(m.get("turn")),
                        _pct(m.get("chg_rate"))]) + " |"

    head = ("| 口径 | 累计 | 年化 | 波动 | 夏普 | MDD | 年化单边换手 | 调仓天数占比 |\n"
            "|---|---|---|---|---|---|---|---|")
    head_main = ("| 口径 | 定权 | 累计 | 年化 | 波动 | 夏普 | MDD | 年化单边换手 | 调仓天数占比 |\n"
                 "|---|---|---|---|---|---|---|---|---|")

    L.append("## 一、五组排序/定权 × 日调仓 / 周调仓 对照")
    L.append("")
    L.append("> 每组各列三行：每日 +7 日锁仓、每日无锁、周度无锁；"
             "「定权」列明示每只入选标的的权重分子（再 /5），其余资金 1.40% 货基。")
    L.append("")
    L.append(head_main)
    for k, title, _rp, _wp, wlabel in sigs:
        L.append(_row(f"{title}·每日·7日锁仓", res[(k, "d7")][0], wlabel))
        L.append(_row(f"{title}·每日·无锁仓", res[(k, "d0")][0], wlabel))
        L.append(_row(f"{title}·周度·无锁仓", res[(k, "w")][0], wlabel))
    L.append(_row("全标的等权恒持（基准）", m_bh, "—"))
    L.append("")

    # 关键结论
    d7_best = max(sigs, key=lambda x: res[(x[0], "d7")][0]["sharpe"])
    w_best = max(sigs, key=lambda x: res[(x[0], "w")][0]["sharpe"])
    L.append("### 关键结论")
    L.append("")
    L.append(f"- **每日+7日锁仓最优口径**：{d7_best[1]}（定权 {d7_best[4]}，"
             f"夏普 {_num(res[(d7_best[0],'d7')][0]['sharpe'])}、"
             f"年化 {_pct(res[(d7_best[0],'d7')][0]['ann'])}、MDD {_pct(res[(d7_best[0],'d7')][0]['mdd'])}）；"
             f"**周度最优口径**：{w_best[1]}（定权 {w_best[4]}，"
             f"夏普 {_num(res[(w_best[0],'w')][0]['sharpe'])}）。")
    for k, title, _rp, _wp, _wl in sigs:
        a, b, c = res[(k, "d0")][0], res[(k, "d7")][0], res[(k, "w")][0]
        L.append(f"- **{title}**：日无锁→日7日锁 夏普 {_num(a['sharpe'])}→{_num(b['sharpe'])}"
                 f"（Δ{_num(b['sharpe']-a['sharpe'], 3)}）、年化换手 {_pct(a['turn'])}→{_pct(b['turn'])}；"
                 f"日7日锁 vs 周度 夏普 {_num(b['sharpe'])} vs {_num(c['sharpe'])}、"
                 f"年化换手 {_pct(b['turn'])} vs {_pct(c['turn'])}。")
    L.append("")
    L.append("**同信号定权 vs 总仓位定权（同排序信号，Δ夏普 = 同信号定权 − total 定权）**：")
    L.append("")
    for rk, wk, name in (("hc", "hc_hc", "今日仓位"), ("vol", "vol_vol", "波动层仓位")):
        for mode, mname in (("d7", "每日·7日锁仓"), ("d0", "每日·无锁仓"), ("w", "周度·无锁仓")):
            a, b = res[(rk, mode)][0], res[(wk, mode)][0]
            L.append(f"- {name} · {mname}：{_num(a['sharpe'])} → {_num(b['sharpe'])}"
                     f"（Δ{_num(b['sharpe'] - a['sharpe'], 3)}）；MDD {_pct(a['mdd'])} → {_pct(b['mdd'])}；"
                     f"年化换手 {_pct(a['turn'])} → {_pct(b['turn'])}。")
    L.append("")

    # 锁仓天数敏感性
    L.append("## 二、锁仓天数敏感性（按波动层仓位排序 / 总仓位定权）")
    L.append("")
    L.append("> 每日调仓不变，只改 FIFO 锁仓自然日数；0 = 每日自由买卖、7 = 场外 7 日锁仓主口径。")
    L.append("")
    L.append(head)
    for d in lock_grid:
        L.append(_row(f"锁仓 {d} 日" + ("（主口径）" if d == LOCK_DAYS else ""), res_lock[d][0]))
    L.append(_row("全标的等权恒持（基准）", m_bh))
    L.append("")

    # 时滞敏感性
    L.append("## 三、成交时滞敏感性（按波动层仓位排序 / 总仓位定权 + 7 日锁仓）")
    L.append("")
    L.append("> lag=1：T 日收盘决策→T+1 收益（与周调仓 `_weekly_rank_signal.md` 一致）；"
             "lag=2：T 日决策→T+1 净值成交→T+2 收益（与 `_weekly_rank_timing.md` 一致）。")
    L.append("")
    L.append(head)
    for lg in (1, 2):
        L.append(_row(f"lag={lg}", res_lag[lg][0]))
    L.append("")

    # 分年收益（主口径：vol 排序 / total 定权 + 日7日锁 vs vol 周度 vs 基准）
    L.append("## 四、分年收益（按波动层仓位排序 / 总仓位定权）")
    L.append("")
    yr_d7 = _yearly(res[("vol", "d7")][1])
    yr_w = _yearly(res[("vol", "w")][1])
    L.append("| 年份 | 每日·7日锁仓 | 周度·无锁仓 | 基准 |")
    L.append("|---|---|---|---|")
    for y in sorted(yr_bh):
        L.append("| " + " | ".join([str(y), _pct(yr_d7.get(y, 0)), _pct(yr_w.get(y, 0)),
                  _pct(yr_bh[y])]) + " |")
    L.append("")
    L.append("> 年化单边换手与调仓天数占比衡量交易成本敏感度；7 日锁仓通过限制卖单顺延压低换手，"
             "但也可能延迟止损/止盈。空仓 1.40% 货基；模拟结果，非投资建议。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    _plot(idx[start:], res, m_bh["nav"])
    print(f"[daily_rebal] {str(idx[start])[:10]}~{str(idx[-1])[:10]} · "
          + " | ".join(f"{t} 日7锁 {_num(res[(k,'d7')][0]['sharpe'])}/{_pct(res[(k,'d7')][0]['turn'])}"
                       for k, t, *_ in sigs)
          + f" → {OUT_MD}")
    for k, t, *_ in sigs:
        a, b, c = res[(k, "d0")][0], res[(k, "d7")][0], res[(k, "w")][0]
        print(f"  {t}: 日无锁 {_pct(a['ann'])}/{_num(a['sharpe'])}/{_pct(a['turn'])} | "
              f"日7锁 {_pct(b['ann'])}/{_num(b['sharpe'])}/{_pct(b['turn'])} | "
              f"周度 {_pct(c['ann'])}/{_num(c['sharpe'])}/{_pct(c['turn'])}")
    return 0


def _plot(idx, res, nav_bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(15.0, 7.0))
    specs = [
        (("vol", "d7"), "#d95f02", 2.1, "-", "波动排序·total 定权·每日+7日锁仓"),
        (("vol", "d0"), "#d95f02", 1.2, ":", "波动排序·total 定权·每日无锁仓"),
        (("vol", "w"), "#1b9e77", 1.8, "--", "波动排序·total 定权·周度无锁仓"),
        (("vol_vol", "d7"), "#e7298a", 1.6, "-", "波动排序+定权·每日+7日锁仓"),
        (("total", "d7"), "#7570b3", 1.5, "-.", "按总仓位·每日+7日锁仓"),
        (("hc", "d7"), "#7b52ab", 1.4, "-.", "今日排序·total 定权·每日+7日锁仓"),
        (("hc_hc", "d7"), "#2166ac", 1.6, "-", "今日排序+定权·每日+7日锁仓"),
    ]
    for key, color, lw, ls, label in specs:
        nav = res[key][0]["nav"]
        ax.plot(nav.index, nav.to_numpy(), color=color, lw=lw, ls=ls, label=label)
    ax.plot(nav_bh.index, nav_bh.to_numpy(), color="#8a8a8a", lw=1.3, ls=":",
            label="全标的等权恒持（基准）")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title("每日调仓（+7 日 FIFO 锁仓）vs 周调仓 · 选前五排序/定权对比（指数口径）\n"
                 "夏普≥0.60 筛选 · 起点归 1 · 含前视偏差，非样本外",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=8.2, frameon=False, loc="upper left", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：每日按排序信号取前五、按定权信号/5 定权（total / hc / vol）；"
             "7 日锁仓为 _exec_gate.gate FIFO；空仓货基 1.40%；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    short = {
        ("vol", "d7"): "波动排序·日7锁",
        ("vol", "d0"): "波动排序·日无锁",
        ("vol", "w"): "波动排序·周度",
        ("vol_vol", "d7"): "波动排序+定权·日7锁",
        ("total", "d7"): "按总仓位·日7锁",
        ("hc", "d7"): "今日排序·日7锁",
        ("hc_hc", "d7"): "今日排序+定权·日7锁",
    }
    r_bh = nav_bh.pct_change().fillna(0.0)
    m_bh = _metrics(r_bh)
    m_bh["expo_all"] = 1.0
    rows = [(short[k], res[k][0]) for k, *_ in specs] + [("全标的等权恒持（基准）", m_bh)]
    PC.dress(fig, ax, rows, note="暴露 = 逐日组合仓位均值（Σw）；空仓 1.40% 货基；含前视偏差，非样本外")
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
