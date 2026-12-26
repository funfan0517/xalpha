# -*- coding: utf-8 -*-
"""月频 / 周频 / 日频调仓对比 · 选前五排序与定权口径对照。

与 `daily/research/_daily_rebal.py`、`weekly/_weekly_ops.py` 同源（夏普≥0.60 筛选、
共同日历、指数口径行情、空仓 1.40% 货基、T 日收盘决策→T+1 净值成交→T+2 起算收益），
把「日频（含 7 日 FIFO 锁仓）/ 周频（周四）/ 月频（月末最后交易日）」放在同一时间轴上对比：

- 五组口径 × 三种调仓频率：
  ① 按今日仓位 hc 排序 / 总仓位 total 定权（同 `_monthly_ops.py`）；
  ② 按波动层仓位 vol 排序 / 总仓位 total 定权（同 `_monthly_ops.py` 主口径）；
  ③ 按总仓位 total 排序 + 定权（原口径）；
  ④ 按今日仓位 hc 排序 + hc 定权（同信号定权）；
  ⑤ 按波动层仓位 vol 排序 + vol 定权（同信号定权）；
- 月频：每月最后一个交易日收盘决策 → T+2 生效（同 `_monthly_ops.py`）；
- 周频：每周四收盘决策 → T+2 生效（同 `_weekly_ops.py`）；
- 日频：每日收盘决策 → T+1 生效，叠加仓库唯一执行门槛 `strategies/_exec_gate.py::gate`
  （7 自然日 FIFO 锁仓，同 `_daily_rebal.py`）。
- 另附月频时滞敏感性（lag=1 / 2）与分年收益。

⚠ 含前视偏差（策略与标的池由全样本定稿），本表只比较调仓频率与排序/定权效应，非样本外。

产物（相对本文件）：_monthly_rebal.md、_monthly_rebal.png。
用法：python strategies/tech_indicators/research/rule_full/monthly/research/_monthly_rebal.py
模拟结果，非投资建议；研究产物，不进每日看板/调度。
"""
from __future__ import annotations

import io
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # rule_full/monthly/research
_MONTHLY = os.path.dirname(_HERE)                           # rule_full/monthly
_DAILY = os.path.join(os.path.dirname(_MONTHLY), "daily")   # rule_full/daily
_DAILY_RES = os.path.join(_DAILY, "research")               # rule_full/daily/research
_RULE = os.path.dirname(_MONTHLY)                           # rule_full
_RES = os.path.dirname(_RULE)                               # research
for _p in (_HERE, _MONTHLY, _DAILY_RES, _DAILY, _RULE, _RES, os.path.dirname(_RES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from _frozen_load_index import CUTOFF  # noqa: E402
import _daily_rebal as DR  # noqa: E402
import _plot_compare as PC  # noqa: E402
from _monthly_ops import (  # noqa: E402
    SHARPE_MIN, WARMUP, CASH_D, LAG, TOP_N, LOCK_DAYS,
    _panel, _pct, _num, _yearly, monthly_rebal,
)

OUT_MD = os.path.join(_HERE, "_monthly_rebal.md")
OUT_PNG = os.path.join(_HERE, "_monthly_rebal.png")
REBAL_WD = 4  # 每周四（weekday ≤ 4 的最后一根交易日，休市周取更早）


def _weekly_rebal(idx):
    weeks = {}
    for k, d in enumerate(idx):
        iso = d.isocalendar()
        if iso[2] <= REBAL_WD:
            weeks[iso[:2]] = k
    rebal = sorted(v for v in weeks.values() if v >= WARMUP)
    if rebal and rebal[-1] == len(idx) - 1 and idx[rebal[-1]].weekday() < REBAL_WD:
        rebal = rebal[:-1]
    return rebal


def _target_weights(idx, codes, pos, pool, rank_panel, weight_panel, rebal, lag):
    """按 rebal 决策点选前五、定权，并从 i+lag 持有至下个决策点的 i+lag。"""
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    for kk, i in enumerate(rebal):
        eff = i + lag
        eff_next = rebal[kk + 1] + lag if kk + 1 < len(rebal) else len(idx)
        sig = rank_panel.iloc[i][pool].dropna().sort_values(ascending=False)
        top = list(sig.index[:TOP_N])
        cols = [pos[c] for c in top]
        w.iloc[eff:eff_next, cols] = [float(weight_panel.iloc[i][c]) / TOP_N for c in top]
    return w


def _eval(hold_target, ret, start, lock_days=0):
    """目标持仓序列 → 可选 FIFO 锁仓 → 收益与换手统计。"""
    hold = DR._apply_lock(hold_target, hold_target.index, lock_days) if lock_days > 0 else hold_target
    r = (hold * ret).sum(axis=1) + (1.0 - hold.sum(axis=1)) * CASH_D
    rs = r.iloc[start:]
    m = DR._metrics(rs, hold)
    m["expo_all"] = float(hold.reindex(rs.index).fillna(0.0).sum(axis=1).mean())
    return m, rs


def main():
    idx, codes, pos, pool, hc, vol, total, ret, names = _panel()
    rebal_m = monthly_rebal(idx, day=-1)
    rebal_w = _weekly_rebal(idx)
    rebal_d = list(range(WARMUP, len(idx)))
    start = max(rebal_m[0] + LAG, rebal_w[0] + LAG, WARMUP + 1)

    # (key, 展示名, 排序信号, 定权信号, 定权标签)
    sigs = [
        ("hc", "按今日仓位", hc, total, "总仓位 total"),
        ("vol", "按波动层仓位", vol, total, "总仓位 total"),
        ("total", "按总仓位", total, total, "总仓位 total"),
        ("hc_hc", "按今日仓位（排序+定权）", hc, hc, "今日仓位 hc"),
        ("vol_vol", "按波动层仓位（排序+定权）", vol, vol, "波动层仓位 vol"),
    ]

    # 五组口径 × (月频 / 周频 / 日频+7日锁)
    res = {}
    for k, _t, rp, wp, _wl in sigs:
        wm = _target_weights(idx, codes, pos, pool, rp, wp, rebal_m, LAG)
        ww = _target_weights(idx, codes, pos, pool, rp, wp, rebal_w, LAG)
        wd = _target_weights(idx, codes, pos, pool, rp, wp, rebal_d, 1)
        res[(k, "m")] = _eval(wm, ret, start)
        res[(k, "w")] = _eval(ww, ret, start)
        res[(k, "d7")] = _eval(wd, ret, start, lock_days=LOCK_DAYS)

    # 月频时滞敏感性（主口径：按波动层排序 / 总仓位定权）：lag=1 / 2
    res_lag = {lg: _eval(_target_weights(idx, codes, pos, pool, vol, total, rebal_m, lg),
                         ret, start)
               for lg in (1, 2)}

    nav_all = (1.0 + ret).cumprod()
    r_bh = nav_all.mean(axis=1).pct_change().fillna(0.0)
    m_bh = DR._metrics(r_bh.iloc[start:])
    yr_bh = _yearly(r_bh.iloc[start:])

    L = []
    L.append("# 月频 vs 周频 vs 日频调仓 · 选前五排序/定权对比")
    L.append("")
    L.append(f"> 生成 {date.today()}；行情截至 {CUTOFF}（指数口径）；"
             "与 `_monthly_ops.md`、`_weekly_ops.md`、`_daily_rebal.md` 同源"
             "（夏普≥0.60 筛选、共同日历、空仓 1.40% 货基），把三种调仓频率放在同期对比："
             "月频 = 每月最后一个交易日 T+2、周频 = 每周四 T+2、"
             "日频 = 每日 T+1 + 7 自然日 FIFO 锁仓（`strategies/_exec_gate.py::gate`）。")
    L.append("> ⚠ 含前视偏差（策略与标的池由全样本定稿），本表只比较调仓频率与排序/定权效应，非样本外表现。"
             "模拟结果，非投资建议。")
    L.append("")
    L.append("## 口径说明")
    L.append("")
    L.append(f"1. **筛选**：最优组合策略选择段绝对夏普 ≥ {SHARPE_MIN:.2f}；"
             f"共同日历内 {len(codes)} 标的保留 {len(pool)} 只、剔除 {len(codes)-len(pool)} 只。")
    L.append("2. **三种仓位信号**：今日仓位 hc（不含波动层）、波动层仓位 vol（逐标 TV）、"
             "总仓位 total（含层直接取今日、否则 今日×波动层）。")
    L.append("3. **五组排序/定权口径**：前三组只换排序信号、定权统一 total/5；"
             "后两组排序与定权同信号（hc/hc、vol/vol）。")
    L.append(f"4. **调仓频率**：月频（每月最后一个交易日收盘决策→T+2，共 {len(rebal_m)} 次）、"
             f"周频（每周四收盘决策→T+2，共 {len(rebal_w)} 次）、"
             f"日频（每日收盘决策→T+1，叠加 `gate(min_hold={LOCK_DAYS})` 锁仓）；"
             "每只按 20%×定权信号持有至下个调仓决策的生效日，其余 1.40% 货基。")
    L.append(f"5. **区间**：共同日历预热 {WARMUP} 根后，"
             f"{str(idx[start])[:10]} ~ {str(idx[-1])[:10]}（{res[('vol', 'm')][0]['n']} 交易日）；"
             "价格指数收益（不含分红）。换手列「年化单边换手」= 日均 Σ|Δw|×252；"
             "「调仓天数占比」= 仓位发生变动的交易日占比。")
    L.append("")
    L.append("![月频 vs 周频 vs 日频调仓 · 选前五排序/定权对比](./_monthly_rebal.png)")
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

    L.append("## 一、五组排序/定权 × 月频 / 周频 / 日频 对照")
    L.append("")
    L.append("> 「定权」列明示每只入选标的的权重分子（再 /5），其余资金 1.40% 货基。")
    L.append("")
    L.append(head_main)
    for k, title, _rp, _wp, wlabel in sigs:
        L.append(_row(f"{title}·月频", res[(k, "m")][0], wlabel))
        L.append(_row(f"{title}·周频（周四）", res[(k, "w")][0], wlabel))
        L.append(_row(f"{title}·日频+7日锁仓", res[(k, "d7")][0], wlabel))
    L.append(_row("全标的等权恒持（基准）", m_bh, "—"))
    L.append("")

    m_best = max(sigs, key=lambda x: res[(x[0], "m")][0]["sharpe"])
    w_best = max(sigs, key=lambda x: res[(x[0], "w")][0]["sharpe"])
    d_best = max(sigs, key=lambda x: res[(x[0], "d7")][0]["sharpe"])
    L.append("### 关键结论")
    L.append("")
    L.append(f"- **月频最优口径**：{m_best[1]}（定权 {m_best[4]}，夏普 {_num(res[(m_best[0],'m')][0]['sharpe'])}、"
             f"年化 {_pct(res[(m_best[0],'m')][0]['ann'])}、MDD {_pct(res[(m_best[0],'m')][0]['mdd'])}）；"
             f"**周频最优口径**：{w_best[1]}（夏普 {_num(res[(w_best[0],'w')][0]['sharpe'])}）；"
             f"**日频+7日锁最优口径**：{d_best[1]}（夏普 {_num(res[(d_best[0],'d7')][0]['sharpe'])}）。")
    for k, title, _rp, _wp, _wl in sigs:
        a, b, c = res[(k, "m")][0], res[(k, "w")][0], res[(k, "d7")][0]
        L.append(f"- **{title}**：月频→周频 夏普 {_num(a['sharpe'])}→{_num(b['sharpe'])}"
                 f"（Δ{_num(b['sharpe']-a['sharpe'], 3)}）、年化换手 {_pct(a['turn'])}→{_pct(b['turn'])}；"
                 f"月频→日7锁 夏普 {_num(a['sharpe'])}→{_num(c['sharpe'])}"
                 f"（Δ{_num(c['sharpe']-a['sharpe'], 3)}）、年化换手 {_pct(a['turn'])}→{_pct(c['turn'])}。")
    L.append("")
    L.append("**同信号定权 vs 总仓位定权（同排序信号，Δ夏普 = 同信号定权 − total 定权）**：")
    L.append("")
    for rk, wk, name in (("hc", "hc_hc", "今日仓位"), ("vol", "vol_vol", "波动层仓位")):
        for mode, mname in (("m", "月频"), ("w", "周频（周四）"), ("d7", "日频+7日锁仓")):
            a, b = res[(rk, mode)][0], res[(wk, mode)][0]
            L.append(f"- {name} · {mname}：{_num(a['sharpe'])} → {_num(b['sharpe'])}"
                     f"（Δ{_num(b['sharpe'] - a['sharpe'], 3)}）；MDD {_pct(a['mdd'])} → {_pct(b['mdd'])}；"
                     f"年化换手 {_pct(a['turn'])} → {_pct(b['turn'])}。")
    L.append("")

    L.append("## 二、月频时滞敏感性（按波动层仓位排序 / 总仓位定权）")
    L.append("")
    L.append("> lag=1：T 日收盘决策→T+1 收益；lag=2：T 日收盘决策→T+1 净值成交→T+2 收益（主口径）。")
    L.append("")
    L.append(head)
    for lg in (1, 2):
        L.append(_row(f"lag={lg}" + ("（主口径）" if lg == LAG else ""), res_lag[lg][0]))
    L.append("")

    L.append("## 三、分年收益（按波动层仓位排序 / 总仓位定权）")
    L.append("")
    yr_m = _yearly(res[("vol", "m")][1])
    yr_w = _yearly(res[("vol", "w")][1])
    yr_d = _yearly(res[("vol", "d7")][1])
    L.append("| 年份 | 月频 | 周频（周四） | 日频+7日锁仓 | 基准 |")
    L.append("|---|---|---|---|---|")
    for y in sorted(yr_bh):
        L.append("| " + " | ".join([str(y), _pct(yr_m.get(y, 0)), _pct(yr_w.get(y, 0)),
                  _pct(yr_d.get(y, 0)), _pct(yr_bh[y])]) + " |")
    L.append("")
    L.append("> 年化单边换手与调仓天数占比衡量交易成本敏感度；空仓 1.40% 货基；模拟结果，非投资建议。")
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    _plot(idx[start:], res, m_bh["nav"])
    print(f"[monthly_rebal] {str(idx[start])[:10]}~{str(idx[-1])[:10]} · "
          + " | ".join(f"{t} 月频 {_num(res[(k,'m')][0]['sharpe'])}/{_pct(res[(k,'m')][0]['turn'])}"
                       for k, t, *_ in sigs)
          + f" → {OUT_MD}")
    for k, t, *_ in sigs:
        a, b, c = res[(k, "m")][0], res[(k, "w")][0], res[(k, "d7")][0]
        print(f"  {t}: 月频 {_pct(a['ann'])}/{_num(a['sharpe'])}/{_pct(a['turn'])} | "
              f"周频 {_pct(b['ann'])}/{_num(b['sharpe'])}/{_pct(b['turn'])} | "
              f"日7锁 {_pct(c['ann'])}/{_num(c['sharpe'])}/{_pct(c['turn'])}")
    return 0


def _plot(idx, res, nav_bh):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(15.0, 7.0))
    specs = [
        (("vol", "m"), "#d95f02", 2.1, "-", "波动排序·total 定权·月频（月末 T+2）"),
        (("vol", "w"), "#1b9e77", 1.8, "--", "波动排序·total 定权·周频（周四 T+2）"),
        (("vol", "d7"), "#7570b3", 1.6, "-.", "波动排序·total 定权·日频+7日锁仓"),
        (("vol_vol", "m"), "#e7298a", 1.6, "-", "波动排序+定权·月频"),
        (("total", "m"), "#7b52ab", 1.4, "-.", "按总仓位·月频"),
        (("hc", "m"), "#2166ac", 1.4, "-", "今日排序·total 定权·月频"),
        (("hc_hc", "m"), "#3a9d5d", 1.4, "--", "今日排序+定权·月频"),
    ]
    for key, color, lw, ls, label in specs:
        nav = res[key][0]["nav"]
        ax.plot(nav.index, nav.to_numpy(), color=color, lw=lw, ls=ls, label=label)
    ax.plot(nav_bh.index, nav_bh.to_numpy(), color="#8a8a8a", lw=1.3, ls=":",
            label="全标的等权恒持（基准）")
    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    ax.set_title("月频 vs 周频 vs 日频调仓 · 选前五排序/定权对比（指数口径）\n"
                 "夏普≥0.60 筛选 · 统一起点归 1 · 含前视偏差，非样本外",
                 fontsize=12, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    ax.legend(fontsize=8.2, frameon=False, loc="upper left", ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.text(0.012, 0.014,
             "口径：月频月末 T+2 / 周频周四 T+2 / 日频 T+1 + _exec_gate.gate 7 日 FIFO；"
             "按排序信号取前五、按定权信号/5 定权；空仓货基 1.40%；模拟结果，非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    short = {
        ("vol", "m"): "波动排序·月频",
        ("vol", "w"): "波动排序·周频",
        ("vol", "d7"): "波动排序·日7锁",
        ("vol_vol", "m"): "波动排序+定权·月频",
        ("total", "m"): "按总仓位·月频",
        ("hc", "m"): "今日排序·月频",
        ("hc_hc", "m"): "今日排序+定权·月频",
    }
    m_bh = DR._metrics(nav_bh.pct_change().fillna(0.0))
    m_bh["expo_all"] = 1.0
    rows = [(short[k], res[k][0]) for k, *_ in specs] + [("全标的等权恒持（基准）", m_bh)]
    PC.dress(fig, ax, rows, note="暴露 = 逐日组合仓位均值（Σw）；空仓 1.40% 货基；含前视偏差，非样本外")
    fig.savefig(OUT_PNG, dpi=125, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
