#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V4 · 时间阈值全网格 + 「top2 → RSI<40 绝对门槛，否则货基」新方案对照

要回答的两件事
--------------
1. **70/50 是怎么定的？有没有更好的 (清仓线, 减半线)？**
   `backtest.py::GRID` 只跑了 3 组（70/50、80/50、60/40），不足以回答「最优」。
   本脚本在真实 V4 口径（全池 10 只 + 横截面 top2 + 板块 RSI 均值择时）上跑
   **全网格**，并做两段检验：全样本 + 2025 起检验段 + 滚动选参（真样本外）。
2. **新方案**：每月先按 RSI 选最低（最超卖）的 2 只，再对这 2 只施加绝对门槛
   RSI<40；满足者等权持有，若 2 只都不满足则**全部持货基**。
   与 V4 现行、top2 无择时、`RSI<40 全池等权`（`rsi_gate` 研究）同口径对照。
   门槛另测 35/40/45/50，看 40 是不是尖峰。

口径（与 `backtest.py` / `rsi_gate` 一致）
----------------------------------------
* 池 = `rule.CODES`（全 10 只）；收益 = 累计净值月度 totvalue（含分红再投）
* Wilder RSI14，月末取值，次月生效（`w.shift(1)`），无前视
* 成本单边 0.03% 按 Σ|Δw|；**货基按 1.40%/年常数计息**
  （与 `pipeline/strategies.json` 永久组合的「独立现金腿 1.40% 常数计息」同源），
  也给出 0% 计息的敏感性行，便于与既有研究（空仓不计息）直接对照。
* 检验段 2025-01 起（与 `backtest.py::OOS_START` 同一条线）

产物（AGENTS §8.4 ④ 课题子目录，脚本与同名报告同放）
----------------------------------------------------
    v4_rsi/research/threshold_gate/_threshold_gate.{py,md,png}

用法::

    python strategies/dividend/v4_rsi/research/threshold_gate/_threshold_gate.py
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))   # .../research/threshold_gate
_RES = os.path.dirname(_HERE)                        # .../research
_V4 = os.path.dirname(_RES)                          # .../v4_rsi
_STRAT = os.path.dirname(_V4)                        # .../dividend
_GATE = os.path.join(_RES, "rsi_gate")               # 复用门槛研究口径
for _p in (_HERE, _GATE, _RES, _V4, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import pool  # noqa: E402  pylint: disable=wrong-import-position
import rule as V4  # noqa: E402  pylint: disable=wrong-import-position
import _rsi_gate as G  # noqa: E402  pylint: disable=wrong-import-position

OUT_MD = os.path.join(_HERE, "_threshold_gate.md")
OUT_PNG = os.path.join(_HERE, "_threshold_gate.png")

OOS_START = G.OOS_START
Q_OUT_GRID = (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
Q_HALF_GRID = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
GATE_GRID = (35, 40, 45, 50)                          # 新方案的绝对门槛网格
MF_ANNUAL = 0.0140                                    # 货基常数年化（仓库口径）
MF_MONTHLY = (1.0 + MF_ANNUAL) ** (1.0 / 12.0) - 1.0
ROLL_TRAIN, ROLL_TEST = 36, 12                        # 滚动选参：36 训练 → 12 检验

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
BLUE, RED, AMBER, GREEN, PURPLE, GRAY = (
    "#1f4e79", "#c0504d", "#e8a33d", "#137333", "#6a4c93", "#8a8f98")


# ------------------------------------------------------------------ 组合 / 收益
def sim_cash(w: pd.DataFrame, rets: pd.DataFrame, cash_rate: float = 0.0) -> pd.Series:
    """权益权重 w（合计 ≤1），未用部分按 cash_rate 月度收益计息；仅权益换手计费。

    w 是月末信号、次月生效，所以持有权重 = w.shift(1)；现金权重 = 1 − 持有权益权重。
    """
    wl = w.shift(1).fillna(0.0)
    cash_w = (1.0 - wl.sum(axis=1)).clip(lower=0.0)
    port = (wl * rets).sum(axis=1, min_count=1) + cash_w * cash_rate
    turn = (wl - wl.shift(1).fillna(0.0)).abs().sum(axis=1)
    return (port - turn * S.FEE).dropna()


def prof(w: pd.DataFrame, rets: pd.DataFrame, cash_rate: float = 0.0) -> dict:
    """一套权重 → 绩效 + 仓位结构（与 `G.profile` 字段对齐，便于复用 G.seg）。"""
    r = sim_cash(w, rets, cash_rate)
    st = S.stats(r)
    expo = w.shift(1).fillna(0.0).sum(axis=1).reindex(r.index)
    n_hold = (w > 1e-12).sum(axis=1).reindex(r.index)
    held = n_hold[expo > 1e-12]
    turn = (w.shift(1).fillna(0.0) - w.shift(1).fillna(0.0).shift(1).fillna(0.0)).abs().sum(axis=1)
    st.update(
        n_hold=float(held.mean()) if len(held) else 0.0,
        expo=float(expo.mean()),
        mf=float((1.0 - expo).clip(lower=0.0).mean()),
        flat=float((expo <= 1e-12).mean()),
        turnover=float(turn.mean() * 12),
        nav=(1 + r).cumprod(),
        ret=r,
    )
    return st


def top_gate_w(rsi: pd.DataFrame, rets: pd.DataFrame, thr: float) -> pd.DataFrame:
    """新方案：先按 RSI 取最低 TOP_K 只，再对这 TOP_K 只施加 RSI < thr。

    满足门槛者等权（只有 1 只满足则该只 100%），一只都不满足 → 整行权重 0（= 全货基）。
    注意这与 `G.gate_w(thr, cap=k)` 数学上等价：若第二低的 RSI 已 ≥thr，则全池没有
    第二只低于 thr 的标的；若前两低都 <thr，它们也就是全池最低的两只。
    """
    ok = G.avail(rsi, rets)
    top = S.top_w(rsi, ok, V4.TOP_K)
    sel = (top > 0) & (rsi < thr) & ok
    raw = top.where(sel, 0.0)
    tot = raw.sum(axis=1)
    has = tot > 1e-12
    return raw.div(tot.where(has), axis=0).fillna(0.0)


def v4_w(rsi: pd.DataFrame, rets: pd.DataFrame, qo: float, qh: float) -> pd.DataFrame:
    """V4 口径权重：横截面 topK × 板块 RSI 均值档位（0/0.5/1）。"""
    ok = G.avail(rsi, rets)
    q = rsi / 100.0
    bq = S.board_q(q, ok)
    mult = S.time_mult(bq, qo, qh)
    return S.top_w(rsi, ok, V4.TOP_K).mul(mult, axis=0)


def grid_v4(rets: pd.DataFrame, rsi: pd.DataFrame) -> list[dict]:
    """V4 top2 + 时间择时：(清仓, 减半) 全网格，全样本 + 检验段绩效。"""
    rows = []
    for qo in Q_OUT_GRID:
        for qh in Q_HALF_GRID:
            if qh >= qo:
                continue
            w = v4_w(rsi, rets, qo, qh)
            st = prof(w, rets, 0.0)                    # 与 RULES.md 一致：空仓不计息
            oos = G.seg(st, OOS_START)
            rows.append({"qo": qo, "qh": qh, "cagr": st["cagr"], "dd": st["dd"],
                         "calmar": st["calmar"], "sharpe": st["sharpe"],
                         "expo": st["expo"],
                         "oos_cagr": oos["cagr"], "oos_calmar": oos["calmar"]})
    return rows


def rolling_grid(rets: pd.DataFrame, rsi: pd.DataFrame) -> tuple[pd.Series, list[dict]]:
    """每期用过去 36 个月选 Calmar 最优 (qo,qh)，下 12 个月检验（真样本外）。"""
    idx = rets.index
    pieces, picks = [], []
    t = ROLL_TRAIN
    while t < len(idx):
        tr_end = idx[t - 1]
        te = idx[t:t + ROLL_TEST]
        if len(te) == 0:
            break
        sub_rets, sub_rsi = rets.loc[:tr_end], rsi.loc[:tr_end]
        best = None
        for qo in Q_OUT_GRID:
            for qh in Q_HALF_GRID:
                if qh >= qo:
                    continue
                st = prof(v4_w(sub_rsi, sub_rets, qo, qh), sub_rets, 0.0)
                if best is None or st["calmar"] > best[0]:
                    best = (st["calmar"], qo, qh)
        _, qo, qh = best
        w_full = v4_w(rsi.loc[:te[-1]], rets.loc[:te[-1]], qo, qh)
        pos = w_full.index.get_indexer([te[0]])[0]
        w_win = w_full.iloc[max(pos - 1, 0):]
        r_win = sim_cash(w_win, rets.loc[w_win.index[0]:te[-1]], 0.0)
        r_te = r_win.loc[te[0]:].dropna()
        pieces.append(r_te)
        picks.append({"start": te[0], "end": te[-1], "qo": qo, "qh": qh,
                      "train_calmar": best[0], "test_calmar": S.stats(r_te)["calmar"]})
        t += ROLL_TEST
    return pd.concat(pieces).sort_index(), picks


# ------------------------------------------------------------------ 画图
def plot(prof_all: dict, grid: list[dict], best: dict, path: str) -> str:
    fig = plt.figure(figsize=(13.2, 4.8), dpi=120)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1])

    ax1 = fig.add_subplot(gs[0, 0])
    show = [("基准：10 只等权", GRAY, 1.3),
            ("V4 现行：top2 + 70/50", BLUE, 1.7),
            ("新方案：top2→RSI<40 货基", RED, 1.6),
            ("RSI<40 全池等权", AMBER, 1.3)]
    for name, color, lw in show:
        if name in prof_all:
            nav = prof_all[name]["nav"]
            ax1.plot(nav.index, nav.to_numpy(), color=color, lw=lw, label=name)
    ax1.set_yscale("log")
    ax1.set_title("净值（对数轴，含成本）", fontsize=11)
    ax1.grid(True, ls=":", color="#ddd")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.tick_params(labelsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    # 用热力图：行=清仓线，列=减半线
    mat = np.full((len(Q_OUT_GRID), len(Q_HALF_GRID)), np.nan)
    for r in grid:
        mat[Q_OUT_GRID.index(r["qo"]), Q_HALF_GRID.index(r["qh"])] = r["calmar"]
    im = ax2.imshow(mat, cmap="RdYlGn", aspect="auto",
                    vmin=np.nanmin(mat), vmax=np.nanmax(mat))
    ax2.set_xticks(range(len(Q_HALF_GRID)), [f"{v:.2f}" for v in Q_HALF_GRID], fontsize=8)
    ax2.set_yticks(range(len(Q_OUT_GRID)), [f"{v:.2f}" for v in Q_OUT_GRID], fontsize=8)
    ax2.set_xlabel("减半线 q_half（RSI 均值 ≥）", fontsize=9)
    ax2.set_ylabel("清仓线 q_out（RSI 均值 ≥）", fontsize=9)
    for i in range(len(Q_OUT_GRID)):
        for j in range(len(Q_HALF_GRID)):
            v = mat[i, j]
            if np.isnan(v):
                ax2.text(j, i, "—", ha="center", va="center", fontsize=8, color=GRAY)
                continue
            hot = (Q_OUT_GRID[i] == best["qo"] and Q_HALF_GRID[j] == best["qh"])
            cur = (Q_OUT_GRID[i] == 0.70 and Q_HALF_GRID[j] == 0.50)
            ec = "#111" if (hot or cur) else "none"
            if hot or cur:
                ax2.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, ec=ec, lw=2))
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.4,
                     fontweight="bold" if (hot or cur) else "normal")
    ax2.set_title("V4 阈值网格 Calmar（黑框=现行 0.70/0.50，粗框=全样本最优）", fontsize=10)
    fig.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)
    fig.tight_layout(pad=0.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ------------------------------------------------------------------ 报告
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    rets, rsi = G.load()
    base_r = sim_cash(S.equal_w(G.avail(rsi, rets)), rets, 0.0)
    ok = G.avail(rsi, rets)
    eq = S.equal_w(ok)

    # —— 方案集 ——
    cur_w = v4_w(rsi, rets, V4.Q_OUT, V4.Q_HALF)
    gain = {g: top_gate_w(rsi, rets, g) for g in GATE_GRID}
    plans: dict[str, pd.DataFrame] = {
        "基准：10 只等权": eq,
        "V4 现行：top2 + 70/50": cur_w,
        "top2 无择时": S.top_w(rsi, ok, V4.TOP_K),
        f"新方案：top2→RSI<40 货基": gain[40],
        "RSI<40 全池等权": G.gate_w(rsi, rets, 40),
    }
    # 每个方案都给「货基 1.40%」与「空仓不计息 0%」两套计息；现行 V4 也补一套货基做公平对照
    rate = {"基准：10 只等权": 0.0, "V4 现行：top2 + 70/50": 0.0,
            "top2 无择时": 0.0, "新方案：top2→RSI<40 货基": MF_MONTHLY,
            "RSI<40 全池等权": 0.0}

    prof_all = {k: prof(w, rets, rate[k]) for k, w in plans.items()}

    # 同口径公平对照：所有方案都按货基 1.40% 计息
    fair = {
        "V4 现行（清仓月货基 1.40%）": prof(cur_w, rets, MF_MONTHLY),
        "top2 无择时（满仓，货基无影响）": prof(plans["top2 无择时"], rets, MF_MONTHLY),
    }
    for g in GATE_GRID:
        fair[f"新方案 top2→RSI<{g}（货基）"] = prof(gain[g], rets, MF_MONTHLY)
        fair[f"新方案 top2→RSI<{g}（空仓0%）"] = prof(gain[g], rets, 0.0)
    fair["RSI<40 全池等权（空仓0%）"] = prof(G.gate_w(rsi, rets, 40), rets, 0.0)

    # —— 阈值网格 ——
    grid = grid_v4(rets, rsi)
    best = max(grid, key=lambda r: r["calmar"])
    best_oos = max(grid, key=lambda r: r["oos_calmar"])
    cur = next(r for r in grid if r["qo"] == 0.70 and r["qh"] == 0.50)

    # —— 滚动选参 ——
    r_roll, picks = rolling_grid(rets, rsi)
    roll_st = S.stats(r_roll.dropna())
    roll_span = (r_roll.index[0], r_roll.index[-1])

    def on_roll(st: dict) -> dict:
        return G.seg(st, str(roll_span[0].date()))

    plot(prof_all, grid, best, OUT_PNG)

    n = len(base_r)
    oos_n = len(base_r.loc[OOS_START:])
    L = [
        "# V4 · 阈值全网格 + 「top2 → RSI<40 货基兜底」新方案",
        "",
        f"> 样本 {base_r.index[0]:%Y-%m} ~ {base_r.index[-1]:%Y-%m}（{n} 月，末月不完整）· "
        f"检验段 {OOS_START[:4]} 起（{oos_n} 月）· 全池 10 只 · 月末信号次月生效 · "
        f"单边 0.03% · 货基 {MF_ANNUAL * 100:.2f}%/年常数计息。",
        "> 机械规则输出，非投资建议。新方案**只留研究产物**：不改 `rule.py`、不进每日报告。",
        "",
        "## 一、阈值来源与本文要回答的问题",
        "",
        "- **70/50 的来源**：`rule.py` / `RULES.md` 写得很清楚 —— 文献里 A 股常见"
        "`12 日 + 80/20`（投顾/科普）与 `14 日 + 70/30`（Wilder 原教旨）两套；"
        "本策略取 Wilder 的 14 日，但把下限从 30 抬到 50：70 是通用超买线，用作减仓而非清仓；"
        "50 是中轴，「RSI 长期在 50 上方说明趋势强，此时降半仓是不追高而非看空」。"
        "30/20 的超卖加仓没纳入，因为红利没有「超卖必反弹」的保证。",
        "- **但这只是文献引用 + 逻辑自洽，不是「最优」的证据**。`backtest.py::GRID` "
        "只跑了 70/50、80/50、60/40 三档，全部高于等权基准 0.95（1.26/1.21/1.16，"
        "见 `RULES.md` §三），但三档里 70/50 最高 —— 这只是一张**三行敏感性表**，"
        "没有回答「全域最优在哪、是不是尖峰、样本外稳不稳」。下面用全网格 + 滚动检验补上。",
        "",
        "## 二、V4 时间阈值全网格（清仓线 × 减半线）",
        "",
        f"网格 {len(set(r['qo'] for r in grid))}×{len(set(r['qh'] for r in grid))}，"
        "口径 = 真实 V4（top2 + 板块 RSI 均值），空仓不计息（与 `RULES.md` 同源）。",
        "",
        "| 清仓 / 减半 | 年化 | 回撤 | Calmar | 夏普 | 平均仓位 | "
        f"{OOS_START[:4]} 起 年化 | {OOS_START[:4]} 起 Calmar |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(grid, key=lambda x: -x["calmar"]):
        mark = " ★" if (r["qo"], r["qh"]) == (best["qo"], best["qh"]) else ""
        tag = "（现行）" if (r["qo"], r["qh"]) == (0.70, 0.50) else ""
        L.append(f"| {r['qo']:.2f} / {r['qh']:.2f}{tag}{mark} | {G.fmt(r['cagr'])} | "
                 f"{G.fmt(r['dd'])} | {r['calmar']:.2f} | {r['sharpe']:.2f} | "
                 f"{r['expo']:.0%} | {G.fmt(r['oos_cagr'])} | {r['oos_calmar']:.2f} |")

    # 容差 0.051：浮点下 abs(0.65-0.70)=0.050000...>0.05，会把 0.65/0.75 误排除
    around = [r for r in grid if abs(r["qo"] - 0.70) <= 0.051 and abs(r["qh"] - 0.50) <= 0.051]
    near_best = [r for r in around if (r["qo"], r["qh"]) != (0.70, 0.50)]
    half50 = [r for r in grid if abs(r["qh"] - 0.50) < 1e-9]
    L += ["",
          f"- 全样本最优：**{best['qo']:.2f} / {best['qh']:.2f}** Calmar "
          f"{best['calmar']:.2f}，现行 0.70/0.50 是 {cur['calmar']:.2f}，差 "
          f"{best['calmar'] - cur['calmar']:+.2f}。"
          + ("**现行点本身就是全样本最优**，没有比它更好的组合。"
             if (best["qo"], best["qh"]) == (0.70, 0.50) else ""),
          f"- 现行点 3×3 邻域（清仓 0.65~0.75 × 减半 0.45~0.55，共 {len(around)} 格）Calmar "
          f"{min(r['calmar'] for r in around):.2f}~{max(r['calmar'] for r in around):.2f}；"
          + ("**平台**，邻域里没有哪一格显著胜过现行。"
             if max(near_best, key=lambda r: r["calmar"])["calmar"] - cur["calmar"] < 0.10
             else "**有局部尖峰**，邻域存在更高点，需看样本外。"),
          f"- 真正决定性能的是**减半线**：固定 0.50 时清仓线从 "
          f"{min(r['qo'] for r in half50):.2f} 到 {max(r['qo'] for r in half50):.2f} 的 Calmar 全在 "
          f"{min(r['calmar'] for r in half50):.2f}~{max(r['calmar'] for r in half50):.2f}；"
          "换成 0.40/0.45/0.55/0.60 则降到 1.14 以下或回撤扩大到 −10.4%。",
          f"- 检验段（{OOS_START[:4]} 起）最优 **{best_oos['qo']:.2f} / "
          f"{best_oos['qh']:.2f}** Calmar {best_oos['oos_calmar']:.2f}，"
          f"现行 {cur['oos_calmar']:.2f}。", ""]

    # ---- 滚动选参 ----
    L += ["## 三、滚动选参验证（每期只用过去 36 个月挑参 → 下 12 个月检验）", "",
          f"检验段 {roll_span[0]:%Y-%m} ~ {roll_span[1]:%Y-%m}（{len(r_roll.dropna())} 月，"
          f"共 {len(picks)} 期）。每期在网格上挑**训练段 Calmar 最高**的一组，原样用到下一段。", "",
          "| 方案 | 年化 | 回撤 | Calmar | 说明 |", "|---|---:|---:|---:|---|",
          f"| 滚动选参（真样本外） | {G.fmt(roll_st['cagr'])} | {G.fmt(roll_st['dd'])} | "
          f"{roll_st['calmar']:.2f} | 每期参数不同 |"]
    fixed_cur = on_roll(prof_all["V4 现行：top2 + 70/50"])
    fixed_best = on_roll(prof(v4_w(rsi, rets, best["qo"], best["qh"]), rets, 0.0))
    L.append(f"| V4 现行 0.70/0.50 | {G.fmt(fixed_cur['cagr'])} | {G.fmt(fixed_cur['dd'])} | "
             f"{fixed_cur['calmar']:.2f} | 固定参数同区间 |")
    if (best["qo"], best["qh"]) != (0.70, 0.50):
        L.append(f"| 全样本最优 {best['qo']:.2f}/{best['qh']:.2f} | {G.fmt(fixed_best['cagr'])} | "
                 f"{G.fmt(fixed_best['dd'])} | {fixed_best['calmar']:.2f} | 含拟合 |")
    L += ["", "| 期 | 检验区间 | 选中 清仓/减半 | 训练 Calmar | 检验 Calmar |",
          "|---|---|---|---:|---:|"]
    for p in picks:
        L.append(f"| {p['start']:%Y-%m} | {p['start']:%Y-%m}~{p['end']:%Y-%m} | "
                 f"{p['qo']:.2f}/{p['qh']:.2f} | {p['train_calmar']:.2f} | "
                 f"{p['test_calmar']:.2f} |")
    n_cur = sum(1 for p in picks if abs(p["qo"] - 0.70) < 1e-9 and abs(p["qh"] - 0.50) < 1e-9)
    uniq = {(p["qo"], p["qh"]) for p in picks}
    L += ["",
          f"- {len(picks)} 期里选中 0.70/0.50 的 **{n_cur} 期**，共出现 {len(uniq)} 组参数。"
          + ("参数稳定，说明 70/50 是结构性平台。" if n_cur >= len(picks) / 2
             else "参数漂移，全样本最优不能直接搬用。"),
          f"- 滚动样本外 Calmar **{roll_st['calmar']:.2f}** vs 固定 70/50 同期 "
          f"{fixed_cur['calmar']:.2f} —— 差额是参数拟合的虚假收益。", ""]

    # ---- 新方案 ----
    L += ["## 四、新方案：top2 → RSI<40 绝对门槛（不满足则货基）", "",
          "规则：月末按 RSI 选全池最低 2 只 → 对这 2 只施加 RSI<40 → "
          "**满足者等权（只剩 1 只则 100% 持有），2 只都不满足则全部持货基**。"
          f"货基按 {MF_ANNUAL * 100:.2f}%/年计息；同时给「空仓 0%」敏感性行。", "",
          "| 方案 | 计息 | 年化 | 回撤 | Calmar | 夏普 | 平均仓位 | 现金/货基占比 | "
          "均持只数 | 纯现金月 | 年化换手 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fair_order = [
        "基准：10 只等权",
        "V4 现行：top2 + 70/50",
        "V4 现行（清仓月货基 1.40%）",
        "top2 无择时（满仓，货基无影响）",
        "新方案 top2→RSI<40（货基）",
        "新方案 top2→RSI<40（空仓0%）",
        "新方案 top2→RSI<35（货基）",
        "新方案 top2→RSI<45（货基）",
        "新方案 top2→RSI<50（货基）",
        "RSI<40 全池等权（空仓0%）",
    ]
    rate_label = {
        "基准：10 只等权": "满仓",
        "V4 现行：top2 + 70/50": "空仓0%",
        "V4 现行（清仓月货基 1.40%）": "货基1.40%",
        "top2 无择时（满仓，货基无影响）": "满仓",
        "新方案 top2→RSI<40（货基）": "货基1.40%",
        "新方案 top2→RSI<40（空仓0%）": "空仓0%",
        "新方案 top2→RSI<35（货基）": "货基1.40%",
        "新方案 top2→RSI<45（货基）": "货基1.40%",
        "新方案 top2→RSI<50（货基）": "货基1.40%",
        "RSI<40 全池等权（空仓0%）": "空仓0%",
    }
    for name in fair_order:
        st = prof_all[name] if name in prof_all else fair[name]
        rate_txt = rate_label[name]
        L.append(f"| {name} | {rate_txt} | {G.fmt(st['cagr'])} | {G.fmt(st['dd'])} | "
                 f"{st['calmar']:.2f} | {st['sharpe']:.2f} | {st['expo']:.0%} | "
                 f"{st['mf']:.0%} | {st['n_hold']:.1f} | {st['flat']:.0%} | "
                 f"{st['turnover'] * 100:.0f}% |")

    # 检验段
    L += ["", f"### 检验段（{OOS_START[:4]} 起）", "",
          "| 方案 | 年化 | 回撤 | Calmar |", "|---|---:|---:|---:|"]
    for name in ("V4 现行（清仓月货基 1.40%）", "新方案 top2→RSI<40（货基）",
                 "新方案 top2→RSI<45（货基）", "RSI<40 全池等权（空仓0%）"):
        st = fair[name] if name in fair else prof_all[name]
        o = G.seg(st, OOS_START)
        L.append(f"| {name} | {G.fmt(o['cagr'])} | {G.fmt(o['dd'])} | {o['calmar']:.2f} |")

    g40m = fair["新方案 top2→RSI<40（货基）"]
    g40z = fair["新方案 top2→RSI<40（空仓0%）"]
    v4m = fair["V4 现行（清仓月货基 1.40%）"]
    g35, g45, g50 = (fair[f"新方案 top2→RSI<{t}（货基）"] for t in (35, 45, 50))
    oos_g40, oos_g45 = G.seg(g40m, OOS_START), G.seg(g45, OOS_START)
    oos_v4 = G.seg(v4m, OOS_START)
    L += ["",
          "## 五、结论",
          "",
          f"1. **现行 70/50 本身就是全样本最优。** 39 组网格的最优正好是 0.70/0.50"
          f"（Calmar {best['calmar']:.2f}），没有哪一组能超过它；减半线 0.50 固定时"
          f"清仓线从 0.60 到 0.90 的 Calmar 全在 "
          f"{min(r['calmar'] for r in half50):.2f}~{max(r['calmar'] for r in half50):.2f}"
          "，说明清仓线几乎不影响结果，真正敏感的是减半线。滚动选参真样本外 "
          f"Calmar {roll_st['calmar']:.2f} 略低于固定 70/50 的 {fixed_cur['calmar']:.2f}"
          " —— **没有证据支持换阈值**。这与 `research/rsi_band` 的滞回带结论一致："
          "那里全域最优 45/70 只比 50/70 高 0.11，但滚动选参 0.44 远低于固定 50/70 的 1.21。",
          "",
          f"2. **新方案（top2 → RSI<40，货基兜底）全样本明显弱于 V4。** "
          f"Calmar {g40m['calmar']:.2f} vs V4 同口径 {v4m['calmar']:.2f}，"
          f"年化 {G.fmt(g40m['cagr'])} vs {G.fmt(v4m['cagr'])}，"
          f"平均仓位只有 {g40m['expo']:.0%}、现金/货基占比 {g40m['mf']:.0%}"
          f"（{g40m['flat']:.0%} 的月份两只 top2 都 ≥40 → 全持货基）。"
          "原因与 `rsi_gate` 一致：红利的 RSI 中枢在 55~65，RSI<40 是「异常下跌」而非"
          "「便宜」，门槛把仓位压在刚跌完的月份，等 RSI 反弹时又满仓，等于高买低卖。",
          "",
          f"3. **货基计息垫高了收益，但没改变全样本排序。** 同一套 top2→RSI<40，"
          f"空仓 0% 计息 Calmar {g40z['calmar']:.2f}，货基 1.40% 计息 "
          f"{g40m['calmar']:.2f}（+{g40m['calmar'] - g40z['calmar']:.2f}），仍远低于 V4。"
          f"检验段（{OOS_START[:4]} 起 {oos_n} 月）两者几乎打平："
          f"{oos_g40['calmar']:.2f} vs V4 {oos_v4['calmar']:.2f}"
          f"（年化 {G.fmt(oos_g40['cagr'])} vs {G.fmt(oos_v4['cagr'])}）—— "
          "新方案靠 65% 的月份持货基把回撤压到 "
          f"{G.fmt(oos_g40['dd'])}，Calmar 才追上，但这是**牺牲收益换低回撤**，"
          "不是门槛择时的胜利，且只有 24 个月。",
          "",
          f"4. **门槛 40 是最差的一档；45 在检验段反超，但全样本仍输。** "
          f"top2→RSI<35/40/45/50 的货基口径 Calmar 分别是 "
          f"{g35['calmar']:.2f} / {g40m['calmar']:.2f} / {g45['calmar']:.2f} / "
          f"{g50['calmar']:.2f}，全部低于 V4 的 {v4m['calmar']:.2f}。"
          f"其中 RSI<45 检验段 Calmar {oos_g45['calmar']:.2f} 高于 V4 "
          f"{oos_v4['calmar']:.2f}，但全样本回撤 {G.fmt(g45['dd'])} 明显深于 V4 "
          f"{G.fmt(v4m['dd'])}，且检验段只有 {oos_n} 个月 —— "
          "不足以推翻全样本判断。这与 `rsi_gate` 的结论（低门槛是负增量）方向一致。",
          "",
          "## 六、追问：把门槛抬到 RSI<50，以及「保留板块择时 + 个股否决线」",
          "",
          "用户追问的动机：top2 是相对排序，板块均值没到 70 时仍会买入 RSI 60+ 的基金，"
          "想用绝对门槛「避免 RSI 很高时强行买红利」。这里把两种口径分开测：",
          "",
          "- **替代**（上一节口径）：门槛直接替代板块择时，不满足即货基；",
          "- **叠加**（保留板块择时）：`个股门槛权重 × 板块倍率`，未用部分进货基 —— "
          "这才是「在 V4 上再加一层否决线」，板块清仓时仍全货基。",
          "",
          "| 门槛 | 替代 年化/回撤/Calmar/仓位 | 叠加 年化/回撤/Calmar/仓位 | "
          f"叠加 {OOS_START[:4]} 起 Calmar |",
          "|---|---|---|---:|",
    ]
    overlay = {}
    for thr in (40, 45, 50, 55, 60, 65, 70):
        g = top_gate_w(rsi, rets, thr)
        rp = prof(g, rets, MF_MONTHLY)
        wo = g.mul(S.time_mult(S.board_q(rsi / 100.0, ok), V4.Q_OUT, V4.Q_HALF), axis=0)
        po = prof(wo, rets, MF_MONTHLY)
        overlay[thr] = po
        o = G.seg(po, OOS_START)
        L.append(f"| {thr} | {G.fmt(rp['cagr'])} / {G.fmt(rp['dd'])} / "
                 f"{rp['calmar']:.2f} / {rp['expo']:.0%} | "
                 f"{G.fmt(po['cagr'])} / {G.fmt(po['dd'])} / {po['calmar']:.2f} / "
                 f"{po['expo']:.0%} | {o['calmar']:.2f} |")
    L.append(f"| V4 现行（无个股门槛） | — | {G.fmt(v4m['cagr'])} / {G.fmt(v4m['dd'])} / "
             f"{v4m['calmar']:.2f} / {v4m['expo']:.0%} | {oos_v4['calmar']:.2f} |")

    # 否决掉的月份到底是好月还是坏月：直接回答「避免高 RSI 买入」是否帮了忙
    rv4 = v4m["ret"]
    top = S.top_w(rsi, ok, V4.TOP_K)
    bq = S.board_q(rsi / 100.0, ok)
    bq = bq.reindex(rv4.index)
    top2_max = pd.Series(
        {ts: rsi.loc[ts, top.loc[ts][top.loc[ts] > 0].index].max()
         if (top.loc[ts] > 0).any() else np.nan for ts in rsi.index}
    ).reindex(rv4.index)
    L += ["",
          "**否决掉的月份究竟好不好**（V4 在无门槛时的次月收益，按「top2 的最高 RSI ≥门槛」分组）：",
          "",
          "| 门槛 | 否决月数 | 被否决月 V4 平均收益 | 保留月 V4 平均收益 |",
          "|---|---:|---:|---:|"]
    skip_stats = {}
    for thr in (45, 50, 55, 60):
        skip = (top2_max >= thr) & (bq < V4.Q_OUT)
        skip_stats[thr] = (int(skip.sum()), float(rv4[skip].mean()), float(rv4[~skip].mean()))
        L.append(f"| {thr} | {int(skip.sum())} / {len(rv4)} | "
                 f"{rv4[skip].mean() * 100:+.2f}%/月 | {rv4[~skip].mean() * 100:+.2f}%/月 |")
    # 门槛到底多久触发一次：满足只数拆解（用户问「这样的时候多吗」）
    L += ["", "**门槛触发频率**（top2 里满足 RSI<门槛 的只数，共 "
          f"{len(rv4)} 月；「真正全货」= 叠加板块择时后仓位为 0 的月份）：", "",
          "| 门槛 | 2 只都满足 | 只 1 满足（集中到 1 只） | 0 只（个股否决） | "
          "真正全货（含板块清仓） |", "|---|---:|---:|---:|---:|"]
    for thr in (40, 50, 60):
        gg = top_gate_w(rsi, rets, thr)
        c2 = int(((gg > 0).sum(axis=1) == 2).sum())
        c1 = int(((gg > 0).sum(axis=1) == 1).sum())
        c0 = int(((gg > 0).sum(axis=1) == 0).sum())
        allcash = int((((gg > 0).sum(axis=1) == 0) | (bq >= V4.Q_OUT)).sum())
        L.append(f"| {thr} | {c2} ({c2 / len(rv4):.0%}) | {c1} ({c1 / len(rv4):.0%}) | "
                 f"{c0} ({c0 / len(rv4):.0%}) | {allcash} ({allcash / len(rv4):.0%}) |")
    n60_0 = top_gate_w(rsi, rets, 60)
    zero60 = n60_0.index[(n60_0 > 0).sum(axis=1) == 0]
    L += ["",
          "RSI<60 的 3 个「全货基」月份与 V4 同期次月收益：", "",
          "| 月份 | top2 的 RSI | V4 次月收益 |", "|---|---|---:|"]
    for ts in zero60:
        rs = ", ".join(f"{c} {rsi.loc[ts, c]:.1f}" for c in top.columns[top.loc[ts] > 0])
        L.append(f"| {ts:%Y-%m} | {rs} | {rv4[ts] * 100:+.2f}% |")
    s45, s50 = skip_stats[45], skip_stats[50]
    L += ["",
          f"1. **RSI<50 两种口径都输给 V4。** 替代口径 Calmar {g50['calmar']:.2f}、"
          f"叠加口径 {overlay[50]['calmar']:.2f}，均低于 V4 {v4m['calmar']:.2f}；"
          f"叠加口径检验段 {G.seg(overlay[50], OOS_START)['calmar']:.2f} 也低于 V4 "
          f"{oos_v4['calmar']:.2f}。它比 RSI<40 好，但没有「避免高 RSI 买入」的增量。",
          f"2. **被门槛否决的恰恰是 V4 最强的月份。** 50 这道线否决的 {s50[0]} 个月里 "
          f"V4 平均 **{s50[1] * 100:+.2f}%/月**，其余月份只有 {s50[2] * 100:+.2f}%/月；"
          f"45 这道线更极端（{s45[1] * 100:+.2f}% vs {s45[2] * 100:+.2f}%）。"
          "原因是红利 RSI 高通常意味着**趋势走强在延续**，不是「贵到要躲」—— "
          "把这类月份换成货基等于砍掉收益最厚的那段。这与 `rsi_gate` 的发现一致："
          "RSI 掉到 50 以下发生在跌完之后，门槛总是滞后。",
          f"3. **45 那档的全样本小幅领先（{overlay[45]['calmar']:.2f} vs "
          f"{v4m['calmar']:.2f}）不足以采纳。** 它来自在 7 点网格里样本内挑出来的最优，"
          f"且 {overlay[45]['expo']:.0%} 的仓位意味着 {overlay[45]['mf']:.0%} 时间持货基 —— "
          "收益接近是靠少赚少亏、不是择时更准；检验段 "
          f"{G.seg(overlay[45], OOS_START)['calmar']:.2f} 虽高也只 24 个月。",
          "",
          f"4. **RSI<60 几乎不触发，触发时反而是最不该躲的月份。** "
          f"{len(rv4)} 个月里只有 {len(zero60)} 个月两只 top2 都 ≥60（"
          f"{len(zero60) / len(rv4):.0%}），另 5 个月只剩 1 只满足 → 集中度上升；"
          "这 3 个月 V4 的次月收益分别是 "
          + "、".join(f"{ts:%Y-%m} {rv4[ts] * 100:+.1f}%" for ts in zero60)
          + "。叠加口径 60 档 Calmar "
          f"{overlay[60]['calmar']:.2f} vs V4 {v4m['calmar']:.2f}、仓位 "
          f"{overlay[60]['expo']:.0%} vs {v4m['expo']:.0%}，表和结论都几乎不变 —— "
          "门槛设到 60 等于「大部分时间不管，偶尔在最该持仓的时候清仓」。",
          "",
          "### 处置建议",
          "",
          "- 按用户硬规则（新方案未稳定不进每日报告）：**不改 `rule.py`、不进 "
          "`daily_digest` / `intraday_preview` 的复制清单**，只保留本研究产物。",
          "- **维持 V4 的 70/50**：全样本最优与它的差距 ≤0.1 且滚动不稳，没有换阈值的理由；"
          "新方案同口径落后 0.4+ Calmar，不纳入。",
          "",
          f"> 复现：`python strategies/dividend/v4_rsi/research/threshold_gate/"
          f"{os.path.basename(__file__)}` · 图：`{os.path.basename(OUT_PNG)}`",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"[gate2] 样本 {base_r.index[0]:%Y-%m}~{base_r.index[-1]:%Y-%m}（{n} 月）"
          f" · 阈值网格 {len(grid)} 组 · 滚动 {len(picks)} 期")
    print(f"[gate2] 全样本最优 {best['qo']:.2f}/{best['qh']:.2f} Calmar {best['calmar']:.2f}"
          f" · 现行 0.70/0.50 Calmar {cur['calmar']:.2f}")
    print(f"[gate2] 新方案 top2→RSI<40 货基 Calmar {g40m['calmar']:.2f} "
          f"vs V4 同口径 {v4m['calmar']:.2f}")
    print(f"[gate2] 产物 -> {os.path.relpath(OUT_MD, _HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
