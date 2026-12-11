# -*- coding: utf-8 -*-
"""技术指标策略 · 变种 4：BOLL_KDJ_MACD（网上「黄金三角」版）· 全池回测。

按网上流传的「用 MACD 定方向、BOLL 框范围、KDJ 抓时机、成交量验真伪」重写。
纯同日四条件在全池只有约 1 笔交易，故按「共振」的时序语义加确认窗，信号仍只用当日及以前数据：

- 买入：MACD 零轴上（DIF>0、DEA>0、HIST>0）且红柱近 3 日放大；BOLL 近 10 日曾回踩中轨、
  今收重新站上中轨且未超上轨、中轨 10 日上行；KDJ 近 3 日出现 K 上穿 D（不设 K 值区间）；
  近 3 日至少一天成交量 ≥ 前 5 日均量 × 1.5。
- 卖出（同日三共振）：红柱缩短（HIST>0 且今日<昨日）+ 收盘跌破 BOLL 中轨 +
  K 下穿 D（不设 K 值区间）。

MACD 顶/底背离、主力资金流、均线三金叉「黄金三角」形态均为主观/另一套战法，未纳入本版。
沿用基线引擎的 T+1 收盘成交、0~100% 仓位、单边 5bp、空仓货基 1.40% 口径；
产物落在本目录 backtest/ 下。模拟结果，非投资建议。
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)                    # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_PARENT))   # 仓库根

# 以独立命名载入基线引擎（不重写、不覆盖基线文件）
_spec = importlib.util.spec_from_file_location("ti_base", os.path.join(_PARENT, "backtest.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

DATA = base.DATA
OUTDIR = os.path.join(_HERE, "backtest")
COHORT_2015 = base.COHORT_2015
WARMUP = base.WARMUP

VARIANT = "BOLL_KDJ_MACD"
VOL_MULT = 1.5                      # 近 3 日至少一天量 ≥ 前 5 日均量 × 1.5
VOL_N = 5
CONFIRM_N = 3                       # 红柱/KDJ 金叉/放量的确认窗口
TREND_N = 10                        # 中轨上行 + 近 10 日回踩中轨
BUY_DESC = (f"MACD 零轴上(DIF>0 且 DEA>0)且红柱近{CONFIRM_N}日放大；BOLL 近{TREND_N}日曾回踩中轨、"
            f"今收重新站上中轨且未超上轨、中轨{TREND_N}日上行；"
            f"KDJ 近{CONFIRM_N}日 K上穿D（不设 K 值区间）；"
            f"近{CONFIRM_N}日至少一天量≥前{VOL_N}日均量×{VOL_MULT:g}")
SELL_DESC = (f"MACD 红柱缩短(HIST>0 且今日<昨日) 且 收盘跌破 BOLL 中轨 "
             f"且 KDJ K下穿D（不设 K 值区间，同日三共振）")


def build_variant(close, r, vol_mult=VOL_MULT, vol_n=VOL_N,
                  confirm_n=CONFIRM_N, trend_n=TREND_N):
    """网上「黄金三角」版：MACD 定方向 + BOLL 中轨支撑 + KDJ 时机 + 量能确认（带时序确认窗）。"""
    n = len(close)
    dif, dea, hist = base._arr(r["DIF"]), base._arr(r["DEA"]), base._arr(r["HIST"])
    k, d = base._arr(r["K"]), base._arr(r["D"])
    upper, mid, lower = base._arr(r["BOLL_UPPER"]), base._arr(r["BOLL_MID"]), base._arr(r["BOLL_LOWER"])
    vol = base._arr(r["volume"])

    vol_ref = pd.Series(vol).shift(1).rolling(vol_n, min_periods=vol_n).mean().to_numpy()
    vol_hot = pd.Series(np.where(vol_ref > 0, vol >= vol_mult * vol_ref, False)).rolling(
        confirm_n, min_periods=1).max().to_numpy() > 0
    kdj_cross = pd.Series((k > d) & (np.r_[np.nan, k[:-1]] <= np.r_[np.nan, d[:-1]])).rolling(
        confirm_n, min_periods=1).max().to_numpy() > 0
    touch_mid = pd.Series(close - mid).rolling(trend_n, min_periods=trend_n).min().shift(1).to_numpy() <= 0

    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        need = (dif[t], dea[t], hist[t], hist[t - confirm_n], k[t], d[t], k[t - 1], d[t - 1],
                upper[t], mid[t], mid[t - trend_n], vol[t], vol_ref[t])
        if t <= trend_n or any(np.isnan(x) for x in need):
            sig[t] = p
            continue

        buy_macd = (dif[t] > 0 and dea[t] > 0 and hist[t] > 0 and hist[t] > hist[t - confirm_n])
        buy_boll = (mid[t] <= close[t] <= upper[t] and mid[t] > mid[t - trend_n] and touch_mid[t])
        buy_kdj = bool(kdj_cross[t])
        buy_vol = bool(vol_hot[t])

        sell_macd = hist[t] > 0 and hist[t] < hist[t - 1]
        sell_boll = close[t] < mid[t]
        sell_kdj = k[t] < d[t] and k[t - 1] >= d[t - 1]

        if p == 0:
            if buy_macd and buy_boll and buy_kdj and buy_vol:
                p = 1
        elif sell_macd and sell_boll and sell_kdj:
            p = 0
        sig[t] = p
    return sig


def _row(label, a):
    return (f"| {label} | {base.pct(a['ann'])} | {base.pct(a['dd'])} | {a['sharpe']:.2f} | "
            f"{a['exposure']:.0%} | {a['beat_ret']:.0%} | {a['beat_dd']:.0%} | "
            f"{a['pooled']['n']} | {base.pct(a['pooled']['win_rate'])} |")


def _plot(dates, curves, path, code="池内代表"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    x = pd.to_datetime(dates)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {"BH": "#888", "MA": "#d33", "VOL": "#e90", "MACD": "#2a2",
              "KDJ": "#27c", "BOLL": "#93c", VARIANT: "#b50"}
    for kk in ["BH"] + base.STRAT + [VARIANT]:
        if kk in curves:
            ax.plot(x, curves[kk], label=("买入持有" if kk == "BH" else kk),
                    color=colors.get(kk), linewidth=1.4)
    ax.set_title(f"{code} · BOLL_KDJ_MACD（黄金三角版）vs 基础策略 vs 买入持有（净值, 起=1）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("图:", path)


def main():
    REF = base._pool.rows()[0]["code"]      # 代表标的：池内第一只
    ind, lk = base.load()
    var_rows = []
    baserows = {s: [] for s in base.STRAT}
    curves, dates_ref = {}, None

    for code, r in ind.items():
        close = base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= WARMUP + 2:
            continue
        bh, bh_eq = base.backtest_bh(close, dates, code)

        m, eq, trades = base.backtest(close, build_variant(close, r), dates, code)
        var_rows.append({"code": code, "m": m, "bh": bh, "trades": trades})

        sigs = base.build_signals(close, r)
        base_curves = {}
        for s in base.STRAT:
            m5, eq5, tr5 = base.backtest(close, sigs[s], dates, code)
            baserows[s].append({"code": code, "m": m5, "bh": bh, "trades": tr5})
            base_curves[s] = eq5

        if code == REF:
            dates_ref = dates[WARMUP:]
            curves = {"BH": bh_eq, VARIANT: eq}
            curves.update(base_curves)

    os.makedirs(OUTDIR, exist_ok=True)

    with open(os.path.join(OUTDIR, "_v4_boll_kdj_macd_results.jsonl"), "w", encoding="utf-8") as f:
        for row in var_rows:
            f.write(json.dumps({
                "code": row["code"], "strategy": VARIANT,
                "ann": round(row["m"]["ann"], 4), "dd": round(row["m"]["dd"], 4),
                "sharpe": round(row["m"]["sharpe"], 3), "exposure": round(row["m"]["exposure"], 3),
                "n_trades": row["m"]["n"], "win_rate": round(row["m"]["win_rate"], 4),
                "bh_ann": round(row["bh"]["ann"], 4), "bh_dd": round(row["bh"]["dd"], 4),
            }, ensure_ascii=False) + "\n")

    longset = {c for c in ind if lk[c]["dates"][0] <= COHORT_2015}
    cohort = [x for x in var_rows if x["code"] in longset]
    cbase = {s: [x for x in baserows[s] if x["code"] in longset] for s in base.STRAT}

    a_var, a_cvar = base._agg(var_rows), base._agg(cohort)
    a_base = {s: base._agg(baserows[s]) for s in base.STRAT}
    a_cbase = {s: base._agg(cbase[s]) for s in base.STRAT}
    bh_ann = np.median([x["bh"]["ann"] for x in var_rows])
    bh_dd = np.median([x["bh"]["dd"] for x in var_rows])
    bh_sh = np.median([x["bh"]["sharpe"] for x in var_rows])
    c_bh_ann = np.median([x["bh"]["ann"] for x in cohort])
    c_bh_dd = np.median([x["bh"]["dd"] for x in cohort])
    c_bh_sh = np.median([x["bh"]["sharpe"] for x in cohort])

    L = [
        "# 技术指标策略 · 变种 4：BOLL_KDJ_MACD（网上黄金三角版）· 全池回测",
        "> 全池场内 ETF · 各自最长可用历史（指标预热后）· 仓位比例 0%~100% · "
        "信号 T 日收盘出、**T+1 日收盘成交** · 单边 5bp + 空仓货基 1.40% · 年化按 365 日历日 · 夏普 rf=0",
        "",
        "## 策略规则（MACD 定方向 / BOLL 框范围 / KDJ 抓时机 / 成交量验真伪）",
        "",
        f"- **买入**：{BUY_DESC}",
        f"- **卖出**：{SELL_DESC}",
        f"- **量化映射**：MACD 背离/红柱主观判断 → 零轴上且 HIST 近{CONFIRM_N}日放大；BOLL 中轨支撑 → 近{TREND_N}日曾回踩中轨、今收站上中轨且中轨上行；"
        f"KDJ 时机 → 近{CONFIRM_N}日 K 上穿 D（不设 K 值区间）；"
        f"量能 → 近{CONFIRM_N}日至少一天量≥前{VOL_N}日均量×{VOL_MULT:g}。",
        "",
        "> 说明：纯同日四条件全池仅约 1 笔，故按「共振」的时序语义加确认窗，信号仍无未来函数；"
        "MACD 顶/底背离、均线三金叉「黄金三角」形态、主力资金流未纳入；卖出为同日三共振、不要求放量。",
        "",
        "## 全池汇总（中位数 · 全池）",
        "",
        "| 策略 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 跑赢买入持有 | 回撤更小 | 总交易 | 合计胜率 |",
        "|---|---|---|---|---|---|---|---|---|",
        _row(f"**{VARIANT}（变种）**", a_var),
    ]
    for s in base.STRAT:
        L.append(_row(s, a_base[s]))
    L.append(f"| 买入持有(基准) | {base.pct(bh_ann)} | {base.pct(bh_dd)} | {bh_sh:.2f} | 100% | — | — | 1 | — |")

    L += [
        "",
        f"## 长历史子样本（2015 起 · {len(cohort)} 只 · 约 10.7 年）",
        "",
        "| 策略 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 跑赢买入持有 | 回撤更小 | 总交易 | 合计胜率 |",
        "|---|---|---|---|---|---|---|---|---|",
        _row(f"**{VARIANT}（变种）**", a_cvar),
    ]
    for s in base.STRAT:
        L.append(_row(s, a_cbase[s]))
    L.append(f"| 买入持有(基准) | {base.pct(c_bh_ann)} | {base.pct(c_bh_dd)} | {c_bh_sh:.2f} | 100% | — | — | 1 | — |")

    L += ["", f"## 代表标的：{REF}（池内第一只）", "",
          "| 口径 | 年化 | 最大回撤 | 夏普 | 总收益 | 卡玛比率 | 交易 | 胜率 | 盈亏比 |",
          "|---|---|---|---|---|---|---|---|---|"]
    v510 = {x["code"]: x for x in var_rows}[REF]
    bh510, m510 = v510["bh"], v510["m"]
    L.append(f"| 买入持有 | {base.pct(bh510['ann'])} | {base.pct(bh510['dd'])} | {bh510['sharpe']:.2f} | "
             f"{base.pct(bh510['total'])} | {bh510['calmar']:.2f} | 1 | — | — |")
    L.append(f"| **{VARIANT}（变种）** | {base.pct(m510['ann'])} | {base.pct(m510['dd'])} | {m510['sharpe']:.2f} | "
             f"{base.pct(m510['total'])} | {m510['calmar']:.2f} | {m510['n']} | "
             f"{base.pct(m510['win_rate'])} | {m510['payoff']:.2f} |")
    for s in base.STRAT:
        m5 = {x["code"]: x for x in baserows[s]}[REF]["m"]
        L.append(f"| {s} | {base.pct(m5['ann'])} | {base.pct(m5['dd'])} | {m5['sharpe']:.2f} | "
                 f"{base.pct(m5['total'])} | {m5['calmar']:.2f} | {m5['n']} | "
                 f"{base.pct(m5['win_rate'])} | {m5['payoff']:.2f} |")

    pooled = base.trade_stats([t for x in var_rows for t in x["trades"]])
    L += base.section_lines(pooled, title=f"单笔交易统计（全池合并 · {VARIANT}）")
    L += ["", "> 口径：单笔=建/平仓收盘价收益（未计费用）。**模拟结果，非投资建议。**"]

    with open(os.path.join(OUTDIR, "_v4_boll_kdj_macd_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    _plot(dates_ref, curves, os.path.join(OUTDIR, f"_v4_boll_kdj_macd_{REF}.png"), REF)
    print("报告:", os.path.join(OUTDIR, "_v4_boll_kdj_macd_report.md"))
    print("结果:", os.path.join(OUTDIR, "_v4_boll_kdj_macd_results.jsonl"))


if __name__ == "__main__":
    main()
