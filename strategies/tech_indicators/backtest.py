# -*- coding: utf-8 -*-
"""技术指标五大策略（MA / VOL / MACD / KDJ / BOLL）· 全池回测。

标的池：data/reference/_universe.md 前四类的 54 只场内 ETF（见 _pool.py）。
行情源：data/market/_indicators_hist.json（MA/MACD/KDJ/BOLL/VOL） + data/market/_long_klines.json（市价收盘价）。

**策略本体不在本文件**：五条单指标规则分别落在 `v11_ma/` / `v12_vol/` / `v13_macd/` /
`v14_kdj/` / `v15_boll/` 的 `rule.py`（各变种的 `backtest.py` 可单独跑并出各自报告）。
本文件只做三件事：**按名分发规则**（`signal()` / `build_signals()`）、**回测与统计**、
以及五大策略并排对照报告。

口径（2026-12-10 二次统一，权威源 `_cost.py`）：
- 目标仓位为**比例 0%~100%**；事件型信号取 0% 或 100% 两端；`sig[t]` 第 t 日收盘算出，
  **第 t+1 日收盘成交**（`pos[t] = sig[t-1]`），收益按 `pos[t-1] * ret[t]` 计；
- 单边成本 **5bp**（按 `|Δw|` 计），空仓部分按货基 **1.40% 年化逐日计息**（365 日历日折算）；
- 年化收益 / 波动 / 夏普 / Calmar 一律按 **365 日历日**，无风险利率按 0 计；
- 信号仅用当日及之前的指标（无未来函数）；
- 每只标的从其自身最长可用历史起算（指标预热完成后），样本起点不作统一。

产物（相对本文件）：
- backtest/_tech_indicators_report.md
- backtest/_tech_indicators_results.jsonl
- backtest/_tech_indicators_510300.png

模拟结果，非投资建议。
"""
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
_ROOT = os.path.dirname(os.path.dirname(_HERE))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
if os.path.join(_ROOT, "data", "tools") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "data", "tools"))
if _HERE not in sys.path:                       # 供 _pool 同目录导入
    sys.path.insert(0, _HERE)

from pipeline.bt_stats import trade_stats, section_lines, pct  # noqa: E402
import _refresh_data  # noqa: E402  公用行情刷新器(data/tools/)
import _pool  # noqa: E402  家族标的池（data/reference/_universe.md 前四类）
import _cost  # noqa: E402  家族统一口径（成本/货基/365 日历日/仓位 0~100%）

DATA = os.path.join(_ROOT, "data")
OUTDIR = os.path.join(_HERE, "backtest")
ANN = int(_cost.DAYS_PER_YEAR)
RF = 0.0
WARMUP = 60
COHORT_2015 = "2015-01-06"
FEE_SIDE = _cost.FEE_SIDE
CASH_PER_BAR = _cost.CASH_PER_BAR

# ★ 执行口径（2026-12-10 全家族统一）：信号 T 日收盘出，T+1 日收盘成交。
#   1 = 延后 1 个交易日成交；0 = 旧的「信号日收盘价同时做信号与成交价」口径
#   （实盘不可执行，仅用于和历史产物对账，勿回退）。
EXEC_LAG = 1

STRAT = ["MA", "VOL", "MACD", "KDJ", "BOLL"]
STRAT_DESC = {
    "MA": "收盘上穿 MA20(生命线) 且价 > MA60(牛熊线) 买入；收盘下穿 MA20 卖出",
    "VOL": "收盘>MA20 且量>5日均量（MA20 顺势+放量）买入；收盘<MA20 或缩量卖出",
    "MACD": "DIF>0 且 DIF>DEA（零轴上金叉状态）买入；DIF<0 或 DIF<DEA 卖出",
    "KDJ": "收盘>MA20 且 K>D（MA20 顺势过滤）买入；收盘<MA20 或 K<D 卖出",
    "BOLL": "收盘≥上轨 且 带宽(5日)放大买入；收盘<中轨卖出",
    "RSI": "RSI14>50 且 收盘>MA60（强势区+牛熊线）买入；RSI14<50 或 收盘<MA60 卖出",
}


def _arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def load():
    """读取指标库与行情库；执行前先确保本地行情为最新（公用刷新器）。

    标的池按 `_pool.py` 过滤 —— 只保留 `data/reference/_universe.md` **前四类**的场内标的
    （2026-10-28 起；此前是内池全部 55 只，多出来的 `511260 十年国债ETF` 属第六类·债券）。
    """
    try:
        _refresh_data.ensure_fresh()
    except Exception as e:  # noqa
        print(f"[行情] 刷新检查失败，沿用本地数据：{type(e).__name__}: {e}")
    ind = json.load(open(os.path.join(DATA, "market", "_indicators_hist.json"), encoding="utf-8"))
    ind.pop("_meta", None)
    lk = json.load(open(os.path.join(DATA, "market", "_long_klines.json"), encoding="utf-8"))
    allow = _pool.allowed_codes()
    dropped = sorted(set(ind) - allow)
    ind = {k: v for k, v in ind.items() if k in allow}
    if dropped:
        print(f"[池] 前四类过滤：剔除 {len(dropped)} 只（{' '.join(dropped)}），"
              f"剩 {len(ind)} 只")
    return ind, lk


# ★ 五个单指标策略的**规则本体已迁到各自变种目录**（v11~v15 的 rule.py）。
#   本引擎只做「按名分发 + 回测/统计」：这样 MA/VOL/MACD/KDJ/BOLL 各有一个变种目录承载，
#   而其它变种、compare.py、每日建议仍复用同一份实现（不会出现两套规则）。
BASELINE = {"MA": "v11_ma", "VOL": "v12_vol", "MACD": "v13_macd",
            "KDJ": "v14_kdj", "BOLL": "v15_boll"}
_rules = {}


def _rule(key):
    """按名载入基线规则模块（登记到 sys.modules，保证全局只有一份实现）。"""
    m = _rules.get(key)
    if m is not None:
        return m
    d = BASELINE[key]
    name = "_ti_rule_" + d
    m = sys.modules.get(name)
    if m is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, d, "rule.py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    _rules[key] = m
    return m


def signal(key, close, r):
    """单个基线策略的目标仓位序列（0/1，逐日因果）。"""
    return _rule(key).signal(close, r)


def build_signals(close, r):
    """按 5 条规则生成目标仓位序列（0/1，逐日因果）—— 实现见 v11~v15 的 rule.py。"""
    return {s: _rule(s).signal(close, r) for s in STRAT}


def _metrics(eq, trades, dates=None):
    eq = np.asarray(eq, dtype=float)
    m = _cost.perf(eq, dates=dates, periods=ANN)
    ts = trade_stats(trades)
    m.update({"dd": m["mdd"], "n": ts["n"], "win_rate": ts["win_rate"],
              "avg_win": ts["avg_win"], "avg_loss": ts["avg_loss"],
              "payoff": ts["payoff"], "profit_factor": ts["profit_factor"]})
    return m


def _trades_log(sig, close, dates, code, s, fee=FEE_SIDE):
    n = len(close)
    trades, entry = [], None
    k = (1.0 - fee) ** 2                            # 建/平各付一次单边费

    def _ret(i, j):
        return close[j] / close[i] * k - 1.0

    for t in range(s, n):
        if entry is None and sig[t] > 0:
            entry = t
        elif entry is not None and sig[t] <= 0:
            trades.append({"code": code, "entry_date": dates[entry], "exit_date": dates[t],
                           "bars": t - entry, "ret": _ret(entry, t)})
            entry = None
    if entry is not None:
        trades.append({"code": code, "entry_date": dates[entry], "exit_date": dates[-1],
                       "bars": (n - 1) - entry, "ret": _ret(entry, n - 1)})
    return trades


def backtest(close, sig, dates, code, s=WARMUP):
    """仓位比例回测（T 日收盘出信号 → T+1 日收盘成交）。

    `sig[t]` = 第 t 日收盘算出的目标仓位比例（0~1）；`pos[t] = sig[t-EXEC_LAG]`
    = 第 t 日收盘成交后实际持有比例。每段收益：
    `w*r + (1-w)*cash_daily - |Δw|*fee`，换手费记在成交日。
    """
    n = len(close)
    sig = np.asarray(sig, dtype=float).ravel()
    lag = max(int(EXEC_LAG), 0)
    pos = np.zeros(n, dtype=float)
    if n > s + lag:
        pos[s + lag:] = np.clip(sig[s:n - lag], 0.0, 1.0)   # 仓位比例 0~100%
    eq = [1.0]
    for t in range(s + 1, n):
        w_prev = pos[t - 2] if t >= 2 else 0.0
        w = pos[t - 1]
        r = close[t] / close[t - 1] - 1
        step = 1.0 + w * r + (1.0 - w) * CASH_PER_BAR - abs(w - w_prev) * FEE_SIDE
        eq.append(eq[-1] * step)
    trades = _trades_log(pos, close, dates, code, s)
    m = _metrics(eq, trades, dates=dates[s:])
    m["exposure"] = float(np.mean(pos[s:n]))
    return m, eq, trades


def backtest_bh(close, dates, code, s=WARMUP):
    n = len(close)
    eq = [1.0 if t == s else (1.0 - FEE_SIDE) * close[t] / close[s] for t in range(s, n)]
    trades = [{"code": code, "entry_date": dates[s], "exit_date": dates[-1],
               "bars": (n - 1) - s, "ret": close[-1] / close[s] * (1.0 - FEE_SIDE) - 1.0}]
    m = _metrics(eq, trades, dates=dates[s:])
    m["exposure"] = 1.0
    return m, eq


def _agg(rows):
    ann = np.array([r["m"]["ann"] for r in rows])
    dd = np.array([r["m"]["dd"] for r in rows])
    sh = np.array([r["m"]["sharpe"] for r in rows])
    exp = np.array([r["m"]["exposure"] for r in rows])
    beat_ret = np.mean([r["m"]["ann"] > r["bh"]["ann"] for r in rows])
    beat_dd = np.mean([abs(r["m"]["dd"]) < abs(r["bh"]["dd"]) for r in rows])
    pooled = trade_stats([t for r in rows for t in r["trades"]])
    return {"ann": float(np.median(ann)), "dd": float(np.median(dd)),
            "sharpe": float(np.median(sh)), "exposure": float(np.median(exp)),
            "beat_ret": float(beat_ret), "beat_dd": float(beat_dd),
            "pooled": pooled, "n_funds": len(rows)}


def _md(strat_rows):
    """strat_rows: {strat: rows} -> md 汇总行。"""
    L = []
    for s in STRAT:
        a = _agg(strat_rows[s])
        L.append(f"| {s} | {pct(a['ann'])} | {pct(a['dd'])} | {a['sharpe']:.2f} | "
                 f"{a['exposure']:.0%} | {a['beat_ret']:.0%} | {a['beat_dd']:.0%} | "
                 f"{a['pooled']['n']} | {pct(a['pooled']['win_rate'])} |")
    return L


def main():
    ind, lk = load()
    results = {s: [] for s in STRAT}
    REF = _pool.rows()[0]["code"]          # 代表标的：池内第一只（2026-12-11 起池为第三类 31 只）
    equity_ref = None
    dates_ref = None

    for code, r in ind.items():
        if code not in lk:
            continue
        close = _arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= WARMUP + 2:
            continue
        sigs = build_signals(close, r)
        bh, bh_eq = backtest_bh(close, dates, code)

        for s in STRAT:
            m, eq, trades = backtest(close, sigs[s], dates, code)
            results[s].append({"code": code, "m": m, "bh": bh, "trades": trades})
            if code == REF:
                equity_ref = equity_ref or {}
                equity_ref[s] = eq

        if code == REF:
            dates_ref = dates[WARMUP:]
            equity_ref["BH"] = bh_eq

    os.makedirs(OUTDIR, exist_ok=True)

    # JSONL 逐基金逐策略
    with open(os.path.join(OUTDIR, "_tech_indicators_results.jsonl"), "w", encoding="utf-8") as f:
        for s in STRAT:
            for row in results[s]:
                f.write(json.dumps({
                    "code": row["code"], "strategy": s,
                    "ann": round(row["m"]["ann"], 4), "dd": round(row["m"]["dd"], 4),
                    "sharpe": round(row["m"]["sharpe"], 3), "exposure": round(row["m"]["exposure"], 3),
                    "n_trades": row["m"]["n"], "win_rate": round(row["m"]["win_rate"], 4),
                    "bh_ann": round(row["bh"]["ann"], 4), "bh_dd": round(row["bh"]["dd"], 4),
                }, ensure_ascii=False) + "\n")

    # 长历史子样本
    cohort = {s: [row for row in results[s] if row["code"] in
                  {c for c in ind if lk[c]["dates"][0] <= COHORT_2015}] for s in STRAT}

    L = [
        "# 技术指标五大策略 · 全池回测",
        f"> {len(results['MA'])} 只场内 ETF（_universe.md 前四类）· 各自最长可用历史（指标预热后）· 仓位比例 0%~100% · "
        f"信号 T 日收盘出、**T+1 日收盘成交** · 单边 5bp + 空仓货基 1.40% · 年化按 365 日历日 · 夏普 rf=0",
        "",
        "## 策略规则",
        "",
        "| 策略 | 规则 |",
        "|---|---|",
    ]
    for s in STRAT:
        L.append(f"| {s} | {STRAT_DESC[s]} |")

    L += [
        "",
        f"## 全池汇总（中位数 · {len(results['MA'])} 只）",
        "",
        "| 策略 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 跑赢买入持有 | 回撤更小 | 总交易 | 合计胜率 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    L += _md(results)
    bh_ann = np.median([r["bh"]["ann"] for r in results["MA"]])
    bh_dd = np.median([r["bh"]["dd"] for r in results["MA"]])
    bh_sh = np.median([r["bh"]["sharpe"] for r in results["MA"]])
    L.append(f"| 买入持有(基准) | {pct(bh_ann)} | {pct(bh_dd)} | {bh_sh:.2f} | 100% | — | — | 1 | — |")

    L += [
        "",
        f"## 长历史子样本（2015 起 · {len(cohort['MA'])} 只 · 约 10.7 年）",
        "",
        "| 策略 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 跑赢买入持有 | 回撤更小 | 总交易 | 合计胜率 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    L += _md(cohort)
    c_bh_ann = np.median([r["bh"]["ann"] for r in cohort["MA"]])
    c_bh_dd = np.median([r["bh"]["dd"] for r in cohort["MA"]])
    c_bh_sh = np.median([r["bh"]["sharpe"] for r in cohort["MA"]])
    L.append(f"| 买入持有(基准) | {pct(c_bh_ann)} | {pct(c_bh_dd)} | {c_bh_sh:.2f} | 100% | — | — | 1 | — |")

    # 代表标的（池内第一只）
    L += ["", f"## 代表标的：{REF}（池内第一只）", "",
          "| 口径 | 年化 | 最大回撤 | 夏普 | 总收益 | 卡玛比率 | 交易 | 胜率 | 盈亏比 |",
          "|---|---|---|---|---|---|---|---|---|"]
    row_map = {r["code"]: r for r in results["MA"]}
    bh = row_map[REF]["bh"]
    L.append(f"| 买入持有 | {pct(bh['ann'])} | {pct(bh['dd'])} | {bh['sharpe']:.2f} | "
             f"{pct(bh['total'])} | {bh['calmar']:.2f} | 1 | — | — |")
    for s in STRAT:
        m = {r["code"]: r for r in results[s]}[REF]["m"]
        L.append(f"| {s} | {pct(m['ann'])} | {pct(m['dd'])} | {m['sharpe']:.2f} | "
                 f"{pct(m['total'])} | {m['calmar']:.2f} | {m['n']} | {pct(m['win_rate'])} | {m['payoff']:.2f} |")

    # 全池分策略合并单笔统计
    for s in STRAT:
        pooled = trade_stats([t for r in results[s] for t in r["trades"]])
        L += section_lines(pooled, title=f"单笔交易统计（全池合并 · {s}）")

    L += ["",
          "> 口径：仓位比例 0%~100%；信号 T 日收盘出、T+1 日收盘成交（`EXEC_LAG=1`）；"
          "单边成本 5bp（按 |Δw| 计）、空仓部分按货基 1.40% 年化计息；单笔=建/平仓收盘价收益（已扣双边 5bp）；"
          "胜率=盈利笔数/总笔数；盈亏比=平均盈利/|平均亏损|；利润因子=总盈利/|总亏损|。"
          "年化/波动/夏普按 365 日历日折算，夏普 rf=0。**模拟结果，非投资建议。**"]

    with open(os.path.join(OUTDIR, "_tech_indicators_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    _plot_510300(dates_ref, equity_ref,
                 os.path.join(OUTDIR, f"_tech_indicators_{REF}.png"), REF)

    print("报告:", os.path.join(OUTDIR, "_tech_indicators_report.md"))
    print("结果:", os.path.join(OUTDIR, "_tech_indicators_results.jsonl"))


def _plot_510300(dates, curves, path, code="池内代表"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用, 跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    x = pd.to_datetime(dates)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {"BH": "#888", "MA": "#d33", "VOL": "#e90", "MACD": "#2a2",
              "KDJ": "#27c", "BOLL": "#93c"}
    for k in ["BH"] + STRAT:
        if k in curves:
            ax.plot(x, curves[k], label=("买入持有" if k == "BH" else k),
                    color=colors.get(k), linewidth=1.4)
    ax.set_title(f"{code} · 五大指标策略 vs 买入持有（净值, 起=1）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("图:", path)


if __name__ == "__main__":
    main()
