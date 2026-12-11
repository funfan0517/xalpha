# -*- coding: utf-8 -*-
"""技术指标策略 · 变种 2：MACD + KDJ 波段战法 · 全池回测。

核心：只做「MACD 处于多头环境 + KDJ 金叉」，其余不做或快跑。
口诀：零轴上方金叉干，零轴下方全不沾；回踩不破是关键，背离破轴赶紧跑。

- 环境：`ENV="dif"`（默认）→ 只看 DIF>0；`ENV="both"` → DIF>0 **且** DEA>0（双线水上）。
- 入场：多头环境 且 KDJ 金叉（K 上穿 D），**可选**叠加三个过滤（各自独立开关）：
        `USE_PULLBACK` 未创 PULLBACK_N 日新高、`USE_MA_SUPPORT` 收盘>MA{SUPPORT_MA}、
        `VOL_MODE` 量能方向（`shrink`=5日均量<20日均量；`expand`=5日均量>VOL_RATIO×20日均量；
        2026-12-11 起默认 `off` 不筛量能，与 vol_legs V22 的关闭决定同步）。
        三个全关 = 教学图第 1 种组合的原始口径。
- 离场：任一线跌破零轴即走（`env="dif"` 时即 DIF 跌破 0）。
- 持有：持仓中水上 KDJ 死叉不动（对应第 2 种「短期回调可持有」）。

参数配比由 `research/param_sweep/_param_sweep.py` 全因子扫描确定，结论见
`research/param_sweep/_param_sweep_report.md`。

未量化项：顶背离（主观信号）；「放量跌破零轴」由「破轴」一并覆盖。

本脚本**复用基线** ../../backtest.py 的引擎与 5 个基础策略（只读导入，不修改基线文件），
额外加入本变种并与之对照；产物落在本目录 backtest/ 下。模拟结果，非投资建议。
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

VARIANT = "MACD+KDJ"
# ---- 参数（默认值由 research/param_sweep 全因子扫描得出，见该目录报告）----
ENV = "dif"           # "dif"=只看 DIF>0（默认，2026-12-10 按扫描最优）；"both"=DIF>0 且 DEA>0（双线水上）
PULLBACK_N = 10       # 回踩判定窗口: 收盘 < 近 N 日最高 = 未创新高(回踩)
SUPPORT_MA = 20       # 不破支撑: 收盘 > MA{SUPPORT_MA}
USE_PULLBACK = False  # 回踩过滤开关（扫描结论：负贡献，默认关）
USE_MA_SUPPORT = True # MA 支撑过滤开关（唯一正贡献项，默认留）
VOL_MODE = "off"      # 量能过滤："off" 不筛（2026-12-11 用户要求去掉量能筛选，与 vol_legs V22 一致）/ "shrink" 缩量 / "expand" 放量
VOL_RATIO = 1.0       # 放量强度阈值（仅 VOL_MODE="expand" 生效）


def describe(pullback_n=PULLBACK_N, support_ma=SUPPORT_MA, env=ENV,
             use_pullback=USE_PULLBACK, use_ma_support=USE_MA_SUPPORT,
             vol_mode=VOL_MODE, vol_ratio=VOL_RATIO):
    """按实际参数生成入场/离场文案（报告与扫描共用，避免两处口径打架）。"""
    env_txt = "DIF>0 且 DEA>0（双线水上）" if env == "both" else "DIF>0（零轴上方）"
    conds = []
    if use_pullback:
        conds.append(f"未创{pullback_n}日新高（回踩）")
    if use_ma_support:
        conds.append(f"收盘>MA{support_ma}")
    if vol_mode == "shrink":
        conds.append("5日均量<20日均量（缩量）")
    elif vol_mode == "expand":
        conds.append(f"5日均量>{vol_ratio:g}×20日均量（放量）")
    if conds:
        buy = f"{env_txt}且 {' 且 '.join(conds)} 且 KDJ 金叉（K 上穿 D）"
    else:
        buy = f"{env_txt}且 KDJ 金叉（K 上穿 D）—— 无附加过滤"
    sell = ("任一线跌破零轴即走（DIF 领先，实际多为 DIF 破轴）" if env == "both"
            else "DIF 跌破 0（破轴即走）") + "；持仓中水上 KDJ 死叉不动（短期回调可持有）"
    return buy, sell


def build_variant(close, r, pullback_n=PULLBACK_N, support_ma=SUPPORT_MA, env=ENV,
                  use_pullback=USE_PULLBACK, use_ma_support=USE_MA_SUPPORT,
                  vol_mode=VOL_MODE, vol_ratio=VOL_RATIO):
    """多头环境 + KDJ 金叉（可选叠加回踩/MA/量能过滤）买入；跌破零轴卖出。

    env="both"：DIF>0 且 DEA>0 才算多头环境（双线水上），任一线跌破 0 即离场。
    vol_mode="shrink" 要缩量（5均量<20均量）；"expand" 要放量（5均量>20均量×vol_ratio）。
    三个过滤全关 = 纯「水上金叉做多」，即教学图第 1 种组合的原始口径。
    """
    n = len(close)
    close = np.asarray(close, dtype=float)
    dif, dea = base._arr(r["DIF"]), base._arr(r["DEA"])
    k, d = base._arr(r["K"]), base._arr(r["D"])

    if use_ma_support:
        key = "MA%d" % support_ma
        if key not in r:
            raise KeyError(f"指标库缺少 {key} 列，无法启用 MA{support_ma} 支撑过滤")
        support = base._arr(r[key])
    else:
        support = None

    if vol_mode in ("shrink", "expand"):
        vol = base._arr(r["volume"])
        vma5 = pd.Series(vol).rolling(5).mean().to_numpy()
        vma20 = pd.Series(vol).rolling(20).mean().to_numpy()
    else:
        vma5 = vma20 = None

    hi = pd.Series(close).rolling(pullback_n).max().to_numpy() if use_pullback else None

    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if np.isnan(dif[t]) or np.isnan(dea[t]) or np.isnan(k[t]) or np.isnan(d[t]) \
                or np.isnan(k[t - 1]) or np.isnan(d[t - 1]):
            sig[t] = p
            continue
        water = dif[t] > 0 and (dea[t] > 0 if env == "both" else True)
        if p == 0:
            ok = water and k[t] > d[t] and k[t - 1] <= d[t - 1]   # KDJ 金叉
            if ok and use_pullback:
                ok = not np.isnan(hi[t]) and close[t] < hi[t]      # 未创新高 = 回踩
            if ok and use_ma_support:
                ok = not np.isnan(support[t]) and close[t] > support[t]
            if ok and vol_mode == "shrink":
                ok = not np.isnan(vma20[t]) and vma5[t] < vma20[t]
            if ok and vol_mode == "expand":
                ok = not np.isnan(vma20[t]) and vma5[t] > vma20[t] * vol_ratio
            if ok:
                p = 1
        elif dif[t] < 0 or (env == "both" and dea[t] < 0):        # 破轴即走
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
              "KDJ": "#27c", "BOLL": "#93c", VARIANT: "#0a7"}
    for kk in ["BH"] + base.STRAT + [VARIANT]:
        if kk in curves:
            ax.plot(x, curves[kk], label=("买入持有" if kk == "BH" else kk),
                    color=colors.get(kk), linewidth=1.4)
    ax.set_title(f"{code} · MACD+KDJ 变种 vs 基础策略 vs 买入持有（净值, 起=1）")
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

    with open(os.path.join(OUTDIR, "_v2_macd_kdj_results.jsonl"), "w", encoding="utf-8") as f:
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

    buy_desc, sell_desc = describe()
    L = [
        "# 技术指标策略 · 变种 2：MACD + KDJ 波段战法 · 全池回测",
        "> 全池场内 ETF · 各自最长可用历史（指标预热后）· 仓位比例 0%~100% · "
        "信号 T 日收盘出、**T+1 日收盘成交** · 单边 5bp + 空仓货基 1.40% · 年化按 365 日历日 · 夏普 rf=0",
        "",
        "## 策略规则（当前默认参数）",
        "",
        f"- **环境**：{('DIF>0 且 DEA>0（双线水上）' if ENV == 'both' else 'DIF>0（零轴上方）')}",
        f"- **入场**：{buy_desc}",
        f"- **离场**：{sell_desc}",
        f"- **开关状态**：`ENV={ENV}` · `USE_PULLBACK={USE_PULLBACK}`(N={PULLBACK_N}) · "
        f"`USE_MA_SUPPORT={USE_MA_SUPPORT}`(MA{SUPPORT_MA}) · `VOL_MODE={VOL_MODE}`(×{VOL_RATIO:g})",
        "- **只做其一**：仅第 1 种组合（水上 + KDJ 金叉）；水下金叉一律不做（管住手）。",
        "",
        "> 说明：顶背离为主观信号，未纳入量化；「放量跌破零轴」由「破轴」一并覆盖。",
        "> 参数配比由 `research/param_sweep/_param_sweep.py` 全因子扫描确定，对照表见同目录报告。",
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

    with open(os.path.join(OUTDIR, "_v2_macd_kdj_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    _plot(dates_ref, curves, os.path.join(OUTDIR, f"_v2_macd_kdj_{REF}.png"), REF)
    print("报告:", os.path.join(OUTDIR, "_v2_macd_kdj_report.md"))
    print("结果:", os.path.join(OUTDIR, "_v2_macd_kdj_results.jsonl"))


if __name__ == "__main__":
    main()
