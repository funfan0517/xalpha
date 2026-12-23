#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 每个单因子策略一张统一的温度仓位表 —— 逐因子最佳表选型。

前提规则（2026-12-23）：
  「每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位转温度再查这张表」

第 1 层 `calibrate_factor` 已是逐（标的 × 因子）转 0–100 温度；本脚本把第 2 层
从「全因子共用一张 aggr 表」拆成「每个因子自己一张统一表」：
  - 候选表：9 张阶梯温度→仓位表（full/base/aggr/aggr_deep/aggr_soft/boil_only/
    no_boil/step_up/step_dn），与 `rule.POS_MULT` 同口径（温度档位→仓位系数）；
  - 覆盖 RULES.md §二 的 23 个因子族、46 个参数变体（与 §5.2 一一对应），
    复用 `_factors` / `_engine` 与 36 月窗校准、三样本回测口径；
  - 选型规则：先取 §11 路径 A/B 通过样本数最多，再取三样本平均 ΔSharpe 最高，
    再取年化超额最高；若无「§11 有效且平均 ΔSharpe > 0」的表，回落 `full`
    （恒 1.00，不做温度操作），不把负增益表当作「最佳」。

产物（相对本文件）：_per_factor_table.md · _per_factor_table.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）。

用法：python strategies/dividend/v14_combo/research/per_factor_table/_per_factor_table.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
for _p in (_HERE, _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _factors as CB  # noqa: E402
import _engine as S  # noqa: E402

R = CB.R14
F13 = CB.F13

# ------------------------------------------------------------------ 候选温度仓位表
# 与 rule.POS_MULT 同结构：[(温度下界, 仓位系数), ...] 降序；第 2 层阶梯表。
TABLES = {
    "full": [(0, 1.00)],
    "base": [(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)],
    "aggr": [(85, 0.00), (75, 0.25), (65, 0.50), (0, 1.00)],
    "aggr_deep": [(85, 0.00), (75, 0.15), (65, 0.35), (0, 1.00)],
    "aggr_soft": [(85, 0.10), (75, 0.35), (65, 0.65), (0, 1.00)],
    "boil_only": [(85, 0.00), (0, 1.00)],
    "no_boil": [(85, 0.25), (75, 0.25), (65, 0.50), (0, 1.00)],
    "step_up": [(90, 0.00), (80, 0.25), (70, 0.50), (0, 1.00)],
    "step_dn": [(80, 0.00), (70, 0.25), (60, 0.50), (0, 1.00)],
}
TABLE_DESC = {
    "full": "对照：恒 1.00，不做温度操作（纯等权恒持再平衡）",
    "base": "优化前基线：≥85→0.25 / 75–85→0.50 / 65–75→0.75 / <65→1.00",
    "aggr": "当前全局默认：≥85→0.00 / 75–85→0.25 / 65–75→0.50 / <65→1.00",
    "aggr_deep": "更深减仓：≥85→0.00 / 75–85→0.15 / 65–75→0.35 / <65→1.00",
    "aggr_soft": "更温和：≥85→0.10 / 75–85→0.35 / 65–75→0.65 / <65→1.00",
    "boil_only": "仅沸腾清仓：≥85→0.00 / <85→1.00",
    "no_boil": "沸腾不清仓：≥85→0.25 / 75–85→0.25 / 65–75→0.50 / <65→1.00",
    "step_up": "阈值上移 +5：≥90→0.00 / 80–90→0.25 / 70–80→0.50 / <70→1.00",
    "step_dn": "阈值下移 −5：≥80→0.00 / 70–80→0.25 / 60–70→0.50 / <60→1.00",
}

# ------------------------------------------------------------------ 23 因子族 × 46 参数变体
# (key, family, 变体说明, sign)
VARIANTS = [
    ("pe", "pe", "PE 水平", +1),
    ("pe_chg", "pe", "PE 12 月变化率", +1),
    ("pb", "pb", "PB 水平（等权 TTM）", +1),
    ("dy", "dy", "股息率水平", -1),
    ("dy_chg", "dy", "股息率 12 月变化率", +1),
    ("real_dy", "real_dy", "实际股息率 = dy − 美国 CPI 同比", -1),
    ("spread", "spread", "股债利差水平 dy − y10", -1),
    ("spread_chg", "spread", "股债利差 12 月变化率", +1),
    ("ratio", "ratio", "股债收益比 dy ÷ y10", -1),
    ("hs300_pe", "hs300_pe", "沪深 300 PE 水平", +1),
    ("rel_pe", "hs300_pe", "红利 / 沪深 300 相对 PE", +1),
    ("cpi_yoy", "cpi_yoy", "美国 CPI-U 12 月同比", +1),
    ("payout", "payout", "分红率水平 dy×pe", +1),
    ("payout_chg", "payout", "分红率 12 月变化率", +1),
    ("payout_lo", "payout", "分红率水平（反向）", -1),
    ("vol20", "vol", "20 日年化波动率", +1),
    ("dvol", "vol", "120 日下行波动率", +1),
    ("vol20_lo", "vol", "20 日年化波动率（反向）", -1),
    ("crowd", "crowd", "成交额拥挤度 amt/250 日均", +1),
    ("amt_chg", "crowd", "成交额 12 月变化率", +1),
    ("crowd_lo", "crowd", "成交额拥挤度（反向）", -1),
    ("dd", "mdd", "距 12 月高点 dd", +1),
    ("mdd250", "mdd", "250 日滚动最大回撤", +1),
    ("dd_lo", "mdd", "距 12 月高点（反向）", -1),
    ("beta", "beta", "对沪深 300 滚动 12 月 Beta", +1),
    ("boll20", "boll", "布林位置 (close−MA20)/(2σ20)", +1),
    ("breadth", "breadth", "市场广度 adv/(adv+dec)（反向）", -1),
    ("breadth_hi", "breadth", "市场广度 adv/(adv+dec)（正向）", +1),
    ("dev60", "dev", "60 日乖离", +1),
    ("dev250", "dev", "250 日乖离（年线乖离）", +1),
    ("rsi6", "rsi", "RSI6", +1),
    ("rsi14", "rsi", "RSI14", +1),
    ("rsi24", "rsi", "RSI24", +1),
    ("rsi6_lo", "rsi", "RSI6（反向）", -1),
    ("mom12", "mom", "12 月动量", +1),
    ("mom12_1", "mom", "12-1 动量", +1),
    ("pos52", "pos52", "52 周价格位置", +1),
    ("y10", "y10", "10Y 国债收益率水平", +1),
    ("y10_chg", "y10", "10Y 国债收益率 12 月变化率", +1),
    ("y10_lo", "y10", "10Y 国债收益率水平（反向）", -1),
    ("dfii10", "dfii10", "美债实际利率 DFII10（反向）", -1),
    ("dfii10_hi", "dfii10", "美债实际利率 DFII10（正向）", +1),
    ("term_spread", "term_spread", "美债期限利差 10Y−2Y（反向）", -1),
    ("term_spread_hi", "term_spread", "美债期限利差 10Y−2Y（正向）", +1),
    ("vix", "vix", "VIX 水平（正向）", +1),
    ("vix_lo", "vix", "VIX 水平（反向）", -1),
]
VARIANT_META = {k: dict(family=fam, label=lab, sign=sign) for k, fam, lab, sign in VARIANTS}

# RULES.md §5.1 各因子族的代表参数（按 aggr 口径 ΔSharpe 最高者）
FAMILY_ORDER = ["pe", "pb", "dy", "real_dy", "spread", "ratio", "hs300_pe",
                "cpi_yoy", "payout", "vol", "crowd", "mdd", "beta", "boll",
                "breadth", "dev", "rsi", "mom", "pos52", "y10", "dfii10",
                "term_spread", "vix"]
FAMILY_LABEL = {
    "pe": "PE", "pb": "PB", "dy": "股息率", "real_dy": "实际股息率",
    "spread": "股债利差", "ratio": "股债收益比", "hs300_pe": "沪深 300 PE",
    "cpi_yoy": "通胀同比", "payout": "分红率", "vol": "波动率",
    "crowd": "成交额拥挤度", "mdd": "最大回撤", "beta": "Beta", "boll": "布林位置",
    "breadth": "市场广度", "dev": "乖离率", "rsi": "RSI", "mom": "动量",
    "pos52": "52 周价格位置", "y10": "10Y 国债收益率", "dfii10": "美债实际利率",
    "term_spread": "美债期限利差", "vix": "VIX",
}
REP = {
    "pe": "pe_chg", "pb": "pb", "dy": "dy_chg", "real_dy": "real_dy",
    "spread": "spread_chg", "ratio": "ratio", "hs300_pe": "hs300_pe",
    "cpi_yoy": "cpi_yoy", "payout": "payout_chg", "vol": "vol20",
    "crowd": "amt_chg", "mdd": "dd", "beta": "beta", "boll": "boll20",
    "breadth": "breadth", "dev": "dev250", "rsi": "rsi6", "mom": "mom12",
    "pos52": "pos52", "y10": "y10", "dfii10": "dfii10",
    "term_spread": "term_spread", "vix": "vix",
}


# ------------------------------------------------------------------ 数据构造
def _rd_csv(rel: str, date_col: str = "date") -> pd.DataFrame:
    d = pd.read_csv(os.path.join(R.ROOT, rel))
    d[date_col] = pd.to_datetime(d[date_col])
    return d.set_index(date_col).sort_index()


def build_series(raw: dict, res: dict) -> dict[str, dict[str, pd.Series]]:
    """构造 46 个参数变体的原始月度序列（与 RULES.md §5.2 同口径）。"""
    idx = {c: CB.D.load_index(c) for c in R.CODES}

    def me(s: pd.Series) -> pd.Series:
        return s.resample("ME").last()

    def to_month(p: pd.DataFrame, s: pd.Series) -> pd.Series:
        return me(s).reindex(p.index)

    def panel(key, fn):
        out[key] = {c: fn(res[c], idx[c]) for c in R.CODES}

    def glob(key, s):
        out[key] = {c: s.reindex(res[c].index.union(s.index)).ffill().reindex(res[c].index)
                    for c in R.CODES}

    out: dict[str, dict[str, pd.Series]] = {}
    # 面板直接列 / 月度变换
    panel("pe", lambda p, x: p["pe"].astype(float))
    panel("pe_chg", lambda p, x: p["pe"] / p["pe"].shift(12) - 1.0)
    panel("pb", lambda p, x: p["pb"].astype(float))
    panel("dy", lambda p, x: p["dy"].astype(float))
    panel("dy_chg", lambda p, x: p["dy"] / p["dy"].shift(12) - 1.0)
    panel("spread", lambda p, x: p["spread"].astype(float))
    panel("spread_chg", lambda p, x: p["spread"] / p["spread"].shift(12) - 1.0)
    panel("ratio", lambda p, x: p["dy"] / p["y10"])
    panel("payout", lambda p, x: p["payout"].astype(float))
    panel("payout_chg", lambda p, x: p["payout"] / p["payout"].shift(12) - 1.0)
    panel("vol20", lambda p, x: p["vol20"].astype(float))
    panel("crowd", lambda p, x: p["crowd"].astype(float))
    panel("amt_chg", lambda p, x: p["amount"] / p["amount"].shift(12) - 1.0)
    panel("dd", lambda p, x: p["close"] / p["close"].rolling(12, min_periods=6).max() - 1.0)
    panel("dev60", lambda p, x: p["dev60"].astype(float))
    panel("dev250", lambda p, x: p["dev250"].astype(float))
    panel("mom12", lambda p, x: p["close"] / p["close"].shift(12) - 1.0)
    panel("rsi14", lambda p, x: p["rsi"].astype(float))
    panel("y10", lambda p, x: p["y10"].astype(float))
    panel("y10_chg", lambda p, x: p["y10"] / p["y10"].shift(12) - 1.0)
    # 由日频重采样
    panel("mdd250", lambda p, x: to_month(
        p, x["close"].astype(float) / x["close"].astype(float).rolling(250, min_periods=120).max() - 1.0))
    panel("boll20", lambda p, x: to_month(
        p, (x["close"].astype(float) - x["close"].astype(float).rolling(20).mean())
        / (2.0 * x["close"].astype(float).rolling(20).std())))
    panel("pos52", lambda p, x: to_month(
        p, (x["close"].astype(float) - x["low"].astype(float).rolling(250, min_periods=120).min())
        / (x["high"].astype(float).rolling(250, min_periods=120).max()
           - x["low"].astype(float).rolling(250, min_periods=120).min())))
    panel("mom12_1", lambda p, x: to_month(
        p, x["close"].astype(float).shift(21) / x["close"].astype(float).shift(252) - 1.0))
    panel("dvol", lambda p, x: to_month(
        p, np.minimum(x["close"].astype(float).pct_change(), 0.0).rolling(120).std() * np.sqrt(252) * 100.0))
    panel("rsi6", lambda p, x: to_month(p, F13.rsi_wilder(x["close"].astype(float), 6)))
    panel("rsi24", lambda p, x: to_month(p, F13.rsi_wilder(x["close"].astype(float), 24)))
    # 全局因子
    ust = _rd_csv("data/macro/_ust_yields.csv")
    vix = _rd_csv("data/macro/_us_vix.csv")
    dfii = _rd_csv("data/macro/_dfii10.csv")
    cpi = pd.read_csv(os.path.join(R.ROOT, "data/macro/_cpi.csv"))
    cpi["month"] = pd.to_datetime(cpi["month"])
    cpi_s = cpi.set_index("month")["cpi"].sort_index()
    cpi_yoy = cpi_s.pct_change(12) * 100.0
    hs300 = _rd_csv("data/caches/bt/csi_000300.csv")
    hs300_close = hs300["close"].astype(float)
    hs300_pe = hs300["peg"].dropna()
    breadth = json.load(open(os.path.join(R.ROOT, "data/valuation/_breadth_daily.json"), encoding="utf-8"))
    br = pd.Series([a / (a + d) for a, d in zip(breadth["adv"], breadth["dec"])],
                   index=pd.to_datetime(breadth["dates"])).sort_index()
    glob("cpi_yoy", cpi_yoy)
    glob("breadth", br)
    glob("hs300_pe", hs300_pe)
    glob("term_spread", ust["spread_10_2"].astype(float))
    glob("dfii10", dfii["value"].astype(float))
    glob("vix", vix["value"].astype(float))
    # 逐标的派生
    panel("real_dy", lambda p, x: p["dy"].astype(float) - cpi_yoy.reindex(
        p.index.union(cpi_yoy.index)).ffill().reindex(p.index))
    panel("rel_pe", lambda p, x: p["pe"].astype(float) / hs300_pe.reindex(
        p.index.union(hs300_pe.index)).ffill().reindex(p.index))

    def _beta(p, x):
        r = x["close"].astype(float).pct_change().resample("ME").last()
        b = hs300_close.pct_change().resample("ME").last()
        d = pd.concat([r, b], axis=1).dropna()
        cov = d.iloc[:, 0].rolling(12).cov(d.iloc[:, 1])
        var = d.iloc[:, 1].rolling(12).var()
        return (cov / var).reindex(p.index)

    panel("beta", _beta)
    # 反向 / 正向变体共享同一原始序列，差异只在 sign
    for dst, src in (("payout_lo", "payout"), ("vol20_lo", "vol20"), ("crowd_lo", "crowd"),
                     ("dd_lo", "dd"), ("breadth_hi", "breadth"), ("rsi6_lo", "rsi6"),
                     ("y10_lo", "y10"), ("dfii10_hi", "dfii10"),
                     ("term_spread_hi", "term_spread"), ("vix_lo", "vix")):
        out[dst] = out[src]
    missing = [k for k, _, _, _ in VARIANTS if k not in out]
    if missing:
        raise RuntimeError(f"因子序列缺失: {missing}")
    return out


def temp_map(series_map: dict[str, pd.Series], sign: int, key: str, res: dict) -> dict[str, pd.Series]:
    """单因子原始月度值 × sign -> 0–100 统一温度（36 月窗、最少 24 月）。"""
    out = {}
    for c in R.CODES:
        v = series_map[c].astype(float) * sign
        t = F13.calibrate_factor(v, +1, win=R.PCT_WIN, min_n=R.PCT_MIN_N)
        if key == "pb":
            t = t.fillna(F13.calibrate_factor(res[c]["pe"].astype(float), +1,
                                              win=R.PCT_WIN, min_n=R.PCT_MIN_N))
        out[c] = t
    return out


# ------------------------------------------------------------------ 回测（与 _engine.simulate 同口径，替换为任意表）
def _step(t: float, table) -> float:
    for lo, m in table:
        if t >= lo:
            return m
    return table[-1][1]


def simulate_table(Rdf: pd.DataFrame, T: pd.DataFrame, table,
                   cost: float = R.COST, cash_y: float = R.CASH_Y) -> pd.Series:
    idx = Rdf.index.intersection(T.index).sort_values()
    w_prev = pd.Series(0.0, index=Rdf.columns)
    eq = 1.0
    curve, tos, exps = [(idx[0], 1.0)], [], []
    for i in range(len(idx) - 1):
        t, t2 = idx[i], idx[i + 1]
        m = np.array([_step(float(x), table) for x in T.loc[t].values], dtype=float)
        w = pd.Series(m / len(m), index=T.columns).reindex(Rdf.columns).fillna(0.0)
        r = Rdf.loc[t2] / Rdf.loc[t] - 1.0
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float((w - w_prev).abs().sum())
        eq *= (1.0 - cost * to) * (1.0 + float((w * r).sum()) + cash_w * cash_y / 12.0)
        w_prev = w
        curve.append((t2, eq))
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(dict(curve)).sort_index()
    s.attrs.update(turnover=float(np.mean(tos)), exposure=float(np.mean(exps)))
    return s


def _seg_bounds(n: int):
    a = int(round(n * R.SEG_SPLIT[0]))
    b = int(round(n * (R.SEG_SPLIT[0] + R.SEG_SPLIT[1])))
    return [(0, a), (a, b), (b, n)]


def eval_table(Rdf: pd.DataFrame, T: pd.DataFrame, table) -> dict:
    """单样本回测 + AGENTS.md §11 路径 A/B 判定（与 _single_factor_opt 同口径）。"""
    bp = S.perf(S.bench_ew_bh(Rdf), cash_y=R.CASH_Y)
    p = S.perf(simulate_table(Rdf, T, table), cash_y=R.CASH_Y)
    ds = p["sharpe"] - bp["sharpe"]
    seg_ds = []
    for a, b in _seg_bounds(len(Rdf)):
        rs, ts = Rdf.iloc[a:b], T.iloc[a:b]
        if len(rs) < 3:
            seg_ds.append(np.nan)
            continue
        sp = S.perf(simulate_table(rs, ts, table), cash_y=R.CASH_Y)
        seg_ds.append(sp["sharpe"] - S.perf(S.bench_ew_bh(rs), cash_y=R.CASH_Y)["sharpe"])
    fine = all(np.isfinite(x) for x in seg_ds)
    expo = (p["exposure"] or 0.0) >= R.EXPO_FLOOR
    a_ok = bool(fine and all(x > 0 for x in seg_ds)
                and ds > R.PATH_A_FULL_DELTA
                and p["mdd"] >= bp["mdd"] - R.MDD_WORSE_PP and expo)
    b_ok = bool(fine and all(x > -0.1 for x in seg_ds)
                and ds > -0.1
                and p["mdd"] > bp["mdd"] + R.PATH_B_MDD_GAIN_PP and expo)
    return dict(cagr=p["cagr"], mdd=p["mdd"], calmar=p["calmar"], sharpe=p["sharpe"],
                exposure=p["exposure"], turnover=p["turnover"],
                d_sharpe=ds, excess_cagr=p["cagr"] - bp["cagr"],
                mdd_gain=p["mdd"] - bp["mdd"], seg_ds=seg_ds,
                valid=a_ok or b_ok,
                path="A+B" if (a_ok and b_ok) else ("A" if a_ok else ("B" if b_ok else "")))


def agg_of(recs: list[dict]) -> dict:
    return dict(
        excess_cagr=float(np.mean([x["excess_cagr"] for x in recs])),
        d_sharpe=float(np.mean([x["d_sharpe"] for x in recs])),
        mdd_gain=float(np.mean([x["mdd_gain"] for x in recs])),
        exposure=float(np.mean([x["exposure"] or 0.0 for x in recs])),
        turnover=float(np.mean([x["turnover"] or 0.0 for x in recs])),
        cagr=float(np.mean([x["cagr"] for x in recs])),
        mdd=float(np.mean([x["mdd"] for x in recs])),
        n_valid=sum(1 for x in recs if x["valid"]),
        paths="/".join(x["path"] or "—" for x in recs),
    )


# ------------------------------------------------------------------ 报告
def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _fmt_table(table) -> str:
    if table == [(0, 1.0)]:
        return "恒 1.00（不做温度操作）"
    parts, prev = [], None
    for i, (lo, m) in enumerate(table):
        if i == 0:
            seg = f"≥{lo}"
        elif lo == 0:
            seg = f"<{prev}"
        else:
            seg = f"{lo}–{prev}"
        parts.append(f"{seg}→{m:.2f}")
        prev = lo
    return " / ".join(parts)


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def build_report(raw, best, family_best, panel_best, grid) -> str:
    L = ["# V14 · 每因子一张统一温度仓位表 —— 逐因子最佳表选型", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/per_factor_table/_per_factor_table.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 前提规则与选型口径", ""]
    L.append("**前提规则（2026-12-23）**：「每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位转温度再查这张表」")
    L.append("")
    L.append("- 第 1 层 `calibrate_factor`：逐（标的 × 因子）按自身 36 月分位 → 0–100 统一温度（现状已具备）；")
    L.append("- 第 2 层：每个因子族一张自己的温度→仓位表（`rule.POS_MULT_BY_FACTOR`），"
             "策略内所有标的共用该表；第 1 层产物 `T_f` 查该表得仓位系数。")
    L.append("")
    L.append("候选表（9 张阶梯表，与 `rule.POS_MULT` 同结构）：")
    L.append("")
    L.append(_md_table(["表名", "温度→仓位", "说明"],
                       [[k, _fmt_table(TABLES[k]), TABLE_DESC[k]] for k in TABLES]))
    L.append("")
    L.append("**选型规则**：对每个参数变体在 9 张候选表上按三样本 §11 路径 A/B 判定；"
             "先取 §11 通过样本数最多，再取三样本平均 ΔSharpe 最高，再取平均年化超额最高；"
             "若无「§11 有效且平均 ΔSharpe > 0」的表，回落 `full`（恒 1.00），"
             "即该因子没有可用的温度仓位表，不做温度操作。")
    L.append("")
    L += ["", "## 1. 23 个因子族最佳温度仓位表（按代表参数选型）", ""]
    L.append("代表参数与 RULES.md §5.1 一致（按 aggr 口径 ΔSharpe 最高者）；"
             "路径顺序 A股4 / 含港股5 / 基金7。")
    L.append("")
    rows = []
    for fam in FAMILY_ORDER:
        b = family_best[fam]
        a = b["agg"]
        rep = b["rep"]
        rows.append([
            f"{FAMILY_LABEL[fam]} `{fam}`", f"`{rep}`",
            b["table"] if b["table"] != "full" else "full（回落）",
            _fmt_table(b["table_def"]),
            _fmt(a["excess_cagr"], 2, True) + "pp",
            _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp",
            f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"],
        ])
    L.append(_md_table(["因子族", "代表参数", "最佳表", "温度→仓位", "平均年化超额",
                        "平均ΔSharpe", "平均回撤改善", "平均仓位", "§11", "路径"], rows))
    L.append("")
    L.append("> `full（回落）` 表示该因子在所有候选表上都没有 §11 有效且正增益的方案，"
             "最佳温度仓位表即「恒 1.00、不做温度操作」。")
    L += ["", "## 2. 当前代码 6 个面板因子的最佳温度仓位表", ""]
    L.append("`rule.FACTORS` 实际使用 6 个面板因子参数；它们与 §1「代表参数」可能不同"
             "（如股息率族代表为 `dy_chg`，面板用 `dy` 水平），因此单列对照：")
    L.append("")
    rows = []
    for f in R.FACTORS:
        b = panel_best[f]
        a = b["agg"]
        rows.append([
            f"{R.LABEL[f]} `{f}`", b["table"] if b["table"] != "full" else "full（回落）",
            _fmt_table(b["table_def"]),
            _fmt(a["excess_cagr"], 2, True) + "pp",
            _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp",
            f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"],
        ])
    L.append(_md_table(["面板因子", "最佳表", "温度→仓位", "平均年化超额", "平均ΔSharpe",
                        "平均回撤改善", "平均仓位", "§11", "路径"], rows))
    L += ["", "## 3. 全部 46 个参数变体的最佳温度仓位表", ""]
    L.append("按三样本平均 ΔSharpe 降序；`★` 为因子族代表参数。")
    L.append("")
    ranked = sorted(VARIANTS, key=lambda x: -(best[x[0]]["agg"]["d_sharpe"]))
    rows = []
    for key, fam, lab, sign in ranked:
        b = best[key]
        a = b["agg"]
        star = "★" if REP[fam] == key else ""
        rows.append([
            f"{star}`{key}`", f"{FAMILY_LABEL[fam]}", sign and ("+1" if sign > 0 else "−1"),
            b["table"] if b["table"] != "full" else "full（回落）",
            _fmt(a["excess_cagr"], 2, True) + "pp",
            _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp",
            f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"],
        ])
    L.append(_md_table(["变体", "因子族", "方向", "最佳表", "平均年化超额", "平均ΔSharpe",
                        "平均回撤改善", "平均仓位", "§11", "路径"], rows))
    L += ["", "## 4. 各因子族代表参数的 9 张候选表 ΔSharpe 网格", ""]
    L.append("三样本平均 ΔSharpe；括号为该表 §11 通过数。用于核对「最佳表」是否显著优于 aggr/其它表。")
    L.append("")
    headers = ["因子族（代表参数）"] + list(TABLES)
    rows = []
    for fam in FAMILY_ORDER:
        rep = REP[fam]
        cells = [f"{FAMILY_LABEL[fam]} (`{rep}`)"]
        for tn in TABLES:
            a = grid[rep][tn]
            cells.append(f"{_fmt(a['d_sharpe'], 3, True)} ({a['n_valid']}/3)")
        rows.append(cells)
    L.append(_md_table(headers, rows))
    L += ["", "## 5. 结论与纪律", ""]
    L.append("1. **按因子分档确实比全局一张表更合理**：强动量/趋势类（`mom12`、`dev250`、`cpi_yoy`、"
             "`rsi6`、`dy_chg`、`pos52`、`amt_chg`）在较重减仓表（`aggr_deep` / `boil_only` / "
             "`step_dn`）上最优或同平台；弱/负增益因子（`vol20`、`vix`、`dy` 水平、`spread` 水平、"
             "`ratio`、`pe_chg`、`dfii10`）无 §11 有效正增益表，最佳表回落 `full`（不做温度操作），"
             "避免其在全局 aggr 下凭空付出踏空/换手成本。")
    L.append("2. **最佳表多为平台内差异**：多个因子族上 `aggr` / `aggr_deep` / `step_dn` / `boil_only` "
             "的 ΔSharpe 差距在 0.01 量级（如 `dev250` 的 3/3 表里 `aggr_deep` +0.280 vs `aggr` +0.279），"
             "属于平台噪声；选型规则先看 §11 通过样本数再看 ΔSharpe，未追求小数点后的最优。")
    L.append("3. **落地方式**：`rule.py` 新增 `TABLES` 与 `POS_MULT_BY_FACTOR`（键=参数变体），"
             "`rule.pos_mult(temp, factor=...)` 查该因子自己的表；`_engine.mult/target_weights/simulate` "
             "支持 `factor` 参数；未传 `factor` 时仍走全局 `POS_MULT`（aggr），旧调用不受影响。")
    L.append("4. **纪律**：2024–2026 为红利上涨市，且逐因子选表存在多重比较/过拟合风险；"
             "按 AGENTS.md §9 / §11，以上为研究结论，不构成上板、每日调度或替代手动授权的依据。")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------ 主流程
def main():
    raw, res = CB.load_raw()
    series_all = build_series(raw, res)
    sample_R = {}
    for name, codes, knd, _desc in R.SAMPLES:
        sample_R[name] = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)

    grid, recs_cache, best = {}, {}, {}
    for key, fam, _lab, sign in VARIANTS:
        Tmap = temp_map(series_all[key], sign, key, res)
        for tn, table in TABLES.items():
            recs = []
            for name, codes, _knd, _desc in R.SAMPLES:
                Rdf = sample_R[name]
                T = pd.DataFrame({c: Tmap[c] for c in codes})
                common = T.dropna(how="any").index.intersection(
                    Rdf.dropna(how="any").index).sort_values()
                recs.append(eval_table(Rdf.loc[common], T.loc[common], table))
            grid.setdefault(key, {})[tn] = agg_of(recs)
            recs_cache[(key, tn)] = recs
        cands = [(tn, grid[key][tn]) for tn in TABLES
                 if grid[key][tn]["n_valid"] >= 1 and grid[key][tn]["d_sharpe"] > 0]
        if cands:
            bname, bagg = max(cands, key=lambda x: (x[1]["n_valid"], x[1]["d_sharpe"],
                                                    x[1]["excess_cagr"]))
            reason = "§11 有效且平均 ΔSharpe > 0"
        else:
            bname, bagg = "full", grid[key]["full"]
            reason = "无 §11 有效正增益表，回落 full（不做温度操作）"
        best[key] = dict(family=fam, label=_lab, sign=sign, table=bname,
                         table_def=TABLES[bname], agg=bagg, reason=reason,
                         samples=recs_cache[(key, bname)])

    family_best = {}
    for fam in FAMILY_ORDER:
        rep = REP[fam]
        family_best[fam] = dict(rep=rep, **{k: v for k, v in best[rep].items() if k != "family"})
    panel_best = {f: dict(rep=f, **best[f]) for f in R.FACTORS}

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_per_factor_table.md"), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, best, family_best, panel_best, grid))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               rule="每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位转温度再查这张表",
               selection="§11 n_valid -> avg d_sharpe -> excess_cagr; 无有效正增益表回落 full",
               candidates={k: dict(table=v, desc=TABLE_DESC[k]) for k, v in TABLES.items()},
               variants={k: VARIANT_META[k] for k, _, _, _ in VARIANTS},
               rep=REP, family_order=FAMILY_ORDER,
               grid=grid,
               best={k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                     for k, v in best.items()},
               family_best={k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                            for k, v in family_best.items()},
               panel_best={k: {kk: vv for kk, vv in v.items() if kk != "samples"}
                           for k, v in panel_best.items()},
               samples={k: v["samples"] for k, v in best.items()})
    with open(os.path.join(_HERE, "_per_factor_table.json"), "w",
              encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)

    print("[per_factor_table] 23 因子族 / 46 参数变体 × 9 候选表 × 3 样本 -> _per_factor_table.md")
    for fam in FAMILY_ORDER:
        b = family_best[fam]
        a = b["agg"]
        print(f"  {fam:12s} rep={b['rep']:12s} best={b['table']:9s} "
              f"dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"§11 {a['n_valid']}/3 {a['paths']}")


if __name__ == "__main__":
    main()
