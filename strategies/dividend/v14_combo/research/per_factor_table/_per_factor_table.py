#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 每个单因子策略一张统一的温度仓位表 —— 逐因子最佳表选型。

前提规则（2026-12-23）：
  「每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位转温度再查这张表」

两层都可逐因子配置（每个单因子策略选适合自己的组合）：
  - 第 1 层换算公式（`rule.CALIBS`）：T65（65/75/85 分位锚点）、T20（20/40/60/80
    分位锚点，配套均分 5 档）、TPCT（纯滚动百分位）——不再是全因子硬固定 T65；
  - 第 2 层候选表（`rule.TABLES`，12 张）：9 张 65/75/85 阶梯表 + 3 张均分 5 档表
    （uniform5：0–20→100% / 20–40→75% / 40–60→50% / 60–80→25% / 80–100→0%，
    及 uniform5_hi / uniform5_lo 邻近变体）；
  - 覆盖 RULES.md §二 的 23 个因子族、46 个参数变体（与 §5.2 一一对应），
    复用 `_factors` / `_engine` 与 36 月窗校准、三样本回测口径；
  - 选型规则：对每个变体在「3 换算公式 × 12 候选表」的 36 个组合上按 §11 路径 A/B
    判定；先取 §11 通过样本数最多，再取三样本平均 ΔSharpe 最高，再取年化超额最高；
    若无「§11 有效且平均 ΔSharpe > 0」的组合，回落 T65 + full（恒 1.00，不做温度操作），
    不把负增益表当作「最佳」；
  - 因果性闸门（2026-12-24）：原始序列先按 `RELEASE_LAG` 对齐到「t 月末已公布」信息集，
    次月公布的宏观 CPI 同比（及依赖它的 `real_dy`）滞后 1 月后才可进入选型，杜绝前视。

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

# ------------------------------------------------------------------ 候选温度仓位表 / 换算公式
# 候选表与换算公式的权威定义在 rule.py（TABLES / CALIBS），此处只补报告说明。
TABLES = R.TABLES
CALIBS = R.CALIBS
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
    "uniform5": "均分 5 档：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.25 / 80–100→0.00",
    "uniform5_hi": "均分 5 档·更激进：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.00 / 80–100→0.00",
    "uniform5_lo": "均分 5 档·更温和：0–20→1.00 / 20–40→1.00 / 40–60→0.75 / 60–80→0.50 / 80–100→0.25",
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
# 数据源级发布时滞登记（单位：月）：t 月末决策只能用 t 月末已公布的信息。
# 新增任何次月公布的月度宏观序列，必须先在 MACRO_RELEASE_LAG 登记，
# 并由 VARIANT_MACRO_DEPS 声明依赖；check_macro_lag 对未登记或滞后不足直接报错（fail-fast）。
MACRO_RELEASE_LAG = {
    "us_cpi_yoy": 1,       # 美国 CPI-U，下月中旬公布
    "cn_cpi_yoy": 1,       # 中国 CPI（data/macro/_cn_cpi.csv），下月 9–12 日公布
    "cn_ppi_yoy": 1,       # 中国 PPI，下月公布
    "cn_cpi_ppi_gap": 1,   # 中国 CPI − PPI 剪刀差，同属次月公布
}
VARIANT_MACRO_DEPS = {
    "cpi_yoy": ("us_cpi_yoy",),
    "real_dy": ("us_cpi_yoy",),   # 仅 CPI 分项滞后；dy 月末已知
}


def check_macro_lag(series_name: str, lag: int) -> None:
    """月度宏观序列接入前必须显式登记发布时滞，且实际滞后不得短于登记值。"""
    if series_name not in MACRO_RELEASE_LAG:
        raise RuntimeError(f"未登记发布时滞的月度宏观序列：{series_name}，"
                           "请先在 per_factor_table.MACRO_RELEASE_LAG 声明")
    need = MACRO_RELEASE_LAG[series_name]
    if lag < need:
        raise RuntimeError(f"{series_name} 发布时滞为 {need} 月，当前仅滞后 {lag} 月，存在前视")


def release_lag(key: str) -> int:
    """参数变体的发布时滞（月）= 其依赖宏观序列时滞的最大值；其余为 0。"""
    return max((MACRO_RELEASE_LAG[m] for m in VARIANT_MACRO_DEPS.get(key, ())), default=0)


RELEASE_LAG = {k: release_lag(k) for k, *_ in VARIANTS}
for _key, _deps in VARIANT_MACRO_DEPS.items():
    for _m in _deps:
        check_macro_lag(_m, release_lag(_key))

VARIANT_META = {k: dict(family=fam, label=lab, sign=sign, release_lag=release_lag(k))
                for k, fam, lab, sign in VARIANTS}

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
    us_lag = release_lag("cpi_yoy")
    check_macro_lag("us_cpi_yoy", us_lag)
    cpi_yoy = (cpi_s.pct_change(12) * 100.0).shift(us_lag)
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


def temp_map(series_map: dict[str, pd.Series], sign: int, key: str, res: dict,
             calib: str = R.DEFAULT_CALIB) -> dict[str, pd.Series]:
    """单因子原始月度值 × sign -> 0–100 温度（按命名换算公式 calib，36 月窗、最少 24 月）。"""
    out = {}
    for c in R.CODES:
        v = series_map[c].astype(float)
        t = F13.calibrate_by(v, sign, calib=calib, win=R.PCT_WIN, min_n=R.PCT_MIN_N)
        if key == "pb":
            t = t.fillna(F13.calibrate_by(res[c]["pe"].astype(float), +1, calib=calib,
                                          win=R.PCT_WIN, min_n=R.PCT_MIN_N))
        out[c] = t
    return out


# ------------------------------------------------------------------ 回测（与 _engine.simulate 同口径，替换为任意表）
def _step(t: float, table) -> float:
    for lo, m in table:
        if t >= lo:
            return m
    return table[-1][1]


def _coef_matrix(Tarr: np.ndarray, table) -> np.ndarray:
    """温度矩阵 -> 仓位系数矩阵（逐元素等价 _step）。"""
    los = np.array([lo for lo, _ in table], dtype=float)
    ms = np.array([m for _, m in table], dtype=float)
    order = np.argsort(los)
    los_s, ms_s = los[order], ms[order]
    idx = np.searchsorted(los_s, Tarr, side="right") - 1
    return ms_s[np.clip(idx, 0, len(los_s) - 1)]


def simulate_table(Rdf: pd.DataFrame, T: pd.DataFrame, table,
                   cost: float = R.COST, cash_y: float = R.CASH_Y) -> pd.Series:
    idx = Rdf.index.intersection(T.index).sort_values()
    n = len(idx)
    if n < 2:
        s = pd.Series([1.0] * n, index=idx)
        s.attrs.update(turnover=np.nan, exposure=np.nan)
        return s
    Rm = Rdf.loc[idx].to_numpy(dtype=float)
    coef = _coef_matrix(T.loc[idx].to_numpy(dtype=float), table) / float(T.shape[1])
    W = pd.DataFrame(coef, index=idx, columns=T.columns).reindex(
        columns=Rdf.columns).fillna(0.0).to_numpy(dtype=float)
    r = Rm[1:] / Rm[:-1] - 1.0
    w_prev = np.zeros(Rdf.shape[1])
    eq = 1.0
    eqs = [1.0]
    tos, exps = [], []
    for i in range(n - 1):
        w = W[i]
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - cost * to) * (1.0 + float(np.dot(w, r[i])) + cash_w * cash_y / 12.0)
        w_prev = w
        eqs.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
    s = pd.Series(eqs, index=idx)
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
    L.append("- 第 1 层换算公式（`rule.CALIBS`，逐因子可不同）：把因子原始值按 `sign` 翻向后转 0–100 温度；")
    L.append("- 第 2 层温度→仓位表（`rule.TABLES` / `rule.POS_MULT_BY_FACTOR`）：每个因子选一张自己的表，"
             "策略内所有标的共用该表；第 1 层产物 `T_f` 查该表得仓位系数。")
    L.append("")
    L.append("候选换算公式（第 1 层，兼容原 RULES.md:55-57 口径并扩展，均 36 月窗、最少 24 月）：")
    L.append("")
    L.append(_md_table(["换算公式", "说明"],
                       [[k, v["desc"]] for k, v in CALIBS.items()]))
    L.append("")
    L.append("候选表（第 2 层，12 张：9 张 65/75/85 阶梯表 + 3 张均分 5 档表，与 `rule.TABLES` 一致）：")
    L.append("")
    L.append(_md_table(["表名", "温度→仓位", "说明"],
                       [[k, _fmt_table(TABLES[k]), TABLE_DESC[k]] for k in TABLES]))
    L.append("")
    L.append(f"**选型规则**：对每个参数变体在「{len(CALIBS)} 换算公式 × {len(TABLES)} 候选表」"
             f"的 {len(CALIBS) * len(TABLES)} 个组合上按三样本 §11 路径 A/B 判定；"
             "先取 §11 通过样本数最多，再取三样本平均 ΔSharpe 最高，再取平均年化超额最高；"
             f"若无「§11 有效且平均 ΔSharpe > 0」的组合，回落 `{R.DEFAULT_CALIB}` + `full`（恒 1.00），"
             "即该因子没有可用的温度换算/仓位表，不做温度操作。")
    L.append("")
    L.append("**因果性闸门（2026-12-24）**：`t` 月末定仓吃 `t→t+1` 月收益，信息集只能是 `t` 月末"
             "已公布的数据。`RELEASE_LAG` 声明各变体的发布时滞（月），原始序列在转温度前先对齐："
             + "、".join(f"`{k}` +{v} 月" for k, v in RELEASE_LAG.items())
             + "；其余变体为 0 月（`real_dy` 仅 CPI 分项滞后，`dy` 月末已知）。美国 CPI-U 当月同比"
             "在下月中旬公布，滞后 1 月后才进入选型，避免「当月 CPI 月末已知」的前视"
             "（详见 `research/_lessons.md`）；新增宏观序列须在 `MACRO_RELEASE_LAG` 登记，"
             "未登记或滞后不足时 `check_macro_lag` 直接报错。")
    L.append("")
    L += ["", "## 1. 23 个因子族最佳组合（按代表参数选型）", ""]
    L.append("代表参数与 RULES.md §5.1 一致（按 aggr 口径 ΔSharpe 最高者）；"
             "路径顺序 A股4 / 含港股5 / 基金7。")
    L.append("")
    rows = []
    for fam in FAMILY_ORDER:
        b = family_best[fam]
        a = b["agg"]
        rep = b["rep"]
        rows.append([
            f"{FAMILY_LABEL[fam]} `{fam}`", f"`{rep}`", f"`{b['calib']}`",
            b["table"] if b["table"] != "full" else "full（回落）",
            _fmt_table(b["table_def"]),
            _fmt(a["excess_cagr"], 2, True) + "pp",
            _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp",
            f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"], f"+{release_lag(rep)}月" if release_lag(rep) else "0",
        ])
    L.append(_md_table(["因子族", "代表参数", "换算公式", "最佳表", "温度→仓位", "平均年化超额",
                        "平均ΔSharpe", "平均回撤改善", "平均仓位", "§11", "路径", "发布时滞"], rows))
    L.append("")
    L.append("> `full（回落）` 表示该因子在所有换算公式 × 候选表组合上都没有 §11 有效且正增益的方案，"
             "最佳组合即「T65 + 恒 1.00、不做温度操作」。")
    L += ["", "## 2. 当前代码 6 个面板因子的最佳组合", ""]
    L.append("`rule.FACTORS` 实际使用 6 个面板因子参数；它们与 §1「代表参数」可能不同"
             "（如股息率族代表为 `dy_chg`，面板用 `dy` 水平），因此单列对照：")
    L.append("")
    rows = []
    for f in R.FACTORS:
        b = panel_best[f]
        a = b["agg"]
        rows.append([
            f"{R.LABEL[f]} `{f}`", f"`{b['calib']}`",
            b["table"] if b["table"] != "full" else "full（回落）",
            _fmt_table(b["table_def"]),
            _fmt(a["excess_cagr"], 2, True) + "pp",
            _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp",
            f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"],
        ])
    L.append(_md_table(["面板因子", "换算公式", "最佳表", "温度→仓位", "平均年化超额", "平均ΔSharpe",
                        "平均回撤改善", "平均仓位", "§11", "路径"], rows))
    L += ["", "## 3. 全部 46 个参数变体的最佳组合", ""]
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
            f"`{b['calib']}`", b["table"] if b["table"] != "full" else "full（回落）",
            _fmt(a["excess_cagr"], 2, True) + "pp",
            _fmt(a["d_sharpe"], 3, True),
            _fmt(a["mdd_gain"], 2, True) + "pp",
            f"{a['exposure']*100:.0f}%",
            f"{a['n_valid']}/3", a["paths"], f"+{release_lag(key)}月" if release_lag(key) else "0",
        ])
    L.append(_md_table(["变体", "因子族", "方向", "换算公式", "最佳表", "平均年化超额", "平均ΔSharpe",
                        "平均回撤改善", "平均仓位", "§11", "路径", "发布时滞"], rows))
    L += ["", "## 4. 各因子族代表参数的 12 张候选表 ΔSharpe 网格（按换算公式）", ""]
    L.append("三样本平均 ΔSharpe；括号为该组合 §11 通过数。用于核对「最佳组合」是否显著优于其它组合。")
    for calib in CALIBS:
        L += ["", f"### 4.{list(CALIBS).index(calib) + 1} 换算公式 `{calib}`", ""]
        headers = ["因子族（代表参数）"] + list(TABLES)
        rows = []
        for fam in FAMILY_ORDER:
            rep = REP[fam]
            cells = [f"{FAMILY_LABEL[fam]} (`{rep}`)"]
            for tn in TABLES:
                a = grid[rep][calib][tn]
                cells.append(f"{_fmt(a['d_sharpe'], 3, True)} ({a['n_valid']}/3)")
            rows.append(cells)
        L.append(_md_table(headers, rows))

    calib_cnt = {c: sum(1 for b in best.values() if b["calib"] == c) for c in CALIBS}
    table_cnt = {t: sum(1 for b in best.values() if b["table"] == t) for t in TABLES}
    non_default = [f"`{k}`={b['calib']}+{b['table']}" for k, b in best.items()
                   if b["calib"] != R.DEFAULT_CALIB]
    uni_used = [f"{FAMILY_LABEL[b['family']]}(`{k}`)" for k, b in best.items()
                if b["table"].startswith("uniform5")]
    L += ["", "## 5. 结论与纪律", ""]
    L.append("1. **换算公式确实逐因子不同**：46 个参数变体中共 "
             + "、".join(f"`{c}` {n} 个" for c, n in calib_cnt.items())
             + "；非默认 `T65` 的变体："
             + ("、".join(non_default) if non_default else "无") + "。"
             "换算公式与仓位表是两层独立解码，同一套 65/75/85 刻度并非所有因子的最优解。")
    L.append("2. **均分 5 档表已纳入候选**：`uniform5`（0–20→1.00 / 20–40→0.75 / "
             "40–60→0.50 / 60–80→0.25 / 80–100→0.00）及 `uniform5_hi` / `uniform5_lo` 与 9 张阶梯表"
             "同台选型；被选中的变体："
             + ("、".join(uni_used) if uni_used else "无") + "。"
             "表选择分布：" + "、".join(f"`{t}` {n}" for t, n in table_cnt.items() if n) + "。")
    L.append("3. **平台噪声与过拟合提醒**：多个组合的 ΔSharpe 差距在 0.01 量级，"
             "选型规则先看 §11 通过样本数、再看 ΔSharpe / 年化超额，未追求小数点后的最优；"
             f"候选组合共 {len(CALIBS) * len(TABLES)} 个/变体，2024–2026 为红利上涨市，"
             "存在多重比较风险。")
    L.append("4. **落地方式**：`rule.py` 的 `TABLES`（12 张，含 `uniform5*`）与 `CALIBS`（3 种换算公式）"
             "为权威定义，`BEST_CALIB` / `BEST_TABLE` / `POS_MULT_BY_FACTOR` / `CALIB_BY_FACTOR`"
             "记录每个变体选中的组合；`_factors.calibrate_by(series, sign, calib)` 按命名换算公式算温度、"
             "`rule.pos_mult(temp, factor=...)` 查该因子自己的表；未传 `factor` 时仍走全局 `POS_MULT`（aggr），"
             "旧调用不受影响。")
    L.append("5. **纪律**：按 AGENTS.md §9 / §11，以上为研究结论，不构成上板、每日调度或替代手动授权的依据。")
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
        grid[key] = {}
        for calib in CALIBS:
            grid[key][calib] = {}
            Tmap = temp_map(series_all[key], sign, key, res, calib=calib)
            sample_T = []
            for name, codes, _knd, _desc in R.SAMPLES:
                Rdf = sample_R[name]
                T = pd.DataFrame({c: Tmap[c] for c in codes})
                common = T.dropna(how="any").index.intersection(
                    Rdf.dropna(how="any").index).sort_values()
                sample_T.append((Rdf.loc[common], T.loc[common]))
            for tn, table in TABLES.items():
                recs = [eval_table(Rdf_s, T_s, table) for Rdf_s, T_s in sample_T]
                grid[key][calib][tn] = agg_of(recs)
                recs_cache[(key, calib, tn)] = recs
        cands = [(calib, tn, grid[key][calib][tn])
                 for calib in CALIBS for tn in TABLES
                 if grid[key][calib][tn]["n_valid"] >= 1
                 and grid[key][calib][tn]["d_sharpe"] > 0]
        if cands:
            bcal, bname, bagg = max(cands, key=lambda x: (x[2]["n_valid"], x[2]["d_sharpe"],
                                                          x[2]["excess_cagr"]))
            reason = "§11 有效且平均 ΔSharpe > 0"
        else:
            bcal, bname = R.DEFAULT_CALIB, "full"
            bagg = grid[key][bcal][bname]
            reason = "无 §11 有效正增益组合，回落 T65 + full（不做温度操作）"
        best[key] = dict(family=fam, label=_lab, sign=sign, release_lag=release_lag(key),
                         calib=bcal, calib_desc=CALIBS[bcal]["desc"], table=bname,
                         table_def=TABLES[bname], agg=bagg, reason=reason,
                         samples=recs_cache[(key, bcal, bname)])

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
               selection="逐因子联合选型：3 换算公式 × 12 候选表；§11 n_valid -> avg d_sharpe -> "
                         "excess_cagr；无有效正增益组合回落 T65 + full",
               calibs={k: dict(desc=v["desc"],
                               targets=list(v["targets"]) if v["targets"] else None)
                       for k, v in CALIBS.items()},
               candidates={k: dict(table=v, desc=TABLE_DESC[k]) for k, v in TABLES.items()},
               variants={k: VARIANT_META[k] for k, _, _, _ in VARIANTS},
               release_lag=RELEASE_LAG,
               macro_release_lag=MACRO_RELEASE_LAG,
               variant_macro_deps=VARIANT_MACRO_DEPS,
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

    print(f"[per_factor_table] 23 因子族 / 46 参数变体 × {len(CALIBS)} 换算公式 × "
          f"{len(TABLES)} 候选表 × 3 样本 -> _per_factor_table.md")
    for fam in FAMILY_ORDER:
        b = family_best[fam]
        a = b["agg"]
        print(f"  {fam:12s} rep={b['rep']:12s} calib={b['calib']:4s} best={b['table']:11s} "
              f"dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"§11 {a['n_valid']}/3 {a['paths']}")


if __name__ == "__main__":
    main()
