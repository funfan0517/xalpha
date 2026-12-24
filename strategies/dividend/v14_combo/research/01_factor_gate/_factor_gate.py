#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 流程第 1 步：因子全景、宏观源发布时滞登记与因果对齐闸门。

本模块是因子清单与信息可得性的权威源：
  - `VARIANTS`：RULES.md §二 的 23 个因子族 / 46 个参数变体（key, family, 说明, sign）；
  - `MACRO_RELEASE_LAG` / `MACRO_SOURCE_NOTE`：全量外部宏观源发布时滞（月）与来源/公布时点；
  - `VARIANT_MACRO_DEPS`：变体对滞后宏观源的依赖声明（CPI 同比及其派生 `real_dy`）；
  - `check_macro_lag`：未登记或滞后不足即 fail-fast，杜绝「t 月末用 t 月 CPI」式前视；
  - `build_series`：按登记时滞把原始序列对齐到「t 月末已公布」信息集并构造 46 个变体月度序列。

`02_per_factor_table` 及后续步骤显式导入本模块（PFT 保留同名再导出以兼容既有调用），
`04_combo_opt` 的 `CAUSAL_EXCLUDE_*` 进一步按年度稳定性与传导机制排除 CPI 族。

产物（相对本文件）：_factor_gate.md · _factor_gate.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）。

用法：python strategies/dividend/v14_combo/research/01_factor_gate/_factor_gate.py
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

R = CB.R14
F13 = CB.F13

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
    "ust_term_spread": 0,  # FRED 美债 10Y−2Y 日频
    "dfii10": 0,           # FRED DFII10 日频
    "vix": 0,              # FRED VIX 日频
    "breadth": 0,          # A 股日频涨跌家数
    "hs300_pe": 0,         # 中证官网沪深 300 PE 日频
}
MACRO_SOURCE_NOTE = {
    "us_cpi_yoy": "data/macro/_cpi.csv · 美国 CPI-U 同比，下月中旬公布，滞后 1 月",
    "cn_cpi_yoy": "data/macro/_cn_cpi.csv · 中国 CPI 同比，下月 9–12 日公布，滞后 1 月",
    "cn_ppi_yoy": "data/macro/_cn_ppi.csv · 中国 PPI 同比，下月公布，滞后 1 月",
    "cn_cpi_ppi_gap": "中国 CPI − PPI 剪刀差，同属次月公布，滞后 1 月",
    "ust_term_spread": "data/macro/_ust_yields.csv · FRED 日频；t 月末已公布 t−1 日值，"
                       "月末当日值存在半日前视，月度口径按 0 月登记",
    "dfii10": "data/macro/_dfii10.csv · FRED DFII10 日频，半日前视同 ust_term_spread",
    "vix": "data/macro/_us_vix.csv · FRED VIX 日频，半日前视同 ust_term_spread",
    "breadth": "data/valuation/_breadth_daily.json · A 股日频收盘涨跌家数，月末收盘可得",
    "hs300_pe": "data/caches/bt/csi_000300.csv · 中证官网沪深 300 PE，月末收盘可得",
}
VARIANT_MACRO_DEPS = {
    "cpi_yoy": ("us_cpi_yoy",),
    "real_dy": ("us_cpi_yoy",),   # 仅 CPI 分项滞后；dy 月末已知
}


def check_macro_lag(series_name: str, lag: int) -> None:
    """月度宏观序列接入前必须显式登记发布时滞，且实际滞后不得短于登记值。"""
    if series_name not in MACRO_RELEASE_LAG:
        raise RuntimeError(f"未登记发布时滞的月度宏观序列：{series_name}，"
                           "请先在 factor_gate.MACRO_RELEASE_LAG 声明")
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

# ------------------------------------------------------------------ 数据构造与因果对齐
def _rd_csv(rel: str, date_col: str = "date") -> pd.DataFrame:
    d = pd.read_csv(os.path.join(R.ROOT, rel))
    d[date_col] = pd.to_datetime(d[date_col])
    return d.set_index(date_col).sort_index()


def build_series(raw: dict, res: dict) -> dict[str, dict[str, pd.Series]]:
    """按 MACRO_RELEASE_LAG 对齐「t 月末已公布」信息集，构造 46 个变体的原始月度序列。"""
    # 全量宏观源发布时滞遍历校验：未登记 / 滞后不足一律 fail-fast
    for _m, _lag in MACRO_RELEASE_LAG.items():
        check_macro_lag(_m, _lag)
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
    # 全局因子（每次读取前校验实际采用滞后，与 MACRO_RELEASE_LAG 登记一致）
    check_macro_lag("ust_term_spread", 0)
    ust = _rd_csv("data/macro/_ust_yields.csv")
    check_macro_lag("vix", 0)
    vix = _rd_csv("data/macro/_us_vix.csv")
    check_macro_lag("dfii10", 0)
    dfii = _rd_csv("data/macro/_dfii10.csv")
    cpi = pd.read_csv(os.path.join(R.ROOT, "data/macro/_cpi.csv"))
    cpi["month"] = pd.to_datetime(cpi["month"])
    cpi_s = cpi.set_index("month")["cpi"].sort_index()
    us_lag = release_lag("cpi_yoy")
    check_macro_lag("us_cpi_yoy", us_lag)
    cpi_yoy = (cpi_s.pct_change(12) * 100.0).shift(us_lag)
    check_macro_lag("hs300_pe", 0)
    hs300 = _rd_csv("data/caches/bt/csi_000300.csv")
    hs300_close = hs300["close"].astype(float)
    hs300_pe = hs300["peg"].dropna()
    check_macro_lag("breadth", 0)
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


def _md_table(headers, rows) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def main():
    # 1) 全量宏观源 + 变体依赖登记校验（fail-fast）
    for name, lag in MACRO_RELEASE_LAG.items():
        check_macro_lag(name, lag)
    for key, deps in VARIANT_MACRO_DEPS.items():
        for m in deps:
            check_macro_lag(m, release_lag(key))
    # 2) 实际构造全部 46 个变体序列（含 CPI 滞后对齐），统计覆盖度
    raw, res = CB.load_raw()
    series = build_series(raw, res)
    coverage = []
    for key, fam, lab, sign in VARIANTS:
        ns = {c: int(series[key][c].dropna().shape[0]) for c in R.CODES}
        coverage.append(dict(key=key, family=fam, label=lab, sign=sign,
                             release_lag=release_lag(key),
                             macro_deps=list(VARIANT_MACRO_DEPS.get(key, ())),
                             n_codes=sum(1 for v in ns.values() if v > 0),
                             min_n=min(ns.values()), max_n=max(ns.values())))
    L = ["# V14 · 流程第 1 步：因子全景与发布时滞闸门", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/01_factor_gate/_factor_gate.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 闸门口径", ""]
    L.append("t 月末决策只能用 t 月末已公布的信息。全量外部宏观源在 `MACRO_RELEASE_LAG` 登记"
             "发布时滞（月）、`MACRO_SOURCE_NOTE` 登记来源与公布时点；`check_macro_lag` 对"
             "未登记或滞后不足直接 fail-fast。次月公布的 CPI 同比与依赖它的 `real_dy` 按 +1 月"
             "对齐；`04_combo_opt` 再按年度稳定性与传导机制显式排除 CPI 族（见 `research/_lessons.md`）。")
    L += ["", "## 1. 宏观源发布时滞登记（9 项）", ""]
    L.append(_md_table(["宏观源", "发布时滞(月)", "来源与公布时点"],
                       [[k, v, MACRO_SOURCE_NOTE[k]] for k, v in MACRO_RELEASE_LAG.items()]))
    L += ["", "## 2. 因子全景与覆盖度（23 因子族 / 46 参数变体）", ""]
    L.append("`覆盖标的` = 7 类红利标的中月度序列非空者；`最短/最长月数` 为该变体在 7 类标的上的"
             "有效观测月数范围。所有变体均通过 `build_series` 构造与缺失校验。")
    L.append("")
    L.append(_md_table(["变体", "因子族", "说明", "sign", "发布时滞(月)", "宏观依赖",
                        "覆盖标的", "最短月数", "最长月数"],
                       [[f"`{r['key']}`", r["family"], r["label"], f"{r['sign']:+d}",
                         r["release_lag"], ",".join(r["macro_deps"]) or "—",
                         f"{r['n_codes']}/7", r["min_n"], r["max_n"]] for r in coverage]))
    L += ["", "## 3. 交接第 3 步", ""]
    L.append("因果对齐后的 46 个变体月度序列由 `build_series()` 提供给 "
             "`02_per_factor_table/_per_factor_table.py`（经 `temp_map` 换算温度并逐因子选型）。"
             "新增次月公布的宏观序列须先在本模块 `MACRO_RELEASE_LAG` 登记并声明 `VARIANT_MACRO_DEPS`，"
             "否则 `check_macro_lag` 直接中断。")
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    with open(os.path.join(_HERE, "_factor_gate.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               macro_release_lag=MACRO_RELEASE_LAG,
               macro_source_note=MACRO_SOURCE_NOTE,
               variant_macro_deps=VARIANT_MACRO_DEPS,
               release_lag=RELEASE_LAG,
               variants=VARIANT_META,
               family_order=FAMILY_ORDER, family_label=FAMILY_LABEL, rep=REP,
               coverage=coverage)
    with open(os.path.join(_HERE, "_factor_gate.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[factor_gate] {len(FAMILY_ORDER)} 因子族 / {len(VARIANTS)} 变体"
          f" × {len(MACRO_RELEASE_LAG)} 宏观源时滞闸门通过 -> _factor_gate.md")
    for r in coverage:
        if r["release_lag"] > 0:
            print(f"  滞后对齐: {r['key']:10s} +{r['release_lag']}月 "
                  f"deps={','.join(r['macro_deps'])} 覆盖={r['n_codes']}/7")


if __name__ == "__main__":
    main()
