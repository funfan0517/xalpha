#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 各类单因子策略对比优化平台 —— 参数权威源（自包含）

数据与因子校准、回测引擎全部内化在本目录：
  * `_data.py`    数据采集 + 缓存（data/_idx/*.csv、_csindex_value.json、_us10y_d.csv）
  * `_factors.py` 月度面板 -> 各因子滚动分位校准 -> 0–100 统一温度刻度（导出 load_raw 兼容入口）
  * `_engine.py`  温度折扣单因子回测（simulate / perf / synthetic_tr / fund_nav / mult）

规则（2026-12-23）：
  * 前提规则：每个单因子策略一张统一的温度仓位表，策略内每个标的先按自身分位
    转温度（第 1 层换算公式，逐因子可不同，见 `CALIBS` / `BEST_CALIB`），
    再查这张因子自己的表（第 2 层 `POS_MULT_BY_FACTOR` / `pos_mult(temp, factor=...)`）；
    同一因子下所有标的共用一张表；
  * 第 1 层候选换算公式：`T65`（65/75/85 分位锚点，原口径）/ `T20`
    （20/40/60/80 分位锚点，配套均分 5 档）/ `TPCT`（纯滚动百分位）；
  * 第 2 层候选表：12 张（9 张 65/75/85 阶梯表 + 3 张均分 5 档表 `uniform5*`，
    `uniform5` = 0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.25 / 80–100→0.00）；
  * 校准窗 60 → 36 月（最少 24 月），贴合近期 regime、缓解估值中枢漂移；
  * 全局默认动作表仍为 aggr（沸腾清仓 0 / 过热 0.25 / 偏热 0.50 / <65→1.00）；
  * 最优单因子 = dev250（年线乖离），T20 + aggr_deep 下 §11 3/3 通过；
  * 每因子最佳（校准窗 + 换算公式 + 仓位表）由 research/02_per_factor_table/ 在 3×3×12 组合上按 §11 选型（研究产物，未同步本文件静态表）；
    无有效正增益组合的因子回落 T65 + full（恒 1.00，不做温度操作）。

保留 `POS_MULT_BASE` / `pos_mult_base` 与 `TABLES` 供优化前后对照；`POS_MULT` / `pos_mult`
为全局默认（aggr），`POS_MULT_BY_FACTOR` / `CALIB_BY_FACTOR` 为逐因子最佳表与换算公式。
本策略为研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）。
"""
from __future__ import annotations

import os

_DIR = os.path.dirname(os.path.abspath(__file__))
_STRAT = os.path.dirname(_DIR)                       # strategies/dividend
ROOT = os.path.dirname(os.path.dirname(_STRAT))      # 仓库根

SIGNAL = "dev250"                                     # 优化后最优单因子
TITLE = "V14 · 六因子全组合温度策略（自包含 · 36 月窗 + aggr 优化口径）"

# ------------------------------------------------------------------ 六个单因子
# 全部为「越高越热」，由 _factors.calibrate_factor 按自身历史分位频率校准到统一 0–100 刻度。
FACTORS = ("pe", "pb", "rsi14", "dy", "spread", "dev250")
SRC = {"pe": "pe", "pb": "pb", "rsi14": "rsi", "dy": "dy",
       "spread": "spread", "dev250": "dev250"}
SIGN = {"pe": +1, "pb": +1, "rsi14": +1, "dy": -1, "spread": -1, "dev250": +1}
W = {"pe": 0.50, "pb": 0.50}                         # 供 _factors.score_panel 的 temp 列使用
T_COL = {
    "pe": "T_pe", "pb": "T_pb", "rsi14": "T_rsi",
    "dy": "T_dy", "spread": "T_spread", "dev250": "T_dev250",
}
LABEL = {
    "pe": "PE", "pb": "PB", "rsi14": "RSI14",
    "dy": "股息率", "spread": "股债利差", "dev250": "年线乖离",
}
# 港股 930914 无 PB 历史：
#   * 单因子 pb 组合 -> 退化为 PE 温度（保证三样本共同窗非空）；
#   * 含 PB 的多因子组合 -> 按可用因子权重归一（PB 自动剔除）。
PB_FALLBACK = "pe"
MIN_K, MAX_K = 1, len(FACTORS)

# ------------------------------------------------------------------ 温度校准（优化后：36 月窗）
PCT_WIN = 36                                          # 优化：60 -> 36 月滚动窗
PCT_MIN_N = 24                                        # 优化：36 -> 24 月最少观测
RSI_N = 14
CALIB_T = (65, 75, 85)                                # 自身历史 top 35%/25%/15% -> 统一刻度 65/75/85
CALIB_MIN_N = 24                                      # 优化：36 -> 24
# 对照：原 60 月窗（优化前基线，供口径敏感性对照）
PCT_WIN_BASE = 60
PCT_MIN_N_BASE = 36
CALIB_MIN_N_BASE = 36

# ------------------------------------------------------------------ 温度校准（第 1 层）候选换算公式
# 每个单因子策略可配置自己的换算公式（rule.CALIBS 键）：
#   * targets 为分位锚点元组 -> calibrate_factor 按该锚点映射到同刻度（端点 1.5·span 外推）；
#   * targets=None -> 纯滚动百分位（等频 0–100）。
CALIBS = {
    "T65": dict(targets=CALIB_T,
                desc="65/75/85 分位 → 刻度 65/75/85（端点 1.5·span）"),
    "T20": dict(targets=(20, 40, 60, 80),
                desc="20/40/60/80 分位 → 刻度 20/40/60/80（端点 1.5·span）"),
    "TPCT": dict(targets=None, desc="纯滚动百分位（等频 0–100）"),
}
DEFAULT_CALIB = "T65"

# ------------------------------------------------------------------ 温度档位与仓位动作
BANDS = [
    (85, "沸腾", "停止买入；分批清仓（分 4 次，每次 1/4 仓）；不留底仓"),
    (75, "过热", "停止加仓；可止盈 1/3；红利再投照常"),
    (65, "偏热", "暂停新增买入；持有观望，红利再投照常"),
    (45, "中性", "按计划定投 / 持有，不加码不减仓"),
    (35, "偏冷", "正常定投；新资金可小幅加码（单批 ≤ 计划总资金 15%）"),
    (20, "冷", "分批加仓：4–6 批，每 2–4 周一批，单批 ≤ 计划总资金 15%"),
    (0, "冰点", "加快分批节奏、提高单批额度；仍不一次性满仓"),
]
# 候选温度仓位表：[(温度下界, 仓位系数), ...] 降序（第 2 层阶梯表，与 RULES § 三同结构）
TABLES = {
    "full": [(0, 1.00)],                                             # 恒 1.00，不做温度操作
    "base": [(85, 0.25), (75, 0.50), (65, 0.75), (0, 1.00)],         # 优化前基线
    "aggr": [(85, 0.00), (75, 0.25), (65, 0.50), (0, 1.00)],         # 全局默认（沸腾清仓）
    "aggr_deep": [(85, 0.00), (75, 0.15), (65, 0.35), (0, 1.00)],    # 更深减仓
    "aggr_soft": [(85, 0.10), (75, 0.35), (65, 0.65), (0, 1.00)],    # 更温和
    "boil_only": [(85, 0.00), (0, 1.00)],                            # 仅沸腾清仓
    "no_boil": [(85, 0.25), (75, 0.25), (65, 0.50), (0, 1.00)],      # 沸腾不清仓
    "step_up": [(90, 0.00), (80, 0.25), (70, 0.50), (0, 1.00)],      # 阈值上移 +5
    "step_dn": [(80, 0.00), (70, 0.25), (60, 0.50), (0, 1.00)],      # 阈值下移 −5
    # 均分 5 档：0–20→100% / 20–40→75% / 40–60→50% / 60–80→25% / 80–100→0%
    "uniform5": [(80, 0.00), (60, 0.25), (40, 0.50), (20, 0.75), (0, 1.00)],
    "uniform5_hi": [(80, 0.00), (60, 0.00), (40, 0.50), (20, 0.75), (0, 1.00)],
    "uniform5_lo": [(80, 0.25), (60, 0.50), (40, 0.75), (20, 1.00), (0, 1.00)],
}
# 全局默认（优化后 aggr）与优化前基线（保留供对照）
POS_MULT = TABLES["aggr"]
POS_MULT_BASE = TABLES["base"]

# 每个单因子策略的最佳换算公式：键 = 参数变体代码（与 RULES.md §5.2 / 研究 JSON 一致），
# 值 = CALIBS 中的换算公式名。由 research/02_per_factor_table/_per_factor_table.py
# 在「3 换算公式 × 12 候选表」组合上按三样本 §11 选型（先 n_valid、再 ΔSharpe、再年化超额）；
# 无有效正增益组合回落 DEFAULT_CALIB + full（不做温度操作）。
BEST_CALIB = {
    "pe": "T20",
    "pe_chg": "T20",
    "pb": "T65",
    "dy": "T65",
    "dy_chg": "T65",
    "real_dy": "T65",
    "spread": "T65",
    "spread_chg": "T20",
    "ratio": "T65",
    "hs300_pe": "T65",
    "rel_pe": "T65",
    "cpi_yoy": "T65",
    "payout": "T20",
    "payout_chg": "T65",
    "payout_lo": "T65",
    "vol20": "T65",
    "dvol": "T20",
    "vol20_lo": "T65",
    "crowd": "T20",
    "amt_chg": "T20",
    "crowd_lo": "T65",
    "dd": "TPCT",
    "mdd250": "T20",
    "dd_lo": "T65",
    "beta": "TPCT",
    "boll20": "TPCT",
    "breadth": "T65",
    "breadth_hi": "T20",
    "dev60": "TPCT",
    "dev250": "T20",
    "rsi6": "T65",
    "rsi14": "T20",
    "rsi24": "T65",
    "rsi6_lo": "T65",
    "mom12": "TPCT",
    "mom12_1": "T65",
    "pos52": "T20",
    "y10": "T65",
    "y10_chg": "TPCT",
    "y10_lo": "TPCT",
    "dfii10": "T20",
    "dfii10_hi": "T20",
    "term_spread": "T65",
    "term_spread_hi": "T65",
    "vix": "T65",
    "vix_lo": "T65",
}
# 每个单因子策略的最佳温度仓位表：键同上，值 = TABLES 中的表名。
BEST_TABLE = {
    "pe": "step_up",
    "pe_chg": "boil_only",
    "pb": "uniform5_hi",
    "dy": "full",
    "dy_chg": "uniform5_hi",
    "real_dy": "aggr_soft",
    "spread": "full",
    "spread_chg": "aggr",
    "ratio": "full",
    "hs300_pe": "boil_only",
    "rel_pe": "full",
    "cpi_yoy": "step_dn",
    "payout": "boil_only",
    "payout_chg": "uniform5",
    "payout_lo": "full",
    "vol20": "full",
    "dvol": "uniform5",
    "vol20_lo": "full",
    "crowd": "uniform5_lo",
    "amt_chg": "uniform5_hi",
    "crowd_lo": "full",
    "dd": "uniform5",
    "mdd250": "boil_only",
    "dd_lo": "full",
    "beta": "no_boil",
    "boll20": "step_dn",
    "breadth": "no_boil",
    "breadth_hi": "boil_only",
    "dev60": "uniform5",
    "dev250": "aggr_deep",
    "rsi6": "boil_only",
    "rsi14": "aggr_deep",
    "rsi24": "boil_only",
    "rsi6_lo": "full",
    "mom12": "uniform5",
    "mom12_1": "uniform5",
    "pos52": "boil_only",
    "y10": "step_up",
    "y10_chg": "uniform5",
    "y10_lo": "no_boil",
    "dfii10": "uniform5_lo",
    "dfii10_hi": "boil_only",
    "term_spread": "uniform5_hi",
    "term_spread_hi": "full",
    "vix": "full",
    "vix_lo": "full",
}
POS_MULT_BY_FACTOR = {k: TABLES[v] for k, v in BEST_TABLE.items()}
CALIB_BY_FACTOR = {k: CALIBS[v] for k, v in BEST_CALIB.items()}


def pos_mult(temp: float, factor: str | None = None) -> float:
    """温度 -> 仓位系数。

    factor=None 时走全局默认表（aggr，兼容旧调用）；给定 factor（见 POS_MULT_BY_FACTOR 键）
    时查该因子自己的统一温度仓位表——同一因子下所有标的共用此表。
    """
    if factor is None:
        table = POS_MULT
    else:
        if factor not in POS_MULT_BY_FACTOR:
            raise KeyError(f"未知因子 {factor!r}；可选键见 rule.POS_MULT_BY_FACTOR")
        table = POS_MULT_BY_FACTOR[factor]
    for lo, m in table:
        if temp >= lo:
            return m
    return 1.0


def pos_mult_base(temp: float) -> float:
    """优化前基线仓位系数（base），供对照。"""
    for lo, m in POS_MULT_BASE:
        if temp >= lo:
            return m
    return 1.0


def band_of(temp: float):
    for lo, name, act in BANDS:
        if temp >= lo:
            return name, act
    return BANDS[-1][1], BANDS[-1][2]


# ------------------------------------------------------------------ 仓位纪律
MAX_SINGLE_BATCH = 0.15      # 单批 ≤ 计划总资金 15%
MAX_BATCHES = 6              # 单轮加仓最多 6 批
TAX_HK_DIV = 0.20            # 港股通个人投资者 H 股股息红利税约 20%（仅展示）

# ------------------------------------------------------------------ 回测口径
COST = 0.0010                # 单边 0.10%
CASH_Y = 0.015               # 现金 1.5%/年
CASH_ANNUAL = CASH_Y         # §11 判定口径别名
SEG_SPLIT = (0.30, 0.30, 0.40)   # 前 30% / 中 30% / 后 40%
PATH_A_FULL_DELTA = 0.10     # 全样本夏普绝对增幅 > 0.1
PATH_B_MDD_GAIN_PP = 5.0     # 路径 B：MDD 改善 > 5pp
MDD_WORSE_PP = 2.0           # 路径 A：MDD 恶化不超过 2pp
EXPO_FLOOR = 0.20            # 平均仓位暴露 ≥ 20%

# ------------------------------------------------------------------ 标的池
INDEXES = [
    dict(index="000922", short="中证红利",       mkt="CN", fund="090010"),
    dict(index="H30269", short="中证红利低波",   mkt="CN", fund="007467"),
    dict(index="930955", short="红利低波100",    mkt="CN", fund="008115"),
    dict(index="000824", short="国企红利",       mkt="CN", fund="561060"),
    dict(index="000825", short="央企红利",       mkt="CN", fund="561580"),
    dict(index="931468", short="红利质量",       mkt="CN", fund="016441"),
    dict(index="930914", short="港股通高股息",   mkt="HK", fund="018388"),
]
CODES = [x["index"] for x in INDEXES]
BY_INDEX = {x["index"]: x for x in INDEXES}
FUND_OF = {x["index"]: x["fund"] for x in INDEXES}
MKT_ANCHOR = {"CN": "中债10Y", "HK": "美债10Y"}
ANCHOR_FULL = {"CN": "中债 10 年期国债收益率", "HK": "美债 10 年期国债收益率（FRED DGS10）"}
HK_PAYOUT_SOURCE = "csindex 指数估值最新快照：派息率 = dy1 × pe1"

# ------------------------------------------------------------------ 样本
A4 = ["000922", "H30269", "000824", "000825"]
B5 = A4 + ["930914"]
C7 = ["000922", "H30269", "930955", "000824", "000825", "931468", "930914"]
SAMPLES = [
    ("A股4指数（合成收益）", A4, "synth", "A 股价格收益 + 真实股息率/12；4 只全 A 股红利"),
    ("含港股5指数（合成收益）", B5, "synth", "A 股价格收益 + 真实股息率/12；港股仅价格收益"),
    ("7只基金净值", C7, "nav", "基金累计净值（含分红再投、已扣费用）"),
]
PRIMARY = "A股4指数（合成收益）"

# ------------------------------------------------------------------ 路径（全部相对本目录 / 仓库根）
DATA_DIR = os.path.join(_DIR, "data")
IDX_DIR = os.path.join(DATA_DIR, "_idx")
SNAP_JSON = os.path.join(DATA_DIR, "_csindex_value.json")
US10Y_CSV = os.path.join(DATA_DIR, "_us10y_d.csv")
DIV_YIELD_CSV = os.path.join(ROOT, "data", "valuation", "_div_yield_m.csv")
BOND_CN_D = os.path.join(ROOT, "data", "caches", "bt", "bond10y_d.csv")
BOND_US_M = os.path.join(ROOT, "data", "caches", "bt", "ust10y_m.csv")
ETF_RUN_CSV = os.path.join(ROOT, "data", "valuation", "_etfrun_eva.csv")
