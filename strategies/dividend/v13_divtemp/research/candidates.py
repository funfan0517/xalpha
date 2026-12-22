#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V13 研究项：把网上常见的“红利温度”算法统一成 0–100 的热度分。

统一口径（分项先标准化 → 加权合成 → 固定 0–100 温度与固定阈值）：
  * 每个分项先做滚动 60 个月分位标准化（最少 36 个月，含当前点）；
  * 按候选自身权重加权合成 0–100 热度（港股缺少 PB 时按可用权重归一）；
  * RSI14 同样使用分位标准化，不再直接使用原始 RSI 数值；
  * 直接套固定阈值（≥85×0.25 / 75-85×0.5 / 65-75×0.75 / <65×1）。

候选（全部以“越高越热”为方向）：
  v13_4d      旧 V13 四维：30%利差 + 15%股息率 + 25%PE + 30%RSI14分位（非当前 V13 执行信号，当前是 pe_pb）
  pe_pb       双估值：50% PE 分位 + 50% PB 分位（港股无 PB → 仅 PE）
  div61       61 红利温度：30% PE + 30% PB + 40% (100−股息率分位)（港股 PB 缺失时按 30/40 归一）
  pe_only     纯 PE 分位（简化派）
  pb_only     纯 PB 分位（港股无 PB → 退化为 PE 分位，与 pe_pb 港股口径一致）
  rsi14_only  纯 RSI14 分位（动量派；RSI 高=热）
  dev250_only 纯年线乖离分位（close/MA250−1，参考 v9_temp5 的 dev 因子）
  spread_only 纯股债利差分位（反号）
  dy_only     纯股息率分位（反号）
  pe_pb_rsi14 35% PE + 35% PB + 30% RSI14分位（新增独立动量维度；PB 缺失时按可用权重归一）
  v13_4d_opt  优化旧四维（四因子等权）：25%PE + 25%PB + 25%RSI14分位 + 25%股债利差（高利差=冷，参考 v5_spread）
  div61_opt   优化 61：40%PE + 40%PB + 20%股债利差（高利差=冷，参考 v5_spread）
  abs_div     绝对股息率 + 利差阈值（雪球/国信派；A/HK 各自阈值）
              **不参与排名**：港股无真实股息率历史，dy 是期末快照派息率/PE 反推值，
              绝对阈值会把这个前视直接写进信号；只作参考行展示。
  south       南方“红利温度计”代理：40% 利差 + 30% 拥挤度 + 30% 情绪（成交额/QVIX 用代理）

注意：`south` 的拥挤度用“指数成交额 / 过去 250 日均值”，情绪用“20 日已实现波动率分位 + 价格/MA60 偏离分位”代理，
不是南方原版的 ETF 成交额占比与 QVIX；且需要 12 个月分位，样本更短，故**不参与主排名**，只作参考。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import factors as F

# 参与排名的候选。abs_div / south 只作参考行（见模块 docstring），不参与综合名次。
MAIN = ["v13_4d", "pe_pb", "div61", "pe_only", "spread_only", "dy_only",
        "pe_pb_rsi14", "v13_4d_opt", "div61_opt", "pb_only", "rsi14_only", "dev250_only"]
REF = ["abs_div", "south"]
LABEL = {
    "v13_4d": "旧V13四维（利差/股息/PE/RSI分位）",
    "pe_pb": "双估值（PE+PB）",
    "div61": "61 红利（PE+PB+股息率）",
    "pe_only": "纯 PE 分位",
    "pb_only": "纯 PB 分位（港股无 PB → 退化为 PE）",
    "rsi14_only": "纯 RSI14 分位",
    "dev250_only": "纯年线乖离（close/MA250−1 分位）",
    "spread_only": "纯股债利差",
    "dy_only": "纯股息率分位",
    "pe_pb_rsi14": "PE+PB+RSI14分位（35/35/30）",
    "v13_4d_opt": "优化旧四维（PE/PB/RSI分位/利差 等权，高利差=冷）",
    "div61_opt": "优化61（PE/PB/利差 40/40/20，高利差=冷）",
    "abs_div": "绝对股息率+利差阈值",
    "south": "南方温度计（代理）",
}


def _interp(x, xs, ys):
    return float(np.interp(float(x), xs, ys)) if np.isfinite(x) else np.nan


def _weighted(parts: pd.DataFrame, weights: dict) -> pd.Series:
    """按可用因子的权重归一（港股无 PB 时只按 PE/RSI/利差归一）。"""
    num = pd.Series(0.0, index=parts.index)
    den = pd.Series(0.0, index=parts.index)
    for col, w in weights.items():
        v = parts[col]
        valid = v.notna()
        num = num + w * v.where(valid, 0.0)
        den = den + w * valid.astype(float)
    return (num / den.where(den > 0)).astype(float)


def heat_frame(d: pd.DataFrame) -> pd.DataFrame:
    """月度面板 -> 各候选温度（index 与 d 对齐，全部为统一刻度 0–100）。

    每个因子先由 factors.calibrate_factor 按自身历史分位频率校准到统一温度
    （T_pe/T_pb/T_rsi/T_dy/T_spread/T_dev250），此处只做加权平均，
    再进同一张 BANDS/POS_MULT 动作表。south / abs_div 仍为参考行，不参与排名。
    """
    pct_crowd = F.rolling_pct(d["crowd"], min_n=12)
    pct_vol = F.rolling_pct(d["vol20"], min_n=12)
    pct_dev = F.rolling_pct(d["dev60"], min_n=12)

    h = pd.DataFrame(index=d.index)
    h["v13_4d"] = 0.30 * d["T_spread"] + 0.15 * d["T_dy"] + 0.25 * d["T_pe"] + 0.30 * d["T_rsi"]
    has_pb = d["T_pb"].notna()
    h["pe_pb"] = np.where(has_pb, (d["T_pe"] + d["T_pb"]) / 2.0, d["T_pe"])
    h["div61"] = (0.3 * d["T_pe"] + 0.3 * d["T_pb"].fillna(0) + 0.4 * d["T_dy"]) / (0.7 + 0.3 * has_pb)
    # 优化候选：T_* 已各自校准，第 4 项按 v5_spread 口径换成股债利差（高利差=冷）。
    pool = pd.DataFrame({
        "pe": d["T_pe"], "pb": d["T_pb"],
        "rsi": d["T_rsi"], "spread_cold": d["T_spread"],
    })
    h["pe_pb_rsi14"] = _weighted(pool, {"pe": 0.35, "pb": 0.35, "rsi": 0.30})
    h["v13_4d_opt"] = _weighted(pool, {"pe": 0.25, "pb": 0.25, "rsi": 0.25, "spread_cold": 0.25})
    h["div61_opt"] = _weighted(pool, {"pe": 0.40, "pb": 0.40, "spread_cold": 0.20})
    h["pe_only"] = d["T_pe"]
    # 纯 PB 候选：港股 930914 无 PB 历史，按 pe_pb 的港股退化口径用 PE 温度补齐，
    # 否则全 NaN 会让含港股样本的 _common 交集为空（不是投资口径，只为样本可比）。
    h["pb_only"] = d["T_pb"].fillna(d["T_pe"])
    h["rsi14_only"] = d["T_rsi"]
    h["dev250_only"] = d["T_dev250"]
    h["spread_only"] = d["T_spread"]
    h["dy_only"] = d["T_dy"]
    h["south"] = (0.4 * (100 - d["pct_spread"]) + 0.3 * pct_crowd
                  + 0.3 * (0.5 * pct_vol + 0.5 * pct_dev))

    # 绝对阈值：股息率/利差 -> “便宜分” 0–1 -> 热度 100×(1−便宜分)
    if "930914" in str(d.attrs.get("code", "")):
        dy_xs, dy_ys = [5.0, 5.5, 6.0, 6.5], [0.0, 0.33, 0.67, 1.0]
        sp_xs, sp_ys = [0.0, 0.5, 1.0], [0.0, 0.5, 1.0]
    else:
        dy_xs, dy_ys = [4.0, 4.5, 5.0, 5.7], [0.0, 0.33, 0.67, 1.0]
        sp_xs, sp_ys = [1.5, 2.0, 3.0], [0.0, 0.5, 1.0]
    dy_sc = d["dy"].apply(lambda v: _interp(v, dy_xs, dy_ys))
    sp_sc = d["spread"].apply(lambda v: _interp(v, sp_xs, sp_ys))
    h["abs_div"] = 100 - 100 * (0.6 * dy_sc + 0.4 * sp_sc)
    return h


def heat_by_code(res: dict, code: str) -> pd.DataFrame:
    d = F.history_only(res[code]).copy()
    d.attrs["code"] = code
    return heat_frame(d)