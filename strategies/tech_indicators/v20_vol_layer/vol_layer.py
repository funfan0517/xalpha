# -*- coding: utf-8 -*-
"""技术指标家族 · V20：**ER 自适应波动层**（日频 · 无涨跌方向 · 连续仓位）。

**来源**：`strategies/vol_legs/v10_vol_layer/vol_layer.py` 的副本（2026-12-16 按用户要求
复制进本家族，编号 V20）。规则本体逐字照搬 V10，**唯一改动是标的池与数据来源**：
池 = 第三类「A股行业主题」31 只场内 ETF（价格 = `data/market/_long_klines.json` 前复权收盘）
 + 2026-12-24 按用户要求接入的第一/二类 21 条**真实指数**（价格 = `index_data.py` →
`data/market/_universe_index_klines.json`，按 `_universe.md` 指数代码，详见 `rule.py`）。
2026-12-16 用户授权后按 README §0.2 步骤 2 扫档，22 只 ETF 通过档写入 `TV_BY_LEG`；
2026-12-24 按 `research/probe_tv_grid_first2/` 首扫 + reopt 复扫并获用户授权，再写入
第一/二类 18 条真实指数档（其中 4 只取 reopt B 路径回撤改善档）；共 40 只逐标的覆盖，
其余 9 只 ETF + 3 条真实指数用全局 20%/10%。
2026-12-24 用户指令：**另建周末 / 半月 / 月频专用覆盖表 `TV_BY_LEG_WEEK` /
`TV_BY_LEG_HALFMONTH` / `TV_BY_LEG_MONTH` 给 `TRIGGER="week"/"halfmonth"/"month"` 用
（各 52 只全表；各自 35 对网格按 §11 扫出替换档、无通过沿用基准对），
现有 `TV_BY_LEG` 保持不变**（见 `research/probe_tv_grid_week_halfmonth/` 与 `probe_tv_grid_month/`）。

**回测只做逐标的，不做组合层**（`backtest.py` 无组合净值、无跨标的等权对照）。

## 1. 规则（一句话）
`仓位 = min(1, TV(ER) / vol20)`：ER(20) 趋势态 TV=20%、震荡态 TV=10%（全池默认两档；
40 只已写入 `TV_BY_LEG` 逐标的覆盖——22/31 ETF + 18/21 真实指数，其余 12 只用全局两档）；
**没有涨跌方向判断** —— ER 只衡量「趋势走得干不干脆」，不预测上涨或下跌。

| 环节 | 规则 |
|---|---|
| 信号价 | 原 31 只 = **场内 ETF 前复权收盘**（`_long_klines.json`）；新增 21 只 = **真实指数收盘**（`_universe_index_klines.json`，信号用真实指数计算） |
| 波动率 | `vol20` = 20 日收益标准差 × √252（**每只标的各算各的**） |
| 风险预算 TV | 状态门 True → 趋势档（默认 **20%**）；False → 震荡档（默认 **10%**）；40 只有 `TV_BY_LEG` 逐标的覆盖；周末 / 半月 / 月末档各用专用表 `TV_BY_LEG_WEEK` / `TV_BY_LEG_HALFMONTH` / `TV_BY_LEG_MONTH`（各 52 只全表） |
| 状态门判据 | 默认门 = ER(20)：≥0.40 进、≤0.30 出、中间维持（滞回） |
| 仓位 | `min(1, TV(ER) / vol20)`，不加杠杆、下限 0 |
| 死区 | 幅度 `|Δ仓位| < 10pp` 不动手；时间距上次调仓 < 5 交易日不动手（暂定） |
| 看盘频率 | **每日收盘**（月末档作对照） |
| 成交 | `t` 日收盘决策 → **`t+1` 收盘成交** → 新仓位自 `t+2` 起承担收益 |
| 成本 | 回测口径（2026-12-24 用户指定）：场外基金持有不足 7 个自然日卖出 1.5%（FIFO 逐笔批次），其余买卖 0（场内 ETF / 场外满 7 日赎回均 0）；legacy 单边 0.1% 仅作研究脚本默认 |
| 空仓计息 | 未投部分按货基 `rule.CASH_ANNUAL`（1.40%）逐日计息 |

**「自适应」有两层**：①仓位随本标的 `vol20` 变；②TV 随 ER(20) 趋势纯度在两档间切换
（全局 20%/10%，40 只逐标的覆盖见 `TV_BY_LEG`）。其余参数冻结，全池共用。

**2026-12-14 改档（ER5/15）的依据** —— `research/probe_tv_level/`：
- 九档网格显示 TV 存在**平台**：震荡 5~10% × 趋势 10~15% 内部随便选，七腿平均夏普差异 ≤0.02；
  现行 10/20 恰好停在平台边缘（趋势档 ≥20% 后段均夏普从 0.70 掉到 0.52~0.59）。
- 逐档双升（同时胜过 10/20 的全样本与后段夏普）：**ER5/10 6/7、ER5/15 5/7**，10/20 为 0/7。
- 选 5/15 而非 5/10 的理由：ER5/10 后段夏普最高（0.70）但年化全线掉约 3pp；
  ER5/15 年化只掉约 1.5pp，A500/沪深300/恒科三腿全样本夏普更高（0.63/0.67/-0.02 vs 0.58/0.58/-0.07），
  且恒科是 ER5/15 唯一由负转正更明显的一档（后段 +0.12）。
- **不要用"扫甜点"动态定档**：`research/probe_tv_roll/` 的滚动样本外只有 1/7
  （样本内甜点 7/7 是过拟合），甜点每次重扫都在换档。平台区间是稳的，甜点不是。

## 2. 为什么单独成一支
在 v8 的波动层专项实测里出现了一个反直觉结果：**「金叉 × 波动层」反而打不过「只波动层」**。
既然价格方向门在样本里是净扣分项，v10 最初把方向门全部拿掉，只留风险预算；
2026-11-17 起按用户指定加入 **ER 趋势纯度**这一维（仍然不判涨跌），把纯风险预算升级成
「趋势干脆就敢持仓、来回磨就压仓」。

## 3. 已知边界（先读，再看数字）
- **没有涨跌方向判断，但有趋势状态门**：ER 只判「路径效率」，不判多空。
  慢熊里 ER 会切到 5% 档，比原纯波动层好，但仍不是价格方向门。
- **样本自真实指数起点起**（A500/HS300/NDX/SPX 2005、黄金 2013-07、
  科创50 `SH000688` 2019-12、恒生科技 `HKHSTECH` 2020-07）；后两条腿样本短，结论降权。
- **日频换手不低**：默认 D 档用 5 日死区压过一轮，但 ER 状态切换仍会让调仓高于固定 TV15；
  0.6% 场外口径下要重看成本，怕摩擦就调宽死区或改用固定 TV / v9。
- **永远满仓的错觉**：低 TV 档下平均仓位会被压到 40% 左右，急跌那几天还会再降；
  要看最低仓位与时间序列，别只看平均。

模拟结果，非投资建议。
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))       # v20_vol_layer/
_PARENT = os.path.dirname(_HERE)                          # strategies/tech_indicators/
_STRAT = os.path.dirname(_PARENT)                         # strategies/
_ROOT = os.path.dirname(_STRAT)                           # 仓库根
# 最后插入的排最前：仓库里有 5 个同名 data.py 和 data/ 命名空间包，顺序错了会静默换数据源。
for _p in (_ROOT, _STRAT, _PARENT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as vdata      # noqa: E402
import engine             # noqa: E402
import rule               # noqa: E402

if os.path.dirname(os.path.abspath(vdata.__file__)) != _HERE:
    raise RuntimeError(
        f"`import data` 解析到了 {vdata.__file__}，不是 v20_vol_layer/data.py。"
        f"请把本目录插到 sys.path[0]（或清 sys.modules 里的 'data'）再跑。")


LABEL = "V20 ER 自适应波动层（31只ETF + 21条真实指数 · 逐标的两档 + 5日死区）"

# ---------------------------------------------------------------- 1. 参数（唯一权威源）
POOL = tuple(rule.LEG_ORDER)    # 策略标的池：第三类 31 只 ETF + 第一/二类 21 条真实指数
ADAPTIVE = True                 # ER 切逐腿两档；False = 固定 TV（对照）
TV = 0.20                       # 趋势态目标波动（年化）；2026-12-16 改回 20%（全池默认）
TV_LOW = 0.10                   # 震荡态目标波动（年化）；2026-12-16 改回 10%（全池默认）

# ---- 逐标的 TV 覆盖（2026-12-16 ETF 22 只；2026-12-24 第一/二类 18 只，用户授权落地）----
# ETF 来源：research/probe_tv_grid_303040/_probe_tv_grid_303040.md §2「最佳通过档」，以
# ER10/20（20%/10%）为基准扫 35 对网格（趋势 0~40% × 震荡 0~20%，步长 5%，lo≤hi），
# 按 AGENTS.md §11 双路径判定（A：三段全过 + 全样本增幅 >0.1；B：三段 >−0.1 +
# MDD 改善 >5pp；两条路径均要求平均仓位暴露 ≥20%），取各标的通过档中全样本夏普
# 增幅最大者。22/31 只 ETF 通过，其余 9 只维持全局 20%/10%（见 README §0.1）；
# 以新档为基准的复扫见 research/probe_tv_grid_303040_reopt/。
# 第一/二类真实指数来源：research/probe_tv_grid_first2/_probe_tv_grid_first2.md
# （首扫 + reopt 复扫；18/21 通过，用户指定 4 只取 reopt B 路径回撤改善档），
# 0 通过的创业板50 / 英国富时100 / 恒生指数沿用全局 20%/10%。
TV_BY_LEG = {
    # 第三类 31 只 ETF：22 只通过（2026-12-16）
    "512070": (0.25, 0.00),  # 证券保险ETF易方达 7/35
    "512000": (0.25, 0.00),  # 券商ETF华宝 9/35
    "512200": (0.25, 0.00),  # 房地产ETF南方 8/35
    "516970": (0.05, 0.05),  # 基建ETF广发 4/35
    "515230": (0.20, 0.05),  # 软件ETF国泰 3/35
    "515880": (0.10, 0.05),  # 通信ETF国泰 2/35
    "159819": (0.10, 0.05),  # 人工智能ETF易方达 1/35
    "159732": (0.10, 0.05),  # 消费电子ETF华夏 2/35
    "562500": (0.20, 0.00),  # 机器人ETF华夏 3/35
    "159869": (0.10, 0.10),  # 游戏ETF华夏 1/35
    "512980": (0.10, 0.10),  # 传媒ETF广发 2/35
    "512660": (0.05, 0.05),  # 军工ETF国泰 2/35
    "161725": (0.25, 0.10),  # 白酒基金LOF 1/35
    "159928": (0.25, 0.05),  # 消费ETF汇添富 7/35
    "159996": (0.05, 0.05),  # 家电ETF国泰 4/35
    "515220": (0.05, 0.05),  # 煤炭ETF国泰 2/35
    "512400": (0.20, 0.05),  # 有色金属ETF南方 3/35
    "516780": (0.40, 0.00),  # 稀土ETF华泰柏瑞 11/35
    "159870": (0.15, 0.00),  # 化工ETF鹏华 7/35
    "516160": (0.20, 0.00),  # 新能源ETF南方 3/35
    "515790": (0.35, 0.00),  # 光伏ETF华泰柏瑞 12/35
    "159611": (0.15, 0.05),  # 电力ETF广发 3/35
    # 第一类宽基指数 / 另类（13 条中 12 条通过；#110 创业板50 0 通过）
    "000300.SH": (0.15, 0.00),  # #101 沪深 300 · reopt B 路径（用户指定）
    "000510.CSI": (0.20, 0.00),  # #102 中证 A500 · 7/35
    "000016.SH": (0.20, 0.00),  # #103 上证 50 · reopt B 路径（用户指定）
    "000001.SH": (0.15, 0.00),  # #104 上证指数 · reopt B 路径（用户指定）
    "000905.SH": (0.15, 0.00),  # #105 中证500 · reopt B 路径（用户指定）
    "000906.SH": (0.25, 0.00),  # #106 中证 800 · 9/35
    "000852.SH": (0.35, 0.00),  # #107 中证1000 · 9/35
    "932000.CSI": (0.40, 0.00),  # #108 中证2000 · 10/35
    "000688.SH": (0.10, 0.05),  # #109 科创 50 · 1/35
    "399006.SZ": (0.25, 0.00),  # #111 创业板 · 11/35
    "931643.CSI": (0.20, 0.05),  # #112 科创创业50 · 3/35
    "899050.BJ": (0.35, 0.00),  # #113 北证50 · 2/35
    # 第二类全球 / 跨境 QDII（8 条中 6 条通过；#205 英国富时100 / #208 恒生指数 0 通过）
    "NDX.GI": (0.15, 0.05),    # #201 纳指 100 · 4/35
    "SPX.GI": (0.05, 0.05),    # #202 标普 500 · 1/35
    "GDAXI.GI": (0.35, 0.15),  # #206 德国 DAX · 5/35（短样本，约 4 年）
    "N225.GI": (0.05, 0.05),   # #207 日经 225 · 2/35（短样本，约 4 年）
    "HSTECH.HI": (0.25, 0.05), # #209 恒生科技 · 3/35
    "930793.CSI": (0.15, 0.05), # #210 港股银行 · 3/35
}                               # 标的 -> (趋势档 TV, 震荡档 TV_LOW)；未列者用全局两档

# ---- 月频专用 TV 覆盖（2026-12-24 用户指令：专给月频用，不改上面的 TV_BY_LEG）----
# 来源：research/probe_tv_grid_month/_probe_tv_grid_month.py
# 基准 = 月频 + 上面 TV_BY_LEG（未列用全局 20%/10%）；35 对网格（趋势 0~40% × 震荡 0~20%，
# 步长 5%，lo≤hi），按 AGENTS.md §11 双路径判定（A 常规增强 / B 回撤改善，均要求平均仓位暴露 ≥20%）。
# 20/52 只有通过档（8 只 A + 12 只 B，其中 3 只 B 的最低通过档全样本夏普略低于基准但 MDD 改善
# >5pp），取通过档中全样本夏普增幅最大者；其余 32 只沿用基准对（= 覆盖腿取 TV_BY_LEG、
# 未覆盖腿取全局 20%/10%）。完整 52 只全表，只被 `TRIGGER="month"` 使用。
TV_BY_LEG_MONTH = {
    "512800": (0.05, 0.05),     # 银行ETF华宝 · 20%/10%→5%/5%（月频扫档 B）
    "512070": (0.15, 0.05),     # 证券保险ETF易方达 · 25%/0%→15%/5%（月频扫档 B）
    "512000": (0.05, 0.05),     # 券商ETF华宝 · 25%/0%→5%/5%（月频扫档 A+B）
    "512200": (0.25, 0.00),     # 房地产ETF南方 · 沿用基准对
    "516970": (0.05, 0.05),     # 基建ETF广发 · 沿用基准对
    "512480": (0.25, 0.05),     # 半导体ETF国联安 · 20%/10%→25%/5%（月频扫档 A）
    "515230": (0.20, 0.05),     # 软件ETF国泰 · 沿用基准对
    "515880": (0.15, 0.05),     # 通信ETF国泰 · 10%/5%→15%/5%（月频扫档 A）
    "159819": (0.10, 0.05),     # 人工智能ETF易方达 · 沿用基准对
    "159732": (0.10, 0.05),     # 消费电子ETF华夏 · 沿用基准对
    "562500": (0.20, 0.00),     # 机器人ETF华夏 · 沿用基准对
    "159869": (0.10, 0.10),     # 游戏ETF华夏 · 沿用基准对
    "512980": (0.10, 0.10),     # 传媒ETF广发 · 沿用基准对
    "512660": (0.05, 0.05),     # 军工ETF国泰 · 沿用基准对
    "159218": (0.20, 0.10),     # 卫星ETF招商 · 沿用基准对
    "161725": (0.30, 0.00),     # 白酒基金LOF · 25%/10%→30%/0%（月频扫档 B）
    "159928": (0.25, 0.05),     # 消费ETF汇添富 · 沿用基准对
    "159996": (0.05, 0.05),     # 家电ETF国泰 · 沿用基准对
    "159698": (0.15, 0.05),     # 粮食ETF鹏华 · 20%/10%→15%/5%（月频扫档 B）
    "159865": (0.25, 0.05),     # 养殖ETF国泰 · 20%/10%→25%/5%（月频扫档 B）
    "512010": (0.05, 0.05),     # 医药ETF易方达 · 20%/10%→5%/5%（月频扫档 B）
    "159992": (0.30, 0.05),     # 创新药ETF银华 · 20%/10%→30%/5%（月频扫档 B）
    "515220": (0.05, 0.05),     # 煤炭ETF国泰 · 沿用基准对
    "512400": (0.10, 0.05),     # 有色金属ETF南方 · 20%/5%→10%/5%（月频扫档 B）
    "516780": (0.40, 0.00),     # 稀土ETF华泰柏瑞 · 沿用基准对
    "159870": (0.15, 0.00),     # 化工ETF鹏华 · 沿用基准对
    "516160": (0.25, 0.00),     # 新能源ETF南方 · 20%/0%→25%/0%（月频扫档 A）
    "515790": (0.35, 0.00),     # 光伏ETF华泰柏瑞 · 沿用基准对
    "159326": (0.40, 0.05),     # 电网设备ETF华夏 · 20%/10%→40%/5%（月频扫档 A）
    "159566": (0.20, 0.10),     # 储能电池ETF易方达 · 沿用基准对
    "159611": (0.05, 0.05),     # 电力ETF广发 · 15%/5%→5%/5%（月频扫档 A）
    "000300.SH": (0.15, 0.00),  # 沪深 300 · 沿用基准对
    "000510.CSI": (0.20, 0.00), # 中证 A500 · 沿用基准对
    "000016.SH": (0.20, 0.00),  # 上证 50 · 沿用基准对
    "000001.SH": (0.15, 0.00),  # 上证指数 · 沿用基准对
    "000905.SH": (0.15, 0.00),  # 中证500 · 沿用基准对
    "000906.SH": (0.10, 0.05),  # 中证 800 · 25%/0%→10%/5%（月频扫档 B）
    "000852.SH": (0.35, 0.00),  # 中证1000 · 沿用基准对
    "932000.CSI": (0.25, 0.00), # 中证2000 · 40%/0%→25%/0%（月频扫档 B）
    "000688.SH": (0.10, 0.05),  # 科创 50 · 沿用基准对
    "399673.SZ": (0.25, 0.05),  # 创业板50 · 20%/10%→25%/5%（月频扫档 B）
    "399006.SZ": (0.25, 0.00),  # 创业板 · 沿用基准对
    "931643.CSI": (0.20, 0.05), # 科创创业50 · 沿用基准对
    "899050.BJ": (0.35, 0.00),  # 北证50 · 沿用基准对
    "NDX.GI": (0.15, 0.05),     # #201 纳指 100 · 沿用基准对
    "SPX.GI": (0.05, 0.05),     # #202 标普 500 · 沿用基准对
    "FTSE.GI": (0.20, 0.10),    # #205 英国富时100 · 沿用全局
    "GDAXI.GI": (0.35, 0.15),   # #206 德国 DAX · 沿用基准对
    "N225.GI": (0.05, 0.05),    # #207 日经 225 · 沿用基准对
    "HSI.HI": (0.15, 0.05),     # #208 恒生指数 · 20%/10%→15%/5%（月频扫档 B）
    "HSTECH.HI": (0.15, 0.05),  # #209 恒生科技 · 25%/5%→15%/5%（月频扫档 B）
    "930793.CSI": (0.05, 0.05), # #210 港股银行 · 15%/5%→5%/5%（月频扫档 A+B）
}                               # 只给 TRIGGER="month" 用；完整 52 只全表

# ---- 周末 / 半月定仓专用 TV 覆盖（2026-12-24 用户指令）----
# 来源：research/probe_tv_grid_week_halfmonth/_probe_tv_grid_week_halfmonth.py
# 基准 = 对应档位 + 现行 TV_BY_LEG（未列用全局 20%/10%）；35 对网格、§11 双路径判定，
# 与月频表同一口径；无通过档沿用基准对。完整 52 只全表，分别只给 TRIGGER="week" / "halfmonth" 使用。
TV_BY_LEG_WEEK = {
    "512800": (0.20, 0.10),     # 银行ETF华宝 · 沿用基准对
    "512070": (0.25, 0.00),     # 证券保险ETF易方达 · 沿用基准对
    "512000": (0.25, 0.00),     # 券商ETF华宝 · 沿用基准对
    "512200": (0.25, 0.00),     # 房地产ETF南方 · 沿用基准对
    "516970": (0.05, 0.05),     # 基建ETF广发 · 沿用基准对
    "512480": (0.20, 0.05),     # 半导体ETF国联安 · 20%/10%→20%/5%（周频扫档 B）
    "515230": (0.20, 0.05),     # 软件ETF国泰 · 沿用基准对
    "515880": (0.10, 0.05),     # 通信ETF国泰 · 沿用基准对
    "159819": (0.10, 0.05),     # 人工智能ETF易方达 · 沿用基准对
    "159732": (0.10, 0.05),     # 消费电子ETF华夏 · 沿用基准对
    "562500": (0.20, 0.00),     # 机器人ETF华夏 · 沿用基准对
    "159869": (0.15, 0.05),     # 游戏ETF华夏 · 10%/10%→15%/5%（周频扫档 B）
    "512980": (0.10, 0.10),     # 传媒ETF广发 · 沿用基准对
    "512660": (0.05, 0.05),     # 军工ETF国泰 · 沿用基准对
    "159218": (0.35, 0.10),     # 卫星ETF招商 · 20%/10%→35%/10%（周频扫档 A）
    "161725": (0.25, 0.10),     # 白酒基金LOF · 沿用基准对
    "159928": (0.25, 0.05),     # 消费ETF汇添富 · 沿用基准对
    "159996": (0.05, 0.05),     # 家电ETF国泰 · 沿用基准对
    "159698": (0.20, 0.10),     # 粮食ETF鹏华 · 沿用基准对
    "159865": (0.20, 0.05),     # 养殖ETF国泰 · 20%/10%→20%/5%（周频扫档 B）
    "512010": (0.10, 0.05),     # 医药ETF易方达 · 20%/10%→10%/5%（周频扫档 B）
    "159992": (0.35, 0.00),     # 创新药ETF银华 · 20%/10%→35%/0%（周频扫档 B）
    "515220": (0.05, 0.05),     # 煤炭ETF国泰 · 沿用基准对
    "512400": (0.10, 0.05),     # 有色金属ETF南方 · 20%/5%→10%/5%（周频扫档 B）
    "516780": (0.40, 0.00),     # 稀土ETF华泰柏瑞 · 沿用基准对
    "159870": (0.15, 0.00),     # 化工ETF鹏华 · 沿用基准对
    "516160": (0.20, 0.00),     # 新能源ETF南方 · 沿用基准对
    "515790": (0.35, 0.00),     # 光伏ETF华泰柏瑞 · 沿用基准对
    "159326": (0.20, 0.10),     # 电网设备ETF华夏 · 沿用基准对
    "159566": (0.20, 0.10),     # 储能电池ETF易方达 · 沿用基准对
    "159611": (0.15, 0.05),     # 电力ETF广发 · 沿用基准对
    "000300.SH": (0.15, 0.00),  # 沪深 300 · 沿用基准对
    "000510.CSI": (0.20, 0.00), # 中证 A500 · 沿用基准对
    "000016.SH": (0.20, 0.00),  # 上证 50 · 沿用基准对
    "000001.SH": (0.15, 0.00),  # 上证指数 · 沿用基准对
    "000905.SH": (0.15, 0.00),  # 中证500 · 沿用基准对
    "000906.SH": (0.25, 0.00),  # 中证 800 · 沿用基准对
    "000852.SH": (0.20, 0.00),  # 中证1000 · 35%/0%→20%/0%（周频扫档 B）
    "932000.CSI": (0.40, 0.00), # 中证2000 · 沿用基准对
    "000688.SH": (0.10, 0.05),  # 科创 50 · 沿用基准对
    "399673.SZ": (0.20, 0.05),  # 创业板50 · 20%/10%→20%/5%（周频扫档 B）
    "399006.SZ": (0.25, 0.00),  # 创业板 · 沿用基准对
    "931643.CSI": (0.20, 0.05), # 科创创业50 · 沿用基准对
    "899050.BJ": (0.35, 0.00),  # 北证50 · 沿用基准对
    "NDX.GI": (0.15, 0.05),     # #201 纳指 100 · 沿用基准对
    "SPX.GI": (0.05, 0.05),     # #202 标普 500 · 沿用基准对
    "FTSE.GI": (0.05, 0.05),    # #205 英国富时100 · 20%/10%→5%/5%（周频扫档 B）
    "GDAXI.GI": (0.35, 0.15),   # #206 德国 DAX · 沿用基准对
    "N225.GI": (0.05, 0.05),    # #207 日经 225 · 沿用基准对
    "HSI.HI": (0.05, 0.05),     # #208 恒生指数 · 20%/10%→5%/5%（周频扫档 B）
    "HSTECH.HI": (0.25, 0.05),  # #209 恒生科技 · 沿用基准对
    "930793.CSI": (0.15, 0.05), # #210 港股银行 · 沿用基准对
}                               # 只给 TRIGGER="week" 用；完整 52 只全表

TV_BY_LEG_HALFMONTH = {
    "512800": (0.10, 0.05),     # 银行ETF华宝 · 20%/10%→10%/5%（半月扫档 B）
    "512070": (0.25, 0.00),     # 证券保险ETF易方达 · 沿用基准对
    "512000": (0.05, 0.05),     # 券商ETF华宝 · 25%/0%→5%/5%（半月扫档 A+B）
    "512200": (0.25, 0.00),     # 房地产ETF南方 · 沿用基准对
    "516970": (0.05, 0.05),     # 基建ETF广发 · 沿用基准对
    "512480": (0.15, 0.05),     # 半导体ETF国联安 · 20%/10%→15%/5%（半月扫档 B）
    "515230": (0.20, 0.05),     # 软件ETF国泰 · 沿用基准对
    "515880": (0.10, 0.05),     # 通信ETF国泰 · 沿用基准对
    "159819": (0.10, 0.05),     # 人工智能ETF易方达 · 沿用基准对
    "159732": (0.10, 0.05),     # 消费电子ETF华夏 · 沿用基准对
    "562500": (0.20, 0.00),     # 机器人ETF华夏 · 沿用基准对
    "159869": (0.10, 0.10),     # 游戏ETF华夏 · 沿用基准对
    "512980": (0.10, 0.10),     # 传媒ETF广发 · 沿用基准对
    "512660": (0.05, 0.05),     # 军工ETF国泰 · 沿用基准对
    "159218": (0.20, 0.10),     # 卫星ETF招商 · 沿用基准对
    "161725": (0.30, 0.05),     # 白酒基金LOF · 25%/10%→30%/5%（半月扫档 B）
    "159928": (0.25, 0.05),     # 消费ETF汇添富 · 沿用基准对
    "159996": (0.05, 0.05),     # 家电ETF国泰 · 沿用基准对
    "159698": (0.05, 0.05),     # 粮食ETF鹏华 · 20%/10%→5%/5%（半月扫档 A+B）
    "159865": (0.25, 0.05),     # 养殖ETF国泰 · 20%/10%→25%/5%（半月扫档 B）
    "512010": (0.05, 0.05),     # 医药ETF易方达 · 20%/10%→5%/5%（半月扫档 B）
    "159992": (0.05, 0.05),     # 创新药ETF银华 · 20%/10%→5%/5%（半月扫档 B）
    "515220": (0.05, 0.05),     # 煤炭ETF国泰 · 沿用基准对
    "512400": (0.10, 0.05),     # 有色金属ETF南方 · 20%/5%→10%/5%（半月扫档 B）
    "516780": (0.40, 0.00),     # 稀土ETF华泰柏瑞 · 沿用基准对
    "159870": (0.15, 0.00),     # 化工ETF鹏华 · 沿用基准对
    "516160": (0.20, 0.00),     # 新能源ETF南方 · 沿用基准对
    "515790": (0.35, 0.00),     # 光伏ETF华泰柏瑞 · 沿用基准对
    "159326": (0.20, 0.10),     # 电网设备ETF华夏 · 沿用基准对
    "159566": (0.20, 0.10),     # 储能电池ETF易方达 · 沿用基准对
    "159611": (0.15, 0.05),     # 电力ETF广发 · 沿用基准对
    "000300.SH": (0.15, 0.00),  # 沪深 300 · 沿用基准对
    "000510.CSI": (0.15, 0.00), # 中证 A500 · 20%/0%→15%/0%（半月扫档 B）
    "000016.SH": (0.10, 0.05),  # 上证 50 · 20%/0%→10%/5%（半月扫档 B）
    "000001.SH": (0.15, 0.00),  # 上证指数 · 沿用基准对
    "000905.SH": (0.15, 0.00),  # 中证500 · 沿用基准对
    "000906.SH": (0.15, 0.00),  # 中证 800 · 25%/0%→15%/0%（半月扫档 B）
    "000852.SH": (0.35, 0.00),  # 中证1000 · 沿用基准对
    "932000.CSI": (0.30, 0.00), # 中证2000 · 40%/0%→30%/0%（半月扫档 B）
    "000688.SH": (0.10, 0.05),  # 科创 50 · 沿用基准对
    "399673.SZ": (0.15, 0.05),  # 创业板50 · 20%/10%→15%/5%（半月扫档 B）
    "399006.SZ": (0.25, 0.00),  # 创业板 · 沿用基准对
    "931643.CSI": (0.20, 0.05), # 科创创业50 · 沿用基准对
    "899050.BJ": (0.35, 0.00),  # 北证50 · 沿用基准对
    "NDX.GI": (0.05, 0.05),     # #201 纳指 100 · 15%/5%→5%/5%（半月扫档 B）
    "SPX.GI": (0.05, 0.05),     # #202 标普 500 · 沿用基准对
    "FTSE.GI": (0.05, 0.05),    # #205 英国富时100 · 20%/10%→5%/5%（半月扫档 B）
    "GDAXI.GI": (0.35, 0.15),   # #206 德国 DAX · 沿用基准对
    "N225.GI": (0.05, 0.05),    # #207 日经 225 · 沿用基准对
    "HSI.HI": (0.05, 0.05),     # #208 恒生指数 · 20%/10%→5%/5%（半月扫档 B）
    "HSTECH.HI": (0.10, 0.10),  # #209 恒生科技 · 25%/5%→10%/10%（半月扫档 B）
    "930793.CSI": (0.15, 0.05), # #210 港股银行 · 沿用基准对
}                               # 只给 TRIGGER="halfmonth" 用；完整 52 只全表
ER_N = 20                       # Kaufman 效率比窗口
ER_HI, ER_LO = 0.40, 0.30       # ER 阈值（带滞回，中间维持）
VOL_WIN = 20                    # 波动率窗口（日）。probe 里 10/20/60 都试过，20 最好
DEAD = 0.10                     # 幅度死区：|Δ仓位| < 10pp 不动手
DEAD_DAYS = 5                   # 时间死区：距上次调仓 < 5 交易日不动手（默认 D 档）

# ---- 状态门（可插拔）------------------------------------------------
# 语义：门为 True → 用 `TV`（趋势档），False → 用 `TV_LOW`（震荡档）。
# `er` 是默认、也是唯一通过「四组审计」（条件收益 / 同暴露 / 随机对照 / 替代状态）的判据：
# 纳指 / 黄金 / 科创50 p=0.00 强显著、标普弱显著；A500 / 沪深300 / 恒科 **等价于随机状态**
# （见 `research/probe_er_validity/`）。
# 替代门已按同一口径全量审计（`research/probe_gate_audit/`，7 腿 × 5 门 × 150 次随机对照）：
# 28 次对比做 BH-FDR 校正后 **0 项存活**，故 `STATE_BY_LEG` 保持空 = 全池 `er`。
# `mom`/`ma200` 是方向判据，在长期上涨标的上趋势态占比 65%~79%，退化成固定高档位。
# 接入新标的按 README §0.2 的四步走；上述审计结论留作研究背景，不再作为接入前置条件。
STATE = "er"                    # 全池默认状态门：er / mom / volreg / ma200 / none
STATE_BY_LEG = {}               # 逐腿覆盖，如 {"spx": "mom"}；未列腿用 STATE（审计后为空）
MOM_N = 20                      # mom 门：过去 N 日净变化 > 0
MA_WIN = 200                    # ma200 门：收盘 > N 日均线
REG_WIN = 756                   # volreg 门：vol 的 N 日滚动中位（3 年）
FLOOR = 0.0                     # 仓位下限（0 = 极端波动时可以完全空仓）
TRIGGER = "daily"               # "daily" = 逐日重算（默认）; "week" = 周末定仓; "month" = 月末定仓
SIGNAL = "mixed"                # 原 31 只 ETF 前复权收盘 + 新增 21 只真实指数收盘
COST = 0.001                    # 单边成本（legacy 研究脚本默认；V20 回测按 OTC 赎回费口径，见下）
OTC_REDEEM_FEE = 0.015          # 场外基金 7 日内赎回费 1.5%（2026-12-24 用户指定回测口径）
OTC_REDEEM_DAYS = 7             # 持有不足 7 个自然日（含买卖当日）卖出按 OTC_REDEEM_FEE 计
CASH_ANNUAL = rule.CASH_ANNUAL  # 空仓计息（1.40%，与 v7/v8 同口径）

W = {k: 1.0 / len(POOL) for k in POOL}     # 历史字段：分腿回测已不用组合权重，保留兼容


def params(**kw):
    """参数打包：敏感性扫描用 `**{...}` 覆盖，不必改模块常量。"""
    p = dict(POOL=POOL, ADAPTIVE=ADAPTIVE, TV=TV, TV_LOW=TV_LOW,
             TV_BY_LEG=TV_BY_LEG, TV_BY_LEG_MONTH=TV_BY_LEG_MONTH,
             TV_BY_LEG_WEEK=TV_BY_LEG_WEEK, TV_BY_LEG_HALFMONTH=TV_BY_LEG_HALFMONTH,
             ER_N=ER_N, ER_HI=ER_HI, ER_LO=ER_LO,
             VOL_WIN=VOL_WIN, DEAD=DEAD, DEAD_DAYS=DEAD_DAYS, FLOOR=FLOOR,
             TRIGGER=TRIGGER, SIGNAL=SIGNAL, COST=COST, CASH_ANNUAL=CASH_ANNUAL,
             STATE=STATE, STATE_BY_LEG=STATE_BY_LEG,
             MOM_N=MOM_N, MA_WIN=MA_WIN, REG_WIN=REG_WIN)
    p.update(kw)
    return p


# ---------------------------------------------------------------- 2. 数据
def load_nav(leg, mode=None):
    """该标的的价格序列：31 只 ETF 前复权收盘 / 21 条真实指数收盘（`vdata.series_for_leg`）。"""
    return vdata.series_for_leg(leg).dropna()


def load_signal(leg, as_of=None):
    """信号口径：原 31 只 = ETF 前复权收盘；新增 21 只 = **真实指数收盘**，与 `load_nav()` 同源。

    ⚠ 统一走 `vdata.series_for_leg()` 分派（ETF 走 `_long_klines.json`，真实指数走
    `index_data.py` → `_universe_index_klines.json`；两者都只写已收盘 bar）。
    缺库就报错，不降级到别的口径（AGENTS.md §7 fail-fast）。

    `as_of` 只保留 `<= as_of` 的观测 —— 前视检验靠它把「当时能看到的数据」真的截断掉。
    """
    s = vdata.series_for_leg(leg).dropna()
    if as_of is not None:
        s = s.loc[s.index <= pd.Timestamp(as_of)]
    return s


def signal_of(leg, p=None, as_of=None):
    """信号价 = 该标的真实指数收盘（新增 21 只）或 ETF 前复权收盘（原 31 只），缺数据就报错。"""
    return load_signal(leg, as_of=as_of)


def month_ends(idx):
    """每月最后一个交易日（含样本末根，便于口径对齐）。"""
    idx = pd.DatetimeIndex(idx)
    out = [idx[i] for i in range(len(idx) - 1)
           if (idx[i].year, idx[i].month) != (idx[i + 1].year, idx[i + 1].month)]
    if len(idx):
        out.append(idx[-1])
    return out


def week_ends(idx):
    """每周最后一个交易日（ISO 周，含样本末根，便于口径对齐）。"""
    idx = pd.DatetimeIndex(idx)
    keys = [(d.isocalendar()[0], d.isocalendar()[1]) for d in idx]
    out = [idx[i] for i in range(len(idx) - 1) if keys[i] != keys[i + 1]]
    if len(idx):
        out.append(idx[-1])
    return out


def half_month_ends(idx):
    """每月 15 日（或之前最近交易日）+ 月末最后一个交易日（含样本末根）。"""
    idx = pd.DatetimeIndex(idx)
    out = []
    for _ym, grp in pd.Series(idx, index=idx).groupby([idx.year, idx.month]):
        out.append(grp.index[-1])
        d15 = grp[grp.index <= pd.Timestamp(year=grp.index[0].year,
                                            month=grp.index[0].month, day=15)]
        if len(d15):
            out.append(d15.index[-1])
    return sorted(set(out))


# ---------------------------------------------------------------- 3. 信号
def vol_series(leg, p=None, as_of=None):
    """年化已实现波动：`win` 日收益标准差 × √252（**每条腿各算各的**）。"""
    p = p or params()
    sig = signal_of(leg, p, as_of=as_of)
    if not len(sig):
        return pd.Series(dtype="float64")
    return sig.pct_change().rolling(int(p["VOL_WIN"]), min_periods=int(p["VOL_WIN"])
                                    ).std(ddof=1) * np.sqrt(252.0)


def efficiency_ratio(px, n=ER_N):
    """Kaufman ER(n) = |20 日净变动| / 20 日路径总变动；只判趋势纯度，不判涨跌。"""
    s = px.astype("float64")
    return (s - s.shift(int(n))).abs() / s.diff().abs().rolling(int(n)).sum()


def er_state(er, hi=ER_HI, lo=ER_LO):
    """ER≥hi → 趋势态 True；≤lo → 震荡态 False；中间维持（带滞回）。"""
    fast, out = False, []
    for v in er.to_numpy(dtype=float):
        if not np.isnan(v):
            if v >= float(hi):
                fast = True
            elif v <= float(lo):
                fast = False
        out.append(fast)
    return pd.Series(out, index=er.index, dtype=bool)


def state_er(sig, p):
    """门① er（默认）：Kaufman ER 路径纯度 + 滞回。唯一通过四组审计的判据。"""
    return er_state(efficiency_ratio(sig, p["ER_N"]), p["ER_HI"], p["ER_LO"])


def state_mom(sig, p):
    """门② mom：过去 N 日净变化 > 0（价格方向）。标普上替代 er 后段 0.55→0.68。"""
    return (sig.astype("float64") - sig.astype("float64").shift(int(p["MOM_N"])) > 0).fillna(False)


def state_volreg(sig, p):
    """门③ volreg：当前 vol < 其 N 日滚动中位（低波动=好状态）。黄金上 1.15→1.33。"""
    v = sig.pct_change().rolling(int(p["VOL_WIN"]), min_periods=int(p["VOL_WIN"])
                                 ).std(ddof=1) * np.sqrt(252.0)
    med = v.rolling(int(p["REG_WIN"]), min_periods=252).median()
    return (v < med).fillna(False)


def state_ma(sig, p):
    """门④ ma200：收盘 > N 日均线（长期方向）。恒科上后段 -0.13→+0.11。"""
    ma = sig.rolling(int(p["MA_WIN"]), min_periods=int(p["MA_WIN"])).mean()
    return (sig > ma).fillna(False)


def state_none(sig, p):
    """门⑤ none：恒 False = 永远用震荡档 TV_LOW，无状态门（审计不过的腿用这个最诚实）。"""
    return pd.Series(False, index=sig.index, dtype=bool)


STATE_GATES = {"er": state_er, "mom": state_mom, "volreg": state_volreg,
               "ma": state_ma, "ma200": state_ma, "none": state_none}


def state_of(leg, p=None, as_of=None):
    """该腿的布尔状态序列（True→`TV`，False→`TV_LOW`）。门型 = `STATE_BY_LEG[leg]` 或 `STATE`。

    ⚠ **换门必须先过审计**：`research/probe_er_validity/`（门本身）+
    `research/probe_gate_audit/`（门 × 腿全量，含 BH-FDR 校正）。未过审计就用替代门 =
    用单次后段夏普挑参，极易过拟合；现行审计结论是 0/28 候选门经得起校正。
    """
    p = p or params()
    sig = signal_of(leg, p, as_of=as_of)
    if not len(sig):
        return pd.Series(dtype=bool, index=sig.index)
    kind = (p.get("STATE_BY_LEG") or {}).get(leg, p.get("STATE", "er"))
    fn = STATE_GATES.get(str(kind).lower())
    if fn is None:
        raise KeyError(f"未知状态门 {kind!r}，可选 {sorted(STATE_GATES)}")
    return fn(sig, p).reindex(sig.index).fillna(False).astype(bool)


def tv_series(leg, p=None, as_of=None):
    """风险预算 TV 序列：状态门选逐腿两档（默认全局 20%/10%，逐腿覆盖见 `TV_BY_LEG`）；`ADAPTIVE=False` 恒为 `TV`。

    状态门走 `state_of()`，可按腿覆盖（`STATE_BY_LEG`）或整池替换（`STATE`）：
    `er`（默认）/ `mom` / `volreg` / `ma200` / `none`。详见 `STATE_GATES` 与审计说明。

    逐腿档位走 `tv_pair()`：`TV_BY_LEG` 里列出的腿用各自 `(趋势档, 震荡档)`，
    其余腿用全局 `TV`/`TV_LOW`。
    """
    p = p or params()
    sig = signal_of(leg, p, as_of=as_of)
    if not len(sig):
        return pd.Series(dtype="float64", index=sig.index)
    hi, lo = tv_pair(leg, p)
    if not p.get("ADAPTIVE", False):
        return pd.Series(float(hi), index=sig.index)
    fast = state_of(leg, p, as_of=as_of)
    return pd.Series(np.where(fast, float(hi), float(lo)), index=sig.index)


def tv_pair(leg, p=None):
    """该腿的 `(趋势档 TV, 震荡档 TV_LOW)`：`TV_BY_LEG[leg]` 优先，否则全局两档。"""
    p = p or params()
    ov = (p.get("TV_BY_LEG") or {}).get(leg)
    if ov:
        if len(ov) != 2:
            raise ValueError(f"TV_BY_LEG[{leg!r}] 须为 (趋势档, 震荡档) 两元组，实际 {ov!r}")
        return float(ov[0]), float(ov[1])
    return float(p["TV"]), float(p["TV_LOW"])


def raw_scale(leg, p=None, as_of=None):
    """未过死区的目标仓位 `clip(min(1, TV(ER)/vol), FLOOR, 1)`；预热 / vol=0 → 1.0。"""
    p = p or params()
    sig = signal_of(leg, p, as_of=as_of)
    if not len(sig):
        return pd.Series(dtype="float64")
    v = vol_series(leg, p, as_of=as_of).reindex(sig.index)
    tv = tv_series(leg, p, as_of=as_of).reindex(sig.index)
    s = (tv / v).replace([np.inf, -np.inf], np.nan).clip(upper=1.0).fillna(1.0)
    return s.clip(lower=float(p["FLOOR"]), upper=1.0)


def deadzone(tgt, dead, gap=0):
    """幅度死区 + 时间死区：`|新目标−现仓|≥dead` 且距上次≥gap 日才动手。"""
    g = tgt.to_numpy(dtype=float)
    out = np.empty(len(g))
    if not len(g):
        return pd.Series(dtype="float64", index=tgt.index)
    cur, last = float(g[0]), 0
    out[0] = cur
    for i in range(1, len(g)):
        if abs(g[i] - cur) >= float(dead) - 1e-12 and (i - last) >= int(gap):
            cur, last = float(g[i]), i
        out[i] = cur
    return pd.Series(out, index=tgt.index, dtype="float64")


def target_raw(leg, p=None, as_of=None):
    """信号日历上的目标仓位（`d` 日收盘定 → `d+1` 收盘成交）。"""
    p = p or params()
    t = raw_scale(leg, p, as_of=as_of)
    if not len(t):
        return t
    dead = float(p["DEAD"])
    gap = int(p.get("DEAD_DAYS", 0)) if p.get("ADAPTIVE", False) else 0
    return deadzone(t, dead, gap) if dead > 0 or gap > 0 else t


def target_now(leg, p=None):
    """最新一根信号日上的目标仓位（每日报告用）。"""
    t = target_raw(leg, p)
    return float(t.iloc[-1]) if len(t) else 1.0


def decisions_month(leg, p=None, ends=month_ends):
    """低频定仓档：默认每月最后一个交易日收盘定仓，次一交易日成交。

    `ends` 可换 `week_ends` / `half_month_ends` 得到周末 / 半月档；都读 `raw_scale()`（不过日频死区）。
    """
    p = p or params()
    sig = signal_of(leg, p)
    sc = raw_scale(leg, p).reindex(sig.index).ffill().fillna(1.0)
    out = []
    for d in ends(sig.index):
        v = float(sc.loc[d])
        if not np.isfinite(v):
            continue
        out.append(dict(date=d, close=float(sig.loc[d]), vol=float(vol_series(leg, p).loc[d]),
                        target=float(np.clip(v, 0.0, 1.0))))
    return out


def decisions_week(leg, p=None):
    """周末档：每周最后一个交易日收盘定仓，次一交易日成交。"""
    return decisions_month(leg, p, ends=week_ends)


def decisions_halfmonth(leg, p=None):
    """半月档：每月 15 日附近与月末最后一个交易日收盘定仓，次一交易日成交。"""
    return decisions_month(leg, p, ends=half_month_ends)


def state_daily(nav_index, leg, p=None, as_of=None):
    """日频：`d` 日收盘决策 → **`d+1` 收盘成交**（`run_leg()` 再 `shift(1)` 让收益自 `d+2` 起）。"""
    raw = target_raw(leg, p, as_of=as_of)
    idx = pd.DatetimeIndex(nav_index)
    if not len(raw):
        return pd.Series(1.0, index=idx, dtype="float64")
    return raw.reindex(idx).ffill().fillna(1.0).shift(1).fillna(1.0)


def state_series(nav_index, dec, p=None):
    """把月末决策映射到净值日历：**决策日的次一根净值日成交**，其余时间保持。"""
    idx = pd.DatetimeIndex(nav_index)
    vals = {}
    for x in dec:
        if x["date"] < idx[0]:          # 早于净值起点的决策不可交易
            continue
        pos = int(idx.searchsorted(x["date"], side="right"))
        if pos < len(idx):
            vals[idx[pos]] = float(x["target"])
    s = pd.Series(vals, dtype="float64").sort_index().reindex(idx).ffill()
    return s.fillna(1.0)


def build(leg, **kw):
    """-> (nav, state, dec)。

    `TRIGGER="daily"`（默认）：日频状态，`dec` = **目标仓位的变化点**（信号日），用 `TV_BY_LEG`；
    `TRIGGER="week"`：周末定仓（用 `TV_BY_LEG_WEEK`）；
    `TRIGGER="halfmonth"`：半月定仓（每月 15 日附近 + 月末，用 `TV_BY_LEG_HALFMONTH`）；
    `TRIGGER="month"`：月末定仓（用 `TV_BY_LEG_MONTH`）；
    以上周末/半月/月末均为次一交易日成交；显式传入 `TV_BY_LEG=...` 时以传入为准。
    """
    p = params(**kw)
    trig = str(p["TRIGGER"])
    if "TV_BY_LEG" not in kw:
        if trig == "month":
            p["TV_BY_LEG"] = p["TV_BY_LEG_MONTH"]
        elif trig == "week":
            p["TV_BY_LEG"] = p["TV_BY_LEG_WEEK"]
        elif trig == "halfmonth":
            p["TV_BY_LEG"] = p["TV_BY_LEG_HALFMONTH"]
    nav = load_nav(leg)
    if trig in ("week", "month", "halfmonth"):
        if trig == "week":
            dec = decisions_week(leg, p)
        elif trig == "month":
            dec = decisions_month(leg, p)
        else:
            dec = decisions_halfmonth(leg, p)
        return nav, state_series(nav.index, dec, p), dec
    tgt = target_raw(leg, p)
    return nav, state_daily(nav.index, leg, p), actions(tgt, since=nav.index[0])


# ---------------------------------------------------------------- 4. 回测
def redeem_fee_series(state, rate=None, days=None):
    """场外赎回费逐日序列（占当日净值的比例）：FIFO 逐笔批次，持有不足 `days` 个自然日
    （含买卖当日）的卖出部分按 `rate` 计，其余卖出 / 所有买入为 0。

    仓位是连续值：每次加仓记一笔批次（date, size），减仓按先进先出（FIFO）消耗批次；
    持有天数 = (卖出日 − 买入日).days + 1（与 bond_cash v7 的 `hold_days` 同口径）。
    返回与 `state` 同索引的 Series（0 = 当日无赎回费）。
    """
    fee_rate = OTC_REDEEM_FEE if rate is None else float(rate)
    win = OTC_REDEEM_DAYS if days is None else int(days)
    s = state.astype(float)
    out = np.zeros(len(s), dtype=float)
    lots = []                                   # [[买入日, 份额], ...] 先进先出
    prev = 0.0
    for i, (d, v) in enumerate(zip(s.index, s.to_numpy(dtype=float))):
        dv = float(v) - prev
        if dv > 1e-12:
            lots.append([d, dv])
        elif dv < -1e-12:
            need = -dv
            charged = 0.0
            while need > 1e-12 and lots:
                buy_d, size = lots[0]
                take = min(size, need)
                if (d - buy_d).days + 1 < win:
                    charged += take * fee_rate
                size -= take
                need -= take
                if size <= 1e-12:
                    lots.pop(0)
                else:
                    lots[0][1] = size
            out[i] = charged
        prev = float(v)
    return pd.Series(out, index=s.index, dtype="float64")


def run_leg(state, nav, cost=None, cash=None, redeem_fee=None, redeem_days=None):
    """单腿净值（起点 = 1）。

    `state[t]` = 第 t 根**收盘成交后**的仓位 → 它只能赚 **t+1** 的收益（`shift(1)`），
    否则就是「用当日收盘才知道的仓位吃当日收益」的前视。

    `cost` 为按换手比例的单边成本；`redeem_fee` / `redeem_days` 为场外赎回费
    （默认 None = 不启用，仅 legacy 单边成本口径）。V20 回测：场外基金腿
    `cost=0, redeem_fee=OTC_REDEEM_FEE, redeem_days=OTC_REDEEM_DAYS`，场内 ETF 腿 `cost=0`。
    """
    c = COST if cost is None else float(cost)
    rf = CASH_ANNUAL if cash is None else float(cash)
    cash_d = (1.0 + rf) ** (1.0 / 252) - 1.0
    ret = nav.pct_change().fillna(0.0)
    hold = state.astype(float).shift(1)
    if len(hold):
        hold.iloc[0] = float(state.iloc[0])
    d = state.astype(float).diff().fillna(0.0).abs()
    fee = redeem_fee_series(state, redeem_fee, redeem_days) if redeem_fee else 0.0
    r = hold * ret + (1.0 - hold) * cash_d - d * c - fee
    return (1.0 + r).cumprod()


def portfolio(navs, states, weight=None, cost=None, cash=None):
    """两腿组合净值（默认等权）。逐日线性加权 + 各腿成本。"""
    weight = weight or W
    cols = list(navs)
    idx = navs[cols[0]].index
    c = COST if cost is None else float(cost)
    rf = CASH_ANNUAL if cash is None else float(cash)
    cash_d = (1.0 + rf) ** (1.0 / 252) - 1.0
    rets = {k: navs[k].pct_change().fillna(0.0) for k in cols}
    sts = {k: states[k].astype(float).reindex(idx).ffill() for k in cols}
    eff = {k: sts[k].shift(1) for k in cols}
    for k in cols:
        if len(eff[k]):
            eff[k].iloc[0] = float(sts[k].iloc[0])
    nav, out, inv = 1.0, [], []
    for i, _d in enumerate(idx):
        r, e_sum = 0.0, 0.0
        for k in cols:
            e = float(eff[k].iloc[i])                     # 昨日收盘的仓位赚今日收益
            w = float(weight.get(k, 0.0))                 # 权重表可为子集，未列腿按 0
            r += w * (e * float(rets[k].iloc[i]) + (1.0 - e) * cash_d)
            e_sum += w * e
            if i > 0:                                     # 今日收盘成交的仓位变化才付成本
                r -= w * abs(float(sts[k].iloc[i]) - float(sts[k].iloc[i - 1])) * c
        nav *= (1.0 + r)
        out.append(nav)
        inv.append(e_sum)
    return pd.Series(out, index=idx, name="nav"), float(np.mean(inv))


def perf(nav):
    """绩效指标（复用 engine.metrics：年化 / 波动 / 最大回撤 / 夏普）。"""
    return engine.metrics(nav)


def calmar(nav, mdd=None):
    """年化 / |最大回撤|。"""
    m = engine.metrics(nav)
    d = m["mdd"] if mdd is None else mdd
    return m["ann"] / abs(d) if d else float("nan")


def mdd_sampled(nav, freq="ME"):
    """**月末采样**的最大回撤（与 v7/v8/v9 同一度量口径，便于并排比较）。"""
    me = nav.resample(freq).last().dropna()
    if not len(me):
        return float("nan")
    return float((me / me.cummax() - 1.0).min())


def actions(state, eps=1e-9, since=None):
    """把仓位序列折成调仓动作（信号日历上；`since` 裁掉净值起点之前的点）。"""
    s = state.astype(float).to_numpy()
    idx = state.index
    out, prev = [], 0
    for i in range(1, len(s)):
        if abs(s[i] - s[i - 1]) > eps:
            d = idx[i]
            if since is not None and d < pd.Timestamp(since):
                prev = i
                continue
            out.append(dict(date=d, frm=float(s[i - 1]), to=float(s[i]),
                            kind="buy" if s[i] > s[i - 1] else "sell", gap=i - prev))
            prev = i
    return out


def exposure(state):
    """平均仓位（0–1）。"""
    return float(state.astype(float).mean()) if len(state) else 0.0


def turnover(state):
    """累计换手（倍本金）= Σ|Δ仓位|。"""
    return float(state.astype(float).diff().fillna(0.0).abs().sum())


def n_trades(state):
    """调仓次数（含首次建仓以外的每一次变动）。"""
    return int((state.astype(float).diff().fillna(0.0).abs() > 1e-12).sum())


def yearly(nav):
    """按自然年切分的年度收益（首尾为不完整年度）。"""
    out, seg = {}, {}
    vals = nav.to_numpy(dtype=float)
    for i, d in enumerate(nav.index):
        y = str(d.year)
        st = 1.0 if i == 0 else vals[i - 1]
        if y not in seg:
            seg[y] = [st, vals[i]]
        seg[y][1] = vals[i]
    for y, (a, b) in seg.items():
        out[y] = b / a - 1.0
    return out


def window_nav(nav, start, end):
    """按日期窗口切片（用于压力窗口）。"""
    return nav.loc[(nav.index >= pd.Timestamp(start)) & (nav.index <= pd.Timestamp(end))]


def fmt_pct(x, nd=2):
    return "—" if x is None else f"{x * 100:+.{nd}f}%"


LEVEL_TXT = {1.0: "满仓", 0.75: "七五仓", 0.5: "半仓", 0.25: "二五仓", 0.0: "清仓"}


def level_name(x):
    """仓位 -> 中文档位名（图上标注与每日报告共用）。"""
    return LEVEL_TXT.get(round(float(x), 2), f"{float(x):.0%}")


def _self_check():
    """快速自检：样本、当前目标仓位、波动率、调仓次数。"""
    for k in POOL:
        nav, st, dec = build(k)
        assert float(st.max()) <= 1.0 + 1e-12 and float(st.min()) >= -1e-12, (k, st.min(), st.max())
        _n, st_m, dec_m = build(k, TRIGGER="month")
        v = float(vol_series(k).iloc[-1])
        tv_now = float(tv_series(k).iloc[-1])
        fast_now = bool(state_of(k).iloc[-1])
        kind = STATE_BY_LEG.get(k, STATE)
        hi_p, lo_p = tv_pair(k)
        tv_tag = f"TV{hi_p:.0%}/{lo_p:.0%}" + ("*" if k in (TV_BY_LEG or {}) else "")
        src = "IDX " if rule.LEGS[k].get("signal") == "index" else "ETF "
        print(f"{src} {k} {rule.LEGS[k]['name']}: 净值 {nav.index[0].date()}~{nav.index[-1].date()} "
              f"n={len(nav)} · 当前 {st.iloc[-1]:.0%}（月末档 {st_m.iloc[-1]:.0%}）· "
              f"目标 {target_now(k):.0%} = min(1, {tv_now:.0%}/{v:.0%}) · "
              f"{kind} {'趋势态' if fast_now else '震荡态'} · {tv_tag} · "
              f"日频调仓 {len(dec)} 次 / 月末决策 {len(dec_m)} 条 · "
              f"仓位区间 {st.min():.0%}~{st.max():.0%}（均值 {st.mean():.0%}）")
    print(f"ER 自适应波动层（默认 {'开' if ADAPTIVE else '关'}）· 状态门 {STATE} "
          f"（逐腿覆盖 {STATE_BY_LEG or '无'}）· ER{ER_N} {ER_HI:.2f}/{ER_LO:.2f} → "
          f"TV {TV:.0%}/{TV_LOW:.0%}"
          f"（逐腿覆盖 {TV_BY_LEG or '无'}）· vol{VOL_WIN} · "
          f"死区 {DEAD:.0%}/{DEAD_DAYS}日 · 下限 {FLOOR:.0%} · "
          f"触发 {TRIGGER} · 信号 {SIGNAL} · 单边成本 {COST:.1%} · 空仓 {CASH_ANNUAL:.2%}")


if __name__ == "__main__":
    _self_check()
