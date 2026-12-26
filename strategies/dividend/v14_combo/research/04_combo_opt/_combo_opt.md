# V14 · 流程第 4 步（重启）：单因子口径冻结后的组合层机制研究

> 生成 2026-12-26 · 数据截至 **2026-12-11** · 脚本 `strategies/dividend/v14_combo/research/04_combo_opt/_combo_opt.py`。
> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。

## 0. 重启定位、冻结口径与搜索规模

**重启前提**：第 3 步 `03_single_factor_opt` 在 46 个变体上检验了 `ma3` / `ewm3` / `lag1` / `hyst5` 四个正交优化方向，四方向平均 Sharpe 增量全为负、§11 有效提升 ≥2/3 为 0/46，即**各单因子策略已无改进空间**。本步因此不做任何单因子后处理或重新选型，全部搜索预算转向**组合层机制**。

**唯一校准源**：`research/02_per_factor_table/_per_factor_table.json` 的逐因子最佳「校准窗 × 换算公式 × 温度仓位表」三件套，与第 3 步基线完全一致；`rule.py` 静态参数未同步（27 个变体差异），按 §9 / §11 不改生产参数，仅把生产 `dev250`（T20 / aggr_deep）作为同窗对照 `P_dev250`。

**因果闸门（前置，先于筛选）**：`01_factor_gate.RELEASE_LAG` 已把次月公布的宏观 CPI 同比与 `real_dy` 的 CPI 分项滞后 1 月到「t 月末已公布」信息集；再显式排除发布时滞 ≥1 月且滞后后年度胜率崩塌、缺乏可辩护传导机制的 `cpi_yoy`、`real_dy`，不进入候选池与组合搜索（证据见 `research/_lessons.md`）。

**组合层机制（先定型、后看结果）**：以生产锚定 `dev250` 为参照，①候选池两两组合 × 4 种系数聚合：`mean` / `min` / `max` / `geo`（几何平均）；②**温度分布分位闸 + 横截面规则族**（参考 `v4_rsi` 决策规则、阈值按温度分布分位标定）：温度来源 = 候选池 9 单因子温度 + 36 对 `geo` 融合温度，规则变体 = `[gate]`（仅时间闸 + 池内等权）、`[xs1/2/3]`（仅最冷 top1/2/3 等权）、`[gate+xs1/2/3]`（双闸相乘）。闸门不照搬 RSI14 的绝对 70/50，而是按训练段（前 70%）板块温度分布取分位，匹配 V4 原始 RSI14 的 4.1% 清仓 / 46.2% 减半触发占比（约 82/58，详见 §2.4 与 `research/v4_gate_recalib/`）；③**连续分位闸 + 软横截面**：同锚点把三档闸线性化（≤half 满仓、≥clear 清仓、中间线性过渡），配 softmax（τ=2）软横截面，作为稳健性 / 样本外变体检验（§2.5）；④**【多机制族集成】**：仓位层前三 × 温度层前三 × 5 个混合权重 λ=0.20~0.80（§2.7），检验两类互补风险特征能否把有效前沿往外推。阶段二共 **604 个配置 × 3 样本**（含 9 个单因子与生产锚定对照）。

**阶段三~五（2026-12-25 追加）**：沿用同一候选池、第 2 步冻结三件套与同一套机制网格，把因子数从 2 扩展到 3 / 4 / 5：①仓位系数聚合 C(9,k)×4 = 336 / 504 / 504；②k 因子几何平均融合温度 × 9 种温度规则（`[gate]` / `[xs1..3]` / `[gate+xs1..3]` / `[cgate]` / `[cgate+soft2]`）= 756 / 1134 / 1134；③各阶段仓位层前三 × 温度层前三 × 5 个混合权重 λ 的跨层集成各 45。三阶段合计 1137 / 1683 / 1683 配置，全部阶段合计 **5107 个配置 × 3 样本**；阶段三~五仅作研究，不改第 5~7 步与每日信号的下游输入（§6 / §8.4 / §9）。

**回测口径**：月末再平衡、单边 0.10%、现金 1.5%/年；ΔSharpe 相对各样本等权恒持基准；§11 路径 A/B 判定要求平均仓位 ≥20%；统一共同窗上所有因子严格可比。

| 样本 | 共同月区间 | 月数 |
|---|---|---|
| A股4指数（合成收益） | 2018-12-31~2026-10-31 | 95 |
| 含港股5指数（合成收益） | 2020-10-31~2026-10-31 | 73 |
| 7只基金净值 | 2024-04-30~2026-10-31 | 31 |

**过拟合防线**：同平均仓位恒定基准（分离真实择时与降仓位）、多重比较分布基线、每样本 70% / 30% 前推样本外验证。

## 1. 阶段一：因子筛选结果

| 因子族 | 变体键 | 第2步三件套 | ΔSharpe | 年化超额 | 回撤改善 | 仓位 | §11 | 档位 | 发布时滞 | 排除原因 |
|---|---|---|---|---|---|---|---|---|---|---|
| 动量 `mom` | `mom12` | `W60/TPCT/uniform5_hi` | +0.424 | +1.11pp | +5.20pp | 37% | 3/3 | CORE | 0 | 入选 |
| 最大回撤 `mdd` | `dd` | `W60/T20/uniform5_hi` | +0.373 | +0.94pp | +6.93pp | 31% | 3/3 | CORE | 0 | 入选 |
| 乖离率 `dev` | `dev250` | `W60/TPCT/uniform5` | +0.306 | +1.49pp | +5.23pp | 47% | 3/3 | CORE | 0 | 入选 |
| 成交额拥挤度 `crowd` | `amt_chg` | `W60/T20/boil_only` | +0.305 | +2.56pp | +0.67pp | 88% | 3/3 | CORE | 0 | 入选 |
| 52 周价格位置 `pos52` | `pos52` | `W60/TPCT/uniform5_hi` | +0.272 | +0.71pp | +6.05pp | 38% | 3/3 | CORE | 0 | 入选 |
| 布林位置 `boll` | `boll20` | `W60/T20/uniform5` | +0.257 | +1.47pp | +6.77pp | 50% | 2/3 | EXT | 0 | 入选 |
| 股息率 `dy` | `dy_chg` | `W60/T20/uniform5_hi` | +0.246 | +0.61pp | +2.23pp | 57% | 3/3 | CORE | 0 | 入选 |
| 分红率 `payout` | `payout_chg` | `W60/TPCT/uniform5` | +0.232 | -1.48pp | +5.51pp | 41% | 3/3 | — | 0 | 年化超额≤0 |
| RSI `rsi` | `rsi6` | `W60/T65/boil_only` | +0.217 | +2.85pp | +0.93pp | 86% | 3/3 | CORE | 0 | 入选 |
| 通胀同比 `cpi_yoy` | `cpi_yoy` | `W24/T20/aggr_deep` | +0.201 | +0.54pp | +6.08pp | 70% | 3/3 | — | +1月 | 发布时滞+1月；滞后后年度胜率崩塌且缺因果传导，排除 |
| PB `pb` | `pb` | `W36/T65/uniform5_hi` | +0.191 | +0.84pp | +4.99pp | 60% | 3/3 | CORE | 0 | 入选 |
| 股债利差 `spread` | `spread_chg` | `W36/T20/aggr` | +0.131 | +1.05pp | -0.72pp | 79% | 2/3 | — | 0 | ΔSharpe<0.20 |
| 实际股息率 `real_dy` | `real_dy` | `W36/TPCT/step_up` | +0.110 | -0.50pp | +3.42pp | 73% | 2/3 | — | +1月 | 发布时滞+1月；滞后后年度胜率崩塌且缺因果传导，排除 |
| PE `pe` | `pe_chg` | `W36/T20/boil_only` | +0.100 | +0.94pp | +0.88pp | 87% | 1/3 | — | 0 | §11 仅1/3 |
| 市场广度 `breadth` | `breadth` | `W36/T65/no_boil` | +0.094 | +0.36pp | +3.92pp | 76% | 2/3 | — | 0 | ΔSharpe<0.20 |
| 沪深 300 PE `hs300_pe` | `hs300_pe` | `W60/T20/uniform5` | +0.091 | -1.43pp | +5.35pp | 51% | 2/3 | — | 0 | 年化超额≤0；ΔSharpe<0.20 |
| 波动率 `vol` | `vol20` | `W24/T20/boil_only` | +0.068 | +0.56pp | +1.10pp | 88% | 1/3 | — | 0 | §11 仅1/3 |
| 10Y 国债收益率 `y10` | `y10` | `W60/T65/boil_only` | +0.066 | +0.49pp | +3.32pp | 93% | 1/3 | — | 0 | §11 仅1/3 |
| 美债期限利差 `term_spread` | `term_spread` | `W36/T65/uniform5_hi` | +0.047 | -0.75pp | +4.15pp | 59% | 2/3 | — | 0 | 年化超额≤0；ΔSharpe<0.20 |
| Beta `beta` | `beta` | `W60/T20/uniform5` | +0.046 | -0.89pp | +3.72pp | 65% | 1/3 | — | 0 | 年化超额≤0；§11 仅1/3 |
| 美债实际利率 `dfii10` | `dfii10` | `W24/TPCT/step_dn` | +0.045 | -0.28pp | +0.17pp | 72% | 1/3 | — | 0 | 年化超额≤0；§11 仅1/3 |
| 股债收益比 `ratio` | `ratio` | `W60/T20/aggr_deep` | +0.021 | -0.21pp | +2.84pp | 90% | 1/3 | — | 0 | 年化超额≤0；§11 仅1/3 |
| VIX `vix` | `vix` | `W36/T65/full` | +0.001 | +0.06pp | +0.06pp | 100% | 0/3 | — | 0 | full 回落；§11 仅0/3 |

**CORE（8）**：`pb`、`dy_chg`、`amt_chg`、`dd`、`dev250`、`rsi6`、`mom12`、`pos52`。
**EXT（1）**：`boll20`。

### 1.1 候选池仓位系数相关性（跨维度低关联核对）

|  | `pb` | `dy_chg` | `amt_chg` | `dd` | `dev250` | `rsi6` | `mom12` | `pos52` | `spread_chg` |
|---|---|---|---|---|---|---|---|---|---|
| `pb` | 1.00 | -0.36 | 0.12 | 0.37 | 0.29 | 0.02 | 0.22 | 0.33 | -0.18 |
| `dy_chg` | -0.36 | 1.00 | 0.03 | 0.06 | 0.16 | -0.00 | 0.26 | 0.04 | 0.58 |
| `amt_chg` | 0.12 | 0.03 | 1.00 | 0.14 | 0.18 | 0.20 | 0.19 | 0.12 | 0.08 |
| `dd` | 0.37 | 0.06 | 0.14 | 1.00 | 0.77 | 0.24 | 0.48 | 0.82 | 0.10 |
| `dev250` | 0.29 | 0.16 | 0.18 | 0.77 | 1.00 | 0.21 | 0.65 | 0.80 | 0.16 |
| `rsi6` | 0.02 | -0.00 | 0.20 | 0.24 | 0.21 | 1.00 | 0.10 | 0.26 | -0.05 |
| `mom12` | 0.22 | 0.26 | 0.19 | 0.48 | 0.65 | 0.10 | 1.00 | 0.49 | 0.24 |
| `pos52` | 0.33 | 0.04 | 0.12 | 0.82 | 0.80 | 0.26 | 0.49 | 1.00 | 0.06 |
| `spread_chg` | -0.18 | 0.58 | 0.08 | 0.10 | 0.16 | -0.05 | 0.24 | 0.06 | 1.00 |

> 候选池由全门槛 CORE 与每维度补充代表并集构成；同维度可能同时存在 CORE 因子与补充代表，组合时需核对相关系数，避免重复下注同一风险源。

### 1.2 优秀单因子前三（按平均 ΔSharpe，仅记录供后续步骤使用）

| 排名 | 变体键 | 因子族 | 第2步三件套 | ΔSharpe | 年化超额 | 仓位 | §11 | 发布时滞 |
|---|---|---|---|---|---|---|---|---|
| 1 | `mom12` | 动量 | `W60/TPCT/uniform5_hi` | +0.424 | +1.11pp | 37% | 3/3 | 0 |
| 2 | `dd` | 最大回撤 | `W60/T20/uniform5_hi` | +0.373 | +0.94pp | 31% | 3/3 | 0 |
| 3 | `dev250` | 乖离率 | `W60/TPCT/uniform5` | +0.306 | +1.49pp | 47% | 3/3 | 0 |

> 前三：`mom12`、`dd`、`dev250`仅作记录口径；两两仓位系数相关 `mom12`–`dd` +0.48、`mom12`–`dev250` +0.65、`dd`–`dev250` +0.77；第 5 步候选池见 §1.3。

### 1.3 组合候选池：全门槛 CORE + 每维度放宽门槛补充

| 维度 | 入选因子 | 因子族 | 第2步三件套 | ΔSharpe | 年化超额 | §11 | 判定 |
|---|---|---|---|---|---|---|---|
| 估值/安全边际 | `dy_chg` | 股息率 | `W60/T20/uniform5_hi` | +0.246 | +0.61pp | 3/3 | 入选（已在 CORE，维度代表重合） |
| 相对价值/机会成本 | `spread_chg` | 股债利差 | `W36/T20/aggr` | +0.131 | +1.05pp | 2/3 | 入选（放宽门槛后本维度最优，补充进池） |
| 质量/可持续性 | `payout_chg` | 分红率 | `W60/TPCT/uniform5` | +0.232 | -1.48pp | 3/3 | 本维度全差：最优 payout_chg ΔSharpe +0.232、超额 -1.48pp、§11 3/3，未达 ΔSharpe≥0.10 / 超额>0 / §11≥2/3 |
| 低波/防御 | `dd` | 最大回撤 | `W60/T20/uniform5_hi` | +0.373 | +0.94pp | 3/3 | 入选（已在 CORE，维度代表重合） |
| 价格/技术位置 | `mom12` | 动量 | `W60/TPCT/uniform5_hi` | +0.424 | +1.11pp | 3/3 | 入选（已在 CORE，维度代表重合） |
| 宏观/利率 | `y10` | 10Y 国债收益率 | `W60/T65/boil_only` | +0.066 | +0.49pp | 1/3 | 本维度全差：最优 y10 ΔSharpe +0.066、超额 +0.49pp、§11 1/3，未达 ΔSharpe≥0.10 / 超额>0 / §11≥2/3 |

**候选池（9）**：`pb`、`dy_chg`、`amt_chg`、`dd`、`dev250`、`rsi6`、`mom12`、`pos52`、`spread_chg`（CORE `pb`、`dy_chg`、`amt_chg`、`dd`、`dev250`、`rsi6`、`mom12`、`pos52` + 维度补充 `spread_chg`）。

## 2. 阶段二：组合层机制总览（2 因子）

### 2.1 组合层机制族聚合对照（哪一类组合机制真正带来增量）

表中 `single` / `prod_anchor` 为单因子与生产锚定对照，其余 10 族均为组合层机制；温度分位闸与连续闸族的温度来源为 9 个单因子温度 + 36 对 `geo` 融合温度（共 45 张）。单元格按该机制族全部配置的三样本平均指标统计；「择时差」= 相对同平均仓位恒定基准的 ΔSharpe 增量（`_lessons.md` §3）。以下 §2.2~§2.7 按「单因子 → 仓位聚合 → 温度分位闸 → 连续闸 → 单机制族排序 → 【多机制族集成】」逐族展开，§2.8 给出全部策略排序。

| 机制族 | 所属机制族 | 描述 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 三样本全过§11数 |
|---|---|---|---|---|---|---|---|---|---|---|
| single | 对照 · 单因子 / Baseline · Single Factor | 9 个候选池因子各自查表得仓位系数，作为组合层基线 | 9 | +0.287 | +0.266 | +0.425 | +0.257 | +1.36pp | 56% | 4/9 |
| prod_anchor | 对照 · 生产锚定 / Baseline · Production Anchor | rule.py 静态口径 dev250（T20/aggr_deep）同窗对照 | 1 | +0.336 | +0.336 | +0.336 | +0.313 | +3.45pp | 69% | 0/1 |
| pair_mean | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子先各自查表得仓位系数，再等权平均 | 36 | +0.306 | +0.303 | +0.442 | +0.276 | +1.41pp | 56% | 21/36 |
| pair_min | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子仓位系数取 min（最保守，偏向低仓） | 36 | +0.378 | +0.387 | +0.526 | +0.335 | +0.75pp | 36% | 15/36 |
| pair_max | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子仓位系数取 max（最激进，偏向高仓） | 36 | +0.221 | +0.210 | +0.454 | +0.203 | +1.98pp | 77% | 10/36 |
| pair_geo | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子仓位系数取几何平均 √(m1·m2)，平滑保守 | 36 | +0.386 | +0.394 | +0.530 | +0.346 | +1.44pp | 41% | 19/36 |
| rule_gate | 组合层 · 温度分位闸 / Combination · Quantile Gate | 训练段按温度分布取分位（约 82/58，匹配 V4 RSI14 触发率）的三档板块闸 + 池内等权 | 45 | +0.232 | +0.234 | +0.404 | +0.211 | +2.13pp | 73% | 16/45 |
| rule_xs | 组合层 · 温度横截面 / Combination · Cross-sectional Selection | 仅按融合温度升序取最冷 top1/2/3 等权，无时间闸 | 135 | -0.009 | -0.019 | +0.319 | -0.013 | +0.36pp | 100% | 0/135 |
| rule_gate_xs | 组合层 · 温度分位闸 / Combination · Quantile Gate | 分位三档时间闸 × 最冷 top1/2/3 等权（V4 双闸温度替换） | 135 | +0.214 | +0.209 | +0.685 | +0.193 | +2.46pp | 73% | 10/135 |
| cgate_gate | 组合层 · 连续闸平滑 / Combination · Continuous Gate Smoothing | 三档硬闸线性化为连续过渡（≤half 满仓、≥clear 清仓）+ 池内等权 | 45 | +0.268 | +0.266 | +0.412 | +0.249 | +2.89pp | 75% | 24/45 |
| cgate_soft | 组合层 · 连续闸平滑 / Combination · Continuous Gate Smoothing | 连续闸 × softmax 软横截面（τ=2，池内温度标准差归一化） | 45 | +0.254 | +0.241 | +0.580 | +0.234 | +3.45pp | 75% | 2/45 |
| ensemble_blend | 组合层 · 跨层集成 / Combination · Cross-layer Ensemble | 仓位层前三 × 温度层前三按 W=(1−λ)W_pos+λW_temp 凸组合，λ=0.20~0.80 | 45 | +0.605 | +0.601 | +0.689 | +0.576 | +4.76pp | 60% | 45/45 |

### 2.2 单因子机制族（对照）

`single` 为候选池 9 个因子各自查表得仓位系数；`prod_anchor` 为 `rule.py` 静态口径 `dev250`（T20 / aggr_deep）同窗对照。本族仅作组合层基线，不构成组合机制。

| 机制族 | 所属机制族 | 描述 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 三样本全过§11数 |
|---|---|---|---|---|---|---|---|---|---|---|
| single | 对照 · 单因子 / Baseline · Single Factor | 9 个候选池因子各自查表得仓位系数，作为组合层基线 | 9 | +0.287 | +0.266 | +0.425 | +0.257 | +1.36pp | 56% | 4/9 |
| prod_anchor | 对照 · 生产锚定 / Baseline · Production Anchor | rule.py 静态口径 dev250（T20/aggr_deep）同窗对照 | 1 | +0.336 | +0.336 | +0.336 | +0.313 | +3.45pp | 69% | 0/1 |

**本族 Top 5（共 10 配置按 §11 通过数 → ΔSharpe）**：

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | S_dd | single | +0.425 | +0.377 | +1.30pp | +7.95pp | 28% | 3/3 | A+B/A+B/A+B |
| 2 | S_mom12 | single | +0.424 | +0.382 | +1.11pp | +5.20pp | 37% | 3/3 | A+B/A/A+B |
| 3 | S_amt_chg | single | +0.305 | +0.293 | +2.56pp | +0.67pp | 88% | 3/3 | A/A/A |
| 4 | S_dy_chg | single | +0.246 | +0.215 | +0.61pp | +2.23pp | 57% | 3/3 | A/A/A |
| 5 | P_dev250 | prod_anchor | +0.336 | +0.313 | +3.45pp | +1.51pp | 69% | 2/3 | A/A/— |

### 2.3 仓位聚合机制族（两因子 × 4 种系数聚合）

候选池 9 因子的无序两两配对 C(9,2)=36 对 × `mean` / `min` / `max` / `geo` 四种仓位系数聚合，共 144 配置；两因子都只查各自第 2 步最佳表，不改任何单因子参数。

| 机制族 | 所属机制族 | 描述 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 三样本全过§11数 |
|---|---|---|---|---|---|---|---|---|---|---|
| pair_mean | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子先各自查表得仓位系数，再等权平均 | 36 | +0.306 | +0.303 | +0.442 | +0.276 | +1.41pp | 56% | 21/36 |
| pair_min | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子仓位系数取 min（最保守，偏向低仓） | 36 | +0.378 | +0.387 | +0.526 | +0.335 | +0.75pp | 36% | 15/36 |
| pair_max | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子仓位系数取 max（最激进，偏向高仓） | 36 | +0.221 | +0.210 | +0.454 | +0.203 | +1.98pp | 77% | 10/36 |
| pair_geo | 组合层 · 仓位聚合 / Combination · Position-layer Aggregation | 两因子仓位系数取几何平均 √(m1·m2)，平滑保守 | 36 | +0.386 | +0.394 | +0.530 | +0.346 | +1.44pp | 41% | 19/36 |

**优秀组合前三（供第 5/6/7 步下游使用）**：按 §11 通过数 → 平均ΔSharpe → 年化超额；温度分位闸 + 横截面规则族单列于 §2.4，【多机制族集成】单列于 §2.7，均不混入本表，避免静默改变第 5/6/7 步与每日信号的策略输入。

| 排名 | 组合配置 | 机制族 | 因子相关 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg[geo] | pair_geo | +0.03 | +0.530 | +0.500 | +2.13pp | +4.42pp | 56% | 3/3 | A+B/A/A+B |
| 2 | dy_chg+amt_chg[min] | pair_min | +0.03 | +0.526 | +0.492 | +1.10pp | +5.91pp | 50% | 3/3 | A+B/A/A+B |
| 3 | amt_chg+dd[geo] | pair_geo | +0.14 | +0.521 | +0.476 | +1.19pp | +6.97pp | 32% | 3/3 | A+B/A+B/B |

**本族 Top 5 代表配置（全 144 配置按 §11 通过数 → ΔSharpe）**：

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg[geo] | pair_geo | +0.530 | +0.500 | +2.13pp | +4.42pp | 56% | 3/3 | A+B/A/A+B |
| 2 | dy_chg+amt_chg[min] | pair_min | +0.526 | +0.492 | +1.10pp | +5.91pp | 50% | 3/3 | A+B/A/A+B |
| 3 | amt_chg+dd[geo] | pair_geo | +0.521 | +0.476 | +1.19pp | +6.97pp | 32% | 3/3 | A+B/A+B/B |
| 4 | amt_chg+dd[min] | pair_min | +0.491 | +0.442 | +0.28pp | +8.02pp | 26% | 3/3 | A+B/A+B/B |
| 5 | dd+mom12[max] | pair_max | +0.454 | +0.416 | +2.46pp | +5.38pp | 44% | 3/3 | A+B/A/A+B |


### 2.4 温度分布分位闸 + 横截面规则族（新增机制族）

**标定口径**：V4 的 70/50 是 RSI14 绝对刻度的经验阈值，换到 V14 校准温度上清仓触发率会放大约 4 倍（`research/v4_gate_recalib/`）。故本族闸门不用 70/50，而是在每样本前 70% 训练段的板块温度均值分布上取分位，匹配 V4 原始 RSI14 的 4.1% 清仓 / 46.2% 减半触发率（结果约 82/58，无前视、不按样本内收益调参）。下表以 `T_amt_chg+dd[geo]` 展示逐样本实际阈值与全样本触发占比：

| 样本 | 训练段 clear | 训练段 half | 全样本清仓/减半/满仓 |
|---|---|---|---|
| A股4指数（合成收益） | 80.4 | 53.5 | 5.3% / 47.4% / 47.4% |
| 含港股5指数（合成收益） | 81.5 | 58.2 | 5.5% / 45.2% / 49.3% |
| 7只基金净值 | 83.0 | 63.5 | 3.2% / 41.9% / 54.8% |

| 规则变体 | 配置数 | 3/3数 | 最优配置 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|---|
| rule_gate | 45 | 16/45 | T_amt_chg+dd[geo][gate] | +0.404 | +0.383 | +4.09pp | +4.11pp | 72% | 3/3 | A+B/A/A |
| rule_xs | 135 | 0/135 | T_dy_chg+amt_chg[geo][xs1] | +0.163 | +0.160 | +3.08pp | +0.98pp | 100% | 2/3 | A/A/— |
| rule_gate_xs | 135 | 10/135 | T_amt_chg+dd[geo][gate+xs1] | +0.685 | +0.664 | +9.01pp | +3.01pp | 72% | 3/3 | A+B/A/A |

**本族 Top 5（全 315 配置按 §11 通过数 → ΔSharpe，完整排序见 §2.6）**：

| 配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|
| T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | +0.685 | +0.664 | +9.01pp | +3.01pp | 72% | 3/3 | A+B/A/A |
| T_amt_chg+dd[geo][gate+xs2] | rule_gate_xs | +0.520 | +0.499 | +6.64pp | +4.27pp | 72% | 3/3 | A+B/A/A |
| T_amt_chg+dd[geo][gate+xs3] | rule_gate_xs | +0.448 | +0.427 | +5.40pp | +3.92pp | 72% | 3/3 | A+B/A/A |
| T_amt_chg+mom12[geo][gate+xs1] | rule_gate_xs | +0.407 | +0.386 | +6.25pp | +1.97pp | 73% | 3/3 | A+B/A/A |
| T_amt_chg+dd[geo][gate] | rule_gate | +0.404 | +0.383 | +4.09pp | +4.11pp | 72% | 3/3 | A+B/A/A |

**同因子两种组合路径对照**：仓位层 `amt_chg+dd[geo]` ΔSharpe +0.521 / 超额 +1.19pp / 仓位 32%；温度层 `T_amt_chg+dd[geo][gate+xs2]` ΔSharpe +0.520 / 超额 +6.64pp / 仓位 72%。同为最冷 top2 时 Sharpe 几乎持平（差 -0.001）但年化超额高 +5.45pp、仓位高 40pp（波动同步放大）；把 top2 收紧到 top1 后 ΔSharpe 升至 +0.685，但单标的集中度与换手显著上升，须结合 §8 多重比较与样本外结果判定增量。

### 2.5 连续分位闸 + 软横截面（稳健性 / 样本外说明）

沿用 §2.4 同锚点分位（约 82/58），把三档硬闸线性化为连续过渡 g(Q̄)=clip((q_c−Q̄)/(q_c−q_h),0,1)，横截面仅保留 softmax（τ=2）；共 45 温度 × 2 变体 = 90 配置。连续化**未实现降波动**：`[cgate+soft2]` 年化波动 14.76% 略高于硬闸 `[gate+xs1]` 的 14.31%、换手 43.3% vs 44.1%，ΔSharpe +0.580 低于 +0.685（平均仓位 72%→78% 抬升市场 beta，抵消档位平滑）。但作为**稳健性 / 样本外变体**有价值：`cgate_gate` 24/45 过 §11 3/3，高于硬闸 `rule_gate` 16/45，且 `T_amt_chg+dd[geo][cgate+soft2]` 是 §8.2「含港股5指数（合成收益）」训练段选中的样本外组合（测试 ΔSharpe +0.479 > 全样本最优 +0.470）。本族单列于 `cgate_family_top`，未进第 5/6/7 步下游。

| 规则变体 | 配置数 | 3/3数 | 最优配置 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|---|
| cgate_gate | 45 | 24/45 | T_dd+mom12[geo][cgate] | +0.412 | +0.394 | +4.97pp | +1.45pp | 77% | 3/3 | A/A/A |
| cgate_soft | 45 | 2/45 | T_amt_chg+dd[geo][cgate+soft2] | +0.580 | +0.562 | +8.22pp | +2.29pp | 78% | 3/3 | A/A/A |

### 2.6 单机制族排序 Top 20（不含多机制族集成）

排序范围为 §2.2~§2.5 的单一机制族全部配置（共 559 个），按 §11 通过数 → ΔSharpe → 年化超额；【多机制族集成】45 配置单列于 §2.7，含阶段二全部 604 配置的排序见 §2.8。

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | +0.685 | +0.664 | +9.01pp | +3.01pp | 72% | 3/3 | A+B/A/A |
| 2 | T_amt_chg+dd[geo][cgate+soft2] | cgate_soft | +0.580 | +0.562 | +8.22pp | +2.29pp | 78% | 3/3 | A/A/A |
| 3 | dy_chg+amt_chg[geo] | pair_geo | +0.530 | +0.500 | +2.13pp | +4.42pp | 56% | 3/3 | A+B/A/A+B |
| 4 | dy_chg+amt_chg[min] | pair_min | +0.526 | +0.492 | +1.10pp | +5.91pp | 50% | 3/3 | A+B/A/A+B |
| 5 | amt_chg+dd[geo] | pair_geo | +0.521 | +0.476 | +1.19pp | +6.97pp | 32% | 3/3 | A+B/A+B/B |
| 6 | T_amt_chg+dd[geo][gate+xs2] | rule_gate_xs | +0.520 | +0.499 | +6.64pp | +4.27pp | 72% | 3/3 | A+B/A/A |
| 7 | amt_chg+dd[min] | pair_min | +0.491 | +0.442 | +0.28pp | +8.02pp | 26% | 3/3 | A+B/A+B/B |
| 8 | dd+mom12[max] | pair_max | +0.454 | +0.416 | +2.46pp | +5.38pp | 44% | 3/3 | A+B/A/A+B |
| 9 | T_amt_chg+dd[geo][gate+xs3] | rule_gate_xs | +0.448 | +0.427 | +5.40pp | +3.92pp | 72% | 3/3 | A+B/A/A |
| 10 | dy_chg+mom12[min] | pair_min | +0.445 | +0.397 | +0.20pp | +7.14pp | 28% | 3/3 | A+B/A+B/A+B |
| 11 | dd+mom12[mean] | pair_mean | +0.442 | +0.397 | +1.22pp | +7.06pp | 32% | 3/3 | A+B/A+B/A+B |
| 12 | dy_chg+mom12[geo] | pair_geo | +0.439 | +0.394 | +0.87pp | +5.95pp | 32% | 3/3 | A+B/A/A+B |
| 13 | dy_chg+dd[geo] | pair_geo | +0.438 | +0.386 | +0.92pp | +7.04pp | 23% | 3/3 | A+B/A+B/A+B |
| 14 | rsi6+mom12[min] | pair_min | +0.437 | +0.392 | +1.05pp | +5.40pp | 33% | 3/3 | A+B/A/A+B |
| 15 | rsi6+mom12[geo] | pair_geo | +0.435 | +0.394 | +2.07pp | +4.21pp | 40% | 3/3 | A+B/A/A+B |
| 16 | S_dd | single | +0.425 | +0.377 | +1.30pp | +7.95pp | 28% | 3/3 | A+B/A+B/A+B |
| 17 | S_mom12 | single | +0.424 | +0.382 | +1.11pp | +5.20pp | 37% | 3/3 | A+B/A/A+B |
| 18 | mom12+spread_chg[geo] | pair_geo | +0.422 | +0.382 | +1.66pp | +4.09pp | 41% | 3/3 | A+B/A/A+B |
| 19 | T_pb+dy_chg[geo][cgate+soft2] | cgate_soft | +0.421 | +0.397 | +4.99pp | +2.93pp | 68% | 3/3 | A/A/A |
| 20 | dd+spread_chg[geo] | pair_geo | +0.420 | +0.374 | +1.80pp | +6.36pp | 31% | 3/3 | A+B/A+B/A+B |

### 2.7 【多机制族集成】（仓位层 × 温度层线性集成，45 配置）

**动机**：仓位层组合（低波、低换手、渐变分散）与温度层分位闸（高收益、高波动、集中最冷）风险特征互补。按 `W_mix=(1−λ)·W_pos+λ·W_temp` 凸组合，仓位层前三 × 温度层前三 × λ∈{0.20, 0.35, 0.50, 0.65, 0.80}。
**判定**：必须同时优于两个父机制（§11 A/B）才算集成有效；另检验`σ_mix < (1−λ)σ_pos+λσ_temp` 的真实分散化收益与 `timing`（排除仅靠加仓位）。

| 机制族 | 配置数 | 3/3数 | 最优配置 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|---|
| ensemble_blend | 45 | 45/45 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | +0.689 | +0.667 | +7.65pp | +4.10pp | 69% | 3/3 | A+B/A/A |

**【多机制族集成】排序 Top 20（45 配置按 §11 通过数 → ΔSharpe）**：

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.689 | +0.667 | +7.65pp | +4.10pp | 69% | 3/3 | A+B/A/A |
| 2 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.689 | +0.665 | +7.45pp | +4.30pp | 68% | 3/3 | A+B/A/A |
| 3 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.686 | +0.660 | +7.46pp | +3.88pp | 64% | 3/3 | A+B/A/A |
| 4 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.686 | +0.662 | +6.63pp | +4.40pp | 67% | 3/3 | A+B/A/A |
| 5 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.686 | +0.660 | +6.27pp | +4.88pp | 65% | 3/3 | A+B/A/A |
| 6 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.681 | +0.652 | +6.29pp | +4.53pp | 58% | 3/3 | A+B/A/A |
| 7 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.675 | +0.647 | +5.09pp | +5.28pp | 61% | 3/3 | A+B/A/A+B |
| 8 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.674 | +0.648 | +5.61pp | +4.59pp | 64% | 3/3 | A+B/A/A+B |
| 9 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.669 | +0.636 | +5.12pp | +5.14pp | 52% | 3/3 | A+B/A/A |
| 10 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.35 | ensemble_blend | +0.653 | +0.624 | +3.90pp | +5.63pp | 58% | 3/3 | A+B/A/A+B |
| 11 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.35 | ensemble_blend | +0.651 | +0.623 | +4.58pp | +4.65pp | 62% | 3/3 | A+B/A/A+B |
| 12 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.35 | ensemble_blend | +0.645 | +0.609 | +3.95pp | +5.70pp | 46% | 3/3 | A+B/A/A+B |
| 13 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.20 | ensemble_blend | +0.615 | +0.583 | +2.71pp | +5.76pp | 55% | 3/3 | A+B/A/A+B |
| 14 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.20 | ensemble_blend | +0.612 | +0.584 | +3.54pp | +4.56pp | 59% | 3/3 | A+B/A/A+B |
| 15 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][cgate+soft2]@0.50 | ensemble_blend | +0.608 | +0.582 | +4.73pp | +5.07pp | 64% | 3/3 | A+B/A/A |
| 16 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][cgate+soft2]@0.50 | ensemble_blend | +0.607 | +0.583 | +5.25pp | +4.39pp | 67% | 3/3 | A+B/A/A |
| 17 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.20 | ensemble_blend | +0.607 | +0.567 | +2.77pp | +6.26pp | 40% | 3/3 | A+B/A+B/A+B |
| 18 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][cgate+soft2]@0.65 | ensemble_blend | +0.605 | +0.583 | +6.15pp | +4.10pp | 70% | 3/3 | A+B/A/A |
| 19 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][cgate+soft2]@0.65 | ensemble_blend | +0.605 | +0.581 | +5.79pp | +4.58pp | 68% | 3/3 | A+B/A/A |
| 20 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][cgate+soft2]@0.35 | ensemble_blend | +0.603 | +0.575 | +3.66pp | +5.44pp | 60% | 3/3 | A+B/A/A |

**有效前沿诊断（主例 `dy_chg+amt_chg[geo]` × `T_amt_chg+dd[geo][gate+xs1]`）**：

两父机制相关性（三样本平均）：月收益相关 +0.836、逐月仓位系数相关 +0.380。

| λ(温度层) | ΔSharpe | 相对线性插值ΔSharpe | 年化超额 | 年化波动 | 线性插值波动 | 分散化降波 | 月换手 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.00 | +0.530 | +0.000 | +2.13pp | 9.56% | 9.56% | +0.00pp | 14.6% | 56% | 3/3 | A+B/A/A+B |
| 0.20 | +0.612 | +0.051 | +3.54pp | 10.17% | 10.51% | +0.35pp | 19.5% | 59% | 3/3 | A+B/A/A+B |
| 0.35 | +0.651 | +0.066 | +4.58pp | 10.76% | 11.23% | +0.46pp | 24.0% | 62% | 3/3 | A+B/A/A+B |
| 0.50 | +0.674 | +0.066 | +5.61pp | 11.46% | 11.94% | +0.48pp | 28.7% | 64% | 3/3 | A+B/A/A+B |
| 0.65 | +0.686 | +0.055 | +6.63pp | 12.24% | 12.65% | +0.41pp | 33.3% | 67% | 3/3 | A+B/A/A |
| 0.80 | +0.689 | +0.035 | +7.65pp | 13.09% | 13.36% | +0.27pp | 37.9% | 69% | 3/3 | A+B/A/A |
| 1.00 | +0.685 | +0.000 | +9.01pp | 14.31% | 14.31% | +0.00pp | 44.1% | 72% | 3/3 | A+B/A/A |

**诊断结论（真实增量成立，但主要价值在降波/降换手）**：主例两端 ΔSharpe +0.530 → +0.685、波动 9.56% → 14.31%。全部 λ 的混合点均**高于 ΔSharpe 线性插值**（+0.035~+0.066）且**低于波动线性插值**（降波 +0.27~+0.48pp），虽月收益相关 +0.836 较高，但逐月仓位相关仅 +0.380，提供真实分散化收益。峰值 ΔSharpe +0.689（λ=0.80）仅比纯温度层高 +0.004；更有意义的是 λ=0.50~0.65 把年化波动从 14.31% 降到 11.46%~12.24%、月换手从 44.1% 降到 28.7%~33.3%，ΔSharpe 仍保持 +0.674~+0.686（45/45 全过 §11 3/3）。本族单列于 `ensemble_family_top`，未进第 5/6/7 步下游。

### 2.8 阶段二全部策略排序 Top 20

排序范围为阶段二全部 604 个配置（含 §2.7 【多机制族集成】），按 §11 通过数 → ΔSharpe → 年化超额；阶段三~五见 §3~§5，全部 5107 配置的横向对照见 §6。

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.689 | +0.667 | +7.65pp | +4.10pp | 69% | 3/3 | A+B/A/A |
| 2 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.689 | +0.665 | +7.45pp | +4.30pp | 68% | 3/3 | A+B/A/A |
| 3 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.686 | +0.660 | +7.46pp | +3.88pp | 64% | 3/3 | A+B/A/A |
| 4 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.686 | +0.662 | +6.63pp | +4.40pp | 67% | 3/3 | A+B/A/A |
| 5 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.686 | +0.660 | +6.27pp | +4.88pp | 65% | 3/3 | A+B/A/A |
| 6 | T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | +0.685 | +0.664 | +9.01pp | +3.01pp | 72% | 3/3 | A+B/A/A |
| 7 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.681 | +0.652 | +6.29pp | +4.53pp | 58% | 3/3 | A+B/A/A |
| 8 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.675 | +0.647 | +5.09pp | +5.28pp | 61% | 3/3 | A+B/A/A+B |
| 9 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.674 | +0.648 | +5.61pp | +4.59pp | 64% | 3/3 | A+B/A/A+B |
| 10 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.669 | +0.636 | +5.12pp | +5.14pp | 52% | 3/3 | A+B/A/A |
| 11 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.35 | ensemble_blend | +0.653 | +0.624 | +3.90pp | +5.63pp | 58% | 3/3 | A+B/A/A+B |
| 12 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.35 | ensemble_blend | +0.651 | +0.623 | +4.58pp | +4.65pp | 62% | 3/3 | A+B/A/A+B |
| 13 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.35 | ensemble_blend | +0.645 | +0.609 | +3.95pp | +5.70pp | 46% | 3/3 | A+B/A/A+B |
| 14 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.20 | ensemble_blend | +0.615 | +0.583 | +2.71pp | +5.76pp | 55% | 3/3 | A+B/A/A+B |
| 15 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.20 | ensemble_blend | +0.612 | +0.584 | +3.54pp | +4.56pp | 59% | 3/3 | A+B/A/A+B |
| 16 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][cgate+soft2]@0.50 | ensemble_blend | +0.608 | +0.582 | +4.73pp | +5.07pp | 64% | 3/3 | A+B/A/A |
| 17 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][cgate+soft2]@0.50 | ensemble_blend | +0.607 | +0.583 | +5.25pp | +4.39pp | 67% | 3/3 | A+B/A/A |
| 18 | amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.20 | ensemble_blend | +0.607 | +0.567 | +2.77pp | +6.26pp | 40% | 3/3 | A+B/A+B/A+B |
| 19 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][cgate+soft2]@0.65 | ensemble_blend | +0.605 | +0.583 | +6.15pp | +4.10pp | 70% | 3/3 | A+B/A/A |
| 20 | dy_chg+amt_chg[min]×T_amt_chg+dd[geo][cgate+soft2]@0.65 | ensemble_blend | +0.605 | +0.581 | +5.79pp | +4.58pp | 68% | 3/3 | A+B/A/A |

## 3. 阶段三：3 因子组合研究

候选池 9 因子的无序 3 组合 C(9,3)=84 组，沿用阶段二四类机制网格共 **1137 配置 × 3 样本**：①仓位聚合 4 种（`mean` / `min` / `max` / `geo`）；②3 因子几何平均融合温度 × 7 种分位闸 / 横截面规则（`[gate]` / `[xs1..3]` / `[gate+xs1..3]`）；③同融合温度 × `[cgate]` / `[cgate+soft2]`；④本阶段仓位层前三 × 温度层前三 × 5 个 λ 跨层集成。各因子仍只查第 2 步冻结的最佳表，不改任何单因子参数；回测口径、§11 路径 A/B 与同平均仓位恒定基准择时差均与阶段二完全一致；不进入第 5~7 步与每日信号。

**机制层聚合对照**：

| 机制层 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 3/3数 | 最优配置 |
|---|---|---|---|---|---|---|---|---|---|
| 仓位聚合 | 336 | +0.325 | +0.343 | +0.621 | +0.291 | +1.06pp | 50% | 153/336 | dy_chg+amt_chg+rsi6[min] |
| 温度分位闸+横截面 | 588 | +0.137 | +0.137 | +0.503 | +0.124 | +1.86pp | 84% | 47/588 | T_pb+pos52+spread_chg[geo][gate+xs2] |
| 连续闸+软横截面 | 168 | +0.271 | +0.277 | +0.475 | +0.252 | +3.46pp | 75% | 61/168 | T_pb+dy_chg+dev250[geo][cgate+soft2] |
| 跨层集成 | 45 | +0.585 | +0.593 | +0.647 | +0.553 | +3.99pp | 54% | 45/45 | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 |

| 机制族 | 所属机制族 | 描述 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 三样本全过§11数 |
|---|---|---|---|---|---|---|---|---|---|---|
| k3_cgate_gate | 组合层 · 3因子连续闸平滑 / Combination · K-Factor Continuous Gate Smoothing | 3因子融合温度的三档硬闸线性化为连续过渡 + 池内等权 | 84 | +0.274 | +0.277 | +0.390 | +0.255 | +3.06pp | 75% | 54/84 |
| k3_cgate_soft | 组合层 · 3因子连续闸平滑 / Combination · K-Factor Continuous Gate Smoothing | 3因子融合温度的连续闸 × softmax 软横截面（τ=2） | 84 | +0.268 | +0.287 | +0.475 | +0.249 | +3.86pp | 75% | 7/84 |
| k3_ensemble_blend | 组合层 · 3因子跨层集成 / Combination · K-Factor Cross-layer Ensemble | 阶段3因子仓位层前三 × 温度层前三按 W=(1−λ)W_pos+λW_temp 凸组合，λ=0.20~0.80 | 45 | +0.585 | +0.593 | +0.647 | +0.553 | +3.99pp | 54% | 45/45 |
| k3_geo | 组合层 · 3因子聚合 / Combination · K-Factor Aggregation | 3因子仓位系数取几何平均，平滑保守 | 84 | +0.424 | +0.409 | +0.619 | +0.378 | +1.10pp | 32% | 44/84 |
| k3_max | 组合层 · 3因子聚合 / Combination · K-Factor Aggregation | 3因子仓位系数取 max（最激进，偏向高仓） | 84 | +0.161 | +0.157 | +0.377 | +0.150 | +1.77pp | 87% | 22/84 |
| k3_mean | 组合层 · 3因子聚合 / Combination · K-Factor Aggregation | 3因子先各自查表得仓位系数，再等权平均 | 84 | +0.313 | +0.313 | +0.433 | +0.283 | +1.43pp | 56% | 63/84 |
| k3_min | 组合层 · 3因子聚合 / Combination · K-Factor Aggregation | 3因子仓位系数取 min（最保守，偏向低仓） | 84 | +0.401 | +0.400 | +0.621 | +0.351 | -0.07pp | 25% | 24/84 |
| k3_rule_gate | 组合层 · 3因子温度分位闸 / Combination · K-Factor Quantile Gate | 3因子几何平均融合温度的训练段分位三档板块闸 + 池内等权 | 84 | +0.237 | +0.239 | +0.321 | +0.217 | +2.30pp | 72% | 33/84 |
| k3_rule_gate_xs | 组合层 · 3因子温度分位闸 / Combination · K-Factor Quantile Gate | 3因子融合温度的分位三档时间闸 × 最冷 top1/2/3 等权 | 252 | +0.231 | +0.228 | +0.503 | +0.210 | +2.86pp | 72% | 14/252 |
| k3_rule_xs | 组合层 · 3因子温度横截面 / Combination · K-Factor Cross-sectional Selection | 仅按3因子融合温度升序取最冷 top1/2/3 等权，无时间闸 | 252 | +0.010 | -0.006 | +0.251 | +0.006 | +0.70pp | 100% | 0/252 |

**本阶段 Top 15（1137 配置按 §11 通过数 → ΔSharpe → 年化超额）**：

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | k3_ensemble_blend | +0.647 | +0.602 | +2.04pp | +8.10pp | 32% | 3/3 | A+B/A+B/A+B |
| 2 | dy_chg+amt_chg+rsi6[min]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | k3_ensemble_blend | +0.637 | +0.602 | +2.52pp | +6.33pp | 49% | 3/3 | A+B/A+B/A+B |
| 3 | dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | k3_ensemble_blend | +0.634 | +0.603 | +3.66pp | +4.72pp | 55% | 3/3 | A+B/A/A |
| 4 | dy_chg+amt_chg+dd[geo]×T_pb+pos52+spread_chg[geo][gate+xs2]@0.20 | k3_ensemble_blend | +0.633 | +0.588 | +1.96pp | +8.43pp | 32% | 3/3 | A+B/A+B/A+B |
| 5 | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.35 | k3_ensemble_blend | +0.633 | +0.591 | +2.82pp | +7.34pp | 39% | 3/3 | A+B/A+B/A+B |
| 6 | dy_chg+amt_chg+rsi6[min]×T_pb+pos52+spread_chg[geo][gate+xs2]@0.20 | k3_ensemble_blend | +0.628 | +0.593 | +2.44pp | +6.89pp | 49% | 3/3 | A+B/A+B/A+B |
| 7 | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+dev250[geo][cgate+soft2]@0.20 | k3_ensemble_blend | +0.626 | +0.581 | +2.09pp | +8.06pp | 33% | 3/3 | A+B/A+B/A+B |
| 8 | dy_chg+amt_chg+rsi6[geo]×T_pb+pos52+spread_chg[geo][gate+xs2]@0.20 | k3_ensemble_blend | +0.625 | +0.594 | +3.58pp | +5.28pp | 55% | 3/3 | A+B/A/A+B |
| 9 | dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.35 | k3_ensemble_blend | +0.624 | +0.594 | +4.14pp | +4.60pp | 57% | 3/3 | A+B/A/A |
| 10 | dy_chg+amt_chg+rsi6[min]×T_pb+dy_chg+dev250[geo][cgate+soft2]@0.20 | k3_ensemble_blend | +0.624 | +0.589 | +2.57pp | +6.43pp | 49% | 3/3 | A+B/A+B/A+B |
| 11 | dy_chg+amt_chg+rsi6[min]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.35 | k3_ensemble_blend | +0.622 | +0.589 | +3.21pp | +5.91pp | 52% | 3/3 | A+B/A+B/A |
| 12 | dy_chg+amt_chg+dd[geo]×T_pb+pos52+spread_chg[geo][gate+xs2]@0.35 | k3_ensemble_blend | +0.621 | +0.580 | +2.70pp | +7.94pp | 39% | 3/3 | A+B/A+B/A+B |
| 13 | dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+dev250[geo][cgate+soft2]@0.20 | k3_ensemble_blend | +0.621 | +0.590 | +3.71pp | +4.82pp | 55% | 3/3 | A+B/A/A+B |
| 14 | dy_chg+amt_chg+rsi6[min] | k3_min | +0.621 | +0.583 | +1.56pp | +6.89pp | 44% | 3/3 | A+B/A+B/A+B |
| 15 | dy_chg+amt_chg+dd[geo] | k3_geo | +0.619 | +0.568 | +0.97pp | +8.65pp | 23% | 3/3 | A+B/A+B/A+B |

**多重比较基线**：ΔSharpe 中位 +0.248 / P90 +0.440 / P95 +0.509 / 最高 +0.647；超过最强单因子 `dd`（+0.425）的有 136/1137 组，§11 3/3 的有 306/1137 组。

**最优配置逐样本明细（Top 3）**：

| 配置 | 样本 | 年化 | 回撤 | ΔSharpe | 择时差 | 年化超额 | 仓位 | §11 |
|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 11.99% | -4.2% | +0.687 | +0.641 | +1.82pp | 31% | A+B |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 10.31% | -7.8% | +0.482 | +0.438 | +0.46pp | 32% | A+B |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 7只基金净值 | 11.21% | -3.0% | +0.773 | +0.727 | +3.86pp | 33% | A+B |
| dy_chg+amt_chg+rsi6[min]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 11.68% | -6.6% | +0.655 | +0.615 | +1.51pp | 40% | A+B |
| dy_chg+amt_chg+rsi6[min]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 10.37% | -8.8% | +0.471 | +0.437 | +0.52pp | 47% | A+B |
| dy_chg+amt_chg+rsi6[min]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 7只基金净值 | 12.87% | -4.8% | +0.786 | +0.755 | +5.52pp | 60% | A+B |
| dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 13.36% | -8.4% | +0.674 | +0.638 | +3.19pp | 47% | A+B |
| dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 11.67% | -11.5% | +0.441 | +0.411 | +1.83pp | 55% | A |
| dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 7只基金净值 | 13.30% | -5.1% | +0.789 | +0.761 | +5.96pp | 63% | A |

**70/30 样本外前推（仅在本阶段配置内按训练段 ΔSharpe 选第一）**：

| 样本 | 训练段选中 | 测试ΔSharpe | 测试择时差 | 测试超额 | 锚定ΔSharpe | 全样本最优测试ΔSharpe |
|---|---|---|---|---|---|---|
| A股4指数（合成收益） | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | +0.475 | +0.438 | +1.09pp | +0.317 | +0.475 |
| 含港股5指数（合成收益） | T_pb+dy_chg+rsi6[geo][gate+xs1] | +0.108 | +0.089 | +1.24pp | +0.053 | +0.453 |
| 7只基金净值 | dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.35 | +0.736 | +0.704 | +11.43pp | +0.569 | +1.256 |

## 4. 阶段四：4 因子组合研究

候选池 9 因子的无序 4 组合 C(9,4)=126 组，沿用阶段二四类机制网格共 **1683 配置 × 3 样本**：①仓位聚合 4 种（`mean` / `min` / `max` / `geo`）；②4 因子几何平均融合温度 × 7 种分位闸 / 横截面规则（`[gate]` / `[xs1..3]` / `[gate+xs1..3]`）；③同融合温度 × `[cgate]` / `[cgate+soft2]`；④本阶段仓位层前三 × 温度层前三 × 5 个 λ 跨层集成。各因子仍只查第 2 步冻结的最佳表，不改任何单因子参数；回测口径、§11 路径 A/B 与同平均仓位恒定基准择时差均与阶段二完全一致；不进入第 5~7 步与每日信号。

**机制层聚合对照**：

| 机制层 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 3/3数 | 最优配置 |
|---|---|---|---|---|---|---|---|---|---|
| 仓位聚合 | 504 | +0.318 | +0.342 | +0.624 | +0.282 | +0.70pp | 49% | 201/504 | dy_chg+amt_chg+dd+spread_chg[geo] |
| 温度分位闸+横截面 | 882 | +0.148 | +0.144 | +0.493 | +0.134 | +2.00pp | 84% | 78/882 | T_pb+dy_chg+amt_chg+mom12[geo][gate+xs1] |
| 连续闸+软横截面 | 252 | +0.272 | +0.280 | +0.485 | +0.253 | +3.49pp | 75% | 109/252 | T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2] |
| 跨层集成 | 45 | +0.579 | +0.584 | +0.637 | +0.545 | +3.87pp | 50% | 45/45 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 |

| 机制族 | 所属机制族 | 描述 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 三样本全过§11数 |
|---|---|---|---|---|---|---|---|---|---|---|
| k4_cgate_gate | 组合层 · 4因子连续闸平滑 / Combination · K-Factor Continuous Gate Smoothing | 4因子融合温度的三档硬闸线性化为连续过渡 + 池内等权 | 126 | +0.271 | +0.277 | +0.379 | +0.252 | +3.02pp | 75% | 95/126 |
| k4_cgate_soft | 组合层 · 4因子连续闸平滑 / Combination · K-Factor Continuous Gate Smoothing | 4因子融合温度的连续闸 × softmax 软横截面（τ=2） | 126 | +0.273 | +0.287 | +0.485 | +0.254 | +3.95pp | 75% | 14/126 |
| k4_ensemble_blend | 组合层 · 4因子跨层集成 / Combination · K-Factor Cross-layer Ensemble | 阶段4因子仓位层前三 × 温度层前三按 W=(1−λ)W_pos+λW_temp 凸组合，λ=0.20~0.80 | 45 | +0.579 | +0.584 | +0.637 | +0.545 | +3.87pp | 50% | 45/45 |
| k4_geo | 组合层 · 4因子聚合 / Combination · K-Factor Aggregation | 4因子仓位系数取几何平均，平滑保守 | 126 | +0.435 | +0.427 | +0.624 | +0.386 | +0.67pp | 27% | 48/126 |
| k4_max | 组合层 · 4因子聚合 / Combination · K-Factor Aggregation | 4因子仓位系数取 max（最激进，偏向高仓） | 126 | +0.117 | +0.105 | +0.340 | +0.108 | +1.44pp | 93% | 26/126 |
| k4_mean | 组合层 · 4因子聚合 / Combination · K-Factor Aggregation | 4因子先各自查表得仓位系数，再等权平均 | 126 | +0.317 | +0.316 | +0.413 | +0.287 | +1.44pp | 56% | 112/126 |
| k4_min | 组合层 · 4因子聚合 / Combination · K-Factor Aggregation | 4因子仓位系数取 min（最保守，偏向低仓） | 126 | +0.402 | +0.402 | +0.591 | +0.348 | -0.75pp | 20% | 15/126 |
| k4_rule_gate | 组合层 · 4因子温度分位闸 / Combination · K-Factor Quantile Gate | 4因子几何平均融合温度的训练段分位三档板块闸 + 池内等权 | 126 | +0.243 | +0.250 | +0.320 | +0.222 | +2.39pp | 72% | 57/126 |
| k4_rule_gate_xs | 组合层 · 4因子温度分位闸 / Combination · K-Factor Quantile Gate | 4因子融合温度的分位三档时间闸 × 最冷 top1/2/3 等权 | 378 | +0.244 | +0.226 | +0.493 | +0.223 | +3.02pp | 72% | 21/378 |
| k4_rule_xs | 组合层 · 4因子温度横截面 / Combination · K-Factor Cross-sectional Selection | 仅按4因子融合温度升序取最冷 top1/2/3 等权，无时间闸 | 378 | +0.020 | +0.002 | +0.296 | +0.016 | +0.85pp | 100% | 0/378 |

**本阶段 Top 15（1683 配置按 §11 通过数 → ΔSharpe → 年化超额）**：

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.637 | +0.592 | +2.10pp | +7.73pp | 33% | 3/3 | A+B/A+B/A+B |
| 2 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.635 | +0.590 | +2.29pp | +7.71pp | 34% | 3/3 | A+B/A+B/A+B |
| 3 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+mom12[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.630 | +0.586 | +2.25pp | +7.65pp | 34% | 3/3 | A+B/A+B/A+B |
| 4 | dy_chg+amt_chg+dev250+rsi6[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.629 | +0.592 | +2.93pp | +5.32pp | 46% | 3/3 | A+B/A/A+B |
| 5 | dy_chg+amt_chg+dev250+rsi6[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.629 | +0.592 | +3.12pp | +5.31pp | 46% | 3/3 | A+B/A/A+B |
| 6 | dy_chg+amt_chg+dev250+rsi6[geo]×T_pb+dy_chg+amt_chg+mom12[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.625 | +0.589 | +3.08pp | +5.28pp | 46% | 3/3 | A+B/A/A+B |
| 7 | dy_chg+amt_chg+dd+spread_chg[geo] | k4_geo | +0.624 | +0.574 | +1.16pp | +8.29pp | 24% | 3/3 | A+B/A+B/A+B |
| 8 | dy_chg+amt_chg+dd+rsi6[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.622 | +0.577 | +2.00pp | +7.73pp | 32% | 3/3 | A+B/A+B/A+B |
| 9 | dy_chg+amt_chg+dev250+rsi6[geo] | k4_geo | +0.622 | +0.582 | +2.19pp | +5.46pp | 40% | 3/3 | A+B/A/A+B |
| 10 | dy_chg+amt_chg+dd+rsi6[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.621 | +0.576 | +2.19pp | +7.71pp | 33% | 3/3 | A+B/A+B/A+B |
| 11 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.35 | k4_ensemble_blend | +0.619 | +0.579 | +2.79pp | +7.26pp | 40% | 3/3 | A+B/A+B/A+B |
| 12 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.35 | k4_ensemble_blend | +0.618 | +0.578 | +3.12pp | +7.22pp | 40% | 3/3 | A+B/A+B/A+B |
| 13 | dy_chg+amt_chg+dd+rsi6[geo]×T_pb+dy_chg+amt_chg+mom12[geo][cgate+soft2]@0.20 | k4_ensemble_blend | +0.616 | +0.571 | +2.15pp | +7.65pp | 33% | 3/3 | A+B/A+B/A+B |
| 14 | dy_chg+amt_chg+dev250+rsi6[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.35 | k4_ensemble_blend | +0.614 | +0.580 | +3.79pp | +5.20pp | 51% | 3/3 | A+B/A/A+B |
| 15 | dy_chg+amt_chg+dev250+rsi6[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.35 | k4_ensemble_blend | +0.613 | +0.579 | +3.46pp | +5.22pp | 50% | 3/3 | A+B/A/A+B |

**多重比较基线**：ΔSharpe 中位 +0.246 / P90 +0.436 / P95 +0.491 / 最高 +0.637；超过最强单因子 `dd`（+0.425）的有 205/1683 组，§11 3/3 的有 433/1683 组。

**最优配置逐样本明细（Top 3）**：

| 配置 | 样本 | 年化 | 回撤 | ΔSharpe | 择时差 | 年化超额 | 仓位 | §11 |
|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | A股4指数（合成收益） | 11.66% | -4.7% | +0.639 | +0.594 | +1.49pp | 31% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | 含港股5指数（合成收益） | 10.75% | -8.4% | +0.468 | +0.424 | +0.90pp | 34% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | 7只基金净值 | 11.27% | -2.9% | +0.803 | +0.758 | +3.92pp | 35% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.20 | A股4指数（合成收益） | 11.77% | -4.7% | +0.653 | +0.608 | +1.60pp | 31% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.20 | 含港股5指数（合成收益） | 11.27% | -8.5% | +0.455 | +0.411 | +1.42pp | 34% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]@0.20 | 7只基金净值 | 11.21% | -2.9% | +0.796 | +0.751 | +3.86pp | 35% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+mom12[geo][cgate+soft2]@0.20 | A股4指数（合成收益） | 11.90% | -4.7% | +0.668 | +0.622 | +1.73pp | 31% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+mom12[geo][cgate+soft2]@0.20 | 含港股5指数（合成收益） | 11.34% | -8.5% | +0.462 | +0.419 | +1.49pp | 35% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+mom12[geo][cgate+soft2]@0.20 | 7只基金净值 | 10.89% | -3.0% | +0.760 | +0.715 | +3.54pp | 35% | A+B |

**70/30 样本外前推（仅在本阶段配置内按训练段 ΔSharpe 选第一）**：

| 样本 | 训练段选中 | 测试ΔSharpe | 测试择时差 | 测试超额 | 锚定ΔSharpe | 全样本最优测试ΔSharpe |
|---|---|---|---|---|---|---|
| A股4指数（合成收益） | pb+dy_chg+amt_chg+dd[geo] | +0.250 | +0.200 | -1.82pp | +0.317 | +0.549 |
| 含港股5指数（合成收益） | T_pb+dy_chg+amt_chg+dd[geo][cgate+soft2] | +0.218 | +0.205 | +1.82pp | +0.053 | +0.522 |
| 7只基金净值 | T_pb+dy_chg+amt_chg+dev250[geo][gate+xs1] | +0.821 | +0.794 | +15.59pp | +0.569 | +1.313 |

## 5. 阶段五：5 因子组合研究

候选池 9 因子的无序 5 组合 C(9,5)=126 组，沿用阶段二四类机制网格共 **1683 配置 × 3 样本**：①仓位聚合 4 种（`mean` / `min` / `max` / `geo`）；②5 因子几何平均融合温度 × 7 种分位闸 / 横截面规则（`[gate]` / `[xs1..3]` / `[gate+xs1..3]`）；③同融合温度 × `[cgate]` / `[cgate+soft2]`；④本阶段仓位层前三 × 温度层前三 × 5 个 λ 跨层集成。各因子仍只查第 2 步冻结的最佳表，不改任何单因子参数；回测口径、§11 路径 A/B 与同平均仓位恒定基准择时差均与阶段二完全一致；不进入第 5~7 步与每日信号。

**机制层聚合对照**：

| 机制层 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 3/3数 | 最优配置 |
|---|---|---|---|---|---|---|---|---|---|
| 仓位聚合 | 504 | +0.308 | +0.342 | +0.611 | +0.272 | +0.38pp | 48% | 161/504 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] |
| 温度分位闸+横截面 | 882 | +0.160 | +0.155 | +0.527 | +0.146 | +2.17pp | 83% | 66/882 | T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1] |
| 连续闸+软横截面 | 252 | +0.271 | +0.276 | +0.478 | +0.252 | +3.47pp | 74% | 112/252 | T_pb+dy_chg+amt_chg+dd+mom12[geo][cgate+soft2] |
| 跨层集成 | 45 | +0.598 | +0.603 | +0.636 | +0.563 | +4.46pp | 49% | 45/45 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 |

| 机制族 | 所属机制族 | 描述 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 三样本全过§11数 |
|---|---|---|---|---|---|---|---|---|---|---|
| k5_cgate_gate | 组合层 · 5因子连续闸平滑 / Combination · K-Factor Continuous Gate Smoothing | 5因子融合温度的三档硬闸线性化为连续过渡 + 池内等权 | 126 | +0.267 | +0.272 | +0.374 | +0.247 | +2.97pp | 74% | 101/126 |
| k5_cgate_soft | 组合层 · 5因子连续闸平滑 / Combination · K-Factor Continuous Gate Smoothing | 5因子融合温度的连续闸 × softmax 软横截面（τ=2） | 126 | +0.276 | +0.282 | +0.478 | +0.256 | +3.98pp | 74% | 11/126 |
| k5_ensemble_blend | 组合层 · 5因子跨层集成 / Combination · K-Factor Cross-layer Ensemble | 阶段5因子仓位层前三 × 温度层前三按 W=(1−λ)W_pos+λW_temp 凸组合，λ=0.20~0.80 | 45 | +0.598 | +0.603 | +0.636 | +0.563 | +4.46pp | 49% | 45/45 |
| k5_geo | 组合层 · 5因子聚合 / Combination · K-Factor Aggregation | 5因子仓位系数取几何平均，平滑保守 | 126 | +0.435 | +0.426 | +0.611 | +0.383 | +0.25pp | 23% | 24/126 |
| k5_max | 组合层 · 5因子聚合 / Combination · K-Factor Aggregation | 5因子仓位系数取 max（最激进，偏向高仓） | 126 | +0.083 | +0.079 | +0.256 | +0.077 | +1.11pp | 96% | 14/126 |
| k5_mean | 组合层 · 5因子聚合 / Combination · K-Factor Aggregation | 5因子先各自查表得仓位系数，再等权平均 | 126 | +0.319 | +0.320 | +0.395 | +0.289 | +1.45pp | 56% | 120/126 |
| k5_min | 组合层 · 5因子聚合 / Combination · K-Factor Aggregation | 5因子仓位系数取 min（最保守，偏向低仓） | 126 | +0.395 | +0.399 | +0.545 | +0.338 | -1.29pp | 16% | 3/126 |
| k5_rule_gate | 组合层 · 5因子温度分位闸 / Combination · K-Factor Quantile Gate | 5因子几何平均融合温度的训练段分位三档板块闸 + 池内等权 | 126 | +0.242 | +0.241 | +0.325 | +0.221 | +2.38pp | 71% | 41/126 |
| k5_rule_gate_xs | 组合层 · 5因子温度分位闸 / Combination · K-Factor Quantile Gate | 5因子融合温度的分位三档时间闸 × 最冷 top1/2/3 等权 | 378 | +0.258 | +0.248 | +0.527 | +0.236 | +3.18pp | 71% | 25/378 |
| k5_rule_xs | 组合层 · 5因子温度横截面 / Combination · K-Factor Cross-sectional Selection | 仅按5因子融合温度升序取最冷 top1/2/3 等权，无时间闸 | 378 | +0.036 | +0.018 | +0.290 | +0.032 | +1.08pp | 100% | 0/378 |

**本阶段 Top 15（1683 配置按 §11 通过数 → ΔSharpe → 年化超额）**：

| 排名 | 组合配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.636 | +0.600 | +3.42pp | +4.93pp | 47% | 3/3 | A+B/A/A |
| 2 | dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.635 | +0.591 | +2.43pp | +7.80pp | 33% | 3/3 | A+B/A+B/A+B |
| 3 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.635 | +0.599 | +3.30pp | +5.05pp | 46% | 3/3 | A+B/A/A |
| 4 | dy_chg+amt_chg+dd+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.635 | +0.590 | +2.52pp | +7.61pp | 33% | 3/3 | A+B/A+B/A+B |
| 5 | dy_chg+amt_chg+dd+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.633 | +0.588 | +2.41pp | +7.72pp | 33% | 3/3 | A+B/A+B/A+B |
| 6 | dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.633 | +0.588 | +2.31pp | +7.91pp | 33% | 3/3 | A+B/A+B/A+B |
| 7 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+rsi6+mom12[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.632 | +0.595 | +3.25pp | +5.41pp | 46% | 3/3 | A+B/A/A+B |
| 8 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.35 | k5_ensemble_blend | +0.631 | +0.597 | +4.27pp | +4.82pp | 51% | 3/3 | A+B/A/A |
| 9 | dy_chg+amt_chg+dd+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.35 | k5_ensemble_blend | +0.630 | +0.590 | +3.54pp | +6.99pp | 40% | 3/3 | A+B/A+B/A+B |
| 10 | dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.35 | k5_ensemble_blend | +0.630 | +0.590 | +3.46pp | +7.14pp | 40% | 3/3 | A+B/A+B/A+B |
| 11 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.35 | k5_ensemble_blend | +0.627 | +0.593 | +4.07pp | +5.02pp | 50% | 3/3 | A+B/A/A |
| 12 | dy_chg+amt_chg+dd+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.35 | k5_ensemble_blend | +0.625 | +0.584 | +3.34pp | +7.19pp | 39% | 3/3 | A+B/A+B/A+B |
| 13 | dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.35 | k5_ensemble_blend | +0.625 | +0.584 | +3.26pp | +7.34pp | 39% | 3/3 | A+B/A+B/A+B |
| 14 | dy_chg+amt_chg+dd+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+rsi6+mom12[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.624 | +0.579 | +2.35pp | +7.57pp | 33% | 3/3 | A+B/A+B/A+B |
| 15 | dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+rsi6+mom12[geo][gate+xs1]@0.20 | k5_ensemble_blend | +0.624 | +0.579 | +2.26pp | +7.77pp | 33% | 3/3 | A+B/A+B/A+B |

**多重比较基线**：ΔSharpe 中位 +0.254 / P90 +0.438 / P95 +0.488 / 最高 +0.636；超过最强单因子 `dd`（+0.425）的有 215/1683 组，§11 3/3 的有 384/1683 组。

**最优配置逐样本明细（Top 3）**：

| 配置 | 样本 | 年化 | 回撤 | ΔSharpe | 择时差 | 年化超额 | 仓位 | §11 |
|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 12.82% | -8.1% | +0.671 | +0.632 | +2.65pp | 42% | A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 12.23% | -11.3% | +0.447 | +0.412 | +2.38pp | 47% | A |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | 7只基金净值 | 12.56% | -4.9% | +0.791 | +0.755 | +5.21pp | 51% | A |
| dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 11.88% | -4.4% | +0.672 | +0.627 | +1.71pp | 31% | A+B |
| dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 11.43% | -8.2% | +0.460 | +0.416 | +1.58pp | 34% | A+B |
| dy_chg+amt_chg+dd+dev250+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | 7只基金净值 | 11.34% | -3.1% | +0.774 | +0.728 | +3.99pp | 34% | A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 12.54% | -8.0% | +0.644 | +0.605 | +2.37pp | 41% | A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 12.13% | -11.1% | +0.447 | +0.412 | +2.28pp | 47% | A |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1]@0.20 | 7只基金净值 | 12.60% | -4.9% | +0.814 | +0.779 | +5.26pp | 51% | A |

**70/30 样本外前推（仅在本阶段配置内按训练段 ΔSharpe 选第一）**：

| 样本 | 训练段选中 | 测试ΔSharpe | 测试择时差 | 测试超额 | 锚定ΔSharpe | 全样本最优测试ΔSharpe |
|---|---|---|---|---|---|---|
| A股4指数（合成收益） | pb+dy_chg+amt_chg+dd+spread_chg[geo] | +0.263 | +0.213 | -1.68pp | +0.317 | +0.606 |
| 含港股5指数（合成收益） | T_pb+dy_chg+amt_chg+dd+mom12[geo][cgate+soft2] | +0.171 | +0.157 | +1.16pp | +0.053 | +0.487 |
| 7只基金净值 | T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1] | +0.727 | +0.699 | +12.72pp | +0.569 | +1.023 |

## 6. 阶段二~五横向对比（因子数 2 → 5）

四阶段共用同一候选池、第 2 步冻结三件套与同一套四类机制网格，唯一差别是参与组合的因子个数。§6.1 按机制层对照，§6.2 为阶段总体；「训练段选中测试ΔSharpe」为各阶段内部 70/30 前推的三样本均值（§8.4）。

### 6.1 按机制层对照（因子数 × 机制层）

| 阶段 | 机制层 | 配置数 | 平均ΔSharpe | 最高ΔSharpe | 平均年化超额 | 平均仓位 | 3/3数 | 最优配置 |
|---|---|---|---|---|---|---|---|---|
| 2 因子 | 仓位聚合 | 144 | +0.323 | +0.530 | +1.39pp | 53% | 65/144 | dy_chg+amt_chg[geo] |
| 2 因子 | 温度分位闸+横截面 | 315 | +0.121 | +0.685 | +1.51pp | 84% | 26/315 | T_amt_chg+dd[geo][gate+xs1] |
| 2 因子 | 连续闸+软横截面 | 90 | +0.261 | +0.580 | +3.17pp | 75% | 26/90 | T_amt_chg+dd[geo][cgate+soft2] |
| 2 因子 | 跨层集成 | 45 | +0.605 | +0.689 | +4.76pp | 60% | 45/45 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 |
| 3 因子 | 仓位聚合 | 336 | +0.325 | +0.621 | +1.06pp | 50% | 153/336 | dy_chg+amt_chg+rsi6[min] |
| 3 因子 | 温度分位闸+横截面 | 588 | +0.137 | +0.503 | +1.86pp | 84% | 47/588 | T_pb+pos52+spread_chg[geo][gate+xs2] |
| 3 因子 | 连续闸+软横截面 | 168 | +0.271 | +0.475 | +3.46pp | 75% | 61/168 | T_pb+dy_chg+dev250[geo][cgate+soft2] |
| 3 因子 | 跨层集成 | 45 | +0.585 | +0.647 | +3.99pp | 54% | 45/45 | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 |
| 4 因子 | 仓位聚合 | 504 | +0.318 | +0.624 | +0.70pp | 49% | 201/504 | dy_chg+amt_chg+dd+spread_chg[geo] |
| 4 因子 | 温度分位闸+横截面 | 882 | +0.148 | +0.493 | +2.00pp | 84% | 78/882 | T_pb+dy_chg+amt_chg+mom12[geo][gate+xs1] |
| 4 因子 | 连续闸+软横截面 | 252 | +0.272 | +0.485 | +3.49pp | 75% | 109/252 | T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2] |
| 4 因子 | 跨层集成 | 45 | +0.579 | +0.637 | +3.87pp | 50% | 45/45 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 |
| 5 因子 | 仓位聚合 | 504 | +0.308 | +0.611 | +0.38pp | 48% | 161/504 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] |
| 5 因子 | 温度分位闸+横截面 | 882 | +0.160 | +0.527 | +2.17pp | 83% | 66/882 | T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1] |
| 5 因子 | 连续闸+软横截面 | 252 | +0.271 | +0.478 | +3.47pp | 74% | 112/252 | T_pb+dy_chg+amt_chg+dd+mom12[geo][cgate+soft2] |
| 5 因子 | 跨层集成 | 45 | +0.598 | +0.636 | +4.46pp | 49% | 45/45 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 |

### 6.2 阶段总体对照

阶段二行仅统计组合层配置（594 个，不含 9 个单因子与生产锚定对照共 10 个基线）；阶段三~五全部为组合层配置。

| 阶段 | 配置数 | 平均ΔSharpe | 中位ΔSharpe | 最高ΔSharpe | 平均择时差 | 平均年化超额 | 平均仓位 | 3/3数 | 超越最强单因子 | 最优配置 | 训练段选中测试ΔSharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 因子 | 594 | +0.228 | +0.234 | +0.689 | +0.208 | +1.98pp | 73% | 162/594 | 71/594 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | +0.513 |
| 3 因子 | 1137 | +0.230 | +0.248 | +0.647 | +0.209 | +1.94pp | 72% | 306/1137 | 136/1137 | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | +0.440 |
| 4 因子 | 1683 | +0.229 | +0.246 | +0.637 | +0.207 | +1.89pp | 71% | 433/1683 | 205/1683 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | +0.430 |
| 5 因子 | 1683 | +0.233 | +0.254 | +0.636 | +0.211 | +1.89pp | 70% | 384/1683 | 215/1683 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | +0.387 |

**横向结论**：2→5 因子的平均 ΔSharpe 依次为 +0.228 / +0.230 / +0.229 / +0.233（非单调），最高 ΔSharpe 依次为 +0.689 / +0.647 / +0.637 / +0.636（非单调）；逐阶段 70/30 训练段选中组合的测试段平均 ΔSharpe 依次为 +0.513 / +0.440 / +0.430 / +0.387。配置数随因子数迅速扩张（594 → 1137 → 1683 → 1683），全样本最优含明显选择偏差，须以 §8.4 逐阶段样本外与 §9 判定为准；阶段三~五仅作组合规模与机制研究，不进第 5~7 步与每日信号。

## 7. 最优候选逐样本明细（2~5 因子 · 每机制族最优 Top 10）

筛选口径：在 2/3/4/5 因子全部组合层配置中按 `kind` 细分机制族（共 40 个），**每个机制族只取全样本最优 1 个**（`_rank_key`：§11 通过数 → ΔSharpe → 年化超额），再按同一排序取前 10；下表先列汇总，随后列 Top 10 与锚定 `S_dev250`、最强单因子、生产锚定对照的逐样本明细。

| 排名 | 配置 | 机制族 | 因子数 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | 3 | +0.689 | +0.667 | +7.65pp | +4.10pp | 69% | 3/3 | A+B/A/A |
| 2 | T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | 2 | +0.685 | +0.664 | +9.01pp | +3.01pp | 72% | 3/3 | A+B/A/A |
| 3 | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | k3_ensemble_blend | 4 | +0.647 | +0.602 | +2.04pp | +8.10pp | 32% | 3/3 | A+B/A+B/A+B |
| 4 | dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | k4_ensemble_blend | 6 | +0.637 | +0.592 | +2.10pp | +7.73pp | 33% | 3/3 | A+B/A+B/A+B |
| 5 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | k5_ensemble_blend | 6 | +0.636 | +0.600 | +3.42pp | +4.93pp | 47% | 3/3 | A+B/A/A |
| 6 | dy_chg+amt_chg+dd+spread_chg[geo] | k4_geo | 4 | +0.624 | +0.574 | +1.16pp | +8.29pp | 24% | 3/3 | A+B/A+B/A+B |
| 7 | dy_chg+amt_chg+rsi6[min] | k3_min | 3 | +0.621 | +0.583 | +1.56pp | +6.89pp | 44% | 3/3 | A+B/A+B/A+B |
| 8 | dy_chg+amt_chg+dd[geo] | k3_geo | 3 | +0.619 | +0.568 | +0.97pp | +8.65pp | 23% | 3/3 | A+B/A+B/A+B |
| 9 | dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] | k5_geo | 5 | +0.611 | +0.572 | +2.24pp | +5.10pp | 41% | 3/3 | A+B/A/A+B |
| 10 | dy_chg+amt_chg+rsi6+spread_chg[min] | k4_min | 4 | +0.591 | +0.553 | +1.18pp | +6.89pp | 43% | 3/3 | A+B/A+B/A+B |

**逐样本明细**：

| 配置 | 样本 | 年化 | 回撤 | ΔSharpe | 择时差 | 年化超额 | 仓位 | §11 |
|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | A股4指数（合成收益） | 14.35% | -7.0% | +0.541 | +0.517 | +4.18pp | 66% | A+B |
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | 含港股5指数（合成收益） | 17.82% | -13.9% | +0.528 | +0.507 | +7.98pp | 68% | A |
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | 7只基金净值 | 18.15% | -6.0% | +0.998 | +0.975 | +10.81pp | 73% | A |
| T_amt_chg+dd[geo][gate+xs1] | A股4指数（合成收益） | 14.81% | -8.7% | +0.494 | +0.472 | +4.64pp | 71% | A+B |
| T_amt_chg+dd[geo][gate+xs1] | 含港股5指数（合成收益） | 19.50% | -14.6% | +0.523 | +0.504 | +9.65pp | 72% | A |
| T_amt_chg+dd[geo][gate+xs1] | 7只基金净值 | 20.08% | -6.9% | +1.039 | +1.017 | +12.73pp | 75% | A |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 11.99% | -4.2% | +0.687 | +0.641 | +1.82pp | 31% | A+B |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 10.31% | -7.8% | +0.482 | +0.438 | +0.46pp | 32% | A+B |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | 7只基金净值 | 11.21% | -3.0% | +0.773 | +0.727 | +3.86pp | 33% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | A股4指数（合成收益） | 11.66% | -4.7% | +0.639 | +0.594 | +1.49pp | 31% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | 含港股5指数（合成收益） | 10.75% | -8.4% | +0.468 | +0.424 | +0.90pp | 34% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | 7只基金净值 | 11.27% | -2.9% | +0.803 | +0.758 | +3.92pp | 35% | A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | A股4指数（合成收益） | 12.82% | -8.1% | +0.671 | +0.632 | +2.65pp | 42% | A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | 含港股5指数（合成收益） | 12.23% | -11.3% | +0.447 | +0.412 | +2.38pp | 47% | A |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | 7只基金净值 | 12.56% | -4.9% | +0.791 | +0.755 | +5.21pp | 51% | A |
| dy_chg+amt_chg+dd+spread_chg[geo] | A股4指数（合成收益） | 11.28% | -3.8% | +0.695 | +0.646 | +1.11pp | 24% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo] | 含港股5指数（合成收益） | 10.29% | -8.3% | +0.486 | +0.438 | +0.44pp | 26% | A+B |
| dy_chg+amt_chg+dd+spread_chg[geo] | 7只基金净值 | 9.28% | -2.1% | +0.691 | +0.638 | +1.93pp | 23% | A+B |
| dy_chg+amt_chg+rsi6[min] | A股4指数（合成收益） | 10.85% | -6.5% | +0.639 | +0.597 | +0.68pp | 36% | A+B |
| dy_chg+amt_chg+rsi6[min] | 含港股5指数（合成收益） | 10.05% | -9.0% | +0.494 | +0.457 | +0.20pp | 43% | A+B |
| dy_chg+amt_chg+rsi6[min] | 7只基金净值 | 11.15% | -3.0% | +0.730 | +0.696 | +3.80pp | 55% | A+B |
| dy_chg+amt_chg+dd[geo] | A股4指数（合成收益） | 11.24% | -3.4% | +0.693 | +0.643 | +1.06pp | 24% | A+B |
| dy_chg+amt_chg+dd[geo] | 含港股5指数（合成收益） | 9.96% | -7.7% | +0.489 | +0.440 | +0.11pp | 25% | A+B |
| dy_chg+amt_chg+dd[geo] | 7只基金净值 | 9.07% | -2.1% | +0.676 | +0.622 | +1.72pp | 21% | A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] | A股4指数（合成收益） | 12.35% | -8.5% | +0.677 | +0.635 | +2.18pp | 37% | A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] | 含港股5指数（合成收益） | 11.14% | -12.3% | +0.443 | +0.405 | +1.30pp | 42% | A |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] | 7只基金净值 | 10.60% | -3.2% | +0.715 | +0.676 | +3.25pp | 44% | A+B |
| dy_chg+amt_chg+rsi6+spread_chg[min] | A股4指数（合成收益） | 9.81% | -6.5% | +0.554 | +0.510 | -0.36pp | 33% | A+B |
| dy_chg+amt_chg+rsi6+spread_chg[min] | 含港股5指数（合成收益） | 9.93% | -9.0% | +0.490 | +0.452 | +0.08pp | 42% | A+B |
| dy_chg+amt_chg+rsi6+spread_chg[min] | 7只基金净值 | 11.15% | -3.0% | +0.730 | +0.696 | +3.80pp | 55% | A+B |
| S_dev250 | A股4指数（合成收益） | 11.51% | -8.6% | +0.393 | +0.357 | +1.34pp | 47% | A+B |
| S_dev250 | 含港股5指数（合成收益） | 11.04% | -10.6% | +0.331 | +0.293 | +1.19pp | 43% | A |
| S_dev250 | 7只基金净值 | 9.02% | -6.0% | +0.283 | +0.242 | +1.68pp | 42% | — |
| S_dd | A股4指数（合成收益） | 10.48% | -5.3% | +0.427 | +0.382 | +0.31pp | 31% | A+B |
| S_dd | 含港股5指数（合成收益） | 10.62% | -7.2% | +0.396 | +0.348 | +0.77pp | 27% | A+B |
| S_dd | 7只基金净值 | 10.16% | -2.9% | +0.452 | +0.400 | +2.81pp | 24% | A+B |
| P_dev250 | A股4指数（合成收益） | 13.83% | -11.6% | +0.350 | +0.330 | +3.66pp | 74% | A |
| P_dev250 | 含港股5指数（合成收益） | 13.37% | -14.7% | +0.346 | +0.323 | +3.52pp | 66% | A |
| P_dev250 | 7只基金净值 | 10.51% | -8.4% | +0.311 | +0.285 | +3.16pp | 66% | — |

## 8. 过拟合防线

### 8.1 多重比较基线（144 组两两组合分布）

- 两两组合 144 组（9 因子 × 4 聚合方式）：ΔSharpe 中位 +0.327 / P90 +0.439 / P95 +0.463 / 最高 +0.530；超过最强单因子 `dd`（+0.425）的有 19/144 组，§11 3/3 的有 65/144 组。

### 8.2 70/30 样本外前推验证（阶段二全部配置）

候选集 = 阶段二全部 604 配置；训练段筛选条件：平均仓位 ≥20%、年化超额 >0，按训练段 ΔSharpe 取第一（同分取因子更少者）；测试段完全不参与选型。阶段三~五逐阶段样本外前推见 §8.4。

| 样本 | 训练段 | 测试段 | 训练段选中 | 测试ΔSharpe | 测试择时差 | 测试超额 | 锚定ΔSharpe | 全样本最优测试ΔSharpe |
|---|---|---|---|---|---|---|---|---|
| A股4指数（合成收益） | 2018-12-31~2024-05-31 | 2024-06-30~2026-10-31 | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.35 | +0.588 | +0.570 | +3.24pp | +0.317 | +0.520 |
| 含港股5指数（合成收益） | 2020-10-31~2024-12-31 | 2025-01-31~2026-10-31 | T_amt_chg+dd[geo][cgate+soft2] | +0.479 | +0.463 | +3.54pp | +0.053 | +0.470 |
| 7只基金净值 | 2024-04-30~2026-01-31 | 2026-02-28~2026-10-31 | T_dy_chg+amt_chg[geo][gate+xs1] | +0.471 | +0.443 | +8.09pp | +0.569 | +0.559 |

三样本测试段平均：训练段选中组合 ΔSharpe +0.513 / 超额 +4.96pp；锚定 `dev250` ΔSharpe +0.313 / 超额 +3.47pp；全样本最优（含选择偏差）+0.516。

### 8.3 因果候选池 Top 10 配置（阶段二）

| 配置 | 机制族 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.689 | +0.667 | +7.65pp | +4.10pp | 69% | 3/3 | A+B/A/A |
| dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.689 | +0.665 | +7.45pp | +4.30pp | 68% | 3/3 | A+B/A/A |
| amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | +0.686 | +0.660 | +7.46pp | +3.88pp | 64% | 3/3 | A+B/A/A |
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.686 | +0.662 | +6.63pp | +4.40pp | 67% | 3/3 | A+B/A/A |
| dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.686 | +0.660 | +6.27pp | +4.88pp | 65% | 3/3 | A+B/A/A |
| T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | +0.685 | +0.664 | +9.01pp | +3.01pp | 72% | 3/3 | A+B/A/A |
| amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.65 | ensemble_blend | +0.681 | +0.652 | +6.29pp | +4.53pp | 58% | 3/3 | A+B/A/A |
| dy_chg+amt_chg[min]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.675 | +0.647 | +5.09pp | +5.28pp | 61% | 3/3 | A+B/A/A+B |
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.674 | +0.648 | +5.61pp | +4.59pp | 64% | 3/3 | A+B/A/A+B |
| amt_chg+dd[geo]×T_amt_chg+dd[geo][gate+xs1]@0.50 | ensemble_blend | +0.669 | +0.636 | +5.12pp | +5.14pp | 52% | 3/3 | A+B/A/A |

### 8.4 阶段二~五逐阶段 70/30 样本外前推

与 §8.2 不同，此处按**因子数分阶段**各自在训练段选第一（候选集仅限该阶段全部机制配置，筛选条件相同），检验「增加因子数」是否带来稳定的样本外增量：

| 阶段 | 样本 | 训练段选中 | 测试ΔSharpe | 测试择时差 | 测试超额 | 锚定ΔSharpe | 全样本最优测试ΔSharpe |
|---|---|---|---|---|---|---|---|
| 2 因子 | A股4指数（合成收益） | dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.35 | +0.588 | +0.570 | +3.24pp | +0.317 | +0.548 |
| 2 因子 | 含港股5指数（合成收益） | T_amt_chg+dd[geo][cgate+soft2] | +0.479 | +0.463 | +3.54pp | +0.053 | +0.695 |
| 2 因子 | 7只基金净值 | T_dy_chg+amt_chg[geo][gate+xs1] | +0.471 | +0.443 | +8.09pp | +0.569 | +1.834 |
| 3 因子 | A股4指数（合成收益） | dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | +0.475 | +0.438 | +1.09pp | +0.317 | +0.475 |
| 3 因子 | 含港股5指数（合成收益） | T_pb+dy_chg+rsi6[geo][gate+xs1] | +0.108 | +0.089 | +1.24pp | +0.053 | +0.453 |
| 3 因子 | 7只基金净值 | dy_chg+amt_chg+rsi6[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.35 | +0.736 | +0.704 | +11.43pp | +0.569 | +1.256 |
| 4 因子 | A股4指数（合成收益） | pb+dy_chg+amt_chg+dd[geo] | +0.250 | +0.200 | -1.82pp | +0.317 | +0.549 |
| 4 因子 | 含港股5指数（合成收益） | T_pb+dy_chg+amt_chg+dd[geo][cgate+soft2] | +0.218 | +0.205 | +1.82pp | +0.053 | +0.522 |
| 4 因子 | 7只基金净值 | T_pb+dy_chg+amt_chg+dev250[geo][gate+xs1] | +0.821 | +0.794 | +15.59pp | +0.569 | +1.313 |
| 5 因子 | A股4指数（合成收益） | pb+dy_chg+amt_chg+dd+spread_chg[geo] | +0.263 | +0.213 | -1.68pp | +0.317 | +0.606 |
| 5 因子 | 含港股5指数（合成收益） | T_pb+dy_chg+amt_chg+dd+mom12[geo][cgate+soft2] | +0.171 | +0.157 | +1.16pp | +0.053 | +0.487 |
| 5 因子 | 7只基金净值 | T_pb+dy_chg+amt_chg+dd+mom12[geo][gate+xs1] | +0.727 | +0.699 | +12.72pp | +0.569 | +1.023 |

各阶段三样本测试段平均 ΔSharpe 2因子 +0.513 / 3因子 +0.440 / 4因子 +0.430 / 5因子 +0.387；平均年化超额 2因子 +4.96pp / 3因子 +4.59pp / 4因子 +5.19pp / 5因子 +4.07pp；锚定 `dev250` +0.313。全样本最优含选择偏差，逐阶段最优配置见 §3~§5 与 §6。

### 8.5 通过过拟合防线的策略（§7 Top 10 逐条判定）

五道判据（先定型，再看结果）：①§11 3/3；②平均仓位 ≥20%；③择时差 >0（同平均仓位恒定基准，排除纯降仓）；④ΔSharpe 超过同阶段 k 多重比较 P95（§8.1 / §6 口径，跨层集成按所属阶段统计）；⑤70/30 样本外测试段平均 ΔSharpe 高于锚定 `S_dev250`（三样本各自前 70% 训练 / 后 30% 测试，测试段不参与选型）。通过者由 `_combo_opt.json::defense_pass` 传给第 5 步做四道防线复核；按 AGENTS.md §9 / §11 不自动切换生产口径。

| 配置 | 机制族 | §11 | 仓位 | 择时差 | ΔSharpe | 同阶段P95 | 测试ΔSharpe | 锚定测试 | 判定 |
|---|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | 3/3 | 69% | +0.667 | +0.689 | +0.581 | +1.025 | +0.313 | 通过 |
| T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | 3/3 | 72% | +0.664 | +0.685 | +0.581 | +1.131 | +0.313 | 通过 |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | k3_ensemble_blend | 3/3 | 32% | +0.602 | +0.647 | +0.509 | +0.728 | +0.313 | 通过 |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | k4_ensemble_blend | 3/3 | 33% | +0.592 | +0.637 | +0.491 | +0.795 | +0.313 | 通过 |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | k5_ensemble_blend | 3/3 | 47% | +0.600 | +0.636 | +0.488 | +0.705 | +0.313 | 通过 |
| dy_chg+amt_chg+dd+spread_chg[geo] | k4_geo | 3/3 | 24% | +0.574 | +0.624 | +0.491 | +0.900 | +0.313 | 通过 |
| dy_chg+amt_chg+rsi6[min] | k3_min | 3/3 | 44% | +0.583 | +0.621 | +0.509 | +0.705 | +0.313 | 通过 |
| dy_chg+amt_chg+dd[geo] | k3_geo | 3/3 | 23% | +0.568 | +0.619 | +0.509 | +0.893 | +0.313 | 通过 |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] | k5_geo | 3/3 | 41% | +0.572 | +0.611 | +0.488 | +0.786 | +0.313 | 通过 |
| dy_chg+amt_chg+rsi6+spread_chg[min] | k4_min | 3/3 | 43% | +0.553 | +0.591 | +0.491 | +0.705 | +0.313 | 通过 |

**通过名单**：`dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80`、`T_amt_chg+dd[geo][gate+xs1]`、`dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20`、`dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20`、`dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20`、`dy_chg+amt_chg+dd+spread_chg[geo]`、`dy_chg+amt_chg+rsi6[min]`、`dy_chg+amt_chg+dd[geo]`、`dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]`、`dy_chg+amt_chg+rsi6+spread_chg[min]`。以上策略作为第 5 步四道过拟合防线（逐年滚动 / 邻域扰动 / 置换与随机配对 / 同仓位恒定对照）的复核输入。

## 9. 结论与纪律

1. **重启口径**：第 3 步判定单因子后处理无改进空间后，本步冻结第 2 步全部三件套、阶段二检验 604 个配置、阶段三~五追加 4503 个配置；候选池 = CORE（`pb`、`dy_chg`、`amt_chg`、`dd`、`dev250`、`rsi6`、`mom12`、`pos52`）∪ 各维度放宽门槛最优（`spread_chg`）。
2. **单因子锚定**：冻结口径下 `dev250`（W60/TPCT/uniform5）平均 ΔSharpe +0.335、择时差 +0.297、年化超额 +1.40pp、仓位 44%、§11 2/3；`rule.py` 生产口径 `P_dev250` 同窗 ΔSharpe +0.336、§11 2/3；最强单因子 `S_dd` ΔSharpe +0.425、§11 3/3。
3. **组合层最优**：`dy_chg+amt_chg[geo]` 平均 ΔSharpe +0.530、择时差 +0.500、年化超额 +2.13pp、回撤改善 +4.42pp、仓位 56%、§11 3/3；相对锚定提升 ΔSharpe +0.195、相对最强单因子提升 +0.105（含全样本选择偏差，须结合 §8 判断）。
4. **样本外判定**：训练段选中组合的测试段平均 ΔSharpe 为 +0.513（高于锚定 +0.313），平均年化超额 +4.96pp（高于锚定 +3.47pp）；全样本最优（含选择偏差）+0.516。组合层是否具备稳定增量须以 §8 多重比较与样本外结果为准，不据全样本排序切换生产口径。
5. **温度分位闸 + 横截面机制族**：新增 315 个配置（9 单因子 + 36 对 geo 融合温度 × `[gate]` / `[xs1..3]` / `[gate+xs1..3]`），闸门按训练段温度分布分位标定（约 82/58，匹配 V4 RSI14 触发占比）。最优为 `T_amt_chg+dd[geo][gate+xs1]`（ΔSharpe +0.685、择时差 +0.664、年化超额 +9.01pp、仓位 72%、§11 3/3），高于仓位层组合最优 +0.530；但本族单独列于 `rule_family_top`，第 5/6/7 步与每日信号仍沿用 §2.3 的优秀组合前三，须先通过四道过拟合防线与样本外验证、并经用户明确授权方可纳入下游。
6. **连续分位闸 + 软横截面（稳健性 / 样本外变体）**：新增 90 配置（45 温度 × `[cgate]` / `[cgate+soft2]`），同锚点将三档硬闸线性化并配 softmax（τ=2）。最优为 `T_amt_chg+dd[geo][cgate+soft2]`（ΔSharpe +0.580、年化超额 +8.22pp、仓位 78%、§11 3/3），低于硬闸最优 +0.685、未实现降波动（见 §2.5）；价值在广度与样本外（`cgate_gate` 24/45 vs `rule_gate` 16/45，`T_amt_chg+dd[geo][cgate+soft2]` 为 §8.2 含港股5指数训练段选中）。本族单列于 `cgate_family_top`，未进第 5/6/7 步下游。
7. **【多机制族集成】**：新增 45 个线性混合配置（仓位层前三 × 温度层前三 × λ=0.20~0.80）。最优为 `dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80`（ΔSharpe +0.689、年化超额 +7.65pp、仓位 69%、§11 3/3）；主例前沿诊断：最高混合 ΔSharpe +0.689（λ=0.80，相对线性插值 +0.035），最大分散化降波 +0.48pp（λ=0.50），两父机制月收益相关 +0.836、仓位相关 +0.380。45/45 全过 §11 3/3，集成有真实增量（前沿上推 + 降波），但峰值增幅温和（+0.004），主要价值是λ=0.50~0.65 在几乎不损失 ΔSharpe 的前提下把波动与换手大幅压低。本族单列于 `ensemble_family_top`，未进第 5/6/7 步下游。
8. **阶段三（3 因子组合）**：共 1137 配置（仓位 336 / 温度闸 588 / 连续闸 168 / 集成 45），平均 ΔSharpe +0.230、中位 +0.248、最高 +0.647、平均择时差 +0.209、平均仓位 72%、§11 3/3 306/1137；阶段最优 `dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20` ΔSharpe +0.647、年化超额 +2.04pp、仓位 32%、§11 3/3（超越最强单因子 136/1137，含选择偏差）；仓位聚合 最优 `dy_chg+amt_chg+rsi6[min]` +0.621；温度分位闸+横截面 最优 `T_pb+pos52+spread_chg[geo][gate+xs2]` +0.503；连续闸+软横截面 最优 `T_pb+dy_chg+dev250[geo][cgate+soft2]` +0.471；跨层集成 最优 `dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20` +0.647。
9. **阶段四（4 因子组合）**：共 1683 配置（仓位 504 / 温度闸 882 / 连续闸 252 / 集成 45），平均 ΔSharpe +0.229、中位 +0.246、最高 +0.637、平均择时差 +0.207、平均仓位 71%、§11 3/3 433/1683；阶段最优 `dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20` ΔSharpe +0.637、年化超额 +2.10pp、仓位 33%、§11 3/3（超越最强单因子 205/1683，含选择偏差）；仓位聚合 最优 `dy_chg+amt_chg+dd+spread_chg[geo]` +0.624；温度分位闸+横截面 最优 `T_pb+dy_chg+amt_chg+mom12[geo][gate+xs1]` +0.468；连续闸+软横截面 最优 `T_pb+dy_chg+amt_chg+dev250[geo][cgate+soft2]` +0.485；跨层集成 最优 `dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20` +0.637。
10. **阶段五（5 因子组合）**：共 1683 配置（仓位 504 / 温度闸 882 / 连续闸 252 / 集成 45），平均 ΔSharpe +0.233、中位 +0.254、最高 +0.636、平均择时差 +0.211、平均仓位 70%、§11 3/3 384/1683；阶段最优 `dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20` ΔSharpe +0.636、年化超额 +3.42pp、仓位 47%、§11 3/3（超越最强单因子 215/1683，含选择偏差）；仓位聚合 最优 `dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]` +0.611；温度分位闸+横截面 最优 `T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]` +0.527；连续闸+软横截面 最优 `T_pb+dy_chg+amt_chg+dd+mom12[geo][cgate+soft2]` +0.472；跨层集成 最优 `dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20` +0.636。
11. **阶段二~五横向对比**：2→5 因子平均 ΔSharpe +0.228 / +0.230 / +0.229 / +0.233，最高 ΔSharpe +0.689 / +0.647 / +0.637 / +0.636；逐阶段 70/30 训练段选中测试段平均 ΔSharpe +0.513 / +0.440 / +0.430 / +0.387。详见 §6 / §8.4；因子数增加不自动构成有效提升，仍按 §11 与样本外结果判定。
12. **纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；阶段三~五仅为组合规模研究，不进入第 5~7 步与每日信号，后续步骤仍按 §2.3 优秀组合前三重算，任何落地须经用户明确授权。
