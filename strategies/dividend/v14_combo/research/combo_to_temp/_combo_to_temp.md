# V14 · 组合仓位 → 统一总温度 → V4 决策规则（反向映射探针）

> 生成 2026-12-25 · 数据截至 **2026-12-11** · 脚本 `strategies/dividend/v14_combo/research/combo_to_temp/_combo_to_temp.py`。
> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。

## 0. 口径澄清与机制链路

**TPCT 不是仓位表**：`TPCT = rolling_pct(sign·f)` 是第 1 层「原始因子 → 0–100 温度」的纯滚动百分位校准公式；第 2 层才是 `rule.TABLES` 的仓位表。方向确实相反：温度越高仓位越低（`uniform5`：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.25 / 80–100→0.00）。

因此「组合仓位 m_combo → 总温度 T_total」是在做**阶梯表的反查**，只能取带/中点而非精确逆：

1. `linear`：`T = 100×(1−m)`（连续理想反函数）；
2. `uniform5_mid`：按 `uniform5` 五档中位点反查（m=1/0.75/0.5/0.25/0 → T=10/30/50/70/90）并线性插值。

得到 `T_total` 后，原样套 V4 决策规则（板块均值 ≥70 清仓 / ≥50 减半 + 横截面最低 2 只等权），并拆 `gate` / `xs2` / `v4` 三变体；另加 `qv4`（闸阈值按 V4 原始 RSI14 的清仓/减半触发率分位重标定，top2 不变）以剥离「尺度不重合」的影响；与直接持有组合仓位 `m_combo` 对比，检验反查再套规则是否有增量。

| 样本 | 共同月区间 | 月数 |
|---|---|---|
| A股4指数（合成收益） | 2018-12-31~2026-10-31 | 95 |
| 含港股5指数（合成收益） | 2020-10-31~2026-10-31 | 73 |
| 7只基金净值 | 2024-04-30~2026-10-31 | 31 |

## 1. 反查后温度分布 vs V4 原始 RSI14（板块闸触发占比）

| 温度来源 | 平均温度 | 清仓占比(≥70) | 减半占比(50–70) | 满仓占比(<50) |
|---|---|---|---|---|
| V4_RSI14_abs | 50.0 | 4.1% | 46.2% | 49.7% |
| dy_chg+amt_chg[geo]→linear | 89.1 | 100.0% | 0.0% | 0.0% |
| dy_chg+amt_chg[geo]→uniform5_mid | 81.3 | 100.0% | 0.0% | 0.0% |
| dy_chg+amt_chg[min]→linear | 90.3 | 100.0% | 0.0% | 0.0% |
| dy_chg+amt_chg[min]→uniform5_mid | 82.2 | 100.0% | 0.0% | 0.0% |
| amt_chg+dd[geo]→linear | 93.4 | 100.0% | 0.0% | 0.0% |
| amt_chg+dd[geo]→uniform5_mid | 84.7 | 100.0% | 0.0% | 0.0% |
| dd+mom12[max]→linear | 91.0 | 100.0% | 0.0% | 0.0% |
| dd+mom12[max]→uniform5_mid | 82.8 | 100.0% | 0.0% | 0.0% |

## 2. 组合直用 vs 反查总温度再套 V4 规则（全样本三样本平均）

| 配置 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|
| ew_bh | +0.004 | +0.000 | +0.10pp | -0.29pp | 100% | 0/3 | —/—/— |
| S_dev250 | +0.335 | +0.297 | +1.40pp | +4.63pp | 44% | 2/3 | A+B/A/— |
| V4_RSI14_abs | +0.167 | +0.147 | +2.12pp | +2.66pp | 73% | 0/3 | —/—/— |
| dy_chg+amt_chg[geo] | +0.530 | +0.500 | +2.13pp | +4.42pp | 56% | 3/3 | A+B/A/A+B |
| dy_chg+amt_chg[geo]→linear[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[geo]→linear[xs2] | -0.057 | -0.061 | -0.55pp | -1.39pp | 100% | 0/3 | —/—/— |
| dy_chg+amt_chg[geo]→linear[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[geo]→linear[qv4] | +0.356 | +0.331 | +1.86pp | +1.56pp | 66% | 2/3 | A/—/A |
| dy_chg+amt_chg[geo]→uniform5_mid[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[geo]→uniform5_mid[xs2] | -0.057 | -0.061 | -0.55pp | -1.39pp | 100% | 0/3 | —/—/— |
| dy_chg+amt_chg[geo]→uniform5_mid[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[geo]→uniform5_mid[qv4] | +0.356 | +0.331 | +1.86pp | +1.56pp | 66% | 2/3 | A/—/A |
| dy_chg+amt_chg[min] | +0.526 | +0.491 | +1.10pp | +5.91pp | 50% | 3/3 | A+B/A/A+B |
| dy_chg+amt_chg[min]→linear[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[min]→linear[xs2] | -0.057 | -0.061 | -0.55pp | -1.39pp | 100% | 0/3 | —/—/— |
| dy_chg+amt_chg[min]→linear[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[min]→linear[qv4] | +0.385 | +0.359 | +2.05pp | +2.55pp | 64% | 3/3 | A/A/A |
| dy_chg+amt_chg[min]→uniform5_mid[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[min]→uniform5_mid[xs2] | -0.057 | -0.061 | -0.55pp | -1.39pp | 100% | 0/3 | —/—/— |
| dy_chg+amt_chg[min]→uniform5_mid[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dy_chg+amt_chg[min]→uniform5_mid[qv4] | +0.385 | +0.359 | +2.05pp | +2.55pp | 64% | 3/3 | A/A/A |
| amt_chg+dd[geo] | +0.521 | +0.476 | +1.19pp | +6.97pp | 32% | 3/3 | A+B/A+B/B |
| amt_chg+dd[geo]→linear[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| amt_chg+dd[geo]→linear[xs2] | +0.061 | +0.057 | +1.35pp | -1.85pp | 100% | 0/3 | —/—/— |
| amt_chg+dd[geo]→linear[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| amt_chg+dd[geo]→linear[qv4] | +0.498 | +0.470 | +5.36pp | +2.43pp | 60% | 1/3 | A+B/—/— |
| amt_chg+dd[geo]→uniform5_mid[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| amt_chg+dd[geo]→uniform5_mid[xs2] | +0.061 | +0.057 | +1.35pp | -1.85pp | 100% | 0/3 | —/—/— |
| amt_chg+dd[geo]→uniform5_mid[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| amt_chg+dd[geo]→uniform5_mid[qv4] | +0.498 | +0.471 | +5.37pp | +2.43pp | 61% | 1/3 | A+B/—/— |
| dd+mom12[max] | +0.454 | +0.416 | +2.46pp | +5.38pp | 44% | 3/3 | A+B/A/A+B |
| dd+mom12[max]→linear[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dd+mom12[max]→linear[xs2] | -0.076 | -0.080 | -1.21pp | -2.15pp | 100% | 0/3 | —/—/— |
| dd+mom12[max]→linear[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dd+mom12[max]→linear[qv4] | +0.361 | +0.338 | +3.32pp | +0.16pp | 68% | 2/3 | A/—/A |
| dd+mom12[max]→uniform5_mid[gate] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dd+mom12[max]→uniform5_mid[xs2] | -0.076 | -0.080 | -1.21pp | -2.15pp | 100% | 0/3 | —/—/— |
| dd+mom12[max]→uniform5_mid[v4] | — | — | -7.61pp | +13.06pp | 0% | 0/3 | —/—/— |
| dd+mom12[max]→uniform5_mid[qv4] | +0.361 | +0.338 | +3.32pp | +0.16pp | 68% | 2/3 | A/—/A |

## 3. 70/30 前后段

| 配置 | 前70% ΔSharpe | 后30% ΔSharpe | 前70%超额 | 后30%超额 |
|---|---|---|---|---|
| ew_bh | -0.003 | +0.004 | +0.03pp | +0.05pp |
| S_dev250 | +0.329 | +0.313 | +0.16pp | +3.47pp |
| V4_RSI14_abs | +0.101 | +0.288 | +0.79pp | +5.23pp |
| dy_chg+amt_chg[geo] | +0.587 | +0.516 | +0.93pp | +4.41pp |
| dy_chg+amt_chg[geo]→linear[gate] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[geo]→linear[xs2] | -0.042 | -0.100 | +0.10pp | -1.62pp |
| dy_chg+amt_chg[geo]→linear[v4] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[geo]→linear[qv4] | +0.347 | +0.372 | +0.95pp | +3.68pp |
| dy_chg+amt_chg[geo]→uniform5_mid[gate] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[geo]→uniform5_mid[xs2] | -0.042 | -0.100 | +0.10pp | -1.62pp |
| dy_chg+amt_chg[geo]→uniform5_mid[v4] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[geo]→uniform5_mid[qv4] | +0.347 | +0.372 | +0.95pp | +3.68pp |
| dy_chg+amt_chg[min] | +0.570 | +0.530 | -0.48pp | +4.24pp |
| dy_chg+amt_chg[min]→linear[gate] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[min]→linear[xs2] | -0.042 | -0.100 | +0.10pp | -1.62pp |
| dy_chg+amt_chg[min]→linear[v4] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[min]→linear[qv4] | +0.390 | +0.372 | +1.23pp | +3.68pp |
| dy_chg+amt_chg[min]→uniform5_mid[gate] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[min]→uniform5_mid[xs2] | -0.042 | -0.100 | +0.10pp | -1.62pp |
| dy_chg+amt_chg[min]→uniform5_mid[v4] | — | — | -9.37pp | -4.67pp |
| dy_chg+amt_chg[min]→uniform5_mid[qv4] | +0.390 | +0.372 | +1.23pp | +3.68pp |
| amt_chg+dd[geo] | +0.356 | +0.857 | -1.48pp | +7.24pp |
| amt_chg+dd[geo]→linear[gate] | — | — | -9.37pp | -4.67pp |
| amt_chg+dd[geo]→linear[xs2] | +0.014 | +0.125 | +1.04pp | +2.30pp |
| amt_chg+dd[geo]→linear[v4] | — | — | -9.37pp | -4.67pp |
| amt_chg+dd[geo]→linear[qv4] | +0.360 | +0.734 | +4.10pp | +7.78pp |
| amt_chg+dd[geo]→uniform5_mid[gate] | — | — | -9.37pp | -4.67pp |
| amt_chg+dd[geo]→uniform5_mid[xs2] | +0.014 | +0.125 | +1.04pp | +2.30pp |
| amt_chg+dd[geo]→uniform5_mid[v4] | — | — | -9.37pp | -4.67pp |
| amt_chg+dd[geo]→uniform5_mid[qv4] | +0.360 | +0.733 | +4.10pp | +7.83pp |
| dd+mom12[max] | +0.414 | +0.489 | +1.07pp | +5.07pp |
| dd+mom12[max]→linear[gate] | — | — | -9.37pp | -4.67pp |
| dd+mom12[max]→linear[xs2] | -0.097 | -0.035 | -1.35pp | -0.60pp |
| dd+mom12[max]→linear[v4] | — | — | -9.37pp | -4.67pp |
| dd+mom12[max]→linear[qv4] | +0.347 | +0.357 | +2.69pp | +4.57pp |
| dd+mom12[max]→uniform5_mid[gate] | — | — | -9.37pp | -4.67pp |
| dd+mom12[max]→uniform5_mid[xs2] | -0.097 | -0.035 | -1.35pp | -0.60pp |
| dd+mom12[max]→uniform5_mid[v4] | — | — | -9.37pp | -4.67pp |
| dd+mom12[max]→uniform5_mid[qv4] | +0.347 | +0.357 | +2.69pp | +4.57pp |

## 4. §11 判定（最优反查机制 vs 直接组合仓位）

| 新机制 | 基准 | 三段ΔSharpe差 | 全样本ΔSharpe差 | MDD改善差 | 仓位 | §11判定 |
|---|---|---|---|---|---|---|
| amt_chg+dd[geo]→uniform5_mid[qv4] | amt_chg+dd[geo] | +0.219/-0.240/-0.008 | -0.023 | -4.54pp | 61% | 不通过 |
| amt_chg+dd[geo]→uniform5_mid[qv4] | S_dev250 | +0.163/-0.106/+0.394 | +0.163 | -2.20pp | 61% | 不通过 |
| V4_RSI14_abs | ew_bh | +0.153/+0.020/+0.225 | +0.163 | +2.95pp | 73% | 通过A |

## 5. 结论与纪律

1. **能否映射 / TPCT 的定义**：可以映射，但 `TPCT` 不是「温度 1–100 对应仓位 100–1」的仓位表。`TPCT` 是第 1 层 `rolling_pct(sign·f)` 的滚动分位温度公式；真正把 0–100 温度映射到 0–100% 仓位的是第 2 层 `rule.TABLES`（`uniform5`：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.25 / 80–100→0.00，其余表为更粗或更细的阶梯）。方向确实相反，但阶梯表是 many-to-one，组合仓位反查只能取带/中点近似，不是精确逆。
2. **原样套 V4 70/50 闸会全清仓**：组合仓位经第 4 步聚合后普遍偏低，反查温度均值 81.3~93.4，≥70 占比恒为 100.0%（V4 原始 RSI14 仅 4.1%）。因此所有 `→*[gate]` / `→*[v4]` 配置仓位 0%、ΔSharpe 为 NaN（表内记 `—`）、年化超额 −7.61pp，既无收益也违反 §11 平均仓位 ≥20% 的下限，不能直接使用。
3. **分位重标定后的最优反查机制**：在有效（仓位 ≥20%、ΔSharpe 有限）的反查配置中，最优为 `amt_chg+dd[geo]→uniform5_mid[qv4]`，ΔSharpe +0.498、择时差 +0.471、超额 +5.37pp、仓位 61%、§11 1/3（A+B/—/—）。即便把闸阈值分位对齐到 V4 原触发率，`qv4` 也未超过直接持有组合仓位（§2 / §4）。
4. **为何不如直接用组合仓位**：`m_combo` 本身已是逐因子查表后的仓位决策，反查成总温度再套 70/50 闸与 top2，等于对同一信号做二次阈值化与集中持仓，只会损失渐变仓位信息；`v4_temp_rule` 中的温度层融合是直接把 V14 各因子温度替换 RSI14 温度，才是「温度 → V4 规则」的正确链路。

**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；任何落地须经用户明确授权。
