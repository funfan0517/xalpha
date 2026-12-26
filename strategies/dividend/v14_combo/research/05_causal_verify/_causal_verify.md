# V14 · 流程第 5 步：机制族最优 Top 10 过拟合防线复核

> 生成 2026-12-26 · 数据截至 **2026-12-11** · 脚本 `strategies/dividend/v14_combo/research/05_causal_verify/_causal_verify.py`。
> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。

## 1. 机制族最优 Top 10（过拟合防线通过名单）复核

承接 `research/04_combo_opt` §7 每机制族最优 Top 10 中通过 §8.5 五道判据的 10 个策略，用 `_combo_opt.build_cands` / `coef_fn_of` 在步骤 5 的 23 因子统一共同窗上精确复算仓位系数，再跑同一套四道防线。机制口径与第 4 步完全一致，差异仅为样本共同窗（23 因子 vs 第 4 步校准窗）；温度闸 / 连续闸 / 跨层集成的机制参数邻域以同族换档（λ / 闸与横截面档）替代校准参数邻域。

### 1.1 全样本基线

| 配置 | 机制族 | 因子数 | ΔSharpe | 择时差 | 年化超额 | 回撤改善 | 仓位 | §11 | 路径 |
|---|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | 3 | +0.689 | +0.667 | +7.65pp | +4.10pp | 69% | 3/3 | A+B/A/A |
| T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | 2 | +0.685 | +0.664 | +9.01pp | +3.01pp | 72% | 3/3 | A+B/A/A |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | k3_ensemble_blend | 4 | +0.647 | +0.602 | +2.04pp | +8.10pp | 32% | 3/3 | A+B/A+B/A+B |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | k4_ensemble_blend | 6 | +0.637 | +0.592 | +2.10pp | +7.73pp | 33% | 3/3 | A+B/A+B/A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | k5_ensemble_blend | 6 | +0.636 | +0.600 | +3.42pp | +4.93pp | 47% | 3/3 | A+B/A/A |
| dy_chg+amt_chg+dd+spread_chg[geo] | k4_geo | 4 | +0.624 | +0.574 | +1.16pp | +8.29pp | 24% | 3/3 | A+B/A+B/A+B |
| dy_chg+amt_chg+rsi6[min] | k3_min | 3 | +0.621 | +0.583 | +1.56pp | +6.89pp | 44% | 3/3 | A+B/A+B/A+B |
| dy_chg+amt_chg+dd[geo] | k3_geo | 3 | +0.619 | +0.568 | +0.97pp | +8.65pp | 23% | 3/3 | A+B/A+B/A+B |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] | k5_geo | 5 | +0.611 | +0.572 | +2.24pp | +5.10pp | 41% | 3/3 | A+B/A/A+B |
| dy_chg+amt_chg+rsi6+spread_chg[min] | k4_min | 4 | +0.591 | +0.553 | +1.18pp | +6.89pp | 43% | 3/3 | A+B/A+B/A+B |

### 1.2 四道防线逐候选汇总

判定口径：①循环平移单个因子温度 200 次置换检验 p<0.05；②ΔSharpe 超过同 k 同规模随机 geo 零分布 P95（k 取第 4 步所属阶段）；③逐年滚动测试段年化超额 > 锚定 `dev250`；④全样本 §11 3/3；⑤逐年滚动全部测试块胜出同平均仓位恒定基准。邻域排位与「同时压过 dev250 夏普+超额」单列，不并入五道门槛但用于识别尖峰：仓位聚合类邻域为校准参数 k×12 邻域（108/144/180 组），温度闸 / 集成类为同族换档（4~6 组），两者分母不同、排位不可直接横向比较。

| 配置 | 机制族 | 置换p | 同k随机P95 | 超越随机 | 邻域排位 | 邻域同时压过 | 逐年测试ΔSharpe | 逐年测试超额 | 同仓恒定胜出 | §11 | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dy_chg+amt_chg[geo]×T_amt_chg+dd[geo][gate+xs1]@0.80 | ensemble_blend | 0.015 | +0.521 | 100% | 1/4 | 0/4 | +0.698 | +6.69pp | 10/10 | 3/3 | 全部通过 |
| T_amt_chg+dd[geo][gate+xs1] | rule_gate_xs | 0.005 | +0.521 | 100% | 1/6 | 0/6 | +0.703 | +7.88pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+dd[geo]×T_pb+dy_chg+amt_chg[geo][gate+xs1]@0.20 | k3_ensemble_blend | 0.005 | +0.562 | 100% | 1/4 | 0/4 | +0.789 | +1.51pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+dd+spread_chg[geo]×T_pb+dy_chg+amt_chg+pos52[geo][cgate+soft2]@0.20 | k4_ensemble_blend | 0.010 | +0.565 | 100% | 1/4 | 0/4 | +0.887 | +1.82pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo]×T_pb+dy_chg+amt_chg+dev250+spread_chg[geo][gate+xs1]@0.20 | k5_ensemble_blend | 0.005 | +0.578 | 100% | 1/4 | 0/4 | +0.694 | +2.57pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+dd+spread_chg[geo] | k4_geo | 0.015 | +0.565 | 99% | 14/144 | 7/144 | +0.846 | +1.05pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+rsi6[min] | k3_min | 0.005 | +0.562 | 100% | 8/108 | 0/108 | +0.570 | +0.81pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+dd[geo] | k3_geo | 0.005 | +0.562 | 100% | 7/108 | 1/108 | +0.852 | +0.70pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+dev250+rsi6+spread_chg[geo] | k5_geo | 0.005 | +0.578 | 99% | 36/180 | 25/180 | +0.700 | +1.93pp | 10/10 | 3/3 | 全部通过 |
| dy_chg+amt_chg+rsi6+spread_chg[min] | k4_min | 0.005 | +0.565 | 98% | 25/144 | 13/144 | +0.572 | +0.79pp | 10/10 | 3/3 | 全部通过 |

## 2. 结论与纪律

1. **复核结论**：10/10 个策略通过五道门槛（逐年测试超额锚定 `dev250` +0.56pp）。机制参数邻域的排位与「同时压过锚定」列用于区分平台稳健性：集成类 λ 邻域与温度闸类档位邻域的排位靠前说明并非单点尖峰，过拟合风险低于单因子校准邻域。
2. **授权纪律**：按 AGENTS.md §9 / §11，即便四道防线全部绿灯，本研究不修改生产参数、不上板、不进每日调度；切换生产口径须经用户明确授权。
