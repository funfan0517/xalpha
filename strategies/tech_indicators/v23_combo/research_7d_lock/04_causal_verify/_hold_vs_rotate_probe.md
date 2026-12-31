# 04 步诊断探针：定死持有 vs 每年重选 vs 全篮子不挑

> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_hold_vs_rotate_probe.py` · 固定锚定 **MACD** · 23 个核心机制 · 研究诊断，**不改变 04 步三硬闸结论**
> 所有组合均为成员锁仓后日收益的等权平均（成员已含 7 日锁仓与破锁费），ΔSharpe = 组合夏普 − 同区间锚定夏普（段内按 bar 数 365 折算）。研究产物，不进每日报告 / 调度，非投资建议。

## 1. 汇总对照（跨有效 cutoff 的均值 / 中位 / Δ>0 占比）

### 规则 `all_train_d`

| 持有期 H（年） | 有效cutoff数 | ①定死持有 均/中位 | ①命中率 | ②每年重选 均/中位 | ②命中率 | ③随机定死 均值 | ④全23篮子 均值 | ①−②(均差) | ①−③(均差) | 训练vs持有 秩相关IC均值 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | +0.008 / +0.053 | 50% | +0.008 / +0.053 | 50% | +0.171 | +0.205 | +0.000 | -0.163 | -0.147 |
| 2 | 7 | +0.135 / +0.152 | 86% | +0.039 / +0.032 | 71% | +0.217 | +0.242 | +0.096 | -0.082 | -0.153 |
| 3 | 6 | +0.113 / +0.141 | 67% | +0.067 / +0.090 | 67% | +0.230 | +0.255 | +0.046 | -0.117 | -0.264 |

### 规则 `recent_3y_d`

| 持有期 H（年） | 有效cutoff数 | ①定死持有 均/中位 | ①命中率 | ②每年重选 均/中位 | ②命中率 | ③随机定死 均值 | ④全23篮子 均值 | ①−②(均差) | ①−③(均差) | 训练vs持有 秩相关IC均值 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 8 | -0.018 / +0.082 | 50% | -0.018 / +0.082 | 50% | +0.173 | +0.205 | +0.000 | -0.191 | -0.077 |
| 2 | 7 | +0.118 / +0.013 | 57% | +0.018 / -0.051 | 43% | +0.219 | +0.242 | +0.101 | -0.100 | -0.005 |
| 3 | 6 | +0.074 / +0.085 | 67% | +0.032 / +0.036 | 50% | +0.228 | +0.255 | +0.042 | -0.154 | -0.039 |

## 2. 逐 cutoff 明细（规则 `all_train_d`）

| 规则 | cutoff | 持有区间 | 初始前三 | 定死持有Δ | 每年重选Δ | 随机定死Δ | 秩相关IC |
|---|---|---|---|---|---|---|---|
| all_train_d | 2018 | 2019~2019 | MA+MACD+RSI[min]<br>MA+MACD[min]<br>MA+VOL+MACD[hyst:0.75/0.5] | -0.460 | -0.460 | -0.258 | -0.338 |
| all_train_d | 2019 | 2020~2020 | MA+VOL+MACD[hyst:0.75/0.5]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD+KDJ[hyst:0.75/0.5] | -0.002 | -0.002 | +0.079 | -0.097 |
| all_train_d | 2020 | 2021~2021 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65 | +0.296 | +0.296 | -0.277 | +0.638 |
| all_train_d | 2021 | 2022~2022 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65 | -0.722 | -0.722 | +0.500 | -0.760 |
| all_train_d | 2022 | 2023~2023 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>VOL+MACD[mean->gate3] | +0.194 | +0.194 | +0.261 | -0.484 |
| all_train_d | 2023 | 2024~2024 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD[min->xs15] | -0.049 | -0.049 | +0.392 | -0.508 |
| all_train_d | 2024 | 2025~2025 | VOL+MACD[mean->gate3]<br>VOL+MACD+RSI[mean->gate3]<br>MACD+RSI[min->gate3] | +0.107 | +0.107 | +0.183 | +0.159 |
| all_train_d | 2025 | 2026~2026 | VOL+MACD[mean->gate3]<br>MA+VOL+BOLL[mean->gate3]<br>VOL+MACD+RSI[mean->gate3] | +0.699 | +0.699 | +0.490 | +0.209 |
| all_train_d | 2018 | 2019~2020 | MA+MACD+RSI[min]<br>MA+MACD[min]<br>MA+VOL+MACD[hyst:0.75/0.5] | -0.139 | -0.311 | -0.068 | -0.255 |
| all_train_d | 2019 | 2020~2021 | MA+VOL+MACD[hyst:0.75/0.5]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD+KDJ[hyst:0.75/0.5] | +0.152 | +0.156 | -0.065 | +0.295 |
| all_train_d | 2020 | 2021~2022 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65 | +0.032 | +0.032 | +0.173 | -0.336 |
| all_train_d | 2021 | 2022~2023 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65 | +0.175 | -0.160 | +0.436 | -0.665 |
| all_train_d | 2022 | 2023~2024 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>VOL+MACD[mean->gate3] | +0.286 | +0.013 | +0.311 | +0.269 |
| all_train_d | 2023 | 2024~2025 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD[min->xs15] | +0.009 | +0.090 | +0.330 | -0.506 |
| all_train_d | 2024 | 2025~2026 | VOL+MACD[mean->gate3]<br>VOL+MACD+RSI[mean->gate3]<br>MACD+RSI[min->gate3] | +0.429 | +0.452 | +0.404 | +0.125 |
| all_train_d | 2018 | 2019~2021 | MA+MACD+RSI[min]<br>MA+MACD[min]<br>MA+VOL+MACD[hyst:0.75/0.5] | -0.046 | -0.079 | -0.098 | +0.277 |
| all_train_d | 2019 | 2020~2022 | MA+VOL+MACD[hyst:0.75/0.5]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD+KDJ[hyst:0.75/0.5] | +0.118 | +0.098 | +0.195 | -0.465 |
| all_train_d | 2020 | 2021~2023 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65 | +0.263 | +0.083 | +0.205 | -0.187 |
| all_train_d | 2021 | 2022~2024 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65 | -0.020 | -0.070 | +0.378 | -0.760 |
| all_train_d | 2022 | 2023~2025 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>VOL+MACD[mean->gate3] | +0.199 | +0.103 | +0.298 | -0.016 |
| all_train_d | 2023 | 2024~2026 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD[min->xs15] | +0.163 | +0.267 | +0.401 | -0.435 |
| recent_3y_d | 2018 | 2019~2019 | MA+MACD+RSI[min]<br>MA+VOL+MACD[hyst:0.75/0.5]<br>MA+MACD[min] | -0.460 | -0.460 | -0.253 | -0.383 |
| recent_3y_d | 2019 | 2020~2020 | MA+VOL+MACD[hyst:0.75/0.5]<br>MA+MACD+KDJ[hyst:0.75/0.5]<br>MA+MACD+RSI[min->xs15] | +0.291 | +0.291 | +0.074 | +0.292 |
| recent_3y_d | 2020 | 2021~2021 | MA+MACD+RSI[min->xs15]<br>VOL+MACD[min]<br>MA+MACD[min->xs15] | +0.183 | +0.183 | -0.265 | +0.700 |
| recent_3y_d | 2021 | 2022~2022 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD[min] | -0.924 | -0.924 | +0.497 | -0.621 |
| recent_3y_d | 2022 | 2023~2023 | VOL+MACD[mean->gate3]<br>MACD+RSI[min->gate3]<br>VOL+KDJ+BOLL[mean->gate3] | -0.097 | -0.097 | +0.270 | -0.395 |
| recent_3y_d | 2023 | 2024~2024 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD+KDJ[hyst:0.75/0.5] | -0.016 | -0.016 | +0.390 | +0.050 |
| recent_3y_d | 2024 | 2025~2025 | VOL+MACD[mean->gate3]<br>VOL+MACD+RSI[mean->gate3]<br>VOL+KDJ+BOLL[mean->gate3] | +0.180 | +0.180 | +0.183 | -0.390 |
| recent_3y_d | 2025 | 2026~2026 | MA+VOL+BOLL[mean->gate3]<br>VOL+MACD[mean->gate3]<br>VOL+MACD+RSI[mean->gate3] | +0.699 | +0.699 | +0.492 | +0.133 |
| recent_3y_d | 2018 | 2019~2020 | MA+MACD+RSI[min]<br>MA+VOL+MACD[hyst:0.75/0.5]<br>MA+MACD[min] | -0.139 | -0.113 | -0.071 | -0.061 |
| recent_3y_d | 2019 | 2020~2021 | MA+VOL+MACD[hyst:0.75/0.5]<br>MA+MACD+KDJ[hyst:0.75/0.5]<br>MA+MACD+RSI[min->xs15] | +0.334 | +0.245 | -0.065 | +0.609 |
| recent_3y_d | 2020 | 2021~2022 | MA+MACD+RSI[min->xs15]<br>VOL+MACD[min]<br>MA+MACD[min->xs15] | -0.098 | -0.098 | +0.172 | -0.354 |
| recent_3y_d | 2021 | 2022~2023 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD[min] | -0.082 | -0.476 | +0.450 | -0.645 |
| recent_3y_d | 2022 | 2023~2024 | VOL+MACD[mean->gate3]<br>MACD+RSI[min->gate3]<br>VOL+KDJ+BOLL[mean->gate3] | +0.443 | -0.051 | +0.310 | +0.126 |
| recent_3y_d | 2023 | 2024~2025 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD+KDJ[hyst:0.75/0.5] | +0.013 | +0.131 | +0.331 | -0.059 |
| recent_3y_d | 2024 | 2025~2026 | VOL+MACD[mean->gate3]<br>VOL+MACD+RSI[mean->gate3]<br>VOL+KDJ+BOLL[mean->gate3] | +0.360 | +0.487 | +0.405 | +0.348 |
| recent_3y_d | 2018 | 2019~2021 | MA+MACD+RSI[min]<br>MA+VOL+MACD[hyst:0.75/0.5]<br>MA+MACD[min] | -0.046 | -0.013 | -0.098 | +0.524 |
| recent_3y_d | 2019 | 2020~2022 | MA+VOL+MACD[hyst:0.75/0.5]<br>MA+MACD+KDJ[hyst:0.75/0.5]<br>MA+MACD+RSI[min->xs15] | +0.091 | +0.096 | +0.196 | -0.327 |
| recent_3y_d | 2020 | 2021~2023 | MA+MACD+RSI[min->xs15]<br>VOL+MACD[min]<br>MA+MACD[min->xs15] | +0.079 | -0.104 | +0.202 | -0.137 |
| recent_3y_d | 2021 | 2022~2024 | MA+MACD[min->xs15]<br>MA+MACD+RSI[min->xs15]<br>VOL+MACD[min] | -0.159 | -0.165 | +0.369 | -0.601 |
| recent_3y_d | 2022 | 2023~2025 | VOL+MACD[mean->gate3]<br>MACD+RSI[min->gate3]<br>VOL+KDJ+BOLL[mean->gate3] | +0.304 | +0.084 | +0.299 | +0.176 |
| recent_3y_d | 2023 | 2024~2026 | MACD+RSI[min->gate3]<br>VOL+MACD+RSI[hyst:0.75/0.5]×MACD+RSI[min->gate2]@0.65<br>MA+MACD+KDJ[hyst:0.75/0.5] | +0.175 | +0.296 | +0.400 | +0.132 |

> 注意：23 个核心机制本身是 03 步经全样本三闸与留出验收筛选后的幸存者池，因此「随机定死 / 全篮子」基准也带 03 预筛偏差；本对照用于比较**持有/轮动方式与排序规则**的相对效果，不构成独立于 03 的样本外证明。

> 研究产物，模拟结果，非投资建议。
