# V1 · PE 单因子温度策略

> 参数权威源是 `rule.py`，本文件是文字版与回测结论。**研究产物，不进每日操作报告 / 调度**（AGENTS.md §9）。
> 一句话：把 `v14_combo` 六个单因子积木中的 **PE 单因子**独立成策略，用同一套温度校准与动作表，
> 在 3 个样本上检验其有效性。

## 一、它与 V14 单因子的关系

- **完全复用 v14_combo 自包含数据与因子校准**：`v14_combo/_data.py`、`_factors.py`、`_engine.py`，
  PE 温度读数 `T_pe` 与 `v14_combo` 的 k=1 单因子 `pe` 逐位一致，不复制缓存、不重定义刻度。
- **动作表固定优化前 base**：`BANDS` / `POS_MULT` / 三样本 / 回测参数与 `v14_combo` 的 `base` 对照口径一致，
  对应 `v14_combo/research/02_single_factor_opt/_single_factor_opt.md` 的 `pe|win36`（V14 默认已叠加 aggr）。
- **不切换生产参数**：本策略只做单因子研究比较，不改生产执行信号（AGENTS.md §9 / §11）。

## 二、因子与规则

| 因子 | 维度 | 代码名 | 原始值 | 方向（越高越热） | 校准温度 |
|---|---|---|---|---|---|
| PE（加权静态） | 估值 | `pe` | 中证官网 `index-perf` 的 `peg` | +1 | `T_pe` |

```
T_pe = calibrate_factor(PE, sign=+1)   # 36 月滚动窗、最少 24 月，自身 65/75/85 分位 → 统一刻度 65/75/85
目标权重 = POS_MULT(T_pe) / N          # ≥85→0.25 / 75–85→0.50 / 65–75→0.75 / <65→1.00；剩余现金
```

月末再平衡、单边 0.10%、现金 1.5%/年；Sharpe = (年化 − 1.5%)/年化波动，Δ 相对各样本等权恒持基准。
有效性按 AGENTS.md §11 路径 A / 路径 B 判定，两条路径均要求平均仓位 ≥20%。

## 三、结论（36 月窗校准 + base 动作表）

| 样本 | 共同月区间 | 月数 | 年化超额 | 回撤改善 | ΔSharpe | §11 路径 |
|---|---|---|---:|---:|---:|---|
| A股4指数（合成收益） | 2016-12 ~ 2026-10 | 118 | −1.23pp | +5.92pp | −0.017 | B |
| 含港股5指数（合成收益） | 2018-10 ~ 2026-10 | 96 | −1.28pp | +0.41pp | −0.020 | — |
| 7只基金净值 | 2023-09 ~ 2026-10 | 37 | −2.18pp | +5.53pp | +0.046 | — |

三样本平均：年化超额 **−1.56pp**、回撤改善 **+3.95pp**、平均 ΔSharpe **+0.003**、§11 **1/3（B/—/—）**。

判读：PE 单因子的作用仍是**防守型温和降风险**——三条样本的回撤均改善（平均 +3.95pp），
但年化超额为负（−1.56pp），不是收益增强器；仅 A股4 样本通过 §11 路径 B。
本策略口径对应 `v14_combo/research/02_single_factor_opt/` 的 `pe|win36`（V14 默认已叠加 aggr）。
按 §9 项目纪律，不构成切换生产执行信号或上板的授权。
（详见 `backtest/_v1_report.md`。）

## 四、文件与运行

```
strategies/dividend/v1_pe/
  rule.py        参数权威源（pe 因子、BANDS/POS_MULT、回测口径、路径）
  factor.py      单因子温度计算（import v14_combo.combo 复用内化模块）
  backtest.py    三样本回测 + §11 判定 → backtest/_v1_report.md · _v1_results.json
  daily.py       今日温度与档位操作 → daily/_v1_signal.md · _v1_signal.json
  RULES.md       本文件
```

```powershell
python strategies/dividend/v1_pe/backtest.py   # 三样本回测
python strategies/dividend/v1_pe/daily.py      # 今日读数（--refresh 先抓最新数据）
```
