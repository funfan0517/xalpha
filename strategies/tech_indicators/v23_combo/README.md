# 变种 23 · v11~v16 六单指标策略的组合优化研究

参照 `strategies/dividend/v14_combo/research/` 的分步研究结构，对 `tech_indicators`
家族六条单指标基线（v11 MA / v12 VOL / v13 MACD / v14 KDJ / v15 BOLL / v16 RSI）
做**信号层组合机制优化**与过拟合防线复核。

> ⚠ **研究策略，不上板**：`rule.py::DAILY_ENABLED = False`，未注册 `pipeline/strategies.json`，
> 不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改任何生产参数。模拟结果，非投资建议。

## 口径（沿用家族权威源，01 步冻结）

- 标的池：`_pool.CATS=(3,)` 第三类 A 股行业主题 31 只场内 ETF，各自最长可用历史；
- 信号：直接调用 v11~v16 各自 `rule.py::signal`，本目录不复制指标逻辑；
- 回测：WARMUP=60、T 日收盘出信号 T+1 日收盘成交、单边 5bp（按 |Δw|）、
  空仓货基 1.40% 年化（365 日历日）、仓位 0~100%、夏普 rf=0（权威源 `../_cost.py`）；
- 有效性：AGENTS.md §11 路径 A / B（平均暴露 ≥20%），以单指标最强者 **MACD** 为锚定；
  配同平均仓位恒定基准、70/30 前推样本外、置换检验与随机基线。

## 结构与产物

| 目录 | 职责 | 产物 |
|---|---|---|
| `rule.py` | 研究候选参数权威源 + 面板信号实现 | `DAILY_ENABLED=False` |
| `backtest.py` | 主候选全池回测 | `backtest/_v23_report.md` · `_v23_results.jsonl` |
| `research/_combo_common.py` | 共用面板引擎、§11 判定、同仓恒定基准 | — |
| `research/01_signal_gate/` | 未来价格扰动因果闸门 + 六信号全景 + 口径冻结 | `_signal_gate.{md,json}` |
| `research/02_single_table/` | 六单指标逐标的中位数 / 组合 / 年度 / 成本敏感性 | `_single_table.{md,json}` |
| `research/03_combo_opt/` | 1156 个配置：仓位聚合 / 宽度闸 / 横截面动量 / 跨层集成 / 分仓对照 | `_combo_opt.{md,json}` |
| `research/04_causal_verify/` | 置换 / 随机基线 / 邻域 / 逐年滚动 / 成本防线 | `_causal_verify.{md,json}` |
| `research/05_daily_exec_opt/` | 通过候选等权集成 + 逐标的反向映射 | `_daily_exec_opt.{md,json}` |
| `daily/` | **每日推荐操作**（V23 主候选 / 逐标的最优策略，买入与持有按仓位降序带名称） | `_four_strategy_daily.{md,json}` · `_v23_daily_signal.{md,json}` |
| `research/_lessons.md` | 经验、教训与现行纪律 | — |

## 核心结论（数据截至 2026-12-25）

- 单指标锚定 **MACD**（组合夏普 +0.396）；六信号中 4/6 相对买入持有通过 §11。
- 1148 个组合配置中 **7 个**通过相对锚定的 §11，全部围绕 `MA+RSI[min->xs5]`
  及其跨层集成；主候选 `MA+MACD[pow2]×MA+RSI[min->xs5]@0.65` 夏普 **+0.506**
  （Δ+0.110、MDD 改善 +6.0pp、暴露 20.6%、OOS Δ+0.170、择时差 +0.056）。
- 高夏普 Top 20 中多数为暴露 0.4%~2.0% 的「货基伪影」，被 §11 暴露门槛否决。
- 复核结论：置换 p=0.134 偏弱、xs k=5 / 动量窗20 为尖峰、**10bp 成本即不通过 §11**、
  逐标的仅 15/31 跑赢锚定 → **仅作研究候选，不作生产切换依据**。

## 复现

```powershell
python strategies/tech_indicators/v23_combo/research/01_signal_gate/_signal_gate.py
python strategies/tech_indicators/v23_combo/research/02_single_table/_single_table.py
python strategies/tech_indicators/v23_combo/research/03_combo_opt/_combo_opt.py
python strategies/tech_indicators/v23_combo/research/04_causal_verify/_causal_verify.py
python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_daily_exec_opt.py
python strategies/tech_indicators/v23_combo/backtest.py
python strategies/tech_indicators/v23_combo/daily/_four_strategy_daily.py
```
