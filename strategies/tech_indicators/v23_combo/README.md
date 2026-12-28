# 变种 23 · v11~v16 六单指标策略的组合优化研究

参照 `strategies/dividend/v14_combo/research/` 的分步研究结构，对 `tech_indicators`
家族六条单指标基线（v11 MA / v12 VOL / v13 MACD / v14 KDJ / v15 BOLL / v16 RSI）
做**信号层组合机制优化**与过拟合防线复核。

> ⚠ **研究策略，不上板**：`rule.py::DAILY_ENABLED = False`，未注册 `pipeline/strategies.json`，
> 不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改任何生产参数。模拟结果，非投资建议。

## 口径（沿用家族权威源，01 步冻结）

- 标的池：与 `v20_vol_layer` 一致，共 52 只 —— 第三类 A 股行业主题 **31 只场内 ETF**
  （`_pool.CATS=(3,)`，价格 `data/market/_long_klines.json` 前复权收盘）
  + 第一/二类 **21 条真实指数**（`_universe.md` 派生，价格 `data/market/_universe_index_klines.json`
  真实指数收盘，与 v20 `index_data.py` 同源；排除 203/204/211–213 与 v20 相同）；
- 面板区间：自第三类 ETF 池最早起点 **2015-01-05** 起对齐（真实指数用 2015 年前历史做指标预热，
  无前视；避免 2005~2014 只有 21 条指数活跃、31 只 ETF 空槽的退化区间）；
- 信号：直接调用 v11~v16 各自 `rule.py::signal`，本目录不复制指标逻辑；ETF 指标取
  `data/market/_indicators_hist.json`，真实指数指标由收盘价经 `_refresh_data._recompute` 现算；
  **真实指数库无成交量，21 条真实指数的 VOL 信号恒为 0**（缺量，不引入代理量）；
- 回测：WARMUP=60、T 日收盘出信号 T+1 日收盘成交、单边 5bp（按 |Δw|）、
  空仓货基 1.40% 年化（365 日历日）、仓位 0~100%、夏普 rf=0（权威源 `../_cost.py`）；
- 有效性：AGENTS.md §11 路径 A / B（平均暴露 ≥20%），以单指标最强者为锚定
  （新 52 只池下为 **BOLL**；旧 31 只 ETF 池下为 MACD）；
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

## 核心结论（数据截至 2026-12-28 · 新 52 只标的池）

- 标的池于 2026-12-28 改为与 `v20_vol_layer` 一致（第三类 31 只 ETF + 第一/二类 21 条真实指数
  = 52 只，面板 2015-01-05 ~ 2026-12-28 共 3116 个交易日）；全部研究产物已按新池重跑。
- 单指标锚定 **BOLL**（组合夏普 +0.634），其余 MACD +0.539、VOL +0.444、RSI +0.405、
  MA +0.336、KDJ +0.222；相对买入持有（+0.146），4/6 通过 §11（MA/MACD/BOLL/RSI）。
- 第 3 步 1181 个配置相对锚定 BOLL **无一通过 §11**（`_combo_opt.md`：收益增量集中但暴露低，
  或暴露达标的配置夏普增量 < 0.1）；第 4 步复核无通过候选（`_causal_verify.md` 记空）。
- 旧池主候选 `MA+MACD[pow2]×MA+RSI[min->xs5]@0.65` 在新池下：夏普 **+0.597**、
  ΔSharpe −0.037、三段差 −0.07/+0.10/−0.16、MDD 改善 +1.3pp、平均暴露 15.4%（低于 20% 门槛）
  → **§11 不通过**；逐标的仅 17/52 跑赢锚定（`backtest/_v23_report.md`）。
- 同步修复 `xs_mom`：原 `np.nan_to_num` 默认把 `-inf` 转成有限大数，导致「全票为 0 / 陈旧 bar」
  的交易日仍会按代码顺序硬选前 k 只；新池含跨市场真实指数（休市 bar 更多）后该问题被暴露。
- 旧 31 只 ETF 池下的历史结论（主候选夏普 +0.506、7 个配置通过 §11、置换 p=0.134 等）
  保留在 `research/_lessons.md`，仅作历史记录；按新池结论，本变种仅为研究候选，
  不构成上线依据（AGENTS.md §9 / §11）。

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
