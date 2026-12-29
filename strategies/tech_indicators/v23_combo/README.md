# 变种 23 · v11~v16 六单指标策略的组合优化研究

参照 `strategies/dividend/v14_combo/research/` 的分步研究结构，对 `tech_indicators`
家族六条单指标基线（v11 MA / v12 VOL / v13 MACD / v14 KDJ / v15 BOLL / v16 RSI）
做**信号层组合机制优化**与过拟合防线复核。

> ⚠ **研究策略，不上板**：`rule.py::DAILY_ENABLED = False`，未注册 `pipeline/strategies.json`，
> 不单独出卡；2026-12-29 用户明确要求把 `v23_v20/daily/_overlay_daily.json` 的今日仓位前五作为
> 板块5 卡片第 5 行 `v23_overlay` 展示（`run_daily_tech_indicators.ps1` 刷新），
> 不改任何生产参数。模拟结果，非投资建议。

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
- 有效性：AGENTS.md §11 路径 A / B（平均暴露 ≥20%），锚定**事前固定为生产锚定 MACD**
  （不按全样本夏普改选；全样本最强单指标仅作展示，买入持有始终并列参照）；
  **选择与评估分离**：前 70% 训练段排序（先过滤平均暴露 ≥20%），后 30% 仅作 OOS 验收，
  候选须全样本 §11 与 OOS §11 双通过（accepted）才进第 4 步；配同平均仓位恒定基准、
  多重比较分布 / 经验分位、置换检验与随机基线。

## 结构与产物

| 目录 | 职责 | 产物 |
|---|---|---|
| `rule.py` | 研究候选参数权威源 + 面板信号实现 | `DAILY_ENABLED=False` |
| `backtest.py` | 默认执行口径 `MACD+BOLL[pow2]` 全池回测 | `backtest/_v23_report.md` · `_v23_results.jsonl` |
| `research/_combo_common.py` | 共用面板引擎、§11 判定、同仓恒定基准 | — |
| `research/01_signal_gate/` | 未来价格扰动因果闸门 + 六信号全景 + 口径冻结 | `_signal_gate.{md,json}` |
| `research/02_single_table/` | 六单指标逐标的中位数 / 组合 / 年度 / 成本敏感性 | `_single_table.{md,json}` |
| `research/03_combo_opt/` | 1181 个配置：仓位聚合 / 宽度闸 / 横截面动量 / 跨层集成 / 分仓对照（训练段排序 + OOS 验收） | `_combo_opt.{md,json}` |
| `research/04_causal_verify/` | 置换 / 随机基线 / 邻域 / 逐年滚动 / 成本防线 | `_causal_verify.{md,json}` |
| `research/05_daily_exec_opt/` | 通过候选等权集成 + 逐标的反向映射 | `_daily_exec_opt.{md,json}` |
| `research/06_same_caliber/` | 方案 A 同口径对比：V23 / V20 / rule_full 在 31 只 ETF 子面板 + 52 只全池参照（`_sig9` 复用、ETF 前复权价重算、rule_full 31 策略等权） | `_same_caliber.{md,json}` |
| `daily/` | **每日推荐操作**（2026-12-29 用户定：全池统一默认执行口径 `MACD+BOLL[pow2]`，逐标最优仅作事后参照；附全样本回测与 4 候选横向对照；V23×V20 叠加每日口径已独立至 `v23_v20/daily/`） | `_default_daily.py` · `_default_daily.{md,json}` · `_default_bt.jsonl` |
| `v23_v20/daily/` | V23×V20 叠加**日频**回测与每日操作（`_overlay_daily.json` 今日仓位前五作为看板板块5 第 5 行 `MACD+BOLL+波动层` 展示，由 `run_daily_tech_indicators.ps1` 第 [4/6] 步刷新） | `_overlay_daily.py` · `_overlay_daily.{md,json}` · `_overlay_bt.jsonl` |
| `v23_v20/weekly/` | V23×V20 叠加**周频**操作与日/周效果对照（2026-12-29 用户要求「建个周频操作目录看下效果」；研究产物，不上板、不进每日调度） | `_overlay_weekly.py` · `_overlay_weekly.{md,json}` · `_overlay_weekly_bt.jsonl` |
| `research/_lessons.md` | 经验、教训与现行纪律 | — |

## 核心结论（数据截至 2026-12-28 · 新 52 只标的池 · 固定锚定 MACD）

- 标的池于 2026-12-28 改为与 `v20_vol_layer` 一致（第三类 31 只 ETF + 第一/二类 21 条真实指数
  = 52 只，面板 2015-01-05 ~ 2026-12-28 共 3116 个交易日）；全部研究产物已按新池重跑。
- 同日修订选型口径：① 锚定**事前固定为 MACD**（+0.539、暴露 30.4%、择时差 +0.277），
  不再取全样本夏普最高的单指标（BOLL +0.634 仅作展示对照）；② 03 步前 70% 训练段排序
  （先过滤平均暴露 < 20%）、后 30% 仅作 OOS 验收，候选须**全样本 §11 + OOS §11 双通过**；
  ③ 04 步邻域只检验配置实际使用的参数，逐年滚动改为每年独立测试窗。
- 单指标相对 BH（+0.146）：4/6 通过 §11（MA/MACD/BOLL/RSI），VOL +0.442（暴露 9.3%）、
  KDJ +0.222 不通过；其余 MA +0.336、RSI +0.405。
- 第 3 步 1181 个配置：10 个通过全样本 §11（相对 MACD），其中 **3 个全样本 + OOS 双通过**
  （均为 `MACD+BOLL[pow2]×MACD+RSI[min->gate2]@λ`，λ=0.20/0.35/0.50，去重为 1 个核心）。
  训练段排序第一的 `@0.35`：夏普 +0.648、Δ +0.109、三段差 +0.12/+0.02/+0.17、MDD 改善 +1.8pp、
  暴露 21.3%、OOS Δ +0.228；旧主候选 `MA+MACD[pow2]×MA+RSI[min->xs5]@0.65` 夏普 +0.597、
  相对 MACD Δ +0.058、暴露 15.4%（低于 20% 门槛）→ §11 不通过。
- 第 4 步对 `...×...@0.35` 复核：置换 p=0.353 偏弱、随机基线 P95 +0.217 vs 实测 +0.109
  （超越 87%）、λ 邻域 0.20~0.50 平台、逐年独立胜出锚定 7/10（平均 Δ +0.140）、
  单边 20bp 成本下 §11 不通过 → **不足以作为上线依据**；按新口径仅保留为研究候选。
- 同步修复 `xs_mom`：原 `np.nan_to_num` 默认把 `-inf` 转成有限大数，导致「全票为 0 / 陈旧 bar」
  的交易日仍会按代码顺序硬选前 k 只；新池含跨市场真实指数（休市 bar 更多）后该问题被暴露。
- 旧 31 只 ETF 池下的历史结论（主候选夏普 +0.506、7 个配置通过 §11、置换 p=0.134 等）
  保留在 `research/_lessons.md`，仅作历史记录；按新池与新口径结论，本变种仅为研究候选，
  不构成上线依据（AGENTS.md §9 / §11）。
- 2026-12-29 用户决定：`daily/` 以固定规则 `MACD+BOLL[pow2]`（夏普 +0.662、
  Δ+0.123、暴露 21.7%、相对 MACD 路径 A 通过）为**默认执行口径**，全池 52 只标的统一
  套用；逐标的最适配（`_top3_daily.json`）仅作事后上界参照（+0.788，含选择偏差）。
  `rule.py::DAILY_ENABLED=False` 与不上板纪律不变。
- 2026-12-29 用户追加：看板板块5 卡片加入第 5 行 `MACD+BOLL+波动层-今日仓位前五`
  （`v23_overlay`，读 `v23_v20/daily/_overlay_daily.json`，展示今日仓位降序前五）；叠加主口径
  平均暴露 14.6% 低于 §11 的 20% 门槛（§11 不通过），仅作参考展示。
- 2026-12-29 方案 A 同口径对比（`research/06_same_caliber/_same_caliber.md`）：31 只 ETF
  子面板（同池同价同 V23 引擎）夏普 = rule_full 31 策略等权去执行层 +0.655 / 原执行层
  +0.617、V23×V20 +0.672、V20 月末 +0.559、V23 原版 +0.500、锚定 MACD +0.463、
  V20 日频 +0.414、买入持有 +0.104；rule_full 夏普含样本内逐标的选择偏差，仅作参照。
  52 只全池参照（V20 日频/月末 +0.616/+0.800、V23 原版 +0.662、V23×V20 +0.836）。

## 复现

```powershell
python strategies/tech_indicators/v23_combo/research/01_signal_gate/_signal_gate.py
python strategies/tech_indicators/v23_combo/research/02_single_table/_single_table.py
python strategies/tech_indicators/v23_combo/research/03_combo_opt/_combo_opt.py
python strategies/tech_indicators/v23_combo/research/04_causal_verify/_causal_verify.py
python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_daily_exec_opt.py
python strategies/tech_indicators/v23_combo/research/06_same_caliber/_same_caliber.py
python strategies/tech_indicators/v23_combo/backtest.py
python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_top3_daily.py
python strategies/tech_indicators/v23_combo/daily/_default_daily.py
python strategies/tech_indicators/v23_combo/v23_v20/daily/_overlay_daily.py
python strategies/tech_indicators/v23_combo/v23_v20/weekly/_overlay_weekly.py
```
