# 变种 23 · v11~v16 六单指标策略的组合优化研究

参照 `strategies/dividend/v14_combo/research/` 的分步研究结构，对 `tech_indicators`
家族六条单指标基线（v11 MA / v12 VOL / v13 MACD / v14 KDJ / v15 BOLL / v16 RSI）
做**信号层组合机制优化**与过拟合防线复核。

> ⚠ **研究策略，不上板**：`rule.py::DAILY_ENABLED = False`，未注册 `pipeline/strategies.json`，
> 不单独出卡；2026-12-29 用户明确要求把 `research/06_v23×v20/daily/_overlay_daily.json` 的今日仓位前五作为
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
| `backtest.py` | 默认执行口径 `MACD+BOLL[pow2]` 全池回测 | `research/05_daily_exec_opt/backtest/_v23_report.md` · `_v23_results.jsonl` |
| `research/_combo_common.py` | 共用面板引擎、§11 判定、同仓恒定基准 | — |
| `research/01_signal_gate/` | 未来价格扰动因果闸门 + 六信号全景 + 口径冻结 | `_signal_gate.{md,json}` |
| `research/02_single_table/` | 六单指标逐标的中位数 / 组合 / 年度 / 成本敏感性 | `_single_table.{md,json}` |
| `research/03_combo_opt/` | 1181 个配置：仓位聚合 / 宽度闸 / 横截面动量 / 跨层集成 / 分仓对照（训练段排序 + OOS 验收） | `_combo_opt.{md,json}` |
| `research/04_causal_verify/` | 置换 / 随机基线 / 邻域 / 逐年滚动 / 成本防线 | `_causal_verify.{md,json}` |
| `research/05_daily_exec_opt/` | 通过候选等权集成 + 逐标的反向映射 | `_daily_exec_opt.{md,json}` |
| `research/07_same_caliber/` | 方案 A 同口径对比：V23 / V20 / rule_full 在 31 只 ETF 子面板 + 52 只全池参照（`_sig9` 复用、ETF 前复权价重算、rule_full 31 策略等权） | `_same_caliber.{md,json}` |
| `research/05_daily_exec_opt/daily/` | **每日推荐操作**（2026-12-29 用户定：全池统一默认执行口径 `MACD+BOLL[pow2]`，逐标最优仅作事后参照；附全样本回测与 4 候选横向对照；V23×V20 叠加每日口径已独立至 `research/06_v23×v20/daily/`） | `_default_daily.py` · `_default_daily.{md,json}` · `_default_bt.jsonl` |
| `research/06_v23×v20/daily/` | V23×V20 叠加**日频**回测与每日操作（`_overlay_daily.json` 今日仓位前五作为看板板块5 第 5 行 `MACD+BOLL+波动层` 展示，由 `run_daily_tech_indicators.ps1` 第 [4/6] 步刷新） | `_overlay_daily.py` · `_overlay_daily.{md,json}` · `_overlay_bt.jsonl` |
| `research/06_v23×v20/weekly/` | V23×V20 叠加**周频**操作与日/周效果对照（2026-12-29 用户要求「建个周频操作目录看下效果」；研究产物，不上板、不进每日调度） | `_overlay_weekly.py` · `_overlay_weekly.{md,json}` · `_overlay_weekly_bt.jsonl` |
| `research_7d_lock/` | **7 日锁仓新研究线**（2026-12-29 用户重开）：全策略叠加 7 自然日 FIFO 锁仓 +「7 日内卖出 1.5%，其他免费」、取消单边 5bp；复用旧面板、独立共用引擎 `_locked_common.py` 与 01~06 步全套产物（含 `05_daily_exec_opt/daily/` 每日操作与 `06_v23×v20_7d_lock/` V20 叠加课题），不改旧 `research/`；步骤与产物见下文「7 日锁仓研究线」 | `README.md` · `_locked_common.py` · `01~06/` |
| `research/_lessons.md` | 经验、教训与现行纪律 | — |

## 7 日锁仓研究线（`research_7d_lock/`）：步骤、产物与经验

用户 2026-12-29 指定新计费口径后另起的独立研究线：**所有策略一律 7 个自然日 FIFO 锁仓 +
「7 日内卖出 1.5%，其他免费」**（取消旧口径单边 5bp），复用旧 `research/_combo_common.py`
的面板与统计函数，由 `_locked_common.py` 覆盖 `eval_signal` / `backtest_code` / `backtest_bh`
（`lock_matrix`、`unlocked_penalty`、`verify_against_exec_gate`），因此凡本目录内策略
（六单指标、组合搜索、V20 日频/月末、V23 原版与 V23×V20、rule_full 31 策略、锚定与买入持有）
自动走新口径。产物与旧 `research/` 完全隔离，不注册 `pipeline/strategies.json`、不上板
（除 2026-12-29 用户明确要求把 06 步【叠加锁仓执行仓位】前五展示为板块5 新增行
`【v23*v20_7d_lock】`，由 `run_daily_tech_indicators.ps1` 刷新，仅作参考展示）。

| 步骤 | 职责 | 产物（均在对应目录内） | 关键经验 / 注意点 |
|---|---|---|---|
| `_locked_common.py` | 新口径唯一实现：`lock_matrix` / `eval_signal` / `backtest_code` / `backtest_bh` / `unlocked_penalty` / `verify_against_exec_gate`；同时提供 `load_panel()`（旧面板换 0 费 + 锁仓标注） | 共用引擎（无独立报告） | 锁仓算法须与权威源 `strategies/_exec_gate.py` 每次运行强制 `verify_against_exec_gate`（最大偏差 0）；子窗口（训练/OOS/逐年）**先在全历史算完 FIFO 锁仓再切片**，避免窗口起点解锁偏差；引入 V20 `vol_layer.py` 时需清理 `sys.modules` 中的 `data/engine/rule/vol_layer` 以防同名模块互相污染 |
| `01_signal_gate/` | 未来价格扰动因果闸门、锁仓与 `_exec_gate` 对账、六信号相关/一致率、单指标基线相对 BH 的 §11、冻结评估口径（02~05 步不得另改） | `_signal_gate.py` · `_signal_gate.{md,json}` | 口径先冻结再研究：WARMUP=60、T 日收盘决策→T+1 日收盘成交、空仓货基 1.40%/年（365 日历日）、仓 0~100%、§11 锚定**事前固定为 MACD**（不按全样本夏普改选）；21 条真实指数无成交量，其 `VOL` 信号恒为 0，**缺量不用代理量** |
| `02_single_table/` | 六单指标逐标的中位数、全池组合 §11（相对 BH / 相对锚定）、年度分解、**锁仓天数敏感性（0/3/7/14/30 自然日）**、候选池定位 | `_single_table.py` · `_single_table.{md,json}` | 新费率下敏感性从「双边成本」改为「锁仓天数」，直接看锁仓松紧对夏普/暴露的影响；单指标前三（BOLL +0.666 / MACD +0.540 / RSI +0.451）仅作展示对照，锚定固定 MACD，不按全样本夏普改选 |
| `03_combo_opt/` | 1181 个配置全量搜索：仓位聚合（mean/min/max/vote/pow05/pow2/hyst）、宽度闸（gate2/gate3）、横截面动量（`xs_mom`，20 日窗口）、跨层集成、投票阈值矩阵；前 70% 训练段排序（2015-03-31~2023-06-20，先过滤平均暴露 <20%），后 30% OOS（2023-06-21~2026-12-29）只作验收 | `_combo_opt.py` · `_combo_opt.{md,json}`（含 §3 单因子/组合前三） | **选优与评估分离**：候选须全样本 §11 与 OOS §11 双通过（accepted）才进后续步骤；按等价签名去重（`[vote:3]` 与 `[hyst:0.75/0.5]` 数值等价）；`xs_mom` 的 `np.nan_to_num` 默认把 `-inf` 变有限大数会使全 0 信号日硬选代码前 k 只，新池含跨市场指数（休市 bar 多）后暴露并修复；第 3 名按用户指定替换为 `MACD+BOLL[mean->gate2]`（OOS 暴露 19.5% <20% 不通过，仅按指定展示）。结果：55 个通过全样本 §11、31 个双通过；最优 `VOL+MACD+BOLL+RSI[vote:3]` +0.740，集成 `…×MACD+RSI[min->xs10]@0.20` +0.741 |
| `04_causal_verify/` | 过拟合防线复核：置换检验（循环平移因果分量 200 次）、同规模随机基线、参数邻域、逐年独立测试窗、锁仓天数敏感性 | `_causal_verify.py` · `_causal_verify.{md,json}` | 10 个去重核心机制置换 p=0.428~0.910（未达 0.05 显著）、随机基线 P95 +0.161 → 只能视为研究候选，**§11 通过 ≠ 统计显著 ≠ 上线依据**；2026-12-29 用户指令 05 步跳过 04 复核直接基于 03 步 §3 的 6 策略重研；04 产物保留但后续改口径后不再作为准入硬门槛 |
| `05_daily_exec_opt/` | 跳过 04，以 03 步 §3 六个策略为冻结池（单因子 BOLL/MACD/RSI + 组合前三）重研：默认执行策略、逐标最优执行策略、组合 / 逐标 7 日锁仓回测、逐标反向映射、每日操作 | `_daily_exec_opt.py` · `_daily_exec_opt.{md,json}` · `_daily_bt.jsonl`（52 只逐标 6 策略明细）；`daily/_v23_daily_ops.{md,json}`（每日操作） | **默认执行策略 = `VOL+MACD+BOLL+RSI[vote:3]`**（按 03 步训练段排序第 1 选，不按全样本夏普改选；夏普 +0.740、暴露 21.9%、§11 路径A通过）；逐标最优（每只在 6 策略中全样本夏普最高，拼接 +0.896）含严重选择偏差，仅作上界参照（相对默认提升 45/52 只、中位 +0.160）；每日动作按**锁仓后可执行仓位**相对前日变化超过 1% 判定，信号低于可执行仓位时标「锁仓顺延」；每日操作产物已从 `research_7d_lock/daily/` 迁入本步 `daily/` 子目录（相对引用改为 `../_daily_bt.jsonl` 等） |
| `06_v23×v20_7d_lock/` | 附加课题（参考旧 `research/06_v23×v20/daily` 口径）：默认策略叠加 V20 自适应波动层 `W = W_default × clip(TV(ER20)/vol20, 0, 1)`，全局趋势 20% / 震荡 10%、ER 0.40/0.30，直接调 `v20_vol_layer/vol_layer.py::raw_scale`（`TV_BY_LEG={}`，不引入逐标 TV 与死区）；含保暴露 / 纯 ER 门 / 纯波动目标等对照拆解与逐标对照 | `_v20_overlay.py` · `_v20_overlay.{md,json}` · `_v20_overlay_bt.jsonl`（52 只逐标回测）；产物中的「叠加锁仓执行仓位」前五被看板板块5 行 `【v23*v20_7d_lock】` 读取（`_board5_positions.py` → `daily_digest.py`） | 主口径夏普 +0.932、最大回撤 -2.7%、**平均暴露 14.7% < 20% → §11 不通过（降仓所致）**；保暴露对照 `scale/0.25` +0.734 ≈ 原版 +0.740，说明夏普提升主要来自降仓与货基计息而非新增方向；纯波动目标 `0.28/vol20` +0.811、暴露 20.3% 路径A通过（事后常数，未复核）；逐标叠加 vs 原版 38/52 跑赢、51/52 回撤更浅。经验：叠加必须先做**保暴露拆解**，否则易被「空仓躲藏 + 货基计息」抬高夏普误导；平均暴露 <20% 的叠加只作参考展示、不认作有效提升；目录名用全角乘号 `×`（Windows 文件名不允许 ASCII `*`，`mv` 会把 `*` 转存为私有区字符导致 Python 路径失效） |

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
  （`v23_overlay`，读 `research/06_v23×v20/daily/_overlay_daily.json`，展示今日仓位降序前五）；叠加主口径
  平均暴露 14.6% 低于 §11 的 20% 门槛（§11 不通过），仅作参考展示。
- 2026-12-29 方案 A 同口径对比（`research/07_same_caliber/_same_caliber.md`）：31 只 ETF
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
python strategies/tech_indicators/v23_combo/research/07_same_caliber/_same_caliber.py
python strategies/tech_indicators/v23_combo/backtest.py
python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/_top3_daily.py
python strategies/tech_indicators/v23_combo/research/05_daily_exec_opt/daily/_default_daily.py
python strategies/tech_indicators/v23_combo/research/06_v23×v20/daily/_overlay_daily.py
python strategies/tech_indicators/v23_combo/research/06_v23×v20/weekly/_overlay_weekly.py
# 7 日锁仓新研究线（全策略 7 日 FIFO 锁仓 + 7 日内卖出 1.5%/其余免费）
python strategies/tech_indicators/v23_combo/research_7d_lock/01_signal_gate/_signal_gate.py
python strategies/tech_indicators/v23_combo/research_7d_lock/02_single_table/_single_table.py
python strategies/tech_indicators/v23_combo/research_7d_lock/03_combo_opt/_combo_opt.py
python strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_causal_verify.py
python strategies/tech_indicators/v23_combo/research_7d_lock/05_daily_exec_opt/_daily_exec_opt.py
python strategies/tech_indicators/v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.py
```
