# V20 · ER 自适应波动层（31 只行业 ETF + 21 条真实指数 · 日频 · 无涨跌方向 · 连续仓位）

> **来源**：`strategies/vol_legs/v10_vol_layer/` 的整套副本，2026-12-16 按用户要求复制进
> `tech_indicators` 家族，编号 V20。**唯一改动是标的池与数据来源**（规则、阈值、死区、时序
> 一律照搬 V10；回测费率 2026-12-24 按用户指令改为场外 7 日内卖出 1.5%、其余 0，见 §1）：
>
> | 项 | v10_vol_layer（源） | v20_vol_layer（本变种） |
> |---|---|---|
> | 标的 | `rule.LEG_ORDER` 七腿（A股/美股指数 + 黄金 ETF） | `rule.LEG_ORDER` = 第三类 **31 只场内 ETF** + 2026-12-24 接入的第一/二类 **21 条真实指数** = **52 只**（派生自 `data/reference/_universe.md`） |
> | 价格 | 真实指数收盘（美元指数 / 黄金 518880） | 原 31 只 = **场内 ETF 前复权收盘**（`_long_klines.json`）；新增 21 只 = **真实指数收盘**（`index_data.py` → `data/market/_universe_index_klines.json`，**信号用真实指数计算**） |
> | 刷新 | `_idxcache` / `refresh_global_index` | 两路：ETF 走家族 `_refresh_data.py::ensure_fresh()`；真实指数走 `index_data.py::refresh()`；均按 `_market_clock.py` 只写已收盘 bar |
> | 逐标的 TV 覆盖 | 七腿已标定 | 2026-12-16 用户授权落地 22 只 ETF 通过档；2026-12-24 用户授权按 `research/probe_tv_grid_first2/` 落地第一/二类 18 条真实指数档（4 只取 reopt B 路径），共 **40 只**（见 `vol_layer.TV_BY_LEG` 与 §0.1），其余 9 只 ETF + 3 条真实指数用全局 20%/10%；2026-12-24 另建**周末 / 半月 / 月末专用**覆盖表 `TV_BY_LEG_WEEK` / `TV_BY_LEG_HALFMONTH` / `TV_BY_LEG_MONTH`（各 52 只全表，分别由 `research/probe_tv_grid_week_halfmonth/`、`probe_tv_grid_month/` 扫档替换），`TV_BY_LEG` 保持不变 |
>
> **2026-12-24 新标的接入（用户指令）**：第一大类 101–113（13 只）与第二大类 201–210
> 除去 211–213（主动无跟踪指数）、203/204（标普等权总回报指数无免费直连日频历史源，
> 用户决定严格保持真实指数口径、不引入 ETF 代理）共 **21 只**，按 `_universe.md`「指数代码」
> 列取真实指数算 ER/vol 信号，执行走场外基金 `off_code`（有场内代理者另记 `inner`）。
> 数据源：中证指数官网（12 条）、新浪 A 股/港股/环球指数（7 条）、腾讯 fqkline + 东财回退（2 条，
> 首次由 `_idxcache` 真实指数库播种历史）；详细代码映射见 `index_data.SOURCES`。
>
> **本变种只做逐标的回测，不做组合层**（无组合净值、无跨标的等权对照）。读数以
> `backtest/_v20_vol_layer_bt.md` 的逐标的表为准。按 §9 本变种 `daily.enabled=false`，
> **不单独出卡**；2026-12-16 用户要求：每日操作按仓位从高到低排序、前五重点标注，且
> **全池仓位前五（连带仓位）挂进 `data/digest/_daily_digest.html` / `_daily_digest_intraday.html`
> 板块5 技术指标卡片**（由 `pipeline/daily_digest.py::parse_tech_indicators` 读产物内嵌一行），
> 每日扫描并入 `run_daily_tech_indicators.ps1`。2026-12-24 用户要求：日报「仓位前五」改按标的池
> 三类（第一/二类真实指数 + 第三类 ETF）分开，各类按现仓从高到低各排前五（共 15 只， ★ 标注），
> 并加一列「夏普(日频)」（`backtest/_v20_vol_layer_bt.md` §2.3 默认档）；2026-12-25 用户要求：
> 日报另列「总榜前五」，与看板 V20 行同口径（全池按现仓从高到低前 5）。
> 本目录 `research/` 只保留两档 TV 标定链及绘图脚本（31 ETF 池标定链 2026-12-16 重跑；
> 第一/二类 21 条真实指数标定见 `research/probe_tv_grid_first2/`，2026-12-24），不再是 V10 七腿口径。

## 0. 设计总纲与新标的接入（唯一权威简化版）

> 本节只保留自适应波动层的设计骨架与接入步骤。§1~§5 是 V20 的口径、结果、边界与运行方式。

### 0.1 设计

**核心公式：`仓位 = min(1, TV(ER) / vol20)`** —— 不判涨跌，只决定露多少。参数权威源
`vol_layer.py` 顶部常量（`params()` 打包）；`POOL = rule.LEG_ORDER`（本池 = 31 只 ETF + 21 条真实指数 = 52 只），逐标的独立。

"自适应"只有两处：

1. **分母随行就市**：`vol20` = 20 日收益标准差 × √252，每只标的各算各的 —— 无需标定。
2. **分子随 ER 切两档**：ER(20) ≥ 0.40 → 趋势档、≤ 0.30 → 震荡档、中间维持（滞回）——
   唯一需要逐标的标定的是 `(趋势档 TV, 震荡档 TV)`。

其余全部冻结、全池共用：ER 窗口 20、阈值 0.40/0.30、`VOL_WIN=20`、**死区暂定 10pp 幅度 +
5 交易日时间**、T+1 收盘成交（新仓自 T+2 起承担收益）、不加杠杆（下限 0）、
回测费率见 §1（场外 7 日内卖出 1.5%、其余 0）、空仓按货基 1.40% 计息；绩效按 252 交易日年化、夏普扣 1.40%（**沿用 V10 口径**，
与家族 `_cost.py` 的 365 日历日 / rf=0 / 5bp 不同，见 §4）。可迁移性来自结构鲁棒
（低 TV + 滞回 + 死区），不来自参数精细优化。

现行两档：全局默认 **趋势 20% / 震荡 10%**（未列标的沿用）；2026-12-16 用户授权按 §0.2
流程落地 22 只 ETF 逐标的覆盖，权威值见 `vol_layer.TV_BY_LEG`（写在脚本顶部，不在此表重复）：

| 档位 | 标的（代码） |
|---|---|
| 25%/0% | 证券保险 512070 · 券商 512000 · 房地产 512200 |
| 25%/10% | 白酒LOF 161725 |
| 25%/5% | 消费 159928 |
| 40%/0% | 稀土 516780 |
| 35%/0% | 光伏 515790 |
| 20%/0% | 机器人 562500 · 新能源 516160 |
| 20%/5% | 软件 515230 · 有色 512400 |
| 15%/0% | 化工 159870 |
| 15%/5% | 电力 159611 |
| 10%/5% | 通信 515880 · 人工智能 159819 · 消费电子 159732 |
| 10%/10% | 游戏 159869 · 传媒 512980 |
| 5%/5% | 基建 516970 · 军工 512660 · 家电 159996 · 煤炭 515220 |

其余 9 只（银行/半导体/卫星/粮食/养殖/医药/创新药/电网设备/储能电池）0 对通过，维持
全局 20%/10%。以新档为基准复扫新增通过 **0 对**，35 对网格内为局部最优。

**2026-12-24 第一/二类 21 条真实指数覆盖**（用户授权落地，`research/probe_tv_grid_first2/`
首扫 + reopt 复扫；18/21 通过，4 只按用户指定取 reopt B 路径回撤改善档）：

| 类别 | 档位（趋势/震荡） | 标的（#编号 · 代码） |
|---|---|---|
| 第一类 | 15%/0% | #101 沪深300 `000300.SH`（B路径）· #104 上证指数 `000001.SH`（B路径）· #105 中证500 `000905.SH`（B路径） |
| 第一类 | 20%/0% | #102 中证A500 `000510.CSI` · #103 上证50 `000016.SH`（B路径） |
| 第一类 | 25%/0% | #106 中证800 `000906.SH` · #111 创业板 `399006.SZ` |
| 第一类 | 35%/0% | #107 中证1000 `000852.SH` · #113 北证50 `899050.BJ` |
| 第一类 | 40%/0% | #108 中证2000 `932000.CSI` |
| 第一类 | 10%/5% | #109 科创50 `000688.SH` |
| 第一类 | 20%/5% | #112 科创创业50 `931643.CSI` |
| 第二类 | 15%/5% | #201 纳指100 `NDX.GI` · #210 港股银行 `930793.CSI` |
| 第二类 | 5%/5% | #202 标普500 `SPX.GI` · #207 日经225 `N225.GI` |
| 第二类 | 35%/15% | #206 德国DAX `GDAXI.GI`（约 4 年短样本） |
| 第二类 | 25%/5% | #209 恒生科技 `HSTECH.HI` |

0 对通过的 3 条（#110 创业板50、#205 英国富时100、#208 恒生指数）沿用全局 20%/10%。
reopt 以新档为基准复扫新增通过 **4 对**（全为 B 路径，已按用户指定落地），其余 14 只 0 新增。

两档标定走 35 对网格（趋势 0~40%、震荡 0~20%，步长 5%，`lo ≤ hi`），基准 ER10/20；有效性按
AGENTS.md §11：路径 A（预热 300 根后前 30%/中 30%/后 40% 三段夏普全高于基准 + 全样本增幅 >0.1 +
MDD 恶化 ≤2pp）或路径 B（三段与全样本增幅均 >−0.1 + MDD 改善 >5pp），两条路径均要求平均仓位暴露 ≥20%。
通过候选取最优，三段有优有劣取平台较稳的。

### 0.2 应用到新标的的步骤

**1. 接入数据**（唯一的硬性代码改动）
- 池来自 `rule.py`（由 `_pool.py` 第三类 + `_universe.md` 第一/二类真实指数派生），改池只改 `_universe.md`，代码不放硬编码。
- 价格走 `data.py::series_for_leg()` 分派：第三类 ETF 读家族 `_long_klines.json`；第一/二类 21 只读
  `index_data.py` → `data/market/_universe_index_klines.json`（真实指数收盘，跑 `index_data.py --refresh` 或 `data.py --refresh`）。
- 核心 `vol_layer.py` 无需改：`POOL = rule.LEG_ORDER` 自动纳入回测与日报。自检 `python vol_layer.py`。

**2. 标定两档 TV**（唯一的研究工作）
- 第三类 ETF：跑 `research/probe_tv_grid_303040/_probe_tv_grid_303040.py`（ER10/20 基准扫 35 对，
  §11 双路径筛通过档），再以新档为基准跑 `research/probe_tv_grid_303040_reopt/` 复扫。
- 第一/二类真实指数：跑 `research/probe_tv_grid_first2/_probe_tv_grid_first2.py`（首扫 + reopt 复扫一体，
  18/21 通过，4 只取 reopt B 路径回撤改善档）。
- `research/` 只保留这两条标定链（含三层依赖）与 `plot/` 绘图；V10 七腿口径的历史探针已清理。

**3. 落地生产**（需用户明确指令，AGENTS.md §9）
- 把选中的 `(趋势档, 震荡档)` 写入 `vol_layer.py` 的 `TV_BY_LEG`（未列标的用全局 20%/10%）。
- 重跑 `backtest.py`（5 条硬断言须 5/5 通过）、`daily/_daily_scan.py`、`research/plot/_plot_vl.py`，
  并更新本 README 的两档表与回测读数。

**4. 上板（可选）**
- 只有用户明确要求"进每日操作报告"才做：设 `daily.enabled=true` + `enabled_note`、补齐解析器注册，
  跑 `python pipeline/check_daily_config.py`；否则只保留研究产物，不进每日调度。

## 1. 规则（可执行版）

| 环节 | 规则 |
|---|---|
| 涨跌方向 | **没有** —— ER 只判路径效率，不判多空 |
| 风险预算 TV | ER(20) ≥ 0.40 → 趋势态；≤ 0.30 → 震荡态；中间维持（滞回）。全局 **20% / 10%**，40 只逐标的覆盖（22 ETF + 18 真实指数）见 `vol_layer.TV_BY_LEG`；**周末 / 半月 / 月末定仓专用 `TV_BY_LEG_WEEK` / `TV_BY_LEG_HALFMONTH` / `TV_BY_LEG_MONTH`（各 52 只全表）** |
| 仓位 | `min(1, TV(ER) / vol20)`，不加杠杆、下限 0 |
| 波动率 | 20 日收益标准差 × √252，**每只标的各算各的** |
| 死区 | 幅度 `|Δ仓位| < 10pp` 不动手；时间距上次调仓 < 5 交易日不动手（暂定） |
| 看盘频率 | **每日收盘**（月末档作对照） |
| 成交 | `t` 日收盘决策 → **`t+1` 收盘成交** → 新仓自 `t+2` 起承担收益 |
| 上限 / 下限 | 100% / 0% |
| 空仓 | 未投部分按货基 `rule.CASH_ANNUAL`（1.40%）逐日计息 |
| 成本 | **回测费率（2026-12-24 用户指定）**：场外基金持有不足 7 个自然日卖出 1.5%（FIFO 逐笔批次），其余买卖 0（场内 ETF / 场外持有满 7 日赎回均 0）；legacy 研究脚本默认单边 0.1% |

## 2. 回测结果

`backtest/_v20_vol_layer_bt.md` / `.jsonl`：52 只（31 ETF + 21 真实指数）× 5 档（买入持有基准、
V20 默认含 `TV_BY_LEG` 40 只覆盖、周末定仓、半月定仓、月末定仓；2026-12-24 用户要求）逐标的表；
月末定仓在 2026-12-24 起用月频专用 `TV_BY_LEG_MONTH`（52 只全表，20 只由
`research/probe_tv_grid_month/` 月频扫档按 §11 替换，其余沿用基准对）；周末 / 半月定仓同日起各用
`TV_BY_LEG_WEEK`（替换 11 只）/ `TV_BY_LEG_HALFMONTH`（替换 18 只，见
`research/probe_tv_grid_week_halfmonth/`）；`TV_BY_LEG` 不改，
§2.1 全档位明细同标的放一起、§2.2 按各标的最优档夏普降序，含 5 条硬断言。当前 **5/5 通过**。
**回测费率（2026-12-24 用户指定）**：场外基金持有不足 7 个自然日卖出 1.5%（FIFO 逐笔批次，
持有天数含买卖当日），其余买卖 0（场内 ETF 零费、场外持有满 7 日赎回零费）：

| 检查 | 结果 |
|---|---|
| 恒满（下限 100%）净值 == 买入持有（零费） | ✅ |
| 仓位 ∈ [下限, 100%]（不加杠杆、不穿透下限） | ✅ |
| 截掉最后 6 天重跑，历史仓位不变（无前视） | ✅ |
| 只用「当日之前」的信号重算，仓位不变（抽样 12 点 · 无前视） | ✅ |
| 缩仓日恒有 仓位 × vol20 == TV(ER)（全局 20%/10%，逐标的覆盖 40 只，误差 < 1e-9） | ✅ |

> 样本起点按每只标的自身最长可用历史（行业主题 ETF 普遍晚于宽基，卫星 ETF 仅约 1.6 年；
> 新增真实指数中英国富时100 / 德国DAX / 日经225 免费日频源仅约 4 年）；跨标的绝对值不可直接比。
> 22 只 ETF + 18 条真实指数默认档已按 §0.2 / §0.1 标定，其余 9 只 ETF + 3 条真实指数沿用全局 20%/10%。

## 3. 每日操作

```powershell
python strategies/tech_indicators/v20_vol_layer/daily/_daily_scan.py            # 先刷新（家族刷新器）
python strategies/tech_indicators/v20_vol_layer/daily/_daily_scan.py --no-refresh  # 离线用缓存
```

产物：`daily/_v20_vol_layer_daily.{md,json}`（2026-12-24 用户要求：选「仓位前五」时按标的池
三类——第一类宽基指数/另类、第二类全球/跨境 QDII、第三类 A 股行业主题——分开，各类按现仓从高到低
各排前五，共 15 只标 ★ 并写入 `summary.top5_by_cat`；全池排序前五仍写入 `summary.top5`；
2026-12-24 加「夏普(日频)」列（§2.3 默认档），2026-12-25 加「总榜前五」区块，与 `summary.top5` /
看板 V20 行同口径）。
不单独出卡；全池前五由 `run_daily_tech_indicators.ps1` 第 3 步随板块5 一起刷新，
并在板块5 技术指标卡片里展示（盘中预演版标 🟡 沿用上一收盘）。

**总榜前五净值图**（口径：固定 28 只 ETF 池，
每日/每月末按现仓取前五、每只 20%×现仓信号加权 vs 全标的等权恒持，
近三年起点归 1，换手单边 0.1%、空仓货基 1.40%）：

```powershell
python strategies/tech_indicators/v20_vol_layer/daily/_v20_daily_top5.py
```

产物：`daily/_v20_daily_top5.{md,png}`（日频档；日度总榜前五对应板块5 卡片）。

### 3.1 每周操作（周末定仓）

```powershell
python strategies/tech_indicators/v20_vol_layer/weekly/_weekly_scan.py            # 先刷新（两路）
python strategies/tech_indicators/v20_vol_layer/weekly/_weekly_scan.py --no-refresh  # 离线用缓存
```

产物：`weekly/_v20_vol_layer_weekly.{md,json}`；口径与 `backtest/_v20_vol_layer_bt.md`
§2.1「周末定仓」完全一致（`TRIGGER="week"` + `TV_BY_LEG_WEEK` 52 只全表，11 只由
`research/probe_tv_grid_week_halfmonth/` 按 §11 扫档替换、41 只沿用基准对；无日频死区、
不做周中加减仓），每周最后一个交易日（ISO 周）收盘决策 → 次一交易日收盘成交；
报告含「总榜前五」、三类各前五、本周目标操作、周末档回测对照。本周未走完时末根目标为
按最新收盘的预演，实际周末收盘需重跑确认。不上板、不进每日调度。

周末档总榜前五净值图（复用 `daily/_v20_daily_top5.py::run("weekly", ...)`，
固定 28 只 ETF 池、周末定仓档）：

```powershell
python strategies/tech_indicators/v20_vol_layer/weekly/_v20_weekly_top5.py
```

产物：`weekly/_v20_weekly_top5.{md,png}`。

### 3.2 每月操作（月末定仓）

```powershell
python strategies/tech_indicators/v20_vol_layer/monthly/_monthly_scan.py            # 先刷新（两路）
python strategies/tech_indicators/v20_vol_layer/monthly/_monthly_scan.py --no-refresh  # 离线用缓存
```

产物：`monthly/_v20_vol_layer_monthly.{md,json}`；口径与 `backtest/_v20_vol_layer_bt.md`
§2.1「月末定仓」/ §2.4「各标的月频档」完全一致（`TRIGGER="month"` + `TV_BY_LEG_MONTH`
52 只全表，无日频死区、不做月中加减仓，见 `research/probe_month_fastcut/`），
月末收盘决策 → 次一交易日收盘成交；报告含「总榜前五」（与每日操作看板板块5 卡片
「V20 波动层 仓位前五」展示口径同源，月末档本身不上板）、三类各前五、本月目标操作、月末档回测对照。
本月未走完时末根目标为按最新收盘的预演，实际月末收盘需重跑确认。不上板、不进每日调度。

月末档总榜前五净值图（复用 `daily/_v20_daily_top5.py::run("monthly", ...)`，
固定 28 只 ETF 池、月末定仓档）：

```powershell
python strategies/tech_indicators/v20_vol_layer/monthly/_v20_monthly_top5.py
```

产物：`monthly/_v20_monthly_top5.{md,png}`。

## 4. 边界与口径差异

1. **没有涨跌方向判断，但有 ER 趋势状态门**：ER 只判路径效率；慢熊里切震荡档 TV 10%，比原纯波动层好，但仍不是价格方向门。
2. **治急跌，慢熊只缓解不免疫**：阴跌段 vol 回落，但 ER 转震荡态后 TV 降到 10%，仓位不会回到满仓。
3. **日频换手不低**：默认 D 档已用 5 日死区压过一轮，但仍高于固定 TV；场外 7 日内 1.5% 赎回费拖累见回测（场内 ETF 零费）。
4. **逐标的独立**：每只各算各的 ER、波动、仓位；不存在"一个组合一个仓位"。
5. **无分红再投**：ETF 前复权收盘不含分红，绝对收益略低估；跨标的排序不受影响。
6. **与家族口径不同（重要）**：本变种沿用 V10 的 252 交易日年化 + 夏普扣 1.40%；
   回测费率按用户指定口径 = 场外基金持有不足 7 个自然日卖出 1.5%、其余买卖 0，
   而家族其余变种统一 `_cost.py`（365 日历日、夏普 rf=0、单边 5bp）。**数字不与其它
   tech_indicators 变种横比**；若要并入家族横比，需单独重算成本/年化口径。
7. **标定与过拟合边界**：22 只 ETF 档来自 §0.2 网格内样本（全样本夏普差最大者，复扫新增 0 对）；
   18 条真实指数档来自 `research/probe_tv_grid_first2/`（首扫最优 + 4 只按用户指定取 reopt B 路径），
   9 只未通过 ETF + 3 条未通过真实指数维持全局 20%/10%。行业 ETF 样本起点参差（卫星仅 1.6 年），
   英/德/日指数仅约 4 年，短样本标的的档位稳定性低；结论仅证明**这 35 对网格内**局部最优，
   不等于样本外有效。本变种不单独出卡（仅全池前五挂入板块5 卡片），产物为机械研究输出，非投资建议。

## 5. 运行

```powershell
python strategies/tech_indicators/v20_vol_layer/rule.py                             # 池自检（31 ETF + 21 真实指数）
python strategies/tech_indicators/v20_vol_layer/index_data.py --refresh             # 刷新 21 条真实指数
python strategies/tech_indicators/v20_vol_layer/vol_layer.py                        # 自检（52 只逐标的）
python strategies/tech_indicators/v20_vol_layer/backtest.py                         # 逐标的回测 + 5 断言
python strategies/tech_indicators/v20_vol_layer/daily/_daily_scan.py                # 每日（刷新两路）
python strategies/tech_indicators/v20_vol_layer/daily/_daily_scan.py --no-refresh   # 每日（离线）
python strategies/tech_indicators/v20_vol_layer/weekly/_weekly_scan.py              # 每周（周末定仓，刷新两路）
python strategies/tech_indicators/v20_vol_layer/weekly/_weekly_scan.py --no-refresh # 每周（离线）
python strategies/tech_indicators/v20_vol_layer/monthly/_monthly_scan.py            # 每月（月末定仓，刷新两路）
python strategies/tech_indicators/v20_vol_layer/monthly/_monthly_scan.py --no-refresh  # 每月（离线）
python strategies/tech_indicators/v20_vol_layer/data.py --refresh                   # 刷新两路行情库
python strategies/tech_indicators/v20_vol_layer/research/plot/_plot_vl.py           # 图（全池 / --leg 指定）
python strategies/tech_indicators/v20_vol_layer/research/probe_tv_grid_first2/_probe_tv_grid_first2.py  # 第一/二类标定留档
python strategies/tech_indicators/v20_vol_layer/research/probe_tv_grid_month/_probe_tv_grid_month.py    # 月频 TV 扫档留档
python strategies/tech_indicators/v20_vol_layer/research/probe_tv_grid_week_halfmonth/_probe_tv_grid_week_halfmonth.py  # 周末/半月 TV 扫档留档
```

> 全部为机械规则输出，**非投资建议**。
