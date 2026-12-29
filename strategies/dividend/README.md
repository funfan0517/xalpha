# 红利基金策略族总览（V0–V12 / V14 · 手册 §4 防御底仓）

> **每日操作（2026-10-26 起 V4；2026-10-30 起 V4 + V9）**：`run_daily_dividend.ps1` 现在跑
> **V4 · RSI14 择时**（`v4_rsi/daily.py`，全池 10 只，见 §2；2026-11-20 起，此前为 5 只筛池 561060/008163/090010/008115/016441）
> + **V9 · 五因子估值温度**（`v9_temp5/daily.py` + `charts.py` + `dashboard.py`，6 只池，出逐只档位与 HTML 看板），
> **不再跑 V0 打分**。V0 的 `v0_rank/` 未删除，可手动重跑作排序/估值参考。
> 替换依据：单标的 RSI 择时适配度（`v4_rsi/daily/_v4_universe.html`）—— 只有 ΔCalmar 双窗口都为正的 5 只适合择时；
> V9 作「贵不贵」体检表，不择时、不选品。
>
> **V0 完整手册**（标的池 / 打分模型 / 数据来源 / 当前排序 / 口径边界）已拆至 [`v0_rank/README.md`](v0_rank/README.md)。
> 来源：《核心轮动投资策略手册》§4 防御底仓。

## 1. V0 打分策略（已退出每日操作）

V0 的**标的池（10 只红利基金）、打分模型（60% 业绩分 + 40% 价值分）、数据来源与覆盖、当前排序**
已拆至 [`v0_rank/README.md`](v0_rank/README.md)，此处不再重复。V0 自 2026-10-26 起退出每日操作，
`v0_rank/daily/_dividend_rank.{md,json}` 可手动重跑作排序/估值参考；现行每日信号由 V4 + V9 出。

## 2. 红利标的池（10 只）与使用该池的策略

**权威源**：`pool.py::POOL`（10 只，一指数一标的）；择时视图 `pool.py::TIMING_POOL_ALL` / `TIMING_CODES_ALL` 与其完全同集合（`pool.py` 里由 `POOL` 派生）。JSON 镜像 `data/_dividend_pool.json`。**池 ≠ 持仓**：各策略每月仍只在池内选排名靠前的少数标的（多为 top2）等权，其余权重 0；V4 / V12 再按板块档位缩放总仓位。

| 代码 | 名称 | 跟踪指数 | 大类 | 通道 |
|---|---|---|---|---|
| 008163 | 南方标普红利低波50A | 标普中国A股大盘红利低波动50 | 红利低波 | 场外 |
| 008115 | 天弘中证红利低波100C | 中证红利低波动100(930955) | 红利低波 | 场外 |
| 007467 | 华泰柏瑞中证红利低波ETF联接C | 中证红利低波动(H30269) | 红利低波 | 场外 |
| 007760 | 景顺长城沪港深红利成长低波C | 沪港深红利成长低波(931157) | 沪港深红利 | 场外 |
| 090010 | 大成中证红利指数A | 中证红利(000922) | 中证红利 | 场外 |
| 005125 | 华宝标普中国A股红利机会ETF联接C | 标普中国A股红利机会 | 红利机会 | 场外 |
| 016441 | 华夏中证红利质量ETF联接C | 中证红利质量(931468) | 红利质量 | 场外 |
| 561060 | 华安中证国有企业红利ETF | 中证国有企业红利(000824) | 国企红利 | 场内 |
| 561580 | 华泰柏瑞中证中央企业红利ETF | 中证中央企业红利(000825) | 央企红利 | 场内 |
| 018388 | 华泰柏瑞中证港股通高股息投资ETF联接C | 中证港股通高股息投资(930914) | 港股红利 | 场外 |

**旧 5 只筛池**（`pool.py::TIMING_POOL`：561060 / 008163 / 090010 / 008115 / 016441）自 2026-11-20 起**仅**供 V8、V11 与历史复现使用，不再当作 V4 的池。

### 哪些策略在用 10 标的池

| 策略 | 用 10 池？ | 用法 / 口径 |
|---|---|---|
| V0 `v0_rank` | ✅ | `pool.POOL`：打分排名（`rank.py`）、五指标边际、回测基准（含全池基准） |
| V4 `v4_rsi` | ✅（现行每日上板） | `pool.TIMING_POOL_ALL`，`POOL_MODE="all10"`（2026-11-20 起；`sel5` 可回退旧 5 池） |
| V12 `v12_pe_gate` | ✅ | `pool.POOL`：与 V4 同池的 PE 分位闸门研究变种（不进每日） |
| V9 `v9_temp5` | ⚠ 覆盖但不全交易 | 主表 6 只 + 副表 4 只 = 10 池全覆盖；交易/回测池仍 6 只（另 4 只无等权 PE/PB） |
| V11 `v11_gate` | ⚠ 仅作对照 | 交易池 6 只（10 池子集）；`POOL_V4NOW` 引用 10 池只作 V4NOW 对照基线 |
| V8 `v8_rsi12` | ❌ | 旧 5 池 `TIMING_POOL` |
| V1 `v1_pe` / V2 `v2_dev250` / V14 `v14_combo` / V15 `v15_amt_dd_xs1` | ❌ | 7 个指数（7 只基金），不含 008163 / 005125 / 007760；V2 于 2026-12-28 重写为 v14 dev250 单因子 |
| V16 `v16_eq_v15_v14_v4` | ✅ | 板块4 总览卡口径固化为策略：10 只基金逐只 `(v15+v14+v4_base)/3 × v4_mult`（V4 档位只乘一次）；未覆盖 3 只按 0% 计；回测/对比图统一为总资金 100% 无杠杆口径（V14 按 1/7 资金）；`daily.enabled=false` |
| V3 / V5 / V6 / V7 | ❌ | `_single_signal.POOL` 7 只（不含 008163 / 005125 / 018388） |
| V10 `v10_resonance` | ❌ | 单标的 `000922`（中证红利） |
| 研究与数据脚本 | — | `research/_leg_engine.py`（best_by_fund / beat_best 的 10 条腿）、`research/weight_opt`、`v4_rsi/research/core_satellite` 用 `pool.POOL`；`yield_hist.py` / `pool_rule_v1.py` 遍历 10 池 |

## 5. 目录与产物（AGENTS §8.4）

```
strategies/dividend/
  pool.py              ① 跨版本共享数据层（池 / 净值 / 估值），被 9 个脚本 import
  _single_signal.py    ③ V3–V7 共用的贵度 / 横截面 / 回测引擎
  _compare_all.py      ③ 全版本总对比 → backtest/_compare_all_report.md
  yield_hist.py        ② 数据生产：股息率月度历史 → data/valuation/_div_yield_m.csv
  pool_rule_v1.py      ③ 备选规则：利差读数卡 v1.0（并行，未替换 V0）
  v0_rank/             ★ V0 原打分策略
    rank.py · backtest_rank.py
    backtest/_rank_bt.{jsonl,json} · _rank_report.md
    daily/_dividend_rank.{md,json}
    research/backtest_dims/   ④ V0 五指标边际（脚本 + _dims_* 产物同处课题子目录）
  v1_pe/ V1 · v2_dev250/ V2 · v3_yield/ · v4_rsi/ · v5_spread/ · v6_ratio/ · v7_combo/
  v8_rsi12/            V8 · RSI12（12 日 + 80/20 口径）—— V4 的参数孪生，未接每日流程
  v9_temp5/            V9 · 五因子估值温度（35/20/16/15/14 · PB 合成）+ HTML 看板，未接每日流程
  v10_resonance/       V10 · 三重共振状态机（回撤×均线×股息率，买入后持有到结构退出），未接每日流程
  v11_gate/            V11 · 温度闸门（V9 温度 × V4 RSI14，已否决：不接仓位层），未接每日流程
  v12_pe_gate/         V12 · PE 分位闸门 × V4 RSI14（已否决：不接），未接每日流程
  v14_combo/           V14 · 各类单因子策略对比优化平台（自包含：内化 _data/_factors/_engine + data/ 缓存；八因子统一温度口径，36 月窗 + aggr；已删组合策略/每日操作旧历史；最优单因子 dev250）；研究产物，未接每日流程
  v15_amt_dd_xs1/      V15 · 双因子温度分位闸 + 最冷单标的（板块4 隐藏卡 dividend_v15）
  v16_eq_v15_v14_v4/   V16 · (v15+v14+v4_base)/3 × v4_mult（板块4 总览卡口径固化；rule.py / RULES.md / daily.py / backtest.py；未上板）
  research/            ④ 专项分析（不属于任何版本）
    _leg_engine.py     单标的共同引擎（数据 / 信号原语 / 同尺模拟），两个课题共用
    backtest_rsi14.py（单标的 RSI14）
    v4_levels.py · v4_thresholds.py · mood_band.py · backtest/
    best_by_fund/      每只标的的策略表现与前三名 → _best_by_fund.{md,jsonl}
    beat_best/         单标的「超过当前最优」搜索 → _beat_best.md
  data/                策略数据（池镜像 / 净值缓存 / 估值快照 / _csi_hist）
```

| 类别 | 文件 |
|---|---|
| ① 跨版本共享 | `pool.py`（基金池 + 净值/估值数据层 + `_percentile` / `mom6` / `rsi14`）· `_single_signal.py`（V3–V7 引擎） |
| ② 数据生产 | `yield_hist.py` → `data/valuation/_div_yield_m.csv` · `data/caches/bt/ust10y_m.csv` |
| ② 策略数据 | `data/_dividend_pool.json` · `_fund_nav.json` · `_csindex_value.json` · `_index_peg.json` · `_mx_valuation.json` · `_valuation_snapshot.json` · `data/_csi_hist/` |
| ③ **V0 回测** | `v0_rank/backtest_rank.py`（打分 / 窗权 walk-forward）→ `v0_rank/backtest/_rank_bt.{jsonl,json}` · `_rank_report.md` |
| ④ V0 五指标边际 | `v0_rank/research/backtest_dims/backtest_dims.py` → `v0_rank/research/backtest_dims/_dims_bt.{jsonl,json}` · `_dims_report.md`（V0 专项分析，2026-12-15 从 `research/` 归拢至 v0_rank） |
| ⑤ **V4 每日（现行）** | `v4_rsi/daily.py` → `v4_rsi/daily/_v4_signal.{md,json}`（`run_daily_dividend.ps1` 调用；5 只专用池 + RSI 70/50 择时 + 横截面 top2） |
| ⑤ **V9 每日（现行）** | `v9_temp5/daily.py` + `charts.py` + `dashboard.py` → `_v9_signal.{md,json}` + `charts/*.png` + `_v9_temp.html`（与 V4 同脚本；6 只池五因子温度，作加减仓额度参考，不调仓位） |
| ⑤ V0 每日（仅手动） | `v0_rank/rank.py`（打分窗权权威源）→ `v0_rank/daily/_dividend_rank.{md,json}`（2026-10-26 退出每日流程） |
| ③ V1 | `v1_pe/`（**PE 单因子温度策略**，源自 v14_combo 单因子 `pe`，复用 V14 自包含校准与动作表；2026-12-23 替换旧 `v1_spread/`）→ `v1_pe/backtest/_v1_report.md` · `v1_pe/daily/_v1_signal.md` |
| ③ V2 | `v2_dev250/`（**年线乖离 dev250 单因子温度策略**，源自 v14_combo 单因子：复用 v14 自包含数据/因子校准/引擎，`T20` 换算 + `aggr_deep` 动作表、36 月窗、7 只红利指数、三样本 §11 3/3 A；2026-12-28 重写，旧 V4 口径 v2 的脚本与历史产物已删除）→ `v2_dev250/backtest/_v2_report.md` · `_v2_results.json` · `v2_dev250/daily/_v2_signal.{md,json}` |
| ③ V3–V6 | `v3_yield/`（股息率）· `v4_rsi/`（RSI14）· `v5_spread/`（股债利差）· `v6_ratio/`（股债收益比）→ 各自 `backtest/_vN_report.md` |
| ③ **V8** | `v8_rsi12/`（RSI12 = 12 日 + 80/50，与 V4 **同池**的参数孪生）→ `v8_rsi12/backtest/_v8_report.md`（含参数族 / 窗口×清仓线网格 / 窗口敏感性分解） |
| ⑤ V8 今日信号（手动对照） | `v8_rsi12/daily.py` → `v8_rsi12/daily/_v8_signal.{md,json}`（**不进每日流程**，JSON 结构与 V4 对齐，便于并排比较） |
| ③ **V9** | `v9_temp5/`（外部《红利族基金估值温度》体系落到 10 只池：`rule.py` 参数权威源 + `data.py` 指数日频/10Y 国债日频 + `factors.py` 五因子 10 年分位）→ `v9_temp5/backtest/_v9_report.md`（含 PB≡PE 实测 / 分位阈值×绝对档网格 / 横截面 IC / 逐年与剔除检验） |
| ⑤ V9 每日读数与看板 | `v9_temp5/daily.py` → `daily/_v9_signal.{md,json}`；`v9_temp5/charts.py` → `daily/charts/*.png`（逐标的近一年净值+温度）；`v9_temp5/dashboard.py` → `daily/_v9_temp.html`（卡片内嵌上述小图）。**不进每日流程**；只出档位与额度参考，**不出仓位倍率** |
| ③ **V10** | `v10_resonance/`（**状态机**：买点三条件共振 → 持有 → 收复前高/满250日/止损 退出；`rule.py` 参数权威源 + `data.py` 价格与全收益指数日频 + `factors.py` 滚动前高与反推股息率 + `engine.py` 状态机）→ `backtest/_v10_report.md`（含事件表 / 卖点与止损对照 / 参数敏感性 / W1·W2 双窗口 / 对照标的 H30269）；`chart.py` → `daily/_v10_000922_chart.png`（净值 + 股息率双线图，标注每个操作点）；`research/_sell_lab_report.md`（卖点是否合理：逐笔后验 + 离场规则家族对比） |
| ⑤ V10 每日状态机读数 | `v10_resonance/daily.py` → `daily/_v10_signal.{md,json}`（**不进每日流程**；只出状态、三条买点条件、三条卖线、分批计划） |
| ③ **V11** | `v11_gate/`（**闸门**：V9 板块温度只修饰 V4 的仓位档位深度）→ `backtest/_v11_report.md`（消融 / 冷热闸网格 / 暴露对照 / 剔除与分窗 / 置换 / 触发诊断）· `data/_board_temp.csv`（板块温度月频，跨策略数据类） |
| ⑤ V11 读数 | `v11_gate/daily.py` → `daily/_v11_signal.{md,json}`（**不进每日流程**、不出仓位建议；闸门状态 + 「为什么不采纳」） |
| ③ **V14** | `v14_combo/`（**各类单因子策略对比优化平台，自包含**：内化 `_data.py`/`_factors.py`/`_engine.py` + `data/` 缓存；八因子 pe/pb/rsi14/股息率/股债利差/年线乖离/dy_chg/股债收益比 各自独立温度策略，**36 月窗 + aggr 动作表**，最优单因子 `dev250`；V1 复用本目录内化引擎，`_factors.py` 导出 `load_raw` 兼容入口；2026-12-23 删除组合策略 `combo.py`/`backtest.py` 与每日操作 `daily.py` 旧历史）→ `research/02_single_factor_opt/_single_factor_opt.md`（三层单因子优化 + 八因子表现对比）。**定位：单因子对比优化，不是择时信号**，研究产物不进每日流程 |
| ③ **V12** | `v12_pe_gate/`（**PE 闸门**：只把「自身 PE 分位」接到 V4 的仓位深度上，标的级 / 板块级两种口径）→ `backtest/_v12_report.md`（覆盖诊断 / 阈值网格 / 分年度 / 等暴露去杠杆对照 / 子样本）。**结论：不接**（等暴露对照 1.41 ≥ V12 1.33 → 只是降仓位），`daily.enabled=false` |
| ⑤ V4 今日信号 | `v4_rsi/daily.py`（当前档位 + 持仓 + 下个决策点）→ `v4_rsi/daily/_v4_signal.md` |
| ⑤ V4 读数图 + 看板 | `v4_rsi/chart.py`（逐标的：左轴累计净值 / 右轴 RSI14，背景按满仓/减半/清仓三档着色并标注操作；默认池内 5 只近一年，`--all` 全样本、`--basis index` 改指数点位、**`--ops` 出五只标的的操作标注总图** → `daily/_v4_ops_all.png`：净值走势 + 该标的实际仓位台阶 0/25/50% + ▲▼ 每次加/减仓点 + 板块 RSI 均值档位格）→ `v4_rsi/daily/_v4_<code>_chart[_all][_index].png`；`v4_rsi/dashboard.py` → `daily/_v4_dashboard.html`（卡片式看板，内嵌上述小图） |
| ③ V7 | `v7_combo/`（组合搜索 + 最终优选）→ `v7_combo/backtest/_v7_report.md` |
| ③ 备选规则 | `pool_rule_v1.py`（利差读数卡，并行未替换）→ `daily/_pool_rule_v1.{md,json}` |
| ③ 总对比 | `_compare_all.py`（**V0–V10**：§一 V0–V8 对齐窗口全景 + §三 原生口径含 V9/V10）→ `backtest/_compare_all_report.md`。V9/V10 与 `_single_signal` 结构不同构，只并列在 §三 表、**不参与 §一 排名**；§五 另附两者定位 |
| ④ 专项分析 | `research/backtest_rsi14.py`（单标的 RSI14 择时）· `research/mood_band.py`（80/65 情绪双阈值波段，外部策略复现）→ `research/backtest/*`（V0 五指标边际已移入 `v0_rank/research/backtest_dims/`，见上） |
| ④ **每腿前三（2026-11-19）** | `research/_leg_engine.py`（共用引擎）+ `research/best_by_fund/_best_by_fund.py` → `_best_by_fund.{md,jsonl}`：10 只标的 × 可落到单只基金的规则（BH/V1/V3/V4/V5/V6/V8），每标的前三名（夏普）+ 组合层诊断。对应 vol_legs 的 `research/best_by_leg` |
| ④ **超越搜索（2026-11-19）** | `research/beat_best/_beat_best.py` → `_beat_best.md`：以每只标的的 ★1 为基线，10 档固定候选（含 C10「RSI14+RSI12 各 50%」集成）+ 后段闸门 + 邻域检验。对应 vol_legs 的 `research/beat_best` |
| ④ **温度档位配权（2026-11-19）** | `v9_temp5/research/temp_weight/_temp_weight.py` → `_temp_weight.md`：把红利资金看成 100%，按 V9 温度档位在 6 只标的间分配（不降总仓位）。**结论：+0.5pp/年、Calmar +0.13，两段窗口同向但只踩在 95% 边缘**；增量来自动态调权（静态倾斜 ≈ 等权），落地建议 λ=0.5 半强度 + 只在大档位动 |
| ④ **V4×V9 结合（2026-11-19）** | `research/v4_v9_combo/_v4_v9_combo.py` → `_v4_v9_combo.md`：四种结合方式（RSI 选品×温度定时、温度选品×RSI 定时、双倍率取保守、资金各半）同尺实测。**结论：都不如 V4 自己**（1.61/1.55 vs 最好 1.57/1.56），因为温度与 RSI 的月度收益相关性 0.93、减仓时点高度重叠；V9 保持体检表定位，不进每日流程 |
| ④ **V4 核心-卫星（2026-11-20）** | `v4_rsi/research/core_satellite/_core_satellite.py` → `_core_satellite.{md,json}`：把「最优=买入持有」的标的当固定比例底仓（30/50/70%）、剩余只给择时组按 V4 规则分配；底仓再试「滚动夏普前 2 / 波动最低 2 只」筛选。**结论：不采纳** —— 底仓越大夏普越低（0.95→0.92→0.87→0.82→0.73，单调），连事后固定底仓（含前视）也只有 0.85 < V4 0.99；唯一不低于 V4 的「50% 底仓 + 档位作用于整体」（1.00/Calmar 1.51）本质是权重倾斜，夏普差在噪声内 |
| ④ **权重分配（2026-11-20）** | `research/weight_opt/_weight_opt.py` → `_weight_opt.{md,json}`：10 只标的的 0–100 权重怎么摆（合计 100）。三段 —— A 静态最优（含前视=上限）· B 24 月滚动样本外（逆波动率/ERC/最小方差/最大夏普，协方差收缩 50% + 单只 2%–25%）· C 信号倾斜（RSI/股息率/PE 分位/择时适配度）+ 叠加 V4 板块档位。**结论：纯调权重最好 +0.05 夏普（0.66→0.71，标准误 ±0.50 内），收益全在降波动；V4 top2 的 0.84 仍最高。** |
| 启动 | `run_daily_dividend.ps1`（仓库根） |

### 版本谱系与结论（2026-10-26）

| 版本 | 内容 | 样本 | 结论 |
|---|---|---|---|
| **V0 `v0_rank`** | **原打分策略**：60% 业绩分 + 40% 价值分，每日 topN=2 | 2016-09~2026-10 | ⚠ 打分只作排序参考：轮动未跑赢全池等权（8.1% vs 8.5%），**分散 > 择基** |
| V1 `v1_pe` | **PE 单因子温度**（v14_combo `pe`，36 月滚动分位校准 + base POS_MULT 折扣） | 2016-12~2026-10 | ⚠ 防守型温和降风险：平均回撤改善 +3.95pp，但年化超额 −1.56pp、§11 仅 1/3（B/—/—）；旧 `v1_spread` 已删 |
| V2 `v2_dev250` | **dev250 单因子温度**（源自 v14_combo 单因子；复用 v14 数据/校准/引擎，`T20` + `aggr_deep`、36 月窗，7 指数三样本） | 样本 2016-12~2026-11（A股4）/ 2018-10~2026-11（含港股5）/ 2023-09~2026-11（7基金） | ✅ §11 3/3（A/A/A）：三样本平均年化超额 +2.91pp、回撤改善 +2.29pp、ΔSharpe +0.284、平均仓位 71–78%；2026-12-28 重写为 v14 单因子口径 |
| V3 `v3_yield` | 股息率单指标 | 2020-01~2026-10 | ❌ Calmar 0.79 vs 基准 0.91 |
| V4 `v4_rsi` | RSI14 单指标 | 同上 | ✅ **Calmar 1.44**，三档阈值全过，剔除 3 月仍领先 |
| V5 `v5_spread` | 股债利差单指标 | 同上 | ❌ 横截面 ≡ V3（0 月差异），时间维度从不触发 |
| V6 `v6_ratio` | 股债收益比单指标 | 同上 | ❌ 同 V5，且低利率下更钝 |
| V7 `v7_combo` | 8 个组合候选优选 | 同上 | ❌ 组合全部落在 0.87–1.05，**没跑赢纯 RSI** |
| V8 `v8_rsi12` | RSI12 参数孪生（12 日 + 80/50，与 V4 同池同横截面） | 同上 | ❌ Calmar **0.98** vs V4 1.44；差距来自**窗口**（12→13 日跳 +0.42），清仓线 70–90 几乎不动 |
| **V9 `v9_temp5`** | **五因子估值温度**（外部体系：利差 35/PE 20/PB 16/乖离 15/位置 14，PB=PE×ROE 合成） | 2020-02~2026-09 | ⚠ **只作体检表**：基准 10 只等权 Calmar 1.03；横截面 top2 0.72（选品为负）、时间分位减仓 1.03（无增量）、top2+时间 1.07 但年化让渡 1.9pp。**另发现 PB 分位 ≡ PE 分位**（合成口径下「五因子」实为 PE 36%），实测差 0.000000 |
| **V10 `v10_resonance`** | **三重共振状态机**（回撤≥10% × 破年线/三年线 × 股息率≥4.5%；收复前高/满250日/止损退出；单仓≤30%、分三批） | 2008-01~2026-10（首笔建仓 2014-05） | ⚠ **回撤保护有效、收益不稳定**：`dy≥4.5%` 共振 8 次、平仓 5 笔全正、平均 +17.2%；满仓版 Calmar 0.29 vs 买入持有 0.05，但换成「首笔建仓日起算」年化 6.63% vs 11.71%。**「满 250 日卖出」把平均每笔从 +35.2% 砍到 +17.2%**，止损在样本内 0 次触发；30% 上限下平均仓位仅 6%（机会资金，不是主仓） |
| **V11 `v11_gate`** | **温度闸门**（V9 温度只改 V4 的档位深度：冷 → 减半回满仓、热 → 满仓压减半；横截面与清仓线不变） | 2020-01~2026-10（82 月，与 V4 同池同窗） | ❌ **不接**：冷闸 40 全样本 Calmar 1.44→1.54，但剔除 3 月后 9.2%（V4 同口径 13.1%）；减半档内温度对下月收益 t=−0.57；热闸每条线都更差（1.34–1.37）。V9 否掉「信号/选品」，V11 否掉「闸门」 |

> **V9 的定位（2026-10-28 新增）：体检表，不是第九个择时器。** 它把外部《红利族基金估值温度》
> 体系（五因子 35/20/16/15/14、PB=PE×ROE 合成）原样落到 10 只池上，回测显示横截面选品为负贡献
> （top2 Calmar 0.72 vs 基准 1.03）、时间维度分位减仓无增量（1.03 vs 1.03，且阈值越严越差）。
> 它真正的产出是两条口径结论：①**PB 分位 ≡ PE 分位**（常数 ROE ⇒ 五因子实为 PE 36%）；
> ②**绝对档位不能当跨期阈值**（65/75 几乎从不触发）。详见 `v9_temp5/RULES.md`。
>
> **V10 的定位（2026-10-29 新增）：唯一一条「有进有出」的完整规则，但它不是主仓。**
> 它是**状态机**（买点三条件共振 → 持有 → 收复前高/满 250 日/止损 退出），不是打分也不是月度重排 ——
> 所以与 V0–V9 不同构，`_compare_all.py` 不并入它（V10 的口径是「单标的全收益 + 30% 上限」，
> 与组合等权口径不可直接排名）。三条实测结论：①**回撤保护有效**（满仓版 −15.0% vs 买入持有 −71.7%）、
> ②**收益不稳定**（换成首笔建仓日起算，年化 6.63% vs 11.71%）、③**「满 250 日」卖点是最贵的条款**
> （平均每笔 +35.2% → +17.2%）。30% 上限下平均仓位只有 6%，正确定位是**已有底仓之上的机会资金**。
> 详见 `v10_resonance/RULES.md`。
>
> **V11 的定位（2026-11-19 新增）：温度「闸门」也不行，所以不接。**
> V9 已经否掉了温度的两种用法（横截面选品、分位/绝对档减仓）；V11 试第三种 ——
> 只让它改 V4 的档位深度（冷 → 半仓回满、热 → 满仓压半），方向与清仓线都不动。
> 结果：冷闸的 +0.8pp 是「多拿仓位 + 挑中 2020/2024 两段」的合成品，剔除 3 个月即转负、
> 置换检验只到 85 分位；热闸在 55–70 每个阈值上都是负贡献。**温度在本样本里已经没有可落地的仓位形态。**
> 与 `research/v4_v9_combo/` 互补：那份试的四种结合都只会让仓位更保守或不变，V11 补的是「允许更激进」的形态。
> 详见 `v11_gate/RULES.md`。
>
> **最终优选：V4（RSI14），不是组合、也不是 12 日口径。** 原因是估值类三项在 2020–2026 已失效
> （利率单边下行把分位顶死），掺进组合只是稀释有效信号；而 12 日窗口的 RSI12 明显更差。
> 详见 `v7_combo/backtest/_v7_report.md` 与 `v8_rsi12/backtest/_v8_report.md`。
> 代价：V4 平均仓位仅 72%，2020/2021/2024 三年落后基准，赢的是回撤而非收益。
>
> ⚠ **V8 带来的新认知（2026-10-26）：V4 的 Calmar 对「窗口」敏感、对「清仓线」不敏感。**
> 窗口 10/11/12/13/14/16 日 → 主方案 Calmar 0.96/0.93/0.98/**1.40/1.40**/1.34；
> 而 12 日窗口内清仓线 70→90 只从 1.02 动到 0.94。也就是说 V4 的 1.44 里有「14 日恰好躲过
> 某几次下跌」的成分（13 日同样 1.40，属平台而非孤立最优点，但 12 日及以下确实更差）。
> 引用 V4 的 1.44 时应同时给出这个平台区间，不要当成「14 日最优」的证据。
>
> **全版本横向对比**见 `backtest/_compare_all_report.md`（`_compare_all.py` 生成）：
> **§一 是 V0–V8 全景** —— 把 V0 拉到 V3–V7 的窗口（2020-01~2026-10、82 月、基金累计净值、
> 单边 0.03%）重算，池取 7 只 / 10 只 / V4-V8 的 5 只三种，14 行之间只差「信号」与「池大小」；
> 可直接排名。V0 的原生口径（2016-09 起、10 只池）与 V1/V2 放在 §三，**不进排名**。
> 该报告还量化了口径差 —— 同一段窗口里「价格指数 → 全收益」就差 5pp/年，
> 比 A 组内部策略的最大差距（3.3pp）还大。
>
> 全景要点（细节见报告 §一/§五）：V4 RSI14 Calmar **1.44** 第一；V0 打分轮动 7 只池
> **0.88**（同池等权 0.91）、10 只池 **0.65**（等权 0.92）—— **扩池到异质标的（标普/港股通）
> 后业绩分判别力明显下降**，业绩分只在同类标的间可比。
>
> **2026-10-26 目录改名**：`spread_v1` → `v1_spread`、`temp_v2` → `v2_temp`，
> 与 `v0_rank`/`v3_yield`…`v7_combo` 同构（`vN_<信号>`），产物文件名（`_v1_*` / `_v2_*`）不变。

共享原始数据（属**数据类**，留在 `data/caches/bt/`）：
`bond10y_m.csv`（10Y 中债**月频**，本策略读它算股债收益比）·
`bond10y_d.csv`（10Y 中债**日频**，2026-10-28 由 `v9_temp5/data.py` 首次生产，供需要日频的场合复用）。

### 5.1 单标的横向研究（2026-11-19）

`research/best_by_fund/` 与 `research/beat_best/` 把 vol_legs 的两个课题搬到红利：
**「腿」= 10 只基金**（不是版本），因为红利的版本大多是组合规则（横截面 top2 × 板块时间倍率），
单标的层面每个版本都能落成一条规则。共用引擎 `research/_leg_engine.py`
（累计净值 · 月末信号次月生效 · 单边 0.03% · 空仓不计息，与 `_single_signal.simulate` 同尺）。

四条结论（细节见两份报告）：

1. **RSI 是唯一在整池上都站得住的规则** —— 10 只里 9 只的 ★1 是 V4/V8；只有 `018388`
   （港股通）的 ★1 是买入持有。**估值三兄弟（股息率/利差/收益比）在 28 行里 26 行等同不做**
   （平均仓位 ≥90%、调仓 ≤4 次），与「利率单边下行把分位顶死」是同一件事。
2. **★1 是 RSI ≠ 该标的适合择时** —— `005125`/`007467`/`007760`/`561580` 的 ★1 也是 RSI，
   但年化仍不高于买入持有；「该不该择时」只有 `universe.py` 的双窗口 ΔCalmar 在回答。
3. **组合层比单标的层更重要**：把每只标的的 ★1 拼成等权组合（共同窗口 2023-11~2026-10），
   夏普 0.85 **低于**现行 V4 的 0.97 —— 单标的最优丢掉了横截面「哪只最便宜」这一层信息。
4. **超越搜索只找到 5 只，且只有 3 只稳**：把 RSI 三档拆成五档（`research/v4_levels.py` 的
   「五档 B」，清仓线仍 70）在 `007467`/`007760`/`561580` 上过★（邻域 2/3~3/3）；
   `016441` 的「RSI 3 月均值」与 `018388` 的「年线闸门」邻域只有 1/3，按判据算噪声。
   加方向层（年线/金叉/动量）在 30 行里只有 1 行赢，「σ 上限 / 常驻底仓」在红利上也不灵
   （与 vol_legs 在科创50 的结论**相反**：红利 σ 高位往往就是反弹初期）。
   「RSI14 与 RSI12 各 50%」的集成（C10）也无增量：两者只有 **~6% 的月份仓位不同**
   （同族参数孪生），平均只能把仓位拉回中间，而基线已是两者中较好的那个。

> 这两份报告是**研究产物，不进每日流程**（AGENTS §9）：每日动作仍由 `v4_rsi/daily.py` 出。

## 6. 运行

```powershell
python strategies/dividend/v4_rsi/daily.py --refresh      # ★ 每日操作(现行): V4 RSI14 择时信号
python strategies/dividend/v9_temp5/daily.py --refresh    # ★ 每日操作(现行): V9 五因子温度读数(另跑 charts.py + dashboard.py)
python strategies/dividend/v4_rsi/backtest.py             # V4 回测(5 只池) + 阈值敏感性
python strategies/dividend/v4_rsi/chart.py                # V4 逐标的累计净值+RSI图(近一年, 5 只)
python strategies/dividend/v4_rsi/chart.py --ops          # V4 五只标的的操作标注总图 → daily/_v4_ops_all.png
python strategies/dividend/v4_rsi/dashboard.py            # V4 卡片式看板(内嵌上图) → daily/_v4_dashboard.html
python strategies/dividend/v4_rsi/universe.py             # 池筛选: 10 只红利标的的择时适配度
python strategies/dividend/v8_rsi12/backtest.py           # V8 对照(12 日 + 80/20): 参数族 + 窗口网格
python strategies/dividend/v8_rsi12/daily.py              # V8 今日信号(手动对照, 不进每日流程)
python strategies/dividend/v9_temp5/data.py               # V9 数据探针(中证日频/10Y 国债/新浪代理)
python strategies/dividend/v9_temp5/backtest.py           # V9 五因子温度回测 → backtest/_v9_report.md
python strategies/dividend/v9_temp5/daily.py              # V9 今日温度读数 + 额度清单
python strategies/dividend/v9_temp5/charts.py             # V9 逐标的近一年净值+温度小图 → daily/charts/*.png
python strategies/dividend/v9_temp5/dashboard.py          # V9 HTML 看板（内嵌小图） → daily/_v9_temp.html
python strategies/dividend/v10_resonance/data.py          # V10 数据探针(价格+全收益指数, 含官方股息率校验)
python strategies/dividend/v10_resonance/backtest.py      # V10 三重共振回测 → backtest/_v10_report.md
python strategies/dividend/v10_resonance/daily.py         # V10 今日状态机读数(三条买点/三条卖线)
python strategies/dividend/v10_resonance/chart.py         # V10 净值+股息率双线图(标注每个操作点) → daily/_v10_000922_chart.png
python strategies/dividend/v11_gate/_temp_board.py        # V11 板块温度(6只/4只中位) → data/_board_temp.csv
python strategies/dividend/v11_gate/backtest.py           # V11 闸门消融+网格+三把刀 → backtest/_v11_report.md
python strategies/dividend/v11_gate/daily.py              # V11 今日读数(闸门状态, 不出仓位建议) → daily/_v11_signal.md
python strategies/dividend/v12_pe_gate/backtest.py        # V12 PE 分位闸门 × V4 RSI14（结论：不接）→ backtest/_v12_report.md
python strategies/dividend/v16_eq_v15_v14_v4/daily.py        # V16 板块4 总览卡口径信号（手动，未上板）→ daily/_v16_signal.{md,json}
python strategies/dividend/v16_eq_v15_v14_v4/backtest.py     # V16 历史月度回测（手动，未上板）→ backtest/_v16_backtest.{md,json}
python strategies/dividend/v16_eq_v15_v14_v4/chart.py        # V16 vs 恒持/V4/V15/V14 净值+回撤对比图 → backtest/_v16_compare.png
python strategies/dividend/v14_combo/research/02_single_factor_opt/_single_factor_opt.py  # 单因子三层优化 + 八因子对比 → research/02_single_factor_opt/_single_factor_opt.md
python strategies/dividend/v0_rank/rank.py --refresh      # V0 打分排序 + 推荐操作(已退出每日流程)
python strategies/dividend/v0_rank/backtest_rank.py       # V0 打分窗权 walk-forward 调优回测
python strategies/dividend/pool_rule_v1.py                # v1.0 利差读数卡（不替换 V0）
python strategies/dividend/v1_pe/backtest.py        # V1 PE 单因子温度回测
python strategies/dividend/v1_pe/daily.py           # V1 PE 单因子今日读数
python strategies/dividend/v2_dev250/backtest.py        # V2 三样本回测（dev250 单因子温度，§11 判定）→ backtest/_v2_report.md
python strategies/dividend/v2_dev250/daily.py           # V2 今日读数与档位操作 → daily/_v2_signal.{md,json}
python strategies/dividend/v3_yield/backtest.py  # V3 股息率
python strategies/dividend/v4_rsi/backtest.py    # V4 RSI14（当前最优）
python strategies/dividend/v4_rsi/daily.py       # V4 今日信号：档位 + 持仓 + 下个决策点
python strategies/dividend/v5_spread/backtest.py # V5 股债利差
python strategies/dividend/v6_ratio/backtest.py  # V6 股债收益比
python strategies/dividend/v7_combo/search.py    # V7 组合优选 + 横向对比总表
python strategies/dividend/v0_rank/research/backtest_dims/backtest_dims.py   # 专项：5 个价值分的边际（V0 指标重要度）
python strategies/dividend/research/backtest_rsi14.py  # 专项：单标的 RSI14 择时（结论已被 V4 覆盖）
python strategies/dividend/research/_leg_engine.py     # 引擎自检：打印 10 只标的的候选与可用窗口
python strategies/dividend/research/best_by_fund/_best_by_fund.py  # 每只标的前三名（先跑这个）
python strategies/dividend/research/beat_best/_beat_best.py        # 超越搜索（读上一步的 jsonl 当基线）
python strategies/dividend/v9_temp5/research/temp_weight/_temp_weight.py  # 温度档位配权（满仓、按档位分权重）
python strategies/dividend/research/v4_v9_combo/_v4_v9_combo.py    # V4×V9 结合（四种结合方式同尺对照）
python strategies/dividend/research/weight_opt/_weight_opt.py      # 10 只权重分配研究（静态上限/滚动样本外/信号倾斜 + 下月建议权重）
python strategies/dividend/v4_rsi/research/core_satellite/_core_satellite.py  # V4 核心-卫星（持有组固定底仓 + 择时组再分配；结论：不采纳）
python strategies/dividend/_compare_all.py       # V0–V10 总对比（§一 V0–V8 全景 + §三 原生口径含 V9/V10）
powershell -ExecutionPolicy Bypass -File run_daily_dividend.ps1
# 或走 pipeline:
python pipeline/run_flow.py daily --strategy dividend
```

## 7. 口径与已知边界

V0 打分的口径与已知边界（PE 分位 / RSI14 / 业绩分 / 月度再平衡 / 打分层定位）见
[`v0_rank/README.md` §5](v0_rank/README.md#5-口径与已知边界)。

## 8. 操作规则 v1.0 读数卡（与打分并行，未替换）

`pool_rule_v1.py` 按外部规则《红利池操作规则 v1.0》实现「利差读数」，**不自动下单、不替换 V0（`v0_rank/rank.py`）**：

- 核心：`利差 = 税后股息率 − 锚国债`；A 股锚 10Y 中债（`data/caches/bt/bond10y_m.csv`），
  港股/QDII 锚 10Y 美债（**无源 → 该标的挂起、不给信号**）
- 决策：分位 ≥70% 买入区 / 30–70% 持有 / <20% 或税后股息率 <3% 卖出；
  保险丝 = 红利(000922) − 全A(000300 近似) 40 日超额 >+10% → 仓位减半
- 仓位带（**相对总资产**）：≥70% → 30% / 40–70% → 20% / 20–40% → 10% / <20% → 0%
- 口径：`008163` 的穿透明细股息率**单列、不参与分位与仓位判定**；分位窗口 <7 年的标的
  只作参考、**不驱动仓位带**

**数据来源**：

- 股息率月度历史：`yield_hist.py` 用**全收益指数 − 价格指数**的 250 日滚动差反推（真实实现股息率，
  无需派息率假设）。`000922` / `H30269` 有全收益版本；其余 4 只无 → 用中证红利的变化率**代理**（标 †）；
  港股分红节奏不同，不做代理。产物 `data/valuation/_div_yield_m.csv`（数据类）。
- 10Y 美债：FRED `DGS10` 月末（`data/caches/bt/ust10y_m.csv`），美国财政部 CSV 为备用源。
  港股按美元锚给出**当前利差**，但缺港股股息率历史 → 分位仍不可用。

**已知近似（报告逐项标 ⚠）**：可持续系数因缺派息率/FCF 统一取 1.0；
规模/成交/溢价/跟踪误差无源 → 硬过滤未执行。

> 现状（2026-10-23）：`007467` 利差分位 83%（真实序列）触发满配带，但全池「PE ÷ 全A」分位中位数
> **87%** —— 利差宽主要由 10Y 中债 1.68% 的历史低位驱动，与「红利自身便宜」不是一回事；
> 读数卡会显式给出这项交叉验证结论。

> 免责声明：公开数据回填的口径估算，仅供研究参考，不构成投资建议；市场有风险，投资需谨慎。
