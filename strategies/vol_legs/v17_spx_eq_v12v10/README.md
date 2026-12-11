# v17 · 标普500 单腿策略：EQ_V12_V10 等权（V12 八态趋势 + V10 波动层）

> **用户指定采用（2026-12-11）**。规则与数字来源：
> [`research/leg_rank/_leg_rank.md`](../research/leg_rank/_leg_rank.md) §7 落地汇总。
> 2026-12-11 用户要求把标普500 的采用项从 `EQ13`（V12+V9）改为 **`EQ_V12_V10`（V12+V10）**。
> 该组合在**全历史 / 5y / 3y 三个窗口都未过双闸门**：全历史同尺净夏普 **0.59**、后段 **0.71**，
> 而 ★1 `V12` 是 **0.64 / 0.76**；年化 +6.86%、回撤 −19.13%。
> **这是用户指定项，不代表研究结论更优** —— 看板与产物必须保留「用户指定」标注。
> 成分 = **V12 八态趋势许可 + V10 波动层**，各 1/2；执行层 10pp 幅度阈值。
> 目录名 `v17_spx_eq_v12v9` → `v17_spx_eq_v12v10`。

## 规则

V12 八态趋势 → 带内仓位许可上限（原生 `engine.backtest_leg` 的逐日权重，v12.1 生效口径：
`rule.CAP` + 沪深300/科创50 的 `CAP_OPT` 与 σ 覆盖；标普500 走规格 `CAP`）。
V10 波动层 → `ER20/10 + 5 日死区` 的波动目标仓位（原生 `state_daily`，T+2 语义先换算成决策序列）。
两者逐日决策仓位**等权 1/2**，再过执行层 10pp 幅度阈值。

t 日收盘出决策，**t+1 收盘成交**；空仓按货基 1.40% 计息。

逐日权重来自 V12 / V10 **原生引擎**，经 `strategies/vol_legs/_top3_bridge.py` 隔离加载，不重写规则。
研究与看板的同尺口径为 **7 日锁仓 + 10pp 阈值**；本策略的回测入口沿用 `_top3_bridge.run` 的
单边 10bp 记账（历史产物，执行层未在本次改动中重做），因此回测绝对数与
`research/leg_rank/_leg_rank.md` 的净夏普不可直接对账。

标普500 的「最优」对费率与窗口都极敏感：全历史 ★1 V12 0.64，5y ★1 V12 0.64，3y ★1 V12 1.14；
`EQ_V12_V10` 只在 3y 接近（1.08），全历史 / 5y 均低于 ★1。**不要把它当成比 V12 更优的信号**。

## 文件

```
v17_spx_eq_v12v10/
├── engine.py            # LEG / weight() / run() / perf()
├── backtest.py          # 回测入口 -> backtest/_<v>_bt.{md,jsonl}
├── backtest/
├── daily/_daily_scan.py # 每日操作 -> daily/_<v>_daily.{md,json}
├── daily/
├── research/_plot_leg.py# 图 -> research/_<v>___leg__.png / _<v>___leg___3y.png
├── research/
└── README.md
```

## 运行

```powershell
python strategies/vol_legs/v17_spx_eq_v12v10/backtest.py
python strategies/vol_legs/v17_spx_eq_v12v10/daily/_daily_scan.py
python strategies/vol_legs/v17_spx_eq_v12v10/research/_plot_leg.py
python strategies/vol_legs/v17_spx_eq_v12v10/research/_plot_leg.py --years 3
```

机械规则输出，非投资建议。
