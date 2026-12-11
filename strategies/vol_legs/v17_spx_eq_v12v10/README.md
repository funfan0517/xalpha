# v17 · 标普500 单腿策略：EQ13 一三名等权（V12 + V9）

> **用户指定采用（2026-12-10）**。规则与数字来源：
> [`research/leg_rank/_leg_rank.md`](../research/leg_rank/_leg_rank.md) §7 落地汇总。
> 同尺夏普 0.64 → **0.60**、后段 0.76 → **0.71**，年化 +6.12% → **+7.06%**，回撤 −12.07% → **−18.77%**。
> **这是负增益项**：夏普低于 ★1 本身（0.64），更低于双闸门解 `MIN2`（0.68 / 后段 0.85 / 回撤 −8.46%）。
> 用户 2026-12-10 明确要求「标普500 加一行 (V12 八态趋势 + V9 波动率目标) 等权融合并采用为最优」，故照用。
> 成分 = **V12 八态趋势许可 + V9 波动率目标**，各 1/2；执行层 10pp 阈值 + 7 日锁仓。
>
> 2026-11-19 前本策略是「MAX2 任一在场（max(V12, V13)）」的 ★超越项。V12 把 `慢跌` 改到 0% 后，
> 它自己在标普500 上从 0.59 升到 ★1，MAX2 相对它不再有增量，故**退化为单一 V12**
> （目录名 `v17_spx_max2` → `v17_spx_v12`）。

## 规则

V12 八态趋势 → 带内仓位许可上限（原生 `engine.backtest_leg` 的逐日权重，v12.1 生效口径：
`rule.CAP` + 沪深300/科创50 的 `CAP_OPT` 与 σ 覆盖；标普500 走规格 `CAP`）。
t 日收盘出决策，**t+1 收盘成交**；空仓按货基 1.40% 计息。

逐日权重来自 V12 **原生引擎**，经 `strategies/vol_legs/_top3_bridge.py` 隔离加载，不重写规则。
成本为**研究同尺口径**：单边 10bp（不是该腿原生费率），故绝对数与 `best_by_leg.md` 不可直接对账。
标普500 的「最优」对费率极敏感（`best_by_leg.md` §3-②）—— 同尺 10bp 下 V12 0.59、
V13 0.59、V9 0.56 三支的差距在噪声内，**不要当成 V12 明显胜出**。

## 文件

```
v17_spx_v12/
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
python strategies/vol_legs/v17_spx_v12/backtest.py
python strategies/vol_legs/v17_spx_v12/daily/_daily_scan.py
python strategies/vol_legs/v17_spx_v12/research/_plot_leg.py
python strategies/vol_legs/v17_spx_v12/research/_plot_leg.py --years 3
```

机械规则输出，非投资建议。
