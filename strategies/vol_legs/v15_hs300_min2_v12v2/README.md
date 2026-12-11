# v15 · 沪深300 单腿策略：MIN2 双确认（V2∩V12）

> **★ 研究超越项**。规则与数字来源：
> [`research/beat_best/_beat_best_top3.md`](../research/beat_best/_beat_best_top3.md)（2026-12-09 重跑）。
> 同尺：基线 V12 0.83 → MIN2 **0.93**（后段 0.19 → **0.35**）、回撤 −16.12% → **−9.81%**，
> 调仓 39.0 → **15.6** 次/年（含执行层 10pp 阈值），PASS 双闸门。
> ⚠ 同日 `E3 前三等权(V3+V2+V12)` 同尺 **0.94**（后段 0.26、回撤 −14.17%、调仓 33.5）略高于
> MIN2 的 0.93（差 0.01，舍入级）；**暂不换**（换 = 改目录名 + 改看板/调度），
> 要换请先看 `_beat_best_top3.md` §落地汇总。

## 规则

min(V2 BOLL 突破仓位, V12 八态趋势许可上限)——两条都认可才持仓。t 日收盘出决策，**t+1 收盘成交**；空仓按货基 1.40% 计息。
逐日权重来自各变种**原生引擎**，经 `strategies/vol_legs/_top3_bridge.py` 隔离加载，不重写规则。
成本为**研究同尺口径**：单边 10bp（不是该腿原生费率），故绝对数与 `best_by_leg.md` 不可直接对账。
回测先在全样本上算信号、再截预热窗（状态层不会在窗口起点被重置），故数字与研究报告
「先截窗再算信号」略有差异；**相对结论与超越关系不变**。

## 文件

```
v15_hs300_min2_v12v2/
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
python strategies/vol_legs/v15_hs300_min2_v12v2/backtest.py
python strategies/vol_legs/v15_hs300_min2_v12v2/daily/_daily_scan.py
python strategies/vol_legs/v15_hs300_min2_v12v2/research/_plot_leg.py
python strategies/vol_legs/v15_hs300_min2_v12v2/research/_plot_leg.py --years 3
```

机械规则输出，非投资建议。
