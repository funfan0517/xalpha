# v18 · 科创50 单腿策略：E2(V12+V3)×TV15 波动上限

> **★ 双闸门超越项（2026-12-10 重跑改用 TV15）**。规则与数字来源：
> [`research/leg_rank/_leg_rank.md`](../research/leg_rank/_leg_rank.md) §7 落地汇总。
> 同尺夏普 0.86 → **1.06**、后段 1.67 → **1.83**，年化 +13.64% → **+8.55%**，回撤 −15.15% → **−5.71%**。
> 成分 = **(V12 八态趋势许可 + V3 MACD+BOLL)/2**（前三 V12/V3/V2 的前二），再乘波动上限 TV15%；样本仅 5.7 年。
>
> **2026-11-26 更新**：候选池加入 TV15 / TV10 后，**TV10 在两个窗口都优于 TV20**
> （全历史 0.97 / 后段 1.89 / 回撤 −4.41%；近五年 1.12 / 后段 1.55），研究最优已变成 `E2×TV10`。
> **用户同日决定：V18 保持 TV20 不动**（本次只调黄金 v20 与 5 年仓位卡），
> 所以本目录 `engine.PARAMS["TV"]=0.20` 不变，与 v20 的 TV15 是两条腿各自的独立选择。
> 若日后要迁移，只需改 `engine.PARAMS["TV"]` 与 `LABEL`/`RULE_TXT`，然后重跑本目录全链。

## 规则

(V2 + V12 等权融合) × 波动上限 TV20%（研究同款 cap 层）。t 日收盘出决策，**t+1 收盘成交**；空仓按货基 1.40% 计息。
逐日权重来自各变种**原生引擎**，经 `strategies/vol_legs/_top3_bridge.py` 隔离加载，不重写规则。
成本为**研究同尺口径**：单边 10bp（不是该腿原生费率），故绝对数与 `best_by_leg.md` 不可直接对账。
回测先在全样本上算信号、再截预热窗（状态层不会在窗口起点被重置），故数字与研究报告
「先截窗再算信号」略有差异；**相对结论与超越关系不变**。

## 文件

```
v18_kc50_e2tv15/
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
python strategies/vol_legs/v18_kc50_e2tv15/backtest.py
python strategies/vol_legs/v18_kc50_e2tv15/daily/_daily_scan.py
python strategies/vol_legs/v18_kc50_e2tv15/research/_plot_leg.py
python strategies/vol_legs/v18_kc50_e2tv15/research/_plot_leg.py --years 3
```

机械规则输出，非投资建议。
