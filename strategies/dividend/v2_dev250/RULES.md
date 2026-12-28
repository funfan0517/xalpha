# V2 · 年线乖离（dev250）单因子温度策略

> 参数权威源是 `rule.py`，本文件是文字版与回测结论。**研究产物，不进每日操作报告 / 调度**（AGENTS.md §9）。
> 一句话：把 `v14_combo` 六个单因子积木中的 **年线乖离（dev250）单因子**独立成策略，
> 按 v14 静态生产口径（`T20` 换算公式 + `aggr_deep` 温度仓位表，36 月窗），在 3 个样本上检验其有效性。
> 本目录为 2026-12-28 按用户指令重写（旧 V4 口径的 v2 产物与脚本已删除），恢复为 v14 dev250 单因子包结构。

## 一、它与 V14 单因子的关系

- **完全复用 v14_combo 自包含数据、因子校准与回测引擎**：`v14_combo/_data.py`、`_factors.py`、`_engine.py`；
  数据层缓存 `v14_combo/data/`，不复制缓存、不重定义刻度。
- **口径与 v14 `rule.py` 静态生产口径 dev250 逐项对齐**：`FACTOR = "dev250"`、
  `CALIB = rule.BEST_CALIB["dev250"] = "T20"`、`POS_MULT = rule.POS_MULT_BY_FACTOR["dev250"] = TABLES["aggr_deep"]`、
  `PCT_WIN / PCT_MIN_N = 36 / 24`；`factor.py` 加载时对仓位表与校准口径做 fail-fast 校验。
  温度读数与 v14 生产锚定 `dev250`（`v14_combo/research/04_combo_opt/` 的 `P_dev250`）同源、逐位一致。
- **标的池**：`v14_combo` 的 7 只红利指数（`000922 / H30269 / 930955 / 000824 / 000825 / 931468 / 930914`，
  对应 7 只基金），**不是** 10 只基金净值池。
- **不切换生产参数**：本策略只做单因子研究比较，不改 v14 生产执行信号（AGENTS.md §9 / §11）。

## 二、因子与规则

| 因子 | 维度 | 代码名 | 原始值 | 方向（越高越热） | 校准温度 |
|---|---|---|---|---|---|
| 年线乖离 | 价格 / 技术位置 | `dev250` | `close / MA250 − 1`（日频滚动、满 250 根才给值） | +1 | `T20` 换算公式 |

```
T = calibrate_by(dev250, sign=+1, calib="T20", win=36, min_n=24)
    # 自身历史 20/40/60/80 分位锚点 → 统一刻度 20/40/60/80（36 月滚动窗、最少 24 月）
目标权重 = POS_MULT(T) / N
    # aggr_deep：≥85→0.00 / 75–85→0.15 / 65–75→0.35 / <65→1.00；剩余现金
```

月末再平衡、单边 0.10%、现金 1.5%/年；Sharpe = (年化 − 1.5%)/年化波动，Δ 相对各样本等权恒持基准。
有效性按 AGENTS.md §11 路径 A / 路径 B 判定，两条路径均要求平均仓位 ≥20%。

## 三、结论（36 月窗 + `T20` + `aggr_deep`）

| 样本 | 共同月区间 | 月数 | 年化超额 | 回撤改善 | ΔSharpe | §11 路径 |
|---|---|---|---:|---:|---:|---|
| A股4指数（合成收益） | 2016-12 ~ 2026-11 | 119 | +3.36pp | +4.00pp | +0.312 | A |
| 含港股5指数（合成收益） | 2018-10 ~ 2026-11 | 97 | +3.06pp | +1.43pp | +0.291 | A |
| 7只基金净值 | 2023-09 ~ 2026-11 | 38 | +2.30pp | +1.45pp | +0.247 | A |

三样本平均：年化超额 **+2.91pp**、回撤改善 **+2.29pp**、平均 ΔSharpe **+0.284**、§11 **3/3（A/A/A）**。

判读：年线乖离在 v14 静态生产口径（36 月窗 + `T20` + `aggr_deep`）下 **3/3 样本通过 §11**，
偏「收益增强型」（平均年化超额 +2.9pp，回撤同步改善 +2.3pp）；平均仓位 71%–78%。
本策略口径对应 `v14_combo/rule.py` 静态 `dev250`（`P_dev250`）；第 2 步逐因子选型另给出
`W60/TPCT/uniform5` 研究口径（见 `v14_combo/research/02_per_factor_table/_per_factor_table.md`），
两者均不构成切换生产执行信号或上板的授权（AGENTS.md §9）。
（详见 `backtest/_v2_report.md`。）

## 四、已知边界

- 年线乖离测的是**价格位置**（离年线多远），与 RSI（速度）相关但不等价；`dev250` 在强单边趋势中会钝化。
- 温度是纪律表，不是择时信号；单批 ≤ 计划总资金 15%，单轮最多 6 批；用 3–5 年闲钱，不设止损。
- 7 只指数中 `930914`（港股通高股息）按 v14 口径仅计价格收益，`dy` 为派息率反推；样本含港股腿。
- 第 2 步 `02_per_factor_table` 的 dev250 研究最优三件套为 `W60/TPCT/uniform5`（+1.49pp / ΔSharpe +0.306 / 3/3 A+B/A/A），
  与 `rule.py` 静态 `T20/aggr_deep` 存在差异；按 §9 / §11 不自动替换生产参数，本策略冻结静态口径。

## 五、文件与运行

```
strategies/dividend/v2_dev250/
  rule.py        参数权威源（dev250 因子、T20 校准、BANDS/POS_MULT=aggr_deep、回测口径、路径）
  factor.py      单因子温度计算（import v14_combo._factors 复用内化模块，带口径 fail-fast 校验）
  backtest.py    三样本回测 + §11 判定 → backtest/_v2_report.md · _v2_results.json
  daily.py       今日温度与档位操作 → daily/_v2_signal.md · _v2_signal.json
  RULES.md       本文件
```

```powershell
python strategies/dividend/v2_dev250/backtest.py   # 三样本回测
python strategies/dividend/v2_dev250/daily.py      # 今日读数（--refresh 先抓最新数据）
```
