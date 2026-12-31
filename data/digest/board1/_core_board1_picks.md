# 板块1 · 永久组合策略来源

> 用户 2026-12-21 指定：**板块2 的标的（六条波动腿）在板块1 一律以板块2 主策略为准**。
> 本表是板块1「总策略」卡的策略来源，由 `pipeline/daily_digest.py::parse_permanent` 读取。

## 维护规则

- 每行的「策略来源」决定板块1 该标的读哪支仓位：
  - `板块2主策略`：读 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md` 该腿主策略的今日执行仓位（名称与仓位都跟随 board2，改 board2 主策略后本表自动跟上）。适用于 ndx / spx / gold / a500 / kc / hs300 六条波动腿。
  - 其它：`v7_risk_budget`（债腿，整体满仓、内部 ERC）、`v4_rsi`（红利低波，月度信号）、`现金腿`（恒满仓）。
- **基准%（第 3 列）是人工维护的可读镜像**，权威值来自 `strategies/permanent/daily/_permanent_signal.json::base`（= `rule.RAW` 快照）；两者不一致时以 signal 为准，生成器会提示。
- 标的 / leg / 策略来源 / 备注 四列人工维护；「AUTO-DATA」区块由生成器刷新，勿手改。
- 改本表后重跑 `python strategies/permanent/research/_board1_positions.py` 刷新目录 JSON，再重跑 `python pipeline/daily_digest.py` 与 `python pipeline/intraday_preview.py` 生效。

## 指定清单

| 标的 | leg | 基准% | 策略来源 | 备注 |
|---|---|---|---|---|
| 短中长期国债 | bond | 30 | v7_risk_budget | 按 V7 实际持仓拆（003376/002864/000032/470058） |
| 红利低波 | divlv | 20 | v4_rsi | 月度信号，按 V4 当日 positions 权重拆 |
| 纳指100 | ndx | 10 | 板块2主策略 | 跟随 board2 主策略 |
| 标普500 | spx | 10 | 板块2主策略 | 跟随 board2 主策略 |
| 黄金 | gold | 10 | 板块2主策略 | 跟随 board2 主策略 |
| 货币基金 | cash | 10 | 现金腿 | 余额宝 + 存单AAA 各半 |
| 中证A500 | a500 | 2.5 | 板块2主策略 | 跟随 board2 主策略 |
| 科创50 | kc | 5 | 板块2主策略 | 跟随 board2 主策略（board2 leg = kc50） |
| 沪深300 | hs300 | 2.5 | 板块2主策略 | 跟随 board2 主策略 |

<!-- AUTO-DATA:BEGIN 由 _board1_positions.py 生成，勿手改 -->
> 自动生成 2026-12-31 · 行情截止 2026-12-30 · 六条波动腿跟随 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md` 主策略 · 仓位取自 `strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json`。

## 已解析仓位（各腿基准% × 主策略仓位）

| 标的 | leg | 基准% | 策略来源 | 今日仓位 | 信号日 | 总占比 |
|---|---|---|---|---:|---|---:|
| 短中长期国债 | bond | 30% | v7_risk_budget | 100% | 2026-12-29 | 30% |
| 红利低波 | divlv | 20% | v4_rsi | 100% | 2026-12-29 | 20% |
| 纳指100 | ndx | 10% | 板块2主策略 | 0% | 2026-12-30 | 0% |
| 标普500 | spx | 10% | 板块2主策略 | 38.1% | 2026-12-30 | 3.81% |
| 黄金 | gold | 10% | 板块2主策略 | 14.88% | 2026-12-30 | 1.49% |
| 货币基金 | cash | 10% | 现金腿 | 100% | — | 10% |
| 中证A500 | a500 | 2.5% | 板块2主策略 | 50% | 2026-12-30 | 1.25% |
| 科创50 | kc | 5% | 板块2主策略 | 0% | 2026-12-30 | 0% |
| 沪深300 | hs300 | 2.5% | 板块2主策略 | 50% | 2026-12-30 | 1.25% |

<!-- AUTO-DATA:END -->
