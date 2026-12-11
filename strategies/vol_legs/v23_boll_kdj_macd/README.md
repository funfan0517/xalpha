# V23 · BOLL + KDJ + MACD「黄金三角」（2026-12-11 从 tech_indicators/v4 复制）

按用户要求把 `strategies/tech_indicators/v4_boll_kdj_macd/` 复制到本家族成为 **v23**，并把标的池从
「`data/_universe.md` 前四类 54 只场内 ETF」换成 **vol_legs 七腿真实指数**（标的表见上级
[`README.md`](../README.md) §2.1，池 = `rule.LEG_ORDER`）。**规则本体与参数一字未改**；
只改数据层与家族口径。

> ⚠ **未上板**：按 2026-11-19 用户规则，新增策略未稳定前不进每日操作报告 —— 不进
> `run_daily_vol_legs.ps1`、`pipeline/daily_digest.py`、`pipeline/intraday_preview.py` 的复制清单，
> 也不进 `pipeline/strategies.json::vol_variants`。只留回测与研究产物，手跑即可。

## 1. 规则（与源策略 2026-12-11 定稿一致）

| 方向 | 条件 |
|---|---|
| **买入**（四条同时成立） | ① MACD：`DIF>0` 且红柱近 2 日放大（`HIST[t]>0` 且 `HIST[t]>HIST[t-2]`）；② BOLL：近 10 日曾回踩中轨（某日收盘 ≤ 当日中轨）、今收重新站上中轨、中轨 5 日上行；③ KDJ：近 5 日出现过 K 上穿 D；④ 量能：近 3 日至少一天成交量 ≥ 前 5 日均量 × 1.2 |
| **卖出**（二选一） | `DIF<0`（MACD 转水下）**或** 收盘跌破 BOLL 中轨 |

参数权威源在本目录 `boll_kdj_macd.py`：`VOL_MULT=1.2`、`VOL_N=5`、`VOL_CONFIRM_N=3`、
`KDJ_CONFIRM_N=5`、`HIST_N=2`、`TOUCH_N=10`、`MID_TREND_N=5`。
信号只用当日及以前数据，无未来函数。

## 2. 与源策略的口径差异（数字不可逐位对账）

| | 源 `tech_indicators/v4_boll_kdj_macd` | 本副本 v23 |
|---|---|---|
| 标的池 | 54 只场内 ETF | 七腿真实指数（黄金 = 场内 `518880`） |
| 指标来源 | `data/_indicators_hist.json`（预计算） | `_gen_indicators.py` 现算（同源同函数，口径一致） |
| 行情层 | `data/_long_klines.json` | `strategies/vol_legs/_idxcache.py`（OHLCV 全字段） |
| 成本 / 计息 | 单边 5bp / 空仓 1.40% / 365 日历日 | 单边 10bp / 空仓 1.40% / 252 交易日（家族研究同尺） |
| 预热 / 成交 | `WARMUP=60` / T+1 收盘成交 | 预热 300 根 / `state = target.shift(1)`（等价 T+1） |
| 组合层 | 全池汇总 + 代表标的图 | **只做分腿**，无「一个组合仓位」 |

量能：A股/美股/港股用指数成交量，黄金只能用 `518880` 自身量（ETF 量由申赎主导），该腿的
放量条件弱一档 —— 与 v22 的代理口径相同。

## 3. 与 v22 的边界

两者同为「从 tech_indicators 复制进本家族」的七腿变种，但**信号完全不同**：

- v22（MACD+KDJ 波段）：DIF>0 + 收盘>MA20 + KDJ 当日金叉 → 持仓，DIF 破轴离场；**不筛量能**；
- v23（黄金三角）：在上述之外还要求 BOLL 回踩中轨站稳 + 近 5 日金叉 + 近 3 日放量，
  卖出放宽到「DIF 破轴 **或** 跌破中轨」。

v23 的入场条件更严（四重共振），预计触发次数远少于 v22；两者不可叠加在同一份额度上。

## 4. 运行

```powershell
python strategies/vol_legs/v23_boll_kdj_macd/backtest.py
python strategies/vol_legs/v23_boll_kdj_macd/boll_kdj_macd.py   # 自检：逐腿当前读数
```

## 5. 产物

- `backtest/_v23_boll_kdj_macd_bt.md` —— 逐腿默认档 vs 买入持有 + 四条硬断言
- `backtest/_v23_boll_kdj_macd_bt.jsonl` —— 逐腿明细
- `backtest/_v23_boll_kdj_macd_a500.png` —— 代表标的净值对比

> 机械规则输出，非投资建议。
