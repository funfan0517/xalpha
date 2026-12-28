# 变种 16 · RSI（强势区 + MA60 牛熊线）

> 技术指标家族的单指标基线之一，2026-12-28 取代原 `v16_trin/`（TRIN 市场广度择时，已删除）。
> RSI 由市价收盘价现算（Wilder 平滑，与 `v22_boll_rsi_reversion/engine.py::rsi` 逐点一致），
> 不改动共享指标库 `data/market/_indicators_hist.json`；**`rule.py` 是 RSI 策略的唯一实现**。
>
> **2026-12-28 用户指令：按 `research/rsi_calibers/` 十类口径对比结论，默认口径为
> 「强势区 + MA60 牛熊线」（c10）**；初版口径（RSI14<30 买、>70 卖）保留为 `rule.signal_legacy()` 作研究基准。

## 规则（2026-12-28 起默认）

- **入场**：RSI14 > 50 且 收盘 > MA60（强势区 + 牛熊线之上，顺趋势做多）
- **离场**：RSI14 < 50 或 收盘 < MA60（动能转弱或跌破牛熊线即走）
- 边界（RSI==50 或 收盘==MA60）及 NaN 时维持上一状态
- 有效性（相对初版 c1，31 只等权组合、§11 路径 A 通过）：三段夏普 +0.32/+0.43/+0.35，
  全样本夏普 +0.31 vs +0.10（+0.22），MDD −13.0% vs −20.4%（+7.4pp），平均暴露 42.9%；
  逐标的中位夏普 +0.21 vs +0.02、跑赢买入持有 68%

## 文件

| 文件 | 作用 |
|---|---|
| `rule.py` | **规则本体**：`rsi_series()`（Wilder RSI14）、`signal(close, r) -> 0/1 序列`、旧口径 `signal_legacy()` |
| `backtest.py` | 家族式入口（复用 `../_baseline_bt.py`）：跑全池、出报告、与五条基线和买入持有对照 |
| `backtest/_RSI_report.md` | 全池汇总 + 长历史子样本 + 512800 明细 |
| `backtest/_RSI_results.jsonl` | 逐标的指标 |
| `backtest/_RSI_512800.png` | 512800 净值对比曲线 |
| `research/rsi_calibers/_rsi_calibers.py` | 研究：10 类常见 RSI 口径（区间/穿越/50分界/短周期/双周期/背离/顺势/周线共振）因果回测 |
| `research/rsi_calibers/_rsi_calibers.md` | 口径定义、全池中位数、§11 分段判定与关键观察 |
| `research/rsi_calibers/_rsi_calibers.jsonl` / `.png` | 逐标的明细与组合/代表标的净值图 |
| `daily/README.md` | 每日操作占位（未上板，按 `AGENTS.md` §9 需明确授权） |

## 用法

```powershell
python strategies/tech_indicators/v16_rsi/backtest.py     # 单独跑本变种
python strategies/tech_indicators/v16_rsi/research/rsi_calibers/_rsi_calibers.py  # RSI 口径对比研究
```

模拟结果，非投资建议。
