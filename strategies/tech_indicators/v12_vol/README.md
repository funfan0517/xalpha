# 变种 12 · VOL（MA20 顺势 + 放量）

> 技术指标家族的单指标基线之一。2026-10-28 从家族引擎 `../backtest.py` 的
> `build_signals()` 里**迁出**独立成变种目录 —— 引擎此后只做按名分发，
> **`rule.py` 是 VOL 策略的唯一实现**。
>
> **2026-12-28 用户指令：按 `research/vol_calibers/` 十类口径对比结论，默认口径由
> 「放量上涨/量价不配合卖」切换为「MA20 顺势 + 放量」（c4）**；旧口径保留为 `rule.signal_legacy()` 作研究基准。

## 规则（2026-12-28 起默认）

- **入场**：收盘 > MA20 且 成交量 > 5 日均量（顺势放量，不做无趋势的量价博弈）
- **离场**：收盘 < MA20 或 成交量 < 5 日均量（趋势转弱或量能退潮即走）
- **缺失值**：量、5 日均量或 MA20 为 NaN 时维持上一状态
- 有效性（相对旧 c1，31 只等权组合、§11 路径 A 通过）：三段夏普 +0.33/+0.04/+0.22，
  全样本夏普 +0.25 vs +0.09（+0.16），MDD −10.5% vs −17.4%（+7.0pp），平均暴露 23.3%；
  逐标的中位夏普 +0.24 vs −0.01、中位年化 +3.8% vs −0.2%

## 文件

| 文件 | 作用 |
|---|---|
| `rule.py` | **规则本体**：`signal(close, r) -> 0/1 序列` |
| `backtest.py` | 家族式入口：跑全池、出报告、与其余四条基线和买入持有对照 |
| `backtest/_VOL_report.md` | 全池汇总 + 长历史子样本 + 510300 明细 |
| `backtest/_VOL_results.jsonl` | 逐标的指标 |
| `backtest/_VOL_510300.png` | 510300 净值对比曲线 |
| `research/vol_calibers/_vol_calibers.py` | 研究：10 类常见 VOL 口径（量价配合/强量比/OBV/背离/周线共振/MA20顺势）因果回测 |
| `research/vol_calibers/_vol_calibers.md` | 口径定义、全池中位数、§11 分段判定与关键观察 |
| `research/vol_calibers/_vol_calibers.jsonl` / `.png` | 逐标的明细与组合/代表标的净值图 |

## 用法

```powershell
python strategies/tech_indicators/v12_vol/backtest.py     # 单独跑本变种
python strategies/tech_indicators/v12_vol/research/vol_calibers/_vol_calibers.py  # VOL 口径对比研究
python strategies/tech_indicators/backtest.py             # 五大基线并排对照
python strategies/tech_indicators/compare.py              # 全家族横截面
```

模拟结果，非投资建议。
