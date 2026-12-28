# 变种 13 · MACD（零轴上金叉状态）

> 技术指标家族的单指标基线之一。2026-10-28 从家族引擎 `../backtest.py` 的 `build_signals()`
> 里**迁出**独立成变种目录 —— 引擎此后只做按名分发，**`rule.py` 是 MACD 策略的唯一实现**
> （每日建议与 v7 风格路由的「中枢/其他」都复用它）。
>
> **2026-12-28 用户指令：按 `research/macd_calibers/` 六类网上口径对比结论，默认口径由
> 「金叉/死叉」切换为「零轴上金叉状态」（c2）**；旧口径保留为 `rule.signal_cross()` 作研究基准。

## 规则（2026-12-28 起默认）

- **入场**：`DIF>0 且 DIF>DEA`（零轴上方金叉状态）
- **离场**：`DIF<0 或 DIF<DEA`（跌破零轴或死叉）
- **边界**：`DIF==0` 或 `DIF==DEA` 时维持上一状态；逐日因果，仅用当日及以前数据
- 参数 MACD(12,26,9)，指标由 `data/market/_indicators_hist.json` 预计算
- 有效性（相对旧金叉口径 c1，31 只等权组合、§11 路径 A 通过）：三段夏普 +0.51/+0.12/+0.08，
  全样本夏普 +0.39 vs +0.28（+0.11），MDD −11.1% vs −17.4%（+6.3pp），平均暴露 30.6%

## 文件

| 文件 | 作用 |
|---|---|
| `rule.py` | **规则本体**：`signal(close, r) -> 0/1 序列`（默认零轴上金叉状态）；旧金叉/死叉为 `signal_cross` |
| `backtest.py` | 家族式入口：跑全池、出报告、与其余四条基线和买入持有对照 |
| `backtest/_MACD_report.md` | 全池汇总 + 长历史子样本 + 510300 明细 |
| `backtest/_MACD_results.jsonl` | 逐标的指标 |
| `backtest/_MACD_510300.png` | 510300 净值对比曲线 |
| `research/macd_calibers/_macd_calibers.py` | 研究：6 类网上 MACD 口径（金叉死叉 / 零轴上 / 双线水上 / 红柱放大 / 背离 / 周线共振）因果对比 |
| `research/macd_calibers/_macd_calibers.md` | 口径定义、全池中位数汇总、§11 分段判定与关键观察 |
| `research/macd_calibers/_macd_calibers.jsonl` / `.png` | 逐标的明细与组合/代表标的净值图 |

## 用法

```powershell
python strategies/tech_indicators/v13_macd/backtest.py     # 单独跑本变种
python strategies/tech_indicators/v13_macd/research/macd_calibers/_macd_calibers.py  # MACD 口径对比研究
python strategies/tech_indicators/daily/_daily_recommend.py  # 每日建议（MACD 列走本目录 rule.py）
python strategies/tech_indicators/compare.py               # 全家族横截面
```

模拟结果，非投资建议。
