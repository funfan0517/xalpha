# 变种 14 · KDJ（MA20 顺势过滤）

> 技术指标家族的单指标基线之一。2026-10-28 从家族引擎 `../backtest.py` 的
> `build_signals()` 里**迁出**独立成变种目录 —— 引擎此后只做按名分发，
> **`rule.py` 是 KDJ 策略的唯一实现**。
>
> **2026-12-28 用户指令：按 `research/kdj_calibers/` 十类口径对比结论，默认口径由
> 「超卖金叉/超买死叉」切换为「MA20 顺势过滤」（c9）**；旧口径保留为 `rule.signal_legacy()` 作研究基准。

## 规则（2026-12-28 起默认）

- **入场**：收盘 > MA20 且 K > D（顺势多头状态，不因 20/80 阈值错过主升段）
- **离场**：收盘 < MA20 或 K < D（跌破生命线或 KDJ 转弱即走）
- 边界（收盘 == MA20 或 K == D）及 NaN 时维持上一状态
- 有效性（相对旧 c1，31 只等权组合、§11 路径 A 通过）：三段夏普 +0.45/+0.05/+0.37，
  全样本夏普 +0.19 vs −0.08（+0.26），MDD −11.5% vs −23.8%（+12.2pp），平均暴露 27.4%

## 文件

| 文件 | 作用 |
|---|---|
| `rule.py` | **规则本体**：`signal(close, r) -> 0/1 序列` |
| `backtest.py` | 家族式入口：跑全池、出报告、与其余四条基线和买入持有对照 |
| `backtest/_KDJ_report.md` | 全池汇总 + 长历史子样本 + 510300 明细 |
| `backtest/_KDJ_results.jsonl` | 逐标的指标 |
| `backtest/_KDJ_510300.png` | 510300 净值对比曲线 |
| `research/kdj_calibers/_kdj_calibers.py` | 研究：10 类常见 KDJ 口径（交叉/状态/J值/背离/周线共振/MA20过滤）因果回测，并与 v13 MACD 对照 |
| `research/kdj_calibers/_kdj_calibers.md` | 口径定义、全池中位数汇总、§11 分段判定、KDJ vs MACD 对照与关键观察 |
| `research/kdj_calibers/_kdj_calibers.jsonl` / `.png` | 逐标的明细与组合/代表标的净值图 |

## 用法

```powershell
python strategies/tech_indicators/v14_kdj/backtest.py     # 单独跑本变种
python strategies/tech_indicators/v14_kdj/research/kdj_calibers/_kdj_calibers.py  # KDJ 口径对比研究
python strategies/tech_indicators/backtest.py             # 五大基线并排对照
python strategies/tech_indicators/compare.py              # 全家族横截面
```

模拟结果，非投资建议。
