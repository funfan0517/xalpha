# 变种 15 · BOLL（上轨突破 + 带宽放大）

> 技术指标家族的单指标基线之一。2026-10-28 从家族引擎 `../backtest.py` 的
> `build_signals()` 里**迁出**独立成变种目录 —— 引擎此后只做按名分发，
> **`rule.py` 是 BOLL 策略的唯一实现**（v7 风格路由的「防御」档也复用它）。
>
> **2026-12-28 用户指令：按 `research/boll_calibers/` 十类口径对比结论，默认口径由
> 「下轨买/上轨卖」切换为「上轨突破 + 带宽放大」（c5）**；旧口径保留为 `rule.signal_legacy()` 作研究基准。

## 规则（2026-12-28 起默认）

- **入场**：收盘 ≥ 布林上轨 且 带宽（`bw=(upper−lower)/mid`）较 5 日前放大 —— 顺势突破/开口扩张
- **离场**：收盘 < 布林中轨（跌破均值即走）
- 上下轨或带宽 NaN 时维持上一状态；布林参数 N=20 / k=2.0，由指标库预计算
- 有效性（相对旧 c1，31 只等权组合、§11 路径 A 通过）：三段夏普 +0.46/+0.16/+0.33，
  全样本夏普 +0.35 vs +0.08（+0.26），MDD −10.5% vs −19.5%（+9.0pp），平均暴露 24.3%；
  逐标的中位夏普 +0.37 vs −0.04、中位年化 +5.1% vs −1.0%

## 文件

| 文件 | 作用 |
|---|---|
| `rule.py` | **规则本体**：`signal(close, r) -> 0/1 序列` |
| `backtest.py` | 家族式入口：跑全池、出报告、与其余四条基线和买入持有对照 |
| `backtest/_BOLL_report.md` | 全池汇总 + 长历史子样本 + 510300 明细 |
| `backtest/_BOLL_results.jsonl` | 逐标的指标 |
| `backtest/_BOLL_510300.png` | 510300 净值对比曲线 |
| `research/boll_calibers/_boll_calibers.py` | 研究：10 类常见 BOLL 口径（上下轨回归/中轨分界/上轨突破/带宽/%b/挤压/周线共振）因果回测 |
| `research/boll_calibers/_boll_calibers.md` | 口径定义、全池中位数、§11 分段判定与关键观察 |
| `research/boll_calibers/_boll_calibers.jsonl` / `.png` | 逐标的明细与组合/代表标的净值图 |

## 用法

```powershell
python strategies/tech_indicators/v15_boll/backtest.py     # 单独跑本变种
python strategies/tech_indicators/v15_boll/research/boll_calibers/_boll_calibers.py  # BOLL 口径对比研究
python strategies/tech_indicators/backtest.py             # 五大基线并排对照
python strategies/tech_indicators/compare.py              # 全家族横截面
```

模拟结果，非投资建议。
