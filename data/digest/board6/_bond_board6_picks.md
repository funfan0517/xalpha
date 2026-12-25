# 板块6 · 稳健资产策略来源

> 用户 2026-12-21 指定（参考 `data/digest/_daily_digest.html` 与 `data/digest/_daily_digest_intraday.html` 的板块6）：
> 板块6 只出 V7 一张卡（v0 为基准，v1~v6/v8 已停用）。
> 本表是板块6「稳健资产」卡的策略来源，由 `pipeline/daily_digest.py::parse_bond_cash_v7` 读取今日仓位目录。

## 维护规则

- 板块6 保留 V7 门派风险预算（`bond_cash_v7`）：债腿 30pp 按等风险贡献（ERC）分给
  利率债 / 信用债 / 可转债（含 1.0% 波动层），现金腿 10pp = 5pp 货基（000198）+ 5pp 存单（014437）固定在外。
- 每行「策略来源」决定板块6 读哪支策略的每日快照；改本节「指定清单」可调整保留策略。
- 「策略 / key / 策略来源 / 备注」四列人工维护；「AUTO-DATA」区块由生成器刷新，勿手改。
- 改本表后重跑 `python strategies/bond_cash/research/_board6_positions.py` 刷新目录 JSON，
  再重跑 `python pipeline/daily_digest.py` 与 `python pipeline/intraday_preview.py` 生效。

## 指定清单

| 策略 | key | 策略来源 | 备注 |
|---|---|---|---|
| V7 门派风险预算 | bond_cash_v7 | strategies/bond_cash/v7_risk_budget/daily/_v7_daily.json | 四门派 ERC + 波动层，债腿 30pp + 现金腿 10pp |

<!-- AUTO-DATA:BEGIN 由 _board6_positions.py 生成，勿手改 -->
> 自动生成 2026-12-25 · 信号日 2026-12-24 · 数据源 `strategies/bond_cash/v7_risk_budget/daily/_v7_daily.json`（V7 门派风险预算）。

## 已解析仓位（V7 门派风险预算 · 四门派 ERC + 现金腿）

| 门派 | 当前(pp) | 目标(pp) | 当前权重 | 目标权重 | 风险贡献 |
|---|---:|---:|---:|---:|---:|
| 利率债 | 16.29 | 16.29 | 54.3% | 54.3% | 38.6% |
| 信用债 | 12.54 | 12.73 | 41.8% | 42.4% | 27.0% |
| 可转债 | 1.17 | 0.98 | 3.9% | 3.3% | 34.5% |
| 现金腿 | 10.00 | 10.00 | — | — | 0%（不计入） |

> 债腿额度 30pp · 现金腿 10pp（固定）· 债腿波动 1.09%（60 日年化）· 波动层开启 · 动作 hold（不动手；2026-11-30（月末信号日，T+1 承担））

<!-- AUTO-DATA:END -->
