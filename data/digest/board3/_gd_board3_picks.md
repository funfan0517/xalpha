# 板块3 · 风格轮动策略来源

> 用户 2026-12-21 指定（参考 `data/digest/_daily_digest.html` 与 `data/digest/_daily_digest_intraday.html` 的板块3）：
> 板块3 只出 v5 一张卡（v0/v1~v4 已退出每日流程）。
> 本表是板块3「风格轮动」卡的策略来源，由 `pipeline/daily_digest.py::parse_gd_v5` 读取今日仓位目录。

## 维护规则

- 板块3 保留成长/红利轮动 v5（`gd_v5`）：R 水位（0.35/0.65）+ 双侧 MA200 闸门 +
  18% 波动率目标（120 日，死区 0.15）+ 全局限速 10 日，给出成长 / 红利 / 现金三档目标仓位。
- 每行「策略来源」决定板块3 读哪支策略的每日快照；改本节「指定清单」可调整保留策略。
- 「策略 / key / 策略来源 / 备注」四列人工维护；「AUTO-DATA」区块由生成器刷新，勿手改。
- 改本表后重跑 `python strategies/growth_div_rotation/research/_board3_positions.py` 刷新目录 JSON，
  再重跑 `python pipeline/daily_digest.py` 与 `python pipeline/intraday_preview.py` 生效。

## 指定清单

| 策略 | key | 策略来源 | 备注 |
|---|---|---|---|
| 成长/红利轮动 v5 | gd_v5 | strategies/growth_div_rotation/v5_vol_target/daily/_gd_v5_signal.json | R 水位 + 双侧 MA200 + 18% 波动率目标，三资产权重 |

<!-- AUTO-DATA:BEGIN 由 _board3_positions.py 生成，勿手改 -->
> 自动生成 2026-12-31 · 信号日 2026-12-30 · 数据源 `strategies/growth_div_rotation/v5_vol_target/daily/_gd_v5_signal.json`（成长/红利轮动 v5）。

## 已解析信号（成长/红利轮动 v5 · 成长 / 红利 / 现金）

| 资产 | 当前权重 | 明日目标 | 执行代码 | 动作 |
|---|---:|---:|---|---|
| 成长（创业板） | 0% | 0% | 011362 | 维持 0% |
| 红利（中证红利） | 49% | 99% | — | 加仓 49% → 99% |
| 现金（货基/短债） | 51% | 1% | — | 减仓 51% → 1% |

> R 0.3874（0.35~0.65 保持原侧）· 缩放 98%（目标波动 18%）· 已实现波动 9.3% · 距上次调仓 19 日 · 明日动作：换档到红利（创业板指破 MA200）

## 最近调仓

| 日期 | 成长 | 红利 | 现金 | 动作 |
|---|---:|---:|---:|---|
| 2026-09-22 | 0% | 49% | 51% | 减仓红利 |
| 2026-11-05 | 0% | 99% | 1% | 加仓红利 |
| 2026-12-03 | 0% | 49% | 51% | 减仓红利 |

<!-- AUTO-DATA:END -->
