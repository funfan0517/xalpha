# V14 · 流程第 1 步：因子全景与发布时滞闸门

> 生成 2026-12-24 · 数据截至 **2026-12-11** · 脚本 `strategies/dividend/v14_combo/research/01_factor_gate/_factor_gate.py`。
> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。

## 0. 闸门口径

t 月末决策只能用 t 月末已公布的信息。全量外部宏观源在 `MACRO_RELEASE_LAG` 登记发布时滞（月）、`MACRO_SOURCE_NOTE` 登记来源与公布时点；`check_macro_lag` 对未登记或滞后不足直接 fail-fast。次月公布的 CPI 同比与依赖它的 `real_dy` 按 +1 月对齐；`04_combo_opt` 再按年度稳定性与传导机制显式排除 CPI 族（见 `research/_lessons.md`）。

## 1. 宏观源发布时滞登记（9 项）

| 宏观源 | 发布时滞(月) | 来源与公布时点 |
|---|---|---|
| us_cpi_yoy | 1 | data/macro/_cpi.csv · 美国 CPI-U 同比，下月中旬公布，滞后 1 月 |
| cn_cpi_yoy | 1 | data/macro/_cn_cpi.csv · 中国 CPI 同比，下月 9–12 日公布，滞后 1 月 |
| cn_ppi_yoy | 1 | data/macro/_cn_ppi.csv · 中国 PPI 同比，下月公布，滞后 1 月 |
| cn_cpi_ppi_gap | 1 | 中国 CPI − PPI 剪刀差，同属次月公布，滞后 1 月 |
| ust_term_spread | 0 | data/macro/_ust_yields.csv · FRED 日频；t 月末已公布 t−1 日值，月末当日值存在半日前视，月度口径按 0 月登记 |
| dfii10 | 0 | data/macro/_dfii10.csv · FRED DFII10 日频，半日前视同 ust_term_spread |
| vix | 0 | data/macro/_us_vix.csv · FRED VIX 日频，半日前视同 ust_term_spread |
| breadth | 0 | data/valuation/_breadth_daily.json · A 股日频收盘涨跌家数，月末收盘可得 |
| hs300_pe | 0 | data/caches/bt/csi_000300.csv · 中证官网沪深 300 PE，月末收盘可得 |

## 2. 因子全景与覆盖度（23 因子族 / 46 参数变体）

`覆盖标的` = 7 类红利标的中月度序列非空者；`最短/最长月数` 为该变体在 7 类标的上的有效观测月数范围。所有变体均通过 `build_series` 构造与缺失校验。

| 变体 | 因子族 | 说明 | sign | 发布时滞(月) | 宏观依赖 | 覆盖标的 | 最短月数 | 最长月数 |
|---|---|---|---|---|---|---|---|---|
| `pe` | pe | PE 水平 | +1 | 0 | — | 7/7 | 79 | 143 |
| `pe_chg` | pe | PE 12 月变化率 | +1 | 0 | — | 7/7 | 67 | 131 |
| `pb` | pb | PB 水平（等权 TTM） | +1 | 0 | — | 6/7 | 0 | 143 |
| `dy` | dy | 股息率水平 | -1 | 0 | — | 7/7 | 79 | 143 |
| `dy_chg` | dy | 股息率 12 月变化率 | +1 | 0 | — | 7/7 | 67 | 131 |
| `real_dy` | real_dy | 实际股息率 = dy − 美国 CPI 同比 | -1 | 1 | us_cpi_yoy | 7/7 | 79 | 143 |
| `spread` | spread | 股债利差水平 dy − y10 | -1 | 0 | — | 7/7 | 79 | 143 |
| `spread_chg` | spread | 股债利差 12 月变化率 | +1 | 0 | — | 7/7 | 67 | 131 |
| `ratio` | ratio | 股债收益比 dy ÷ y10 | -1 | 0 | — | 7/7 | 79 | 143 |
| `hs300_pe` | hs300_pe | 沪深 300 PE 水平 | +1 | 0 | — | 7/7 | 79 | 143 |
| `rel_pe` | hs300_pe | 红利 / 沪深 300 相对 PE | +1 | 0 | — | 7/7 | 79 | 143 |
| `cpi_yoy` | cpi_yoy | 美国 CPI-U 12 月同比 | +1 | 1 | us_cpi_yoy | 7/7 | 79 | 143 |
| `payout` | payout | 分红率水平 dy×pe | +1 | 0 | — | 7/7 | 79 | 143 |
| `payout_chg` | payout | 分红率 12 月变化率 | +1 | 0 | — | 7/7 | 67 | 131 |
| `payout_lo` | payout | 分红率水平（反向） | -1 | 0 | — | 7/7 | 79 | 143 |
| `vol20` | vol | 20 日年化波动率 | +1 | 0 | — | 7/7 | 79 | 143 |
| `dvol` | vol | 120 日下行波动率 | +1 | 0 | — | 7/7 | 78 | 142 |
| `vol20_lo` | vol | 20 日年化波动率（反向） | -1 | 0 | — | 7/7 | 79 | 143 |
| `crowd` | crowd | 成交额拥挤度 amt/250 日均 | +1 | 0 | — | 7/7 | 79 | 143 |
| `amt_chg` | crowd | 成交额 12 月变化率 | +1 | 0 | — | 7/7 | 67 | 131 |
| `crowd_lo` | crowd | 成交额拥挤度（反向） | -1 | 0 | — | 7/7 | 79 | 143 |
| `dd` | mdd | 距 12 月高点 dd | +1 | 0 | — | 7/7 | 74 | 138 |
| `mdd250` | mdd | 250 日滚动最大回撤 | +1 | 0 | — | 7/7 | 78 | 142 |
| `dd_lo` | mdd | 距 12 月高点（反向） | -1 | 0 | — | 7/7 | 74 | 138 |
| `beta` | beta | 对沪深 300 滚动 12 月 Beta | +1 | 0 | — | 7/7 | 78 | 142 |
| `boll20` | boll | 布林位置 (close−MA20)/(2σ20) | +1 | 0 | — | 7/7 | 78 | 142 |
| `breadth` | breadth | 市场广度 adv/(adv+dec)（反向） | -1 | 0 | — | 7/7 | 79 | 143 |
| `breadth_hi` | breadth | 市场广度 adv/(adv+dec)（正向） | +1 | 0 | — | 7/7 | 79 | 143 |
| `dev60` | dev | 60 日乖离 | +1 | 0 | — | 7/7 | 79 | 143 |
| `dev250` | dev | 250 日乖离（年线乖离） | +1 | 0 | — | 7/7 | 79 | 143 |
| `rsi6` | rsi | RSI6 | +1 | 0 | — | 7/7 | 78 | 142 |
| `rsi14` | rsi | RSI14 | +1 | 0 | — | 7/7 | 79 | 143 |
| `rsi24` | rsi | RSI24 | +1 | 0 | — | 7/7 | 78 | 142 |
| `rsi6_lo` | rsi | RSI6（反向） | -1 | 0 | — | 7/7 | 78 | 142 |
| `mom12` | mom | 12 月动量 | +1 | 0 | — | 7/7 | 67 | 131 |
| `mom12_1` | mom | 12-1 动量 | +1 | 0 | — | 7/7 | 78 | 142 |
| `pos52` | pos52 | 52 周价格位置 | +1 | 0 | — | 7/7 | 78 | 142 |
| `y10` | y10 | 10Y 国债收益率水平 | +1 | 0 | — | 7/7 | 79 | 143 |
| `y10_chg` | y10 | 10Y 国债收益率 12 月变化率 | +1 | 0 | — | 7/7 | 67 | 131 |
| `y10_lo` | y10 | 10Y 国债收益率水平（反向） | -1 | 0 | — | 7/7 | 79 | 143 |
| `dfii10` | dfii10 | 美债实际利率 DFII10（反向） | -1 | 0 | — | 7/7 | 79 | 143 |
| `dfii10_hi` | dfii10 | 美债实际利率 DFII10（正向） | +1 | 0 | — | 7/7 | 79 | 143 |
| `term_spread` | term_spread | 美债期限利差 10Y−2Y（反向） | -1 | 0 | — | 7/7 | 79 | 143 |
| `term_spread_hi` | term_spread | 美债期限利差 10Y−2Y（正向） | +1 | 0 | — | 7/7 | 79 | 143 |
| `vix` | vix | VIX 水平（正向） | +1 | 0 | — | 7/7 | 79 | 143 |
| `vix_lo` | vix | VIX 水平（反向） | -1 | 0 | — | 7/7 | 79 | 143 |

## 3. 交接第 3 步

因果对齐后的 46 个变体月度序列由 `build_series()` 提供给 `02_per_factor_table/_per_factor_table.py`（经 `temp_map` 换算温度并逐因子选型）。新增次月公布的宏观序列须先在本模块 `MACRO_RELEASE_LAG` 登记并声明 `VARIANT_MACRO_DEPS`，否则 `check_macro_lag` 直接中断。

**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；任何落地须经用户明确授权。
