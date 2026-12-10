# 变种 2 · MACD + KDJ 波段战法

技术指标策略的**第二个变种**。核心：**只做「MACD 多头环境 + KDJ 金叉」**，其余不做或快跑。
口诀：**零轴上方金叉干，零轴下方全不沾；回踩不破是关键，背离破轴赶紧跑。**

## 规则（多头 / 空仓 0-1）

| 方向 | 条件 |
|---|---|
| **环境** | `ENV="dif"`（默认）：DIF>0；`ENV="both"`：DIF>0 **且** DEA>0（双线水上，扫描中更差，仅作对照） |
| **入场** | 多头环境 **且** KDJ 金叉（K 上穿 D），可叠加三个**独立开关**的过滤：`USE_PULLBACK`（未创 N 日新高）、`USE_MA_SUPPORT`（收盘>MA20）、`VOL_MODE`（`off`/`shrink` 缩量/`expand` 放量：5日均量>阈值×20日均量） |
| **离场** | 破轴即走（`env="dif"` 时即 DIF 跌破 0；`both` 时任一线跌破零轴） |
| **持有** | 持仓中水上 KDJ 死叉**不动**（对应四组合第 2 种「短期回调可持有」） |

只做四组合里的第 1 种（水上 + KDJ 金叉）；水下金叉一律不做（管住嘴）。

参数（`backtest.py` 顶部常量，= 扫描最优 `dif|0|1|expand`）：`ENV="dif"` · `PULLBACK_N=10` ·
`SUPPORT_MA=20` · `USE_PULLBACK=False` · `USE_MA_SUPPORT=True` · `VOL_MODE="expand"` · `VOL_RATIO=1.0`。

> 未量化项：**顶背离**（主观信号）；「放量跌破零轴」由「破轴」一并覆盖。
> 三个过滤全关 = 教学图原始口径（「水上金叉就做」）。

## 参数配比扫描结论（`research/param_sweep/`）

24 组全因子（env × 回踩 × MA × 量能{不筛/缩量/放量}）+ 数值参数敏感度，全池 54 只 ETF、
0/1 仓位、未计费用。详表见 `research/param_sweep/_param_sweep_report.md`，要点：

| 因子 | 主效应（平均中位夏普差） | 处理 |
|---|---|---|
| 环境 both（双线水上）vs dif | **−0.043**（配对全负） | 默认取 `dif` —— DEA 落后 DIF，双线上水只是把入场推迟 |
| 回踩过滤（未创新高） | **−0.066** | 默认**关** —— 砍掉的正是金叉后第一波 |
| MA20 支撑 | +0.018（噪声级） | 默认**留** —— 方向为正但幅度小 |
| **放量（5均量>20均量）** | **+0.040** | 默认**开** —— 唯一量能方向为正；缩量为 −0.047 |

- **现行默认 = 全因子最优 `dif|0|1|expand`**：中位夏普 0.185、年化 +2.28%、回撤 −31.18%、曝光 33%、
  930 笔、合计胜率 +38.06%；长历史子样本夏普 0.17。
- 换成放量的效果（同配比，只动量能）：不筛 0.136 / 缩量 0.135 / **放量 0.185** ——
  年化略降（2.54%→2.28%）但回撤从 −34.14% 收到 −31.18%，夏普 +0.049。
- 放量阈值别调高：×1.0 = 0.185、×1.1 = 0.146、×1.2 = 0.068、×1.5 = −0.010（曝光崩到 8%）。
- 放量对 `env=both` 同样有效：`both|0|1|expand` 0.138 vs `both|0|1|off` 0.097。
- 旧口径 `dif|1|1|shrink`（回踩+MA+缩量）：0.051 —— 主要收益来自**去掉回踩 + 改放量**。
- 买入持有中位：夏普 0.07、年化 +1.72%、回撤 −50.18%。策略的贡献是**压回撤**（89% 标的小于 BH），
  不是提收益（跑赢 BH 56%）——绝对量级仍然很小。
- 窗口 N 5~30 依次 0.016 / 0.091 / 0.078 / 0.064，全都不如关掉回踩；支撑均线 MA20(0.185) > MA60(0.133)。

## 与基线的关系

本目录**只读复用**上级基线 `../backtest.py` 的引擎与 5 个基础策略（MA/VOL/MACD/KDJ/BOLL），
用于对照；**不修改、不覆盖**基线文件。

## 运行

```powershell
python strategies/tech_indicators/v2_macd_kdj/backtest.py
python strategies/tech_indicators/v2_macd_kdj/research/param_sweep/_param_sweep.py
```

## 产物

- `backtest/_v2_macd_kdj_report.md` —— 变种 vs 基础策略 vs 买入持有
- `backtest/_v2_macd_kdj_results.jsonl` —— 逐基金明细
- `backtest/_v2_macd_kdj_510300.png` —— 代表标的净值对比图
- `research/param_sweep/_param_sweep_report.md` —— 参数配比全因子 + 敏感度 + 主效应
- `research/param_sweep/_param_sweep_results.jsonl` —— 24 组 + 数值参数的逐组指标
- `research/param_sweep/_param_sweep_sharpe.png` —— 24 组中位夏普条形图

> 机械规则输出，**非投资建议**。
