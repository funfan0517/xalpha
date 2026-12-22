# -*- coding: utf-8 -*-
"""在前三最优策略之上，还能不能再往前推一步？—— 原生引擎 · 同尺版（2026-11-19）

⚠ 2026-12-10 起本文件是**合并流程的第二段**（`_leg_rank.py` 串起来跑）：
第一段 `_pick.py` 逐腿挑前三，本段用**本轮前三**构造组合候选，两段共用同一把尺子
（7 日锁仓 + 10pp 阈值 + 300 根预热）。单独跑本文件会用模块里的旧 `TOP3` 基线，仅作兼容。

与已废弃的两份研究的区别（**这是本课题存在的理由**）：

| 研究 | 价格 | 基线 | 问题 |
|---|---|---|---|
| `_beat_best.py`（11-13，已删） | 场外净值 | 手写重写、纯 0/1 | 口径已废弃；C8/C11 已被吸收为 v2/v3 默认 |
| `_beat_best_index.py`（11-16，已删） | 真实指数 | **手写近似** | 基线错位 |
| **本文件** | 真实指数 | **原生引擎逐日权重** | 直接用第一段选出的前三名，不重写规则 |

2026-11-19 重跑（一）：`v12` 把 `慢跌` 从 20% 改到 0% 后，沪深300 / 标普500 / 科创50 三条腿
的 ★1 都换成了 V12；黄金腿纳入重构后的 `v5_gold_score`（V5 风险预算 × 利率闸门）后 ★1 变成 V5。
2026-11-19 重跑（二）：**v12 的波动层改为按腿**（`rule.VOL_LAYER`，见
`v12_octo_trend/research/er_vol_layer/`）后，**A500 的 ★2 与 ★3 互换（V12 0.87 挤掉 V2 0.83）、
黄金的 ★2 由已删除的 V6-B 换成 V12（0.81 vs 0.74）**，其余五腿名次不变。
2026-11-20 重跑（三）：**v12 的美股两腿改用 C5**（`rule.VOL_LAYER` 加 `ndx`/`spx`，`dead=0/gap=0`）后，
纳指 V12 由 0.63 升到 **0.69**，**纳指的 ★2/★3 互换（V12 挤掉 V13 0.65）**；标普 V12 由 0.66 降到
**0.64**（仍是 ★1，但同尺基线从 0.59 降到 0.56）。`ndx` 的 TOP3 因此改为
`[V10, V12, V9]`（原 `[V10, V9, V13]`）。
**这次换序直接产生了纳指的第一个超越项**：V12 是前三里平均仓位最低的一条（47% vs V9 60%），
`SW` 的「下方切换目标」于是从 V9 换成 V12 → `SW MA200→V12` 同尺夏普 **0.77 → 0.81**、
后段 0.94 → **1.01**、回撤 −27.38% → **−12.97%**，PASS 双闸门。
邻域检验（MA 100~300）：100~250 全部仍过线（夏普 0.78~0.86），只有 275/300 掉下来，
说明不是单点拟合；但**该组合依赖 V10 与 V12 两条引擎**，落地前要先定它的形态与费率口径。
标普侧基线降到 0.56 仍无候选过线（最佳 MAX2 0.59 / 后段 0.72 < 0.77），结论不变。
`TOP3` 的**顺序**参与计算（E2/MIN2/MAX2/E2×TV 只取前三里的前两条），所以这些互换会直接改变
对应腿的候选结果 —— 不能当成「只是标签变了」。

2026-12-03 重跑（四）：**全部单腿与候选在执行层加 10pp 幅度阈值**
（`|目标仓位 − 当前持仓| ≥ 10pp` 才换仓，不设时间冷却）。基线因此与候选同口径，
比较仍成立；目的是让报告里的「调仓/年」贴近可执行的频率（小仓位微调在 100 股整数 /
申购门槛下本来就落不了地）。阈值前后逐腿的换手与夏普变化见自检表最后一列与各腿正文。

方法三条硬约束：
1. **不重写规则**：九个变种的逐日权重全部来自各自原生引擎（`boll.weight` / `macd_boll.weight` /
   `vol_target.machine` / `vol_layer.state_daily` / `engine.backtest_leg` / `engine.state_machine` /
   `gold.state_b` / `ma20.signal` / `score.run`），用 `pipeline/intraday_preview.py::_isolated` 范式隔离同名模块。
   import 与调用都必须在隔离上下文里（V12 `engine.py:296` 会在**调用时**再 `import data` 并 fail-fast）。
2. **同尺**：统一价格（`data.series_for_leg`）、统一窗口（预热 300 根）、统一执行层
   （**7 个自然日锁仓**：不满期份额不卖、卖单 FIFO 顺延到满期，申购免费、满 7 天赎回免费、
   无佣金滑点，破锁才收 1.5%；空仓 1.40%），不复用各变种自己的费率。
   附录另给「原生费率复现」列，验证引擎加载无误。
3. **★ 双闸门**：候选选择段（前 70%）夏普 ≥ 当前 ★1 + 0.02，且留出段（后 30%）夏普 ≥ ★1 留出段 + 0.02。
   候选全部是**无参数或单一固定参数**的组合/叠加层，不做网格搜索。

候选（机制先写，参数固定）：
- `E2` / `E3`：前二 / 前三持仓等权平均 —— 跨信号族分散（突破 × 趋势 × 波动层）。
- `MIN2` / `MAX2`：两两条信号的「双确认」/「任一在场」—— 只改仓位深度，不换信息源。
- `ROT`：月末切到过去 252 日夏普最高的那条（因果、无拟合）—— 策略层面的动量。
- `SW`：MA200 上方用 ★1、下方用三条里平均仓位最低的一条 —— 补 ★1 缺的方向层。
- `E2×TV`：E2 再乘一层波动上限（复用 v2/v3 的 `vol_cap`），只压 σ 高时的仓位；
  **三档并列**：TV20（v2/v3 既有参数）/ TV15 / TV10（与 V5/V12 自己那层同刻度）。
- `S1×V10波动层` / `S1×V7金叉`（2026-12-16 新增）：在 ★1 上分别叠加 v10 的自适应波动层
  （显式开启，即使排名对比口径关闭各引擎自己的波动层）与 v7 的日频 MA50/200 金叉/离场闸门。

产物（由 `_leg_rank_v2.py` 统一写进 `research/leg_rank_v2/`）：
- `layer_on/_leg_rank_v2.md` / `layer_off/_leg_rank_v2_off.md`：开层 / 关层正文（第一段 §0~§3 + 本段 §4~§8）；
- `layer_on/charts/_curves_grid.png` / `layer_off/charts/_curves_grid_off.png`：七腿总览图，
  每腿一格「**采用策略**净值 vs 同窗口恒持」，版式对齐
  `v12_octo_trend/research/plot/_v12_grid_all.png`，可直接并排看。采用项 = 过双闸门的超越项，
  否则沿用 ★1 —— 与报告「落地汇总」同一口径。
用法：`python strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py`（开层）与 `--off`（关层）。
模拟结果，非投资建议。
"""
import contextlib
import importlib
import io
import math
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../research/leg_rank
_RES = os.path.dirname(_HERE)                               # .../research
_VL = os.path.dirname(_RES)                                 # .../vol_legs
_ROOT = os.path.dirname(os.path.dirname(_VL))               # 仓库根
_STRAT = os.path.dirname(_VL)                               # strategies/（跨策略共享工具）
sys.path.insert(0, _VL)
if _STRAT not in sys.path:
    sys.path.insert(0, _STRAT)

import data as vdata  # noqa: E402
import _exec_gate as EX  # noqa: E402  场外 7 日锁仓（跨策略唯一实现）
import _adaptive_vol as av  # noqa: E402  叠加候选专用：显式开启自适应波动层

OUT = os.path.join(_HERE, "_combo_body.md")        # 中间产物，由 `_leg_rank.py` 合并
OUT_PNG = os.path.join(_HERE, "_leg_rank_grid.png")
TD = 252
CASH_ANNUAL = 0.014
CASH_D = (1.0 + CASH_ANNUAL) ** (1.0 / TD) - 1.0
FEE_BUY = 0.0              # 申购费（2026-12-10 用户指定：免费）
FEE_REDEEM = 0.015         # 持有不足 FEE_SHORT_DAYS 自然日的赎回费 1.5%
FEE_SHORT_DAYS = 7         # 满 7 个自然日赎回免费（场外基金赎回费的通行规则）
FEE_SIDE = 0.0010          # 旧口径「固定单边 10bp」——仅自检表复现原生费率时对照，已不用于排名
STEP = 0.10                # 执行层幅度阈值：相对当前持仓偏离 ≥10pp 才换仓（2026-12-03 起）
WARMUP = 300               # 覆盖 V13(290) / V12(270) / V3(60)
CUT = 0.70                 # 选择段 70%（打分排名） / 留出段 30%（第二道闸门）
GATE = 0.02                # 选择段整体夏普门槛（打分口径，排除舍入级伪超越）
POST_GATE = 0.02           # 留出段夏普门槛：留出段只赢 0.00x 属噪声，不予采纳

# 旧基线（仅单独跑本文件时用）：**2026-12-09 部署时点的前三名**。
# 合并流程里 `_leg_rank.py` 会把本轮 `_pick` 选出的前三注入 `run(tops=...)`，覆盖这里。
# key 必须与下方 ENGINE 的 key 一致；第 0 项 = 该腿的基线（★1）。
# 2026-12-10 费率改成赎回费口径（<7 日 1.5%）后 §0 已整体重排（A500→V9、沪深300→V2、
#   纳指→V10、标普→V13、科创50/恒科→V3、黄金→V5）。这里**故意不跟着换**：落地卡的
#   部署规则按旧 ★1 定的，换序会让 E2/MIN2/SW 的定义跟着变，那是重新选型而非改口径。
TOP3 = {
    "a500": [("v12", "V12 八态趋势"), ("v3", "V3 MACD+BOLL"), ("v2", "V2 BOLL")],
    "hs300": [("v12", "V12 八态趋势"), ("v2", "V2 BOLL"), ("v10", "V10 波动层")],
    "ndx": [("v12", "V12 八态趋势"), ("v10", "V10 波动层"), ("v3", "V3 MACD+BOLL")],
    "spx": [("v12", "V12 八态趋势"), ("v13", "V13 九宫格"), ("v10", "V10 波动层")],
    "kc50": [("v12", "V12 八态趋势"), ("v2", "V2 BOLL"), ("v3", "V3 MACD+BOLL")],
    "hkt": [("v3", "V3 MACD+BOLL"), ("v12", "V12 八态趋势"), ("v2", "V2 BOLL")],
    "gold": [("v5", "V5 黄金仓位"), ("v12", "V12 八态趋势")],
}
NAMES = {"a500": "中证A500", "hs300": "沪深300", "ndx": "纳指100", "spx": "标普500",
         "kc50": "科创50", "hkt": "恒生科技", "gold": "黄金"}

# 引擎规格：key -> (子目录, 隔离时要清的模块名, 入口模块名, 原生单边费率近似)
ENGINE_SPECS = {
    "v1": ("v1_price_volume/v1_1_ma20", ("data", "rule", "engine", "ma20"), "ma20", 0.0015),
    "v2": ("v2_boll_breakout", ("data", "rule", "engine", "boll"), "boll", 0.0030),
    "v3": ("v3_macd_boll", ("data", "rule", "engine", "macd_boll"), "macd_boll", 0.0030),
    # v5 的 score.py 会 `import engine`（家族根目录那份，取 metrics）与 `import factors`
    "v5": ("v5_gold_score", ("data", "rule", "engine", "factors", "score"), "score", 0.00025),
    # v7 的同尺实现只取「日频金叉/离场」：波动层强制 VOL_LAYER_ON=False（研究对比口径），
    # 叠加候选再单独用 v7 的金叉掩码；v7 原生默认是「自适应波动+金叉」。
    "v7": ("v7_golden_cross", ("data", "rule", "engine", "_adaptive_vol", "us_gate"),
           "us_gate", 0.0010),
    "v10": ("v10_vol_layer", ("data", "rule", "engine", "vol_layer"), "vol_layer", 0.0010),
    "v12": ("v12_octo_trend", ("data", "rule", "engine"), "engine", 0.0005),
    "v13": ("v13_quad_9grid", ("data", "rule", "engine"), "engine", 0.0005),
    # v22（vol_legs 家族，2026-12-10 从 tech_indicators/v2_macd_kdj 复制）：七腿 MACD + KDJ 波段，
    # DIF>0 且 收盘>MA20 且 KDJ 金叉入场、DIF 破轴离场、水上死叉不动；0/1、T+1 成交、原生单边 10bp。
    # ⚠ 不要指向 `tech_indicators/v22_boll_rsi_reversion`（那是科技家族的布林 %b + RSI，按 ETF 逐票）。
    "v22": ("v22_macd_kdj", ("data", "rule", "engine", "macd_kdj"), "macd_kdj", 0.0010),
    # v23（vol_legs 家族，2026-12-11 从 tech_indicators/v4_boll_kdj_macd 复制）：七腿 BOLL + KDJ +
    # MACD 黄金三角，四重共振买入、DIF 破轴或跌破中轨卖出；0/1、T+1 成交、原生单边 10bp。
    "v23": ("v23_boll_kdj_macd",
            ("data", "rule", "engine", "_idxcache", "boll_kdj_macd"),
            "boll_kdj_macd", 0.0010),
}


@contextlib.contextmanager
def isolated(directory, names):
    """与 pipeline/intraday_preview.py::_isolated 同一范式：隔离 sys.path / sys.modules。"""
    old_path = sys.path[:]
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, directory)
    try:
        yield
    finally:
        sys.path[:] = old_path
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


class Engines:
    """一次性加载九个原生引擎模块；**调用**时仍套隔离（V12 在调用时二次 import data）。"""

    def __init__(self):
        # 研究对比口径（用户 2026-12-16）：排名脚本统一关闭各引擎的自适应波动层，
        # 用 `XALPHA_VOL_LAYER_OFF=1` 让 v2/v3/v5/v6/v7/v10/v12 回到未叠波动层的原始信号。
        os.environ["XALPHA_VOL_LAYER_OFF"] = "1"
        self.mods, self.dmods = {}, {}
        for key, (sub, names, mod, _fee) in ENGINE_SPECS.items():
            d = os.path.join(_VL, sub)
            with isolated(d, names):
                self.mods[key] = importlib.import_module(mod)
                self.dmods[key] = importlib.import_module("data")

    def _ctx(self, key):
        sub, names, _mod, _fee = ENGINE_SPECS[key]
        return isolated(os.path.join(_VL, sub), names)

    def hold(self, key, leg, px):
        """返回「第 t 根收益所对应的仓位」Series（已含各引擎自己的时滞）。"""
        m = self.mods[key]
        with self._ctx(key):
            if key == "v1":
                sig, _ = m.signal(px)
                h = pd.Series(sig, index=px.index).astype(float).shift(1).fillna(0.0)
            elif key == "v2":
                h = m.weight(px, m.signal(px)[0]).shift(1).fillna(0.0)
            elif key == "v3":
                h = m.weight(px, m.signal(px)).shift(1).fillna(0.0)
            elif key == "v5":
                # `score.run` 的 `state[t]` = t 日收盘成交后的仓位（已含 T+1 成交滞后），
                # 所以「t 日收益对应的仓位」= state.shift(1)。状态机必须**在全样本上跑**
                # （START=0.40 起手档 + 120 日波动预热），再 reindex 进研究窗口，
                # 否则窗口起点会重放一次 0.40 的假建仓。
                F = importlib.import_module("factors")
                full = vdata.series_for_leg(leg).dropna().astype("float64")
                df5 = m.run(pd.DataFrame({"close": full}), F.read_rate())
                h = df5["state"].shift(1).reindex(px.index).ffill().fillna(0.0)
            elif key == "v7":
                # 同尺只取日频金叉/离场（波动层显式关闭），state[t] = t 收盘成交后仓位；
                # 「t 日收益对应仓位」= state.shift(1)。状态与金叉都在全样本上算再对齐窗口。
                _, st, _ = m.build(leg, VOL_LAYER_ON=False)
                h = st.reindex(px.index).ffill().fillna(0.0).shift(1).fillna(0.0)
            elif key == "v10":
                h = m.state_daily(px.index, leg).shift(1).fillna(1.0)
            elif key == "v12":
                r = m.backtest_leg(leg, df=self.dmods[key].frame(leg))
                h = r["w"].reindex(px.index).ffill().fillna(0.0).shift(1).fillna(0.0)
            elif key == "v13":
                sm = m.state_machine(self.dmods[key].frame(leg), callback_add=True)
                h = sm["w"].reindex(px.index).ffill().fillna(0.0).shift(1).fillna(0.0)
            elif key == "v22":
                # 七腿 MACD+KDJ 波段：`state_series` 已是「t 日收益对应仓位」（内部 shift(1)），
                # 与其它变种同语义，直接对齐到本段的 px 索引（窗口前的持仓靠 ffill 带进来）。
                h = m.state_series(leg).reindex(px.index).ffill().fillna(0.0)
            elif key == "v23":
                # 七腿 BOLL+KDJ+MACD 黄金三角：与 v22 同为 `state_series` = target.shift(1)。
                h = m.state_series(leg).reindex(px.index).ffill().fillna(0.0)
            else:
                raise KeyError(key)
        return h.reindex(px.index).fillna(0.0).clip(0.0, 1.0)


# ---------------------------------------------------------------- 同尺引擎
def lock(hold, px):
    """**场外 7 日锁仓**（2026-12-10 用户指定；`strategies/_exec_gate.py` 是唯一实现）。

    持有不足 `FEE_SHORT_DAYS` 个自然日的份额**不许卖**，卖单按 FIFO 顺延到满期；
    加仓不受限。返回「今天实际能持有的仓位」—— 与 v12/落地卡的回测同一套执行层。

    锁仓后正常路径不再产生赎回费（`cost_series` 只作兜底：窗口首日无批次等边界）。
    """
    h = pd.Series(hold).reindex(px.index).fillna(0.0).astype(float).clip(0.0, 1.0)
    return EX.gate(h, px, FEE_SHORT_DAYS)


def cost_series(hold, index):
    """按**持有期**计赎回费（2026-12-10 用户指定的统一费率口径）。

    规则 = 场外基金的实际赎回费：**申购免费**；赎回时持有**不足 7 个自然日**的部分
    收 1.5%，满 7 天后免费。同一笔卖出可能部分收费、部分免费，所以按 **FIFO 批次**
    记账（先买的先卖）：每次加仓记一个批次，减仓时从最早批次开始消耗，
    对不足 7 天的部分收 `FEE_REDEEM`。

    ⚠ 2026-12-10 二次修订后同尺口径改成 **7 日锁仓**（`lock()`）：不满期的份额根本不卖，
    所以本函数在正常路径上返回全 0，只保留作兜底与历史对照。

    返回与 `index` 对齐的**成本序列**（单位 = 组合净值占比，与 `|Δh|×费率` 同量纲）。
    """
    h = pd.Series(hold).reindex(index).fillna(0.0).astype(float).clip(0.0, 1.0)
    out = np.zeros(len(h))
    lots = []                       # [[买入日, 剩余金额], ...]，FIFO
    prev = 0.0
    for i, day in enumerate(h.index):
        cur = float(h.iloc[i])
        delta = cur - prev
        if delta > 1e-12:                       # 加仓：申购免费
            lots.append([day, delta])
        elif delta < -1e-12:                    # 减仓：按 FIFO 收赎回费
            need, fee = -delta, 0.0
            while need > 1e-12 and lots:
                lot = lots[0]
                take = min(need, lot[1])
                if (day - lot[0]).days < FEE_SHORT_DAYS:
                    fee += take * FEE_REDEEM
                lot[1] -= take
                need -= take
                if lot[1] <= 1e-12:
                    lots.pop(0)
            if need > 1e-12:                    # 卖出多于已记批次（窗口首日的在建仓）
                fee += need * FEE_REDEEM
            out[i] = fee
        prev = cur
    return pd.Series(out, index=h.index)


def metrics(hold, px, fee=None, locked=False):
    """统一日频记账：h[t] 赚 t 日收益、空仓吃货基，成本见 `cost_series`。

    `fee=None`（默认）= 同尺口径：**先过 7 日锁仓（`lock()`，不满期份额不卖、FIFO 顺延），
    锁仓后正常路径零赎回费**；`locked=True` 表示调用方已锁过仓（避免重复建批次账本）。
    传标量/tuple 时退回旧的「固定单边费率」算法 —— 只给自检表复现各引擎原生费率用，
    **不参与任何候选排名**。

    返回 dict 里带 `hold`（实际生效的仓位序列，锁仓后），供调用方算换手/画图。
    """
    h = hold.reindex(px.index).fillna(0.0).astype(float).clip(0.0, 1.0)
    if fee is None and not locked:
        h = lock(h, px)
    ret = px.pct_change().fillna(0.0)
    d = h.diff().fillna(h)
    if fee is None:
        cost = cost_series(h, px.index)
    elif isinstance(fee, tuple):
        cost = d.clip(lower=0.0) * fee[0] + (-d.clip(upper=0.0)) * fee[1]
    else:
        cost = d.abs() * fee
    r = h * ret + (1.0 - h) * CASH_D - cost
    nav = (1.0 + r).cumprod()
    n = len(r)
    if n < 2:
        return None
    ann = float(nav.iloc[-1] ** (TD / n) - 1.0)
    vol = float(r.std() * math.sqrt(TD))
    mdd = float((nav / nav.cummax() - 1.0).min())
    return dict(ann=ann, vol=vol, mdd=mdd,
                sharpe=(ann - CASH_ANNUAL) / vol if vol > 0 else np.nan,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                expo=float(h.mean()), tpy=float((d.abs() > 1e-9).sum() / (n / TD)),
                hold=h)


def step(hold, th=STEP):
    """执行层幅度阈值（latch）：`|目标 − 当前持仓| ≥ th` 才换仓，否则维持。

    作用在「t 日收益对应的持仓」序列上（`hold[t]` = 实际持仓），所以成交当日即承担收益，
    与 `metrics()` 的记账一致。**不设时间冷却** —— 偏离够大的动作当天就执行，不会因为
    「刚调过仓」被压到下一周。阈值对小仓位标的的削峰最明显（微调无法落地），
    对 0/1 型策略几乎不改变行为。
    """
    h = pd.Series(hold).astype("float64")
    g = h.to_numpy(dtype=float)
    out = np.empty(len(g))
    if not len(g):
        return h
    cur = float(g[0]) if np.isfinite(g[0]) else 0.0
    out[0] = cur
    for i in range(1, len(g)):
        v = g[i]
        if not np.isfinite(v):
            out[i] = cur
            continue
        if abs(v - cur) >= th - 1e-12:
            cur = float(v)
        out[i] = cur
    return pd.Series(out, index=h.index, dtype="float64")


def native_fee(key, leg, eng):
    """自检专用：取各引擎真实费率档（C 类腿 0 费率 / A 类 10+50bp / 场内 16bp / 单边 5~10bp）。"""
    if key in ("v1", "v2", "v3"):
        return tuple(eng.mods[key].FEE[leg])
    if key == "v5":
        m = eng.mods[key]
        return float(m.FEE) + float(m.SLIP)          # 场内万 2.5 单边、默认计滑点
    if key in ("v10", "v22", "v23"):
        return 0.001
    if key == "v7":
        return 0.001
    return 0.0005


def evaluate(hold, px, cut):
    """选择段（前 70%，打分排名口径）+ 留出段（后 30%，第二道闸门）。

    **先在整段上锁仓，再切段** —— 否则留出段起点会把已经持有不满 7 天的份额当成
    「可自由卖出」，留出段指标被系统性高估。两段都只作同尺对比：选择段主判定、留出段
    每轮只判一次、不据此回头调参。
    """
    h = lock(hold, px)
    sel = metrics(h.loc[:cut], px.loc[:cut], locked=True)
    holdout = metrics(h.loc[cut:], px.loc[cut:], locked=True)
    return sel, holdout


# ---------------------------------------------------------------- 七腿总览图
# 图注里括号中的代码：与 v12 那张总览图（`plot/_v12_grid_all.png`）保持同一套写法
CODES = {"a500": "000510", "hs300": "000300", "ndx": "NDX100", "spx": "SPX500",
         "kc50": "588000", "hkt": "513180", "gold": "518880"}
C_NAV, C_HOLD, C_IDX = "#7b52ab", "#8a8a8a", "#5b6b7a"


def nav_series(hold, px, fee=None):
    """与 `metrics` **同一记账**（h[t] 赚 t 日收益 / 赎回费见 `cost_series` / 空仓吃货基）-> 净值。"""
    h = hold.reindex(px.index).fillna(0.0).astype(float).clip(0.0, 1.0)
    ret = px.pct_change().fillna(0.0)
    d = h.diff().fillna(h)
    if fee is None:
        cost = cost_series(h, px.index)
    elif isinstance(fee, tuple):
        cost = d.clip(lower=0.0) * fee[0] + (-d.clip(upper=0.0)) * fee[1]
    else:
        cost = d.abs() * fee
    r = h * ret + (1.0 - h) * CASH_D - cost
    return (1.0 + r).cumprod()


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def grid(detail, out, head, foot, ncol=4):
    """七腿总览图：每腿一格，**同轴叠加四条净值曲线**（都从窗口首日归 1）：

    - **基准策略**：买入持有（灰线，不计费）；
    - **波动层策略**：买入持有 × 逐标冻结的自适应波动层系数（蓝线，显式重开）；
    - **最优单体策略**：阶段一 ★1（橙线）；
    - **最优组合策略**：阶段二采纳项（紫线；沿用 ★1 时画虚线区分）。

    四条都先锁仓再记账，与标题数字/正文表同尺同源；图例标注各策略今日持仓。右下空格放
    Δ夏普排序（**最优组合 vs 基准，选择段口径**）。采用项 = `detail[leg]["best"]`（过双闸门）
    否则 `detail[leg]["ev"][0]`（★1），与报告 §落地汇总 同一条规则，不在这里重排座次。
    """
    plt = _plt()
    import matplotlib.dates as mdates

    C_LAYER, C_SOLO, C_COMB = "#4c78a8", "#de8540", "#7b52ab"
    order = [leg for leg in NAMES if leg in detail]
    nrow = int(np.ceil(len(order) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.9 * nrow + 1.6))
    axes = np.atleast_1d(axes).ravel()

    rows, spans = [], []
    for ax, leg in zip(axes, order):
        d = detail[leg]
        px = d["px"]
        cut = d["cut"]
        bh_hold = pd.Series(1.0, index=px.index)
        layer_hold = step(bh_hold * adaptive_vol_layer(px, leg))
        solo_hold = d["ev"][0][1]                    # ★1（run 里已 step）
        if d.get("best"):
            comb_hold, label = d["best"][1], d["best"][0]
            inherited = False
        else:
            comb_hold, label = solo_hold, d["ev"][0][0]
            inherited = True
        # 表里的 "S1 V3 BOLL" 是候选序号，图上只写策略名；叠加候选无空格则原样显示
        if label[:1] == "S" and label[1:2].isdigit() and " " in label:
            label = label.split(" ", 1)[1]

        def _nav(hold):
            hh = lock(hold, px)
            nv = nav_series(hh, px)
            return hh, nv / nv.iloc[0]

        _, bh_nav = _nav(bh_hold)
        _, layer_nav = _nav(layer_hold)
        _, solo_nav = _nav(solo_hold)
        comb_held, comb_nav = _nav(comb_hold)
        # 选择段口径（与正文表 f = evaluate()[0] 一致）；Δ夏普 = 最优组合 − 基准
        comb_sel = evaluate(comb_hold, px, cut)[0] or {}
        base_sel = evaluate(bh_hold, px, cut)[0] or {}
        s1, s2 = comb_sel.get("sharpe", np.nan), base_sel.get("sharpe", np.nan)
        dsh = s1 - s2
        expo = float(comb_held.mean())
        rows.append((leg, label, comb_sel, base_sel, dsh, expo))
        spans.append((px.index[0], px.index[-1]))

        ax.plot(bh_nav.index, bh_nav.to_numpy(), color=C_HOLD, lw=1.05,
                label=f"基准 {float(bh_hold.iloc[-1]):.0%}")
        ax.plot(layer_nav.index, layer_nav.to_numpy(), color=C_LAYER, lw=1.05,
                label=f"波动层 {float(lock(layer_hold, px).iloc[-1]):.0%}")
        ax.plot(solo_nav.index, solo_nav.to_numpy(), color=C_SOLO, lw=1.1,
                label=f"单体 {float(lock(solo_hold, px).iloc[-1]):.0%}")
        ax.plot(comb_nav.index, comb_nav.to_numpy(), color=C_COMB, lw=1.5,
                ls="--" if inherited else "-",
                label=f"组合 {float(comb_held.iloc[-1]):.0%}")
        ax.axhline(1.0, color="#cccccc", lw=0.7, ls=":")
        ax.set_title(f"{NAMES[leg]}（{CODES[leg]}）\n"
                     f"采用 {label}  {fmt(comb_sel.get('ann'))} / 回撤 {fmt(comb_sel.get('mdd'))} / 夏普 {s1:.2f}\n"
                     f"基准 {fmt(base_sel.get('ann'))} / 回撤 {fmt(base_sel.get('mdd'))} / 夏普 {s2:.2f}"
                     f" · Δ夏普 {dsh:+.2f}",
                     fontsize=8.6, loc="left", color="#1b2b3a")
        ax.set_ylabel("净值（起点 = 1）", fontsize=8.2)
        ax.grid(ls="--", lw=0.5, alpha=0.3)
        ax.tick_params(labelsize=7.6)
        span_y = (px.index[-1] - px.index[0]).days / 365.25
        ax.xaxis.set_major_locator(mdates.YearLocator(
            base=5 if span_y > 15 else (2 if span_y > 8 else 1)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.set_xlim(px.index[0], px.index[-1])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if leg == order[0]:
            ax.legend(fontsize=6.6, frameon=False, loc="upper left", ncol=2)

    spare = list(axes[len(order):])
    if spare:
        ax = spare[0]
        ax.axis("off")
        rank = sorted(rows, key=lambda x: -x[4])
        lines = ["Δ夏普排序（最优组合 vs 基准，选择段）", ""]
        for i, (leg, _lab, _f1, _f2, dsh, expo) in enumerate(rank, 1):
            verdict = "净增益" if dsh >= 0.10 else ("≈噪声" if dsh >= 0 else "负贡献")
            lines.append(f"{i}. {NAMES[leg]:6s} {dsh:+.2f}  仓位 {expo:>3.0%}  {verdict}")
        ax.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", fontsize=8.2,
                color="#1b2b3a", linespacing=1.75, transform=ax.transAxes)
        for a in spare[1:]:
            a.axis("off")

    first = min(s[0] for s in spans)
    last = max(s[1] for s in spans)
    fig.suptitle(f"{head}（{first.date()} ~ {last.date()}，各腿起点归 1；样本较短的腿从自身首根起）",
                 x=0.012, ha="left", y=0.985, fontsize=13.5, color="#1b2b3a", weight="bold")
    fig.text(0.012, 0.014, foot, fontsize=7.4, color=C_IDX, linespacing=1.5, va="bottom")
    fig.subplots_adjust(left=0.045, right=0.99, top=0.885, bottom=0.125,
                        hspace=0.52, wspace=0.24)
    fig.savefig(out, dpi=125, facecolor="white")
    plt.close(fig)
    print("图:", out)
    for leg, label, f1, _f2, dsh, expo in sorted(rows, key=lambda x: -x[4]):
        print(f"  {NAMES[leg]:8s} {label[:22]:22s} 年化 {fmt(f1.get('ann'))} "
              f"夏普 {f1.get('sharpe', float('nan')):5.2f}  Δ夏普 {dsh:+.2f}  仓位 {expo:.0%}")


# ---------------------------------------------------------------- 候选（参数事先固定）
def vol_cap(px, tv=0.20, win=20, dead=0.05, gap=5):
    """复用 v2/v3 的波动上限机制（不是重新拟合）：σ 高时压仓位。"""
    vol = px.pct_change().rolling(win, min_periods=win).std() * math.sqrt(TD)
    raw = (tv / vol).clip(upper=1.0).shift(1)
    out = np.zeros(len(raw))
    cur, last = 0.0, -10 ** 9
    for i, v in enumerate(raw.to_numpy(dtype=float)):
        if np.isfinite(v) and (i - last) >= gap and abs(v - cur) >= dead - 1e-12:
            cur, last = float(v), i
        out[i] = cur
    return pd.Series(out, index=px.index)


def rotating(holds, px, look=252):
    """月末切到「过去 252 日同尺夏普」最高的一条；决策日收盘已知 → 次日起生效。"""
    rets = {}
    for k, h in holds.items():
        hh = h.reindex(px.index).fillna(0.0)
        d = hh.diff().fillna(hh)
        rets[k] = (hh * px.pct_change().fillna(0.0) + (1 - hh) * CASH_D
                   - cost_series(hh, px.index))
    idx = px.index
    ends = {idx[i] for i in range(len(idx) - 1)
            if (idx[i].year, idx[i].month) != (idx[i + 1].year, idx[i + 1].month)}
    keys = list(holds)
    cur, out = keys[0], np.zeros(len(idx))
    for i, day in enumerate(idx):
        if day in ends and i >= look:
            scores = {}
            for k in keys:
                r = rets[k].iloc[i - look + 1:i + 1]
                v = float(r.std() * math.sqrt(TD))
                scores[k] = (float((1 + r).prod() ** (TD / look) - 1) - CASH_ANNUAL) / v if v > 0 else -np.inf
            cur = max(scores, key=scores.get)
        out[i] = float(holds[cur].iloc[i])
    return pd.Series(out, index=idx).shift(1).fillna(float(holds[cur].iloc[0]))


def switch_ma(h_hi, h_lo, px, ma=200):
    """MA200 上方用 ★1，下方用平均仓位最低的一条；闸门 shift(1) 防前视。"""
    gate = (px > px.rolling(ma).mean()).astype(float).shift(1).fillna(1.0)
    return (h_hi * gate + h_lo * (1.0 - gate)).clip(0.0, 1.0)


# 用户指定采用：**即使未过双闸门也采用**，报告与落地表里标「用户指定」。
# key = 腿，value = 候选名前缀（空格前那段）：E2 / EQ_V12_V10。
# 2026-12-11 用户把标普500 从 EQ13(V12+V9) 改为 EQ_V12_V10(V12+V10)。
FORCE_ADOPT = {"a500": "E2", "spx": "EQ_V12_V10"}


def adaptive_vol_layer(px, leg, decision=False):
    """v10_vol_layer 口径的自适应波动层仓位（叠加候选用，显式开启、不受环境变量关闭）。

    与 `v10_vol_layer.state_daily` + `Engines.hold('v10')` 同源同口径：
    `min(1, TV(ER20) / vol20)`、逐腿两档 TV、10pp 幅度死区 + 5 日时间死区、
    决策后 T+2 生效。这里直接用 `_adaptive_vol` 复算，避免 `XALPHA_VOL_LAYER_OFF=1`
    把「叠加波动层」这一候选本身也一起关掉。

    `decision=False`（默认，兼容既有调用）→ T+2 生效后的「t 日收益对应仓位」（两次 shift）；
    `decision=True` → 最新收盘做出的决策（未 shift），供每日报告取「今日目标」。
    """
    full = vdata.series_for_leg(leg).dropna().astype("float64")
    v = av.vol_series(full, win=20)
    tv = av.tv_series(full, leg=leg, adaptive=True)
    raw = (tv / v).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0).fillna(1.0)
    tgt = av.deadzone(raw, dead=0.10, gap=5, init=1.0)
    idx = pd.DatetimeIndex(px.index)
    dec = tgt.reindex(idx).ffill().fillna(1.0).clip(0.0, 1.0)
    if decision:
        return dec
    return dec.shift(1).fillna(1.0).shift(1).fillna(1.0).clip(0.0, 1.0)


def golden_cross_layer(px, leg, eng):
    """v7 的日频金叉/离场闸门（波动层关闭）→ t 日收益对应的 0/1 仓位序列。"""
    return eng.hold("v7", leg, px)


def candidates(holds, px, eng=None, leg=None):
    """组合候选。`eng` + `leg` 给定后会追加跨信号族等权与两条叠加候选。"""
    ks = list(holds)[:3]
    h1, h2, h3 = (holds[ks[i]] for i in range(3))
    out = [(f"S{i + 1} {TOP3_LABEL[ks[i]]}", holds[ks[i]]) for i in range(3)]
    out += [
        ("E2 前二等权融合", ((h1 + h2) / 2.0).clip(0.0, 1.0)),
        ("E3 前三等权融合", ((h1 + h2 + h3) / 3.0).clip(0.0, 1.0)),
        # 指定两腿等权（2026-12-10 用户要求加的一条）：★1 与 ★3 等权 —— 跨信号族分散，
        # 但刻意跳过 ★2（同为趋势族时分散价值低）。
        ("EQ13 一三名等权（★1+★3）", ((h1 + h3) / 2.0).clip(0.0, 1.0)),
    ]
    # 2026-12-11 用户要求：标普/纳指再固定加两条 V12 与另一条波动层的等权。
    # 这两支不依赖当轮前三（V10/V9 可能没进前三），直接从原生引擎取；三个窗口同候选集。
    if eng is not None and leg in ("ndx", "spx"):
        def _h(key):
            return holds[key] if key in holds else eng.hold(key, leg, px)
        out += [
            ("EQ_V12_V10 等权（V12+V10）", ((_h("v12") + _h("v10")) / 2.0).clip(0.0, 1.0)),
        ]
    out += [
        ("MIN2 双确认", pd.Series(np.minimum(h1, h2), index=px.index)),
        ("MAX2 任一在场", pd.Series(np.maximum(h1, h2), index=px.index)),
        ("ROT 月末轮动(252d)", rotating({k: holds[k] for k in ks}, px)),
        # TV 上限的「刻度」事先固定三档，一起列出来：目标波动 20% / 15% / 10%
        # （10% 与 V5/V12/V10 自己那层同刻度，20% 是 v2/v3 的既有参数）。
        ("E2×TV20 波动上限", ((h1 + h2) / 2.0 * vol_cap(px, 0.20)).clip(0.0, 1.0)),
        ("E2×TV15 波动上限", ((h1 + h2) / 2.0 * vol_cap(px, 0.15)).clip(0.0, 1.0)),
        ("E2×TV10 波动上限", ((h1 + h2) / 2.0 * vol_cap(px, 0.10)).clip(0.0, 1.0)),
    ]
    lo_key = min(ks, key=lambda k: float(holds[k].mean()))
    if lo_key != ks[0]:
        out.append((f"SW MA200→{TOP3_LABEL[lo_key]}", switch_ma(h1, holds[lo_key], px)))
    # 2026-12-16 用户要求增加的两项叠加候选：在 ★1 之上分别叠一层 v10 自适应波动层、
    # 叠一层 v7 日频金叉/离场闸门（v7 自身的自适应波动层在对比口径下关闭）。
    if eng is not None and leg is not None:
        out += [
            ("S1×V10波动层", (h1 * adaptive_vol_layer(px, leg)).clip(0.0, 1.0)),
            ("S1×V7金叉", (h1 * golden_cross_layer(px, leg, eng)).clip(0.0, 1.0)),
        ]
    return out


# ---------------------------------------------------------------- 报告
def fmt(x, kind="pct"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x * 100:+.2f}%" if kind == "pct" else f"{x:.2f}"


def run(tops=None, eng=None, years=None, write=True, out_md=None, out_png=None):
    """第二段：在**本轮挑出的前三**之上找组合/叠加候选。

    `tops` = `{leg: [(key, label), ...]}`（前三，顺序有意义：E2/MIN2 只取前两条），
    由 `_pick.run()` 选出；不给就退回模块里的 `TOP3`（部署时点的旧基线，仅单独跑本文件时用）。
    `years` 给定 → N 年窗口（如 5y；价格先截窗再算信号）。返回 md 正文。
    """
    global TOP3_LABEL, TOP3
    tops = tops or TOP3
    TOP3 = tops
    TOP3_LABEL = {}
    for leg, rows in tops.items():
        for k, lab in rows:
            TOP3_LABEL[k] = lab
    eng = eng or Engines()
    L = [
        "## 4. 前三之上：能不能再往前推一步（组合 / 叠加）",
        "",
        f"> 生成 {pd.Timestamp.now():%Y-%m-%d}。基线取**本周第一大节选出的前三名**"
        "（同一把尺子：7 日锁仓 + 10pp 阈值 + 300 根预热），"
        "逐日权重来自各变种**原生引擎**，不重写规则、不复用旧研究的近似函数。"
        + (f"窗口 = 各腿最近 {years} 年。" if years else "窗口 = 各腿全历史。"),
        "",
        "## 0. 口径与判定",
        "",
        "- **研究对比口径（2026-12-16 用户指定）**：各引擎自带的自适应波动层统一关闭"
        "（`XALPHA_VOL_LAYER_OFF=1`），让 v2/v3/v5/v7/v12 回到未叠波动层的原始信号后再比较；"
        "v10 本身即波动层，关闭后退化为恒满仓（等同买入持有）。"
        "组合段另列 `S1×V10波动层`（显式重开 v10 自适应波动层）与 `S1×V7金叉`"
        "（只取 v7 日频金叉/离场）两条叠加候选。",
        "- 价格：`data.series_for_leg()`（六腿真实指数 + 黄金 518880）；统一预热 "
        f"{WARMUP} 根，选择段 {CUT:.0%}（打分排名） / 留出段 {1 - CUT:.0%}（第二道闸门）；"
        "信号在全历史算好再对齐窗口。",
        f"- 执行层（2026-12-10 用户指定）：**{FEE_SHORT_DAYS} 个自然日锁仓** —— 不满期份额"
        f"不许卖、卖单 FIFO 顺延到满期，申购免费、满 {FEE_SHORT_DAYS} 天赎回免费、无佣金滑点"
        f"（`strategies/_exec_gate.py`，与第一段同尺）；破锁才收 {FEE_REDEEM:.1%}；"
        f"空仓货基 {CASH_ANNUAL:.2%}；T 日收盘决策 → T+1 收益"
        "（V9/V10 按引擎自身的 T+2 语义换算成「当日收益对应仓位」后再同尺）。",
        f"- **执行层幅度阈值 {STEP:.0%}**（2026-12-03 起）：`|目标仓位 − 当前持仓| ≥ {STEP:.0%}` "
        "才换仓，小偏差维持原仓；**不设时间冷却**（动作够大当天就执行，不会被「刚调过」拖住）。"
        "单腿与候选**一律**套同一阈值，基线因此也换了口径，所以「基线 vs 候选」仍是同尺比较。",
        "- **基线 = 本周第一大节选出的 ★1**（同一把尺子、同一窗口）。合并流程后不再有"
        "「部署时点旧基线」：前三名每轮都随产物重算，E2/MIN2/SW 的定义跟着当轮前三走。"
        "落地交易口径直接取本报告的「落地汇总」：板块2 `vol_full` 卡改读 "
        "`leg_rank_v2/layer_on/_daily_report.json` 与 `layer_off/_daily_report_off.json` 的每日重算产物（随每日操作刷新到最新已收盘）。",
        "- 阈值前的同一批数字见本文件的上一版（git 历史）；"
        "阈值主要削掉小仓位的细碎调整（科创50 / 黄金 / 美股波动层），对 0/1 型信号的策略几乎无影响。",
        "- 引擎隔离：`pipeline/intraday_preview.py::_isolated` 范式，import 与调用都在隔离上下文里"
        "（V12 `engine.py:296` 在调用时二次 `import data` 且有 fail-fast 断言）。",
        f"- **★ = 选择段（前 {CUT:.0%}）夏普 ≥ 当前 ★1 + 0.02，且留出段（后 "
        f"{1 - CUT:.0%}）夏普 ≥ ★1 留出段 + 0.02**。"
        "两段都设 0.02 门槛：只赢 0.00x 属舍入级噪声。选择段赢、留出段输的标 `选择段↑·留出段↓`，"
        "视为过拟合，不采纳。留出段每轮只判一次、不据此回头调参。",
        "- 候选全部无参数或单固定参数（E2/E3 等权、双确认、月末 252 日轮动、MA200 切换、"
        "TV10/15/20 三档上限、叠加 V10 波动层 / V7 金叉），不做网格搜索；"
        "TV 三档并列报出，避免事后只挑最好的那档。",
        "- **毛夏普 = 完全不计费**：与净夏普并排看，能分辨「信号更准」还是只是「换手少、省了费」。"
        "若净夏普赢而毛夏普输，那不是策略进步，是成本会计。",
        "",
        "### 引擎加载自检（原生费率 · 统一 300 根预热窗口）",
        "",
        "> 只验证「引擎加载无误、量级对得上」：本表用**各引擎真实费率档**，但仍统一截 300 根预热，"
        "故与本报告第一段各自原生起点的数字会有差距（尤其短样本腿）。**不参与候选比较**。"
        f"最后一列是同一持仓加执行层 {STEP:.0%} 阈值后的同尺夏普 —— 两列之差就是「阈值对这条腿的削峰程度」。",
        "",
        "| 腿 | 策略 | 年化(原生费率) | 回撤(原生费率) | 夏普(原生费率) | 夏普(同尺+10pp 阈值) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    checks, sections = [], []
    detail, wins = {}, []
    for leg, rows in tops.items():
        # 不足 3 条（阶段一双闸门后会出现，如纳指只剩恒持、黄金只剩 2 条）：组合候选
        # E2/E3/MIN2 需要三条腿，构造不了，按规则沿用 ★1。但**仍要写进 `detail`** ——
        # 落地卡 `_daily_positions.py` 与「七条腿全列」的汇总表都按它出，漏一条会让
        # 板块1 的永久组合卡缺腿报错。
        thin = len(rows) < 3
        px_full = vdata.series_for_leg(leg).dropna().astype("float64")
        if len(px_full) <= WARMUP + 120:
            continue
        # 统计窗口只用来切选择段/留出段；信号在**全历史**上算完再对齐窗口
        px = px_full.iloc[WARMUP:]
        if years:
            w0 = px.index[-1] - pd.DateOffset(years=int(years))
            px = px.loc[px.index >= w0]
            if len(px) < 250:
                print(f"  [WARN] {NAMES[leg]} 窗口不足 {years} 年，跳过")
                continue
        cut = px.index[int(len(px) * CUT)]
        if thin:
            key0, lab0 = rows[0]
            h0 = (pd.Series(1.0, index=px.index) if key0 == "BH"
                  else eng.hold(key0, leg, px_full).reindex(px.index).fillna(0.0))
            h0 = step(h0)
            f0, p0 = evaluate(h0, px, cut)
            detail[leg] = dict(rows=rows, ev=[(lab0, h0, f0, p0)], base_f=f0, base_p=p0,
                               best=None, passed=[], cut=cut, px=px, pub=[None], forced=None)
            sections += ["", f"## {NAMES[leg]} —— 当前 ★1：{lab0}", "",
                         f"可参赛策略只有 {len(rows)} 条（不足 3 条），按规则**不构造组合**，沿用 ★1。"
                         f"同尺：夏普 {f0['sharpe']:.2f} / 年化 {fmt(f0['ann'])} / 回撤 "
                         f"{fmt(f0['mdd'])}，留出段 {p0['sharpe']:.4f}；样本 "
                         f"{px.index[0].date()} ~ {px.index[-1].date()}。", ""]
            print(f"  [WARN] {NAMES[leg]} 可参赛策略不足 3 条（{len(rows)}），沿用 ★1、不构造组合")
            continue
        holds = {}
        for key, label in rows:
            # 买入持有也可能进前三（长牛腿）：它没有引擎，直接用恒 100% 仓位
            # 其余候选：全历史算信号再对齐到统计窗口（窗口起点为延续仓位）
            holds[key] = (pd.Series(1.0, index=px.index) if key == "BH"
                          else eng.hold(key, leg, px_full).reindex(px.index).fillna(0.0))
        # 自检：用各引擎原生费率近似复现（仅验证加载，不参与候选比较）。
        # 不再写死「已发布夏普」—— 前三每轮都在变，写死的数字会在产物更新后静默说谎。
        pub = [None] * len(rows)
        for i, (key, label) in enumerate(rows):
            nat = 0.0 if key == "BH" else native_fee(key, leg, eng)
            m = metrics(holds[key], px, fee=nat)
            ms = metrics(step(holds[key]), px)
            checks.append(f"| {NAMES[leg]} | {label} | {fmt(m['ann'])} | {fmt(m['mdd'])} | "
                          f"{m['sharpe']:.2f} | {ms['sharpe']:.2f} |")
        # 同尺比较：每个序列（单腿 + 组合候选）都先过执行层幅度阈值，再算指标
        cands = candidates(holds, px, eng=eng, leg=leg)
        ev = []
        for label, h in cands:
            h = step(h)
            f, p = evaluate(h, px, cut)
            ev.append((label, h, f, p))
        base_f, base_p = ev[0][2], ev[0][3]
        passed = []
        for label, h, f, p in ev[3:]:
            if (f["sharpe"] >= base_f["sharpe"] + GATE
                    and p["sharpe"] >= base_p["sharpe"] + POST_GATE):
                passed.append((label, h, f, p))
        best = max(passed, key=lambda x: x[2]["sharpe"]) if passed else None
        # 用户指定采用（优先于双闸门结论）：未过闸门也照用，但要如实标注
        forced = FORCE_ADOPT.get(leg)
        forced_row = None
        if forced:
            forced_row = next((x for x in ev if x[0].split(" ")[0] == forced), None)
            if forced_row is not None:
                best = forced_row
        passed_names = {x[0] for x in passed}
        detail[leg] = dict(rows=rows, ev=ev, base_f=base_f, base_p=base_p,
                           best=best, passed=passed, cut=cut, px=px, pub=pub,
                           forced=(forced_row[0] if forced_row else None))
        if best:
            wins.append((leg, best))
        sections += ["", f"## {NAMES[leg]} —— 当前 ★1：{rows[0][1]}", "",
                     f"同尺基线（★1）：夏普 {base_f['sharpe']:.2f} / 年化 {fmt(base_f['ann'])} / "
                     f"回撤 {fmt(base_f['mdd'])}，留出段 {base_p['sharpe']:.4f}；"
                     f"样本 {px.index[0].date()} ~ {px.index[-1].date()}（{len(px)} 根，留出段自 {cut.date()}）。", "",
                     "| 候选 | 年化 | 回撤 | 选择段夏普 | 毛夏普 | 留出段夏普 | Calmar | 平均仓位 | 调仓/年 | 判定 |",
                     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for label, _h, f, p in ev:
            if f is None or p is None:
                sections.append(f"| {label} | — | — | — | — | — | — | — | — | — | 样本不足 |")
                continue
            gross = metrics(_h, px, fee=0.0)
            _fl = detail[leg].get("forced")
            star = ("**★ 采用（用户指定）**" if _fl and label == _fl else
                    "**★ 超越（最佳）**" if best and label == best[0] else
                    "★ 超越" if label in passed_names else
                    "选择段↑·留出段↓" if f["sharpe"] >= base_f["sharpe"] + GATE else "—")
            sections.append(f"| {label} | {fmt(f['ann'])} | {fmt(f['mdd'])} | {f['sharpe']:.2f} | "
                            f"{gross['sharpe']:.2f} | {p['sharpe']:.2f} | {f['calmar']:.2f} | "
                            f"{f['expo']:.0%} | {f['tpy']:.1f} | {star} |")
        if best and _fl:
            g_base = metrics(ev[0][1], px, fee=0.0)["sharpe"]
            g_best = metrics(best[1], px, fee=0.0)["sharpe"]
            ok = ("并通过双闸门" if best[0] in passed_names
                  else "**未过双闸门**（留出段夏普不足）")
            sections += ["", f"> **采用项（用户 2026-12-10 指定）：{_fl}** —— 选择段夏普 "
                         f"{base_f['sharpe']:.2f} → **{best[2]['sharpe']:.2f}**，留出段 "
                         f"{base_p['sharpe']:.4f} → **{best[3]['sharpe']:.4f}**，年化 "
                         f"{fmt(base_f['ann'])} → {fmt(best[2]['ann'])}，回撤 "
                         f"{fmt(base_f['mdd'])} → {fmt(best[2]['mdd'])}；{ok}。毛夏普 "
                         f"{g_base:.2f} → {g_best:.2f}，换手 {base_f['tpy']:.1f} → "
                         f"{best[2]['tpy']:.1f} 次/年。"]
        elif best:
            others = [x[0] for x in passed if x[0] != best[0]]
            g_base = metrics(ev[0][1], px, fee=0.0)["sharpe"]
            g_best = metrics(best[1], px, fee=0.0)["sharpe"]
            attr = ("**信号效应为主**" if g_best > g_base + 0.02 else
                    "**主要是成本效应**（毛夏普没有更高，净夏普靠换手下降换来）")
            sections += ["", f"> **找到超越项：{best[0]}** —— 选择段夏普 {base_f['sharpe']:.2f} → "
                         f"**{best[2]['sharpe']:.2f}**，留出段 {base_p['sharpe']:.4f} → "
                         f"**{best[3]['sharpe']:.4f}**，年化 {fmt(base_f['ann'])} → "
                         f"{fmt(best[2]['ann'])}，回撤 {fmt(base_f['mdd'])} → {fmt(best[2]['mdd'])}。",
                         f"> 归因：毛夏普 {g_base:.2f} → {g_best:.2f}，换手 "
                         f"{base_f['tpy']:.1f} → {best[2]['tpy']:.1f} 次/年 —— {attr}。"
                         + (f"另有 {'、'.join(others)} 也通过双闸门。" if others else "")]
        else:
            top = max(ev[3:], key=lambda x: x[2]["sharpe"])
            sections += ["", f"> 无候选通过双闸门。最佳候选 **{top[0]}**：夏普 "
                         f"{top[2]['sharpe']:.2f}（基线 {base_f['sharpe']:.2f}，差 "
                         f"{top[2]['sharpe'] - base_f['sharpe']:+.2f}），留出段 "
                         f"{top[3]['sharpe']:.2f}（基线 {base_p['sharpe']:.2f}）。"]
        sections.append("")

    L += checks
    L += sections
    L += ["## 汇总", "",
          f"七条腿中 **{len(wins)} 条**换用组合（含用户指定项，标「用户指定」）：", "",
          "| 标的 | 当前 ★1（选择段夏普） | 采用项 | 新夏普 | 留出段 新 vs 旧 |",
          "|---|---:|---|---:|---|"]
    for leg, best in wins:
        d = detail[leg]
        others = [x[0] for x in d["passed"] if x[0] != best[0]]
        tag = "（用户指定）" if d.get("forced") else ""
        L.append(f"| {NAMES[leg]} | {d['rows'][0][1]}（{d['base_f']['sharpe']:.2f}） | "
                 f"**{best[0]}**{tag}" + (f"（另：{'、'.join(others)}）" if others else "") + " | "
                 f"**{best[2]['sharpe']:.2f}** | "
                 f"{best[3]['sharpe']:.2f} vs {d['base_p']['sharpe']:.2f} |")
    if not wins:
        L.append("| — | — | 无 | — | — |")
    # 落地口径：把「前三名 + 超越项」压成一张照做的清单（七条腿全列，不只列赢家）
    L += ["", "## 落地汇总：七条腿当前用哪支（含超越项）", "",
          "上表只列「能赢的」，本表给**每条腿该用哪一支**：用户指定项优先（标「用户指定」），"
          "其次过双闸门的腿用超越项，其余沿用 ★1。"
          "年化 / 回撤 / 选择段夏普 / 留出段夏普全部为本次同尺重算值（"
          f"{FEE_SHORT_DAYS} 个自然日锁仓、破锁才收 {FEE_REDEEM:.1%}、空仓 1.40%、预热 "
          f"{WARMUP} 根），与第一段的原生费率数字不可逐位对账。"
          "落地卡见 `strategies/vol_legs/research/leg_rank_v2/comparison/_comparison_report.md`（板块2 全期口径，每日重算）。", "",
          "| 标的 | 当前采用 | 相对 ★1 | 年化 | 回撤 | 选择段夏普 | 留出段夏普 |",
          "|---|---|---|---:|---:|---:|---:|"]
    for leg, d in detail.items():
        if d["best"]:
            name = d["best"][0]
            m, p = d["best"][2], d["best"][3]
            kind = "**用户指定**" if d.get("forced") else "**超越项**"
            rel = f"{kind}（{d['base_f']['sharpe']:.2f} → {m['sharpe']:.2f}）"
        else:
            name = d["rows"][0][1]
            m, p = d["base_f"], d["base_p"]
            rel = "—（无超越项，保持 ★1）"
        L.append(f"| {NAMES[leg]} | {name} | {rel} | {fmt(m['ann'])} | {fmt(m['mdd'])} | "
                 f"{m['sharpe']:.2f} | {p['sharpe']:.2f} |")
    L += ["",
          "> 落地形态见上表「当前采用」列。TV 上限按目标波动分三档并列报出："
          "**TV20** = v2/v3 的既有参数，**TV10** = 与 V5/V12 自身那层同刻度，TV15 居中 —— "
          "三档都是事先固定的单参数，不做网格。",
          "> 注意留出段夏普不宜与选择段整体直接比高低（留出段覆盖的行情阶段不同），"
          "**只能横向比同一行的新旧**，不能跨腿比高低。"]
    L += ["", "## 结论与边界", "",
          "1. **候选是「组合/叠加」，不是新信号源**：E2/E3、双确认、轮动、MA200 切换、TV 上限"
          "用的全是前三名已有的择时信息。能赢说明『怎么把已有的好策略放在一起』还有空间；"
          "不能赢说明当前 ★1 在这条腿上已经贴着这组规则的边界。",
          "2. **同尺成本会压低所有数字**：新的赎回费口径（持有不足 7 日 1.5%、满 7 日免费）"
          "对**高换手**策略（V12 约 96 次/年、V13 的 5bp 原生档）比原来的固定 10bp 更狠，"
          "对被反复收割的 0/1 策略尤其如此 —— 这是场外基金的真实成本，不是假设。"
          "所以自检表的『同尺夏普』会低于第一段的原生含费数字。"
          "**同尺内基线 vs 候选的比较仍成立**，但绝对数不要跨报告对账。",
          "3. **短样本腿要打折看**：科创50 / 恒生科技只有约 6 年，留出段 30% 只有 1.5~2 年；"
          "这两条腿上的任何 ★ 置信度都低于长样本腿，两道闸门都要看留出段能否复现。",
          "4. **净夏普赢不等于信号更准**：看毛夏普列。若毛夏普没升而净夏普升，增益全部来自"
          "换手下降省下的费用 —— 这类改进在**原生低费率通道**（如 V13 的 5bp）里会消失，"
          "不能当成策略本身的进步。逐腿结论已自动标注归因。",
          "5. **轮动与切换有过拟合风险**：ROT 的 252 日、SW 的 MA200 都是事先固定的常用值，"
          "不是扫出来的；但换一个 lookback 就可能翻号，采纳前应做邻域检验。",
          "6. **A500 含 2005~2024 指数公司回溯模拟值**，其行应作『有前视偏差的上界』读。",
          f"7. **执行层 {STEP:.0%} 阈值是执行约束，不是策略改进**：它只把「偏离不足 {STEP:.0%} 的微调」"
          "压掉，不改变信号判定。因此换手显著下降是必然结果，夏普的增减来自路径差异（小仓位不再被反复"
          "收割、但升仓会晚一步）。阈值前后的换手列可直接对照；若某腿夏普下降超过 0.05，说明它的收益"
          "依赖连续微调，那么该腿的「最优项」本身就不该按日频微调落地。",
          "",
          "> 机械规则输出，非投资建议。"]
    md = "\n".join(L) + "\n"
    if write:
        with io.open(out_md or OUT, "w", encoding="utf-8") as f:
            f.write(md)
        print("WROTE", out_md or OUT)
        grid(detail, out_png or OUT_PNG,
             f"各腿最优策略 · 七腿总览（{'近 ' + str(years) + ' 年' if years else '全历史'}）",
             f"口径：7 个自然日锁仓（不满期份额不卖、FIFO 顺延，破锁才收 {FEE_REDEEM:.1%}）、"
             f"空仓货基 1.40%、T 日收盘决策 → T+1 收益、执行层 {STEP:.0%} 幅度阈值 ｜ "
             "灰线 = 基准（买入持有）/ 蓝线 = 波动层 / 橙线 = 最优单体 / 紫线 = 最优组合（沿用单体时虚线）"
             " ｜ 采用项取自本报告「落地汇总」 ｜ 机械规则输出，非投资建议")
    for leg, best in wins:
        d = detail[leg]
        print(f"  {NAMES[leg]:8s} {d['base_f']['sharpe']:.2f} -> {best[0]} {best[2]['sharpe']:.2f} "
              f"(post {best[3]['sharpe']:.2f} vs {d['base_p']['sharpe']:.2f})")
    for leg, d in detail.items():
        if leg not in [x[0] for x in wins]:
            print(f"  {NAMES[leg]:8s} {d['base_f']['sharpe']:.2f} | no beat")
    return md, detail


def main():
    """单独跑第二段（用模块里的旧 `TOP3` 基线），兼容历史用法。"""
    run()


if __name__ == "__main__":
    main()
