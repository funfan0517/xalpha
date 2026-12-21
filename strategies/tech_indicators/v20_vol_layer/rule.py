# -*- coding: utf-8 -*-
"""V20 · 自适应波动层（参数权威源）· 标的 = tech_indicators 家族第三类 A 股行业主题 31 只 ETF。

**来源**：`strategies/vol_legs/v10_vol_layer/` 的整套副本（2026-12-16 按用户要求复制进
技术指标家族，编号 V20）。**唯一改动是标的池与数据来源**（其余规则、阈值、死区、时序、
成本口径一律照搬 V10，见本目录 README §0）：

| 项 | v10_vol_layer（源） | v20_vol_layer（本变种） |
|---|---|---|
| 标的 | `rule.LEG_ORDER` 七腿（A股/美股指数 + 黄金 ETF） | `../_pool.py` = `data/reference/_universe.md` 第三类「A股行业主题」**31 只场内 ETF** |
| 价格 | 各腿真实指数收盘（美元指数 / 黄金 518880） | **场内 ETF 前复权收盘**（家族共享 `data/market/_long_klines.json`） |
| 刷新 | `refresh_global_index()` 走 `_idxcache` | 走家族 `data/tools/_refresh_data.py::ensure_fresh()`（15:05 前不写当日半成品 bar） |
| 逐腿两档 | 七腿已标定（`TV_BY_LEG`） | **清空**：31 只新标的未标定，全部用全局 `TV`/`TV_LOW`；按 §0.2 步骤 2 扫档后才写覆盖 |

⚠ 本变种是**未标定**副本：全局 20%/10% 是 V10 的默认起点，不是 31 只 ETF 的最优档。
正式启用前按 README §0.2 跑 `research/probe_tv_grid_303040/` 逐标的标定并写入 `vol_layer.TV_BY_LEG`。
按 AGENTS.md §9，新变种 `daily.enabled=false`，不进每日操作报告。

机械规则输出，非投资建议。
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))          # v20_vol_layer/
_PARENT = os.path.dirname(_HERE)                             # strategies/tech_indicators/
_STRAT = os.path.dirname(_PARENT)                            # strategies/
_ROOT = os.path.dirname(_STRAT)                              # 仓库根
for _p in (_STRAT, _ROOT, _PARENT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pool  # noqa: E402  家族唯一池定义（data/reference/_universe.md 第三类）

# ---------------------------------------------------------------- 标的（家族池，31 只 ETF）
ROWS = _pool.rows()
LEG_ORDER = [r["code"] for r in ROWS]                        # 31 只场内代码
NAMES = {r["code"]: (r.get("inner_name") or r.get("off_name") or r["code"]) for r in ROWS}
# LEGS 保持 V10 的形状：leg -> {name, ...}；key 就是 ETF 代码本身（一行一个标的）。
# band 在 V10 是组合层目标带，本变种只做逐标的回测、不叠加组合带位，留 0 兼容字段读取。
LEGS = {c: dict(name=NAMES[c], idx=c, band=0.0, exec=c,
                exec_name=NAMES[c], venue="场内") for c in LEG_ORDER}

# ---------------------------------------------------------------- 冻结参数（照搬 V10）
CASH_ANNUAL = 0.014         # 空仓计息（货基 1.40%，与 vol_legs / 家族同口径）
PRICE_SOURCE = "etf_close"  # 场内 ETF 前复权收盘（data/market/_long_klines.json）
VOL_METRIC_PERIODS = 252    # V10 的 vol20 年化系数（√252），本变种沿用 V10 规则口径


def _self_check():
    assert len(LEG_ORDER) == len(set(LEG_ORDER)), "池内有重复代码"
    print(f"V20 池 = 家族第三类 A 股行业主题 {len(LEG_ORDER)} 只 ETF（来源 ../_pool.py / data/reference/_universe.md）")
    for c in LEG_ORDER:
        print(f"  {c}  {NAMES[c]}")
    print(f"空仓 {CASH_ANNUAL:.2%} · 价格 {PRICE_SOURCE} · vol 年化 √{VOL_METRIC_PERIODS}")


if __name__ == "__main__":
    _self_check()
