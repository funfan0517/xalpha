# -*- coding: utf-8 -*-
"""V20 月末定仓档 · 总榜前五信号加权 vs 全标的等权恒持（近三年净值图）。

复用 `daily/_v20_daily_top5.py::run("monthly", ...)` 的完整口径与绘图风格，
仅把调仓点与现仓切换到月末定仓档（`TRIGGER="month"` + `TV_BY_LEG_MONTH`），
产物落在本目录：`_v20_monthly_top5.md` / `_v20_monthly_top5.png`。

用法：python strategies/tech_indicators/v20_vol_layer/monthly/_v20_monthly_top5.py
模拟结果，非投资建议；研究产物，不上板、不进每日调度（AGENTS.md §9）。
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_DAILY = os.path.join(os.path.dirname(_HERE), "daily")
if _DAILY not in sys.path:
    sys.path.insert(0, _DAILY)

import _v20_daily_top5 as chart  # noqa: E402

if __name__ == "__main__":
    chart.run("monthly", _HERE)
