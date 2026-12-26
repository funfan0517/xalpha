# -*- coding: utf-8 -*-
"""rule_full 研究净值对比图的统一右侧指标面板：累计/年化/回撤/夏普/暴露。

供 daily/research、weekly/research、monthly/research 的各绘图脚本复用：
- 主图仍为各策略净值曲线 vs 全标的等权恒持（基准）；
- 右侧面板以表格形式并列展示每条曲线与基准的同期指标，便于直接对比；
- 「暴露」= 区间内逐日组合仓位均值（Σw 的算术平均，0~1；基准恒为 100%）。

用法：在脚本 _plot() 末尾调用 dress(fig, ax, rows, note=...)，
rows = [(图例简称, metrics_dict), ...]，metrics_dict 需含 total/ann/mdd/sharpe/expo。
"""
from __future__ import annotations

import numpy as np


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"

def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _with_expo(m, default=1.0):
    """补齐暴露字段（兼容旧指标字典：expo_all 优先，其次 expo，缺省 full）。"""
    out = dict(m)
    if "expo_all" in out:
        out["expo"] = out["expo_all"]
    elif out.get("expo") is None:
        out["expo"] = default
    return out


def dress(fig, ax, rows, *, note="暴露 = 逐日组合仓位均值（Σw），空仓 1.40% 货基；含前视偏差，非样本外",
          title="同期指标对比（vs 基准）", left=0.715):
    """收紧主图并在右侧绘制指标对比表；必须在 fig.savefig 之前调用。

    rows: [(策略简称, metrics_dict), ...]，建议最后一条为基准（自动灰底高亮）。
    """
    fig.tight_layout(rect=(0.0, 0.045, left, 1.0))
    axt = fig.add_axes([left + 0.015, 0.10, 0.97 - left - 0.015, 0.82])
    axt.axis("off")
    axt.set_title(title, fontsize=10.5, loc="left", color="#1b2b3a",
                  fontweight="bold", pad=8)

    headers = ["策略", "累计", "年化", "回撤", "夏普", "暴露"]
    data = []
    is_bench = []
    for label, mm in rows:
        m = _with_expo(mm)
        data.append([label, _pct(m.get("total")), _pct(m.get("ann")),
                     _pct(m.get("mdd")), _num(m.get("sharpe")), _pct(m.get("expo"), 0)])
        is_bench.append("基准" in label)

    tbl = axt.table(
        cellText=data, colLabels=headers, cellLoc="center", colLoc="center",
        bbox=[0.0, 0.10, 1.0, 0.86],
        colWidths=[0.34, 0.132, 0.132, 0.132, 0.132, 0.132],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.4)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#d8e0e8")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1b2b3a")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            cell.set_facecolor("#eef2f5" if is_bench[r - 1] else ("white" if r % 2 else "#f8fafc"))
            cell.set_text_props(color="#1b2b3a", fontweight="bold" if is_bench[r - 1] else "normal")
            if c == 0:
                cell.set_text_props(ha="left")
                cell.PAD = 0.02

    axt.text(0.0, 0.03, note, transform=axt.transAxes, fontsize=7.0, color="#5b6b7a",
             va="bottom", ha="left", wrap=True)
    return axt
