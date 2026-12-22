# -*- coding: utf-8 -*-
"""波动类 · 每日操作（按人工指定策略）—— `research/specified_strategy/` 是大策略每日操作的唯一执行口径。

口径（2026-12-22 用户要求：每日只按指定策略来，指定策略目录为唯一执行口径）：
1. 人工指定表 `strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md` 是唯一策略源：
   每腿**第一个策略为主策略**（★执行，决定动作与仓位），其余为辅策略（仅参考）；所有标的统一
   把「自适应波动层」列为辅（基准），标普500/纳指100 的波动层额外★（仍不执行）。
2. 今日仓位与指标直接读同目录 `_board2_positions.py` 生成的 `strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json`
   （同尺 = 7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓 1.40% 货基计息；最新已收盘，不冻结）。
3. 动作：主策略今日持仓 − 前日持仓 > 0.5pp = 加仓；< −0.5pp = 减仓；否则维持。

产物（相对本文件）：`_daily_ops.md`。
本目录（`strategies/vol_legs/research/specified_strategy/`）= 整个 vol_legs 大策略每日操作的唯一执行口径：
  `_vol_board2_picks.md`（人工指定策略表）、
  `_vol_board2_positions.json`（今日仓位 + 指标目录，`daily/_board2_positions.py` 生成）、
  `daily/_board2_positions.py`（按指定表算今日仓位/指标 + 刷新 picks MD）、
  `daily/_daily_ops.py`（生成本报告）。
看板板块2 由 `pipeline/daily_digest.py::parse_vol_full` 读同一份仓位目录；板块1 由
`strategies/permanent/research/_board1_positions.py` 跟随板块2 主策略。
模拟结果，非投资建议。

用法：python strategies/vol_legs/research/specified_strategy/daily/_daily_ops.py
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))            # .../research/specified_strategy/daily
_SPEC = os.path.dirname(_HERE)                                # .../research/specified_strategy
_RES = os.path.dirname(_SPEC)                                 # .../vol_legs/research
_VL = os.path.dirname(_RES)                                   # .../vol_legs
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", "..", ".."))
for _p in (_HERE, os.path.join(_RES, "leg_rank_v2"), _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _board2_positions as BP  # noqa: E402

OUT_MD = os.path.join(_HERE, "_daily_ops.md")
_POS_JSON = os.path.join(_SPEC, "_vol_board2_positions.json")
_BH_KEY = "恒持基准"
_VOL_KEY = "自适应波动层"
# 七腿执行代码（与 pipeline/daily_digest.py::_VOL_V2_CODES 同源）
_CODES = {"a500": "023299", "hs300": "000051", "ndx": "270042",
          "spx": "017641", "kc50": "011609", "hkt": "012805", "gold": "518880"}


def _pct(x, nd=1):
    return "—" if x is None else f"{float(x) * 100:.{nd}f}%"


def _num(x, nd=3):
    return "—" if x is None else f"{float(x):.{nd}f}"


def _sgn(x, nd=3):
    return "—" if x is None else f"{float(x):+.{nd}f}"


def _action(d):
    diff = float(d.get("diff") or 0.0)
    if diff > 0.005:
        return "加仓", f"+{diff * 100:.1f}pp"
    if diff < -0.005:
        return "减仓", f"{diff * 100:.1f}pp"
    return "维持", "—"


def main():
    picks = BP.parse_picks()
    with io.open(_POS_JSON, encoding="utf-8") as f:
        catalog = json.load(f)
    legs = catalog.get("legs") or {}
    as_of = catalog.get("as_of")

    L = ["# 波动类 · 每日操作（按人工指定策略）", "",
         f"> 生成 {date.today()} · 行情截止 {as_of or '—'} · 指定表 "
         "`strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md` · 数据源 "
         "`strategies/vol_legs/research/specified_strategy/_vol_board2_positions.json`（由 `_board2_positions.py` 按指定策略独立计算）· "
         "同尺 = 7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓 1.40% 货基计息。",
         "> 本报告覆盖 `strategies/vol_legs/` 整个大策略的每日操作：主策略 ★ 执行，辅策略与"
         "自适应波动层仅参考；仓位是**单腿目标**（每腿上限 100%），不是账户组合权重；"
         "模拟结果，非投资建议。", ""]

    n_buy = n_sell = n_hold = 0
    main_rows, aux_rows, missing = [], [], []
    for leg, pk in picks.items():
        dmap = legs.get(leg) or {}
        md = dmap.get(pk["main"])
        if md is None:
            missing.append(f"{leg}:{pk['main']}")
            continue
        act, adiff = _action(md)
        if act == "加仓":
            n_buy += 1
        elif act == "减仓":
            n_sell += 1
        else:
            n_hold += 1
        main_rows.append((
            pk["name"], _CODES.get(leg, "—"), leg, f"**★ {pk['main']}**",
            md.get("layer") or "—", act, _pct(md.get("today")), _pct(md.get("prev")), adiff,
            str(md.get("last_change") or "—"), _pct(md.get("ann"), 2), _pct(md.get("mdd"), 2),
            _num(md.get("sharpe")), _num(md.get("calmar")), _pct(md.get("expo"), 2),
            "—" if md.get("tpy") is None else f"{float(md['tpy']):.1f}",
            _sgn(md.get("delta_sel")), _sgn(md.get("delta_hold")),
        ))
        for sp in pk["aux"]:
            ad = dmap.get(sp)
            if ad is None:
                missing.append(f"{leg}:{sp}")
                continue
            aux_rows.append((pk["name"], sp, ad.get("layer") or "—", _pct(ad.get("today")),
                             str(ad.get("last_change") or "—"), _pct(ad.get("ann"), 2),
                             _pct(ad.get("mdd"), 2), _num(ad.get("sharpe")),
                             _num(ad.get("calmar")), _pct(ad.get("expo"), 2)))
        vol = dmap.get(_VOL_KEY)
        if vol is not None:
            star = " ★" if pk.get("vol_star") else ""
            aux_rows.append((pk["name"], f"{_VOL_KEY}{star}（基准）", vol.get("layer") or "—",
                             _pct(vol.get("today")), str(vol.get("last_change") or "—"),
                             _pct(vol.get("ann"), 2), _pct(vol.get("mdd"), 2),
                             _num(vol.get("sharpe")), _num(vol.get("calmar")),
                             _pct(vol.get("expo"), 2)))
        else:
            missing.append(f"{leg}:{_VOL_KEY}")

    L += [f"## 今日操作（主策略 · 加仓 {n_buy} / 减仓 {n_sell} / 维持 {n_hold}）", "",
          "| 标的 | 代码 | leg | 主策略（★执行） | 口径 | 动作 | 今日持仓 | 前日持仓 | 变动 | 最近调仓日 | 年化 | 最大回撤 | 夏普 | Calmar | 平均仓位 | 换手/年 | 选择Δ | 留出Δ |",
          "|---|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in main_rows:
        L.append("| " + " | ".join(str(x) for x in r) + " |")
    L.append("")

    L += ["## 辅策略与自适应波动层（仅参考，不执行）", "",
          "| 标的 | 辅策略 | 口径 | 今日持仓 | 最近调仓日 | 年化 | 最大回撤 | 夏普 | Calmar | 平均仓位 |",
          "|---|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in aux_rows:
        L.append("| " + " | ".join(str(x) for x in r) + " |")
    L.append("")

    L += ["## 说明", "",
          f"- 策略源：`strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md`（人工维护表，唯一执行口径）；"
          "本报告只按该表列出的策略计算，不重跑全量开/关层对比（报告仅作研究产物，需要时手跑 "
          "`research/leg_rank_v2/_leg_rank_v2.py [--off]`）。",
          "- 每日流程（`run_daily_vol_legs.ps1`）：`scan.py --force` 刷新七腿行情 → "
          "`research/specified_strategy/daily/_board2_positions.py` 按指定策略算仓位 → "
          "`research/specified_strategy/daily/_daily_ops.py` 生成本报告 → "
          "`strategies/permanent/research/_board1_positions.py` 同步板块1 总策略卡。",
          "- 仓位为最新已收盘末根信号（七腿含 A股/港股/美股，各腿截止日可能差 1 天，见每行最近调仓日）；"
          "空仓部分按 1.40% 货基计息。动作按主策略今日持仓 − 前日持仓（>0.5pp 加仓 / <−0.5pp 减仓）。"]
    if missing:
        L += ["", "> ⚠ 以下指定策略在仓位目录中缺失：" + "、".join(missing)]
    L.append("")

    with io.open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[vol_legs daily_ops] {len(main_rows)} 腿 · 加 {n_buy} / 减 {n_sell} / 维持 {n_hold} -> {OUT_MD}")


if __name__ == "__main__":
    main()
