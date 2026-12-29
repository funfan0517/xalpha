#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V16 · 三策略等权 × V4 档位：当前目标仓位与下次预演（离线快照，不联网）。

口径与 `pipeline/daily_digest.py::parse_dividend_summary` 总览卡逐项一致：

    v16_i = (v15_i + v14_i + v4_base_i) / 3 × v4_mult

V4 基础权重 `v4_base_i` 先由 V4 信号剥离档位得到，档位 `v4_mult` 全公式只乘一次。

用法：python strategies/dividend/v16_eq_v15_v14_v4/daily.py
产物：daily/_v16_signal.md · daily/_v16_signal.json
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import rule  # noqa: E402  pylint: disable=wrong-import-position


def _read_json(path: str) -> dict:
    """读 JSON；缺文件或空文件直接抛出原始错误，不做兜底。"""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _pair(cur, prev) -> tuple[float, float]:
    """(现仓位, 预演仓位)，预演缺省时沿用现仓位。"""
    cur = float(cur or 0)
    prev = float(prev if prev is not None else cur)
    return cur, prev


def _v4_base(weight: float, mult: float) -> float:
    """由 V4 已乘档位的单只权重反推未乘档位的基础权重（选中 = 50%）。"""
    if weight <= 1e-9:
        return 0.0
    if mult > 1e-9:
        return round(weight / mult, 6)
    return 0.5


def _action(delta: float) -> str:
    if delta >= rule.ACTION_THRESH:
        return "加仓"
    if delta <= -rule.ACTION_THRESH:
        return "减仓"
    return "维持"


def _fmt_pair(pair: tuple[float, float] | None) -> str:
    if pair is None:
        return "—"
    return f"{pair[0] * 100:.1f}% → {pair[1] * 100:.1f}%"


def blend(v15: tuple[float, float] | None, v14: tuple[float, float] | None,
          v4_base: tuple[float, float], mult: tuple[float, float]) -> tuple[float, float]:
    """(v15 + v14 + v4_base) / 3 × v4_mult —— V4 档位只乘一次。"""
    c15, p15 = v15 if v15 else (0.0, 0.0)
    c14, p14 = v14 if v14 else (0.0, 0.0)
    m_cur, m_prev = mult
    return ((c15 + c14 + v4_base[0]) / 3.0 * m_cur,
            (p15 + p14 + v4_base[1]) / 3.0 * m_prev)


def load_inputs() -> dict:
    """读上游三份信号与红利基金池；缺任一字段立即失败。"""
    s4 = _read_json(rule.V4_SIGNAL_JSON)
    s14 = _read_json(rule.V14_SIGNAL_JSON)
    s15 = _read_json(rule.V15_SIGNAL_JSON)
    funds = (_read_json(rule.POOL_JSON).get("funds") or [])
    if not funds:
        raise ValueError(f"红利标的池为空：{rule.POOL_JSON}")
    if not s15.get("rows"):
        raise ValueError(f"V15 信号缺少 rows：{rule.V15_SIGNAL_JSON}")
    if not s14.get("rows"):
        raise ValueError(f"V14 信号缺少 rows：{rule.V14_SIGNAL_JSON}")
    return dict(s4=s4, s14=s14, s15=s15, funds=funds)


def compute(inputs: dict | None = None) -> dict:
    """按总卡片口径合成 10 只红利基金的 V16 现仓位与预演仓位。"""
    d = inputs or load_inputs()
    s4, s14, s15, funds = d["s4"], d["s14"], d["s15"], d["funds"]

    m15 = {r.get("code"): _pair(r.get("m"), r.get("preview_m"))
           for r in s15.get("rows") or []}
    m14 = {r.get("code"): _pair(r.get("best_m"), r.get("preview_m"))
           for r in s14.get("rows") or []}

    v4_pos = {p.get("code"): float(p.get("weight") or 0)
              for p in s4.get("positions") or []}
    v4_prev = {}
    for p in s4.get("pool") or []:
        pv = p.get("preview_weight")
        code = p.get("code")
        v4_prev[code] = float(pv) if pv is not None else v4_pos.get(code, 0.0)
    for code, w in v4_pos.items():
        v4_prev.setdefault(code, w)

    pv4 = s4.get("preview") or {}
    m4_cur = float(s4.get("mult") if s4.get("mult") is not None else 1.0)
    m4_prev = float(pv4.get("mult") if pv4.get("mult") is not None else m4_cur)
    mult = (m4_cur, m4_prev)
    tier4 = s4.get("tier") or "—"
    tier4_pv = pv4.get("tier") or "—"
    rsi4 = s4.get("board_rsi")
    rsi4_pv = pv4.get("board_rsi")

    recs = []
    for order, f in enumerate(funds):
        code, idx = f.get("code"), f.get("csi")
        v15 = m15.get(idx) if idx in rule.INDEX_CODES else None
        v14 = m14.get(idx) if idx in rule.INDEX_CODES else None
        v4_base = (_v4_base(v4_pos.get(code, 0.0), m4_cur),
                   _v4_base(v4_prev.get(code, v4_pos.get(code, 0.0)), m4_prev))
        adj15 = (v15[0] * m4_cur, v15[1] * m4_prev) if v15 else None
        adj14 = (v14[0] * m4_cur, v14[1] * m4_prev) if v14 else None
        adj4 = (v4_base[0] * m4_cur, v4_base[1] * m4_prev)
        final = blend(v15, v14, v4_base, mult)
        delta = final[1] - final[0]
        recs.append(dict(order=order, code=code, name=f.get("name") or "", csi=idx,
                         v15_raw=v15, v14_raw=v14, v4_base=v4_base,
                         v15=adj15, v14=adj14, v4=adj4, final=final,
                         delta=delta, action=_action(delta)))
    recs.sort(key=lambda x: (-x["final"][1], -x["final"][0], x["order"]))

    a4 = s4.get("as_of") or s4.get("signal_date")
    a14 = s14.get("as_of") or s14.get("asof")
    a15 = s15.get("as_of") or s15.get("asof")
    as_of = max([x for x in (a4, a14, a15) if x] or [None])
    return dict(strategy="dividend/v16_eq_v15_v14_v4", label=rule.LABEL,
                as_of=as_of, generated=str(date.today()),
                v4=dict(mult=m4_cur, mult_preview=m4_prev, tier=tier4,
                        tier_preview=tier4_pv, board_rsi=rsi4,
                        board_rsi_preview=rsi4_pv, signal_date=a4),
                v14_asof=a14, v15_asof=a15,
                covered=sum(1 for r in recs if r["v15"] is not None and r["v14"] is not None),
                uncovered=[r["code"] for r in recs if r["v15"] is None],
                rows=recs)


def render(res: dict) -> str:
    """输出人读的每日信号报告。"""
    v4 = res["v4"]
    L = ["# V16 · 三策略等权 × V4 档位（现仓位 → 预演仓位）", "",
         f"> 生成 {res['generated']} · 数据日 **{res['as_of'] or '—'}** · 脚本 "
         "`strategies/dividend/v16_eq_v15_v14_v4/daily.py`。",
         "> 公式：`(v15 + v14 + v4_base) / 3 × v4_mult`；V4 基础权重已剥离档位，"
         "档位全公式**只乘一次**；口径与板块4 总览卡 `dividend_summary` 完全一致。",
         "> V14 / V15 为静态缓存快照（非当日实时信号）；模拟结果，非投资建议。", "",
         "## 0. V4 档位与覆盖范围", "",
         f"- V4 当前档位 **{v4['tier']}（×{v4['mult']:g}"
         + (f"，板块 RSI {v4['board_rsi']}" if v4["board_rsi"] is not None else "")
         + f"）** → 预演档位 **{v4['tier_preview']}（×{v4['mult_preview']:g}"
         + (f"，板块 RSI {v4['board_rsi_preview']}"
            if v4["board_rsi_preview"] is not None else "") + "）**；信号日 "
         f"{v4['signal_date'] or '—'}。",
         f"- V15 快照 {res['v15_asof'] or '—'} · V14 快照 {res['v14_asof'] or '—'}；"
         f"10 只基金中 {res['covered']} 只被 V15/V14 覆盖，"
         f"未覆盖 {', '.join(res['uncovered'])} 的两列记 `—`、均值按 0% 计入。",
         f"- 各列显示的是**乘 V4 档位后的最终仓位**，最后一列为三列等权平均（即 V16 目标仓位）。",
         "", "## 1. 逐标的 V16 目标仓位（按平均预演仓位降序）", "",
         "| 标的 | V15 最终仓位 | V14 最终仓位 | V4 最终仓位 | V16 平均（现 → 预演） | Δ | 动作 |",
         "|---|---:|---:|---:|---:|---:|---|"]
    for r in res["rows"]:
        L.append(f"| `{r['code']}` {r['name']} | {_fmt_pair(r['v15'])} | "
                 f"{_fmt_pair(r['v14'])} | {_fmt_pair(r['v4'])} | "
                 f"{_fmt_pair(r['final'])} | {r['delta'] * 100:+.1f}pp | {r['action']} |")
    n_up = sum(1 for r in res["rows"] if r["action"] == "加仓")
    n_down = sum(1 for r in res["rows"] if r["action"] == "减仓")
    L += ["", f"**汇总**：加仓 {n_up} / 减仓 {n_down} / 维持 "
          f"{len(res['rows']) - n_up - n_down}。", "",
          "## 2. 口径与边界", "",
          "- `v4_base` = V4 已确认 `positions[].weight ÷ mult`（预演 `preview_weight ÷ preview.mult`），"
          "即未乘档位的 V4 单只基础权重（选中 50%）；切勿再把它与 V4 档位相乘两次。",
          "- V14 的 7 行仓位按单标的独立运行口径得出，V15 为组合层最冷 1 只集中持仓；"
          "V16 是三张建议表的逐基金等权汇总，逐行执行时总权重可能超过 100%（隐含杠杆），"
          "不是已归一化的资金分配表。",
          "- 动作阈值 ±5pp；「预演仓位」为下次或最新预演目标，非确认信号。", ""]
    return "\n".join(L)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    res = compute()
    os.makedirs(rule.DAILY_DIR, exist_ok=True)
    with open(rule.SIGNAL_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render(res))
    payload = dict(res)
    for r in payload["rows"]:
        for k in ("v15_raw", "v14_raw", "v15", "v14", "v4", "final"):
            r[k] = None if r[k] is None else [round(float(x), 6) for x in r[k]]
        r["delta"] = round(float(r["delta"]), 6)
    with open(rule.SIGNAL_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1, default=float)
    print(f"[v16] 信号 -> {os.path.relpath(rule.SIGNAL_MD, rule.ROOT)}")
    print(f"  V4 档位 {res['v4']['tier']}（×{res['v4']['mult']:g}）→ "
          f"{res['v4']['tier_preview']}（×{res['v4']['mult_preview']:g}） · "
          f"10 只基金（覆盖 {res['covered']} 只）")
    for r in res["rows"][:3]:
        print(f"  {r['code']} {r['name']} {_fmt_pair(r['final'])} {r['action']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
