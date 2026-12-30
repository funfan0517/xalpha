# -*- coding: utf-8 -*-
"""31 只行业标的 × 12 策略 · 7 日 FIFO 锁仓 +「7 日内卖出 1.5%，其他免费」重研。

参考 `v23_combo/research_7d_lock/`（新计费口径与 V23 默认策略）与
`research/rule_full/`（31 只行业指数标的池与两阶段定级/组合规则），
在 `research/rule_full_7d_lock/` 另起独立研究线：

- **标的池不变**：仍为 `rule_full` 的 31 只行业主题 ETF 对应场内指数
  （`_frozen_load_index.index_load()`，指数口径，价格指数不含分红）；
- **计费口径**：仅卖出持有 <7 自然日份额收 1.5%，买入/持有/满 7 日卖出/空仓全免；
  空仓按 1.40% 货基计息（252 交易日折算），无单边费用；
- **7 日锁仓**：12 条候选策略（含买入持有对照）全部走 `_rule_compare.execute`
  = 10pp 幅度阈值 + `_exec_gate.gate(min_hold=7)` FIFO 顺延，正常路径破锁费恒 0；
  与 `_locked_common.lock_matrix` 逐点核对（最大偏差 0）；
- **候选集**：`rule_full` 原 10 条（9 条基础 + v20 自适应波动层）+
  V23 两条 `MACD+BOLL[pow2]`（v23 默认执行口径）与
  `VOL+MACD+BOLL+RSI[vote:3]`（v23 默认组合策略）= 12 条，同尺过闸。

阶段一/阶段二判定逻辑直接复用 `rule_full/_rule_compare.py`（doc/_strategy_rule.md
自包含实现），只通过 `_v23_sigs.install()` 在内存中扩展候选策略；不修改
`rule_full/`、`_sig9.py`、生产参数，不注册 `pipeline/strategies.json`、不上看板 /
不进每日调度（AGENTS.md §9 / §11）。模拟结果，非投资建议。

产物（相对本文件）：`_rule_full_7d_lock.{md,jsonl,json}`。
用法：python strategies/tech_indicators/research/rule_full_7d_lock/_rule_full_7d_lock.py
"""
from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))               # research/rule_full_7d_lock
_RES = os.path.dirname(_HERE)                                     # research
_TI = os.path.dirname(_RES)                                       # tech_indicators
_STRAT = os.path.dirname(_TI)                                     # strategies
_ROOT = os.path.dirname(_STRAT)
_V23_LOCK = os.path.join(_TI, "v23_combo", "research_7d_lock")
for _p in (_HERE, _RES, os.path.join(_RES, "rule_full"), _TI, _STRAT, _V23_LOCK):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _rule_compare as RC  # noqa: E402
import _v23_sigs as V23  # noqa: E402
from _frozen_load_index import CUTOFF, index_load  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "rf7d_locked_common", os.path.join(_V23_LOCK, "_locked_common.py")
)
LC = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(LC)

OUT_MD = os.path.join(_HERE, "_rule_full_7d_lock.md")
OUT_JSONL = os.path.join(_HERE, "_rule_full_7d_lock.jsonl")
OUT_JSON = os.path.join(_HERE, "_rule_full_7d_lock.json")

# AGENTS.md §11（2026-12-30 对齐 doc/_strategy_rule.md §8 闸1）组合层参考口径
EXPO_MIN_11 = 0.13          # 路径 A/B 共同暴露下限（预热后逐日仓位均值）
SEG_FRACS_11 = (0.30, 0.30, 0.40)  # 预热后按时间顺序 前30% / 中30% / 后40%


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def check_caliber(ind, lk, labels):
    """核对 7 日 FIFO 锁仓与「仅 <7 日卖出 1.5%」计费口径，返回明细字典。"""
    assert RC.LOCK_DAYS == 7 and RC.REDEEM_FEE == 0.015
    assert int(LC.MIN_HOLD_DAYS) == 7 and float(LC.REDEEM_FEE_7D) == 0.015
    assert abs(RC.CASH_ANNUAL - 0.014) < 1e-12
    assert RC.STEP == 0.10 and RC.W == 300 and RC.TD == 252

    codes = list(ind)[:3]
    worst_lock = 0.0
    pen_locked_max = 0.0
    pen_unlocked_sum = {}
    fee_cash_note = (
        f"TD={RC.TD}；cash_d=(1+{RC.CASH_ANNUAL:.4f})^(1/{RC.TD})−1；"
        "仅卖出持有<7自然日份额收1.5%；买入/持有/满7日卖出/空仓全免（无单边费）"
    )
    for code, r in ind.items():
        close = RC.S.base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        idx = pd.DatetimeIndex(pd.to_datetime(dates))
        px = pd.Series(close, index=idx, dtype="float64")
        sigs = RC.S.sig_set_v20(close, r, code, dates)
        for lb in labels + [RC.BH]:
            raw = (pd.Series(1.0, index=idx) if lb == RC.BH
                   else pd.Series(np.asarray(sigs[lb], dtype=float), index=idx)
                   .shift(1).fillna(0.0).clip(0, 1))
            hs = RC.step(raw, RC.STEP)
            he = RC.execute(raw, px)
            if code in codes:
                h_ref = pd.Series(
                    LC.lock_matrix(hs.to_numpy().reshape(-1, 1), idx)[:, 0], index=idx
                )
                worst_lock = max(worst_lock, float(np.max(np.abs(he.to_numpy() - h_ref.to_numpy()))))
            pen_l = RC._EX.penalty(he, idx, RC.LOCK_DAYS, RC.REDEEM_FEE)
            pen_u = RC._EX.penalty(hs, idx, RC.LOCK_DAYS, RC.REDEEM_FEE)
            pen_locked_max = max(pen_locked_max, float(pen_l.max()))
            pen_unlocked_sum[lb] = pen_unlocked_sum.get(lb, 0.0) + float(pen_u.sum())
    if worst_lock > 1e-9:
        raise AssertionError(f"7 日 FIFO 锁仓与 _locked_common.lock_matrix 最大偏差 {worst_lock:.3g}")
    if pen_locked_max > 1e-9:
        raise AssertionError(f"7 日锁仓路径下出现破锁费 {pen_locked_max:.3g}")
    return dict(
        lock_days=RC.LOCK_DAYS,
        redeem_fee=RC.REDEEM_FEE,
        cash_annual=RC.CASH_ANNUAL,
        step=RC.STEP,
        fee_note=fee_cash_note,
        verified_codes=codes,
        max_lock_diff_vs_locked_common=worst_lock,
        max_penalty_under_lock=pen_locked_max,
        unlocked_penalty_sum_31=pen_unlocked_sum,
    )


def portfolio_overview(ind, lk, labels):
    """31 标的等权组合总览（共同日历交集；与逐标的同尺执行层/记账）。"""
    perfs = {}
    for code, r in ind.items():
        close = RC.S.base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        idx = pd.DatetimeIndex(pd.to_datetime(dates))
        px = pd.Series(close, index=idx, dtype="float64")
        sigs = RC.S.sig_set_v20(close, r, code, dates)
        perfs[code] = {}
        for lb in labels + [RC.BH]:
            raw = (pd.Series(1.0, index=idx) if lb == RC.BH
                   else pd.Series(np.asarray(sigs[lb], dtype=float), index=idx)
                   .shift(1).fillna(0.0).clip(0, 1))
            perfs[code][lb] = RC.Perf(RC.execute(raw, px), px)

    common = None
    for code in perfs:
        for lb in labels + [RC.BH]:
            ii = perfs[code][lb].r.index
            common = ii if common is None else common.intersection(ii)
    common = common.sort_values()[RC.W:]   # §11：预热 W=300 根后再统计
    out = {}
    for lb in labels + [RC.BH]:
        r_mat = pd.DataFrame({c: perfs[c][lb].r.reindex(common) for c in perfs})
        h_mat = pd.DataFrame({c: perfs[c][lb].h.reindex(common) for c in perfs})
        if r_mat.isna().any().any() or h_mat.isna().any().any():
            raise AssertionError(f"{lb}: 共同日历存在缺口")
        r, h = r_mat.mean(axis=1), h_mat.mean(axis=1)
        nav = (1.0 + r).cumprod()
        n = len(r)
        ann = float(nav.iloc[-1] ** (RC.TD / n) - 1.0)
        vol = float(r.std(ddof=1) * math.sqrt(RC.TD))
        mdd = float((nav / nav.cummax() - 1.0).min())
        sharpe = (ann - RC.CASH_ANNUAL) / vol if vol > 0 else np.nan
        cuts = [0]
        for frac in SEG_FRACS_11:
            cuts.append(cuts[-1] + int(n * frac))
        cuts[-1] = n
        seg = []
        for i in range(len(SEG_FRACS_11)):
            rr = r.iloc[cuts[i]:cuts[i + 1]]
            nv = (1.0 + rr).cumprod()
            aa = float(nv.iloc[-1] ** (RC.TD / len(rr)) - 1.0)
            vv = float(rr.std(ddof=1) * math.sqrt(RC.TD))
            seg.append((aa - RC.CASH_ANNUAL) / vv if vv > 0 else np.nan)
        out[lb] = dict(
            ann=ann, vol=vol, mdd=mdd, sharpe=sharpe, expo=float(h.mean()),
            tpy=float((h.diff().fillna(0.0).abs() > 1e-9).sum() / (n / RC.TD)),
            seg=seg,
        )
    bh = out[RC.BH]
    for lb, m in out.items():
        dseg = [m["seg"][i] - bh["seg"][i] for i in range(3)]
        dfull = m["sharpe"] - bh["sharpe"]
        dmdd = m["mdd"] - bh["mdd"]
        exp = m["expo"]
        ok_a = (all(v > RC.SEG_TOL for v in dseg) and sum(v > 0 for v in dseg) >= 2
                and dfull > RC.GAIN_MIN and dmdd >= -RC.MDD_TOL
                and exp >= EXPO_MIN_11 - 1e-9)
        ok_b = (all(v > RC.SEG_TOL for v in dseg) and sum(v > RC.PATHB_TOL for v in dseg) >= 2
                and dfull > RC.PATHB_TOL and dmdd >= 0.5 * abs(bh["mdd"])
                and exp >= EXPO_MIN_11 - 1e-9)
        m.update(dseg=dseg, dfull=dfull, dmdd=dmdd,
                 verdict="路径A通过" if ok_a else ("路径B通过" if ok_b else "不通过"))
    return dict(days=len(common), start=str(common[0])[:10], end=str(common[-1])[:10],
                metrics=out)


def strategy_summary(s1, labels):
    out = {}
    for lb in labels:
        rows = [r for r in s1 if r["label"] == lb]
        out[lb] = dict(
            n=len(rows),
            conf=sum(1 for r in rows if r["tier"] == "配置"),
            obs=sum(1 for r in rows if r["tier"] == "观察"),
            mean_delta_full=float(np.mean([r["delta_full"] for r in rows])) if rows else np.nan,
            mean_delta_holdout=float(np.mean([r["holdout"]["delta_sharpe"] for r in rows])) if rows else np.nan,
        )
    return out


def build_report(s1, s2, meta, labels, cal, port, ssum):
    txt = RC.build_md(s1, s2, meta)
    txt = txt.replace(
        f"（{len(labels)} 策略 × 31 行业指数 · 指数口径）",
        f"（{len(labels)} 策略 × 31 行业指数 · 7 日锁仓新口径）",
    )
    txt = txt.replace(
        f"> 生成 {date.today()} · 脚本 `strategies/tech_indicators/research/strategy_compare/_rule_compare.py` · "
        "规则 `doc/_strategy_rule.md`（自包含）· 记账与 7 日 FIFO 锁仓同尺 `strategies/_exec_gate.py`。",
        f"> 生成 {date.today()} · 脚本 `strategies/tech_indicators/research/rule_full_7d_lock/_rule_full_7d_lock.py` · "
        "规则 `doc/_strategy_rule.md`（自包含）· 记账/7 日 FIFO 锁仓同尺 `strategies/_exec_gate.py`，"
        "与 `v23_combo/research_7d_lock/_locked_common.py` 逐点核对。",
    )
    txt = txt.replace(
        "5. 重跑：`python strategies/tech_indicators/research/strategy_compare/_rule_compare.py`。",
        "5. 重跑：`python strategies/tech_indicators/research/rule_full_7d_lock/_rule_full_7d_lock.py`"
        "（不刷新 `rule_full/` 旧产物；策略池由 `_v23_sigs.install()` 在内存注入）。",
    )
    txt += "\n## 4. 候选策略集（12 条 · 全部叠加 7 日锁仓）\n\n"
    txt += ("> 原 `rule_full` 10 条 + V23 两条默认/组合策略；12 条与买入持有对照统一走 "
            "`execute`（10pp 幅度阈值 + 7 日 FIFO 锁仓）和 `Perf`（仅 <7 自然日卖出 1.5%，其余免费）。\n\n")
    txt += RC.fmt(["#", "策略标签", "来源"], [
        [str(i + 1), lb,
         "V23 新增（v23_combo/rule.py + 六单指标 rule.py）" if lb in V23.V23_LABELS else "rule_full 原候选"]
        for i, lb in enumerate(labels)
    ]) + "\n"
    txt += "\n- `MACD+BOLL[pow2]`：`((MACD + BOLL) / 2)²`，对应 `v23_combo/rule.py::DEFAULT_STRATEGY`；\n"
    txt += "- `VOL+MACD+BOLL+RSI[vote:3]`：四信号票数 ≥3 即满仓，对应 v23 默认执行策略。\n"
    txt += ("  六条底层信号直接调用 `v11_ma` ~ `v16_rsi` 的 `rule.py::signal`，"
            "成交量取指数成分股合计口径（非 ETF 成交量，见指数口径边界）。\n")
    txt += "- 候选数由 10 增至 12 后，`top_m` = 4、后 1/3 = 8（闸2 名次门槛随 N 自动重算）。\n"

    txt += "\n## 5. 7 日锁仓与「7 日内卖出 1.5%，其他免费」口径校验\n\n"
    txt += f"- {cal['fee_note']}；`Perf` 中先过 `gate(min_hold=7)`，再用 `penalty(7, 0.015)` 显式记账。\n"
    txt += (f"- 与 `research_7d_lock/_locked_common.py::lock_matrix` 逐点核对"
            f"（{', '.join(cal['verified_codes'])} × {len(labels)} 策略）："
            f"最大仓位偏差 **{cal['max_lock_diff_vs_locked_common']:.3g}**。\n")
    txt += (f"- 锁仓路径下破锁惩罚费最大值 **{cal['max_penalty_under_lock']:.3g}**（恒 0）；"
            "若取消锁仓、照卖按持有期收费，31 标的合计惩罚费见下表（量化 7 日锁仓规避的 1.5% 费）。\n\n")
    pu = cal["unlocked_penalty_sum_31"]
    rows = []
    for lb in labels:
        rows.append([lb, _num(pu.get(lb, 0.0), 2), "0.00"])
    txt += RC.fmt(["策略", "无锁照卖累计 1.5% 惩罚费（31 标的）", "7 日锁仓实付惩罚费"], rows) + "\n"

    txt += "\n## 6. 12 策略定级汇总（阶段一 · 31 标的）\n\n"
    srows = []
    for lb in labels:
        d = ssum[lb]
        srows.append([lb, str(d["conf"]), str(d["obs"]), str(d["n"] - d["conf"] - d["obs"]),
                      _num(d["mean_delta_full"], 3), _num(d["mean_delta_holdout"], 3)])
    txt += RC.fmt(["策略", "配置", "观察", "不参与", "选择段平均Δ", "留出平均Δ"], srows) + "\n"

    txt += "\n## 7. 31 标的等权组合总览（共同日历交集，仅作横向对照）\n\n"
    txt += (f"> 区间 {port['start']} ~ {port['end']}（{port['days']} 个交易日，已裁预热 {RC.W} 根）；"
            "每只标的按同一 10pp 阈值 + 7 日锁仓执行后，按共同日历等权平均日收益/仓位；"
            "§11 列按 AGENTS.md §11（预热后 30/30/40 三段、路径 A/B 与共同暴露下限 "
            f"≥{EXPO_MIN_11:.0%}）相对买入持有判定，组合层仅供横向参考。\n\n")
    prows = []
    for lb in labels + [RC.BH]:
        m = port["metrics"][lb]
        prows.append([lb, _num(m["sharpe"], 3), _pct(m["ann"], 1), _pct(m["mdd"], 1),
                      _pct(m["expo"], 1), f"{m['tpy']:.1f}",
                      _num(m["dfull"], 3), m["verdict"]])
    txt += RC.fmt(["策略", "夏普", "年化", "最大回撤", "暴露", "年换手",
                   "Δ夏普(vs BH)", "§11 组合参考"], prows) + "\n"
    txt += ("\n> 本目录为独立研究线：不改 `rule_full/` 与生产参数，不上看板 / 不进每日调度"
            "（AGENTS.md §9）；§11 判定不等于上线授权。模拟结果，非投资建议。\n")
    return txt


def main():
    labels = V23.install()
    if len(labels) != 12:
        raise AssertionError(f"期望 12 条策略，实际 {len(labels)}")
    ind, lk, meta = index_load()
    names = {c: meta.get(c, {}).get("etf_name", c) for c in ind}
    RC.NAMES = names

    print("[rule_full_7d_lock] 校验 7 日锁仓 + 1.5% 计费口径 ...", flush=True)
    cal = check_caliber(ind, lk, labels)
    print(f"[rule_full_7d_lock] 锁仓最大偏差 {cal['max_lock_diff_vs_locked_common']:.3g} · "
          f"锁仓路径破锁费 {cal['max_penalty_under_lock']:.3g}", flush=True)

    s1, s2 = [], []
    for code in ind:
        r = ind[code]
        print(f"[rule_full_7d_lock] s1 {code} ...", flush=True)
        rows = RC.evaluate_stage1(code, r, lk, names)
        print(f"[rule_full_7d_lock] s2 {code} ...", flush=True)
        _frozen, rows2 = RC.evaluate_stage2(code, r, rows or [], lk, names)
        for row in rows or []:
            row.update(meta.get(code, {}))
            s1.append(row)
        for row in rows2 or []:
            row.update(meta.get(code, {}))
            s2.append(row)

    ssum = strategy_summary(s1, labels)
    print("[rule_full_7d_lock] 31 标的等权组合总览 ...", flush=True)
    port = portfolio_overview(ind, lk, labels)

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(build_report(s1, s2, meta, labels, cal, port, ssum))
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for row in s1 + s2:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with io.open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(cutoff=CUTOFF, n_targets=len(ind), labels=labels,
                       caliber=cal, strategy_summary=ssum, portfolio=port),
                  f, ensure_ascii=False, indent=2, default=float)

    conf = sum(1 for r in s1 if r["tier"] == "配置")
    obs = sum(1 for r in s1 if r["tier"] == "观察")
    adopt = sum(1 for r in s2 if r["tier"] == "采纳")
    print(f"[rule_full_7d_lock] 阶段一 {len(s1)} 条（配置 {conf} / 观察 {obs}）· "
          f"阶段二 {len(s2)} 条（采纳 {adopt}）→ {OUT_MD}", flush=True)
    for lb in V23.V23_LABELS:
        d = ssum[lb]
        pm = port["metrics"][lb]
        print(f"  [v23] {lb}: 配置 {d['conf']} / 观察 {d['obs']} · "
              f"组合夏普 {pm['sharpe']:+.3f} · 暴露 {pm['expo']:.1%} · §11 {pm['verdict']}", flush=True)


if __name__ == "__main__":
    main()
