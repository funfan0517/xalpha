# -*- coding: utf-8 -*-
"""v12 七腿 · 场外「7 日内赎回费 1.5%」的执行层控制方案对比。

## 为什么单独算
`rule.FEE_SIDE` 只有单边 5bp（ETF 口径），完全没有惩罚性赎回费。场外基金持有 **不足 7 个
自然日** 赎回要收 1.5%，而 v12 八态许可只有 0/20/50/100 四档、降格立即生效，调仓间隔中位数
就是 7 天 —— 一半的卖出会踩到这条费率。先量化现状，再比几种执行层控制。

## 口径
- 只改**执行**（目标仓位 -> 实际可成交仓位），不改任何状态判定/许可表；目标是找到能落回
  `rule.py` 的旋钮，而不是另起一条策略。
- 费用：买入与卖出都收 `rule.FEE_SIDE`(5bp)；卖出时按 **FIFO 批次** 逐笔判持有天数，
  `< min_hold` 自然日的份额额外收 `penalty`(1.5%)。
- 净值：`t 日收盘出目标 -> t+1 承担收益`，空仓计 `rule.CASH_ANNUAL`。

## 方案
| key | 含义 |
|---|---|
| `free` | 现状：目标即持仓，只收 5bp（= `engine.run` 的口径，用作校验） |
| `free_pen` | 现状 + 1.5% 惩罚费（真实场外成本） |
| `lock7` | 不足 7 日自然日的份额**不许卖**（卖单顺延，FIFO 只卖老批次） |
| `lock7_c2` | `lock7` + 目标双向 2 日确认（降格也要连 2 日才动，原版降格立即） |
| `lock7_s15` | `lock7` + 执行层幅度阈值 15pp |
| `lock7_s20` | `lock7` + 执行层幅度阈值 20pp |
| `gap5` | 任何调仓后 5 个交易日内不再动（时间死区，无锁仓） |
| `gap5_c2` | `gap5` + 双向 2 日确认 |

产物：`_fee7_gate.md` / `_fee7_gate.json`。机械规则输出，非投资建议。
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/fee7_gate
_STRAT = os.path.dirname(os.path.dirname(_HERE))            # v12_octo_trend
_VL = os.path.dirname(_STRAT)                               # vol_legs
_ROOT = os.path.dirname(os.path.dirname(_VL))
# 顺序必须是「近的插到最后」：本策略目录要排在 vol_legs 之前，
# 否则 `import rule/data/engine` 会解析成 vol_legs 根目录那份（无 TRADING_DAYS）。
for _p in (_VL, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine  # noqa: E402
import rule    # noqa: E402

OUT_MD = os.path.join(_HERE, "_fee7_gate.md")
OUT_JSON = os.path.join(_HERE, "_fee7_gate.json")

CASH_D = (1.0 + rule.CASH_ANNUAL) ** (1.0 / rule.TRADING_DAYS) - 1.0


# ------------------------------------------------------------------ 目标序列变换
def confirm(w, n=2):
    """双向 N 日确认：目标要连续 N 日同向才切（原版升格 2 日、降格立即）。"""
    v = w.to_numpy(dtype=float)
    out = np.empty(len(v))
    cur = v[0] if len(v) else 0.0
    pend, cnt = None, 0
    for i, x in enumerate(v):
        if abs(x - cur) < 1e-12:
            pend, cnt = None, 0
        elif pend is not None and abs(x - pend) < 1e-12:
            cnt += 1
        else:
            pend, cnt = x, 1
        if pend is not None and cnt >= n:
            cur, pend, cnt = pend, None, 0
        out[i] = cur
    return pd.Series(out, index=w.index)


def step_seq(w, th=0.15):
    """幅度阈值 latch：|新目标 − 现仓| ≥ th 才改，否则维持。"""
    v = w.to_numpy(dtype=float)
    out = np.empty(len(v))
    cur = v[0] if len(v) else 0.0
    for i, x in enumerate(v):
        if abs(x - cur) >= th - 1e-12:
            cur = x
        out[i] = cur
    return pd.Series(out, index=w.index)


# ------------------------------------------------------------------ 执行模拟
def exec_sim(w_tgt, px, mode="free", min_hold=7, gap=0,
             penalty=0.015, base=rule.FEE_SIDE, stop_loss=None, sl_scope="lot",
             sl_mode="px"):
    """目标仓位 -> 可成交仓位 + 费用明细。返回 dict(w, nav, perf_extras...)。

    `stop_loss` = 止损豁免：浮亏超过该比例时允许**破锁卖出**（照付 1.5%）。
    `sl_scope` = "lot" 按批次判（该笔自己亏 8%），"pos" 按整体判（持仓均价亏 8%）。
    `sl_mode`  = "px" 看买入成本浮亏，"dd" 看距 20 日最高点的回撤。
    """
    idx = w_tgt.index
    w_tgt = w_tgt.astype(float).clip(0.0, 1.0)
    lots = []                       # [[买入日, 份额, 买入价], ...] FIFO
    cur = 0.0
    out = np.zeros(len(idx))
    pen_cost = np.zeros(len(idx))
    n_sell = 0
    n_sell_small = 0                # 触发 1.5% 的卖单数
    n_break = 0                     # 因止损豁免而破锁的卖单数
    sell_amt = 0.0
    small_amt = 0.0
    last_pos = -10 ** 9
    tgt_log = w_tgt.to_numpy(dtype=float)
    px_log = px.to_numpy(dtype=float)
    dd_log = (px / px.rolling(20, min_periods=1).max() - 1.0).to_numpy(dtype=float)

    for k, t in enumerate(idx):
        tgt = float(tgt_log[k])
        px_t = float(px_log[k])
        # 时间死区：距上次调仓不足 gap 个交易日就完全不动（含加仓）
        if gap and (k - last_pos) < gap:
            out[k] = cur
            continue
        delta = tgt - cur
        if delta > 1e-12:
            lots.append([t, delta, px_t])
            cur = tgt
            last_pos = k
        elif delta < -1e-12:
            need = -delta
            if mode != "lock":
                avail = cur
            elif stop_loss and sl_mode == "dd":
                # 距 20 日高点回撤超过阈值 -> 整体破锁（不按批次：持仓可能仍浮盈）
                avail = cur if dd_log[k] < -stop_loss else \
                    sum(qq for d, qq, _pb in lots if (t - d).days >= min_hold)
            elif stop_loss and sl_scope == "pos" and cur > 0:
                avg = sum(qq * pb for _d, qq, pb in lots) / cur
                if avg > 0 and px_t / avg - 1.0 < -stop_loss:
                    avail = cur                       # 整体浮亏破锁
                else:
                    avail = sum(qq for d, qq, _pb in lots if (t - d).days >= min_hold)
            elif stop_loss:
                avail = sum(qq for d, qq, pb in lots
                            if (t - d).days >= min_hold or (px_t / pb - 1.0 < -stop_loss))
            else:
                avail = sum(qq for d, qq, _pb in lots if (t - d).days >= min_hold)
            q = min(need, avail)
            if q > 1e-12:
                rem = q
                pen_amt = 0.0
                broke = False
                while rem > 1e-12 and lots:
                    d, qq, _pb = lots[0]
                    use = min(qq, rem)
                    if (t - d).days < min_hold:
                        pen_amt += use * penalty
                        broke = True
                    qq -= use
                    rem -= use
                    if qq <= 1e-12:
                        lots.pop(0)
                    else:
                        lots[0][1] = qq
                if broke and mode == "lock":
                    n_break += 1
                pen_cost[k] = pen_amt
                n_sell += 1
                sell_amt += q
                if pen_amt > 0:
                    n_sell_small += 1
                    small_amt += q
                cur -= q
                last_pos = k
        out[k] = cur

    w = pd.Series(out, index=idx)
    dw = w.diff().fillna(w).abs()
    cost = dw * base + pen_cost
    w_eff = w.shift(1).fillna(0.0)
    ret = px.pct_change().fillna(0.0)
    port = w_eff * ret + (1.0 - w_eff) * CASH_D - cost
    nav = (1.0 + port).cumprod()
    m = engine.perf(nav)
    years = (idx[-1] - idx[0]).days / 365.25
    return dict(
        w=w, nav=nav, cost=cost, **m,
        n_switch=int((dw > 1e-9).sum()),
        per_year=round(float((dw > 1e-9).sum()) / years, 1),
        pen_pp_year=round(float(pen_cost.sum()) / years * 100.0, 2),
        n_sell=n_sell, n_sell_small=n_sell_small, n_break=n_break,
        small_share=round(small_amt / sell_amt, 3) if sell_amt > 0 else 0.0,
        expo=round(float(w.mean()), 3),
    )


SCHEMES = [
    ("free", dict(mode="free", _pen=0.0)),        # 基准：与 engine.run 同口径（无 1.5%）
    ("free_pen", dict(mode="free")),
    ("lock7", dict(mode="lock", min_hold=7)),
    ("lock7_c2", dict(mode="lock", min_hold=7, _c=2)),
    ("lock7_s15", dict(mode="lock", min_hold=7, _s=0.15)),
    ("lock7_s20", dict(mode="lock", min_hold=7, _s=0.20)),
    # 止损豁免：浮亏超过阈值时允许破锁卖出（照付 1.5%）
    ("lock7_sl3", dict(mode="lock", min_hold=7, _sl=0.03)),
    ("lock7_sl5", dict(mode="lock", min_hold=7, _sl=0.05)),
    ("lock7_sl8", dict(mode="lock", min_hold=7, _sl=0.08)),
    ("lock7_sl12", dict(mode="lock", min_hold=7, _sl=0.12)),
    ("lock7_sl8_pos", dict(mode="lock", min_hold=7, _sl=0.08, _sls="pos")),
    # 换触发量：不看买入成本浮亏，看「距 20 日高点回撤」
    ("lock7_dd5", dict(mode="lock", min_hold=7, _sl=0.05, _slm="dd")),
    ("lock7_dd8", dict(mode="lock", min_hold=7, _sl=0.08, _slm="dd")),
    ("lock7_sl8_s20", dict(mode="lock", min_hold=7, _sl=0.08, _s=0.20)),
    ("gap5", dict(mode="free", gap=5)),
    ("gap5_c2", dict(mode="free", gap=5, _c=2)),
]


SPLIT = pd.Timestamp("2019-01-01")     # 前/后段分界（长腿 2005 起，前后各 13 / 8 年）
ROLL_YEARS = 3                         # 滚动窗口长度（短腿只有后段，只能这么验）


def seg_perf(nav, a, b):
    """截取 [a, b] 区间、段首归 1 后的绩效（年化/回撤都是段内口径）。"""
    s = nav.loc[a:b]
    if len(s) < 60:
        return None
    return engine.perf(s / s.iloc[0])


def _pair(nav_a, nav_b, a, b, tag):
    p1, p2 = seg_perf(nav_a, a, b), seg_perf(nav_b, a, b)
    if not p1 or not p2:
        return None
    return dict(tag=tag, a=str(pd.Timestamp(a).date()), b=str(pd.Timestamp(b).date()),
                y_a=round(p1["ann"], 4), y_b=round(p2["ann"], 4),
                m_a=round(p1["mdd"], 4), m_b=round(p2["mdd"], 4),
                dy=round(float(p2["ann"] - p1["ann"]), 4),
                dm=round(float(p2["mdd"] - p1["mdd"]), 4))


def robustness(nav_a, nav_b):
    """A/B 两版的分段稳健性：前后两段（能切就切）+ 3 年滚动窗口胜率。"""
    idx = nav_a.index
    split = [x for x in (_pair(nav_a, nav_b, idx[0], SPLIT - pd.Timedelta(days=1), "前段"),
                         _pair(nav_a, nav_b, SPLIT, idx[-1], "后段")) if x]
    roll, cur, win = [], idx[0], pd.DateOffset(years=ROLL_YEARS)
    while cur + win <= idx[-1]:
        x = _pair(nav_a, nav_b, cur, cur + win,
                  f"{cur:%Y-%m}~{(cur + win):%Y-%m}")
        if x:
            roll.append(x)
        cur = cur + pd.DateOffset(years=1)
    good = sum(1 for x in roll if x["dy"] >= 0 and x["dm"] >= 0)
    if len(split) == 2:
        ok = sum(1 for x in split if x["dy"] >= 0 and x["dm"] >= 0)
        verdict = ("✅ 两段同向改善" if ok == 2 else
                   "❌ 两段同向恶化" if ok == 0 else "⚠ 两段不一致")
    elif roll:
        verdict = (f"🟡 仅滚动窗口（{good}/{len(roll)} 胜）"
                   if good >= 0.7 * len(roll) else f"❌ 仅滚动窗口（{good}/{len(roll)} 胜）")
    else:
        verdict = "— 样本太短"
    return dict(split=split, roll=roll, roll_win=good, roll_n=len(roll), verdict=verdict)


def run_leg(leg):
    r = engine.backtest_leg(leg)
    df, w0 = r["df"], r["w"]
    px = df["close"]
    rows, saved = [], {}
    for key, cfg in SCHEMES:
        wt = w0.copy()
        if cfg.get("_c"):
            wt = confirm(wt, cfg["_c"])
        if cfg.get("_s"):
            wt = step_seq(wt, cfg["_s"])
        got = exec_sim(wt, px, mode=cfg.get("mode", "free"),
                       min_hold=cfg.get("min_hold", 7), gap=cfg.get("gap", 0),
                       penalty=cfg.get("_pen", 0.015),
                       stop_loss=cfg.get("_sl"), sl_scope=cfg.get("_sls", "lot"),
                       sl_mode=cfg.get("_slm", "px"))
        saved[key] = got
        rows.append(dict(scheme=key,
                         **{k: v for k, v in got.items() if k not in ("w", "nav", "cost")}))
    # 参考值用 `engine.run` 的全样本口径（`r["nav"]` 是 WARMUP 后的子区间，年化会虚高）
    return dict(leg=leg, name=rule.NAMES[leg],
                start=str(px.index[0].date()), end=str(px.index[-1].date()),
                rows=rows, ref=engine.perf(engine.run(df, w0)),
                # 只验 c2（lock7 为基准），它是唯一在多条腿上"年化持平、回撤改善"的一层
                c2=robustness(saved["lock7"]["nav"], saved["lock7_c2"]["nav"]),
                # 最终推荐的 lock7 要跟「现状+1.5%」（free_pen）比，不是跟理想的 free 比：
                # 锁仓的代价是执行延迟（相对 free 必然略差），收益是躲掉 1.5% 罚款。
                lock=robustness(saved["free_pen"]["nav"], saved["lock7"]["nav"]))


def render(res):
    L = ["# v12 七腿 · 场外 7 日内赎回费 1.5% · 执行层控制对比", "",
         "> 由 `_fee7_gate.py` 生成。只改执行层（目标 -> 可成交），不改八态判定与许可表。",
         "> 费用：买卖各 5bp；卖出按 FIFO 批次，持有 <7 自然日的份额额外收 1.5%。",
         "> `free` 行与 `engine.run` 口径一致，用于校验模拟器。", ""]
    hdr = ("| 方案 | 年化 | 夏普 | 回撤 | 调仓/年 | 惩罚费 pp/年 | 小额卖出占比 | 破锁卖单 | 曝光 |")
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for one in res:
        L += [f"## {one['name']}（`{one['leg']}`）{one['start']} ~ {one['end']}", "",
              hdr, sep]
        for x in one["rows"]:
            L.append(
                f"| {x['scheme']} | {x['ann']:+.2%} | {x['sharpe']:.2f} | {x['mdd']:.2%} | "
                f"{x['per_year']} | {x['pen_pp_year']:.2f} | {x['small_share']:.0%} | "
                f"{x['n_break']} | {x['expo']:.0%} |")
        L += ["", f"> `engine.run` 参考：年化 {one['ref']['ann']:+.2%} / 夏普 {one['ref']['sharpe']:.2f} / "
              f"回撤 {one['ref']['mdd']:.2%}", ""]
        for key, label, hdr2 in (
                ("lock", "lock7 相对 现状+1.5%", ("年化 现状 → lock7", "回撤 现状 → lock7")),
                ("c2", "lock7_c2 相对 lock7", ("年化 lock7 → c2", "回撤 lock7 → c2"))):
            rb = one.get(key) or {}
            if not rb:
                continue
            L += [f"**分段验证（{label}）**：{rb['verdict']}", "",
                  f"| 段 | 区间 | {hdr2[0]} | {hdr2[1]} | Δ年化 | Δ回撤 |",
                  "|---|---|---:|---:|---:|---:|"]
            for x in rb["split"]:
                L.append(f"| {x['tag']} | {x['a']} ~ {x['b']} | {x['y_a']:+.2%} → {x['y_b']:+.2%} | "
                         f"{x['m_a']:+.2%} → {x['m_b']:+.2%} | {x['dy']:+.2%} | {x['dm']:+.2%} |")
            if not rb["split"]:
                L.append("| — | 样本不足两段 | — | — | — | — |")
            L += ["", f"> 3 年滚动窗口 {rb['roll_win']}/{rb['roll_n']} 胜（年化与回撤同时不劣）；"
                  f"逐窗明细见 `_fee7_gate.json`", ""]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description="v12 场外 7 日赎回费执行层方案对比")
    ap.add_argument("--leg", action="append", choices=list(rule.LEGS), help="只跑指定腿")
    args = ap.parse_args()
    legs = args.leg or list(rule.LEG_ORDER)
    res = [run_leg(x) for x in legs]
    txt = render(res)
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(txt)
    json.dump(res, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(txt)
    print("产物:", os.path.relpath(OUT_MD, _ROOT), "|", os.path.relpath(OUT_JSON, _ROOT))


if __name__ == "__main__":
    main()
