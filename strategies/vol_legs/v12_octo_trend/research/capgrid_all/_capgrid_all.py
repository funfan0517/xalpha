# -*- coding: utf-8 -*-
"""v12 · 七腿 CAP_OPT 网格搜索（每腿 729 组合，用户给定候选集）。

## 候选空间（对每条腿都一样）
固定：`急涨 100%`、`慢跌 0%`；
六格三选一：`慢涨 100/80/50`、`强反弹 100/80/50`、`弱回调 80/50/20`、
`强回调 80/50/20`、`弱反弹 50/20/0`、`急跌 50/20/0`。
⚠ 当前各腿生效的 `弱回调 100%` 不在候选里，所以任何候选都至少改 1 格；
基线单列对照，不能把「网格最优」误读成「网格证明基线 100% 不好」。

## 防过拟合（先定死，与 hkt_capgrid 同口径）
- 四切点 50/60/70/80%：只用前段在 729 组合里按夏普挑最优（近似并列取改动格少者）；
- **锚点表**：只用前 50% 挑出的那张表，固定不动，在四个后段全部检验（无前视）；
- 后段判据：Δ夏普 > +0.05 的切点 ≥3/4、回撤不恶化 >1pp、调仓不增 >2/年、
  同曝光恒持`选态差` > 0；
- 另看锚点表在**后 50%** 内的 1 年滚动窗口，Δ>0 占比 >50% 才算稳定；
- 七腿共 5103 次前段挑参，多重检验很重：**只有锚点 4/4 过且滚动多数为正才列为候选**，
  其余一律「维持基线」。
- 只写研究产物，**不改 `rule.CAP_OPT`**；落地需用户逐腿明确指令 + `CHANGELOG`。

## 产物
`_capgrid_all.md` / `_capgrid_all.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/capgrid_all/_capgrid_all.py`
"""
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/capgrid_all
_RES = os.path.dirname(_HERE)                               # v12/research
_V12 = os.path.dirname(_RES)                                # v12_octo_trend
_STRAT = os.path.dirname(os.path.dirname(_V12))             # strategies/
for _p in (_V12, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine                 # noqa: E402
import rule                   # noqa: E402
import data as vdata          # noqa: E402
import _exec_gate as eg       # noqa: E402

OUT_MD = os.path.join(_HERE, "_capgrid_all.md")
OUT_JSON = os.path.join(_HERE, "_capgrid_all.json")

FIXED = {"急涨": 1.0, "慢跌": 0.0}
KEYS = ["慢涨", "强反弹", "弱回调", "强回调", "弱反弹", "急跌"]
VALUES = [
    [1.0, 0.8, 0.5],
    [1.0, 0.8, 0.5],
    [0.8, 0.5, 0.2],
    [0.8, 0.5, 0.2],
    [0.5, 0.2, 0.0],
    [0.5, 0.2, 0.0],
]
CUTS = [0.50, 0.60, 0.70, 0.80]
TIE = 0.02
DELTA_OK = 0.05
COMBOS = list(itertools.product(*VALUES))


def perf_of(nav, w, a, b):
    seg = nav.loc[a:b]
    if len(seg) < 60:
        return None
    seg = seg / seg.iloc[0]
    p = engine.perf(seg)
    ws = w.loc[a:b]
    yrs = max((ws.index[-1] - ws.index[0]).days / 365.25, 1e-9)
    acts = int((ws.diff().fillna(ws).abs() > 1e-9).sum())
    return dict(sharpe=p["sharpe"], ann=p["ann"], mdd=p["mdd"],
                per_year=acts / yrs, expo=float(ws.mean()))


def diff(a, b):
    return float(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan


def path_for(sub, st, cap, vc):
    w = engine.positions(st, up_confirm=rule.UP_CONFIRM, cap_map=cap)
    if vc is not None:
        w = pd.concat([w, vc.rename("sc")], axis=1).min(axis=1)
    wt = engine.shape_target(w)
    nav = engine.run_offshore(sub, wt, shape=False, min_hold=7)
    we = eg.gate(wt, sub["close"], 7)
    return nav, we


def const_perf(sub, idx, we, a, b):
    expo = float(we.loc[we.index >= a].mean())
    wc = engine.shape_target(pd.Series(expo, index=idx))
    nvc = engine.run_offshore(sub, wc, shape=False, min_hold=7)
    return perf_of(nvc, wc, a, b)


def run_leg(leg):
    df = vdata.frame(leg)
    p = rule.params(leg)
    st = engine.classify(engine.indicators(df, p), p)["state"]
    idx = df.index[st.notna()]
    sub = df.loc[idx]
    st = st.loc[idx]
    cfg = rule.vol_layer_of(leg)
    vc = engine.vol_coef(sub, cfg) if cfg else None
    base = dict(rule.cap_map(leg))
    nav_b, we_b = path_for(sub, st, base, vc)

    cuts = {}
    for cut in CUTS:
        k = int(len(idx) * cut)
        pre_end, split = idx[k - 1], idx[k]
        best = None
        for combo in COMBOS:
            cap = dict(FIXED, **dict(zip(KEYS, combo)))
            nav, we = path_for(sub, st, cap, vc)
            pre = perf_of(nav, we, idx[0], pre_end)
            if not pre:
                continue
            n_chg = sum(1 for s in KEYS if abs(cap[s] - base[s]) > 1e-9) + 1
            rec = dict(cap=cap, pre=pre["sharpe"], n_chg=n_chg)
            if best is None or rec["pre"] > best["pre"] + 1e-12 or (
                    rec["pre"] >= best["pre"] - TIE and rec["n_chg"] < best["n_chg"]):
                best = rec
        nav, we = path_for(sub, st, best["cap"], vc)
        post = perf_of(nav, we, split, idx[-1])
        full = perf_of(nav, we, idx[0], idx[-1])
        bpost = perf_of(nav_b, we_b, split, idx[-1])
        bfull = perf_of(nav_b, we_b, idx[0], idx[-1])
        cc = const_perf(sub, idx, we, split, idx[-1])
        cb = const_perf(sub, idx, we_b, split, idx[-1])
        cuts[f"{cut:.0%}"] = dict(
            split=str(split.date()), selected={s: float(best["cap"][s]) for s in rule.STATE_ORDER},
            pre_sh=float(best["pre"]), n_chg=int(best["n_chg"]),
            post=post, full=full, base_post=bpost, base_full=bfull,
            d_sh=diff(post["sharpe"], bpost["sharpe"]),
            d_mdd=diff(full["mdd"], bfull["mdd"]),
            d_py=diff(post["per_year"], bpost["per_year"]),
            sel=diff(post["sharpe"], cc["sharpe"]),
            sel0=diff(bpost["sharpe"], cb["sharpe"]))

    freq = {s: dict(mode=Counter([cuts[f"{c:.0%}"]["selected"][s] for c in CUTS]).most_common(1)[0][0],
                    vals=[cuts[f"{c:.0%}"]["selected"][s] for c in CUTS])
            for s in KEYS}

    # 锚点表（前 50% 定出），四个后段固定检验
    anchor_cap = dict(FIXED, **{s: cuts["50%"]["selected"][s] for s in KEYS})
    nav_a, we_a = path_for(sub, st, anchor_cap, vc)
    anchor = {}
    for cut in CUTS:
        key = f"{cut:.0%}"
        split = idx[int(len(idx) * cut)]
        post = perf_of(nav_a, we_a, split, idx[-1])
        full = perf_of(nav_a, we_a, idx[0], idx[-1])
        r = cuts[key]
        cc = const_perf(sub, idx, we_a, split, idx[-1])
        anchor[key] = dict(
            post=post, full=full,
            d_sh=diff(post["sharpe"], r["base_post"]["sharpe"]),
            d_mdd=diff(full["mdd"], r["base_full"]["mdd"]),
            d_py=diff(post["per_year"], r["base_post"]["per_year"]),
            sel_diff=diff(diff(post["sharpe"], cc["sharpe"]), r["sel0"]))

    # 后 50% 内 1 年滚动
    roll = []
    t = idx[int(len(idx) * 0.50)]
    while t + pd.DateOffset(years=1) <= idx[-1]:
        b = min(t + pd.DateOffset(years=1), idx[-1])
        a = perf_of(nav_a, we_a, t, b)
        z = perf_of(nav_b, we_b, t, b)
        if a and z:
            roll.append(dict(start=str(t.date()), end=str(b.date()),
                             d=diff(a["sharpe"], z["sharpe"])))
        t += pd.DateOffset(years=1)
    roll_ds = [r["d"] for r in roll if np.isfinite(r["d"])]
    roll_win = sum(1 for d in roll_ds if d > 0)

    passed = [key for key, r in anchor.items()
              if r["d_sh"] > DELTA_OK and r["d_mdd"] > -0.01 and r["d_py"] <= 2
              and np.isfinite(r["sel_diff"]) and r["sel_diff"] > 0]
    recommend = len(passed) == 4 and len(roll_ds) >= 2 and roll_win / len(roll_ds) > 0.5

    return dict(leg=leg, name=rule.NAMES[leg], start=str(idx[0].date()), end=str(idx[-1].date()),
                base=base, cuts=cuts, freq=freq, anchor_cap=anchor_cap,
                anchor=anchor, roll=roll, roll_win=roll_win, roll_n=len(roll_ds),
                passed=passed, recommend=bool(recommend))


def render(res):
    L = ["# v12 · 七腿 CAP_OPT 网格搜索（每腿 729 组合 / 前段挑 / 无前视验）", "",
         "> 由 `_capgrid_all.py` 生成（`python strategies/vol_legs/v12_octo_trend/"
         "research/capgrid_all/_capgrid_all.py`）。",
         "> 候选 = 急涨100%/慢跌0% 固定，其余六格各 3 值；每腿 4 切点前段挑表，"
         "**锚点表只用前 50% 定出、四个后段固定检验**，再看后 50% 的 1 年滚动。",
         "> 判据：Δ> +0.05 的切点 ≥3/4、回撤不恶化 >1pp、调仓不增 >2/年、选态差为正、"
         "滚动 Δ>0 占比 >50%。七腿共 5103 次前段挑参，只有锚点 **4/4** 过才列为候选。",
         "> **只写研究产物，`rule.CAP_OPT` 未改**；候选要落地需用户逐腿明确指令。", ""]

    L += ["## 1. 锚点表（前 50% 定出）后段 Δ夏普", "",
          "| 腿 | 50% | 60% | 70% | 80% | 过判据 | 滚动 | 推荐改 |",
          "|---|---:|---:|---:|---:|---:|---:|---|"]
    for one in res:
        ds = [one["anchor"][f"{c:.0%}"]["d_sh"] for c in CUTS]
        chg = [s for s in rule.STATE_ORDER
               if abs(one["anchor_cap"][s] - one["base"][s]) > 1e-9]
        L.append(f"| {one['name']} | " + " | ".join(f"{d:+.2f}" for d in ds) +
                 f" | {len(one['passed'])}/4 | {one['roll_win']}/{one['roll_n']} | "
                 + ("、".join(f"{s}{one['base'][s]:.0%}→{one['anchor_cap'][s]:.0%}" for s in chg)
                    or "—") + " |")
    L.append("")

    L += ["## 2. 最优档位矩阵（推荐表；未过判据的腿维持基线）", "",
          "| 腿 | 急涨 | 慢涨 | 弱回调 | 强回调 | 急跌 | 慢跌 | 弱反弹 | 强反弹 | 结论 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for one in res:
        cap = one["anchor_cap"] if one["recommend"] else one["base"]
        d = [one["anchor"][f"{c:.0%}"]["d_sh"] for c in CUTS]
        verdict = ("候选：锚点 4/4 + 滚动多数" if one["recommend"] else
                   f"维持基线（锚点 {len(one['passed'])}/4、滚动 {one['roll_win']}/{one['roll_n']}）")
        L.append(f"| {one['name']} | " +
                 " | ".join(f"{cap[s]:.0%}" for s in rule.STATE_ORDER) +
                 f" | {verdict} |")
    L.append("")

    L += ["## 3. 六格在四切点被挑中的稳定性（众数 / 4）", "",
          "| 腿 | 慢涨 | 强反弹 | 弱回调 | 强回调 | 弱反弹 | 急跌 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for one in res:
        L.append(f"| {one['name']} | " + " | ".join(
            f"{one['freq'][s]['mode']:.0%}/{sum(1 for v in one['freq'][s]['vals'] if abs(v-one['freq'][s]['mode'])<1e-9)}"
            for s in KEYS) + " |")
    L.append("")

    rec = [one for one in res if one["recommend"]]
    L += ["## 结论", "",
          f"1. 锚点表 4/4 过判据且滚动多数为正的腿：**{len(rec)}/7**"
          + (f"（{', '.join(one['name'] for one in rec)}）。" if rec else "。")]
    L.append("2. 逐腿后段 Δ 为正最多的是 "
             + ("、".join(f"{one['name']} 均值 {np.nanmean([one['anchor'][f'{c:.0%}']['d_sh'] for c in CUTS]):+.2f}"
                         for one in sorted(res, key=lambda x: -np.nanmean(
                             [x['anchor'][f'{c:.0%}']['d_sh'] for c in CUTS]))[:3])
                if res else "无") + " —— 但 Δ 大不等于可通过，还要看回撤/换手/滚动。")
    L.append("3. `弱回调 100%`（各腿现生效值）不在候选里，所以每张候选表至少改 1 格；"
             "网格胜出不等于证明基线 100% 不好，只说明在你给的候选集里谁更好。")
    L.append("4. 七腿 × 729 组合 × 4 切点 = 20412 次前段挑参，多重检验压力很大；"
             "把「4/4 + 滚动多数 + 换手不增」同时过才列为候选，仍有幸存者偏差，"
             "单腿 Δ <0.1 当噪声。")
    L.append("5. **落地状态：无。** 本研究不改 `rule.CAP_OPT`；上板要逐腿用户指令 + "
             "`rule.py::CHANGELOG` 留痕 + 重跑回测/日报。")
    return "\n".join(L) + "\n"


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    return o


def main():
    res = []
    for leg in rule.LEG_ORDER:
        print(f"  running {leg} ...", flush=True)
        res.append(run_leg(leg))
    md = render(res)
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(clean(res), ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
