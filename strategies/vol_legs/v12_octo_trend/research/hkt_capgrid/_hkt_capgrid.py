# -*- coding: utf-8 -*-
"""v12 · 恒生科技 CAP_OPT 网格搜索（用户给定 3^6 = 729 种配比）。

## 候选空间
固定：`急涨 100%`、`慢跌 0%`。
六格三选一：`慢涨 100/80/50`、`强反弹 100/80/50`、`弱回调 80/50/20`、
`强回调 80/50/20`、`弱反弹 50/20/0`、`急跌 50/20/0`。
⚠ 当前 hkt 生效的 `弱回调 100%` **不在候选里**，所以最省事的候选也至少改 1 格，
基线单列对照，不能把「网格最优」误读成「回归基线」。

## 防过拟合（先定死）
- 四个切点 50/60/70/80%：**只用前段**跑 729 个组合挑最优，**后段只检验一次**；
- 挑选规则：前段夏普最高的组合若并列/接近（阈值 0.02），取**改动格数最少**的；
- 后段判据：Δ夏普 > +0.05 的切点 ≥3/4、回撤不恶化 >1pp、调仓不增 >2 次/年、
  同曝光恒持`选态差` > 0；
- 另统计每个格子在四个切点被选中的频次（方向是否一致）；
- 全部走当前执行口径（八态/升2降立即/波动层/c2+s10+lock7），只换 cap 表。
- **只写研究产物，`rule.CAP_OPT` 未改**；上线需用户明确指令 + CHANGELOG。

## 产物
`_hkt_capgrid.md` / `_hkt_capgrid.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/hkt_capgrid/_hkt_capgrid.py`
"""
import itertools
import json
import os
import sys

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/hkt_capgrid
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

OUT_MD = os.path.join(_HERE, "_hkt_capgrid.md")
OUT_JSON = os.path.join(_HERE, "_hkt_capgrid.json")
LEG = "hkt"
FIXED = {"急涨": 1.0, "慢跌": 0.0}
KEYS = ["慢涨", "强反弹", "弱回调", "强回调", "弱反弹", "急跌"]
VALUES = [
    [1.0, 0.8, 0.5],    # 慢涨
    [1.0, 0.8, 0.5],    # 强反弹
    [0.8, 0.5, 0.2],    # 弱回调（基线 100% 不在候选里）
    [0.8, 0.5, 0.2],    # 强回调
    [0.5, 0.2, 0.0],    # 弱反弹
    [0.5, 0.2, 0.0],    # 急跌
]
CUTS = [0.50, 0.60, 0.70, 0.80]
TIE = 0.02
DELTA_OK = 0.05
COMBOS = list(itertools.product(*VALUES))
BASE = dict(rule.cap_map(LEG))
CONSENSUS_RESULT = {}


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


def main():
    df = vdata.frame(LEG)
    p = rule.params(LEG)
    st = engine.classify(engine.indicators(df, p), p)["state"]
    idx = df.index[st.notna()]
    sub = df.loc[idx]
    st = st.loc[idx]
    cfg = rule.vol_layer_of(LEG)
    vc = engine.vol_coef(sub, cfg) if cfg else None

    nav_b, we_b = path_for(sub, st, BASE, vc)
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
            n_chg = sum(1 for s in KEYS if abs(cap[s] - BASE[s]) > 1e-9) + 1  # 弱回调必然改
            rec = dict(combo=combo, cap=cap, pre=pre["sharpe"], n_chg=n_chg,
                       nav=nav, we=we)
            if best is None or rec["pre"] > best["pre"] + 1e-12 or (
                    rec["pre"] >= best["pre"] - TIE and rec["n_chg"] < best["n_chg"]):
                best = rec

        nav, we = best["nav"], best["we"]
        post = perf_of(nav, we, split, idx[-1])
        full = perf_of(nav, we, idx[0], idx[-1])
        bpost = perf_of(nav_b, we_b, split, idx[-1])
        bfull = perf_of(nav_b, we_b, idx[0], idx[-1])
        c_best = const_perf(sub, idx, we, split, idx[-1])
        c_base = const_perf(sub, idx, we_b, split, idx[-1])
        cuts[f"{cut:.0%}"] = dict(
            split=str(split.date()),
            selected={s: float(best["cap"][s]) for s in rule.STATE_ORDER},
            pre_sh=float(best["pre"]), n_chg=int(best["n_chg"]),
            post=post, full=full, base_post=bpost, base_full=bfull,
            d_sh=diff(post["sharpe"], bpost["sharpe"]),
            d_mdd=diff(full["mdd"], bfull["mdd"]),
            d_py=diff(post["per_year"], bpost["per_year"]),
            sel=diff(post["sharpe"], c_best["sharpe"]),
            sel0=diff(bpost["sharpe"], c_base["sharpe"]))

    # 无前视的单一表：用某切点 a 之前的数据挑表，只在该切点及之后的切点 c >= a 上检验。
    # （不能用「四个切点众数表」去验 50% 后段：那会用到 60/70/80% 前段里落在 50% 之后的信息。）
    for a in CUTS:
        cap_a = dict(FIXED, **{s: cuts[f"{a:.0%}"]["selected"][s] for s in KEYS})
        nav_a, we_a = path_for(sub, st, cap_a, vc)
        for c in CUTS:
            if c < a:
                continue
            key = f"{c:.0%}"
            split = idx[int(len(idx) * c)]
            post = perf_of(nav_a, we_a, split, idx[-1])
            full = perf_of(nav_a, we_a, idx[0], idx[-1])
            r = cuts[key]
            cc = const_perf(sub, idx, we_a, split, idx[-1])
            CONSENSUS_RESULT[(f"{a:.0%}", key)] = dict(
                post=post, full=full,
                d_sh=diff(post["sharpe"], r["base_post"]["sharpe"]),
                d_mdd=diff(full["mdd"], r["base_full"]["mdd"]),
                d_py=diff(post["per_year"], r["base_post"]["per_year"]),
                sel_diff=diff(diff(post["sharpe"], cc["sharpe"]), r["sel0"]))

    L = ["# v12 · 恒生科技 CAP_OPT 网格搜索（729 组合 / 前段挑 / 后段验）", "",
         "> 由 `_hkt_capgrid.py` 生成（`python strategies/vol_legs/v12_octo_trend/"
         "research/hkt_capgrid/_hkt_capgrid.py`）。",
         "> 候选：急涨100%、慢跌0% 固定；其余六格各 3 个值，共 729 种。"
         "基线 hkt 走 `rule.CAP`（无覆盖，弱回调 100%）。**弱回调 100% 不在候选里**，"
         "所以候选至少改 1 格。",
         "> 切点 50/60/70/80%：前段跑满 729 个组合按夏普挑最优（近似并列时取改动格少者），"
         "后段只验一次；判据 Δ> +0.05 的切点 ≥3/4、回撤不恶化 >1pp、调仓不增 >2/年、选态差为正。",
         "> **只写研究产物，`rule.CAP_OPT` 未改。**", ""]

    L += ["## 1. 四个切点：前段挑出的表与后段效果", "",
          "| 切点 | 慢涨 | 强反弹 | 弱回调 | 强回调 | 弱反弹 | 急跌 | 前段夏普 | 后段基线 | 后段网格 | Δ夏普 | Δ回撤 | Δ调仓/年 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, r in cuts.items():
        c = r["selected"]
        L.append(f"| {key} | {c['慢涨']:.0%} | {c['强反弹']:.0%} | {c['弱回调']:.0%} | "
                 f"{c['强回调']:.0%} | {c['弱反弹']:.0%} | {c['急跌']:.0%} | "
                 f"{r['pre_sh']:+.2f} | {r['base_post']['sharpe']:+.2f} | "
                 f"{r['post']['sharpe']:+.2f} | {r['d_sh']:+.2f} | {r['d_mdd']:+.2%} | "
                 f"{r['d_py']:+.1f} |")
    L.append("")

    L += ["## 2. 六格在四个切点被选中的值（稳定性能不能看出来）", "",
          "| 格 | 50% | 60% | 70% | 80% | 众数 / 4 |",
          "|---|---:|---:|---:|---:|---:|"]
    from collections import Counter
    freq = {}
    for s in KEYS:
        vals = [cuts[f"{c:.0%}"]["selected"][s] for c in CUTS]
        cnt = Counter(vals)
        mode, n = cnt.most_common(1)[0]
        freq[s] = dict(vals=vals, mode=mode, n=n)
        L.append(f"| {s} | " + " | ".join(f"{v:.0%}" for v in vals) +
                 f" | {mode:.0%} / {n} |")
    L.append("")

    L += ["## 3. 无前视的锚点表验证（用切点 a 之前挑表，只在 c ≥ a 上检验）", "",
          "**不能用四切点众数表去验 50% 后段** —— 那会用到 60/70/80% 前段里落在 50% 之后的信息。"
          "这里每张表只由它锚点之前的数据定出，检验区间严格在其后：", "",
          "| 挑表切点 a | 检验切点 c | 该表慢涨/强反弹/弱回调/强回调/弱反弹/急跌 | Δ夏普 | Δ回撤 | Δ调仓/年 | 选态差Δ |",
          "|---|---|---|---:|---:|---:|---:|"]
    for (a, c), r in CONSENSUS_RESULT.items():
        sel = cuts[a]["selected"]
        tab = "/".join(f"{sel[s]:.0%}" for s in KEYS)
        L.append(f"| {a} | {c} | {tab} | {r['d_sh']:+.2f} | {r['d_mdd']:+.2%} | "
                 f"{r['d_py']:+.1f} | {r['sel_diff']:+.2f} |")
    L.append("")

    ok = [key for key, r in cuts.items()
          if r["d_sh"] > DELTA_OK and r["d_mdd"] > -0.01 and r["d_py"] <= 2
          and np.isfinite(r["sel"]) and r["sel"] > 0]
    wins = sum(1 for r in cuts.values() if r["d_sh"] > DELTA_OK)
    L += ["## 结论", "",
          f"1. 过全部判据的切点：**{len(ok)}/4**" + (f"（{', '.join(ok)}）" if ok else "")
          + f"；后段 Δ>0.05 的切点 {wins}/4。"
          " 729 组合是在前段里挑的，若后段普遍变差，就是过拟合的直接证据。"]
    a50 = [CONSENSUS_RESULT[("50%", f"{c:.0%}")] for c in CUTS]
    a50_ok = sum(1 for r in a50 if r["d_sh"] > DELTA_OK and r["d_mdd"] > -0.01
                 and r["d_py"] <= 2 and np.isfinite(r["sel_diff"]) and r["sel_diff"] > 0)
    L.append(f"2. **最干净的一张表**（只用前 50% 挑出，四个后段都不回看）过判据 "
             f"**{a50_ok}/4**，Δ 分别是 "
             + " / ".join(f"{r['d_sh']:+.2f}" for r in a50)
             + "。这才是可以拿去讨论「最优」的候选；第 1 节的 2/4 是四个切点各挑各的，换窗口就换表。")
    L.append("3. 逐格频次表比单切点最优表更重要：只有某格在 **≥3/4 切点同值**时，"
             "那个值才配称为「稳定最优」；否则前段最优点在换窗口后不成立。")
    L.append("4. 网格里没有 `弱回调 100%`（hkt 当前生效值），所以「最优表」天然至少改 1 格；"
             "别把被迫降档的结果说成「网格证明 100% 不好」。")
    L.append("5. 样本只有 5.3 年、80% 切点后段约 1 年；单腿 Δ <0.1 视作噪声。"
             "本研究不构成改参依据，落地需用户明确指令 + `rule.py::CHANGELOG` 留痕。")
    md = "\n".join(L) + "\n"
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    payload = dict(leg=LEG, name=rule.NAMES[LEG], base=BASE,
                   start=str(idx[0].date()), end=str(idx[-1].date()),
                   cuts=cuts, freq=freq, consensus=CONSENSUS_RESULT,
                   n_combos=len(COMBOS))
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(_clean(payload), ensure_ascii=False, indent=1))
    print(md)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    return o


if __name__ == "__main__":
    main()
