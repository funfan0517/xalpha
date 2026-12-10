# -*- coding: utf-8 -*-
"""v12 · 单独验证「去掉翻转 2 日」（FLIP_CONFIRM=2 → 1）。

## 要回答什么
组件消融里 `no_flip2` 的 60/40 单折 Δ 只有 +0.02（噪声内）。本课题把它单独拎出来做
**多切点 + 滚动窗口**验证，看它是真中性、还是单折偶然。

含义：`flip_confirm=2` = 强回调/强反弹连续 2 日才翻 regime（当日态不变，次日起生效）；
改成 1 = 出现 1 天强回调/强反弹，次日就换四态词表。只动这一个参数，其余
（八态、CAP+CAP_OPT、升2降立即、波动层、c2+s10+lock7）全保持当前生效口径。

## 判据（先定死）
- 切点 50/60/70/80%：后段夏普 Δ > **+0.05** 的切点 ≥3/4 才算有正收益；
- 任一腿在 ≥3/4 切点 Δ < −0.10 判为有害；
- 全样本与 3 年滚动窗口（1 年步进）：Δ 多数为正、且不加剧回撤/调仓；
- 另外给「同曝光恒持」的选态差，分离「判定更准」与「仓位不同」。
- **只写研究产物，不改 `rule.py` / `engine.py`**；要落地仍需用户明确指令。

## 产物
`_flip2.md` / `_flip2.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/flip2/_flip2.py`
"""
import json
import os
import sys

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/flip2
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

OUT_MD = os.path.join(_HERE, "_flip2.md")
OUT_JSON = os.path.join(_HERE, "_flip2.json")
CUTS = [0.50, 0.60, 0.70, 0.80]
DELTA_OK = 0.05
HURT = -0.10


# ------------------------------------------------------------------ 工具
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


def run_variant(sub, st, cap, cfg):
    w = engine.positions(st, up_confirm=rule.UP_CONFIRM, cap_map=cap)
    if cfg:
        w = pd.concat([w, engine.vol_coef(sub, cfg).rename("sc")], axis=1).min(axis=1)
    wt = engine.shape_target(w)
    nav = engine.run_offshore(sub, wt, shape=False, min_hold=7)
    we = eg.gate(wt, sub["close"], 7)
    return nav, we


def run_leg(leg):
    df = vdata.frame(leg)
    p = rule.params(leg)
    ind = engine.indicators(df, p)
    st2 = engine.classify(ind, p)["state"]
    st1 = engine.classify(ind, dict(p, flip_confirm=1))["state"]
    idx = df.index[st2.notna()]
    sub = df.loc[idx]
    cfg = rule.vol_layer_of(leg)
    cap = rule.cap_map(leg)

    nav2, we2 = run_variant(sub, st2.loc[idx], cap, cfg)
    nav1, we1 = run_variant(sub, st1.loc[idx], cap, cfg)

    # 同曝光恒持（用基准 full 的后段/样本均值，分别按切点算）
    cuts = {}
    for cut in CUTS:
        k = int(len(idx) * cut)
        split = idx[k]
        a2 = perf_of(nav2, we2, split, idx[-1])
        a1 = perf_of(nav1, we1, split, idx[-1])
        f2 = perf_of(nav2, we2, idx[0], idx[-1])
        f1 = perf_of(nav1, we1, idx[0], idx[-1])
        expo2 = float(we2.loc[we2.index >= split].mean())
        expo1 = float(we1.loc[we1.index >= split].mean())
        # 恒持专用 nav（常数目标，锁仓无影响）
        wc2 = engine.shape_target(pd.Series(expo2, index=idx))
        nv2 = engine.run_offshore(sub, wc2, shape=False, min_hold=7)
        wc1 = engine.shape_target(pd.Series(expo1, index=idx))
        nv1 = engine.run_offshore(sub, wc1, shape=False, min_hold=7)
        c2 = perf_of(nv2, wc2, split, idx[-1])
        c1 = perf_of(nv1, wc1, split, idx[-1])
        cuts[f"{cut:.0%}"] = dict(
            split=str(split.date()),
            flip2=dict(post=a2, full=f2),
            flip1=dict(post=a1, full=f1),
            d_sh=diff(a1["sharpe"], a2["sharpe"]),
            d_mdd=diff(f1["mdd"], f2["mdd"]),
            d_py=diff(a1["per_year"], a2["per_year"]),
            d_expo=diff(a1["expo"], a2["expo"]),
            sel2=diff(a2["sharpe"], c2["sharpe"]),
            sel1=diff(a1["sharpe"], c1["sharpe"]))

    # 3 年滚动窗口（1 年步进）
    roll = []
    t = idx[0]
    while t + pd.DateOffset(years=3) <= idx[-1]:
        b = min(t + pd.DateOffset(years=3), idx[-1])
        s2 = perf_of(nav2, we2, t, b)
        s1 = perf_of(nav1, we1, t, b)
        if s2 and s1:
            roll.append(dict(start=str(t.date()), end=str(b.date()),
                             d=diff(s1["sharpe"], s2["sharpe"])))
        t += pd.DateOffset(years=1)

    full2 = perf_of(nav2, we2, idx[0], idx[-1])
    full1 = perf_of(nav1, we1, idx[0], idx[-1])
    return dict(leg=leg, name=rule.NAMES[leg], start=str(idx[0].date()),
                end=str(idx[-1].date()), cuts=cuts, roll=roll,
                full=dict(flip2=full2, flip1=full1,
                          d_sh=diff(full1["sharpe"], full2["sharpe"]),
                          d_mdd=diff(full1["mdd"], full2["mdd"]),
                          d_py=diff(full1["per_year"], full2["per_year"])))


def fmt(v, n=2):
    return "nan" if v is None or not np.isfinite(v) else f"{v:+.{n}f}"


def render(res):
    L = ["# v12 · 去掉翻转 2 日（FLIP_CONFIRM=1）的多切点验证", "",
         "> 由 `_flip2.py` 生成（`python strategies/vol_legs/v12_octo_trend/"
         "research/flip2/_flip2.py`）。",
         "> 只改 `flip_confirm` 2→1：出现 1 天强回调/强反弹，次日就换 regime 四态词表；"
         "其余（八态、许可、升2降立即、波动层、c2+s10+lock7）均保持生效口径。",
         "> 判据：后段 Δ夏普 > **+0.05** 的切点 ≥3/4；任一腿 ≥3/4 切点 Δ < −0.10 判有害；"
         "滚动窗口多数为正且不恶化回撤/调仓。",
         "> **只写研究产物，`rule.py` 未改。**", ""]

    L += ["## 1. 汇总：切点 × 七腿均值", "",
          "| 切点 | flip=2 后段 | flip=1 后段 | Δ夏普 | Δ>0.05 | Δ回撤 | Δ调仓/年 | 平均选态差(2→1) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for c in CUTS:
        key = f"{c:.0%}"
        g = [one["cuts"][key] for one in res]
        d = np.array([x["d_sh"] for x in g], dtype=float)
        d = d[np.isfinite(d)]
        rec = dict(sh2=float(np.nanmean([x["flip2"]["post"]["sharpe"] for x in g])),
                   sh1=float(np.nanmean([x["flip1"]["post"]["sharpe"] for x in g])),
                   d=float(np.nanmean(d)), win=int((d > DELTA_OK).sum()),
                   hurt=int((d < HURT).sum()),
                   mdd=float(np.nanmean([x["d_mdd"] for x in g])),
                   py=float(np.nanmean([x["d_py"] for x in g])),
                   sel=float(np.nanmean([diff(x["sel1"], x["sel2"]) for x in g])))
        summary[key] = rec
        L.append(f"| {key} | {rec['sh2']:+.2f} | {rec['sh1']:+.2f} | {rec['d']:+.2f} | "
                 f"{rec['win']}/7 | {rec['mdd']:+.2%} | {rec['py']:+.1f} | {rec['sel']:+.2f} |")
    L.append("")

    L += ["## 2. 逐腿 × 切点 Δ（flip=1 − flip=2）", "",
          "| 腿 | 50% | 60% | 70% | 80% | 全样本 | 过 +0.05 / 低于 −0.10 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    per_leg = {}
    for one in res:
        ds = [one["cuts"][f"{c:.0%}"]["d_sh"] for c in CUTS]
        wins = sum(1 for d in ds if np.isfinite(d) and d > DELTA_OK)
        hurts = sum(1 for d in ds if np.isfinite(d) and d < HURT)
        per_leg[one["leg"]] = dict(ds=ds, wins=wins, hurts=hurts)
        L.append(f"| {one['name']} | " + " | ".join(fmt(d) for d in ds) +
                 f" | {fmt(one['full']['d_sh'])} | {wins}/4 · {hurts}/4 |")
    L.append("")

    L += ["## 3. 3 年滚动窗口（1 年步进）", "",
          "| 腿 | 窗口数 | Δ>0 | Δ均值 | 最差 | 最好 |",
          "|---|---:|---:|---:|---:|---:|"]
    roll_all = []
    for one in res:
        ds = np.array([r["d"] for r in one["roll"]], dtype=float)
        ds = ds[np.isfinite(ds)]
        roll_all.extend(ds.tolist())
        L.append(f"| {one['name']} | {len(ds)} | {int((ds > 0).sum())} | "
                 f"{np.mean(ds) if len(ds) else float('nan'):+.2f} | "
                 f"{np.min(ds) if len(ds) else float('nan'):+.2f} | "
                 f"{np.max(ds) if len(ds) else float('nan'):+.2f} |")
    L.append("")

    ok_cuts = [k for k, r in summary.items() if r["d"] > DELTA_OK]
    bad_legs = [rule.NAMES[k] for k, v in per_leg.items() if v["hurts"] >= 3]
    win_cuts = [k for k, r in summary.items() if r["win"] >= 4]
    L += ["## 结论", ""]
    L.append(f"1. 七腿均值 Δ 过 +0.05 的切点：**{len(ok_cuts)}/4**"
             + (f"（{', '.join(ok_cuts)}）" if ok_cuts else "")
             + f"；≥4 腿同向改善的切点：{len(win_cuts)}/4。"
             f" 24 个「腿×切点」里 Δ>0.05 共 "
             f"{sum(v['wins'] for v in per_leg.values())} 个、"
             f"Δ<−0.10 共 {sum(v['hurts'] for v in per_leg.values())} 个。")
    L.append(f"2. **在 ≥3/4 切点显著变差的腿**："
             + ("、".join(bad_legs) if bad_legs else "无") + "。")
    L.append(f"3. 滚动窗口合计 {len(roll_all)} 个，Δ>0 占 "
             f"{np.mean(np.array(roll_all) > 0) if roll_all else float('nan'):.0%}，"
             f"均值 {np.mean(roll_all) if roll_all else float('nan'):+.2f}"
             " —— 比单折更能看出是不是偶然。")
    L.append("4. 决策：按预先定死的判据，"
             + ("**通过**，但仍需用户明确指令才会改 `rule.FLIP_CONFIRM`。"
                if len(ok_cuts) >= 3 and not bad_legs else
                "**未通过**，维持 `rule.FLIP_CONFIRM=2` 不动。")
             + " 本脚本不改任何生效参数。")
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
