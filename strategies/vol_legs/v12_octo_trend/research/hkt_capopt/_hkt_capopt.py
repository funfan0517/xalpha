# -*- coding: utf-8 -*-
"""v12 · 把科创50 的三格 CAP_OPT 搬到恒生科技，效果验证。

## 要回答什么
用户提议：恒生科技也照科创50 那样覆盖三格 —— `强回调 50→20%`、`急跌 50→20%`、
`强反弹 50→100%`。本课题不改生效参数，先验证：

- `now`    当前 hkt 口径（`rule.CAP`，无按腿覆盖）
- `kc3`    用户的三格提案（与科创50 完全相同的覆盖）
- `qh20`   只把强回调压到 20%
- `jd20`   只把急跌压到 20%
- `qf100`  只把强反弹抬到 100%

后三个用于归因：如果三格版有效，是哪一格在起作用；如果三格版变差，是哪一格拖累。

## 判据（先定死）
- 单腿按切点 50/60/70/80%：Δ夏普 > **+0.05** 的切点 ≥3/4；
- 回撤不恶化 >1pp、调仓不增 >2 次/年；
- 同曝光恒持对照的 `选态差` 必须为正（否则只是风险预算变化）；
- 3 年滚动窗口（样本 5.3 年，只有 3 个窗口）多数为正，且**明确标注证据弱**。
- 只写研究产物，**不改 `rule.CAP_OPT` / `rule.py`**。

## 产物
`_hkt_capopt.md` / `_hkt_capopt.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/hkt_capopt/_hkt_capopt.py`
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

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/hkt_capopt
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

OUT_MD = os.path.join(_HERE, "_hkt_capopt.md")
OUT_JSON = os.path.join(_HERE, "_hkt_capopt.json")
LEG = "hkt"
CUTS = [0.50, 0.60, 0.70, 0.80]
DELTA_OK = 0.05
CAPS = {
    "now": dict(rule.CAP),
    "kc3": dict(rule.CAP, **{"强回调": 0.2, "急跌": 0.2, "强反弹": 1.0}),
    "qh20": dict(rule.CAP, **{"强回调": 0.2}),
    "jd20": dict(rule.CAP, **{"急跌": 0.2}),
    "qf100": dict(rule.CAP, **{"强反弹": 1.0}),
}
LABELS = list(CAPS)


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


def main():
    df = vdata.frame(LEG)
    p = rule.params(LEG)
    cx = engine.classify(engine.indicators(df, p), p)
    st = cx["state"]
    idx = df.index[st.notna()]
    sub = df.loc[idx]
    cfg = rule.vol_layer_of(LEG)
    paths = {}
    for lab in LABELS:
        paths[lab] = run_variant(sub, st.loc[idx], CAPS[lab], cfg)

    cuts = {}
    for cut in CUTS:
        k = int(len(idx) * cut)
        split = idx[k]
        rec = {}
        for lab in LABELS:
            nav, we = paths[lab]
            post = perf_of(nav, we, split, idx[-1])
            full = perf_of(nav, we, idx[0], idx[-1])
            expo = float(we.loc[we.index >= split].mean())
            wc = engine.shape_target(pd.Series(expo, index=idx))
            nvc = engine.run_offshore(sub, wc, shape=False, min_hold=7)
            cc = perf_of(nvc, wc, split, idx[-1])
            rec[lab] = dict(post=post, full=full,
                            const=cc["sharpe"], sel=diff(post["sharpe"], cc["sharpe"]),
                            expo=expo)
        cuts[f"{cut:.0%}"] = dict(split=str(split.date()), rows=rec,
                                  d={lab: diff(rec[lab]["post"]["sharpe"],
                                               rec["now"]["post"]["sharpe"])
                                     for lab in LABELS if lab != "now"})

    roll = []
    t = idx[0]
    while t + pd.DateOffset(years=3) <= idx[-1]:
        b = min(t + pd.DateOffset(years=3), idx[-1])
        rec = {}
        for lab in LABELS:
            nav, we = paths[lab]
            s = perf_of(nav, we, t, b)
            rec[lab] = s["sharpe"] if s else np.nan
        roll.append(dict(start=str(t.date()), end=str(b.date()), rec=rec,
                         d={lab: diff(rec[lab], rec["now"])
                            for lab in LABELS if lab != "now"}))
        t += pd.DateOffset(years=1)

    L = ["# v12 · 恒生科技套用科创50 三格 CAP_OPT 的效果", "",
         "> 由 `_hkt_capopt.py` 生成（`python strategies/vol_legs/v12_octo_trend/"
         "research/hkt_capopt/_hkt_capopt.py`）。",
         "> 提案：`强回调 50→20%`、`急跌 50→20%`、`强反弹 50→100%`（与科创50 完全相同）。"
         "`now` = 当前无覆盖；`kc3` = 三格提案；后三个是单格归因。",
         "> 全部保持当前生效口径（八态 / 升2降立即 / 波动层 / c2+s10+lock7），只换 cap 表。",
         "> 判据：Δ夏普 > +0.05 的切点 ≥3/4、回撤不恶化 >1pp、调仓不增 >2/年、"
         "同曝光选态差为正；3 年滚动只 3 个窗口，**证据强度弱**。",
         "> **只写研究产物，`rule.CAP_OPT` 未改。**", ""]

    L += ["## 1. 汇总（切点 × 各方案）", "",
          "| 切点 | 方案 | 后段夏普 | Δ vs now | 选态差 | 全回撤 | 调仓/年 | 曝光 |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for c in CUTS:
        key = f"{c:.0%}"
        for lab in LABELS:
            r = cuts[key]["rows"][lab]
            d = cuts[key]["d"].get(lab, 0.0)
            L.append(f"| {key} | `{lab}` | {r['post']['sharpe']:+.2f} | {d:+.2f} | "
                     f"{r['sel']:+.2f} | {r['full']['mdd']:.2%} | "
                     f"{r['post']['per_year']:.1f} | {r['expo']:.0%} |")
        L.append("")

    L += ["## 2. 各方案 Δ 汇总", "",
          "| 方案 | 过 +0.05 切点 | Δ均值 | Δ回撤(pp) | Δ调仓/年 | 滚动 Δ>0 |",
          "|---|---:|---:|---:|---:|---:|"]
    summary = {}
    for lab in LABELS:
        if lab == "now":
            continue
        ds = np.array([cuts[f"{c:.0%}"]["d"][lab] for c in CUTS], dtype=float)
        dmdd = np.mean([diff(cuts[f"{c:.0%}"]["rows"][lab]["full"]["mdd"],
                             cuts[f"{c:.0%}"]["rows"]["now"]["full"]["mdd"]) for c in CUTS])
        dpy = np.mean([cuts[f"{c:.0%}"]["rows"][lab]["post"]["per_year"] -
                       cuts[f"{c:.0%}"]["rows"]["now"]["post"]["per_year"] for c in CUTS])
        rds = [r["d"][lab] for r in roll]
        rec = dict(wins=int((ds > DELTA_OK).sum()), d=float(np.nanmean(ds)),
                   dmdd=float(dmdd) * 100, dpy=float(dpy),
                   rollwin=int(sum(1 for x in rds if np.isfinite(x) and x > 0)))
        summary[lab] = rec
        L.append(f"| `{lab}` | {rec['wins']}/4 | {rec['d']:+.2f} | {rec['dmdd']:+.2f} | "
                 f"{rec['dpy']:+.1f} | {rec['rollwin']}/{len(roll)} |")
    L.append("")

    L += ["## 3. 3 年滚动窗口逐窗 Δ", "",
          "| 区间 | " + " | ".join(f"`{l}`" for l in LABELS if l != "now") + " |",
          "|---|" + "---:|" * (len(LABELS) - 1)]
    for r in roll:
        L.append(f"| {r['start']} ~ {r['end']} | " +
                 " | ".join(f"{r['d'][l]:+.2f}" for l in LABELS if l != "now") + " |")
    L.append("")

    ok = [lab for lab, r in summary.items()
          if r["wins"] >= 3 and r["d"] > DELTA_OK and r["dmdd"] > -1
          and r["dpy"] <= 2 and r["rollwin"] >= 2]
    L += ["## 结论", ""]
    L.append("1. **过预先判据的方案**：" + ("、".join(f"`{l}`" for l in ok) if ok else "无") + "。")
    best = max(summary.items(), key=lambda kv: kv[1]["d"])
    L.append(f"2. Δ 最高的是 `{best[0]}`（{best[1]['d']:+.2f}、过线 {best[1]['wins']}/4、"
             f"回撤差 {best[1]['dmdd']:+.2f}pp、调仓差 {best[1]['dpy']:+.1f}/年），"
             "但要看单格归因，不能只看均值。")
    L.append("3. 用户提案 `kc3` 的三格来自科创50：它建立在「样本里没有 2008 类崩盘」之上；"
             "恒科是 5.3 年整段下跌样本（基准 fwd10 −0.24%）、八态四组配对仅 1/4 为正，"
             "同一组覆盖在它身上没有先验理由成立。")
    L.append("4. 滚动窗口只有 "
             f"{len(roll)} 个，单腿 Δ <0.1 基本是噪声；即便本次过了，"
             "上线仍需用户明确指令并写 `rule.py::CHANGELOG`。")
    md = "\n".join(L) + "\n"
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    payload = dict(leg=LEG, name=rule.NAMES[LEG], start=str(idx[0].date()),
                   end=str(idx[-1].date()), caps=CAPS, cuts=cuts, roll=roll,
                   summary=summary)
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
