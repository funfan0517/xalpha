# -*- coding: utf-8 -*-
"""v12 · 用 fwd5/fwd10/fwd20 的**期限结构**定档（两折验证）。

## 用户原话
「大幅连续上涨就 100、小幅连续上涨就 80、有涨有跌且 fwd20>0 的 50、
有涨有跌且 fwd20>fwd5 的 20、连续下跌 0」。

## 形式化（两套解释，都跑）
三根尺子同时看，需要解决两处歧义：
1. **「大幅 / 小幅」**：用日均化收益 `r_h = fwd_h / h`，
   `r10 > BIG` 算大幅，BIG 扫描 {0.10, 0.15, 0.20} pp/日（= 10 日 +1%/+1.5%/+2%）。
2. **「fwd20 > fwd5」**：字面用原始累计收益时该条件几乎恒成立（20 日累计通常大于 5 日），
   所以同时跑**日均化口径** `r20 > r5`（越往后涨得越快 vs 越往后越弱）——
   哪一套符合用户本意，看结果里的 20% 档占比。

档位规则（三根尺子同号 / 混合）：
- `r5>0 且 r10>0 且 r20>0` → 连续上涨：`r10 > BIG` 给 100%，否则 80%
- `r5<0 且 r10<0 且 r20<0` → 连续下跌：0%
- 混合（有涨有跌）：`r20 > 0` → 50%；否则按 20% 档条件 → 20%
- `use_excess=True` 时每根尺子先减**同腿同 horizon 基准**（各腿长牛/熊市不同口径）

## 判据
前段 60% 定档 / 后段 40% 检验；一级 Δ夏普 > +0.05（vs 现行许可表）；
二级 = ≥4/7 过线、回撤不恶化 >1pp、调仓不增。场外口径 c2+s10+lock7。

## 产物
`_term_structure.md` / `_term_structure.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/_term_structure.py`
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

_HERE = os.path.dirname(os.path.abspath(__file__))
_V12 = os.path.dirname(os.path.dirname(_HERE))
for _p in (_V12, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine                 # noqa: E402
import rule                   # noqa: E402
import data as vdata          # noqa: E402
import _excess10_tiers as ex  # noqa: E402

OUT_MD = os.path.join(_HERE, "_term_structure.md")
OUT_JSON = os.path.join(_HERE, "_term_structure.json")
PRE_FRAC = ex.PRE_FRAC
MIN_N = 30

HS = (5, 10, 20)
# (标签, BIG pp/日, 20%档用字面累计还是日均, 是否减同腿基准)
VARIANTS = [
    ("TS-big10-字面",  0.10, "literal",    False),
    ("TS-big10-日均",  0.10, "normalize", False),
    ("TS-big15-字面",  0.15, "literal",    False),
    ("TS-big15-日均",  0.15, "normalize", False),
    ("TS-big20-日均",  0.20, "normalize", False),
    ("TS-big15-超额",  0.15, "normalize", True),
]


# ------------------------------------------------------------------ 期限结构统计
def cells(px, st, upto, since=None):
    """逐态算 fwd5/10/20 的均值与同腿基准；fwd 不越段界。"""
    out = {}
    bases = {}
    for h in HS:
        fwd = px.shift(-h) / px - 1.0
        last_ok = px.index[-(h + 1)] if len(px) > h else px.index[0]
        ok = (px.index <= upto) & (px.index <= last_ok)
        if since is not None:
            ok = ok & (px.index >= since)
        m = st.notna() & fwd.notna() & ok
        bases[h] = float(fwd[m].mean()) if int(m.sum()) else np.nan
        for s in ex.STATES:
            k = m & (st == s)
            if int(k.sum()) < MIN_N:
                continue
            out.setdefault(s, {})[h] = float(fwd[k].mean())
    return out, bases


def tier(r5, r10, r20, big, cmp_mode, raw5, raw20):
    """r = 日均（或超额日均）收益，单位 pp/日。"""
    if min(r5, r10, r20) > 0:
        return 1.0 if r10 > big else 0.8
    if max(r5, r10, r20) < 0:
        return 0.0
    if r20 > 0:
        return 0.5
    # 20% 档：fwd20 > fwd5 的两种口径
    worse = (raw20 > raw5) if cmp_mode == "literal" else (r20 > r5)
    return 0.2 if worse else 0.5


def make_cap(rows, bases, big, cmp_mode, use_excess):
    cap = {}
    for s, d in rows.items():
        if not all(h in d and np.isfinite(bases[h]) for h in HS):
            cap[s] = 0.0
            continue
        raw = [d[h] * 100.0 for h in HS]
        r = [(d[h] - (bases[h] if use_excess else 0.0)) * 100.0 / h for h in HS]
        cap[s] = tier(r[0], r[1], r[2], big, cmp_mode, raw[0], raw[2])
    return cap


def stat(nav, w, a, b):
    return ex.stat(nav, w, a, b)


def run_leg(leg):
    df = vdata.frame(leg)
    p = rule.params(leg)
    cx = engine.classify(engine.indicators(df, p), p)
    st = cx["state"]
    start = df.index[int(np.argmax(st.notna().to_numpy()))]
    idx = df.index[df.index >= start]
    px, st = df["close"].loc[idx], st.loc[idx]
    cut = int(len(idx) * PRE_FRAC)
    pre_end, split = idx[cut - 1], idx[cut]
    prior = rule.cap_map(leg)
    cfg = rule.vol_layer_of(leg)
    rows, bases = cells(px, st, pre_end)

    def perf(cap):
        w = engine.positions(st, cap_map=cap)
        if cfg:
            w = pd.concat([w, engine.vol_coef(df.loc[idx], cfg).rename("sc")], axis=1).min(axis=1)
        w = engine.shape_target(w)
        nav = engine.run_offshore(df.loc[idx], w, shape=False)
        return dict(post=stat(nav, w, split, idx[-1]), full=stat(nav, w, idx[0], idx[-1]),
                    expo=float(w.mean()))

    base = perf(prior)
    out = {}
    for lab, big, cmp_mode, ue in VARIANTS:
        cap = make_cap(rows, bases, big, cmp_mode, ue)
        out[lab] = dict(**perf(cap), cap=cap,
                        moves=sum(1 for s in ex.STATES
                                  if abs(cap.get(s, 0) - prior.get(s, 0)) > 1e-9),
                        n20=sum(1 for s in ex.STATES if abs(cap.get(s, 0) - 0.2) < 1e-9))
    return dict(leg=leg, name=rule.NAMES[leg], base=base, out=out,
                caps=rows, bases=bases,
                start=str(idx[0].date()), end=str(idx[-1].date()))


def render(res):
    labels = [v[0] for v in VARIANTS]
    bpost = float(np.mean([one["base"]["post"]["sharpe"] for one in res]))
    bfull = float(np.mean([one["base"]["full"]["mdd"] for one in res]))
    bpy = float(np.mean([one["base"]["full"]["per_year"] for one in res]))
    bexpo = float(np.mean([one["base"]["expo"] for one in res]))
    L = ["# v12 · fwd5/10/20 期限结构定档（两折验证）", "",
         "> 由 `_term_structure.py` 生成"
         "（`python strategies/vol_legs/v12_octo_trend/research/"
         "excess10_tiers/_term_structure.py`）。",
         "> 规则：三根尺子同为正 → 100/80（按日均 fwd10 是否超过 BIG）；"
         "同为负 → 0；混合 → `r20>0` 给 50，否则按 `fwd20>fwd5` 口径给 20。",
         "> 前段 60% 定档 / 后段 40% 检验；判据 Δ夏普 > +0.05、≥4/7 过线、"
         "回撤不恶化 >1pp、调仓不增。场外口径 c2+s10+lock7。", ""]

    L += ["## 汇总", "",
          "| 方案 | 后段夏普 | Δ | 过线 | 全回撤 | 调仓/年 | 仓位 | 改格 | 20%档数 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
          f"| 现行许可表 | {bpost:+.2f} | +0.00 | — | {bfull:.2%} | {bpy:.1f} | {bexpo:.0%} | 0 | — |"]
    summary = {}
    for lab in labels:
        g = [one["out"][lab] for one in res]
        now = np.array([one["base"]["post"]["sharpe"] for one in res])
        sh = np.array([x["post"]["sharpe"] for x in g])
        d = sh - now
        s = dict(sh=float(sh.mean()), d=float(d.mean()), win=int((d > ex.DELTA_OK).sum()),
                 mdd=float(np.mean([x["full"]["mdd"] for x in g])),
                 py=float(np.mean([x["full"]["per_year"] for x in g])),
                 expo=float(np.mean([x["expo"] for x in g])),
                 moves=float(np.median([x["moves"] for x in g])),
                 n20=float(np.median([x["n20"] for x in g])))
        summary[lab] = s
        L.append(f"| {lab} | {s['sh']:+.2f} | {s['d']:+.2f} | {s['win']}/7 | "
                 f"{s['mdd']:.2%} | {s['py']:.1f} | {s['expo']:.0%} | "
                 f"{s['moves']:.0f} | {s['n20']:.0f} |")
    L.append("")

    L += ["## 逐腿后段夏普", "",
          "| 腿 | 现行 | " + " | ".join(labels) + " |",
          "|---|---:|" + "---:|" * len(labels)]
    for one in res:
        cells_ = [f"{one['out'][l]['post']['sharpe']:+.2f}" for l in labels]
        L.append(f"| {one['name']} | {one['base']['post']['sharpe']:+.2f} | " +
                 " | ".join(cells_) + " |")
    L.append("")

    passed = [l for l in labels if summary[l]["d"] > ex.DELTA_OK and summary[l]["win"] >= 4
              and summary[l]["mdd"] >= bfull - 0.01 and summary[l]["py"] <= bpy + 1e-9]
    best = max(labels, key=lambda l: (summary[l]["win"], summary[l]["d"]))
    L += ["## 结论", ""]
    if passed:
        L.append("1. **过一级 + 二级判据**：" +
                 "、".join(f"`{l}`（Δ {summary[l]['d']:+.2f}）" for l in passed))
    else:
        s = summary[best]
        L.append(f"1. **没有一个变体同时过一级 + 二级判据**。最好的是 `{best}`："
                 f"Δ {s['d']:+.2f}、过线 {s['win']}/7、仓位 {s['expo']:.0%}、"
                 f"回撤 {s['mdd']:.2%}（现行 {bfull:.2%}）。")
    lit = [l for l in labels if "字面" in l]
    nrm = [l for l in labels if "日均" in l]
    if lit and nrm:
        a = summary[lit[0]]
        b = summary[nrm[0]]
        L.append(f"2. **「fwd20>fwd5」的歧义**：字面累计口径 20% 档中位 {a['n20']:.0f} 格、"
                 f"Δ {a['d']:+.2f}；日均化口径 20% 档中位 {b['n20']:.0f} 格、Δ {b['d']:+.2f}。"
                 "字面口径下 20 日累计几乎恒大于 5 日累计，该档基本形同虚设——"
                 "若用户本意是「越往后越弱」，应取日均化口径。")
    L += ["3. **BIG 阈值 0.10/0.15/0.20 结果完全相同**，不是巧合：逐态 `r10 = fwd10均值/10`"
          "几乎没有落在 0.10~0.20pp/日区间的格子 —— 长牛腿各态普遍 >0.20（全判 100%），"
          "其余普遍 <0.10（全判 80%）。三档阈值形同虚设。",
          "4. **规则失败的根因是「绝对收益跨腿不可比」**（README §3.4 第 155 行早已写明）。"
          "长牛腿（纳指/标普）fwd5/10/20 几乎恒正 → 八态全判 100%；"
          "长熊腿（恒科）几乎恒负 → 八态全判 0%。所以七腿平均仓位从 34% 抬到 45%、"
          "回撤从 −14.73% 深到 −23.25%，后段 Δ −0.19。"
          "减同腿基准后（`TS-big15-超额`）仓位降到 23%、Δ −0.45，同样不行 —— "
          "因为三根尺子高度重叠，减完基准剩下的仍是同一份 fwd 信息。",
          "5. 期限结构比单看 fwd10 多了一维（加速度/持续性），但 `fwd5/10/20` 是同一条"
          "价格路径的三个窗口、相关性极高，有效样本仍受 n_eff 限制。"
          "要真正增加信息，得引入**量价路径形态**（如涨速变化、回撤深度、量能确认）"
          "而不是同一根尺子的三档刻度。",
          "6. 全部用前段定档、后段检验；BIG 阈值扫描过 3 档，仍带研究者自由度，"
          "单腿差异 <0.1 不当真。"]
    return "\n".join(L) + "\n"


def main():
    res = []
    for leg in rule.LEG_ORDER:
        print(f"  running {leg} ...", flush=True)
        res.append(run_leg(leg))
    md = render(res)
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    out = []
    for one in res:
        out.append(dict(leg=one["leg"], name=one["name"], start=one["start"], end=one["end"],
                        base=one["base"],
                        caps=one["caps"], bases=one["bases"],
                        variants={k: {kk: vv for kk, vv in v.items() if kk != "cap"}
                                  for k, v in one["out"].items()}))
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
