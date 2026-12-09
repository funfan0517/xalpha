# -*- coding: utf-8 -*-
"""v12「按腿定档（fwd10 五档梯子）」的两折验证。

## 要回答什么
`README` §3.4.10 把「按每腿超额10 定档」列成了候选（56 格里 38 格与现行 `CAP` 不同），
但那是**全样本挑档**。本研究按仓库纪律做**时间外两折**：
**前段（样本前 60% 的 bars）算超额10 → 定档 → 后段（后 40%）只做检验**。

## 口径
- 梯子（`README` §3.4 开头）：
  `≥+0.50pp → 100%`、`+0.25~+0.50 → 80%`、`0~+0.25 → 50%`、`−0.50~0 → 20%`、`≤−0.50 → 0%`；
  再叠单边闸门：**满仓 100% 但 `胜率10 < 同腿基准胜率` → 降一档（80%）**。
- `fwd10` 与胜率都只用**前段**、且只取 `t+10` 仍落在前段内的日期（不偷看后段）。
- 对照三行：① 现行生效口径（`rule.cap_map(leg)` + `VOL_LAYER`，即 v12.1）；
  ② 新梯子（前段定档）+ 同一波动层；③ 新梯子（**全样本**定档）＝不可交易的上限。
- 净值口径同 `engine.run`：T 日收盘判态、T+1 起承担仓位、空仓计货基、单边 5bp。

## 产物
`_per_leg_cap.md`（本目录）。用法：`python strategies/vol_legs/v12_octo_trend/research/per_leg_cap/_per_leg_cap.py`
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V12 = os.path.dirname(_RES)
if _V12 not in sys.path:
    sys.path.insert(0, _V12)

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

import rule                   # noqa: E402
import engine                 # noqa: E402
import data as vdata          # noqa: E402

OUT_MD = os.path.join(_HERE, "_per_leg_cap.md")
PRE_FRAC = 0.6                # 前段占样本 bars 的比例（定参），其余为后段（检验）
H = 10                        # 定档用的 horizon（fwd10）
STATES = rule.STATE_ORDER


# ---------------------------------------------------------------- 造信号
def build(leg):
    df = vdata.frame(leg)
    p = rule.params(leg)
    ind = engine.indicators(df, p)
    cx = engine.classify(ind, p)
    first = cx["state"].notna()
    start = df.index[int(np.argmax(first.to_numpy()))] if first.any() else df.index[-1]
    return dict(leg=leg, df=df, cx=cx, start=start)


def nav_of(b, cap, vol=True):
    """某张 cap 表下的净值（可选叠该腿的波动层，与现行口径一致）。"""
    w = engine.positions(b["cx"]["state"], cap_map=cap)
    if vol:
        cfg = rule.vol_layer_of(b["leg"])
        if cfg:
            w = pd.concat([w, engine.vol_coef(b["df"], cfg).rename("sc")], axis=1).min(axis=1)
    return engine.run(b["df"], w), w


def perf_from(nav, w, t0, t1=None):
    seg = nav.loc[t0:] if t1 is None else nav.loc[t0:t1]
    seg = seg / seg.iloc[0]
    p = engine.perf(seg)
    ws = w.loc[seg.index]
    return dict(sharpe=p["sharpe"], ann=p["ann"], mdd=p["mdd"],
                expo=float(ws.mean()), acts=len(engine.actions(ws)), days=p["days"])


# ---------------------------------------------------------------- 定档
def stats_upto(px, states, upto):
    """只用 `upto` 之前、且 fwd10 仍落在 `upto` 内的样本（不用后段任何信息）。"""
    fwd = px.shift(-H) / px - 1.0
    last_ok = px.index[-(H + 1)] if len(px) > H else px.index[0]
    ok = pd.Series((px.index <= upto) & (px.index <= last_ok), index=px.index)
    m = states.notna() & fwd.notna() & ok
    base = float(fwd[m].mean()), float((fwd[m] > 0).mean())
    rows = {}
    for s in STATES:
        k = m & (states == s)
        rows[s] = (float(fwd[k].mean()) - base[0], float((fwd[k] > 0).mean())) if k.sum() else (np.nan, np.nan)
    return rows, base


def tier_cap(rows, base_win):
    cap = {}
    for s, (ex, win) in rows.items():
        if not np.isfinite(ex):
            cap[s] = 0.0
            continue
        ex_pp = ex * 100
        if ex_pp >= 0.50:
            v = 1.0
            if win < base_win:          # 满仓但胜率低于同腿基准 -> 降一档
                v = 0.8
        elif ex_pp >= 0.25:
            v = 0.8
        elif ex_pp >= 0.0:
            v = 0.5
        elif ex_pp > -0.50:
            v = 0.2
        else:
            v = 0.0
        cap[s] = v
    return cap


def cap_txt(cap):
    return " · ".join(f"{s} {cap[s]:.0%}" for s in STATES)


# ---------------------------------------------------------------- 主流程
def main():
    L = ["# v12 · 按腿定档（fwd10 五档梯子）的两折验证", "",
         "> 由 `_per_leg_cap.py` 生成（`python strategies/vol_legs/v12_octo_trend/"
         "research/per_leg_cap/_per_leg_cap.py`）。",
         "> 判据：**前段（样本前 %d%% bars）用超额10 定档，后段只检验**；"
         "两折同向改善才算「可以落地」。" % int(PRE_FRAC * 100), "",
         "梯子：`≥+0.50pp → 100%`、`+0.25~+0.50 → 80%`、`0~+0.25 → 50%`、`−0.50~0 → 20%`、"
         "`≤−0.50 → 0%`；满仓但 `胜率10 < 同腿基准胜率` → 降一档（80%）。"
         "净值口径同 `engine.run`（T+1 承担仓位、空基 1.4%、单边 5bp），三行都叠该腿的波动层。", ""]

    summary = []
    for leg in rule.LEG_ORDER:
        b = build(leg)
        idx = b["df"].index
        idx = idx[idx >= b["start"]]
        px = b["df"]["close"].loc[idx]
        st = b["cx"]["state"].loc[idx]
        n = len(idx)
        cut_i = int(n * PRE_FRAC)
        split = idx[cut_i]
        pre_end = idx[cut_i - 1]

        # 前段定档（fwd10 不越界）
        rows_pre, base_pre = stats_upto(px, st, pre_end)
        cap_pre = tier_cap(rows_pre, base_pre[1])
        # 全样本定档（不可交易上限）
        rows_all, base_all = stats_upto(px, st, idx[-(H + 1)])
        cap_all = tier_cap(rows_all, base_all[1])
        cap_now = rule.cap_map(leg)

        navs = {}
        for tag, cap in (("now", cap_now), ("pre", cap_pre), ("all", cap_all)):
            nav, w = nav_of(b, cap)
            navs[tag] = (nav, w)

        L += [f"## {rule.NAMES[leg]}（`{leg}`）", "",
              f"样本 {idx[0].date()} ~ {idx[-1].date()} · {n} bars · "
              f"前段 < {split.date()}（{cut_i} bars）/ 后段 ≥ {split.date()}（{n - cut_i} bars）", ""]
        L += ["| 口径 | 前段夏普 | 后段夏普 | 全样本夏普 | 全样本年化 | 最大回撤 | 平均仓位 | 换手/年 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        rec = {"leg": leg}
        for tag, name in (("now", "① 现行生效（CAP+CAP_OPT）"),
                          ("pre", "② 新梯子·前段定档"),
                          ("all", "③ 新梯子·全样本定档（上限）")):
            nav, w = navs[tag]
            a = perf_from(nav, w, idx[0], pre_end)
            c = perf_from(nav, w, split, None)
            f = perf_from(nav, w, idx[0], None)
            turns = f["acts"] / max(f["days"] / rule.TRADING_DAYS, 1e-9)
            L.append(f"| {name} | {a['sharpe']:+.2f} | {c['sharpe']:+.2f} | {f['sharpe']:+.2f} | "
                     f"{f['ann']:+.1%} | {f['mdd']:.1%} | {f['expo']:.0%} | {turns:.0f} |")
            rec[tag] = dict(pre=a["sharpe"], post=c["sharpe"], full=f["sharpe"],
                            ann=f["ann"], mdd=f["mdd"], expo=f["expo"])
        L += ["", f"- 现行 cap：{cap_txt(cap_now)}",
              f"- 前段定档：{cap_txt(cap_pre)}",
              f"- 全样本定档：{cap_txt(cap_all)}", ""]
        d_pre = rec["pre"]["post"] - rec["now"]["post"]
        d_all = rec["all"]["post"] - rec["now"]["post"]
        verdict = ("后段改善" if d_pre > 0.05 else
                   "后段无改善（噪声内）" if d_pre > -0.05 else "后段变差")
        # 同曝光恒持：把 ② 的后段平均仓位平铺成常数仓位，用来分离「选态更准」与「整体压仓」
        _nav2, _w2 = navs["pre"]
        expo_post = float(_w2.loc[_w2.index >= split].mean())
        wc = pd.Series(expo_post, index=b["df"].index)
        navc = engine.run(b["df"], wc)
        c_const = perf_from(navc, wc, split, None)
        L += [f"- 后段夏普差（②−①）= **{d_pre:+.2f}**；③−① = {d_all:+.2f} → {verdict}",
              f"- ② 的后段同曝光恒持（仓位恒 {expo_post:.0%}）夏普 = {c_const['sharpe']:+.2f}"
              f" → 与 ② 差 {rec['pre']['post'] - c_const['sharpe']:+.2f}"
              f"（|差| < 0.10 说明收益变化主要来自**整体压仓**，不是选态更准）", ""]
        summary.append((leg, rec["now"], rec["pre"], rec["all"], d_pre, verdict))

    # ---------------- 汇总
    L += ["## 汇总（后段夏普，样本外）", "",
          "| 腿 | ① 现行 | ② 前段定档 | ③ 全样本上限 | ②−① | 结论 |",
          "|---|---:|---:|---:|---:|---|"]
    ok = 0
    for leg, now, pre, allc, d, verdict in summary:
        L.append(f"| {rule.NAMES[leg]} | {now['post']:+.2f} | {pre['post']:+.2f} | "
                 f"{allc['post']:+.2f} | {d:+.2f} | {verdict} |")
        ok += d > 0.05
    L += ["", f"**七腿里后段夏普改善超过 0.05 的：{ok} 条。**", "",
          "判读注意：",
          "1. **后段只有 40% 的 bars**（恒科 ~520 根、科创50 ~560 根），单腿后段夏普的标准误很大，"
          "两条腿的差异小于 0.1 基本是噪声；判据要一腿一腿看，不做「多数腿改善」这种投票。",
          "2. **③ 是上限不是方案**：全样本定档等于用未来数据挑档，只能说明「这套梯子的天花板在哪」，"
          "不能作为上线依据。② 只要显著差于 ③，说明前段样本不足以定出可迁移的档位。",
          "3. 三行都用同一波动层，差异只来自 `cap` 表，避免把波动层的贡献混进来。"]

    open(OUT_MD, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
