# -*- coding: utf-8 -*-
"""v12 · 组件消融：把当前生效口径逐块拆掉，看哪块真的在干活。

## 要回答什么
「策略这么多，每个都有用吗？」——这里按 **v12 内部的组件**做消融（不是 vol_legs
全部变种互比）。基准 = 当前落地口径：`v12.1 许可(CAP+CAP_OPT) + 八态 + 升2降立即 +
按腿波动层(ER/TV+死区) + 执行层 c2+s10 + 7 日锁仓`。每次只拿掉一块，其余不变。

## 变体
| 标签 | 拿掉的东西 |
|---|---|
| full | 无（基准） |
| hold_same_expo | 全部择时 → 同曝光恒持（零信息上限） |
| regime_only | 八态 → 只读 regime（向上100/向下0），再缩到同曝光 |
| no_vote5 | regime 多数决 5 日 → 1 日 |
| no_flip2 | 强回调/强反弹翻转 2 日 → 1 日 |
| no_up2 | 升 2 日降立即 → 升降都立即 |
| no_capopt | 按腿 `CAP_OPT` → 统一 `CAP` |
| spec_cap | 连 `慢跌 0` 也回退 → 规格原表 `CAP_SPEC` |
| no_vol | 按腿波动层整层删掉 |
| fixed_tv | 波动层 ER 换挡 → 固定 TV=20%（保留死区） |
| no_dead | 波动层死区删掉（10pp/5日） |
| no_shape | 执行层目标整形 c2+s10 删掉（仍锁 7 日） |
| no_lock7 | 7 日锁仓删掉（仍整形） |
| signal_only | 整层场外执行删掉（信号口径、5bp） |

## 判据与口径
- 每条腿前 60% 定口径/算同曝光，后 40% 只检验（与 `per_leg_cap` 同折）；
- 所有变体最终都走 `engine.run_offshore`（除 `signal_only`），因此 Δ 只来自被拆的组件；
- 每个变体再配**同曝光恒持**（把该变体后段平均仓位平铺），`选态差 = 变体后段夏普 − 恒持后段夏普`，
  用来分离「选态更准」与「整体少拿/多拿」；
- 一级看后段夏普 Δ，二级看回撤、调仓、曝光变化；**不因为某组件 Δ 为负就自动改参数**。
- 结果只写研究产物，`rule.py` / `engine.py` 一分没动。

## 产物
`_ablation.md` / `_ablation.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/ablation/_ablation.py`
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

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/ablation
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

OUT_MD = os.path.join(_HERE, "_ablation.md")
OUT_JSON = os.path.join(_HERE, "_ablation.json")
CUT = 0.60
LABELS = [
    "full", "hold_same_expo", "regime_only", "no_vote5", "no_flip2", "no_up2",
    "no_capopt", "spec_cap", "no_vol", "fixed_tv", "no_dead",
    "no_shape", "no_lock7", "signal_only",
]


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


def nav_offshore(sub, w_tgt, lock=7):
    nav = engine.run_offshore(sub, w_tgt, shape=False, min_hold=lock)
    we = eg.gate(w_tgt, sub["close"], lock)
    return nav, we


def positions_with(states, cap, cfg, sub, up=2):
    w = engine.positions(states, up_confirm=up, cap_map=cap)
    if cfg:
        w = pd.concat([w, engine.vol_coef(sub, cfg).rename("sc")], axis=1).min(axis=1)
    return w


# ------------------------------------------------------------------ 单腿
def run_leg(leg):
    df = vdata.frame(leg)
    p = rule.params(leg)
    ind = engine.indicators(df, p)
    cx = engine.classify(ind, p)
    st = cx["state"]
    idx = df.index[st.notna()]
    sub = df.loc[idx]
    px = sub["close"]
    st = st.loc[idx]

    p_vote = dict(p, vote_confirm=1)
    p_flip = dict(p, flip_confirm=1)
    cx_vote = engine.classify(ind, p_vote)["state"].loc[idx]
    cx_flip = engine.classify(ind, p_flip)["state"].loc[idx]
    regime = cx["regime_used"].loc[idx]

    cap_now = rule.cap_map(leg)
    cfg_now = rule.vol_layer_of(leg)
    cfg_fixed = dict(cfg_now, mode="fixed", tv=0.20) if cfg_now else None
    cfg_nodead = dict(cfg_now, dead=0.0, gap=0) if cfg_now else None

    cut = int(len(idx) * CUT)
    pre_end, split = idx[cut - 1], idx[cut]
    res = {}

    def add(label, nav, we):
        pre = perf_of(nav, we, idx[0], pre_end)
        post = perf_of(nav, we, split, idx[-1])
        full = perf_of(nav, we, idx[0], idx[-1])
        expo = float(we.loc[we.index >= split].mean()) if post else np.nan
        wc = engine.shape_target(pd.Series(expo, index=idx))
        nvc, _ = nav_offshore(sub, wc, 7)
        cpost = perf_of(nvc, wc, split, idx[-1])
        res[label] = dict(pre=pre, post=post, full=full,
                          c_sh=cpost["sharpe"] if cpost else np.nan,
                          d_sel=diff(post["sharpe"], cpost["sharpe"]) if cpost else np.nan)

    # 基准
    w_full = positions_with(st, cap_now, cfg_now, sub, up=rule.UP_CONFIRM)
    wt_full = engine.shape_target(w_full)
    n_full, we_full = nav_offshore(sub, wt_full, 7)
    add("full", n_full, we_full)
    expo_full = res["full"]["post"]["expo"]

    # 零信息上限：同曝光恒持
    wc = engine.shape_target(pd.Series(expo_full, index=idx))
    nwc, wewc = nav_offshore(sub, wc, 7)
    add("hold_same_expo", nwc, wewc)

    # 结构层 / 许可层 / 波动层
    w_reg = positions_with(regime, {"向上": 1.0, "向下": 0.0}, cfg_now, sub)
    n_reg, we_reg = nav_offshore(sub, engine.shape_target(w_reg), 7)
    add("regime_only", n_reg, we_reg)

    for label, states, up in (("no_vote5", cx_vote, rule.UP_CONFIRM),
                              ("no_flip2", cx_flip, rule.UP_CONFIRM),
                              ("no_up2", st, 1)):
        w = positions_with(states, cap_now, cfg_now, sub, up=up)
        nav, we = nav_offshore(sub, engine.shape_target(w), 7)
        add(label, nav, we)

    for label, cap in (("no_capopt", rule.CAP), ("spec_cap", rule.CAP_SPEC)):
        w = positions_with(st, cap, cfg_now, sub)
        nav, we = nav_offshore(sub, engine.shape_target(w), 7)
        add(label, nav, we)

    for label, cfg in (("no_vol", None), ("fixed_tv", cfg_fixed), ("no_dead", cfg_nodead)):
        w = positions_with(st, cap_now, cfg, sub)
        nav, we = nav_offshore(sub, engine.shape_target(w), 7)
        add(label, nav, we)

    # 执行层
    nav, we = nav_offshore(sub, w_full, 7)              # 不整形
    add("no_shape", nav, we)
    nav, we = nav_offshore(sub, wt_full, 0)             # 不锁仓
    add("no_lock7", nav, we)
    nav_signal = engine.run(sub, w_full)                # 纯信号
    add("signal_only", nav_signal, w_full)

    return dict(leg=leg, name=rule.NAMES[leg], start=str(idx[0].date()),
                end=str(idx[-1].date()), out=res)


# ------------------------------------------------------------------ 输出
def fmt(v, n=2, sign=True):
    if v is None or not np.isfinite(v):
        return "nan"
    return f"{v:+.{n}f}" if sign else f"{v:.{n}f}"


def render(res):
    full_post = np.array([one["out"]["full"]["post"]["sharpe"] for one in res])
    L = ["# v12 · 组件消融（逐块拆掉当前生效口径）", "",
         "> 由 `_ablation.py` 生成（`python strategies/vol_legs/v12_octo_trend/"
         "research/ablation/_ablation.py`）。",
         "> 基准 = `v12.1 许可(CAP+CAP_OPT) + 八态 + 升2降立即 + 按腿波动层(ER/TV+死区) "
         "+ 执行层 c2+s10 + 7 日锁仓`；每次只拿掉一块，其余不变。",
         "> 前 60% / 后 40% 分段；全部走场外 `run_offshore`（除 `signal_only`）。"
         "`选态差` = 该变体后段夏普 − 同曝光恒持后段夏普，用于分离「选态更准」与「仓位不同」。",
         "> **只写研究产物，`rule.py` / `engine.py` 未改；Δ 为负不代表自动该删。**", ""]

    L += ["## 1. 汇总（七腿均值）", "",
          "| 变体 | 拆掉的东西 | 后段夏普 | Δ vs full | 选态差 | 全回撤 | 调仓/年 | 曝光 | Δ>0.05 腿 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    what = {
        "full": "—", "hold_same_expo": "全部择时", "regime_only": "八态→只读 regime",
        "no_vote5": "多数决 5 日", "no_flip2": "翻转 2 日", "no_up2": "升2降立即",
        "no_capopt": "按腿 CAP_OPT", "spec_cap": "慢跌 0（回规格表）",
        "no_vol": "整层波动层", "fixed_tv": "波动层 ER 换挡", "no_dead": "波动层死区",
        "no_shape": "执行层 c2+s10", "no_lock7": "7 日锁仓", "signal_only": "整层场外执行",
    }
    summary = {}
    for lab in LABELS:
        g = [one["out"][lab] for one in res]
        sh = np.array([x["post"]["sharpe"] for x in g], dtype=float)
        d = sh - full_post
        rec = dict(sh=float(np.nanmean(sh)), d=float(np.nanmean(d)),
                   sel=float(np.nanmean([x["d_sel"] for x in g])),
                   mdd=float(np.nanmean([x["full"]["mdd"] for x in g])),
                   py=float(np.nanmean([x["post"]["per_year"] for x in g])),
                   expo=float(np.nanmean([x["post"]["expo"] for x in g])),
                   win=int((d > 0.05).sum()), lose=int((d < -0.05).sum()))
        summary[lab] = rec
        L.append(f"| `{lab}` | {what[lab]} | {rec['sh']:+.2f} | {rec['d']:+.2f} | "
                 f"{rec['sel']:+.2f} | {rec['mdd']:.2%} | {rec['py']:.1f} | "
                 f"{rec['expo']:.0%} | {rec['win']}/7 |")
    L.append("")

    L += ["## 2. 逐腿后段夏普 Δ（去掉该组件 − 基准）", "",
          "| 腿 | " + " | ".join(f"`{l}`" for l in LABELS if l != "full") + " |",
          "|---|" + "---:|" * (len(LABELS) - 1)]
    for one in res:
        base = one["out"]["full"]["post"]["sharpe"]
        cells = [fmt(diff(one["out"][lab]["post"]["sharpe"], base))
                 for lab in LABELS if lab != "full"]
        L.append(f"| {one['name']} | " + " | ".join(cells) + " |")
    L.append("")

    order = sorted([lab for lab in LABELS if lab != "full"],
                   key=lambda l: summary[l]["d"])
    L += ["## 结论", "",
          f"1. 基准 full 后段夏普七腿均值 **{summary['full']['sh']:+.2f}**。"
          f"同曝光恒持是 **{summary['hold_same_expo']['sh']:+.2f}**（Δ "
          f"{summary['hold_same_expo']['d']:+.2f}）—— "
          "这是「所有择时/风控组件加起来」的总账。八态相对「只读 regime」多贡献 "
          f"**{summary['full']['sh'] - summary['regime_only']['sh']:+.2f}** 夏普，"
          f"且 `regime_only` 曝光 {summary['regime_only']['expo']:.0%} 高于 full "
          f"{summary['full']['expo']:.0%}，要配它的同曝光恒持一起读。"]
    L.append("2. **拆掉后伤害最大的三块**："
             + "、".join(f"`{l}`（Δ {summary[l]['d']:+.2f}、选态差 {summary[l]['sel']:+.2f}）"
                         for l in order[:3]) + "。")
    L.append("3. **拆掉后几乎无影响 / 反而更好的**："
             + "、".join(f"`{l}`（Δ {summary[l]['d']:+.2f}）"
                         for l in order if summary[l]["d"] > -0.02) + "。")
    L.append("4. **别把 `signal_only` / `no_shape` 当可落地方案**：`signal_only` 去掉了锁仓，"
             "因此不付 1.5% 惩罚费（不是「免费」的真实执行）；`_fee7_gate.md` 实测不锁仓"
             "每年要吃 0.9~3.2pp。`no_shape` 后段 Δ 虽 "
             f"{summary['no_shape']['d']:+.2f}，但调仓 "
             f"{summary['full']['py']:.1f}→{summary['no_shape']['py']:.1f} 次/年，"
             "场外赎回费下这点增量会被吃光（README §5）。")
    L.append("5. **均值掩盖了腿间分歧**：`no_up2` 七腿均值只有 "
             f"{summary['no_up2']['d']:+.2f}，但沪深300 +0.19 / 科创50 +0.19 / 恒科 −0.44；"
             "`regime_only` 科创50 −1.11、黄金却 +0.30。不能写成「全腿一致有用/无用」。")
    L.append("6. **Δ 与选态差不同向的变体**（说明收益变化主要来自仓位高低，不是判定更准）："
             + "、".join(f"`{l}`（Δ {summary[l]['d']:+.2f}、选态差 {summary[l]['sel']:+.2f}）"
                         for l in order
                         if np.isfinite(summary[l]["sel"])
                         and summary[l]["d"] * summary[l]["sel"] < 0) + "。")
    L += ["7. 判读边界：① 只用一次 60/40 分段，单腿 Δ <0.1 属噪声；"
          "② `no_vote5` / `no_flip2` 的 Δ 在噪声内且 `no_vote5` 回撤深约 1pp，"
          "单次分段不足以删规格层参数；"
          "③ 执行层四块的 Δ 含 c2+s10+lock7 之间的交互，拆一块不等于该块独立贡献；"
          "④ 本研究不构成改参依据，落地要另走两折验证与用户确认。"]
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
