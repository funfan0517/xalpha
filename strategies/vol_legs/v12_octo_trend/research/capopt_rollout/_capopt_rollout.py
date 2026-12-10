# -*- coding: utf-8 -*-
"""v12 · 全七腿 CAP_OPT（≥3/4 共识版）落地前后对比。

## 对比对象
- `old`：2026-12-09 之前生效的 `CAP_OPT`（仅 hs300 强回调20、kc50 三格）；
- `new`：按「某格在 50/60/70/80% 四个切点里 ≥3/4 同值就采用，否则回 `CAP`」生成的七腿表：
  `a500 / hs300 / ndx / spx / kc50 / hkt / gold` 全部入 `CAP_OPT`。

两版都走当前同一套非许可层：八态、`UP_CONFIRM=2`、按腿波动层、`c2+s10+lock7`。
只换许可表，因此差异只来自 CAP_OPT。

## 输出
逐腿信号口径 / 场外执行口径（年化、回撤、夏普、调仓/年、平均仓位），
以及七腿等权、等波动组合；另列每腿改了哪些格。
`_capopt_rollout.md` / `_capopt_rollout.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/capopt_rollout/_capopt_rollout.py`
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
_RES = os.path.dirname(_HERE)
_V12 = os.path.dirname(_RES)
_STRAT = os.path.dirname(os.path.dirname(_V12))
for _p in (_V12, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine                 # noqa: E402
import rule                   # noqa: E402
import data as vdata          # noqa: E402
import _exec_gate as eg       # noqa: E402

OUT_MD = os.path.join(_HERE, "_capopt_rollout.md")
OUT_JSON = os.path.join(_HERE, "_capopt_rollout.json")
CAP = dict(rule.CAP)
OLD = {
    "hs300": dict(CAP, **{"强回调": 0.2}),
    "kc50": dict(CAP, **{"强回调": 0.2, "强反弹": 1.0, "急跌": 0.2}),
}
# `new` 直接读现行 `rule.CAP_OPT`（2026-12-09 二次修订后 spx 已回 CAP、ndx 只留一格），
# 避免这里再抄一份表导致「研究产物与 rule.py 不同步」。
NEW = {leg: rule.CAP_OPT.get(leg, CAP) for leg in rule.LEG_ORDER}


def perf_of(nav, w, per_year=True):
    n = nav / nav.iloc[0]
    p = engine.perf(n)
    yrs = max((w.index[-1] - w.index[0]).days / 365.25, 1e-9)
    acts = int((w.diff().fillna(w).abs() > 1e-9).sum())
    return dict(ann=p["ann"], mdd=p["mdd"], sharpe=p["sharpe"],
                per_year=acts / yrs if per_year else np.nan,
                expo=float(w.mean()))


def build(leg, cap):
    df = vdata.frame(leg)
    cx = engine.classify(engine.indicators(df, rule.params(leg)), rule.params(leg))
    st = cx["state"]
    idx = df.index[st.notna()]
    sub = df.loc[idx]
    st = st.loc[idx]
    cfg = rule.vol_layer_of(leg)
    w = engine.positions(st, up_confirm=rule.UP_CONFIRM, cap_map=cap)
    if cfg:
        w = pd.concat([w, engine.vol_coef(sub, cfg).rename("sc")], axis=1).min(axis=1)
    wt = engine.shape_target(w)
    nav_sig = engine.run(sub, w)
    nav_exec = engine.run_offshore(sub, wt, shape=False, min_hold=7)
    we = eg.gate(wt, sub["close"], 7)
    return dict(leg=leg, name=rule.NAMES[leg], start=str(idx[0].date()),
                sig=perf_of(nav_sig, w), exe=perf_of(nav_exec, we),
                nav=nav_sig, cap={s: float(cap[s]) for s in rule.STATE_ORDER})


def combo(navs, equal_vol=False):
    rets = {k: v.pct_change() for k, v in navs.items() if v is not None}
    R = pd.DataFrame(rets)
    if equal_vol:
        V = R.rolling(60, min_periods=20).std()
        inv = 1.0 / V.replace(0.0, np.nan)
        wgt = inv.div(inv.sum(axis=1), axis=0).shift(1)
        port = (R * wgt).sum(axis=1, min_count=1).fillna(0.0)
    else:
        port = R.mean(axis=1, skipna=True).fillna(0.0)
    return (1.0 + port).cumprod()


def fmt(v, n=2, pct=False):
    if v is None or not np.isfinite(v):
        return "nan"
    return f"{v:+.2%}" if pct else f"{v:+.{n}f}"


def main():
    rows = []
    for leg in rule.LEG_ORDER:
        old_cap = OLD.get(leg, CAP)
        new_cap = NEW.get(leg, CAP)
        rows.append(dict(old=build(leg, old_cap), new=build(leg, new_cap)))

    L = ["# v12 · 全七腿 CAP_OPT（≥3/4 共识版）落地前后对比", "",
         "> 由 `_capopt_rollout.py` 生成。`old` = 2026-12-09 前生效（仅 hs300/kc50），"
         "`new` = **现行 `rule.CAP_OPT`**（七腿；2026-12-09 二次修订后 spx 已回 CAP、"
         "ndx 只留 `强回调 80`）；只换许可，其它层不变。",
         "> 信号 = `engine.run`；场外 = `c2+s10+lock7`。调仓/年、平均仓位按各自路径。", ""]

    L += ["## 1. 信号口径（逐腿）", "",
          "| 腿 | 旧年化 | 新年化 | 旧回撤 | 新回撤 | 旧夏普 | 新夏普 | 旧调仓/年 | 新调仓/年 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        o, n = r["old"]["sig"], r["new"]["sig"]
        L.append(f"| {r['old']['name']} | {fmt(o['ann'], pct=True)} | {fmt(n['ann'], pct=True)} | "
                 f"{fmt(o['mdd'], pct=True)} | {fmt(n['mdd'], pct=True)} | {o['sharpe']:+.2f} | "
                 f"{n['sharpe']:+.2f} | {o['per_year']:.1f} | {n['per_year']:.1f} |")
    L.append("")

    L += ["## 2. 场外执行口径（逐腿）", "",
          "| 腿 | 旧年化 | 新年化 | 旧回撤 | 新回撤 | 旧夏普 | 新夏普 | 旧调仓/年 | 新调仓/年 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        o, n = r["old"]["exe"], r["new"]["exe"]
        L.append(f"| {r['old']['name']} | {fmt(o['ann'], pct=True)} | {fmt(n['ann'], pct=True)} | "
                 f"{fmt(o['mdd'], pct=True)} | {fmt(n['mdd'], pct=True)} | {o['sharpe']:+.2f} | "
                 f"{n['sharpe']:+.2f} | {o['per_year']:.1f} | {n['per_year']:.1f} |")
    L.append("")

    L += ["## 3. 组合层（信号口径）", "",
          "| 组合 | 旧年化 | 新年化 | 旧回撤 | 新回撤 | 旧夏普 | 新夏普 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    old_navs = {r["old"]["leg"]: r["old"]["nav"] for r in rows}
    new_navs = {r["new"]["leg"]: r["new"]["nav"] for r in rows}
    port = {}
    for ev, lbl in ((False, "等权"), (True, "等波动")):
        for tag, navs in (("old", old_navs), ("new", new_navs)):
            p = combo(navs, ev)
            port[f"{lbl}_{tag}"] = perf_of(p, pd.Series(1.0, index=p.index))
        o, n = port[f"{lbl}_old"], port[f"{lbl}_new"]
        L.append(f"| {lbl} | {fmt(o['ann'], pct=True)} | {fmt(n['ann'], pct=True)} | "
                 f"{fmt(o['mdd'], pct=True)} | {fmt(n['mdd'], pct=True)} | "
                 f"{o['sharpe']:+.2f} | {n['sharpe']:+.2f} |")
    L.append("")

    L += ["## 4. 每腿实际改了哪些格", "",
          "| 腿 | 旧 → 新 |", "|---|---|"]
    for leg in rule.LEG_ORDER:
        o, n = OLD.get(leg, CAP), NEW.get(leg, CAP)
        chg = [f"{s} {o[s]:.0%}→{n[s]:.0%}" for s in rule.STATE_ORDER
               if abs(o[s] - n[s]) > 1e-9]
        L.append(f"| {rule.NAMES[leg]} | " + ("；".join(chg) if chg else "无变化") + " |")
    L.append("")

    d_sig = np.mean([r["new"]["sig"]["sharpe"] - r["old"]["sig"]["sharpe"] for r in rows])
    d_exe = np.mean([r["new"]["exe"]["sharpe"] - r["old"]["exe"]["sharpe"] for r in rows])
    wins_sig = sum(1 for r in rows if r["new"]["sig"]["sharpe"] > r["old"]["sig"]["sharpe"])
    wins_exe = sum(1 for r in rows if r["new"]["exe"]["sharpe"] > r["old"]["exe"]["sharpe"])
    L += ["## 结论", "",
          f"1. 信号口径：七腿夏普 Δ 均值 **{d_sig:+.2f}**，改善 **{wins_sig}/7** 腿；"
          f"场外口径 **{d_exe:+.2f}**、改善 **{wins_exe}/7** 腿。"]
    L.append("2. 这是「机械 ≥3/4 共识」的落地效果，不是无前视验证结果："
             "共识用了四个切点投票，其中 70/80% 切点的前段包含 50% 切点的后段；"
             "`capgrid_all` 的锚点检验里只有 hkt 4/4 过 Δ、其余 0/4。")
    L.append("3. 逐腿看哪里变差比均值更重要，尤其 kc50 的 `强反弹 100→80`、"
             "hkt 新增 `急跌 20`；如果某腿明显恶化，应回退该腿而不是保留全表。")
    L.append("4. **2026-12-09 二次修订**（`research/cap_opt_search/`）：标普500 撤回覆盖"
             "（三格同改把回撤从 −10.67% 拉到 −15.87%、夏普反降 0.64→0.60），"
             "纳指100 只留 `强回调 80`（场外夏普同为 0.72、调仓 108.8→95.5）。"
             "上表 `new` 已按修订后的 `rule.CAP_OPT`。")
    md = "\n".join(L) + "\n"
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    payload = dict(old=OLD, new=NEW,
                   rows=[dict(leg=r["old"]["leg"], name=r["old"]["name"],
                              old=dict(sig=r["old"]["sig"], exe=r["old"]["exe"], cap=r["old"]["cap"]),
                              new=dict(sig=r["new"]["sig"], exe=r["new"]["exe"], cap=r["new"]["cap"]))
                         for r in rows],
                   port=port)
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
