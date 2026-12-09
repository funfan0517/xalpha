# -*- coding: utf-8 -*-
"""v12 · 态×ER 定档的多切点 / 阈值敏感性验证（承接 `_path_shape.md` 的 S2）。

## 要回答什么
S2（态×ER 路径纯度）单折 60/40 得到 Δ夏普 +0.16、5/7 过线、回撤略浅，
但卡在「调仓不增」，且只用了波动层现成的 ER 阈值 0.30/0.50。本脚本验两件事：
1. **多切点**：前段比例 0.50 / 0.60 / 0.70 / 0.80，看 Δ 是否稳定（而不是 0.6 这一折的偶然）；
2. **阈值敏感性**：ER 分桶边界 {0.25/0.45, 0.30/0.50, 0.35/0.55}，
   看 +0.16 是不是靠阈值挑出来的。

## 判据（先定死）
- 一级：后段夏普 Δ > +0.05（vs 现行许可表）
- 二级：过线 ≥4/7、回撤不恶化 >1pp、调仓不增
- **稳健门槛**：≥3 个切点过一级（单折不算数）；3 套阈值都同向。
- 场外口径 c2+s10+lock7；形态变量全部当日可得；每格 ≥30 根前段样本。

## 产物
`_er_robust.md` / `_er_robust.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/_er_robust.py`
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
import _path_shape as ps      # noqa: E402  复用形态变量/定档/绩效函数

OUT_MD = os.path.join(_HERE, "_er_robust.md")
OUT_JSON = os.path.join(_HERE, "_er_robust.json")
CUTS = [0.50, 0.60, 0.70, 0.80]
ER_PAIRS = [(0.25, 0.45), (0.30, 0.50), (0.35, 0.55)]


# ------------------------------------------------------------------ 单腿单组合
def run_one(leg, cut_frac, lo, hi):
    df = vdata.frame(leg)
    p = rule.params(leg)
    cx = engine.classify(engine.indicators(df, p), p)
    st = cx["state"]
    start = df.index[int(np.argmax(st.notna().to_numpy()))]
    idx = df.index[df.index >= start]
    px = df["close"].loc[idx]
    st = st.loc[idx]
    cut = int(len(idx) * cut_frac)
    pre_end, split = idx[cut - 1], idx[cut]
    span = dict(split=split, end=idx[-1])
    prior = rule.cap_map(leg)
    cfg = rule.vol_layer_of(leg)
    feat = ps.shape_features(df, cx).loc[idx]

    # 基准（只按态、现行 cap）
    base_keys = ps.keys_of(st, feat, None)
    base = ps.perf_of(df, base_keys, {s: prior.get(s, 0.0) for s in ex.STATES},
                      cfg, idx[0], span)

    # ER 桶（自定义边界）
    er = feat["er"]
    er_bucket = pd.Series(np.where(er < lo, "e1", np.where(er < hi, "e2", "e3")),
                          index=idx)
    feat2 = feat.copy()
    feat2["er"] = er_bucket
    keys = ps.keys_of(st, feat2, "er_custom")
    est = ps.estimate(keys, px, st, pre_end)
    cap = {}
    for k in pd.unique(keys.dropna()):
        bs = str(k).split("|")[0]
        fb = float(prior.get(bs, 0.0))
        if k in est:
            r = est[k]
            cap[k] = ps.tier_from_stats(r["ex"], r["z"], r["win"], r["bwin"]) or fb
        else:
            cap[k] = fb
    got = ps.perf_of(df, keys, cap, cfg, idx[0], span)
    got["moves"] = sum(1 for k, v in cap.items()
                       if abs(v - float(prior.get(str(k).split("|")[0], 0.0))) > 1e-9)
    got["n_key"] = len(cap)
    return dict(leg=leg, name=rule.NAMES[leg], base=base, got=got,
                d_sh=got["post"]["sharpe"] - base["post"]["sharpe"],
                d_mdd=got["full"]["mdd"] - base["full"]["mdd"],
                d_py=got["full"]["per_year"] - base["full"]["per_year"])


def main():
    rows = []
    for cut in CUTS:
        for lo, hi in ER_PAIRS:
            for leg in rule.LEG_ORDER:
                rows.append(dict(cut=cut, er=f"{lo:.2f}/{hi:.2f}",
                                 **run_one(leg, cut, lo, hi)))
            print(f"  done cut={cut:.2f} er={lo:.2f}/{hi:.2f}", flush=True)

    d = pd.DataFrame(rows)
    L = ["# v12 · 态×ER 定档：多切点 + 阈值敏感性", "",
         "> 由 `_er_robust.py` 生成"
         "（`python strategies/vol_legs/v12_octo_trend/research/"
         "excess10_tiers/_er_robust.py`）。",
         "> 承接 `_path_shape.md` 的 S2（Δ +0.16、5/7 过线、卡在调仓）。"
         "本表先验判据：≥3 个切点过 Δ>0.05、3 套 ER 阈值同向、调仓不增。",
         "> 场外口径 c2+s10+lock7；每格 ≥30 根前段样本，不显著回退现行 cap。", ""]

    L += ["## 1. 12 个组合总览（七腿均值）", "",
          "| 切点 | ER阈值 | 后段夏普 | Δ夏普 | 过线 | Δ回撤 | Δ调仓/年 | 改格中位 |",
          "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for (cut, er), g in d.groupby(["cut", "er"], sort=False):
        sh = g["got"].apply(lambda x: x["post"]["sharpe"])
        bsh = g["base"].apply(lambda x: x["post"]["sharpe"])
        L.append(f"| {cut:.0%} | {er} | {sh.mean():+.2f} | {(sh - bsh).mean():+.2f} | "
                 f"{int(((sh - bsh) > 0.05).sum())}/7 | {g['d_mdd'].mean():+.2%} | "
                 f"{g['d_py'].mean():+.1f} | {g['got'].apply(lambda x: x['moves']).median():.0f} |")
    L.append("")

    L += ["## 2. 逐腿后段 Δ夏普（ER 0.30/0.50 一套）", "",
          "| 腿 | " + " | ".join(f"切点{c:.0%}" for c in CUTS) + " |",
          "|---|---:|" + "---:|" * len(CUTS)]
    for leg in rule.LEG_ORDER:
        vals = []
        for cut in CUTS:
            q = d[(d["leg"] == leg) & (d["er"] == "0.30/0.50") & (d["cut"] == cut)]
            vals.append(f"{float(q['d_sh'].iloc[0]):+.2f}")
        L.append(f"| {rule.NAMES[leg]} | " + " | ".join(vals) + " |")
    L.append("")

    # 稳健判定：每个切点取 3 套阈值的均值，看是否稳定过 +0.05
    bycut = d.groupby("cut").apply(
        lambda g: pd.Series({
            "d": float((g["got"].apply(lambda x: x["post"]["sharpe"]) -
                        g["base"].apply(lambda x: x["post"]["sharpe"])).mean()),
            "win": int(((g["got"].apply(lambda x: x["post"]["sharpe"]) -
                         g["base"].apply(lambda x: x["post"]["sharpe"])) > 0.05).sum()),
            "dmdd": float(g["d_mdd"].mean()), "dpy": float(g["d_py"].mean())}),
        include_groups=False)
    byer = d.groupby("er").apply(
        lambda g: pd.Series({
            "d": float((g["got"].apply(lambda x: x["post"]["sharpe"]) -
                        g["base"].apply(lambda x: x["post"]["sharpe"])).mean())}),
        include_groups=False)

    L += ["## 3. 稳健门槛核对", "",
          "| 切点 | Δ夏普(3阈值均值) | Δ>0.05 | Δ回撤 | Δ调仓 |",
          "|---:|---:|---:|---:|---:|"]
    for cut, r in bycut.iterrows():
        L.append(f"| {cut:.0%} | {r['d']:+.2f} | "
                 f"{'✅' if r['d'] > 0.05 else '❌'} | {r['dmdd']:+.2%} | {r['dpy']:+.1f} |")
    L += ["", "| ER阈值 | Δ夏普(4切点均值) | 方向 |", "|---|---:|---|"]
    for er, r in byer.iterrows():
        L.append(f"| {er} | {r['d']:+.2f} | {'正' if r['d'] > 0 else '负'} |")
    L.append("")

    n_pass = int((bycut["d"] > 0.05).sum())
    sign_ok = bool((byer["d"] > 0).all())
    turnover_ok = bool((bycut["dpy"] <= 0).all())
    L += ["## 结论", ""]
    if n_pass >= 3 and sign_ok and turnover_ok:
        L.append(f"1. **稳健门槛通过**：{n_pass}/4 切点 Δ>0.05、3 套阈值同向、调仓不增。")
    else:
        L.append(f"1. **稳健门槛未过**：{n_pass}/4 切点 Δ>0.05"
                 f"（需 ≥3）；阈值同向={sign_ok}；调仓不增={turnover_ok}。")
    L += ["2. 单折 60/40 的 S2 给出 +0.16，若多切点均值明显回落，"
          "说明那 0.16 主要来自切点选择，不是稳定信号。",
          "3. 即便 Δ 稳住，只要 4 个切点里任何一个调仓上升，"
          "按原判据仍不能上车；需要先把 ER 桶切换的抖动（死区/滞回）处理掉。",
          "4. 本研究只验 ER 这一个形态维度，不动 `rule.CAP`、不动波动层。"]
    md = "\n".join(L) + "\n"
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(json.dumps(
        [{k: (v if not isinstance(v, dict) else
              {kk: vv for kk, vv in v.items() if kk not in ("w", "nav", "cost")})
          for k, v in r.items()} for r in rows], ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
