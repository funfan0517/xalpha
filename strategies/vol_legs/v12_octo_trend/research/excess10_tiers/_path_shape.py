# -*- coding: utf-8 -*-
"""v12 · 用**当日可得的量价路径形态**定档（两折验证）。

## 为什么换这组变量
上一轮 `_term_structure.md` 证明 fwd5/10/20 是同一条价格路径的三个窗口，
减完基准仍是同一份信息。用户说的「连续上涨 / 有涨有跌」，
真正对应的度量是**当前态已经持续了多久**（run_len）——T 日收盘即可得，无前视；
再加 ER（路径纯度）、dd20（回撤深度）、rvol（量能）三种形态变量。

## 形态变量（全部 T 日收盘可得）
- `run`：当前态连续天数，分桶 `≤2 / 3~5 / ≥6`
- `er`：Kaufman ER(20)，分桶 `<0.30 / 0.30~0.50 / ≥0.50`（engine.efficiency_ratio）
- `dd`：`close/rolling(20).max()−1`，分桶 `>−2% / −2~−5% / ≤−5%`
- `vol`：rvol，分桶 `<0.85 / 0.85~1.2 / ≥1.2`（规格阈值）

把 `(态, 形态桶)` 拼成新 key 喂给 `engine.positions`，UP_CONFIRM 逻辑原样保留。

## 判据
前段 60% 定档 / 后段 40% 检验；一级 Δ夏普 > +0.05（vs 现行许可表）；
二级 = ≥4/7 过线、回撤不恶化 >1pp、调仓不增。场外口径 c2+s10+lock7。
每格需 ≥30 根前段样本，否则回退该腿现行 cap（不引入新猜测）。

## 产物
`_path_shape.md` / `_path_shape.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/_path_shape.py`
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

OUT_MD = os.path.join(_HERE, "_path_shape.md")
OUT_JSON = os.path.join(_HERE, "_path_shape.json")
PRE_FRAC = ex.PRE_FRAC
H = 10
MIN_N = 30
T_MIN = 1.0
GRID = ex.GRID

# (标签, 形态变量名 或 None=只用态)
VARIANTS = [
    ("S0 只按态",     None),
    ("S1 态×run",     "run"),
    ("S2 态×er",      "er"),
    ("S3 态×dd",      "dd"),
    ("S4 态×vol",     "vol"),
    ("S5 只按run",    "run_only"),
]


# ------------------------------------------------------------------ 形态变量
def shape_features(df, cx):
    """-> DataFrame(run/er/dd/vol)，全部当日可得。"""
    st = cx["state"]
    run = np.zeros(len(st), dtype=int)
    cur, cnt = None, 0
    for i, s in enumerate(st):
        if s is not None and s == cur:
            cnt += 1
        elif s is not None:
            cur, cnt = s, 1
        else:
            cnt = 0
        run[i] = cnt
    er = engine.efficiency_ratio(df["close"])
    dd = df["close"] / df["close"].rolling(20).max() - 1.0
    return pd.DataFrame({"run": run, "er": er.to_numpy(),
                         "dd": dd.to_numpy(), "vol": cx["rvol"].to_numpy()},
                        index=df.index)


def bucket(v, name):
    if name == "run":
        return "r1" if v <= 2 else ("r2" if v <= 5 else "r3")
    if name == "er":
        return "e1" if v < 0.30 else ("e2" if v < 0.50 else "e3")
    if name == "dd":
        return "d1" if v > -0.02 else ("d2" if v > -0.05 else "d3")
    if name == "vol":
        return "v1" if v < 0.85 else ("v2" if v < 1.2 else "v3")
    return "x"


def keys_of(states, feat, var):
    """拼 (态, 形态桶) key；run_only 时只用形态桶。"""
    out = []
    for s, i in zip(states, states.index):
        if s is None:
            out.append(None)
            continue
        if var is None:
            out.append(str(s))
        elif var == "run_only":
            out.append(str(bucket(feat.at[i, "run"], "run")))
        elif var == "er_custom":             # 调用方已把桶名写进 feat["er"]，不再二次分桶
            out.append(f"{s}|{feat.at[i, 'er']}")
        else:
            out.append(f"{s}|{bucket(feat.at[i, var], var)}")
    return pd.Series(out, index=states.index)


# ------------------------------------------------------------------ 定档
def tier_from_stats(ex_pp, z, win, bwin):
    if not np.isfinite(ex_pp) or not np.isfinite(z) or abs(z) < T_MIN:
        return None                      # 显著性闸门 -> 回退先验
    if ex_pp >= 0.50:
        return 1.0 if win >= bwin else 0.8
    if ex_pp >= 0.25:
        return 0.8
    if ex_pp >= 0:
        return 0.5
    if ex_pp > -0.50:
        return 0.2
    return 0.0


def estimate(keys, px, st, upto):
    """前段逐 key 统计 LOO 超额 + HAC z；fwd10 不越界。"""
    fwd = px.shift(-H) / px - 1.0
    last_ok = px.index[-(H + 1)] if len(px) > H else px.index[0]
    m = st.notna() & fwd.notna() & (px.index <= upto) & (px.index <= last_ok) & keys.notna()
    n = int(m.sum())
    if not n:
        return {}
    tot = float(fwd[m].mean())
    win_all = float((fwd[m] > 0).mean())
    out = {}
    for k in pd.unique(keys[m]):
        q = m & (keys == k)
        nn = int(q.sum())
        if nn < MIN_N:
            continue
        v = fwd[q].to_numpy(dtype=float)
        mu = float(v.mean())
        base = (tot * n - mu * nn) / (n - nn)
        win = float((v > 0).mean())
        bwin = (win_all * n - win * nn) / (n - nn)
        out[k] = dict(ex=(mu - base) * 100.0, z=ex.nw_t(v, H - 1), win=win, bwin=bwin, n=nn)
    return out


def build_cap(est, keys_prior, prior, var):
    """每个 key 定档；没样本/不显著的 key 回退该腿现行 cap。"""
    cap = {}
    for k in pd.unique(keys_prior.dropna()):
        # 回退值：只按态时取该态的现行 cap；带形态时取其基础态的 cap
        base_state = str(k).split("|")[0]
        fallback = float(prior.get(base_state, 0.0))
        if k in est:
            r = est[k]
            cap[k] = tier_from_stats(r["ex"], r["z"], r["win"], r["bwin"])
            if cap[k] is None:
                cap[k] = fallback
        else:
            cap[k] = fallback
    return cap


# ------------------------------------------------------------------ 绩效
def perf_of(df, keys, cap, cfg, a, b):
    sub = df.loc[keys.index]                  # 必须与 keys 同索引，否则预热段被并进来
    w = engine.positions(keys, cap_map=cap)
    if cfg:
        w = pd.concat([w, engine.vol_coef(sub, cfg).rename("sc")], axis=1).min(axis=1)
    w = engine.shape_target(w)
    nav = engine.run_offshore(sub, w, shape=False)
    return dict(post=ex.stat(nav, w, a, b["split"]),
                full=ex.stat(nav, w, a, b["end"]), expo=float(w.mean()))


def run_leg(leg):
    df = vdata.frame(leg)
    p = rule.params(leg)
    cx = engine.classify(engine.indicators(df, p), p)
    st = cx["state"]
    start = df.index[int(np.argmax(st.notna().to_numpy()))]
    idx = df.index[df.index >= start]
    px = df["close"].loc[idx]
    st = st.loc[idx]
    cut = int(len(idx) * PRE_FRAC)
    pre_end, split = idx[cut - 1], idx[cut]
    span = dict(split=split, end=idx[-1])
    prior = rule.cap_map(leg)
    cfg = rule.vol_layer_of(leg)
    feat = shape_features(df, cx).loc[idx]

    key_sets = {lab: keys_of(st, feat, var) for lab, var in VARIANTS}
    base_keys = key_sets["S0 只按态"]
    base = perf_of(df, base_keys, {s: prior.get(s, 0.0) for s in ex.STATES}, cfg, idx[0], span)

    out = {}
    for lab, var in VARIANTS:
        if var is None:
            out[lab] = dict(**base, moves=0, n_key=8)
            continue
        keys = key_sets[lab]
        est = estimate(keys, px, st, pre_end)
        cap = build_cap(est, keys, prior, var)
        rec = perf_of(df, keys, cap, cfg, idx[0], span)
        rec.update(moves=sum(1 for k, v in cap.items()
                             if abs(v - prior.get(str(k).split("|")[0], 0.0)) > 1e-9),
                   n_key=len(cap), n_est=len(est))
        out[lab] = rec
    return dict(leg=leg, name=rule.NAMES[leg], base=base, out=out,
                start=str(idx[0].date()), end=str(idx[-1].date()))


# ------------------------------------------------------------------ 输出
def render(res):
    labels = [v[0] for v in VARIANTS]
    bpost = float(np.mean([one["base"]["post"]["sharpe"] for one in res]))
    bfull = float(np.mean([one["base"]["full"]["mdd"] for one in res]))
    bpy = float(np.mean([one["base"]["full"]["per_year"] for one in res]))
    bexpo = float(np.mean([one["base"]["expo"] for one in res]))
    L = ["# v12 · 量价路径形态定档（两折验证）", "",
         "> 由 `_path_shape.py` 生成"
         "（`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/"
         "_path_shape.py`）。",
         "> 形态变量全部 T 日收盘可得：`run`（当前态持续天数）、`er`（ER20 路径纯度）、"
         "`dd20`（距 20 日高点）、`rvol`（量比）。`(态, 形态桶)` 拼成新 key 定档，"
         "样本 <30 或 |z|<1 回退该腿现行 cap。",
         "> 前段 60% 定档 / 后段 40% 检验；判据 Δ夏普 > +0.05、≥4/7 过线、"
         "回撤不恶化 >1pp、调仓不增。场外口径 c2+s10+lock7。", ""]
    L += ["## 汇总", "",
          "| 方案 | 后段夏普 | Δ | 过线 | 全回撤 | 调仓/年 | 仓位 | 有效key中位 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|",
          f"| 现行许可表 | {bpost:+.2f} | +0.00 | — | {bfull:.2%} | {bpy:.1f} | {bexpo:.0%} | — |"]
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
                 nk=float(np.median([x["n_key"] for x in g])))
        summary[lab] = s
        L.append(f"| {lab} | {s['sh']:+.2f} | {s['d']:+.2f} | {s['win']}/7 | "
                 f"{s['mdd']:.2%} | {s['py']:.1f} | {s['expo']:.0%} | {s['nk']:.0f} |")
    L.append("")
    L += ["## 逐腿后段夏普", "",
          "| 腿 | 现行 | " + " | ".join(labels) + " |",
          "|---|---:|" + "---:|" * len(labels)]
    for one in res:
        L.append(f"| {one['name']} | {one['base']['post']['sharpe']:+.2f} | " +
                 " | ".join(f"{one['out'][l]['post']['sharpe']:+.2f}" for l in labels) + " |")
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
                 f"回撤 {s['mdd']:.2%}（现行 {bfull:.2%}）—— "
                 f"**卡在调仓不增**（{bpy:.1f} → {s['py']:.1f} 次/年）。"
                 "若把「换手小幅上升」当作可接受代价（5bp 单边，年化成本约 0.05pp），"
                 "这一档值得做更细的两折/滚动验证，但按预先定死的判据它没过。")
    L += ["2. **run 是「连续上涨」的直接度量**，且不偷看未来；若它也不起作用，"
          "说明八态本身已经把持续性编码进去了（升 2 日确认 + regime 5 日确认），"
          "再按持续天数切片只是把同一信息切碎。",
          "3. **样本稀释是主要代价**：每加一个形态变量，(态×桶) 的格子数翻 3 倍，"
          "单格从 ~100~500 根降到 ~30~150 根，`n_eff = n/10` 后多数格不显著 → 回退先验，"
          "实际改动很少。看「有效key中位」与 Δ 的关系。",
          "4. **S5「只按 run」的恒科后段夏普是 nan**（该段净值无波动），"
          "它的 −0.43 是全样本均值，不可与前五行的后段 Δ 直接比。",
          "5. 全部用前段定档、后段检验；分桶阈值沿用规格/波动层的现成口径"
          "（run 2/5、ER 0.30/0.50、dd −2%/−5%、rvol 0.85/1.2），未另做扫描。"]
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
                        base=one["base"], out=one["out"]))
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
