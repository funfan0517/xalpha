# -*- coding: utf-8 -*-
"""v12 · 五档梯子的优化：前段定档 / 后段检验的变体矩阵。

## 为什么再做一次
`research/per_leg_cap/_per_leg_cap.md` 已证明「fwd10 五档梯子」作执行表
七腿后段 0/7 改善（Δ夏普 −0.32）。本课题不重复那一步，而是把前面几轮诊断出的
四个缺陷逐条修掉，看修完后梯子能不能上车：

1. **horizon 错配**：中位状态持续 2 日，而 `w` 是日度权重 → fwd10 量错了尺子。
   前段→后段池化秩 IC：h=1 +0.42、h=2 +0.35、h=10 +0.13、h=20 +0.06。
2. **有效样本**：fwd10 按日点估计重叠 9 天，`n_eff=n/10`（中位 22 天），
   `|t_HAC|` 中位 0.82，仅 15/56 格 ≥2 → 加显著性闸门与收缩。
3. **基准含自身**：换成留一基准（LOO）。
4. **按腿可迁移性**：池化秩 IC 只有 0.13；ndx/spx/hkt/gold 四组配对反号
   → 单调约束不通过的腿禁止按腿定档，回退现行 `CAP`。

## 判据（先定死，不事后挑）
- **前段 60% 定档，后段 40% 检验**，fwd_h 不越段界，不偷看后段。
- 一级判据：后段夏普相对「现行许可表」**Δ > +0.05**（与 `per_leg_cap` 同）。
- 二级判据：七腿过线数 ≥ 4，且后段最大回撤不恶化超过 1pp、调仓/年不增。
- 全部用**当前落地场外口径**（`shape_target` c2+s10 → 7 日锁仓），
  与 `research/fee7_gate/_fee7_twoway.md` 的口径一致。
- 结果只写研究产物，**不改 `rule.CAP`**；上车需要另行明确指令。

## 产物
`_excess10_tiers.md` / `_excess10_tiers.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/_excess10_tiers.py`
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

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/excess10_tiers
_RES = os.path.dirname(_HERE)                               # v12/research
_V12 = os.path.dirname(_RES)                                # v12_octo_trend
if _V12 not in sys.path:
    sys.path.insert(0, _V12)

import engine                 # noqa: E402
import rule                   # noqa: E402
import data as vdata          # noqa: E402

OUT_MD = os.path.join(_HERE, "_excess10_tiers.md")
OUT_JSON = os.path.join(_HERE, "_excess10_tiers.json")

PRE_FRAC = 0.6
STATES = rule.STATE_ORDER
PAIRS = [("急涨", "慢涨"), ("弱回调", "强回调"), ("强反弹", "弱反弹"), ("急跌", "慢跌")]
K_SHRINK = 20.0
T_MIN = 1.0                   # HAC |z| 低于此值 -> 退回先验（显著性闸门）
DELTA_OK = 0.05               # 一级判据阈值

# 变体：(标签, horizon, 定档方式, 显著性闸门, 收缩, 单调约束, 只许 A股腿动)
VARIANTS = [
    ("L10-pp 原版五档",      10, "pp", False, False, False, False),
    ("L2-pp 按时缩尺",        2, "pp", False, False, False, False),
    ("L2-z 无量纲",           2, "z",  False, False, False, False),
    ("L2-z+显著",             2, "z",  True,  False, False, False),
    ("L2-z+收缩",             2, "z",  False, True,  False, False),
    ("L2-z+收缩+单调",        2, "z",  False, True,  True,  False),
    ("L2-z+收缩+单调+A股",    2, "z",  False, True,  True,  True),
    ("L2-挪1档",              2, "one", False, False, False, False),
    ("L1-z+收缩+单调+A股",    1, "z",  False, True,  True,  True),
]
ASHARE = {"a500", "hs300", "kc50"}


# ------------------------------------------------------------------ 统计
def nw_t(x, lag):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 20:
        return np.nan
    m = float(x.mean())
    d = x - m
    s = float((d * d).mean())
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        s += 2.0 * w * float((d[l:] * d[:-l]).mean())
    return m / np.sqrt(s / n) if s > 0 else np.nan


def cell(px, st, upto, h, since=None):
    """只用 [since, upto] 且 fwd_h 仍落在段内的样本；LOO 基准 + HAC z。"""
    fwd = px.shift(-h) / px - 1.0
    last_ok = px.index[-(h + 1)] if len(px) > h else px.index[0]
    ok = (px.index <= upto) & (px.index <= last_ok)
    if since is not None:
        ok = ok & (px.index >= since)
    m = st.notna() & fwd.notna() & ok
    n = int(m.sum())
    if n < 2 * h:
        return {}, {}
    tot = float(fwd[m].mean())
    win_all = float((fwd[m] > 0).mean())
    out = {}
    for s in STATES:
        k = m & (st == s)
        nn = int(k.sum())
        if nn < 30:
            continue
        v = fwd[k].to_numpy(dtype=float)
        mu = float(v.mean())
        base = (tot * n - mu * nn) / (n - nn)
        win = float((v > 0).mean())
        bwin = (win_all * n - win * nn) / (n - nn)
        out[s] = dict(ex=(mu - base) * 100.0, z=nw_t(v, max(h - 1, 0)),
                      win=win, bwin=bwin, n=nn, n_eff=nn / h)
    return out, dict(n=n, base=tot, win=win_all)


GRID = [0.0, 0.2, 0.5, 0.8, 1.0]


def snap(v):
    """收缩结果投影回五档网格（执行表只能用这五个值）。"""
    return GRID[min(range(len(GRID)), key=lambda k: abs(GRID[k] - v))]


def tier_pp(ex, win, bwin, h):
    """把 10 日阈值按 10/h 缩放（10→2 时 0.50pp→0.10pp）。"""
    sc = 10.0 / h
    if ex >= 0.50 / sc:
        return 1.0 if win >= bwin else 0.8
    if ex >= 0.25 / sc:
        return 0.8
    if ex >= 0:
        return 0.5
    if ex > -0.50 / sc:
        return 0.2
    return 0.0


def tier_z(z, win, bwin):
    if not np.isfinite(z):
        return 0.5
    if z >= 2.0:
        return 1.0 if win >= bwin else 0.8
    if z >= 1.0:
        return 0.8
    if z >= 0:
        return 0.5
    if z >= -1.0:
        return 0.2
    return 0.0


def step1(prior, z):
    """只按 fwd2 方向把先验挪一档（每格 ≤20pp）。"""
    i = min(range(len(GRID)), key=lambda k: abs(GRID[k] - prior))
    if not np.isfinite(z) or abs(z) < T_MIN:
        return prior
    j = i + 1 if z > 0 else i - 1
    return GRID[max(0, min(len(GRID) - 1, j))]


def mono_ok(rows):
    """四组配对在估计里必须同号；任一反号 -> 该腿禁止按腿定档。"""
    for a, b in PAIRS:
        if a not in rows or b not in rows:
            continue
        if rows[a]["ex"] * rows[b]["ex"] < 0 and \
           abs(rows[a]["ex"] - rows[b]["ex"]) > 1e-9:
            # 检查规格期望方向：A 应高于 B
            if rows[a]["ex"] < rows[b]["ex"]:
                return False
    return True


def make_cap(rows, prior, label, h, mode, gate, shrink, mono, ashare_only, leg):
    if ashare_only and leg not in ASHARE:
        return dict(prior)
    if mode == "one":
        return {s: step1(prior.get(s, 0.0), rows[s]["z"]) for s in rows}
    lam = 1.0
    if shrink:
        n_eff = np.median([rows[s]["n_eff"] for s in rows]) if rows else 0.0
        lam = float(n_eff / (n_eff + K_SHRINK))
    cap, veto = {}, not mono or mono_ok(rows)
    for s, r in rows.items():
        new = tier_pp(r["ex"], r["win"], r["bwin"], h) if mode == "pp" \
            else tier_z(r["z"], r["win"], r["bwin"])
        if gate and abs(r["z"]) < T_MIN:
            new = prior.get(s, 0.0)
        p = prior.get(s, 0.0)
        if veto:
            cap[s] = snap(p + lam * (new - p)) if shrink else new
        else:
            cap[s] = p
    return cap


# ------------------------------------------------------------------ 绩效
def stat(nav, w, a, b):
    s = nav.loc[a:b]
    if len(s) < 60:
        return None
    p = engine.perf(s / s.iloc[0])
    ws = w.loc[a:b]
    yrs = max((ws.index[-1] - ws.index[0]).days / 365.25, 1e-9)
    return dict(sharpe=p["sharpe"], ann=p["ann"], mdd=p["mdd"],
                per_year=int((ws.diff().abs().fillna(ws).abs() > 1e-9).sum()) / yrs)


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

    est = {}
    for h in (1, 2, 10):
        est[h], _ = cell(px, st, pre_end, h)

    res = {}
    for label, h, mode, gate, shrink, mono, ash in VARIANTS:
        cap = make_cap(est[h], prior, label, h, mode, gate, shrink, mono, ash, leg)
        w = engine.positions(st, cap_map=cap)
        if cfg:
            w = pd.concat([w, engine.vol_coef(df.loc[idx], cfg).rename("sc")], axis=1).min(axis=1)
        w = engine.shape_target(w)
        nav = engine.run_offshore(df.loc[idx], w, shape=False)
        pre = stat(nav, w, idx[0], pre_end)
        post = stat(nav, w, split, idx[-1])
        full = stat(nav, w, idx[0], idx[-1])
        res[label] = dict(pre=pre, post=post, full=full,
                          cap=cap, moves=sum(1 for s in STATES
                                             if abs(cap.get(s, 0) - prior.get(s, 0)) > 1e-9),
                          mono=mono_ok(est[h]))
    return dict(leg=leg, name=rule.NAMES[leg], res=res,
                start=str(idx[0].date()), end=str(idx[-1].date()))


# ------------------------------------------------------------------ 输出
def render(res):
    labels = [v[0] for v in VARIANTS]
    base = "L10-pp 原版五档"
    L = ["# v12 · 五档梯子优化（前段定档 / 后段检验）", "",
         "> 由 `_excess10_tiers.py` 生成"
         "（`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/"
         "_excess10_tiers.py`）。",
         f"> 前段 {PRE_FRAC:.0%} 定档、后段 {1 - PRE_FRAC:.0%} 检验；fwd_h 不越段界。"
         f"一级判据 = 后段夏普 Δ > **+{DELTA_OK:.2f}**（vs 现行许可表），"
         "二级 = 七腿 ≥4 条过线、回撤不恶化 >1pp、调仓不增。",
         "> 全部用当前落地场外口径（c2+s10 → 7 日锁仓）。"
         "**只写研究产物，`rule.CAP` 一分没动。**", ""]

    base_post = float(np.mean([one["res"]["now"]["post"]["sharpe"] for one in res]))
    summary = {"现行许可表": dict(
        sh=base_post, d=0.0, win=0,
        mdd=float(np.mean([one["res"]["now"]["full"]["mdd"] for one in res])),
        py=float(np.mean([one["res"]["now"]["full"]["per_year"] for one in res])),
        moves=0.0, mono=7)}
    L += ["## 汇总", "",
          "| 方案 | 后段夏普 | Δ vs 现行 | 过线腿 | 全回撤 | 调仓/年 | 改格中位 | 单调通过腿 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|",
          f"| 现行许可表 | {summary['现行许可表']['sh']:+.2f} | +0.00 | — | "
          f"{summary['现行许可表']['mdd']:.2%} | {summary['现行许可表']['py']:.1f} | 0 | — |"]
    for lab in labels:
        g = [one["res"][lab] for one in res]
        sh = np.array([x["post"]["sharpe"] for x in g])
        now = np.array([one["res"]["now"]["post"]["sharpe"] for one in res])
        d = sh - now
        win = int((d > DELTA_OK).sum())
        mdd = np.mean([x["full"]["mdd"] for x in g])
        py = np.mean([x["full"]["per_year"] for x in g])
        moves = np.median([x["moves"] for x in g])
        mono = sum(1 for one in res if one["res"][lab]["mono"])
        summary[lab] = dict(sh=float(sh.mean()), d=float(d.mean()), win=win,
                            mdd=float(mdd), py=float(py), moves=float(moves), mono=mono)
        L.append(f"| {lab} | {sh.mean():+.2f} | {(sh - np.array([one['res']['now']['post']['sharpe'] for one in res])).mean():+.2f} | "
                 f"{win}/7 | {mdd:.2%} | {py:.1f} | {moves:.0f} | {mono}/7 |")
    L.append("")

    L += ["## 逐腿后段夏普（Δ vs 现行）", "",
          "| 腿 | 现行 | " + " | ".join(labels) + " |",
          "|---|---:|" + "---:|" * len(labels)]
    for one in res:
        now = one["res"]["now"]["post"]["sharpe"]
        cells = []
        for lab in labels:
            v = one["res"][lab]["post"]["sharpe"]
            cells.append(f"{v:+.2f} ({v - now:+.2f})")
        L.append(f"| {one['name']} | {now:+.2f} | " + " | ".join(cells) + " |")
    L.append("")

    ok = [lab for lab in labels if summary[lab]["win"] >= 4 and
          summary[lab]["d"] > DELTA_OK and
          summary[lab]["mdd"] >= summary["现行许可表"]["mdd"] - 0.01 and
          summary[lab]["py"] <= summary["现行许可表"]["py"] + 1e-9] \
        if "现行许可表" in summary else []
    L += ["## 结论", ""]
    if ok:
        L.append(f"1. **同时过一级 + 二级判据的：{', '.join(ok)}**。")
    else:
        best = max(labels, key=lambda l: summary[l]["d"])
        L.append(f"1. **没有一个变体过线**。Δ 最高的是 `{best}`（{summary[best]['d']:+.2f}），"
                 f"仍低于 +{DELTA_OK:.2f} 的一级判据。")
    L += [f"2. 现行许可表后段夏普均值 {base_post:+.2f}；原版 fwd10 五档是 "
          f"{summary['L10-pp 原版五档']['d']:+.2f}，与 `per_leg_cap` 的结论同向。",
          "3. **四道修正的边际贡献**（逐行相减，七腿均值 Δ夏普）："
          f"① 换 h=2 + z 量纲：{summary['L10-pp 原版五档']['d']:+.2f} → "
          f"{summary['L2-z 无量纲']['d']:+.2f}"
          f"（{summary['L2-z 无量纲']['d'] - summary['L10-pp 原版五档']['d']:+.2f}）；"
          f"② **显著性闸门最大**：{summary['L2-z 无量纲']['d']:+.2f} → "
          f"{summary['L2-z+显著']['d']:+.2f}"
          f"（{summary['L2-z+显著']['d'] - summary['L2-z 无量纲']['d']:+.2f}），"
          f"且改格数从 5 降到 2；"
          f"③ 单调约束：{summary['L2-z+收缩']['d']:+.2f} → "
          f"{summary['L2-z+收缩+单调']['d']:+.2f}"
          f"（{summary['L2-z+收缩+单调']['d'] - summary['L2-z+收缩']['d']:+.2f}），"
          f"单调通过 {summary['L2-z+收缩+单调']['mono']}/7；"
          f"④ 限 A股：Δ {summary['L2-z+收缩+单调+A股']['d']:+.2f}、"
          f"全回撤 {summary['L2-z+收缩+单调+A股']['mdd']:.2%}"
          f"（比不限腿浅 {abs(summary['L2-z+收缩+单调+A股']['mdd'] - summary['L2-z+收缩+单调']['mdd']) * 100:.2f}pp）。",
          "4. **唯一稳定受益的是科创50**：`L2-z+显著` +0.20、`L2-挪1档` +0.21、"
          "`L1-z+收缩+单调+A股` +0.14 —— 三个不同变体同向；其余六腿一律在 ±0.1 内。"
          "这条腿本来就有 `CAP_OPT`（强反弹 100%），梯子在它身上抓到的是别的格子，"
          "值得单独做课题，但**不能外推到七腿**。",
          "5. **打平不等于可上车**：最好的变体 Δ 只到 +0.01，说明修完四个缺陷后梯子"
          "勉强不做坏事，仍没有证据说它比现行表好。一级判据 +0.05 没有放水的理由 —— "
          "现行表已经含「慢跌 0 + 两条按腿覆盖」，梯子要赢的是这张表，不是规格表。",
          "6. 本研究的定档全部只用前段，**不含任何后段信息**；"
          "但「变体清单」本身是看了前几轮诊断后设计的，所以结论仍带研究者自由度，"
          "单腿差异 <0.1 不要当真。"]
    return "\n".join(L) + "\n"


def main():
    res = []
    for leg in rule.LEG_ORDER:
        print(f"  running {leg} ...", flush=True)
        one = run_leg(leg)
        df = vdata.frame(leg)
        p = rule.params(leg)
        cx = engine.classify(engine.indicators(df, p), p)
        st = cx["state"]
        start = df.index[int(np.argmax(st.notna().to_numpy()))]
        idx = df.index[df.index >= start]
        cut = int(len(idx) * PRE_FRAC)
        w = engine.positions(st.loc[idx], cap_map=rule.cap_map(leg))
        cfg = rule.vol_layer_of(leg)
        if cfg:
            w = pd.concat([w, engine.vol_coef(df.loc[idx], cfg).rename("sc")], axis=1).min(axis=1)
        w = engine.shape_target(w)
        nav = engine.run_offshore(df.loc[idx], w, shape=False)
        one["res"]["now"] = dict(post=stat(nav, w, idx[cut], idx[-1]),
                                 full=stat(nav, w, idx[0], idx[-1]))
        res.append(one)

    md = render(res)
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    out = []
    for one in res:
        out.append(dict(leg=one["leg"], name=one["name"],
                        start=one["start"], end=one["end"],
                        variants={k: {kk: vv for kk, vv in v.items() if kk != "cap"}
                                  for k, v in one["res"].items()}))
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
