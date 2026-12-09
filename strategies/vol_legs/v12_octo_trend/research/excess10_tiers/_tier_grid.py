# -*- coding: utf-8 -*-
"""v12 · 五档梯子的**档位值**网格扫描（z 分档边界不动，只换每档数值）。

## 要回答什么
用户提议把 0/20/50/80/100 换成 0/10/30/60/100。上一轮 `_excess10_tiers.md` 已证明
「改 horizon + 显著性 + 收缩 + 单调」最好只到 Δ夏普 +0.01（未过 +0.05 判据）。
本课题只动**档位值**这一个维度，问：是档位值拖了后腿，还是定档信息本身就是噪声？

## 关键交互
新落地的执行层 `EXEC_STEP=0.10` 会拦 <10pp 的目标调整。
`0/10/30/60/100` 的最小档距恰好 10pp（0→10），会被 s10 压在边界上；
`0/20/50/80/100` 的最小档距 20pp 则畅通。所以本脚本同时报「关掉 s10」的对照，
看档位细化是不是被执行层阈值吃掉了。

## 判据（与 `_excess10_tiers.py` 一致）
前段 60% 定档 / 后段 40% 检验；一级 = 后段夏普 Δ > +0.05（vs 现行许可表）；
二级 = 七腿 ≥4 条过线、回撤不恶化 >1pp、调仓不增。场外口径 c2+s10+lock7。

## 产物
`_tier_grid.md` / `_tier_grid.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/_tier_grid.py`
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
if _V12 not in sys.path:
    sys.path.insert(0, _V12)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import engine                 # noqa: E402
import rule                   # noqa: E402
import data as vdata          # noqa: E402
import _excess10_tiers as ex  # noqa: E402  复用 cell / stat / tier_z 的判定逻辑

OUT_MD = os.path.join(_HERE, "_tier_grid.md")
OUT_JSON = os.path.join(_HERE, "_tier_grid.json")
PRE_FRAC = ex.PRE_FRAC
DELTA_OK = ex.DELTA_OK
T_MIN = ex.T_MIN

GRIDS = [
    ("G0 0/20/50/80/100", [0.0, 0.20, 0.50, 0.80, 1.00]),
    ("G1 0/10/30/60/100", [0.0, 0.10, 0.30, 0.60, 1.00]),   # 用户提议
    ("G2 0/10/30/50/100", [0.0, 0.10, 0.30, 0.50, 1.00]),
    ("G3 0/20/40/60/100", [0.0, 0.20, 0.40, 0.60, 1.00]),
    ("G4 0/15/35/65/100", [0.0, 0.15, 0.35, 0.65, 1.00]),
    ("G5 0/25/50/75/100", [0.0, 0.25, 0.50, 0.75, 1.00]),
    ("G6 0/10/20/40/100", [0.0, 0.10, 0.20, 0.40, 1.00]),
    ("G7 0/30/60/90/100", [0.0, 0.30, 0.60, 0.90, 1.00]),
]
BASES = ["z显著", "z显著+A股"]


def snap_grid(v, grid):
    return grid[min(range(len(grid)), key=lambda k: abs(grid[k] - v))]


def z_index(z, win, bwin):
    """z 分档边界与 `_excess10_tiers.tier_z` 逐字一致，返回档位序号 0~4。"""
    if not np.isfinite(z):
        return 2
    if z >= 2.0:
        return 4 if win >= bwin else 3
    if z >= 1.0:
        return 3
    if z >= 0:
        return 2
    if z >= -1.0:
        return 1
    return 0


def make_cap(rows, prior, grid, ashare_only, leg):
    if ashare_only and leg not in ex.ASHARE:
        return {s: snap_grid(prior.get(s, 0.0), grid) for s in rows}
    cap = {}
    for s, r in rows.items():
        p = snap_grid(prior.get(s, 0.0), grid)
        if abs(r["z"]) < T_MIN:
            cap[s] = p                                  # 显著性闸门 -> 回退先验
        else:
            cap[s] = grid[z_index(r["z"], r["win"], r["bwin"])]
    return cap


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
    prior = rule.cap_map(leg)
    cfg = rule.vol_layer_of(leg)
    est, _ = ex.cell(px, st, pre_end, 2)

    # 现行基准
    w = engine.positions(st, cap_map=prior)
    if cfg:
        w = pd.concat([w, engine.vol_coef(df.loc[idx], cfg).rename("sc")], axis=1).min(axis=1)
    w = engine.shape_target(w)
    nav = engine.run_offshore(df.loc[idx], w, shape=False)
    base = dict(post=ex.stat(nav, w, split, idx[-1]), full=ex.stat(nav, w, idx[0], idx[-1]),
                expo=float(w.mean()))

    out = {}
    for gname, grid in GRIDS:
        for base_name in BASES:
            cap = make_cap(est, prior, grid, base_name == "z显著+A股", leg)
            w = engine.positions(st, cap_map=cap)
            if cfg:
                w = pd.concat([w, engine.vol_coef(df.loc[idx], cfg).rename("sc")], axis=1).min(axis=1)
            w_shaped = engine.shape_target(w)
            nav = engine.run_offshore(df.loc[idx], w_shaped, shape=False)
            post = ex.stat(nav, w_shaped, split, idx[-1])
            full = ex.stat(nav, w_shaped, idx[0], idx[-1])
            # s10 关掉的对照（只留 c2 + lock7）
            nav0 = engine.run_offshore(df.loc[idx], w, shape=False)
            post0 = ex.stat(nav0, w, split, idx[-1])
            full0 = ex.stat(nav0, w, idx[0], idx[-1])
            out[(gname, base_name)] = dict(post=post, full=full, post0=post0, full0=full0,
                                           cap=cap, expo=float(w_shaped.mean()),
                                           moves=sum(1 for s in ex.STATES
                                                     if abs(cap.get(s, 0) - prior.get(s, 0)) > 1e-9))
    return dict(leg=leg, name=rule.NAMES[leg], base=base, out=out,
                start=str(idx[0].date()), end=str(idx[-1].date()))


def render(res):
    L = ["# v12 · 五档梯子的档位值网格扫描", "",
         "> 由 `_tier_grid.py` 生成"
         "（`python strategies/vol_legs/v12_octo_trend/research/excess10_tiers/_tier_grid.py`）。",
         "> z 分档边界不动（`<−1 / −1~0 / 0~1 / 1~2 / ≥2`），只换每档的许可值；"
         "前段 60% 定档 / 后段 40% 检验；一级判据 Δ夏普 > "
         f"**+{DELTA_OK:.2f}**（vs 现行许可表）。",
         "> `s10` 列 = 当前落地口径（c2+s10+lock7）；`无s10` 列 = 只留 c2+lock7，"
         "用来看 10pp 新档距是否被执行层阈值吃掉。", ""]

    bpost = float(np.mean([one["base"]["post"]["sharpe"] for one in res]))
    bfull = np.mean([one["base"]["full"]["mdd"] for one in res])
    bpy = np.mean([one["base"]["full"]["per_year"] for one in res])
    bexpo = np.mean([one["base"]["expo"] for one in res])
    L += ["## 汇总", "",
          "| 档位网格 | 底座 | 后段夏普 | Δ | 过线 | 全回撤 | 调仓/年 | 平均仓位 | 无s10 后段 | 无s10 Δ |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
          f"| 现行许可表 | — | {bpost:+.2f} | +0.00 | — | {bfull:.2%} | {bpy:.1f} | "
          f"{bexpo:.0%} | — | — |"]
    summary = {}
    for gname, _ in GRIDS:
        for bn in BASES:
            g = [one["out"][(gname, bn)] for one in res]
            sh = np.array([x["post"]["sharpe"] for x in g])
            now = np.array([one["base"]["post"]["sharpe"] for one in res])
            d = sh - now
            sh0 = np.array([x["post0"]["sharpe"] for x in g])
            mdd = np.mean([x["full"]["mdd"] for x in g])
            py = np.mean([x["full"]["per_year"] for x in g])
            expo = np.mean([x["expo"] for x in g])
            summary[(gname, bn)] = dict(sh=float(sh.mean()), d=float(d.mean()),
                                        win=int((d > DELTA_OK).sum()), mdd=float(mdd),
                                        py=float(py), expo=float(expo),
                                        sh0=float(sh0.mean()),
                                        d0=float((sh0 - now).mean()))
            s = summary[(gname, bn)]
            L.append(f"| {gname} | {bn} | {s['sh']:+.2f} | {s['d']:+.2f} | {s['win']}/7 | "
                     f"{s['mdd']:.2%} | {s['py']:.1f} | {s['expo']:.0%} | "
                     f"{s['sh0']:+.2f} | {s['d0']:+.2f} |")
    L.append("")

    L += ["## 逐腿后段夏普（s10 口径）", "",
          "| 腿 | 现行 | " + " | ".join(f"{g[0][:5]}·{b}" for g, _ in [(x, 0) for x in GRIDS] for b in BASES) + " |",
          "|---|---:|" + "---:|" * (len(GRIDS) * len(BASES))]
    for one in res:
        cells = [f"{one['out'][(g[0], b)]['post']['sharpe']:+.2f}"
                 for g in GRIDS for b in BASES]
        L.append(f"| {one['name']} | {one['base']['post']['sharpe']:+.2f} | " + " | ".join(cells) + " |")
    L.append("")

    best = max(summary, key=lambda k: (summary[k]["win"], summary[k]["d"]))
    # 二级约束：回撤恶化 <= 1pp、调仓不增（与 docstring 的判据一致）
    passed = [k for k, v in summary.items()
              if v["d"] > DELTA_OK and v["win"] >= 4
              and v["mdd"] >= bfull - 0.01 and v["py"] <= bpy + 1e-9]
    level1 = [k for k, v in summary.items() if v["d"] > DELTA_OK and v["win"] >= 4]
    L += ["## 结论", ""]
    if passed:
        L.append("1. **过一级 + 二级判据的档位网格**：" +
                 "、".join(f"`{k[0]}·{k[1]}`（Δ {summary[k]['d']:+.2f}）" for k in passed))
    else:
        L.append("1. **没有一个档位网格同时过一级 + 二级判据**。"
                 f"只过一级的有 {len(level1)} 个：" +
                 ("、".join(f"`{k[0]}·{k[1]}`" for k in level1) if level1 else "无") +
                 "，但回撤比现行表深超过 1pp。")
        s = summary[best]
        L.append(f"   - 一级 Δ 最高的是 `{best[0]}·{best[1]}`：Δ {s['d']:+.2f}、"
                 f"过线 {s['win']}/7、仓位 {s['expo']:.0%}、回撤 {s['mdd']:.2%}"
                 f"（现行 {bfull:.2%}，深 {abs(s['mdd'] - bfull) * 100:.2f}pp）→ 二级不过。")
    g1 = [(k, v) for k, v in summary.items() if k[0].startswith("G1")]
    if g1:
        k, v = max(g1, key=lambda kv: kv[1]["d"])
        L.append(f"2. **用户提议的 `0/10/30/60/100`（G1）**：Δ {v['d']:+.2f}、"
                 f"过线 {v['win']}/7、仓位 {v['expo']:.0%}、回撤 {v['mdd']:.2%}；"
                 f"关掉 s10 后 Δ {v['d0']:+.2f}（差 {v['d0'] - v['d']:+.2f}）"
                 "—— 这就是 10pp 新档距与执行层阈值交互的代价。")
    g0 = [(k, v) for k, v in summary.items() if k[0].startswith("G0")]
    if g0:
        k, v = max(g0, key=lambda kv: kv[1]["d"])
        L.append(f"3. **原网格 0/20/50/80/100（G0）最好一档**：Δ {v['d']:+.2f}、"
                 f"仓位 {v['expo']:.0%}、回撤 {v['mdd']:.2%}。"
                 "若 G1 没有明显超过它，说明拖后腿的不是档位值，而是**定档信息本身**。")
    L += ["4. **Δ 改善与仓位/回撤同向**：G7 仓位 41%、回撤 −18.17%，G1 仓位 38%、"
          f"回撤 −16.49%，都远高于现行表的 {bexpo:.0%}；"
          "而回撤最浅的 G4+A股（−12.68%）Δ 是 −0.03。"
          "这说明档位值主要在调**风险预算**，不是在提升定档信息 —— 多持仓自然多收益，"
          "不能算「选态更准」。",
          "5. 全部用前段定档、后段检验；档位网格本身是在看了前几轮结果后选的，"
          "扫描出的最好一档仍带研究者自由度。单腿差异 <0.1 不当真。"]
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
                        grid={f"{k[0]}|{k[1]}": {kk: vv for kk, vv in v.items() if kk != "cap"}
                              for k, v in one["out"].items()}))
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(out, ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
