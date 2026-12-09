# -*- coding: utf-8 -*-
"""v12 · 四旋钮按腿许可微调的效果验证（前段定方向 / 多切点检验）。

## 要回答什么
把「七腿共用一张 `CAP`」改成「每腿按四组配对的先后验差，各自挪一档」：
`急涨−慢涨` / `弱回调−强回调` / `强反弹−弱反弹` / `急跌−慢跌`。
`+` = 前态更好 → 把差拉大；`−` = 后态更好 → 把差缩小。
一次只动一格、只动五档 `0/20/50/80/100` 的**相邻一档**，另一格保持基线不动。

## 口径（先定死，不事后挑）
- 估计只用**前段**（切点 50/60/70/80% 四种），`fwd10` 不越段界；HAC 标准误按
  `lag = H−1 = 9` 修正重叠窗口，`z_diff = (μ_a−μ_b)/sqrt(s2_a/n_a + s2_b/n_b)`。
- 每格前段样本 ≥30；`|z_diff| < T` 的旋钮不动（T = 0 / 1.0 / 1.5 / 2.0 四档做敏感性）。
- 另一变体「T≥1.0·仅A股」只放行 a500 / hs300（§3.4.9 配对四组全正的两条腿）。
- 一级：后段夏普 Δ > +0.05，且该腿 ≥3/4 切点同向；
  二级：回撤不恶化 >1pp、调仓/年不增；
  三级：与**同曝光恒持**对照，改善须来自「选态更准」而非「整体少拿」。
- 净值用当前落地场外口径 c2+s10+lock7（`shape_target` + `run_offshore(shape=False)`），
  与 `research/excess10_tiers` 同口径。
- 另在切点 60% / T≥1.0 下做**单旋钮归因**（每次只放一个旋钮），看是哪一格在起作用。

## 产物
`_per_leg_knob.md` / `_per_leg_knob.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/per_leg_knob/_per_leg_knob.py`
**只写研究产物，不改 `rule.CAP` / `rule.CAP_OPT` / 任何每日流程。**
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

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/per_leg_knob
_RES = os.path.dirname(_HERE)                               # v12/research
_V12 = os.path.dirname(_RES)                                # v12_octo_trend
_TIERS = os.path.join(_RES, "excess10_tiers")               # 复用 nw_t / GRID / stat / cell
for _p in (_V12, _TIERS, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine                 # noqa: E402
import rule                   # noqa: E402
import data as vdata          # noqa: E402
import _excess10_tiers as ex  # noqa: E402

OUT_MD = os.path.join(_HERE, "_per_leg_knob.md")
OUT_JSON = os.path.join(_HERE, "_per_leg_knob.json")

H = 10
CUTS = [0.50, 0.60, 0.70, 0.80]
KNOBS = [("急涨", "慢涨"), ("弱回调", "强回调"), ("强反弹", "弱反弹"), ("急跌", "慢跌")]
GRID = ex.GRID
MIN_N = 30
DELTA_OK = 0.05
ASHARE = {"a500", "hs300"}
# (标签, |z_diff| 门槛, 是否只放行 A股两腿)
VARIANTS = [
    ("K0 只看方向", 0.0, False),
    ("K1 T≥1.0", 1.0, False),
    ("K2 T≥1.5", 1.5, False),
    ("K3 T≥2.0", 2.0, False),
    ("K4 T≥1.0·仅A股", 1.0, True),
]
PRIMARY = "K1 T≥1.0"


# ------------------------------------------------------------------ 统计
def nw_var(x, lag):
    """Newey-West 长跑方差（不除以 n），与 `_excess10_tiers.nw_t` 同口径。"""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan
    d = x - float(x.mean())
    s = float((d * d).mean())
    for l in range(1, lag + 1):
        w = 1.0 - l / (lag + 1.0)
        s += 2.0 * w * float((d[l:] * d[:-l]).mean())
    return max(s, 0.0)


def pair_z(px, st, upto, a, b):
    """两个互斥状态样本均值差的 HAC z（fwd10 不越段界，样本各 ≥30）。"""
    fwd = px.shift(-H) / px - 1.0
    last_ok = px.index[-(H + 1)] if len(px) > H else px.index[0]
    m = st.notna() & fwd.notna() & (px.index <= upto) & (px.index <= last_ok)
    va = fwd[m & (st == a)].to_numpy(dtype=float)
    vb = fwd[m & (st == b)].to_numpy(dtype=float)
    if len(va) < MIN_N or len(vb) < MIN_N:
        return np.nan
    se = np.sqrt(nw_var(va, H - 1) / len(va) + nw_var(vb, H - 1) / len(vb))
    return float((va.mean() - vb.mean()) / se) if se > 0 else np.nan


def rung(v):
    return min(range(len(GRID)), key=lambda k: abs(GRID[k] - float(v)))


def apply_knob(cap, a, b, sign):
    """一次只动一格、相邻一档：拉大差先压后态，缩小差先压前态；顶到边再动另一格。"""
    out = dict(cap)
    if sign > 0:                       # a 更好 -> 压 b，压不动再抬 a
        first, second, d1, d2 = b, a, -1, 1
    else:                              # b 更好 -> 压 a，压不动再抬 b
        first, second, d1, d2 = a, b, -1, 1
    for key, d in ((first, d1), (second, d2)):
        j = rung(out.get(key, 0.0))
        k = j + d
        if 0 <= k < len(GRID):
            before, after = GRID[j], GRID[k]
            out[key] = after
            return out, f"{key} {before:.0%}→{after:.0%}"
    return out, None


def make_cap(prior, rows, zs, t_min, ashare_only, leg):
    cap = dict(prior)
    moves = []
    if ashare_only and leg not in ASHARE:
        return cap, moves
    for a, b in KNOBS:
        if a not in rows or b not in rows:
            continue
        z = zs[(a, b)]
        if not np.isfinite(z) or abs(z) < t_min:
            continue
        sign = 1 if z > 0 else -1
        cap, txt = apply_knob(cap, a, b, sign)
        if txt:
            moves.append(f"{a}-{b} {'+' if sign > 0 else '-'} {txt}")
    return cap, moves


def nav_of(sub, st, cap, cfg):
    w = engine.positions(st, cap_map=cap)
    if cfg:
        w = pd.concat([w, engine.vol_coef(sub, cfg).rename("sc")], axis=1).min(axis=1)
    w = engine.shape_target(w)
    return engine.run_offshore(sub, w, shape=False), w


def diff(a, b):
    return float(a - b) if np.isfinite(a) and np.isfinite(b) else np.nan


# ------------------------------------------------------------------ 单腿
def run_leg(leg):
    df = vdata.frame(leg)
    p = rule.params(leg)
    cx = engine.classify(engine.indicators(df, p), p)
    st_all = cx["state"]
    first = st_all.notna()
    if not first.any():
        return None
    idx = df.index[int(np.argmax(first.to_numpy())):]
    sub = df.loc[idx]
    px, st = sub["close"], st_all.loc[idx]
    prior = rule.cap_map(leg)
    cfg = rule.vol_layer_of(leg)

    nav_b, w_b = nav_of(sub, st, prior, cfg)      # 基线全段只算一次
    cuts = {}
    for cut in CUTS:
        k = int(len(idx) * cut)
        pre_end, split = idx[k - 1], idx[k]
        rows, _ = ex.cell(px, st, pre_end, H)
        zs = {(a, b): pair_z(px, st, pre_end, a, b) for a, b in KNOBS}
        bpost = ex.stat(nav_b, w_b, split, idx[-1])
        bfull = ex.stat(nav_b, w_b, idx[0], idx[-1])
        variants = {}
        for label, t_min, ash in VARIANTS:
            cap, moves = make_cap(prior, rows, zs, t_min, ash, leg)
            nav, w = nav_of(sub, st, cap, cfg)
            post = ex.stat(nav, w, split, idx[-1])
            full = ex.stat(nav, w, idx[0], idx[-1])
            expo = float(w.loc[w.index >= split].mean())
            wc = engine.shape_target(pd.Series(expo, index=idx))
            navc = engine.run_offshore(sub, wc, shape=False)
            cpost = ex.stat(navc, wc, split, idx[-1])
            variants[label] = dict(
                post=post, full=full, base_post=bpost, base_full=bfull,
                d_sh=diff(post["sharpe"], bpost["sharpe"]),
                d_mdd=diff(full["mdd"], bfull["mdd"]),
                d_py=diff(full["per_year"], bfull["per_year"]),
                d_sel=diff(post["sharpe"], cpost["sharpe"]),
                expo=expo, c_sh=cpost["sharpe"], moves=moves,
                cap={s: float(cap.get(s, 0.0)) for s in rule.STATE_ORDER},
                n_move=len(moves))

        # 单旋钮归因（诊断）：每个切点都算，每次只放一个旋钮
        attr = []
        for a, b in KNOBS:
            z = zs[(a, b)]
            ok = (a in rows and b in rows and np.isfinite(z) and abs(z) >= 1.0)
            rec = dict(pair=f"{a}-{b}", z=float(z) if np.isfinite(z) else None,
                       d_ex=float(rows[a]["ex"] - rows[b]["ex"]) if (a in rows and b in rows) else None,
                       approved=bool(ok), move=None, d_sh=None)
            if ok:
                cap1, txt = apply_knob(dict(prior), a, b, 1 if z > 0 else -1)
                nav1, w1 = nav_of(sub, st, cap1, cfg)
                rec["move"] = txt
                rec["d_sh"] = diff(ex.stat(nav1, w1, split, idx[-1])["sharpe"], bpost["sharpe"])
            attr.append(rec)
        cuts[f"{cut:.0%}"] = dict(split=str(split.date()), pre_end=str(pre_end.date()),
                                  rows={s: {"ex": float(v["ex"]), "z": float(v["z"]),
                                            "n": int(v["n"])} for s, v in rows.items()},
                                  zs={f"{a}-{b}": float(zs[(a, b)]) if np.isfinite(zs[(a, b)]) else None
                                      for a, b in KNOBS},
                                  variants=variants, attr=attr)
    return dict(leg=leg, name=rule.NAMES[leg], start=str(idx[0].date()), end=str(idx[-1].date()),
                base_cap={s: float(prior[s]) for s in rule.STATE_ORDER}, cuts=cuts)


# ------------------------------------------------------------------ 输出
def fmt(v, n=2, sign=True):
    if v is None or not np.isfinite(v):
        return "nan"
    return f"{v:+.{n}f}" if sign else f"{v:.{n}f}"


def render(res):
    L = ["# v12 · 四旋钮按腿许可微调（效果验证）", "",
         "> 由 `_per_leg_knob.py` 生成（`python strategies/vol_legs/v12_octo_trend/"
         "research/per_leg_knob/_per_leg_knob.py`）。",
         "> 改动：每个旋钮 = 一组配对的许可差（`急涨−慢涨`/`弱回调−强回调`/"
         "`强反弹−弱反弹`/`急跌−慢跌`）。`+` 拉大差、`−` 缩小差；**一次只动一格、"
         "相邻一档**（五档 0/20/50/80/100），另一格保持基线。",
         "> 估计只用前段，`fwd10` 不越段界，HAC `lag=9` 修正重叠；样本 <30 或 "
         "`|z_diff| < T` 的旋钮不动。切点 50/60/70/80%，"
         "一级 Δ夏普 > **+0.05** 且该腿 ≥3/4 切点同向，二级回撤/调仓不恶化，"
         "三级同曝光恒持对照。场外 c2+s10+lock7。",
         "> **只写研究产物，`rule.CAP` / `rule.CAP_OPT` 一分没动。**", ""]

    # 1. 汇总（方案 × 切点）
    L += ["## 1. 汇总：方案 × 切点（七腿均值）", "",
          "| 方案 | 切点 | 现行后段 | 微调后段 | Δ夏普 | Δ>0.05 | Δ回撤 | Δ调仓/年 | 改格中位 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summary = {}
    for lab, _, _ in VARIANTS:
        for cut in CUTS:
            c = f"{cut:.0%}"
            g = [one["cuts"][c]["variants"][lab] for one in res]
            ds = np.array([x["d_sh"] for x in g], dtype=float)
            ds = ds[np.isfinite(ds)]
            now = np.nanmean([x["base_post"]["sharpe"] for x in g])
            got = np.nanmean([x["post"]["sharpe"] for x in g])
            rec = dict(now=float(now), got=float(got), d=float(np.nanmean(ds)),
                       win=int((ds > DELTA_OK).sum()),
                       mdd=float(np.nanmean([x["d_mdd"] for x in g])),
                       py=float(np.nanmean([x["d_py"] for x in g])),
                       moves=float(np.nanmedian([x["n_move"] for x in g])))
            summary[(lab, c)] = rec
            L.append(f"| {lab} | {c} | {rec['now']:+.2f} | {rec['got']:+.2f} | "
                     f"{rec['d']:+.2f} | {rec['win']}/7 | {rec['mdd']:+.2%} | "
                     f"{rec['py']:+.1f} | {rec['moves']:.0f} |")
    L.append("")

    # 2. 逐腿（主方案、60% 切点）
    L += ["## 2. 逐腿明细（主方案 `K1 T≥1.0`，切点 60%）", "",
          "| 腿 | 现行后段 | 微调后段 | Δ夏普 | 同曝光恒持 | 选态差(Δ−恒持) | Δ回撤 | Δ调仓/年 | 放的旋钮 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    detail = {}
    for one in res:
        v = one["cuts"]["60%"]["variants"][PRIMARY]
        detail[one["leg"]] = v
        L.append(f"| {one['name']} | {v['base_post']['sharpe']:+.2f} | "
                 f"{v['post']['sharpe']:+.2f} | {fmt(v['d_sh'])} | {fmt(v['c_sh'])} | "
                 f"{fmt(v['d_sel'])} | {fmt(v['d_mdd'] * 100, 2)}pp | "
                 f"{fmt(v['d_py'], 1)} | {'；'.join(v['moves']) if v['moves'] else '—'} |")
    L.append("")

    # 3. 切点稳定性（主方案）
    L += ["## 3. 逐腿 × 切点稳定性（主方案 Δ夏普）", "",
          "| 腿 | 50% | 60% | 70% | 80% | ≥3切点过 +0.05 |",
          "|---|---:|---:|---:|---:|---|"]
    stable = {}
    for one in res:
        ds = [one["cuts"][f"{cut:.0%}"]["variants"][PRIMARY]["d_sh"] for cut in CUTS]
        n_ok = sum(1 for d in ds if np.isfinite(d) and d > DELTA_OK)
        stable[one["leg"]] = n_ok
        L.append(f"| {one['name']} | " + " | ".join(fmt(d) for d in ds) +
                 f" | {n_ok}/4 |")
    L.append("")

    # 4. 单旋钮归因
    L += ["## 4. 单旋钮归因（切点 60% / T≥1.0，每次只放一个旋钮）", "",
          "| 腿 | 旋钮 | 超额差(pp) | z_diff | 放行 | 改格 | 单独 Δ夏普 |",
          "|---|---|---:|---:|---|---|---:|"]
    attr_rows = []
    for one in res:
        for a in one["cuts"]["60%"]["attr"]:
            attr_rows.append((one["leg"], a))
            L.append(f"| {one['name']} | {a['pair']} | {fmt(a['d_ex'])} | {fmt(a['z'])} | "
                     f"{'是' if a['approved'] else '否'} | {a['move'] or '—'} | "
                     f"{fmt(a['d_sh']) if a['approved'] else '—'} |")
    L.append("")

    # 5. 单旋钮跨切点稳定性（事后拆分，诊断用）
    L += ["## 5. 单旋钮跨切点稳定性（**事后拆分，仅供诊断**）", "",
          "| 腿 | 旋钮 | 放行切点 | 50% | 60% | 70% | 80% |",
          "|---|---|---:|---:|---:|---:|---:|"]
    knob_stab = []
    for one in res:
        for i, (a, b) in enumerate(KNOBS):
            recs = [one["cuts"][f"{cut:.0%}"]["attr"][i] for cut in CUTS]
            n_app = sum(1 for r in recs if r["approved"])
            knob_stab.append((one["leg"], a, b, n_app, recs))
            L.append(f"| {one['name']} | {a}-{b} | {n_app}/4 | " +
                     " | ".join(fmt(r["d_sh"]) if r["approved"] else "—" for r in recs) + " |")
    L.append("")

    # 6. 判定
    any_pass = []
    for lab, _, _ in VARIANTS:
        for cut in CUTS:
            r = summary[(lab, f"{cut:.0%}")]
            if r["d"] > DELTA_OK and r["win"] >= 4 and r["mdd"] >= -0.01 and r["py"] <= 1e-9:
                any_pass.append((lab, f"{cut:.0%}"))
    n_stable = sum(1 for v in stable.values() if v >= 3)
    approved_plus = sum(1 for _, a in attr_rows if a["approved"] and a["z"] > 0)
    approved_minus = sum(1 for _, a in attr_rows if a["approved"] and a["z"] < 0)
    plus_ds = [a["d_sh"] for _, a in attr_rows if a["approved"] and a["z"] > 0 and np.isfinite(a["d_sh"])]
    minus_ds = [a["d_sh"] for _, a in attr_rows if a["approved"] and a["z"] < 0 and np.isfinite(a["d_sh"])]
    best = max(summary.items(), key=lambda kv: kv[1]["d"])
    L += ["## 结论", ""]
    L.append(f"1. **同时过一级 + 二级判据的「方案 × 切点」：{len(any_pass)} 个**"
             + (f"（{', '.join(f'{a}@{b}' for a, b in any_pass)}）。" if any_pass else "。")
             + f" Δ 最高的是 `{best[0][0]}@{best[0][1]}`（{best[1]['d']:+.2f}、"
               f"过线 {best[1]['win']}/7），主方案 `K1@60%` 的 Δ 是 "
               f"{summary[(PRIMARY, '60%')]['d']:+.2f}。")
    L.append(f"2. 按「单腿 ≥3/4 切点过 +0.05」的更严门槛：**{n_stable}/7 条腿**通过"
             + (f"（{', '.join(rule.NAMES[k] for k, v in stable.items() if v >= 3)}）。"
                if n_stable else "。"))
    robust = [(rule.NAMES[k], a, b, n, rs) for k, a, b, n, rs in knob_stab if n >= 3]
    L.append("3. **跨切点 ≥3/4 放行的旋钮（事后拆分，仅供诊断）**："
             + ("；".join(f"{nm} {a}-{b}({n}/4, Δ "
                         + "/".join(fmt(r["d_sh"]) if r["approved"] else "—" for r in rs) + ")"
                         for nm, a, b, n, rs in robust) if robust else "无")
             + "。这是从组合里事后拆出来的，不构成独立验证。")
    L.append(f"4. 60% 切点上放行的旋钮：方向 `+`（前态更好）{approved_plus} 个、"
             f"方向 `−`（后态更好）{approved_minus} 个；单独 Δ夏普均值分别是 "
             f"{np.mean(plus_ds) if plus_ds else float('nan'):+.2f} / "
             f"{np.mean(minus_ds) if minus_ds else float('nan'):+.2f}"
             " —— 两个方向是否对称，是这版改动会不会重蹈「按全样本重排 56 格」覆辙的关键。")
    L.append("5. **阈值敏感性**：K0(无显著闸门) → K1(T≥1) → K2(T≥1.5) → K3(T≥2) "
             "的 60% 切点 Δ 分别是 "
             + " / ".join(fmt(summary[(lab, '60%')]["d"]) for lab, _, _ in VARIANTS[:4])
             + "；若 Δ 随门槛上升而翻转符号，说明原来的收益来自不够显著的格子。")
    L.append("6. **同曝光恒持**用于分离「选态更准」与「整体少拿」：第 2 表的 `选态差` "
             "若接近 0，Δ夏普主要来自仓位降低，不能算八态判定更准。")
    L.append("7. 全部定档只用前段信息，且没有引入后段样本；但旋钮组合与切点集合是在看过"
             "前几轮诊断后设计的，仍带研究者自由度。单腿 Δ 绝对值 <0.1 不要当真。")
    L.append("8. **落地状态：无。** 本研究不改任何生效参数；要上车需逐格走用户确认，"
             "并在 `rule.py::CHANGELOG` 写清证据与日期。")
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
        one = run_leg(leg)
        if one:
            res.append(one)
    md = render(res)
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(clean(res), ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
