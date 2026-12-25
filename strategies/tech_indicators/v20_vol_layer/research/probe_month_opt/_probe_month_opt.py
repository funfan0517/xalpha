# -*- coding: utf-8 -*-
"""V20：月末定仓版还能不能进一步优化（单旋钮消融探针）。

基准 = 现行 `vol_layer.build(leg, TRIGGER="month")`（月末最后交易日收盘定仓、次一交易日收盘成交、
`TV_BY_LEG` 40 只覆盖、ER(20) 0.40/0.30 滞回、vol20、无调仓带、回测费率 = 场外 7 日内 1.5% 其余 0）。

候选（每次只改一个旋钮，其余与基准相同）：
- 月度调仓带：`band5` / `band10` —— 月末目标与现仓差 < 5pp / 10pp 则不动
- 信号平滑：`smooth5` / `smooth10` —— 月末用最近 5 / 10 个交易日 `raw_scale` 均值定仓
- 波动窗口：`vol40` / `vol60` / `vol120` —— 把 vol20 换成更长窗口
- 调仓节奏：`halfmonth`（每月 15 日附近 + 月末各定仓一次，约 24 次/年）
- 决策日偏移：`early1` / `early2`（提前 1 / 2 个交易日定仓）
- TV 整体缩放：`tv075` / `tv125`（`TV_BY_LEG` 两档同时 ×0.75 / ×1.25）
- 补充批：`floor5` / `floor10`（月末目标下限 5% / 10%）、`er35_25` / `er45_35`
  （ER 阈值放宽 / 收紧）、`ewma20`（vol 用 EWMA 半衰期 20 日）

判定：AGENTS.md §11（预热 300 根，后分 30% / 30% / 40% 三段；路径 A 常规增强 / 路径 B 回撤改善，
均要求平均仓位暴露 ≥20%）。逐腿对基准判定，并汇总全池：平均夏普差、胜率、通过腿数。
只做研究，不改 `vol_layer.py` / 任何策略产物。产物：`_probe_month_opt.md`。
用法：python strategies/tech_indicators/v20_vol_layer/research/probe_month_opt/_probe_month_opt.py
"""
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V20 = os.path.dirname(_RES)
sys.path.insert(0, _V20)

import vol_layer as vl  # noqa: E402

OUT = os.path.join(_HERE, "_probe_month_opt.md")
W = 300
SEG_FRAC = (0.30, 0.30, 0.40)
GAIN_MIN, MDD_TOL, MIN_EXPOSURE = 0.10, 0.02, 0.20
LEGS = list(vl.POOL)

CANDIDATES = [
    ("base", "基准：现行月末定仓", "base"),
    ("band5", "月末调仓带 5pp（|Δ目标|<5pp 不动）", "band", 0.05),
    ("band10", "月末调仓带 10pp", "band", 0.10),
    ("smooth5", "月末目标 = 近 5 日 raw_scale 均值", "smooth", 5),
    ("smooth10", "月末目标 = 近 10 日 raw_scale 均值", "smooth", 10),
    ("vol40", "波动窗口 vol40", "vol", 40),
    ("vol60", "波动窗口 vol60", "vol", 60),
    ("vol120", "波动窗口 vol120", "vol", 120),
    ("halfmonth", "半月定仓（15 日 + 月末）", "halfmonth"),
    ("early1", "提前 1 个交易日定仓", "offset", 1),
    ("early2", "提前 2 个交易日定仓", "offset", 2),
    ("tv075", "两档 TV ×0.75", "tvmul", 0.75),
    ("tv125", "两档 TV ×1.25", "tvmul", 1.25),
    ("floor5", "月末目标下限 5%（不空仓）", "floor", 0.05),
    ("floor10", "月末目标下限 10%", "floor", 0.10),
    ("er35_25", "ER 阈值放宽到 0.35 / 0.25", "er", 0.35, 0.25),
    ("er45_35", "ER 阈值收紧到 0.45 / 0.35", "er", 0.45, 0.35),
    ("ewma20", "vol 用 EWMA(半衰期 20 日)", "ewma", 20),
]


def raw_scale(ctx, vol_win=20, tv_mul=1.0, tv_s=None, vol_s=None):
    """信号日历上的日频目标仓位；与 `vol_layer.raw_scale` 同构，可换 vol 窗口 / TV 缩放。"""
    idx = ctx["sig"].index
    if vol_s is None:
        vol_s = (ctx["sig"].pct_change().rolling(vol_win, min_periods=vol_win)
                 .std(ddof=1) * np.sqrt(252.0))
    v = vol_s.reindex(idx)
    tv = (tv_s if tv_s is not None else ctx["tv"] * float(tv_mul)).reindex(idx)
    s = (tv / v).replace([np.inf, -np.inf], np.nan).clip(upper=1.0).fillna(1.0)
    return s.clip(lower=0.0, upper=1.0)


def half_month_ends(idx):
    """每月 15 日（或之前最近交易日）+ 月末最后一个交易日。"""
    idx = pd.DatetimeIndex(idx)
    out = []
    for _ym, grp in pd.Series(idx, index=idx).groupby([idx.year, idx.month]):
        out.append(grp.index[-1])
        d15 = grp[grp.index <= pd.Timestamp(year=grp.index[0].year,
                                            month=grp.index[0].month, day=15)]
        if len(d15):
            out.append(d15.index[-1])
    return sorted(set(out))


def offset_dates(idx, k):
    me = vl.month_ends(idx)
    pos = idx.get_indexer(me)
    pos = np.clip(pos - int(k), 0, len(idx) - 1)
    return list(idx[np.unique(pos)])


def state_of_targets(px_idx, dates, targets):
    """与 `vol_layer.state_series` 同构：决策日的次一根净值日成交。"""
    px_idx = pd.DatetimeIndex(px_idx)
    vals = {}
    for d, t in zip(dates, targets):
        if d < px_idx[0]:
            continue
        pos = int(px_idx.searchsorted(d, side="right"))
        if pos < len(px_idx):
            vals[px_idx[pos]] = float(t)
    s = pd.Series(vals, dtype="float64").sort_index().reindex(px_idx).ffill()
    return s.fillna(1.0)


def build_candidate(ctx, spec):
    kind = spec[2]
    idx = ctx["sig"].index
    if kind == "base":
        sc = raw_scale(ctx)
        return vl.month_ends(idx), [sc.loc[d] for d in vl.month_ends(idx)]
    if kind == "band":
        sc, band = raw_scale(ctx), float(spec[3])
        dates = vl.month_ends(idx)
        cur, tg = None, []
        for d in dates:
            v = float(sc.loc[d])
            if cur is None or abs(v - cur) >= band - 1e-12:
                cur = v
            tg.append(cur)
        return dates, tg
    if kind == "smooth":
        sc, n = raw_scale(ctx), int(spec[3])
        dates = vl.month_ends(idx)
        return dates, [float(sc.loc[:d].iloc[-n:].mean()) for d in dates]
    if kind == "vol":
        sc = raw_scale(ctx, vol_win=int(spec[3]))
        dates = vl.month_ends(idx)
        return dates, [sc.loc[d] for d in dates]
    if kind == "halfmonth":
        sc, dates = raw_scale(ctx), half_month_ends(idx)
        return dates, [sc.loc[d] for d in dates]
    if kind == "offset":
        dates = offset_dates(idx, int(spec[3]))
        sc = raw_scale(ctx)
        return dates, [sc.loc[d] for d in dates]
    if kind == "tvmul":
        sc = raw_scale(ctx, tv_mul=float(spec[3]))
        dates = vl.month_ends(idx)
        return dates, [sc.loc[d] for d in dates]
    if kind == "floor":
        fl, sc = float(spec[3]), raw_scale(ctx)
        dates = vl.month_ends(idx)
        return dates, [float(sc.loc[d]) if float(sc.loc[d]) >= fl else fl for d in dates]
    if kind == "er":
        hi, lo = float(spec[3]), float(spec[4])
        fast = vl.er_state(ctx["er"], hi, lo).reindex(idx).fillna(False).astype(bool)
        tv2 = pd.Series(np.where(fast, ctx["hi"], ctx["lo"]), index=idx)
        sc = raw_scale(ctx, tv_s=tv2)
        dates = vl.month_ends(idx)
        return dates, [sc.loc[d] for d in dates]
    if kind == "ewma":
        hl = int(spec[3])
        vol_s = (ctx["sig"].pct_change().ewm(halflife=hl, min_periods=20).std()
                 * np.sqrt(252.0))
        sc = raw_scale(ctx, vol_s=vol_s)
        dates = vl.month_ends(idx)
        return dates, [sc.loc[d] for d in dates]
    raise ValueError(spec)


def perf(nav):
    m = vl.perf(nav)
    return dict(sharpe=float(m["sharpe"]) if np.isfinite(m["sharpe"]) else -9.0,
                ann=float(m["ann"]), mdd=float(m["mdd"]))


def metrics(nav, st):
    n = len(nav)
    post = n - W
    a = W + int(post * SEG_FRAC[0])
    b = W + int(post * (SEG_FRAC[0] + SEG_FRAC[1]))
    f = perf(nav.iloc[W:])
    segs = [perf(nav.iloc[W:a]), perf(nav.iloc[a:b]), perf(nav.iloc[b:n])]
    return dict(
        full_sh=f["sharpe"], full_ann=f["ann"], full_mdd=f["mdd"],
        sh1=segs[0]["sharpe"], sh2=segs[1]["sharpe"], sh3=segs[2]["sharpe"],
        avg_pos=float(st.iloc[W:].mean()),
        n_tr=int((st.diff().abs() > 1e-12).iloc[W:].sum()),
    )


def judge(m, b):
    g1, g2, g3 = m["sh1"] - b["sh1"], m["sh2"] - b["sh2"], m["sh3"] - b["sh3"]
    gfull = m["full_sh"] - b["full_sh"]
    mdd_ok = m["full_mdd"] >= b["full_mdd"] - MDD_TOL
    exp_ok = m["avg_pos"] >= MIN_EXPOSURE - 1e-9
    ok_a = (g1 > 0) and (g2 > 0) and (g3 > 0) and (gfull > GAIN_MIN) and mdd_ok and exp_ok
    ok_b = ((g1 > -0.1) and (g2 > -0.1) and (g3 > -0.1)
            and (gfull > -0.1) and (m["full_mdd"] - b["full_mdd"] > 0.05) and exp_ok)
    path = "A+B" if (ok_a and ok_b) else ("A" if ok_a else ("B" if ok_b else ""))
    return dict(g1=g1, g2=g2, g3=g3, gfull=gfull,
                mdd_diff=m["full_mdd"] - b["full_mdd"],
                ok=bool(path), path=path)


def load_ctx(leg):
    p = vl.params()
    nav = vl.load_nav(leg)
    sig = vl.signal_of(leg)
    fast = vl.state_of(leg, p).reindex(sig.index).fillna(False).astype(bool)
    hi, lo = vl.tv_pair(leg, p)
    tv = pd.Series(np.where(fast, hi, lo), index=sig.index)
    er = vl.efficiency_ratio(sig, vl.ER_N)
    return dict(leg=leg, nav=nav, sig=sig, tv=tv, hi=hi, lo=lo, er=er)


def run_state(leg, nav, st, otc):
    return vl.run_leg(st, nav, cost=0.0,
                      redeem_fee=(vl.OTC_REDEEM_FEE if otc else None),
                      redeem_days=(vl.OTC_REDEEM_DAYS if otc else None))


def main():
    data = {}       # leg -> cand -> (metrics, judge)
    sanity = []
    for leg in LEGS:
        ctx = load_ctx(leg)
        otc = "场外" in str(vl.rule.LEGS[leg].get("venue", ""))
        # 基准一致性校验：自定义 base 必须与 vol_layer.build(TRIGGER="month") 逐位一致
        nav_b, st_b, _ = vl.build(leg, TRIGGER="month")
        d_base, t_base = build_candidate(ctx, CANDIDATES[0])
        st_base = state_of_targets(ctx["nav"].index, d_base, t_base)
        sanity.append(float((st_base.reindex(nav_b.index) - st_b).abs().max()))
        data[leg] = {}
        for spec in CANDIDATES:
            name = spec[0]
            dates, targets = build_candidate(ctx, spec)
            st = st_base if name == "base" else state_of_targets(
                ctx["nav"].index, dates, targets)
            nv = run_state(leg, ctx["nav"], st, otc)
            data[leg][name] = (metrics(nv, st), None)
        base_m = data[leg]["base"][0]
        for spec in CANDIDATES[1:]:
            name = spec[0]
            m = data[leg][name][0]
            data[leg][name] = (m, judge(m, base_m))

    max_sanity = max(sanity)
    L = [
        "# V20 · 月末定仓版优化探针（单旋钮消融，2026-12-24）", "",
        "> 基准 = 现行月末定仓（`vol_layer.build(TRIGGER=\"month\")`；`TV_BY_LEG` 40 只覆盖、"
        "ER(20) 0.40/0.30 滞回、vol20、无调仓带、回测费率 = 场外持有不足 7 个自然日卖出 1.5% 其余 0）。",
        "> 判定 = AGENTS.md §11（预热 300 根后前 30% / 中 30% / 后 40% 三段；"
        "路径 A 常规增强 / 路径 B 回撤改善，均要求平均仓位暴露 ≥20%）。",
        f"> 基准状态与 `vol_layer.build(TRIGGER=\"month\")` 逐位对齐：全池最大差 {max_sanity:.3e}。",
        "> 只做研究，不改 `vol_layer.py` / 任何策略产物。", "",
        "## 1. 候选定义", "",
        "| 候选 | 定义 |",
        "|---|---|",
    ]
    for name, desc, *_ in CANDIDATES:
        L.append(f"| `{name}` | {desc} |")

    L += [
        "",
        "## 2. 全池汇总（52 只 · 预热后）", "",
        "| 候选 | 夏普均值 基准→候选 | 全样本Δ夏普 均值 / 中位 | 胜率(夏普更高) | "
        "通过A | 通过B | 年化Δ均值 | MDDΔ均值(pp) | 平均仓位 | 平均调仓 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    agg = {}
    for spec in CANDIDATES:
        name = spec[0]
        ms = [data[leg][name][0] for leg in LEGS]
        if name == "base":
            base_sh = float(np.mean([m["full_sh"] for m in ms]))
            base_ann = float(np.mean([m["full_ann"] for m in ms]))
            base_mdd = float(np.mean([m["full_mdd"] for m in ms]))
            agg[name] = dict(ms=ms)
            L.append(f"| `{name}` | {base_sh:.2f}→{base_sh:.2f} | — | — | — | — | — | — | "
                     f"{np.mean([m['avg_pos'] for m in ms]):.1%} | "
                     f"{np.mean([m['n_tr'] for m in ms]):.1f} |")
            continue
        diffs = [data[leg][name][0]["full_sh"] - data[leg]["base"][0]["full_sh"] for leg in LEGS]
        js = [data[leg][name][1] for leg in LEGS if data[leg][name][1]]
        n_a = sum(1 for j in js if "A" in j["path"])
        n_b = sum(1 for j in js if "B" in j["path"])
        wins = sum(1 for x in diffs if x > 0)
        ann_d = float(np.mean([m["full_ann"] for m in ms])) - base_ann
        mdd_d = float(np.mean([m["full_mdd"] for m in ms])) - base_mdd
        agg[name] = dict(ms=ms, diffs=diffs, n_a=n_a, n_b=n_b, wins=wins)
        L.append(f"| `{name}` | {base_sh:.2f}→{np.mean([m['full_sh'] for m in ms]):.2f} | "
                 f"{np.mean(diffs):+.3f} / {np.median(diffs):+.3f} | {wins}/52 | "
                 f"{n_a} | {n_b} | {ann_d * 100:+.2f}pp | {mdd_d * 100:+.2f}pp | "
                 f"{np.mean([m['avg_pos'] for m in ms]):.1%} | "
                 f"{np.mean([m['n_tr'] for m in ms]):.1f} |")

    L += ["", "## 3. 通过 §11 的标的", ""]
    any_pass = False
    for spec in CANDIDATES[1:]:
        name = spec[0]
        legs_ok = [(leg, data[leg][name][1]) for leg in LEGS
                   if data[leg][name][1] and data[leg][name][1]["ok"]]
        if not legs_ok:
            continue
        any_pass = True
        L += [f"### `{name}`（{spec[1]}）· 通过 {len(legs_ok)} 只", "",
              "| 标的 | 路径 | 全样本Δ夏普 | 前30%Δ | 中30%Δ | 后40%Δ | MDDΔ(pp) |",
              "|---|---|---:|---:|---:|---:|---:|"]
        for leg, j in sorted(legs_ok, key=lambda x: -x[1]["gfull"]):
            nm = vl.rule.LEGS[leg]["name"]
            L.append(f"| {nm}（`{leg}`） | {j['path']} | {j['gfull']:+.2f} | "
                     f"{j['g1']:+.2f} | {j['g2']:+.2f} | {j['g3']:+.2f} | "
                     f"{j['mdd_diff'] * 100:+.1f} |")
        L.append("")
    if not any_pass:
        L += ["无一候选有标的通过 §11 双路径。", ""]

    # 方向性提示：只看全池均值差，不以单腿通过为准
    L += ["## 4. 读数提示", "",
          "- 全池夏普均值差为正、但逐腿 §11 通过为 0 的候选，说明是「普遍小幅」而非「强到逐腿可判」，"
          "只能当方向参考，不能直接改生产（§11 与 §9）。",
          "- 月度调仓带会同时降低调仓次数与暴露变化；若夏普不降反升，说明月末也存在噪声换手。",
          "- TV 缩放改变了平均仓位暴露，属于 beta 调整，不是纯粹的信号改进，需谨慎解读。",
          "",
          "> 模拟结果，非投资建议。"]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    print("报告:", OUT)
    for spec in CANDIDATES:
        name = spec[0]
        ms = [data[leg][name][0] for leg in LEGS]
        if name == "base":
            print(f"{name:10s} 夏普均值 {np.mean([m['full_sh'] for m in ms]):.3f}")
            continue
        a = agg[name]
        print(f"{name:10s} 夏普均值 {np.mean([m['full_sh'] for m in ms]):.3f} "
              f"Δ均值 {np.mean(a['diffs']):+.3f} 中位 {np.median(a['diffs']):+.3f} "
              f"胜率 {a['wins']}/52 通过A {a['n_a']} B {a['n_b']} "
              f"仓位 {np.mean([m['avg_pos'] for m in ms]):.1%} "
              f"调仓 {np.mean([m['n_tr'] for m in ms]):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
