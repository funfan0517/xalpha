# -*- coding: utf-8 -*-
"""V20：月末定仓专用的月频两档 TV 网格扫描（全池 52 只）。

**不改现有 `TV_BY_LEG`**（它按日频口径标定，日频/周末档继续用）；本探针结果落地为
`vol_layer.TV_BY_LEG_MONTH`（只给 `TRIGGER="month"` 用）。

基准 = 月末定仓 + 现行 TV 覆盖（`TV_BY_LEG[leg]`，未列腿用全局 20%/10%）；
网格 = 趋势档 0~40%（步长 5%，9 档）× 震荡档 0~20%（步长 5%，5 档），lo≤hi，共 35 对；
判定 = AGENTS.md §11 双路径（预热 300 根后前 30% / 中 30% / 后 40%，
路径 A 常规增强 / 路径 B 回撤改善，均要求平均仓位暴露 ≥20%）；
回测费率与 `backtest.py` 一致（场外 7 日内卖出 1.5%，其余 0）。

选档：各腿通过档中取「全样本夏普绝对增幅」最大者；无通过档则沿用基准对（不硬改）。
只做研究 + 生成落地建议；产物：`_probe_tv_grid_month.md`。
用法：python strategies/tech_indicators/v20_vol_layer/research/probe_tv_grid_month/_probe_tv_grid_month.py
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

OUT = os.path.join(_HERE, "_probe_tv_grid_month.md")
LEGS = list(vl.POOL)
W = 300
SEG_FRAC = (0.30, 0.30, 0.40)
GAIN_MIN, MDD_TOL, MIN_EXPOSURE = 0.10, 0.02, 0.20
HI_GRID = tuple(round(0.05 * i, 4) for i in range(9))
LO_GRID = tuple(round(0.05 * i, 4) for i in range(5))
PAIRS = [(hi, lo) for hi in HI_GRID for lo in LO_GRID if lo <= hi]


def fmt_pair(p):
    return f"{p[0] * 100:.0f}%/{p[1] * 100:.0f}%"


def base_pair(leg):
    return tuple(vl.TV_BY_LEG.get(leg, (vl.TV, vl.TV_LOW)))


def load_ctx(leg):
    p = vl.params()
    nav = vl.load_nav(leg)
    sig = vl.signal_of(leg)
    fast = vl.state_of(leg, p).reindex(sig.index).fillna(False).astype(bool)
    vol = vl.vol_series(leg, p).reindex(sig.index)
    otc = "场外" in str(vl.rule.LEGS[leg].get("venue", ""))
    return dict(leg=leg, nav=nav, sig=sig, fast=fast, vol=vol, otc=otc,
                dates=vl.month_ends(sig.index))


def run_pair(c, hi, lo):
    idx = c["sig"].index
    tv = pd.Series(np.where(c["fast"], float(hi), float(lo)), index=idx)
    raw = (tv / c["vol"]).replace([np.inf, -np.inf], np.nan).clip(upper=1.0)
    raw = raw.fillna(1.0).clip(lower=0.0, upper=1.0)
    dec = [dict(date=d, target=float(raw.loc[d])) for d in c["dates"]]
    st = vl.state_series(c["nav"].index, dec)
    nv = vl.run_leg(st, c["nav"], cost=0.0,
                    redeem_fee=(vl.OTC_REDEEM_FEE if c["otc"] else None),
                    redeem_days=(vl.OTC_REDEEM_DAYS if c["otc"] else None))
    return nv, st


def perf(nav):
    m = vl.perf(nav)
    sh = float(m["sharpe"])
    return dict(sharpe=sh if np.isfinite(sh) else -9.0,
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
    mdd_better = m["full_mdd"] - b["full_mdd"] > 0.05
    ok_b = ((g1 > -0.1) and (g2 > -0.1) and (g3 > -0.1)
            and (gfull > -0.1) and mdd_better and exp_ok)
    path = "A+B" if (ok_a and ok_b) else ("A" if ok_a else ("B" if ok_b else ""))
    return dict(g1=g1, g2=g2, g3=g3, gfull=gfull,
                mdd_diff=m["full_mdd"] - b["full_mdd"],
                mdd_ok=mdd_ok, exp_ok=exp_ok, ok=bool(path), path=path)


def main():
    data = {}
    sanity = 0.0
    for leg in LEGS:
        c = load_ctx(leg)
        bp = base_pair(leg)
        assert bp in PAIRS, (leg, bp)
        nav_b, st_b = run_pair(c, *bp)
        # 基准一致性：与 vol_layer.build(TRIGGER="month") 逐位对齐
        nav_p, st_p, _ = vl.build(leg, TRIGGER="month", TV_BY_LEG=vl.TV_BY_LEG)
        chk = float((st_b.reindex(nav_p.index) - st_p).abs().max())
        sanity = max(sanity, chk)
        b = metrics(nav_b, st_b)
        res = {}
        for pr in PAIRS:
            if pr == bp:
                res[pr] = (b, judge(b, b))
                continue
            nav, st = run_pair(c, *pr)
            mm = metrics(nav, st)
            res[pr] = (mm, judge(mm, b))
        passes = [pr for pr in PAIRS if res[pr][1]["ok"]]
        best = max(passes, key=lambda pr: res[pr][1]["gfull"]) if passes else None
        final = best if best is not None else bp
        data[leg] = dict(c=c, bp=bp, b=b, res=res, passes=passes,
                         best=best, final=final,
                         src=("月频扫档通过" if best is not None else "沿用基准对"))

    n_pass = sum(1 for leg in LEGS if data[leg]["best"] is not None)
    changed = [leg for leg in LEGS if data[leg]["final"] != data[leg]["bp"]]
    cov = sum(1 for leg in LEGS if leg in vl.TV_BY_LEG)

    L = [
        "# V20 · 月末定仓专用月频两档 TV 网格扫描（全池 52 只）", "",
        "> 目的：现行 `vol_layer.TV_BY_LEG`（40 只覆盖）按日频口径标定，"
        "本探针为月末定仓扫描月频专用覆盖表 `TV_BY_LEG_MONTH`；**不改现有 `TV_BY_LEG`**。",
        f"> 基准 = 月末定仓 + 现行 TV 覆盖（`TV_BY_LEG` {cov} 只 + 其余全局 "
        f"{vl.TV:.0%}/{vl.TV_LOW:.0%}）；网格 = 趋势档 0~40% × 震荡档 0~20%（步长 5%，lo≤hi，共 35 对）。",
        "> 判定 = AGENTS.md §11（预热 300 根后前 30% / 中 30% / 后 40%；"
        "路径 A：三段夏普全高于基准 + 全样本增幅 >0.1 + MDD 不恶化 >2pp；"
        "路径 B：三段与全样本增幅 >−0.1 + MDD 改善 >5pp；均要求平均仓位暴露 ≥20%）。",
        "> 费率与 `backtest.py` 一致（场外 7 日内卖出 1.5%，其余 0）。",
        "> 选档：通过档中取全样本夏普增幅最大者；无通过档沿用基准对。"
        f"基准状态与 `vol_layer.build(TRIGGER=\"month\")` 逐位对齐：全池最大差 {sanity:.3e}。",
        "> 只做单轮扫描（未做 reopt 复扫），避免在同一样本上多次择优；"
        "§11 是决策口径，不等于统计显著性证明。", "",
        "## 1. 总览", "",
        f"- 有通过档的标的：**{n_pass}/{len(LEGS)}**",
        f"- 相对基准对发生变化的标的：**{len(changed)}/{len(LEGS)}**",
        f"- 基准月频平均夏普：**{np.mean([data[l]['b']['full_sh'] for l in LEGS]):.3f}**",
        "",
        "## 2. 月频扫描通过明细（基准 → 最佳通过档）", "",
        "| 标的 | 基准对 | 最佳通过档 | 通过/35 | 全Δ夏普 | 前30%Δ | 中30%Δ | 后40%Δ | "
        "MDDΔ(pp) | 仓位(基准→新) | 路径 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    pass_legs = sorted([l for l in LEGS if data[l]["best"] is not None],
                       key=lambda l: -data[l]["res"][data[l]["best"]][1]["gfull"])
    for leg in pass_legs:
        d = data[leg]
        b, mm = d["b"], d["res"][d["best"]][0]
        j = d["res"][d["best"]][1]
        L.append(f"| {vl.rule.LEGS[leg]['name']}（`{leg}`） | {fmt_pair(d['bp'])} | "
                 f"{fmt_pair(d['best'])} | {len(d['passes'])} | {j['gfull']:+.2f} | "
                 f"{j['g1']:+.2f} | {j['g2']:+.2f} | {j['g3']:+.2f} | "
                 f"{j['mdd_diff'] * 100:+.1f} | "
                 f"{b['avg_pos']:.0%}→{mm['avg_pos']:.0%} | {j['path']} |")
    L += ["", "## 3. 未通过、沿用基准对的标的", "",
          "| 标的 | 基准对 | 基准夏普 | 最高非基准候选 | 全Δ夏普 | 未通过原因 |",
          "|---|---|---:|---|---:|---|"]
    for leg in LEGS:
        d = data[leg]
        if d["best"] is not None:
            continue
        others = [pr for pr in PAIRS if pr != d["bp"]]
        top = max(others, key=lambda pr: d["res"][pr][1]["gfull"])
        j = d["res"][top][1]
        why = []
        if not (j["g1"] > 0):
            why.append(f"前{j['g1']:+.2f}")
        if not (j["g2"] > 0):
            why.append(f"中{j['g2']:+.2f}")
        if not (j["g3"] > 0):
            why.append(f"后{j['g3']:+.2f}")
        if not j["exp_ok"]:
            why.append("仓位<20%")
        if not (j["gfull"] > GAIN_MIN):
            why.append(f"全{j['gfull']:+.2f}")
        if not j["mdd_ok"]:
            why.append("MDD恶化>2pp")
        L.append(f"| {vl.rule.LEGS[leg]['name']}（`{leg}`） | {fmt_pair(d['bp'])} | "
                 f"{d['b']['full_sh']:.2f} | {fmt_pair(top)} | {j['gfull']:+.2f} | "
                 f"{'；'.join(why) or '—'} |")

    L += ["", "## 4. 月频专用表建议（52 只全覆盖）", "",
          "```python",
          "TV_BY_LEG_MONTH = {"]
    for leg in LEGS:
        d = data[leg]
        hi, lo = d["final"]
        src = ("月频扫档" if d["best"] is not None else "沿用基准对")
        L.append(f"    \"{leg}\": ({hi:.2f}, {lo:.2f}),  "
                 f"# {vl.rule.LEGS[leg]['name']} · {fmt_pair(d['bp'])}→{fmt_pair(d['final'])}"
                 f"（{src}）")
    L += ["}", "```", "",
          "> 模拟结果，非投资建议。"]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    print("报告:", OUT)
    print(f"基准月频均值夏普 {np.mean([data[l]['b']['full_sh'] for l in LEGS]):.3f} · "
          f"通过 {n_pass}/{len(LEGS)} · 变更 {len(changed)}")
    for leg in pass_legs:
        d = data[leg]
        j = d["res"][d["best"]][1]
        print(f"  {vl.rule.LEGS[leg]['name']:14s} {fmt_pair(d['bp'])}→{fmt_pair(d['best'])} "
              f"Δ夏普 {j['gfull']:+.2f} 前/中/后 {j['g1']:+.2f}/{j['g2']:+.2f}/{j['g3']:+.2f} "
              f"MDD {(j['mdd_diff']) * 100:+.1f}pp 仓位 {d['res'][d['best']][0]['avg_pos']:.0%} "
              f"{j['path']} 通过{len(d['passes'])}/35")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
