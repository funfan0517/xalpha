# -*- coding: utf-8 -*-
"""V20：月末定仓 + 月中快减补丁探针（按 AGENTS.md §11 双路径判定）。

补丁语义（只减不加、不提前回补）：
- 基准 = 月末定仓（`TRIGGER="month"`），月末收盘按 `raw_scale` 定仓，次一交易日成交；
- 月中监控：从月末决策生效后的次一交易日起，到下一月末决策生效日之前；
- 首次触发即把当月剩余仓位一次性压到 `min(月末仓位, TV_LOW / vol20(t))`
  （风险预算降至震荡档 TV，按当前 vol 折算），且要求至少减 10pp，避免碎动作；
- 触发后不再加仓，直到下个月末恢复正常定仓。

候选触发（单因子 / 组合）：
- `vol125`：`vol20(t) ≥ 1.25 × vol20(月末)`（波动急升 25%）
- `er_flip`：月末为趋势态且月中 ER(20) 翻为震荡态
- `dd10`：月中相对本月内最高收盘回撤 ≥ 10%
- `vol_or_er`：`vol125` 或 `er_flip`

判定：预热 300 根后前 30%/中 30%/后 40%，路径 A（三段夏普全高于基准 + 全样本增幅 >0.1 +
MDD 恶化 ≤2pp）或路径 B（三段与全样本增幅均 >−0.1 + MDD 改善 >5pp），均要求平均仓位暴露 ≥20%。

只做研究，不改 `vol_layer.py` / 生产档位。产物：`_probe_month_fastcut.md`。
用法：python strategies/tech_indicators/v20_vol_layer/research/probe_month_fastcut/_probe_month_fastcut.py
"""
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V20 = os.path.dirname(os.path.dirname(_HERE))
sys.path.insert(0, _V20)

import numpy as np  # noqa: E402
import vol_layer as vl  # noqa: E402

OUT = os.path.join(_HERE, "_probe_month_fastcut.md")
W = 300
SEG_FRAC = (0.30, 0.30, 0.40)
GAIN_MIN, MDD_TOL, MIN_EXPOSURE = 0.10, 0.02, 0.20
MIN_CUT = 0.10
VOL_FACTOR = 1.25
DD_LIM = 0.10
MODES = ("vol125", "er_flip", "dd10", "vol_or_er")


def edges_of(n):
    post = n - W
    return [W, W + int(post * SEG_FRAC[0]),
            W + int(post * (SEG_FRAC[0] + SEG_FRAC[1])), n]


def metrics(nav, st, edges):
    full = vl.perf(nav.iloc[W:])
    segs = [vl.perf(nav.iloc[edges[i]:edges[i + 1]]) for i in range(3)]
    return dict(
        full_sh=float(full["sharpe"]) if np.isfinite(full["sharpe"]) else -9.0,
        full_mdd=float(full["mdd"]),
        sh1=float(segs[0]["sharpe"]) if np.isfinite(segs[0]["sharpe"]) else -9.0,
        sh2=float(segs[1]["sharpe"]) if np.isfinite(segs[1]["sharpe"]) else -9.0,
        sh3=float(segs[2]["sharpe"]) if np.isfinite(segs[2]["sharpe"]) else -9.0,
        avg_pos=float(st.iloc[W:].mean()),
        n_tr=int((st.diff().abs() > 1e-12).iloc[W:].sum()),
    )


def judge(m, b):
    g1, g2, g3 = m["sh1"] - b["sh1"], m["sh2"] - b["sh2"], m["sh3"] - b["sh3"]
    gfull = m["full_sh"] - b["full_sh"]
    mdd_ok = m["full_mdd"] >= b["full_mdd"] - MDD_TOL
    exp_ok = m["avg_pos"] >= MIN_EXPOSURE - 1e-9
    ok_a = g1 > 0 and g2 > 0 and g3 > 0 and gfull > GAIN_MIN and mdd_ok and exp_ok
    mdd_b = m["full_mdd"] - b["full_mdd"] > 0.05
    ok_b = (g1 > -0.1 and g2 > -0.1 and g3 > -0.1 and gfull > -0.1
            and mdd_b and exp_ok)
    path = "A+B" if (ok_a and ok_b) else ("A" if ok_a else ("B" if ok_b else ""))
    return dict(g1=g1, g2=g2, g3=g3, gfull=gfull, mdd_d=m["full_mdd"] - b["full_mdd"],
                path=path, ok=bool(path))


def fastcut_state(leg, mode):
    """月末定仓 + 月中只减不加补丁 -> (nav, state, 触发次数)。"""
    nav, st_m, dec = vl.build(leg, TRIGGER="month")
    idx = nav.index
    vol = vl.vol_series(leg).reindex(idx).ffill()
    fast = vl.state_of(leg).reindex(idx).ffill()
    _hi, lo = vl.tv_pair(leg)
    out = st_m.astype(float).copy()
    d_dates = [d["date"] for d in dec]
    eff_pos = [int(idx.searchsorted(d, side="right")) for d in d_dates]
    n_cut = 0
    peak = float(nav.iloc[0])
    for j, d0 in enumerate(d_dates):
        start = eff_pos[j] + 1
        end = eff_pos[j + 1] if j + 1 < len(eff_pos) else len(idx)
        if start >= end:
            continue
        k0 = max(start - 1, 0)
        v0 = float(vol.loc[d0]) if d0 in vol.index else float(vol.iloc[k0])
        f0 = bool(fast.loc[d0]) if d0 in fast.index else bool(fast.iloc[k0])
        peak = max(peak, float(nav.iloc[k0]))
        for k in range(start, end):
            v = float(vol.iloc[k])
            peak = max(peak, float(nav.iloc[k]))
            spike = bool(np.isfinite(v) and np.isfinite(v0) and v >= VOL_FACTOR * v0)
            flip = bool(f0 and not fast.iloc[k])
            trig = (spike if mode == "vol125" else
                    flip if mode == "er_flip" else
                    (peak - float(nav.iloc[k])) / max(peak, 1e-9) >= DD_LIM if mode == "dd10" else
                    spike or flip)
            if trig:
                lvl = min(float(out.iloc[k]), lo / v) if np.isfinite(v) and v > 0 else float(out.iloc[k])
                if float(out.iloc[k]) - lvl >= MIN_CUT:
                    out.iloc[k:end] = np.minimum(out.iloc[k:end].to_numpy(), lvl)
                    n_cut += 1
                break
    return nav, out, n_cut


def main():
    data = {}
    for leg in vl.POOL:
        nav, st_m, dec = vl.build(leg, TRIGGER="month")
        edges = edges_of(len(nav))
        b = metrics(vl.run_leg(st_m, nav), st_m, edges)
        rows = {}
        for mode in MODES:
            _n, st, n_cut = fastcut_state(leg, mode)
            m = metrics(vl.run_leg(st, nav), st, edges)
            rows[mode] = (m, judge(m, b), n_cut)
        data[leg] = (b, rows)

    L = [
        "# V20 · 月末定仓 + 月中快减补丁探针（§11 双路径）", "",
        f"> 基准 = 月末定仓（`TRIGGER=\"month\"`）；补丁 = 月中首次触发后把当月剩余仓位压到 "
        f"`min(月末仓位, TV_LOW/vol20)`（至少减 {MIN_CUT:.0%}），只减不加、下个月末恢复。",
        f"> 触发候选：`vol125` = vol20 ≥ {VOL_FACTOR:.2f}×月末 vol20；`er_flip` = 月末趋势态→月中 ER 翻震荡；"
        f"`dd10` = 月中相对本月峰值回撤 ≥ {DD_LIM:.0%}；`vol_or_er` = 前两者任一。",
        f"> 判定：预热 {W} 根后前 30%/中 30%/后 40%，路径 A（三段全过 + 全样本 >+0.1 + MDD 恶化 ≤2pp）"
        f"或路径 B（三段与全样本 >−0.1 + MDD 改善 >5pp），均要求平均仓位 ≥{MIN_EXPOSURE:.0%}。",
        "> 仅研究留档，不改 `vol_layer.py`；是否落地须用户明确指令（AGENTS.md §9）。", "",
        "## 1. 各触发口径汇总（52 只）", "",
        "| 触发口径 | 通过标的数(A/B) | 平均全样本Δ夏普 | 平均MDD差(pp) | 平均Δ仓位 | 平均触发月数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        js = [data[l][1][mode][1] for l in vl.POOL]
        cuts = [data[l][1][mode][2] for l in vl.POOL]
        n_a = sum(1 for j in js if "A" in j["path"])
        n_b = sum(1 for j in js if "B" in j["path"])
        n_ok = sum(1 for j in js if j["ok"])
        dpos = np.mean([data[l][1][mode][0]["avg_pos"] - data[l][0]["avg_pos"] for l in vl.POOL])
        L.append(f"| {mode} | {n_ok}（A {n_a} / B {n_b}） | "
                 f"{np.mean([j['gfull'] for j in js]):+.3f} | "
                 f"{np.mean([j['mdd_d'] * 100 for j in js]):+.2f} | "
                 f"{dpos:+.1%} | {np.mean(cuts):.1f} |")
    L += ["", "## 2. 逐标的明细（只列任一触发口径通过的标的）", ""]
    for leg in vl.POOL:
        b, rows = data[leg]
        hits = [m for m in MODES if rows[m][1]["ok"]]
        if not hits:
            continue
        L += [f"### {vl.rule.LEGS[leg]['name']}（`{leg}`）· 基准月末定仓 "
              f"夏普 {b['full_sh']:+.2f} / MDD {b['full_mdd']:.1%} / 仓位 {b['avg_pos']:.0%}", "",
              "| 触发口径 | 通过路径 | 全Δ夏普 | 前/中/后Δ | MDD差(pp) | 仓位(基准→补丁) | 触发月数 |",
              "|---|---|---:|---|---:|---:|---:|"]
        for mode in hits:
            m, j, n_cut = rows[mode]
            L.append(f"| {mode} | {j['path']} | {j['gfull']:+.2f} | "
                     f"{j['g1']:+.2f}/{j['g2']:+.2f}/{j['g3']:+.2f} | "
                     f"{j['mdd_d'] * 100:+.1f} | {b['avg_pos']:.0%}→{m['avg_pos']:.0%} | {n_cut} |")
        L.append("")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("WROTE", OUT)
    for mode in MODES:
        js = [data[l][1][mode][1] for l in vl.POOL]
        print(f"  {mode:10s} 通过 {sum(1 for j in js if j['ok']):2d}/52 "
              f"(A {sum(1 for j in js if 'A' in j['path'])}, B {sum(1 for j in js if 'B' in j['path'])}) "
              f"平均全Δ {np.mean([j['gfull'] for j in js]):+.3f} "
              f"平均MDD差 {np.mean([j['mdd_d'] * 100 for j in js]):+.2f}pp")


if __name__ == "__main__":
    main()
