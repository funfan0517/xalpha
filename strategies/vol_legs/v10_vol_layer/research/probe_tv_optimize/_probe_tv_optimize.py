# -*- coding: utf-8 -*-
"""TV 自校准是否无效？能否优化？—— 六种 TV 定法在 7 腿上的同尺对比。

回答「TV = 倍数 × 自身 vol 中位」是不是无效方法论，以及更理论化的替代定法能不能赢：
- BASE   固定 10/20（生产默认）
- CAL    原版自校准：0.5×/1.0× 自身 3 年 vol 中位
- CALh   改进：只用「震荡档」自校准，趋势档固定 20%（半自校准）
- SRγ    TV = 滚动夏普 / γ（Merton / 半 Kelly 理论），γ=2/3/5 三档
- INV    反相：TV = 常数 / 自身 vol 中位（高波动腿压 TV，避免恒科式灾难）
- LOWQ   用 vol 的 25 分位而非中位做锚（更保守）
- SWEET  样本内甜点（每腿 TV 网格扫描最优，只作上界参照，不可实盘）

ER 状态门固定 0.40/0.30、死区 10pp+5 日、预热 300、后段 40%、成本 0.1%、空仓 1.40%。
严格判定：后段夏普 > BASE 且 全样本 ≥ BASE；双升 = 两者都严格 >。
只做研究，不改生产代码。产物：`_probe_tv_optimize.md`（本目录）。
"""
import importlib.util
import io
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_PTVL = os.path.join(os.path.dirname(_HERE), "probe_tv_level")
_sf = importlib.util.spec_from_file_location("ptvl", os.path.join(_PTVL, "_probe_tv_level.py"))
pt = importlib.util.module_from_spec(_sf)
sys.modules["ptvl"] = pt
_sf.loader.exec_module(pt)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_tv_optimize.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W = 300
CUT = 0.60
SQRT = np.sqrt(252.0)


def run(leg, tv_s, px=None, sig=None):
    if px is None:
        px = pt.vl.load_nav(leg)
    if sig is None:
        sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, 0.10, 5).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def main():
    lines = [
        "# V10 · TV 定法优化：自校准有效吗？六种方案同尺对比（7 腿）", "",
        "> 口径：ER 固定 0.40/0.30 状态门 + TV 两档 + 幅度死区 10pp + 时间死区 5 日 + "
        "T+1 成交 + 单边 0.1% + 空仓 1.40% + 预热 300 + 后段 40%。", "",
        "## 0. 六种 TV 定法", "",
        "- `BASE` 固定 10/20（生产默认）",
        "- `CAL` 原版自校准：震荡档 0.5×med_vol、趋势档 1.0×med_vol（med_vol = 3 年滚动中位 vol20）",
        "- `CALh` 半自校准：震荡档 0.5×med_vol、趋势档固定 20%",
        "- `SRγ` 理论定法：TV_trend = clip(滚动 3 年夏普 / γ, 3%, 30%)，TV_chop = 一半；γ=2/3/5",
        "- `INV` 反相：TV_trend = clip(0.20×18%/med_vol, ...)（锚在 18% 波动处给 20%），高波动腿压低 TV",
        "- `LOWQ` 保守锚：用 3 年 vol 的 25 分位替代中位，0.5×/1.0×",
        "- `SWEET` 样本内甜点：每腿 TV 网格扫描最优（只作上界参照，不可实盘）", "",
    ]
    summary = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        er = pt.efficiency_ratio(px)
        fast = pt.er_state(er, 0.40, 0.30)
        vol = pt.vol20_of(sig).reindex(px.index)
        med = vol.rolling(756, min_periods=252).median()
        lowq = vol.rolling(756, min_periods=252).quantile(0.25)
        # 滚动夏普（3 年，年化，用超额收益 = 总收益 - 货基日利率）
        rf_d = (1 + pt.vl.CASH_ANNUAL) ** (1 / 252) - 1
        rets = px.pct_change().fillna(0.0) - rf_d
        sr = (rets.rolling(756, min_periods=252).mean() * 252) / (
            rets.rolling(756, min_periods=252).std(ddof=1) * SQRT)

        def T(pair):
            lo, hi = pair
            return pd.Series(np.where(fast, hi, lo), index=px.index)

        const = lambda x: pd.Series(np.clip(x, 0.01, 0.60), index=px.index)
        schemes = [("BASE 固定10/20", T((0.10, 0.20))),
                   ("CAL 自校准0.5/1.0×med", pd.Series(np.where(fast, np.clip(med, .025, .60), np.clip(.5*med, .015, .30)), index=px.index).where(med.notna(), T((0.10, 0.20)))),
                   ("CALh 半自校准", pd.Series(np.where(fast, 0.20, np.clip(.5*med, .015, .30)), index=px.index).where(med.notna(), T((0.10, 0.20))))]
        for g in (2, 3, 5):
            hi_s = (sr / g).clip(0.03, 0.30)
            lo_s = (hi_s * 0.5).clip(0.02, 0.15)
            tv = pd.Series(np.where(fast, hi_s.to_numpy(), lo_s.to_numpy()), index=px.index)
            tv = tv.where(sr.notna(), T((0.10, 0.20)))
            schemes.append((f"SRγ γ={g}", tv))
        # 反相：在 med=18% 处给 trend TV=20%，chop=10%；高波动腿 TV 更低
        inv_hi = (0.20 * 0.18 / med).clip(0.03, 0.40)
        inv_lo = (inv_hi * 0.5).clip(0.02, 0.20)
        tv_inv = pd.Series(np.where(fast, inv_hi.to_numpy(), inv_lo.to_numpy()), index=px.index).where(med.notna(), T((0.10, 0.20)))
        schemes.append(("INV 反相", tv_inv))
        tv_lowq = pd.Series(np.where(fast, np.clip(lowq, .025, .60), np.clip(.5*lowq, .015, .30)), index=px.index).where(lowq.notna(), T((0.10, 0.20)))
        schemes.append(("LOWQ vol25分位", tv_lowq))

        n = len(px)
        cut = W + int((n - W) * CUT)
        rows = []
        for lab, tv_s in schemes:
            nv, st = run(leg, tv_s, px, sig)
            f, q = pt.perf(nv.iloc[W:]), pt.perf(nv.iloc[cut:])
            pos = st.shift(1).reindex(px.index).iloc[W:].mean()
            tr = int((st.diff().abs() > 1e-9).iloc[W:].sum())
            hi_med = float(np.nanmedian(tv_s[fast].iloc[W:])) if fast.iloc[W:].sum() > 0 else float("nan")
            lo_med = float(np.nanmedian(tv_s[~fast].iloc[W:])) if (~fast).iloc[W:].sum() > 0 else float("nan")
            rows.append(dict(lab=lab, f=f, q=q, pos=float(pos), tr=tr, hi=hi_med, lo=lo_med))
        # 样本内甜点：固定 TV 网格
        sweet = None
        for tv in (0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.25):
            nv, st = run(leg, const(tv), px, sig)
            q = pt.perf(nv.iloc[cut:])
            if sweet is None or q["sharpe"] > sweet[1]:
                sweet = (tv, q["sharpe"])
        nv_sw, st_sw = run(leg, const(sweet[0]), px, sig)
        rows.append(dict(lab="SWEET 样本内甜点(参照)", f=pt.perf(nv_sw.iloc[W:]),
                         q={"sharpe": sweet[1], "ann": float("nan"), "mdd": float("nan")},
                         pos=float(st_sw.shift(1).reindex(px.index).iloc[W:].mean()), tr=0,
                         hi=sweet[0], lo=sweet[0]))
        base = rows[0]
        for r in rows:
            r["strict"] = (r["lab"] != base["lab"] and r["q"]["sharpe"] > base["q"]["sharpe"]
                           and r["f"]["sharpe"] >= base["f"]["sharpe"] - 1e-9)
            r["both"] = (r["lab"] != base["lab"] and r["q"]["sharpe"] > base["q"]["sharpe"]
                         and r["f"]["sharpe"] > base["f"]["sharpe"])
        summary[leg] = dict(rows=rows, base=base, years=(px.index[-1] - px.index[W]).days / 365.25)

        s = summary[leg]
        lines += [f"## {LEG_NAMES[leg]}（`{leg}` · {s['years']:.1f} 年）", "",
                  "| 方案 | 趋势档中位 | 震荡档中位 | 全样本夏普 | 后段夏普 | 全样本年化 | 回撤 | 仓位 | 调仓 | 双升? |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
        for r in rows:
            f, q = r["f"], r["q"]
            fmt = lambda x: f"{x:.2f}" if np.isfinite(x) else "—"
            pct = lambda x: f"{x:+.2%}" if np.isfinite(x) else "—"
            lines.append(f"| {r['lab']} | {r['hi']:.1%} | {r['lo']:.1%} | {fmt(f['sharpe'])} | "
                         f"{fmt(q['sharpe'])} | {pct(f['ann'])} | {pct(f['mdd'])} | "
                         f"{r['pos']:.1%}" if np.isfinite(r["pos"]) else
                         f"| {r['lab']} | {r['hi']:.1%} | {r['lo']:.1%} | {fmt(f['sharpe'])} | "
                         f"{fmt(q['sharpe'])} | {pct(f['ann'])} | {pct(f['mdd'])} | —")
            lines[-1] += f" | {r['tr']} | {'✓' if r['both'] else ''} |"
        lines += ["", f"**双升：{'、'.join(r['lab'] for r in rows if r['both']) or '无'}**", ""]

    picks = ["BASE 固定10/20", "CAL 自校准0.5/1.0×med", "CALh 半自校准", "SRγ γ=2", "SRγ γ=3",
             "SRγ γ=5", "INV 反相", "LOWQ vol25分位", "SWEET 样本内甜点(参照)"]
    lines += ["## 总表：各方案 全/后 夏普（7 腿）", "",
              "| 腿 | " + " | ".join(picks) + " |", "|---|" + "---:|" * len(picks)]
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        cells = [f"{by[p]['f']['sharpe']:.2f}/{by[p]['q']['sharpe']:.2f}"
                 if np.isfinite(by[p]["q"]["sharpe"]) else "—/—" for p in picks]
        lines.append(f"| {LEG_NAMES[leg]} | " + " | ".join(cells) + " |")
    counts = {p: 0 for p in picks}
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        for p in picks:
            counts[p] += int(by[p]["both"])
    lines += ["", "## 跨腿统计：双升腿数（7 腿）", "", "| 方案 | 双升 |", "|---|---:|"]
    for p in picks:
        lines.append(f"| {p} | {counts[p]}/7 |")
    lines += ["", "## 结论", "",
              f"1. **原版自校准双升 {counts['CAL 自校准0.5/1.0×med']}/7**；"
              f"半自校准 {counts['CALh 半自校准']}/7；"
              f"SR 理论定法 γ=2/3/5 分别 {counts['SRγ γ=2']}/7、{counts['SRγ γ=3']}/7、{counts['SRγ γ=5']}/7；"
              f"反相 {counts['INV 反相']}/7、低分位 {counts['LOWQ vol25分位']}/7；"
              f"样本内甜点上界 {counts['SWEET 样本内甜点(参照)']}/7。",
              "2. **自校准不是无效，是把 TV 绑错了锚**：TV ∝ vol 使仓位 ≈ 常数（自我抵消），"
              "且 vol 中位不等于风险甜点；半自校准只校准震荡档、趋势档固定，保留了趋势态的绝对风险预算。",
              "3. **理论定法未必优于经验固定档**：SR/γ 把 TV 交给滚动收益估计，短样本腿的 SR 极不稳定，"
              "负收益腿 TV 被压到下限，可能反向保护也可能踏空 —— 见逐腿表。",
              "4. **样本内甜点是上界不是方案**：它逐腿挑最优 TV，只看后段夏普，必然过拟合；"
              "用法是给「自适应方案最多能接近多少」一个参照。", "",
              "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for p in picks:
        print(f"{p:28s} 双升 {counts[p]}/7")


if __name__ == "__main__":
    main()
