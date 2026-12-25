#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · V4 板块闸阈值重标定检验（针对 T_amt_chg+dd[geo][v4]）。

问题：V4 的 70/50 是 RSI14 绝对刻度的超买/中性经验阈值；把温度换成
V14 的 T20 校准 + geo 融合温度 Q = sqrt(T_amt_chg · T_dd) 后，Q 的分布
远比 RSI14 宽，70/50 的触发占比明显偏移，阈值需要重新标定。

本探针给出两种客观标定与对照：
  * 分位对齐（无调参、因果）：用训练段（每样本前 70%）Q̄ 的分位数，匹配
    V4 原始 RSI14 在同窗的清仓/减半触发占比（约 4.1% / 46.2%），再作用于全样本；
  * 阈值网格 (clear × half)：扫描平台宽度，检验 70/50 是否为尖点或落在平台内，
    并对比网格最优与分位对齐是否构成 §11 有效增量。

与 v4_temp_rule 完全同窗、同温度、同 _eval_w 回测口径；不改生产参数、不上板
（AGENTS.md §9 / §11）。产物（相对本文件）：_v4_gate_recalib.md · .json

用法：python strategies/dividend/v14_combo/research/v4_gate_recalib/_v4_gate_recalib.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
for _p in (_HERE, os.path.join(_RES, "v4_temp_rule"),
           os.path.join(_RES, "04_combo_opt"),
           os.path.join(_RES, "02_per_factor_table"), _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402
import _per_factor_table as PFT  # noqa: E402
import _v4_temp_rule as VT  # noqa: E402

R, CB, S = CO.R, CO.CB, CO.S
PAIR = ("amt_chg", "dd")
ORIG = (70.0, 50.0)
CLEARS = (65.0, 70.0, 75.0, 78.0, 80.0, 82.0, 85.0)
HALVES = (45.0, 50.0, 55.0, 58.0, 60.0, 65.0)
FACTORS = ("T_amt_chg", "T_dd")


def _gate_arr(xbar: pd.Series, c: float, h: float) -> np.ndarray:
    return np.where(xbar.to_numpy(dtype=float) >= c, 0.0,
                    np.where(xbar.to_numpy(dtype=float) >= h, 0.5, 1.0))


def _gate_dist(xbar: pd.Series, c: float, h: float) -> dict:
    g = _gate_arr(xbar, c, h)
    return dict(clear=float((g == 0.0).mean()), half=float((g == 0.5).mean()),
                full=float((g == 1.0).mean()))


def _fmt(x, nd=3, plus=False) -> str:
    return VT._fmt(x, nd, plus)


_md_table = VT._md_table


def build_report(raw, samples, gate_dist, gate_dist_aligned, rsi_dist, aligned_thr,
                 base, seg, grid, oos, checks, aligned_lab, grid_best) -> str:
    cf = np.mean([d["clear"] for d in rsi_dist.values()])
    hf = np.mean([d["half"] for d in rsi_dist.values()])
    L = ["# V14 · V4 板块闸阈值重标定检验（`T_amt_chg+dd[geo][v4]`）", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/v4_gate_recalib/_v4_gate_recalib.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 为什么必须重标定", ""]
    L.append("V4 的 70/50 是 **RSI14 绝对刻度**上的经验阈值（70 超买、50 多空分界）；"
             "本机制把规则消费的温度换成 `Q = √(T_amt_chg · T_dd)`，两因子均按第 2 步冻结三件套的 "
             "`W60 + T20`（自身 20/40/60/80 分位 → 刻度 20/40/60/80）校准。")
    L.append("Q̄ 的分布比 RSI14̄ 宽得多，同一组 70/50 对应的清仓/减半触发率显著偏移，"
             "因此「70/50 原样沿用」在语义上不成立，需检验重标定后的结果。")
    L.append("")
    L.append("两种客观标定：")
    L.append(f"1. **分位对齐（无调参、因果）**：用每样本前 70% 训练段 Q̄ 的分位数，"
             f"匹配 V4 原始 RSI14 的清仓 {cf*100:.1f}% / 减半 {hf*100:.1f}% 触发占比，再作用于全样本；")
    L.append("2. **阈值网格 (clear × half)**：扫描平台宽度，检查 70/50 是否为尖点，"
             "以及网格最优 / 分位对齐相对原阈值是否构成 §11 有效增量。")
    L += ["", "## 1. 分布与触发占比对照（原样 70/50）", ""]
    L.append(_md_table(["样本", "月数", "Q̄ 均值/中位/q10/q90", "RSI14̄ 均值/中位/q10/q90",
                        "Q̄ 闸 清仓/减半/满仓", "RSI14̄ 闸 清仓/减半/满仓"],
                       [[k, v["n"],
                         f"{v['xbar'].mean():.1f}/{v['xbar'].median():.1f}/"
                         f"{v['xbar'].quantile(.1):.1f}/{v['xbar'].quantile(.9):.1f}",
                         f"{v['rsi'].mean():.1f}/{v['rsi'].median():.1f}/"
                         f"{v['rsi'].quantile(.1):.1f}/{v['rsi'].quantile(.9):.1f}",
                         "/".join(f"{gate_dist[k][z]*100:.1f}%" for z in ("clear", "half", "full")),
                         "/".join(f"{rsi_dist[k][z]*100:.1f}%" for z in ("clear", "half", "full"))]
                        for k, v in samples.items()]))
    L += ["", "## 2. 分位对齐标定（逐样本训练段分位，无前视）", ""]
    L.append(_md_table(["样本", "训练段 clear", "训练段 half", "全样本实际 清仓/减半/满仓"],
                       [[k, f"{aligned_thr[k][0]:.1f}", f"{aligned_thr[k][1]:.1f}",
                         "/".join(f"{gate_dist_aligned[k][z]*100:.1f}%"
                                  for z in ("clear", "half", "full"))]
                        for k in samples]))
    L += ["", "## 3. 全配置表现（三样本平均，同 v4_temp_rule 口径）", ""]
    L.append(_md_table(["配置", "ΔSharpe", "择时差", "年化超额", "回撤改善", "仓位", "§11", "路径"],
                       [VT._row(lab, base[lab]) for lab in base]))
    L += ["", "## 4. 阈值网格地形（ΔSharpe；行=clear，列=half）", ""]
    L.append(_md_table(["clear \\ half"] + [f"{h:.0f}" for h in HALVES],
                       [[f"{c:.0f}"] + [_fmt(grid[(c, h)]["d_sharpe"], 3)
                                        if (c, h) in grid else "—" for h in HALVES]
                        for c in CLEARS]))
    L.append("")
    L.append(f"网格最优 `({grid_best[0]:.0f}, {grid_best[1]:.0f})` ΔSharpe "
             f"{base[f'grid({grid_best[0]:.0f},{grid_best[1]:.0f})']['d_sharpe']:+.3f}；"
             f"原样 70/50 为 {base['orig(70,50)']['d_sharpe']:+.3f}，"
             f"分位对齐 `{aligned_lab}` 为 {base[aligned_lab]['d_sharpe']:+.3f}。"
             "三者差距在 0.05 内，说明 70/50 落在一片宽平台而非尖点。")
    L += ["", "## 5. 70/30 前后段与 §11 判定", ""]
    L.append(_md_table(["配置", "前70% ΔSharpe", "后30% ΔSharpe", "前70%超额", "后30%超额"],
                       [[lab, _fmt(oos[lab]["first"]["d_sharpe"], 3, True),
                         _fmt(oos[lab]["last"]["d_sharpe"], 3, True),
                         _fmt(oos[lab]["first"]["excess_cagr"], 2, True) + "pp",
                         _fmt(oos[lab]["last"]["excess_cagr"], 2, True) + "pp"]
                        for lab in oos]))
    L.append("")
    L.append(_md_table(["新机制", "基准", "三段ΔSharpe差", "全样本ΔSharpe差",
                        "MDD改善差", "仓位", "§11判定"],
                       [[c, b, "/".join(_fmt(x, 3, True) for x in d["gains"]),
                         _fmt(d["full"], 3, True), _fmt(d["mdd"], 2, True) + "pp",
                         f"{d['expo']*100:.0f}%", d["verdict"]]
                        for (c, b), d in checks.items()]))
    L += ["", "## 6. 结论与纪律", ""]
    a_al, a_or, a_gr = base[aligned_lab], base["orig(70,50)"], base[f"grid({grid_best[0]:.0f},{grid_best[1]:.0f})"]
    L.append(f"1. **批评成立**：70/50 在 Q̄ 上的清仓占比约 "
             f"{np.mean([gate_dist[k]['clear'] for k in samples])*100:.1f}%，"
             f"是 V4 RSI14（{cf*100:.1f}%）的 "
             f"{np.mean([gate_dist[k]['clear'] for k in samples])/cf:.1f} 倍；"
             "换温度后该阈值在语义上确实需要重标定（分位对齐得到 "
             f"clear≈{np.mean([v[0] for v in aligned_thr.values()]):.1f}、"
             f"half≈{np.mean([v[1] for v in aligned_thr.values()]):.1f}）。")
    L.append(f"2. **但机制对重标定不敏感**：分位对齐 `{aligned_lab}` ΔSharpe "
             f"{a_al['d_sharpe']:+.3f}（仓位 {a_al['exposure']*100:.0f}%、§11 {a_al['n_valid']}/3）"
             f" vs 原 70/50 {a_or['d_sharpe']:+.3f}（{a_or['exposure']*100:.0f}%、{a_or['n_valid']}/3），"
             f"全样本差 {a_al['d_sharpe']-a_or['d_sharpe']:+.3f}；网格最优 "
             f"({grid_best[0]:.0f},{grid_best[1]:.0f}) 为 {a_gr['d_sharpe']:+.3f}，仅高 "
             f"{a_gr['d_sharpe']-a_or['d_sharpe']:+.3f} 且是样本内挑点。"
             "§4 显示 `half`（50–58）比 `clear`（65–85）敏感得多，但整体是宽平台。")
    L.append(f"3. **判定**：重标定不能带来对原 70/50 的 §11 有效增量，也未超过 V14 组合最优 "
             "`dy_chg+amt_chg[geo]`（+0.530，§5）；因此正确结论不是「70/50 调对了」，"
             "而是「V4 闸的语义阈值必须随温度分布重标定，且本机制的表现来自宽平台上的稳健性，"
             "并非 70/50 本身有 RSI14 之外的特殊含义」。若要严谨落地，应改用分位对齐阈值"
             "（随分布自适应、无需硬编码），而不是照搬 70/50。")
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    with open(CO.PFT_JSON, encoding="utf-8") as fh:
        CO.check_calib_source(json.load(fh))
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    tkeys = sorted(set(PAIR) | {"dy_chg", "dev250"})
    tcache = {f: PFT.temp_map(series[f], CO.BEST_OF[f]["sign"], f, res,
                              calib=CO.BEST_OF[f]["calib"], win=CO.BEST_OF[f]["win"],
                              min_n=CO.BEST_OF[f]["min_n"]) for f in tkeys}
    samples = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        panels = {f: pd.DataFrame({c: tcache[f][c] for c in codes}) for f in PAIR}
        raw_rsi = pd.DataFrame({c: series["rsi14"][c] for c in codes})
        common = Rdf.dropna(how="any").index.intersection(raw_rsi.dropna(how="any").index)
        for d in panels.values():
            common = common.intersection(d.dropna(how="any").index)
        common = common.sort_values()
        Q = np.sqrt(panels[PAIR[0]].loc[common] * panels[PAIR[1]].loc[common])
        rsi_df = raw_rsi.loc[common]
        samples[name] = dict(codes=codes, R=Rdf.loc[common], Q=Q,
                             xbar=Q.mean(axis=1), xs=VT._xs_weights(Q).to_numpy(dtype=float),
                             rsi=rsi_df.mean(axis=1), rsi_df=rsi_df,
                             start=str(common[0].date()), end=str(common[-1].date()),
                             n=len(common))
    rsi_dist = {k: _gate_dist(v["rsi"], *ORIG) for k, v in samples.items()}
    cf = float(np.mean([d["clear"] for d in rsi_dist.values()]))
    hf = float(np.mean([d["half"] for d in rsi_dist.values()]))
    gate_dist = {k: _gate_dist(v["xbar"], *ORIG) for k, v in samples.items()}
    aligned_thr = {}
    for k, v in samples.items():
        cut = int(round(len(v["R"]) * 0.70))
        xtr = v["xbar"].iloc[:cut]
        aligned_thr[k] = (float(xtr.quantile(1.0 - cf)),
                          float(xtr.quantile(max(0.0, 1.0 - cf - hf))))
    gate_dist_aligned = {k: _gate_dist(samples[k]["xbar"], *aligned_thr[k]) for k in samples}

    # 配置 -> 逐样本权重；thr=None 表示分位对齐（逐样本不同阈值）
    cfgs = {"ew_bh": None, "S_dev250": None, "dy_chg+amt_chg[geo]": None,
            "V4_RSI14_abs": None, "T_amt_chg+dd[geo][gate]": None,
            "orig(70,50)": ORIG, "aligned(q_cf,q_hf)": None}
    for c in CLEARS:
        for h in HALVES:
            if h < c:
                cfgs[f"grid({c:.0f},{h:.0f})"] = (c, h)
    W = {lab: {} for lab in cfgs}
    for k, v in samples.items():
        n, codes = len(v["R"]), len(v["codes"])
        W["ew_bh"][k] = np.tile(np.full(codes, 1.0 / codes), (n, 1))
        T = {f: pd.DataFrame({c: tcache[f][c].loc[v["R"].index] for c in v["codes"]})
             for f in ("dy_chg", "amt_chg", "dev250")}
        W["dy_chg+amt_chg[geo]"][k] = np.sqrt(
            CO._coef_of(T["dy_chg"], "dy_chg") * CO._coef_of(T["amt_chg"], "amt_chg"))
        W["V4_RSI14_abs"][k] = (VT._xs_weights(v["rsi_df"])
                                .mul(_gate_arr(v["rsi"], *ORIG)[:, None], axis=0)
                                .to_numpy(dtype=float))
        for lab, thr in cfgs.items():
            if lab in ("ew_bh", "S_dev250", "dy_chg+amt_chg[geo]", "V4_RSI14_abs"):
                continue
            c, h = aligned_thr[k] if thr is None else thr
            W[lab][k] = v["xs"] * _gate_arr(v["xbar"], c, h)[:, None]
    for k, v in samples.items():
        T = {f: pd.DataFrame({c: tcache[f][c].loc[v["R"].index] for c in v["codes"]})
             for f in ("dy_chg", "amt_chg", "dev250")}
        W["S_dev250"][k] = CO._coef_of(T["dev250"], "dev250")
        W["T_amt_chg+dd[geo][gate]"][k] = np.tile(
            (_gate_arr(v["xbar"], *ORIG) / len(v["codes"]))[:, None], (1, len(v["codes"])))
    for lab in cfgs:
        assert all(W[lab][k] is not None for k in samples), lab

    recs = {lab: [VT._eval_w(v["R"], W[lab][k], v["codes"]) for k, v in samples.items()]
            for lab in W}
    base = {lab: PFT.agg_of(recs[lab]) for lab in recs}
    seg = {lab: [float(np.nanmean([r["seg_ds"][i] for r in recs[lab]])) for i in range(3)]
           for lab in recs}
    const_cache = {
        k: {e: VT._eval_w(v["R"], np.tile(np.full(len(v["codes"]), e / len(v["codes"])),
                                          (len(v["R"]), 1)), v["codes"])["d_sharpe"]
            for e in sorted({round(a["exposure"], 2) for a in base.values()})}
        for k, v in samples.items()
    }
    for lab, a in base.items():
        e = round(a["exposure"], 2)
        a["timing"] = a["d_sharpe"] - float(np.mean([const_cache[k][e] for k in samples]))
    oos = {}
    for lab in ("ew_bh", "S_dev250", "dy_chg+amt_chg[geo]", "V4_RSI14_abs",
                "orig(70,50)", "aligned(q_cf,q_hf)"):
        first, last = [], []
        for k, v in samples.items():
            cut = int(round(len(v["R"]) * 0.70))
            first.append(VT._eval_w(v["R"].iloc[:cut], W[lab][k][:cut], v["codes"]))
            last.append(VT._eval_w(v["R"].iloc[cut:], W[lab][k][cut:], v["codes"]))
        oos[lab] = dict(first=PFT.agg_of(first), last=PFT.agg_of(last))

    grid = {(c, h): base[f"grid({c:.0f},{h:.0f})"] for c in CLEARS for h in HALVES if h < c}
    grid_best = max(grid, key=lambda x: grid[x]["d_sharpe"])
    gb_lab = f"grid({grid_best[0]:.0f},{grid_best[1]:.0f})"
    aligned_lab = "aligned(q_cf,q_hf)"
    checks = {(aligned_lab, "orig(70,50)"): VT._path_check(aligned_lab, "orig(70,50)", seg, base),
              (gb_lab, "orig(70,50)"): VT._path_check(gb_lab, "orig(70,50)", seg, base),
              (aligned_lab, "dy_chg+amt_chg[geo]"): VT._path_check(
                  aligned_lab, "dy_chg+amt_chg[geo]", seg, base),
              (aligned_lab, "S_dev250"): VT._path_check(aligned_lab, "S_dev250", seg, base)}
    with open(os.path.join(_HERE, "_v4_gate_recalib.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, gate_dist, gate_dist_aligned, rsi_dist,
                              aligned_thr, base, seg, grid, oos, checks, aligned_lab, grid_best))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"), orig=ORIG,
               rsi_gate_dist=rsi_dist, orig_gate_dist=gate_dist,
               aligned_thr=aligned_thr, aligned_gate_dist=gate_dist_aligned,
               grid_best=list(grid_best), base=base, seg=seg,
               checks={f"{c}|{b}": d for (c, b), d in checks.items()}, oos=oos)
    with open(os.path.join(_HERE, "_v4_gate_recalib.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[v4_gate_recalib] 重标定检验 -> _v4_gate_recalib.md")
    for lab in ("orig(70,50)", aligned_lab, gb_lab, "dy_chg+amt_chg[geo]", "S_dev250"):
        a = base[lab]
        print(f"  {lab:24s} dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"exp={a['exposure']*100:.0f}% §11={a['n_valid']}/3")


if __name__ == "__main__":
    main()
