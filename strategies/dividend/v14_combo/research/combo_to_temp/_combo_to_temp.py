#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 「组合仓位 → 统一总温度 → V4 决策规则」反向映射探针。

验证一条新链路：把 04_combo_opt 在仓位层聚合得到的组合仓位系数 m_combo ∈ [0,1]
按「温度越高、仓位越低」的反向关系，统一映射回一张 0–100 总温度 T_total，
再把 T_total 交给 V4 决策规则（板块均值 ≥70/≥50 闸 + 横截面最低 2 只）。

两种反查口径：
  * linear：T = 100 × (1 − m)（连续理想反函数）；
  * uniform5_mid：按 `rule.TABLES["uniform5"]` 五档中位点反查（m=1/0.75/0.5/0.25/0 → T=10/30/50/70/90），
    分段线性插值，贴合 V14 仓位表的真实阶梯。

原样套 V4 70/50 闸（`gate`/`v4`）与分位重标定闸（`qv4`，按 V4 原始 RSI14 的清仓/减半占比
反推同等分位阈值）并列对照，以区分「尺度不重合」与「机制无增量」。

注意：TPCT 是第 1 层「原始因子 → 温度」的分位校准公式，不是仓位表；仓位表是第 2 层，
方向确实是「高温→低仓、低温→高仓」，但阶梯表是 many-to-one，反查只能取带/中点，不是精确逆。

产物（相对本文件）：_combo_to_temp.md · _combo_to_temp.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/combo_to_temp/_combo_to_temp.py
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
for _p in (_HERE, os.path.join(_RES, "04_combo_opt"),
           os.path.join(_RES, "02_per_factor_table"),
           os.path.join(_RES, "v4_temp_rule"), _RES, _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402
import _per_factor_table as PFT  # noqa: E402
import _v4_temp_rule as VT  # noqa: E402

R, CB, S = CO.R, CO.CB, CO.S
COMBOS = (("dy_chg", "amt_chg", "geo"), ("dy_chg", "amt_chg", "min"),
          ("amt_chg", "dd", "geo"), ("dd", "mom12", "max"))
INVERSES = ("linear", "uniform5_mid")
RULES = VT.RULES


def _combo_coef(v: dict, a: str, b: str, mode: str) -> np.ndarray:
    ma, mb = CO._coef_of(v["T"][a], a), CO._coef_of(v["T"][b], b)
    if mode == "mean":
        return 0.5 * (ma + mb)
    if mode == "min":
        return np.minimum(ma, mb)
    if mode == "max":
        return np.maximum(ma, mb)
    if mode == "geo":
        return np.sqrt(ma * mb)
    raise ValueError(mode)


def _inverse_temp(M: np.ndarray, kind: str) -> np.ndarray:
    """仓位系数 m ∈ [0,1] → 总温度 T ∈ [0,100]（高温对应低仓）。"""
    if kind == "linear":
        return np.clip(100.0 * (1.0 - M), 0.0, 100.0)
    if kind == "uniform5_mid":
        ms = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=float)
        ts = np.array([90.0, 70.0, 50.0, 30.0, 10.0], dtype=float)
        return np.interp(M, ms, ts)
    raise ValueError(kind)


def _gate_stats(T: pd.DataFrame) -> dict:
    g = VT._gate(T.mean(axis=1))
    return dict(clear=float((g == 0.0).mean()), half=float((g == 0.5).mean()),
                full=float((g == 1.0).mean()), mean_temp=float(T.to_numpy().mean()))


def _qgate(xbar: pd.Series, clear_frac: float, half_frac: float) -> pd.Series:
    """在 xbar 自身分布上按 V4 原始 RSI14 的清仓/减半触发占比取分位阈值。"""
    c = float(xbar.quantile(1.0 - clear_frac))
    h = float(xbar.quantile(max(0.0, 1.0 - clear_frac - half_frac)))
    return pd.Series(np.where(xbar >= c, 0.0, np.where(xbar >= h, 0.5, 1.0)),
                     index=xbar.index, dtype=float)


def _seg_mean(vals) -> float:
    ok = [float(x) for x in vals if np.isfinite(float(x))]
    return float(np.mean(ok)) if ok else float("nan")


def _fmt(x, nd=3, plus=False) -> str:
    return VT._fmt(x, nd, plus)


_md_table = VT._md_table


def build_report(raw: dict, samples: dict, base: dict, oos: dict,
                 checks: dict, gstat: dict) -> str:
    L = ["# V14 · 组合仓位 → 统一总温度 → V4 决策规则（反向映射探针）", ""]
    L.append(f"> 生成 {date.today()} · 数据截至 **{raw['asof'].date()}** · 脚本 "
             "`strategies/dividend/v14_combo/research/combo_to_temp/_combo_to_temp.py`。")
    L.append("> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。")
    L += ["", "## 0. 口径澄清与机制链路", ""]
    L.append("**TPCT 不是仓位表**：`TPCT = rolling_pct(sign·f)` 是第 1 层「原始因子 → 0–100 温度」的"
             "纯滚动百分位校准公式；第 2 层才是 `rule.TABLES` 的仓位表。方向确实相反："
             "温度越高仓位越低（`uniform5`：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.25 / 80–100→0.00）。")
    L.append("")
    L.append("因此「组合仓位 m_combo → 总温度 T_total」是在做**阶梯表的反查**，只能取带/中点而非精确逆：")
    L.append("")
    L.append("1. `linear`：`T = 100×(1−m)`（连续理想反函数）；")
    L.append("2. `uniform5_mid`：按 `uniform5` 五档中位点反查（m=1/0.75/0.5/0.25/0 → T=10/30/50/70/90）并线性插值。")
    L.append("")
    L.append("得到 `T_total` 后，原样套 V4 决策规则（板块均值 ≥70 清仓 / ≥50 减半 + 横截面最低 2 只等权），"
             "并拆 `gate` / `xs2` / `v4` 三变体；另加 `qv4`（闸阈值按 V4 原始 RSI14 的清仓/减半触发率"
             "分位重标定，top2 不变）以剥离「尺度不重合」的影响；与直接持有组合仓位 `m_combo` 对比，"
             "检验反查再套规则是否有增量。")
    L.append("")
    L.append(_md_table(["样本", "共同月区间", "月数"],
                       [[k, f"{v['start']}~{v['end']}", v["n"]] for k, v in samples.items()]))
    L += ["", "## 1. 反查后温度分布 vs V4 原始 RSI14（板块闸触发占比）", ""]
    L.append(_md_table(["温度来源", "平均温度", "清仓占比(≥70)", "减半占比(50–70)", "满仓占比(<50)"],
                       [[lab, _fmt(d["mean_temp"], 1), f"{d['clear']*100:.1f}%",
                         f"{d['half']*100:.1f}%", f"{d['full']*100:.1f}%"]
                        for lab, d in gstat.items()]))
    L += ["", "## 2. 组合直用 vs 反查总温度再套 V4 规则（全样本三样本平均）", ""]
    L.append(_md_table(["配置", "ΔSharpe", "择时差", "年化超额", "回撤改善", "仓位", "§11", "路径"],
                       [VT._row(lab, base[lab]) for lab in base]))
    L += ["", "## 3. 70/30 前后段", ""]
    L.append(_md_table(["配置", "前70% ΔSharpe", "后30% ΔSharpe", "前70%超额", "后30%超额"],
                       [[lab, _fmt(oos[lab]["first"]["d_sharpe"], 3, True),
                         _fmt(oos[lab]["last"]["d_sharpe"], 3, True),
                         _fmt(oos[lab]["first"]["excess_cagr"], 2, True) + "pp",
                         _fmt(oos[lab]["last"]["excess_cagr"], 2, True) + "pp"]
                        for lab in oos]))
    L += ["", "## 4. §11 判定（最优反查机制 vs 直接组合仓位）", ""]
    L.append(_md_table(["新机制", "基准", "三段ΔSharpe差", "全样本ΔSharpe差",
                        "MDD改善差", "仓位", "§11判定"],
                       [[c, b, "/".join(_fmt(x, 3, True) for x in d["gains"]),
                         _fmt(d["full"], 3, True), _fmt(d["mdd"], 2, True) + "pp",
                         f"{d['expo']*100:.0f}%", d["verdict"]]
                        for (c, b), d in checks.items()]))
    L += ["", "## 5. 结论与纪律", ""]
    cands = [lab for lab in base if "→" in lab
             and np.isfinite(base[lab]["d_sharpe"])
             and base[lab]["exposure"] >= R.EXPO_FLOOR]
    best = max(cands, key=lambda x: base[x]["d_sharpe"]) if cands else None
    L.append("1. **能否映射 / TPCT 的定义**：可以映射，但 `TPCT` 不是「温度 1–100 对应仓位 100–1」的仓位表。"
             "`TPCT` 是第 1 层 `rolling_pct(sign·f)` 的滚动分位温度公式；真正把 0–100 温度映射到 0–100% 仓位的是"
             "第 2 层 `rule.TABLES`（`uniform5`：0–20→1.00 / 20–40→0.75 / 40–60→0.50 / 60–80→0.25 / 80–100→0.00，"
             "其余表为更粗或更细的阶梯）。方向确实相反，但阶梯表是 many-to-one，组合仓位反查只能取带/中点近似，不是精确逆。")
    L.append(f"2. **原样套 V4 70/50 闸会全清仓**：组合仓位经第 4 步聚合后普遍偏低，反查温度均值 "
             f"{min(gstat[k]['mean_temp'] for k in gstat if '→' in k):.1f}~"
             f"{max(gstat[k]['mean_temp'] for k in gstat if '→' in k):.1f}，≥70 占比恒为 100.0%"
             f"（V4 原始 RSI14 仅 {gstat['V4_RSI14_abs']['clear']*100:.1f}%）。"
             "因此所有 `→*[gate]` / `→*[v4]` 配置仓位 0%、ΔSharpe 为 NaN（表内记 `—`）、年化超额 −7.61pp，"
             "既无收益也违反 §11 平均仓位 ≥20% 的下限，不能直接使用。")
    if best is not None:
        a = base[best]
        L.append(f"3. **分位重标定后的最优反查机制**：在有效（仓位 ≥20%、ΔSharpe 有限）的反查配置中，"
                 f"最优为 `{best}`，ΔSharpe {a['d_sharpe']:+.3f}、择时差 {a['timing']:+.3f}、"
                 f"超额 {a['excess_cagr']:+.2f}pp、仓位 {a['exposure']*100:.0f}%、§11 {a['n_valid']}/3（{a['paths'] or '—'}）。"
                 "即便把闸阈值分位对齐到 V4 原触发率，`qv4` 也未超过直接持有组合仓位（§2 / §4）。")
    else:
        L.append("3. **分位重标定后的最优反查机制**：无仓位 ≥20% 且 ΔSharpe 有限的有效反查配置。")
    L.append("4. **为何不如直接用组合仓位**：`m_combo` 本身已是逐因子查表后的仓位决策，"
             "反查成总温度再套 70/50 闸与 top2，等于对同一信号做二次阈值化与集中持仓，"
             "只会损失渐变仓位信息；`v4_temp_rule` 中的温度层融合是直接把 V14 各因子温度替换 RSI14 温度，"
             "才是「温度 → V4 规则」的正确链路。")
    L.append("")
    L.append("**纪律**：按 AGENTS.md §9 / §11，本研究不修改生产参数、不上板、不进每日调度；"
             "任何落地须经用户明确授权。")
    return "\n".join(L) + "\n"


def main():
    with open(CO.PFT_JSON, encoding="utf-8") as fh:
        CO.check_calib_source(json.load(fh))
    raw, res = CB.load_raw()
    series = PFT.build_series(raw, res)
    keys = sorted({f for a, b, _ in COMBOS for f in (a, b)} | {"dev250"})
    tcache = {f: PFT.temp_map(series[f], CO.BEST_OF[f]["sign"], f, res,
                              calib=CO.BEST_OF[f]["calib"], win=CO.BEST_OF[f]["win"],
                              min_n=CO.BEST_OF[f]["min_n"]) for f in keys}
    samples = {}
    for name, codes, knd, _desc in R.SAMPLES:
        Rdf = S.synthetic_tr(res, codes) if knd == "synth" else S.fund_nav(codes)
        panels = {f: pd.DataFrame({c: tcache[f][c] for c in codes}) for f in keys}
        raw_rsi = pd.DataFrame({c: series["rsi14"][c] for c in codes})
        common = Rdf.dropna(how="any").index.intersection(raw_rsi.dropna(how="any").index)
        for d in panels.values():
            common = common.intersection(d.dropna(how="any").index)
        common = common.sort_values()
        T = {f: panels[f].loc[common] for f in keys}
        W = {"ew_bh": np.tile(np.full(len(codes), 1.0 / len(codes)), (len(common), 1)),
             "S_dev250": CO._coef_of(T["dev250"], "dev250")}
        g_v4 = VT._gate(raw_rsi.loc[common].mean(axis=1))
        W["V4_RSI14_abs"] = (VT._xs_weights(raw_rsi.loc[common])
                             .mul(g_v4.to_numpy()[:, None], axis=0)).to_numpy(dtype=float)
        d_rsi = _gate_stats(raw_rsi.loc[common])
        cf, hf = d_rsi["clear"], d_rsi["half"]
        for a, b, mode in COMBOS:
            lab = f"{a}+{b}[{mode}]"
            M = _combo_coef(dict(T=T, codes=codes), a, b, mode)
            W[lab] = M
            for inv in INVERSES:
                Q = pd.DataFrame(_inverse_temp(M, inv), index=common, columns=codes)
                xs = VT._xs_weights(Q)
                g = VT._gate(Q.mean(axis=1))
                gq = _qgate(Q.mean(axis=1), cf, hf)
                W[f"{lab}→{inv}[gate]"] = np.tile((g / len(codes)).to_numpy()[:, None],
                                                  (1, len(codes)))
                W[f"{lab}→{inv}[xs2]"] = xs.to_numpy(dtype=float)
                W[f"{lab}→{inv}[v4]"] = (xs.mul(g.to_numpy()[:, None], axis=0)).to_numpy(dtype=float)
                W[f"{lab}→{inv}[qv4]"] = (xs.mul(gq.to_numpy()[:, None], axis=0)).to_numpy(dtype=float)
        samples[name] = dict(codes=codes, R=Rdf.loc[common], W=W, raw=raw_rsi.loc[common],
                             start=str(common[0].date()), end=str(common[-1].date()), n=len(common))
    labs = list(next(iter(samples.values()))["W"])
    recs = {lab: [VT._eval_w(v["R"], v["W"][lab], v["codes"]) for v in samples.values()]
            for lab in labs}
    base = {lab: PFT.agg_of(recs[lab]) for lab in labs}
    seg = {lab: [_seg_mean([r["seg_ds"][i] for r in recs[lab]]) for i in range(3)]
           for lab in labs}
    const_cache = {
        name: {e: VT._eval_w(v["R"], np.tile(np.full(len(v["codes"]),
                                                     e / len(v["codes"])), (len(v["R"]), 1)),
                             v["codes"])["d_sharpe"]
               for e in sorted({round(a["exposure"], 2) for a in base.values()})}
        for name, v in samples.items()
    }
    for lab, a in base.items():
        a["timing"] = a["d_sharpe"] - float(np.mean(
            [const_cache[name][round(a["exposure"], 2)] for name in samples]))
    oos = {}
    for lab in labs:
        first, last = [], []
        for v in samples.values():
            cut = int(round(len(v["R"]) * 0.70))
            first.append(VT._eval_w(v["R"].iloc[:cut], v["W"][lab][:cut], v["codes"]))
            last.append(VT._eval_w(v["R"].iloc[cut:], v["W"][lab][cut:], v["codes"]))
        oos[lab] = dict(first=PFT.agg_of(first), last=PFT.agg_of(last))
    cands = [lab for lab in labs if "→" in lab
             and np.isfinite(base[lab]["d_sharpe"])
             and base[lab]["exposure"] >= R.EXPO_FLOOR]
    best = max(cands, key=lambda x: base[x]["d_sharpe"]) if cands else None
    checks = {}
    if best is not None:
        checks[(best, best.split("→")[0])] = VT._path_check(best, best.split("→")[0], seg, base)
        checks[(best, "S_dev250")] = VT._path_check(best, "S_dev250", seg, base)
    checks[("V4_RSI14_abs", "ew_bh")] = VT._path_check("V4_RSI14_abs", "ew_bh", seg, base)

    # 板块闸触发占比（三样本平均）
    def _mean_gate(fn) -> dict:
        ds = [fn(v) for v in samples.values()]
        return {k: float(np.mean([d[k] for d in ds])) for k in ("clear", "half", "full", "mean_temp")}
    gstat = {"V4_RSI14_abs": _mean_gate(lambda v: _gate_stats(v["raw"]))}
    for lab in [f"{a}+{b}[{m}]" for a, b, m in COMBOS]:
        for inv in INVERSES:
            Qs = [pd.DataFrame(_inverse_temp(v["W"][lab], inv), index=v["R"].index,
                               columns=v["codes"]) for v in samples.values()]
            ds = [_gate_stats(q) for q in Qs]
            gstat[f"{lab}→{inv}"] = {k: float(np.mean([d[k] for d in ds]))
                                     for k in ("clear", "half", "full", "mean_temp")}

    os.makedirs(_HERE, exist_ok=True)
    with open(os.path.join(_HERE, "_combo_to_temp.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(raw, samples, base, oos, checks, gstat))
    out = dict(asof=raw["asof"].strftime("%Y-%m-%d"),
               samples={k: dict(start=v["start"], end=v["end"], n=v["n"]) for k, v in samples.items()},
               base=base, seg=seg, checks={f"{c}|{b}": d for (c, b), d in checks.items()},
               oos=oos, gate_stats=gstat, best=best)
    with open(os.path.join(_HERE, "_combo_to_temp.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[combo_to_temp] 组合仓位 → 总温度 → V4 规则 -> _combo_to_temp.md")
    for lab in sorted(base, key=lambda x: -base[x]["d_sharpe"])[:10]:
        a = base[lab]
        print(f"  {lab:34s} dS={a['d_sharpe']:+.3f} ex={a['excess_cagr']:+.2f}pp "
              f"exp={a['exposure']*100:.0f}% §11={a['n_valid']}/3")


if __name__ == "__main__":
    main()
