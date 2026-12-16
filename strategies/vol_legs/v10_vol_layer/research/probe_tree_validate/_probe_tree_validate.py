# -*- coding: utf-8 -*-
"""决策树终版验证：健康→5/15 · 饱和→LOWQ · 深低→非对称。

用户定的决策树（2026-12-14）：
  诊断 `ratio = 15% ÷ vol中位`
  · 健康 0.55~1.0  → 5/15（不动）
  · 饱和 ≥1.0      → LOWQ（vol25 分位锚）
  · 深低 ≤0.55     → 非对称：趋势档 = 0.95×vol中位，震荡档 5%

本探针只做一件事：**证明这条树不是过拟合**。三重检验：

  A. 分段验证：把样本均分 4 段，逐段比「决策树方案 − 现行生产」。若只在某一段赢，
     就是窗口效应（恒科 18%/3% 的教训）。
  B. 参数邻域：把方案的关键参数上下挪动（LOWQ 分位 20/25/30/35；深低倍数 0.85~1.05×）。
     稳健方案应该整片为正；只有一个点有效 = 过拟合。
  C. 滚动窗口：长样本腿做 10 年滚动窗口（每 2 年移动），看方案的段内胜率。

对比基准用**当前生产配置**：恒科 20%/5%，其余 15%/5%。
口径：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300。
只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_tree_validate.md`（本目录）。
"""
import importlib.util
import io
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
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

OUT = os.path.join(_HERE, "_probe_tree_validate.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W, CUT = 300, 0.60
MED_WIN = 756
BASE_TV, BASE_LOW = 0.15, 0.05
PROD = {"hkt": (0.20, 0.05)}     # 当前生产逐腿覆盖（TV_BY_LEG）
N_SEG = 4                        # 分段验证的段数
ROLL_WIN = 2520                  # 滚动窗口 10 年
ROLL_STEP = 504                  # 每 2 年移动


# ----------------------------------------------------------------- 基础
def run_tv(px, sig, vol, tv_s):
    """与生产逐位一致：仓位按 sig 日历对齐，再 ffill 到 px 日历，T+1 滞后。"""
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def ctx(leg):
    px = pt.vl.load_nav(leg)
    sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
    n = len(px)
    vmed = float(vol.dropna().median())
    ratio = BASE_TV / vmed
    diag = "饱和" if ratio >= 1.0 else ("深度低仓" if ratio <= 0.55 else "健康")
    return dict(leg=leg, px=px, sig=sig, vol=vol, fast=fast, n=n,
                vmed=vmed, ratio=ratio, diag=diag)


def tv_fixed(c, hi, lo):
    return pd.Series(np.where(c["fast"], float(hi), float(lo)), index=c["px"].index)


def tv_lowq(c, q=0.25):
    """LOWQ：TV 锚在本腿 vol 的 q 分位（默认 25）。趋势档 1×、震荡档 0.5×，带 clip。"""
    base = tv_fixed(c, BASE_TV, BASE_LOW)
    lq = c["vol"].reindex(c["px"].index).rolling(MED_WIN, min_periods=252).quantile(q)
    v = pd.Series(np.where(c["fast"], np.clip(lq, 0.025, 0.60),
                           np.clip(0.5 * lq, 0.015, 0.30)), index=c["px"].index)
    return v.where(lq.notna(), base)


def tv_asym(c, mult=0.95):
    """深低派生：趋势档 = mult × vol中位（比值→mult），震荡档保留基准 5%。"""
    hi = float(np.clip(mult * c["vmed"], 0.03, 0.60))
    return tv_fixed(c, hi, BASE_LOW)


def prod_tv(c):
    hi, lo = PROD.get(c["leg"], (BASE_TV, BASE_LOW))
    return tv_fixed(c, hi, lo)


def nav_of(c, tv_s):
    return run_tv(c["px"], c["sig"], c["vol"], tv_s)[0]


def sharpe(x):
    v = pt.perf(x)["sharpe"]
    return float(v) if np.isfinite(v) else -9.0


def seg_bounds(n, k):
    """预热后样本均分 k 段的边界（含首尾）。"""
    edges = [W + int((n - W) * i / k) for i in range(k + 1)]
    edges[-1] = n
    return edges


def seg_sharpes(nav, k=N_SEG):
    edges = seg_bounds(len(nav), k)
    return [sharpe(nav.iloc[edges[i]:edges[i + 1]]) for i in range(k)]


def full_q(nav):
    """全样本 / 后段 40% 的夏普。`CUT=0.60` 是预热后的**比例**，要换算成行号。"""
    n = len(nav)
    cut = W + int((n - W) * CUT)
    return sharpe(nav.iloc[W:]), sharpe(nav.iloc[cut:])


# ----------------------------------------------------------------- 主流程
def main():
    C = {leg: ctx(leg) for leg in LEGS}
    plan, prod = {}, {}
    for leg in LEGS:
        c = C[leg]
        prod[leg] = nav_of(c, prod_tv(c))
        if c["diag"] == "健康":
            plan[leg] = ("5/15（不动）", nav_of(c, tv_fixed(c, BASE_TV, BASE_LOW)))
        elif c["diag"] == "饱和":
            plan[leg] = ("LOWQ q25", nav_of(c, tv_lowq(c)))
        else:
            hi, _ = (float(np.clip(0.95 * c["vmed"], 0.03, 0.60)), BASE_LOW)
            plan[leg] = (f"非对称 {hi:.0%}/5%", nav_of(c, tv_asym(c)))

    lines = [
        "# V10 · 决策树终版验证（健康→5/15 · 饱和→LOWQ · 深低→非对称）", "",
        "> 基准 = **当前生产配置**（恒科 20%/5%，其余 15%/5%）。"
        "口径：ER 0.40/0.30 · 死区 10pp+5日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300。", "",
        "## 0. 决策树落地表", "",
        "| 腿 | vol中位 | ratio | 诊断 | 决策树方案 | 具体档位 |",
        "|---|---:|---:|---|---|---|",
    ]
    for leg in LEGS:
        c = C[leg]
        if c["diag"] == "健康":
            detail = "趋势 15% / 震荡 5%"
        elif c["diag"] == "饱和":
            detail = "动态（vol25 分位锚，趋势 1×、震荡 0.5×）"
        else:
            detail = f"趋势 {np.clip(0.95 * c['vmed'], 0.03, 0.60):.0%} / 震荡 5%（0.95×vol中位）"
        lines.append(f"| {LEG_NAMES[leg]} | {c['vmed']:.1%} | {c['ratio']:.2f} | "
                     f"**{c['diag']}** | {plan[leg][0]} | {detail} |")

    # ---- A. 分段验证 ----
    lines += ["", "## A. 分段验证（均分 4 段，逐段夏普：决策树 vs 现行）", "",
              "> 判据：至少 3/4 段为正，才算「不是某一段的运气」。"
              "恒科 18%/3% 的教训就是只看后段。", "",
              "| 腿 | 诊断 | 方案 | 现行 全/后 | 方案 全/后 | "
              + " | ".join(f"段{i + 1}" for i in range(N_SEG))
              + " | 正段数 |",
              "|---|---|---|---:|---:|" + "---:|" * N_SEG + "---:|"]
    seg_pos = {}
    for leg in LEGS:
        c = C[leg]
        pf, pq = full_q(prod[leg])
        nf, nq = full_q(plan[leg][1])
        ps, ns = seg_sharpes(prod[leg]), seg_sharpes(plan[leg][1])
        diffs = [ns[i] - ps[i] for i in range(N_SEG)]
        pos = sum(1 for d in diffs if d > 0)
        seg_pos[leg] = (pos, diffs)
        cells = " | ".join(f"{d:+.2f}" for d in diffs)
        lines.append(f"| {LEG_NAMES[leg]} | {c['diag']} | {plan[leg][0]} | "
                     f"{pf:.2f}/{pq:.2f} | **{nf:.2f}/{nq:.2f}** | {cells} | **{pos}/{N_SEG}** |")

    # ---- B. 参数邻域 ----
    lines += ["", "## B. 参数邻域（稳健方案应整片为正；只有一个点好 = 过拟合）", "",
              "### B1. 饱和腿：LOWQ 的分位选择（20 / 25 / 30 / 35）", "",
              "| 腿 | 分位 | 全夏普 | 后段夏普 | 段内为正 | 平均仓位 |",
              "|---|---:|---:|---:|---:|---:|"]
    lowq_grid = {}
    for leg in LEGS:
        c = C[leg]
        if c["diag"] != "饱和":
            continue
        lowq_grid[leg] = {}
        ps = seg_sharpes(prod[leg])
        for q in (0.20, 0.25, 0.30, 0.35):
            tv_s = tv_lowq(c, q)
            nv = nav_of(c, tv_s)
            f, qq = full_q(nv)
            ns = seg_sharpes(nv)
            pos = sum(1 for i in range(N_SEG) if ns[i] - ps[i] > 0)
            _, st = run_tv(c["px"], c["sig"], c["vol"], tv_s)
            lowq_grid[leg][q] = dict(f=f, q=qq, pos=pos)
            star = " ←" if q == 0.25 else ""
            lines.append(f"| {LEG_NAMES[leg]} | q{q:.0%} | {f:.2f} | {qq:.2f} | "
                         f"{pos}/{N_SEG} | {float(st.iloc[W:].mean()):.0%} |{star}")
        lines.append("")

    lines += ["### B2. 深低腿：非对称档的倍数（0.85~1.05 × vol中位）", "",
              "| 腿 | 倍数 | 趋势档 | 全夏普 | 后段夏普 | 段内为正 |",
              "|---|---:|---:|---:|---:|---:|"]
    asym_grid = {}
    for leg in LEGS:
        c = C[leg]
        if c["diag"] != "深度低仓":
            continue
        asym_grid[leg] = {}
        ps = seg_sharpes(prod[leg])
        for m in (0.85, 0.90, 0.95, 1.00, 1.05):
            tv_s = tv_asym(c, m)
            nv = nav_of(c, tv_s)
            f, qq = full_q(nv)
            ns = seg_sharpes(nv)
            pos = sum(1 for i in range(N_SEG) if ns[i] - ps[i] > 0)
            hi = float(np.clip(m * c["vmed"], 0.03, 0.60))
            asym_grid[leg][m] = dict(f=f, q=qq, pos=pos, hi=hi)
            star = " ←" if m == 0.95 else ""
            lines.append(f"| {LEG_NAMES[leg]} | {m:.2f}× | {hi:.0%} | {f:.2f} | {qq:.2f} | "
                         f"{pos}/{N_SEG} |{star}")
        lines.append("")

    # ---- C. 滚动窗口 ----
    lines += ["## C. 滚动窗口（10 年窗 / 每 2 年移动，长样本腿）", "",
              "> ⚠ **重叠窗不是独立证据**：步长 2 年、窗长 10 年，相邻窗共享 8 年。"
              "6 个窗的独立信息量只有样本长度 ÷ 窗长 ≈ 2 个。"
              "「6/6 为正」不能读成 6 次独立验证，判定一律以 §A 的不重叠块为准"
              "（详见 `../probe_lowq_edge/`）。", "",
              "| 腿 | 窗口（起~止） | 现行 段内夏普 | 方案 段内夏普 | 差 |",
              "|---|---|---:|---:|---:|"]
    roll_pos = {}
    for leg in LEGS:
        c = C[leg]
        n = c["n"]
        if n - W < ROLL_WIN + ROLL_STEP:      # 样本太短，跳过
            roll_pos[leg] = None
            continue
        wins = []
        start = W
        while start + ROLL_WIN <= n:
            end = start + ROLL_WIN
            a = sharpe(prod[leg].iloc[start:end])
            b = sharpe(plan[leg][1].iloc[start:end])
            wins.append((c["px"].index[start].date(), c["px"].index[end - 1].date(), a, b, b - a))
            start += ROLL_STEP
        roll_pos[leg] = wins
        for d0, d1, a, b, dd in wins:
            lines.append(f"| {LEG_NAMES[leg]} | {d0}~{d1} | {a:.2f} | {b:.2f} | {dd:+.2f} |")
    lines.append("")

    # ---- 结论 ----
    def verdict(leg):
        c = C[leg]
        pos, diffs = seg_pos[leg]
        nf, _ = full_q(plan[leg][1])
        pf, _ = full_q(prod[leg])
        if c["diag"] == "健康":
            return "不适用（方案=现行）", True
        ok_seg = pos >= 3
        ok_full = nf >= pf - 0.02
        return f"段内 {pos}/{N_SEG}", ok_seg and ok_full

    lines += ["## 结论", "",
              "| 腿 | 诊断 | 分段胜率 | 全样本 | 判定 |", "|---|---|---|---:|---|"]
    pass_legs = []
    for leg in LEGS:
        c = C[leg]
        v, ok = verdict(leg)
        pf, pq = full_q(prod[leg])
        nf, nq = full_q(plan[leg][1])
        lines.append(f"| {LEG_NAMES[leg]} | {c['diag']} | {v} | {pf:.2f}→{nf:.2f} | "
                     f"{'✅ 稳健' if ok else '❌ 不稳健'} |")
        if ok and c["diag"] != "健康":
            pass_legs.append(leg)

    lines += ["", f"1. **通过双段/分段验证的腿：{len(pass_legs)} 条** —— "
              f"{'、'.join(LEG_NAMES[l] for l in pass_legs) if pass_legs else '无'}。"]
    idx = 2
    for leg in LEGS:
        c = C[leg]
        if c["diag"] == "饱和" and leg in lowq_grid:
            g = lowq_grid[leg]
            pos_all = all(v["pos"] >= 3 for v in g.values())
            lines.append(f"{idx}. **{LEG_NAMES[leg]} LOWQ 邻域**：q20/q25/q30/q35 的后段夏普 "
                         f"{g[0.20]['q']:.2f}/{g[0.25]['q']:.2f}/{g[0.30]['q']:.2f}/{g[0.35]['q']:.2f}；"
                         f"段内为正 {[g[q]['pos'] for q in sorted(g)]}；"
                         f"全样本夏普 {g[0.20]['f']:.2f}/{g[0.25]['f']:.2f}/"
                         f"{g[0.30]['f']:.2f}/{g[0.35]['f']:.2f} —— "
                         f"{'邻域整片过 3/4 段' if pos_all else '有分位不达 3/4 段，需警惕过拟合'}。")
            idx += 1
        if c["diag"] == "深度低仓" and leg in asym_grid:
            g = asym_grid[leg]
            ms = sorted(g)
            q_txt = "/".join(f"{g[m]['q']:.2f}" for m in ms)
            pos_txt = [g[m]["pos"] for m in ms]
            allok = all(v["pos"] >= 3 for v in g.values())
            lines.append(f"{idx}. **{LEG_NAMES[leg]} 非对称邻域**：0.85/0.90/0.95/1.00/1.05× 的后段夏普 "
                         f"{q_txt}；段内为正 {pos_txt} —— "
                         f"{'邻域整片过线' if allok else '仅个别倍数过线，档位敏感'}。")
            idx += 1
    lines += ["", "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for leg in LEGS:
        c = C[leg]
        pf, pq = full_q(prod[leg])
        nf, nq = full_q(plan[leg][1])
        pos, diffs = seg_pos[leg]
        print(f"{LEG_NAMES[leg]:8s} {c['diag']:5s} {plan[leg][0]:16s} "
              f"全 {pf:.2f}→{nf:.2f} 后 {pq:.2f}→{nq:.2f} 段内 {pos}/{N_SEG} "
              f"[{' '.join(f'{d:+.2f}' for d in diffs)}]")


if __name__ == "__main__":
    main()
