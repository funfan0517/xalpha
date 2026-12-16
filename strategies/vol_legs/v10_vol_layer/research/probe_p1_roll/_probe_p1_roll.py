# -*- coding: utf-8 -*-
"""P1「TV = 0.95 × 本腿 vol中位」的可实盘版检验：滚动中位 + 样本外校准。

用户看 `probe_sat_fix` 的后段矩阵觉得 P1 不错，但那里 `vmed = vol.dropna().median()`
用的是**全样本中位**（`_probe_sat_fix.py:82`），等于拿未来波动给过去定档，有前视偏差。
本探针把 P1 拆成三种口径：

  P1-full   ：全样本 vol 中位定一个固定 TV —— 复现截图，但含前视，仅作上界参照。
  P1-roll   ：TV = m × 本腿 trailing 3 年滚动 vol 中位（只用已发生数据），逐日更新。
  P1-oos    ：只用前 60% 样本定一个固定 TV，拿到后 40% 用 —— 真正的样本外检验。

另做 m=0.85/0.90/0.95/1.00/1.05 倍数邻域，确认 0.95 是不是挑出来的甜点。

口径：ER 0.40/0.30 滞回 · 死区 10pp+5 日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300。
基准 = 当前生产（恒科 20%/5%，其余 15%/5%）。
只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_p1_roll.md`（本目录）。
"""
import importlib.util
import io
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_PTVL = os.path.join(_RES, "probe_tv_level")
_sf = importlib.util.spec_from_file_location("ptvl", os.path.join(_PTVL, "_probe_tv_level.py"))
pt = importlib.util.module_from_spec(_sf)
sys.modules["ptvl"] = pt
_sf.loader.exec_module(pt)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_p1_roll.md")
W, CUT = 300, 0.60
MED_WIN = 756
BASE_TV, BASE_LOW = 0.15, 0.05
PROD = {"hkt": (0.20, 0.05)}
MULTS = (0.85, 0.90, 0.95, 1.00, 1.05)
LEGS = pt.LEGS


def sharpe(x):
    v = pt.perf(x)["sharpe"]
    return float(v) if np.isfinite(v) else -9.0


def perf_of(nav):
    return pt.perf(nav.iloc[W:])


def pvalue(t, k):
    if not np.isfinite(t):
        return float("nan")
    try:
        from scipy import stats
        return float(2 * stats.t.sf(abs(t), k - 1))
    except ImportError:
        return float("nan")


def bh_adjust(pvals):
    m = len(pvals)
    order = sorted(pvals, key=lambda k: pvals[k])
    out, prev = {}, 1.0
    for rank in range(m, 0, -1):
        leg = order[rank - 1]
        q = 1.0 if not np.isfinite(pvals[leg]) else pvals[leg] * m / rank
        prev = min(prev, q)
        out[leg] = prev
    return out


def ctx(leg):
    px = pt.vl.load_nav(leg)
    sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
    return dict(leg=leg, px=px, sig=sig, vol=vol, fast=fast, n=len(px),
                vmed=float(vol.dropna().median()))


def tv_fixed(c, hi, lo=BASE_LOW):
    return pd.Series(np.where(c["fast"], float(hi), float(lo)), index=c["px"].index)


def prod_tv(c):
    hi, lo = PROD.get(c["leg"], (BASE_TV, BASE_LOW))
    return tv_fixed(c, hi, lo)


def tv_p1_full(c, mult=0.95):
    hi = float(np.clip(mult * c["vmed"], 0.05, 0.60))
    return tv_fixed(c, hi)


def tv_p1_roll(c, mult=0.95):
    base = tv_fixed(c, BASE_TV, BASE_LOW)
    med = c["vol"].rolling(MED_WIN, min_periods=252).median()
    hi = (mult * med).clip(0.05, 0.60)
    v = pd.Series(np.where(c["fast"], hi.to_numpy(), BASE_LOW), index=c["px"].index)
    return v.where(med.notna(), base)


def tv_p1_oos(c, mult=0.95):
    """前 60%（预热后）定档，后 40% 使用；早期用默认档兜底。"""
    cut = W + int((c["n"] - W) * CUT)
    vmed = float(c["vol"].iloc[W:cut].dropna().median())
    hi = float(np.clip(mult * vmed, 0.05, 0.60))
    out = tv_fixed(c, BASE_TV, BASE_LOW)
    tail = tv_fixed(c, hi, BASE_LOW)
    out.iloc[cut:] = tail.iloc[cut:]
    return out


def run(c, tv_s):
    return pt.run_tv(c["leg"], tv_s, c["vol"])


def block_diffs(nav_a, nav_b, k, start=None, end=None):
    """不重叠块；默认预热后全样本，也可指定 [start,end) 做样本外段。"""
    lo = W if start is None else start
    hi = len(nav_a) if end is None else end
    edges = [lo + int((hi - lo) * i / k) for i in range(k + 1)]
    edges[-1] = hi
    return [sharpe(nav_b.iloc[edges[i]:edges[i + 1]])
            - sharpe(nav_a.iloc[edges[i]:edges[i + 1]]) for i in range(k)]


def tstat(d):
    a = np.asarray(d, dtype=float)
    sd = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(a.mean() / (sd / math.sqrt(len(a))))


def main():
    C = {leg: ctx(leg) for leg in LEGS}
    prod = {}
    for leg in LEGS:
        prod[leg], _ = run(C[leg], prod_tv(C[leg]))

    lines = [
        "# V10 · P1 校准 TV 的可实盘版检验（滚动中位 + 样本外）", "",
        "> 用户看 `probe_sat_fix` 后段矩阵觉得 P1（`TV=0.95×本腿vol中位`）不错。"
        "但那里用的是**全样本中位**（`_probe_sat_fix.py:82`），含前视。", "",
        "> 口径：ER 0.40/0.30 · 死区 10pp+5日 · T+1 · 成本 0.1% · 空仓 1.40% · 预热 300。"
        "基准 = 当前生产（恒科 20%/5%，其余 15%/5%）。", "",
        "## 0. 截图里的 P1 是什么", "",
        "| 腿 | vol中位 | P1 趋势档 | 与默认 15% 比 |",
        "|---|---:|---:|---|",
    ]
    for leg in LEGS:
        c = C[leg]
        hi = float(np.clip(0.95 * c["vmed"], 0.05, 0.60))
        direction = "降 TV（饱和）" if hi < BASE_TV - 1e-9 else (
            "抬 TV（深低）" if hi > BASE_TV + 1e-9 else "≈ 不变")
        lines.append(f"| {pt.LEG_NAMES[leg]} | {c['vmed']:.1%} | {hi:.1%} | {direction} |")
    lines += ["", "> P1-full 是全样本中位定档，含前视，只作上界；P1-roll 才是可实盘版本。", ""]

    # ---- A. 三种口径同尺对比 ----
    lines += ["## A. P1 三种口径 vs 当前生产（全/后段夏普 · 回撤 · 仓位）", "",
              "| 腿 | 现行 全/后 | P1-full 全/后（前视） | P1-roll 全/后（可实盘） | "
              "roll 仓位 | roll 回撤 | roll 8块正 | t | p | BH q |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    roll_nav, roll_p, roll_t, roll_pos8 = {}, {}, {}, {}
    for leg in LEGS:
        c = C[leg]
        nav_f, _ = run(c, tv_p1_full(c))
        nav_r, st = run(c, tv_p1_roll(c))
        roll_nav[leg] = nav_r
        d = block_diffs(prod[leg], nav_r, 8)
        t = tstat(d)
        roll_p[leg] = pvalue(t, 8)
        roll_t[leg] = t
        roll_pos8[leg] = sum(1 for x in d if x > 0)
        cut = W + int((c["n"] - W) * CUT)
        pf, pq = sharpe(prod[leg].iloc[W:]), sharpe(prod[leg].iloc[cut:])
        ff, fq = sharpe(nav_f.iloc[W:]), sharpe(nav_f.iloc[cut:])
        rf, rq = sharpe(nav_r.iloc[W:]), sharpe(nav_r.iloc[cut:])
        lines.append(f"| {pt.LEG_NAMES[leg]} | {pf:.2f}/{pq:.2f} | {ff:.2f}/{fq:.2f} | "
                     f"{rf:.2f}/{rq:.2f} | {float(st.iloc[W:].mean()):.0%} | "
                     f"{perf_of(nav_r)['mdd']:.2%} | {roll_pos8[leg]}/8 | {t:+.2f} | "
                     f"{roll_p[leg]:.3f} | — |")
    q_roll = bh_adjust(roll_p)
    pending = [i for i, s in enumerate(lines) if s.endswith(" | — |")]
    for i, leg in zip(pending, LEGS):
        lines[i] = lines[i].replace(" | — |", f" | {q_roll[leg]:.3f} |")
    lines.append("")

    # ---- B. 倍数邻域 ----
    lines += ["## B. 倍数邻域（0.85~1.05 × 滚动 vol中位）", "",
              "> 稳健方案应整片为正；只有 0.95 一个点好 = 挑出来的甜点。", "",
              "| 腿 | " + " | ".join(f"{m:.2f}× 全/后 · 8块" for m in MULTS) + " |",
              "|---|" + "---:|" * len(MULTS)]
    for leg in LEGS:
        cells = []
        c = C[leg]
        for m in MULTS:
            nav, _ = run(c, tv_p1_roll(c, m))
            d = block_diffs(prod[leg], nav, 8)
            pos = sum(1 for x in d if x > 0)
            cut = W + int((c["n"] - W) * CUT)
            cells.append(f"{sharpe(nav.iloc[W:]):.2f}/{sharpe(nav.iloc[cut:]):.2f} · {pos}/8")
        lines.append(f"| {pt.LEG_NAMES[leg]} | " + " | ".join(cells) + " |")
    lines.append("")

    # ---- C. 样本外：前半定档，后半使用 ----
    lines += ["## C. 样本外（前 60% 定 TV，后 40% 使用）", "",
              "> 这是最接近「拿历史标定、拿到未来用」的口径。", "",
              "| 腿 | 后半 现行 | 后半 P1-oos | 差 | 后半 4块正 | t | p | BH q |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    oos_p, oos_store = {}, {}
    for leg in LEGS:
        c = C[leg]
        cut = W + int((c["n"] - W) * CUT)
        nav, _ = run(c, tv_p1_oos(c))
        d = block_diffs(prod[leg], nav, 4, start=cut)
        t = tstat(d)
        oos_p[leg] = pvalue(t, 4)
        a, b = sharpe(prod[leg].iloc[cut:]), sharpe(nav.iloc[cut:])
        oos_store[leg] = dict(a=a, b=b, pos=sum(1 for x in d if x > 0), t=t)
        lines.append(f"| {pt.LEG_NAMES[leg]} | {a:.2f} | {b:.2f} | {b - a:+.2f} | "
                     f"{oos_store[leg]['pos']}/4 | {t:+.2f} | {oos_p[leg]:.3f} | — |")
    q_oos = bh_adjust(oos_p)
    pending = [i for i, s in enumerate(lines) if s.endswith(" | — |")]
    for i, leg in zip(pending, LEGS):
        lines[i] = lines[i].replace(" | — |", f" | {q_oos[leg]:.3f} |")
    lines.append("")

    # ---- 结论 ----
    good_roll = [leg for leg in LEGS if q_roll[leg] < 0.05 and roll_t[leg] > 0]
    good_oos = [leg for leg in LEGS if q_oos[leg] < 0.05]
    lines += ["## 结论", ""]
    lines.append(f"- **P1-roll 过 7 腿 BH q<0.05 的腿**："
                 f"{'、'.join(pt.LEG_NAMES[l] for l in good_roll) if good_roll else '无'}。")
    lines.append(f"- **P1-oos（真正样本外）过 BH q<0.05 的腿**："
                 f"{'、'.join(pt.LEG_NAMES[l] for l in good_oos) if good_oos else '无'}。")
    lines.append("- 截图里 P1 的好看分数含**全样本中位前视**；只有 P1-roll / P1-oos 可作为上线依据。")
    lines.append("")
    lines.append("> 本探针只给结论，未改任何策略代码。")

    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    for leg in LEGS:
        print("%-8s roll t=%+.2f p=%.3f BH=%.3f 块%d/8 | oos %.2f->%.2f p=%.3f BH=%.3f"
              % (pt.LEG_NAMES[leg], roll_t[leg], roll_p[leg], q_roll[leg], roll_pos8[leg],
                 oos_store[leg]["a"], oos_store[leg]["b"], oos_p[leg], q_oos[leg]))


if __name__ == "__main__":
    main()
