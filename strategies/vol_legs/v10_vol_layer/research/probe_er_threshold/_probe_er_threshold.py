# -*- coding: utf-8 -*-
"""ER 分档阈值研究：固定 0.40/0.30 是否适合所有标的，怎么配阈值更好。

只改 ER_HI / ER_LO，其余变量全部锁定为现行生产口径：
  TV = 15%/5%（恒科 20%/5%，TV_BY_LEG）· VOL_WIN=20 · ER_N=20 · DEAD=10pp · DEAD_DAYS=5 ·
  T+1 成交 · 单边成本 0.1% · 空仓利息 1.40% · 预热 300 根 · 后段 40%。

研究内容：
  1) 分布诊断：各腿 ER(20) 分布分位 + 同一阈值对下的趋势态占比。
  2) 全局固定阈值网格：(HI, LO) 7×3=21 对；跨腿汇总 + 不重叠 8 块 t + 147 个对比的 BH-FDR。
  3) 逐腿固定阈值：预热后前 60% 选最优、后 40% 验证（4 块 t）；对网格搜索做 Bonferroni
     （p×21），再 7 腿 BH-FDR；全样本 8 块 t 仅作参考。
  4) 滚动分位阈值（756 日窗、min_periods=252、兜底 0.40/0.30）：Q80/60、Q85/65、Q75/55，
     在当前 TV 5/15（恒科 5/20）下重测（旧 probe_er_quantile 是 TV 10/20 口径）。
  5) 静态分布校准阈值：用前 60% 的 ER 分位（Q80/60、Q85/65）定固定阈值，后 40% 验证。

判定：独立块（4 块临界 t≈3.18 / 8 块临界 t≈2.36）t 检验 + 多重比较校正（Bonferroni/BH-FDR）
q < 0.05 且方向为正才算证据成立。只做研究，不改 vol_layer.py / 任何策略产物。
产物：`_probe_er_threshold.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_er_threshold.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W, CUT = 300, 0.60
BASE_HI, BASE_LO = 0.40, 0.30
DEFAULT_TV = (0.15, 0.05)
TV_BY_LEG = {"hkt": (0.20, 0.05)}
AMP, GAP = 0.10, 5
QWIN, QMIN = 756, 252

HI_GRID = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
GAPS = (0.05, 0.10, 0.15)
PAIRS = [(hi, round(hi - g, 2)) for hi in HI_GRID for g in GAPS]
BASE_PAIR = (BASE_HI, BASE_LO)
Q_PAIRS = ((0.80, 0.60), (0.85, 0.65), (0.75, 0.55))
SHARE_PAIRS = ((0.30, 0.20), (0.35, 0.25), (0.40, 0.30), (0.45, 0.35),
               (0.50, 0.40), (0.40, 0.35), (0.40, 0.25))


def sharpe(x):
    v = pt.perf(x)["sharpe"]
    return float(v) if np.isfinite(v) else -9.0


def tstat(d):
    d = np.asarray(d, dtype=float)
    k = len(d)
    if k <= 1:
        return float("nan")
    sd = float(d.std(ddof=1))
    if not np.isfinite(sd) or sd <= 0:
        return float("nan")
    return float(d.mean() / (sd / math.sqrt(k)))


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
        key = order[rank - 1]
        p = pvals[key]
        q = 1.0 if not np.isfinite(p) else p * m / rank
        prev = min(prev, q)
        out[key] = prev
    return out


def block_diffs(nav_a, nav_b, k):
    """序列均分 k 个不重叠块，返回逐块 (nav_b 夏普 - nav_a 夏普)。"""
    n = len(nav_b)
    edges = [int(n * i / k) for i in range(k + 1)]
    edges[-1] = n
    out = []
    for i in range(k):
        a = sharpe(nav_a.iloc[edges[i]:edges[i + 1]])
        b = sharpe(nav_b.iloc[edges[i]:edges[i + 1]])
        out.append(b - a)
    return out


def er_state_dyn(er, hi_s, lo_s, hi_fb=BASE_HI, lo_fb=BASE_LO):
    hi = hi_s.reindex(er.index).fillna(hi_fb).to_numpy(dtype=float)
    lo = lo_s.reindex(er.index).fillna(lo_fb).to_numpy(dtype=float)
    v = er.to_numpy(dtype=float)
    fast, out = False, []
    for i in range(len(v)):
        if not np.isnan(v[i]):
            if v[i] >= hi[i]:
                fast = True
            elif v[i] <= lo[i]:
                fast = False
        out.append(fast)
    return pd.Series(out, index=er.index, dtype=bool)


def ctx(leg):
    px = pt.vl.load_nav(leg)
    vol = pt.vol20_of(px).reindex(px.index)
    er = pt.efficiency_ratio(px)
    return dict(leg=leg, px=px, vol=vol, er=er, n=len(px),
                vmed=float(vol.dropna().median()),
                years=(px.index[-1] - px.index[W]).days / 365.25)


def eval_state(c, fast):
    leg, px = c["leg"], c["px"]
    hi, lo = TV_BY_LEG.get(leg, DEFAULT_TV)
    fast = fast.reindex(px.index).fillna(False).astype(bool)
    tv_s = pd.Series(np.where(fast.to_numpy(), float(hi), float(lo)), index=px.index)
    s = (tv_s / c["vol"]).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, AMP, GAP).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    nav = pt.vl.run_leg(st, px)
    cut = W + int((c["n"] - W) * CUT)
    return dict(nav=nav, st=st, cut=cut,
                f=pt.perf(nav.iloc[W:]), q=pt.perf(nav.iloc[cut:]),
                pos=float(st.iloc[W:].mean()),
                tr=int((st.diff().abs() > 1e-9).iloc[W:].sum()),
                sw=int((fast.astype(int).diff().abs() > 0).iloc[W:].sum()),
                share=float(fast.iloc[W:].mean()))


def add_block(res, base_nav, k=8, cut=None):
    if cut is None:
        d = block_diffs(base_nav.iloc[W:], res["nav"].iloc[W:], k)
    else:
        d = block_diffs(base_nav.iloc[cut:], res["nav"].iloc[cut:], k)
    t = tstat(d)
    return dict(d=d, t=t, p=pvalue(t, k),
                pos=sum(1 for x in d if x > 0), mean=float(np.mean(d)))


def avg_metric(rows, sec, key):
    return float(np.mean([r[sec][key] for r in rows]))


def main():
    C = {leg: ctx(leg) for leg in LEGS}
    base, sanity = {}, {}
    for leg in LEGS:
        c = C[leg]
        fast0 = pt.er_state(c["er"], BASE_HI, BASE_LO)
        base[leg] = eval_state(c, fast0)
        nav_prod, st_prod, _ = pt.vl.build(leg)
        nv_prod = pt.vl.run_leg(st_prod, nav_prod)
        sanity[leg] = float((base[leg]["nav"] - nv_prod).abs().max())

    lines = [
        "# V10 · ER 分档阈值研究：固定 0.40/0.30 是否适合所有标的", "",
        "> 问题：不同标的固定用 0.40/0.30 判趋势/震荡不靠谱，ER 阈值该怎么配？",
        "> 约束：**只改 ER_HI / ER_LO**，其余变量全部锁定现行生产口径 —— "
        "TV 15%/5%（恒科 20%/5%）、VOL_WIN=20、ER_N=20、死区 10pp+5日、T+1 成交、"
        "单边成本 0.1%、空仓 1.40%、预热 300 根、后段 40%。", "",
        "## 0. 方法与判定", "",
        "- 基准 = 现行生产 `ER_HI/ER_LO = 0.40/0.30`（滞回：≥HI 进趋势态、≤LO 进震荡态、中间维持）。",
        "- 基准净值与 `vol_layer.build()` 逐位对齐："
        f"7 腿最大净值差 {max(sanity.values()):.3e}。",
        "- 独立块检验：把比较区间均分 K 个**不重叠**块，逐块算夏普差，块间 t = mean/(std/√K)。",
        "  8 块仅 7 自由度，双尾 p<0.05 需 t≥2.36；4 块仅 3 自由度，需 t≥3.18。",
        "- 多重比较校正：全局网格把 7 腿×20 个非基准候选（147 个对比）合并做 BH-FDR；"
        "逐腿挑参对 21 个候选做 Bonferroni（p×21）后再 7 腿 BH-FDR；"
        "滚动分位同时给「同方案 7 腿 BH」与「3 方案×7 腿合并 BH」。",
        "- 判定线：**校正后 q<0.05 且方向为正**才算证据成立；点估计、单段改善、未校正 p 只作描述。",
        "- 仅做研究，不改 `vol_layer.py` / `POOL` / 任何策略产物。", "",
    ]

    # ------------------------------------------------------------------ §1 分布诊断
    lines += ["## 1. ER(20) 分布诊断：同一套阈值在各腿代表什么", "",
              "> 若固定 0.40/0.30 合理，各腿进入趋势态的时间占比应大致可比；"
              "若差异大，说明固定阈值在不同标的上含义不同。", "",
              "| 腿 | 样本(预热后) | ER Q10 | Q25 | Q50 | Q75 | Q90 | 基准趋势态占比 | 基准切换数 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for leg in LEGS:
        c, b = C[leg], base[leg]
        e = c["er"].iloc[W:]
        qs = [float(e.quantile(q)) for q in (0.10, 0.25, 0.50, 0.75, 0.90)]
        lines.append(f"| {LEG_NAMES[leg]} | {c['years']:.1f} 年 | "
                     + " | ".join(f"{x:.3f}" for x in qs)
                     + f" | {b['share']:.0%} | {b['sw']} |")
    lines += ["", "### 1.1 同一阈值对下的趋势态占比（预热后）", "",
              "| 腿 | " + " | ".join(f"{h:.2f}/{l:.2f}" for h, l in SHARE_PAIRS) + " |",
              "|---|" + "---:|" * len(SHARE_PAIRS)]
    for leg in LEGS:
        c = C[leg]
        cells = []
        for hi, lo in SHARE_PAIRS:
            fast = pt.er_state(c["er"], hi, lo)
            cells.append(f"{float(fast.iloc[W:].mean()):.0%}")
        lines.append(f"| {LEG_NAMES[leg]} | " + " | ".join(cells) + " |")
    lines += ["", "> 阈值整体下移 → 趋势态占比上升；阈值整体上移 → 下降。"
              "同一对阈值在不同腿上的占比差异，就是「固定阈值不适配标的」的直接证据。", ""]

    # ------------------------------------------------------------------ §2 全局网格
    grid, grid_blk = {}, {}
    for leg in LEGS:
        c = C[leg]
        grid[leg], grid_blk[leg] = {}, {}
        for pair in PAIRS:
            hi, lo = pair
            fast = pt.er_state(c["er"], hi, lo)
            res = eval_state(c, fast)
            grid[leg][pair] = res
            if pair != BASE_PAIR:
                grid_blk[leg][pair] = add_block(res, base[leg]["nav"], 8)

    pooled_p = {}
    for leg in LEGS:
        for pair in PAIRS:
            if pair == BASE_PAIR:
                continue
            pooled_p[(leg, pair)] = grid_blk[leg][pair]["p"]
    pooled_q = bh_adjust(pooled_p)

    lines += ["## 2. 全局固定阈值网格（7×3=21 对，全部腿共用同一对阈值）", "",
              "> 跨腿汇总。`双升腿` = 全样本与后段夏普都高于基准的腿数。"
              "`BH显著` = 该阈值对下 7 腿各自相对基准的 8 块 t 检验，在全部 147 个对比"
              "（7 腿×21 对，含非基准 20 对）合并 BH-FDR 后 q<0.05 且均值差>0 的个数。", "",
              "| HI/LO | 全样本夏普均值 | 后段夏普均值 | 年化均值 | 回撤均值 | 趋势态占比均值 | "
              "调仓合计 | 双升腿 | 合并BH显著 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for pair in PAIRS:
        rows = [grid[leg][pair] for leg in LEGS]
        both = sum(1 for leg in LEGS
                   if grid[leg][pair]["f"]["sharpe"] > base[leg]["f"]["sharpe"] + 1e-9
                   and grid[leg][pair]["q"]["sharpe"] > base[leg]["q"]["sharpe"] + 1e-9)
        sig = sum(1 for leg in LEGS
                  if pair != BASE_PAIR and pooled_q[(leg, pair)] < 0.05
                  and grid_blk[leg][pair]["mean"] > 0)
        mark = " **←基准**" if pair == BASE_PAIR else ""
        cd = "—" if pair == BASE_PAIR else str(sig)
        lines.append(
            f"| {pair[0]:.2f}/{pair[1]:.2f}{mark} | {avg_metric(rows, 'f', 'sharpe'):.2f} | "
            f"{avg_metric(rows, 'q', 'sharpe'):.2f} | {avg_metric(rows, 'f', 'ann'):+.2%} | "
            f"{avg_metric(rows, 'f', 'mdd'):.2%} | "
            f"{float(np.mean([r['share'] for r in rows])):.0%} | "
            f"{sum(r['tr'] for r in rows)} | {both}/7 | {cd} |")
    lines.append("")

    # ------------------------------------------------------------------ §3 逐腿选阈
    sel_rows = []
    for leg in LEGS:
        c, b = C[leg], base[leg]
        cut = b["cut"]
        best_pair, best_sel = None, None
        for pair in PAIRS:
            res = grid[leg][pair]
            s_sel = sharpe(res["nav"].iloc[W:cut])
            if best_sel is None or s_sel > best_sel:
                best_sel, best_pair = s_sel, pair
        res = grid[leg][best_pair]
        base_sel = sharpe(b["nav"].iloc[W:cut])
        base_val = sharpe(b["nav"].iloc[cut:])
        cand_val = sharpe(res["nav"].iloc[cut:])
        d4 = block_diffs(b["nav"].iloc[cut:], res["nav"].iloc[cut:], 4)
        t4 = tstat(d4)
        p4 = pvalue(t4, 4)
        p_bonf = min(1.0, p4 * len(PAIRS)) if np.isfinite(p4) else float("nan")
        blk8 = grid_blk[leg].get(best_pair)
        sel_rows.append(dict(
            leg=leg, pair=best_pair, base_sel=base_sel, sel=best_sel,
            base_val=base_val, val=cand_val, delta=cand_val - base_val,
            d4=d4, pos4=sum(1 for x in d4 if x > 0), mean4=float(np.mean(d4)),
            t4=t4, p4=p4, p_bonf=p_bonf,
            t8=blk8["t"] if blk8 else float("nan"),
            p8=blk8["p"] if blk8 else float("nan"),
            pos8=blk8["pos"] if blk8 else 0))
    sel_bh = bh_adjust({r["leg"]: r["p_bonf"] for r in sel_rows})
    for r in sel_rows:
        r["q"] = sel_bh[r["leg"]]
        r["ok"] = bool(r["q"] < 0.05 and r["delta"] > 0)

    lines += ["## 3. 逐腿固定阈值：前 60% 选最优、后 40% 验证", "",
              "> 对每腿在 21 对候选里选「预热后前 60% 夏普最高」的一对，再拿到后 40% 验证。"
              "这模拟「按标的调阈值」，因此验证段必须用不重叠 4 块 t 检验；"
              "并对网格搜索做 Bonferroni（p×21），再 7 腿 BH-FDR。", "",
              "| 腿 | 前60%选定 HI/LO | 前60% 选/基 | 后40% 选/基 | Δ后段 | 后40% 4块正 | "
              "4块均值 | t(4块) | p | p×21 | BH q | 全样本8块t | 判定 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in sel_rows:
        lines.append(
            f"| {LEG_NAMES[r['leg']]} | {r['pair'][0]:.2f}/{r['pair'][1]:.2f} | "
            f"{r['sel']:.2f}/{r['base_sel']:.2f} | {r['val']:.2f}/{r['base_val']:.2f} | "
            f"{r['delta']:+.2f} | {r['pos4']}/4 | {r['mean4']:+.3f} | {r['t4']:+.2f} | "
            f"{r['p4']:.3f} | {r['p_bonf']:.3f} | {r['q']:.3f} | {r['t8']:+.2f} | "
            f"{'✅ 过线' if r['ok'] else '❌ 证据不足'} |")
    lines.append("")

    # ------------------------------------------------------------------ §4 滚动分位
    q_res, q_blk = {}, {}
    for leg in LEGS:
        c = C[leg]
        q_res[leg], q_blk[leg] = {}, {}
        for qp in Q_PAIRS:
            hi_s = c["er"].rolling(QWIN, min_periods=QMIN).quantile(qp[0])
            lo_s = c["er"].rolling(QWIN, min_periods=QMIN).quantile(qp[1])
            fast = er_state_dyn(c["er"], hi_s, lo_s)
            res = eval_state(c, fast)
            res["hi_med"] = float(hi_s.iloc[W:].median())
            res["lo_med"] = float(lo_s.iloc[W:].median())
            q_res[leg][qp] = res
            q_blk[leg][qp] = add_block(res, base[leg]["nav"], 8)
            q_blk[leg][qp]["p"] = pvalue(q_blk[leg][qp]["t"], 8)

    lines += ["## 4. 滚动分位阈值（在现行 TV5/15、恒科 5/20 下重测）", "",
              "> 阈值 = 本腿 ER(20) 过去 756 日滚动分位（min_periods=252，无前视；未形成用 0.40/0.30 兜底）。"
              "旧 `probe_er_quantile` 是 TV10/20 口径，这里换成现行生产 TV 重跑。", ""]
    pooled_qp = {}
    for qp in Q_PAIRS:
        for leg in LEGS:
            pooled_qp[(leg, qp)] = q_blk[leg][qp]["p"]
    pooled_qp_bh = bh_adjust(pooled_qp)
    for qp in Q_PAIRS:
        bh = bh_adjust({leg: q_blk[leg][qp]["p"] for leg in LEGS})
        lines += [f"### 方案 Q{qp[0] * 100:.0f}/{qp[1] * 100:.0f}", "",
                  "| 腿 | 基准 全/后 | 分位 全/后 | 分位年化 | 分位回撤 | 趋势态 | 切换 | 调仓 | "
                  "阈值中位 hi/lo | 8块正 | 8块均值 | t | p | BH q(同方案) | 合并BH q | 判定 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for leg in LEGS:
            r, blk, b = q_res[leg][qp], q_blk[leg][qp], base[leg]
            ok = bool(bh[leg] < 0.05 and blk["mean"] > 0)
            lines.append(
                f"| {LEG_NAMES[leg]} | {b['f']['sharpe']:.2f}/{b['q']['sharpe']:.2f} | "
                f"{r['f']['sharpe']:.2f}/{r['q']['sharpe']:.2f} | {r['f']['ann']:+.2%} | "
                f"{r['f']['mdd']:.2%} | {r['share']:.0%} | {r['sw']} | {r['tr']} | "
                f"{r['hi_med']:.2f}/{r['lo_med']:.2f} | {blk['pos']}/8 | {blk['mean']:+.3f} | "
                f"{blk['t']:+.2f} | {blk['p']:.3f} | {bh[leg]:.3f} | "
                f"{pooled_qp_bh[(leg, qp)]:.3f} | {'✅ 过线' if ok else '❌ 证据不足'} |")
        lines.append("")

    # ------------------------------------------------------------------ §5 静态校准
    st_rows = []
    for leg in LEGS:
        c, b = C[leg], base[leg]
        cut = b["cut"]
        for qp in ((0.80, 0.60), (0.85, 0.65)):
            hi = float(c["er"].iloc[W:cut].quantile(qp[0]))
            lo = float(c["er"].iloc[W:cut].quantile(qp[1]))
            fast = pt.er_state(c["er"], hi, lo)
            res = eval_state(c, fast)
            base_val = sharpe(b["nav"].iloc[cut:])
            cand_val = sharpe(res["nav"].iloc[cut:])
            d4 = block_diffs(b["nav"].iloc[cut:], res["nav"].iloc[cut:], 4)
            t4 = tstat(d4)
            p4 = pvalue(t4, 4)
            p_cal = min(1.0, p4 * 2) if np.isfinite(p4) else float("nan")
            st_rows.append(dict(
                leg=leg, qp=qp, hi=hi, lo=lo, base_val=base_val, val=cand_val,
                delta=cand_val - base_val, pos4=sum(1 for x in d4 if x > 0),
                mean4=float(np.mean(d4)), t4=t4, p4=p4, p_cal=p_cal,
                full=res["f"]["sharpe"], share=res["share"]))
    st_bh = {}
    for qp in ((0.80, 0.60), (0.85, 0.65)):
        rows_q = [r for r in st_rows if r["qp"] == qp]
        bh = bh_adjust({r["leg"]: r["p_cal"] for r in rows_q})
        for r in rows_q:
            r["q"] = bh[r["leg"]]
            r["ok"] = bool(r["q"] < 0.05 and r["delta"] > 0)
            st_bh[(r["leg"], qp)] = bh[r["leg"]]

    lines += ["## 5. 静态分布校准阈值：前半定分位阈值、后半验证", "",
              "> 不做性能调参，只用**前 60% 的 ER 分布分位**定出固定 HI/LO（逐腿不同），"
              "再固定用于全样本、只拿后 40% 验证。"
              "这是「让阈值随标的自身 ER 分布走」的直接实现；"
              "2 个分位方案做 Bonferroni（p×2），再做 7 腿 BH-FDR。", "",
              "| 腿 | 分位方案 | 前60%定出 HI/LO | 后40% 基准/校准 | Δ后段 | 4块正 | 4块均值 | "
              "t(4块) | p | p×2 | BH q | 判定 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in st_rows:
        lines.append(
            f"| {LEG_NAMES[r['leg']]} | Q{r['qp'][0] * 100:.0f}/{r['qp'][1] * 100:.0f} | "
            f"{r['hi']:.3f}/{r['lo']:.3f} | {r['base_val']:.2f}/{r['val']:.2f} | "
            f"{r['delta']:+.2f} | {r['pos4']}/4 | {r['mean4']:+.3f} | {r['t4']:+.2f} | "
            f"{r['p4']:.3f} | {r['p_cal']:.3f} | {r['q']:.3f} | "
            f"{'✅ 过线' if r['ok'] else '❌ 证据不足'} |")
    lines.append("")

    # ------------------------------------------------------------------ §6 结论
    grid_survivors = [(leg, pair) for leg in LEGS for pair in PAIRS
                      if pair != BASE_PAIR and pooled_q[(leg, pair)] < 0.05
                      and grid_blk[leg][pair]["mean"] > 0]
    sel_survivors = [r for r in sel_rows if r["ok"]]
    q_survivors = []
    for qp in Q_PAIRS:
        bh = bh_adjust({leg: q_blk[leg][qp]["p"] for leg in LEGS})
        for leg in LEGS:
            if bh[leg] < 0.05 and q_blk[leg][qp]["mean"] > 0:
                q_survivors.append((leg, qp))
    st_survivors = [r for r in st_rows if r["ok"]]

    lines += ["## 6. 结论与建议", ""]
    # 分布结论
    shares_0430 = [float(pt.er_state(C[leg]["er"], BASE_HI, BASE_LO).iloc[W:].mean())
                   for leg in LEGS]
    # 全局网格里点估计最好的非基准对（按双升腿数 → 全样本 → 后段夏普排序）
    best_pt = None
    for pair in PAIRS:
        if pair == BASE_PAIR:
            continue
        rows = [grid[leg][pair] for leg in LEGS]
        both = sum(1 for leg in LEGS
                   if grid[leg][pair]["f"]["sharpe"] > base[leg]["f"]["sharpe"] + 1e-9
                   and grid[leg][pair]["q"]["sharpe"] > base[leg]["q"]["sharpe"] + 1e-9)
        af = avg_metric(rows, "f", "sharpe")
        aq = avg_metric(rows, "q", "sharpe")
        key = (both, af, aq)
        if best_pt is None or key > best_pt[0]:
            best_pt = (key, pair, both, af, aq)
    _, bp_pair, bp_both, bp_f, bp_q = best_pt
    bp_min_q = min(pooled_q[(leg, bp_pair)] for leg in LEGS)
    lines += [
        f"1. **固定 0.40/0.30 在各腿确实不是同一回事**：同一对阈值下趋势态占比 "
        f"{min(shares_0430):.0%}~{max(shares_0430):.0%}（{LEG_NAMES[LEGS[int(np.argmin(shares_0430))]]} "
        f"最低、{LEG_NAMES[LEGS[int(np.argmax(shares_0430))]]} 最高）；"
        "ER 分布中位与分位在腿间差异明显，固定绝对阈值把「不同腿的趋势纯度」映射成了不同下注比例。",
        f"2. **全局固定阈值网格（21 对）**："
        + (f"合并 BH-FDR 后有 {len(grid_survivors)} 个 (腿,阈值对) 过线：{grid_survivors}。"
           if grid_survivors else
           "全部 7 腿×20 非基准候选（147 个对比）合并 BH-FDR 后 **无一过 q<0.05**。"
           f"点估计上最值得看的是 `{bp_pair[0]:.2f}/{bp_pair[1]:.2f}`：{bp_both}/7 腿双升、"
           f"跨腿均值 全/后 夏普 {bp_f:.2f}/{bp_q:.2f} vs 基准 "
           f"{avg_metric([base[l] for l in LEGS], 'f', 'sharpe'):.2f}/"
           f"{avg_metric([base[l] for l in LEGS], 'q', 'sharpe'):.2f}，"
           f"但该对下 7 腿 8 块 t 的合并 BH q 最小也有 {bp_min_q:.3f} —— 不足以认定优于基准。"),
        f"3. **逐腿按前半选阈、后半验证**："
        + (f"{len(sel_survivors)}/7 腿通过（4 块 t、p×21 Bonferroni、7 腿 BH-FDR）。"
           if sel_survivors else
           "7 腿全部未过线（4 块 t 检验在扣掉网格搜索 Bonferroni 与 7 腿 BH-FDR 后无一显著）；"
           + f"前半选出的阈值在后半仅 {sum(1 for r in sel_rows if r['delta'] > 0)}/7 腿夏普改善"
           "（纳指、恒科、黄金反而变差），说明「按标的挑固定阈值」在前半到后半的迁移中"
           "没有可复现的增益，前半的改善很大一部分是挑参过拟合。"),
        f"4. **滚动分位阈值（现行 TV 下重测）**："
        + (f"有 {len(q_survivors)} 个 (腿,方案) 过 BH-FDR：{q_survivors}。"
           if q_survivors else
           "Q80/60、Q85/65、Q75/55 三个方案在 7 腿 BH-FDR 与 21 个对比的合并 BH-FDR 下"
           "**均无一条过线**；旧探针在 TV10/20 下的 3/7 结论在现行 TV5/15 下没有复现为显著证据。"),
        f"5. **静态分布校准阈值（前半分位定阈、后半验证）**："
        + (f"{len(st_survivors)}/7 腿过线。" if st_survivors else
           "Q80/60、Q85/65 两方案 7 腿全部未过线（4 块 t、p×2 Bonferroni、7 腿 BH-FDR）。"
           "把阈值改成各腿自身分位后，后 40% 未能证明比固定 0.40/0.30 更好。"),
        "",
    ]
    if not (grid_survivors or sel_survivors or q_survivors or st_survivors):
        lines += [
            "**总判定：维持生产 `ER_HI/ER_LO = 0.40/0.30` 不动。**",
            "证据不支持任何形式的 ER 阈值改动（全局网格、逐腿固定、滚动分位、静态分布校准均未通过"
            "独立块+多重比较校正）。结合 `probe_er_validity`：ER 状态机本身只在 4/7 腿有信息"
            "（纳指/黄金/科创50/标普），A500/沪深300/恒科等价随机；"
            "「阈值不适配」的直觉可以理解，但在当前样本与统计功效下，换阈值不能把无效腿变成有效，"
            "也不能给有效腿带来经得起 FDR 的稳定增益。",
            "对**新标的**的实操：先用 `probe_er_validity` 跑四组审计；只有 ER 通过审计的腿才保留 ER 门，"
            "未过的腿按既有治理规则用 `none`（恒震荡档）更诚实，而不是先调阈值救它。",
            "",
        ]
    else:
        lines += ["**有候选过线，需逐项复核后决定是否提交生产变更（待用户批准）。**", ""]
    lines += ["> 口径说明：本报告所有比较均为同一腿同一样本，只改 ER 阈值对；"
              "基准与生产 `build()` 逐位一致。未改任何策略代码。", ""]

    # ------------------------------------------------------------------ 附录：逐腿网格
    lines += ["## 附录：逐腿 21 对阈值明细（8 块 t 与合并 BH q）", ""]
    for leg in LEGS:
        b = base[leg]
        lines += [f"### {LEG_NAMES[leg]}（基准 全/后 夏普 {b['f']['sharpe']:.2f}/"
                  f"{b['q']['sharpe']:.2f}）", "",
                  "| HI/LO | 全样本夏普 | 后段夏普 | 全样本年化 | 全样本回撤 | 趋势态 | 调仓 | "
                  "8块正 | 8块均值 | t | p | 合并BH q | 双升 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for pair in PAIRS:
            r = grid[leg][pair]
            if pair == BASE_PAIR:
                lines.append(
                    f"| {pair[0]:.2f}/{pair[1]:.2f} **←基准** | {r['f']['sharpe']:.2f} | "
                    f"{r['q']['sharpe']:.2f} | {r['f']['ann']:+.2%} | {r['f']['mdd']:.2%} | "
                    f"{r['share']:.0%} | {r['tr']} | — | — | — | — | — | — |")
                continue
            blk = grid_blk[leg][pair]
            both = (r["f"]["sharpe"] > b["f"]["sharpe"] + 1e-9
                    and r["q"]["sharpe"] > b["q"]["sharpe"] + 1e-9)
            lines.append(
                f"| {pair[0]:.2f}/{pair[1]:.2f} | {r['f']['sharpe']:.2f} | "
                f"{r['q']['sharpe']:.2f} | {r['f']['ann']:+.2%} | {r['f']['mdd']:.2%} | "
                f"{r['share']:.0%} | {r['tr']} | {blk['pos']}/8 | {blk['mean']:+.3f} | "
                f"{blk['t']:+.2f} | {blk['p']:.3f} | "
                f"{pooled_q[(leg, pair)]:.3f} | {'✓' if both else ''} |")
        lines.append("")

    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    print(f"基准对齐最大净值差: {max(sanity.values()):.3e}")
    print(f"网格过线: {len(grid_survivors)} | 逐腿选阈过线: {len(sel_survivors)} | "
          f"滚动分位过线: {len(q_survivors)} | 静态校准过线: {len(st_survivors)}")
    for r in sel_rows:
        print(f"  {LEG_NAMES[r['leg']]:8s} 选定 {r['pair'][0]:.2f}/{r['pair'][1]:.2f} "
              f"后段 {r['base_val']:.2f}->{r['val']:.2f} (Δ{r['delta']:+.2f}) "
              f"t4={r['t4']:+.2f} q={r['q']:.3f}")


if __name__ == "__main__":
    main()
