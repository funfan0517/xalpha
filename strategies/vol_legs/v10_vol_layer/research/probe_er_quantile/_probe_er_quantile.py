# -*- coding: utf-8 -*-
"""迁移方法论验证：把固定 ER 阈值 0.40/0.30 换成「各腿自身 ER 分布的分位数」，
在**现行生产口径**（TV 15%/5%、恒科 20%/5%）下重新对比。

背景：旧版 BASE 是 `固定40/30 + TV10/20`（旧生产默认档），2026-12-14 生产 TV 已改为
`15%/5%`（恒科 `20%/5%`）。本版把 BASE 改为现行策略，并对同一对 ER 阈值方案
（固定 40/30、Q80/60、Q85/65、Q75/55）在现行 TV 下做 apples-to-apples 对比；
同时保留 TV5/10 与 TV10/20 两组参照，便于看 TV 档位与阈值算法各自的贡献。

口径沿用 `probe_tv_level`：真实指数 / vol20 / min(1, TV/vol) / 幅度死区 10pp +
时间死区 5 日 / T+1 成交 / 单边 0.1% / 空仓 1.40% / 预热 300 根 / 后段 40%。
分位阈值：滚动 756 日窗、min_periods=252、无前视；未形成时用固定 0.40/0.30 兜底；
滞回照搬生产（≥hi 进趋势态、≤lo 进震荡态、中间维持）。

判定（描述性）：严格赢 = 后段夏普 > BASE 后段 且 全样本夏普 ≥ BASE 全样本；
双升 = 全样本与后段夏普都严格 > BASE。更严格的独立块 t + BH-FDR 结论见
`../probe_er_threshold/_probe_er_threshold.md`。
只做研究，不改 vol_layer.py / POOL / 任何策略产物。
产物：`_probe_er_quantile.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_er_quantile.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
WARMUP, CUT = pt.WARMUP, pt.CUT
QWIN, QMIN = 756, 252       # ER 分位滚动窗（3 年），最少 252 根
ER_N = pt.ER_N

# 现行生产 TV（TV_BY_LEG 优先，其余用全局）
TV_DEFAULT = (0.15, 0.05)
TV_BY_LEG = {"hkt": (0.20, 0.05)}


def tv_cur(fast, leg, px):
    hi, lo = TV_BY_LEG.get(leg, TV_DEFAULT)
    return pd.Series(np.where(fast.to_numpy(), float(hi), float(lo)), index=px.index)


def er_state_dyn(er, hi_s, lo_s, hi_fb=0.40, lo_fb=0.30):
    """动态阈值滞回：≥hi_s(t) 进趋势态、≤lo_s(t) 进震荡态、中间维持；
    分位尚未形成时用固定 0.40/0.30 兜底（与预热期口径一致）。"""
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


def run_scheme(leg, fast, tv_s, amp=0.10, gap=5):
    px = pt.vl.load_nav(leg)
    sig = pt.vl.signal_of(leg)
    vol = pt.vol20_of(sig).reindex(px.index)
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, amp, gap).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def main():
    lines = [
        "# V10 · 迁移方法论验证：分位数 ER 阈值 vs 固定 0.40/0.30（BASE = 现行策略）", "",
        "> 回答「把策略用到新标的时，ER 阈值改用自身分位数是否更好」。"
        "固定 0.40/0.30 无理论依据（v3_macd_boll 照搬），分位数法让阈值随标的自身 ER 分布走。",
        "> **本版 BASE 已改为现行生产策略**：固定 40/30 + TV **15%/5%**（恒科 **20%/5%**，"
        "`TV_BY_LEG`）。旧版 BASE 是 `TV10/20`，TV 改档后不再作基准。", "",
        "> 口径与 `probe_tv_level` 完全一致：真实指数、vol20、min(1, TV/vol)、"
        "幅度死区 10pp + 时间死区 5 日（D 档）、T+1 成交、单边 0.1%、空仓 1.40%、"
        "预热 300 根、后段 40%。", "",
        "## 0. 方法", "",
        "- **分位阈值**：`hi(t) = ER.rolling(756, min_periods=252).quantile(q_hi)`、"
        "`lo(t) = 同窗 quantile(q_lo)`，滚动窗只含 ≤t 的观测（无前视）；"
        "未形成时用 0.40/0.30 兜底。",
        "- 滞回照搬生产：≥hi 进趋势态、≤lo 进震荡态、中间维持。",
        "- **BASE** = 固定 0.40/0.30 + 现行生产 TV（15%/5%，恒科 20%/5%）。",
        "- 对比组 = 同一套阈值（固定 / Q80/60 / Q85/65 / Q75/55）× 三档 TV"
        "（现行 TV / TV5/10 / TV10/20）；`Qxx/yy·现行TV` 才是与 BASE 同口径的阈值对比，"
        "TV5/10、TV10/20 组只作档位参照。",
        "- 严格赢 = 后段夏普 > BASE 且 全样本 ≥ BASE；双升 = 两者都严格 > BASE。",
        "- 本报告是点估计/分段描述；独立块 t + BH-FDR 的正式检验见 `probe_er_threshold`"
        "（现行 TV 下 Q80/60、Q85/65、Q75/55 均无一条过线）。", "",
    ]
    summary = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        er = pt.efficiency_ratio(px)
        vol = pt.vol20_of(pt.vl.signal_of(leg)).reindex(px.index)

        fs_fixed = pt.er_state(er, 0.40, 0.30)
        qs = {}
        for q_hi, q_lo in ((0.80, 0.60), (0.85, 0.65), (0.75, 0.55)):
            hi_s = er.rolling(QWIN, min_periods=QMIN).quantile(q_hi)
            lo_s = er.rolling(QWIN, min_periods=QMIN).quantile(q_lo)
            qs[(q_hi, q_lo)] = er_state_dyn(er, hi_s, lo_s)

        tv_10_20 = lambda fast: pd.Series(np.where(fast, 0.20, 0.10), index=px.index)
        tv_5_10 = lambda fast: pd.Series(np.where(fast, 0.10, 0.05), index=px.index)
        cur = lambda fast: tv_cur(fast, leg, px)

        q8060 = qs[(0.80, 0.60)]
        q8565 = qs[(0.85, 0.65)]
        q7555 = qs[(0.75, 0.55)]
        schemes = [
            ("BASE 固定·现行TV", fs_fixed, cur(fs_fixed), 0.10, 5),
            ("Q80/60·现行TV", q8060, cur(q8060), 0.10, 5),
            ("Q85/65·现行TV", q8565, cur(q8565), 0.10, 5),
            ("Q75/55·现行TV", q7555, cur(q7555), 0.10, 5),
            ("固定·TV5/10", fs_fixed, tv_5_10(fs_fixed), 0.10, 5),
            ("Q80/60·TV5/10", q8060, tv_5_10(q8060), 0.10, 5),
            ("Q85/65·TV5/10", q8565, tv_5_10(q8565), 0.10, 5),
            ("Q75/55·TV5/10", q7555, tv_5_10(q7555), 0.10, 5),
            ("固定·TV10/20", fs_fixed, tv_10_20(fs_fixed), 0.10, 5),
            ("Q80/60·TV10/20", q8060, tv_10_20(q8060), 0.10, 5),
            ("Q85/65·TV10/20", q8565, tv_10_20(q8565), 0.10, 5),
            ("Q75/55·TV10/20", q7555, tv_10_20(q7555), 0.10, 5),
        ]

        n = len(px)
        cut = WARMUP + int((n - WARMUP) * CUT)
        rows = []
        for lab, fast, tv_s, amp, gap in schemes:
            nv, st = run_scheme(leg, fast, tv_s, amp, gap)
            f, q = pt.perf(nv.iloc[WARMUP:]), pt.perf(nv.iloc[cut:])
            pos = st.shift(1).reindex(px.index).iloc[WARMUP:].mean()
            tr = int((st.diff().abs() > 1e-9).iloc[WARMUP:].sum())
            sw = int((fast.astype(int).diff().abs() > 0).iloc[WARMUP:].sum())
            rows.append(dict(lab=lab, f=f, q=q, pos=float(pos), tr=tr, sw=sw,
                             fast=float(fast.iloc[WARMUP:].mean())))
        base = rows[0]
        for r in rows:
            r["strict"] = (r["lab"] != base["lab"] and r["q"]["sharpe"] > base["q"]["sharpe"]
                           and r["f"]["sharpe"] >= base["f"]["sharpe"] - 1e-9)
            r["both"] = (r["lab"] != base["lab"] and r["q"]["sharpe"] > base["q"]["sharpe"]
                         and r["f"]["sharpe"] > base["f"]["sharpe"])
        summary[leg] = dict(rows=rows, base=base,
                            years=(px.index[-1] - px.index[WARMUP]).days / 365.25,
                            er_med=float(er.iloc[WARMUP:].median()))

        s = summary[leg]
        tv_desc = "恒科 20%/5%" if leg == "hkt" else "15%/5%"
        lines += [f"## {LEG_NAMES[leg]}（`{leg}` · {s['years']:.1f} 年 · ER 中位 "
                  f"{s['er_med']:.3f} · 现行TV {tv_desc}）", "",
                  "| 方案 | 全样本夏普 | 后段夏普 | 全样本年化 | 全样本回撤 | 趋势态占比 | "
                  "状态切换 | 平均仓位 | 调仓 | 严格赢? | 双升? |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|"]
        for r in rows:
            f, q = r["f"], r["q"]
            lines.append(f"| {r['lab']} | {f['sharpe']:.2f} | {q['sharpe']:.2f} | "
                         f"{f['ann']:+.2%} | {f['mdd']:.2%} | {r['fast']:.0%} | {r['sw']} | "
                         f"{r['pos']:.1%} | {r['tr']} | {'✓' if r['strict'] else ''} | "
                         f"{'✓' if r['both'] else ''} |")
        lines += ["", f"**双升：{'、'.join(r['lab'] for r in rows if r['both']) or '无'}**", ""]

    # 总表
    picks = [r[0] for r in [
        ("BASE 固定·现行TV",), ("Q80/60·现行TV",), ("Q85/65·现行TV",), ("Q75/55·现行TV",),
        ("固定·TV5/10",), ("Q80/60·TV5/10",), ("Q85/65·TV5/10",), ("Q75/55·TV5/10",),
        ("固定·TV10/20",), ("Q80/60·TV10/20",), ("Q85/65·TV10/20",), ("Q75/55·TV10/20",)]]
    lines += ["## 总表：各方案 全样本夏普/后段夏普（7 腿，首列为现行策略 BASE）", "",
              "| 腿 | " + " | ".join(picks) + " |",
              "|---|" + "---:|" * len(picks)]
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        cells = [f"{by[p]['f']['sharpe']:.2f}/{by[p]['q']['sharpe']:.2f}" for p in picks]
        lines.append(f"| {LEG_NAMES[leg]} | " + " | ".join(cells) + " |")

    counts = {p: [0, 0] for p in picks}
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        for p in picks:
            counts[p][0] += int(by[p]["strict"])
            counts[p][1] += int(by[p]["both"])
    lines += ["", "## 跨腿统计（7 腿中胜过 BASE 现行策略的腿数）", "",
              "| 方案 | 严格赢 | 双升 |", "|---|---:|---:|"]
    for p in picks:
        lines.append(f"| {p} | {counts[p][0]}/7 | {counts[p][1]}/7 |")

    # 分位数自适应的状态占比 vs 固定（现行 TV 下状态序列与 TV 无关）
    lines += ["", "## 分位阈值是否真在「自适应」：趋势态占比（固定 vs Q80/60）", "",
              "| 腿 | 固定40/30 趋势态占比 | Q80/60 趋势态占比 | 状态切换 固定→Q80/60 |",
              "|---|---:|---:|---|"]
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        b, c = by["BASE 固定·现行TV"], by["Q80/60·现行TV"]
        lines.append(f"| {LEG_NAMES[leg]} | {b['fast']:.0%} | {c['fast']:.0%} | "
                     f"{b['sw']}→{c['sw']} |")

    def avg(pick, key):
        return float(np.mean([next(r for r in summary[l]["rows"] if r["lab"] == pick)[key]["sharpe"]
                              for l in LEGS]))

    # 动态结论
    q_cur = ("Q80/60·现行TV", "Q85/65·现行TV", "Q75/55·现行TV")
    cur_both = {p: counts[p][1] for p in q_cur}
    cur_strict = {p: counts[p][0] for p in q_cur}
    q80_shares = [next(r for r in summary[l]["rows"] if r["lab"] == "Q80/60·现行TV")["fast"]
                  for l in LEGS]
    fix_shares = [summary[l]["base"]["fast"] for l in LEGS]
    lines += ["", "## 结论", "",
              f"1. **现行 TV 下的同口径对比：分位阈值没有稳定增益** —— "
              f"Q80/60 严格赢 {cur_strict['Q80/60·现行TV']}/7、双升 {cur_both['Q80/60·现行TV']}/7；"
              f"Q85/65 严格赢 {cur_strict['Q85/65·现行TV']}/7、双升 {cur_both['Q85/65·现行TV']}/7；"
              f"Q75/55 严格赢 {cur_strict['Q75/55·现行TV']}/7、双升 {cur_both['Q75/55·现行TV']}/7。"
              "三个分位方案相对固定 40/30 都没有形成「多数腿双升」的稳定优势。",
              f"2. **分位阈值会把各腿趋势态占比抹平**：固定阈值下各腿本就不同"
              f"（{min(fix_shares):.0%}~{max(fix_shares):.0%}），Q80/60 下被压到"
              f"{min(q80_shares):.0%}~{max(q80_shares):.0%}；恒科从最低档被拉到约 "
              f"{next(r for r in summary['hkt']['rows'] if r['lab'] == 'Q80/60·现行TV')['fast']:.0%}，"
              "在负收益/弱趋势标的上反而多下注，未必更好。",
              "3. **TV 档位仍是更大的旋钮**：跨腿平均后段夏普——现行 TV（15%/5%，恒科 20%/5%）"
              f"下固定 40/30 为 {avg('BASE 固定·现行TV', 'q'):.2f}，"
              f"TV5/10 下固定 40/30 为 {avg('固定·TV5/10', 'q'):.2f}，"
              f"TV10/20 下固定 40/30 为 {avg('固定·TV10/20', 'q'):.2f}；"
              "同一 TV 档位内，固定阈值与 Q80/60 的差异明显小于不同 TV 档位之间的差异"
              " —— 与 `probe_tv_level` 的结论一致。",
              "4. **正式检验结论**：独立块 t（4/8 块）+ BH-FDR / Bonferroni 的检验见 "
              "`../probe_er_threshold/_probe_er_threshold.md`：现行 TV 下滚动分位 Q80/60、"
              "Q85/65、Q75/55 以及全局/逐腿固定阈值网格、静态分布校准均 **0 项过线**，"
              "故生产维持固定 `0.40/0.30`。",
              "5. **给新标的的实操建议**：若新标的与这七腿同类（宽基/商品指数），"
              "固定 0.40/0.30 + 按 vol 重标 TV 已够用，不必上分位数；"
              "先用 `probe_er_validity` 审计 ER 门本身，未通过审计的腿用 `none`（恒震荡档）"
              "比调阈值更诚实。", "",
              "> 本探针只给结论，未改任何策略代码。"]

    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for leg in LEGS:
        s = summary[leg]
        cur_both_leg = [r["lab"] for r in s["rows"] if r["both"] and "现行TV" in r["lab"]]
        print(f"{LEG_NAMES[leg]:8s} 现行TV双升: {cur_both_leg or '无'}")


if __name__ == "__main__":
    main()
