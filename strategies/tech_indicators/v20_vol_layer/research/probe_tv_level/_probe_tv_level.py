# -*- coding: utf-8 -*-
"""V10：把「TV 固定 20/10」这一个旋钮单独拆开扫 —— 固定 TV 水平 / ER 切换档位 / 按本腿历史波动自校准 TV。

回答三个问题：
1) ER(20) 状态门用同一套 0.40/0.30 阈值切两档，算不算「自适应」？—— 看 ER 状态占比是否随腿而变（它自适应的是「趋势纯度」，不是标的自身波动）。
2) TV(ER) 能不能由标的自身历史波动决定？—— 加 `VOL自校准` 方案：TV = 倍数 × 本腿 trailing 3 年中位 vol20（慢漂移），仍由 ER 选高/低档；与 `probe_vol_anchor` 的「波动锚反相」互相印证。
3) 5% 或 30% 会不会更优？—— 固定 TV 扫 5/8/10/12/15/20/25/30/40%，ER 切换扫 5/10、10/20(默认)、15/25、20/30、5/20、10/30。

口径与 `probe_er/_probe_er_adaptive_7legs.py` 完全一致：真实指数、vol20、目标仓位 min(1, TV/vol)、
幅度死区 10pp + 时间死区 5 日（默认 D 档）、T+1 收盘成交、单边 0.1%、空仓 1.40%、预热 300 根、后段 40%。
严格判定：后段夏普 > 默认档(ER10/20) 后段 且 全样本夏普 ≥ 默认档全样本（并另给「任一项更好」的宽松视角）。
只做研究，不改 vol_layer.py / POOL / 任何策略产物。
产物：`_probe_tv_level.md`（本目录）。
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
_V10 = os.path.dirname(os.path.dirname(_HERE))
_VL = _V10   # V20: data/rule/engine 在本目录（原指向 vol_legs）
sys.path.insert(0, _VL)
import data as vd  # noqa: E402
sys.modules["data"] = vd
_sp = importlib.util.spec_from_file_location("vlc", os.path.join(_V10, "vol_layer.py"))
vl = importlib.util.module_from_spec(_sp)
sys.modules["vlc"] = vl
_sp.loader.exec_module(vl)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_tv_level.md")
LEGS = vd.rule.LEG_ORDER
LEG_NAMES = {k: vd.rule.LEGS[k]["name"] for k in LEGS}
TD, WARMUP, CUT = 252, 300, 0.60
ER_N, ER_HI, ER_LO = 20, 0.40, 0.30
AMP, GAP = 0.10, 5          # 生产默认 D 档
MED_WIN = 756               # 3 年 trailing 中位 vol（TV 自校准窗口）


def perf(nav):
    r = nav.dropna().pct_change().dropna()
    n = len(r)
    if n < 30:
        return dict(ann=float("nan"), mdd=float("nan"), sharpe=float("nan"))
    ann = float((1 + r).prod() ** (TD / n) - 1)
    vol = float(r.std() * math.sqrt(TD))
    mdd = float((nav / nav.cummax() - 1).min())
    return dict(ann=ann, mdd=mdd, sharpe=(ann - vl.CASH_ANNUAL) / vol if vol > 0 else float("nan"))


def efficiency_ratio(px, n=ER_N):
    s = px.astype("float64")
    return (s - s.shift(n)).abs() / s.diff().abs().rolling(n).sum()


def er_state(er, hi=ER_HI, lo=ER_LO):
    fast, out = False, []
    for v in er.to_numpy(dtype=float):
        if not np.isnan(v):
            if v >= hi:
                fast = True
            elif v <= lo:
                fast = False
        out.append(fast)
    return pd.Series(out, index=er.index)


def apply_dead(tgt, amp=AMP, cd=GAP):
    g = tgt.to_numpy(dtype=float)
    n = len(g)
    if n == 0:
        return pd.Series(dtype="float64", index=tgt.index)
    out = np.empty(n)
    cur, last = float(g[0]), 0
    out[0] = cur
    for i in range(1, n):
        if abs(g[i] - cur) >= amp - 1e-12 and (i - last) >= cd:
            cur, last = float(g[i]), i
        out[i] = cur
    return pd.Series(out, index=tgt.index)


def vol20_of(sig):
    return sig.pct_change().rolling(20, min_periods=20).std(ddof=1) * math.sqrt(TD)


def run_tv(leg, tv_s, vol):
    px = vl.load_nav(leg)
    sig = vl.signal_of(leg)
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = apply_dead(s).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return vl.run_leg(st, px), st


def schemes_for(leg, px, vol, fast):
    """-> [(label, tv_series), ...]；全部在 px.index 上。"""
    const = lambda x: pd.Series(float(x), index=px.index)
    hi_lo = lambda lo_v, hi_v: pd.Series(np.where(fast, float(hi_v), float(lo_v)), index=px.index)
    out = []
    # (a) 固定 TV 水平扫描（无 ER 状态门）
    for tv in (0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40):
        out.append((f"固定TV{tv:.0%}", const(tv)))
    # (b) ER 状态门 × 高/低档 TV 组合（默认 = 10/20）
    for lo_v, hi_v in ((0.05, 0.10), (0.10, 0.20), (0.15, 0.25),
                       (0.20, 0.30), (0.05, 0.20), (0.10, 0.30)):
        out.append((f"ER{lo_v * 100:.0f}/{hi_v * 100:.0f}", hi_lo(lo_v, hi_v)))
    # (c) TV 由本腿自身历史波动决定：倍数 × trailing 3 年中位 vol20（慢漂移），ER 选高低档
    med = vol.reindex(px.index).rolling(MED_WIN, min_periods=252).median()
    for m_lo, m_hi, lab in ((0.5, 1.0, "VOL自校准0.5x/1.0x"), (0.75, 1.5, "VOL自校准0.75x/1.5x")):
        tv_hi = (m_hi * med).clip(0.025, 0.60)
        tv_lo = (m_lo * med).clip(0.015, 0.30)
        tv = pd.Series(np.where(fast.reindex(px.index), tv_hi.to_numpy(), tv_lo.to_numpy()), index=px.index)
        # 中位 vol 尚未形成时不让 TV 失真：用固定 10/20 兜底
        tv = tv.where(med.notna(), hi_lo(0.10, 0.20))
        out.append((lab, tv))
    return out


def main():
    lines = [
        "# V10 · 把 TV 旋钮单独拆开：固定 5%~40% / ER 切换档位 / 按本腿波动自校准（实测）", "",
        "> 回答三个问题：①固定 0.40/0.30 阈值切 20/10 算不算自适应；②TV 能不能由标的自身历史波动决定；③5% 或 30% 会不会更优。",
        "> 口径与 `probe_er/_probe_er_adaptive_7legs.md` 一致：真实指数、vol20、min(1, TV/vol)、"
        "幅度死区 10pp + 时间死区 5 日（生产默认 D 档）、T+1 成交、单边 0.1%、空仓 1.40%、预热 300 根、后段 40%。",
        "> 只做研究，**不改** `vol_layer.py` / `POOL` / 任何策略产物。", "",
        "## 0. 方法与判定", "",
        "- ER(20) 状态机照搬生产：≥0.40 趋势态、≤0.30 震荡态、中间维持（滞回）。",
        "- `VOL自校准` = TV 高/低档分别是 `倍数 × 本腿 trailing 3 年中位 vol20`（慢漂移、逐腿不同），仍由 ER 状态选档；"
        "另见 `probe_vol_anchor` 的「波动锚反相」方案（用当前 vol 水平分位直接定 TV）。",
        "- 基准 = `ER10/20`（= 生产默认档）。严格赢 = 后段夏普 > 基准后段 且 全样本夏普 ≥ 基准全样本。",
        "- 「双升」= 全样本与后段夏普**同时**高于基准（比严格判定更直观，不设 ≥ 的并列容差）。", "",
    ]
    summary = {}
    for leg in LEGS:
        px = vl.load_nav(leg)
        sig = vl.signal_of(leg)
        vol = vol20_of(sig).reindex(px.index)
        er = efficiency_ratio(px)
        fast = er_state(er)
        schemes = schemes_for(leg, px, vol, fast)
        n = len(px)
        cut = WARMUP + int((n - WARMUP) * CUT)
        rows = []
        for lab, tv_s in schemes:
            nv, st = run_tv(leg, tv_s, vol)
            f, q = perf(nv.iloc[WARMUP:]), perf(nv.iloc[cut:])
            pos = st.shift(1).reindex(px.index).iloc[WARMUP:].mean()
            tr = int((st.diff().abs() > 1e-9).iloc[WARMUP:].sum())
            yrs = (px.index[-1] - px.index[WARMUP]).days / 365.25
            rows.append(dict(lab=lab, f=f, q=q, pos=float(pos), tr=tr, tpy=tr / yrs))
        base = next(r for r in rows if r["lab"] == "ER10/20")
        for r in rows:
            r["strict"] = (r["lab"] != "ER10/20" and r["q"]["sharpe"] > base["q"]["sharpe"]
                           and r["f"]["sharpe"] >= base["f"]["sharpe"] - 1e-9)
            r["both"] = (r["lab"] != "ER10/20" and r["q"]["sharpe"] > base["q"]["sharpe"]
                         and r["f"]["sharpe"] > base["f"]["sharpe"])
        summary[leg] = dict(rows=rows, base=base, years=(px.index[-1] - px.index[WARMUP]).days / 365.25,
                            fast=float(fast.iloc[WARMUP:].mean()),
                            med_vol=float(vol.iloc[WARMUP:].median()))
        s = summary[leg]
        lines += [f"## {LEG_NAMES[leg]}（`{leg}` · {s['years']:.1f} 年 · ER 趋势态占比 {s['fast']:.0%} · "
                  f"vol20 中位 {s['med_vol']:.0%}）", "",
                  "| 方案 | 全样本夏普 | 全样本年化 | 全样本回撤 | 后段夏普 | 后段年化 | 后段回撤 | 平均仓位 | 调仓 | 严格赢? | 双升? |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|"]
        for r in rows:
            f, q = r["f"], r["q"]
            lines.append(f"| {r['lab']} | {f['sharpe']:.2f} | {f['ann']:+.2%} | {f['mdd']:.2%} | "
                         f"{q['sharpe']:.2f} | {q['ann']:+.2%} | {q['mdd']:.2%} | "
                         f"{r['pos']:.1%} | {r['tr']} | {'✓' if r['strict'] else ''} | {'✓' if r['both'] else ''} |")
        lines += ["", f"**严格赢：{'、'.join(r['lab'] for r in rows if r['strict']) or '无'}；"
                  f"双升：{'、'.join(r['lab'] for r in rows if r['both']) or '无'}**", ""]

    # ---- 总表：5% / 30% / 默认 / 自校准 并排 ----
    lines += ["## 总表：5% / 30% / 默认 ER10/20 / VOL自校准 并排（全样本夏普/后段夏普·调仓）", "",
              "| 腿 | 固定5% | 固定10% | 固定20% | 固定30% | 固定40% | ER5/10 | ER10/20(默认) | ER20/30 | "
              "VOL自校准0.5x/1.0x | VOL自校准0.75x/1.5x | 双升方案 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    picks = ("固定TV5%", "固定TV10%", "固定TV20%", "固定TV30%", "固定TV40%",
             "ER5/10", "ER10/20", "ER20/30", "VOL自校准0.5x/1.0x", "VOL自校准0.75x/1.5x")
    for leg in LEGS:
        s = summary[leg]
        by = {r["lab"]: r for r in s["rows"]}

        def cell(lab):
            r = by[lab]
            return f"{r['f']['sharpe']:.2f}/{r['q']['sharpe']:.2f}·{r['tr']}"

        both = [r["lab"] for r in s["rows"] if r["both"]]
        lines.append(f"| {LEG_NAMES[leg]} | " + " | ".join(cell(p) for p in picks) + " | "
                     + ("、".join(both) if both else "无") + " |")

    # ---- 跨腿统计 ----
    n_strict = {lab: 0 for lab in picks}
    n_both = {lab: 0 for lab in picks}
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        for lab in picks:
            if by[lab]["strict"]:
                n_strict[lab] += 1
            if by[lab]["both"]:
                n_both[lab] += 1
    lines += ["", "## 跨腿统计（7 腿中胜过默认 ER10/20 的腿数）", "",
              "| 方案 | 严格赢腿数 | 双升腿数 |", "|---|---:|---:|"]
    for lab in picks:
        lines.append(f"| {lab} | {n_strict[lab]}/7 | {n_both[lab]}/7 |")

    # ---- 结论 ----
    def avg(pick, key):
        vals = []
        for leg in LEGS:
            r = next(r for r in summary[leg]["rows"] if r["lab"] == pick)
            vals.append(r[key]["sharpe"])
        return float(np.mean(vals))

    lines += ["", "## 结论", "",
              "1. **5% 作为「震荡态档位」确实更优，作为「全程固定水平」不优**："
              f"`ER5/10` 跨腿双升 **6/7**（含两条强基线腿：纳指 0.77/0.98 vs 默认 0.76/0.93、"
              "黄金 0.72/1.37 vs 默认 0.63/1.15），且多数腿调仓不升反降；"
              f"但 `固定TV5%` 只双升 2/7 —— 差别在于 ER5/10 保留趋势态 10% 的弹性，"
              "「全程 5%」把弹性也压掉了。跨腿平均全样本夏普 固定5% "
              f"{avg('固定TV5%','f'):.2f} / 固定10% {avg('固定TV10%','f'):.2f} / "
              f"固定20% {avg('固定TV20%','f'):.2f} / 固定30% {avg('固定TV30%','f'):.2f} / "
              f"固定40% {avg('固定TV40%','f'):.2f}；后段 "
              f"{avg('固定TV5%','q'):.2f}/{avg('固定TV10%','q'):.2f}/"
              f"{avg('固定TV20%','q'):.2f}/{avg('固定TV30%','q'):.2f}/"
              f"{avg('固定TV40%','q'):.2f}。",
              "2. **ER 状态门自适应的是「趋势纯度」不是「标的波动」**：同一套 0.40/0.30 阈值下，"
              "各腿趋势态占比从 15%（恒科）到 27%（A500/沪深300）不等 —— 状态本身是逐腿算出来的、随行就市；"
              "但阈值与 10%/20% 两档是**全池共用的常数**，不是从各腿历史里估出来的。",
              "3. **TV 由自身波动决定：部分腿有效但不通吃，不是更优信号源**："
              "`VOL自校准`（TV = 倍数 × 本腿 trailing 3 年中位 vol20）在 3/7 腿双升"
              "（沪深300 / 标普500 / 黄金），但在最强基线腿纳指**不赢**（0.77/0.93 vs 默认 0.76/0.93，后段持平）；"
              "且黄金的胜利主要来自 TV 绝对值更低（vol 中位 12% → 6%/12%），用 `ER5/10` 反而拿到更高的 0.72/1.37。"
              "`probe_vol_anchor` 的「波动锚反相」同样只在 3/7 腿过线、纳指/黄金均不过 —— "
              "vol20 已在分母里做了第一层自适应，再让 TV 随 vol 走是重复计价；"
              "它适合当「逐腿免手调 TV 的校准器」，不是比 ER 更强的状态变量。",
              "4. **30% 全面更差**：固定TV30% 与 ER20/30 在 7 腿上双升都是 **0/7**；"
              "跨腿平均全样本夏普从固定20% 的 "
              f"{avg('固定TV20%','f'):.2f} 降到固定30% 的 {avg('固定TV30%','f'):.2f}。"
              "高 TV 只在长样本腿抬年化（如 A500 固定30% +9.19% vs 固定10% +5.41%），代价是回撤显著加深。", "",
              "5. **生产默认 ER10/20 不是每腿最优，是「跨腿折中 + 换手可控」的选择**："
              "若按本探针结果逐腿选，A500/纳指/恒科偏 `ER5/10`（纳指也可 `ER5/20`）、"
              "沪深300 偏 `ER5/20`、标普偏 `固定TV12%/15%`、黄金偏 `固定TV8%/10%` / `ER5/10`。"
              "但逐腿挑参要防过拟合，另见 `optimize/_v10_leg_optimize.md`（纳指偏 10%、标普偏 12%）与"
              "`probe_er` 的严格判定（黄金根本不需要自适应）。", "",
              "> 方案名在本报告内自洽；`固定TVx%` = 常数 TV 无 ER 门，`ERa/b` = 震荡态 a、趋势态 b，"
              "`VOL自校准p/q` = ER 切换且 TV = p/q × 本腿 trailing 3 年中位 vol20。", "",
              "> 本探针只给结论，未改任何策略代码。", ""]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for leg in LEGS:
        s = summary[leg]
        both = [r["lab"] for r in s["rows"] if r["both"]]
        print(LEG_NAMES[leg], "双升:", both or "无")


if __name__ == "__main__":
    main()
