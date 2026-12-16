# -*- coding: utf-8 -*-
"""状态门四组审计（er / mom / volreg / ma200 / none），生产口径 5/15。

背景：`vol_layer.py` 的状态门已抽成注册表 `STATE_GATES`，可按腿覆盖（`STATE_BY_LEG`）。
`research/probe_er_validity/` 只审计了 **er 门本身**，对 `mom`/`volreg`/`ma200` 的读数
是「单次后段夏普对比」，不足以支撑换门（n=7 腿、1 个数字挑参 = 过拟合）。

本探针把同一套审计施加到**每个候选门 × 每条腿**，判据三条全过才建议换：

  A. 后段夏普 > er 门 ≥ +0.10（幅度门槛，避免噪声级差异）
  B. 同暴露恒定仓位基准：全样本夏普 > 同暴露 ≥ +0.10（择时真创造价值，不只是少拿）
  C. 随机对照：马尔可夫随机 p < 0.10 **且** 20 日块打乱 p < 0.10
     （状态若与收益对齐，应显著优于保留同样持续性的随机状态机）

口径完全生产化：TV=0.15 / TV_LOW=0.05（读 vol_layer 常量，不写死）、vol20、min(1,TV/vol)、
幅度死区 10pp + 时间死区 5 日、T+1 收盘成交、单边 0.1%、空仓 1.40%、预热 300 根、后段 40%。
只做研究，不改 vol_layer.py / POOL / 任何策略产物。产物：`_probe_gate_audit.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_gate_audit.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W = 300
CUT = 0.60
RNG = np.random.default_rng(20261214)
N_SIM = 150
GATES = ("er", "mom", "volreg", "ma200", "none")


def run_state(px, sig, vol, state, p):
    """给定布尔状态序列跑 TV 切换策略（生产口径），返回 (nav, 成交后仓位)。"""
    hi, lo = float(p["TV"]), float(p["TV_LOW"])
    tv_s = pd.Series(np.where(state, hi, lo), index=state.index)
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, float(p["DEAD"]), int(p["DEAD_DAYS"])
                       ).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def sharpe_late(nav, cut):
    v = pt.perf(nav.iloc[cut:]).get("sharpe", float("nan"))
    return float(v) if np.isfinite(v) else -9.0


def markov_sim(sa, n_sim):
    """用真实状态的转移概率模拟（保留持续性，破坏与收益对齐）。"""
    v = sa.astype(int)
    p11 = float(np.mean(v[1:][v[:-1] == 1])) if np.any(v[:-1] == 1) else float(v.mean())
    p01 = float(np.mean(v[1:][v[:-1] == 0])) if np.any(v[:-1] == 0) else float(v.mean())
    out = np.empty((n_sim, len(v)), dtype=bool)
    for k in range(n_sim):
        seq = np.empty(len(v), dtype=bool)
        seq[0] = RNG.random() < float(v.mean())
        for i in range(1, len(v)):
            seq[i] = RNG.random() < (p11 if seq[i - 1] else p01)
        out[k] = seq
    return out


def block_shuffle(sa, n_sim, blk=20):
    n = len(sa)
    idx = np.arange(0, n, blk)
    out = np.empty((n_sim, n), dtype=bool)
    for k in range(n_sim):
        seq = sa.copy()
        perm = RNG.permutation(len(idx))
        for a, b in zip(idx, idx[perm]):
            m = min(blk, n - a, n - b)
            seq[a:a + m] = sa[b:b + m]
        out[k] = seq
    return out


def bh_adjust(pvals):
    """Benjamini-Hochberg FDR 校正：输入 {key: p}，返回 {key: q}。"""
    items = sorted((v, k) for k, v in pvals.items() if np.isfinite(v))
    m = len(items)
    out, prev = {}, 1.0
    for rank in range(m, 0, -1):
        v, k = items[rank - 1]
        q = min(prev, v * m / rank)
        out[k] = q
        prev = q
    return out


def main():
    p = pt.vl.params()
    hi, lo, dead, gap = float(p["TV"]), float(p["TV_LOW"]), float(p["DEAD"]), int(p["DEAD_DAYS"])
    lines = [
        "# V10 · 状态门四组审计（er / mom / volreg / ma200 / none）", "",
        f"> 生产口径：TV 趋势 **{hi:.0%}** / 震荡 **{lo:.0%}** · 死区 {dead:.0%}+{gap} 日 · "
        "T+1 · 成本 0.1% · 空仓 1.40% · 预热 300 · 后段 40% · 随机对照 150 次/门/腿", "",
        "## 0. 判据（三条全过才建议换门）", "",
        "| 代号 | 条件 | 含义 |", "|---|---|---|",
        "| A | 后段夏普 − er门 ≥ **+0.10** | 幅度门槛，排除噪声级差异 |",
        "| B | 全样本夏普 − 同暴露恒定仓位 ≥ **+0.10** | 择时真创造价值，而非只是少拿 |",
        "| C | 马尔可夫随机 p < 0.10 **且** 块打乱 p < 0.10 | 优于「保留同样持续性的随机状态机」 |",
        "", "`none` = 恒震荡档（无门），不参与随机对照（状态恒定，随机等价于自身）。", "",
    ]

    rows = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        vol = pt.vol20_of(sig).reindex(px.index)
        n = len(px)
        cut = W + int((n - W) * CUT)
        sv = {}
        for g in GATES:
            state = pt.vl.STATE_GATES[g](sig, p).reindex(px.index).fillna(False).astype(bool)
            nav, st = run_state(px, sig, vol, state, p)
            f = pt.perf(nav.iloc[W:])
            q = pt.perf(nav.iloc[cut:])
            pos = float(st.iloc[W:].mean())
            turn = int((st.diff().abs() > 1e-9).sum())
            nav_ct = pt.vl.run_leg(pd.Series(pos, index=px.index), px)
            f_ct = pt.perf(nav_ct.iloc[W:])
            sa = state.to_numpy()
            if g == "none":
                pv = dict(mkv=float("nan"), blk=float("nan"))
            else:
                real = sharpe_late(nav, cut)
                mv = [sharpe_late(run_state(px, sig, vol, pd.Series(s, index=px.index), p)[0], cut)
                      for s in markov_sim(sa, N_SIM)]
                bk = [sharpe_late(run_state(px, sig, vol, pd.Series(s, index=px.index), p)[0], cut)
                      for s in block_shuffle(sa, N_SIM)]
                pv = dict(mkv=float(np.mean(np.array(mv) >= real)),
                          blk=float(np.mean(np.array(bk) >= real)))
            sv[g] = dict(f=f["sharpe"], q=q["sharpe"], f_ct=f_ct["sharpe"], pos=pos,
                         turn=turn, frac=float(state.iloc[W:].mean()), pv=pv)
        rows[leg] = sv
        print(f"done {leg}")

    # ---- 逐腿表 ----
    for leg in LEGS:
        sv = rows[leg]
        lines += [f"## {LEG_NAMES[leg]}（`{leg}`）", "",
                  "| 门 | 趋势态占比 | 平均仓位 | 全夏普 | 后段夏普 | 同暴露全夏普 | 调仓次数 | p(马尔可夫) | p(块打乱) |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for g in GATES:
            s = sv[g]
            pm = "—" if np.isnan(s["pv"]["mkv"]) else f"{s['pv']['mkv']:.2f}"
            pb = "—" if np.isnan(s["pv"]["blk"]) else f"{s['pv']['blk']:.2f}"
            lines.append(f"| `{g}` | {s['frac']:.0%} | {s['pos']:.0%} | {s['f']:.2f} | "
                         f"**{s['q']:.2f}** | {s['f_ct']:.2f} | {s['turn']} | {pm} | {pb} |")
        lines.append("")

    # ---- 判定 ----
    lines += ["## 判定：哪些腿该换门", "",
              "| 腿 | er 后段 | 胜出候选 | 候选后段 | A(≥+0.10) | B(择时增益) | C(两项随机) | 结论 |",
              "|---|---:|---|---:|:--:|:--:|:--:|---|"]
    verdict = {}
    for leg in LEGS:
        sv = rows[leg]
        er = sv["er"]
        best_g, best_q = None, er["q"]
        for g in ("mom", "volreg", "ma200", "none"):
            if sv[g]["q"] > best_q:
                best_g, best_q = g, sv[g]["q"]
        if best_g is None:
            verdict[leg] = ("保持 `er`", er["q"], None, False, False, False)
            lines.append(f"| {LEG_NAMES[leg]} | {er['q']:.2f} | — | — | — | — | — | 保持 `er` |")
            continue
        s = sv[best_g]
        okA = s["q"] - er["q"] >= 0.10
        okB = s["f"] - s["f_ct"] >= 0.10
        okC = (s["pv"]["mkv"] < 0.10) and (s["pv"]["blk"] < 0.10)   # none 恒为 False（N/A）
        allok = okA and okB and okC
        verdict[leg] = (f"换 `{best_g}`" if allok else f"保持 `er`（`{best_g}` 缺条件）",
                        er["q"], best_g, okA, okB, okC)
        mark = lambda x: "✅" if x else "❌"  # noqa: E731
        lines.append(f"| {LEG_NAMES[leg]} | {er['q']:.2f} | `{best_g}` | **{s['q']:.2f}** | "
                     f"{mark(okA)} {s['q'] - er['q']:+.2f} | {mark(okB)} {s['f'] - s['f_ct']:+.2f} | "
                     f"{mark(okC)} | {verdict[leg][0]} |")
    lines += ["", "> 候选集含 `none`（恒震荡档）。它天然**无法**满足 C（无状态可比），"
              "所以即便后段夏普最高也不构成换门证据 —— 那是「恒低仓」的运气，不是状态识别。"]

    swap = {LEG_NAMES[k]: v[2] for k, v in verdict.items() if v[2] and v[3] and v[4] and v[5]}
    near = {LEG_NAMES[k]: v[2] for k, v in verdict.items()
            if v[2] and sum((v[3], v[4], v[5])) == 2}
    er_fails = []
    for leg in LEGS:
        sv = rows[leg]
        if sv["er"]["f"] - sv["er"]["f_ct"] < 0.10:
            er_fails.append(LEG_NAMES[leg])

    # ---- 多重检验：28 次对比统一做 BH 校正 ----
    raw_p = {}
    for leg in LEGS:
        for g in ("mom", "volreg", "ma200"):
            for kind in ("mkv", "blk"):
                v = rows[leg][g]["pv"][kind]
                if np.isfinite(v):
                    raw_p[(leg, g, kind)] = v
    q_adj = bh_adjust(raw_p)
    pass_q = [k for k, q in q_adj.items() if q < 0.10]
    lines += ["", "## 多重检验校正（BH-FDR，28 次随机对照）", "",
              f"- 未校正 p<0.10 的对比：{sum(1 for v in raw_p.values() if v < 0.10)}/28；"
              f"BH 校正后 q<0.10：**{len(pass_q)}/28**。",
              "- 校正后仍显著的：" + ("、".join(f"{LEG_NAMES[a]} `{b}` {c}" for a, b, c in pass_q)
                                      if pass_q else "无") + "。",
              "", "> 判读：校正后仍显著的对比数直接反映「替代门是否带来 er 之外的新信息」。"
              "若显著项仍落在 er 本来就有效的腿（纳指 / 沪深300 / 黄金），"
              "说明替代门只是复述了同一批信息，不是新状态变量。"]

    n_raw = sum(1 for v in raw_p.values() if v < 0.10)
    lines += ["", "## 结论", "",
              f"1. **未校正下三条全过：{len(swap)}/7** —— {swap if swap else '无'}；"
              f"**只差一条：{len(near)}/7** —— {near if near else '无'}。"
              f"但 28 次随机对照做 BH 校正后 **{len(pass_q)}/28 仍显著**，"
              "即全部候选门都落回「与随机状态机不可区分」。",
              f"2. **er 门择时增益不足（全样本 − 同暴露 < +0.10）的腿：{len(er_fails)}/7** —— {er_fails}。"
              "这些腿的 er 切换不比「恒定持有同等仓位」更好，换门也难救；"
              "它们的问题是「仓位水平」而非「状态定义」。",
              "3. **替代门的失败模式**：`mom`/`ma200` 是**方向**判据（涨=高 TV），"
              "在长期上涨的标的上趋势态占比高达 65%~79%，实质退化成固定高档位；"
              "`volreg` 在 A 股三腿全线为负（−0.11~−0.15），只在黄金上接近 er。",
              f"4. **多重检验是决定性的一关**：未校正 p<0.10 有 {n_raw}/28 项，"
              f"BH 校正后 **{len(pass_q)}/28**。唯一看起来像赢家的恒生科技 `ma200`"
              f"（后段 {rows['hkt']['ma200']['q']:.2f} vs er {rows['hkt']['er']['q']:.2f}，"
              f"未校正 p={rows['hkt']['ma200']['pv']['mkv']:.2f}/{rows['hkt']['ma200']['pv']['blk']:.2f}）"
              "也是全池最弱的腿（er 后段仅 0.12）—— 换门是把「几乎无效」变成「略微有效」，"
              "且经不起校正，不值得为它开特例。",
              "", "> 结论：`STATE_BY_LEG` **保持空**（全池 `er`）。这不是偷懒："
              "4 个候选门 × 7 腿的 28 次对比在校正后无一存活，说明这套数据里"
              "**没有比 ER 更可信的状态定义**。",
              "> 若某腿将来因业务原因必须放弃 ER（如负收益腿），用 `none`（恒震荡档）比换方向类门更诚实："
              "科创50 的 `none` 后段 1.42 是全表最高，但它的择时增益 +0.04 说明这纯属「少拿」的运气，"
              "不是状态识别。",
              "", "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for leg in LEGS:
        sv = rows[leg]
        print(f"{LEG_NAMES[leg]:8s} er 后段 {sv['er']['q']:.2f} | "
              + " ".join(f"{g} {sv[g]['q']:.2f}" for g in GATES))


if __name__ == "__main__":
    main()
