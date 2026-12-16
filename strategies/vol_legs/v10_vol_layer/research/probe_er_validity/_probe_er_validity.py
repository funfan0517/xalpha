# -*- coding: utf-8 -*-
"""ER(20) 状态机有效性审计：它到底有没有信息？四组对照。

背景：此前所有 TV 方法论都建立在 ER(20) ≥0.40 趋势 / ≤0.30 震荡 / 中间滞回 之上，
但从没单独验证过这个状态机本身。本探针用四组对照审计：

1) 条件收益：ER 趋势态 vs 震荡态的「次日收益」（仓位真正赚的那天）、未来 5/20 日收益、
   以及未来已实现波动 —— 状态若有信息，应体现在这些差异上。
2) 同暴露恒定仓位基准：拿 ER 策略的平均仓位一直持有（零换手），比较夏普/回撤 ——
   若 ER 策略不显著优于它，说明「择时」没创造价值，只是「少拿」。
3) 随机状态机对照：
   - i.i.d. 随机（同趋势态占比）
   - 马尔可夫随机（同转移概率，保留持续性）
   - ER 状态按 20 日块打乱（保留局部持续性、破坏与收益的对齐）
   各跑 200 次取夏普分布，看真实 ER 是否在分布内（在分布内 = 无技能）。
4) 替代状态变量（同样切 TV 10/20，同样死区）：
   - MOM20：过去 20 日收益 > 0
   - VOLREG：vol20 < 其 756 日中位（低波动=好状态）
   - MA200：收盘 > 200 日均线
   - ER 反向（高 ER 反而压仓）
   若某替代状态显著赢 ER，则 ER 状态机不是最优的「状态定义」。

口径：与生产一致（min(1,TV/vol20)、死区 10pp+5 日、T+1、成本 0.1%、空仓 1.40%、预热 300、后段 40%）。
只做研究，不改生产代码。产物：`_probe_er_validity.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_er_validity.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W = 300
CUT = 0.60
RNG = np.random.default_rng(20261214)
N_SIM = 200


def run_state(px, sig, vol, state, lo=0.10, hi=0.20):
    """给定布尔状态序列，跑 TV 切换策略，返回 (nav, state生产仓位)。"""
    tv_s = pd.Series(np.where(state, hi, lo), index=px.index)
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, 0.10, 5).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def sharpe_of(nav, w0, w1):
    p = pt.perf(nav.iloc[w0:w1])
    return p["sharpe"] if np.isfinite(p["sharpe"]) else -9.0


def markov_sim(state_arr, n_sim):
    """用真实状态的转移概率模拟随机状态序列（保留持续性，破坏与收益对齐）。"""
    v = state_arr.astype(int)
    p11 = float(np.mean(v[1:][v[:-1] == 1])) if np.any(v[:-1] == 1) else float(v.mean())
    p01 = float(np.mean(v[1:][v[:-1] == 0])) if np.any(v[:-1] == 0) else float(v.mean())
    out = np.empty((n_sim, len(v)), dtype=bool)
    for k in range(n_sim):
        seq = np.empty(len(v), dtype=bool)
        seq[0] = RNG.random() < v.mean()
        for i in range(1, len(v)):
            p = p11 if seq[i-1] else p01
            seq[i] = RNG.random() < p
        out[k] = seq
    return out


def main():
    lines = [
        "# V10 · ER(20) 状态机有效性审计（四组对照）", "",
        "> 此前 TV 方法论全部假设 ER 状态机有效。本探针直接审计这个假设。", "",
        "## 0. 方法", "",
        "1. **条件收益**：ER 趋势态 vs 震荡态下次日收益（仓位真正赚的那天）、未来 5/20 日收益、未来 20 日已实现波动。",
        "2. **同暴露基准**：ER 策略的平均仓位恒定持有（零换手），比较夏普/回撤。",
        "3. **随机对照**（200 次）：i.i.d. 随机、马尔可夫随机（同转移概率）、ER 状态 20 日块打乱。",
        "4. **替代状态**：MOM20 / VOLREG(低波动) / MA200 / ER 反向，同样切 TV 10/20。", "",
    ]
    summary = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        er = pt.efficiency_ratio(px)
        state = pt.er_state(er, 0.40, 0.30)
        vol = pt.vol20_of(sig).reindex(px.index)
        n = len(px)
        cut = W + int((n - W) * CUT)
        sa = state.to_numpy()

        # ---- 1. 条件收益 ----
        ret1 = px.pct_change().shift(-1)          # t 日决策 → t+1 收益
        ret5 = px.pct_change(5).shift(-5) / 5
        ret20 = px.pct_change(20).shift(-20) / 20
        fvol20 = ret1.rolling(20).std().shift(-20) * np.sqrt(252)
        s1 = state.iloc[W:cut]
        cond = {}
        for lab, series in (("r1", ret1), ("r5", ret5), ("r20", ret20), ("fvol", fvol20)):
            x = series.reindex(px.index).iloc[W:cut]
            t = x[s1].dropna()
            c = x[~s1].dropna()
            cond[lab] = (float(t.mean()), float(c.mean()), float(t.mean() - c.mean()),
                         float(t.std()), float(c.std()))

        # ---- 2. 同暴露基准 ----
        nav_er, st_er = run_state(px, sig, vol, state)
        pos = float(st_er.shift(1).reindex(px.index).iloc[W:].mean())
        nav_const = pt.vl.run_leg(pd.Series(pos, index=px.index), px)
        f_er, q_er = pt.perf(nav_er.iloc[W:]), pt.perf(nav_er.iloc[cut:])
        f_ct, q_ct = pt.perf(nav_const.iloc[W:]), pt.perf(nav_const.iloc[cut:])

        # ---- 3. 随机对照 ----
        frac = float(state.iloc[W:].mean())
        st_full = sa.copy()
        rand_sharpe = {"iid": [], "markov": [], "block": []}
        for k in range(N_SIM):
            if k < N_SIM // 3:
                seq = RNG.random(n) < frac
            elif k < 2 * N_SIM // 3:
                seq = markov_sim(sa, 1)[0]
            else:
                seq = sa.copy()
                blk = 20
                idx = np.arange(0, n, blk)
                perm = RNG.permutation(len(idx))
                for a, b in zip(idx, idx[perm]):
                    m = min(blk, n - a, n - b)
                    seq[a:a+m] = sa[b:b+m]
            seq[:W] = sa[:W]                     # 预热期保持一致
            nv, _ = run_state(px, sig, vol, pd.Series(seq, index=px.index))
            rand_sharpe["iid" if k < N_SIM//3 else ("markov" if k < 2*N_SIM//3 else "block")].append(
                sharpe_of(nv, W, n))
        real_q = sharpe_of(nav_er, cut, n)
        pvals = {k: float(np.mean(np.array(v) >= real_q)) for k, v in rand_sharpe.items()}
        rand_stats = {k: (float(np.mean(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95)))
                      for k, v in rand_sharpe.items()}

        # ---- 4. 替代状态 ----
        alt = {}
        alt["MOM20"] = (px.pct_change(20) > 0)
        alt["VOLREG(低波动)"] = (vol < vol.rolling(756, min_periods=252).median())
        ma200 = px.rolling(200, min_periods=200).mean()
        alt["MA200"] = (px > ma200)
        alt["ER反向"] = (~state)
        alt_perf = {}
        for lab, s_alt in alt.items():
            s_alt = s_alt.reindex(px.index).fillna(False)
            nv, _ = run_state(px, sig, vol, s_alt)
            f, q = pt.perf(nv.iloc[W:]), pt.perf(nv.iloc[cut:])
            alt_perf[lab] = (f["sharpe"], q["sharpe"])

        summary[leg] = dict(cond=cond, f_er=f_er, q_er=q_er, f_ct=f_ct, q_ct=q_ct,
                            pos=pos, pvals=pvals, rand=rand_stats, alt=alt_perf,
                            real_q=real_q, frac=frac, years=(px.index[-1]-px.index[W]).days/365.25)
        s = summary[leg]
        lines += [f"## {LEG_NAMES[leg]}（`{leg}` · {s['years']:.1f} 年 · 趋势态占比 {frac:.0%}）", "",
                  "### 1. 条件收益（趋势态 vs 震荡态）", "",
                  "| 指标 | 趋势态均值 | 震荡态均值 | 差 | 趋势态std | 震荡态std |", "|---|---:|---:|---:|---:|---:|"]
        for lab, cn in (("次日收益", "r1"), ("未来5日日均", "r5"), ("未来20日日均", "r20"), ("未来20日波动", "fvol")):
            t, c, d, ts, cs = cond[cn]
            lines.append(f"| {lab} | {t:+.3%} | {c:+.3%} | {d:+.3%} | {ts:.2%} | {cs:.2%} |")
        lines += ["", "### 2. 同暴露基准 & 3. 随机对照", "",
                  f"- 全样本夏普：ER 策略 **{f_er['sharpe']:.2f}** vs 同暴露恒定仓位 {f_ct['sharpe']:.2f}"
                  f"（回撤 {f_er['mdd']:.2%} vs {f_ct['mdd']:.2%}，平均仓位 {pos:.0%}）",
                  f"- 后段夏普：ER 策略 **{real_q:.2f}**；随机分布（均值 / 5% / 95%）：" +
                  "；".join(f"{k} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}（ER 分位 p={pvals[k]:.2f}）"
                           for k, v in rand_stats.items()), "",
                  "### 4. 替代状态（全/后 夏普）", "",
                  "| 状态变量 | 全夏普 | 后段夏普 |", "|---|---:|---:|"]
        lines.append(f"| **ER(基准)** | {f_er['sharpe']:.2f} | {real_q:.2f} |")
        for lab, (f, q) in alt_perf.items():
            lines.append(f"| {lab} | {f:.2f} | {q:.2f} |")
        lines.append("")

    # 总表
    lines += ["## 总表：ER 状态机是否在随机分布外（后段夏普 p 值）", "",
              "| 腿 | ER后段 | 同暴露夏普 | i.i.d. p | 马尔可夫 p | 块打乱 p | ER vs 最佳替代 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for leg in LEGS:
        s = summary[leg]
        best_alt = max(s["alt"].items(), key=lambda kv: kv[1][1])
        lines.append(f"| {LEG_NAMES[leg]} | {s['real_q']:.2f} | {s['f_ct']['sharpe']:.2f} | "
                     f"{s['pvals']['iid']:.2f} | {s['pvals']['markov']:.2f} | {s['pvals']['block']:.2f} | "
                     f"ER {s['real_q']:.2f} vs {best_alt[0]} {best_alt[1][1]:.2f} |")

    # 结论
    sig_count = {k: sum(1 for leg in LEGS if summary[leg]["pvals"][k] < 0.05) for k in ("iid", "markov", "block")}
    exp_count = sum(1 for leg in LEGS if summary[leg]["f_er"]["sharpe"] > summary[leg]["f_ct"]["sharpe"] + 0.10)
    alt_win = {}
    for leg in LEGS:
        s = summary[leg]
        best_alt = max(s["alt"].items(), key=lambda kv: kv[1][1])
        if best_alt[1][1] > s["real_q"]:
            alt_win[LEG_NAMES[leg]] = best_alt[0]
    lines += ["", "## 结论", "",
              f"1. **条件收益**：见逐腿表。若趋势态次日收益均值 ≤ 震荡态且未来波动无差，"
              "说明 ER 状态对未来收益/风险都没有预测力 —— 它只是描述过去路径。",
              f"2. **同暴露对照**：仅 {exp_count}/7 腿的 ER 策略全样本夏普比同暴露恒定仓位高 >0.10。"
              "若多数腿 ER ≈ 同暴露，则 ER 的「择时」未创造价值，收益来自仓位水平。",
              f"3. **随机对照**：ER 后段夏普显著（p<0.05）超过 i.i.d. 随机 {sig_count['iid']}/7 腿、"
              f"超过马尔可夫随机 {sig_count['markov']}/7 腿、超过块打乱 {sig_count['block']}/7 腿。"
              "若多数 p 值 >0.05，则 ER 状态与收益的对齐不比随机强。",
              f"4. **替代状态**：{len(alt_win)}/7 腿有替代状态变量后段夏普超过 ER —— {alt_win}。"
              "若有稳定赢家，ER 不是最好的状态定义。", "",
              "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for leg in LEGS:
        s = summary[leg]
        print(f"{LEG_NAMES[leg]:8s} 同暴露ER/const {s['f_er']['sharpe']:.2f}/{s['f_ct']['sharpe']:.2f} "
              f"p(iid/mkv/blk) {s['pvals']['iid']:.2f}/{s['pvals']['markov']:.2f}/{s['pvals']['block']:.2f}")


if __name__ == "__main__":
    main()
