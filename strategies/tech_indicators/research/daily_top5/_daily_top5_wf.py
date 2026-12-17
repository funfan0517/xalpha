# -*- coding: utf-8 -*-
"""技术指标策略 · 每日滚动前五「防过拟合」三组对照。

问题：`_daily_top5_backtest.py` 里训练段年化 +14% / 检验段 +4.7%，主因是
每只标的从 18 种组合里按训练段夏普做「18 选 1」（样本内选优），加上每日换手偏高。
本脚本用同一套信号与回测引擎做三组对照（都只评估同一窗口）：

1. `baseline`：修正 `_win` 下标偏移后的原规则（每腿训练段选 1 种组合，每日轮动前五）；
2. `wf_top3`：**walk-forward 重选 + top3 等权组合**
   - 每季度末只用在当时之前的数据，对每只标的从 18 种组合里按回测夏普重选前 3；
   - 3 种组合的**最终目标仓位**等权平均（单组合最终仓位 = 组合仓位或 组合仓位×v20 波动仓位；
     与 `_daily_top5` 同规则），再按最终目标仓位排序取前 5，权重 = 1/5 × 最终目标仓位；
   - 季度内组合名单固定，下一季度末再重选；历史不足 `MIN_SEL_DAYS` 根时等权全部 18 种（无前视）；
3. `wf_top3_weekly`：在 2 的基础上加**周频 + 排名缓冲区 + 调权死区**
   - 只在每周最后一个交易日决策（周内不动）；
   - 已持仓只要还在前 `BUFFER` 名就保留（降换手）；
   - 目标权重相对上次变化 < `DEADBAND` 时维持旧权重（退出到 0 不受死区限制）；
4. 拆解对照：`base_buf_daily` / `wf_weekly_only` / `wf_buf_daily`，用于区分各改动的贡献。

限制：组合内部的 9 策略 top3 名单与 `_blend` 的 `delta` 仍沿用训练段 ≤2022-12-31
一次选定（与原规则同源），所以训练段及之前的 walk-forward 结果仍含这部分选择偏差；
**检验段 2023+ 是真正样本外**，判断以检验段为准。

成本/成交/年化口径与家族一致：单边 5bp、空仓货基 1.40%、T+1 收盘成交、365 日历日、
夏普 rf=0、预热 60 根。研究产物，不进每日看板/调度；模拟结果，非投资建议。

用法：python strategies/tech_indicators/research/daily_top5/_daily_top5_wf.py
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))           # research/daily_top5
_RES = os.path.dirname(_HERE)                                # research
_TI = os.path.dirname(_RES)                                  # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_TI))                # 仓库根
for _p in (_ROOT, _TI, os.path.join(_RES, "strategy_compare")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _daily_top5 as D  # noqa: E402
import _daily_top5_backtest as B  # noqa: E402
import _cost  # noqa: E402

base = B.base
FEE = base.FEE_SIDE
CASH = base.CASH_PER_BAR
WARMUP = base.WARMUP
HOLD_MAX = B.HOLD_MAX
SLICE_W = B.SLICE_W
BUFFER = 8                 # 已持仓在前 8 名内保留
DEADBAND = 0.05            # 目标权重变化 <5pp 不动
MIN_SEL_DAYS = 120         # 滚动选组合最少需要的预热后净值点数
TOP_K = 3                  # 每腿选前 3 种组合等权
TRAIN_END = B.TRAIN_END
TEST_START = B.TEST_START
OUT_MD = os.path.join(_HERE, "_daily_top5_wf_report.md")
OUT_JSONL = os.path.join(_HERE, "_daily_top5_wf.jsonl")
COMBO_NAMES = D.COMBO_NAMES
VL_COMBOS = D.VL_COMBOS


def _leg_eq(sig, close, s=WARMUP):
    """单标的仓位序列净值（向量化，与 base.backtest 的 T+1 索引逐项一致）。"""
    sig = np.clip(np.asarray(sig, dtype=float), 0.0, 1.0)
    n = len(close)
    if n <= s + 1:
        return np.ones(max(n - s, 1), dtype=float)
    m = n - s - 1
    w = np.zeros(m, dtype=float)
    if m > 1:
        w[1:] = sig[s:n - 2]
    wp = np.zeros(m, dtype=float)
    if m > 2:
        wp[2:] = sig[s:n - 3]
    r = close[1:] / close[:-1] - 1.0
    rstep = r[s:]
    steps = 1.0 + w * rstep + (1.0 - w) * CASH - np.abs(w - wp) * FEE
    return np.r_[1.0, np.cumprod(steps)]


def _quarter_ends(idx):
    """全日历上每个自然季度的最后一个交易日。"""
    tmp = pd.DataFrame({"d": idx}, index=idx)
    return [pd.Timestamp(x) for x in
            tmp.groupby([idx.year, idx.quarter])["d"].max().sort_values().tolist()]


def _weekly_ends(idx):
    """每个 ISO 周最后一个交易日。"""
    iso = idx.isocalendar()
    s = pd.Series(idx, index=idx)
    return [pd.Timestamp(x) for x in
            s.groupby([iso["year"].values, iso["week"].values]).max().tolist()]


def _select_top3(eq_paths, dates, k):
    """用 [dates[k-WARMUP] .. dates[k-1]] 的净值给 18 种组合排序，返回前 3 的序号。"""
    m = k - WARMUP
    if m < MIN_SEL_DAYS:
        return list(range(len(COMBO_NAMES)))
    dts = dates[WARMUP:k]
    scored = []
    for ci in range(len(COMBO_NAMES)):
        eq = eq_paths[ci][:m]
        mm = _cost.perf(eq, dates=dts, periods=base.ANN)
        sh = mm["sharpe"] if mm["vol"] >= 1e-8 else 0.0
        scored.append((sh, mm["ann"], -ci, ci))
    scored.sort(reverse=True)
    return [x[3] for x in scored[:TOP_K]]


def build_wf_signals(items, idx, lk, asof):
    """逐腿 walk-forward 选 top3 组合等权 -> 全池 F_wf / SP_wf（与 idx 对齐）。"""
    decisions = _quarter_ends(idx)
    dec_np = np.array(decisions, dtype="datetime64[ns]")
    codes = sorted(it["code"] for it in items)
    F_wf = pd.DataFrame(0.0, index=idx, columns=codes)
    SP_wf = pd.DataFrame(0.0, index=idx, columns=codes)
    n_events = 0
    for it in items:
        code = it["code"]
        dts_s = [d for d in it["dates"] if d <= asof]
        if not dts_s:
            continue
        n = len(dts_s)
        dts = pd.to_datetime(dts_s)
        dts_np = np.array(dts, dtype="datetime64[ns]")
        close = base._arr(lk[code]["close"][:n])
        vl = np.clip(base._arr(it["vl"])[:n], 0.0, 1.0)
        nc = len(COMBO_NAMES)
        strat = np.zeros((nc, n), dtype=float)
        final = np.zeros((nc, n), dtype=float)
        eq_paths = []
        for ci, c in enumerate(COMBO_NAMES):
            b = np.clip(base._arr(it["blends"][c])[:n], 0.0, 1.0)
            strat[ci] = b
            final[ci] = b if c in VL_COMBOS else b * vl
            eq_paths.append(_leg_eq(final[ci], close))
        # 每个季度末只用当日及之前数据选 top3
        sels = []
        for d in decisions:
            k = int(np.searchsorted(dts_np, np.datetime64(d, "ns"), side="right"))
            sels.append(_select_top3(eq_paths, dts, k))
        # 将选择结果铺到每条日期：取 ≤ 该日的最后一个决策；之前用全部 18 种等权
        pos = np.searchsorted(dec_np, dts_np, side="right") - 1
        strat_wf = np.zeros(n, dtype=float)
        final_wf = np.zeros(n, dtype=float)
        for di in np.unique(pos):
            mask = pos == di
            sel = sels[int(di)] if di >= 0 else list(range(nc))
            strat_wf[mask] = strat[sel][:, mask].mean(axis=0)
            final_wf[mask] = final[sel][:, mask].mean(axis=0)
            if di >= 0:
                n_events += 1
        # 预热前统一置 0（与 baseline / base.backtest 同口径）
        if n > WARMUP:
            strat_wf[:WARMUP] = 0.0
            final_wf[:WARMUP] = 0.0
        SP_wf[code] = pd.Series(strat_wf, index=dts).reindex(idx).ffill().fillna(0.0)
        F_wf[code] = pd.Series(final_wf, index=dts).reindex(idx).ffill().fillna(0.0)
    return F_wf, SP_wf, n_events


def build_rule_targets(F, SP, V, idx, s, decision_dates, buffer=0, deadband=0.0):
    """按给定决策日调仓，可选排名缓冲区与调权死区 -> 目标权重矩阵。"""
    cols = list(F.columns)
    col_pos = {c: i for i, c in enumerate(cols)}
    W = pd.DataFrame(0.0, index=idx, columns=cols)
    rebal = set(decision_dates)
    Fv, SPv, Vv = F.to_numpy(), SP.to_numpy(), V.to_numpy()
    cur_w, prev_w, prev_hold = {}, {}, []
    for i, d in enumerate(idx):
        if i >= s and pd.Timestamp(d) in rebal:
            ok = Vv[i]
            cand = sorted([j for j in range(len(cols)) if ok[j]],
                          key=lambda j: (-Fv[i, j], -SPv[i, j], cols[j]))
            rank_pos = {cols[j]: k + 1 for k, j in enumerate(cand)}
            keep = ([c for c in prev_hold if c in rank_pos and rank_pos[c] <= buffer][:HOLD_MAX]
                    if buffer > 0 else [])
            selected = list(keep)
            for j in cand:
                if len(selected) >= HOLD_MAX:
                    break
                if cols[j] not in selected:
                    selected.append(cols[j])
            desired = {c: SLICE_W * max(0.0, min(1.0, float(Fv[i, col_pos[c]])))
                       for c in selected}
            new_w = {}
            for c in set(desired) | set(prev_w):
                nw = desired.get(c, 0.0)
                ow = prev_w.get(c, 0.0)
                if nw <= 0.0:
                    v = 0.0
                elif deadband > 0 and ow > 0.0 and abs(nw - ow) < deadband:
                    v = ow
                else:
                    v = nw
                if v > 0.0:
                    new_w[c] = min(v, SLICE_W)
            cur_w = new_w
            prev_w = dict(new_w)
            prev_hold = list(selected)
        for c, v in cur_w.items():
            W.iat[i, col_pos[c]] = v
    return W


def _yearly(eq, idx, s):
    s_eq = pd.Series(eq, index=idx[s:])
    out = {}
    prev = 1.0
    for y in sorted(set(idx[s:].year)):
        sub = s_eq[s_eq.index.year == y]
        if len(sub) == 0:
            continue
        # 首日收盘前的基准 = 上一年的净值末值
        first_pos = s_eq.index.get_loc(sub.index[0])
        base_v = s_eq.iloc[first_pos - 1] if first_pos > 0 else prev
        out[str(int(y))] = float(sub.iloc[-1] / base_v - 1.0)
        prev = float(sub.iloc[-1])
    return out


def main():
    items, codes, idx, C, R, F, SP, V, meta = B.load_panels()
    if not items or not all("blends" in it for it in items):
        raise RuntimeError("_daily_top5.prepare() 未返回 blends，检查 _daily_top5.py")
    asof = str(idx[-1].date())
    lk = json.load(open(os.path.join(base.DATA, "_long_klines.json"), encoding="utf-8"))
    nvalid = V.sum(axis=1).to_numpy()
    s = int(np.argmax(nvalid >= HOLD_MAX))
    if not (nvalid >= HOLD_MAX).any():
        raise RuntimeError("有效标的不足 5 只")

    # 基准组合净值（池内等权）与三组目标权重
    Rw = R.where(V, 0.0)
    b_ret = (Rw.sum(axis=1) / V.sum(axis=1).replace(0, np.nan)).fillna(0.0).to_numpy()
    bench_nav = np.empty(len(idx) - s, dtype=float)
    bench_nav[0] = 1.0
    for k in range(1, len(bench_nav)):
        bench_nav[k] = bench_nav[k - 1] * (1.0 + b_ret[s + k])

    F_wf, SP_wf, n_events = build_wf_signals(items, idx, lk, asof)
    W_base = B.build_targets(F, SP, V)
    W_wf = B.build_targets(F_wf, SP_wf, V)
    weekly_dates = [d for d in _weekly_ends(idx) if d >= idx[s]]
    daily_dates = list(idx[s:])
    W_base_buf = build_rule_targets(F, SP, V, idx, s, daily_dates,
                                    buffer=BUFFER, deadband=DEADBAND)
    W_weekly_only = build_rule_targets(F_wf, SP_wf, V, idx, s, weekly_dates)
    W_buf_daily = build_rule_targets(F_wf, SP_wf, V, idx, s, daily_dates,
                                     buffer=BUFFER, deadband=DEADBAND)
    W_weekly = build_rule_targets(F_wf, SP_wf, V, idx, s, weekly_dates,
                                  buffer=BUFFER, deadband=DEADBAND)

    variants = [
        ("baseline", "原规则（修正 _win）", W_base),
        ("base_buf_daily", "原规则 + 缓冲/死区（每日）", W_base_buf),
        ("wf_top3", "walk-forward 选前3组合等权（每日）", W_wf),
        ("wf_weekly_only", "WF前3 + 仅周频", W_weekly_only),
        ("wf_buf_daily", "WF前3 + 缓冲/死区（每日）", W_buf_daily),
        ("wf_top3_weekly", "WF前3 + 周频/缓冲/死区", W_weekly),
    ]
    windows = [
        ("全样本", None, None),
        ("训练段 ≤2022-12-31", idx[s], TRAIN_END),
        ("检验段 2023+", TEST_START, idx[-1]),
    ]

    out_rows, yearly, raw = {}, {}, {}
    for key, label, W in variants:
        eq, P = B.simulate(W, R, s)
        raw[key] = dict(label=label, eq=eq, P=P, W=W)
        out_rows[key] = {}
        for tag, d0, d1 in windows:
            out_rows[key][tag] = B._window_rows(eq, P, idx, s, bench_nav, d0, d1)
        yearly[key] = _yearly(eq, idx, s)

    doc = dict(
        asof=asof, start=str(idx[s].date()),
        params=dict(hold_max=HOLD_MAX, slice_w=SLICE_W, fee_side=FEE,
                    cash_annual=_cost.CASH_ANNUAL, warmup=WARMUP,
                    min_sel_days=MIN_SEL_DAYS, top_k=TOP_K,
                    buffer=BUFFER, deadband=DEADBAND,
                    reselect="quarter-end walk-forward (expanding)",
                    weekly="last trading day of ISO week"),
        wf_events=n_events,
        windows={k: out_rows[k] for k, _, _ in variants},
        yearly=yearly,
    )
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # 报告
    L = [
        "# 技术指标策略 · 每日滚动前五「防过拟合」三组对照", "",
        f"> 由 `strategies/tech_indicators/research/daily_top5/_daily_top5_wf.py` 生成（{asof}）。",
        "> 27 只标的 · 资金等分 5 份（每份 20%）× 最终目标仓位 · 剩余货基 1.40% · "
        "单边 5bp · T+1 收盘成交 · 年化 365 日历日 · 夏普 rf=0。", "",
        "## 0. 结论速览", "",
    ]
    for key, label, _ in variants:
        r = out_rows[key]["检验段 2023+"]
        if r:
            L.append(
                f"- **{label} · 检验段（{r['start']} ~ {r['end']}）**：年化 {B._fmt_pct(r['ann'])}、"
                f"最大回撤 {B._fmt_mdd(r['mdd'])}、卡玛 {r['calmar']:.2f}、夏普 {r['sharpe']:.2f}、"
                f"年调仓 {r['rebal_per_year']:.1f} 次、年换手 {r['turnover_per_year']:.1f} 倍。")
    L += ["", "## 1. 三组定义", "",
          "1. **baseline**：修复 `_daily_top5.py::_win` 下标偏移后的原规则——每腿用训练段 ≤2022-12-31 "
          "从 18 种组合里选 1 种，每日按最终目标仓位排序取前 5。",
          "2. **wf_top3**：每季度末只用当时及之前的数据，对每腿按回测夏普从 18 种组合里重选前 3，"
          "3 种组合的最终目标仓位等权平均（单组合最终仓位口径同报告：含波动层组合 = 组合仓位，"
          "其余 = 组合仓位 × v20 波动仓位），再按最终目标仓位排序取前 5；历史不足 "
          f"{MIN_SEL_DAYS} 根时等权全部 18 种（不引入未来数据）。",
          f"3. **wf_top3_weekly**：在 wf_top3 上改为每周最后交易日决策、已持仓在前 {BUFFER} 名内保留、"
          f"目标权重变化 < {DEADBAND:.0%} 不动（降到 0 不受死区限制）。",
          f"4. 拆解对照：`base_buf_daily`（原规则 + 缓冲/死区，每日）、`wf_weekly_only`（仅周频，"
          "无缓冲/死区）与 `wf_buf_daily`（每日 + 缓冲/死区），用于区分各改动的贡献。", "",
          "> 限制：组合内部的 9 策略 top3 名单与 `_blend` 的 `delta` 仍沿用训练段 ≤2022 一次选定，"
          "因此训练段及之前仍含这部分样本内选择偏差；**判断增量以检验段 2023+ 为准**。", "",
          "## 2. 分窗口绩效", "",
          "| 窗口 | 方案 | 区间 | 年化 | 最大回撤 | 卡玛 | 夏普 | 年化波动 | 平均总仓位 | 年调仓次数 | 年换手(单边) |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag, _, _ in windows:
        for key, label, _ in variants:
            r = out_rows[key][tag]
            if not r:
                continue
            L.append(f"| {tag} | {label} | {r['start']} ~ {r['end']} | "
                     f"{B._fmt_pct(r['ann'])} | {B._fmt_mdd(r['mdd'])} | {r['calmar']:.2f} | "
                     f"{r['sharpe']:.2f} | {r['vol'] * 100:.2f}% | {r['avg_gross'] * 100:.1f}% | "
                     f"{r['rebal_per_year']:.1f} 次/年 | {r['turnover_per_year']:.2f} 倍/年 |")
        rb = out_rows["baseline"][tag]["bench"]
        L.append(f"| {tag} | 池内等权买入持有 | {out_rows['baseline'][tag]['start']} ~ "
                 f"{out_rows['baseline'][tag]['end']} | {B._fmt_pct(rb['ann'])} | "
                 f"{B._fmt_mdd(rb['mdd'])} | {rb['calmar']:.2f} | {rb['sharpe']:.2f} | "
                 f"{rb['vol'] * 100:.2f}% | 100.0% | — | — |")

    L += ["", "## 3. 运行特征（检验段 2023+）", "",
          "| 方案 | 平均现金 | 平均持仓只数 | 调仓日数 | 年调仓次数 | 年交易腿数 | 年换手(单边) | 年费拖累(bp) | 区间总收益 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, label, _ in variants:
        r = out_rows[key]["检验段 2023+"]
        if not r:
            continue
        L.append(f"| {label} | {r['avg_cash'] * 100:.1f}% | {r['avg_n_hold']:.1f} 只 | "
                 f"{r['rebal_days']} | {r['rebal_per_year']:.1f} 次/年 | "
                 f"{r['legs_per_year']:.1f} 条/年 | {r['turnover_per_year']:.2f} 倍/年 | "
                 f"{r['fee_per_year'] * 1e4:.1f} | {B._fmt_pct(r['total'])} |")

    years = sorted(set().union(*[set(v) for v in yearly.values()]))
    L += ["", "## 4. 分年度收益", "",
          "| 年份 | " + " | ".join(label for _, label, _ in variants) + " |",
          "|---|" + "---:|" * len(variants)]
    for y in years:
        cells = [f"{yearly[k][y] * 100:+.2f}%" if y in yearly[k] else "—"
                 for k, _, _ in variants]
        L.append(f"| {y} | " + " | ".join(cells) + " |")

    L += ["", "## 5. 读法与边界", "",
          "- `baseline` 的 `_win` 已修：选择窗口严格截止 2022-12-31，不再混入 2023 年初约 60 根 bar。",
          "- `wf_top3` 的季度重选全部只用决策日及之前的数据；但 9 策略 top3 与 `_blend` delta 仍来自"
          "训练段一次选择，这是三组共同继承的偏差，检验段仍为样本外。",
          "- 训练段及之前含样本内选优，只作对照，不用于判断改进；以 2023+ 段夏普、回撤、换手综合看。",
          "- 机械规则输出，非投资建议。研究产物，**不进每日看板/调度**；若采纳需另行固化并经用户同意（§9 纪律）。", ""]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))

    print(f"[wf对照] asof {asof} · 起点 {idx[s].date()} · 季度重选事件 {n_events}")
    for key, label, _ in variants:
        r = out_rows[key]["检验段 2023+"]
        if r:
            print(f"[wf对照·{key}] 检验段 年化 {B._fmt_pct(r['ann'])} 回撤 {B._fmt_mdd(r['mdd'])} "
                  f"卡玛 {r['calmar']:.2f} 夏普 {r['sharpe']:.2f} 年调仓 {r['rebal_per_year']:.1f} "
                  f"年换手 {r['turnover_per_year']:.1f}")
    print(f"[wf对照] 报告 -> {OUT_MD}")
    print(f"[wf对照] 明细 -> {OUT_JSONL}")


if __name__ == "__main__":
    main()
