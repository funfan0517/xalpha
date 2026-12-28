# -*- coding: utf-8 -*-
"""tech_indicators 单指标「网上常见口径对比」研究的共用框架（v11/v12/v13/v14/v15 同族）。

参照 `v13_macd/research/macd_calibers/_macd_calibers.py` 的口径：
- 家族统一回测引擎（`../backtest.py` + `_cost.py`）：0/1 仓位、T 日收盘出信号、
  T+1 日收盘成交、单边 5bp、空仓货基 1.40% 年化、365 日历日、夏普 rf=0；
- 全部候选信号仅用 t 及以前数据（严格因果、无未来函数）；
- 汇总 = 全池逐标的中位数；有效性 = 全池等权日再平衡组合按 AGENTS.md §11 三段检验
  （路径 A 常规增强 / 路径 B 回撤改善，两条路径均要求平均暴露 ≥20%）；
- 最优可执行口径 = §11 通过的候选中，全池等权组合夏普最高者。

各变体的研究脚本只需定义自己的候选口径列表并调用 `run_study()`；
产物落在各变体 `research/<topic>/` 下，与脚本同名 `.md` / `.jsonl` / `.png`。
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa
    pass


def load_module(path, name):
    """按独立命名载入模块（可重复载入，避免 sys.modules 名字冲突）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def setup(here):
    """推导仓库路径并把根目录/家族目录/研究目录加入 sys.path。"""
    res = os.path.dirname(here)
    variant = os.path.dirname(res)
    ti = os.path.dirname(variant)
    root = os.path.dirname(os.path.dirname(ti))
    for p in (root, ti, res, here):
        if p not in sys.path:
            sys.path.insert(0, p)
    base = load_module(os.path.join(ti, "backtest.py"), "_cal_base_" + os.path.basename(variant))
    pool = load_module(os.path.join(ti, "_pool.py"), "_cal_pool_" + os.path.basename(variant))
    return base, pool, variant, ti


def arr(x):
    return np.array([np.nan if v is None else float(v) for v in x], dtype=float)


def cross_up(a, b):
    up = np.zeros(len(a), dtype=bool)
    up[1:] = (a[1:] > b[1:]) & (a[:-1] <= b[:-1])
    fin = np.isfinite(a) & np.isfinite(b)
    up[1:] &= fin[1:] & fin[:-1]
    return up


def cross_dn(a, b):
    dn = np.zeros(len(a), dtype=bool)
    dn[1:] = (a[1:] < b[1:]) & (a[:-1] >= b[:-1])
    fin = np.isfinite(a) & np.isfinite(b)
    dn[1:] &= fin[1:] & fin[:-1]
    return dn


def state_machine(n, buy, sell, valid=None):
    """边界/NaN 维持上一状态的 0/1 仓位。"""
    sig = np.zeros(n, dtype=int)
    p = 0
    for t in range(1, n):
        if valid is not None and not valid[t]:
            sig[t] = p
            continue
        if buy[t]:
            p = 1
        elif sell[t]:
            p = 0
        sig[t] = p
    return sig


def weekly_bull(close, dates, kind="ma", span=10):
    """周线多头（按周结束日时间序、只用已完成周，无前视）。

    kind="ma"  : 周收盘 > 周 N 均线（N=span）
    kind="kdj" : 周 K > 周 D（周线 KDJ(9,3,3)）
    kind="boll": 周收盘 > 周布林中轨（N=span 周）
    """
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    s = pd.Series(arr(close), index=idx)
    iso = idx.isocalendar()
    key = pd.Index([f"{y}-{w}" for y, w in zip(iso.year, iso.week)])
    wk_close = s.groupby(key).last()
    wk_end = pd.Series(idx, index=key).groupby(level=0).max()
    order = np.argsort(pd.to_datetime(wk_end.to_numpy()).to_numpy())
    wk_close = wk_close.iloc[order]
    wk_end = wk_end.iloc[order]
    if kind == "ma":
        bull = wk_close > wk_close.rolling(span, min_periods=span).mean()
    elif kind == "boll":
        bull = wk_close > wk_close.rolling(span, min_periods=span).mean()
    elif kind == "kdj":
        roll = wk_close.rolling(9, min_periods=9)
        lo, hi = roll.min(), roll.max()
        rsv = (wk_close - lo) / (hi - lo)
        rsv = rsv.where(hi != lo, 0.5)
        k = rsv.rolling(3, min_periods=3).mean()
        bull = k > k.rolling(3, min_periods=3).mean()
    else:
        raise ValueError(f"unknown weekly kind: {kind}")
    bull.index = pd.DatetimeIndex(wk_end.to_numpy())
    return bull.reindex(idx).astype("boolean").ffill().fillna(False).astype(bool).to_numpy()


def weekly_vol_bull(close, dates, volume, span=5):
    """周线量价多头：周成交量 > 周 N 均量 且 周收盘上涨（按周结束日锚，无前视）。"""
    idx = pd.DatetimeIndex(pd.to_datetime(dates))
    s = pd.Series(arr(close), index=idx)
    v = pd.Series(arr(volume), index=idx)
    iso = idx.isocalendar()
    key = pd.Index([f"{y}-{w}" for y, w in zip(iso.year, iso.week)])
    wk_close = s.groupby(key).last()
    wk_vol = v.groupby(key).sum()
    wk_end = pd.Series(idx, index=key).groupby(level=0).max()
    order = np.argsort(pd.to_datetime(wk_end.to_numpy()).to_numpy())
    wk_close, wk_vol, wk_end = wk_close.iloc[order], wk_vol.iloc[order], wk_end.iloc[order]
    bull = (wk_vol > wk_vol.rolling(span, min_periods=span).mean()) & (wk_close > wk_close.shift(1))
    bull.index = pd.DatetimeIndex(wk_end.to_numpy())
    return bull.reindex(idx).astype("boolean").ffill().fillna(False).astype(bool).to_numpy()


def agg(rows):
    ann = np.array([r["ann"] for r in rows])
    dd = np.array([r["dd"] for r in rows])
    sh = np.array([r["sharpe"] for r in rows])
    exp = np.array([r["exposure"] for r in rows])
    n_tr = np.array([r["n_trades"] for r in rows])
    ov = np.array([r["overlap_c1"] for r in rows])
    win = np.mean([r["win_rate"] for r in rows if np.isfinite(r["win_rate"])])
    return {
        "n_funds": len(rows), "ann": float(np.median(ann)), "dd": float(np.median(dd)),
        "sharpe": float(np.median(sh)), "exposure": float(np.median(exp)),
        "n_trades": float(np.median(n_tr)), "win_rate": float(win),
        "beat_ret": float(np.mean([r["ann"] > r["bh_ann"] for r in rows])),
        "beat_dd": float(np.mean([abs(r["dd"]) < abs(r["bh_dd"]) for r in rows])),
        "overlap_c1": float(np.mean(ov)),
    }


def _seg_sharpe(cost, eq, a, b):
    seg = eq.iloc[a:b]
    return cost.perf(seg.to_numpy(), dates=list(seg.index))["sharpe"]


def portfolio_stats(cost, eqs, rets, positions):
    """全池等权日再平衡组合：净值、分三段夏普、全样本夏普/MDD/暴露。"""
    ret_df = pd.DataFrame(rets).sort_index().fillna(0.0)
    eq = (1.0 + ret_df.mean(axis=1)).cumprod()
    pos_df = pd.DataFrame(positions).sort_index()
    n = len(eq)
    i1, i2 = int(n * 0.30), int(n * 0.60)
    segs = [_seg_sharpe(cost, eq, 0, i1), _seg_sharpe(cost, eq, i1, i2),
            _seg_sharpe(cost, eq, i2, n)]
    p = cost.perf(eq.to_numpy(), dates=list(eq.index))
    exposure = float(pos_df.mean(axis=1).mean())
    # 极低暴露口径在等权组合上会出现「几乎空仓 → 波动趋零 → 夏普爆炸」的数值伪影，
    # §11 的 20% 暴露门槛本就会否决它，这里直接置零并在报告中标注，避免误导。
    degenerate = exposure < 0.05
    if degenerate:
        segs, p = [0.0, 0.0, 0.0], dict(p, sharpe=0.0, mdd=0.0, ann=0.0)
    return {"eq": eq, "seg": segs, "sharpe": p["sharpe"], "mdd": p["mdd"],
            "ann": p["ann"], "exposure": exposure, "degenerate": degenerate}


def verdict(cand, bench):
    """按 AGENTS.md §11：路径 A 常规增强 / 路径 B 回撤改善；两条路径均须暴露≥20%。"""
    dseg = [cand["seg"][i] - bench["seg"][i] for i in range(3)]
    dfull = cand["sharpe"] - bench["sharpe"]
    dmdd = cand["mdd"] - bench["mdd"]
    exp = cand["exposure"]
    pass_a = all(x > 0 for x in dseg) and dfull > 0.10 and dmdd >= -0.02 and exp >= 0.20
    pass_b = all(x > -0.10 for x in dseg) and dfull > -0.10 and dmdd > 0.05 and exp >= 0.20
    tag = "路径A通过" if pass_a else ("路径B通过" if pass_b else "不通过")
    return tag, dseg, dfull, dmdd


def plot(port_eqs, ref_eqs, ref_code, n_codes, keys, colors, out_png):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    for ax, eqs, title in zip(axes, (port_eqs, ref_eqs),
                              (f"全池等权组合净值 · {n_codes} 只",
                               f"代表标的 {ref_code} 净值")):
        for k in keys:
            if k in eqs:
                ax.plot(eqs[k].index, eqs[k].to_numpy(), label=k,
                        color=colors.get(k), linewidth=1.2)
        if "BH" in eqs:
            ax.plot(eqs["BH"].index, eqs["BH"].to_numpy(), label="BH",
                    color="#888", linewidth=1.1, linestyle=":")
        ax.set_title(title)
        ax.set_ylabel("净值（起=1）")
        ax.grid(alpha=0.3)
        ax.legend(ncol=7, fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print("图:", out_png)


def run_study(here, title, indicator_desc, calibers, legacy_signal,
              colors=None, ref_pref="159218", extra_notes=None):
    """跑完一类指标的口径对比，产出 .md / .jsonl / .png，并返回 (summary, ports, verdicts, best)。

    calibers: [(key, label, buy_desc, sell_desc, fn(close, r, dates))]
    第 0 项固定为 c1 研究基准（须与 `legacy_signal(close, r)` 输出一致）。
    """
    base, pool, _variant, _ti = setup(here)
    cost = load_module(os.path.join(_ti, "_cost.py"), "_cal_cost_" + os.path.basename(here))
    out_md = os.path.join(here, "_" + os.path.basename(here) + ".md")
    out_jsonl = os.path.join(here, "_" + os.path.basename(here) + ".jsonl")
    out_png = os.path.join(here, "_" + os.path.basename(here) + ".png")
    keys = [c[0] for c in calibers]
    fam_keys = list(base.STRAT)
    colors = colors or {}
    W = base.WARMUP

    ind, lk = base.load()
    names = {r["code"]: r.get("name", r["code"]) for r in pool.rows()}
    codes = sorted(c for c in ind if c in lk
                   and ind[c]["dates"] == lk[c]["dates"]
                   and len(lk[c]["dates"]) > W + 2)
    print(f"标的池 {len(codes)} 只（_pool.CATS={pool.CATS}）· WARMUP={W} · {indicator_desc}")

    detail, per_cal = [], {k: [] for k in keys}
    fam_per = {s: [] for s in fam_keys}
    port_rets = {k: {} for k in keys + fam_keys}
    port_pos = {k: {} for k in keys + fam_keys}
    port_eqs = {k: {} for k in keys + fam_keys}
    ref_code = ref_pref if ref_pref in codes else codes[0]
    ref_eqs = {k: {} for k in keys}
    bh_eqs = {}

    for code in codes:
        r, d = ind[code], lk[code]["dates"]
        close = base._arr(lk[code]["close"])
        bh_m, bh_eq = base.backtest_bh(close, d, code)
        bh_eqs[code] = pd.Series(bh_eq, index=pd.to_datetime(d[W:]))
        sigs = {k: fn(close, r, d) for k, _lab, _buy, _sell, fn in calibers}
        # 基准自检：c1 必须与旧生产 rule.signal_legacy 完全一致
        if not np.array_equal(sigs[keys[0]], legacy_signal(close, r)):
            raise AssertionError(f"{code}: c1 与 legacy_signal 不一致")
        fam_sigs = base.build_signals(close, r)
        all_sig = {**sigs, **fam_sigs}
        sig_bench = sigs[keys[0]]
        n = len(close)
        ix = pd.to_datetime(d[W:])
        for key, sig in all_sig.items():
            m, eq, _trades = base.backtest(close, sig, d, code)
            eq = np.asarray(eq, dtype=float)
            pos = np.zeros(n, dtype=float)
            pos[W + base.EXEC_LAG:] = sig[W:n - base.EXEC_LAG]
            port_rets[key][code] = pd.Series(eq[1:] / eq[:-1] - 1.0, index=ix[1:])
            port_pos[key][code] = pd.Series(pos[W:], index=ix)
            port_eqs[key][code] = pd.Series(eq, index=ix)
            if key in sigs and code == ref_code:
                ref_eqs[key] = pd.Series(eq, index=ix)
            row = {
                "code": code, "name": names.get(code, code), "caliber": key,
                "ann": m["ann"], "dd": m["dd"], "sharpe": m["sharpe"],
                "exposure": m["exposure"], "n_trades": m["n"],
                "win_rate": m["win_rate"], "bh_ann": bh_m["ann"], "bh_dd": bh_m["dd"],
                "overlap_c1": float(np.mean(sig[W:n] == sig_bench[W:n])),
            }
            if key in sigs:
                detail.append(row)
                per_cal[key].append(row)
            else:
                fam_per[key].append(row)

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for row in detail:
            f.write(json.dumps({k: (round(v, 6) if isinstance(v, float) else v)
                                for k, v in row.items()}, ensure_ascii=False) + "\n")

    summary = {k: agg(per_cal[k]) for k in keys}
    fam_summary = {s: agg(fam_per[s]) for s in fam_keys}
    ports = {k: portfolio_stats(cost, port_eqs[k], port_rets[k], port_pos[k])
             for k in keys + fam_keys}
    verdicts = {k: verdict(ports[k], ports[keys[0]]) for k in keys + fam_keys}
    passed = [k for k in keys[1:] if verdicts[k][0] != "不通过"]
    best = max(passed, key=lambda k: ports[k]["sharpe"]) if passed else keys[0]
    best_label = dict((k, lab) for k, lab, *_ in calibers)[best]
    pick_note = (f"本指标获选 **{best}（{best_label}）**，旧口径保留为 `rule.signal_legacy` 作研究基准。"
                 if passed else
                 f"本指标无候选通过 §11，故**保留 c1（{best_label}）**为默认口径，不切换。")

    span = (f"{min(lk[c]['dates'][0] for c in codes)} ~ "
            f"{max(lk[c]['dates'][-1] for c in codes)}")
    header = [
        title, "",
        f"> 池子 {len(codes)} 只（家族 `_pool.CATS={pool.CATS}`）· 各自最长可用历史 · {span} · "
        f"WARMUP={W} · {indicator_desc}", "",
        "> 回测口径与家族一致：0/1 仓位、T 日收盘出信号 T+1 日收盘成交、单边 5bp、空仓货基 1.40% 年化、"
        "365 日历日、夏普 rf=0；全部信号仅用 t 及以前数据（无未来函数）。", "",
        "> 2026-12-28 用户指令：默认策略采用对比后的**最优可执行口径** —— 判据为 §11 通过"
        "（路径 A 或 B，且平均暴露 ≥20%）中全池等权组合夏普最高者；" + pick_note, "",
        "## 口径定义", "",
        "| 编号 | 名称 | 买入 | 卖出 |", "|---|---|---|---|",
    ]
    for k, lab, buy, sell, _fn in calibers:
        header.append(f"| {k} | {lab} | {buy} | {sell} |")
    if extra_notes:
        header += [""] + [f"> {note}" for note in extra_notes]
    header += [
        "", "## 全池逐标的中位数汇总", "",
        "| 口径 | 中位年化 | 中位最大回撤 | 中位夏普 | 中位曝光 | 中位交易数 | 胜率 | 跑赢BH | 回撤更小 | 与c1信号一致率 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, lab, *_ in calibers:
        s = summary[k]
        header.append(f"| {lab} | {s['ann'] * 100:+.1f}% | {s['dd'] * 100:.1f}% | "
                      f"{s['sharpe']:+.2f} | {s['exposure']:.0%} | {s['n_trades']:.0f} | "
                      f"{s['win_rate'] * 100:.1f}% | {s['beat_ret']:.0%} | {s['beat_dd']:.0%} | "
                      f"{s['overlap_c1']:.1%} |")

    header += [
        "", "## 全池等权组合 · 分段检验（AGENTS.md §11，以本指标 c1 为基准）", "",
        "> 组合 = 各标的策略净值按日等权平均（日再平衡），预热后按时间顺序切前 30% / 中 30% / 后 40%。"
        "路径 A：三段夏普全高于基准、全样本夏普 +0.1 以上、MDD 不加深超 2pp、平均暴露≥20%；"
        "路径 B：三段与全样本夏普均不低于基准 −0.1、MDD 改善超 5pp、平均暴露≥20%。", "",
        "| 口径 | 前30%夏普 | 中30%夏普 | 后40%夏普 | 全样本夏普 | 最大回撤 | 平均暴露 | 相对c1三段差 | 全样本差 | MDD差 | §11判定 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k, lab, *_ in calibers:
        p = ports[k]
        tag, dseg, dfull, dmdd = verdicts[k]
        if p["degenerate"]:
            header.append(f"| {lab} | — | — | — | —(暴露<5%) | — | {p['exposure']:.1%} | "
                          "— | — | — | 不通过（几乎空仓，夏普失真） |")
            continue
        seg_diff = (f"{dseg[0]:+.2f}/{dseg[1]:+.2f}/{dseg[2]:+.2f}" if k != keys[0] else "—")
        header.append(f"| {lab} | {p['seg'][0]:+.2f} | {p['seg'][1]:+.2f} | {p['seg'][2]:+.2f} | "
                      f"{p['sharpe']:+.2f} | {p['mdd'] * 100:.1f}% | {p['exposure']:.1%} | "
                      f"{seg_diff} | {'—' if k == keys[0] else f'{dfull:+.2f}'} | "
                      f"{'—' if k == keys[0] else f'{dmdd * 100:+.1f}pp'} | "
                      f"{'基准' if k == keys[0] else tag}{' ★最优可执行' if k == best else ''} |")

    header += [
        "", "## 家族五基线横截面参照（同一标的池/同一引擎）", "",
        "> 下表为 `../backtest.py::build_signals` 当前五条默认规则的全池等权组合表现；"
        f"§11 判定仍以本指标 c1（研究基准）为基准，用于横向定位 {keys[0]} 与获选口径 {best}。", "",
        "| 家族默认 | 中位年化 | 中位夏普 | 中位曝光 | 组合夏普 | 组合MDD | 组合暴露 | 相对c1全样本差 | §11判定 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in fam_keys:
        fs, p = fam_summary[s], ports[s]
        header.append(f"| {s} | {fs['ann'] * 100:+.1f}% | {fs['sharpe']:+.2f} | {fs['exposure']:.0%} | "
                      f"{p['sharpe']:+.2f} | {p['mdd'] * 100:.1f}% | {p['exposure']:.1%} | "
                      f"{'—' if s == keys[0] else f'{verdicts[s][2]:+.2f}'} | "
                      f"{'基准' if s == keys[0] else verdicts[s][0]} |")

    best_s, best_p = summary[best], ports[best]
    c1_s, c1_p = summary[keys[0]], ports[keys[0]]
    active_keys = [k for k in keys if not ports[k]["degenerate"]]
    low_exp = min(active_keys, key=lambda k: summary[k]["exposure"])
    best_dd = max(active_keys, key=lambda k: summary[k]["beat_dd"])
    skipped = [k for k in keys[1:] if verdicts[k][0] == "不通过"]
    degen = [k for k in keys if ports[k]["degenerate"]]
    high_sh_fail = [k for k in skipped if ports[k]["sharpe"] > best_p["sharpe"]]
    pick_word = "**获选最优可执行口径" if passed else "**保留的默认口径"
    obs = [
        "", "## 关键观察", "",
        f"- 基准 c1（{dict((k, lab) for k, lab, *_ in calibers)[keys[0]]}）组合夏普 {c1_p['sharpe']:+.2f}、"
        f"MDD {c1_p['mdd'] * 100:.1f}%、暴露 {c1_p['exposure']:.1%}；逐标的中位夏普 {c1_s['sharpe']:+.2f}。",
        f"- {pick_word} {best}（{best_label}）**：三段夏普 "
        f"{best_p['seg'][0]:+.2f}/{best_p['seg'][1]:+.2f}/{best_p['seg'][2]:+.2f}、"
        f"全样本 {best_p['sharpe']:+.2f}（相对 c1 {verdicts[best][2]:+.2f}）、"
        f"MDD {best_p['mdd'] * 100:.1f}%（改善 {verdicts[best][3] * 100:+.1f}pp）、"
        f"暴露 {best_p['exposure']:.1%}，§11 {'基准（无候选超越）' if not passed else verdicts[best][0]}；"
        f"逐标的中位夏普 {best_s['sharpe']:+.2f}、跑赢买入持有 {best_s['beat_ret']:.0%}。",
        f"- §11 通过的口径：{'、'.join(passed) if passed else '无'}；不通过："
        f"{'、'.join(skipped) if skipped else '无'}。"
        + (f"其中 {', '.join(high_sh_fail)} 组合夏普虽高于获选口径，但未通过 §11"
           "（多为暴露 <20% 或三段/回撤条件不满足），故不采纳。" if high_sh_fail else ""),
        f"- 压回撤比例最高：**{best_dd}**（{summary[best_dd]['beat_dd']:.0%} 标的回撤小于买入持有）；"
        f"曝光最低：**{low_exp}**（{summary[low_exp]['exposure']:.0%}），"
        f"MDD 改善 {verdicts[low_exp][3] * 100:+.1f}pp。"
        + (f"口径 {', '.join(degen)} 因几乎不交易（暴露<5%），组合夏普/回撤无统计意义，已标注并排除在统计之外。"
           if degen else ""),
        f"- 家族五基线横向：现行 MACD 组合夏普 {ports['MACD']['sharpe']:+.2f}（MDD "
        f"{ports['MACD']['mdd'] * 100:.1f}%、暴露 {ports['MACD']['exposure']:.1%}）；"
        f"获选 {best} 为 {best_p['sharpe']:+.2f}（MDD {best_p['mdd'] * 100:.1f}%、"
        f"暴露 {best_p['exposure']:.1%}）。",
        f"- 全池等权组合净值见 `{os.path.basename(out_png)}`（代表标的 {ref_code} 同图对照）；"
        f"逐标的明细见 `{os.path.basename(out_jsonl)}`（共 {len(detail)} 行）。", "",
        "> 研究产物，口径切换记录见各变种 README；**模拟结果，非投资建议。**",
    ]
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(header + obs) + "\n")
    print("报告:", out_md)
    print("明细:", out_jsonl)
    print("最优可执行:", best, best_label, f"§11 {verdicts[best][0]}")
    for k, lab, *_ in calibers:
        print(f"  {k:<4} {lab:<28} 夏普 {summary[k]['sharpe']:+.2f}  "
              f"回撤 {summary[k]['dd'] * 100:+.1f}%  曝光 {summary[k]['exposure']:.0%}  "
              f"组合 {ports[k]['sharpe']:+.2f}  §11 {verdicts[k][0]}")

    plot({k: p["eq"] for k, p in ports.items() if k in keys},
         {**ref_eqs, "BH": bh_eqs[ref_code]}, ref_code, len(codes), keys, colors, out_png)
    return summary, ports, verdicts, best
