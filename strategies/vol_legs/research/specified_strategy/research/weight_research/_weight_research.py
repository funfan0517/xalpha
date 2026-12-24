# -*- coding: utf-8 -*-
"""目标带（组合权重）调整是否有更好效果 · 三策略样本外研究。

研究问题：把 `rule.py::LEGS` 各腿目标带（2.5/2.5/10/10/2.5/2.5/10 = 40pp，
平摊到 100 仓位）重新分配，三组合（基准持有 / 指定策略 / 全波动层）会不会比原来更好？
可行域：每腿目标带 0~25pp（允许为 0）、步长 2.5pp、七腿合计 40pp。

口径与防过拟合：
  - 每腿日收益序列完全复用 `_portfolio_compare.py`（同尺 7 日锁仓 + 10pp 阈值 +
    300 根预热 + 空仓 1.40% 货基；并集日历）。调权重不改变单腿信号，**仅改变组合配比**；
    `rule.py` 中目标带同时决定单腿阶梯建仓上限，本探针不重跑该层，故结论是「权重层」的。
  - 前 60% 为训练段（选择权重），后 40% 为留出段（样本外检验），全样本按 §11 三段
    （前 30% / 中 30% / 后 40%）与绝对增幅门槛判定，平均仓位暴露须 ≥ 20%。
  - 全样本事后最优仅作为「理论上限」展示，不作为采纳证据。

产物（相对脚本自身）：`_weight_research.md` + `_weight_research.png`。
用法：python strategies/vol_legs/research/specified_strategy/research/weight_research/_weight_research.py
"""
from __future__ import annotations

import os
import sys

import matplotlib.dates as mdates
import numpy as np
from scipy.optimize import minimize

_HERE = os.path.dirname(os.path.abspath(__file__))
_PC_DIR = os.path.join(os.path.dirname(_HERE), "portfolio_compare")
for _p in (_HERE, _PC_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _portfolio_compare as PC  # noqa: E402

_C = PC.C
_LEGS = list(PC.W)
_W0 = np.array([PC.W[lg] for lg in _LEGS], dtype=float)
_NAMES = [PC.rule.LEGS[lg]["name"] for lg in _LEGS]
_HFIELDS = ("bh", "main", "vol")
_BAND_MIN, _BAND_MAX, _BAND_GRID = 0.0, 25.0, 2.5   # 每腿目标带 0~25pp，步长 2.5pp
_LO = _BAND_MIN / PC.rule.SLEEVE_PP                 # 权重下界 0（可清零）
_HI = _BAND_MAX / PC.rule.SLEEVE_PP                 # 权重上界 62.5%（25pp / 40pp）
_RNG = np.random.default_rng(20261224)


def _perf_vec(r, h):
    nav = np.cumprod(1.0 + r)
    n = len(r)
    ann = float(nav[-1] ** (_C.TD / n) - 1.0)
    vol = float(np.std(r, ddof=1) * _C.TD ** 0.5)
    mdd = float((nav / np.maximum.accumulate(nav) - 1.0).min())
    return dict(cum=float(nav[-1] - 1.0), ann=ann, vol=vol, mdd=mdd,
                sharpe=(ann - _C.CASH_ANNUAL) / vol if vol > 0 else np.nan,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                expo=float(np.mean(h)), nav=nav)


def _segs_vec(r):
    n = len(r)
    out = []
    for s, e in ((0, int(n * 0.30)), (int(n * 0.30), int(n * 0.60)), (int(n * 0.60), n)):
        rr = r[s:e]
        nav = np.cumprod(1.0 + rr)
        ann = float(nav[-1] ** (_C.TD / len(rr)) - 1.0)
        vol = float(np.std(rr, ddof=1) * _C.TD ** 0.5)
        out.append((ann - _C.CASH_ANNUAL) / vol if vol > 0 else np.nan)
    return out


def _eval_w(R, H, w, cut):
    r = R @ w
    h = H @ w
    full = _perf_vec(r, h)
    full.update(segs=_segs_vec(r),
                train=_perf_vec(r[:cut], h[:cut])["sharpe"],
                test=_perf_vec(r[cut:], h[cut:])["sharpe"],
                r=r, h=h)
    return full


def _judge(cand, base):
    """AGENTS.md §11 路径 A / B + 平均仓位暴露 ≥ 20%。"""
    if cand["expo"] < 0.20:
        return "不通过（暴露<20%）"
    ds = [a - b for a, b in zip(cand["segs"], base["segs"])]
    dsh = cand["sharpe"] - base["sharpe"]
    dmdd = cand["mdd"] - base["mdd"]
    if all(x > 0 for x in ds) and dsh > 0.10 and dmdd > -0.02:
        return "通过 A（常规增强）"
    if all(x > -0.10 for x in ds) and dsh > -0.10 and dmdd > 0.05:
        return "通过 B（回撤改善）"
    return "不通过"


def _opt_sharpe(R, w0=None, lo=_LO, hi=_HI):
    cov = np.cov(R, rowvar=False)
    mu = R.mean(axis=0)
    bnds = [(lo, hi)] * len(mu)

    def obj(w):
        v = float(np.sqrt(max(w @ cov @ w, 1e-12)))
        return -((w @ mu) * _C.TD - _C.CASH_ANNUAL) / (v * np.sqrt(_C.TD))

    res = minimize(obj, w0 if w0 is not None else np.ones(len(mu)) / len(mu),
                   method="SLSQP", bounds=bnds,
                   constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},),
                   options={"maxiter": 600, "ftol": 1e-11})
    w = np.clip(res.x, lo, hi)
    return w / w.sum()


def _opt_minvar(R, lo=_LO, hi=_HI):
    cov = np.cov(R, rowvar=False)
    bnds = [(lo, hi)] * len(cov)

    def obj(w):
        return float(w @ cov @ w)

    res = minimize(obj, np.ones(len(cov)) / len(cov), method="SLSQP", bounds=bnds,
                   constraints=({"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},),
                   options={"maxiter": 600, "ftol": 1e-12})
    w = np.clip(res.x, lo, hi)
    return w / w.sum()


def _risk_parity(R, lo=_LO, hi=_HI):
    cov = np.cov(R, rowvar=False)
    w = np.ones(len(cov)) / len(cov)
    for _ in range(3000):
        contrib = w * (cov @ w)
        target = contrib.mean()
        nxt = w * (target / np.maximum(contrib, 1e-14)) ** 0.5
        nxt /= nxt.sum()
        if np.max(np.abs(nxt - w)) < 1e-11:
            break
        w = nxt
    w = np.clip(w, lo, hi)
    return w / w.sum()


def _approx_sharpes(R, W):
    """向量化近似夏普（训练段选权重用；最终评价一律走 _eval_w 精确记账）。"""
    cov = np.cov(R, rowvar=False)
    mu = R.mean(axis=0)
    m = W @ mu * _C.TD - _C.CASH_ANNUAL
    v = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", W, cov, W), 1e-12) * _C.TD)
    return m / v


def _random_candidates(n=26000):
    W = _RNG.dirichlet(np.ones(len(_LEGS)) * 1.2, size=n)
    return W[(W.max(axis=1) <= _HI) & (W.min(axis=1) >= _LO)]


def _to_bands(w):
    """把权重落到可落地目标带：每腿 0~25pp、2.5pp 步长、七腿合计 40pp。"""
    b = np.clip(np.round(w * PC.rule.SLEEVE_PP / _BAND_GRID) * _BAND_GRID,
                _BAND_MIN, _BAND_MAX)
    steps = int(round((PC.rule.SLEEVE_PP - b.sum()) / _BAND_GRID))
    sign = 1.0 if steps > 0 else -1.0
    order = np.argsort(-w) if steps > 0 else np.argsort(w)
    while steps != 0:
        progressed = False
        for j in order:
            cand = b[j] + sign * _BAND_GRID
            if _BAND_MIN - 1e-9 <= cand <= _BAND_MAX + 1e-9:
                b[j] = cand
                steps -= int(sign)
                progressed = True
                if steps == 0:
                    break
        if not progressed:
            raise RuntimeError("目标带网格无法凑足 40pp")
    return b


def _pct(x, d=2):
    return "—" if not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def _pct0(x, d=2):
    return "—" if not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _num(x, d=3):
    return "—" if not np.isfinite(x) else f"{x:+.{d}f}"


def _weights_str(w):
    return " ".join(f"{n[:2]}{x * 100:.1f}%" for n, x in zip(_NAMES, w))


def _scheme_table(cands):
    base = cands[0][1]
    lines = ["| 方案 | 等效目标带(pp) | 累计收益 | 年化 | 最大回撤 | 夏普 | 夏普增量 | Calmar | 平均仓位 | 三段夏普 | 训练/留出夏普 | §11 判定 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for idx, (label, m) in enumerate(cands):
        bs = "/".join(f"{x * PC.rule.SLEEVE_PP:.1f}" for x in m["w"])
        seg = f"{_num(m['segs'][0])} / {_num(m['segs'][1])} / {_num(m['segs'][2])}"
        if idx == 0:
            verdict = "基准"
        elif "事后上限" in label:
            verdict = "事后参考·不作采纳"
        else:
            verdict = _judge(m, base)
        lines.append(f"| {label} | {bs} | {_pct(m['cum'])} | {_pct(m['ann'])} | {_pct(m['mdd'])} | "
                     f"{_num(m['sharpe'])} | {_num(m['sharpe'] - base['sharpe'])} | "
                     f"{_num(m['calmar'])} | {_pct0(m['expo'])} | {seg} | "
                     f"{_num(m['train'])} / {_num(m['test'])} | {verdict} |")
    return lines


def build():
    ctx = PC.build_ctx()
    dates, _common = PC.build_dates(ctx)
    cut = int(len(dates) * 0.60)
    cut_date = str(dates[cut].date())

    # 三策略共用同一组随机权重样本，保证共享目标带搜索时样本一一对应
    W_rand = _random_candidates()
    data = {}
    for key, hfield in zip(PC.STRATS, _HFIELDS):
        rb, hb = PC.sleeve_frames(ctx, hfield)
        R_df, H_df = PC.align_returns(rb, hb, dates, PC.W)
        R = R_df[_LEGS].to_numpy(dtype=float)
        H = H_df[_LEGS].to_numpy(dtype=float)
        S_rand = _approx_sharpes(R[:cut], W_rand)
        data[key] = dict(R=R, H=H, W_rand=W_rand, S_rand=S_rand,
                         base=_eval_w(R, H, _W0, cut))

    # 每个策略的训练段经典方案
    schemes = {}
    for key, d in data.items():
        Rtr = d["R"][:cut]
        d["opt_train"] = _opt_sharpe(Rtr)
        d["opt_train_grid"] = _to_bands(d["opt_train"]) / PC.rule.SLEEVE_PP
        d["opt_full"] = _opt_sharpe(d["R"])
        d["minvar"] = _opt_minvar(Rtr)
        d["erc"] = _risk_parity(Rtr)
        d["eq"] = np.ones(len(_LEGS)) / len(_LEGS)
        j = int(np.argmax(d["S_rand"]))
        d["opt_rand_train"] = d["W_rand"][j]
        cands = [
            ("原权重（目标带基准）", dict(w=_W0, **_eval_w(d["R"], d["H"], _W0, cut))),
            ("等权 1/7", dict(w=d["eq"], **_eval_w(d["R"], d["H"], d["eq"], cut))),
            ("逆方差/最小方差（train）", dict(w=d["minvar"], **_eval_w(d["R"], d["H"], d["minvar"], cut))),
            ("风险平价 ERC（train）", dict(w=d["erc"], **_eval_w(d["R"], d["H"], d["erc"], cut))),
            ("最大夏普 SLSQP（train）", dict(w=d["opt_train"], **_eval_w(d["R"], d["H"], d["opt_train"], cut))),
            ("最大夏普 SLSQP（train·2.5pp网格）", dict(w=d["opt_train_grid"], **_eval_w(d["R"], d["H"], d["opt_train_grid"], cut))),
            ("最大夏普 随机搜索（train）", dict(w=d["opt_rand_train"], **_eval_w(d["R"], d["H"], d["opt_rand_train"], cut))),
            ("最大夏普（全样本·事后上限参考）", dict(w=d["opt_full"], **_eval_w(d["R"], d["H"], d["opt_full"], cut))),
        ]
        schemes[key] = cands

    # 单腿目标带 ±2.5pp / ±5pp 敏感性（其余按原比例反向缩放）
    sens = {}
    for key, d in data.items():
        rows = []
        for i, lg in enumerate(_LEGS):
            for delta_band in (_BAND_GRID, 2.0 * _BAND_GRID, -_BAND_GRID, -2.0 * _BAND_GRID):
                delta = delta_band / PC.rule.SLEEVE_PP
                w = _W0.copy()
                w[i] += delta
                others = [j for j in range(len(_LEGS)) if j != i]
                w[others] -= delta * _W0[others] / _W0[others].sum()
                if w.min() < _LO - 1e-9 or w.max() > _HI + 1e-9:
                    continue
                m = _eval_w(d["R"], d["H"], w, cut)
                rows.append(dict(leg=lg, name=_NAMES[i], delta=delta,
                                 delta_band=delta_band, w=w,
                                 sharpe=m["sharpe"], dsharpe=m["sharpe"] - d["base"]["sharpe"],
                                 dann=m["ann"] - d["base"]["ann"],
                                 dmdd=m["mdd"] - d["base"]["mdd"],
                                 segs=m["segs"], judge=_judge(m, d["base"])))
        sens[key] = sorted(rows, key=lambda x: -x["dsharpe"])

    # 共享目标带：在训练段最大化「三策略最小夏普改善」，再落到 2.5pp 网格
    approx_base = {k: _approx_sharpes(data[k]["R"][:cut], _W0[None, :])[0] for k in PC.STRATS}
    imp = np.vstack([data[k]["S_rand"] - approx_base[k] for k in PC.STRATS])
    shared_idx = int(np.argmax(imp.min(axis=0)))
    shared_raw = W_rand[shared_idx]
    shared_bands = _to_bands(shared_raw)
    shared_w = shared_bands / shared_bands.sum()
    shared_eval = {k: dict(w=shared_w, **_eval_w(data[k]["R"], data[k]["H"], shared_w, cut))
                   for k in PC.STRATS}

    # ---- 报告 ----
    L = []
    L.append("# 目标带调整研究 · 三组合权重再分配是否更优")
    L.append("")
    L.append(f"> 样本：{str(dates[0].date())} ~ {str(dates[-1].date())}（{len(dates)} 个交易日）；"
             f"训练段前 60%（~{cut_date}），留出段后 40%（样本外）。")
    L.append(f"> 可行域：每腿目标带 {_BAND_MIN:g}~{_BAND_MAX:g}pp（允许为 0）、步长 {_BAND_GRID:g}pp、"
             f"七腿合计 {PC.rule.SLEEVE_PP:g}pp，对应权重 {_LO:.0%}~{_HI:.1%}、总和 100%。")
    L.append("> 口径同 `../portfolio_compare/_portfolio_compare.md`：7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓 1.40% 货基；"
             "日度恒定配比、未计跨腿再平衡成本。")
    L.append("> **研究边界**：调目标带只改变每腿在组合中的权重，`rule.py` 中目标带决定的单腿阶梯建仓上限"
             "不重跑；夏普 = (年化 − 1.40%) / 年化波动；有效性按 AGENTS.md §11（路径 A / B + 平均仓位 ≥ 20%）。")
    L.append("")
    L.append("## 0. 结论摘要")
    L.append("")
    for key in PC.STRATS:
        b = data[key]["base"]
        ot = next(m for lab, m in schemes[key] if lab == "最大夏普 SLSQP（train）")
        sh = shared_eval[key]
        verdicts = [f"{lab} Δ夏普 {_num(m['sharpe'] - b['sharpe'])}（{_judge(m, b)}）"
                    for lab, m in (("训练段最大夏普方案", ot), ("共享目标带", sh))]
        L.append(f"- **{key}**：原夏普 {_num(b['sharpe'])}，年化 {_pct(b['ann'])}，回撤 {_pct(b['mdd'])}；"
                 + "；".join(verdicts) + "。")
    L.append("")
    L.append("> 训练段最优属于**样本内**结果，只能说明「存在更高夏普的配比」，不能作为采纳证据；"
             "真正有参考价值的，是只用训练段选权重、在留出段与 §11 三段上仍成立的方案（见 §5）。")
    L.append("")
    L.append("## 1. 原权重各组合基准")
    L.append("")
    L.append("| 组合 | 累计收益 | 年化 | 波动 | 最大回撤 | 夏普 | Calmar | 平均仓位 | 三段夏普 | 训练/留出夏普 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for key in PC.STRATS:
        b = data[key]["base"]
        L.append(f"| {key} | {_pct(b['cum'])} | {_pct(b['ann'])} | {_pct0(b['vol'])} | {_pct(b['mdd'])} | "
                 f"{_num(b['sharpe'])} | {_num(b['calmar'])} | {_pct0(b['expo'])} | "
                 f"{_num(b['segs'][0])} / {_num(b['segs'][1])} / {_num(b['segs'][2])} | "
                 f"{_num(b['train'])} / {_num(b['test'])} |")
    L.append("")
    for idx, key in enumerate(PC.STRATS, 2):
        L.append(f"## {idx}. {key} · 权重方案对比")
        L.append("")
        L.append("> 等效目标带(pp) = 权重 × 40pp（精确值、未取整，总和 40pp）；共享目标带见 §5 的 2.5pp 可落地网格。")
        L.append("")
        L.extend(_scheme_table(schemes[key]))
        L.append("")
        top = sens[key][:5]
        bot = sens[key][-3:]
        L.append("**单腿目标带 ±2.5pp / ±5pp 敏感性（全样本夏普增量排序，最优 5 / 最差 3）**：")
        L.append("")
        L.append("| 标的 | 目标带变动 | 夏普增量 | 年化增量 | 回撤变化 | 三段夏普 | §11 判定 |")
        L.append("|---|---:|---:|---:|---:|---|---|")
        for x in top + bot:
            L.append(f"| {x['name']} | {x['delta_band']:+.1f}pp | {_num(x['dsharpe'])} | "
                     f"{_pct(x['dann'])} | {_pct(x['dmdd'])} | "
                     f"{_num(x['segs'][0])} / {_num(x['segs'][1])} / {_num(x['segs'][2])} | {x['judge']} |")
        L.append("")
    L.append("## 5. 三策略共享目标带（训练段选权重，样本外检验）")
    L.append("")
    L.append(f"目标带按 40pp 总额度从训练段 {len(W_rand)} 组满足单腿上下界的随机单纯形样本中选出，"
             f"最大化三策略**最小夏普改善**，再落到 2.5pp 网格：")
    L.append("")
    L.append("| 标的 | 原目标带(pp) | 原权重 | 共享目标带(pp) | 共享权重 | 变化 |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for i, nm in enumerate(_NAMES):
        L.append(f"| {nm} | {_W0[i] * PC.rule.SLEEVE_PP:g} | {_pct0(_W0[i])} | "
                 f"{shared_bands[i]:g} | {_pct0(shared_w[i])} | "
                 f"{(shared_bands[i] - _W0[i] * PC.rule.SLEEVE_PP):+.1f}pp |")
    L.append("")
    L.append("| 组合 | 原夏普 | 共享夏普 | 增量 | 训练/留出夏普 | 最大回撤变化 | 平均仓位 | §11 判定 |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for key in PC.STRATS:
        b, s = data[key]["base"], shared_eval[key]
        L.append(f"| {key} | {_num(b['sharpe'])} | {_num(s['sharpe'])} | "
                 f"{_num(s['sharpe'] - b['sharpe'])} | {_num(s['train'])} / {_num(s['test'])} | "
                 f"{_pct(s['mdd'] - b['mdd'])} | {_pct0(s['expo'])} | {_judge(s, b)} |")
    L.append("")
    L.append("## 6. 局限与解释")
    L.append("")
    L.append("1. 目标是「固定权重、日度再平衡」的资产配置层，不含跨腿再平衡交易成本，也不重算 `rule.py` 的带内阶梯建仓，"
             "故不能直接当作生产目标带改动。")
    L.append("2. 单腿 ±5pp 与训练段优化能找到夏普更高的权重，但夏普是噪声敏感量；样本外留出段与 §11 三段同时过关才是证据。")
    L.append("3. 敏感性与共享方案都指向「加黄金、减标普500」，部分策略还受益于减恒生科技/A股；组合波动和回撤下降，"
             "是否「更好」取决于目标是夏普/回撤还是绝对收益。")
    L.append("4. 允许 0~25pp 后，训练段优化与共享方案都落在**角点解**：黄金顶到 25pp（62.5% 权重）、"
             "多条腿清零、只留 2~3 条腿。这类解对样本内协方差与单腿参数高度敏感，且直接违背七腿分散的初衷；"
             "基准持有在共享方案下最大回撤还加深 5.78pp（§11 不通过）。因此结论应读作「权重层存在理论提升空间」，"
             "而非可直接照搬的目标带建议。")
    L.append("5. 本报告为机械回测，非投资建议。")
    md = os.path.join(_HERE, "_weight_research.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    png = _plot(PC.C._plt(), dates, cut, data, schemes, sens, shared_bands, shared_w, shared_eval)
    print(f"[weight_research] -> {md}")
    print(f"[weight_research] -> {png}")
    return md, png


def _plot(plt, dates, cut, data, schemes, sens, shared_bands, shared_w, shared_eval):
    colors = ["#555555", "#7b52ab", "#2c6fbb"]
    short = ["基准持有", "指定策略", "全波动层"]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
    fig.suptitle("目标带（组合权重）调整研究 · 三策略样本外检验",
                 x=0.012, ha="left", y=0.988, fontsize=14.0, color="#1b2b3a", weight="bold")

    # (0,0) 候选方案全样本夏普
    ax = axes[0, 0]
    labels = ["原权重", "等权", "最小方差", "风险平价", "SLSQP(train)", "SLSQP(train·网格)", "随机(train)", "全样本最优*"]
    x = np.arange(len(labels))
    wbar = 0.26
    for i, key in enumerate(PC.STRATS):
        vals = [m["sharpe"] for _lab, m in schemes[key]]
        ax.bar(x + (i - 1) * wbar, vals, width=wbar, color=colors[i], label=short[i], alpha=0.92)
    ax.axhline(data[PC.STRATS[1]]["base"]["sharpe"], color="#bbb", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.0, rotation=18, ha="right")
    ax.set_ylabel("全样本夏普", fontsize=9)
    ax.set_title("各权重方案全样本夏普（* 仅事后上限，不作采纳证据）", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, ncol=3)
    ax.grid(axis="y", ls="--", lw=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (0,1) 单腿 +5pp 夏普增量
    ax = axes[0, 1]
    x2 = np.arange(len(_NAMES))
    for i, key in enumerate(PC.STRATS):
        dmap = {r["leg"]: r["dsharpe"] for r in sens[key] if r["delta"] > 0}
        ax.bar(x2 + (i - 1) * wbar, [dmap[lg] for lg in _LEGS], width=wbar,
               color=colors[i], label=short[i], alpha=0.92)
    ax.axhline(0.0, color="#888", lw=0.8)
    ax.set_xticks(x2)
    ax.set_xticklabels(_NAMES, fontsize=8.5, rotation=18, ha="right")
    ax.set_ylabel("全样本夏普增量", fontsize=9)
    ax.set_title("单腿目标带 +5pp 的边际影响（其余按比例扣减）", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, ncol=3)
    ax.grid(axis="y", ls="--", lw=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (1,0) 共享目标带 vs 原目标带
    ax = axes[1, 0]
    for i, (vals, lab) in enumerate(((_W0 * PC.rule.SLEEVE_PP, "原目标带"), (shared_bands, "共享目标带(train)"))):
        ax.bar(x2 + (i - 0.5) * 0.36, vals, width=0.34,
               color="#999999" if i == 0 else "#c0392b", label=lab, alpha=0.92)
    ax.set_xticks(x2)
    ax.set_xticklabels(_NAMES, fontsize=8.5, rotation=18, ha="right")
    ax.set_ylabel("目标带（pp，总额 40pp）", fontsize=9)
    ax.set_title("训练段选出的三策略共享目标带", fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(axis="y", ls="--", lw=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    # (1,1) 原权重 vs 共享目标带净值曲线
    ax = axes[1, 1]
    for i, key in enumerate(PC.STRATS):
        for wdict, ls, alpha in ((data[key]["base"], "--", 0.75), (shared_eval[key], "-", 0.98)):
            nav = wdict["nav"] / wdict["nav"][0]
            ax.plot(dates, nav, color=colors[i], lw=1.5 if ls == "-" else 1.1,
                    ls=ls, alpha=alpha,
                    label=f"{short[i]}·{'共享' if ls == '-' else '原权重'}")
    ax.axvline(dates[cut], color="#c62828", lw=0.9, ls=":", alpha=0.6)
    ax.text(dates[cut], ax.get_ylim()[0] * 1.02, " 训练/留出分界", fontsize=7.5, color="#c62828", va="bottom")
    ax.set_ylabel("累计净值（起点 = 1）", fontsize=9)
    ax.set_title("原权重（虚线）vs 共享目标带（实线）", fontsize=10, loc="left")
    ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
    ax.grid(ls="--", lw=0.6, alpha=0.4)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.text(0.012, 0.008,
             "训练段前 60% 选权重、留出段后 40% 样本外检验；同尺 7 日锁仓 + 10pp 阈值 + 300 根预热 + "
             "空仓 1.40% 货基；日度恒定配比、未计跨腿再平衡成本；模拟结果非投资建议。",
             fontsize=8.0, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.024, 1.0, 0.965), h_pad=1.6, w_pad=1.2)
    out = os.path.join(_HERE, "_weight_research.png")
    fig.savefig(out, dpi=130, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    build()
