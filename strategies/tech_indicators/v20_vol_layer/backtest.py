# -*- coding: utf-8 -*-
"""技术指标家族 · V20（ER 自适应波动层）· 逐标的回测（**只做逐标的** + 硬断言）。

**来源**：`strategies/vol_legs/v10_vol_layer/backtest.py` 的副本（2026-12-16 复制进家族）。
规则本体与硬断言照搬 V10，**唯一改动是标的池与数据来源**：
池 = 第三类 31 只 ETF（`_long_klines.json` 前复权收盘）+ 2026-12-24 接入的第一/二类
21 条**真实指数**（`index_data.py` → `_universe_index_klines.json`，按 `_universe.md` 指数代码）。
两者均只用收盘价（不含成交量）；执行通道 = 原 31 只场内 ETF / 新 21 只场外基金。

口径（沿用 V10，与家族其余变种不同，见 README §6）：
- 信号与回测 = 原 31 只 ETF 前复权收盘 / 新增 21 只真实指数收盘；T+1 收盘成交；
- 成本（2026-12-24 用户指定回测口径）= **场外基金持有不足 7 个自然日卖出 1.5%**
  （21 条真实指数走场外基金 `off_code`，FIFO 逐笔批次计持有天数），其余买卖 0
  （场外持有满 7 日赎回 0、31 只场内 ETF 0，买入持有基准亦 0 费）；
- 空仓按货基 `CASH_ANNUAL`（1.40%）计息，年化按 252 交易日（vol20 用 √252）；
- 起点口径：首日目标仓位照算，不另计建仓费。

**不做组合回测、不做跨标的等权净值** —— 只逐标的给结果与档位对照。
2026-12-24 用户要求档位：**买入持有基准 / V20 默认（含 `TV_BY_LEG` 40 只覆盖）/ 周末定仓 /
半月定仓 / 月末定仓**。
2026-12-24 用户指令：**周末 / 半月 / 月末定仓各用专用覆盖表（`TV_BY_LEG_WEEK` /
`TV_BY_LEG_HALFMONTH` / `TV_BY_LEG_MONTH`，52 只全表，由各自 35 对网格按 §11 扫档生成），
现有日频 `TV_BY_LEG` 保持不变**。

产物（相对本文件）：`backtest/_v20_vol_layer_bt.md` / `_v20_vol_layer_bt.jsonl`。

模拟结果，非投资建议。
"""
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE,):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import vol_layer as vl  # noqa: E402

OUTDIR = os.path.join(_HERE, "backtest")
OUT_MD = os.path.join(OUTDIR, "_v20_vol_layer_bt.md")
OUT_JSONL = os.path.join(OUTDIR, "_v20_vol_layer_bt.jsonl")

# 逐标的档位：以「**」开头的行会被报告正文引用。
# 2026-12-24 用户要求档位：买入持有 / V20 默认 / 周末 / 半月 / 月末定仓；
# 日频 / 周末 / 半月读现行 TV_BY_LEG（40 只覆盖），月末读月频专用 TV_BY_LEG_MONTH。
VARIANTS = [
    ("买入持有", dict(ADAPTIVE=False, FLOOR=1.0, DEAD=0.0)),
    (f"**V20 默认：ER10/20 逐标的覆盖（{len(vl.TV_BY_LEG)} 只）+ 5日死区**", dict()),
    ("周末定仓", dict(TRIGGER="week")),
    ("半月定仓", dict(TRIGGER="halfmonth")),
    ("月末定仓", dict(TRIGGER="month")),
]


def leg_fee(leg):
    """该标的回测费率：场外基金腿 = 7 日内赎回 1.5%（其余 0）；场内 ETF = 0。"""
    otc = "场外" in str(vl.rule.LEGS[leg].get("venue", ""))
    return dict(cost=0.0,
                redeem_fee=vl.OTC_REDEEM_FEE if otc else None,
                redeem_days=vl.OTC_REDEEM_DAYS if otc else None)


FEE_DESC = (f"场外基金持有不足 {vl.OTC_REDEEM_DAYS} 个自然日卖出 {vl.OTC_REDEEM_FEE:.1%}"
            "（FIFO 逐笔批次），其余买卖 0（场内 ETF / 场外持有满 "
            f"{vl.OTC_REDEEM_DAYS} 日赎回均 0）")


def leg_rows():
    """每条标的跑全部档位（不做组合层）。"""
    rows = []
    for leg in vl.POOL:
        fee = leg_fee(leg)
        for name, over in VARIANTS:
            nav, st, _dec = vl.build(leg, **over)
            nv = vl.run_leg(st, nav, cost=fee["cost"],
                            redeem_fee=fee["redeem_fee"], redeem_days=fee["redeem_days"],
                            cash=over.get("CASH_ANNUAL"))
            m = vl.perf(nv)
            bh = nav / nav.iloc[0]
            mb = vl.perf(bh)
            rows.append(dict(
                leg=leg, name=vl.rule.LEGS[leg]["name"], variant=name,
                start=nav.index[0].date().isoformat(), end=nav.index[-1].date().isoformat(),
                years=round((nav.index[-1] - nav.index[0]).days / 365.25, 2),
                ann=m["ann"], mdd=m["mdd"], vol=m["vol"], sharpe=m["sharpe"],
                calmar=vl.calmar(nv), mdd_me=vl.mdd_sampled(nv),
                calmar_me=vl.calmar(nv, vl.mdd_sampled(nv)),
                turnover=vl.turnover(st), trades=vl.n_trades(st),
                expo=float(st.mean()), st_min=float(st.min()),
                ann_bh=mb["ann"], mdd_bh=mb["mdd"],
                d_ann=(m["ann"] - mb["ann"]) * 100,
                d_mdd=(m["mdd"] - mb["mdd"]) * 100,
            ))
    return rows


def check_all():
    """只保留逐标的硬断言；组合恒等 / 跨实现回归属于组合层，已随组合回测删除。"""
    out = []

    # 1) 恒满（FLOOR=1、死区 0 -> 目标恒 1）净值 == 买入持有
    ok, note = True, ""
    for leg in vl.POOL:
        nav, st, _ = vl.build(leg, FLOOR=1.0, DEAD=0.0)
        assert set(np.round(st.unique(), 9)) == {1.0}, (leg, st.unique())
        nv = vl.run_leg(st, nav, cost=0.0)
        bh = nav / nav.iloc[0]
        rel = abs(float(nv.iloc[-1] / bh.iloc[-1]) - 1.0)
        if rel > 1e-12:
            ok, note = False, f"{leg} 差 {rel:.2e}"
            break
    out.append(("恒满（下限 100%）净值 == 买入持有（零费）", ok, note or "全池逐日一致"))

    # 2) 仓位 ∈ [下限, 1]（不加杠杆）
    ok, note = True, ""
    for leg in vl.POOL:
        for kw, lo in (({}, 0.0), (dict(FLOOR=0.5), 0.5)):
            _, st, _ = vl.build(leg, **kw)
            if float(st.max()) > 1.0 + 1e-12 or float(st.min()) < lo - 1e-12:
                ok, note = False, f"{leg} 区间 {st.min():.4f}~{st.max():.4f}（下限要求 {lo}）"
                break
        if not ok:
            break
    out.append(("仓位 ∈ [下限, 100%]（不加杠杆、不穿透下限）", ok, note or "全池均通过"))

    # 3) 无前视：截掉最后 6 天重跑，历史仓位不变
    ok, note = True, ""
    for leg in vl.POOL:
        nav, st, _ = vl.build(leg)
        cut = nav.index[:-6]
        st_cut = vl.state_daily(cut, leg)
        common = st.index.intersection(st_cut.index)
        diff = float((st.reindex(common) - st_cut.reindex(common)).abs().max())
        if diff > 1e-12:
            ok, note = False, f"{leg} 最大差 {diff:.2e}"
            break
    out.append(("截掉最后 6 天重跑，历史仓位不变（无前视）", ok, note or "最大差 0"))

    # 4) 前视抽样：只用「该净值日之前」的信号重算，仓位必须逐位相同
    ok, note = True, ""
    for leg in vl.POOL:
        nav, st, _ = vl.build(leg)
        sig = vl.load_signal(leg)
        n = 12
        for k in range(n):
            v = nav.index[int(k * (len(nav) - 1) / (n - 1))]
            prior = sig.index[sig.index < v]
            if not len(prior):
                continue
            st2 = vl.state_daily(nav.index, leg, as_of=prior[-1])
            d = abs(float(st2.loc[v]) - float(st.loc[v]))
            if d > 1e-12:
                ok, note = False, f"{leg} {v.date()} 差 {d:.2e}"
                break
        if not ok:
            break
    out.append(("只用「当日之前」的信号重算，仓位不变（抽样 12 点 · 无前视）", ok,
                note or "全部逐位一致"))

    # 5) 波动层恒等式：未触顶的每一天 scale × vol == 当日 TV(ER)
    ok, note = True, ""
    for leg in vl.POOL:
        t = vl.raw_scale(leg)          # 死区在 target_raw 里，恒等式查的是未过死区的原始系数
        v = vl.vol_series(leg).reindex(t.index)
        tv = vl.tv_series(leg).reindex(t.index)
        m = (t < 1.0 - 1e-12) & v.notna() & (v > 0)
        if int(m.sum()) == 0:
            ok, note = False, f"{leg} 没有触发缩仓的样本（检查 vol 口径）"
            break
        err = float((t[m] * v[m] - tv[m]).abs().max())
        if err > 1e-9:
            ok, note = False, f"{leg} 最大偏差 {err:.2e}"
            break
    out.append((f"缩仓日恒有 仓位 × vol20 == TV(ER)（全局 {vl.TV_LOW:.0%}/{vl.TV:.0%}"
                f"，逐标的覆盖 {len(vl.TV_BY_LEG)} 只），误差 < 1e-9", ok,
                note or "全池均通过"))
    return out


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    p0 = vl.params()
    cov_etf = sum(1 for k in vl.TV_BY_LEG if k in set(vl.rule.ETF_ORDER))
    cov_idx = len(vl.TV_BY_LEG) - cov_etf
    def _n_diff(tbl):
        return sum(1 for k in vl.POOL
                   if tuple(tbl.get(k, (vl.TV, vl.TV_LOW)))
                   != tuple(vl.TV_BY_LEG.get(k, (vl.TV, vl.TV_LOW))))
    n_week = _n_diff(vl.TV_BY_LEG_WEEK)
    n_half = _n_diff(vl.TV_BY_LEG_HALFMONTH)
    n_month = _n_diff(vl.TV_BY_LEG_MONTH)
    if str(p0["TRIGGER"]) != "daily":
        raise RuntimeError("本脚本的硬断言只覆盖 daily 默认档；请把 vol_layer.TRIGGER 改回 daily")

    legs = leg_rows()   # 同标的 5 档连续排列（按 rule.LEG_ORDER / VARIANTS 顺序）
    checks = check_all()
    base_rows = [r for r in legs if r["variant"].startswith("**V20 默认")]
    var_order = {name: i for i, (name, _kw) in enumerate(VARIANTS)}
    best_by_leg = []
    for leg in vl.POOL:
        cand = [r for r in legs if r["leg"] == leg]
        if cand:
            best_by_leg.append(min(cand, key=lambda r: (
                -r["sharpe"], 0 if r["variant"].startswith("**") else 1,
                var_order[r["variant"]])))
    best_by_leg.sort(key=lambda r: (-r["sharpe"], r["leg"]))

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in legs:
            f.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in r.items()}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"checks": [dict(name=n, ok=bool(o), note=t) for n, o, t in checks]},
                           ensure_ascii=False) + "\n")

    bad = [c for c in checks if not c[1]]
    L = [
        "# 技术指标家族 · V20：ER 自适应波动层（日频 · 无涨跌方向 · 连续仓位）",
        f"> 池 = **第三类 A 股行业主题 {len(vl.rule.ETF_ORDER)} 只 ETF**"
        f" + **第一/二类 {len(vl.rule.INDEX_ORDER)} 条真实指数** = {len(vl.POOL)} 只"
        "（`rule.py` 派生自 `data/reference/_universe.md`；信号：ETF 前复权收盘 / 真实指数收盘）。",
        f"> {vl.vdata.us_signal_exec_desc('成本 = ' + FEE_DESC)}。",
        "> 规则权威源 `v20_vol_layer/vol_layer.py` 顶部常量；本变种为 V10 副本（池与数据已换为 31 只 ETF + 21 条真实指数）。",
        "",
        "> **本报告只做逐标的回测**：不做组合净值、跨标的等权对照。"
        "每条标的按自己的样本独立计算，跨标的绝对值不可直接比。",
        "",
        f"> **默认档 = `ER10/20 + 逐标的覆盖（{len(vl.TV_BY_LEG)} 只，未列用全局 {p0['TV']:.0%}/{p0['TV_LOW']:.0%}）"
        "+ 10pp 幅度死区 + 5 日时间死区`**。覆盖档来自 README §0.2 的 35 对网格扫描"
        f"（§11 双路径判定）；周末 / 半月 / 月末定仓分别用各自专用覆盖 `TV_BY_LEG_WEEK` / "
        f"`TV_BY_LEG_HALFMONTH` / `TV_BY_LEG_MONTH`（52 只全表，相对日频基准分别替换 "
        f"{n_week} / {n_half} / {n_month} 只，见 `research/probe_tv_grid_week_halfmonth/` 与 "
        "`probe_tv_grid_month/`）。",
        "",
        "## 1. 规则（可执行版）",
        "",
        "| 环节 | 规则 |",
        "|---|---|",
        "| 涨跌方向 | **没有** —— ER 只判路径效率，不判多空 |",
        f"| 风险预算 TV | ER(20) ≥ {vl.ER_HI:.2f} → 趋势态；≤ {vl.ER_LO:.2f} → 震荡态；中间维持（滞回）"
        f"。全局 {p0['TV']:.0%} / {p0['TV_LOW']:.0%}，{len(vl.TV_BY_LEG)} 只有逐标的覆盖（见 `vol_layer.TV_BY_LEG`；"
        f"周末/半月/月末各用专用表 `TV_BY_LEG_WEEK` / `TV_BY_LEG_HALFMONTH` / `TV_BY_LEG_MONTH`，"
        f"相对日频分别替换 {n_week}/{n_half}/{n_month} 只） |",
        f"| 仓位 | `min(1, TV(ER) / vol{vl.VOL_WIN})`，趋势态 {p0['TV']:.0%} / 震荡态 {p0['TV_LOW']:.0%} |",
        f"| 波动率 | {vl.VOL_WIN} 日收益标准差 × √252，**每只标的各算各的** |",
        f"| 死区 | 幅度 `|Δ仓位| < {p0['DEAD']:.0%}` 且距上次调仓 < {p0['DEAD_DAYS']} 日不动手（暂定） |",
        "| 看盘频率 | **每日收盘**（月末档作对照） |",
        "| 成交 | 信号日收盘决策 → **次一交易日收盘成交** → 收益自 T+2 起 |",
        f"| 上限 / 下限 | 100% / {p0['FLOOR']:.0%}（不加杠杆） |",
        "",
        "> **两层自适应**：①仓位随本标的 `vol20` 变；②TV 随 ER(20) 趋势纯度在两档间切换"
        f"（全局 {p0['TV']:.0%}/{p0['TV_LOW']:.0%}，{len(vl.TV_BY_LEG)} 只有逐标的覆盖）。",
        "",
        f"## 2. 逐标的（费率 = {FEE_DESC}）",
        "",
        f"### 2.1 全档位明细（{len(vl.POOL)} × {len(VARIANTS)} = {len(legs)} 行 · 同标的放一起）",
        "",
        "| 标的 | 样本 | 档位 | 年化 | 波动 | 回撤·日频 | 回撤·月末 | Calmar(月末) | 夏普 | 仓位 | 最低 | 调仓 | vs 买入持有 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in legs:
        L.append(f"| {r['name']} | {r['start']}~{r['end']}（{r['years']:.1f}y） | {r['variant']} | "
                 f"{vl.fmt_pct(r['ann'])} | {r['vol'] * 100:.2f}% | {vl.fmt_pct(r['mdd'])} | "
                 f"{vl.fmt_pct(r['mdd_me'])} | {r['calmar_me']:.2f} | {r['sharpe']:.2f} | "
                 f"{r['expo']:.0%} | {r['st_min']:.0%} | {r['trades']} | "
                 f"{r['d_ann']:+.2f}pp / {r['d_mdd']:+.2f}pp |")
    L += [
        "",
        f"### 2.2 各标的最优档按夏普降序（{len(vl.POOL)} 只 · {len(VARIANTS)} 档中取夏普最高）",
        "",
        f"> 最优档 = 该标的全部 {len(VARIANTS)} 档（买入持有 / V20 默认 / 周末定仓 / 半月定仓 / 月末定仓）中夏普最高的一档"
        "（同夏普优先默认档）；按最优档夏普降序排列。",
        "",
        "| 排名 | 标的 | 最优档位 | 样本 | 年化 | 回撤·日频 | 夏普 | 仓位 | 调仓 | vs 买入持有 |",
        "|---:|---|---|---|---|---:|---:|---:|---:|---|",
    ]
    for i, r in enumerate(best_by_leg, 1):
        L.append(f"| {i} | {r['name']}（`{r['leg']}`） | {r['variant']} | "
                 f"{r['start']}~{r['end']}（{r['years']:.1f}y） | "
                 f"{vl.fmt_pct(r['ann'])} | {vl.fmt_pct(r['mdd'])} | {r['sharpe']:.2f} | "
                 f"{r['expo']:.0%} | {r['trades']} | {r['d_ann']:+.2f}pp / {r['d_mdd']:+.2f}pp |")

    daily_rank = sorted([r for r in legs if r["variant"].startswith("**V20 默认")],
                        key=lambda r: (-r["sharpe"], r["leg"]))
    month_rank = sorted([r for r in legs if r["variant"] == "月末定仓"],
                        key=lambda r: (-r["sharpe"], r["leg"]))
    for sec, title, note, rows in (
        ("2.3", "各标的日频档按夏普降序",
         "日频档 = V20 默认（ER10/20 + `TV_BY_LEG` 逐标的覆盖 + 10pp 幅度死区 + 5 日时间死区）；",
         daily_rank),
        ("2.4", "各标的月频档按夏普降序",
         "月频档 = 月末定仓（月末收盘定仓、次日收盘成交 + 月频 `TV_BY_LEG_MONTH` 覆盖）；",
         month_rank),
    ):
        L += [
            "",
            f"### {sec} {title}（{len(vl.POOL)} 只）",
            "",
            f"> {note}按夏普从高到低排列（同夏普按代码升序）。",
            "",
            "| 排名 | 标的 | 样本 | 年化 | 回撤·日频 | 夏普 | 仓位 | 调仓 | vs 买入持有 |",
            "|---:|---|---|---|---:|---:|---:|---:|---|",
        ]
        for i, r in enumerate(rows, 1):
            L.append(f"| {i} | {r['name']}（`{r['leg']}`） | "
                     f"{r['start']}~{r['end']}（{r['years']:.1f}y） | "
                     f"{vl.fmt_pct(r['ann'])} | {vl.fmt_pct(r['mdd'])} | {r['sharpe']:.2f} | "
                     f"{r['expo']:.0%} | {r['trades']} | {r['d_ann']:+.2f}pp / {r['d_mdd']:+.2f}pp |")

    anns = [r["ann"] for r in base_rows]
    mdds = [r["mdd"] for r in base_rows]
    trs = [r["trades"] for r in base_rows]
    short = [r for r in base_rows if r["years"] < 8]
    short_note = "；".join(
        f"{r['name']} {r['years']:.1f} 年（{r['start']} 起）" for r in short
    ) or "无"
    L += [
        "",
        "> 「vs 买入持有」= 年化差 / 回撤差（正 = 回撤更浅）。`最低` = 样本内最低仓位 ——"
        "**它比平均仓位更能说明这层在崩盘时有没有真降下来**（平均值会被长期满仓稀释）。",
        "",
        f"> 默认档跨标的读数：年化 {vl.fmt_pct(min(anns))} ~ {vl.fmt_pct(max(anns))}、"
        f"回撤·日频 {vl.fmt_pct(min(mdds))} ~ {vl.fmt_pct(max(mdds))}、"
        f"调仓 {min(trs)} ~ {max(trs)} 次。这是**区间**不是组合绩效。",
        "",
        f"> ⚠ **短样本标的**：{short_note}。行业主题 ETF 上市普遍晚于宽基，"
        "新增真实指数中英国富时100 / 德国DAX / 日经225 的免费日频源仅约 4 年"
        "（2023-01 起）；样本起点按各自最长可用历史；跨标的比较时按各自样本读，别与长样本腿比绝对值。",
        "",
        "## 3. 硬断言",
        "",
        "| 检查 | 结果 | 备注 |",
        "|---|---|---|",
    ]
    for name, ok, note in checks:
        L.append(f"| {name} | {'✅' if ok else '❌'} | {note} |")
    L += [
        "",
        f"共 {len(checks)} 条，失败 {len(bad)} 条" + ("。" if not bad else
            "：**" + "；".join(c[0] for c in bad) + "**"),
        "",
        f"> 第 5 条（`仓位 × vol20 == TV(ER)`）是这一支的**定义式断言**：波动层实现正确时，"
        f"缩仓日必须满足当日 TV 状态（全局趋势态 {p0['TV']:.0%} / 震荡态 {p0['TV_LOW']:.0%}，"
        f"逐标的覆盖 {len(vl.TV_BY_LEG)} 只）。",
        "",
        "## 4. 口径与已知边界",
        "",
        "1. **没有涨跌方向判断，但有趋势状态门**：ER 只判路径效率（趋势干脆/来回磨），"
        f"不判多空；默认档会在震荡态把 TV 压到 {p0['TV_LOW']:.0%}。逐标的读数见 §2。",
        "2. **治急跌，慢熊只缓解不免疫**：阴跌段 vol 会回落，但 ER 转震荡态后 TV 降到震荡档，"
        "仓位不会回到满仓；这比原纯波动层好，但仍不是价格方向门。",
        "3. **日频换手不低**：默认 D 档已用 5 日时间死区压过一轮；逐标的调仓次数见 §2，"
        "场外 7 日内 1.5% 赎回费拖累见对应档位（场内 ETF 零费）。怕摩擦就调宽死区或关掉 ER。",
        "4. **逐标的独立**：每只各算各的 ER、波动、仓位与最低仓位；不存在「一个组合一个仓位」。",
        f"5. **标定与过拟合边界**：ETF {cov_etf}/{len(vl.rule.ETF_ORDER)} 只按 README §0.2、"
        f"第一/二类真实指数 {cov_idx}/{len(vl.rule.INDEX_ORDER)} 条按 `research/probe_tv_grid_first2/` "
        f"扫档写入逐标的覆盖（共 {len(vl.TV_BY_LEG)} 只），其余 {len(vl.POOL) - len(vl.TV_BY_LEG)} 只"
        "沿用全局 20%/10%；ETF 复扫新增通过 0 对、真实指数复扫新增 4 对 B 路径档"
        "（用户指定 4 只取回撤改善档），仅证明 35 对网格内局部最优；"
        f"月末档另用 `TV_BY_LEG_MONTH`（2026-12-24 月频扫档 {n_month}/52 只通过 §11，"
        "未通过沿用基准对；单轮扫描、未 reopt）；"
        "行业 ETF 样本参差（卫星仅 1.6 年）、英/德/日指数仅约 4 年，不等于样本外有效；"
        "本报告为机械研究输出，不构成生产建议。",
        "6. **口径与家族不同**：沿用 V10 的 252 交易日年化 + 夏普扣 1.40%；回测费率按用户指定口径 = "
        f"{FEE_DESC}，"
        "与家族 `_cost.py`（365 日历日、rf=0、5bp）不同，不与其它 tech_indicators 变种横比。",
        "",
        "> 图：`research/plot/_plot_vl.py` → `_v20_vl_<code>.png`；"
        "每日：`daily/_daily_scan.py` → `_v20_vol_layer_daily.{md,json}`。",
        "> **模拟结果，非投资建议。**",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    print("报告:", OUT_MD)
    print("结果:", OUT_JSONL)
    print(f"逐标的 {len(vl.POOL)} 只 · 档位 {len(VARIANTS)} 档 · 断言 {len(checks) - len(bad)}/{len(checks)} 通过")
    for r in base_rows:
        print(f"  {r['name']:16s} {r['years']:5.1f}y  年化 {vl.fmt_pct(r['ann']):>9s} · "
              f"回撤·日频 {vl.fmt_pct(r['mdd']):>8s} · 夏普 {r['sharpe']:.2f} · 调仓 {r['trades']}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
