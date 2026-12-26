# -*- coding: utf-8 -*-
"""技术指标家族 · V20（ER 自适应波动层）· 每周操作（周末定仓档）。

**口径唯一来源**：`backtest/_v20_vol_layer_bt.md` §2.1「周末定仓」，
规则本体走 `vol_layer.build(leg, TRIGGER="week")`（`TV_BY_LEG_WEEK` 52 只全表，11 只由
`research/probe_tv_grid_week_halfmonth/` 按 §11 扫档替换、41 只沿用基准对；无日频死区、
无周中加减仓）。

流程（与 `daily/_daily_scan.py` / `monthly/_monthly_scan.py` 对称，逐日刷新改成周末定仓）：
1. **先刷新数据**：两路增量刷新（ETF `_long_klines.json` + 真实指数
   `_universe_index_klines.json`，只写已收盘 bar）；`--no-refresh` 用本地缓存，报告标「未刷新」；
2. 每只标的读周末决策 `vl.build(leg, TRIGGER="week")` 的末根决策 `dec[-1]` 与当前持仓
   `state[-1]`，给出目标仓位与本周操作（上调 / 下调 / 维持）；
3. 输出：本周是否有动作、总榜前五（与每日操作看板板块5 卡片同口径）、仓位阶梯、
   三类各前五、最近定仓、逐标的读数，以及 `backtest/_v20_vol_layer_bt.jsonl`
   中「周末定仓」档的夏普排名与绩效对照。

> 周末定仓语义：每周最后一个交易日（ISO 周）收盘决策 → **次一交易日收盘成交**。
> `week_ends()` 为对齐回测终点会包含样本末根；若本周尚未走完，末根只是「按最新收盘的
> 周末定仓预演」，真正周末收盘需重跑本脚本确认。不做周中加减仓。

产物（相对本文件）：`_v20_vol_layer_weekly.md` / `_v20_vol_layer_weekly.json`。
本变种不上板、不进每日操作报告与看板（AGENTS.md §9）。机械规则输出，**非投资建议**。
"""
import json
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V20 = os.path.dirname(_HERE)
for _p in (_V20, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
# 清同名模块，确保 `import data` 解析到 v20_vol_layer/data.py（仓库有 5 个同名 data.py）
for _k in ("data", "rule", "engine", "vol_layer"):
    sys.modules.pop(_k, None)

import vol_layer as vl  # noqa: E402

OUT_MD = os.path.join(_HERE, "_v20_vol_layer_weekly.md")
OUT_JSON = os.path.join(_HERE, "_v20_vol_layer_weekly.json")
BT_JSONL = os.path.join(_V20, "backtest", "_v20_vol_layer_bt.jsonl")
TOP_N = 5
RECENT_DEC = 5
BT_VARIANT = "周末定仓"


def bt_week_rows():
    """读回测 jsonl 中「周末定仓」档（对齐 `_v20_vol_layer_bt.md` §2.1）。"""
    rows = []
    with open(BT_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("variant") == BT_VARIANT:
                rows.append(d)
    # 按展示用两位小数夏普降序，同夏普按代码升序
    rows.sort(key=lambda r: (-round(float(r["sharpe"]), 2), r["leg"]))
    for i, r in enumerate(rows, 1):
        r["week_rank"] = i
    return {r["leg"]: r for r in rows}, rows


def _fresh(leg, refreshed, fails, data_date=None):
    """新鲜度标注：先看刷新异常，再按该标的末日与「已收盘基准」比对。"""
    if leg in fails:
        return f"⚠️行情刷新失败({leg})，用缓存"
    if not refreshed:
        return "·未刷新(本地缓存)"
    if leg in vl.rule.INDEX_ORDER:
        import index_data  # noqa: PLC0415  真实指数按所属市场收盘时刻判新鲜度

        exp = index_data.expected_closed(leg)
    else:
        import _refresh_data  # noqa: PLC0415  data/tools 已在 sys.path（vl.vdata 引入）

        exp = _refresh_data.expected_closed()
    if data_date and data_date < exp:
        return f"⚠️陈旧({data_date}，基准 {exp})"
    return "✅已刷新"


def leg_view(leg, refreshed, fails, bt_map, p):
    """周末定仓档的单标的读数与目标操作。"""
    cfg = vl.rule.LEGS[leg]
    nav, st, dec = vl.build(leg, TRIGGER="week")
    sig = vl.load_signal(leg)
    v = float(vl.vol_series(leg, p).iloc[-1])
    tv_now = float(vl.tv_series(leg, p).iloc[-1])
    er_now = bool(vl.state_of(leg, p).iloc[-1])

    d_sig = sig.index[-1]
    nav_date = nav.index[-1].date().isoformat()
    state_now = float(st.iloc[-1])
    last = dec[-1] if dec else None
    target = float(last["target"]) if last is not None else state_now
    # 决策日 == 样本末根 -> 该笔尚未有下一根净值日可成交，属于「待办」；
    # 决策日早于样本末根 -> 已在次一交易日成交，state_now 已等于上次目标。
    pending = None
    if (
        last is not None
        and last["date"] >= pd.Timestamp(nav.index[-1])
        and abs(target - state_now) > 1e-9
    ):
        pending = target

    # 历史只收「已成交」的定仓（dec[:-1]）；dec[-1] 是尚未有下一根净值日成交的本周目标
    past = dec[:-1]
    window = past[-RECENT_DEC:]
    offset = len(past) - len(window)
    hist = []
    for j, x in enumerate(window):
        k = offset + j
        frm = past[k - 1]["target"] if k > 0 else state_now
        pos = int(nav.index.searchsorted(x["date"], side="right"))
        hist.append(
            dict(
                date=x["date"].date().isoformat(),
                trade=nav.index[pos].date().isoformat() if pos < len(nav) else None,
                frm=float(frm),
                to=float(x["target"]),
            )
        )

    score = bt_map.get(leg, {})
    return dict(
        leg=leg,
        name=cfg["name"],
        cat=cfg.get("cat", ""),
        band=float(cfg["band"]),
        exec=cfg["exec"],
        exec_name=cfg["exec_name"],
        signal=cfg["idx"],
        signal_src=cfg.get("signal", "etf_close"),
        venue=cfg.get("venue", "场内"),
        nav_date=nav_date,
        sig_date=d_sig.date().isoformat(),
        dec_date=last["date"].date().isoformat() if last is not None else None,
        last_trade_dec=past[-1]["date"].date().isoformat() if past else None,
        nav=float(nav.iloc[-1]),
        close=float(sig.iloc[-1]),
        vol=v,
        tv=tv_now,
        er_fast=er_now,
        gate=p["STATE"],
        scale=tv_now / v,
        target=target,
        state=state_now,
        level=vl.level_name(state_now),
        pending=pending,
        action=(
            "下调 → "
            if pending is not None and pending < state_now
            else "上调 → "
            if pending is not None
            else "维持"
        )
        + (vl.level_name(pending) if pending is not None else ""),
        bt_rank=score.get("week_rank"),
        bt_sharpe=score.get("sharpe"),
        bt_ann=score.get("ann"),
        bt_mdd=score.get("mdd"),
        bt_trades=score.get("trades"),
        bt_expo=score.get("expo"),
        fresh=_fresh(leg, refreshed, fails, nav_date),
        hist=hist,
    )


def ladder(vol_now, tv):
    """仓位阶梯：vol → 目标仓位（TV(ER) / vol），标出当前 vol 落在哪一格。"""
    rows = []
    for w in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        v = float(tv) / w
        rows.append(dict(vol=v, pos=w, now=abs(vol_now - v) < 0.02))
    return rows


def _main_table(rows, is_we, cal_we):
    L = [
        "## 本周末操作（次一交易日收盘成交）",
        "",
        f"> 目标按 **{rows[0]['dec_date']}** 收盘定仓、次一交易日收盘成交；"
        + (
            "✅ 该日即本周最后一个交易日，为周末定仓正式信号。"
            if is_we
            else f"⚠️ 本周尚未走完，这是按最新收盘对齐周末定仓档的预演（现仓 = 上次已成交定仓 "
            f"{rows[0]['last_trade_dec']} 的目标）；日历周末 {cal_we}，"
            "实际定仓日为当周最后一个交易日，届时需重跑本脚本确认最终定仓。"
        )
        + "**只按周末定仓档操作，不做周中加减仓**。",
        "",
        "| 标的 | ER | TV(周频) | 现仓 | vol20 | TV/vol | 周末目标 | 操作 | 周频夏普 | 数据 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    for r in rows:
        sh = "—" if r["bt_sharpe"] is None else f"{r['bt_sharpe']:.2f}"
        nm = f"**★ {r['name']}**" if r["top5"] else r["name"]
        L.append(
            f"| {nm} | {'趋势态' if r['er_fast'] else '震荡态'} | {r['tv']:.0%} | "
            f"**{r['state']:.0%}** | {r['vol']:.2%} | {r['scale']:.2f}× | "
            f"{r['target']:.0%} | {r['action']} | {sh} | {r['fresh']} |"
        )
    return L


def main():
    # 注意：params() 不会按 TRIGGER 自动换表（只有 build() 会），这里显式传入周频表，
    # 保证 tv_series()/tv_pair() 与 build(TRIGGER="week") 的目标仓位同口径。
    p = vl.params(TRIGGER="week", TV_BY_LEG=vl.TV_BY_LEG_WEEK)
    refreshed = "--no-refresh" not in sys.argv
    fails = {}
    if refreshed:
        try:
            _l, fails = vl.vdata.refresh_global_index(legs=list(vl.POOL))
        except Exception as exc:  # noqa: BLE001
            fails = {k: f"{type(exc).__name__}: {exc}" for k in vl.POOL}

    bt_map, bt_rows = bt_week_rows()
    rows = [leg_view(k, refreshed, fails, bt_map, p) for k in vl.POOL]
    # 按现仓从大到小排；同仓位按目标、代码做稳定排序（与 daily/monthly 口径一致）
    rows.sort(key=lambda r: (-r["state"], -r["target"], r["leg"]))
    for _i, _r in enumerate(rows, 1):
        _r["rank"] = _i
        _r["cat_rank"] = None
        _r["top5"] = False
    top_groups = []
    for cat in vl.rule.CAT_ORDER:
        grp = [r for r in rows if r["cat"] == cat]
        for j, r in enumerate(grp, 1):
            r["cat_rank"] = j
            r["top5"] = j <= TOP_N
        top_groups.append(
            dict(cat=cat, title=vl.rule.CAT_TITLE[cat], n=len(grp), items=grp[:TOP_N])
        )
    top5 = rows[:TOP_N]
    act = [r for r in rows if r["pending"] is not None]
    downs = [r for r in act if r["pending"] < r["state"]]
    ups = [r for r in act if r["pending"] > r["state"]]
    last_date = max(r["sig_date"] for r in rows)
    dec_date = max(r["dec_date"] for r in rows if r["dec_date"])
    last_ts = pd.Timestamp(dec_date)
    # 日历周末（当周 ISO 周五）；定仓日已到周五或之后 -> 本周定仓正式信号
    cal_we = (
        last_ts - pd.Timedelta(days=last_ts.weekday()) + pd.Timedelta(days=4)
    ).normalize()
    is_we = last_ts >= cal_we

    avg_state = sum(r["state"] for r in rows) / len(rows) if rows else 0.0
    avg_target = sum(r["target"] for r in rows) / len(rows) if rows else 0.0
    changed = sum(
        1
        for k, v in vl.TV_BY_LEG_WEEK.items()
        if tuple(v) != tuple(vl.TV_BY_LEG.get(k, (vl.TV, vl.TV_LOW)))
    )
    n_week = len(vl.TV_BY_LEG_WEEK)

    L = [
        f"# 技术指标家族 · V20（ER 自适应波动层）· 每周操作（周末定仓 · {last_date}）",
        f"> 池 = **第三类 {len(vl.rule.ETF_ORDER)} 只 ETF + 第一/二类 {len(vl.rule.INDEX_ORDER)} 条真实指数**"
        f" = {len(vl.POOL)} 只（`rule.py`）；"
        + vl.vdata.us_signal_exec_desc(
            f"回测口径 = 场外基金持有不足 {vl.OTC_REDEEM_DAYS} 个自然日卖出 "
            f"{vl.OTC_REDEEM_FEE:.1%}（FIFO 逐笔批次），其余买卖 0（场内 ETF / 场外持有满 "
            f"{vl.OTC_REDEEM_DAYS} 日赎回均 0）"
        ),
        "> 档位 = **周末定仓**（与 `backtest/_v20_vol_layer_bt.md` §2.1「周末定仓」"
        f"完全一致）：`仓位 = min(1, TV(ER) / vol{vl.VOL_WIN})`，用周频专用表 `TV_BY_LEG_WEEK`"
        f"（{n_week} 只全表，{changed} 只由 `research/probe_tv_grid_week_halfmonth/` 按 §11 扫档替换，其余沿用基准对）；"
        "**无涨跌方向判断**（永远做多，只调深度）；无日频死区、**不做周中加减仓**。",
        f"> 成交：每周最后一个交易日（ISO 周）收盘决策 → **次一交易日收盘成交**；场外基金持有不足 "
        f"{vl.OTC_REDEEM_DAYS} 个自然日卖出 {vl.OTC_REDEEM_FEE:.1%}，其余买卖 0；"
        f"空仓按货基 {vl.CASH_ANNUAL:.2%} 计息。",
        "> 按标的池三类（"
        + " / ".join(vl.rule.CAT_TITLE[c] for c in vl.rule.CAT_ORDER)
        + f"）分开，各类按现仓从高到低各取前 {TOP_N}（以 ★ 标注，共 {TOP_N * len(top_groups)} 只）；"
        f"另列「总榜前五」= 全池按现仓从高到低前 {TOP_N}（与每日操作看板板块5 卡片的选股口径同源；"
        "本目录为周末定仓档，不单独出卡、不进每日调度，见 AGENTS.md §9）。"
        "机械规则输出，**非投资建议**。",
        "",
        f"## 总榜前五（全池按现仓从高到低前 {TOP_N}）",
        "",
        "> 与 `data/digest/_daily_digest.html` / `_daily_digest_intraday.html` 板块5"
        "「V20 波动层-日频-总仓位前五」的选股口径同源（全池按现仓从高到低前 5，含现仓与周末目标），"
        "但仓位档位不同：本目录为周末定仓档（`TRIGGER=week`，`TV_BY_LEG_WEEK`）；"
        "**按 AGENTS.md §9 不单独出卡、不参与每日调度**。",
        "",
        "| 总榜排名 | 标的 | 代码 | 现仓 | 周末目标 | ER | TV | vol20 | 本周动作 | 周频夏普 |",
        "|---:|---|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for _i, _r in enumerate(top5, 1):
        sh = "—" if _r["bt_sharpe"] is None else f"{_r['bt_sharpe']:.2f}"
        L.append(
            f"| {_i} | **{_r['name']}** | `{_r['leg']}` | **{_r['state']:.0%}** | "
            f"{_r['target']:.0%} | {'趋势态' if _r['er_fast'] else '震荡态'} | "
            f"{_r['tv']:.0%} | {_r['vol']:.2%} | {_r['action']} | {sh} |"
        )
    L += [
        "",
        f"## 仓位前五（重点标注 · 三类各排前 {TOP_N} · 按现仓从高到低）",
        "",
    ]
    for g in top_groups:
        L += [
            f"### {g['title']}（{g['n']} 只 · 前 {len(g['items'])} 名）",
            "",
            "| 类内排名 | 标的 | 现仓 | 周末目标 | ER | TV | vol20 | 本周动作 |",
            "|---:|---|---:|---:|---|---|---:|---|",
        ]
        for _i, _r in enumerate(g["items"], 1):
            L.append(
                f"| {_i} | **{_r['name']}** (`{_r['leg']}`) | **{_r['state']:.0%}** | "
                f"{_r['target']:.0%} | {'趋势态' if _r['er_fast'] else '震荡态'} | "
                f"{_r['tv']:.0%} | {_r['vol']:.2%} | {_r['action']} |"
            )
        L.append("")

    L += _main_table(rows, is_we, cal_we.date().isoformat())
    L += [
        "",
        (
            f"**有动作：{'、'.join(r['name'] for r in downs)} 下调"
            f"{'、' + '、'.join(r['name'] for r in ups) + ' 上调' if ups else ''}"
            f"，次一交易日收盘成交。**"
            if act
            else f"**本周无动作 —— {len(vl.POOL)} 只标的都维持现仓**（周末目标与现仓一致）。"
        ),
        "",
        f"> 组合层仅为观察口径：平均现仓 {avg_state:.0%} / 平均周末目标 {avg_target:.0%}"
        "（逐标的独立，无跨标的等权组合净值）。",
        "",
        "## 仓位阶梯（TV(ER) / vol → 仓位）",
        "",
        "| vol20 | 目标仓位 | 说明 |",
        "|---:|---:|---|",
    ]
    _r0 = rows[0]
    for x in ladder(_r0["vol"], _r0["tv"]):
        note = "← 当前" if x["now"] else ""
        L.append(f"| {x['vol']:.1%} | {x['pos']:.0%} | {note} |")
    L += [
        "",
        f"> 读法（以 {_r0['name']} 当前 TV {_r0['tv']:.0%} 为例）：`vol20 ≤ {_r0['tv']:.0%}` → 满仓；"
        f"`vol20 = {_r0['tv'] / 0.5:.0%}` → 半仓；`vol20 = {_r0['tv'] / 0.25:.0%}` → 二五仓。"
        "**仓位是 vol 的倒数，不是涨跌方向的函数。**",
        "",
        "## 逐标的读数",
        "",
        "| 标的 | 执行代码 | 数据日 | 价格 | 信号源 | 信号代码 | 信号日 | 信号收盘 | 目标带 | 折合 pp |",
        "|---|---|---|---:|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        nm = f"**★ {r['name']}**" if r["top5"] else r["name"]
        src = "真实指数" if r["signal_src"] == "index" else "ETF收盘"
        L.append(
            f"| {nm} | `{r['exec']}` {r['exec_name']} | {r['nav_date']} | "
            f"{r['nav']:.4f} | {src} | `{r['signal']}` | {r['sig_date']} | {r['close']:.3f} | "
            f"{r['band']:g}pp | {r['state'] * r['band']:.2f} |"
        )
    L += [
        "",
        f"## 周末定仓回测对照（`_v20_vol_layer_bt.md` §2.1 按夏普降序 · {len(bt_rows)} 只）",
        "",
        "> 直接读 `backtest/_v20_vol_layer_bt.jsonl` 的 `variant=周末定仓` 档，"
        "与本报告「周末目标 / 操作」一一对应；样本起点各标的独立，跨标的绝对值不可直接比。",
        "",
        "| 排名 | 标的 | 样本 | 年化 | 回撤·日频 | 夏普 | 仓位 | 调仓 | 本周末目标 | 本周动作 |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    by_leg = {r["leg"]: r for r in rows}
    for b in bt_rows:
        r = by_leg.get(b["leg"])
        L.append(
            f"| {b['week_rank']} | {b['name']}（`{b['leg']}`） | "
            f"{b['start']}~{b['end']}（{b['years']:.1f}y） | {b['ann']:+.2%} | "
            f"{b['mdd']:.2%} | {b['sharpe']:.2f} | {b['expo']:.0%} | "
            f"{b['trades']} | {r['target']:.0%} | {r['action']} |"
            if r
            else f"| {b['week_rank']} | {b['name']}（`{b['leg']}`） | "
            f"{b['start']}~{b['end']}（{b['years']:.1f}y） | {b['ann']:+.2%} | "
            f"{b['mdd']:.2%} | {b['sharpe']:.2f} | {b['expo']:.0%} | {b['trades']} | — | — |"
        )
    L += [
        "",
        f"## 最近 {RECENT_DEC} 次周末定仓（历史，非本周动作）",
        "",
        "| 定仓日 | 成交日 | 标的 | 动作 | 仓位变化 |",
        "|---|---|---|---|---|",
    ]
    allops = []
    for r in rows:
        for h in r["hist"]:
            allops.append((h["date"], h["trade"] or "—", r["name"], h["frm"], h["to"]))
    for d, td, nm, frm, to in sorted(allops, reverse=True):
        L.append(
            f"| {d} | {td} | {nm} | {'上调' if to > frm else '下调' if to < frm else '维持'} | "
            f"{frm:.0%} → {to:.0%}（{vl.level_name(to)}） |"
        )
    L += [
        "",
        "## 提醒",
        "",
        f"- **没有涨跌方向保护，但有 ER 状态门**：震荡态 TV 压到震荡档（全局 {vl.TV_LOW:.0%}），"
        "慢熊不再必然满仓；但 ER 只判趋势纯度，长熊仍是外推，**别把回测数字外推长熊**。",
        "- **只按周末调仓**：不做周中快减/快加；无日频 10pp/5 日死区，换手高于日频档。",
        "- **周末定仓目标 ≠ 日频 / 月末目标**：本目录用 `TV_BY_LEG_WEEK`（11/52 只周频扫档替换），"
        "与 `daily/_v20_vol_layer_daily.{md,json}` 的 `TV_BY_LEG`（40 只覆盖 + 10pp/5日死区）"
        "及 `monthly/_v20_vol_layer_monthly.{md,json}` 的 `TV_BY_LEG_MONTH`（20/52 只替换）"
        "口径不同，别混读。",
        f"- **标定状态**：周频 11/52 只通过 §11 双路径判定（1 只 A + 10 只 B），"
        "其余 41 只沿用日频基准对；单轮扫描、未 reopt，样本外有效性需自行判断。",
        "",
        "> 机械规则输出，**非投资建议**。",
    ]

    with open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    with open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(
            {
                "strategy": vl.LABEL,
                "tier": BT_VARIANT,
                "as_of": last_date,
                "decision_date": dec_date,
                "last_trade_decision_date": rows[0]["last_trade_dec"],
                "is_week_end": is_we,
                "calendar_week_end": cal_we.date().isoformat(),
                "rule": {
                    "trigger": "week",
                    "adaptive": vl.ADAPTIVE,
                    "tv": vl.TV,
                    "tv_low": vl.TV_LOW,
                    "tv_by_leg": {k: list(v) for k, v in vl.TV_BY_LEG_WEEK.items()},
                    "er_n": vl.ER_N,
                    "er_hi": vl.ER_HI,
                    "er_lo": vl.ER_LO,
                    "vol_win": vl.VOL_WIN,
                    "dead": 0.0,
                    "dead_days": 0,
                    "floor": vl.FLOOR,
                    "trigger_ref": "周末收盘定仓 → 次一交易日收盘成交",
                    "signal": "mixed",
                    "n_etf": len(vl.rule.ETF_ORDER),
                    "n_index": len(vl.rule.INDEX_ORDER),
                    "trade_at": "T+1 收盘",
                    "cost": vl.COST,
                    "otc_redeem_fee": vl.OTC_REDEEM_FEE,
                    "otc_redeem_days": vl.OTC_REDEEM_DAYS,
                    "cash_annual": vl.CASH_ANNUAL,
                    "gate": None,
                    "bt_ref": "strategies/tech_indicators/v20_vol_layer/backtest/_v20_vol_layer_bt.md",
                },
                "summary": {
                    "action": bool(act),
                    "down": [r["leg"] for r in downs],
                    "up": [r["leg"] for r in ups],
                    "avg_state": avg_state,
                    "avg_target": avg_target,
                    "top5": [
                        {
                            "rank": _i,
                            "leg": _r["leg"],
                            "name": _r["name"],
                            "state": _r["state"],
                            "target": _r["target"],
                            "level": _r["level"],
                            "action": _r["action"],
                            "sharpe": _r["bt_sharpe"],
                            "week_rank": _r["bt_rank"],
                        }
                        for _i, _r in enumerate(top5, 1)
                    ],
                    "top5_by_cat": [
                        {
                            "cat": g["cat"],
                            "title": g["title"],
                            "n": g["n"],
                            "items": [
                                {
                                    "rank": r["cat_rank"],
                                    "global_rank": r["rank"],
                                    "leg": r["leg"],
                                    "name": r["name"],
                                    "state": r["state"],
                                    "target": r["target"],
                                    "level": r["level"],
                                    "action": r["action"],
                                }
                                for r in g["items"]
                            ],
                        }
                        for g in top_groups
                    ],
                    "refreshed": refreshed,
                    "fail_index": list(fails),
                },
                "legs": [{k: v for k, v in r.items() if k != "hist"} for r in rows],
                "recent": [
                    dict(date=d, trade=td, leg=nm, frm=a, to=b)
                    for d, td, nm, a, b in sorted(allops, reverse=True)
                ],
                "backtest_week": bt_rows,
            },
            f,
            ensure_ascii=False,
            indent=1,
        )

    print("报告:", OUT_MD)
    print("JSON:", OUT_JSON)
    print(
        f"定仓日 {dec_date}（周末 {'是' if is_we else '否·预演'}）· 动作 {'有' if act else '无'}"
        f" · 平均现仓 {avg_state:.0%} / 目标 {avg_target:.0%}"
    )
    print(
        "  总榜前五: "
        + "、".join(f"{r['name']} {r['state']:.0%}→{r['target']:.0%}" for r in top5)
    )
    for g in top_groups:
        print(
            f"  {g['title']} 前 {len(g['items'])}: "
            + "、".join(
                f"{r['name']} {r['state']:.0%}→{r['target']:.0%}" for r in g["items"]
            )
        )
    for r in rows:
        mark = "★" if r["top5"] else " "
        print(
            f"  {mark} #{r['rank']:2d} {r['name']:16s} 现仓 {r['state']:.0%} → "
            f"目标 {r['target']:.0%} · vol20 {r['vol']:.2%} · TV {r['tv']:.0%} · {r['action']} · {r['fresh']}"
        )
    if fails:
        print("行情刷新失败:", fails)


if __name__ == "__main__":
    main()
