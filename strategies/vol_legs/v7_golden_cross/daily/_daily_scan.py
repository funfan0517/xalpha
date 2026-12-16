# -*- coding: utf-8 -*-
"""波动资产 · V7（自适应波动 + 金叉）· 每日操作。

流程：
1. 默认先刷新七腿真实指数长库（`data.refresh_global_index`），`--no-refresh` 用本地缓存；
2. 逐腿给出：看盘目标（默认每周末重算的波动层目标）、当前实际仓位（含日频金叉/离场）、
   MA50/MA200 离场状态、vol20 与 TV(ER20)、下一次看盘决策日；
3. 产出 `daily/_v7_us_gate_daily.md` / `.json`。

机械规则输出，非投资建议。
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
_V7 = os.path.dirname(_HERE)
sys.path.insert(0, _V7)

import us_gate as ug  # noqa: E402

OUT_MD = os.path.join(_HERE, "_v7_us_gate_daily.md")
OUT_JSON = os.path.join(_HERE, "_v7_us_gate_daily.json")
RECENT = 8


def next_rebal(last):
    """下一个看盘决策日：week = 下一个周五（已到/过本周五则下周五）；month = 月末；day = 下一交易日。"""
    last = pd.Timestamp(last).normalize()
    freq = str(ug.FREQ)
    if freq == "week":
        days = (4 - last.weekday()) % 7
        nxt = last + pd.Timedelta(days=days)
        if last >= nxt:
            nxt = nxt + pd.Timedelta(days=7)
        gap = int(len(pd.bdate_range(last + pd.offsets.BDay(1), nxt)))
        return nxt, gap
    if freq == "day":
        return last + pd.offsets.BDay(1), 1
    cal_end = (last + pd.offsets.MonthEnd(0)).normalize()
    if last >= cal_end:
        cal_end = (last + pd.offsets.MonthEnd(1)).normalize()
    last_td = cal_end - pd.offsets.BDay(0)
    while last_td.month != cal_end.month:
        last_td -= pd.offsets.BDay(1)
    gap = int(len(pd.bdate_range(last + pd.offsets.BDay(1), last_td)))
    return last_td, gap


def leg_view(leg, refreshed, fails):
    cfg = ug.rule.LEGS[leg]
    p = ug.params()
    freq = str(p.get("FREQ", ug.FREQ))
    freq_cn = {"week": "周度", "month": "月度", "day": "每日"}.get(freq, freq)
    end_label = {"week": "每周末", "month": "月末", "day": "每交易日"}.get(freq, freq)
    nav, st, dec = ug.build(leg)
    sig = ug.load_signal(leg)
    st_target = ug.state_series(nav.index, dec)
    d_sig = sig.index[-1]
    last_dec = dec[-1] if dec else None

    tvs = ug.target_vol(sig, leg, p)
    tv = float(tvs.iloc[-1]) if tvs is not None and len(tvs) else 0.0
    vol_now = float(ug.vol_series(sig, p).iloc[-1]) if tv > 0 else None
    scale_now = ug.vol_scale(vol_now, p, tv=tv) if tv > 0 else 1.0

    ma_f = sig.rolling(ug.EXIT_FAST, min_periods=ug.EXIT_FAST).mean()
    ma_s = sig.rolling(ug.EXIT_SLOW, min_periods=ug.EXIT_SLOW).mean()
    f_val, s_val = float(ma_f.iloc[-1]), float(ma_s.iloc[-1])
    exit_on = bool(p["EXIT_ON"])
    exit_block = bool(exit_on and not (f_val > s_val))

    state_now = float(st.iloc[-1])
    rebal_target = float(st_target.iloc[-1])
    pending = None
    if last_dec and last_dec["date"] >= d_sig \
            and abs(float(last_dec["target"]) - rebal_target) > 1e-9:
        pending = float(last_dec["target"])

    if exit_block:
        action = ("维持（已离场，等金叉）" if state_now <= 1e-12 else
                  f"离场 → 清仓（MA{ug.EXIT_FAST} < MA{ug.EXIT_SLOW}）")
    elif pending is not None:
        action = f"调仓 → {ug.level_name(pending)}"
    else:
        action = "维持"

    if tv > 0 and vol_now:
        need = (f"下一个看盘日（{end_label}）按 `min(1, TV/vol{ug.VOL_WIN})` 重定目标："
                f"当前 vol{ug.VOL_WIN} {vol_now:.1%} / TV(ER) {tv:.0%} → 系数 {scale_now:.0%}；"
                f"目标变动 < {ug.VOL_DEAD:.0%} 不调仓")
    else:
        need = "波动层关闭：目标恒为 100%"
    if exit_on:
        need += (f"；**日频金叉/离场**：MA{ug.EXIT_FAST} "
                 f"{'已低于' if exit_block else '高于'} MA{ug.EXIT_SLOW} → "
                 f"{'已离场，等金叉' if exit_block else '未触发'}")

    back = (f"MA50 重新上穿 MA200 → 次日回到最近一次{freq_cn}目标"
            if exit_block else "无（离场未触发）")

    recent = ug.actions(st)[-RECENT:]
    return dict(
        leg=leg, name=cfg["name"], band=float(cfg["band"]),
        exec=cfg["exec"], exec_name=cfg["exec_name"], signal=cfg["idx"],
        nav_date=nav.index[-1].date().isoformat(), sig_date=d_sig.date().isoformat(),
        close=float(sig.iloc[-1]), ma_fast=f_val, ma_slow=s_val,
        tv=tv, vol=vol_now, scale=scale_now,
        rebal_target=rebal_target, state=state_now, level=ug.level_name(state_now),
        pending=pending, exit_on=exit_on, exit_block=exit_block, action=action,
        lack=need, back=back, fresh=_fresh(leg, refreshed, fails),
        ops=[dict(date=o["date"].date().isoformat(), kind=o["kind"],
                  frm=o["frm"], to=o["to"]) for o in recent],
    )


def _fresh(leg, refreshed, fails):
    sig = ug.rule.LEGS[leg]["idx"]
    if leg in fails or sig in fails:
        return f"⚠️真实指数刷新失败({sig})，用缓存"
    if not refreshed:
        return "·未刷新(本地缓存)"
    return "✅已刷新"


def main():
    refreshed = "--no-refresh" not in sys.argv
    fails = {}
    if refreshed:
        try:
            _latest, fails = ug.vdata.refresh_global_index(legs=list(ug.POOL))
        except Exception as exc:                                  # noqa: BLE001
            fails = {k: f"{type(exc).__name__}: {exc}" for k in ug.POOL}

    rows = [leg_view(k, refreshed, fails) for k in ug.POOL]
    act = [r for r in rows if r["pending"] is not None]
    last_date = max(r["sig_date"] for r in rows)
    nxt, gap = next_rebal(pd.Timestamp(last_date))
    p = ug.params()
    freq = str(p.get("FREQ", ug.FREQ))
    freq_cn = {"week": "周度", "month": "月度", "day": "每日"}.get(freq, freq)
    end_label = {"week": "每周末", "month": "月末", "day": "每交易日"}.get(freq, freq)

    L = [
        f"# 波动资产 · V7（自适应波动 + 金叉）· 每日操作（{last_date}）",
        f"> 池 = **全七腿**（{', '.join(ug.rule.LEGS[k]['name'] for k in ug.POOL)}）；"
        f"{ug.vdata.us_signal_exec_desc()}。",
        (f"> **自适应波动层**：{end_label}按 `min(1, TV(ER20) / vol{ug.VOL_WIN})` 定目标"
         f"（TV 随 ER20 滞回按腿切两档），目标变动 < {ug.VOL_DEAD:.0%} 不调仓。"
         if ug.av.layer_on(bool(ug.VOL_LAYER_ON)) else
         "> 波动层关闭（`VOL_LAYER_ON=False`）：目标恒为 100%。"),
        (f"> **日频金叉/离场**：MA{ug.EXIT_FAST} 低于 MA{ug.EXIT_SLOW} → 次日清仓；"
         f"重新金叉 → 回到最近一次{freq_cn}目标。"
         if ug.EXIT_ON else "> 日频离场关闭。"),
        f"> 成交：{end_label}收盘决策 → **次一交易日收盘净值**；空仓部分按货基 "
        f"{ug.CASH_ANNUAL:.2%} 计息。机械规则输出，**非投资建议**。",
        "",
        "## 今日结论（明日成交）",
        "",
        "| 腿 | 当前仓位 | 目标仓位 | 日频离场 | vol20 | 目标TV | 系数 | 今日动作 | 收盘 | MA50 | MA200 | 数据 |",
        "|---|---:|---:|---|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for r in rows:
        vtxt = f"{r['vol']:.1%}" if r["vol"] else "—"
        tvtxt = f"{r['tv']:.0%}" if r["tv"] > 0 else "—"
        stxt = f"{r['scale']:.0%}" if r["tv"] > 0 else "—"
        L.append(f"| {r['name']} | **{r['state']:.0%}** | {r['rebal_target']:.0%} | "
                 f"{'🔻 离场' if r['exit_block'] else '—'} | {vtxt} | {tvtxt} | {stxt} | "
                 f"{r['action']} | {r['close']:.0f} | {r['ma_fast']:.0f} | {r['ma_slow']:.0f} | "
                 f"{r['fresh']} |")
    L += [
        "",
        (f"**有调仓：{'、'.join(r['name'] for r in act)}，明日（次一交易日）收盘净值成交。**"
         if act else
         f"**今日无调仓 —— 全部维持；下一次看盘日 ≈ {nxt.date()}（约 {gap} 个交易日后）。**"),
        "",
        f"> 提醒：{freq_cn}目标只在**{end_label}**更新；其余交易日只有日频金叉/离场（MA50/MA200）会改变仓位。",
        "",
        "## 要动的话还缺什么",
        "",
        "| 腿 | 现在 | 下一次调整条件 | 离场回补条件 |",
        "|---|---|---|---|",
    ]
    for r in rows:
        L.append(f"| {r['name']} | {r['state']:.0%} | {r['lack']} | {r['back']} |")
    L += [
        "",
        "## 逐腿读数",
        "",
        "| 腿 | 执行代码 | 指数日 | 指数收盘 | 信号代码 | 信号日 | 目标带 | 带内仓位 | 折合 pp |",
        "|---|---|---|---:|---|---|---:|---:|---:|",
    ]
    for r in rows:
        L.append(f"| {r['name']} | `{r['exec']}` {r['exec_name']} | {r['nav_date']} | "
                 f"{r['close']:.4f} | `{r['signal']}` | {r['sig_date']} | {r['band']:g}pp | "
                 f"{r['state']:.0%} | {r['state'] * r['band']:.2f} |")
    L += [
        "",
        f"## 最近操作流水（每条腿最近 {RECENT} 次 · 历史，非今日）",
        "",
        "| 成交日 | 腿 | 动作 | 仓位变化 |",
        "|---|---|---|---|",
    ]
    allops = []
    for r in rows:
        for o in r["ops"]:
            allops.append((o["date"], r["name"], o["kind"], o["frm"], o["to"]))
    if allops:
        for d, nm, kind, frm, to in sorted(allops, reverse=True):
            L.append(f"| {d} | {nm} | {'加仓' if kind == 'buy' else '减仓'} | "
                     f"{frm:.0%} → {to:.0%} |")
    else:
        L.append("| — | — | 无 | — |")
    L += [
        "",
        "## 提醒",
        "",
        f"- **{freq_cn}波动层是风险预算、不是择时**：低波动阴跌里会满仓挨打；"
        f"目标只在{end_label}更新，`|Δ| < {ug.VOL_DEAD:.0%}` 不动手。",
        f"- **日频金叉/离场只管「快」**：MA50 死叉 MA200 次日清仓，金叉后次日回到最近{freq_cn}目标；"
        "V 型急跌会来回打脸。",
        "- **QDII 通道**：纳指/标普 QDII 可能限购、暂停申购或溢价，实盘按 T+1~T+2 提交。",
        "- 与主策略的关系：本变种只管**各腿目标带内露多少**（带位仍由 `rule` 决定），"
        "不改变组合层仓位带。",
        "",
        "> 机械规则输出，**非投资建议**。",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "strategy": ug.LABEL,
            "as_of": last_date,
            "next_rebal": {"date": nxt.date().isoformat(), "approx_trading_days": gap},
            "rule": {
                "freq": freq,
                "vol_layer_on": bool(ug.av.layer_on(bool(ug.VOL_LAYER_ON))),
                "vol_win": ug.VOL_WIN, "vol_dead": ug.VOL_DEAD, "cap": ug.CAP,
                "exit": {"on": bool(p["EXIT_ON"]), "fast": ug.EXIT_FAST, "slow": ug.EXIT_SLOW},
                "trade_at": "T+1 净值", "cost": ug.COST, "cash_annual": ug.CASH_ANNUAL,
            },
            "summary": {
                "action": bool(act), "pending": [r["leg"] for r in act],
                "exit_blocked": [r["leg"] for r in rows if r["exit_block"]],
                "refreshed": refreshed, "fail_index": list(fails),
            },
            "legs": [{k: v for k, v in r.items() if k != "ops"} for r in rows],
            "recent": [dict(date=d, leg=nm, kind=k, frm=a, to=b)
                       for d, nm, k, a, b in sorted(allops, reverse=True)],
        }, f, ensure_ascii=False, indent=1)

    print("报告:", OUT_MD)
    print("JSON:", OUT_JSON)
    print(f"信号日 {last_date} · 动作 {'有' if act else '无'} · 下一次决策 ≈ {nxt.date()}（约 {gap} 个交易日）")
    for r in rows:
        vtxt = f"{r['vol']:.1%}" if r["vol"] else "—"
        print(f"  {r['name']:8s} 仓位 {r['state']:.0%} · 目标仓位 {r['rebal_target']:.0%} · "
              f"TV {r['tv']:.0%} / vol20 {vtxt} · {r['action']}")
    if fails:
        print("刷新失败:", fails)


if __name__ == "__main__":
    main()
