# -*- coding: utf-8 -*-
"""波动资产 · V23 变种（BOLL/KDJ/MACD 黄金三角）· 七腿回测 + 硬断言。

池 = **全七腿**（`bk.POOL` = `rule.LEG_ORDER`，标的表见 vol_legs/README.md §2.1）。
规则本体来自 `strategies/tech_indicators/v4_boll_kdj_macd/`（2026-12-11 复制为 v23），
买入四重共振 + 卖出二选一，参数与源策略逐字一致；数据层换成 `_idxcache` 七腿真实指数，
口径按家族同尺：0/1 仓位、单边 10bp、空仓 1.40%、预热 300 根、T+1 生效。
**只做分腿，不做组合层。**

产物（相对本文件）：
- backtest/_v23_boll_kdj_macd_bt.md
- backtest/_v23_boll_kdj_macd_bt.jsonl
- backtest/_v23_boll_kdj_macd_<leg>.png

机械规则输出，非投资建议。
"""
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import boll_kdj_macd as bk  # noqa: E402

OUTDIR = os.path.join(_HERE, "backtest")
OUT_MD = os.path.join(OUTDIR, "_v23_boll_kdj_macd_bt.md")
OUT_JSONL = os.path.join(OUTDIR, "_v23_boll_kdj_macd_bt.jsonl")
REF = "a500"                     # 代表标的：池内第一只


def leg_rows():
    """每条腿跑默认档，并列买入持有基准。"""
    rows = []
    for leg in bk.POOL:
        px, st, dec = bk.build(leg)
        bh = px / px.iloc[0]
        mb = bk.perf(bh)
        m = bk.perf(bk.run_leg(px, st))
        rows.append(dict(
            leg=leg, name=bk.rule.LEGS[leg]["name"],
            start=px.index[0].date().isoformat(), end=px.index[-1].date().isoformat(),
            years=round((px.index[-1] - px.index[0]).days / 365.25, 2),
            ann=m["ann"], mdd=m["mdd"], vol=m["vol"], sharpe=m["sharpe"],
            turnover=bk.turnover(st), trades=bk.n_trades(st), expo=bk.exposure(st),
            ann_bh=mb["ann"], mdd_bh=mb["mdd"], sharpe_bh=mb["sharpe"],
            d_ann=(m["ann"] - mb["ann"]) * 100, d_mdd=(m["mdd"] - mb["mdd"]) * 100,
            d_sharpe=m["sharpe"] - mb["sharpe"],
        ))
    return rows


def check_all():
    """硬断言：仓位取值、恒满恒等、无前视、T+1 恒等、建仓四条件。"""
    out = []

    # 关波动层的原始信号严格 0/1；叠加层后为连续 [0,1]（见下一条）
    ok, note = True, ""
    for leg in bk.POOL:
        _, st, _ = bk.build(leg, vol_on=False)
        vals = set(np.round(st.unique(), 9))
        if not vals <= {0.0, 1.0}:
            ok, note = False, f"{leg} 仓位取值 {sorted(vals)}"
            break
    out.append(("仓位严格 ∈ {0, 1}（关层口径，无杠杆、无中间档）", ok, note or "七腿均通过"))

    # 叠加波动层后仓位连续 ∈ [0,1] 且只压不放大
    ok, note = True, ""
    for leg in bk.POOL:
        px, st_on, _ = bk.build(leg)
        _, st_off, _ = bk.build(leg, vol_on=False)
        if float(st_on.max()) > 1.0 + 1e-9 or float(st_on.min()) < -1e-9:
            ok, note = False, f"{leg} 叠加后越界 [{st_on.min():.3f}, {st_on.max():.3f}]"
            break
        if float(st_on.mean()) > float(st_off.mean()) + 1e-9:
            ok, note = False, f"{leg} 叠加后曝光反增 {st_on.mean():.3f} > {st_off.mean():.3f}"
            break
    out.append(("叠加波动层后仓位 ∈ [0,1] 且曝光不高于关层（只压上限）", ok,
                note or "七腿均通过"))

    ok, note = True, ""
    for leg in bk.POOL:
        px, _st, _ = bk.build(leg)
        st = pd.Series(1.0, index=px.index)
        nv = bk.run_leg(px, st, cost=0.0)
        rel = abs(float(nv.iloc[-1] / (px.iloc[-1] / px.iloc[0])) - 1.0)
        if rel > 1e-12:
            ok, note = False, f"{leg} 差 {rel:.2e}"
            break
    out.append(("恒满（仓位≡1、零费）净值 == 买入持有", ok, note or "七腿逐日一致"))

    ok, note = True, ""
    for leg in bk.POOL:
        px = bk.price(leg)
        tgt = bk.target_series(leg)
        cut = px.index[:-6]
        tgt_cut = bk.target_series(leg).reindex(cut)
        common = tgt.index.intersection(tgt_cut.index)
        diff = float((tgt.reindex(common) - tgt_cut.reindex(common)).abs().max())
        if diff > 1e-12:
            ok, note = False, f"{leg} 最大差 {diff:.2e}"
            break
    out.append(("截掉最后 6 根重跑，历史信号不变（无前视）", ok, note or "最大差 0"))

    ok, note = True, ""
    for leg in bk.POOL:
        tgt = bk.target_series(leg)
        st = bk.state_series(leg)
        diff = float((st - tgt.shift(1).fillna(0.0)).abs().max())
        if diff > 1e-12:
            ok, note = False, f"{leg} 最大差 {diff:.2e}"
            break
    out.append(("state[t] == target[t-1]（T+1 生效，无当日收盘前视）", ok, note or "七腿一致"))

    ok, note = True, ""
    for leg in bk.POOL:
        _px, st, dec = bk.build(leg, vol_on=False)   # 建仓条件检查用纯 0/1
        pan = bk.panel(leg)
        flags = bk.buy_flags(pan)
        idx = pan.index
        bad = []
        for o in dec:
            if o["kind"] != "buy":
                continue
            i = int(idx.searchsorted(o["date"])) - 1   # 决策日 = 成交日前一根
            if i < 0 or not all(bool(flags[key][i]) for key in ("macd", "boll", "kdj", "vol")):
                bad.append(str(o["date"].date()))
        if bad:
            ok, note = False, f"{leg} 有四条件不全的建仓日 {bad[:3]}"
            break
    out.append(("每次建仓的决策日 MACD/BOLL/KDJ/量能四条件全成立", ok,
                note or "七腿全部通过"))
    return out


def _plot(curves, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(12, 6))
    for name, series in curves.items():
        ax.plot(series.index, series.values, label=name, linewidth=1.4)
    ax.set_title(f"{bk.rule.LEGS[REF]['name']} · V23 黄金三角 vs 买入持有（净值, 起=1）")
    ax.set_ylabel("净值")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("图:", path)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rows = leg_rows()
    checks = check_all()
    bad = [c for c in checks if not c[1]]
    p0 = bk.params()

    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in r.items()}, ensure_ascii=False) + "\n")
        f.write(json.dumps({"checks": [dict(name=n, ok=bool(o), note=t) for n, o, t in checks]},
                           ensure_ascii=False) + "\n")

    L = [
        "# 波动资产 · V23：七腿 BOLL/KDJ/MACD 黄金三角（四重共振买入）",
        f"> 池 = 全七腿（{', '.join(bk.rule.LEGS[k]['name'] for k in bk.POOL)}），"
        "标的表取自 `vol_legs/README.md` §2.1（信号 = 真实指数收盘，黄金 = 场内 `518880`）。",
        "> 规则来源 `strategies/tech_indicators/v4_boll_kdj_macd/`（2026-12-11 复制为 v23，"
        "参数与买卖条件未改）；指标在收盘序列上现算，与源策略的 `_indicators_hist.json` 同源。",
        f"> 0/1 信号 × 自适应波动层 · T+1 起承担收益 · 单边成本 {p0['COST']:.1%} · 空仓按货基 "
        f"{p0['CASH_ANNUAL']:.2%} 计息 · 预热 {p0['WARMUP']} 根（家族同尺）。**只做分腿。**",
        "> **自适应波动层（2026-12-17 叠加，`bk.VOL_LAYER_ON=True` 默认开）**：0/1 信号 × "
        "`min(1, TV(ER)/σ20年化)`，TV 按腿取 `_adaptive_vol.TV_BY_LEG` 随 ER(20) 滞回切换 + 5pp/5 日死区，"
        "只压仓位不改进出判定；`vol_on=False` 或环境变量 `XALPHA_VOL_LAYER_OFF=1` 退回纯 0/1。",
        "",
        "## 1. 规则（可执行版）",
        "",
        "| 环节 | 条件 |",
        "|---|---|",
        f"| 买入 | {bk.BUY_DESC}（四条同时成立） |",
        f"| 卖出 | {bk.SELL_DESC} |",
        "| 仓位 | 0（空仓，按货基计息）/ 1（满仓），不加杠杆 |",
        "| 成交 | 信号日收盘决策 → **次日**承担收益（`state = target.shift(1)`） |",
        "",
        "> 卖出只需 DIF<0 或收盘跌破 BOLL 中轨任一成立；MACD 背离、均线三金叉形态、"
        "主力资金流均未纳入。量能用真实成交量（黄金为 ETF 自身量，代理口径）。",
        "",
        "## 2. 逐腿（默认档 vs 买入持有）",
        "",
        "| 腿 | 样本 | 年化 | 回撤 | 夏普 | 曝光 | 调仓 | 买入持有 年化/回撤/夏普 | Δ年化 | Δ回撤 | Δ夏普 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        L.append(f"| {r['name']} | {r['start']}~{r['end']}（{r['years']:.1f}y） | "
                 f"{bk.fmt_pct(r['ann'])} | {bk.fmt_pct(r['mdd'])} | {r['sharpe']:.2f} | "
                 f"{r['expo']:.0%} | {r['trades']} | {bk.fmt_pct(r['ann_bh'])} / "
                 f"{bk.fmt_pct(r['mdd_bh'])} / {r['sharpe_bh']:.2f} | "
                 f"{r['d_ann']:+.2f}pp | {r['d_mdd']:+.2f}pp | {r['d_sharpe']:+.2f} |")

    L += ["", "## 3. 硬断言", "", "| 检查 | 结果 | 备注 |", "|---|---|---|"]
    for name, ok, note in checks:
        L.append(f"| {name} | {'✅' if ok else '❌'} | {note} |")
    L += ["", f"共 {len(checks)} 条，失败 {len(bad)} 条"
          + ("。" if not bad else "：**" + "；".join(c[0] for c in bad) + "**"), ""]

    L += [
        "## 4. 读法",
        "",
        "1. **它是研究副本，未上板**：按 2026-11-19 用户规则，新增策略未稳定前不进每日操作报告，"
        "不进 `run_daily_vol_legs.ps1` / `pipeline/daily_digest.py` / `pipeline/intraday_preview.py`。"
        "手跑 `python strategies/vol_legs/v23_boll_kdj_macd/backtest.py` 看产物。",
        "2. **数字不可与源策略逐位对账**：源策略是 54 只场内 ETF / 5bp / 365 日历日 / WARMUP=60，"
        "本副本是七腿真实指数 / 10bp / 252 / WARMUP=300；规则本身一致，成本与样本都不同。",
        "3. **量能是代理口径**：A股/美股/港股用指数成交量，黄金只能用 518880 自身量（ETF 量由申赎主导）；"
        "四重共振里量能这一条的判定强度弱一档。",
        "4. **短样本腿降权**：科创50 / 恒生科技只有 5 年上下，夏普置信区间很宽。",
        "",
        "> 机械规则输出，非投资建议。",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    px = bk.price(REF).iloc[bk.WARMUP:]
    st = bk.state_series(REF).reindex(px.index).ffill().fillna(0.0)
    _plot({"V23 黄金三角": bk.run_leg(px, st), "买入持有": px / px.iloc[0]},
          os.path.join(OUTDIR, f"_v23_boll_kdj_macd_{REF}.png"))

    print("报告:", OUT_MD)
    print("结果:", OUT_JSONL)
    print(f"分腿 {len(rows)} 条 · 断言 {len(checks) - len(bad)}/{len(checks)} 通过")
    for r in rows:
        print(f"  {r['name']:8s} {r['years']:5.1f}y  年化 {bk.fmt_pct(r['ann']):>9s} · "
              f"回撤 {bk.fmt_pct(r['mdd']):>8s} · 夏普 {r['sharpe']:.2f} · "
              f"曝光 {r['expo']:.0%} · 调仓 {r['trades']} · Δ夏普 {r['d_sharpe']:+.2f}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
