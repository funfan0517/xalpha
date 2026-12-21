# -*- coding: utf-8 -*-
"""V12 · 每日操作（八态 → 许可上限 → 今日该动多少）。

流程：

1. 刷新数据（默认联网增量；`--no-refresh` 复用缓存）：
   - 七腿场内 ETF OHLCV（`data/market/_ohlcv.json`，与 v13/v18 共享；黄金信号用它）；
   - 六条指数腿的**真实指数收盘 + 同源指数量能**（`data/market/_cn_index_klines.json` /
     `data/market/_global_index_klines.json`，由 `_idxcache.py` 统一维护）。
2. 逐腿跑六步判定 → 得到今日态 / regime / z20 / rvol / 许可 → 信号仓位
   （`min(许可, 波动层系数)`）；
3. 信号仓位过执行层整形（`EXEC_STEP` 幅度阈值；`EXEC_CONFIRM` 2026-12-10 起为 0）= **实际仓位**，
   再过 7 日锁仓 = **场外可执行**（**T 日收盘出信号，T+1 收盘前执行**，与 `engine.run` 的
   `w.shift(1)` 一致）；
4. 输出 `_v12_daily.md` / `_v12_daily.json`（后者被 `pipeline/daily_digest.py` 板块2 的
   「前三组合策略操作参考」列读取，字段 `leg/name/pos/pos_sig/pos_exec/stuck`；
   v12 自 2026-11-18 起不自出卡）。

报告头写的是**数据日**（各腿末根日期）而不是运行日，并逐腿列出该 bar 在北京时间几点起被视为
已收盘 —— 七腿跨三个市场（A 股 15:00 / 港股 16:00 / 美股 bar 是美东交易日、收盘在北京次日
05:00）。14:35 跑时 A股/港股是 T-1 收盘、美股是**今天凌晨**收盘，这正是设计口径：
`T 日收盘出信号、T+1 收盘前执行`。

**执行范围 = 全七腿**（`rule.CORE_LEGS`，2026-11-18 由「只做沪深300」扩到七腿）；
额度分配按回测 §1c 的 Δ夏普排，别七腿等权。
"""
import argparse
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

_HERE = os.path.dirname(os.path.abspath(__file__))
_V12 = os.path.dirname(_HERE)
if _V12 not in sys.path:
    sys.path.insert(0, _V12)

import rule           # noqa: E402
import data as vdata  # noqa: E402
import engine         # noqa: E402

# `pos` 的整形口径标签（`EXEC_CONFIRM=0` 时只写 s 档，避免产物里出现过期的 c2）
_SHAPED_TAG = (
    "shaped_c%d_s%d" % (int(rule.EXEC_CONFIRM), int(round(rule.EXEC_STEP * 100)))
    if int(rule.EXEC_CONFIRM or 0) > 0
    else "shaped_s%d" % int(round(rule.EXEC_STEP * 100))
)

OUT_MD = os.path.join(_HERE, "_v12_daily.md")
OUT_JSON = os.path.join(_HERE, "_v12_daily.json")


def fmt(x, nd=0):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description="V12 八态趋势 · 每日操作")
    ap.add_argument("--no-refresh", action="store_true", help="不联网，直接用缓存")
    args = ap.parse_args()

    notes = []
    if not args.no_refresh:
        latest, fails = vdata.refresh_etf()
        bad = [c for c in fails]
        notes.append(f"ETF OHLCV 刷新 {len(latest) - len(bad)}/{len(latest)} 成功"
                     + (f"（失败 {', '.join(bad)}，用缓存）" if bad else ""))
        ilatest, ifails = vdata.refresh_cn_index()
        notes.append("指数量能刷新 " + " / ".join(f"{k} {v}" for k, v in sorted(ilatest.items()))
                     + (f"（失败 {', '.join(ifails)}）" if ifails else ""))

    avail = vdata.available()
    results = {leg: engine.backtest_leg(leg) for leg in avail}

    rows = []
    for leg in avail:
        r = results[leg]
        if r["start"] is None:
            rows.append(dict(leg=leg, name=rule.NAMES[leg], code=rule.LEGS[leg][0],
                             state="暖机", regime="—", z20=None, rvol=None,
                             pos=0.0, pos_prev=0.0, pos_exec=0.0, stuck=0.0,
                             pos_sig=0.0, pos_sig_prev=0.0, act_sig=0.0,
                             act=0.0, action="空仓", waiting=False,
                             pos_basis="shaped",
                             level_txt="预热不足",
                             scope="执行" if leg in rule.CORE_LEGS else "诊断",
                             note="预热不足"))
            continue
        cx, w = r["cx"], r["w"]
        last, prev = cx.iloc[-1], cx.iloc[-2]
        # 2026-12-10：主口径 = c2+s10 整形后的目标；信号仓位另存一列作对照
        w_shaped, w_exec = engine.plan(w, r["df"]["close"])
        pos, pos_prev = float(w_shaped.iloc[-1]), float(w_shaped.iloc[-2])
        pos_sig, pos_sig_prev = float(w.iloc[-1]), float(w.iloc[-2])
        pos_exec = float(w_exec.iloc[-1])
        stuck = pos_exec - pos                    # >0 = 卖不掉、可执行仓位仍高于整形后目标
        act, act_sig = pos - pos_prev, pos_sig - pos_sig_prev
        if act > 1e-9:
            action = "加仓"
        elif act < -1e-9:
            action = "减仓"
        else:
            action = "持有" if pos > 1e-9 else "空仓"
        waiting = abs(act) <= 1e-9 and abs(act_sig) > 1e-9   # 信号变了但没整形过
        state = str(last["state"])
        wv = r.get("w_vol")
        coef = float(wv.iloc[-1]) if wv is not None else None
        rows.append(dict(
            leg=leg, name=rule.NAMES[leg], code=rule.LEGS[leg][0],
            state=state, regime=str(last["regime"]), regime_used=str(last["regime_used"]),
            z20=float(last["z20"]), rvol=float(last["rvol"]),
            dd20=float(last["dd20"]) * 100.0, vote=int(last["vote"]),
            vs_ma20=float(r["ind"]["close"].iloc[-1] / r["ind"]["ma_s"].iloc[-1] - 1.0) * 100.0,
            burst=bool(last["burst"]), near_ph=bool(last["near_ph"]),
            pos=pos, pos_prev=pos_prev, pos_exec=pos_exec, stuck=stuck,
            pos_sig=pos_sig, pos_sig_prev=pos_sig_prev,
            act=act, act_sig=act_sig, action=action, waiting=waiting,
            pos_basis=_SHAPED_TAG,
            level_txt=f"{state} {pos:.0%}",
            cap_prev_state=str(prev["state"]),
            vol_coef=coef,
            vol_layer=rule.vol_layer_txt(leg),
            scope=("执行" if leg in rule.CORE_LEGS else
                   "观察" if leg in rule.WATCH_LEGS else "诊断"),
            vol=("指数量能" if leg in vdata.IDX_MAP else "ETF 自身量"),
            asof=str(r["end"].date()),
        ))

    data_date = max(r["end"] for r in results.values() if r["end"] is not None)
    # 逐腿数据日 + 该 bar 在北京时间几点收盘。七腿跨三个市场（A股 15:05 / 港股 16:05 /
    # 美股 bar 日期是美东交易日、收盘在北京次日 05:05），只写一个日期会被读成「都同一天」。
    clock = vdata._idxcache.clock
    dparts = []
    for _leg in rule.LEG_ORDER:
        _r = results.get(_leg)
        if not _r or _r["end"] is None:
            continue
        _code = vdata.IDX_MAP[_leg][1] if _leg in vdata.IDX_MAP else rule.LEGS[_leg][0]
        _t = clock.bar_close_at(_code, _r["end"].date())
        _tag = " 美东" if clock.market_of(_code) == "US" else ""
        dparts.append(f"{rule.NAMES[_leg]} {_r['end'].date():%m-%d}{_tag}"
                      f"（北京 {_t:%m-%d %H:%M} 起）")
    todo = [x for x in rows if x["scope"] == "执行" and abs(x.get("act") or 0) > 1e-9]
    pending_note = [x for x in rows if x["scope"] == "执行" and abs(x.get("act") or 0) <= 1e-9]

    L = [
        f"# V12 · 八态趋势 · 每日操作（数据日 {data_date.date()}）",
        "",
        "> 规则：`data/reference/_octo_trend_spec.md` **v1.2**（仓库内维护）—— §2 六步判定链 `engine.py::classify`，"
        "§3 许可数值 `rule.py::CAP_SPEC`。八态：急涨/慢涨/弱回调/强回调 ｜ 急跌/慢跌/弱反弹/强反弹；"
        "v1.2 = 2026-12-09 把 `慢跌 0%` 写进规格表。",
        "> 口径：**真实指数收盘 + 同源指数量能**（黄金用场内 `518880`；宽基 ETF 自身量是做市噪声，"
        "会把弱回调/强回调的符号做反）。**T 日收盘出信号，T+1 收盘前执行**。",
        f"> **三层口径（2026-12-10，`rule.py` §三）**：① **信号** = `min(八态许可, 波动层系数)`；"
        f"② **整形后目标** = 信号过「{rule.EXEC_STEP:.0%} 幅度阈值」"
        + (f" + 「{rule.EXEC_CONFIRM} 日双向确认」" if int(rule.EXEC_CONFIRM or 0) > 0 else
           "（2 日确认已于 2026-12-10 关闭，降频改在八态转换层做）")
        + "（`engine.shape_target`）；"
        f"③ **场外可执行** = 整形后目标再过 {rule.MIN_HOLD_DAYS} 个自然日锁仓"
        f"（`engine.exec_gate`，不满期份额不卖、FIFO 顺延；正常路径零赎回费，"
        f"破锁才收 {rule.REDEEM_FEE_7D:.1%}）。"
        "**下表「实际仓位」= ②，「场外可执行」= ③，① 只留在「信号仓位」列作对照；"
        "③ 高于 ② 就是今天还有卖单被锁住、满 7 天后一次补减。**"
        "唯一费用口径 = 场外（申购免费、满 7 天赎回免费、无佣金滑点）；信号口径（单边 5bp）"
        "不再单独报，回测 §1 也只有这一套数字。",
        f"> 许可映射（生效基线 = 规格 v1.2 原表，含 `慢跌` 0）："
        f"{' · '.join(f'{k} {v:.0%}' for k, v in rule.CAP.items())}"
        f" · 升格确认 {rule.UP_CONFIRM} 日（降格立即）。",
        ("**生效口径**（`rule.OPT=True`，逐腿）："
         + "；".join(f"{rule.NAMES[l]} {rule.cap_version(l)}" for l in rule.LEGS)
         + "。依据 `research/opt_ashare/`、`strategies/vol_legs/research/v12v13_compare/` "
           "与 `research/cap_opt_search/`；写「规格 v1.2 CAP」的腿没有 v12.1 覆盖，"
           "`rule.OPT=False` 一键回基线。")
        if rule.OPT else "生效口径 = 基线 CAP（`rule.OPT=False`）。",
        ("**波动层（2026-12-16 叠加最新 v10，`rule.VOL_LAYER`）**："
         + " · ".join(f"{rule.NAMES[l]} {rule.vol_layer_txt(l)}"
                      for l in rule.LEGS if rule.vol_layer_of(l))
         + ("" if all(rule.vol_layer_of(l) for l in rule.LEGS) else
            "；" + " · ".join(rule.NAMES[l] for l in rule.LEGS if not rule.vol_layer_of(l)) + " 不加")
         + "。**信号仓位 = min(八态许可, 波动层系数)**，系数 ≤ 1 只压上限；"
         "下表「系数」列是今天生效的那个数，判断「该不该减」看的是**整形后的实际仓位**。"
         "逐腿两档取 `v10_vol_layer.TV_BY_LEG`（§11 双路径扫描），全腿统一 10pp/5日死区。"
         if rule.OPT and rule.vol_layer_on() else
         ("波动层：未启用（`VOL_LAYER_ON=False`）。" if rule.OPT else "波动层：未启用（`rule.OPT=False`）。")),
        f"> 执行范围：**{' + '.join(rule.NAMES[l] for l in rule.CORE_LEGS)}**"
        "（`rule.CORE_LEGS`，2026-11-18 由「只做沪深300」扩到七腿；"
        "`z_th`/`rvol` 仍是规格在沪深300 上的标定值，额度按回测 §1c 的 Δ夏普排）。",
        "",
        f"> **数据日（逐腿，末根都是已收盘的 bar）**：{' · '.join(dparts)}。"
        "括号里的北京时间 = 该 bar 在数据层**被视为已收盘**的起点（各市场收盘 + 5 分钟缓冲，"
        "判据 `data/tools/_market_clock.py`）。",
        "> **美股两腿的日期是「美东交易日」**，不是北京日期：`11-23` 这根就是**北京时间 11-24 凌晨**"
        "（美东 16:00 收盘）的那一根 —— 也就是「昨夜美股」，不是「前天的数据」。"
        "同理 A股/港股腿的 `11-23` 是它们各自的 11-23 收盘。",
        "> **14:35 跑时 A股/港股是 T-1 收盘**（当日 bar 还没收盘，数据层不写也不读未收盘的 bar），"
        "美股是今天凌晨收盘 —— 这不是「数据没刷新」，是设计口径。"
        "**T 日收盘出信号、T+1 收盘前执行**，所以今天下单用的就是上表这些 bar。",
        "",
        "## 1. 今日动作（执行范围）",
        "",
    ]
    if todo:
        L += ["| 腿 | 代码 | 状态（昨日 → 今日） | 信号仓位 | 整形后目标（昨日 → 今日） "
              "| 场外可执行 | 幅度 | 依据 |",
              "|---|---|---|---:|---:|---:|---:|---|"]
        for x in todo:
            why = (f"`{x['state']}` 许可 {rule.cap_of(x['state'], leg=x['leg']):.0%}"
                   + (f" · 波动层 {x['vol_coef']:.0%}" if x.get("vol_coef") is not None else "")
                   + f"；z20 {fmt(x['z20'], 2)} · rvol {fmt(x['rvol'], 2)} · "
                     f"距MA20 {fmt(x['vs_ma20'], 1)}%")
            ex = f"{x.get('pos_exec', x['pos']):.0%}"
            if (x.get("stuck") or 0) > 1e-9:
                ex += f"（锁 {x['stuck'] * 100:.0f}pp）"
            L.append(f"| {x['name']} | `{x['code']}` | {x['cap_prev_state']} → **{x['state']}** | "
                     f"{x['pos_sig']:.0%} | {x['pos_prev']:.0%} → **{x['pos']:.0%}** | {ex} | "
                     f"{x['act'] * 100:+.0f}pp | {why} |")
    else:
        wait = [x for x in rows if x["scope"] == "执行" and x.get("waiting")]
        x = pending_note[0] if pending_note else None
        if wait:
            L.append(f"**信号已变、但幅度不足最小执行档（<{rule.EXEC_STEP:.0%}），今日不动**"
                     f"（继续持有；信号与目标的差 ≥ {rule.EXEC_STEP:.0%} 时才一次性切换）："
                     + "；".join(f"{v['name']} 信号 {v['pos_sig']:.0%} / 目标 {v['pos']:.0%}"
                                 f"（差 {v['act_sig'] * 100:+.0f}pp）" for v in wait) + "。")
        elif x:
            L.append(f"**无许可变化 —— 维持昨日的 {x['pos']:.0%}**"
                     f"（{x['state']}，z20 {fmt(x['z20'], 2)} · rvol {fmt(x['rvol'], 2)}）。")
        else:
            L.append("执行范围今日无信号。")

    L += ["", "## 2. 全腿八态", "",
          "| 腿 | 范围 | 执行标的 | 状态 | regime | z20 | rvol | 距MA20 | 许可 | 系数 "
          "| 信号仓位 | 整形后目标 | 场外可执行 | 昨日目标 | 今日动作 | 量能口径 |",
          "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for x in rows:
        act_txt = (f"{x['act'] * 100:+.0f}pp" if abs(x.get("act") or 0) > 1e-9
                   else ("持有" if (x.get("pos") or 0) > 1e-9 else "空仓"))
        coef = x.get("vol_coef")
        ex = f"{x.get('pos_exec', 0):.0%}"
        if (x.get("stuck") or 0) > 1e-9:
            ex += f"（锁 {x['stuck'] * 100:.0f}pp）"
        L.append(f"| {x['name']} | {x['scope']} | `{x['code']}` | {x['state']} | {x['regime']} | "
                 f"{fmt(x.get('z20'), 2)} | {fmt(x.get('rvol'), 2)} | "
                 f"{fmt(x.get('vs_ma20'), 1)}% | {rule.cap_of(x['state'], leg=x['leg']):.0%} | "
                 f"{'—' if coef is None else f'{coef:.0%}'} | {x.get('pos_sig', 0):.0%} | "
                 f"{x.get('pos', 0):.0%} | "
                 f"{ex} | {x.get('pos_prev', 0):.0%} | {act_txt} | {x.get('vol', '—')} |")

    # 标定腿最近的状态切换流水（固定沪深300，与执行范围解耦）
    core = rule.CALIB_LEG
    rc = results.get(core)
    L += ["", f"## 3. 标定腿（{rule.NAMES[core]}）的状态流水（最近 8 次切换）", ""]
    if rc is not None and rc["start"] is not None:
        st = rc["cx"]["state"].loc[rc["start"]:]
        chg = st[st != st.shift(1)].dropna()
        items = "；".join(f"{t.date()} {s}（许可 {rule.cap_of(s, leg=core):.0%}）"
                          for t, s in list(chg.items())[-8:])
        L.append(f"- **{rule.NAMES[core]}**：{items}")
        L.append(f"- 最近 20 个交易日的态：{' → '.join(str(s) for s in st.tail(20).tolist())}")
    else:
        L.append("—")

    L += [
        "",
        "## 4. 读法与边界",
        "",
        "- **「许可」是上限语义**：今天读到的许可 = 明天起可以持有的最大带内比例，"
        "不是「明天必须买到这个数」。低于当前持仓就该减，高于当前持仓只是**解锁**加仓资格。",
        *[f"- **参数变更 {d}**：{t}" for d, t in rule.CHANGELOG],
        "- **八态不是涨跌预测**：`慢跌` 压到 0%（2026-11-19 由 20% 下调，2026-12-09 回写规格 v1.2）的依据是"
        "规格 §3 的长样本 fwd20（−1.00%）与胜率（45%），`急跌` 反而留 50% 的依据是同一张表的"
        "+0.89%（急跌会反抽）。这条不对称是规格的核心结论 —— **不是「跌了就清仓」**："
        "清仓只针对钝刀割肉的慢跌，急跌仍留半仓。",
        "- **七腿都执行，但额度不该等权**：价格/量能已是同源真实指数，`z_th`/`rvol` 仍是"
        "规格在沪深300 上的标定值（规格 §7.4 建议在美股重标；两折样本外无一腿能稳定赢过原值）。"
        "哪条腿值得多给额度看回测 §1c 的 Δ夏普排序 —— 恒生科技是唯一拖累组合的一条。",
        "- **「许可」/「信号仓位」/「实际仓位」是三件事**：许可 = 八态上限；信号仓位 = "
        "`min(许可, 波动层系数)`（系数由 `vol20` 与 ER 状态决定，A股两腿/恒科带 10pp/5日 死区、"
        "美股两腿无死区、黄金/科创50 是固定 TV + 死区）；**实际仓位 = 信号再过整形层**。"
        "所以「许可 100%、信号 60%、实际 50%」是正常的 —— 买卖看「实际仓位」，"
        "看「系数」理解波动层、看「信号仓位」理解整形层压了多少。**两层都只压不加**。",
        "- **黄金的量能是 ETF 自身量**：现货黄金没有成交量，`rvol` 只能用 `518880` 的量代理，"
        "所以黄金腿的强弱回调判定比其它六腿弱一档。",
        f"- **执行层目标整形（2026-12-10 起进日报）**：信号进锁仓前先过 "
        f"{rule.EXEC_STEP:.0%} 幅度阈值（`engine.shape_target`，参数 `rule.EXEC_STEP`）。"
        "**2 日确认（`EXEC_CONFIRM`）已于 2026-12-10 关闭（=0）** —— 降频改在八态转换层做"
        "（`UP_CONFIRM` / `VOTE_CONFIRM` / 波动层死区），执行层不再额外滞后。"
        "所以仍会出现「信号变了但实际仓位没动」：那是差幅 < 10pp，不够最小执行档，不是数据没刷新。",
        f"- **场外执行锁仓**：`rule.MIN_HOLD_DAYS={rule.MIN_HOLD_DAYS}` —— "
        f"不满 {rule.MIN_HOLD_DAYS} 个自然日的份额不能卖（赎回费 {rule.REDEEM_FEE_7D:.1%}），"
        "减仓只卖满期批次（FIFO），没卖掉的部分顺延。「场外可执行」低于「实际仓位」就是在锁仓，"
        "差额会在满 7 天后一次性补减；加仓不受限。依据 `research/fee7_gate/_fee7_gate.md`"
        "（七腿前后分段 + 3 年滚动：相对「现状 + 1.5%」年化与回撤双改善，13~19/19 胜）。",
    ]
    if notes:
        L += ["", "> 数据：" + " · ".join(notes)]

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))

    payload = dict(
        # `as_of` = **数据日**（各腿末根的最大日期），不是运行日：14:35 跑时它是 T-1。
        as_of=str(data_date.date()),
        data_dates={l: str(r["end"].date()) for l, r in results.items() if r["end"] is not None},
        variant="v12_octo_trend",
        core=rule.CORE_LEGS,
        cap_opt={l: rule.cap_map(l) for l in rule.LEGS} if rule.OPT else None,
        cap_spec=rule.CAP_SPEC,
        cap_base=rule.CAP,
        cap_version={l: rule.cap_version(l) for l in rule.LEGS},
        changelog=[dict(date=d, note=t) for d, t in rule.CHANGELOG],
        vol_layer_on=bool(rule.vol_layer_on()),
        vol_layer={l: rule.vol_layer_of(l) for l in rule.LEGS if rule.vol_layer_of(l)},
        vol_layer_txt={l: rule.vol_layer_txt(l) for l in rule.LEGS},
        up_confirm=rule.UP_CONFIRM,
        vol_mode=rule.VOL_MODE,
        # 口径分层：信号口径见 data.py::frame，执行口径见 rule §三 + engine.exec_gate
        signal_source=rule.SIGNAL_SOURCE,
        exec_venue=rule.EXEC_VENUE,
        min_hold_days=rule.MIN_HOLD_DAYS,
        redeem_fee_7d=rule.REDEEM_FEE_7D,
        # 2026-12-10：`pos` 的语义改为「整形后目标」；信号仓位在 `pos_sig`
        pos_basis=_SHAPED_TAG,
        exec_confirm=rule.EXEC_CONFIRM,
        exec_step=rule.EXEC_STEP,
        legs=[{k: (str(v) if isinstance(v, (np.str_,)) else
                   (bool(v) if isinstance(v, (bool, np.bool_)) else
                    (None if isinstance(v, float) and not np.isfinite(v) else v)))
               for k, v in x.items()} for x in rows],
        notes=notes,
    )
    with io.open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, ensure_ascii=False, indent=1))

    print("操作表:", OUT_MD)
    print(f"  数据日 {data_date.date()}（T 日收盘出信号、T+1 收盘前执行）")
    print("  逐腿：" + " · ".join(dparts))
    for x in rows:
        act_txt = (f"{x['act'] * 100:+.0f}pp" if abs(x.get("act") or 0) > 1e-9 else "—")
        ex_txt = (f" 可执行 {x['pos_exec']:.0%}" if (x.get("stuck") or 0) > 1e-9 else "")
        wait_txt = "  (信号已动/未过整形)" if x.get("waiting") else ""
        print(f"  {x['name']:8s} {x['state']:4s} regime {x.get('regime', '—'):2s} "
              f"信号 {x.get('pos_sig', 0):4.0%}→实际 {x.get('pos', 0):4.0%} "
              f"动作 {act_txt:>6s}{ex_txt}{wait_txt}"
              f"{'  ← 执行' if x['scope'] == '执行' else ''}")


if __name__ == "__main__":
    main()
