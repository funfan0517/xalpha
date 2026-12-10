# -*- coding: utf-8 -*-
"""V12 · 八态趋势 · 七腿回测。

产出（本目录 `backtest/`）：
- `_v12_octo_trend_bt.md`   逐腿 + 组合 + 八态后验 + 当前状态
- `_v12_octo_trend_bt.jsonl` 逐腿一行，便于 `strategies/_merge_verify.py` 比对

回测做三件事，缺一不可：
1. **逐腿净值**：八态 → 许可上限 → 仓位，与同窗口恒持对照；
2. **口径验伪**（规格 §3 的复现）：把八态的后验 fwd20 / 胜率 / 四组配对分离度在本仓库数据上
   重算。数字不必逐位等于规格（标的是 ETF 前复权、样本更短），但**符号与排序必须一致** ——
   这是我们判断"移植没写错"的唯一硬证据；
3. **当前状态**：最新一根 bar 的态、regime、z20、rvol、许可，直接对接每日操作。

**主口径 = 场外执行口径（2026-12-10，用户指定）**：`EXEC_STEP` 目标整形（10pp 幅度 latch；
`EXEC_CONFIRM` 同日关闭为 0）+ `lock7` 锁仓 + 1.5% 惩罚赎回费（`engine.run_offshore`）。
信号口径（`engine.run`，单边 5bp、无锁仓）保留为对照列 —— 两种费率口径都算得出来，
但对外结论一律读执行口径。

用法：`python strategies/vol_legs/v12_octo_trend/backtest.py`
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

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import rule          # noqa: E402
import data as vdata  # noqa: E402
import engine        # noqa: E402

_PX_DESC = "**真实指数**收盘 + 同源指数量能（黄金无指数 → `518880` 实物 ETF）"

OUT_DIR = os.path.join(_HERE, "backtest")
OUT_MD = os.path.join(OUT_DIR, "_v12_octo_trend_bt.md")
OUT_JSONL = os.path.join(OUT_DIR, "_v12_octo_trend_bt.jsonl")


def pct(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x * 100:+.{nd}f}%"


def bh(leg, start):
    """同窗口恒持（买入持有）。"""
    px = vdata.frame(leg)["close"].loc[start:]
    return engine.perf(px / px.iloc[0])


def exec_txt():
    """整形层口径的短标签（`EXEC_CONFIRM` 可被 `rule` 关成 0，标签要跟着变）。"""
    parts = []
    if rule.EXEC_CONFIRM and int(rule.EXEC_CONFIRM) > 0:
        parts.append(f"c{int(rule.EXEC_CONFIRM)}")
    parts.append(f"s{rule.EXEC_STEP * 100:.0f}")
    return "+".join(parts) + "+lock7"


def combo(navs, equal_vol=False):
    """组合：等权 / 等波动（滚动 60 日波动倒数，`shift(1)` 无前视）。"""
    rets = {k: v.pct_change() for k, v in navs.items() if v is not None}
    if not rets:
        return None
    R = pd.DataFrame(rets)
    if equal_vol:
        V = R.rolling(60, min_periods=20).std()
        inv = 1.0 / V.replace(0.0, np.nan)
        wgt = inv.div(inv.sum(axis=1), axis=0).shift(1)
        port = (R * wgt).sum(axis=1, min_count=1).fillna(0.0)
    else:
        port = R.mean(axis=1, skipna=True).fillna(0.0)
    return (1.0 + port).cumprod()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    legs = vdata.available()
    dfs = {leg: vdata.frame(leg) for leg in legs}

    results, rows, cur = {}, [], []
    navs_ex, navs_sig = {}, {}
    for leg in legs:
        r = engine.backtest_leg(leg, df=dfs[leg])
        rs = engine.backtest_leg(leg, df=dfs[leg], opt=False)   # 规格口径（对照）
        results[leg] = r
        scope = ("执行" if leg in rule.CORE_LEGS else
                 "观察" if leg in rule.WATCH_LEGS else "诊断")
        if r["perf"] is None:
            rows.append(dict(leg=leg, name=r["name"], bars=len(dfs[leg]), scope=scope,
                             start=None, end=str(dfs[leg].index[-1].date()),
                             ann=None, mdd=None, sharpe=None, expo=None, acts=0,
                             bh_ann=None, note=f"预热不足（需 {rule.WARMUP} 根）"))
            continue
        b = bh(leg, r["start"])
        # ---- 主口径 = 场外执行口径：c2+s10 整形 -> lock7 锁仓 -> 1.5% 惩罚费
        w_s, w_x = engine.plan(r["w"], dfs[leg]["close"])
        nav_ex = engine.run_offshore(dfs[leg], w_s, shape=False).loc[r["start"]:]
        pf_ex = engine.perf(nav_ex)
        pf_sig = r["perf"]
        # 规格口径（`OPT=False`）也过同一执行层，才能与主口径逐腿对比
        w_ss, _ = engine.plan(rs["w"], dfs[leg]["close"])
        pf_sx = engine.perf(engine.run_offshore(dfs[leg], w_ss, shape=False).loc[r["start"]:])
        navs_ex[leg], navs_sig[leg] = nav_ex, r["nav"]
        rows.append(dict(leg=leg, name=r["name"], bars=r["bars"], scope=scope,
                         start=str(r["start"].date()), end=str(r["end"].date()),
                         # ---- 信号口径（`engine.run`，单边 5bp、无锁仓）：
                         #      `ann/mdd/sharpe/expo/acts` 保持这个语义，因为
                         #      `research/best_by_leg` 要拿它跟其它变种同尺排名。
                         ann=pf_sig["ann"], mdd=pf_sig["mdd"], sharpe=pf_sig["sharpe"],
                         expo=r["expo"], acts=len(r["acts"]),
                         # ---- 场外执行口径（主口径）：c2+s10 整形 + lock7 + 1.5% 破锁费
                         ann_exec=pf_ex["ann"], mdd_exec=pf_ex["mdd"],
                         sharpe_exec=pf_ex["sharpe"],
                         expo_exec=float(w_x.loc[r["start"]:].mean()),
                         acts_exec=len(engine.actions(w_x.loc[r["start"]:])),
                         # ---- 规格口径（OPT=False）：信号 / 执行各一套，供 §1b 对照
                         ann_spec=rs["perf"]["ann"], mdd_spec=rs["perf"]["mdd"],
                         sharpe_spec=rs["perf"]["sharpe"],
                         ann_spec_exec=pf_sx["ann"], mdd_spec_exec=pf_sx["mdd"],
                         sharpe_spec_exec=pf_sx["sharpe"],
                         bh_ann=b["ann"], bh_mdd=b["mdd"], bh_sharpe=b["sharpe"],
                         cap=r["cap_txt"],
                         basis="exec_" + exec_txt().replace("+", "_"), note=""))
        last = r["cx"].iloc[-1]
        cur.append(dict(leg=leg, name=r["name"], state=last["state"],
                        regime=last["regime"], z20=float(last["z20"]),
                        rvol=float(last["rvol"]),
                        cap=rule.cap_of(str(last["state"]), leg=leg),
                        coef=(float(r["w_vol"].iloc[-1]) if r.get("w_vol") is not None else None),
                        w_sig=float(r["w"].iloc[-1]), w_shaped=float(w_s.iloc[-1]),
                        w_exec=float(w_x.iloc[-1]),
                        expo=float(w_x.loc[r["start"]:].mean()),
                        end=str(r["end"].date())))

    L = [
        "# V12 · 八态趋势（急涨/慢涨/弱回调/强回调 ｜ 急跌/慢跌/弱反弹/强反弹）",
        "",
        "> 规则：`data/_octo_trend_spec.md` **v1.2**（本仓库唯一现行规格）。"
        "§3 许可数值见 `rule.py::CAP_SPEC`，"
        "六步判定链见 `engine.py::classify`（参考实现快照 `research/probe_spec_port/_ref/`）。",
        f"> 口径：{_PX_DESC} —— 八态里的回调/反弹强度"
        f"**必须用量能**，净值没有量，这是家族里唯一硬依赖成交量的变种。"
        + "六条指数腿都用**同源指数量能**（A股三腿共享 `SH000300`；ETF 自身量是噪声，"
          "分离度符号会反）；黄金无非指数可用，退回 `518880` 自身量。"
        + f"T 日收盘判态、T+1 起承担仓位 · 空仓计货基 {rule.CASH_ANNUAL:.2%} · "
        f"摩擦单边 {rule.FEE_SIDE * 1e4:.1f}bp · 预热 {rule.WARMUP} 根。",
        "> **口径分层（2026-12-10，`rule.py` §三）**：本报告**主口径 = 场外执行口径** —— "
        f"信号先过目标整形（{rule.EXEC_STEP:.0%} 幅度阈值 latch"
        + (f" + {rule.EXEC_CONFIRM} 日确认" if int(rule.EXEC_CONFIRM or 0) > 0 else
           "；2 日确认已于 2026-12-10 关闭，降频改在态层做")
        + "，`engine.shape_target`），再过 "
        f"{rule.MIN_HOLD_DAYS} 个自然日锁仓（`engine.exec_gate`，FIFO 顺延），破锁部分收 "
        f"{rule.REDEEM_FEE_7D:.1%} 惩罚费，另加单边 {rule.FEE_SIDE * 1e4:.1f}bp。"
        "右端「信号口径」列保留 `engine.run`（单边 5bp、无锁仓、无整形）作对照 —— "
        "**两种费率口径都保留**，但选腿/定额度只读执行口径。"
        "整层只改目标与成交，不改八态/许可/波动层。两折证据 "
        "`research/fee7_gate/_fee7_twoway.md`（历史 `lock7_c2_s10`：A股 3/3、七腿 5/7）；"
        "原 3 年滚动验证见 `_fee7_gate.md`。",
        "> 许可映射（**生效基线 = 规格 v1.2 原表**）："
        + " · ".join(f"{k} {v:.0%}" for k, v in rule.CAP.items())
        + f" · 升格确认 {rule.UP_CONFIRM} 日（降格立即）。"
        "规格原值见 §3 的「许可·规格」列（`rule.CAP_SPEC`），两表逐格一致"
        "（`慢跌` 曾于 2026-11-19 由 20% 下调到 0，2026-12-09 回写规格 v1.2）。"
        + (f"\n> **生效口径 = v12.1**（`rule.OPT={rule.OPT}`）："
           + "；".join(f"{rule.NAMES[l]} {rule.cap_version(l)}"
                      for l in rule.LEGS if rule.cap_version(l).startswith("v12.1"))
           + "。§1b 给两版对照，`rule.OPT=False` 可一键回到基线口径。"
           if rule.OPT else "\n> **生效口径 = 规格 CAP**（`rule.OPT=False`）。"),
        ("> **波动层（2026-11-20 按腿，`rule.VOL_LAYER`）**："
         + " · ".join(f"{rule.NAMES[l]} {rule.vol_layer_txt(l)}"
                      for l in rule.LEGS if rule.vol_layer_of(l))
         + ("" if all(rule.vol_layer_of(l) for l in rule.LEGS) else
            "；" + " · ".join(rule.NAMES[l] for l in rule.LEGS if not rule.vol_layer_of(l)) + " 不加")
         + "。形态恒为 `min(八态许可, 波动层系数)`，**只压上限**；死区只作用于系数本身"
         "（作用在合并后的仓位上会把「降格立即生效」也拖慢，实测更差）。"
         "美股两腿走 C5（ER20/10，**无死区**）。证据 `research/er_vol_layer/_er_vol_layer.md`。"
         if rule.OPT else "> 波动层：未启用（`rule.OPT=False`）。"),
        "",
        f"## 1. 逐腿（**场外执行口径** = {exec_txt()}；右端「信号口径」作对照）",
        "",
        f"> 执行范围 = **{' / '.join(rule.NAMES[l] for l in rule.CORE_LEGS)}**"
        "（`rule.CORE_LEGS`；2026-11-18 由「只做沪深300」扩到全七腿）。"
        "「Δ夏普」= 执行口径夏普 − 同窗口恒持夏普 —— **Δ夏普为正**才说明择时改善风险调整后收益。"
        "「调仓 信号→执行」分别是 `engine.actions(w)` 与「整形 + 锁仓」后的实际成交次数。",
        "",
        "| 腿 | 范围 | 样本 | 年化 | 最大回撤 | 夏普 | Δ夏普 | 平均仓位 | 调仓 信号→执行 "
        "| 恒持年化 | 恒持回撤 | 信号口径（年化 / 回撤 / 夏普） |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        if r["ann"] is None:
            L.append(f"| {r['name']} | {r['scope']} | {r['bars']} 根 | — | — | — | — | — | — "
                     "| — | — | — | " + f"{r['note']} |")
            continue
        dsh = r["sharpe_exec"] - r["bh_sharpe"]
        L.append(f"| {r['name']} | {r['scope']} | {r['start']} ~ {r['end']}（{r['bars']} 根） | "
                 f"{pct(r['ann_exec'])} | {pct(r['mdd_exec'])} | {r['sharpe_exec']:.2f} | {dsh:+.2f} | "
                 f"{r['expo_exec']:.0%} | {r['acts']}→{r['acts_exec']} | "
                 f"{pct(r['bh_ann'])} | {pct(r['bh_mdd'])} | "
                 f"{pct(r['ann'])} / {pct(r['mdd'])} / {r['sharpe']:.2f} |")

    L += ["", "> **读法**（2026-12-10 改）：左侧年化/回撤/夏普/Δ夏普/平均仓位/调仓全部是 "
              f"**{exec_txt()} 执行口径**（`engine.plan` + `engine.run_offshore`）；右端「信号口径」"
              "是 `engine.run`（单边 5bp、无锁仓、无整形）。两者收益/时滞/货基/单边 5bp 完全同口径，"
              "差别只有「目标整形 + 7 日锁仓 + 1.5% 破锁费」——**这不是信号变差，是可成交口径**。"
              "恒持列不计惩罚费（0 换手从不触发），所以 Δ夏普 略偏保守（执行口径多付了执行代价）。"
              "两折验证与逐腿数字见 `research/fee7_gate/_fee7_twoway.md`。"]

    # ---------------- v12.1 vs 规格口径
    if rule.OPT:
        L += ["", "## 1b. v12.1（含按腿波动层）vs 基线口径（同一窗口/同一成本）", "",
              "来源：`research/opt_ashare/_opt_ashare.md`（次日/5 日期望重标）→ "
              "`strategies/vol_legs/research/v12v13_compare/_v12v13_compare.md`（20.7 年指数样本裁决）"
              "→ `research/er_vol_layer/_er_vol_layer.md`（波动层按腿配置，2026-11-19）。"
              "「基线」= `rule.cap_map` 的 `OPT=False` 版（`CAP` = 规格 v1.2 原表，含 `慢跌` 0%，**无波动层**）。"
              f"**两栏都走 {exec_txt()} 执行口径**，差异只来自许可表与波动层。",
              "",
              "| 腿 | 基线年化 | 基线回撤 | 基线夏普 | 现行年化 | 现行回撤 | 现行夏普 | Δ夏普 | 波动层 | 生效许可 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for r in rows:
            if r["ann"] is None:
                continue
            L.append(f"| {r['name']} | {pct(r['ann_spec_exec'])} | {pct(r['mdd_spec_exec'])} | "
                     f"{r['sharpe_spec_exec']:.2f} | {pct(r['ann_exec'])} | {pct(r['mdd_exec'])} | "
                     f"{r['sharpe_exec']:.2f} | {r['sharpe_exec'] - r['sharpe_spec_exec']:+.2f} | "
                     f"{rule.vol_layer_txt(r['leg'])} | {r.get('cap', '—')} |")

    # ---------------- 七腿增量排序（八态层到底改善了谁）
    ok = [r for r in rows if r["ann"] is not None]
    if len(ok) > 1:
        rank = sorted(ok, key=lambda x: x["sharpe_exec"] - x["bh_sharpe"], reverse=True)
        L += ["", "## 1c. 七腿增量排序（八态层到底改善了谁）", "",
              "按 **Δ夏普（vs 同窗口恒持）** 排序 —— 这才是「八态这一层值不值」的尺子；"
              "只看年化会被「平均许可只有 4~8 成、空仓拿货基」带偏。", "",
              "| 名次 | 腿 | Δ夏普 | Δ年化 | 最大回撤（八态 vs 恒持） | 平均仓位 | 结论 |",
              "|---:|---|---:|---:|---:|---:|---|"]
        for i, r in enumerate(rank, 1):
            dsh = r["sharpe_exec"] - r["bh_sharpe"]
            dan = (r["ann_exec"] - r["bh_ann"]) * 100
            if dsh >= 0.10:
                verdict = "净增益（可以执行）"
            elif dsh >= 0:
                verdict = "微正（≈噪声，权重给小）"
            else:
                verdict = "负贡献（只该做参照）"
            L.append(f"| {i} | {r['name']} | {dsh:+.2f} | {dan:+.2f}pp | "
                     f"{pct(r['mdd_exec'])} vs {pct(r['bh_mdd'])} | {r['expo_exec']:.0%} | {verdict} |")
        best, worst = rank[0], rank[-1]
        L += ["",
              f"> 最强 **{best['name']}**（Δ夏普 {best['sharpe_exec'] - best['bh_sharpe']:+.2f}）· "
              f"最弱 **{worst['name']}**（{worst['sharpe_exec'] - worst['bh_sharpe']:+.2f}）。"
              "**执行范围扩到七腿不等于七腿等权**：这张表是额度分配的依据，"
              "排末位的腿可以留小仓位（或不参与配权），但信号照算 —— 删了就没法复查「为什么不用它」。",
              "> 与家族里其它变种的**横向名次**见 "
              "`strategies/vol_legs/research/best_by_leg/_best_by_leg.md`"
              "（v12 自 2026-11-18 起作为七腿候选参与排名）。"]

    # ---------------- 组合层
    L += ["", "## 2. 组合层（七腿等权 / 等波动，**执行口径**）", "",
          "> A500 已换真实指数（`SH000510`，2005 起），样本不再是过去的 1 年，故**进组合**；"
          "但它与沪深300 成分重叠约八成、结论高度相关，等权配权等于给 A股宽基加了近两倍权重。"
          f"组合层同样用 **{exec_txt()}** 的逐腿净值（先整形再锁仓），下面附信号口径作对照。", ""]
    bhs = {}
    for l in navs_ex:
        px = dfs[l]["close"].loc[results[l]["start"]:]
        bhs[l] = px / px.iloc[0]
    for ev, lbl in ((False, "等权"), (True, "等波动")):
        n1 = combo(navs_ex, ev)
        n0 = combo(navs_sig, ev)
        n2 = combo(bhs, ev)
        if n1 is None:
            continue
        p1, p0, p2 = engine.perf(n1), engine.perf(n0), engine.perf(n2)
        L.append(f"- **八态 · {lbl}（执行口径）**：累计 {pct(p1['cum'], 1)} · 年化 {pct(p1['ann'])} · "
                 f"最大回撤 {pct(p1['mdd'])} · 夏普 {p1['sharpe']:.2f} · 样本 {p1['days']} 根")
        L.append(f"  - 信号口径（5bp、无锁仓）对照：年化 {pct(p0['ann'])} · "
                 f"最大回撤 {pct(p0['mdd'])} · 夏普 {p0['sharpe']:.2f}")
        L.append(f"  - 恒持对照：累计 {pct(p2['cum'], 1)} · 年化 {pct(p2['ann'])} · "
                 f"最大回撤 {pct(p2['mdd'])} · 夏普 {p2['sharpe']:.2f}")

    # ---------------- 八态后验（口径验伪）
    core = rule.CALIB_LEG          # 规格的标定腿，与执行范围解耦
    rc = results.get(core)
    L += ["", f"## 3. 八态后验（本仓库口径 · {rule.NAMES[core]} 全样本）", "",
          "规格 §3 的两张表在这里重算一遍。**用途是验口径而不是炫技**：数字不必逐位等于规格"
          + "（标的是 `SH000300` 指数、样本 2005 起；规格标定用 2010-2026 / 2006-2026），"
          + "但**相对排序与符号必须一致** —— 不一致就是移植写错了。"
          "量能用的是 `SH000300` 指数成交量（用 ETF 自身量会让「弱回调 − 强回调」反号，"
          "见 `research/probe_volume/_probe_volume.md`）。",
          ""]
    if rc is not None and rc["nav"] is not None:
        ss = engine.state_stats(rc["df"]["close"].loc[rc["start"]:],
                               rc["cx"].loc[rc["start"]:])
        L += [f"有效 {ss['days']} 天 · 基准 fwd20 {pct(ss['base'])}", "",
              "| 状态 | 占比 | fwd20 | 胜率 | 许可·规格 | 许可·v12.1 |",
              "|---|---:|---:|---:|---:|---:|"]
        for x in ss["rows"]:
            L.append(f"| {x['state']} | {x['share']:.1%} | {pct(x['fwd'])} | "
                     f"{x['win']:.1%} | {rule.CAP_SPEC.get(x['state'], 0.0):.0%} | "
                     f"{rule.cap_of(x['state'], leg=core):.0%} |")
        L += ["", "**四组配对分离度**（fwd20 差 / 胜率差）：", "",
              "| 配对 | fwd20 差 | 胜率差 | 样本 |", "|---|---:|---:|---|"]
        for p in ss["pairs"]:
            L.append(f"| {p['a']} − {p['b']} | {p['dfwd'] * 100:+.2f}pp | "
                     f"{p['dwin'] * 100:+.1f}pp | {p['na']}/{p['nb']} |")
        sign = all(p["dfwd"] > 0 for p in ss["pairs"]) if ss["pairs"] else None
        L += ["", "> 规格四组配对（急涨−慢涨、弱回调−强回调、强反弹−弱反弹、急跌−慢跌）"
                  "在两个样本里**全部为正**。本表"
                  + ("**四组全部为正 → 移植成立**。" if sign else
                     "**有配对为负 → 与规格不一致，先查数据口径与预热量，别急着解释成「市场变了」**。")]

    L += ["", "**其余六腿的 fwd20（同一套规则铺到七腿，作对照；口径验伪仍只看标定腿）**：", "",
          "| 腿 | " + " | ".join(rule.STATE_ORDER) + " |",
          "|---|" + "---:|" * len(rule.STATE_ORDER)]
    for leg in legs:
        r = results[leg]
        if r["nav"] is None:
            continue
        ss = engine.state_stats(r["df"]["close"].loc[r["start"]:], r["cx"].loc[r["start"]:])
        by = {x["state"]: x["fwd"] for x in ss["rows"]}
        L.append(f"| {r['name']} | " + " | ".join(pct(by.get(s)) for s in rule.STATE_ORDER) + " |")

    L += ["", "## 4. 当前状态（最新一根 bar）", "",
          "> 「信号仓位」= `min(八态许可, 波动层系数)`；**「整形后目标」= 信号过 "
          f"{rule.EXEC_STEP:.0%} 幅度阈值"
          + (f" + {rule.EXEC_CONFIRM} 日双向确认" if int(rule.EXEC_CONFIRM or 0) > 0 else "")
          + "**（今天该持有的目标）；"
          "「场外可执行」= 再叠 7 自然日锁仓后的实际能减到的位置。",
          "",
          "| 腿 | 状态 | regime | z20 | rvol | 许可 | 波动系数 | 信号仓位 | 整形后目标 | 场外可执行 | 样本内平均仓位 | 截至 |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in cur:
        coef = "—" if c["coef"] is None else f"{c['coef']:.0%}"
        L.append(f"| {c['name']} | {c['state']} | {c['regime']} | {c['z20']:+.2f} | "
                 f"{c['rvol']:.2f} | {c['cap']:.0%} | {coef} | {c['w_sig']:.0%} | "
                 f"**{c['w_shaped']:.0%}** | {c['w_exec']:.0%} | {c['expo']:.0%} | {c['end']} |")

    L += [
        "",
        "## 5. 读法（十条，先看这里再看数字）",
        "",
        f"1. **执行范围 = 全七腿**（`rule.CORE_LEGS`，2026-11-18 由「只做沪深300」扩展）："
        "① 价格与量能都已是同源真实指数，代理口径问题消失；② 七腿逐腿研究"
        "（`research/opt_7legs/_opt_7legs.md`）显示八态层在 A股提夏普、美股压回撤、黄金/恒科中性。"
        "但 **`z_th` / `rvol` 仍是规格在沪深300 上的标定值**（规格 §7.4 建议在美股重标；"
        "两折样本外检验里七腿无一能稳定赢过原值）—— 所以这是「一套规则铺到七腿」，"
        "执行额度该按 §1c 的 Δ夏普排，而不是七腿等权。",
        f"2. **后验表（§3）只画标定腿 {rule.NAMES[core]}**（`rule.CALIB_LEG`）："
        "它是规格的验伪样本，换腿就失去与规格对账的意义。其余腿的 fwd20 在 §3 末尾做诊断。",
        "3. **八态是「状态判定」，不是择时信号**：它回答「现在是哪种趋势」，"
        "仓位映射是本仓库按规格后验统计加的一层。所以评价它的第一标准是"
        "**§3 的分离度是否还成立**，第二标准才是年化 —— 一个把 8 个态压成 2 个态的映射"
        "（比如只留 急涨满仓/其余半仓）几乎不会差多少，因为真正的 alpha 在「急 vs 慢」这一刀。",
        f"4. **年化跑输恒持是预期内的**：{rule.NAMES[core]} 样本内平均许可只有 "
        f"{results[core]['expo']:.0%}，空仓段拿的是货基 {rule.CASH_ANNUAL:.2%}。"
        "这条规则的卖点是**回撤与「慢跌不参与」**，不是年化。规格 §4② 的「急跌会反抽、"
        "慢跌继续跌」是本策略敢在急跌留半仓、慢跌给 0（2026-11-19 由 20% 下调，"
        "2026-12-09 回写规格 v1.2）的唯一依据。",
        "5. **口径不可与其它变种混算**：价格用真实指数、量能用同源指数量能，"
        "**不含分红再投、场内溢价与汇率**，与 v1/v2/v3/v5 的真实指数口径同属一类；"
        "黄金仍用 `518880` 实物 ETF（无指数）。",
        "6. **态层的抖动靠 `UP_CONFIRM` 兜，不靠参数微调**：急涨/慢涨的分界就是 z20 穿 1.2，"
        "这是规格的硬边界（1.0→1.2 分离度翻倍所以不能放宽）。要降换手只能加确认日，"
        "`research/_sweep.py` 扫 1/2/3/5 的代价写在那边。",
        "7. **§3 里有一格与规格不一致，而且故意没改**：本样本 `弱反弹` 的 fwd20 是正的"
        "（规格 −0.28%），映射仍按规格压到 20%。理由是不拿本样本的后验数据反推参数 —— "
        "真按本样本改就该给它 50%，那等于用后验统计调参，换台机器/换个窗口就翻回去。"
        "代价是这条腿少赚一点，收益是参数仍然只有**一个出处**（规格）。",
        "8. **v12.1 只改了两处，且每处都有样本外依据**：① 许可表 —— `强回调` 50%→20%（两腿都亏）、"
        "科创50 额外 `强反弹` 100% + `急跌` 20%；沪深300 **不加** `强反弹`（换到 2006-2026 指数样本"
        "含 2008 后它会带来 −41.1% 回撤，`research/v12v13_compare` §F）；② 波动层按腿"
        "（2026-11-19，`research/er_vol_layer`）。`rule.OPT=False` 一键回退规格口径。",
        "9. **波动层按腿的原因（别把它当「统一参数」）**：A股两腿与恒科上 ER 层打穿等比缩仓基准；"
        "科创50 的 ER 净贡献是 **−0.31**，它要的是死区不是 ER（原 σ覆盖 25% 已被替换）；"
        "黄金的波动是脉冲式的，死区让它错过降仓窗口，所以用**更低的固定 TV10** 而不是 ER；"
        "美股两腿的八态层已把平均许可压到 ~47%，再叠一层是二次压缩。",
        f"10. **主口径自 2026-12-10 起是场外执行口径**（`{exec_txt()}`，用户指定）："
        "报告所有结论列都按「今天实际能成交的仓位」算，信号口径只在右端与组合层附对照。"
        "jsonl 的 `ann/mdd/sharpe/acts/expo` **仍保留信号口径** —— 那是跨变种同尺比较的口径"
        "（`research/best_by_leg` 直接读它）；执行口径在 `ann_exec/mdd_exec/sharpe_exec/acts_exec/expo_exec`，"
        "规格基线（`OPT=False`）在 `*_spec` 与 `*_spec_exec`（信号 / 执行各一套）。",
        "",
        "> 机械规则输出，非投资建议。",
    ]

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("报告:", OUT_MD)
    print("明细:", OUT_JSONL)
    for r in rows:
        if r["ann"] is None:
            print(f"  {r['name']:8s} 跳过：{r['note']}")
            continue
        print(f"  {r['name']:8s} 执行口径 年化 {pct(r['ann_exec']):>8s} · 回撤 {pct(r['mdd_exec']):>8s} · "
              f"夏普 {r['sharpe_exec']:4.2f} · 平均仓位 {r['expo_exec']:.0%} · "
              f"调仓 {r['acts']}→{r['acts_exec']} · 恒持 {pct(r['bh_ann'])} · "
              f"信号口径 年化 {pct(r['ann'])}")


if __name__ == "__main__":
    main()
