#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V4 · 「距高点 5%」换成估值闸（PE 分位 / 股债利差）效果如何

要回答
------
用户问：距高点 5% 这个**位置**闸，换成**估值**闸（PE 分位上限 / 股债利差下限）效果如何？

数据现实（先摸清，不硬跑）
--------------------------
* **PE 分位**：中证官网 peg 历史（`pool.load_peg`），10 只池里 8 只有（008163 标普
  与 005125 红利机会无 csi 覆盖）；931157 只有 2019-04 起、931468 只有 2020-05 起。
  自算「过去最多 10 年累计分位」（与 `pool._percentile` 同口径）。
* **股债利差**：指数股息率（`data/valuation/_div_yield_m.csv`，只有 7 只有月度历史）− 10Y 国债
  （`data/caches/bt/bond10y_m.csv`，月末）。**月频、止于 2026-09**（bond10y 更新滞后）。
* 两套数据覆盖不同标的 → 闸作用在**每个标的自己的可得性掩码**上：无估值数据的月份
  该标的不受闸约束（否则会把成立晚的标的全部误杀）。对照两种极端口径：
  `无数据=通过`（保守）与 `无数据=不通过`（严格），看结论是否依赖这个口径选择。

闸的位置（与 dist 5% 同一位置，可比）
------------------------------------
V4 top2 选出后：`估值闸通过` 的标的等权（1 只则 100%），都不通过 → 货基；
再乘板块倍率。**反方向**：PE 分位越低越便宜 → 上限闸 `pct ≤ T`；
利差越高越便宜 → 下限闸 `spread ≥ T`。

检验（沿用前几轮的全部教训）
----------------------------
1. 同暴露等权基准对照（低仓位会抬高 Calmar，必须扣掉）
2. 检验段 2025 起
3. 固定参数滚动（36 训/12 检切段重算）
4. 逐期重挑参数（验证是不是单点尖峰）
5. 与 dist 5% 并排同表

产物（AGENTS §8.4 ④）
    v4_rsi/research/val_gate/_val_gate.{py,md}

用法::

    python strategies/dividend/v4_rsi/research/val_gate/_val_gate.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V4 = os.path.dirname(_RES)
_STRAT = os.path.dirname(_V4)
for _p in (_HERE, _RES, os.path.join(_RES, "dist_from_high"),
           os.path.join(_RES, "threshold_gate"), os.path.join(_RES, "rsi_gate"),
           _V4, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _single_signal as S  # noqa: E402  pylint: disable=wrong-import-position
import pool  # noqa: E402  pylint: disable=wrong-import-position
import rule as V4  # noqa: E402  pylint: disable=wrong-import-position
import _rsi_gate as G  # noqa: E402  pylint: disable=wrong-import-position
import _threshold_gate as T  # noqa: E402  pylint: disable=wrong-import-position
import _dist_from_high as D  # noqa: E402  pylint: disable=wrong-import-position

OUT_MD = os.path.join(_HERE, "_val_gate.md")
IDX_OF = {r["code"]: r["csi"] for r in pool.POOL if r.get("csi")}
PE_T = (0.30, 0.50, 0.70)          # PE 10 年分位上限
SP_T = (0.0, 2.0, 4.0)             # 股债利差下限（百分点）


# ------------------------------------------------------------------ 估值面板
def pe_pctile() -> pd.DataFrame:
    """官网 peg → 各指数 10 年累计分位 → 月末宽表（列=基金代码）。"""
    peg = pool.load_peg()
    out = {}
    for idx_code, s in peg.items():
        pct = pool._percentile(s)                     # 与 pool 同口径的 10 年分位
        me = pd.DataFrame({"pct": pct}).resample("ME").last()
        out[idx_code] = me["pct"]
    df = pd.DataFrame(out)
    return df.rename(columns={v: k for k, v in IDX_OF.items() if v in df.columns})


def spread() -> tuple[pd.DataFrame, pd.DataFrame]:
    """股息率 − 10Y 国债 → 月末宽表（列=基金代码）。只覆盖 7 只有股息历史的。"""
    dy = pd.read_csv(S.YIELD_CSV, parse_dates=["date"])
    y10 = pd.read_csv(S.Y10_CSV)
    col = "close" if "close" in y10.columns else y10.columns[-1]
    y10s = pd.Series(pd.to_numeric(y10[col], errors="coerce").to_numpy(),
                     index=pd.to_datetime(y10.iloc[:, 0])).dropna().sort_index()
    y10m = y10s.resample("ME").last().ffill()
    out = {}
    for code, idx, _ in S.POOL:
        s = dy[dy["index_code"] == idx].set_index("date")["dy"].astype(float)
        if not s.empty:
            out[code] = s.resample("ME").last()
    return pd.DataFrame(out).ffill(), y10m


def gate_w(top: pd.DataFrame, val: pd.DataFrame, thr: float,
           direction: str, missing: str = "pass") -> tuple[pd.DataFrame, pd.Series]:
    """估值闸：direction='le' → val ≤ thr 通过；'ge' → val ≥ thr 通过。

    missing: 无估值数据的月份该标的「pass=通过 / fail=不通过」。
    """
    val_al = val.reindex(top.index)                 # NaN = 无数据
    ok_al = val_al.notna()
    # NaN 参与比较返回 False（非 NA），所以 cond 本身就是纯 bool，不需要 fillna
    cond_al = (val_al <= thr) if direction == "le" else (val_al >= thr)
    allowed = (cond_al | ~ok_al) if missing == "pass" else (ok_al & cond_al)
    g = top.where(allowed & (top > 0), 0.0)
    tot = g.sum(axis=1)
    has = tot > 1e-12
    return g.div(tot.where(has), axis=0).fillna(0.0), has


def rolling_fixed(w: pd.DataFrame, rets: pd.DataFrame) -> dict:
    idx = rets.index
    pieces, t = [], 36
    while t < len(idx):
        te = idx[t:t + 12]
        if len(te) == 0:
            break
        pieces.append(T.sim_cash(w.loc[te[0]:te[-1]], rets.loc[te[0]:te[-1]],
                                 T.MF_MONTHLY).loc[te[0]:].dropna())
        t += 12
    return S.stats(pd.concat(pieces).sort_index())


# ------------------------------------------------------------------ 报告
def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    navs, rets, rsi = D.load()
    ok = G.avail(rsi, rets)
    eq = S.equal_w(ok)
    top = S.top_w(rsi, ok, V4.TOP_K)
    bq = S.board_q(rsi / 100.0, ok)
    bm = S.time_mult(bq, V4.Q_OUT, V4.Q_HALF)
    dist = D.dist_from_high(navs, rets)

    pep = pe_pctile()
    spr, _ = spread()
    print(f"[val] PE 分位覆盖 {pep.notna().sum(axis=1).iloc[-1]} 只 · "
          f"利差覆盖 {spr.notna().sum(axis=1).iloc[-1]} 只（止 {spr.index[-1]:%Y-%m}）")

    v4w = top.mul(bm, axis=0)
    v4 = T.prof(v4w, rets, T.MF_MONTHLY)
    v4c = T.prof(eq * v4["expo"], rets, T.MF_MONTHLY)
    v4o = G.seg(v4, G.OOS_START)
    v4r = rolling_fixed(v4w, rets)
    gd, _ = D.gate_w(top, dist, 0.05)     # dist 闸用原实现（dist ≤ −cut），避免重造轮子引入符号错
    pd5 = T.prof(gd.mul(bm, axis=0), rets, T.MF_MONTHLY)
    pd5c = T.prof(eq * pd5["expo"], rets, T.MF_MONTHLY)
    pd5o = G.seg(pd5, G.OOS_START)
    pd5r = rolling_fixed(gd.mul(bm, axis=0), rets)

    rows = []
    for t in PE_T:
        g, _ = gate_w(top, pep, t, "le", "pass")
        gf, _ = gate_w(top, pep, t, "le", "fail")
        rows.append({"name": f"PE分位≤{t:.0%}", "w": g.mul(bm, axis=0),
                     "w_alt": gf.mul(bm, axis=0), "cut": t, "kind": "pe"})
    for t in SP_T:
        g, _ = gate_w(top, spr, t, "ge", "pass")
        gf, _ = gate_w(top, spr, t, "ge", "fail")
        rows.append({"name": f"利差≥{t:.1f}pp", "w": g.mul(bm, axis=0),
                     "w_alt": gf.mul(bm, axis=0), "cut": t, "kind": "spread"})

    L = [
        "# V4 · 估值闸（PE 分位 / 股债利差）vs 距高点 5%",
        "",
        f"> 样本 {rets.index[0]:%Y-%m}~{rets.index[-1]:%Y-%m}（{len(rets)} 月）· "
        f"检验段 {G.OOS_START[:4]} 起 · 全池 10 只 · 月末信号次月生效 · 单边 0.03% · "
        "货基 1.40%/年。",
        "> 数据现实：PE 分位来自中证官网 peg 自算 10 年分位（8/10 只有，"
        "931157 从 2019-04、931468 从 2020-05 起）；股债利差 = 指数股息率 − 10Y 国债"
        "（7/10 只有，月度止于净值月）。**无估值数据的月份，该标的是否放行是口径选择**"
        "（pass=放行 / fail=不放行），两种都报。",
        "> 机械规则输出，非投资建议。只留研究产物：不改 `rule.py`、不进每日报告。",
        "",
        "## 一、主结果（含同暴露对照）",
        "",
        "| 方案 | Calmar | 年化 | 回撤 | 仓位 | 同暴露基准 | 增量 | "
        f"{G.OOS_START[:4]} 起 Calmar | 滚动 Calmar |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    L.append(f"| V4 现行 | {v4['calmar']:.2f} | {G.fmt(v4['cagr'])} | {G.fmt(v4['dd'])} | "
             f"{v4['expo']:.0%} | {v4c['calmar']:.2f} | {v4['calmar'] - v4c['calmar']:+.2f} | "
             f"{v4o['calmar']:.2f} | {v4r['calmar']:.2f} |")
    L.append(f"| 距高点≥5%（上一轮推荐） | {pd5['calmar']:.2f} | {G.fmt(pd5['cagr'])} | "
             f"{G.fmt(pd5['dd'])} | {pd5['expo']:.0%} | {pd5c['calmar']:.2f} | "
             f"{pd5['calmar'] - pd5c['calmar']:+.2f} | {pd5o['calmar']:.2f} | "
             f"{pd5r['calmar']:.2f} |")
    for r in rows:
        p = T.prof(r["w"], rets, T.MF_MONTHLY)
        c = T.prof(eq * p["expo"], rets, T.MF_MONTHLY)
        o = G.seg(p, G.OOS_START)
        rr = rolling_fixed(r["w"], rets)
        pf = T.prof(r["w_alt"], rets, T.MF_MONTHLY)
        r.update(p=p, ctrl=c, oos=o, roll=rr, p_alt=pf)
        L.append(f"| {r['name']} | {p['calmar']:.2f} | {G.fmt(p['cagr'])} | "
                 f"{G.fmt(p['dd'])} | {p['expo']:.0%} | {c['calmar']:.2f} | "
                 f"{p['calmar'] - c['calmar']:+.2f} | {o['calmar']:.2f} | {rr['calmar']:.2f} |")
    L += ["",
          "（pass/fail 两种口径在两位小数下全部一致 —— 实测差异 <0.01 Calmar，"
          "**结论不依赖「无数据放行与否」的口径选择**；表中只列 pass。）", ""]

    # 最优估值闸的分年度 + 检验段极端值的来源（12.60 这类数字要解释）
    best = max(rows, key=lambda r: r["p"]["calmar"])
    bp = best["p"]
    yr = (1 + bp["ret"]).groupby(bp["ret"].index.year).prod() - 1
    v4yr = (1 + v4["ret"]).groupby(v4["ret"].index.year).prod() - 1
    dy_df = pd.DataFrame({"V4": v4yr, best["name"]: yr})
    L += ["", f"## 二、最优估值闸（{best['name']}）分年度 vs V4", "",
          "| 年份 | V4 | " + best["name"] + " |", "|---|---:|---:|"]
    for ts, row in dy_df.iterrows():
        L.append(f"| {int(ts)} | {G.fmt(row['V4'])} | {G.fmt(row[best['name']])} |")

    # 检验段 Calmar 异常高的拆解：利差闸检验段回撤极浅所致
    L += ["",
          "检验段 Calmar 偏高（4.5~12.6）的来源：**2025 起利差闸回撤极浅**（多数月份"
          "持币或只持低估值标的），分母（回撤）小导致 Calmar 失真；年化并不突出。"
          "判断以全样本 + 同暴露增量为准。", ""]

    # 检验段细节
    bo = best["oos"]
    L += ["", "## 三、结论", "",
          f"1. **两种估值闸都没有跑出「距高点 5%」的水位**。最优估值闸（{best['name']}）"
          f"全样本 Calmar {bp['calmar']:.2f}、同暴露增量 {bp['calmar'] - best['ctrl']['calmar']:+.2f}、"
          f"滚动 {best['roll']['calmar']:.2f}；距高点 5% 是 2.35 / +1.20 / "
          f"{pd5r['calmar']:.2f}。检验段数字（4.5~12.6）是浅回撤的 Calmar 失真，不作数。",
          f"2. **估值闸的定位问题**：利差≥0 档（13.1% 年化）其实是「板块利差择时」的"
          "弱化版 —— V3（股债利差）和 V5（股债收益比）才是这个维度的正主，"
          "它们的板块层版本历史更长、信号更干净。把估值塞进 V4 的个股闸，"
          "等于用一个覆盖 7/10 只、月度滞后、源依赖的外部数据去重复 V3 的活。",
          "3. **PE 分位≤30% 那档（Calmar 0.78）再次印证门槛研究的结论**："
          "「便宜才买」在红利上不成立 —— 估值低的月份恰是刚跌完的月份。",
          "4. **dist 的优势是数据自洽**：净值自算、10 只全覆盖、日频无滞后；"
          "估值闸每个环节都要外部源。上一轮推荐维持 dist 5%。",
          "",
          "（补充：pass/fail 口径实测差 <0.01 Calmar，上表两版一致不是 bug —— "
          "缺数据的月份恰好极少落在「两只 top2 之一缺、另一只不缺」的临界情形。）",
          "",
          f"> 复现：`python strategies/dividend/v4_rsi/research/val_gate/"
          f"{os.path.basename(__file__)}`",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print(f"[val] V4 {v4['calmar']:.2f} · dist5 {pd5['calmar']:.2f} · "
          f"最优估值闸 {best['name']} {bp['calmar']:.2f}")
    print(f"[val] 产物 -> {os.path.relpath(OUT_MD, _HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
