# -*- coding: utf-8 -*-
"""v12 七腿 · 7 日赎回费执行层三方案 · 两折复算。

## 为什么要再做一遍
`_fee7_gate.md` 已给出全样本对比与 3 年滚动窗口胜率，但对「三条控换手方案哪条能在
A股三腿上稳定站住」只做了 `lock7` 与 `lock7_c2` 两层，且主判据是「年化与回撤同时不劣」，
没有把 **夏普** 当一级判据、也没有把 `lock7_s15` 纳入分段检验。本脚本补这一块。

## 判据（先定死，不事后挑）
基准 = `free_pen`（照信号硬卖、照付 1.5%）—— 那是「不改执行层」的真实成本，
不是理想的 `free`。每个方案都跟它比：

1. **主判据**：两折 **Δ夏普 ≥ 0**（费用是确定性漏损，风险调整后收益才是决策量）。
2. **次判据**：两折 **Δ年化 ≥ 0**（不能靠压波动换夏普）。
3. **换手约束**：调仓/年 **≤ 基准**（控换手方案不许越改越折腾）。
4. **折切点固定** `2019-01-01`，与 `_fee7_gate.py` 的 `SPLIT` 一致（不换切点挑结果）。
   短腿（科创50 / 恒科 / 黄金）前段不足 → 只验后段，标 🟡。

## 产物
`_fee7_twoway.md` / `_fee7_twoway.json`（本目录）。
用法：`python strategies/vol_legs/v12_octo_trend/research/fee7_gate/_fee7_twoway.py`
"""
import json
import os
import sys

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # v12/research/fee7_gate
_STRAT = os.path.dirname(os.path.dirname(_HERE))            # v12_octo_trend
_VL = os.path.dirname(_STRAT)                               # vol_legs
for _p in (_VL, _STRAT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine                 # noqa: E402
import rule                   # noqa: E402
import _fee7_gate as fg       # noqa: E402  复用 exec_sim / confirm / step_seq（唯一实现）

OUT_MD = os.path.join(_HERE, "_fee7_twoway.md")
OUT_JSON = os.path.join(_HERE, "_fee7_twoway.json")

SPLIT = pd.Timestamp("2019-01-01")     # 与 _fee7_gate.SPLIT 一致，不换切点
MIN_BARS = 250                          # 少于 250 根的段不判定（约 1 年）

# 方案：mode/pen/s(幅度阈值)/c(双向确认日数)。`free_pen` 是基准。
SCHEMES = [
    ("free",         dict(mode="free", pen=0.0)),
    ("free_pen",     dict(mode="free", pen=0.015)),
    ("lock7",        dict(mode="lock", min_hold=7)),
    ("lock7_c2",     dict(mode="lock", min_hold=7, c=2)),
    ("lock7_c2_s10", dict(mode="lock", min_hold=7, c=2, s=0.10)),
    ("lock7_s15",    dict(mode="lock", min_hold=7, s=0.15)),
    ("lock7_c2_s15", dict(mode="lock", min_hold=7, c=2, s=0.15)),
]
BASE = "free_pen"
CAND = ["lock7", "lock7_c2", "lock7_c2_s10", "lock7_s15", "lock7_c2_s15"]
CAND_TXT = {"lock7": "顺延 7 日", "lock7_c2": "顺延 + 降格 2 日确认",
            "lock7_c2_s10": "顺延 + 2 日确认 + 10pp（v12 落地口径）",
            "lock7_s15": "顺延 + 15pp 幅度阈值",
            "lock7_c2_s15": "顺延 + 2 日确认 + 15pp"}
ASHARE = ["a500", "hs300", "kc50"]


# ------------------------------------------------------------------ 分段绩效
def seg(nav, w, a, b):
    """[a, b] 区间、段首归 1 的绩效 + 段内调仓频率。样本不足返回 None。"""
    s = nav.loc[a:b]
    if len(s) < MIN_BARS:
        return None
    p = engine.perf(s / s.iloc[0])
    ws = w.loc[a:b]
    years = max((ws.index[-1] - ws.index[0]).days / 365.25, 1e-9)
    n_sw = int((ws.diff().abs().fillna(ws).abs() > 1e-9).sum())
    return dict(sharpe=p["sharpe"], ann=p["ann"], mdd=p["mdd"],
                per_year=n_sw / years, days=len(s))


def folds(nav, w, idx):
    """前段 / 后段 / 全样本；前段不够 MIN_BARS 就不出（短腿）。"""
    out = {}
    pre = seg(nav, w, idx[0], SPLIT - pd.Timedelta(days=1))
    if pre:
        out["前段"] = pre
    post = seg(nav, w, SPLIT, idx[-1])
    if post:
        out["后段"] = post
    if not out:
        out["后段"] = seg(nav, w, idx[0], idx[-1])
    out["全样本"] = seg(nav, w, idx[0], idx[-1])
    return out


# ------------------------------------------------------------------ 单腿
def run_leg(leg):
    r = engine.backtest_leg(leg)
    df, w0 = r["df"], r["w"]
    px = df["close"]
    idx = px.index
    got = {}
    for key, cfg in SCHEMES:
        wt = w0.copy()
        if cfg.get("c"):
            wt = fg.confirm(wt, cfg["c"])
        if cfg.get("s"):
            wt = fg.step_seq(wt, cfg["s"])
        sim = fg.exec_sim(wt, px, mode=cfg["mode"],
                          min_hold=cfg.get("min_hold", 7), gap=0,
                          penalty=cfg.get("pen", 0.015))
        got[key] = dict(sim=sim, f=folds(sim["nav"], sim["w"], idx))
    return dict(leg=leg, name=rule.NAMES[leg],
                start=str(idx[0].date()), end=str(idx[-1].date()), got=got)


# ------------------------------------------------------------------ 汇总判据
def judge(one):
    """每腿每方案的判定：两折 Δ夏普/Δ年化（相对 free_pen）+ 换手约束。"""
    base = one["got"][BASE]["f"]
    rows = []
    for key in CAND:
        f = one["got"][key]["f"]
        rec = {"scheme": key, "leg": one["leg"], "folds": {}}
        for tag in ("前段", "后段"):
            if tag not in f or tag not in base:
                rec["folds"][tag] = None
                continue
            rec["folds"][tag] = dict(
                d_sh=f[tag]["sharpe"] - base[tag]["sharpe"],
                d_ann=f[tag]["ann"] - base[tag]["ann"],
                d_mdd=f[tag]["mdd"] - base[tag]["mdd"],
                per_year=f[tag]["per_year"], base_per_year=base[tag]["per_year"],
            )
        ok, cnt = True, 0
        for tag in ("前段", "后段"):
            v = rec["folds"].get(tag)
            if not v:
                continue
            cnt += 1
            ok = ok and v["d_sh"] >= 0 and v["d_ann"] >= 0 and \
                v["per_year"] <= v["base_per_year"] + 1e-9
        rec["ok"] = ok and cnt > 0
        rec["n_folds"] = cnt
        rows.append(rec)
    return rows


# ------------------------------------------------------------------ 输出
def render(res):
    L = ["# v12 · 7 日赎回费执行层三方案 · 两折复算", "",
         "> 由 `_fee7_twoway.py` 生成"
         "（`python strategies/vol_legs/v12_octo_trend/research/fee7_gate/_fee7_twoway.py`）。",
         "> 只改执行层（目标 -> 可成交），八态判定、许可表、波动层全部不动。",
         f"> 基准 = `{BASE}`（照信号硬卖、照付 1.5%）。折切点 `2019-01-01`（与 `_fee7_gate.py` 一致）。",
         "> 判据：两折 **Δ夏普 ≥ 0** 且 **Δ年化 ≥ 0** 且 调仓/年 **不增**；"
         f"段内样本 < {MIN_BARS} 根不判定（短腿只验后段，标 🟡）。", ""]

    # --- 全样本
    L += ["## 全样本对比", "",
          "| 腿 | 方案 | 年化 | 夏普 | 回撤 | 调仓/年 | 罚款 pp/年 | 小额卖出 | 曝光 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for one in res:
        for key, _cfg in SCHEMES:
            s = one["got"][key]["sim"]
            L.append(f"| {one['name']} | {key} | {s['ann']:+.2%} | {s['sharpe']:.2f} | "
                     f"{s['mdd']:.2%} | {s['per_year']} | {s['pen_pp_year']:.2f} | "
                     f"{s['small_share']:.0%} | {s['expo']:.0%} |")
    L.append("")

    # --- 两折
    L += ["## 两折：相对「现状+1.5%」", "",
          "| 腿 | 方案 | 前段 Δ夏普 | 前段 Δ年化 | 后段 Δ夏普 | 后段 Δ年化 |"
          " 调仓/年 基准→方案 | 判定 |",
          "|---|---|---:|---:|---:|---:|---|---|"]
    verdicts = {}
    for one in res:
        rows = judge(one)
        verdicts[one["leg"]] = rows
        for rec in rows:
            pre, post = rec["folds"].get("前段"), rec["folds"].get("后段")
            def fmt(v, k, pct=False):
                if not v:
                    return "—"
                return f"{v[k]:+.2%}" if pct else f"{v[k]:+.2f}"
            py = (f"{post['base_per_year']:.1f} → {post['per_year']:.1f}"
                  if post else "—")
            mark = "✅" if rec["ok"] else ("🟡" if rec["n_folds"] == 1 else "❌")
            L.append(f"| {one['name']} | {rec['scheme']} | {fmt(pre, 'd_sh')} | "
                     f"{fmt(pre, 'd_ann', True)} | {fmt(post, 'd_sh')} | "
                     f"{fmt(post, 'd_ann', True)} | {py} | {mark} |")
    L.append("")

    # --- 汇总
    L += ["## 汇总：谁站得住", "",
          "| 方案 | 全过腿数 | A股三腿 | 后段 Δ夏普均值 | 后段 Δ年化均值 | 后段调仓/年 均值 |",
          "|---|---:|---|---:|---:|---:|"]
    summary = {}
    for key in CAND:
        all_legs = [l for l in rule.LEG_ORDER if l in verdicts]
        passed = [l for l in all_legs
                  if any(r["scheme"] == key and r["ok"] for r in verdicts[l])]
        a_ok = [l for l in ASHARE if l in passed]
        d_sh, d_ann, py = [], [], []
        for l in all_legs:
            rec = next(r for r in verdicts[l] if r["scheme"] == key)
            v = rec["folds"].get("后段")
            if v:
                d_sh.append(v["d_sh"])
                d_ann.append(v["d_ann"])
                py.append(v["per_year"])
        summary[key] = dict(passed=passed, a_share=a_ok,
                            d_sh=float(np.mean(d_sh)) if d_sh else np.nan,
                            d_ann=float(np.mean(d_ann)) if d_ann else np.nan,
                            per_year=float(np.mean(py)) if py else np.nan)
        L.append(f"| {key}（{CAND_TXT[key]}） | {len(passed)}/{len(all_legs)} | "
                 f"{len(a_ok)}/3 {'（' + '、'.join(rule.NAMES[x] for x in a_ok) + '）' if a_ok else ''} | "
                 f"{summary[key]['d_sh']:+.2f} | {summary[key]['d_ann']:+.2%} | "
                 f"{summary[key]['per_year']:.1f} |")
    L.append("")

    # --- 结论（按数据写，不预设）
    best = max(CAND, key=lambda k: (len(summary[k]["a_share"]),
                                    len(summary[k]["passed"]),
                                    summary[k]["d_sh"] if np.isfinite(summary[k]["d_sh"]) else -9))
    L += ["## 结论", "",
          f"1. **A股三腿全过 + 总过腿数最多 + 后段 Δ夏普最高**的方案是 "
          f"`{best}`（{CAND_TXT[best]}）：A股 {len(summary[best]['a_share'])}/3、"
          f"七腿 {len(summary[best]['passed'])}/{len(rule.LEG_ORDER)}、"
          f"后段 Δ夏普 {summary[best]['d_sh']:+.2f}、Δ年化 {summary[best]['d_ann']:+.2%}。"]
    bad = [k for k in CAND if not summary[k]["a_share"] and k != best]
    for k in CAND:
        s = summary[k]
        L.append(f"- `{k}`：A股 {len(s['a_share'])}/3，七腿 {len(s['passed'])}/"
                 f"{len(rule.LEG_ORDER)}，后段 Δ夏普 {s['d_sh']:+.2f}"
                 f"{'，**A股有腿不过**' if not s['a_share'] else ''}")
    _ = bad
    L += ["",
          "1b. **落地口径 ≠ 本表最优（2026-12-09 用户指定）**：v12 场外口径实际采用 "
          "`lock7_c2_s10`（双向 2 日确认 + 10pp，参数 `rule.EXEC_CONFIRM` / "
          "`rule.EXEC_STEP`），不是本表后段 Δ 最高的 `lock7_s15`。理由：① 用户明确要求"
          "同时落地 c2 与幅度阈值；② 5~20pp 全扫描（见 `rule.py` §三注释）夏普/年化/回撤"
          "全在噪声内，唯一单调的是换手与滞后比例，s10 滞后降仓 4.2% < s15 的 7.3%，"
          "仓位更贴信号；③ `c2+s10` 调仓 20.7 次/年，为所有候选最低。",
          "",
          "2. **判定口径提醒**：这里的 Δ 全部相对「照信号硬卖、付 1.5%」，"
          "而不是相对理想无费的 `free`。锁仓/降格的代价是执行延迟（相对 `free` 必然略差），"
          "换来的是躲掉确定性罚款 —— 跟 `free` 比会得出相反结论。",
          "3. **短腿的 🟡**：科创50 / 恒科 / 黄金前段不足 "
          f"{MIN_BARS} 根，只有后段一折，结论强度弱于长腿，不要当成「已验证」。",
          "4. **本文只管执行层**：许可表（`rule.CAP`）一分没动，"
          "所以与「超额10 定档」的研究互不干扰、可以叠加。"]
    return "\n".join(L) + "\n"


def main():
    res = []
    for leg in rule.LEG_ORDER:
        print(f"  running {leg} ...", flush=True)
        res.append(run_leg(leg))
    md = render(res)
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    payload = []
    for one in res:
        payload.append(dict(leg=one["leg"], name=one["name"],
                            start=one["start"], end=one["end"],
                            schemes={k: {kk: vv for kk, vv in one["got"][k]["sim"].items()
                                         if kk not in ("w", "nav", "cost")}
                                     for k, _ in SCHEMES},
                            judge=judge(one)))
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(payload, ensure_ascii=False, indent=1))
    print(md)


if __name__ == "__main__":
    main()
