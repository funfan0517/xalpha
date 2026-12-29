#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V16 · 三策略等权 × V4 档位：历史月度回测（离线缓存，不联网）。

从 V15 / V14 / V4 的离线缓存精确重建三者的历史月末目标仓位，按总卡片口径合成：

    W16 = (W15 + W14 + V4_base) / 3 × V4_mult

`V4_base` 已经剥离 V4 档位，`V4_mult` 全公式只乘一次；月末信号次月生效，
单边 0.10% 成本、空仓 1.5%/年计息，与 V4 / V14 / V15 同尺。

用法：python strategies/dividend/v16_eq_v15_v14_v4/backtest.py
产物：backtest/_v16_backtest.md · backtest/_v16_backtest.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）。
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import rule  # noqa: E402  pylint: disable=wrong-import-position

_V14_RES = os.path.join(rule.V14_DIR, "research")
_KEYS_V15 = ("rule", "engine")
_KEYS_V14 = ("rule", "_data", "_factors", "_engine", "_combo_opt", "_target_reverse", "pool")
_KEYS_V4 = ("rule", "_single_signal", "fit", "pool", "daily")


def _iso(base_dirs: list[str], mod: str, keys: tuple[str, ...]):
    """隔离加载策略模块，避免各版本同名 rule / pool / daily 相互污染。"""
    saved_path = list(sys.path)
    saved_mods = {k: sys.modules.pop(k) for k in keys if k in sys.modules}
    try:
        sys.path[:0] = base_dirs
        return importlib.import_module(mod)
    finally:
        for k in keys:
            sys.modules.pop(k, None)
        sys.modules.update(saved_mods)
        sys.path[:] = saved_path


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _fmt(v, nd: int = 2, plus: bool = False) -> str:
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{float(v):+.{nd}f}" if plus else f"{float(v):.{nd}f}"


def _md_table(headers: list[str], rows: list[list]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def _monthly_nav(navs: pd.DataFrame, months: pd.Index) -> pd.DataFrame:
    """日频累计净值 -> 月末行，按自然月映射到信号月末日。"""
    try:
        m = navs.resample("ME").last()
    except ValueError:
        m = navs.resample("M").last()
    by_period = m.copy()
    by_period.index = by_period.index.to_period("M")
    return by_period.reindex(months.to_period("M")).set_axis(months).astype(float)


def _v4_base_from(v4_daily) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """V4 历史月末：未乘档位的基础权重 V4_base、板块档位 mult、已缩放权重 w。"""
    d = v4_daily.build(refresh=False)
    w = d["w"]
    mult = d["mult"]
    base = pd.DataFrame(0.0, index=w.index, columns=w.columns)
    ok = mult > 1e-9
    base.loc[ok] = w.loc[ok].div(mult.loc[ok], axis=0)
    return base, mult, w


def _v14_hist(ctx: dict) -> tuple[pd.DataFrame, pd.Series]:
    """V14 逐标的历史月末仓位（按各标的稳健最适配策略精确复算）。"""
    v14 = ctx["v14"]
    raw, res = ctx["raw"], ctx["res"]
    co = _read_json(os.path.join(_V14_RES, "04_combo_opt", "_combo_opt.json"))
    cv = _read_json(os.path.join(_V14_RES, "05_causal_verify", "_causal_verify.json"))
    tr_json = _read_json(os.path.join(_V14_RES, "06_target_reverse", "_target_reverse.json"))
    CO = _iso([os.path.join(_V14_RES, "04_combo_opt"), rule.V14_DIR], "_combo_opt", _KEYS_V14)
    TR = _iso([os.path.join(_V14_RES, "06_target_reverse"), rule.V14_DIR],
              "_target_reverse", _KEYS_V14)
    specs, _cands, pool = TR.load_specs(co, cv)
    keys = sorted(set(pool) | {s["factor"] for s in specs if s["kind"] == "single"})
    series = CO.PFT.build_series(raw, res)
    tmap = TR.build_factors(raw, res, series, keys=keys)
    best = {r["code"]: r["best_lab"] for r in tr_json["ranking"]}
    spec_map = {s["label"]: s for s in specs}

    cols = {}
    for c in rule.INDEX_CODES:
        Rdf = v14.engine.synthetic_tr(res, [c]).dropna(how="any").index
        common = Rdf
        for f in keys:
            common = common.intersection(tmap[f][c].dropna().index)
        common = common.sort_values()
        Rdf_c = v14.engine.synthetic_tr(res, [c]).loc[common]
        coef = TR.coef_of_spec(Rdf_c, tmap, pool, c, spec_map[best[c]])[:, 0]
        cols[c] = pd.Series(coef, index=common, name=c)
    return pd.DataFrame(cols), pd.Series({c: best[c] for c in rule.INDEX_CODES})


def build() -> dict:
    """重建三策略历史权重并合成 V16 回测结果。"""
    v15e = _iso([rule.V15_DIR], "engine", _KEYS_V15)
    ctx = v15e.load_context()
    v14, res, T, Q = ctx["v14"], ctx["res"], ctx["T"], ctx["Q"]
    codes14 = list(rule.INDEX_CODES)

    common = v14.engine.synthetic_tr(res, codes14).dropna(how="any").index
    for f in v15e.rule.FACTORS:
        for c in codes14:
            common = common.intersection(T[f][c].dropna().index)
    common = common.sort_values()
    Qdf = pd.DataFrame({c: Q[c].reindex(common) for c in codes14}, index=common)
    W15 = v15e.weights_df(Qdf).reindex(columns=codes14).fillna(0.0)
    W14, best_labs = _v14_hist(ctx)
    W14 = W14.reindex(common).fillna(0.0)
    v4d = _iso([rule.V4_DIR, rule.DIV_DIR], "daily", _KEYS_V4)
    V4_base, mult, V4_w = _v4_base_from(v4d)
    V4_base = V4_base.reindex(common).fillna(0.0)
    V4_w = V4_w.reindex(common).fillna(0.0)
    m4 = mult.reindex(common).fillna(0.0)

    funds = _read_json(rule.POOL_JSON)["funds"]
    fund_codes = [f["code"] for f in funds]
    idx2fund = {f["csi"]: f["code"] for f in funds if f.get("csi") in codes14}

    def _to_funds(df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(0.0, index=common, columns=fund_codes)
        for idx, fund in idx2fund.items():
            out[fund] = df[idx]
        return out

    F15, F14 = (_to_funds(x) for x in (W15, W14))
    F4b = V4_base.reindex(columns=fund_codes).fillna(0.0)
    F4w = V4_w.reindex(columns=fund_codes).fillna(0.0)

    # 统一口径：总资金 100%、任一月末权重之和 ≤ 100%（无杠杆）、各自按自身完整规则运行。
    # V14 的 7 行是「单标的独立运行」仓位，按 7 标的各 1/7 资金独立执行；
    # V16 可执行版 = (v15 + v14/7 + v4_base) / 3 × v4_mult（V4 档位只乘一次）。
    n14 = float(len(idx2fund))
    W14_eq = F14.div(n14, axis=0)
    W16 = (F15 + W14_eq + F4b).div(3.0, axis=0).mul(m4, axis=0)

    navs = v4d.pool.load_navs(codes=fund_codes, refresh=False)
    Rdf = _monthly_nav(navs[fund_codes], common).dropna(how="any")
    months = Rdf.index
    W16 = W16.loc[months]
    cands = {
        "V16": W16,
        "V4": F4w.loc[months],
        "V15": F15.loc[months],
        "V14": W14_eq.loc[months],
    }
    for name, W in cands.items():
        if float(W.sum(axis=1).max()) > 1.0 + 1e-9:
            raise ValueError(f"统一口径被破坏：{name} 权重和 > 100%")
    curves = {"10 只等权买入持有": v15e.bench_ew_bh(Rdf)}
    perfs = {}
    for name, W in cands.items():
        s = v15e.simulate(Rdf, W.to_numpy(dtype=float))
        p = v15e.perf(s, cash_y=rule.CASH_Y)
        p["weight_sum_mean"] = float(W.sum(axis=1).mean())
        p["weight_sum_max"] = float(W.sum(axis=1).max())
        perfs[name] = p
        curves[name] = s
    ev = v15e.eval_sample(Rdf, W16.to_numpy(dtype=float))
    return dict(ctx=ctx, common=common, Rdf=Rdf, funds=funds, idx2fund=idx2fund,
                best_labs=best_labs, W16=W16, perfs=perfs, curves=curves, ev=ev,
                as_of=str(ctx["asof"].date()), v15e=v15e)


def render(b: dict) -> str:
    """输出回测报告。"""
    Rdf, perfs, ev = b["Rdf"], b["perfs"], b["ev"]
    n = len(Rdf)
    a = int(round(n * rule.SEG_SPLIT[0]))
    c = int(round(n * (rule.SEG_SPLIT[0] + rule.SEG_SPLIT[1])))
    segs = [(str(Rdf.index[0].date()), str(Rdf.index[a - 1].date())),
            (str(Rdf.index[a].date()), str(Rdf.index[c - 1].date())),
            (str(Rdf.index[c].date()), str(Rdf.index[-1].date()))]
    e = b["v15e"]
    seg_p = [e.perf(e.simulate(Rdf.iloc[s:t], b["W16"].iloc[s:t].to_numpy(dtype=float)),
                    cash_y=rule.CASH_Y) for s, t in ((0, a), (a, c), (c, n))]
    seg_b = [e.perf(e.bench_ew_bh(Rdf.iloc[s:t]), cash_y=rule.CASH_Y)
             for s, t in ((0, a), (a, c), (c, n))]
    L = ["# V16 · 三策略等权 × V4 档位（历史回测）", "",
         f"> 生成 {date.today()} · 缓存截至 **{b['as_of']}** · 脚本 "
         "`strategies/dividend/v16_eq_v15_v14_v4/backtest.py`。",
         "> 研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11）；模拟结果，非投资建议。", "",
         "## 0. 统一口径（只有满足以下全部条件的方案才进入对比）", "",
         "1. **同窗同尺**：同一 32 个月窗口、同一 10 只红利基金累计净值（含分红再投）、"
         "月末信号次月生效、单边 0.10% 成本、空仓 1.5%/年计息；",
         "2. **同资金口径**：总资金 100%，任一月末目标权重之和 **≤ 100%**（无杠杆、可直接执行）；",
         "3. **各自完整规则**：每个策略按自身原生规则运行，不跨策略叠加 V4 档位。",
         "",
         "入选 5 项：`V16`（可执行归一化 `(v15 + v14/7 + v4_base) / 3 × v4_mult`，"
         "`V4_base` 已剥离 V4 档位、档位只乘一次；V14 行按 7 标的各 1/7 资金独立执行，"
         "V15 / V14 未覆盖的 3 只按 0% 计）、`V4`（原生 RSI14 择时）、"
         "`V15`（原生双因子温度闸 + 最冷 1 只）、`V14`（7 标的各 1/7 资金独立运行）、"
         "`10 只等权买入持有`（恒持基准）。",
         "",
         "> **不加入对比的口径**：① 总卡片原公式的 V16（V14 7 行直接相加，总权重峰值 263.3%，"
         "日度信号 `daily/_v16_signal.{md,json}` 仍严格按此输出）；②「三等权不乘档位」"
         "（峰值 263.3%）；③「V15 / V14 × V4 档位」（跨策略叠加档位）；"
         "④「V14 原信号×V4 档位」（7 行相加 + V4 档位，平均仓位 192.9%、峰值 590.0% ≈5.9 倍杠杆，"
         "旧表年化 51.45% 即由此产生，2026-06→07 单月 +66.9% 为杠杆放大所致）。", "",
         "## 1. 全样本对照（" + f"{Rdf.index[0].date()} ~ {Rdf.index[-1].date()}，"
         f"{n} 个月）", "",
         _md_table(
             ["方案", "年化%", "MDD%", "Calmar", "夏普", "Δ夏普(对比恒持)",
              "平均总仓位%", "最大总仓位%", "月换手%"],
             [[name, _fmt(p["cagr"]), _fmt(p["mdd"]), _fmt(p["calmar"]),
               _fmt(p["sharpe"]),
               _fmt(p["sharpe"] - ev["bench_sharpe"], plus=True),
               _fmt(p["weight_sum_mean"] * 100, 1), _fmt(p["weight_sum_max"] * 100, 1),
               _fmt((p["turnover"] or 0) * 100, 1)]
              for name, p in perfs.items()]
             + [["10 只等权买入持有", _fmt(ev["bench_cagr"]), _fmt(ev["bench_mdd"]), "—",
                 _fmt(ev["bench_sharpe"]), "0.00", "100.0", "100.0", "—"]]), "",
         "## 2. §11 三段夏普与有效性判定（V16 可执行归一化 vs 恒持基准）", "",
         _md_table(
             ["段", "区间", "V16 夏普", "基准夏普", "Δ夏普"],
             [[f"前 30%", segs[0][0] + " ~ " + segs[0][1], _fmt(seg_p[0]["sharpe"]),
               _fmt(seg_b[0]["sharpe"]), _fmt(ev["seg_ds"][0], 3, True)],
              ["中 30%", segs[1][0] + " ~ " + segs[1][1], _fmt(seg_p[1]["sharpe"]),
               _fmt(seg_b[1]["sharpe"]), _fmt(ev["seg_ds"][1], 3, True)],
              ["后 40%", segs[2][0] + " ~ " + segs[2][1], _fmt(seg_p[2]["sharpe"]),
               _fmt(seg_b[2]["sharpe"]), _fmt(ev["seg_ds"][2], 3, True)],
              ["全样本", segs[0][0] + " ~ " + segs[2][1], _fmt(perfs["V16"]["sharpe"]),
               _fmt(ev["bench_sharpe"]), _fmt(ev["d_sharpe"], 3, True)]]), "",
         f"- 仓位暴露（n−1 个收益月的平均总仓位）{_fmt(ev['exposure'] * 100, 1)}% "
         f"（§11 约束 ≥ {rule.EXPO_FLOOR * 100:.0f}%）；"
         f"MDD 改善 {_fmt(ev['mdd_gain'], 2, True)}pp；"
         f"§11 判定：**{ev['path'] or '未通过'}**（A={'通过' if ev['path'] in ('A', 'A+B') else '否'} / "
         f"B={'通过' if ev['path'] in ('B', 'A+B') else '否'}）。",
         f"- 窗口仅 {n} 个月（受 V15 / 7 指数共同窗限制），§11 仅作决策口径参考，"
         "不等于统计显著性证明；是否上板须遵守 AGENTS.md §9（需用户明确指令）。", "",
         "## 3. 上游 7 类指数最适配策略（V14 口径）", "",
         _md_table(["指数", "V14 最适配策略", "映射到基金"],
                   [[c, f"`{b['best_labs'][c]}`", b["idx2fund"].get(c, "—")]
                    for c in rule.INDEX_CODES]), ""]
    return "\n".join(L)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    b = build()
    os.makedirs(rule.BACKTEST_DIR, exist_ok=True)
    with open(rule.BT_MD, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(render(b))
    out = dict(strategy="dividend/v16_eq_v15_v14_v4", label=rule.LABEL,
               generated=str(date.today()), as_of=b["as_of"],
               start=str(b["Rdf"].index[0].date()), end=str(b["Rdf"].index[-1].date()),
               n=len(b["Rdf"]), best_labs=b["best_labs"].to_dict(),
               idx2fund=b["idx2fund"], perfs=b["perfs"], eval=b["ev"])
    with open(rule.BT_JSON, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    p = b["perfs"]["V16"]
    print(f"[v16] 回测 {out['start']} ~ {out['end']}（{out['n']} 月）")
    print(f"  V16 年化 {p['cagr']:.2f}% MDD {p['mdd']:.2f}% 夏普 {p['sharpe']:.3f} "
          f"Δ夏普 {b['ev']['d_sharpe']:+.3f} §11 {b['ev']['path'] or '未通过'}")
    print(f"  平均总仓位 {b['ev']['exposure'] * 100:.1f}% · "
          f"产物 -> {os.path.relpath(rule.BT_MD, rule.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
