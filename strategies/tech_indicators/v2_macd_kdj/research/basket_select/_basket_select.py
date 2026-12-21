# -*- coding: utf-8 -*-
"""v2 MACD+KDJ · 「只做有效标的」视角下的选池 + 参数对比。

背景（2026-12-10 用户口径）：实盘只在**该策略确实有效的那几只标的**上执行，
因此「全池 54 只的中位夏普」和「逐标的配对差」都不是决策指标 —— 决策指标是
「按可实时执行的规则选出篮子后，篮子内的表现」。

方法（每只标的用自己历史的前 70% 选池、后 30% 验证，避免全样本挑标的的过拟合）：
1. 选池规则（两配置各选各的）：前段策略夏普 > 前段买入持有夏普，且前段交易 ≥ MIN_TRADES；
2. 同一篮子里，比较 `off` 与 `expand` 的后段夏普；
3. 附带看「全样本 top-K」（含未来信息，仅作上界参考，不可照抄）。

产物（同目录）：`_basket_select_report.md` · `_basket_select_results.jsonl`
运行：`python strategies/tech_indicators/v2_macd_kdj/research/basket_select/_basket_select.py`
"""
import importlib.util
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V2 = os.path.dirname(os.path.dirname(_HERE))          # v2_macd_kdj
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_V2)))

_spec = importlib.util.spec_from_file_location("v2_macd_kdj_bt", os.path.join(_V2, "backtest.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base = v2.base

OUT = _HERE
TRAIN_FRAC = 0.7        # 前 70% 选池
MIN_TRADES = 3          # 前段至少 3 笔，否则夏普没意义
TOP_K = 10              # 全样本 top-K（含未来信息）
CFGS = {"off": {"vol_mode": "off"}, "expand": {"vol_mode": "expand"}}
BASE_KW = dict(env="dif", use_pullback=False, use_ma_support=True)


def load_names():
    m = {}
    p = os.path.join(_ROOT, "data", "reference", "_universe.md")
    if not os.path.exists(p):
        return m
    for line in open(p, encoding="utf-8"):
        if not line.startswith("|"):
            continue
        f = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(f) >= 6 and len(f[4]) == 6 and f[4].isdigit():
            m[f[4]] = f[5]
    return m


def seg_metrics(eq, i0, i1):
    """eq 切片 [i0, i1] 归 1 后的年化 / 夏普 / 回撤。"""
    e = np.asarray(eq, dtype=float)[i0:i1 + 1]
    if len(e) < 3 or e[0] <= 0:
        return {"ann": 0.0, "sharpe": 0.0, "dd": 0.0, "n": max(len(e) - 1, 0)}
    e = e / e[0]
    n = len(e) - 1
    total = e[-1] - 1
    ann = e[-1] ** (base.ANN / n) - 1 if e[-1] > 0 else -1.0
    dr = e[1:] / e[:-1] - 1
    vol = float(dr.std(ddof=1)) * np.sqrt(base.ANN) if len(dr) > 1 else 0.0
    sharpe = (ann - base.RF) / vol if vol > 0 else 0.0
    dd = float((e / np.maximum.accumulate(e) - 1).min())
    return {"ann": float(ann), "sharpe": float(sharpe), "dd": float(dd),
            "n": n, "total": float(total)}


def main():
    names = load_names()
    ind, lk = base.load()
    pool = []
    for code, r in ind.items():
        if code not in lk:
            continue
        close = base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= base.WARMUP + 2:
            continue
        eq = {}
        trades = {}
        for tag, kw in CFGS.items():
            sig = v2.build_variant(close, r, **BASE_KW, **kw)
            m, e, tr = base.backtest(close, sig, dates, code)
            eq[tag], trades[tag] = e, tr
        _bh, bh_eq = base.backtest_bh(close, dates, code)
        i70 = int(len(eq["off"]) * TRAIN_FRAC)
        cut = dates[min(base.WARMUP + i70, len(dates) - 1)]      # 前段/后段分界日
        rec = {"code": code, "name": names.get(code, ""), "start": dates[0],
               "bars": len(eq["off"]), "cut": cut}
        for tag in CFGS:
            rec[tag] = {"train": seg_metrics(eq[tag], 0, i70),
                        "test": seg_metrics(eq[tag], i70, len(eq[tag]) - 1),
                        "full": seg_metrics(eq[tag], 0, len(eq[tag]) - 1),
                        "n_trades_all": len(trades[tag]),
                        "n_trades_train": sum(1 for t in trades[tag]
                                              if t["entry_date"] <= cut)}
        rec["bh_train"] = seg_metrics(bh_eq, 0, i70)
        rec["bh_test"] = seg_metrics(bh_eq, i70, len(bh_eq) - 1)
        pool.append(rec)

    def valid(rec, tag):
        tr = rec[tag]["train"]
        return (tr["sharpe"] > rec["bh_train"]["sharpe"] and tr["n"] >= MIN_TRADES
                and tr["ann"] > 0 and rec[tag]["n_trades_train"] >= 2)

    out = {"train_frac": TRAIN_FRAC, "min_trades": MIN_TRADES, "funds": pool}
    with open(os.path.join(OUT, "_basket_select_results.jsonl"), "w", encoding="utf-8") as f:
        for rec in pool:
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")

    L = [
        "# v2 MACD+KDJ · 「只做有效标的」：前 70% 选池 → 后 30% 验证",
        "> 由 `_basket_select.py` 生成。全池 54 只场内 ETF，各自全历史（第 61 个交易日起）。",
        f"> 选池：前 {TRAIN_FRAC:.0%} 样本里 策略夏普 > 买入持有夏普、前段年化 > 0、前段交易 ≥ {MIN_TRADES} 笔且前段长度够。",
        "> 配置固定为 `env=dif`、无回踩、MA20；只切换量能 `off` / `expand`。0/1 仓位、T+1 收盘成交、未计费用。",
        "> **模拟结果，非投资建议。**",
        "",
        "## 一、选池结果（两配置各自按前段选）",
        "",
    ]
    for tag in CFGS:
        basket = [r_ for r_ in pool if valid(r_, tag)]
        tr_sh = np.array([r_[tag]["train"]["sharpe"] for r_ in basket])
        te_sh = np.array([r_[tag]["test"]["sharpe"] for r_ in basket])
        te_bh = np.array([r_["bh_test"]["sharpe"] for r_ in basket])
        L.append(f"### `{tag}`：{len(basket)} 只入选")
        L.append("")
        L.append("| 代码 | 名称 | 前段夏普(策略/BH) | 后段夏普(策略/BH) | 后段年化 | 后段回撤 | 全样本交易 |")
        L.append("|---|---|---|---|---|---|---|")
        for r_ in sorted(basket, key=lambda x: -x[tag]["test"]["sharpe"]):
            L.append(f"| {r_['code']} | {r_['name']} | {r_[tag]['train']['sharpe']:.2f} / "
                     f"{r_['bh_train']['sharpe']:.2f} | {r_[tag]['test']['sharpe']:.2f} / "
                     f"{r_['bh_test']['sharpe']:.2f} | {base.pct(r_[tag]['test']['ann'])} | "
                     f"{base.pct(r_[tag]['test']['dd'])} | {r_[tag]['n_trades_all']} |")
        L.append("")
        L.append(f"- 篮子里后段夏普中位 {float(np.median(te_sh)):.3f}、均值 {float(np.mean(te_sh)):.3f}；"
                 f"跑赢同期买入持有 {int(np.sum(te_sh > te_bh))}/{len(basket)} 只。")
        L.append("")

    # 同池对比：用 off 的篮子，比较两配置
    basket_off = [r_ for r_ in pool if valid(r_, "off")]
    if basket_off:
        d = [r_["expand"]["test"]["sharpe"] - r_["off"]["test"]["sharpe"] for r_ in basket_off]
        o = [r_["off"]["test"]["sharpe"] for r_ in basket_off]
        e_ = [r_["expand"]["test"]["sharpe"] for r_ in basket_off]
        L += [
            "## 二、同一个有效篮子里，放量 vs 不筛（后 30% 样本）",
            "",
            f"篮子（`off` 选出的 {len(basket_off)} 只）上：",
            "",
            "| 配置 | 后段夏普中位 | 后段夏普均值 | 后段年化中位 | 后段回撤中位 |",
            "|---|---|---|---|---|",
        ]
        for tag in CFGS:
            sh = [r_[tag]["test"]["sharpe"] for r_ in basket_off]
            an = [r_[tag]["test"]["ann"] for r_ in basket_off]
            dd = [r_[tag]["test"]["dd"] for r_ in basket_off]
            L.append(f"| {tag} | {float(np.median(sh)):.3f} | {float(np.mean(sh)):.3f} | "
                     f"{base.pct(float(np.median(an)))} | {base.pct(float(np.median(dd)))} |")
        L += [
            "",
            f"- 放量在篮子里逐标的胜出 **{int(np.sum(np.array(d) > 0))}/{len(d)}**，"
            f"配对中位差 **{float(np.median(d)):+.3f}**。",
            "",
        ]

    # 全样本 top-K（含未来信息，仅作上界）
    L += ["## 三、全样本 top-K（含未来信息，仅作上界参考，不可照抄）", "",
          "| 配置 | top10 平均夏普 | top10 中位夏普 | top10 平均年化 |",
          "|---|---|---|---|"]
    for tag in CFGS:
        full = sorted([r_[tag]["full"]["sharpe"] for r_ in pool], reverse=True)[:TOP_K]
        anns = []
        for r_ in pool:
            if r_[tag]["full"]["sharpe"] in full:
                anns.append(r_[tag]["full"]["ann"])
        L.append(f"| {tag} | {float(np.mean(full)):.3f} | {float(np.median(full)):.3f} | "
                 f"{base.pct(float(np.mean(anns)))} |")

    L += [
        "",
        "## 四、怎么读这份表",
        "",
        "1. **「只做有效标的」不是免费的**：选池用的是前 70% 的历史，后 30% 才是真检验；"
        "两边夏普的落差就是这个做法的真实成本，落差越大越接近事后挑幸存者。",
        "2. 篮子数量少（个位数到十几只）时，任何参数差异都在误差范围里 —— "
        "此时应该看**同一只标的在两配置下的后段表现是否方向一致**，而不是看中位数差几位小数。",
        "3. 若你想把「有效标的」固化进实盘，必须写清**可实时执行的入选规则**"
        "（例如「前 3 年夏普 > 买入持有」每季度重算），否则就变成用全样本挑标的事后拟合。",
        "",
        "> 机械规则输出，**非投资建议**。",
    ]

    with open(os.path.join(OUT, "_basket_select_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("报告:", os.path.join(OUT, "_basket_select_report.md"))
    print("明细:", os.path.join(OUT, "_basket_select_results.jsonl"))


if __name__ == "__main__":
    main()
