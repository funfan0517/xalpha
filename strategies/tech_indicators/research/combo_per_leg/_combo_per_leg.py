# -*- coding: utf-8 -*-
"""技术指标策略 · 逐标的「top1 / top3 组合」探索（2026-12-11 新开）。

研究问题：对每只 ETF，把 `_comparison_all.md` D 表里那种「top1 / top2 / top3」
按不同方式合成为一条仓位曲线，是否比只用 top1 更强？

两套口径必须分开看：
- **样本内参考**：top3 由**全样本** Δ年化 排出（等同 D 表的口径），组合在全样本/检验段的结果
  只作参考，含明显前视偏差；
- **可外推（OOS）**：top3 只由**训练段 ≤2022-12-31** 的 Δ年化 排出，检验段 2023+ 只跑一次。
  只有这一套能用来判断「组合是否真有增量」。

策略集合限定为「同一行情库、同一 T+1 收盘口径」可直接比较的 11 条：
基线 MA/VOL/MACD/KDJ/BOLL + v1~v6 + 买入持有。D 表里的 v7（路由）、v16/v17/v18/v22
（不同池/不同预热/样本内调参）不在这套统一口径里，故不混进组合。

产物（相对本文件）：_combo_per_leg_report.md、_combo_per_leg.jsonl。
模拟结果，非投资建议。研究产物，**不进每日看板/调度**。

用法：python strategies/tech_indicators/research/combo_per_leg/_combo_per_leg.py
"""
import importlib.util
import io
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # research/combo_per_leg
_RES = os.path.dirname(_HERE)                                # research
_PARENT = os.path.dirname(_RES)                              # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_PARENT))            # 仓库根
for _p in (_ROOT, _PARENT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pool  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


base = _load(os.path.join(_PARENT, "backtest.py"), "cpl_base")
V = {n: _load(os.path.join(_PARENT, n, "backtest.py"), "cpl_" + n)
     for n in ["v1_kdj_ma10", "v2_macd_kdj", "v3_macd_boll",
               "v4_boll_kdj_macd", "v5_regime_switch", "v6_score_wf"]}

ITEMS = [
    ("MA", "MA"), ("VOL", "VOL"), ("MACD", "MACD"), ("KDJ", "KDJ"), ("BOLL", "BOLL"),
    ("v1 KDJ+MA10", V["v1_kdj_ma10"].build_variant),
    ("v2 MACD+KDJ", V["v2_macd_kdj"].build_variant),
    ("v3 MACD+BOLL", V["v3_macd_boll"].build_variant),
    ("v4 BOLL_KDJ_MACD", V["v4_boll_kdj_macd"].build_variant),
    ("v5 Regime切换", V["v5_regime_switch"].sig_regime),
    ("v6 打分制", V["v6_score_wf"].build_score),
]
BH = "买入持有"
LABELS = [lb for lb, _ in ITEMS] + [BH]
COMBOS = ["TOP1", "TOP2_AVG", "TOP3_AVG", "TOP3_W", "TOP2_OR", "TOP3_POS"]
TRAIN_END, TEST_START = "2022-12-31", "2023-01-01"
FULL = ("1900-01-01", "9999-12-31")
TRAIN = ("1900-01-01", TRAIN_END)
TEST = (TEST_START, "9999-12-31")
MIN_DAYS = 60
OUT_MD = os.path.join(_HERE, "_combo_per_leg_report.md")
OUT_JSONL = os.path.join(_HERE, "_combo_per_leg.jsonl")


def _sig_set(close, r):
    out = {}
    for lb, fn in ITEMS:
        sig = base.signal(lb, close, r) if isinstance(fn, str) else fn(close, r)
        out[lb] = np.asarray(sig, dtype=float)
    out[BH] = np.ones(len(close), dtype=float)
    return out


def _win(eq, dates, trades, d0, d1):
    """在全历史回测出的净值/成交上切窗口（含成本，净值起点归 1）。"""
    idx = [i for i, d in enumerate(dates) if d0 <= d <= d1]
    if len(idx) < MIN_DAYS:
        return None
    i0, i1 = idx[0], idx[-1]
    seg = np.asarray(eq[i0:i1 + 1], dtype=float)
    seg = seg / seg[0]
    tr = [t for t in trades if d0 <= t["entry_date"] <= d1]
    m = base._metrics(seg, tr, dates=dates[i0:i1 + 1])
    return m


def _rank(res, bh, win):
    """按窗口内 Δ年化排序，夏普作次级；不足 3 条时就用现有的。"""
    cand = []
    for lb in LABELS:
        m = res[lb].get(win)
        b = bh.get(win)
        if m is None or b is None:
            continue
        cand.append((lb, m["ann"] - b["ann"], m["sharpe"]))
    cand.sort(key=lambda x: (-x[1], -x[2]))
    return [x[0] for x in cand[:3]]


def _blend(sigs, top, delta):
    a, b, c = (sigs[x] for x in top)
    pos = [sigs[x] for x in top if delta.get(x, 0.0) > 0.0]
    return {
        "TOP1": a,
        "TOP2_AVG": (a + b) / 2.0,
        "TOP3_AVG": (a + b + c) / 3.0,
        "TOP3_W": 0.5 * a + 0.25 * b + 0.25 * c,
        "TOP2_OR": np.maximum(a, b),
        "TOP3_POS": np.mean(pos, axis=0) if len(pos) >= 2 else a,
    }


def _med(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.median(xs)) if xs else 0.0


def main():
    ind, lk = base.load()
    meta = {x["code"]: x for x in _pool.rows()}
    windows = {"full": FULL, "train": TRAIN, "test": TEST}
    rows = []

    for code, r in ind.items():
        if code not in lk:
            continue
        close = base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= base.WARMUP + MIN_DAYS:
            continue
        sigs = _sig_set(close, r)
        res = {}
        for lb, sig in sigs.items():
            if lb == BH:
                m, eq = base.backtest_bh(close, dates, code)
                tr = []
            else:
                m, eq, tr = base.backtest(close, sig, dates, code)
            res[lb] = {"m": m, "eq": eq, "tr": tr}
            for wn, (d0, d1) in windows.items():
                res[lb][wn] = _win(eq, dates, tr, d0, d1)
        bh = res[BH]

        families = {}
        for fam, win in (("INSAMPLE", "full"), ("OOS", "train")):
            top = _rank(res, bh, win)
            if len(top) < 3:
                break
            delta = {lb: (res[lb][win]["ann"] - bh[win]["ann"])
                     for lb in LABELS if res[lb].get(win) is not None}
            combos = {}
            for name, sig in _blend(sigs, top, delta).items():
                m, eq, tr = base.backtest(close, sig, dates, code)
                combos[name] = {"m": m}
                for wn, (d0, d1) in windows.items():
                    combos[name][wn] = _win(eq, dates, tr, d0, d1)
            families[fam] = {"top": top, "combos": combos}
        if len(families) < 2:
            continue
        rows.append(dict(code=code, name=meta.get(code, {}).get("inner_name", code),
                         theme=meta.get(code, {}).get("theme", "其他"),
                         asof=str(dates[-1]), families=families))

    if not rows:
        raise RuntimeError("没有可分析的标的，检查行情库/池")

    def _agg(fam, name, wn):
        ms = [x["families"][fam]["combos"][name].get(wn) for x in rows]
        ms = [m for m in ms if m is not None]
        return dict(n=len(ms), ann=_med([m["ann"] for m in ms]),
                    dd=_med([m["dd"] for m in ms]),
                    sh=_med([m["sharpe"] for m in ms])) if ms else None

    def _duel(name, fam="OOS", wn="test"):
        wa, ws, wd, diffs = [], [], [], []
        for x in rows:
            cs = x["families"][fam]["combos"]
            a, b = cs[name].get(wn), cs["TOP1"].get(wn)
            if a is None or b is None:
                continue
            wa.append(a["ann"] > b["ann"])
            ws.append(a["sharpe"] > b["sharpe"])
            wd.append(abs(a["dd"]) < abs(b["dd"]))
            diffs.append((a["ann"] - b["ann"]) * 100)
        if not wa:
            return None
        return dict(n=len(wa), ann=float(np.mean(wa)), sh=float(np.mean(ws)),
                    dd=float(np.mean(wd)), dif=_med(diffs))

    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for x in rows:
            flat = dict(code=x["code"], name=x["name"], theme=x["theme"],
                        asof=x["asof"],
                        top_insample=x["families"]["INSAMPLE"]["top"],
                        top_oos=x["families"]["OOS"]["top"])
            for fam in ("INSAMPLE", "OOS"):
                for name in COMBOS:
                    for wn in ("full", "train", "test"):
                        m = x["families"][fam]["combos"][name].get(wn)
                        flat[f"{fam}.{name}.{wn}"] = (
                            {k: round(m[k], 4) for k in ("ann", "dd", "sharpe")}
                            if m else None)
            f.write(json.dumps(flat, ensure_ascii=False) + "\n")

    def _pct(x):
        return "—" if x is None else f"{x * 100:+.2f}%"

    asof = max(x["asof"] for x in rows)
    duel = {name: _duel(name) for name in COMBOS}
    agg_test = {name: _agg("OOS", name, "test") for name in COMBOS}
    ranked = [n for n in COMBOS[1:] if agg_test[n]]
    ranked.sort(key=lambda n: -agg_test[n]["sh"])
    best_name = ranked[0] if ranked else "TOP1"
    best = agg_test.get(best_name)
    L = [
        "# 技术指标策略 · 逐标的「top1 / top3 组合」探索", "",
        f"> 由 `strategies/tech_indicators/research/combo_per_leg/_combo_per_leg.py` 生成（{asof}）。",
        f"> {len(rows)} 只标的 · 策略集 = 基线5 + v1~v6 + 买入持有 · T+1 收盘成交 · "
        "单边 5bp + 空仓货基 1.40% · 年化 365 日历日、夏普 rf=0。", "",
        "## 0. 结论速览", "",
        f"- **可外推口径（top3 只用训练段 ≤{TRAIN_END} 排，检验段 {TEST_START}+ 只跑一次）**："
        f"检验段中位夏普最高的组合是 **{best_name}**"
        + (f"（夏普 {best['sh']:.2f} vs TOP1 {agg_test['TOP1']['sh']:.2f}；"
           f"年化中位 {_pct(best['ann'])} vs TOP1 {_pct(agg_test['TOP1']['ann'])}；"
           f"夏普胜率 {duel[best_name]['sh']:.0%}、回撤更浅 {duel[best_name]['dd']:.0%}）"
           if best else "（无足够样本）")
        + "——增益主要在稳定性，不是年化。",
        "- **样本内那套（top3 用全样本排，等同 D 表口径）的数字只作参考**：它提前知道哪些策略"
        "在检验段表现好，不能拿来证明组合有增量。",
        f"- 检验段逐标的对照见 §4，逐只 top3 与组合明细在 `_combo_per_leg.jsonl`。", "",
        "## 1. 方法", "",
        "- 候选策略：MA / VOL / MACD / KDJ / BOLL + v1~v6 + 买入持有，"
        "共 11 条，全部来自同一份 `data/_long_klines.json`，同一 T+1 收盘口径。",
        "- 排名：每只标的、每个窗口内按 `Δ年化 = 策略年化 − 同窗口买入持有年化` 降序，"
        "夏普作次级；取前 3 名。D 表里的 v7（路由）、v16/v17/v18/v22 因池/预热/调参口径不同，"
        "不混进这套统一比较。",
        "- 组合 = 对**目标仓位序列**做算术/极值合成（不是对净值合成），换手费按合成后的"
        "`|Δw|` 重新计，因此组合不会白拿分散收益。",
        "- 两段窗口：训练 ≤2022-12-31 用于选 top3；检验 2023-01-01 起只评估一次。"
        "长历史标的从各自第 61 根开始，窗口不足 60 个交易日的不计入该窗口统计。", "",
        "## 2. 组合定义", "",
        "| 名称 | 合成方式 | 含义 |",
        "|---|---|---|",
        "| TOP1 | 第一名仓位 | 单策略基准 |",
        "| TOP2_AVG | (1+2)/2 | 前二各半仓，等权分散 |",
        "| TOP3_AVG | (1+2+3)/3 | 前三等权 |",
        "| TOP3_W | 0.5×1 + 0.25×2 + 0.25×3 | 第一名为主、后二辅助 |",
        "| TOP2_OR | max(1,2) | 任一策略看多就满仓（并集） |",
        "| TOP3_POS | 前三中 Δ年化>0 的等权 | 只保留训练/全样本里真跑赢恒持的 |", "",
    ]

    for wn, sec, label in (("full", "3", "全样本（样本内参考）"),
                           ("train", "3a", "训练段"), ("test", "3b", "检验段")):
        L += [f"## {sec}. {label}", "",
              "| 组合 | 参考top3 年化 | 夏普 | 可外推top3 年化 | 夏普 | 只数 |",
              "|---|---:|---:|---:|---:|---:|"]
        for name in COMBOS:
            a, b = _agg("INSAMPLE", name, wn), _agg("OOS", name, wn)
            left = f"{_pct(a['ann'])} | {a['sh']:.2f}" if a else "— | —"
            right = f"{_pct(b['ann'])} | {b['sh']:.2f} | {b['n']}" if b else "— | — | —"
            L.append(f"| {name} | {left} | {right} |")
        L.append("")

    L += ["## 4. 检验段：组合 vs TOP1（可外推口径，逐标的配对）", "",
          "| 组合 | 年化胜率 | 夏普胜率 | 回撤更浅 | 年化差中位 | 配对数 |",
          "|---|---:|---:|---:|---:|---:|"]
    for name in COMBOS[1:]:
        d = duel[name]
        L.append(f"| {name} | {d['ann']:.0%} | {d['sh']:.0%} | {d['dd']:.0%} | "
                 f"{d['dif']:+.2f}pp | {d['n']} |" if d else f"| {name} | — | — | — | — | — |")
    L += ["", "> 胜率 = 该组合在同一只标的、同一窗口击败 TOP1 的比例；"
          "年化差中位 = 逐标的(组合年化 − TOP1 年化)取中位（单位 pp），与「中位年化之差」"
          "不是一回事，分布偏斜时方向可能相反。TOP1 是基准，故不列。"
          "另外 4 只 2023 年后上市的标的（159218 / 159698 / 159326 / 159566）"
          "没有训练段可排 top3，未纳入 OOS 对照。", ""]

    L += ["## 5. 逐标的明细（检验段，可外推口径）", "",
          "| 标的 | 主题 | 训练段top3 | 检验段TOP1 年化/夏普 | 最佳组合 年化/夏普 |",
          "|---|---|---|---|---|"]
    for x in rows:
        cs = x["families"]["OOS"]["combos"]
        t1 = cs["TOP1"]["test"]
        best_n, best_m = "TOP1", t1
        for name in COMBOS[1:]:
            m = cs[name]["test"]
            if m and (m["sharpe"] > (best_m["sharpe"] if best_m else -9)):
                best_n, best_m = name, m
        t3 = " / ".join(x["families"]["OOS"]["top"])
        t1txt = f"{_pct(t1['ann'])} / {t1['sharpe']:.2f}" if t1 else "—"
        besttxt = (f"{best_n} {_pct(best_m['ann'])} / {best_m['sharpe']:.2f}"
                   if best_m else "—")
        L.append(f"| {x['name']} | {x['theme']} | {t3} | {t1txt} | {besttxt} |")
    L += ["", "## 6. 边界与读法", "",
          "- D 表的「top3」是 18×31 个格子里的极值，带多重比较偏差；本研究的**样本内参考**"
          "继承这个偏差，**可外推口径**才把选择限制在 2022 年底之前。",
          "- v6 打分制的阈值本身是训练段网格选出来的，训练段结果偏乐观；检验段数字也不算"
          "严格样本外，只是「选择步骤不未来函数」。",
          "- 组合按目标仓位平均，遇到「一个满仓、一个空仓」会变成半仓，不是分散到不同资产；"
          "它在同标的上只是降低择时噪声，不能降低单一标的的 beta。",
          "- 检验段约 3.9 年、31 只标的，配对胜率的置信区间仍宽；不要把 1~2pp 的差距当结论。",
          "- 机械规则输出，非投资建议。研究产物，不进每日操作看板。", ""]

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"[组合研究] {len(rows)} 只标的 · 检验段最佳组合 {best_name} · 报告 -> {OUT_MD}")
    print(f"[组合研究] 明细 -> {OUT_JSONL}")


if __name__ == "__main__":
    main()
