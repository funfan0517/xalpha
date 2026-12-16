# -*- coding: utf-8 -*-
"""技术指标策略 · 逐标的「top1 / top3 组合」探索（2026-12-11 新开）。

研究问题：对每只 ETF，把 `_comparison_all.md` D 表里那种「top1 / top2 / top3」
按不同方式合成为一条仓位曲线，是否比只用 top1 更强？
另按用户要求加入波动层族（**引用 `v20_vol_layer/vol_layer.py` 的自适应波动层**，
逐标的 `TV_BY_LEG` 两档 + ER20 滞回 + 10pp/5日死区；本脚本只取它算出的目标仓位序列，
回测仍统一走 `base.backtest`）：纯波动层、固定 TV20 对照，以及「方向 × 波动层」的交叉档。

两套口径必须分开看：
- **样本内参考**：top3 由**全样本** Δ年化 排出（等同 D 表的口径），组合在全样本/检验段的结果
  只作参考，含明显前视偏差；
- **可外推（OOS）**：top3 只由**训练段 ≤2022-12-31** 的 Δ年化 排出，检验段 2023+ 只跑一次。
  只有这一套能用来判断「组合是否真有增量」。

候选策略集合（2026-12-11 用户指定，**9 条**）：
v2 MACD+KDJ / v3 MACD+BOLL / v4 BOLL_KDJ_MACD / v6 打分制 / v7 风格路由 /
v11 MA / v13 MACD / v17 八态 / v22 布林+RSI。买入持有只作 Δ年化基准，不参与排名。

口径说明（用户 2026-12-11 要求「强行统一接口、接受口径差异」）：
- v2/v3/v4/v6 走各自 `build_variant/build_score(close, r)`，与家族引擎同库同预热；
- v11/v13 就是基线的 MA/MACD（`base.signal`），同库同预热；
- v7 用其固定风格路由表 `ROUTE`（风格→策略），逐标的按 `style` 取对应 sig；ROUTE 是人工先验、
  不看检验段收益，但它的官方分期是 2023/2024，与本研究 2022/2023 不同 —— 报告标注；
- v17 把八态判定接到**统一行情库**（close 取自 `_long_klines.json`，volume 取自
  `_indicators_hist.json`），不再读自有 `_etf_cv_klines.json`；预热仍是 v17 的 270 根
  （前 270 根 sig=0），与本研究 60 根不一致 —— 报告标注；
- v22 把买卖点 + 3 年上市过滤 + 90 根超时复刻成逐日 0/1 仓位，指标自算（RSI20 去止损）；
  预热 22 根、上市 3 年内空仓，与本研究口径不一致 —— 报告标注。
所有候选统一走 `base.backtest(close, sig, dates, code)`（T+1 收盘成交、5bp + 货基 1.40%、
365 日历日），**信号生成口径的差异如实标注，不假装同口径**。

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
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # research/combo_per_leg
_RES = os.path.dirname(_HERE)                                # research
_PARENT = os.path.dirname(_RES)                              # strategies/tech_indicators
_STRAT = os.path.dirname(_PARENT)                            # strategies/
_ROOT = os.path.dirname(os.path.dirname(_PARENT))            # 仓库根
for _p in (_ROOT, _PARENT, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pool  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_BARE = ("data", "rule", "engine", "backtest", "vdata", "_exec_gate")


def _isolated_load(path, name, pre=None):
    """隔离加载带裸模块名依赖的策略（仓库有 5 个 data.py + 多个 rule.py）。

    清掉裸名 -> 按 `pre` 注入指定依赖 -> 加载 -> 恢复原状；模块对象内部持有的引用不受影响。
    sys.path 也一并恢复，避免被加载模块的顺序插入污染后续的裸名解析。
    """
    saved = {k: sys.modules.get(k) for k in _BARE}
    saved_path = list(sys.path)
    for k in _BARE:
        sys.modules.pop(k, None)
    for nm, mod in (pre or {}).items():
        sys.modules[nm] = mod
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    finally:
        for k in _BARE:
            v = saved.get(k)
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.path[:] = saved_path


base = _load(os.path.join(_PARENT, "backtest.py"), "cpl_base")
V = {n: _load(os.path.join(_PARENT, n, "backtest.py"), "cpl_" + n)
     for n in ["v2_macd_kdj", "v3_macd_boll", "v4_boll_kdj_macd", "v6_score_wf"]}
V7 = _isolated_load(os.path.join(_PARENT, "v7_style_route", "backtest.py"), "cpl_v7")
V17_RULE = _isolated_load(os.path.join(_PARENT, "v17_octo_trend", "rule.py"), "cpl_v17_rule")
V17_ENG = _isolated_load(os.path.join(_PARENT, "v17_octo_trend", "engine.py"),
                         "cpl_v17_engine", pre={"rule": V17_RULE})
V22_DATA = _isolated_load(os.path.join(_PARENT, "v22_boll_rsi_reversion", "data.py"), "cpl_v22_data")
V22_ENG = _isolated_load(os.path.join(_PARENT, "v22_boll_rsi_reversion", "engine.py"),
                         "cpl_v22_engine", pre={"data": V22_DATA})
# V20 自适应波动层（规则权威源）：注入它自己的 data/rule/engine，避免裸名撞到家族其他模块
_V20 = os.path.join(_PARENT, "v20_vol_layer")
V20_RULE = _isolated_load(os.path.join(_V20, "rule.py"), "cpl_v20_rule")
V20_ENG = _isolated_load(os.path.join(_V20, "engine.py"), "cpl_v20_engine",
                         pre={"rule": V20_RULE})
V20_DATA = _isolated_load(os.path.join(_V20, "data.py"), "cpl_v20_data",
                          pre={"rule": V20_RULE})
V20_VL = _isolated_load(os.path.join(_V20, "vol_layer.py"), "cpl_v20_vl",
                        pre={"data": V20_DATA, "rule": V20_RULE, "engine": V20_ENG})

BH = "买入持有"
V7_ROUTE = V7.ROUTE
V7_META = V7.load_meta()
LABELS = ["v2 MACD+KDJ", "v3 MACD+BOLL", "v4 BOLL_KDJ_MACD", "v6 打分制",
          "v7 风格路由", "v11 MA", "v13 MACD", "v17 八态", "v22 布林RSI"]
COMBOS = ["TOP1", "TOP2_AVG", "TOP3_AVG", "TOP3_W", "TOP2_OR", "TOP3_POS",
          "TOP3_ALL", "TOP3_MAJ",
          "VL_ONLY", "VL_FIX20",
          "TOP1_VL", "TOP2_AVG_VL", "TOP3_AVG_VL", "TOP3_W_VL", "TOP2_OR_VL",
          "TOP3_POS_VL", "TOP3_ALL_VL", "TOP3_MAJ_VL"]
# 波动层参数：规则本体直接引用 v20_vol_layer/vol_layer.py（ER20 0.40/0.30 + vol20 +
# 10pp/5日死区；TV 逐标的覆盖见其 `TV_BY_LEG`，22 只已扫档、其余 9 只全局 20%/10%）。
# 本研究只借用它的目标仓位序列；价格同为家族 `_long_klines.json`，回测统一走 base.backtest。
TRAIN_END, TEST_START = "2022-12-31", "2023-01-01"
FULL = ("1900-01-01", "9999-12-31")
TRAIN = ("1900-01-01", TRAIN_END)
TEST = (TEST_START, "9999-12-31")
MIN_DAYS = 60
OUT_MD = os.path.join(_HERE, "_combo_per_leg_report.md")
OUT_JSONL = os.path.join(_HERE, "_combo_per_leg.jsonl")


def _v7_sig(close, r, code):
    """v7 风格路由：逐标的按 style 取固定路由策略的 sig（无未来函数）。"""
    style = V7_META.get(code, {}).get("style", "其他")
    lb = V7_ROUTE.get(style, "MACD")
    if lb == BH:
        return np.ones(len(close), dtype=float)
    if lb in ("MA", "VOL", "MACD", "KDJ", "BOLL"):
        return base.signal(lb, close, r)
    return V["v3_macd_boll"].build_variant(close, r)


def _v17_sig(close, r, code, dates):
    """v17 八态：接到统一行情库（close/volume 都来自 combo 的 r），预热仍 270 根。"""
    vol = base._arr(r.get("volume", [np.nan] * len(close)))
    df = pd.DataFrame({"close": np.asarray(close, dtype=float), "volume": vol},
                      index=pd.to_datetime(dates))
    p = V17_RULE.params(code)
    ind = V17_ENG.indicators(df, p)
    cx = V17_ENG.classify(ind, p)
    w = V17_ENG.positions(cx["state"], cap_map=V17_RULE.cap_map(code))
    cfg = V17_RULE.vol_layer_of(code)
    if cfg:
        w = V17_ENG.vol_layer(df, w, cfg)
    return np.nan_to_num(np.asarray(w, dtype=float), nan=0.0)


def _v22_sig(close, r, code, dates):
    """v22 布林+RSI：把买卖点 + 3 年上市过滤 + 90 根超时复刻成逐日 0/1 仓位。"""
    p = V22_ENG.PARAMS
    s = pd.Series(np.asarray(close, dtype=float))
    ind = V22_ENG.indicators(s, p)
    buy, sell = ind["buy"].to_numpy(), ind["sell"].to_numpy()
    n = len(close)
    warm = max(int(p["boll_win"]), int(p["rsi_win"])) + 2
    dt = pd.to_datetime(dates)
    list_ok = dt[0] + pd.DateOffset(years=int(p["list_years"]))
    sig = np.zeros(n, dtype=float)
    pos, entry = False, -1
    for t in range(warm, n - 1):
        if dt[t] < list_ok:
            continue
        if not pos:
            if bool(buy[t]):
                pos, entry = True, t
        elif bool(sell[t]) or (t - entry) >= int(p["timeout"]):
            pos = False
        sig[t] = 1.0 if pos else 0.0
    return sig


def _sig_set(close, r, code, dates):
    """9 条候选的逐日目标仓位 + 买入持有基准。"""
    out = {
        "v2 MACD+KDJ": V["v2_macd_kdj"].build_variant(close, r),
        "v3 MACD+BOLL": V["v3_macd_boll"].build_variant(close, r),
        "v4 BOLL_KDJ_MACD": V["v4_boll_kdj_macd"].build_variant(close, r),
        "v6 打分制": V["v6_score_wf"].build_score(close, r),
        "v7 风格路由": _v7_sig(close, r, code),
        "v11 MA": base.signal("MA", close, r),
        "v13 MACD": base.signal("MACD", close, r),
        "v17 八态": _v17_sig(close, r, code, dates),
        "v22 布林RSI": _v22_sig(close, r, code, dates),
    }
    out = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    out[BH] = np.ones(len(close), dtype=float)
    return out


def _vol_layer(code, dates, adaptive=True):
    """引用 v20_vol_layer 的自适应波动层 -> 与 `dates` 对齐的目标仓位序列。

    自适应档 = `target_raw(code)`（逐标的 TV_BY_LEG + ER20 滞回 + 10pp/5日死区）；
    adaptive=False = 固定 TV20 对照（ADAPTIVE=False + 清空逐标的覆盖，仍保留 10pp 死区、无时间死区）。
    """
    if adaptive:
        p = V20_VL.params()
    else:
        p = V20_VL.params(ADAPTIVE=False, TV=0.20, TV_BY_LEG={})
    raw = V20_VL.target_raw(code, p)
    idx = pd.to_datetime(dates)
    s = raw.reindex(idx).ffill().fillna(1.0)
    return np.clip(s.to_numpy(dtype=float), 0.0, 1.0)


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
    # 近乎空仓的策略净值是一条纯货基直线，std 只剩浮点噪声 -> 夏普会爆到天文数字；
    # 这种「无波动的夏普」没有横比意义，置 0（只在本研究内处理，不动共享 _cost.py）。
    if m["vol"] < 1e-8:
        m["sharpe"] = 0.0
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


def _blend(sigs, top, delta, vl_ad, vl_fix):
    a, b, c = (sigs[x] for x in top)
    pos = [sigs[x] for x in top if delta.get(x, 0.0) > 0.0]
    n_pos = len(pos)
    if n_pos:
        votes = np.sum([(s > 0).astype(float) for s in pos], axis=0)  # 看多票数
        all_vote = (votes >= n_pos).astype(float)                     # 全过才看多
        maj_vote = (votes >= n_pos / 2.0).astype(float)               # 过半（含一半）看多
    else:  # 前三里没有 Δ年化>0 的策略 -> 两只投票组合都空仓
        all_vote = maj_vote = np.zeros(len(a), dtype=float)
    pos_avg = np.mean(pos, axis=0) if n_pos >= 2 else a
    top3_w = 0.5 * a + 0.25 * b + 0.25 * c
    top2_or = np.maximum(a, b)
    return {
        "TOP1": a,
        "TOP2_AVG": (a + b) / 2.0,
        "TOP3_AVG": (a + b + c) / 3.0,
        "TOP3_W": top3_w,
        "TOP2_OR": top2_or,
        "TOP3_POS": pos_avg,
        "TOP3_ALL": all_vote,
        "TOP3_MAJ": maj_vote,
        "VL_ONLY": vl_ad,                              # 纯波动层（v20 ER 自适应），无方向
        "VL_FIX20": vl_fix,                            # 纯波动层（固定 TV20）对照
        "TOP1_VL": a * vl_ad,                          # 方向 × 波动层：top1 仓位再乘风险预算
        "TOP2_AVG_VL": (a + b) / 2.0 * vl_ad,
        "TOP3_AVG_VL": (a + b + c) / 3.0 * vl_ad,
        "TOP3_W_VL": top3_w * vl_ad,
        "TOP2_OR_VL": top2_or * vl_ad,
        "TOP3_POS_VL": pos_avg * vl_ad,
        "TOP3_ALL_VL": all_vote * vl_ad,
        "TOP3_MAJ_VL": maj_vote * vl_ad,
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
        sigs = _sig_set(close, r, code, dates)
        vl_ad, vl_fix = (_vol_layer(code, dates, adaptive=True),
                         _vol_layer(code, dates, adaptive=False))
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
            for name, sig in _blend(sigs, top, delta, vl_ad, vl_fix).items():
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
        f"> {len(rows)} 只标的 · 候选 = v2/v3/v4/v6/v7/v11/v13/v17/v22（买入持有只作 Δ年化基准）· "
        "统一走 T+1 收盘成交 · 单边 5bp + 空仓货基 1.40% · 年化 365 日历日、夏普 rf=0。", "",
        "## 0. 结论速览", "",
        f"- **可外推口径（top3 只用训练段 ≤{TRAIN_END} 排，检验段 {TEST_START}+ 只跑一次）**："
        f"检验段中位夏普最高的组合是 **{best_name}**"
        + (f"（夏普 {best['sh']:.2f} vs TOP1 {agg_test['TOP1']['sh']:.2f}；"
           f"年化中位 {_pct(best['ann'])} vs TOP1 {_pct(agg_test['TOP1']['ann'])}；"
           f"夏普胜率 {duel[best_name]['sh']:.0%}、回撤更浅 {duel[best_name]['dd']:.0%}）"
           if best else "（无足够样本）")
        + "——增益主要在稳定性，不是年化。",
        "- **样本内那套（top3 用全样本排）的数字只作参考**：它提前知道哪些策略"
        "在检验段表现好，不能拿来证明组合有增量。",
        f"- 检验段逐标的对照见 §4，逐只 top3 与组合明细在 `_combo_per_leg.jsonl`。", "",
        "## 1. 方法", "",
        "- 候选：v2 MACD+KDJ / v3 MACD+BOLL / v4 BOLL_KDJ_MACD / v6 打分制 / v7 风格路由 / "
        "v11 MA / v13 MACD / v17 八态 / v22 布林+RSI，共 9 条；买入持有只作 Δ年化基准，不参与排名。",
        "- 排名：每只标的、每个窗口内按 `Δ年化 = 策略年化 − 同窗口买入持有年化` 降序，"
        "夏普作次级；取前 3 名。",
        "- 组合 = 对**目标仓位序列**做算术/极值合成（不是对净值合成），换手费按合成后的"
        "`|Δw|` 重新计，因此组合不会白拿分散收益。",
        "- 两段窗口：训练 ≤2022-12-31 用于选 top3；检验 2023-01-01 起只评估一次。"
        "长历史标的从各自第 61 根开始，窗口不足 60 个交易日的不计入该窗口统计。",
        "- 波动层：引用 `strategies/tech_indicators/v20_vol_layer/vol_layer.py` 的自适应波动层"
        "（规则权威源）—— `仓位 = min(1, TV(ER)/vol20)`：ER(20)≥0.40 切趋势档、≤0.30 切震荡档"
        "（中间滞回），TV 逐标的见其 `TV_BY_LEG`（22 只已扫档覆盖、其余 9 只用全局 20%/10%），"
        "幅度 10pp + 时间 5 日死区；ER 只判路径效率不判涨跌。8 个方向组合全部提供 `*_VL` 叠加档"
        "（另有 VL_ONLY / VL_FIX20 纯波动层对照）。本研究只借用 v20 的目标仓位序列，"
        "回测仍统一走 `base.backtest`（t+1 收盘、5bp、365 日历日）；v20 自身报告用 0.1% 成本与 "
        "252 日年化，数字不可直接横比。", "",
        "## 2. 组合定义", "",
        "| 名称 | 合成方式 | 含义 |",
        "|---|---|---|",
        "| TOP1 | 第一名仓位 | 单策略基准 |",
        "| TOP2_AVG | (1+2)/2 | 前二各半仓，等权分散 |",
        "| TOP3_AVG | (1+2+3)/3 | 前三等权 |",
        "| TOP3_W | 0.5×1 + 0.25×2 + 0.25×3 | 第一名为主、后二辅助 |",
        "| TOP2_OR | max(1,2) | 任一策略看多就满仓（并集） |",
        "| TOP3_POS | 前三中 Δ年化>0 的等权 | 只保留训练/全样本里真跑赢恒持的 |",
        "| TOP3_ALL | 前三中 Δ年化>0 者全部看多才满仓，否则空仓 | 一票否决（全过才做多） |",
        "| TOP3_MAJ | 前三中 Δ年化>0 者过半看多就满仓，否则空仓 | 多数决，恰好一半也算通过 |",
        "| VL_ONLY | min(1, TV(ER)/vol20)，TV 取 v20 逐标的 `TV_BY_LEG` | 纯 v20 自适应波动层，无方向门 |",
        "| VL_FIX20 | min(1, 20%/vol20) | 固定 TV20 波动层对照（无 ER、无逐标的覆盖；含 10pp 幅度死区、无时间死区） |",
        "| TOP1_VL | top1 仓位 × VL_ONLY | 方向 × 风险预算：看多时再按波动压仓 |",
        "| TOP2_AVG_VL | TOP2_AVG × VL_ONLY | 前二各半仓后再过波动层 |",
        "| TOP3_AVG_VL | TOP3_AVG × VL_ONLY | 前三等权后再过波动层 |",
        "| TOP3_W_VL | TOP3_W × VL_ONLY | 第一名加权后再过波动层 |",
        "| TOP2_OR_VL | TOP2_OR × VL_ONLY | 前二并集后再过波动层 |",
        "| TOP3_POS_VL | TOP3_POS × VL_ONLY | Δ年化>0 者等权后再过波动层 |",
        "| TOP3_ALL_VL | TOP3_ALL × VL_ONLY | 全过看多后再过波动层 |",
        "| TOP3_MAJ_VL | TOP3_MAJ × VL_ONLY | 过半看多后再过波动层 |", "",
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
          "训练段不足 60 个交易日的标的（多为近年上市）未纳入 OOS 对照。", ""]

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
          "- **口径差异（用户 2026-12-11 要求强行统一接口，如实标注）**："
          "v7 的 `ROUTE` 是人工先验的风格→策略映射（不看检验段收益），但其官方分期是 "
          "2023/2024，与本研究 2022/2023 不同；v17 的八态判定被接到统一行情库"
          "（close + volume 均取自家族库），预热仍是 270 根、前 270 根 sig=0（早期空仓，"
          "Δ年化被压低）；v22 的买卖点按家族库自算，预热 22 根、上市 3 年内空仓、90 根超时。"
          "这三条与其它候选**不是严格同口径**，排名与组合结果只作探索，不能当严格横比。",
          "- v6 打分制的阈值本身是训练段网格选出来的，训练段结果偏乐观；检验段数字也不算"
          "严格样本外，只是「选择步骤不未来函数」。",
          "- 组合按目标仓位平均，遇到「一个满仓、一个空仓」会变成半仓，不是分散到不同资产；"
          "它在同标的上只是降低择时噪声，不能降低单一标的的 beta。",
          "- TOP3_ALL / TOP3_MAJ 是**仓位投票**：只看前三里 Δ年化>0 的策略，把「目标仓位>0」"
          "当作一票看多；前者全票通过才满仓、后者过半（含恰好一半）就满仓，否则空仓。若前三里"
          "没有 Δ年化>0 者，两者都空仓；只剩 1 者时两者都等同该策略本身。与 TOP3_POS 的连续"
          "仓位平均口径不同 —— 投票输出 0/1 全进全出。",
          "- 波动层族（纯波动层 2 档 + 方向×波动层 8 档）引用 `v20_vol_layer` 的规则本体"
          "（逐标的 `TV_BY_LEG` + ER20 滞回 + 10pp/5日死区），只借用其目标仓位序列；回测仍走"
          "本研究统一的 `base.backtest`（5bp、365 日历日、夏普 rf=0），而 v20 自身用 0.1% 成本与 "
          "252 日年化，故数字不能与 v20 报告逐位对照，只作「方向 × 风险预算」的方向性探索。"
          "VL_ONLY / VL_FIX20 无涨跌方向，只压仓；全部 8 个方向组合（TOP1 / TOP2_AVG / TOP3_AVG / "
          "TOP3_W / TOP2_OR / TOP3_POS / TOP3_ALL / TOP3_MAJ）都有对应的 `*_VL` 叠加档"
          "（方向仓位再乘波动层，看多时仍按 vol20 压仓，空仓时乘完仍空仓）。",
          "- 配对胜率的置信区间仍宽；不要把 1~2pp 的差距当结论。",
          "- 机械规则输出，非投资建议。研究产物，不进每日操作看板。", ""]

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"[组合研究] {len(rows)} 只标的 · 检验段最佳组合 {best_name} · 报告 -> {OUT_MD}")
    print(f"[组合研究] 明细 -> {OUT_JSONL}")


if __name__ == "__main__":
    main()
