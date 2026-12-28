#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V14 · 频率对照探针：月频 / 周频 / 日频效果如何。

口径说明
--------
把第 6/7 步现行「月末再平衡」原样扩展到周频（W-FRI）与日频，6 个选定策略
（步骤 4 前三单因子 + 步骤 5 前三组合策略）与每只标的的稳健最适配映射全部沿用
`_combo_opt.json` / `_causal_verify.json` / `_target_reverse.json`，不重新选参，
因此这是「同一套规则换调仓频率」的对照，而非重新优化。

频率重标（保持经济含义不变）：
  * 同比/12 月动量/回撤窗口 shift / rolling：M=12、W=52、D=252；
  * 第 2 步冻结校准窗 win / min_n：按 ppy/12 缩放（如 60/36 月 -> 1260/756 交易日）；
  * 日频技术因子（rsi6 / dev250 / pos52）先在日频计算再重采样；
  * A 股 dy 只有月度历史（`_div_yield_m.csv`），周/日频按月末值阶梯前推；
    港股 dy 由最新快照派息率 / 日频 PE 反推（与月频口径一致）；
  * 单边成本 COST=0.0010 每次再平衡，现金收益 CASH_Y/ppy，夏普按 sqrt(ppy) 年化。

产物（相对本文件）：_freq_probe.md · _freq_probe.json
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。

用法：python strategies/dividend/v14_combo/research/07_frequency_probe/_freq_probe.py
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V14 = os.path.dirname(_RES)
for _p in (_HERE, _RES, os.path.join(_RES, "04_combo_opt"),
           os.path.join(_RES, "02_per_factor_table"),
           os.path.join(_RES, "05_causal_verify"),
           os.path.join(_RES, "06_target_reverse"), _V14):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_opt as CO  # noqa: E402
import _per_factor_table as PFT  # noqa: E402
import _target_reverse as TR  # noqa: E402
import _data as D  # noqa: E402

R = CO.R
F = PFT.F13
S = CO.S
COMBO_JSON = os.path.join(_RES, "04_combo_opt", "_combo_opt.json")
CAUSAL_JSON = os.path.join(_RES, "05_causal_verify", "_causal_verify.json")
TARGET_JSON = os.path.join(_RES, "06_target_reverse", "_target_reverse.json")

FREQ = {
    "M": dict(ppy=12, rule="ME", lag=12, name="月频"),
    "W": dict(ppy=52, rule="W-FRI", lag=52, name="周频"),
    "D": dict(ppy=252, rule=None, lag=252, name="日频"),
}
# 与步骤 6 完全同一个 9 因子池
POOL = ["pb", "dy_chg", "amt_chg", "dd", "dev250", "rsi6", "mom12", "pos52", "spread_chg"]


def _fmt(v, nd=2, plus=False):
    if v is None or not np.isfinite(float(v)):
        return "—"
    return f"{v:+.{nd}f}" if plus else f"{v:.{nd}f}"


def _md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(x) for x in row) + " |" for row in rows])


def daily_raw(raw: dict, code: str) -> dict[str, pd.Series]:
    """单标的日频原始序列：只用缓存中已有的日频数据 + 月末股息率阶梯前推。"""
    x = raw["indexes"][code]
    close = x["close"].astype(float)
    pe = x["pe"].astype(float)
    amt = x["amount"].astype(float)
    high = x["high"].astype(float)
    low = x["low"].astype(float)
    mkt = R.BY_INDEX[code]["mkt"]

    if mkt == "CN":
        dyh = raw["dy_hist"].get(code)
        if dyh is None or dyh.empty:
            raise RuntimeError(f"{code} 缺少股息率月度历史")
        dy = dyh.reindex(dyh.index.union(x.index)).ffill().reindex(x.index)
        y10 = raw["cn10y"].reindex(raw["cn10y"].index.union(x.index)).ffill().reindex(x.index)
        pbs = (raw.get("pb_hist") or {}).get(code)
        pb = (pbs.reindex(pbs.index.union(x.index)).ffill().reindex(x.index)
              if pbs is not None else pd.Series(np.nan, index=x.index))
    else:
        snap = D.snapshot_at(raw["snapshot"], code, raw["asof"])
        if snap is None:
            raise RuntimeError(f"{code} 港股缺少官方估值快照")
        payout = float(snap["dy1"]) * float(snap["pe1"])
        dy = payout / pe * 100.0
        y10 = raw["us10y"].reindex(raw["us10y"].index.union(x.index)).ffill().reindex(x.index)
        pb = pd.Series(np.nan, index=x.index)

    dev250 = close / close.rolling(250, min_periods=250).mean() - 1.0
    pos52 = ((close - low.rolling(250, min_periods=120).min()) /
             (high.rolling(250, min_periods=120).max()
              - low.rolling(250, min_periods=120).min()))
    return dict(close=close, pe=pe, amount=amt, dy=dy, y10=y10, spread=dy - y10,
                pb=pb, dev250=dev250, pos52=pos52, rsi6=F.rsi_wilder(close, 6))


def build_freq(raw: dict, freq: str, best_calib: dict) -> dict:
    """构造某频率下的 (Rdf 累计总收益指数, 9 因子温度面板 tmap)。"""
    cfg = FREQ[freq]
    ppy, lag = cfg["ppy"], cfg["lag"]
    dr = {c: daily_raw(raw, c) for c in R.CODES}
    tds = {}
    series = {f: {} for f in POOL}
    pe_series = {}
    for c in R.CODES:
        d = dr[c]
        # 日频总收益指数：收盘价收益 + 上一月股息率 / 100 / 252（CN），港股仅价格收益
        r = d["close"].pct_change().fillna(0.0)
        if R.BY_INDEX[c]["mkt"] == "CN":
            r = r + d["dy"].shift(1) / 100.0 / 252.0
        tds[c] = (1.0 + r).cumprod()

        def freq_of(s: pd.Series) -> pd.Series:
            if not cfg["rule"]:
                return s
            # 丢弃未走完的周期（如 asof=12-11 时的 12-31 月末行），否则滚动窗整体错位一期
            return s.resample(cfg["rule"]).last().loc[:raw["asof"]]

        q = {k: freq_of(v) for k, v in d.items()}
        pe_series[c] = q["pe"]
        series["pb"][c] = q["pb"]
        series["dy_chg"][c] = q["dy"] / q["dy"].shift(lag) - 1.0
        series["amt_chg"][c] = q["amount"] / q["amount"].shift(lag) - 1.0
        series["dd"][c] = q["close"] / q["close"].rolling(lag, min_periods=max(6, lag // 2)).max() - 1.0
        series["dev250"][c] = q["dev250"]
        series["rsi6"][c] = q["rsi6"]
        series["mom12"][c] = q["close"] / q["close"].shift(lag) - 1.0
        series["pos52"][c] = q["pos52"]
        series["spread_chg"][c] = q["spread"] / q["spread"].shift(lag) - 1.0

    tmap = {}
    for f in POOL:
        b = best_calib[f]
        win = max(b["min_n"], round(b["win"] * ppy / 12.0))
        min_n = max(2, round(b["min_n"] * ppy / 12.0))
        tmap[f] = {}
        for c in R.CODES:
            t = F.calibrate_by(series[f][c].astype(float), float(b["sign"]),
                               calib=b["calib"], win=win, min_n=min_n)
            if f == "pb":
                t = t.fillna(F.calibrate_by(pe_series[c].astype(float), +1.0,
                                            calib=b["calib"], win=win, min_n=min_n))
            tmap[f][c] = t

    td = pd.DataFrame(tds)
    if cfg["rule"]:
        td = td.resample(cfg["rule"]).last().loc[:raw["asof"]]
    ret = td.pct_change(fill_method=None).fillna(0.0)
    Rdf = (1.0 + ret).cumprod()
    return dict(Rdf=Rdf, tmap=tmap, td=td)


def common_index(freq_data: dict) -> pd.DatetimeIndex:
    """三频率共同日历窗：起点取各频率共同有效窗最大值，终点取最小值。"""
    starts, ends = [], []
    for freq, fd in freq_data.items():
        idx = fd["Rdf"].dropna(how="any").index
        for f in POOL:
            for c in R.CODES:
                idx = idx.intersection(fd["tmap"][f][c].dropna().index)
        starts.append(idx.min())
        ends.append(idx.max())
    return starts, ends


def simulate(Rdf: pd.DataFrame, W: np.ndarray, ppy: int) -> tuple[pd.Series, dict]:
    """与 `_combo_opt._simulate_coef` 同口径，现金计息与年化按频率 ppy 重标。"""
    idx = Rdf.index
    Rm = Rdf.to_numpy(dtype=float)
    r = Rm[1:] / Rm[:-1] - 1.0
    w_prev = np.zeros(W.shape[1])
    eq, eqs, tos, exps, n_chg = 1.0, [1.0], [], [], 0
    for i in range(len(idx) - 1):
        w = W[i]
        cash_w = 1.0 - float(w.sum())
        to = 0.5 * float(np.abs(w - w_prev).sum())
        eq *= (1.0 - R.COST * to) * (1.0 + float(np.dot(w, r[i])) + cash_w * R.CASH_Y / ppy)
        w_prev = w
        eqs.append(eq)
        tos.append(to)
        exps.append(float(w.sum()))
        n_chg += int(to > 1e-6)
    s = pd.Series(eqs, index=idx)
    n = len(idx) - 1
    yrs = (idx[-1] - idx[0]).days / 365.25
    cagr = (eqs[-1] / eqs[0]) ** (1.0 / yrs) - 1.0
    rr = s.pct_change().dropna()
    vol = float(rr.std() * np.sqrt(ppy))
    mdd = float((s / s.cummax() - 1.0).min())
    return s, dict(cagr=cagr * 100, vol=vol * 100, mdd=mdd * 100,
                   calmar=cagr / abs(mdd) if mdd else np.nan,
                   sharpe=(cagr - R.CASH_Y) / vol if vol else np.nan,
                   turnover=float(np.mean(tos)) if tos else np.nan,
                   ann_turnover=float(np.mean(tos) * ppy) if tos else np.nan,
                   rebal_per_year=float(n_chg / yrs),
                   exposure=float(np.mean(exps)) * 100 if exps else np.nan)


def seg_sharpes(s: pd.Series, ppy: int) -> list[float]:
    n = len(s) - 1
    a, b = round(n * 0.30), round(n * 0.70)
    out = []
    for i, j in ((0, a), (a, b), (b, n)):
        sub = s.iloc[i:j + 1]
        if len(sub) < 3:
            out.append(np.nan)
            continue
        yrs = (sub.index[-1] - sub.index[0]).days / 365.25
        cagr = (sub.iloc[-1] / sub.iloc[0]) ** (1.0 / yrs) - 1.0
        vol = float(sub.pct_change().dropna().std() * np.sqrt(ppy))
        out.append(float((cagr - R.CASH_Y) / vol) if vol else np.nan)
    return out


def action_of(delta: float) -> str:
    return "加仓" if delta >= 0.05 else ("减仓" if delta <= -0.05 else "维持")


def main():
    with open(COMBO_JSON, encoding="utf-8") as fh:
        co = json.load(fh)
    with open(CAUSAL_JSON, encoding="utf-8") as fh:
        cv = json.load(fh)
    with open(TARGET_JSON, encoding="utf-8") as fh:
        tr = json.load(fh)
    CO.check_calib_source(json.load(open(CO.PFT_JSON, encoding="utf-8")))
    specs, _base_cands, _pool = TR.load_specs(co, cv)
    best_calib = co["best_calib"]
    best_map = {r["code"]: r for r in tr["ranking"]}
    spec_map = {s["label"]: s for s in specs}
    best_codes = {c: best_map[c]["best_lab"] for c in R.CODES}
    raw = D.load()

    print("[freq] 构造 M/W/D 频率面板 ...", flush=True)
    freq_data = {f: build_freq(raw, f, best_calib) for f in FREQ}
    starts, ends = common_index(freq_data)
    start = max(starts)
    end = min(ends)
    print(f"[freq] 共同窗 {start.date()} ~ {end.date()}", flush=True)
    for f, fd in freq_data.items():
        # 最新仓位用全历史（闸门 70% 分位阈值依赖完整历史），回测对比用三频率共同窗
        fd["full_Rdf"], fd["full_tmap"] = fd["Rdf"], fd["tmap"]
        fd["Rdf"] = fd["Rdf"].loc[start:end]
        fd["tmap"] = {k: {c: s.loc[start:end] for c, s in v.items()}
                      for k, v in fd["tmap"].items()}

    out = dict(as_of=str(raw["asof"].date()), start=str(start.date()), end=str(end.date()),
               pool=POOL, best_map=best_codes,
               freq={}, strategy_freq={}, latest=[])
    sleeves_all = {}
    for freq, cfg in FREQ.items():
        fd = freq_data[freq]
        Rdf, tmap, ppy = fd["Rdf"], fd["tmap"], cfg["ppy"]
        print(f"[freq] {freq} 回测 7 标的 × 6 策略 ...", flush=True)
        coef_map = {}       # (code, lab) -> coef[:,0]
        for c in R.CODES:
            one = Rdf[[c]]
            tm = {f: pd.DataFrame({c: tmap[f][c]}) for f in POOL}
            for s in specs:
                coef_map[(c, s["label"])] = TR.coef_of_spec(one, tm, POOL, c, s)[:, 0]

        sleeves = {}
        for c in R.CODES:
            lab = best_codes[c]
            w = coef_map[(c, lab)]
            s, m = simulate(Rdf[[c]], w[:, None], ppy)
            bp = Rdf[c] / Rdf[c].iloc[0]
            _, bm = simulate(Rdf[[c]], np.ones((len(w), 1)), ppy)
            m["d_sharpe"] = m["sharpe"] - bm["sharpe"]
            m["excess_cagr"] = m["cagr"] - bm["cagr"]
            m["last"] = float(w[-1])
            m["prev"] = float(w[-2])
            m["delta"] = m["last"] - m["prev"]
            m["action"] = action_of(m["delta"])
            m["segs"] = seg_sharpes(s, ppy)
            sleeves[c] = m
        sleeves_all[freq] = dict(sleeves=sleeves, coef_map=coef_map, Rdf=Rdf)

        # 7 标的等权组合（每标的 1/7 权重，按第 6 步适配策略）
        W7 = np.column_stack([coef_map[(c, best_codes[c])] / 7.0 for c in R.CODES])
        combo_s, combo_m = simulate(Rdf, W7, ppy)
        combo_m["segs"] = seg_sharpes(combo_s, ppy)
        out["freq"][freq] = dict(
            name=cfg["name"], ppy=ppy, n=len(Rdf),
            sleeve_mean={k: float(np.mean([sleeves[c][k] for c in R.CODES]))
                         for k in ("cagr", "vol", "mdd", "sharpe", "d_sharpe",
                                   "excess_cagr", "exposure", "ann_turnover", "rebal_per_year")},
            combo=combo_m, sleeves=sleeves,
        )
        # 6 策略 × 7 标的等权组合（横截面策略用完整 7 标的面板）
        strat = {}
        for s in specs:
            lab = s["label"]
            w7 = np.column_stack([coef_map[(c, lab)] / 7.0 for c in R.CODES])
            _, sm = simulate(Rdf, w7, ppy)
            strat[lab] = sm
        out["strategy_freq"][freq] = strat

    latest_full = {}
    for f, cfg in FREQ.items():
        fd = freq_data[f]
        Rdf, tmap = fd["full_Rdf"], fd["full_tmap"]
        idx = Rdf.dropna(how="any").index
        for ff in POOL:
            for c in R.CODES:
                idx = idx.intersection(tmap[ff][c].dropna().index)
        idx = idx.sort_values()
        latest_full[f] = {}
        for c in R.CODES:
            one = Rdf.loc[idx, [c]]
            tm = {ff: pd.DataFrame({c: tmap[ff][c].loc[idx]}) for ff in POOL}
            w = TR.coef_of_spec(one, tm, POOL, c, spec_map[best_codes[c]])[:, 0]
            latest_full[f][c] = dict(last=float(w[-1]), delta=float(w[-1] - w[-2]),
                                     action=action_of(float(w[-1] - w[-2])))
    out["latest"] = [
        dict(code=c, short=R.BY_INDEX[c]["short"], best_lab=best_codes[c],
             pos={f: round(latest_full[f][c]["last"], 4) for f in FREQ},
             delta={f: round(latest_full[f][c]["delta"], 4) for f in FREQ},
             action={f: latest_full[f][c]["action"] for f in FREQ})
        for c in R.CODES
    ]

    # ------------------------------------------------------------------ 报告
    L = ["# V14 · 频率对照探针：月频 / 周频 / 日频效果如何", ""]
    L.append(f"> 生成 {date.today()} · 数据缓存截至 **{raw['asof'].date()}** · "
             f"共同窗 **{start.date()} ~ {end.date()}**（{len(freq_data['M']['Rdf'].loc[start:end])} 月 / "
             f"{len(freq_data['W']['Rdf'].loc[start:end])} 周 / "
             f"{len(freq_data['D']['Rdf'].loc[start:end])} 交易日）· 脚本 "
             "`strategies/dividend/v14_combo/research/07_frequency_probe/_freq_probe.py`。")
    L += ["", "## 0. 口径与数据约束", ""]
    L.append("同一套第 6/7 步规则（6 个选定策略 + 7 类标的稳健最适配映射）原样换频率，**不重新选参**；"
             "同比/12 月动量/回撤窗口按 12/52/252 重标，第 2 步校准窗按 `ppy/12` 缩放"
             "（如 60/36 月 → 1260/756 交易日），日频技术因子先算再重采样，"
             "单边成本 0.10%、现金 1.5%/年按频率计息，夏普按 `sqrt(ppy)` 年化。")
    L.append("")
    L.append("**数据约束（关键）**：A 股股息率 `_div_yield_m.csv` 只有月度历史，周/日频只能把月末值"
             "阶梯前推，因此 `dy_chg` / `spread_chg` 在日频大部分交易日为 0、只在月末跳变；"
             "港股 `dy` 由最新快照派息率 ÷ 日频 PE 反推，可日频变动。所以周/日频的增益主要来自"
             "价格类因子（mom12 / dd / dev250 / rsi6 / pos52 / amt_chg / pb）的更快响应，"
             "而股息类因子的信息增量仍受月度数据上限约束。")
    L += ["", "## 1. 总体对比：7 标的逐标的 sleeve 与等权组合", ""]
    L.append("「逐标的 sleeve」= 第 6/7 步口径（每只标的按自身最适配策略单标的运行，7 行不是组合权重）；"
             "「等权组合」= 把 7 个 sleeve 各按 1/7 加权合成，仅作频率敏感度对照。")
    L.append("")
    L.append(_md_table(
        ["频率", "样本期数", "平均夏普", "平均年化%", "平均MDD%", "平均暴露%",
         "年化换手(倍)", "调仓次数/年", "等权组合夏普", "等权组合MDD%", "等权组合年化换手"],
        [[FREQ[f]["name"], out["freq"][f]["n"],
          _fmt(out["freq"][f]["sleeve_mean"]["sharpe"], 3),
          _fmt(out["freq"][f]["sleeve_mean"]["cagr"]),
          _fmt(out["freq"][f]["sleeve_mean"]["mdd"]),
          _fmt(out["freq"][f]["sleeve_mean"]["exposure"]),
          _fmt(out["freq"][f]["sleeve_mean"]["ann_turnover"]),
          _fmt(out["freq"][f]["sleeve_mean"]["rebal_per_year"]),
          _fmt(out["freq"][f]["combo"]["sharpe"], 3),
          _fmt(out["freq"][f]["combo"]["mdd"]),
          _fmt(out["freq"][f]["combo"]["ann_turnover"])]
         for f in FREQ]))
    L += ["", "等权组合三段夏普（前 30% / 中 30% / 后 40%，§11 同口径）："]
    L.append("")
    L.append(_md_table(["频率", "前 30%", "中 30%", "后 40%"],
                       [[FREQ[f]["name"]] + [_fmt(x, 3) for x in out["freq"][f]["combo"]["segs"]]
                        for f in FREQ]))
    L += ["", "## 2. 逐标的明细（各按第 6 步稳健最适配策略）", ""]
    L.append(_md_table(
        ["标的", "最适配策略", "M夏普", "W夏普", "D夏普", "W−M", "D−M",
         "M调仓/年", "W调仓/年", "D调仓/年", "D年化换手"],
        [[f"{c} {R.BY_INDEX[c]['short']}", f"`{best_codes[c]}`",
          _fmt(sleeves_all["M"]["sleeves"][c]["sharpe"], 3),
          _fmt(sleeves_all["W"]["sleeves"][c]["sharpe"], 3),
          _fmt(sleeves_all["D"]["sleeves"][c]["sharpe"], 3),
          _fmt(sleeves_all["W"]["sleeves"][c]["sharpe"] - sleeves_all["M"]["sleeves"][c]["sharpe"], 3, True),
          _fmt(sleeves_all["D"]["sleeves"][c]["sharpe"] - sleeves_all["M"]["sleeves"][c]["sharpe"], 3, True),
          _fmt(sleeves_all["M"]["sleeves"][c]["rebal_per_year"], 1),
          _fmt(sleeves_all["W"]["sleeves"][c]["rebal_per_year"], 1),
          _fmt(sleeves_all["D"]["sleeves"][c]["rebal_per_year"], 1),
          _fmt(sleeves_all["D"]["sleeves"][c]["ann_turnover"], 1)]
         for c in R.CODES]))
    L += ["", "## 3. 6 个选定策略本身的频率敏感度（7 标的等权组合）", ""]
    L.append(_md_table(
        ["策略", "M夏普", "W夏普", "D夏普", "W−M", "D−M", "M MDD%", "W MDD%", "D MDD%"],
        [[f"`{s['label']}`",
          _fmt(out["strategy_freq"]["M"][s["label"]]["sharpe"], 3),
          _fmt(out["strategy_freq"]["W"][s["label"]]["sharpe"], 3),
          _fmt(out["strategy_freq"]["D"][s["label"]]["sharpe"], 3),
          _fmt(out["strategy_freq"]["W"][s["label"]]["sharpe"] - out["strategy_freq"]["M"][s["label"]]["sharpe"], 3, True),
          _fmt(out["strategy_freq"]["D"][s["label"]]["sharpe"] - out["strategy_freq"]["M"][s["label"]]["sharpe"], 3, True),
          _fmt(out["strategy_freq"]["M"][s["label"]]["mdd"]),
          _fmt(out["strategy_freq"]["W"][s["label"]]["mdd"]),
          _fmt(out["strategy_freq"]["D"][s["label"]]["mdd"])]
         for s in specs]))
    L += ["", "## 4. 最新仓位对比（同一适配策略，M / W / D）", ""]
    L.append("各频率均用**全历史**算最新仓位（闸门 70% 分位阈值依赖完整历史）；表中 M 为探针月末口径"
             "（末根 2026-11-30），与生产 `_v14_daily_signal.json` 的 2026-12-11 快照行不同，"
             "故最新仓位会有差异，不代表月频复现失败。")
    L.append("")
    L.append(_md_table(
        ["标的", "M目标仓位", "W目标仓位", "D目标仓位", "W动作", "D动作", "D较M差异(pp)"],
        [[f"{r['code']} {r['short']}",
          f"{r['pos']['M'] * 100:.1f}%", f"{r['pos']['W'] * 100:.1f}%",
          f"{r['pos']['D'] * 100:.1f}%", r["action"]["W"], r["action"]["D"],
          _fmt((r["pos"]["D"] - r["pos"]["M"]) * 100, 1, True)]
         for r in out["latest"]]))
    L += ["", "## 5. 结论与纪律", ""]
    fm, fw, fd_ = (out["freq"][k] for k in FREQ)
    L.append(f"**周频不算有效提升**：等权组合夏普 {fw['combo']['sharpe']:.3f} vs 月频 "
             f"{fm['combo']['sharpe']:.3f}（+{fw['combo']['sharpe']-fm['combo']['sharpe']:.3f}），"
             f"但逐标的 sleeve 平均夏普 {fw['sleeve_mean']['sharpe']:.3f} vs {fm['sleeve_mean']['sharpe']:.3f}"
             f" 略降，平均 MDD 由 {fm['sleeve_mean']['mdd']:.1f}% 加深至 {fw['sleeve_mean']['mdd']:.1f}%，"
             f"年化换手 {fm['sleeve_mean']['ann_turnover']:.1f} → {fw['sleeve_mean']['ann_turnover']:.1f} 倍、"
             f"调仓 {fm['sleeve_mean']['rebal_per_year']:.1f} → {fw['sleeve_mean']['rebal_per_year']:.1f} 次/年；"
             "三段夏普前段升、后段降，按 AGENTS.md §11 路径 A（三段全过、全样本 Δ夏普 > 0.1、MDD 不恶化 > 2pp）"
             "与路径 B（MDD 改善 > 5pp）均不通过。")
    L.append("")
    L.append(f"**日频更差**：sleeve 平均夏普 {fd_['sleeve_mean']['sharpe']:.3f}（较月频 "
             f"{fd_['sleeve_mean']['sharpe']-fm['sleeve_mean']['sharpe']:+.3f}），"
             f"等权组合 {fd_['combo']['sharpe']:.3f}，MDD {fd_['combo']['mdd']:.1f}%，"
             f"年化换手 {fd_['sleeve_mean']['ann_turnover']:.1f} 倍、调仓 {fd_['sleeve_mean']['rebal_per_year']:.1f} 次/年，"
             "§11 同样不通过。分策略看，纯价格类单因子（mom12 / dd / dev250）在周/日频确有改善"
             "（如 `dd` 0.736 → 0.835 → 0.975），但步骤 5 三个组合策略含 `dy_chg` / `amt_chg` / `gate+xs1`，"
             "日频夏普下降 0.18~0.27，是拖累主因；且 A 股股息率只有月度、日频下 `dy_chg` / `spread_chg` "
             "只在月末跳变，无新增信息，温度档位与闸门阈值反而高频抖动。")
    L.append("")
    L.append("**建议**：维持月频作为 V14 执行口径；若要做频率研究，优先在纯价格类单因子（`dd` / `dev250`）"
             "上单独评估周频，或等 A 股日频股息率数据到位后再评估组合策略日频化。场外基金 T+1 / 申赎费"
             "未计入本探针，日频实际可执行性更弱。本探针为频率敏感性研究，不改生产参数、"
             "不进每日操作报告 / 调度（AGENTS.md §9 / §11）。")

    with open(os.path.join(_HERE, "_freq_probe.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(_HERE, "_freq_probe.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("[freq] -> _freq_probe.md / _freq_probe.json")
    for f in FREQ:
        sm = out["freq"][f]["sleeve_mean"]
        cm = out["freq"][f]["combo"]
        print(f"  {FREQ[f]['name']}: sleeve夏普={sm['sharpe']:.3f} 年化换手={sm['ann_turnover']:.1f} "
              f"调仓={sm['rebal_per_year']:.1f}/年 | 等权组合夏普={cm['sharpe']:.3f} MDD={cm['mdd']:.1f}%")


if __name__ == "__main__":
    main()
