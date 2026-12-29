#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 流程第 6 步（专项）：V23 / V20 / rule_full 同口径对比（方案 A）。

用户 2026-12-29 选定「方案 A」：统一到 V23 现有的 **52 只面板 + V23 成本口径**，
把 rule_full 的 31 条策略在**同一面板的 ETF 前复权价**上重算，再按同一规则聚合
成 31 腿等权组合，与 V20 日频 / 月末、V23 原版、V23×V20 叠加、MACD 锚定、买入持有
放在同一引擎下比较。另给 52 只全池参照表（rule_full 只在 31 只 ETF 上选型）与
31 只逐标的明细。

口径（与 `research/_combo_common.py::load_panel` / `eval_signal` 完全一致）：
- 面板：52 只 = 31 只行业主题 ETF（前复权）+ 21 条真实指数，2015-01-05 起；
- 评估：目标信号 T 日收盘出 → T+1 日收盘成交 → 收益自 T+2 起，单边 5bp、
  空仓货基 1.40% 年化、365 日历日、夏普 rf=0、等权日再平衡；
  WARMUP=60；三段夏普 30/30/40；§11 判定相对事前固定锚定 `MACD`；
- V20：日频 = `vol_layer.target_raw`（`TV_BY_LEG` 逐标的覆盖 + 10pp/5 日死区），
  月末 = `decisions_month`（`TV_BY_LEG_MONTH` 专用覆盖）；两者均换算为
  "T 日收盘决策信号" 后过同一 V23 引擎（与 V20 自身 `state_daily`/`state_series`
  的 T+1 收盘成交、T+2 起计收益严格一致）；
- rule_full 31 条策略搬迁（不再重选）：
  - 逐标的选择沿用 `rule_full/_rule_full.jsonl`：阶段一 `tier=配置` 中
    `delta_full` 最大者为最优单体，阶段二 `tier=采纳` 者为最优组合（6 只：
    515880/159869/512980/159992/516780/159870），无配置级者为买入持有；
  - 信号规则完全复用 `_sig9.sig_set_v20`（10 条候选，含 `v20 自适应波动层`），
    行情改为**同一面板的 ETF 前复权收盘**（原 rule_full 是指数口径）；
  - 组合重建复刻 `_rule_plot._combo_raw`（E2_AB / E3_ABC / MAX2 / LAYER_A /
    CAP_A_TV15 覆盖全部 6 只采纳项；ROT/SW/XC_A 未在采纳项中出现，保留近似分支）；
  - 两个执行层对照：①原执行层（10pp 步进 + 7 日 FIFO 锁仓，再补 1 根延迟对齐
    V23 的 T+1 收盘成交）；②去执行层（目标仓位直接进 V23 逐日 5bp 再平衡）；
  - 组合层 = 31 只行业 ETF 等权（每腿 1/31），在 31 只 ETF 子面板上与
    V20/V23 同池重算。
- ⚠ 选择偏差：rule_full 的逐标的选择与 V20 的 `TV_BY_LEG` 均为全样本/选择段
  标定（价格基准也不同：rule_full 用价格指数选型），本表不是样本外表现；
  §11 判定只作参照，不能据此认定「上板」。

产物（相对本文件）：_same_caliber.md · _same_caliber.json
用法：python strategies/tech_indicators/v23_combo/research/06_same_caliber/_same_caliber.py
研究产物，不进每日操作报告 / 调度（AGENTS.md §9 / §11），不改生产参数。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_V23RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_V23RES)
_TI = os.path.dirname(_V23)
_RESEARCH = os.path.join(_TI, "research")
_RULEDIR = os.path.join(_RESEARCH, "rule_full")
_CAUSAL = os.path.join(_V23RES, "04_causal_verify")
for _p in (_HERE, _V23RES, _V23, _CAUSAL, _RESEARCH, _RULEDIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo_common as C  # noqa: E402
import _causal_verify as CV  # noqa: E402
import _sig9 as S  # noqa: E402
import _rule_compare as RC  # noqa: E402
import _rule_plot as RP  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

OUT_MD = os.path.join(_HERE, "_same_caliber.md")
OUT_JSON = os.path.join(_HERE, "_same_caliber.json")
RULE_JSONL = os.path.join(_RULEDIR, "_rule_full.jsonl")
BASE_LABEL = "MACD+BOLL[pow2]"
VL = S.V20_VL


# ---------------------------------------------------------------- V20 信号 -> 面板
def build_v20_signals(panel):
    """V20 日频 / 月末决策信号矩阵（与 V23 eval_signal 同语义，T 日收盘决策）。"""
    idx = pd.DatetimeIndex(panel["dates"])
    D, Cnum = panel["D"], panel["C"]
    p_daily = VL.params()
    p_month = VL.params(TRIGGER="month", TV_BY_LEG=VL.TV_BY_LEG_MONTH)
    Wd = np.zeros((D, Cnum), dtype=float)
    Wm = np.zeros((D, Cnum), dtype=float)
    for j, code in enumerate(panel["codes"]):
        rows = np.where(panel["active"][:, j])[0]
        if not len(rows):
            continue
        pdates = idx[rows]
        tgt = VL.target_raw(code, p_daily)
        s = tgt.reindex(pdates).ffill().fillna(1.0)
        Wd[rows, j] = np.clip(s.to_numpy(dtype=float), 0.0, 1.0)
        leg_idx = VL.load_signal(code).index
        ds = pd.Series(np.nan, index=leg_idx, dtype="float64")
        for x in VL.decisions_month(code, p_month):
            ds.loc[pd.Timestamp(x["date"])] = float(x["target"])
        ds = ds.ffill().fillna(1.0).reindex(pdates).ffill().fillna(1.0)
        Wm[rows, j] = np.clip(ds.to_numpy(dtype=float), 0.0, 1.0)
    return Wd, Wm


def build_v20_scale(panel):
    """V20×V23 叠加用缩放：全局 20%/10%、`TV_BY_LEG={}`（与 `_overlay_daily` 一致）。"""
    idx = pd.DatetimeIndex(panel["dates"])
    D, Cnum = panel["D"], panel["C"]
    p = VL.params(TV_BY_LEG={})
    scale = np.ones((D, Cnum), dtype=float)
    for j, code in enumerate(panel["codes"]):
        sc = VL.raw_scale(code, p).reindex(idx).ffill().fillna(1.0).to_numpy(float)
        scale[:, j] = np.clip(sc, 0.0, 1.0)
    return scale


# ---------------------------------------------------------------- rule_full 读取
def load_selections():
    with open(RULE_JSONL, encoding="utf-8") as f:
        rows = [json.loads(x) for x in f if x.strip()]
    s1 = [r for r in rows if r.get("stage") == 1]
    s2 = [r for r in rows if r.get("stage") == 2]
    out = {}
    for code in sorted({r["code"] for r in s1}):
        conf = [r for r in s1 if r["code"] == code and r.get("tier") == "配置"]
        srow = max(conf, key=lambda r: r["delta_full"]) if conf else None
        arow = next(
            (r for r in s2 if r["code"] == code and r.get("tier") == "采纳"), None
        )
        out[code] = {"single": srow, "adopt": arow}
    return out


def _short_label(lb):
    return {
        "v2 MACD+KDJ": "v2",
        "v3 MACD+BOLL": "v3",
        "v4 BOLL_KDJ_MACD": "v4",
        "v6 打分制": "v6",
        "v7 风格路由": "v7",
        "v11 MA": "v11",
        "v13 MACD": "v13",
        "v17 八态": "v17",
        "v22 布林RSI": "v22",
        "v20 自适应波动层": "v20层",
        "买入持有": "BH",
    }.get(lb, lb)


def strategy_desc(info):
    arow, srow = info["adopt"], info["single"]
    if arow is not None:
        comps = "+".join(_short_label(x) for x in arow.get("components", []))
        return f"组合 {arow['candidate']}（{comps}）"
    if srow is not None:
        return f"最优单体 {srow['label']}"
    return "买入持有"


def rule_reported_sharpe(info):
    ref = info["adopt"] or info["single"]
    if ref is None:
        return None
    cur = ref.get("cur") or {}
    return cur.get("sharpe")


# ---------------------------------------------------------------- 决策级组合信号
def _vol_cap_dec(px, tv):
    """`RC.vol_cap` 的决策级版本（去掉其内部 shift(1)，由 V23 引擎统一做 T+1）。"""
    vol = px.pct_change().rolling(RC.VOL_WIN, min_periods=RC.VOL_WIN).std() * math.sqrt(
        RC.TD
    )
    raw = (tv / vol).replace([np.inf, -np.inf], np.nan).clip(upper=1.0)
    out, cur, last = np.zeros(len(raw)), 0.0, -10 ** 9
    for i, v in enumerate(raw.to_numpy(dtype=float)):
        if np.isfinite(v) and (i - last) >= 5 and abs(v - cur) >= 0.05 - 1e-12:
            cur, last = float(v), i
        out[i] = cur
    return pd.Series(out, index=px.index, dtype="float64")


def _adaptive_scale_dec(px, hi, lo):
    """`RC.adaptive_scale` 的决策级版本（去掉内部 shift(1)）。"""
    v = px.pct_change().rolling(RC.VOL_WIN, min_periods=RC.VOL_WIN).std() * math.sqrt(
        RC.TD
    )
    tv = pd.Series(
        np.where(RC._er_state(RC._er(px)), hi, lo), index=px.index, dtype="float64"
    )
    raw = (
        (tv / v).replace([np.inf, -np.inf], np.nan).clip(lower=0.0, upper=1.0)
    )
    return RC._deadzone(raw, RC.LAYER_DEAD, RC.LAYER_GAP, init=1.0)


def _golden_dec(px):
    ma_f = px.rolling(50, min_periods=50).mean()
    ma_s = px.rolling(200, min_periods=200).mean()
    return (ma_f > ma_s).astype(float).fillna(0.0)


def _sw_dec(comps, sigs_dec, px):
    A = sigs_dec[comps[0]]
    if len(comps) < 2:
        return A
    expo = {
        nm: float(sigs_dec[nm].shift(1).fillna(0).clip(0, 1).mean()) for nm in comps
    }
    lo_nm = min(comps, key=lambda nm: expo[nm])
    gate = (px > px.rolling(200, min_periods=200).mean()).astype(float).fillna(1.0)
    return (A * gate + sigs_dec[lo_nm] * (1.0 - gate)).clip(0, 1)


def _rot_dec(comps, sigs_dec, px):
    idx = px.index
    n = len(idx)
    ret = px.pct_change().fillna(0.0)
    comp_r = {}
    for nm in comps:
        h = RC.execute(sigs_dec[nm].shift(1).fillna(0).clip(0, 1), px)
        comp_r[nm] = h * ret + (1.0 - h) * RC.CASH_D
    me = {
        i
        for i in range(n - 1)
        if (idx[i].year, idx[i].month) != (idx[i + 1].year, idx[i + 1].month)
    }
    cur = 0
    out = pd.Series(0.0, index=idx, dtype="float64")
    for i in range(n):
        if (i - 1) in me and i >= RC.TD:
            sc = []
            for nm in comps:
                w = comp_r[nm].iloc[i - RC.TD : i]
                v = float(w.std(ddof=1) * math.sqrt(RC.TD))
                ann = float((1.0 + w).prod() - 1.0)
                sc.append((ann - RC.CASH_ANNUAL) / v if v > 0 else -np.inf)
            cur = int(np.argmax(sc))
        out.iloc[i] = float(sigs_dec[comps[cur]].iloc[i])
    return out


def combo_decision(cand, comps, sigs_dec, px, s2row):
    """复刻 `_rule_plot._combo_raw` 到决策级（输入为未 shift 的 sigs）。"""
    A = sigs_dec[comps[0]]
    B = sigs_dec[comps[1]] if len(comps) > 1 else A
    Cc = sigs_dec[comps[2]] if len(comps) > 2 else A
    if cand in ("E2", "E2_AB"):
        return (A + B) / 2.0
    if cand in ("E3", "E3_ABC"):
        return (A + B + Cc) / 3.0
    if cand == "MIN2":
        return pd.Series(np.minimum(A, B), index=px.index, dtype="float64")
    if cand == "MAX2":
        return pd.Series(np.maximum(A, B), index=px.index, dtype="float64")
    if cand == "ROT":
        return _rot_dec(comps, sigs_dec, px)
    if cand == "SW":
        return _sw_dec(comps, sigs_dec, px)
    if cand.startswith("CAP_A_TV"):
        tv = int(cand[-2:]) / 100.0
        return (A * _vol_cap_dec(px, tv)).clip(0, 1)
    if cand == "LAYER_A":
        ft = s2row.get("frozen_tv") or (0.20, 0.10)
        hi, lo = float(ft[0]), float(ft[1])
        return (A * _adaptive_scale_dec(px, hi, lo)).clip(0, 1)
    if cand == "XC_A":
        return (A * _golden_dec(px)).clip(0, 1)
    return A


# ---------------------------------------------------------------- 面板处理 / 评估
def make_sub(panel, codes):
    pos = {c: i for i, c in enumerate(panel["codes"])}
    keep = [pos[c] for c in codes]
    sub = dict(panel)
    for k in ("ret", "close", "active", "prev_active"):
        sub[k] = panel[k][:, keep].copy()
    sub["sig"] = {k: v[:, keep].copy() for k, v in panel["sig"].items()}
    sub["codes"] = list(codes)
    sub["C"] = len(codes)
    sub["names"] = {c: panel["names"].get(c, c) for c in codes}
    etf_set, idx_set = set(panel["etf_codes"]), set(panel["index_codes"])
    sub["etf_codes"] = [c for c in codes if c in etf_set]
    sub["index_codes"] = [c for c in codes if c in idx_set]
    sub["bars"] = {c: panel["bars"][c] for c in codes}
    D, Cnum = sub["D"], sub["C"]
    bh_step = np.zeros((D, Cnum), dtype=float)
    for j in range(Cnum):
        rows = np.where(sub["active"][:, j])[0]
        if len(rows):
            bh_step[rows[0], j] = -sub["fee"]
            bh_step[rows[1:], j] = sub["ret"][rows[1:], j]
    sub["bh_ret"] = np.nansum(bh_step, axis=1) / Cnum
    return sub, keep


def eval_weight_path(panel, W_ret):
    """用 V23 记账口径评估 W_ret[t,j]（第 t 日收益所用仓位，已含策略自身时滞）。"""
    s = np.clip(np.asarray(W_ret, dtype=float), 0.0, 1.0)
    W_exec = np.zeros_like(s)
    if len(s) > 1:
        W_exec[:-1] = s[1:]
    if len(s):
        W_exec[-1] = s[-1]
    act = panel["active"]
    cnt = act.sum(axis=1)
    expo_dates = np.divide(
        np.where(act, W_exec, 0.0).sum(axis=1), np.maximum(cnt, 1)
    )
    exposure = float(expo_dates[cnt > 0].mean())
    dw = np.abs(np.diff(W_exec, axis=0, prepend=np.zeros((1, panel["C"]))))
    turnover = float(
        np.divide(np.where(act, dw, 0.0).sum(axis=1), np.maximum(cnt, 1))[
            cnt > 0
        ].mean()
    )
    prev = np.vstack([np.zeros((1, panel["C"])), s[:-1]])
    step = np.where(
        panel["prev_active"],
        s * panel["ret"]
        + (1.0 - s) * panel["cash"]
        - np.abs(s - prev) * panel["fee"],
        0.0,
    )
    port_ret = np.nansum(np.where(panel["prev_active"], step, 0.0), axis=1) / panel["C"]
    return C._stats_from_ret(panel, port_ret, exposure, turnover)


def clean_stats(s):
    out = {}
    for k, v in s.items():
        if k in ("eq", "dates", "ret"):
            continue
        if isinstance(v, (list, tuple)):
            out[k] = [float(x) for x in v]
        elif isinstance(v, (float, int, np.floating, np.integer)):
            out[k] = float(v)
        else:
            out[k] = v
    return out


def fx(v, nd=2):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v:+.{nd}f}"


def pct(v, nd=1):
    if v is None or not np.isfinite(v):
        return "—"
    return f"{v * 100:.{nd}f}%"


# ---------------------------------------------------------------- 主流程
def main():
    panel = C.load_panel()
    idx = pd.DatetimeIndex(panel["dates"])
    base = panel["base"]
    codes_all = panel["codes"]
    etf_codes = list(panel["etf_codes"])
    asof = panel["dates"][-1]
    sel = load_selections()
    if set(sel) != set(etf_codes):
        raise ValueError(
            f"rule_full 31 标的与 V23 ETF 池不一致："
            f"多 {sorted(set(sel) - set(etf_codes))} / 少 {sorted(set(etf_codes) - set(sel))}"
        )
    print(f"[same_caliber] panel {panel['D']}x{panel['C']} · asof {asof} · "
          f"ETF {len(etf_codes)} · rule_full 选择 {len(sel)}", flush=True)

    # 52 只全池信号/缩放
    print("[same_caliber] 构建 V20 / V23 信号 ...", flush=True)
    Wd_full, Wm_full = build_v20_signals(panel)
    scale_full = build_v20_scale(panel)
    W_base_full = CV.build_from_label(BASE_LABEL, panel)
    W_over_full = W_base_full * scale_full
    anchor_full = panel["sig"]["MACD"]

    # 52 只全池对照
    stats_full = {
        "V20 日频（52 只 · TV_BY_LEG）": C.eval_signal(Wd_full, panel),
        "V20 月末定仓（52 只 · TV_BY_LEG_MONTH）": C.eval_signal(Wm_full, panel),
        "V23 原版 · MACD+BOLL[pow2]": C.eval_signal(W_base_full, panel),
        "V23×V20 叠加（全局 20/10）": C.eval_signal(W_over_full, panel),
        "锚定 · MACD": C.eval_signal(anchor_full, panel),
    }
    stats_full["买入持有（52 只等权）"] = C.eval_returns(
        panel["bh_ret"], 1.0, 0.0, panel
    )

    # 31 只 ETF 子面板
    sub, keep = make_sub(panel, etf_codes)
    Csub = sub["C"]
    print(f"[same_caliber] 31 只 ETF 子面板 {sub['D']}x{Csub}", flush=True)

    W_rf_dec = np.zeros((sub["D"], Csub), dtype=float)
    W_rf_exec = np.zeros((sub["D"], Csub), dtype=float)
    per_code = []
    for jj, code in enumerate(etf_codes):
        info = sel[code]
        lk = panel["lk"][code]
        close = base._arr(lk["close"])
        dates = lk["dates"]
        r = panel["ind"][code]
        idx_c = pd.DatetimeIndex(pd.to_datetime(dates))
        px = pd.Series(close, index=idx_c, dtype="float64")
        sigs = S.sig_set_v20(close, r, code, dates)
        sig_ser = {
            lb: pd.Series(np.asarray(v, dtype=float), index=idx_c, dtype="float64")
            for lb, v in sigs.items()
        }
        srow, arow = info["single"], info["adopt"]
        if arow is not None:
            s_dec = combo_decision(
                arow["candidate"], arow["components"], sig_ser, px, arow
            )
        else:
            lb = srow["label"] if srow is not None else "买入持有"
            s_dec = (
                sig_ser[lb]
                if lb in sig_ser
                else pd.Series(1.0, index=idx_c, dtype="float64")
            )
        s_dec = s_dec.fillna(0.0).clip(0.0, 1.0)
        # 面板列按代码字典序（000* 真实指数在前、ETF 在后），必须用代码查列号
        pcol = codes_all.index(code)
        rows = np.where(panel["active"][:, pcol])[0]
        pdates = idx[rows]
        W_rf_dec[rows, jj] = np.clip(
            np.nan_to_num(s_dec.reindex(pdates).to_numpy(dtype=float), nan=0.0),
            0.0,
            1.0,
        )

        # 原执行层复刻（rule_full 10pp step + 7 日 FIFO 锁仓，再补 1 根延迟对齐 T+1 收盘）
        raw_shift = {
            lb: ser.shift(1).fillna(0).clip(0, 1) for lb, ser in sig_ser.items()
        }
        if arow is not None:
            n = len(px) - RC.W
            _segs, _hold, cut = RC.seg_edges(n)
            gsel = (RC.W, RC.W + cut)
            cr = RP._combo_raw(
                arow["candidate"], arow["components"], raw_shift, px, arow, gsel
            )
        else:
            lb = srow["label"] if srow is not None else "买入持有"
            cr = (
                raw_shift[lb]
                if lb in raw_shift
                else pd.Series(1.0, index=idx_c, dtype="float64")
            )
        h_exec = RC.execute(cr.clip(0, 1), px)
        h_v23 = h_exec.shift(1).fillna(0.0)
        W_rf_exec[rows, jj] = np.clip(
            np.nan_to_num(h_v23.reindex(pdates).to_numpy(dtype=float), nan=0.0),
            0.0,
            1.0,
        )

        # 逐标的（各自最长可用历史 · V23 家族 base.backtest 口径）
        m_rf, _, _ = base.backtest(close, s_dec.to_numpy(dtype=float), dates, code)
        tgt = VL.target_raw(code, VL.params()).reindex(idx_c).ffill().fillna(1.0)
        m_v20, _, _ = base.backtest(
            close, np.clip(tgt.to_numpy(dtype=float), 0, 1), dates, code
        )
        sig6 = {
            k: np.asarray(mod.signal(close, r), dtype=float)
            for k, mod in panel["rules"].items()
        }
        w_base = ((sig6["MACD"] + sig6["BOLL"]) / 2.0) ** 2
        w_base = np.clip(w_base, 0, 1)
        m_v23, _, _ = base.backtest(close, w_base, dates, code)
        sc = (
            VL.raw_scale(code, VL.params(TV_BY_LEG={}))
            .reindex(idx_c)
            .ffill()
            .fillna(1.0)
            .to_numpy(dtype=float)
        )
        m_ov, _, _ = base.backtest(close, np.clip(w_base * sc, 0, 1), dates, code)
        m_bh, _ = base.backtest_bh(close, dates, code)
        per_code.append(
            {
                "code": code,
                "name": panel["names"].get(code, code),
                "rule_full_strategy": strategy_desc(info),
                "rule_full_reported_sharpe": rule_reported_sharpe(info),
                "rule_full_sharpe": float(m_rf["sharpe"]),
                "v20_daily_sharpe": float(m_v20["sharpe"]),
                "v23_sharpe": float(m_v23["sharpe"]),
                "v23_overlay_sharpe": float(m_ov["sharpe"]),
                "bh_sharpe": float(m_bh["sharpe"]),
                "rule_full_ann": float(m_rf["ann"]),
                "rule_full_mdd": float(m_rf["dd"]),
                "rule_full_exposure": float(m_rf["exposure"]),
            }
        )
        print(f"[same_caliber] {code} {strategy_desc(info)} done", flush=True)

    # 31 只子面板同口径评估
    Wd = Wd_full[:, keep]
    Wm = Wm_full[:, keep]
    W_base = W_base_full[:, keep]
    W_over = W_over_full[:, keep]
    anchor = anchor_full[:, keep]
    anchor_sub = C.eval_signal(anchor, sub)
    bh_sub = C.eval_returns(sub["bh_ret"], 1.0, 0.0, sub)
    stats_sub = {
        "rule_full 31 策略等权 · 原执行层（10pp+7日锁仓）": eval_weight_path(
            sub, W_rf_exec
        ),
        "rule_full 31 策略等权 · 去执行层（V23 逐日 5bp）": C.eval_signal(
            W_rf_dec, sub
        ),
        "V20 日频（31 只 ETF · TV_BY_LEG）": C.eval_signal(Wd, sub),
        "V20 月末定仓（31 只 ETF · TV_BY_LEG_MONTH）": C.eval_signal(Wm, sub),
        "V23 原版 · MACD+BOLL[pow2]": C.eval_signal(W_base, sub),
        "V23×V20 叠加（31 只 ETF · 全局 20/10）": C.eval_signal(W_over, sub),
        "锚定 · MACD": anchor_sub,
    }
    stats_sub["买入持有（31 只 ETF 等权）"] = bh_sub

    def table_rows(stats, anchor_s, is_sub):
        rows = []
        for name, s in stats.items():
            if name in ("锚定 · MACD",):
                rows.append(
                    [
                        name,
                        fx(s["sharpe"], 3),
                        "/".join(f"{x:+.2f}" for x in s["seg"]),
                        pct(s["ann"], 1),
                        pct(s["mdd"]),
                        f"{s['exposure']:.1%}",
                        f"{s['turnover']:.1%}",
                        "—",
                        "—",
                        "锚定基准",
                    ]
                )
                continue
            if name.startswith("买入持有"):
                rows.append(
                    [
                        name,
                        fx(s["sharpe"], 3),
                        "/".join(f"{x:+.2f}" for x in s["seg"]),
                        pct(s["ann"], 1),
                        pct(s["mdd"]),
                        "100.0%",
                        "—",
                        "—",
                        "—",
                        "—",
                    ]
                )
                continue
            tag, dseg, dfull, dmdd = C.verdict(s, anchor_s)
            if is_sub and name.startswith("rule_full"):
                tag = tag + "（含选择偏差，仅参考）"
            rows.append(
                [
                    name,
                    fx(s["sharpe"], 3),
                    "/".join(f"{x:+.2f}" for x in s["seg"]),
                    pct(s["ann"], 1),
                    pct(s["mdd"]),
                    f"{s['exposure']:.1%}",
                    f"{s['turnover']:.1%}",
                    fx(dfull, 3),
                    f"{dmdd * 100:+.1f}pp",
                    tag,
                ]
            )
        return rows

    full_anchor = stats_full["锚定 · MACD"]
    rows52 = table_rows(stats_full, full_anchor, False)
    rows31 = table_rows(stats_sub, anchor_sub, True)

    # 逐标的排序（按 rule_full 同口径夏普降序）
    per_code_sorted = sorted(
        per_code, key=lambda x: (-x["rule_full_sharpe"], x["code"])
    )
    n_better_rf_v23 = sum(
        1 for x in per_code_sorted if x["rule_full_sharpe"] > x["v23_sharpe"]
    )
    n_better_rf_v20 = sum(
        1 for x in per_code_sorted if x["rule_full_sharpe"] > x["v20_daily_sharpe"]
    )
    n_better_v20_v23 = sum(
        1 for x in per_code_sorted if x["v20_daily_sharpe"] > x["v23_sharpe"]
    )
    med = lambda k: float(np.median([x[k] for x in per_code_sorted]))
    med_rf, med_v20, med_v23, med_ov, med_bh = (
        med("rule_full_sharpe"),
        med("v20_daily_sharpe"),
        med("v23_sharpe"),
        med("v23_overlay_sharpe"),
        med("bh_sharpe"),
    )

    # 报告
    hdr = [
        "口径",
        "夏普",
        "前/中/后段",
        "年化",
        "最大回撤",
        "暴露",
        "日换手",
        "ΔSharpe",
        "MDD差",
        "§11",
    ]
    L = [
        "# V23 / V20 / rule_full 同口径对比（方案 A · 31 只 ETF 子面板 + 52 只全池参照）",
        "",
        f"> 脚本 `strategies/tech_indicators/v23_combo/research/06_same_caliber/_same_caliber.py` · "
        f"数据截至 **{asof}** · 面板区间 **{panel['dates'][0]} ~ {asof}** · "
        f"预热后有效评估从第 {panel['W'] + 1} 根起（WARMUP={panel['W']}）",
        "> 统一口径：52 只面板（31 只行业 ETF 前复权 + 21 条真实指数），"
        "**V23 家族成本与执行口径** = T 日收盘信号 → T+1 日收盘成交 → 收益自 T+2 起，"
        "单边 5bp、空仓货基 1.40% 年化、365 日历日、夏普 rf=0、等权日再平衡；"
        "三段夏普按 30/30/40 切分；§11 判定相对事前固定锚定 `MACD`（均要求暴露 ≥20%）。",
        "> **rule_full 31 策略搬迁**：逐标的选择沿用 `_rule_full.jsonl`（阶段一 `tier=配置` "
        "按 `delta_full` 取最优单体；阶段二 6 只 `tier=采纳` 组合：515880/159869/512980/"
        "159992/516780/159870），不再重选；信号复用 `_sig9.sig_set_v20`，行情换成**同一面板的 "
        "ETF 前复权收盘**（原报告是指数口径）；组合按 `_rule_plot._combo_raw` 重建，"
        "31 只行业 ETF 每腿 1/31 等权。",
        "> ⚠ 本表**不是样本外**：rule_full 的逐标的选择与 V20 的 `TV_BY_LEG` / `TV_BY_LEG_MONTH` "
        "均为全样本 / 选择段标定，且 rule_full 原选型用的是价格指数而非 ETF。"
        "§11 对 rule_full 行仅作参照。研究产物，不进每日操作报告 / 调度。",
        "",
        "## 1. 31 只 ETF 子面板（同池同价同引擎 · 主表）",
        "",
        "> 为什么主表用 31 只子面板：rule_full 只在 31 只行业 ETF 上做了逐标的选择，"
        "没有 21 条真实指数的对应策略；把 V20/V23 也在同一 31 只 ETF 上重算，"
        "才是纯同池对照（52 只全池的数字见 §2）。rule_full 原执行层行已补 1 根延迟，"
        "与其余行的 T+1 收盘成交对齐；去执行层行直接按目标仓位逐日 5bp 再平衡。",
        "",
        C.md_table(hdr, rows31),
        "",
        "> 读表提示：",
        f"> - rule_full 31 策略等权（去执行层）夏普 "
        f"{stats_sub['rule_full 31 策略等权 · 去执行层（V23 逐日 5bp）']['sharpe']:+.3f}、"
        f"原执行层 {stats_sub['rule_full 31 策略等权 · 原执行层（10pp+7日锁仓）']['sharpe']:+.3f}；"
        f"V20 日频 {stats_sub['V20 日频（31 只 ETF · TV_BY_LEG）']['sharpe']:+.3f}、"
        f"V20 月末 {stats_sub['V20 月末定仓（31 只 ETF · TV_BY_LEG_MONTH）']['sharpe']:+.3f}；"
        f"V23 原版 {stats_sub['V23 原版 · MACD+BOLL[pow2]']['sharpe']:+.3f}、"
        f"V23×V20 {stats_sub['V23×V20 叠加（31 只 ETF · 全局 20/10）']['sharpe']:+.3f}；"
        f"锚定 MACD {anchor_sub['sharpe']:+.3f}、买入持有 {bh_sub['sharpe']:+.3f}。",
        "> - 31 只 ETF 子面板与 52 只全池的差异主要来自 21 条真实指数腿（含美股/港股/黄金等"
        "长历史腿）与 2015 起 ETF 腿；同一策略在两个面板上的夏普不是同一批资产的结果。",
        "",
        "## 2. 52 只全池参照（现有同口径数字对账）",
        "",
        "> 与 §1 同一引擎、同一成本口径，仅标的池为 52 只全池（rule_full 无 52 只版本）。"
        "此表用于与 `_overlay_daily.md` / 此前同口径分析对账。",
        "",
        C.md_table(hdr, rows52),
        "",
        "## 3. 31 只 ETF 逐标的对比（各自最长可用历史 · V23 家族 `base.backtest` 口径）",
        "",
        "> 逐标的回测口径：信号仍用各自策略在同一只 ETF 前复权价上的结果；"
        "`base.backtest` 为 T 日收盘信号 → T+1 日收盘成交、单边 5bp、空仓 1.40%、365 日历日、"
        "WARMUP=60 根（每只标的自身历史起算）。`原报告选择段夏普` 为 `_rule_full.jsonl` 中"
        "该标的选择项的选择段夏普（指数口径、252 交易日年化、含 10pp+7日锁仓），"
        "与同口径列**不可直接比大小**，只作来源核对。",
        "",
        C.md_table(
            [
                "代码",
                "名称",
                "rule_full 策略",
                "原报告选择段夏普(指数)",
                "rule_full 同口径",
                "V20 日频",
                "V23 原版",
                "V23×V20",
                "买入持有",
            ],
            [
                [
                    x["code"],
                    x["name"],
                    x["rule_full_strategy"],
                    fx(x["rule_full_reported_sharpe"], 2),
                    fx(x["rule_full_sharpe"], 2),
                    fx(x["v20_daily_sharpe"], 2),
                    fx(x["v23_sharpe"], 2),
                    fx(x["v23_overlay_sharpe"], 2),
                    fx(x["bh_sharpe"], 2),
                ]
                for x in per_code_sorted
            ],
        ),
        "",
        "> 逐标的中位数（31 只）：rule_full 同口径 "
        f"{med_rf:+.2f} · V20 日频 {med_v20:+.2f} · V23 原版 {med_v23:+.2f} · "
        f"V23×V20 {med_ov:+.2f} · 买入持有 {med_bh:+.2f}；"
        f"rule_full 同口径跑赢 V23 原版 {n_better_rf_v23}/{len(per_code_sorted)} 只、"
        f"跑赢 V20 日频 {n_better_rf_v20}/{len(per_code_sorted)} 只，"
        f"V20 日频跑赢 V23 原版 {n_better_v20_v23}/{len(per_code_sorted)} 只。",
        "",
        "## 4. 口径边界与结论",
        "",
        "- **同口径能回答的问题**：在同一批 ETF 前复权价格、同一 5bp/1.40% 货基/365 日/等权"
        "日再平衡下，各策略的风险调整表现谁高谁低；以及「换个池子（52 只 vs 31 只）或"
        "换个成本口径」后结论是否翻转。",
        "- **同口径不能消除的差异**：① rule_full 的逐标的选择是**样本内**（用指数口径的"
        "选择段 70% 选出来的），迁到 ETF 价格/全样本评估仍带选择偏差；"
        "② V20 的 `TV_BY_LEG` / `TV_BY_LEG_MONTH` 是逐标的 35 对网格在样本内扫出的覆盖档；"
        "③ V23 的 6 信号组合是 52 只面板全样本 §11 + 前后段验证筛出来的；"
        "④ rule_full 的 10pp 步进 + 7 日锁仓是它自己的执行规则，去执行层行只回答"
        "「这部分规则值多少」，不是另一个生产策略。",
        "- **结论（读数字）**：同口径下 31 只 ETF 子面板的排序见 §1；"
        "若只看 31 只 ETF，rule_full 逐标的等权组合与 V20 日频 / 月末、V23 原版、"
        "V23×V20 之间的差距主要来自：信号规则本身（rule_full 是逐标的从 10 条里挑，"
        "V20/V23 是固定规则套全池）、以及 rule_full 每腿选型与 V20 逐标的 TV 覆盖的"
        "样本内优势。不要跨表把 §1 的 31 只数字与 §2 的 52 只数字比大小。",
        "- 明细机器可读数据见 `_same_caliber.json`；如需复核某只标的的选择，"
        "查 `rule_full/_rule_full.jsonl` 对应 `code` 的 `stage=1/2` 行。",
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    C.write_text(OUT_MD, L)

    out = {
        "asof": asof,
        "panel_start": panel["dates"][0],
        "panel_codes": 52,
        "etf_codes": 31,
        "caliber": {
            "engine": "V23 _combo_common.eval_signal (T close signal -> T+1 close trade -> return from T+2)",
            "fee_side": float(panel["fee"]),
            "cash_bar": float(panel["cash"]),
            "ann_days": float(panel["ann"]),
            "warmup": int(panel["W"]),
            "seg_split": [0.30, 0.30, 0.40],
            "anchor": "MACD",
        },
        "panel31": {k: clean_stats(v) for k, v in stats_sub.items()},
        "panel52": {
            k: clean_stats(v) for k, v in stats_full.items()
        },
        "per_code": per_code_sorted,
        "medians": {
            "rule_full": med_rf,
            "v20_daily": med_v20,
            "v23": med_v23,
            "v23_overlay": med_ov,
            "bh": med_bh,
            "n_rule_full_gt_v23": n_better_rf_v23,
            "n_rule_full_gt_v20": n_better_rf_v20,
            "n_v20_gt_v23": n_better_v20_v23,
        },
    }
    C.dump_json(OUT_JSON, out)
    print("JSON:", OUT_JSON)
    print("== panel31 ==")
    for k, s in stats_sub.items():
        print(f"  {k:46s} sharpe {s['sharpe']:+.3f} ann {s['ann']:+.1%} "
              f"mdd {s['mdd']:.1%} exp {s['exposure']:.1%}")
    print("== panel52 ==")
    for k, s in stats_full.items():
        print(f"  {k:46s} sharpe {s['sharpe']:+.3f} ann {s['ann']:+.1%} "
              f"mdd {s['mdd']:.1%} exp {s['exposure']:.1%}")


if __name__ == "__main__":
    main()
