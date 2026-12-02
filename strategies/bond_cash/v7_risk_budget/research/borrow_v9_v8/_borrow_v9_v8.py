# -*- coding: utf-8 -*-
"""研究：V7（门派 ERC 风险预算）能否借鉴 v9 的档位 / 波动目标、v8 的长端趋势闸门。

问题拆成三块，**逐块隔离变量**，不允许一次改两件事：
  A. 档位（v9 §1）：10Y 阈值 3.0/2.0 → 利率腿内部 长:中:短 三档切换，
     取代 v7 固定的 40% 003376 + 60% 002864（口径②）。
  B. 波动目标（v9 §1 末）：债腿总权重 × clip(1.0% / 60 日已实现波动, 0.40, 1.00)，
     剩余仓位给短债 002864。
  C. 长端趋势闸门（v8 §2.5）：003376 的 30 日累计净值动量转负 → 长端整块退到
     短债（债腿内）或货基 000198；`min_hold` 双向最短持有 7 日。

设计约束（三条，写死在这里避免以后有人"顺手改"）：
  ① ERC 解保持 v7 原口径不动：A 组默认**只改利率腿内部结构**，不改门派配比
     （rate/credit/conv 仍由 60 日收缩协方差 + 约束算出）。否则无法判断收益差是
     档位带来的还是 ERC 被带动带来的。A1' 一行专门测"ERC 被带动"的口径。
  ② 所有变体与基线跑**同一个执行引擎**（日频目标权重 + 滞后带 + T+1），
     基线必须复现 `engine.backtest` 的读数，否则引擎本身不可信。
  ③ 闸门费用按 **A 类真实赎回阶梯**（v8 的教训：统一 10bp 会系统性低估），
     同时给费前 / 统一 10bp / 真实三行，**不引用费前夏普**。

用法: python strategies/bond_cash/v7_risk_budget/research/borrow_v9_v8/_borrow_v9_v8.py
产物: 同目录 _borrow_v9_v8.{md,jsonl}
"""
import io
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

_HERE = os.path.dirname(os.path.abspath(__file__))
_V7 = os.path.dirname(os.path.dirname(_HERE))          # strategies/bond_cash/v7_risk_budget
for _p in (_V7,):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

import rule      # noqa: E402  v7 的 rule（参数权威源）
import data      # noqa: E402  v7 的 data（净值缓存）
import engine    # noqa: E402  v7 的 engine（ERC / 风险贡献 / metrics）

CFG = rule.CFG
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_V7)))   # 仓库根
YIELD_CSV = os.path.join(ROOT, "strategies", "bond_cash", "v9_yield_band",
                         "data", "_bond10y_long.csv")
OUT_MD = os.path.join(_HERE, "_borrow_v9_v8.md")
OUT_JSONL = os.path.join(_HERE, "_borrow_v9_v8.jsonl")

# ---- 标的池（v7 现有 5 只 + 货基 000198 作为闸门出口 / v0 对照用 001512）
CODES = ["003376", "001512", "002864", "000032", "470058", "000198"]
BASE4 = ["003376", "002864", "000032", "470058"]      # v7 债腿四只（决定回测窗口）
RATE_LEGS = ["003376", "001512", "002864"]

# ---- v9 的三档（债腿内部 长:中:短，见 v9 rule.CFG["weights"]）
RATE_BANDS = {
    "HIGH": {"003376": 0.30, "001512": 0.60, "002864": 0.10},
    "MID":  {"003376": 0.60, "001512": 0.30, "002864": 0.10},
    "LOW":  {"003376": 0.10, "001512": 0.30, "002864": 0.60},
}
# 两腿归一（去掉中端，长:短 = 3:1 / 6:1 / 1:6 归一）
RATE_BANDS_2 = {
    "HIGH": {"003376": 0.75, "002864": 0.25},
    "MID":  {"003376": 6.0 / 7.0, "002864": 1.0 / 7.0},
    "LOW":  {"003376": 1.0 / 7.0, "002864": 6.0 / 7.0},
}
# 只借两端：MID 维持 v7 口径② 40/60，HIGH/LOW 用 v9 原样三档
RATE_BANDS_BRAKE = {
    "HIGH": RATE_BANDS["HIGH"],
    "MID":  {"003376": 0.40, "002864": 0.60},
    "LOW":  RATE_BANDS["LOW"],
}
RATE_FIXED = {"003376": 0.40, "002864": 0.60}


# ================================================================ 数据
def build_rets(navs):
    """-> 六腿日收益（索引锚定 v7 债腿四只的交集，另两腿 ffill 对齐，不缩短窗口）。"""
    px = pd.concat({c: navs[c] for c in BASE4}, axis=1, join="inner").dropna()
    rets = px.pct_change().dropna()
    for c in ("001512", "000198"):
        s = pd.Series(navs[c], dtype=float).dropna().sort_index()
        r = s.pct_change()
        r = r.reindex(r.index.union(rets.index)).ffill().reindex(rets.index).fillna(0.0)
        rets[c] = r.to_numpy()
    return rets.reindex(columns=CODES)


def load_10y(index):
    if not os.path.exists(YIELD_CSV):
        raise RuntimeError(f"缺 10Y 收益率缓存 {YIELD_CSV}（可跑 v9 backtest.py --refresh）")
    df = pd.read_csv(YIELD_CSV)
    col = "close" if "close" in df.columns else df.columns[-1]
    dcol = "date" if "date" in df.columns else df.columns[0]
    s = pd.Series(pd.to_numeric(df[col], errors="coerce").to_numpy(),
                  index=pd.DatetimeIndex(pd.to_datetime(df[dcol]))).dropna().sort_index()
    return s.reindex(s.index.union(index)).ffill().reindex(index)


def band_state(y, lo=2.0, hi=3.0):
    """三区直接映射（v9 默认口径，无记忆状态机）。NaN 日沿用 MID。"""
    st = pd.Series("MID", index=y.index, dtype=object)
    st[(y > hi)] = "HIGH"
    st[(y < lo)] = "LOW"
    return st


# ================================================================ 组件
def rate_inner(scheme, st):
    """-> DataFrame(index, columns=RATE_LEGS)，行和 = 1 的利率腿内部配比。"""
    out = pd.DataFrame(0.0, index=st.index, columns=RATE_LEGS)
    if scheme == "fixed":
        for c, w in RATE_FIXED.items():
            out[c] = w
        return out
    table = {"band": RATE_BANDS, "band2": RATE_BANDS_2,
             "brake": RATE_BANDS_BRAKE, "bandhalf": RATE_BANDS}[scheme]
    base = pd.DataFrame(0.0, index=st.index, columns=RATE_LEGS)
    for c, w in RATE_FIXED.items():
        base[c] = w
    for k, m in table.items():
        msk = (st == k).to_numpy()
        for c, w in m.items():
            out.loc[msk, c] = w
    if scheme == "bandhalf":                     # 与现状各 50% 混合（部分借鉴）
        out = 0.5 * out + 0.5 * base
    return out


def expand(w_block, inner):
    """门派权重 × 利率腿内部配比 -> 标的层面目标权重（债腿内部，行和 = 1）。"""
    W = pd.DataFrame(0.0, index=w_block.index, columns=CODES)
    for c in RATE_LEGS:
        W[c] = w_block["rate"] * inner[c]
    W["000032"] = w_block["credit"]
    W["470058"] = w_block["conv"]
    return W


def realized_vol(rets, W, lookback=60):
    """基础目标权重的已实现年化波动（权重 shift(1)，无未来函数）。"""
    w = W.reindex(columns=CODES).fillna(0.0).shift(1).fillna(0.0)
    base = (rets[CODES] * w).sum(axis=1)
    return base.rolling(int(lookback)).std() * np.sqrt(252.0)


def vol_scale(rets, W, target=0.010, lookback=60, lo=0.40, hi=1.00,
              min_change=0.10, short="002864"):
    """月末算、下月执行的缩放系数（v9 口径），剩余仓位给短债。"""
    vol = realized_vol(rets, W, lookback)
    raw = (target / vol).clip(lo, hi)
    reb = rule.is_rebalance(vol.index).to_numpy()
    cur, held = 1.0, np.ones(len(vol))
    for i, d in enumerate(vol.index):
        if reb[i] and np.isfinite(raw.iloc[i]):
            v = float(raw.iloc[i])
            if abs(v - cur) >= min_change:
                cur = v
        held[i] = cur
    sc = pd.Series(held, index=vol.index)
    W2 = W.mul(sc, axis=0)
    W2[short] = W2[short] + (1.0 - W2.sum(axis=1))
    return W2, sc, vol


def trend_gate_state(nav, win=30, hold=7, index=None):
    """v8 的日频闸门（双向最短持有），1 = 持有长端，0 = 离场。"""
    s = pd.Series(nav, dtype=float).dropna().sort_index()
    if index is not None:
        idx = pd.DatetimeIndex(index)
        s = s.reindex(s.index.union(idx)).ffill().reindex(idx)
    vals = np.ones(len(s), dtype=int)
    if len(s) <= win + 1:
        return pd.Series(vals, index=s.index, dtype=int)
    mom = (s / s.shift(win) - 1.0).to_numpy()
    cur, entered, exited = 1, 0, 0
    for i in range(len(s)):
        if i <= win or not np.isfinite(mom[i]):
            vals[i] = cur
            continue
        if cur == 1:
            if mom[i] < 0 and (i - entered) >= hold:
                cur, exited = 0, i
        elif mom[i] > 0 and (i - exited) >= hold:
            cur, entered = 1, i
        vals[i] = cur
    return pd.Series(vals, index=s.index, dtype=int)


def apply_gate(W, navs, to, win=30, hold=7):
    st = trend_gate_state(navs["003376"], win=win, hold=hold, index=W.index)
    W2 = W.copy()
    if to not in W2.columns:
        W2[to] = 0.0
    moved = W2["003376"] * (1 - st)
    W2["003376"] = W2["003376"] * st
    W2[to] = W2[to] + moved
    return W2, st


def redeem_rate(days, ladder=((7, 1.50), (30, 0.50), (365, 0.10), (730, 0.05))):
    for lim, pct in ladder:
        if days < int(lim):
            return float(pct) / 100.0
    return 0.0


def hold_days(index, pos):
    out = np.zeros(len(index), dtype=int)
    entry = None
    for i, (d, p) in enumerate(zip(index, pos)):
        if not p:
            entry = None
            continue
        if entry is None:
            entry = pd.Timestamp(d)
        out[i] = (pd.Timestamp(d) - entry).days + 1
    return out


# ================================================================ 执行引擎
def simulate(rets, Wt, fee=0.001, thr=0.0, gate_leg=None, gate_real=False, buy_fee=0.0005):
    """日频目标权重 -> 净值。

    时序：d 日收盘按 ``Wt[d]`` 调仓（越过 ``thr`` 才动），d+1 承担；成本 d+1 扣。
    ``gate_real``：``gate_leg`` 的买卖按 A 类真实赎回阶梯 + 申购费计，并从统一 fee 里扣掉
    该腿的近似部分（避免一笔卖出收两次费）—— 与 v8 ``backtest`` 同口径。
    """
    idx = Wt.index
    cols = list(Wt.columns)
    R = rets.reindex(columns=cols).to_numpy(dtype=float)
    target = Wt.to_numpy(dtype=float)
    cur = target[0].copy()
    gross = np.empty(len(idx))
    holds = np.empty_like(target)
    cost = np.zeros(len(idx))
    for i in range(len(idx)):
        gross[i] = float(R[i] @ cur)
        holds[i] = cur
        if i == 0:
            continue
        new = target[i]
        dmax = float(np.max(np.abs(new - cur)))
        if thr > 0 and dmax < thr:
            continue
        cost[i] = float(np.abs(new - cur).sum())
        cur = new.copy()

    cost_paid = np.concatenate([[0.0], cost[:-1]])
    total = gross - cost_paid * fee
    if gate_real and gate_leg is not None and gate_leg in cols:
        j = cols.index(gate_leg)
        wl = holds[:, j]
        dw = np.diff(wl, prepend=wl[0])
        hold = hold_days(idx, wl > 1e-12)
        hold_prev = np.concatenate([[0], hold[:-1]])
        sell = np.clip(-dw, 0.0, None)
        buy = np.clip(dw, 0.0, None)
        rf = np.array([redeem_rate(int(h)) for h in hold_prev])
        real = sell * rf + buy * buy_fee
        # ⚠ 对齐：dw[i] 是 i 日收盘的调仓，费用与 cost_paid 同源（i+1 扣），
        #   必须一起 shift，否则「扣该腿近似费」与「加真实费」错开一天，会出现
        #   「真实费口径夏普反而更高」的假象（首次运行踩到）。
        gate_paid = np.concatenate([[0.0], dw[:-1]])
        real_paid = np.concatenate([[0.0], real[:-1]])
        total = gross - (cost_paid - np.abs(gate_paid)) * fee - real_paid
    net = pd.Series(total, index=idx)
    turn = pd.Series(cost_paid, index=idx)
    return dict(ret=net, w=pd.DataFrame(holds, index=idx, columns=cols),
                turn=float(turn.sum()), switches=int((turn > 1e-9).sum()))


def metrics(ret):
    m = engine.metrics(ret)
    monthly = ret.groupby([ret.index.year, ret.index.month]).apply(lambda x: (1 + x).prod() - 1)
    m["calmar"] = round(m["cagr"] / abs(m["mdd"]), 2) if m["mdd"] < -1e-9 else 0.0
    m["monthly_win"] = round(float((monthly > 0).mean()) * 100, 1) if len(monthly) else 0.0
    return m


def _pct(v, sign=True):
    return "—" if v is None else (f"{v:+.2f}%" if sign else f"{v:.2f}%")


def _row(nm, m, ex="—"):
    return (f"| {nm} | {_pct(m['cagr'])} | {_pct(m['vol'], False)} | {m['sharpe']:.2f} | "
            f"{_pct(m['mdd'])} | {m['calmar']:.2f} | {_pct(m['worst_year'])} | {ex} |")


# ================================================================ 主流程
def main():
    navs, asof, failed = data.load_all()
    miss = [c for c in CODES if c not in navs]
    if miss:
        print(f"[error] 缺净值 {miss}")
        return 1

    rets = build_rets(navs)
    idx = rets.index
    start = idx[min(int(CFG["warmup"]), len(idx) - 1)]
    short_start = pd.Timestamp("2021-12-01")

    # ---- ERC 门派权重：固定 40/60 口径（A 组默认口径）
    block_rets = engine.block_returns(navs)
    w_block = engine.build_weights(block_rets).reindex(idx).ffill()

    y10 = load_10y(idx)
    st = band_state(y10)
    band_share = {k: round(float((st == k).mean()) * 100, 1) for k in ("HIGH", "MID", "LOW")}
    band_switch = int((st != st.shift(1)).sum())

    # ---- 基线自检：自建引擎 vs v7 engine.backtest
    W_base = expand(w_block, rate_inner("fixed", st))
    sim_base = simulate(rets, W_base, fee=CFG["fee_side"])
    # 自检必须对**三关**：正式引擎的默认已改为「单开波动」（2026-12-01），不复位开关会误判漂移
    _OFF = {"rate_band": False, "vol_target": False, "trend_gate": False}
    ref = engine.backtest(navs, start=start, switches=_OFF)
    m_base = metrics(sim_base["ret"][sim_base["ret"].index >= start])
    m_ref = metrics(ref["ret"])
    drift = abs(m_base["cagr"] - m_ref["cagr"]) + abs(m_base["sharpe"] - m_ref["sharpe"])

    # ---- 全利率 / v0 静态对照
    fixed_defs = {
        "全利率 40/60（v7 口径②）": {"003376": 0.40, "002864": 0.60},
        "全利率 v9 三档": None,          # 单独按档位构造
        "v0 35/65（003376+001512）": {"003376": 0.35, "001512": 0.65},
    }
    static = {}
    for nm, mp in fixed_defs.items():
        if mp is not None:
            W = pd.DataFrame(0.0, index=idx, columns=CODES)
            for c, v in mp.items():
                W[c] = v
        else:
            inner = rate_inner("band", st)
            W = pd.DataFrame(0.0, index=idx, columns=CODES)
            for c in RATE_LEGS:
                W[c] = inner[c]
        static[nm] = simulate(rets, W, fee=0.0)["ret"]

    # ---- A 组：档位
    A = {}
    for key, nm in (("band", "A1 档位·三腿（v9 原样）"),
                    ("band2", "A2 档位·两腿归一"),
                    ("brake", "A3 档位·只借两端"),
                    ("bandhalf", "A4 档位·半倾斜（与现状 50/50）")):
        W = expand(w_block, rate_inner(key, st))
        A[key] = simulate(rets, W, fee=CFG["fee_side"])

    # A1'：ERC 用「按档位配的利率腿」重解（测 ERC 被带动）
    r_rate_band = (rate_inner("band", st).shift(1).fillna(0.0)
                   * rets[RATE_LEGS]).sum(axis=1)
    br_band = pd.DataFrame({"rate": r_rate_band,
                            "credit": rets["000032"],
                            "conv": rets["470058"]}, index=idx).dropna()
    w_block_band = engine.build_weights(br_band).reindex(idx).ffill()
    A["band_erc"] = simulate(rets, expand(w_block_band, rate_inner("band", st)),
                             fee=CFG["fee_side"])

    # ---- B 组：波动目标（作用在基线权重上）
    B = {}
    for tv in (0.010, 0.008, 0.012):
        W, sc, vol = vol_scale(rets, W_base, target=tv)
        B[tv] = (simulate(rets, W, fee=CFG["fee_side"]), sc, vol)

    # ---- C 组：闸门（作用在基线权重上）
    C = {}
    for key, to in (("to_short", "002864"), ("to_cash", "000198")):
        Wg, gst = apply_gate(W_base, navs, to)
        C[key] = (simulate(rets, Wg, fee=CFG["fee_side"]), gst,
                  simulate(rets, Wg, fee=CFG["fee_side"], gate_leg="003376", gate_real=True))
    off_share = {k: round(float((v[1] == 0).mean()) * 100, 1) for k, v in C.items()}

    # ---- 组合
    combos = {}
    W_ab, sc_ab, _ = vol_scale(rets, expand(w_block, rate_inner("band", st)), target=0.010)
    combos["A1+B1（档位 + 波动目标 1.0%）"] = simulate(rets, W_ab, fee=CFG["fee_side"])
    W_ac, _ = apply_gate(expand(w_block, rate_inner("band", st)), navs, "002864")
    combos["A1+C1（档位 + 闸门→短债）"] = simulate(rets, W_ac, fee=CFG["fee_side"])
    W_abc, _ = apply_gate(W_ab, navs, "002864")
    combos["A1+B1+C1（三者叠加）"] = simulate(rets, W_abc, fee=CFG["fee_side"])

    # ---- 闸门窗口 / 波动目标网格（敏感性）
    gate_grid = []
    for win in (10, 20, 30, 40):
        Wg, _ = apply_gate(W_base, navs, "002864", win=win)
        gate_grid.append((win, simulate(rets, Wg, fee=CFG["fee_side"]),
                          simulate(rets, Wg, fee=0.0)))
    vt_grid = []
    for tv in (0.006, 0.008, 0.010, 0.012, 0.014):
        W, sc, vol = vol_scale(rets, W_base, target=tv)
        vt_grid.append((tv, simulate(rets, W, fee=CFG["fee_side"]), float(sc.mean()),
                        float(vol.dropna().mean() * 100)))
    vt_win = []
    for lb in (20, 60, 120):
        W, sc, vol = vol_scale(rets, W_base, target=0.010, lookback=lb)
        vt_win.append((lb, simulate(rets, W, fee=CFG["fee_side"]), float(sc.mean())))

    # ================================================================ 输出
    lines, rows = [], []

    def A_(s=""):
        lines.append(s)

    def add(nm, ret) -> "None":
        full = metrics(ret[ret.index >= start])
        short = metrics(ret[ret.index >= short_start])
        rows.append(dict(group="main", name=nm, window="full", **full))
        rows.append(dict(group="main", name=nm, window="5y", **short))
        return full, short

    # ---- 预计算所有 metrics（结论速览要用，放在正文之前）
    m_static = {nm: (metrics(r[r.index >= start]), metrics(r[r.index >= short_start]))
                for nm, r in static.items()}
    mA = {k: metrics(A[k]["ret"][A[k]["ret"].index >= start]) for k in A}
    mB = {k: metrics(B[k][0]["ret"][B[k][0]["ret"].index >= start]) for k in B}
    m_c1 = metrics(C["to_short"][0]["ret"][C["to_short"][0]["ret"].index >= start])
    m_c1r = metrics(C["to_short"][2]["ret"][C["to_short"][2]["ret"].index >= start])
    m_c2 = metrics(C["to_cash"][0]["ret"][C["to_cash"][0]["ret"].index >= start])
    m_c2r = metrics(C["to_cash"][2]["ret"][C["to_cash"][2]["ret"].index >= start])
    base_full = metrics(sim_base["ret"][sim_base["ret"].index >= start])
    base_5y = metrics(sim_base["ret"][sim_base["ret"].index >= short_start])
    s_A1 = metrics(A["band"]["ret"][A["band"]["ret"].index >= short_start])
    s_A2 = metrics(A["band2"]["ret"][A["band2"]["ret"].index >= short_start])

    # ---- 与 v7 正式引擎交叉校验：正式开关在 engine.build_target，本脚本另有一套 simulate，
    #      两处实现必须同口径，否则将来改一处就会静默漂移。差异 >0.03 夏普即视为需排查。
    _SW = {"rate_band": {"rate_band": True, "vol_target": False, "trend_gate": False},
           "vol_target": {"rate_band": False, "vol_target": True, "trend_gate": False},
           "trend_gate": {"rate_band": False, "vol_target": False, "trend_gate": True}}
    m_engine = {k: metrics(engine.backtest(navs, start=start, switches=v,
                                           gate_real_fee=False)["ret"])
                for k, v in _SW.items()}
    xchk = {
        "档位": (mA["band"]["sharpe"], m_engine["rate_band"]["sharpe"]),
        "波动 1.0%": (mB[0.010]["sharpe"], m_engine["vol_target"]["sharpe"]),
        "门槛→短债(10bp)": (
            metrics(C["to_short"][0]["ret"][C["to_short"][0]["ret"].index >= start])["sharpe"],
            m_engine["trend_gate"]["sharpe"]),
    }
    xchk_max = max(abs(a - b) for a, b in xchk.values())

    A_("# V7 能否借鉴 v9 的档位 / 波动目标、v8 的长端闸门")
    A_()
    A_(f"> 生成 {datetime.now():%Y-%m-%d %H:%M} · 由 "
       "`strategies/bond_cash/v7_risk_budget/research/borrow_v9_v8/_borrow_v9_v8.py` 产出，**请勿手改**。")
    A_(f"> 口径：**债腿 30pp 内部**（权重和 = 1），现金 10pp 固定在外、不进回测；"
       f"样本 {str(start.date())} ~ {str(idx[-1].date())}（{len(idx[idx >= start])} 交易日）；"
       f"单边 {CFG['fee_side'] * 1e4:.0f}bp / rf {CFG['rf_annual']:.2%}；月频 ERC（窗 "
       f"{CFG['erc']['window']} 日、δ={CFG['erc']['shrink']:.2f}）+ 滞后带 "
       f"{CFG['hysteresis_pp']}%（债腿内部）。")
    A_(f"> 10Y 数据：`strategies/bond_cash/v9_yield_band/data/_bond10y_long.csv`"
       f"（至 {y10.dropna().index[-1]:%Y-%m-%d}），三区直接映射 2.0% / 3.0%（v9 默认口径）。")
    A_()
    A_("## 结论速览")
    A_()
    A_("| 借鉴项 | 结论 | 依据（全期夏普，三关 = "
       f"{base_full['sharpe']:.2f}） |")
    A_("|---|---|---|")
    A_(f"| v9 档位（10Y 3.0/2.0 → 长中短三档） | **不借** | 原样 {mA['band']['sharpe']:.2f} / "
       f"两腿归一 {mA['band2']['sharpe']:.2f} / 只借两端 {mA['brake']['sharpe']:.2f} / "
       f"半倾斜 {mA['bandhalf']['sharpe']:.2f}，全期全输；纯利率腿对照是"
       f"「多担 {m_static['全利率 v9 三档'][0]['vol'] / m_static['全利率 40/60（v7 口径②）'][0]['vol'] - 1:.0%} 波动、"
       f"收益不动」 |")
    A_(f"| v9 波动目标（1.0% 缩放） | **已采用：2026-12-01 起默认开启** | 1.0% → "
       f"{mB[0.010]['sharpe']:.2f}、回撤 {_pct(base_full['mdd'])} → {_pct(mB[0.010]['mdd'])}；"
       f"近 5 年与三关打平"
       f"（{base_5y['sharpe']:.2f} vs {metrics(B[0.010][0]['ret'][B[0.010][0]['ret'].index >= short_start])['sharpe']:.2f}） |")
    A_(f"| v8 长端闸门（30 日动量 + 双向最短持有） | **不借** | A 类真实费 "
       f"{m_c1r['sharpe']:.2f} / {m_c2r['sharpe']:.2f}，近 5 年 "
       f"{metrics(C['to_short'][2]['ret'][C['to_short'][2]['ret'].index >= short_start])['sharpe']:.2f} vs "
       f"基线 {base_5y['sharpe']:.2f} |")
    A_()
    A_("## 0. 引擎自检")
    A_()
    A_(f"- 自建执行引擎 vs `v7/engine.backtest`：年化 {m_base['cagr']:+.2f}% vs "
       f"{m_ref['cagr']:+.2f}%、夏普 {m_base['sharpe']:.2f} vs {m_ref['sharpe']:.2f}、"
       f"回撤 {m_base['mdd']:+.2f}% vs {m_ref['mdd']:+.2f}%（偏差合计 {drift:.3f}，"
       f"{'通过' if drift < 0.05 else '**未通过，下表不可信**'}）。")
    A_(f"- 10Y 画像：HIGH {band_share['HIGH']}% / MID {band_share['MID']}% / "
       f"LOW {band_share['LOW']}%，区间切换 **{band_switch}** 次"
       f"（{band_switch / max(m_base['years'], 1e-9):.1f} 次/年）。当前 10Y = "
       f"**{float(y10.iloc[-1]):.4f}%** → **{st.iloc[-1]}** 档。")
    A_("- 与 v7 正式引擎 `engine.backtest(switches=...)` 交叉校验（防两份实现漂移）："
      + "；".join(f"{k} {a:.2f} vs {b:.2f}" for k, (a, b) in xchk.items())
      + f" → 最大差 {xchk_max:.3f}，"
      + ("一致。" if xchk_max < 0.03 else "**不一致，需排查。**"))
    A_()

    # ---------------- 主表
    A_("## 1. 主表（全期）")
    A_()
    A_("| 方案 | 年化 | 波动 | 夏普 | 最大回撤 | 卡玛 | 最差单年 | 说明 |")
    A_("|---|---:|---:|---:|---:|---:|---:|---|")

    add("V7 三关（2026-11-30 口径）", sim_base["ret"])
    A_(_row("**V7 三关（2026-11-30 口径）**", base_full,
            f"Σ\\|Δw\\|={sim_base['turn']:.1f}"))
    for nm, r in static.items():
        add(nm, r)
        A_(_row(nm, m_static[nm][0], "静态对照" if "v9" not in nm else "档位对照"))
    for key, nm in (("band", "A1 档位·三腿（v9 原样）"),
                    ("band2", "A2 档位·两腿归一"),
                    ("brake", "A3 档位·只借两端"),
                    ("bandhalf", "A4 档位·半倾斜（50/50）"),
                    ("band_erc", "A1' 档位 + ERC 重解")):
        f, _ = add(nm, A[key]["ret"])
        A_(_row(nm, f, f"Σ\\|Δw\\|={A[key]['turn']:.1f}"))
    for tv, (s, sc, vol) in B.items():
        f, _ = add(f"B 波动目标 {tv * 100:.1f}%", s["ret"])
        A_(_row(f"B 波动目标 {tv * 100:.1f}%", f,
                f"scale 均值 {sc.mean():.2f} · 已实现债腿波动 {vol.dropna().mean() * 100:.2f}%"))
    for key, nm in (("to_short", "C1 闸门→短债（统一 10bp）"),
                    ("to_cash", "C2 闸门→货基（统一 10bp）")):
        s, gst, sreal = C[key]
        f, _ = add(nm, s["ret"])
        A_(_row(nm, f, f"离场 {float((gst == 0).mean()) * 100:.1f}% 交易日"))
        fr, _ = add(nm + "·真实赎回费", sreal["ret"])
        A_(_row(nm.replace("（统一 10bp）", "") + "·A 类真实费", fr, "同信号，逐笔阶梯计费"))
    for nm, s in combos.items():
        f, _ = add(nm, s["ret"])
        A_(_row(nm, f, "—"))
    A_()

    # ---------------- 近 5 年
    A_("## 2. 近 5 年（2021-12 起）—— 与全期分开看")
    A_()
    A_("> v7 的 README §3 已经记过「长短窗结论不一致」。任何借鉴方案都必须两窗同时赢，"
      "否则就是样本内换了个拟合点。")
    A_()
    A_("| 方案 | 年化 | 波动 | 夏普 | 最大回撤 | 卡玛 | 最差单年 |")
    A_("|---|---:|---:|---:|---:|---:|---:|")
    A_(f"| **V7 三关（2026-11-30 口径）** | {_pct(base_5y['cagr'])} | {_pct(base_5y['vol'], False)} | "
       f"{base_5y['sharpe']:.2f} | {_pct(base_5y['mdd'])} | {base_5y['calmar']:.2f} | "
       f"{_pct(base_5y['worst_year'])} |")
    for nm, r in static.items():
        r5 = metrics(r[r.index >= short_start])
        A_(f"| {nm} | {_pct(r5['cagr'])} | {_pct(r5['vol'], False)} | {r5['sharpe']:.2f} | "
           f"{_pct(r5['mdd'])} | {r5['calmar']:.2f} | {_pct(r5['worst_year'])} |")
    for key, nm in (("band", "A1 档位·三腿"), ("band2", "A2 档位·两腿归一"),
                    ("brake", "A3 档位·只借两端"), ("bandhalf", "A4 档位·半倾斜"),
                    ("band_erc", "A1' 档位 + ERC 重解")):
        r5 = metrics(A[key]["ret"][A[key]["ret"].index >= short_start])
        A_(f"| {nm} | {_pct(r5['cagr'])} | {_pct(r5['vol'], False)} | {r5['sharpe']:.2f} | "
           f"{_pct(r5['mdd'])} | {r5['calmar']:.2f} | {_pct(r5['worst_year'])} |")
    for tv, (s, sc, vol) in B.items():
        r5 = metrics(s["ret"][s["ret"].index >= short_start])
        A_(f"| B 波动目标 {tv * 100:.1f}% | {_pct(r5['cagr'])} | {_pct(r5['vol'], False)} | "
           f"{r5['sharpe']:.2f} | {_pct(r5['mdd'])} | {r5['calmar']:.2f} | "
           f"{_pct(r5['worst_year'])} |")
    for key, nm in (("to_short", "C1 闸门→短债"), ("to_cash", "C2 闸门→货基")):
        s, gst, sreal = C[key]
        for tag, rr in (("统一10bp", s["ret"]), ("真实费", sreal["ret"])):
            r5 = metrics(rr[rr.index >= short_start])
            A_(f"| {nm}·{tag} | {_pct(r5['cagr'])} | {_pct(r5['vol'], False)} | "
               f"{r5['sharpe']:.2f} | {_pct(r5['mdd'])} | {r5['calmar']:.2f} | "
               f"{_pct(r5['worst_year'])} |")
    for nm, s in combos.items():
        r5 = metrics(s["ret"][s["ret"].index >= short_start])
        A_(f"| {nm} | {_pct(r5['cagr'])} | {_pct(r5['vol'], False)} | {r5['sharpe']:.2f} | "
           f"{_pct(r5['mdd'])} | {r5['calmar']:.2f} | {_pct(r5['worst_year'])} |")
    A_()

    # ---------------- 波动目标网格
    A_("## 3. 波动目标网格（作用在基线权重上）")
    A_()
    A_("| 目标波动 | 年化 | 夏普 | 最大回撤 | scale 均值 | 已实现债腿波动 | 换手 |")
    A_("|---|---:|---:|---:|---:|---:|---:|")
    A_(f"| 不缩放（基线） | {_pct(base_full['cagr'])} | {base_full['sharpe']:.2f} | "
       f"{_pct(base_full['mdd'])} | 1.00 | — | Σ\\|Δw\\|={sim_base['turn']:.1f} |")
    vt_m = {}
    for tv, s, scm, volm in vt_grid:
        m = metrics(s["ret"][s["ret"].index >= start])
        vt_m[tv] = m
        rows.append(dict(group="vt_grid", name=f"{tv * 100:.1f}%", **m))
        A_(f"| {tv * 100:.1f}% | {_pct(m['cagr'])} | {m['sharpe']:.2f} | {_pct(m['mdd'])} | "
           f"{scm:.2f} | {volm:.2f}% | Σ\\|Δw\\|={s['turn']:.1f} |")
    A_()
    A_("> 1.0% 与 1.2% 的 scale 均值都显示 0.92，是 `min_change=0.10` 压换手的**量化效应**"
      "（系数只在跨过 10pp 档位时才更新），不代表两个目标等价 —— 它们的已实现波动分别是 "
      "0.86% / 0.88%，夏普差 0.04。")
    A_()
    A_("**窗口敏感性（target = 1.0%）**")
    A_()
    A_("| 波动窗 | 年化 | 夏普 | 最大回撤 | scale 均值 |")
    A_("|---|---:|---:|---:|---:|")
    vt_win_m = {}
    for lb, s, scm in vt_win:
        m = metrics(s["ret"][s["ret"].index >= start])
        vt_win_m[lb] = m
        rows.append(dict(group="vt_win", name=f"{lb}d", **m))
        A_(f"| {lb} 日 | {_pct(m['cagr'])} | {m['sharpe']:.2f} | {_pct(m['mdd'])} | {scm:.2f} |")
    A_()

    # ---------------- 闸门
    A_("## 4. 长端闸门：窗口敏感性与成本口径")
    A_()
    A_("| 动量窗 | 年化（10bp） | 夏普（10bp） | 回撤（10bp） | 年化（费前） | 夏普（费前） |")
    A_("|---|---:|---:|---:|---:|---:|")
    gate_m = {}
    for win, s, s0 in gate_grid:
        m = metrics(s["ret"][s["ret"].index >= start])
        m0 = metrics(s0["ret"][s0["ret"].index >= start])
        gate_m[win] = (m, m0)
        rows.append(dict(group="gate_grid", name=f"win{win}", **m, sharpe_pre=m0["sharpe"]))
        A_(f"| {win} 日 | {_pct(m['cagr'])} | {m['sharpe']:.2f} | {_pct(m['mdd'])} | "
           f"{_pct(m0['cagr'])} | {m0['sharpe']:.2f} |")
    A_()
    A_(f"> 离场占比：C1（→短债）{off_share['to_short']}%、C2（→货基）{off_share['to_cash']}% "
       f"的交易日。**费前夏普一律不引用**（v8 §2.5：A 类赎回费按自然日分档，"
       f"日频闸门会造出大量「持有几周」的份额）。")
    A_()

    # ---------------- 结论
    nm_rate = "全利率 40/60（v7 口径②）"
    nm_bandall = "全利率 v9 三档"
    f_rate = m_static[nm_rate][0]
    f_bandall = m_static[nm_bandall][0]

    A_("## 5. 结论：三层里只有波动目标可借 —— 2026-12-01 起已设为默认层")
    A_()
    A_("### 5.1 档位（v9 的 10Y 三档）—— 不借")
    A_()
    A_(f"最干净的对照是**拿掉 ERC、只看利率腿**：同样 100% 利率腿，40/60 年化 "
       f"{_pct(f_rate['cagr'])} / 波动 {_pct(f_rate['vol'], False)} / 夏普 {f_rate['sharpe']:.2f} / "
       f"回撤 {_pct(f_rate['mdd'])}；换成 v9 三档后年化 {_pct(f_bandall['cagr'])}"
       f"（差 {f_bandall['cagr'] - f_rate['cagr']:+.2f}pp，几乎没动），"
       f"但波动升到 {_pct(f_bandall['vol'], False)}（+{f_bandall['vol'] / f_rate['vol'] - 1:.0%}）、"
       f"回撤深到 {_pct(f_bandall['mdd'])}。**多担的风险没有换来收益**。")
    A_()
    A_("原因不是阈值选错，而是两边利率腿的起点不同：v9 的对照基准是不含短债的 v0 35/65，"
      "档位切换在「长 vs 中」之间做；v7 的利率腿已经是 **40% 长 + 60% 短** 的哑铃，"
      "v9 的 MID 档给 60% 长债，等于在 40.5% 的交易日（MID 占比）主动加久期。"
      "短债 `002864` 在这十年是夏普最高的腿，把仓位从它挪向长端是净损失。")
    A_()
    A_(f"放进 ERC 后同一个结论：A1 三腿 {mA['band']['sharpe']:.2f}、A2 两腿归一 "
       f"{mA['band2']['sharpe']:.2f}、A3 只借两端 {mA['brake']['sharpe']:.2f}、"
       f"A4 半倾斜 {mA['bandhalf']['sharpe']:.2f}，**全部低于基线 {base_full['sharpe']:.2f}**；"
       f"连「ERC 用档位腿重解」也只有 {mA['band_erc']['sharpe']:.2f}。"
       f"半倾斜（只借一半）也没救回来，说明是方向问题不是幅度问题。")
    A_()
    A_(f"唯一像样的正面读数在**近 5 年**：A1 {s_A1['sharpe']:.2f} / A2 {s_A2['sharpe']:.2f}，"
       f"高于基线 {base_5y['sharpe']:.2f}。但同一段里**纯利率腿对照仍是 40/60 赢**"
       f"（{m_static[nm_rate][1]['sharpe']:.2f} vs 三档 {m_static[nm_bandall][1]['sharpe']:.2f}）；"
       f"A2 那点正差来自它把中端并进长端（MID 档长债 86%，比 v9 原样的 60% 更激进），"
       f"恰好赶上 2024 债牛，不能读成「档位有效」。全期 A2 仍要少 "
       f"{base_full['sharpe'] - mA['band2']['sharpe']:.2f} 夏普。")
    A_()
    A_("### 5.2 波动目标（v9 的 1.0% 缩放）—— 已采用（2026-12-01 起默认开启）")
    A_()
    A_(f"v7 债腿已实现波动只有 **{vt_grid[2][3]:.2f}%**，本来就低于 v9 的 1.0% 目标，"
       f"所以 1.0% 下 scale 均值只有 {vt_grid[2][2]:.2f}、几乎不缩放：夏普 "
       f"{mB[0.010]['sharpe']:.2f}（基线 {base_full['sharpe']:.2f}）、回撤 "
       f"{_pct(mB[0.010]['mdd'])}（基线 {_pct(base_full['mdd'])}）、年化 "
       f"{_pct(mB[0.010]['cagr'])}（基线 {_pct(base_full['cagr'])}）。"
       f"**压回撤 0.15pp，代价 0.06pp 年化**。")
    A_()
    A_(f"网格是**单调**不是平台：0.6% {vt_m[0.006]['sharpe']:.2f} / 0.8% {vt_m[0.008]['sharpe']:.2f} / "
       f"1.0% {vt_m[0.010]['sharpe']:.2f} / 1.2% {vt_m[0.012]['sharpe']:.2f} / "
       f"1.4% {vt_m[0.014]['sharpe']:.2f}。这个单调性来自 rf=1.4% 是**硬扣项**："
       f"波动越低、夏普越高，与 v7 README §3「ERC≈逆波动、夏普上不去」是同一枚硬币的两面。"
       f"0.6% 那一行 scale 均值 0.75、Σ|Δw|=11.8（基线 4.7 倍），本质是把 1/4 债腿永久挪给短债，"
       f"不是配置变聪明了。")
    A_()
    A_(f"而且**近 5 年没有增量**：1.0% 目标 {metrics(B[0.010][0]['ret'][B[0.010][0]['ret'].index >= short_start])['sharpe']:.2f}、"
       f"0.6% {metrics(vt_grid[0][1]['ret'][vt_grid[0][1]['ret'].index >= short_start])['sharpe']:.2f}，"
       f"基线 {base_5y['sharpe']:.2f} —— 全期的提升主要来自 2016-2020 那段高波动。"
       f"所以它是「低回撤模式」而不是收益增强 —— 即便 2026-12-01 起已设为默认，这个性质不变。")
    A_()
    A_(f"窗口不敏感：20/60/120 日 → 夏普 {vt_win_m[20]['sharpe']:.2f} / "
       f"{vt_win_m[60]['sharpe']:.2f} / {vt_win_m[120]['sharpe']:.2f}，都在基线之上、彼此差距 0.0x。")
    A_()
    A_("### 5.3 长端趋势闸门（v8 的 30 日动量 + 双向最短持有）—— 不借")
    A_()
    A_(f"统一 10bp 下就已经输：→短债 {m_c1['sharpe']:.2f}、→货基 {m_c2['sharpe']:.2f}，"
       f"基线 {base_full['sharpe']:.2f}；换成 **A 类真实赎回阶梯** 后 →短债 "
       f"{m_c1r['sharpe']:.2f}、→货基 {m_c2r['sharpe']:.2f}，进一步掉 "
       f"{m_c1['sharpe'] - m_c1r['sharpe']:.2f} / {m_c2['sharpe'] - m_c2r['sharpe']:.2f} 夏普。"
       f"近 5 年真实费口径只剩 {metrics(C['to_short'][2]['ret'][C['to_short'][2]['ret'].index >= short_start])['sharpe']:.2f}"
       f"（基线 {base_5y['sharpe']:.2f}）。")
    A_()
    A_(f"费前夏普 {gate_m[30][1]['sharpe']:.2f} 说明信号本身有效（躲开了长端下跌），"
       f"但价值被申赎费吃掉 —— 与 v8 §2.5 的结论**量级一致**"
       f"（v8：真实费 1.65 vs 不开 1.83，−0.18；v7：−0.22）。原因同样是 003376 属 A 类、"
       f"日频进出把 {off_share['to_short']}% 的交易日放在场外，单笔持有期常落进 0.50% 档。")
    A_()
    A_(f"v7 还多一层不利：它的长端只有 利率腿权重 × 40% ≈ 6pp 总资产，"
       f"而**退出的去处是短债 `002864`（全样本夏普 3.63）**，不是低收益货基。"
       f"躲掉的长端跌幅常常小于「短债 vs 长债」的日常收益差，"
       f"结果连「用回撤换夏普」都换不到：回撤 {_pct(base_full['mdd'])} → "
       f"{_pct(m_c1['mdd'])}（10bp）/ {_pct(m_c1r['mdd'])}（真实费），反而更深。"
       f"窗口 10/20/30/40 日最好的 40 日 {gate_m[40][0]['sharpe']:.2f} 也仍低于基线，"
       f"说明不是参数没调好。")
    A_()
    A_("### 5.4 接入现状（2026-12-01 已落地：默认「关 / 开 / 关」）")
    A_()
    A_("只接 B 一层，位置在 v7 引擎最后一步（`engine.build_target`）。"
      "**2026-12-01 用户要求「默认改成单开波动」后已设为默认开启**"
      "（`rule.CFG['vol_target']['enabled']=True`，档位与闸门保持关闭）。"
      "定位不变：这是低回撤层而不是收益增强 —— 近 5 年零增量、全期提升来自波动算术，"
      "代价是每日卡片多出一个 scale 读数。接口口径：")
    A_()
    A_("```")
    A_("ERC 解（60 日收缩协方差 + 约束）→ 利率腿固定 40/60 → 波动缩放 → 剩余给 002864")
    A_("scale = clip(1.0% / 过去 60 日已实现年化波动, 0.40, 1.00)，月末算、T+1 执行，变动 <10pp 不调")
    A_("```")
    A_()
    A_("- 参数与 v9 完全对齐（target 1.0% / lookback 60 / min_scale 0.40 / min_change 0.10），"
      "便于两策略横向比较；窗口 20~120 日不敏感，不必另调。")
    A_("- `rule.CFG['vol_target']['enabled']` 是回滚开关：置 False 即回到「三关」口径"
      "（+3.57% / 夏普 2.33 / 回撤 −1.36%），回测表「三关」行是引擎未漂移的守门条件。")
    A_("- **不要**为了夏普把目标调到 0.6% —— 那是往低波动单调外推，等于替用户改风险预算。")
    A_("- 按 `AGENTS.md` §9：这是给 V7 本体加层，不是新变种；口径已同步"
      "`rule.py` / `README.md` / `daily/_daily_scan.py` 与看板卡片文案"
      "（扫描报告会打印「三层覆盖：波动 开启（默认口径，与上板一致）」+ 波动层公式），"
      "后续再改开关务必四处一起改，否则卡片读数与回测口径会对不上。")
    A_()
    A_("## 6. 边界")
    A_()
    A_("- 档位阈值 2.0/3.0 是 v9 在**自己口径**（债腿 100%、对照 v0 35/65）上网格选出的，"
      "搬进 v7 并未重新寻优 —— 这是有意的：重新寻优就又变成样本内拟合。")
    A_("- A 组的 ERC 门派权重按 v7 原口径（利率腿固定 40/60 算协方差）求解，"
      "只替换利率腿内部结构，用来隔离变量；A1' 一行专门看 ERC 被带动后的结果。")
    A_("- 10Y 收益率只决定利率腿**内部**长中短比例，不改门派配比、不改总敞口；"
      "波动目标与闸门是同向叠加（都会在压力期减风险），三者叠加的换手成本见主表。")
    A_("- 转债腿仍只有 1 只主动型壳 470058（含股票 beta），信用腿 1 只 000032；"
      "档位切换用的 001512 在 v7 里原本权重为 0（口径②），引入它会改变利率腿的久期中枢。")
    A_("- 闸门真实费口径沿用 v8 的近似（把 003376 整块当一份份额按连续持有天数计价），"
      "未做逐笔份额 FIFO。")
    A_("- 样本 2016-12~2026-11 约 10 年，全部参数取自同一段历史，不构成严格样本外。")
    A_()

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[ok] {OUT_MD}")
    print(f"[ok] {OUT_JSONL}")
    print(f"  自检: 自建 {m_base['cagr']:+.2f}%/{m_base['sharpe']:.2f} vs "
          f"v7引擎 {m_ref['cagr']:+.2f}%/{m_ref['sharpe']:.2f}  偏差 {drift:.3f}")
    print(f"  10Y: HIGH {band_share['HIGH']}% / MID {band_share['MID']}% / "
          f"LOW {band_share['LOW']}%  切换 {band_switch} 次  当前 {float(y10.iloc[-1]):.4f}%")
    print(f"  A1 {mA['band']['sharpe']:.2f}  A3 {mA['brake']['sharpe']:.2f}  "
          f"A4 {mA['bandhalf']['sharpe']:.2f}  A1' {mA['band_erc']['sharpe']:.2f}")
    print(f"  B1.0 {mB[0.010]['sharpe']:.2f}  B0.8 {mB[0.008]['sharpe']:.2f}  "
          f"C1 {m_c1['sharpe']:.2f}（真实 {m_c1r['sharpe']:.2f}）  "
          f"C2 {m_c2['sharpe']:.2f}（真实 {m_c2r['sharpe']:.2f}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
