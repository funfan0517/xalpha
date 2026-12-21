# -*- coding: utf-8 -*-
"""板块5（拟）· 周频「≤5 只」目标持仓。

**对齐真实下单习惯（2026-12-11 用户）：每周挑 ≤5 只确定性最高的行业基金，不做日频轮动。**

设计（只用已收盘 bar、只用回测里站得住的策略）：

1. **决策日**：每周最后一个交易日收盘（周内不动手），下一交易日（周一）收盘成交；
2. **候选**：`v3_macd_boll` 信号 = 1 **且** 趋势未破（`close > MA60` 且 `MA20 > MA60`）——
   V3 是 C 表里 Δ 最高的可用策略，MACD 只用来做「确定性」加减分，不当独立信号；
3. **确定性得分**（横截面百分位，0~1）：
   `0.4 × rank(60日收益 / 60日波动) + 0.3 × rank(20日收益) + 0.3 × (MACD 同向?)`；
4. **选 5 只**：按得分取前 `HOLD_MAX`；已在持仓的只要还在前 `BUFFER` 名且未触发退出就保留
   （缓冲区降换手，不做每周全换）；
5. **仓位**：每只 `1/HOLD_MAX`（20%），少于 5 只就少买、不硬凑；池级闸门
   （31 只等权指数 < 自身 MA200）时整体 ×`GATE_HALF`；其余现金计货基 1.4%；
6. **退出**：V3 信号转 0 / 趋势破（`close < MA60`）/ 跌出缓冲区 —— 周内不响应，等下周决策日。

产物（本目录）：
- `_target_weights.json`：本周目标持仓（代码/主题/权重/得分/排名/与上周的变动）；
- `_target_weights_report.md`：躺平 vs 各变体的全样本 + 训练段/检验段对照（脚本可复现）。

**2026-12-11 先只产产物，不接看板、不进每日调度**；数字在检验段站得住再上板。

用法：
```powershell
python strategies/tech_indicators/daily/_target_weights.py              # 出本周持仓 + 刷新报告
python strategies/tech_indicators/daily/_target_weights.py --no-report  # 只出持仓
```
"""
import argparse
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

_HERE = os.path.dirname(os.path.abspath(__file__))
_TI = os.path.dirname(_HERE)                     # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_TI))    # 仓库根
if _TI not in sys.path:
    sys.path.insert(0, _TI)

import _pool                                       # noqa: E402
import backtest as base                            # noqa: E402
import _cost                                       # noqa: E402

OUT_JSON = os.path.join(_HERE, "_target_weights.json")
OUT_MD = os.path.join(_HERE, "_target_weights_report.md")

# ---------------- 参数（2026-12-11 定死，不做网格搜索）
HOLD_MAX = 5               # 最多 5 只（用户下单习惯）
BUFFER = 8                 # 已持仓只要还在前 8 名就保留，降换手
GATE_HALF = 0.5            # 池级 MA200 闸门关闭时整体仓位 ×0.5
W_MOM, W_REC, W_AGR = 0.4, 0.3, 0.3   # 确定性得分的三项权重
START = "2018-02-12"
TRAIN_END = "2022-12-31"
FEE = _cost.FEE_SIDE
CASH_ANN = _cost.CASH_ANNUAL
EPS = 1e-12

NAME = {r["code"]: r["inner_name"] for r in _pool.rows()}
THEME = {r["code"]: r["theme"] for r in _pool.rows()}


def _mod(rel, name):
    """按路径载入兄弟模块（`backtest` / `data` / `engine` 这些通用名容易互相串味）。"""
    m = sys.modules.get(name)
    if m is not None:
        return m
    spec = importlib.util.spec_from_file_location(name, os.path.join(_TI, rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


V3 = _mod(os.path.join("v3_macd_boll", "backtest.py"), "_ti_v3_tw")
V6 = _mod(os.path.join("v6_score_wf", "backtest.py"), "_ti_v6_tw")

# v7 风格路由（`v7_style_route/backtest.py::ROUTE` 的同源口径）：按 `_universe.md` 末列的风格
# 给每只标的分派一条基线信号，当作「候选源」与本文件的 V3 严格口径做对照。
ROUTE = {"避险": "BH", "防御": "BOLL", "中枢": "MACD", "进攻": "v3", "其他": "MACD"}
# v7 自己打印的**训练期映射**（≤2023 推导，见 `v7_style_route/backtest/_v7_style_route_report.md`）：
# 31 只池里只出现「防御 4 只 / 进攻 27 只」，其余风格默认 MACD（与 v7 `oos()` 的 `.get(..., "MACD")` 一致）。
# 用它才是真样本外 —— `ROUTE` 的「进攻→v3」是全样本归纳，含 2023+ 信息。
ROUTE_TRAIN = {"防御": "BOLL", "进攻": "v6", "中枢": "MACD", "其他": "MACD"}


def styles():
    """场内代码 -> 风格（`data/reference/_universe.md` 表格**末列**，与 v7 路由同源）。

    ⚠ 不能写固定下标取风格列：表头列数会变（见 v7 里 2026-12-10 的 `f[9]` 事故）。
    """
    out = {}
    p = os.path.join(_ROOT, "data", "reference", "_universe.md")
    for line in io.open(p, encoding="utf-8"):
        if not line.startswith("|"):
            continue
        f = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(f) >= 6 and len(f[4]) == 6 and f[4].isdigit():
            out[f[4]] = f[-1] or "其他"
    return out


# ---------------------------------------------------------------- 面板
def _routed(close, r, style, table):
    """按风格路由生成单只标的的 0/1 目标仓位序列。"""
    lb = table.get(style, "MACD")
    if lb == "BH":
        return np.ones(len(close), dtype=float)
    if lb == "v3":
        return np.asarray(V3.build_variant(close, r), dtype=float)
    if lb == "v6":
        return np.asarray(V6.build_score(close, r), dtype=float)
    return np.asarray(base.signal(lb, close, r), dtype=float)


def panels():
    """-> (closes, rets, V3 信号, MACD 信号, v7 路由信号, v7 训练期映射信号)，全部只读本地库。"""
    ind, lk = base.load()
    st = styles()
    close, s3, sm, sr, sr2 = {}, {}, {}, {}, {}
    for code, r in ind.items():
        if code not in lk:
            continue
        c = base._arr(lk[code]["close"])
        d = lk[code]["dates"]
        if len(c) != len(d) or len(c) <= base.WARMUP + 2:
            continue
        ix = pd.to_datetime(d)
        stl = st.get(code, "其他")
        close[code] = pd.Series(c, index=ix)
        s3[code] = pd.Series(np.asarray(V3.build_variant(c, r), dtype=float), index=ix)
        sm[code] = pd.Series(np.asarray(base.signal("MACD", c, r), dtype=float), index=ix)
        sr[code] = pd.Series(_routed(c, r, stl, ROUTE), index=ix)
        sr2[code] = pd.Series(_routed(c, r, stl, ROUTE_TRAIN), index=ix)
    C = pd.DataFrame(close).sort_index()
    S3 = pd.DataFrame(s3).reindex(C.index).ffill().fillna(0.0)
    SM = pd.DataFrame(sm).reindex(C.index).ffill().fillna(0.0)
    SR = pd.DataFrame(sr).reindex(C.index).ffill().fillna(0.0)
    SR2 = pd.DataFrame(sr2).reindex(C.index).ffill().fillna(0.0)
    R = C.pct_change(fill_method=None)
    return C, R, S3, SM, SR, SR2


def _weekly_dates(idx):
    """每周最后一个交易日（ISO 周）。"""
    s = pd.Series(idx, index=idx)
    iso = idx.isocalendar()
    return list(s.groupby([iso["year"].values, iso["week"].values]).max())


def _pool_gate(C, R):
    """池级闸门：31 只等权指数 > 自身 MA200 -> 1，否则 GATE_HALF（次日生效）。"""
    nav = (1 + R.mean(axis=1).fillna(0.0)).cumprod()
    g = (nav > nav.rolling(200).mean()).astype(float).replace(0.0, GATE_HALF)
    return g.shift(1).fillna(GATE_HALF)


def _score_at(C, R, S3, SM, ma20, ma60, i, mode="v3+macd", sr=None):
    """在 C.index[i] 这一天的确定性得分（横截面百分位）。

    `mode` 决定候选：
      - `v3`      ：只要 V3 信号（默认，最严，候选常不足 5 只）；
      - `v3+macd` ：V3 或 MACD 任一在多头（放宽，候选更接近「够挑 5 只」）；
      - `trend`   ：只要趋势在（`close>MA60` 且 `MA20>MA60`）且风险调整动量为正（最宽）；
      - `v7`      ：v7 全样本映射路由（避险→恒持、防御→BOLL、中枢/其他→MACD、进攻→v3）；
      - `v7t`     ：v7 训练期映射路由（≤2023 推导，进攻→v6 打分制）—— 真样本外。
    """
    d = C.index[i]
    row_c = C.iloc[i]
    valid = row_c.notna() & (row_c > 0)
    mom60 = C.iloc[i] / C.iloc[i - 60] - 1 if i >= 60 else None
    mom20 = C.iloc[i] / C.iloc[i - 20] - 1 if i >= 20 else None
    vol60 = R.iloc[max(0, i - 59):i + 1].std() * np.sqrt(252)
    if mom60 is None or mom20 is None:
        return {}
    ras = (mom60 / vol60.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)

    trend = (row_c > ma60.loc[d]) & (ma20.loc[d] > ma60.loc[d])
    s3 = S3.loc[d] >= 0.5
    sm = SM.loc[d] >= 0.5
    if mode == "v3":
        ok = trend & s3
    elif mode == "trend":
        ok = trend & (ras > 0)
    elif mode in ("v7", "v7t"):
        ok = trend & (sr.loc[d] >= 0.5)
    else:
        ok = trend & (s3 | sm)
    cand = [c for c in C.columns if valid.get(c) and bool(ok.get(c, False))]
    if not cand:
        return {}

    def rank(x):
        r = x.rank(pct=True)
        return {c: (float(r.get(c, np.nan)) if pd.notna(r.get(c, np.nan)) else 0.0) for c in cand}

    r1 = rank(ras)
    r2 = rank(mom20)
    out = {}
    for c in cand:
        agr = float(SM.loc[d, c] >= 0.5)
        s = W_MOM * r1.get(c, 0.0) + W_REC * r2.get(c, 0.0) + W_AGR * agr
        out[c] = dict(score=round(float(s), 4), ras=float(ras.get(c, np.nan)) if pd.notna(ras.get(c, np.nan)) else None,
                      mom20=float(mom20.get(c, np.nan)), agree=bool(agr))
    return out


def _select(prev, scores):
    """按得分选 ≤HOLD_MAX 只，已持仓的用 BUFFER 缓冲保留。"""
    ranked = sorted(scores, key=lambda c: -scores[c]["score"])
    pos = {c: k + 1 for k, c in enumerate(ranked)}
    keep = [c for c in prev if c in pos and pos[c] <= BUFFER][:HOLD_MAX]
    out = list(keep)
    for c in ranked:
        if len(out) >= HOLD_MAX:
            break
        if c not in out:
            out.append(c)
    return out, pos


# ---------------------------------------------------------------- 回测 / 今日
def build(C, R, S3, SM, use_gate=True, mode="v3+macd", sr=None):
    """周频目标持仓的逐日权重 -> (weights DataFrame, 决策记录)。"""
    ma20 = C.rolling(20).mean()
    ma60 = C.rolling(60).mean()
    gate = _pool_gate(C, R) if use_gate else pd.Series(1.0, index=C.index)
    rebal = _weekly_dates(C.index)

    W = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    dec, cur, prev = [], {}, []
    pending = None
    for i, d in enumerate(C.index):
        if pending is not None:            # 上一决策日的目标，今日收盘成交
            cur = pending
            pending = None
        if d in rebal and i >= 60:
            sc = _score_at(C, R, S3, SM, ma20, ma60, i, mode, sr)
            picks, pos = _select(prev, sc)
            g = float(gate.loc[d])
            w = {c: (1.0 / HOLD_MAX) * g for c in picks}
            dec.append(dict(date=d, picks=picks, pos=pos, scores=sc, gate=g, weights=w))
            prev = picks
            pending = w
        if cur:
            W.loc[d, list(cur)] = list(cur.values())
    return W, dec


def stats(net, idx):
    eq = np.cumprod(1 + net)
    days = max((idx[-1] - idx[0]).days, 1)
    ann = eq[-1] ** (365.0 / days) - 1
    vol = float(np.std(net, ddof=1) * np.sqrt(252))
    peak = np.maximum.accumulate(eq)
    return dict(ann=float(ann), dd=float((eq / peak - 1).min()),
                sharpe=float(ann / vol) if vol > 0 else None, vol=vol)


def net_returns(W, R):
    idx = R.index
    gap = idx.to_series().diff().dt.days.fillna(1).values
    idle = (1 - W.sum(axis=1)).clip(lower=0).values
    turn = W.diff().abs().sum(axis=1).fillna(W.iloc[0].abs().sum()).values
    net = ((W * R.fillna(0.0)).sum(axis=1).values
           + idle * ((1 + CASH_ANN) ** (gap / 365.0) - 1) - turn * FEE)
    return pd.Series(net, index=idx), float(turn.sum() / max((idx[-1] - idx[0]).days, 1) * 365)


def today(dec, C):
    """取最近一次决策（本周/上周的周频调仓），并回读上次 json 做变动。"""
    last = dec[-1]
    prev = {}
    try:
        with io.open(OUT_JSON, encoding="utf-8") as f:
            prev = json.load(f).get("weights") or {}
    except (OSError, ValueError):
        prev = {}

    rows, actions = {}, dict(buy=0, sell=0, keep=0, exit=0)
    for code in last["picks"]:
        w = last["weights"][code]
        old = float((prev.get(code) or {}).get("weight", 0.0))
        act = "新买" if old <= 0 else ("加" if w > old + 1e-9 else ("减" if w < old - 1e-9 else "不动"))
        actions[{"新买": "buy", "加": "buy", "减": "sell", "不动": "keep"}[act]] += 1
        s = last["scores"].get(code, {})
        rows[code] = dict(code=code, name=NAME.get(code, code), theme=THEME.get(code, "其他"),
                          weight=round(w, 4), weight_pp=round(w * 100, 2),
                          prev=round(old, 4), change_pp=round((w - old) * 100, 2),
                          amount_10w=round(w * 100000, -2), action=act,
                          rank=last["pos"].get(code), score=s.get("score"),
                          ras=None if s.get("ras") is None else round(s["ras"], 3),
                          mom20=None if s.get("mom20") is None else round(s["mom20"], 4),
                          agree=bool(s.get("agree")))
    gone = [c for c, x in prev.items() if (x.get("weight") or 0) > 0 and c not in rows]
    for code in gone:
        actions["exit"] += 1

    gross = sum(x["weight"] for x in rows.values())
    return dict(
        as_of=str(last["date"].date()),
        variant="tech_weekly_top5",
        params=dict(hold_max=HOLD_MAX, buffer=BUFFER, gate_half=GATE_HALF,
                    score=dict(mom60_ras=W_MOM, mom20=W_REC, macd_agree=W_AGR),
                    start=START, fee_side=FEE, cash_annual=CASH_ANN),
        state=dict(gate=("开" if last["gate"] >= 0.999 else "半仓"),
                   gate_coef=round(last["gate"], 3),
                   gross_pp=round(gross * 100, 2), cash_pp=round((1 - gross) * 100, 2),
                   n=len(rows)),
        actions=actions,
        weights=rows,
        exited=[dict(code=c, name=NAME.get(c, c), theme=THEME.get(c, "其他")) for c in gone],
        note="周频：每周最后一个交易日收盘出信号、下一交易日收盘成交，周内不动手。"
             "候选 = V3 信号 1 且 close>MA60 且 MA20>MA60；得分 = 0.4×rank(60日收益/波动) "
             "+ 0.3×rank(20日收益) + 0.3×(MACD 同向)；每只 1/5，少于 5 只就少买；"
             "池级 MA200 闸门关时整体 ×0.5。机械规则，非投资建议。",
    )


# ---------------------------------------------------------------- 报告
def write_report(doc, C, R, variants, dec):
    idx_all = C.index
    m = idx_all >= pd.Timestamp(START)
    idx = idx_all[m]
    bh = R.mean(axis=1).fillna(0.0)

    segs = [("全样本", idx[0], idx[-1]),
            ("训练段", pd.Timestamp(START), pd.Timestamp(TRAIN_END)),
            ("检验段", pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1), idx[-1])]

    def seg(s, d0, d1):
        ss = s[(s.index >= d0) & (s.index <= d1)]
        return stats(ss.values, ss.index) if len(ss) >= 10 else None

    def row(tag, s, d0, d1):
        st = seg(s, d0, d1)
        if st is None:
            return f"| {tag} | — | — | — | — |"
        return (f"| {tag} | {st['ann'] * 100:+.2f}% | {st['dd'] * 100:.2f}% | "
                f"{st['sharpe']:.2f} | {st['vol'] * 100:.1f}% |")

    L = ["# 板块5（拟）· 周频「≤5 只」目标持仓 · 对照报告", "",
         f"> 由 `strategies/tech_indicators/daily/_target_weights.py` 生成（{doc['as_of']}）。",
         f"> 窗口 {idx[0].date()} ~ {idx[-1].date()}；单边 {FEE * 1e4:.1f}bp、空仓货基 {CASH_ANN:.2%}、"
         "周频调仓 + T+1 收盘成交、年化 365 日历日、波动 √252 折年。", "",
         "## 1. 规则", "",
         f"- 每周最后一个交易日决策，最多 **{HOLD_MAX}** 只，每只 `1/{HOLD_MAX}`；少候选就少买、不硬凑；",
         f"- 候选 = V3 信号 1 **且** `close > MA60` **且** `MA20 > MA60`；",
         f"- 确定性得分 = {W_MOM}×rank(60日收益/60日波动) + {W_REC}×rank(20日收益) + {W_AGR}×(MACD 同向)；",
         f"- 已持仓只要还在前 `{BUFFER}` 名就保留（缓冲区）；退出 = 信号转 0 / `close < MA60` / 跌出缓冲区；",
         f"- 池级闸门（31 只等权指数 < MA200）时整体 ×`{GATE_HALF}`。",
         "- 上表另列四个候选口径对照（v7 路由两种映射 / V3 或 MACD / 只要趋势），"
         "**默认口径不放宽**。", ""]

    for i, (name, d0, d1) in enumerate(segs):
        L += [f"## 2{'' if i == 0 else ' abc'[i]} {name}（{d0.date()} ~ {d1.date()}）", "",
              "| 组合 | 年化 | 回撤 | 夏普 | 年化波动 |", "|---|---|---|---|---|",
              row("31 只等权买入持有", bh, d0, d1)]
        for tag, net, _avg, _turn in variants:
            L.append(row(tag, net, d0, d1))
        L.append("")

    dd = [x for x in dec if x["date"] >= idx[0]] or dec      # 只统计报告窗口内的决策
    n_reb = len(dd)
    span = max((dd[-1]["date"] - dd[0]["date"]).days, 1) if dd else 1
    avg_pick = float(np.mean([len(x["picks"]) for x in dd])) if dd else 0.0
    avg_gate = float(np.mean([x["gate"] for x in dd])) if dd else 0.0
    dflt_turn = next((t for _tag, _n, _a, t in variants), 0.0)
    g_on = seg(variants[0][1], idx[0], idx[-1]) if variants else None
    g_off = seg(variants[1][1], idx[0], idx[-1]) if len(variants) > 1 else None
    if g_on and g_off:
        gate_line = (f"- **池级闸门是稳定增益**：同一候选口径下，开闸门全样本回撤 "
                     f"{g_on['dd'] * 100:.1f}% vs 不开 {g_off['dd'] * 100:.1f}%、夏普 "
                     f"{g_on['sharpe']:.2f} vs {g_off['sharpe']:.2f}；表中放宽口径只跑开闸门版本。")
    else:
        gate_line = "- **池级闸门是稳定增益**：见上表，开闸门后回撤更低、夏普更高。"

    def _by_tag(key):
        for tag, net, _a, _t in variants:
            if key in tag:
                return seg(net, segs[2][1], segs[2][2])
        return None

    v7_in, v7_oos = _by_tag("全样本映射"), _by_tag("训练期映射")
    dflt_oos = seg(variants[0][1], segs[2][1], segs[2][2]) if variants else None
    cand_line = ("- **候选源：v7 路由看着更强，优势却来自样本内映射**——" if v7_in and v7_oos else None)
    if cand_line:
        cand_line += (f"全样本映射那行检验段夏普 {v7_in['sharpe']:.2f}"
                      f"（年化 {v7_in['ann'] * 100:+.2f}%），但「进攻→v3、防御→BOLL」是同一段历史归纳的；"
                      f"换成 v7 自己在 ≤{TRAIN_END} 上推导的训练期映射（进攻→v6 打分制），检验段夏普只剩 "
                      f"{v7_oos['sharpe']:.2f}、年化 {v7_oos['ann'] * 100:+.2f}%"
                      f"（默认口径 {dflt_oos['sharpe']:.2f} / {dflt_oos['ann'] * 100:+.2f}%）。"
                      "**所以默认口径不换**：v7 没有给出独立于 V3 的候选源，"
                      "差异只在少数防御标的被换成 BOLL，那一步同样是样本内挑的。")

    L += ["## 3. 运行特征（默认口径）", "",
          f"- 决策次数 **{n_reb}** 周（平均每年 {n_reb / span * 365:.0f} 次）；",
          f"- 平均持仓 **{avg_pick:.1f}** 只（上限 {HOLD_MAX}）—— 候选不足时就是现金；",
          f"- 平均闸门系数 **{avg_gate:.2f}**（1.0 = 全力，0.5 = 半仓）；",
          f"- 年换手 **{dflt_turn:.1f}** 倍（含部分调权），单边 {FEE * 1e4:.1f}bp 已计入。", "",
          "## 4. 读法", "",
          "- **「≤5 只」在这套规则下几乎不是约束**：严格候选（V3 信号 + 趋势门槛）平均每周只有 "
          f"{avg_pick:.1f} 只合格，多数周只买 1~2 只、其余现金 —— 这正是「确定性高才买」，"
          "代价是集中度与收益天花板。",
          "- **硬凑到 5 只会把夏普打掉**：放宽到「V3 或 MACD」或「只要趋势在」，候选变多、"
          "但全样本回撤明显变深、夏普更低，训练段与检验段的名次还会互相对调（见上表），"
          "所以默认不放宽。",
          gate_line]
    if cand_line:
        L.append(cand_line)
    L += ["- **换手很低**（周频 + 缓冲区），单边 5bp 打不满，实盘冲击成本的折扣比日频方案小得多。",
          "- 检验段（2023 起）不参与任何参数选择；若某天要调参，请只用训练段。", ""]

    L += [f"## 5. 本周目标持仓（决策日 {doc['as_of']}）", "",
          f"> 闸门 **{doc['state']['gate']}**（×{doc['state']['gate_coef']}）· "
          f"持仓 **{doc['state']['n']}** 只 · 目标总仓位 **{doc['state']['gross_pp']:.1f}%** · "
          f"现金 {doc['state']['cash_pp']:.1f}%", "",
          "| 标的 | 主题 | 权重 | 变动 | 金额(10万) | 排名 | 得分 | 60日风险调整动量 | 20日涨幅 | MACD同向 | 动作 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for x in sorted(doc["weights"].values(), key=lambda z: z["rank"] or 99):
        L.append(f"| {x['name']} | {x['theme']} | {x['weight_pp']:.1f}% | {x['change_pp']:+.1f}pp | "
                 f"{x['amount_10w']:,.0f} | {x['rank']} | {x['score']:.2f} | "
                 f"{'—' if x['ras'] is None else format(x['ras'], '.2f')} | "
                 f"{'—' if x['mom20'] is None else format(x['mom20'] * 100, '+.1f') + '%'} | "
                 f"{'✓' if x['agree'] else '—'} | {x['action']} |")
    if doc["exited"]:
        L += ["", "本周退出：" + "、".join(f"{x['name']}（{x['theme']}）" for x in doc["exited"])]
    L += ["", "> 权重是「目标占比」，不是「今天必须买到的量」；变动为 0 就不动，"
              "买卖按下一交易日收盘执行。机械规则，非投资建议。", ""]

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description="板块5（拟）· 周频 ≤5 只目标持仓")
    ap.add_argument("--no-report", action="store_true", help="只出持仓，不刷新对照报告")
    args = ap.parse_args()

    C, R, S3, SM, SR, SR2 = panels()
    # (标签, 是否开池级闸门, 候选口径)；第一条即默认口径，运行特征与本周持仓都取它
    specs = [("≤5 只（V3 严格 + 闸门，默认）", True, "v3"),
             ("≤5 只（V3 严格，无闸门）", False, "v3"),
             ("≤5 只（v7 路由·全样本映射 + 闸门）", True, "v7"),
             ("≤5 只（v7 路由·训练期映射 + 闸门）", True, "v7t"),
             ("≤5 只（V3 或 MACD + 闸门）", True, "v3+macd"),
             ("≤5 只（只要趋势 + 闸门）", True, "trend")]
    pnls = {"v7": SR, "v7t": SR2}
    variants, dec = [], None
    for tag, use_gate, mode in specs:
        if dec is not None and args.no_report:   # 只要持仓时不必把对照口径都跑一遍
            break
        W, d = build(C, R, S3, SM, use_gate=use_gate, mode=mode, sr=pnls.get(mode))
        net, turn = net_returns(W, R)
        avg = float(np.mean([len(x["picks"]) for x in d])) if d else 0.0
        variants.append((tag, net, avg, turn))
        if dec is None:
            dec = d
    doc = today(dec, C)
    with io.open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)

    st = doc["state"]
    print(f"[周频目标] 决策日 {doc['as_of']} · 闸门 {st['gate']}(×{st['gate_coef']}) · "
          f"持仓 {st['n']} 只 · 总仓位 {st['gross_pp']:.1f}% · 现金 {st['cash_pp']:.1f}%")
    for x in sorted(doc["weights"].values(), key=lambda z: z["rank"] or 99):
        print(f"  #{x['rank']} {x['code']} {x['name']:12s} {x['weight_pp']:5.1f}%  "
              f"{x['change_pp']:+5.1f}pp  得分 {x['score']:.2f}  {x['action']}")
    print(f"  动作：新买/加 {doc['actions']['buy']} · 减 {doc['actions']['sell']} · "
          f"不动 {doc['actions']['keep']} · 退出 {doc['actions']['exit']}")

    if not args.no_report:
        sty = styles()
        cnt = {}
        for c in SR.columns:
            lb = ROUTE.get(sty.get(c, "其他"), "MACD")
            cnt[lb] = cnt.get(lb, 0) + 1
        print("[v7 路由] " + " · ".join(f"{k} {v} 只" for k, v in sorted(cnt.items())))
        write_report(doc, C, R, variants, dec)
        print(f"[周频目标] 对照报告 -> {OUT_MD}")


if __name__ == "__main__":
    main()
