# -*- coding: utf-8 -*-
"""技术指标策略 · 每日「前五标的」等额资金 × 目标仓位 组合回测。

规则（与 `_daily_top5_report.md` 的每日清单一致）：
  1. 每个交易日收盘，用 27 只标的各自的「专属最优组合 × v20 波动层」算出
     **最终目标仓位**（`final = strategy_pos if has_vl else strategy_pos * vol_pos`）；
  2. 按最终目标仓位降序（并列时策略仓位降序、代码升序）取**前 5 只**；
  3. 总资金等分为 5 份（每份 20%），每只标的占 `20% × 最终目标仓位`；
  4. 剩余资金按货基 **1.40%** 年化逐 bar 计息，单边成本 **5bp**（按 |Δw| 计）；
  5. 信号 T 日收盘出、**T+1 日收盘成交**（与 `base.backtest` 的 `EXEC_LAG=1` 同口径），
     组合逐日收益 = Σ w_i·r_i + (1-Σw)·货基 - Σ|Δw|·5bp。

两个口径并列（同一套权重与回测引擎）：
- **每日滚动前五**：每天按当日最终目标仓位重新排序取前 5（报告规则逐日执行）；
- **固定报告前五**：固定取 `_daily_top5.jsonl`（与报告同源）当前前五代码，
  5 份预算不换标的，各标的只随自身最终目标仓位变化，未上市/仓位为 0 的份额进现金。

口径与家族其他策略一致：
- 成本/货基/年化：`_cost.py`（单边 5bp、货基 1.40%、365 日历日、夏普 rf=0）；
- 预热：每只标的自身前 60 根（`base.WARMUP`）不计信号，之前不参与排名；
- 样本窗口：全样本（首次 ≥5 只有效标的起）/ 训练段 ≤2022-12-31 / 检验段 2023+；
  专属最优组合只在训练段选择，检验段不重选（但训练段及之前属于样本内参考）。

产物（相对本文件）：
- `_daily_top5_backtest_report.md`
- `_daily_top5_backtest.jsonl`

研究产物，**不进每日看板/调度**；模拟结果，非投资建议。

用法：python strategies/tech_indicators/research/daily_top5/_daily_top5_backtest.py
"""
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

_HERE = os.path.dirname(os.path.abspath(__file__))           # research/daily_top5
_RES = os.path.dirname(_HERE)                                # research
_TI = os.path.dirname(_RES)                                  # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_TI))                # 仓库根
for _p in (_ROOT, _TI, os.path.join(_RES, "strategy_compare")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _daily_top5 as D  # noqa: E402
import _cost  # noqa: E402

base = D.base
FEE = base.FEE_SIDE
CASH_PER_BAR = base.CASH_PER_BAR
CASH_ANNUAL = _cost.CASH_ANNUAL
WARMUP = base.WARMUP
HOLD_MAX = 5
SLICE_W = 1.0 / HOLD_MAX
TRAIN_END = pd.Timestamp("2022-12-31")
TEST_START = pd.Timestamp("2023-01-01")
OUT_MD = os.path.join(_HERE, "_daily_top5_backtest_report.md")
OUT_JSONL = os.path.join(_HERE, "_daily_top5_backtest.jsonl")


def _asof():
    """沿用 `_daily_top5.jsonl` 的 asof，保证与清单报告同一交易日；缺失则取全池共同最新日。"""
    try:
        with io.open(D.OUT_JSONL, encoding="utf-8") as f:
            return str(json.loads(f.readline())["asof"])
    except (OSError, ValueError, KeyError):
        return None


def _report_picks():
    """读取与用户所指报告同源的 `_daily_top5.jsonl` -> (asof, 按报告排序的前 5 代码)。"""
    try:
        with io.open(D.OUT_JSONL, encoding="utf-8") as f:
            doc = json.loads(f.readline())
        codes = [str(r["code"]) for r in doc.get("rows", [])][:HOLD_MAX]
        return str(doc.get("asof")), codes
    except (OSError, ValueError, KeyError):
        return None, []


def load_panels():
    """-> items, codes, idx(日期索引), C(收盘), R(逐日收益), F(最终仓位), SP(策略仓位), V(有效掩码)."""
    items = D.prepare()
    lk = json.load(open(os.path.join(base.DATA, "_long_klines.json"), encoding="utf-8"))
    asof = _asof() or min(it["dates"][-1] for it in items)
    codes = sorted(it["code"] for it in items)
    cal = sorted(set().union(*[set(it["dates"]) for it in items]))
    cal = [d for d in cal if d <= asof]
    idx = pd.to_datetime(cal)

    C = pd.DataFrame(np.nan, index=idx, columns=codes)
    F = pd.DataFrame(0.0, index=idx, columns=codes)
    SP = pd.DataFrame(0.0, index=idx, columns=codes)
    V = pd.DataFrame(False, index=idx, columns=codes)
    meta = {}
    for it in items:
        code = it["code"]
        meta[code] = dict(name=it["name"], theme=it["theme"],
                          combo_best=it["combo_best"], has_vl=bool(it["has_vl"]))
        dt = pd.to_datetime(it["dates"])
        s_pos = pd.Series(np.asarray(it["combo_sig"], dtype=float), index=dt)
        s_vol = pd.Series(np.asarray(it["vl"], dtype=float), index=dt)
        s_fin = s_pos if it["has_vl"] else s_pos * s_vol
        # 预热前信号作废（与 base.backtest 在 s=WARMUP 起算一致）
        if len(s_pos) > WARMUP:
            s_pos = s_pos.copy()
            s_fin = s_fin.copy()
            s_pos.iloc[:WARMUP] = 0.0
            s_fin.iloc[:WARMUP] = 0.0
        F[code] = s_fin.reindex(idx).ffill().fillna(0.0).clip(0.0, 1.0)
        SP[code] = s_pos.reindex(idx).ffill().fillna(0.0).clip(0.0, 1.0)
        C[code] = pd.Series(base._arr(lk[code]["close"]), index=dt).reindex(idx).ffill()
        if len(it["dates"]) > WARMUP:
            V[code] = idx >= pd.Timestamp(it["dates"][WARMUP])
    R = C.pct_change(fill_method=None).fillna(0.0)
    return items, codes, idx, C, R, F, SP, V, meta


def build_targets(F, SP, V):
    """逐日按（最终仓位↓、策略仓位↓、代码↑）取前 5 -> 目标权重矩阵（每份 20% × 最终仓位）。"""
    W = pd.DataFrame(0.0, index=F.index, columns=F.columns)
    cols = list(F.columns)
    Fv, SPv, Vv = F.to_numpy(), SP.to_numpy(), V.to_numpy()
    for t in range(len(Fv)):
        ok = Vv[t]
        n = int(ok.sum())
        if n == 0:
            continue
        cand = sorted(range(len(cols)), key=lambda j: (-Fv[t, j], -SPv[t, j], cols[j]))
        k = 0
        for j in cand:
            if not ok[j]:
                continue
            W.iat[t, j] = SLICE_W * max(0.0, min(1.0, Fv[t, j]))
            k += 1
            if k >= HOLD_MAX:
                break
    return W


def build_fixed_targets(F, codes5):
    """固定前五：每份预算 20% × 该标的最终目标仓位（不随排名换标的）。"""
    W = pd.DataFrame(0.0, index=F.index, columns=F.columns)
    for c in codes5:
        if c in W.columns:
            W[c] = SLICE_W * F[c].clip(0.0, 1.0)
    return W


def simulate(W, R, s):
    """T+1 收盘成交的组合净值回测（与 base.backtest 单资产公式逐项对齐）。

    P[t] = W[t-1] 为 t 日收盘成交后的持仓权重；t 日收益用 P[t-1]，
    换手费 |P[t-1]-P[t-2]| 记在成交日，空仓部分按 CASH_PER_BAR 计息。
    """
    n = len(W)
    P = W.shift(1).fillna(0.0)
    P.iloc[:s + 1] = 0.0
    eq = [1.0]
    for t in range(s + 1, n):
        w = P.iloc[t - 1].to_numpy()
        wp = P.iloc[t - 2].to_numpy()
        r = R.iloc[t].to_numpy()
        gross = float(w.sum())
        idle = max(0.0, 1.0 - gross)
        step = (1.0 + float(np.dot(w, r)) + idle * CASH_PER_BAR
                - float(np.abs(w - wp).sum()) * FEE)
        eq.append(eq[-1] * step)
    return np.asarray(eq, dtype=float), P


def _perf(eq, dates):
    return _cost.perf(eq, dates=dates, periods=base.ANN)


def _window_rows(eq, P, idx, s, bench_nav, d0=None, d1=None):
    """窗口绩效 + 调仓统计；d0/d1 为 None 表示全样本。"""
    if d0 is None:
        d0 = idx[s]
    if d1 is None:
        d1 = idx[-1]
    mask = (idx >= d0) & (idx <= d1)
    mask[:s] = False
    if mask.sum() < 2:
        return None
    dates = idx[mask]
    m_sub = mask[s:]
    seg = eq[m_sub] / eq[m_sub][0]
    m = _perf(seg, dates)
    # 调仓统计（成交后的持仓权重 P，按窗口内日期统计）
    Pw = P.loc[mask]
    turn = Pw.diff().abs().sum(axis=1).fillna(0.0)
    legs = (Pw.diff().abs() > 1e-9).sum(axis=1).fillna(0.0)
    first_idx = int(np.argmax(mask))
    if first_idx > 0:                     # 窗口首日相对前一日（窗口外持仓）的变化也计入
        turn.iloc[0] = float(np.abs(P.iloc[first_idx] - P.iloc[first_idx - 1]).sum())
        legs.iloc[0] = float((np.abs(P.iloc[first_idx] - P.iloc[first_idx - 1]) > 1e-9).sum())
    days = max((dates[-1] - dates[0]).days, 1)
    yrs = days / 365.0
    gross = Pw.sum(axis=1)
    out = dict(
        start=str(dates[0].date()), end=str(dates[-1].date()),
        ann=m["ann"], mdd=m["mdd"], calmar=m["calmar"], sharpe=m["sharpe"],
        vol=m["vol"], total=m["total"],
        avg_gross=float(gross.mean()), avg_cash=float(1.0 - gross.mean()),
        avg_n_hold=float((Pw > 1e-9).sum(axis=1).mean()),
        rebal_days=int((turn > 1e-9).sum()),
        rebal_per_year=float((turn > 1e-9).sum() / yrs),
        legs=int(legs.sum()), legs_per_year=float(legs.sum() / yrs),
        turnover=float(turn.sum()), turnover_per_year=float(turn.sum() / yrs),
        fee_per_year=float(turn.sum() * FEE / yrs),
    )
    # 基准：池内有效标的逐日等权（无成本），同一窗口
    bn = bench_nav[m_sub] / bench_nav[m_sub][0]
    mb = _perf(bn, dates)
    out["bench"] = dict(ann=mb["ann"], mdd=mb["mdd"], calmar=mb["calmar"],
                        sharpe=mb["sharpe"], vol=mb["vol"], total=mb["total"])
    return out


def _fmt_pct(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{nd}f}%"


def _fmt_mdd(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def main():
    items, codes, idx, C, R, F, SP, V, meta = load_panels()
    nvalid = V.sum(axis=1).to_numpy()
    if not (nvalid >= HOLD_MAX).any():
        raise RuntimeError("有效标的不足 5 只，无法构建前五组合")
    s = int(np.argmax(nvalid >= HOLD_MAX))
    t_last = len(idx) - 1
    asof = str(idx[t_last].date())

    # 今日（asof）前五排行（按报告同口径排序）
    cand = sorted(
        [(-float(F.iloc[t_last][c]), -float(SP.iloc[t_last][c]), c)
         for c in codes if bool(V.iloc[t_last][c])])
    today_codes = [c for _, _, c in cand[:HOLD_MAX]]
    rep_asof, rep_codes = _report_picks()
    fix_codes = [c for c in rep_codes if c in F.columns] or today_codes

    W_roll = build_targets(F, SP, V)
    W_fix = build_fixed_targets(F, fix_codes)
    eq_roll, P_roll = simulate(W_roll, R, s)
    eq_fix, P_fix = simulate(W_fix, R, s)

    # 基准：池内有效标的逐日等权（无成本、逐日再平衡），与 eq 同日期口径
    Rw = R.where(V, 0.0)
    b_ret = (Rw.sum(axis=1) / V.sum(axis=1).replace(0, np.nan)).fillna(0.0).to_numpy()
    bench_nav = np.empty(len(idx) - s, dtype=float)
    bench_nav[0] = 1.0
    for k in range(1, len(bench_nav)):
        bench_nav[k] = bench_nav[k - 1] * (1.0 + b_ret[s + k])

    windows = [
        ("全样本", None, None),
        ("训练段 ≤2022-12-31", idx[s], TRAIN_END),
        ("检验段 2023+", TEST_START, idx[-1]),
    ]
    rows = {"rolling": {}, "fixed": {}}
    for tag, d0, d1 in windows:
        rows["rolling"][tag] = _window_rows(eq_roll, P_roll, idx, s, bench_nav, d0, d1)
        rows["fixed"][tag] = _window_rows(eq_fix, P_fix, idx, s, bench_nav, d0, d1)

    picks = []
    for i, c in enumerate(today_codes, 1):
        fp = float(F.iloc[t_last][c])
        w = SLICE_W * max(0.0, min(1.0, fp))
        picks.append(dict(rank=i, code=c, name=meta[c]["name"], theme=meta[c]["theme"],
                          combo_best=meta[c]["combo_best"], has_vl=meta[c]["has_vl"],
                          final_pos=round(fp, 4), slice_w=SLICE_W,
                          weight=round(w, 4)))
    gross_today = sum(x["weight"] for x in picks)

    doc = dict(
        asof=asof, generated=str(idx[-1].date()),
        params=dict(hold_max=HOLD_MAX, slice_w=SLICE_W, fee_side=FEE,
                    cash_annual=CASH_ANNUAL, warmup=WARMUP, exec_lag=base.EXEC_LAG,
                    rank="final_pos desc, strategy_pos desc, code asc"),
        start=str(idx[s].date()), windows=rows, today=picks,
        today_gross=round(gross_today, 4),
        report_asof=rep_asof, report_top5=rep_codes, fixed_top5=fix_codes,
    )
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    L = [
        "# 技术指标策略 · 每日「前五标的」等额资金 × 目标仓位 组合回测", "",
        f"> 由 `strategies/tech_indicators/research/daily_top5/_daily_top5_backtest.py` 生成（{asof}）。",
        f"> 27 只标的（第三类池）· 每日收盘按最终目标仓位排序取前 5 · 总资金等分 5 份（每份 20%）× 最终目标仓位 · "
        f"剩余货基 {CASH_ANNUAL:.2%} · 单边 {FEE * 1e4:.1f}bp · T+1 收盘成交 · 年化 365 日历日 · 夏普 rf=0。", "",
        "## 0. 结论速览", "",
    ]
    for key, title in (("rolling", "每日滚动前五"), ("fixed", "固定报告前五")):
        wfull = rows[key]["全样本"]
        wtest = rows[key]["检验段 2023+"]
        L.append(
            f"- **{title} · 全样本（{wfull['start']} ~ {wfull['end']}）**："
            f"年化 {_fmt_pct(wfull['ann'])}、最大回撤 {_fmt_mdd(wfull['mdd'])}、"
            f"卡玛 {wfull['calmar']:.2f}、夏普 {wfull['sharpe']:.2f}、"
            f"年调仓 {wfull['rebal_per_year']:.1f} 次。"
            f"（同期池内等权基准年化 {_fmt_pct(wfull['bench']['ann'])}、"
            f"回撤 {_fmt_mdd(wfull['bench']['mdd'])}、夏普 {wfull['bench']['sharpe']:.2f}）")
        if wtest:
            L.append(
                f"- **{title} · 检验段（{wtest['start']} ~ {wtest['end']}，2023+ 不参与选组合）**："
                f"年化 {_fmt_pct(wtest['ann'])}、最大回撤 {_fmt_mdd(wtest['mdd'])}、"
                f"卡玛 {wtest['calmar']:.2f}、夏普 {wtest['sharpe']:.2f}、"
                f"年调仓 {wtest['rebal_per_year']:.1f} 次。")
    L += ["", "## 1. 规则", "",
          "1. 每只标的用训练段 ≤2022-12-31 选出的「专属最优组合」算当日**策略仓位**；"
          "另按 `v20_vol_layer` 自适应波动层算**波动仓位**。",
          "2. **最终目标仓位** = 策略仓位（若组合已含波动层）否则 策略仓位 × 波动仓位（与 `_daily_top5_report.md` 同口径）。",
          "3. **每日滚动前五**：每个交易日按 `最终目标仓位↓、策略仓位↓、代码↑` 取**前 5 只**；"
          "每只权重 = `1/5 × 最终目标仓位`；"
          f"**固定报告前五**：固定为报告清单前五代码（{', '.join(fix_codes)}），5 份预算不换标的，"
          "每只权重同样 = `1/5 × 其最终目标仓位`。",
          "4. 其余资金按货基 1.40% 逐日计息；信号 T 日收盘出、**T+1 日收盘成交**；"
          "单边成本 5bp 按 `|Δw|` 计；组合逐日收益 = `Σ w_i·r_i + (1-Σw)·货基 − Σ|Δw|·5bp`。",
          f"5. 预热：每只标的自身前 {WARMUP} 根不参与排名；全样本起点 {idx[s].date()} "
          f"（首次有 ≥5 只标的完成预热）。", "",
          "## 2. 分窗口绩效", "",
          "| 窗口 | 组合 | 区间 | 年化 | 最大回撤 | 卡玛 | 夏普 | 年化波动 | 平均总仓位 | 年调仓次数 | 年换手(单边) |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in ("全样本", "训练段 ≤2022-12-31", "检验段 2023+"):
        for key, label in (("rolling", "每日滚动前五"), ("fixed", "固定报告前五")):
            r = rows[key][tag]
            if r is None:
                continue
            L.append(f"| {tag} | {label} | {r['start']} ~ {r['end']} | {_fmt_pct(r['ann'])} | "
                     f"{_fmt_mdd(r['mdd'])} | {r['calmar']:.2f} | {r['sharpe']:.2f} | "
                     f"{r['vol'] * 100:.2f}% | {r['avg_gross'] * 100:.1f}% | "
                     f"{r['rebal_per_year']:.1f} 次/年 | {r['turnover_per_year']:.2f} 倍/年 |")
        r = rows["rolling"][tag]
        if r is None:
            continue
        b = r["bench"]
        L.append(f"| {tag} | 池内等权买入持有 | {r['start']} ~ {r['end']} | {_fmt_pct(b['ann'])} | "
                 f"{_fmt_mdd(b['mdd'])} | {b['calmar']:.2f} | {b['sharpe']:.2f} | "
                 f"{b['vol'] * 100:.2f}% | 100.0% | — | — |")
    L += ["", "> 池内等权 = 当日全部有效标的逐日等权、无成本（仅作参照）。"
              "「年调仓次数」= 组合持仓权重（成交后）相对前一交易日发生变化的交易日数 / 年；"
              "「年换手」= Σ|Δw| / 年（含部分调权）；「年交易腿数」与现金、费拖累见下节。", "",
          "## 3. 运行特征", "",
          "| 窗口 | 组合 | 平均现金 | 平均持仓只数 | 调仓日数 | 年调仓次数 | 年交易腿数 | 年换手(单边) | 年费拖累(bp) | 区间总收益 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in ("全样本", "训练段 ≤2022-12-31", "检验段 2023+"):
        for key, label in (("rolling", "每日滚动前五"), ("fixed", "固定报告前五")):
            r = rows[key][tag]
            if r is None:
                continue
            L.append(f"| {tag} | {label} | {r['avg_cash'] * 100:.1f}% | {r['avg_n_hold']:.1f} 只 | "
                     f"{r['rebal_days']} | {r['rebal_per_year']:.1f} 次/年 | "
                     f"{r['legs_per_year']:.1f} 条/年 | {r['turnover_per_year']:.2f} 倍/年 | "
                     f"{r['fee_per_year'] * 1e4:.1f} | {_fmt_pct(r['total'])} |")
    same = (set(today_codes) == set(rep_codes)) if rep_codes else None
    note_rep = ("与 `_daily_top5.jsonl` 报告前五代码集合一致" if same
                else f"注意：与 `_daily_top5.jsonl`（asof {rep_asof}）前五代码集合不同（{', '.join(rep_codes)}），"
                     "本表用当前数据重算")
    L += ["", f"## 4. 今日前五分配（asof {asof}）", "",
          f"> {note_rep}。每份预算 20% × 最终目标仓位；合计投入 **{gross_today * 100:.2f}%**，"
          f"现金 **{(1 - gross_today) * 100:.2f}%**（货基 1.40%）。", "",
          "| 排名 | 代码 | 名称 | 主题 | 专属最优组合 | 含波动层 | 最终目标仓位 | 资金份数 | 实际权重 |",
          "|---:|---|---|---|---|---|---:|---:|---:|"]
    for x in picks:
        L.append(f"| {x['rank']} | {x['code']} | {x['name']} | {x['theme']} | {x['combo_best']} | "
                 f"{'是' if x['has_vl'] else '否'} | {x['final_pos']:.4f} | "
                 f"{x['slice_w'] * 100:.1f}% | {x['weight'] * 100:.2f}% |")
    L += ["", "## 5. 边界与读法", "",
          "- 专属最优组合只用训练段 ≤2022-12-31 选择，检验段 2023+ 不重选；"
          "因此训练段及之前为**样本内参考**，判断增量以检验段为主。",
          "- 每日前五排序与仓位都由当日及之前数据算出，T 日信号 T+1 收盘成交，无未来函数；"
          "回测引擎与 `base.backtest` 单资产公式逐项对齐（已用单资产 100% 权重对账）。",
          "- 每日再平衡按目标权重维持，成本只按 `|Δw|` 计提；未计划交易冲击与停牌流动性成本。",
          "- 固定报告前五用的是**当前**报告前五代码，历史上未换标的、未上市/仓位为 0 的份额进现金，"
          "存在选样/时点偏差，仅作字面口径对照；可外推性看「每日滚动前五」的检验段。",
          "- 机械规则输出，非投资建议。研究产物，**不进每日看板/调度**；若采纳为每日流程需另行固化并经用户同意上板（§9 纪律）。", ""]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    for key, title in (("rolling", "每日滚动前五"), ("fixed", "固定报告前五")):
        wfull = rows[key]["全样本"]
        wtest = rows[key]["检验段 2023+"]
        print(f"[前五组合·{title}] 全样本 年化 {_fmt_pct(wfull['ann'])} 回撤 {_fmt_mdd(wfull['mdd'])} "
              f"卡玛 {wfull['calmar']:.2f} 夏普 {wfull['sharpe']:.2f} "
              f"年调仓 {wfull['rebal_per_year']:.1f} 次/年")
        if wtest:
            print(f"[前五组合·{title}] 检验段 年化 {_fmt_pct(wtest['ann'])} 回撤 {_fmt_mdd(wtest['mdd'])} "
                  f"卡玛 {wtest['calmar']:.2f} 夏普 {wtest['sharpe']:.2f} "
                  f"年调仓 {wtest['rebal_per_year']:.1f} 次/年")
    print(f"[前五组合] 报告 -> {OUT_MD}")
    print(f"[前五组合] 明细 -> {OUT_JSONL}")


if __name__ == "__main__":
    main()
