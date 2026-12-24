# -*- coding: utf-8 -*-
"""七腿 README 目标带权重（平摊到 100 仓位）下的三组合收益对比。

对比：
  1. 基准策略（恒定持有）：每腿恒持 100% × 权重
  2. 指定策略：_vol_board2_picks.md 每腿主策略（★执行） × 权重
  3. 全按波动层策略：每腿自适应波动层（叠加基准） × 权重

口径：与 leg_rank_v2 / specified_strategy 同尺 —— 7日锁仓 + 10pp 阈值 + 300 根预热 +
      空仓按 1.40% 货基计息、申购免费、持有不足 7 自然日赎回才收费（锁仓后正常路径无赎回费）。
      跨市场按交易日历并集对齐：某腿当日不开盘时维持前日仓位并计货基利息。
权重：直接取 rule.LEGS[leg]['band'] / rule.SLEEVE_PP（40pp → 100%），不写死数字。

用法：python strategies/vol_legs/research/specified_strategy/research/portfolio_compare/_portfolio_compare.py
产物：同目录 _portfolio_compare.md
"""
from __future__ import annotations

import io
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_SPEC = os.path.dirname(os.path.dirname(_HERE))
_DAILY = os.path.join(_SPEC, "daily")
_RES = os.path.dirname(_SPEC)
_LR = os.path.join(_RES, "leg_rank_v2")
_VL = os.path.dirname(_RES)
for _p in (_HERE, _SPEC, _DAILY, _LR, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rule  # noqa: E402
import _combo as C  # noqa: E402
import _leg_rank_v2 as M  # noqa: E402
import _board2_positions as B  # noqa: E402

OUT = os.path.join(_HERE, "_portfolio_compare.md")

# README §0 / rule.LEGS 目标带（40pp）平摊到 100 仓位
W = {leg: rule.LEGS[leg]["band"] / rule.SLEEVE_PP for leg in rule.LEG_ORDER}
STRATS = ["基准策略（恒定持有）", "指定策略（人工指定主策略）", "全按波动层策略（自适应波动层）"]


def sleeve_return(hold, px):
    """与 C.metrics 同一记账，返回该腿日收益序列与生效仓位。"""
    h = hold.reindex(px.index).fillna(0.0).astype(float).clip(0.0, 1.0)
    ret = px.pct_change().fillna(0.0)
    cost = C.cost_series(h, px.index)
    r = h * ret + (1.0 - h) * C.CASH_D - cost
    return r, h


def align_returns(r_by_leg, h_by_leg, dates, weights):
    """并集交易日历对齐：某腿休市日维持前日仓位、空仓部分计货基利息。"""
    cols, hcols = {}, {}
    for leg in weights:
        r = r_by_leg[leg].reindex(dates)
        h = h_by_leg[leg].reindex(dates).ffill().fillna(0.0)
        off = r.isna() & (r.index >= r_by_leg[leg].index[0])
        r = r.fillna(0.0) + np.where(off, (1.0 - h) * C.CASH_D, 0.0)
        cols[leg] = r
        hcols[leg] = h
    return pd.DataFrame(cols, index=dates), pd.DataFrame(hcols, index=dates)


def perf(r):
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (C.TD / n) - 1.0)
    vol = float(r.std() * C.TD ** 0.5)
    mdd = float((nav / nav.cummax() - 1.0).min())
    return dict(cum=float(nav.iloc[-1] - 1.0), ann=ann, vol=vol, mdd=mdd,
                sharpe=(ann - C.CASH_ANNUAL) / vol if vol > 0 else np.nan,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                nav=nav)


def seg_sharpes(r):
    n = len(r)
    edges = [(0, int(n * 0.30)), (int(n * 0.30), int(n * 0.60)), (int(n * 0.60), n)]
    out = []
    for s, e in edges:
        rr = r.iloc[s:e]
        nn = (1.0 + rr).cumprod()
        ann = float(nn.iloc[-1] ** (C.TD / len(rr)) - 1.0)
        vol = float(rr.std() * C.TD ** 0.5)
        out.append((ann - C.CASH_ANNUAL) / vol if vol > 0 else np.nan)
    return out


def _pct(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%" if x != 0 else f"{0:.{d}f}%"


def _pct0(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def _num(x, d=3):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}f}" if x != 0 else f"{0:.{d}f}"


def build_ctx():
    """构建七腿同尺上下文（画图与权重研究共用，避免重复回测）。"""
    picks = B.parse_picks()
    eng = C.Engines()
    ctx = {}
    for leg in M.LEGS:
        rows_on, rows_off = [], []
        co = M.evaluate_leg(leg, eng, rows_on, layer_on=True)
        cf = M.evaluate_leg(leg, eng, rows_off, layer_on=False)
        main_spec = picks[leg]["main"]
        res = B.resolve_spec(leg, main_spec, co, cf, rows_on, rows_off)
        if res is None:
            raise RuntimeError(f"{leg} 主策略 {main_spec} 解析失败")
        h_spec, _ctx_spec, layer, _kind, label = res
        ctx[leg] = dict(
            name=rule.LEGS[leg]["name"], spec=main_spec, layer=layer, label=label,
            px=co["px"],
            bh=co["use"]["bh"],
            main=h_spec,
            vol=co["vol_layer_px"],
        )
    return ctx


def build_dates(ctx):
    """共同样本窗口：并集日历 dates + 七腿共同交易日 common。"""
    start = max(v["px"].index[0] for v in ctx.values())
    end = min(v["px"].index[-1] for v in ctx.values())
    dates = sorted(set().union(*[set(v["px"].index) for v in ctx.values()]))
    dates = pd.DatetimeIndex([d for d in dates if start <= d <= end])
    common = dates
    for v in ctx.values():
        common = common.intersection(v["px"].index)
    return dates, common


def sleeve_frames(ctx, hfield):
    """按 hfield（bh / main / vol）返回各腿日收益与生效仓位字典。"""
    r_by_leg, h_by_leg = {}, {}
    for leg, v in ctx.items():
        r_by_leg[leg], h_by_leg[leg] = sleeve_return(v[hfield], v["px"])
    return r_by_leg, h_by_leg


def port_returns(r_by_leg, h_by_leg, dates, weights):
    """按给定权重合成组合日收益与加权仓位。"""
    r_df, h_df = align_returns(r_by_leg, h_by_leg, dates, weights)
    w_s = pd.Series(weights)
    return r_df.mul(w_s, axis=1).sum(axis=1), h_df.mul(w_s, axis=1).sum(axis=1)


def main():
    ctx = build_ctx()
    dates, common = build_dates(ctx)

    results = {}
    for key, hfield in zip(STRATS, ("bh", "main", "vol")):
        r_by_leg, h_by_leg = sleeve_frames(ctx, hfield)
        r_port, h_port = port_returns(r_by_leg, h_by_leg, dates, W)
        tpy = sum(W[leg] * C.metrics(ctx[leg][hfield], ctx[leg]["px"], locked=True)["tpy"]
                  for leg in W)
        m = perf(r_port)
        m.update(r=r_port, h=h_port, tpy=tpy, segs=seg_sharpes(r_port),
                 per_leg={leg: C.metrics(ctx[leg][hfield], ctx[leg]["px"], locked=True)
                          for leg in W})
        results[key] = m

    # 交集日历敏感性（只保留七腿都有报价的交易日；跨休市日涨跌由重采样价格 pct_change 承接）
    sens = {}
    for key, hfield in zip(STRATS, ("bh", "main", "vol")):
        r_legs = {}
        for leg, v in ctx.items():
            px_c = v["px"].reindex(common)
            h_c = v[hfield].reindex(common).ffill().fillna(0.0)
            ret = px_c.pct_change().fillna(0.0)
            cost = C.cost_series(h_c, common)
            r_legs[leg] = h_c * ret + (1.0 - h_c) * C.CASH_D - cost
        sens[key] = perf(pd.DataFrame(r_legs, index=common).mul(pd.Series(W), axis=1).sum(axis=1))

    base = results[STRATS[0]]
    lines = []
    lines.append("# 七腿目标带权重（平摊到 100 仓位）· 三组合收益对比")
    lines.append("")
    lines.append(f"> 权重来源：`strategies/vol_legs/README.md` §0 / `rule.py::LEGS` 目标带 "
                 f"（2.5 / 2.5 / 10 / 10 / 2.5 / 2.5 / 10 = 40pp），按占比平摊到 100 仓位。")
    lines.append(f"> 指定策略来源：`strategies/vol_legs/research/specified_strategy/_vol_board2_picks.md` 每腿主策略（★执行）。")
    lines.append(f"> 同尺口径：`leg_rank_v2/_combo.py` —— 7 日锁仓 + 10pp 阈值 + 300 根预热 + "
                 f"空仓 1.40% 货基计息 + 申购免费 / 不足 7 日赎回 1.5%（数据截止 {str(dates[-1].date())}）。")
    lines.append(f"> 样本：{str(dates[0].date())} ~ {str(dates[-1].date())}（{len(dates)} 个交易日，"
                 f"七腿并集日历，受最晚就绪腿恒生科技限制；某腿休市日维持前日仓位、空仓计货基）。")
    lines.append("")
    lines.append("## 1. 权重与每腿主策略")
    lines.append("")
    lines.append("| 标的 | leg | 目标带(pp) | 平摊权重 | 指定主策略 | 口径 | 自适应波动层今日仓位 |")
    lines.append("|---|---|---:|---:|---|---|---:|")
    for leg in M.LEGS:
        v = ctx[leg]
        lines.append(f"| {v['name']} | `{leg}` | {rule.LEGS[leg]['band']:.1f} | {_pct0(W[leg])} | "
                     f"{v['spec']} | {v['layer']} | {_pct0(v['vol'].iloc[-1])} |")
    lines.append("")
    lines.append("## 2. 组合收益总览（固定权重，日度再平衡口径）")
    lines.append("")
    lines.append("| 组合 | 累计收益 | 年化 | 年化波动 | 最大回撤 | 夏普 | Calmar | 平均仓位 | 换手/年 | 相对基准年化 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in STRATS:
        m = results[k]
        lines.append(f"| {k} | {_pct(m['cum'])} | {_pct(m['ann'])} | {_pct0(m['vol'])} | "
                     f"{_pct(m['mdd'])} | {_num(m['sharpe'])} | {_num(m['calmar'])} | "
                     f"{_pct0(m['h'].mean())} | {m['tpy']:.1f} | {_pct(m['ann'] - base['ann'])} |")
    lines.append("")
    lines.append("> 夏普 = (年化 − 1.40%) / 年化波动，与 `leg_rank_v2` 全库同口径；平均仓位为按权重加权的各腿实际仓位。")
    lines.append("")
    lines.append("## 3. 三段夏普（前 30% / 中 30% / 后 40%，按 §11 口径）")
    lines.append("")
    lines.append("| 组合 | 前 30% | 中 30% | 后 40% |")
    lines.append("|---|---:|---:|---:|")
    for k in STRATS:
        s = results[k]["segs"]
        lines.append(f"| {k} | {_num(s[0])} | {_num(s[1])} | {_num(s[2])} |")
    lines.append("")
    lines.append("## 4. 分年度收益")
    lines.append("")
    yrs = sorted(set(dates.year))
    lines.append("| 年份 | " + " | ".join(STRATS) + " |")
    lines.append("|---|" + "---:|" * len(STRATS))
    for y in yrs:
        cells = []
        for k in STRATS:
            r = results[k]["r"]
            rr = r[r.index.year == y]
            cells.append(_pct(float((1.0 + rr).prod() - 1.0)))
        lines.append(f"| {y} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 5. 逐腿贡献（同尺单腿指标，权重见 §1）")
    lines.append("")
    lines.append("| 标的 | 权重 | 组合 | 年化 | 最大回撤 | 夏普 | 平均仓位 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for leg in M.LEGS:
        for k in STRATS:
            m = results[k]["per_leg"][leg]
            lines.append(f"| {ctx[leg]['name']} | {_pct0(W[leg])} | {k} | {_pct(m['ann'])} | "
                         f"{_pct(m['mdd'])} | {_num(m['sharpe'])} | {_pct0(m['expo'])} |")
    lines.append("")
    lines.append("## 6. 日历敏感性（只保留七腿共同交易日）")
    lines.append("")
    lines.append(f"共同交易日 {len(common)} 天（{str(common[0].date())} ~ {str(common[-1].date())}）。")
    lines.append("")
    lines.append("| 组合 | 累计收益 | 年化 | 最大回撤 | 夏普 |")
    lines.append("|---|---:|---:|---:|---:|")
    for k in STRATS:
        m = sens[k]
        lines.append(f"| {k} | {_pct(m['cum'])} | {_pct(m['ann'])} | {_pct(m['mdd'])} | {_num(m['sharpe'])} |")
    lines.append("")
    lines.append("> 说明：价格用各市场真实指数（黄金为 518880 场内 ETF），不含分红再投、溢价与汇率；"
                 "固定权重为日度恒定配比，未计跨腿再平衡成本。机械回测，非投资建议。")
    txt = "\n".join(lines) + "\n"
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
