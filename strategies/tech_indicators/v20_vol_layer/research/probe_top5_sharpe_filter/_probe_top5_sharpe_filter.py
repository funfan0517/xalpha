# -*- coding: utf-8 -*-
"""V20：总榜前五选股加「夏普 < 0.5 先剔除」过滤的探针。

问题：daily / monthly / weekly 三个档位按现仓从高到低选总榜前五时，若事先把
「对应频率回测夏普 < 0.5」的标的剔除，再取前五，效果如何？

做法（两段）：
1. **当前快照**：全池 52 只，用 `vol_layer.build()`（日频 / `TRIGGER="week"` /
   `TRIGGER="month"`）算现仓、目标与各自频率的全样本策略夏普（与三份日报的
   「夏普」列同口径），对比过滤前后的总榜前五，并统计三类各自合格只数。
2. **近三年历史回测**：沿用 `daily/_v20_daily_top5.py` 的组合口径（固定池 =
   2023-12-22 已上市的 28 只 ETF、每只 20%×现仓、组合层换手单边 0.1%、
   空仓 1.40% 货基、T 收盘选股 → T+1 起持有），比较：
   - 基线：不设夏普门槛；
   - 动态夏普筛（无前视）：每个调仓日只用截至当日的策略净值算扩展窗口夏普
     （`>= 0.5` 才保留；历史收益不足 `MIN_OBS` 根时暂不判定、不剔除）；
   - 全样本静态筛（参考，含前视）：直接用全样本回测夏普筛，等价于把今天
     日报上的「夏普」列贴到历史上，仅供对照，不能当成可获得收益。

只做研究，不改日报 / 看板选股逻辑。产物：`_probe_top5_sharpe_filter.md`。
用法：python strategies/tech_indicators/v20_vol_layer/research/probe_top5_sharpe_filter/_probe_top5_sharpe_filter.py
模拟结果，非投资建议。
"""
import math
import os
import sys
from datetime import date

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V20 = os.path.dirname(os.path.dirname(_HERE))
if _V20 not in sys.path:
    sys.path.insert(0, _V20)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import vol_layer as vl  # noqa: E402

OUT = os.path.join(_HERE, "_probe_top5_sharpe_filter.md")
TOP_N = 5
SHARPE_MIN = 0.5
NEAR3_START = pd.Timestamp("2023-12-22")
CASH_ANNUAL = vl.CASH_ANNUAL
CASH_D = (1.0 + CASH_ANNUAL) ** (1.0 / 252.0) - 1.0
COST = vl.COST
MIN_OBS = 60
SENS = (0.3, 0.4, 0.5, 0.6, 0.7)

FREQS = {
    "daily": dict(trigger="daily", label="日度", md="daily/_v20_vol_layer_daily.md"),
    "weekly": dict(trigger="week", label="周末", md="weekly/_v20_vol_layer_weekly.md"),
    "monthly": dict(trigger="month", label="月末", md="monthly/_v20_vol_layer_monthly.md"),
}


def _pct(x, nd=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def _num(x, nd=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{nd}f}"


def _leg_nv(k, st, nav):
    """与 `backtest.py::leg_fee` 同口径的单腿策略净值（场外 7 日内赎回 1.5%）。"""
    otc = "场外" in str(vl.rule.LEGS[k].get("venue", ""))
    return vl.run_leg(
        st, nav, cost=0.0,
        redeem_fee=vl.OTC_REDEEM_FEE if otc else None,
        redeem_days=vl.OTC_REDEEM_DAYS if otc else None,
    )


def _expanding_sharpe(nv):
    """扩展窗口夏普（与 `engine.metrics` 同口径：252 年化、扣 1.40%、总体标准差）。

    返回与 nv 同索引的 Series：位置 j（j>=1）表示用前 j 个日收益算出的夏普；
    前 `MIN_OBS` 个位置为 NaN（样本不足暂不判定）。
    """
    s = nv.dropna().astype(float)
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    if len(s) < 2:
        return out
    arr = s.to_numpy()
    r = arr[1:] / arr[:-1] - 1.0
    n = np.arange(1, len(r) + 1, dtype=float)
    cs = np.cumsum(r)
    cs2 = np.cumsum(r * r)
    mu = cs / n
    var = np.maximum(cs2 / n - mu * mu, 0.0)
    sd = np.sqrt(var) * math.sqrt(252.0)
    growth = arr[1:] / arr[0]
    ann = np.power(growth, 252.0 / n) - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = (ann - CASH_ANNUAL) / sd
    sh = np.where(sd > 1e-9, sh, 0.0)
    sh[:MIN_OBS] = np.nan
    out.iloc[1:] = sh
    return out


def _metrics(r):
    r = r.dropna()
    if len(r) < 2:
        return None
    nav = (1.0 + r).cumprod()
    n = len(r)
    ann = float(nav.iloc[-1] ** (252.0 / n) - 1.0)
    vol = float(r.std(ddof=1) * math.sqrt(252.0))
    mdd = float((nav / nav.cummax() - 1.0).min())
    sharpe = (ann - CASH_ANNUAL) / vol if vol > 0 else np.nan
    return dict(nav=nav, ann=ann, vol=vol, mdd=mdd, sharpe=sharpe,
                calmar=ann / abs(mdd) if mdd < 0 else np.nan,
                total=float(nav.iloc[-1] - 1.0), n=n)


def _yearly(r):
    return {int(y): float((1.0 + g).prod() - 1.0) for y, g in r.groupby(r.index.year)}


def _rebal_points(idx, freq):
    if freq == "daily":
        return list(range(len(idx) - 1))
    if freq == "weekly":
        return [int(idx.get_loc(d)) for d in vl.week_ends(idx)[:-1]]
    if freq == "monthly":
        return [int(idx.get_loc(d)) for d in vl.month_ends(idx)[:-1]]
    raise ValueError(freq)


def load_legs():
    """一次性建出 52 只 × 3 频率的现仓 / 全样本夏普 / 扩展夏普 / 净值。"""
    out = {}
    for freq, meta in FREQS.items():
        trig = meta["trigger"]
        cache = {}
        for k in vl.POOL:
            nav, st, dec = vl.build(k, TRIGGER=trig)
            nv = _leg_nv(k, st, nav)
            final_sh = float(vl.perf(nv)["sharpe"])
            exp = _expanding_sharpe(nv)
            if freq == "daily":
                target = float(vl.target_now(k))
            else:
                target = float(dec[-1]["target"]) if dec else float(st.iloc[-1])
            cache[k] = dict(
                nav=nav, st=st, nv=nv, target=target,
                final_sharpe=final_sh, exp_sharpe=exp,
                state_now=float(st.iloc[-1]),
                last_date=nav.index[-1].date().isoformat(),
            )
        meta["as_of"] = max(c["last_date"] for c in cache.values())
        out[freq] = cache
    return out


def snapshot_output(legs):
    """全池 52 只当前快照：原总榜前五 vs 按各自频率夏普 >= 0.5 过滤后总榜前五。"""
    L = []
    summary = {}
    for freq, meta in FREQS.items():
        cache = legs[freq]
        rows = []
        for k in vl.POOL:
            c = cache[k]
            cfg = vl.rule.LEGS[k]
            rows.append(dict(
                leg=k, name=cfg["name"], cat=cfg.get("cat", ""),
                state=c["state_now"], target=c["target"],
                sharpe=c["final_sharpe"],
            ))
        rows.sort(key=lambda r: (-r["state"], -r["target"], r["leg"]))
        base = rows[:TOP_N]
        elig = [r for r in rows if r["sharpe"] >= SHARPE_MIN]
        filt = elig[:TOP_N]
        base_n = {r["leg"] for r in base}
        dropped = [r for r in base if r["sharpe"] < SHARPE_MIN]
        added = [r for r in filt if r["leg"] not in base_n]

        by_cat = {}
        for r in rows:
            d = by_cat.setdefault(r["cat"], dict(n=0, ok=0, items=[]))
            d["n"] += 1
            if r["sharpe"] >= SHARPE_MIN:
                d["ok"] += 1
                d["items"].append(r)

        summary[freq] = dict(
            n_ok=len(elig), base=base, filt=filt,
            base_sh=float(np.mean([r["sharpe"] for r in base])),
            filt_sh=float(np.mean([r["sharpe"] for r in filt])),
            dropped=dropped, added=added,
        )
        L += [
            f"### {meta['label']}（{meta['md']} 口径 · 数据截至 {meta['as_of']}）",
            "",
            f"- 合格（夏普 ≥ {SHARPE_MIN:.2f}）：**{len(elig)}/{len(rows)}** 只；"
            f"原总榜前五平均夏普 **{summary[freq]['base_sh']:.2f}** → "
            f"筛后前五平均夏普 **{summary[freq]['filt_sh']:.2f}**",
            f"- 被筛掉的原前五："
            + ("、".join(f"{r['name']}（{r['sharpe']:.2f}）" for r in dropped)
               if dropped else "无")
            + "；新进入："
            + ("、".join(f"{r['name']}（{r['sharpe']:.2f}）" for r in added)
               if added else "无"),
            "",
            "| 排名 | 原总榜前五 | 现仓 | 目标 | 夏普 | 筛后总榜前五 | 现仓 | 目标 | 夏普 |",
            "|---:|---|---:|---:|---:|---|---:|---:|---:|",
        ]
        for i in range(TOP_N):
            a = base[i] if i < len(base) else None
            b = filt[i] if i < len(filt) else None
            ac = (f"**{a['name']}** (`{a['leg']}`) | **{a['state']:.0%}** | "
                  f"{a['target']:.0%} | {a['sharpe']:.2f}") if a else "— | — | — | —"
            bc = (f"**{b['name']}** (`{b['leg']}`) | **{b['state']:.0%}** | "
                  f"{b['target']:.0%} | {b['sharpe']:.2f}") if b else "— | — | — | —"
            L.append(f"| {i + 1} | {ac} | {bc} |")
        L += [
            "",
            "分类合格只数（三类按 `rule.CAT_ORDER`）：",
            "",
            "| 类别 | 池内只数 | 夏普 ≥ 0.50 | 筛后类内前五 |",
            "|---|---:|---:|---|",
        ]
        for cat in vl.rule.CAT_ORDER:
            d = by_cat.get(cat, dict(n=0, ok=0, items=[]))
            top_items = d["items"][:TOP_N]
            L.append(
                f"| {vl.rule.CAT_TITLE.get(cat, cat)} | {d['n']} | {d['ok']} | "
                + ("、".join(f"{r['name']} {r['state']:.0%}({r['sharpe']:.2f})"
                             for r in top_items) if top_items else "—")
                + " |"
            )
        L.append("")
    return L, summary


def simulate(cache, pool, idx, state_df, px, ret, freq, elig_df=None):
    """按 `_v20_daily_top5.py` 口径跑信号加权前五组合；elig_df 为 Bool 掩码或 None。"""
    rebal = _rebal_points(idx, freq)
    codes = list(pool)
    pos = {c: k for k, c in enumerate(codes)}
    w = pd.DataFrame(0.0, index=idx, columns=codes)
    picks = []
    for kk, i in enumerate(rebal):
        j = rebal[kk + 1] if kk + 1 < len(rebal) else len(idx) - 1
        cur = state_df.iloc[i].dropna().sort_values(ascending=False)
        if elig_df is not None:
            mask = elig_df.iloc[i].reindex(cur.index).fillna(False).astype(bool)
            cur = cur[mask]
        top = list(cur.index[:TOP_N])
        if top:
            cols = [pos[c] for c in top]
            w.iloc[i + 1:j + 1, cols] = [float(cur[c]) / TOP_N for c in top]
        picks.append((idx[i], top, [float(cur[c]) for c in top]))
    dw = w.diff().abs().sum(axis=1).fillna(0.0)
    r = (w * ret).sum(axis=1) + (1.0 - w.sum(axis=1)) * CASH_D - dw * COST
    start = rebal[0] + 1
    return dict(r=r.iloc[start:], w=w.iloc[start:], picks=picks, start=start,
                avg_expo=float(w.sum(axis=1).iloc[start:].mean()))


def backtest_output(legs):
    """近三年 28 只 ETF 固定池：基线 vs 动态夏普筛 vs 全样本静态筛。"""
    L = []
    summary = {}
    # 与既有 `_v20_*_top5.py` 完全一致的固定池与共同日历
    etf_pool = [k for k in vl.rule.ETF_ORDER if vl.load_nav(k).index[0] <= NEAR3_START]
    calendar = sorted(set.intersection(*[set(vl.load_nav(k).index) for k in etf_pool]))
    idx = pd.DatetimeIndex(pd.to_datetime(calendar))
    idx = idx[idx >= NEAR3_START]
    names = {c: vl.rule.LEGS[c]["name"] for c in etf_pool}

    for freq, meta in FREQS.items():
        cache = legs[freq]
        px = pd.DataFrame(index=idx, columns=etf_pool, dtype="float64")
        state = pd.DataFrame(index=idx, columns=etf_pool, dtype="float64")
        exp_sh = pd.DataFrame(index=idx, columns=etf_pool, dtype="float64")
        for k in etf_pool:
            c = cache[k]
            px[k] = c["nav"].reindex(idx).astype(float)
            state[k] = c["st"].reindex(idx).astype(float)
            exp_sh[k] = c["exp_sharpe"].reindex(idx).astype(float)
        ret = px.pct_change().fillna(0.0)
        final_sh = {k: cache[k]["final_sharpe"] for k in etf_pool}
        elig_exp = exp_sh.isna() | (exp_sh >= SHARPE_MIN)
        elig_static = pd.DataFrame(
            {k: pd.Series(final_sh[k] >= SHARPE_MIN, index=idx) for k in etf_pool}
        )

        sims = {
            "base": simulate(cache, etf_pool, idx, state, px, ret, freq, None),
            "exp": simulate(cache, etf_pool, idx, state, px, ret, freq, elig_exp),
            "static": simulate(cache, etf_pool, idx, state, px, ret, freq, elig_static),
        }
        perf = {}
        for name, sim in sims.items():
            m = _metrics(sim["r"])
            m["avg_expo"] = sim["avg_expo"]
            perf[name] = m
        summary[freq] = dict(idx=idx, perf=perf, sims=sims,
                             start=sims["base"]["start"], n_rebal=len(sims["base"]["picks"]))
        base, exp, static = perf["base"], perf["exp"], perf["static"]
        L += [
            f"### {meta['label']}（`TRIGGER={meta['trigger']}`，{meta['label']}调仓）",
            "",
            f"> 区间 {str(idx[sims['base']['start']])[:10]} ~ {str(idx[-1])[:10]}"
            f"（{base['n']} 个交易日、{len(sims['base']['picks'])} 次调仓）；"
            f"固定池 {len(etf_pool)} 只 ETF。",
            "",
            "| 方案 | 累计收益 | 年化 | 年化波动 | 夏普 | 最大回撤 | Calmar | 平均权益仓位 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for key, label in (("base", "基线（不筛）"),
                           ("exp", f"动态夏普筛 ≥{SHARPE_MIN:.2f}（无前视）"),
                           ("static", f"全样本夏普筛 ≥{SHARPE_MIN:.2f}（含前视·参考）")):
            m = perf[key]
            L.append(
                f"| {label} | {_pct(m['total'])} | {_pct(m['ann'])} | {_pct(m['vol'])} | "
                f"{_num(m['sharpe'])} | {_pct(m['mdd'])} | {_num(m['calmar'])} | "
                f"{_pct(m['avg_expo'])} |"
            )
        L += [
            "",
            f"- 动态筛相对基线：年化 {_pct(exp['ann'], 2)}（{_pct(exp['ann'] - base['ann'], 2)}），"
            f"夏普 {_num(exp['sharpe'] - base['sharpe'])}，"
            f"MDD {_pct(exp['mdd'] - base['mdd'], 2)}（正=回撤变浅）。",
            f"- 静态筛相对基线：年化 {_pct(static['ann'], 2)}（{_pct(static['ann'] - base['ann'], 2)}），"
            f"夏普 {_num(static['sharpe'] - base['sharpe'])}，"
            f"MDD {_pct(static['mdd'] - base['mdd'], 2)}。",
            "",
            "分年收益（基线 → 动态筛）：",
            "",
            "| 年份 | 基线 | 动态夏普筛 | 超额 |",
            "|---|---|---|---|",
        ]
        ya, yb = _yearly(sims["base"]["r"]), _yearly(sims["exp"]["r"])
        for y in sorted(ya):
            L.append(f"| {y} | {_pct(ya[y])} | {_pct(yb.get(y))} | "
                     f"{_pct(yb.get(y, 0.0) - ya[y])} |")
        L += [
            "",
            f"最近 5 次{meta['label']}持仓（动态筛选后，括号内为现仓；— 表示无合格标的）：",
            "",
            "| 调仓日 | 筛选后前五 |",
            "|---|---|",
        ]
        for d, top, sigs in sims["exp"]["picks"][-5:]:
            L.append(f"| {str(d)[:10]} | "
                     + ("、".join(f"{names[c]} {_pct(s)}" for c, s in zip(top, sigs))
                        if top else "—") + " |")
        L.append("")
        # 门槛敏感性（动态筛，无前视）
        L += [
            f"夏普门槛敏感性（动态筛，无前视）：",
            "",
            "| 门槛 | 年化 | 夏普 | 最大回撤 | 平均权益仓位 |",
            "|---:|---|---:|---|---:|",
        ]
        for thr in SENS:
            elig_t = exp_sh.isna() | (exp_sh >= thr)
            sim_t = simulate(cache, etf_pool, idx, state, px, ret, freq, elig_t)
            m_t = _metrics(sim_t["r"])
            mark = " ←" if abs(thr - SHARPE_MIN) < 1e-9 else ""
            L.append(f"| {thr:.2f}{mark} | {_pct(m_t['ann'])} | {_num(m_t['sharpe'])} | "
                     f"{_pct(m_t['mdd'])} | {_pct(sim_t['avg_expo'])} |")
        L.append("")
    return L, summary, idx, etf_pool


def main():
    legs = load_legs()
    snap_L, snap_sum = snapshot_output(legs)
    bt_L, bt_sum, _idx, _pool = backtest_output(legs)

    # 概要：当前合格数与历史动态筛相对基线的夏普差
    L = [
        "# V20 总榜前五 · 「夏普 < 0.5 先剔除」过滤探针",
        "",
        f"> 生成 {date.today()}；数据 = 本地行情缓存（截至 "
        + " / ".join(f"{meta['label']} {meta['as_of']}" for meta in FREQS.values())
        + "）；只做研究，不改日报 / 看板选股逻辑。模拟结果，非投资建议。",
        "",
        "## 0. 结论摘要",
        "",
        "### 当前快照（全池 52 只，各频用各自报告里的夏普口径）",
        "",
        "| 频率 | 夏普 ≥ 0.50 合格只数 | 原前五平均夏普 | 筛后前五平均夏普 | 原前五里被筛掉 |",
        "|---|---:|---:|---:|---|",
    ]
    for freq, meta in FREQS.items():
        s = snap_sum[freq]
        L.append(
            f"| {meta['label']} | {s['n_ok']}/52 | {s['base_sh']:.2f} | "
            f"{s['filt_sh']:.2f} | "
            + ("、".join(f"{r['name']}({r['sharpe']:.2f})" for r in s["dropped"])
               if s["dropped"] else "无") + " |"
        )
    L += [
        "",
        "### 近三年历史回测（28 只 ETF 固定池，组合口径同 `_v20_*_top5.py`）",
        "",
        "| 频率 | 基线夏普 | 动态筛夏普 | Δ夏普 | 基线年化 | 动态筛年化 | Δ年化 | "
        "基线MDD | 动态筛MDD | 基线仓位 | 动态筛仓位 | 静态筛夏普(含前视) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for freq, meta in FREQS.items():
        p = bt_sum[freq]["perf"]
        b, e, st = p["base"], p["exp"], p["static"]
        L.append(
            f"| {meta['label']} | {_num(b['sharpe'])} | {_num(e['sharpe'])} | "
            f"{_num(e['sharpe'] - b['sharpe'])} | {_pct(b['ann'])} | {_pct(e['ann'])} | "
            f"{_pct(e['ann'] - b['ann'], 2)} | {_pct(b['mdd'])} | {_pct(e['mdd'])} | "
            f"{_pct(b['avg_expo'])} | {_pct(e['avg_expo'])} | {_num(st['sharpe'])} |"
        )
    L += [
        "",
        "> 读法：当前快照只看「今天筛完名单变不变」；历史回测看「如果过去三年每个调仓日"
        "都按当时已知的策略夏普筛一遍，组合收益/回撤如何」。动态筛无前视、是真实可参考的"
        "口径；**静态筛用全样本夏普，含前视，只作理论上界对照**。",
        "",
        "## 1. 口径",
        "",
        "- **夏普定义**：与三份 V20 日报的「夏普」列同源——该标的在该频率（日频默认 / "
        "周末定仓 / 月末定仓）下的 V20 策略回测夏普，252 交易日年化、扣 1.40% 货基、"
        "场外腿按 7 日内赎回 1.5% 计。",
        "- **选股规则**：从高到低按现仓 `state` 排序（同仓按目标、代码），取前 5；过滤版"
        "先把夏普 < 0.50 的标的剔除再取前 5；合格不足 5 只时按实际只数，每只仍占 "
        "20%×现仓，空余部分按货基计息。",
        "- **历史口径（动态筛）**：每个调仓日 T 只用截至 T 的该腿策略净值算扩展窗口夏普，"
        f"`>= 0.50` 才保留；样本不足 {MIN_OBS} 个日收益时暂不判定、不剔除（避免误杀新标的）。",
        "- **历史组合口径**：沿用 `daily/_v20_daily_top5.py`——近三年起点 2023-12-22 "
        "已上市的 28 只 ETF 固定池、共同交易日历、每只 20%×现仓、T 收盘选股 T+1 起持有、"
        "组合层换手单边 0.1%、空仓 1.40% 货基；基准列仍为同池等权恒持（不随筛选变化）。",
        "- **局限**：日报展示的全样本夏普本身来自同一段历史（且 TV 逐标的档位做过网格标定），"
        "直接拿来筛今天有「事后挑好学生」成分；动态扩展夏普虽无前视，但早期样本短、"
        "月末档仅 36 次调仓，统计功效有限。",
        "",
        "## 2. 当前快照（全池 52 只）",
        "",
    ]
    L += snap_L
    L += [
        "## 3. 近三年历史回测（28 只 ETF 固定池）",
        "",
        f"> 与 `daily/_v20_daily_top5.md`、`weekly/_v20_weekly_top5.md`、"
        "`monthly/_v20_monthly_top5.md` 的基线口径一致（基线数值应逐项对得上）。",
        "",
    ]
    L += bt_L
    L += [
        "## 4. 解读与提醒",
        "",
        "1. **当前名单层面**：夏普门槛会换掉原前五里的低夏普标的——"
        + "；".join(
            f"{FREQS[f]['label']}筛掉 "
            + ("、".join(f"{r['name']}({r['sharpe']:.2f})" for r in snap_sum[f]["dropped"])
               if snap_sum[f]["dropped"] else "无")
            for f in FREQS
        )
        + "。筛后前五的平均夏普明显更高，但这只是把今天已知的「事后成绩单」提前贴上。",
        "2. **历史动态筛（无前视）三个频率全部变差**："
        + "；".join(
            f"{FREQS[f]['label']}夏普 {bt_sum[f]['perf']['base']['sharpe']:+.2f}→"
            f"{bt_sum[f]['perf']['exp']['sharpe']:+.2f}、年化 "
            f"{_pct(bt_sum[f]['perf']['base']['ann'])}→{_pct(bt_sum[f]['perf']['exp']['ann'])}"
            for f in FREQS
        )
        + "。最大回撤确实普遍变浅，但平均权益仓位同步被压掉一大截（"
        + "；".join(
            f"{FREQS[f]['label']} {_pct(bt_sum[f]['perf']['base']['avg_expo'])}→"
            f"{_pct(bt_sum[f]['perf']['exp']['avg_expo'])}"
            for f in FREQS
        )
        + "），回撤改善主要是「更多现金」而不是「选股更优」。原因是高现仓标的里常有长跑夏普低的"
        "（银行/养殖/粮食等），一刀切剔除后剩下的合格标的现仓更低，信号加权组合的权益暴露与"
        "收益一起被砍掉。",
        "3. **门槛敏感性**：动态筛把门槛从 0.30 放到 0.70，日度/月末的夏普都没能稳定超过基线"
        "（周末在 0.30 附近才与基线打平），说明问题不在「0.5 选高了」；全样本静态筛的日/周"
        "夏普虽然很好看，但含前视且月末反而低于基线（"
        f"{FREQS['monthly']['label']}基线 {bt_sum['monthly']['perf']['base']['sharpe']:+.2f} vs "
        f"静态 {bt_sum['monthly']['perf']['static']['sharpe']:+.2f}），不能作为可执行依据。",
        "4. **结论**：按现有 top5「20%×现仓」组合口径，不建议把「夏普 < 0.5 先剔除」写进选股；"
        "它只会让名单看起来更漂亮，严格可执行回测里年化与夏普都受损。若只是想避免推荐长跑夏普"
        "很差的标的，可另行研究软约束（例如降权而非剔除 / 单独加质量分），但那是另一套规则，"
        "需单独验证。",
        "5. 是否改动日报/看板选股口径属于生产变更，需用户明确指令（AGENTS.md §9）。",
        "",
        "> 机械规则输出，**非投资建议**。",
    ]
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("报告:", OUT)
    for freq, meta in FREQS.items():
        p = bt_sum[freq]["perf"]
        s = snap_sum[freq]
        print(f"[{freq}] 合格 {s['n_ok']}/52 · 前五均夏普 {s['base_sh']:.2f}→{s['filt_sh']:.2f} · "
              f"回测 基线 {_num(p['base']['sharpe'])} / 动态 {_num(p['exp']['sharpe'])} / "
              f"静态 {_num(p['static']['sharpe'])}")


if __name__ == "__main__":
    main()
