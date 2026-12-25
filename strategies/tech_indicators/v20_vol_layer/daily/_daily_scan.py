# -*- coding: utf-8 -*-
"""技术指标家族 · V20（ER 自适应波动层）· 每日操作。

**来源**：`strategies/vol_legs/v10_vol_layer/daily/_daily_scan.py` 的副本
（2026-12-16 复制进家族）。池 = 第三类 31 只 ETF（`_long_klines.json` 前复权收盘）
 + 2026-12-24 接入的第一/二类 21 条真实指数（`index_data.py` →
`_universe_index_klines.json`，信号用真实指数计算，执行走场外基金）。

流程：
1. **先刷新数据**：走家族 `data/tools/_refresh_data.py::ensure_fresh()`（只写已收盘 bar）；
   `--no-refresh` 用本地缓存，报告会标「未刷新」；
2. 对每只标的各算：ER(20) 状态（逐标的覆盖档，未列者用全局两档）、`vol20`、目标仓位 `min(1, TV(ER)/vol20)`、
   与现仓的差、**下一次会动的阈值**、数据新鲜度；
3. 输出：今日是否有动作、逐标的读数、仓位阶梯、最近 8 次调仓。
   **2026-12-16 用户要求**：标的按仓位（现仓 `state`）从大到小排序，仓位前五重点标注；
   **2026-12-24 用户要求**：选前五时按标的池三类（第一/二/三类）分开，各类按现仓从大到小
   各排前五（md 三张「仓位前五」表 + ★ 标记，JSON 带 `cat_rank` / `top5` 与
   `summary.top5_by_cat`），并把全池前五（连带仓位）挂进板块5 技术指标卡片
   （`pipeline/daily_digest.py` 读本产物 `summary.top5`）；
   **2026-12-25 用户要求**：md 另列「总榜前五」区块，与每日操作看板板块5 的 V20 行
   同口径（全池按现仓从高到低前 5，`summary.top5` 原口径不变）。

默认档 = `ER10/20 + 逐标的覆盖（TV_BY_LEG 40 只：22 ETF + 18 真实指数，未列 12 只用全局 20%/10%）+ 10pp 幅度死区 + 5 日时间死区`
（覆盖档按 README §0.2 扫 35 对网格、§11 双路径判定后写入）。
**没有涨跌方向判断**：ER 只判趋势纯度，不判多空；永远做多，只调露多少。

产物（相对本文件）：`_v20_vol_layer_daily.md` / `_v20_vol_layer_daily.json`。
本变种不单独出卡；前五由 `run_daily_tech_indicators.ps1` 随板块5 一起刷新。
机械规则输出，非投资建议。
"""
import json
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V20 = os.path.dirname(_HERE)
sys.path.insert(0, _V20)

import vol_layer as vl  # noqa: E402

OUT_MD = os.path.join(_HERE, "_v20_vol_layer_daily.md")
OUT_JSON = os.path.join(_HERE, "_v20_vol_layer_daily.json")
BT_JSONL = os.path.join(_V20, "backtest", "_v20_vol_layer_bt.jsonl")
BT_VARIANT_PREFIX = "**V20 默认"
RECENT = 8
TOP_N = 5


def bt_daily_map():
    """读回测 jsonl 的 V20 默认（日频档）业绩，对齐 `_v20_vol_layer_bt.md` §2.3。"""
    rows = []
    with open(BT_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if str(d.get("variant", "")).startswith(BT_VARIANT_PREFIX):
                rows.append(d)
    # §2.3 口径：按展示用两位小数夏普降序，同夏普按代码升序
    rows.sort(key=lambda r: (-round(float(r["sharpe"]), 2), r["leg"]))
    for i, r in enumerate(rows, 1):
        r["sharpe_rank"] = i
    return {r["leg"]: r for r in rows}


def leg_view(leg, refreshed, fails, bt_map):
    cfg = vl.rule.LEGS[leg]
    p = vl.params()
    nav, st, dec = vl.build(leg)
    sig = vl.load_signal(leg)
    v = float(vl.vol_series(leg).iloc[-1])
    tv_now = float(vl.tv_series(leg).iloc[-1])
    er_now = bool(vl.state_of(leg).iloc[-1])
    gate_now = (p.get("STATE_BY_LEG") or {}).get(leg, p.get("STATE", "er"))
    tgt = vl.target_now(leg)

    d_sig = sig.index[-1]
    nav_date = nav.index[-1].date().isoformat()
    state_now = float(st.iloc[-1])
    last = dec[-1] if dec else None
    # 目标变化若落在最后一根净值日之后（信号比数据新），这笔就还没成交 -> 待办
    pending = None
    if last is not None and last["date"] >= pd.Timestamp(nav.index[-1]) \
            and abs(float(last["to"]) - state_now) > 1e-9:
        pending = float(last["to"])

    # 下一次会动的阈值：仓位再降一档（10pp）需要 vol 升到 TV(ER)/(w-10pp)
    nxt = None
    if state_now > float(p["DEAD"]) + 1e-9:
        nxt = tv_now / max(state_now - float(p["DEAD"]), 1e-9)
    # 反方向：仓位回补一档需要 vol 降到 TV(ER)/(w+10pp)
    up = tv_now / min(state_now + float(p["DEAD"]), 1.0)

    ops = vl.actions(st)
    recent = ops[-RECENT:]
    bt = bt_map.get(leg, {})
    return dict(
        leg=leg, name=cfg["name"], cat=cfg.get("cat", ""), band=float(cfg["band"]),
        exec=cfg["exec"], exec_name=cfg["exec_name"], signal=cfg["idx"],
        signal_src=cfg.get("signal", "etf_close"), venue=cfg.get("venue", "场内"),
        nav_date=nav_date, sig_date=d_sig.date().isoformat(),
        nav=float(nav.iloc[-1]), close=float(sig.iloc[-1]),
        vol=v, tv=tv_now, er_fast=er_now, gate=gate_now, scale=tv_now / v,
        target=tgt, state=state_now, level=vl.level_name(state_now), pending=pending,
        action=("下调 → " if pending is not None and pending < state_now else
                "上调 → " if pending is not None else "维持") +
               (vl.level_name(pending) if pending is not None else ""),
        sharpe=bt.get("sharpe"), sharpe_rank=bt.get("sharpe_rank"),
        thr_down=nxt, thr_up=up,
        fresh=_fresh(leg, refreshed, fails, nav_date),
        ops=[dict(date=o["date"].date().isoformat(), kind=o["kind"],
                  frm=o["frm"], to=o["to"]) for o in recent],
    )


def _fresh(leg, refreshed, fails, data_date=None):
    """新鲜度标注：先看刷新异常，再按**该标的末日**与「已收盘基准」比对。

    上游「没给新 bar」不会进 `fails`（`_refresh_data.refresh` 只记取数异常），
    所以只看 `fails` 会把停在 12-18 的标的标成「✅已刷新」；必须逐只比日期。
    """
    if leg in fails:
        return f"⚠️行情刷新失败({leg})，用缓存"
    if not refreshed:
        return "·未刷新(本地缓存)"
    if leg in vl.rule.INDEX_ORDER:
        import index_data  # noqa: PLC0415  真实指数按所属市场的收盘时刻判新鲜度
        exp = index_data.expected_closed(leg)
    else:
        import _refresh_data  # noqa: PLC0415  data/tools 已在 sys.path（vl.vdata 引入）
        exp = _refresh_data.expected_closed()
    if data_date and data_date < exp:
        return f"⚠️陈旧({data_date}，基准 {exp})"
    return "✅已刷新"


def ladder(vol_now, tv):
    """仓位阶梯：vol → 目标仓位（TV(ER) / vol），标出当前 vol 落在哪一格。"""
    rows = []
    for w in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        v = float(tv) / w
        rows.append(dict(vol=v, pos=w, now=abs(vol_now - v) < 0.02))
    return rows


def main():
    refreshed = "--no-refresh" not in sys.argv
    fails = {}
    if refreshed:
        try:
            _l, fails = vl.vdata.refresh_global_index(legs=list(vl.POOL))
        except Exception as exc:                                  # noqa: BLE001
            fails = {k: f"{type(exc).__name__}: {exc}" for k in vl.POOL}

    bt_map = bt_daily_map()
    rows = [leg_view(k, refreshed, fails, bt_map) for k in vl.POOL]
    # 按仓位大小（现仓 state）从高到低排；同仓位按目标、代码做稳定排序
    rows.sort(key=lambda r: (-r["state"], -r["target"], r["leg"]))
    for _i, _r in enumerate(rows, 1):
        _r["rank"] = _i
        _r["cat_rank"] = None
        _r["top5"] = False
    # 按标的池三类分开，各类按现仓从高到低各取前 TOP_N（★ 标记 3×5 只）
    top_groups = []
    for cat in vl.rule.CAT_ORDER:
        grp = [r for r in rows if r["cat"] == cat]
        for j, r in enumerate(grp, 1):
            r["cat_rank"] = j
            r["top5"] = j <= TOP_N
        top_groups.append(dict(cat=cat, title=vl.rule.CAT_TITLE[cat], n=len(grp),
                               items=grp[:TOP_N]))
    top5 = rows[:TOP_N]   # 全池前五：保持 summary.top5 供板块5 卡片读取，口径不变
    act = [r for r in rows if r["pending"] is not None]
    downs = [r for r in act if r["pending"] < r["state"]]
    ups = [r for r in act if r["pending"] > r["state"]]
    last_date = max(r["sig_date"] for r in rows)

    # 逐标的独立，没有组合层带位；读数组合层只给「平均仓位」以便横向看这一层的整体姿态。
    avg_state = sum(r["state"] for r in rows) / len(rows) if rows else 0.0
    avg_target = sum(r["target"] for r in rows) / len(rows) if rows else 0.0
    cov_etf = sum(1 for k in vl.TV_BY_LEG if k in set(vl.rule.ETF_ORDER))
    cov_idx = len(vl.TV_BY_LEG) - cov_etf

    L = [
        f"# 技术指标家族 · V20（ER 自适应波动层）· 每日操作（{last_date}）",
        f"> 池 = **第三类 {len(vl.rule.ETF_ORDER)} 只 ETF + 第一/二类 {len(vl.rule.INDEX_ORDER)} 条真实指数**"
        f" = {len(vl.POOL)} 只（`rule.py`）；{vl.vdata.us_signal_exec_desc()}。",
        f"> 规则：`仓位 = min(1, TV(ER) / vol{vl.VOL_WIN})`；ER(20) 趋势态 TV {vl.TV:.0%} / "
        f"震荡态 TV {vl.TV_LOW:.0%}（{cov_etf}/{len(vl.rule.ETF_ORDER)} 只 ETF + "
        f"{cov_idx}/{len(vl.rule.INDEX_ORDER)} 条真实指数逐标的覆盖，其余 {len(vl.POOL) - len(vl.TV_BY_LEG)} 只"
        f"用全局两档），**无涨跌方向判断**（永远做多，只调深度）；"
        f"日频 · 幅度死区 {vl.DEAD:.0%} + 时间死区 {vl.DEAD_DAYS} 日（暂定） · "
        f"单边成本 {vl.COST:.1%} · 空仓按货基 {vl.CASH_ANNUAL:.2%} 计息。",
        "> 成交：信号日收盘决策 → **次一交易日收盘成交**。",
        "> 夏普列 = `backtest/_v20_vol_layer_bt.md` §2.3「各标的日频档」的 V20 默认档"
        "（252 交易日年化、扣 1.40% 货基、场外 7 日内卖出 1.5% 口径，样本截至 2026-12-23）；"
        "各标的样本起点不同，跨标的绝对值不可直接比。",
        f"> 按标的池三类（{' / '.join(vl.rule.CAT_TITLE[c] for c in vl.rule.CAT_ORDER)}）分开，"
        f"各类按现仓从高到低各取前 {TOP_N}（以 ★ 标注，共 {TOP_N * len(top_groups)} 只）；"
        f"另列「总榜前五」= 全池按现仓从高到低前 {TOP_N}，与每日操作看板板块5 的 V20 行同口径。"
        "不单独出卡，全池前五随板块5 技术指标卡展示。机械规则输出，**非投资建议**。",
        "",
        f"## 总榜前五（每日操作看板口径 · 全池按现仓从高到低前 {TOP_N}）",
        "",
        "| 总榜排名 | 标的 | 代码 | 现仓 | 目标 | ER | vol20 | 今日动作 | 夏普(日频) |",
        "|---:|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for _i, _r in enumerate(top5, 1):
        sh = "—" if _r["sharpe"] is None else f"{_r['sharpe']:.2f}"
        L.append(f"| {_i} | **{_r['name']}** | `{_r['leg']}` | **{_r['state']:.0%}** | "
                 f"{_r['target']:.0%} | {'趋势态' if _r['er_fast'] else '震荡态'} | "
                 f"{_r['vol']:.2%} | {_r['action']} | {sh} |")
    L += [
        "",
        f"## 仓位前五（重点标注 · 三类各排前 {TOP_N} · 按现仓从高到低）",
        "",
    ]
    for g in top_groups:
        L += [
            f"### {g['title']}（{g['n']} 只 · 前 {len(g['items'])} 名）",
            "",
            "| 类内排名 | 标的 | 现仓 | 目标 | ER | vol20 | 今日动作 | 夏普(日频) |",
            "|---:|---|---:|---:|---|---:|---:|---:|",
        ]
        for _i, _r in enumerate(g["items"], 1):
            sh = "—" if _r["sharpe"] is None else f"{_r['sharpe']:.2f}"
            L.append(f"| {_i} | **{_r['name']}** (`{_r['leg']}`) | **{_r['state']:.0%}** | "
                     f"{_r['target']:.0%} | {'趋势态' if _r['er_fast'] else '震荡态'} | "
                     f"{_r['vol']:.2%} | {_r['action']} | {sh} |")
        L.append("")
    L += [
        "## 今日结论（明日成交）",
        "",
        "| 标的 | ER | TV | 现仓 | vol20 | TV/vol | 目标 | 今日动作 | 夏普(日频) | vol 降到 | vol 升到 | 数据 |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        thr_dn = "—" if r["thr_down"] is None else f"{r['thr_down']:.1%}"
        sh = "—" if r["sharpe"] is None else f"{r['sharpe']:.2f}"
        nm = f"**★ {r['name']}**" if r["top5"] else r["name"]
        L.append(f"| {nm} | {'趋势态' if r['er_fast'] else '震荡态'} | {r['tv']:.0%} | "
                 f"**{r['state']:.0%}** | {r['vol']:.2%} | {r['scale']:.2f}× | "
                 f"{r['target']:.0%} | {r['action']} | {sh} | {r['thr_up']:.1%} | "
                 f"{thr_dn} | {r['fresh']} |")
    L += [
        "",
        (f"**有动作：{'、'.join(r['name'] for r in downs)} 下调"
         f"{'、' + '、'.join(r['name'] for r in ups) + ' 上调' if ups else ''}"
         f"，明日（次一交易日）收盘成交。**" if act else
         f"**今日无动作 —— {len(vl.POOL)} 只标的都维持现仓**（`|Δ仓位| < {vl.DEAD:.0%}` 或距上次调仓 < {vl.DEAD_DAYS} 日，死区挡掉了微调）。"),
        "",
        f"> 组合层仅为观察口径：平均仓位 {avg_state:.0%} / 平均目标 {avg_target:.0%}"
        "（逐标的独立，无跨标的等权组合净值）。",
        "",
        "> 与指标类其它变种不同：**这一支不看涨跌方向**，但 ER 会判趋势纯度。"
        f"它不会因为「跌破年线」或「死叉」而清仓；震荡态会把 TV 压到 {vl.TV_LOW:.0%}，"
        "慢熊不再必然满仓，但仍不是价格方向门。",
        "",
        "## 仓位阶梯（TV(ER) / vol → 仓位）",
        "",
        "| vol20 | 目标仓位 | 说明 |",
        "|---:|---:|---|",
    ]
    _r0 = rows[0]
    for x in ladder(_r0["vol"], _r0["tv"]):
        note = "← 当前" if x["now"] else ""
        L.append(f"| {x['vol']:.1%} | {x['pos']:.0%} | {note} |")
    L += [
        "",
        f"> 读法（以 {_r0['name']} 当前 TV {_r0['tv']:.0%} 为例）：`vol20 ≤ {_r0['tv']:.0%}` → 满仓；"
        f"`vol20 = {_r0['tv'] / 0.5:.0%}` → 半仓；`vol20 = {_r0['tv'] / 0.25:.0%}` → 二五仓。"
        "**仓位是 vol 的倒数，不是涨跌方向的函数。**",
        "",
        "## 逐标的读数",
        "",
        "| 标的 | 执行代码 | 数据日 | 价格 | 信号源 | 信号代码 | 信号日 | 信号收盘 | 目标带 | 折合 pp |",
        "|---|---|---|---:|---|---|---|---:|---:|---:|",
    ]
    for r in rows:
        nm = f"**★ {r['name']}**" if r["top5"] else r["name"]
        src = "真实指数" if r["signal_src"] == "index" else "ETF收盘"
        L.append(f"| {nm} | `{r['exec']}` {r['exec_name']} | {r['nav_date']} | "
                 f"{r['nav']:.4f} | {src} | `{r['signal']}` | {r['sig_date']} | {r['close']:.3f} | "
                 f"{r['band']:g}pp | {r['state'] * r['band']:.2f} |")
    L += [
        "",
        f"## 最近 {RECENT} 次调仓（历史，非今日）",
        "",
        "| 日期 | 标的 | 动作 | 仓位变化 |",
        "|---|---|---|---|",
    ]
    allops = []
    for r in rows:
        for o in r["ops"]:
            allops.append((o["date"], r["name"], o["kind"], o["frm"], o["to"]))
    if allops:
        for d, nm, kind, frm, to in sorted(allops, reverse=True):
            L.append(f"| {d} | {nm} | {'上调' if kind == 'buy' else '下调'} | "
                     f"{frm:.0%} → {to:.0%}（{vl.level_name(to)}） |")
    else:
        L.append("| — | — | 无 | — |")
    L += [
        "",
        "## 提醒",
        "",
        f"- **没有涨跌方向保护，但有 ER 状态门**：震荡态 TV 压到 {vl.TV_LOW:.0%}，慢熊不再必然满仓；"
        "但 ER 只判趋势纯度，长熊仍是外推，**别把回测数字外推长熊**。",
        "- **它治急跌**：波动率短期爆表时仓位自动降下来 —— 不需要判断涨跌方向。",
        "- **换手不低**：默认 D 档已用 5 日时间死区压过一轮，但仍高于固定 TV；"
        "0.6% 摩擦口径拖累见回测对应档位，怕摩擦就调宽幅度死区、关掉 ER。",
        f"- **标定状态**：ETF {cov_etf}/{len(vl.rule.ETF_ORDER)} 只按 README §0.2、"
        f"第一/二类真实指数 {cov_idx}/{len(vl.rule.INDEX_ORDER)} 条按 `research/probe_tv_grid_first2/` "
        f"写入逐标的覆盖，其余 {len(vl.POOL) - len(vl.TV_BY_LEG)} 只沿用全局 {vl.TV:.0%}/{vl.TV_LOW:.0%}；"
        "覆盖档见 `vol_layer.TV_BY_LEG`，样本外有效性需自行判断。",
        "- 与主策略的关系：本变种只管**每只标的分析露多少**，不改变组合层仓位带。",
        "",
        "> 机械规则输出，**非投资建议**。",
    ]

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "strategy": vl.LABEL,
            "as_of": last_date,
            "rule": {"adaptive": vl.ADAPTIVE, "tv": vl.TV, "tv_low": vl.TV_LOW,
                     "tv_by_leg": {k: list(v) for k, v in (vl.TV_BY_LEG or {}).items()},
                     "er_n": vl.ER_N, "er_hi": vl.ER_HI, "er_lo": vl.ER_LO,
                     "vol_win": vl.VOL_WIN, "dead": vl.DEAD, "dead_days": vl.DEAD_DAYS,
                     "floor": vl.FLOOR, "trigger": vl.TRIGGER, "signal": "mixed",
                     "n_etf": len(vl.rule.ETF_ORDER), "n_index": len(vl.rule.INDEX_ORDER),
                     "trade_at": "T+1 收盘", "cost": vl.COST,
                     "cash_annual": vl.CASH_ANNUAL, "gate": None,
                     "bt_ref": "strategies/tech_indicators/v20_vol_layer/backtest/_v20_vol_layer_bt.md"},
            "summary": {"action": bool(act), "down": [r["leg"] for r in downs],
                        "up": [r["leg"] for r in ups],
                        "avg_state": avg_state, "avg_target": avg_target,
                        "top5": [{"rank": _i, "leg": _r["leg"], "name": _r["name"],
                                  "state": _r["state"], "target": _r["target"],
                                  "level": _r["level"], "action": _r["action"],
                                  "sharpe": _r["sharpe"], "sharpe_rank": _r["sharpe_rank"]}
                                 for _i, _r in enumerate(top5, 1)],
                        "top5_by_cat": [
                            {"cat": g["cat"], "title": g["title"], "n": g["n"],
                             "items": [{"rank": r["cat_rank"], "global_rank": r["rank"],
                                        "leg": r["leg"], "name": r["name"],
                                        "state": r["state"], "target": r["target"],
                                        "level": r["level"], "action": r["action"],
                                        "sharpe": r["sharpe"], "sharpe_rank": r["sharpe_rank"]}
                                       for r in g["items"]]}
                            for g in top_groups],
                        "refreshed": refreshed, "fail_index": list(fails)},
            "legs": [{k: v for k, v in r.items() if k != "ops"} for r in rows],
            "recent": [dict(date=d, leg=nm, kind=k, frm=a, to=b)
                       for d, nm, k, a, b in sorted(allops, reverse=True)],
        }, f, ensure_ascii=False, indent=1)

    print("报告:", OUT_MD)
    print("JSON:", OUT_JSON)
    print(f"信号日 {last_date} · 动作 {'有' if act else '无'} · 平均仓位 {avg_state:.0%} / 目标 {avg_target:.0%}")
    print("  总榜前五: " + "、".join(f"{r['name']} {r['state']:.0%}" for r in top5))
    for g in top_groups:
        print(f"  {g['title']} 前 {len(g['items'])}: "
              + "、".join(f"{r['name']} {r['state']:.0%}" for r in g["items"]))
    for r in rows:
        mark = "★" if r["top5"] else " "
        print(f"  {mark} #{r['rank']:2d} {r['name']:16s} 仓位 {r['state']:.0%} · vol20 {r['vol']:.2%} · "
              f"TV/vol {r['scale']:.2f} · 目标 {r['target']:.0%} · {r['action']} · {r['fresh']}")
    if fails:
        print("行情刷新失败:", fails)


if __name__ == "__main__":
    main()
