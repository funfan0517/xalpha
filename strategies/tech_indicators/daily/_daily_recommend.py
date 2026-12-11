# -*- coding: utf-8 -*-
"""技术指标策略 · 每日操作汇总（11 策略 · 只列各策略的「有效标的 ★」）。

2026-12-11 用户指令：每日操作改为 V2/V3/V4/V5/V6/V7/V11/V13/V15/V17/V22
的每日操作汇总，**只显示各策略有效标的即可（带星号）**。

「有效标的 ★」口径（参考 v22）：该标的在该策略的**全历史**回测里
「策略年化 − 买入持有年化 > 0」。Δ年化一并显示，星号只代表历史优势，不是今日信号。

策略来源：
- V2~V7：各自 `v*/backtest.py` 的 build_variant / sig_regime；V7 按风格路由；
- V11/V13/V15：基线 MA / MACD / BOLL（规则本体在 v11~v15 的 rule.py，由根引擎分发）；
- V17：八态趋势仓位分档，读 `v17_octo_trend/daily/_v17_octo_daily.json`；
  「加仓→买入 / 减仓→卖出」，年化差取 `v17_octo_bt.jsonl` 的 ann−bh_ann；
- V22：BOLL+RSI 超跌回归，读 `v22_boll_rsi_reversion/daily/_v22_daily.json`
  的 action / edge_ann。

执行口径统一：T 日收盘出信号 → T+1 日收盘成交；单边 5bp、空仓货基 1.40%。
机械规则输出，非投资建议。

产物：strategies/tech_indicators/daily/_daily_recommend.md。
"""
import importlib.util
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)                    # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_PARENT))   # 仓库根


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


base = _load(os.path.join(_PARENT, "backtest.py"), "ti_base")
V2 = _load(os.path.join(_PARENT, "v2_macd_kdj", "backtest.py"), "ti_v2")
V3 = _load(os.path.join(_PARENT, "v3_macd_boll", "backtest.py"), "ti_v3")
V4 = _load(os.path.join(_PARENT, "v4_boll_kdj_macd", "backtest.py"), "ti_v4")
V5 = _load(os.path.join(_PARENT, "v5_regime_switch", "backtest.py"), "ti_v5")
V6 = _load(os.path.join(_PARENT, "v6_score_wf", "backtest.py"), "ti_v6")

sys.path.insert(0, os.path.join(_ROOT, "data"))
import _refresh_data  # noqa: E402

DATA = base.DATA
OUT = os.path.join(_HERE, "_daily_recommend.md")

# 看板策略列顺序 = 这里的顺序；改这里要同步 pipeline/strategies.json::daily.strategies
STRATS = ["V2", "V3", "V4", "V5", "V6", "V7", "V11", "V13", "V15", "V17", "V22"]
HEAD = STRATS
STATE_STRATS = ("V17", "V22")
V17_FILE = os.path.join(_PARENT, "v17_octo_trend", "daily", "_v17_octo_daily.json")
V17_BT = os.path.join(_PARENT, "v17_octo_trend", "backtest", "_v17_octo_bt.jsonl")
V22_FILE = os.path.join(_PARENT, "v22_boll_rsi_reversion", "daily", "_v22_daily.json")

# 每个策略自己的 daily/ 目录（2026-12-11 用户要求「其他没有的也创建一下」）；
# v17/v22 已有各自的每日脚本与产物，不在这里覆盖。
STRAT_DIR = {
    "V2": "v2_macd_kdj", "V3": "v3_macd_boll", "V4": "v4_boll_kdj_macd",
    "V5": "v5_regime_switch", "V6": "v6_score_wf", "V7": "v7_style_route",
    "V11": "v11_ma", "V13": "v13_macd", "V15": "v15_boll",
}
# 盘中预演把整族汇总写进临时树，但不能顺手覆盖正式树的逐策略产物 —— 预演里关掉。
WRITE_PER_STRATEGY = True

BH = "买入持有"
V3_LB = "v3 MACD+BOLL"
ROUTE = {"避险": BH, "防御": "BOLL", "中枢": "MACD", "进攻": V3_LB, "其他": "MACD"}
V6_E, V6_X = V6.DEFAULT_PARAM

STRAT_NAME = {
    "V2": "变种2 MACD+KDJ", "V3": "变种3 MACD+BOLL", "V4": "变种4 BOLL+KDJ+MACD",
    "V5": "变种5 Regime切换", "V6": f"变种6 打分制(≥{V6_E}/≤{V6_X}) ⚠",
    "V7": "变种7 风格路由", "V11": "基线 MA（金叉/死叉 + MA60）",
    "V13": "基线 MACD（金叉/死叉）", "V15": "基线 BOLL（均值回归）",
    "V17": "变种17 八态趋势（仓位分档）", "V22": "变种22 BOLL+RSI 超跌回归",
}
RULE_DESC = {
    "V2": "MACD 与 KDJ 同时看多买入，任意死叉卖出",
    "V3": "DIF>0 且 DIF>DEA 且 布林开口放大 且 收盘上穿上轨买入 · "
          "MACD 死叉 或 收盘下穿布林中轨卖出",
    "V4": "BOLL / KDJ / MACD 三票共振买入，任一转空卖出",
    "V5": "按波动状态在趋势/均值回归间切换",
    "V6": f"4 项看多票数（价>MA20且>MA60 · DIF>DEA且DIF>0 · K>D · 放量上涨）求和，"
          f"票数≥{V6_E} 买入、≤{V6_X} 卖出",
    "V7": "按风格路由：避险→买入持有 · 防御→BOLL · 中枢/其他→MACD · 进攻→V3",
    "V11": "收盘上穿 MA20 且价>MA60 买入 · 下穿 MA20 卖出",
    "V13": "DIF 上穿 DEA 买入 · 死叉卖出",
    "V15": "价格触及/跌破布林下轨买入 · 回归中轨卖出",
    "V17": "八态 → 目标仓位比例；加仓/减仓按 pos 变化，盘中量能不全时不重算",
    "V22": "BOLL20/2 且 %b<0.1 且 RSI20<30 买入 · %b>0.9 或 RSI20>70 卖出",
}
EDGE_SRC = {k: "当日行情现算（backtest.py 统一口径）" for k in STRATS}
EDGE_SRC["V17"] = "v17_octo_bt.jsonl（ann−bh_ann）"
EDGE_SRC["V22"] = "_v22_daily.json（edge_ann，首笔成交起算）"

_ALLOWED = ("买入", "卖出", "持有", "空仓", "观察", "否决")
_ACT_MAP = {"加仓": "买入", "减仓": "卖出"}


def load_meta():
    """代码 -> (场内名称, 风格)，源自 data/_universe.md（风格取末列）。"""
    m = {}
    for line in open(os.path.join(DATA, "_universe.md"), encoding="utf-8"):
        if not line.startswith("|"):
            continue
        f = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(f) >= 6 and len(f[4]) == 6 and f[4].isdigit():
            m[f[4]] = (f[5] or f[4], f[-1] or "其他")
    return m


def aligned(code, ind, lk):
    di = {d: i for i, d in enumerate(lk[code]["dates"])}
    ii = {d: i for i, d in enumerate(ind[code]["dates"])}
    common = [d for d in ind[code]["dates"] if d in di]
    close = base._arr([lk[code]["close"][di[d]] for d in common])
    r = {col: [vals[ii[d]] for d in common] for col, vals in ind[code].items() if col != "dates"}
    return common, close, r


def sig_bh(close, _r):
    return np.ones(len(close), dtype=int)


def build_all(close, r, style):
    """V2~V7 / V11 / V13 / V15 的信号序列 + V7 实际路由。"""
    bs = base.build_signals(close, r)
    sigs = {
        "V2": V2.build_variant(close, r), "V3": V3.build_variant(close, r),
        "V4": V4.build_variant(close, r), "V5": V5.sig_regime(close, r),
        "V6": V6.build_score(close, r),
        "V11": bs["MA"], "V13": bs["MACD"], "V15": bs["BOLL"],
    }
    route = ROUTE.get(style, "MACD")
    if route == BH:
        sigs["V7"] = sig_bh(close, r)
    elif route == V3_LB:
        sigs["V7"] = sigs["V3"]
    else:
        sigs["V7"] = bs[route]
    return sigs, route


def act(sig):
    cur, prev = int(sig[-1]), int(sig[-2])
    if cur == 1 and prev == 0:
        return "买入"
    if cur == 0 and prev == 1:
        return "卖出"
    return "持有" if cur == 1 else "空仓"


def freshness(code, date, maxdate, fails):
    if code in fails:
        return "❌刷新失败"
    return "✅最新" if date == maxdate else f"⚠️陈旧 {date}"


def _json(path):
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def load_state():
    """V17 / V22 当日动作 + 年化差 + 数据日（均只读各自产物，不重算）。"""
    out = {k: {"act": {}, "edge": {}, "asof": None} for k in STATE_STRATS}

    d17 = _json(V17_FILE) or {}
    for x in d17.get("legs") or []:
        code = str(x.get("code") or "")
        a = _ACT_MAP.get(str(x.get("action")), str(x.get("action") or "空仓"))
        if code:
            out["V17"]["act"][code] = a if a in _ALLOWED else "空仓"
    out["V17"]["asof"] = d17.get("as_of")

    for line in (open(V17_BT, encoding="utf-8") if os.path.exists(V17_BT) else []):
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        if r.get("scope") != "执行":
            continue
        code = str(r.get("code") or r.get("leg") or "")
        try:
            a, b = float(r["ann"]), float(r["bh_ann"])
        except (KeyError, TypeError, ValueError):
            continue
        if code and np.isfinite(a) and np.isfinite(b):
            out["V17"]["edge"][code] = a - b

    d22 = _json(V22_FILE) or {}
    for x in d22.get("legs") or []:
        code = str(x.get("code") or "")
        a = _ACT_MAP.get(str(x.get("action")), str(x.get("action") or "空仓"))
        if code:
            out["V22"]["act"][code] = a if a in _ALLOWED else "空仓"
            try:
                e = float(x.get("edge_ann"))
                if np.isfinite(e):
                    out["V22"]["edge"][code] = e
            except (TypeError, ValueError):
                pass
    out["V22"]["asof"] = d22.get("as_of")
    return out


def mk_table(items):
    """看板解析器读前 6 列 + 11 个策略列；★ 列放最后，不参与动作解析。"""
    out = ["| 代码 | 名称 | 收盘 | 数据 | 风格 | V7 路由 | " + " | ".join(HEAD)
           + " | ★跑赢躺平(Δ年化) |",
           "|---|---|---|---|---|---|" + "---|" * (len(STRATS) + 1)]
    for x in sorted(items, key=lambda z: z["code"]):
        # 非 ★ 策略在这只标的上不出动作（否则看板会把「★并集行上的全部动作」
        # 当成有效标的动作统计，和「动作汇总」对不上）
        acts = " | ".join(x["a"][k] if (x["edge"].get(k) is not None and x["edge"][k] > 0)
                          else "—" for k in STRATS)
        marks = [f"{k}★{x['edge'][k] * 100:+.1f}pp" for k in STRATS
                 if x["edge"].get(k) is not None and x["edge"][k] > 0]
        out.append(f"| {x['code']} | {x['name']} | {x['close']:.3f} | {x['fresh']} | "
                   f"{x['style']} | {x['route']} | {acts} | "
                   f"{'、'.join(marks) if marks else '—'} |")
    return out


def _write_per_strategy(rows, asof):
    """把每个策略的 ★ 有效标的拆到它自己的 daily/ 目录（家族汇总仍是权威源）。"""
    for k, d in STRAT_DIR.items():
        sub = sorted([x for x in rows if x["edge"].get(k) is not None and x["edge"][k] > 0],
                     key=lambda z: -z["edge"][k])
        out_dir = os.path.join(_PARENT, d, "daily")
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, f"_{d}_daily.md")
        lines = [
            f"# {STRAT_NAME[k]} · 每日操作（{asof}）", "",
            f"> 由 `strategies/tech_indicators/daily/_daily_recommend.py` 生成；"
            f"只列 ★ 有效标的（全历史策略年化 > 买入持有年化，附 Δpp）。",
            f"> 家族 11 策略汇总：`strategies/tech_indicators/daily/_daily_recommend.md`。"
            "T 日收盘出信号 → T+1 收盘成交；机械规则，非投资建议。", "",
            f"**★ 有效标的 {len(sub)} 只**", "",
            "| 动作 | 代码 | 名称 | Δ年化 | 收盘 | 数据 |",
            "|---|---|---|---:|---:|---|",
        ]
        for v in ("买入", "卖出", "持有", "空仓", "观察", "否决"):
            for x in sub:
                if x["a"][k] == v:
                    lines.append(f"| {v} | {x['code']} | {x['name']} | "
                                 f"{x['edge'][k] * 100:+.1f}pp | {x['close']:.3f} | {x['fresh']} |")
        lines += ["", "> ★ 是历史优势，不是今日买卖信号；非 ★ 标的不在本清单。", ""]
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def main():
    latest, fails = _refresh_data.ensure_fresh()
    maxdate = max(latest.values())
    ind, lk = base.load()
    meta = load_meta()
    state = load_state()
    rows = []
    for code in ind:
        if code not in lk:
            continue
        dates, close, r = aligned(code, ind, lk)
        name, style = meta.get(code, (code, "其他"))
        sigs, route = build_all(close, r, style)
        a = {k: act(v) for k, v in sigs.items()}
        bh_m, _ = base.backtest_bh(close, dates, code)
        edge = {k: base.backtest(close, sig, dates, code)[0]["ann"] - bh_m["ann"]
                for k, sig in sigs.items()}
        for k in STATE_STRATS:
            a[k] = state[k]["act"].get(code, "—")
            edge[k] = state[k]["edge"].get(code)
        rows.append(dict(code=code, name=name, date=dates[-1], close=close[-1],
                         style=style, route=route, a=a, edge=edge,
                         fresh=freshness(code, dates[-1], maxdate, fails)))

    stale = [x for x in rows if x["fresh"].startswith(("⚠️", "❌"))]
    eff = [x for x in rows if any(x["edge"].get(k) is not None and x["edge"][k] > 0
                                  for k in STRATS)]
    buys = [x for x in eff if any(x["a"][k] == "买入" for k in STRATS)]
    sells = [x for x in eff if any(x["a"][k] == "卖出" for k in STRATS)]
    n_s = len(STRATS)

    L = [
        f"# 技术指标策略 · 每日操作汇总（{n_s} 策略 · 仅列有效标的 ★）",
        f"> 已先刷新行情 · **全池最新交易日：{maxdate}** · 共 {len(rows)} 只"
        f"（最新 {len(rows) - len(stale)} / ⚠️陈旧 "
        f"{sum(1 for x in stale if x['fresh'].startswith('⚠️'))} / ❌失败 {len(fails)}）。",
        f"> V17 数据日 {state['V17']['asof'] or '—'} · V22 数据日 {state['V22']['asof'] or '—'}"
        "（两者是状态机型，只读各自产物；盘中不重算）。",
        "> ★ 有效标的 = 该策略全历史「策略年化 > 买入持有年化」，Δ 为百分点；"
        "★ 是历史优势，不是今日信号。机械规则输出，**非投资建议**。", "",
        "## 策略口径", "",
        "| 策略 | 规则 | 年化差来源 |", "|---|---|---|",
    ]
    for k in STRATS:
        L.append(f"| **{k}** {STRAT_NAME[k]} | {RULE_DESC[k]} | {EDGE_SRC[k]} |")

    L += ["", "## 动作汇总（只统计 ★ 有效标的）", "",
          "| 策略 | 买入 | 卖出 | 持有 | 空仓 | ★有效 |", "|---|---:|---:|---:|---:|---:|"]
    for k in STRATS:
        sub = [x for x in rows if x["edge"].get(k) is not None and x["edge"][k] > 0]
        vals = [sum(1 for x in sub if x["a"][k] == v) for v in ("买入", "卖出", "持有", "空仓")]
        L.append(f"| {k} | " + " | ".join(str(v) for v in vals) + f" | {len(sub)} |")

    L += ["", f"## 各策略有效标的（★ {n_s} 策略）", ""]
    for k in STRATS:
        sub = sorted([x for x in rows if x["edge"].get(k) is not None and x["edge"][k] > 0],
                     key=lambda z: -z["edge"][k])
        parts = []
        for v in ("买入", "卖出", "持有", "空仓", "观察", "否决"):
            g = [x for x in sub if x["a"][k] == v]
            if g:
                parts.append(f"{v}：" + "、".join(
                    f"{x['code']} {x['name']} {x['edge'][k] * 100:+.1f}pp" for x in g))
        L.append(f"- **{k}（★ {len(sub)}/{len(rows)}）**：" + ("；".join(parts) or "（无）"))

    L += ["", "## 今日买入（★ 有效标的）", ""] + (mk_table(buys) if buys else ["（无）"])
    L += ["", "## 今日卖出（★ 有效标的）", ""] + (mk_table(sells) if sells else ["（无）"])
    L += ["", "## 全标的明细（★ 并集，看板数据源）", ""] + (mk_table(eff) if eff else ["（无）"])
    L += ["", "> 执行口径：T 日收盘出信号、T+1 日收盘成交；基线 5bp + 空仓货基 1.40%。"
          "V6 不宜当独立 alpha；V17 仓位分档与其余 0/1 策略口径不同，横向只读动作不比收益。", ""]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    if WRITE_PER_STRATEGY:
        _write_per_strategy(rows, maxdate)
    print("汇总:", OUT)
    print("最新交易日:", maxdate, "| ★并集", len(eff), "| 陈旧", len(stale), "| 失败", len(fails))
    for k in STRATS:
        sub = [x for x in rows if x["edge"].get(k) is not None and x["edge"][k] > 0]
        print(f"{k} ★{len(sub)} 买入:", [x["code"] for x in sub if x["a"][k] == "买入"],
              "卖出:", [x["code"] for x in sub if x["a"][k] == "卖出"])


if __name__ == "__main__":
    main()
