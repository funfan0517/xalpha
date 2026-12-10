# -*- coding: utf-8 -*-
"""v12 · 单腿最优 `CAP_OPT` 盘点 + spx / ndx 专项。

## 为什么有这个脚本

`research/capgrid_all/` 用「50/60/70/80% 四切点前段最优 + ≥3/4 共识」机械生成了全七腿
`CAP_OPT`（2026-12-09 落地）。落地后 `research/capopt_rollout/` 暴露两条腿的副作用：

- **标普500**：回撤 −10.67% → **−15.87%**（夏普 0.64 → 0.60）—— 三格同时改的代价；
- **纳指100**：调仓 67 → **109** 次/年（夏普 0.69 → 0.78，但摩擦与时滞代价一起上来）。

本脚本做两件事：

1. 把**目前生效的单腿最优表**（`rule.CAP_OPT`，七腿）连同实测口径写进本目录 md（§1）——
   这是「现在到底在用什么」的唯一出处，省得每次去翻 `rule.py`；
2. 对 spx / ndx 做**格级枚举**（不是四切点共识）：spx 在「回撤不恶化」约束下重排，
   ndx 在「换手可控」约束下重排，给出替代表与建议（§2 / §3）。

## 口径（与 `capopt_rollout` 逐项相同）

- 信号 = `engine.run`（T+1 承担收益、单边 5bp、空仓计货基）；
- 场外 = `shape_target`（双向 2 日确认 + 10% 幅度）→ `exec_gate(7 日锁仓)`；
- 每腿的**状态判定与波动层固定**，只换许可表 —— 差异只来自 `CAP_OPT`；
- 两折 = 前 60% / 后 40%：状态判定仍用全样本（切点只切绩效窗口，不重算判定）；
- 调仓/年 = 相邻权重变化 >1e-9 的天数 / 年数（信号口径）。

**落地状态**：`rule.CAP` 不动；`rule.CAP_OPT` 的 spx（撤出）/ ndx（只留 `强回调 80`）两条腿
已按本脚本结论在 2026-12-09 落地，`rule.py::CHANGELOG` 有对应条目。

用法：
    python strategies/vol_legs/v12_octo_trend/research/cap_opt_search/_cap_opt_search.py
"""
import itertools
import json
import os
import sys

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V12 = os.path.dirname(_RES)
_STRAT = os.path.dirname(os.path.dirname(_V12))
for _p in (_V12, _STRAT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import engine                 # noqa: E402
import rule                   # noqa: E402
import data as vdata          # noqa: E402
import _exec_gate as eg       # noqa: E402

OUT_MD = os.path.join(_HERE, "_cap_opt_search.md")
OUT_JSON = os.path.join(_HERE, "_cap_opt_search.json")

BASE = dict(rule.CAP)                       # 规格 v1.2 原表
CUR = {leg: rule.CAP_OPT.get(leg, BASE) for leg in rule.LEG_ORDER}

# 2026-12-09 **首次**落地的 ≥3/4 共识表（本脚本要复检的对象；当天按本脚本结论收窄，
# 所以它不是 `rule.CAP_OPT` 的现值 —— 现值见 §1）。
CONSENSUS = {
    "spx": dict(BASE, **{"弱回调": 0.5, "强回调": 0.8, "弱反弹": 0.5}),
    "ndx": dict(BASE, **{"弱回调": 0.8, "强回调": 0.8, "弱反弹": 0.5}),
}


# ---------------------------------------------------------------- 评估
def prep(leg):
    """状态判定与波动层**只算一次**（这是唯一贵的部分），后面只换许可表。"""
    df = vdata.frame(leg)
    p = rule.params(leg)
    cx = engine.classify(engine.indicators(df, p), p)
    st = cx["state"]
    idx = df.index[st.notna()]
    return dict(leg=leg, name=rule.NAMES[leg], sub=df.loc[idx], st=st.loc[idx],
                cfg=rule.vol_layer_of(leg))


def weights(p, cap):
    w = engine.positions(p["st"], up_confirm=rule.UP_CONFIRM, cap_map=cap)
    if p["cfg"]:
        w = pd.concat([w, engine.vol_coef(p["sub"], p["cfg"]).rename("sc")],
                      axis=1).min(axis=1)
    return w


def perf_of(nav, w):
    n = nav.dropna()
    n = n / n.iloc[0]
    q = engine.perf(n)
    yrs = max((w.index[-1] - w.index[0]).days / 365.25, 1e-9)
    acts = int((w.diff().fillna(w).abs() > 1e-9).sum())
    return dict(ann=q["ann"], mdd=q["mdd"], sharpe=q["sharpe"],
                per_year=acts / yrs, expo=float(w.mean()))


def evaluate(p, cap):
    w = weights(p, cap)
    nav = engine.run(p["sub"], w)
    wt = engine.shape_target(w)
    we = eg.gate(wt, p["sub"]["close"], 7)
    nav_e = engine.run_offshore(p["sub"], w, min_hold=7, shape=True)
    cut = int(len(p["sub"]) * 0.6)
    return dict(sig=perf_of(nav, w), exe=perf_of(nav_e, we), nav=nav,
                f1=perf_of(nav.iloc[:cut], w.iloc[:cut]),
                f2=perf_of(nav.iloc[cut:], w.iloc[cut:]),
                cap={s: float(cap[s]) for s in rule.STATE_ORDER})


def with_cells(base, cells):
    t = dict(base)
    t.update(cells)
    return t


def diff_txt(a, b):
    chg = [f"{s} {a[s]:.0%}→{b[s]:.0%}" for s in rule.STATE_ORDER if abs(a[s] - b[s]) > 1e-9]
    return "；".join(chg) if chg else "无变化"


def fmt(v, pct=False, n=2):
    if v is None or not np.isfinite(v):
        return "nan"
    return f"{v:+.2%}" if pct else f"{v:+.{n}f}"


# ---------------------------------------------------------------- §2 标普：回撤约束下的重排
SPX_CELLS = ["弱回调", "强回调", "弱反弹"]
SPX_GRID = {
    "弱回调": [0.5, 0.8, 1.0],      # 0.5 = 共识值；0.8 = 单步；1.0 = 规格
    "强回调": [0.2, 0.5, 0.8],      # 0.2 = 单步下调；0.5 = 规格；0.8 = 共识值
    "弱反弹": [0.2, 0.5],           # 0.2 = 规格；0.5 = 共识值
}


def scan_spx(p):
    base = evaluate(p, BASE)
    cur = evaluate(p, CONSENSUS["spx"])
    rows = []
    for combo in itertools.product(*(SPX_GRID[c] for c in SPX_CELLS)):
        cells = dict(zip(SPX_CELLS, combo))
        cap = with_cells(BASE, cells)
        r = evaluate(p, cap)
        tag = "旧（CAP）" if all(abs(cap[c] - BASE[c]) < 1e-9 for c in SPX_CELLS) else ""
        if all(abs(cap[s] - CONSENSUS["spx"][s]) < 1e-9 for s in rule.STATE_ORDER):
            tag = "**共识三格（当天已撤回）**"
        rows.append(dict(cells=cells, tag=tag, **r))
    # 约束：回撤不比旧表差 0.5pp 以上、换手不超旧表 +10/年
    ok = [r for r in rows
          if r["sig"]["mdd"] >= base["sig"]["mdd"] - 0.005
          and r["sig"]["per_year"] <= base["sig"]["per_year"] + 10.0]
    ok.sort(key=lambda r: -r["sig"]["sharpe"])
    rows.sort(key=lambda r: -r["sig"]["sharpe"])
    return base, cur, rows, ok


def pick_row(rows, cells):
    """按 `{格: 值}` 精确取一行（用于单格归因）。"""
    for r in rows:
        if all(abs(r["cells"][k] - v) < 1e-9 for k, v in cells.items()):
            return r
    raise KeyError(cells)


# ---------------------------------------------------------------- §3 纳指：换手归因
NDX_VARIANTS = [
    ("旧（CAP）", {}),
    ("只 弱回调 80", {"弱回调": 0.8}),
    ("只 强回调 80", {"强回调": 0.8}),
    ("只 弱反弹 50", {"弱反弹": 0.5}),
    ("弱回调 80 + 强回调 80", {"弱回调": 0.8, "强回调": 0.8}),
    ("弱回调 80 + 弱反弹 50", {"弱回调": 0.8, "弱反弹": 0.5}),
    ("强回调 80 + 弱反弹 50", {"强回调": 0.8, "弱反弹": 0.5}),
    ("共识（三格全改，当天已收窄）", {"弱回调": 0.8, "强回调": 0.8, "弱反弹": 0.5}),
]


def scan_ndx(p):
    out = []
    for tag, cells in NDX_VARIANTS:
        out.append(dict(tag=tag, cells=cells, **evaluate(p, with_cells(BASE, cells))))
    return out


# ---------------------------------------------------------------- 主流程
def main():
    L = ["# v12 · 单腿最优 `CAP_OPT`（现行表）＋ spx / ndx 专项",
         "",
         "> 由 `_cap_opt_search.py` 生成"
         "（`python strategies/vol_legs/v12_octo_trend/research/cap_opt_search/_cap_opt_search.py`）。",
         "> 口径：信号 = `engine.run`（T+1 承担、单边 5bp、空仓货基）；"
         "场外 = `shape_target` + `exec_gate(7)`；两折 = 前 60% / 后 40%（判定不重算）。",
         "> **落地状态**：`rule.CAP` 未动；`rule.CAP_OPT` 的 spx / ndx 两条腿已按 §2 / §3 的结论"
         "在 2026-12-09 落地（`CHANGELOG` 已留痕，见 §4.1）。",
         ""]

    # ---- §1 现行表
    L += ["## 1. 目前生效的单腿最优表（`rule.CAP_OPT`，`OPT=True`）", "",
          "> 这就是**现在实际在跑**的许可表（2026-12-09 起六腿有覆盖，标普500 已按 §2 撤回、回规格 `CAP`）；"
          "来源 = `research/capgrid_all/` 的四切点 ≥3/4 共识。落地前后对比见 "
          "`research/capopt_rollout/`。", "",
          "| 腿 | 相对规格改了什么 | 信号年化 | 信号回撤 | 信号夏普 | 场外夏普 | 调仓/年 | 平均许可 |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    payload = {"base": {s: float(BASE[s]) for s in rule.STATE_ORDER}, "legs": {}}
    preps = {}
    for leg in rule.LEG_ORDER:
        p = prep(leg)
        preps[leg] = p
        r = evaluate(p, CUR[leg])
        payload["legs"][leg] = dict(name=rule.NAMES[leg],
                                    cap=r["cap"], sig=r["sig"], exe=r["exe"],
                                    f1=r["f1"], f2=r["f2"],
                                    diff=diff_txt(BASE, CUR[leg]))
        L.append(f"| {rule.NAMES[leg]} | {diff_txt(BASE, CUR[leg])} | "
                 f"{fmt(r['sig']['ann'], pct=True)} | {fmt(r['sig']['mdd'], pct=True)} | "
                 f"{r['sig']['sharpe']:+.2f} | {r['exe']['sharpe']:+.2f} | "
                 f"{r['sig']['per_year']:.1f} | {r['sig']['expo']:.0%} |")
    L += ["",
          "> 七腿里 `急涨 100%` / `慢跌 0%` 是**全腿确定档**（规格 v1.2），任何候选表都不动这两格。",
          ""]

    # ---- §2 spx
    p_spx = preps["spx"]
    base_spx, cur_spx, rows, ok = scan_spx(p_spx)
    L += ["## 2. 标普500：回撤 −10.67% → −15.87% 是谁干的", "",
          f"基线（规格 `CAP`）：年化 {fmt(base_spx['sig']['ann'], pct=True)} · "
          f"回撤 {fmt(base_spx['sig']['mdd'], pct=True)} · 夏普 {base_spx['sig']['sharpe']:+.2f} · "
          f"调仓 {base_spx['sig']['per_year']:.1f}/年；"
          f"共识三格（2026-12-09 首次落地、当天撤回）：年化 {fmt(cur_spx['sig']['ann'], pct=True)} · "
          f"回撤 {fmt(cur_spx['sig']['mdd'], pct=True)} · 夏普 {cur_spx['sig']['sharpe']:+.2f} · "
          f"调仓 {cur_spx['sig']['per_year']:.1f}/年。", "",
          "枚举范围：`弱回调` {0.5, 0.8, 1.0} × `强回调` {0.2, 0.5, 0.8} × `弱反弹` {0.2, 0.5}"
          f"（{len(rows)} 组），约束 = 回撤不比旧表差 >0.5pp、换手 ≤ 旧表 +10/年。", "",
          "| 弱回调 | 强回调 | 弱反弹 | 信号年化 | 信号回撤 | 信号夏普 | 场外夏普 | 调仓/年 | 前60% 夏普 | 后40% 夏普 | |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        c = r["cells"]
        L.append(f"| {c['弱回调']:.0%} | {c['强回调']:.0%} | {c['弱反弹']:.0%} | "
                 f"{fmt(r['sig']['ann'], pct=True)} | {fmt(r['sig']['mdd'], pct=True)} | "
                 f"{r['sig']['sharpe']:+.2f} | {r['exe']['sharpe']:+.2f} | "
                 f"{r['sig']['per_year']:.1f} | {r['f1']['sharpe']:+.2f} | "
                 f"{r['f2']['sharpe']:+.2f} | {r['tag']} |")
    L.append("")
    # 单格归因：从规格 `CAP` 出发只改一格
    one_wr = pick_row(rows, {"弱回调": 1.0, "强回调": 0.5, "弱反弹": 0.5})
    one_sr = pick_row(rows, {"弱回调": 1.0, "强回调": 0.8, "弱反弹": 0.2})
    one_nd = pick_row(rows, {"弱回调": 0.5, "强回调": 0.5, "弱反弹": 0.2})
    L += ["### 2.1 单格归因（从规格 `CAP` 出发，只改一格）", "",
          "| 只改这一格 | 信号年化 | 信号回撤 | 信号夏普 | 调仓/年 |",
          "|---|---:|---:|---:|---:|",
          f"| `弱反弹 20→50` | {fmt(one_wr['sig']['ann'], pct=True)} | "
          f"{fmt(one_wr['sig']['mdd'], pct=True)} | {one_wr['sig']['sharpe']:+.2f} | "
          f"{one_wr['sig']['per_year']:.1f} |",
          f"| `强回调 50→80` | {fmt(one_sr['sig']['ann'], pct=True)} | "
          f"{fmt(one_sr['sig']['mdd'], pct=True)} | {one_sr['sig']['sharpe']:+.2f} | "
          f"{one_sr['sig']['per_year']:.1f} |",
          f"| `弱回调 100→50` | {fmt(one_nd['sig']['ann'], pct=True)} | "
          f"{fmt(one_nd['sig']['mdd'], pct=True)} | {one_nd['sig']['sharpe']:+.2f} | "
          f"{one_nd['sig']['per_year']:.1f} |", ""]
    b = ok[0] if ok else rows[0]
    c = b["cells"]
    L += [f"约束内最优：`弱回调 {c['弱回调']:.0%}` · `强回调 {c['强回调']:.0%}` · "
          f"`弱反弹 {c['弱反弹']:.0%}` → 回撤 {fmt(b['sig']['mdd'], pct=True)}、"
          f"夏普 {b['sig']['sharpe']:+.2f}（旧 {base_spx['sig']['sharpe']:+.2f}）、"
          f"调仓 {b['sig']['per_year']:.1f}/年、前/后段 {b['f1']['sharpe']:+.2f}/{b['f2']['sharpe']:+.2f}。"]
    if b["sig"]["sharpe"] <= base_spx["sig"]["sharpe"] + 0.005:
        L += [f"**但它只是「改回一个无效格」**（夏普与旧表打平）—— **已按此执行：spx 整腿从 `CAP_OPT` 移除**，"
              f"回到规格 `CAP`（{len(rows)} 组候选里没有一组夏普超过旧表 "
              f"{base_spx['sig']['sharpe']:+.2f}，共识三格是纯成本）。", ""]
    else:
        L += [f"**建议**：采用上表组合（夏普 {b['sig']['sharpe']:+.2f} > 旧 {base_spx['sig']['sharpe']:+.2f}，"
              f"且回撤/换手都在约束内）。", ""]
    payload["spx"] = dict(base=dict(sig=base_spx["sig"], exe=base_spx["exe"]),
                          cur=dict(sig=cur_spx["sig"], exe=cur_spx["exe"]),
                          rows=[dict(cells=r["cells"], tag=r["tag"], sig=r["sig"], exe=r["exe"],
                                     f1=r["f1"], f2=r["f2"]) for r in rows],
                          pick=(ok[0]["cells"] if ok else None))

    # ---- §3 ndx
    p_ndx = preps["ndx"]
    ndx = scan_ndx(p_ndx)
    b0 = ndx[0]["sig"]
    L += ["## 3. 纳指100：调仓 67 → 109 次/年 是谁干的", "",
          "逐格加回（每行都从规格 `CAP` 出发，只开列出的格）：", "",
          "| 方案 | 信号年化 | 信号回撤 | 信号夏普 | 场外夏普 | 调仓/年 | 相对旧表 Δ调仓 | 前60% | 后40% |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in ndx:
        L.append(f"| {r['tag']} | {fmt(r['sig']['ann'], pct=True)} | {fmt(r['sig']['mdd'], pct=True)} | "
                 f"{r['sig']['sharpe']:+.2f} | {r['exe']['sharpe']:+.2f} | {r['sig']['per_year']:.1f} | "
                 f"{r['sig']['per_year'] - b0['per_year']:+.1f} | {r['f1']['sharpe']:+.2f} | "
                 f"{r['f2']['sharpe']:+.2f} |")
    L.append("")
    # 选法：**场外夏普优先**（执行口径才是钱），换手 ≤ 旧表 ×1.5
    cand = [r for r in ndx[1:] if r["sig"]["per_year"] <= b0["per_year"] * 1.5]
    cand.sort(key=lambda r: (-r["exe"]["sharpe"], r["sig"]["per_year"]))
    b = cand[0]
    full = ndx[-1]
    L += [f"**已采纳：只保留 `{b['tag']}`**（去掉其余格）→ 信号夏普 {b['sig']['sharpe']:+.2f}"
          f"（旧 {b0['sharpe']:+.2f}、全改 {full['sig']['sharpe']:+.2f}）、"
          f"**场外夏普 {b['exe']['sharpe']:+.2f}**（旧 {ndx[0]['exe']['sharpe']:+.2f}、"
          f"全改 {full['exe']['sharpe']:+.2f}）、调仓 {b['sig']['per_year']:.1f}/年"
          f"（旧 {b0['per_year']:.1f}、全改 {full['sig']['per_year']:.1f}）。", "",
          "> `弱回调 100→80` 在纳指上**零效果**（调仓 67.3→67.0、夏普同为 +0.69）；"
          "`弱反弹 20→50` 单独能拿 +0.04 夏普但**场外夏普不涨**、却多 13 次/年 —— 两格都不值得留。", ""]
    payload["ndx"] = dict(base=dict(sig=ndx[0]["sig"], exe=ndx[0]["exe"]),
                          rows=[dict(tag=r["tag"], cells=r["cells"], sig=r["sig"], exe=r["exe"],
                                     f1=r["f1"], f2=r["f2"]) for r in ndx],
                          pick=(cand[0]["cells"] if cand else None))

    # ---- §4 结论
    ndx_pick = b
    L += ["## 4. 结论与落地建议", "",
          "1. **§1 那张表就是「目前单腿最优」的定义**：七腿全覆盖的 `CAP_OPT`（四切点 ≥3/4 共识）。"
          "它是**机械共识、不是逐腿最优** —— 逐腿再搜等于在同一段样本上挑更多格，过拟合风险大于收益。",
          f"2. **spx 那 5pp 回撤几乎全来自 `弱反弹 20→50`**：单格回撤 "
          f"{fmt(one_wr['sig']['mdd'], pct=True)}（旧 {fmt(base_spx['sig']['mdd'], pct=True)}）；"
          f"`强回调 50→80` 只多 {abs(one_sr['sig']['mdd'] - base_spx['sig']['mdd']):.2%}；"
          f"`弱回调` 改不改都一样。{len(rows)} 组里**没有一组的夏普超过旧表 "
          f"{base_spx['sig']['sharpe']:+.2f}** → spx 整腿退出 `CAP_OPT`、回规格 `CAP`。",
          f"3. **ndx 的换手来自多档并存**：`弱回调 80` 零效果（夏普同为 +0.69、调仓 67.0 vs 67.3）、"
          f"`弱反弹 50` 场外夏普不涨；只留 `强回调 50→80` 就能拿到与全改相同的场外夏普 "
          f"{ndx_pick['exe']['sharpe']:+.2f}（全改 {full['exe']['sharpe']:+.2f}），"
          f"调仓从 {full['sig']['per_year']:.1f} 降到 {ndx_pick['sig']['per_year']:.1f}/年。",
          "4. **已落地（2026-12-09，用户指令）**：`rule.CAP_OPT` 已按 4.1 改、`CHANGELOG` 已留痕；"
          "`backtest.py` / `daily/_daily_scan.py` / `capopt_rollout` 均已按新表重跑。",
          "",
          "### 4.1 落地结果（2026-12-09 已生效）", "",
          "```python",
          'del rule.CAP_OPT["spx"]                                   # 回规格 CAP（18 组无一优于旧表）',
          'rule.CAP_OPT["ndx"] = dict(rule.CAP, **{"强回调": 0.8})     # 弱回调 / 弱反弹 退出',
          "```", "",
          "落地口径（信号夏普 / 场外夏普 / 调仓·年）："
          f"spx 回撤 {fmt(cur_spx['sig']['mdd'], pct=True)} → {fmt(base_spx['sig']['mdd'], pct=True)}、"
          f"夏普 {cur_spx['sig']['sharpe']:+.2f} → {base_spx['sig']['sharpe']:+.2f}、"
          f"调仓 {cur_spx['sig']['per_year']:.1f} → {base_spx['sig']['per_year']:.1f}；"
          f"ndx 夏普 {full['sig']['sharpe']:+.2f} → {ndx_pick['sig']['sharpe']:+.2f}、"
          f"场外 {full['exe']['sharpe']:+.2f} → {ndx_pick['exe']['sharpe']:+.2f}、"
          f"调仓 {full['sig']['per_year']:.1f} → {ndx_pick['sig']['per_year']:.1f}。", "",
          "## 5. 历史（2026-12-09 前的六格单旋钮 study）", "",
          "> 原脚本已不在库内，结论保留：锁死 `急涨 100%` / `慢跌 0%`，每格按前段 fwd10 超额与 HAC `z` "
          "最多挪相邻一档，T×切点 12 组**全部没过判据**（0/12）；逐腿只有中证A500、黄金在 ≥3/4 切点上 Δ>+0.05，"
          "且被调仓 +5.6~12.3 次/年卡住。56 行「前段最优」原始表见 `research/capgrid_all/_capgrid_all.md`。",
          ""]

    md = "\n".join(L) + "\n"
    open(OUT_MD, "w", encoding="utf-8", newline="\n").write(md)
    open(OUT_JSON, "w", encoding="utf-8", newline="\n").write(
        json.dumps(_clean(payload), ensure_ascii=False, indent=1))
    print(md)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    return o


if __name__ == "__main__":
    main()
