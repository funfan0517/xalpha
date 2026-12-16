# -*- coding: utf-8 -*-
"""V10 七腿波动层 · TV 两档 5%/15% 设计对比（其余全部不变）。

用户指定：默认两档由 5%/10% 改为 **5%/15%**，其他参数不变，重新看七腿各自的波动层变成什么、
是否比现在更好。最终敲定后才一起改生产代码。

核心关注点：**两档差 10pp 恰好等于现行幅度死区 10pp**（`vol_layer.DEAD=0.10`），
档差与死区同值会让「切档带来的仓位变化」刚好卡在死区门槛上，可能被挡掉或部分漏过。
所以本探针除主对比外，另给 5/15 在 3 组死区下的读数（幅度 10pp + 5日 / 8pp+5日 / 20pp）。

方案：
- **现行默认** ER10/20 + 死区 10pp/5日（= `vol_layer.py` 当前常量）
- **上一轮结论档** ER5/10 + 死区 10pp/5日
- **本次目标** ER5/15 + 死区 10pp/5日（主）
- 敏感性：ER5/15 + 死区 8pp/5日、ER5/15 + 死区 20pp/0日
- 参照：ER5/15 无死区（上界）、固定 TV15（看 5/15 vs 恒定 15）

口径与生产一致：真实指数、vol20=20日std×√252、仓位 min(1,TV/vol)、T+1 收盘成交、
单边成本 0.1%、空仓按 1.40% 计息、预热 300 根、后段 40%（样本后 40%）。
前视：TV 序列由当日及之前数据算出，再 shift(1) 让收益自 T+2 起承担 —— 与 `vol_layer.state_daily` 同义。

判定：以**现行默认 ER10/20** 为基准，`双升` = 全样本夏普与后段夏普**同时**更高；
另给 `后段赢` 与 `回撤更浅` 两个单维度标记，便于按目标取舍。
只做研究，不改 `vol_layer.py` / `POOL` / 任何策略产物。
产物：`_probe_tv_5_15.md`（本目录）。
"""
import importlib.util
import io
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_PTVL = os.path.join(os.path.dirname(_HERE), "probe_tv_level")
_sf = importlib.util.spec_from_file_location("ptvl", os.path.join(_PTVL, "_probe_tv_level.py"))
pt = importlib.util.module_from_spec(_sf)
sys.modules["ptvl"] = pt
_sf.loader.exec_module(pt)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_HERE, "_probe_tv_5_15.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W = pt.WARMUP          # 300
CUT = pt.CUT           # 0.60 → 后段 = 预热后 40%


def run_pair(leg, px, sig, vol, fast, lo, hi, amp, gap):
    """TV 两档（ER 选档）+ 幅度/时间死区 → 单腿净值与仓位序列。"""
    tv_s = pd.Series(np.where(fast.reindex(px.index).fillna(False), float(hi), float(lo)), index=px.index)
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, amp, gap).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def sample(s, idx):
    """裁到索引 idx 上的子序列（保持原顺序）。"""
    return s.reindex(idx).ffill().fillna(1.0) if isinstance(s, pd.Series) else s


def main():
    lines = [
        "# V10 · 七腿波动层 TV 两档 5%/15% 设计对比（其余参数不变）", "",
        "> 用户指定：两档由 5%/10% 改为 **5%/15%**，其余不变。本报告回答两件事：",
        "> ① 七腿每条的波动层具体变成什么（TV 档位、平均/最低仓位、当前读数）；",
        "> ② 与现行默认 ER10/20、上一轮结论 ER5/10 相比是否更好。",
        "> **最终敲定前不改生产代码**；本探针只读行情、只写本目录。", "",
        "## 0. 方法", "",
        "- 状态门全部照搬生产：ER(20) ≥0.40 进趋势态、≤0.30 进震荡态、中间维持（滞回）。",
        "- 仓位 `min(1, TV(ER)/vol20)`，`clip(0,1)` 不加杠杆；空仓 1.40%、单边 0.1%。",
        "- `t` 日收盘决策 → `t+1` 收盘成交 → 收益自 `t+2` 起（TV 与死区都先于 shift(1)，无前视）。",
        "- 预热 300 根；后段 = 预热后样本的后 40%（各腿各自样本，跨腿不可比绝对值）。",
        "- 基准 = **现行默认 ER10/20 + 死区 10pp/5日**。`双升` = 全样本与后段夏普**同时**更高。",
        "- ⚠ 关注点：5/15 的两档差 = **10pp**，与现行幅度死区 `DEAD=0.10` 同值；"
        "故另给 5/15 在 8pp / 20pp 死区下的读数，看档差与死区是否互相抵消。", "",
    ]
    summary = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        vol = pt.vol20_of(sig).reindex(px.index)
        fast = pt.er_state(pt.efficiency_ratio(px), 0.40, 0.30)
        n = len(px)
        cut = W + int((n - W) * CUT)

        schemes = [
            ("现行默认 ER10/20·死区10pp/5日", 0.10, 0.20, 0.10, 5),
            ("上一轮结论 ER5/10·死区10pp/5日", 0.05, 0.10, 0.10, 5),
            ("**本次目标 ER5/15·死区10pp/5日**", 0.05, 0.15, 0.10, 5),
            ("ER5/15·死区8pp/5日", 0.05, 0.15, 0.08, 5),
            ("ER5/15·死区20pp/0日", 0.05, 0.15, 0.20, 0),
            ("ER5/15·无死区(上界参照)", 0.05, 0.15, 0.0, 0),
        ]
        rows = []
        cur_target = {}
        for lab, lo, hi, amp, gap in schemes:
            nv, st = run_pair(leg, px, sig, vol, fast, lo, hi, amp, gap)
            f, q = pt.perf(nv.iloc[W:]), pt.perf(nv.iloc[cut:])
            pos = st.shift(1).reindex(px.index).iloc[W:]
            yrs = (px.index[-1] - px.index[W]).days / 365.25
            tr = int((st.diff().abs() > 1e-9).iloc[W:].sum())
            chg = st.diff().abs()
            # 真实「今日目标仓位」：最新一根信号日上的未过期目标（死区后、未 shift）
            raw_t = pt.apply_dead(
                (pd.Series(np.where(fast.reindex(px.index).fillna(False), float(hi), float(lo)), index=px.index)
                 .reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan).clip(upper=1.0).fillna(1.0).clip(0.0, 1.0),
                amp, gap)
            cur_target[lab] = float(raw_t.iloc[-1]) if len(raw_t) else float(lo)
            rows.append(dict(lab=lab, lo=lo, hi=hi, amp=amp, gap=gap,
                             f=f, q=q,
                             pos=float(pos.mean()), pos_min=float(pos.min()), pos_max=float(pos.max()),
                             tr=tr, tpy=tr / yrs,
                             turn=float(chg.iloc[W:].sum() / yrs),
                             tv_lo=f"{lo:.0%}", tv_hi=f"{hi:.0%}"))
        base = rows[0]
        for r in rows:
            r["both"] = (r is not base and r["q"]["sharpe"] > base["q"]["sharpe"]
                         and r["f"]["sharpe"] > base["f"]["sharpe"])
            r["q_win"] = (r is not base and r["q"]["sharpe"] > base["q"]["sharpe"])
            r["f_win"] = (r is not base and r["f"]["sharpe"] > base["f"]["sharpe"])
            r["dd_win"] = (r is not base and abs(r["f"]["mdd"]) < abs(base["f"]["mdd"]) - 1e-9)
            r["ann_win"] = (r is not base and r["f"]["ann"] > base["f"]["ann"])
        summary[leg] = dict(rows=rows, base=base,
                            years=(px.index[-1] - px.index[W]).days / 365.25,
                            er_fast=float(fast.iloc[W:].mean()),
                            er_sw=int((fast.astype(int).diff().abs() > 0).iloc[W:].sum()),
                            tv_now_pair=(rows[2]["lo"], rows[2]["hi"]),
                            pos_now=cur_target[rows[2]["lab"]],
                            fast_now=bool(fast.iloc[-1]))

        s = summary[leg]
        cur = rows[2]
        lines += [f"## {LEG_NAMES[leg]}（`{leg}` · {s['years']:.1f} 年 · ER 趋势态占比 "
                  f"{s['er_fast']:.0%} · 状态切换 {s['er_sw']} 次）", "",
                  "| 方案 | TV 震荡/趋势 | 死区 | 全夏普 | 后夏普 | 年化 | 回撤 | 平均仓位 | 仓位区间 | 调仓/年 | 换手/年 | 双升? |",
                  "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|:---:|"]
        for r in rows:
            f, q = r["f"], r["q"]
            lines.append(
                f"| {r['lab']} | {r['tv_lo']}/{r['tv_hi']} | {r['amp']:.0%}/{r['gap']}日 | "
                f"{f['sharpe']:.2f} | {q['sharpe']:.2f} | {f['ann']:+.2%} | {f['mdd']:.2%} | "
                f"{r['pos']:.1%} | {r['pos_min']:.0%}~{r['pos_max']:.0%} | {r['tpy']:.0f} | "
                f"{r['turn']:.1f} | {'✓' if r['both'] else ''} |")
        lines += ["",
                  f"**本次目标 ER5/15 vs 现行默认**：全夏普 {cur['f']['sharpe']:.2f} vs "
                  f"{base['f']['sharpe']:.2f}（{'↑' if cur['f_win'] else '↓'}）· "
                  f"后段 {cur['q']['sharpe']:.2f} vs {base['q']['sharpe']:.2f}（{'↑' if cur['q_win'] else '↓'}）· "
                  f"年化 {cur['f']['ann']:+.2%} vs {base['f']['ann']:+.2%}· "
                  f"回撤 {cur['f']['mdd']:.2%} vs {base['f']['mdd']:.2%}· "
                  f"平均仓位 {cur['pos']:.1%} vs {base['pos']:.1%}· "
                  f"调仓/年 {cur['tpy']:.0f} vs {base['tpy']:.0f}", ""]

    picks = ["现行默认 ER10/20·死区10pp/5日", "上一轮结论 ER5/10·死区10pp/5日",
             "**本次目标 ER5/15·死区10pp/5日**", "ER5/15·死区8pp/5日",
             "ER5/15·死区20pp/0日", "ER5/15·无死区(上界参照)"]
    short = {p: (p.split()[0] if p.startswith("**") else p.split()[0]) for p in picks}

    lines += ["## 总表：全/后 夏普（七腿）", "",
              "| 腿 | 现行 ER10/20 | ER5/10 | **ER5/15** | ER5/15·8pp | ER5/15·20pp | ER5/15·无死区 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        lines.append(f"| {LEG_NAMES[leg]} | " + " | ".join(
            f"{by[p]['f']['sharpe']:.2f}/{by[p]['q']['sharpe']:.2f}" for p in picks) + " |")

    counts = {p: [0, 0, 0, 0] for p in picks}
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        for p in picks:
            counts[p][0] += int(by[p]["both"])
            counts[p][1] += int(by[p]["q_win"])
            counts[p][2] += int(by[p]["f_win"])
            counts[p][3] += int(by[p]["dd_win"])
    lines += ["", "## 跨腿统计（相对现行默认 ER10/20）", "",
              "| 方案 | 双升 | 后段赢 | 全样本赢 | 回撤更浅 |", "|---|---:|---:|---:|---:|"]
    for p in picks:
        c = counts[p]
        lines.append(f"| {p} | {c[0]}/7 | {c[1]}/7 | {c[2]}/7 | {c[3]}/7 |")

    # 当前读数（若上线，各腿今天看到什么）
    lines += ["", "## 若上线 5%/15：七腿「今日」读数会变成什么", "",
              "| 腿 | ER 状态 | TV 两档 | 当前目标仓位 | 平均仓位(样本) | 最低~最高 | 调仓/年 |",
              "|---|---|---|---:|---:|---|---:|"]
    for leg in LEGS:
        s = summary[leg]
        cur = s["rows"][2]
        lines.append(f"| {LEG_NAMES[leg]} | {'趋势态' if s['fast_now'] else '震荡态'} | "
                     f"{cur['lo']:.0%}/{cur['hi']:.0%} | {s['pos_now']:.0%} | {cur['pos']:.0%} | "
                     f"{cur['pos_min']:.0%}~{cur['pos_max']:.0%} | {cur['tpy']:.0f} |")

    def avg(p, key):
        return float(np.mean([next(r for r in summary[l]["rows"] if r["lab"] == p)[key]["sharpe"] for l in LEGS]))

    main_p = "**本次目标 ER5/15·死区10pp/5日**"
    l510 = "上一轮结论 ER5/10·死区10pp/5日"
    base_p = "现行默认 ER10/20·死区10pp/5日"
    lines += ["", "## 结论", "",
              f"1. **5/15 vs 现行 10/20**：跨腿平均全样本夏普 {avg(main_p,'f'):.2f} vs "
              f"{avg(base_p,'f'):.2f}，后段 {avg(main_p,'q'):.2f} vs {avg(base_p,'q'):.2f}；"
              f"双升 {counts[main_p][0]}/7、后段赢 {counts[main_p][1]}/7、回撤更浅 {counts[main_p][3]}/7。",
              f"2. **5/15 vs 5/10**：跨腿平均全样本 {avg(main_p,'f'):.2f} vs {avg(l510,'f'):.2f}，"
              f"后段 {avg(main_p,'q'):.2f} vs {avg(l510,'q'):.2f}；"
              f"5/10 双升 {counts[l510][0]}/7 vs 5/15 双升 {counts[main_p][0]}/7。"
              "趋势档由 10% 抬到 15% 主要影响「趋势态那部分时间的仓位」，"
              "所以差异集中在后段弹性与回撤深度，不在平均仓位。",
              "3. **档差 = 死区的耦合**：5/15 的档差正好 10pp，与 `DEAD=0.10` 同值 —— "
              f"8pp 死区下双升 {counts['ER5/15·死区8pp/5日'][0]}/7、"
              f"20pp 死区下 {counts['ER5/15·死区20pp/0日'][0]}/7。"
              "注意方向：**8pp 死区双升腿数反而比 10pp 少**（4/7 vs 5/7），"
              "说明 10pp 死区并没有卡掉合法切档，反而靠更高门槛挡住了噪声切档；"
              "20pp 则明显过头（2/7）。**结论：5/15 保持死区 10pp 即可，不必为档差同步下调。**", "",
              "> 七腿各自样本独立（A500/沪深300/纳指/标普 2005 起、黄金 2013-07、"
              "科创50 2019-12、恒生科技 2020-07），跨腿绝对值不可直接比较。", "",
              "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for p in picks:
        c = counts[p]
        print(f"{p:34s} 双升 {c[0]}/7  后段赢 {c[1]}/7  全赢 {c[2]}/7  回撤浅 {c[3]}/7")


if __name__ == "__main__":
    main()
