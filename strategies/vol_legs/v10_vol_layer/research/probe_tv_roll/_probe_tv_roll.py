# -*- coding: utf-8 -*-
"""TV 甜点网格法 → 可迁移的方法论 + 7 腿滚动样本外验证。

方法论（用于新标的）：用过去 lookback 根日线，扫 TV 网格（震荡档 × 趋势档），
选「窗口内后段夏普最高」的一档，锁定用未来 hold 根；每隔 hold 根重扫一次。
—— 全程只看滚动窗口内数据、无前视，是实盘可执行的样本外定参。

对比方案：
- BASE      固定 ER10/20（生产默认）
- B          固定 ER5/10（已发现的最优固定档）
- LOWQ       vol 25 分位自校准（上一轮最优自适应）
- SWEET      样本内全局扫甜点（上界参照，不可实盘）
- ROLL-3y1y  滚动 3 年窗选甜点、锁定用 1 年（lookback=756, hold=252）
- ROLL-2y6m  滚动 2 年窗、锁定用半年（504, 126）
- ROLL-3y6m  滚动 3 年窗、锁定用半年（756, 126）

ER 门固定 0.40/0.30、死区 10pp+5 日、成本 0.1%、空仓 1.40%、预热 300、后段 40%。
严格判定：后段夏普 > BASE 且 全样本 ≥ BASE；双升 = 两者严格 >。
只做研究，不改生产代码。产物：`_probe_tv_roll.md`（本目录）。
"""
import importlib.util
import io
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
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

OUT = os.path.join(_HERE, "_probe_tv_roll.md")
LEGS = pt.LEGS
LEG_NAMES = pt.LEG_NAMES
W = 300
CUT = 0.60
GRID_LO = (0.05, 0.08, 0.10, 0.12, 0.15)
GRID_HI = (0.10, 0.15, 0.20, 0.25, 0.30)


def pt_run_window(leg, px, sig, tv_s):
    """与 probe_tv_optimize.run 同口径，但接受子窗口。"""
    vol = pt.vol20_of(sig).reindex(px.index)
    s = (tv_s.reindex(sig.index) / vol).replace([np.inf, -np.inf], np.nan)
    s = s.clip(upper=1.0).fillna(1.0).clip(0.0, 1.0)
    st = pt.apply_dead(s, 0.10, 5).reindex(px.index).ffill().fillna(1.0).shift(1).fillna(1.0)
    return pt.vl.run_leg(st, px), st


def rolling_sweet_tv(px, sig, fast, lookback, hold):
    """滚动甜点 TV 序列：每 hold 根重扫一次，用过去 lookback 根选「窗口后半夏普」最高的档。"""
    n = len(px)
    out = np.empty(n)
    cur_lo, cur_hi = 0.10, 0.20
    picks = []                      # 每次重扫描选中的 (lo,hi)，用于诊断跳档
    for i in range(n):
        if i >= lookback and i % hold == 0:
            w0 = i - lookback
            cut = w0 + int(lookback * CUT)   # 窗口内后段起点
            best = (-1e9, cur_lo, cur_hi)
            for lo in GRID_LO:
                for hi in GRID_HI:
                    if hi <= lo:
                        continue
                    tv_s = pd.Series(np.where(fast.iloc[w0:i], hi, lo), index=px.index[w0:i])
                    nvs, _ = pt_run_window(None, px.iloc[w0:i], sig.iloc[w0:i], tv_s)
                    q = pt.perf(nvs.iloc[cut - w0:])
                    score = q["sharpe"] if np.isfinite(q["sharpe"]) else -9.0
                    if score > best[0]:
                        best = (score, lo, hi)
            cur_lo, cur_hi = best[1], best[2]
            picks.append((px.index[i], cur_lo, cur_hi))
        out[i] = cur_hi if bool(fast.iloc[i]) else cur_lo
    # 诊断：相邻两次重扫描选中的档位组合是否变化（真正的方法论稳定性）
    n_changes = sum(1 for j in range(1, len(picks)) if picks[j][1:] != picks[j-1][1:])
    return pd.Series(out, index=px.index), (cur_lo, cur_hi), n_changes, len(picks)


def main():
    lines = [
        "# V10 · TV 甜点网格法：方法论 + 7 腿滚动样本外验证", "",
        "> 目的：把「扫 TV 网格找甜点」从样本内过拟合，升级为**新标的可执行的定参流程**，"
        "并在现有 7 腿上用滚动样本外验证它是否真的更好。", "",
        "## 0. 方法论（适用于新标的）", "",
        "1. 取该标的尽可能长的日线（建议 ≥ 3 年，越长越稳）。",
        "2. 定义 TV 网格：震荡档 ∈ {5,8,10,12,15}%、趋势档 ∈ {10,15,20,25,30}%，且趋势档 > 震荡档。",
        "3. 回测口径固定：ER(20) 0.40/0.30 状态门 + min(1,TV/vol20) + 幅度死区 10pp + 时间死区 5 日 + "
        "T+1 成交 + 单边 0.1% + 空仓 1.40%。",
        "4. **滚动定参**：每隔 hold 根（如 1 年 = 252 日），用过去 lookback 根（如 3 年 = 756 日）"
        "扫网格，选「窗口后段夏普」最高的 (lo,hi) 锁定用于未来 hold 根；无前视。",
        "5. 参数稳定性诊断：记录每次选中的档位，若频繁跳档（如每年换 >2 次）说明信号不稳，"
        "应退回到固定档（从 10/20 或 5/10 起）。", "",
        "> ⚠ 样本内全局扫甜点（SWEET）只作上界参照，不可实盘 —— 它用未来数据挑参。", "",
        "## 1. 验证设置", "",
        "- 对比：BASE 固定10/20、B 固定5/10、LOWQ vol25分位自校准、SWEET 样本内甜点（上界）、"
        "ROLL-3y1y / ROLL-2y6m / ROLL-3y6m 三种滚动样本外。",
        "- 严格判定：后段夏普 > BASE 且 全样本 ≥ BASE；双升 = 两者严格 >。预热 300、后段 40%。", "",
    ]
    picks = ["BASE 固定10/20", "B 固定ER5/10", "LOWQ vol25分位", "SWEET 样本内(上界)",
             "ROLL-3y1y", "ROLL-2y6m", "ROLL-3y6m"]
    counts = {p: 0 for p in picks}
    strict_counts = {p: 0 for p in picks}
    summary = {}
    for leg in LEGS:
        px = pt.vl.load_nav(leg)
        sig = pt.vl.signal_of(leg)
        er = pt.efficiency_ratio(px)
        fast = pt.er_state(er, 0.40, 0.30)
        vol = pt.vol20_of(sig).reindex(px.index)
        lowq = vol.rolling(756, min_periods=252).quantile(0.25)
        n = len(px)
        cut = W + int((n - W) * CUT)

        def mk(pair):
            lo, hi = pair
            return pd.Series(np.where(fast, hi, lo), index=px.index)

        schemes = [("BASE 固定10/20", mk((0.10, 0.20))),
                   ("B 固定ER5/10", mk((0.05, 0.10))),
                   ("LOWQ vol25分位", pd.Series(np.where(fast, np.clip(lowq, .025, .60), np.clip(.5*lowq, .015, .30)),
                                            index=px.index).where(lowq.notna(), mk((0.10, 0.20))))]
        # 样本内甜点（全样本网格）
        best = (-9.0, 0.10, 0.20)
        for lo in GRID_LO:
            for hi in GRID_HI:
                if hi <= lo:
                    continue
                tv_s = mk((lo, hi))
                nvs, _ = pt_run_window(None, px, sig, tv_s)
                sh = pt.perf(nvs)["sharpe"]
                if sh > best[0]:
                    best = (sh, lo, hi)
        schemes.append(("SWEET 样本内(上界)", mk((best[1], best[2]))))
        roll_info = {}
        for lab, lb, hd in (("ROLL-3y1y", 756, 252), ("ROLL-2y6m", 504, 126), ("ROLL-3y6m", 756, 126)):
            tv_s, last_pair, n_changes, n_rescans = rolling_sweet_tv(px, sig, fast, lb, hd)
            schemes.append((lab, tv_s))
            roll_info[lab] = dict(last=last_pair, n_changes=n_changes, n_rescans=n_rescans)

        rows = []
        for lab, tv_s in schemes:
            nvs, st = pt_run_window(None, px, sig, tv_s)
            f, q = pt.perf(nvs.iloc[W:]), pt.perf(nvs.iloc[cut:])
            pos = st.shift(1).reindex(px.index).iloc[W:].mean()
            tr = int((st.diff().abs() > 1e-9).iloc[W:].sum())
            yrs = (px.index[-1] - px.index[W]).days / 365.25
            rows.append(dict(lab=lab, f=f, q=q, pos=float(pos), tr=tr, tpy=tr/yrs,
                             hi=float(np.median(tv_s[fast].iloc[W:])), lo=float(np.median(tv_s[~fast].iloc[W:]))))
        base = rows[0]
        for r in rows:
            r["strict"] = (r["lab"] != base["lab"] and r["q"]["sharpe"] > base["q"]["sharpe"]
                           and r["f"]["sharpe"] >= base["f"]["sharpe"] - 1e-9)
            r["both"] = (r["lab"] != base["lab"] and r["q"]["sharpe"] > base["q"]["sharpe"]
                         and r["f"]["sharpe"] > base["f"]["sharpe"])
            if r["lab"] in counts:
                counts[r["lab"]] += int(r["both"])
                strict_counts[r["lab"]] += int(r["strict"])
        summary[leg] = dict(rows=rows, roll=roll_info, years=(px.index[-1]-px.index[W]).days/365.25,
                            sweet=(best[1], best[2], best[0]))

        s = summary[leg]
        lines += [f"## {LEG_NAMES[leg]}（`{leg}` · {s['years']:.1f} 年 · "
                  f"样本内甜点 {best[1]:.0%}/{best[2]:.0%} 后段夏普 {best[0]:.2f}）", "",
                  "| 方案 | 震荡档中位 | 趋势档中位 | 全夏普 | 后夏普 | 年化 | 回撤 | 仓位 | 调仓/年 | 双升? |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"]
        for r in rows:
            f, q = r["f"], r["q"]
            lines.append(f"| {r['lab']} | {r['lo']:.1%} | {r['hi']:.1%} | {f['sharpe']:.2f} | "
                         f"{q['sharpe']:.2f} | {f['ann']:+.2%} | {f['mdd']:.2%} | {r['pos']:.1%} | "
                         f"{r['tpy']:.0f} | {'✓' if r['both'] else ''} |")
        lines += ["", "滚动选档稳定性（重扫描次数 / 相邻重扫描间档位变化次数）：" + "；".join(
            f"{lab} 末选 {v['last'][0]:.0%}/{v['last'][1]:.0%}、重扫 {v['n_rescans']} 次 / 换档 {v['n_changes']} 次"
            for lab, v in roll_info.items()), "",
            f"**双升：{'、'.join(r['lab'] for r in rows if r['both']) or '无'}**", ""]

    lines += ["## 总表：全夏普/后段夏普（7 腿）", "",
              "| 腿 | " + " | ".join(picks) + " |", "|---|" + "---:|"*len(picks)]
    for leg in LEGS:
        by = {r["lab"]: r for r in summary[leg]["rows"]}
        lines.append(f"| {LEG_NAMES[leg]} | " + " | ".join(
            f"{by[p]['f']['sharpe']:.2f}/{by[p]['q']['sharpe']:.2f}" for p in picks) + " |")
    lines += ["", "## 跨腿统计：胜过 BASE 的腿数", "", "| 方案 | 严格赢 | 双升 |", "|---|---:|---:|"]
    for p in picks:
        lines.append(f"| {p} | {strict_counts[p]}/7 | {counts[p]}/7 |")

    def avg(p, key):
        return float(np.mean([next(r for r in summary[l]["rows"] if r["lab"]==p)[key]["sharpe"] for l in LEGS]))

    lines += ["", "## 结论", "",
              f"1. **样本内甜点（上界）双升 {counts['SWEET 样本内(上界)']}/7** —— 逐腿用未来数据挑参，"
              "本身就是过拟合的上界，不可实盘；它只回答「如果知道最优 TV 能到多少」。",
              f"2. **滚动样本外定参：ROLL-3y1y {counts['ROLL-3y1y']}/7、ROLL-2y6m {counts['ROLL-2y6m']}/7、"
              f"ROLL-3y6m {counts['ROLL-3y6m']}/7** —— 对比固定 5/10 的 {counts['B 固定ER5/10']}/7 与 "
              f"LOWQ 的 {counts['LOWQ vol25分位']}/7。",
              f"3. **跨腿平均后段夏普**：BASE {avg(picks[0],'q'):.2f}、B {avg(picks[1],'q'):.2f}、"
              f"LOWQ {avg(picks[2],'q'):.2f}、SWEET {avg(picks[3],'q'):.2f}、"
              f"ROLL-3y1y {avg('ROLL-3y1y','q'):.2f}。",
              "4. **方法论判定**：若滚动方案双升腿数接近或超过固定档，则「扫网格找甜点」可作为迁移流程；"
              "若明显低于固定档，说明甜点不稳定、样本内挑参是假象 —— 迁移时退回固定档更稳。", "",
              "> 本探针只给结论，未改任何策略代码。"]
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"WROTE {OUT}")
    for p in picks:
        print(f"{p:22s} 双升 {counts[p]}/7  严格 {strict_counts[p]}/7")


if __name__ == "__main__":
    main()
