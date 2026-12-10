# -*- coding: utf-8 -*-
"""v2 MACD+KDJ · 环境判据 × 三个过滤开关（含量能方向）的参数配比扫描。

问题链：
1. 环境判据「DIF>0」vs「DIF>0 且 DEA>0（双线水上）」；
2. 三个附加过滤（回踩不创新高 / 收盘>MA20 / 量能）各自是否增益；
3. 量能到底是**缩量**（5均量<20均量）还是**放量**（5均量>20均量）更有效，放量阈值多重才合适。

阶段：
- 阶段 1 全因子：env{2} × 回踩{2} × MA{2} × 量能{off, shrink, expand} = 24 组；
- 阶段 2a 回踩窗口 N{5,10,20,30}（回踩强制开）；
- 阶段 2b 支撑均线 MA{20,60}（MA 强制开）；
- 阶段 2c 放量阈值 ×{1.0,1.1,1.2,1.5}（放量强制开）。

口径与家族基线一致：全池 54 只场内 ETF、各自全历史（第 61 个交易日起）、
0/1 多头/空仓、信号 T+1 收盘成交、未计佣金滑点、无风险利率 0。
排序主键 = 全池中位夏普；同时给「逐标的胜出占比 / 平均夏普差」对照旧口径 `dif|1|1|shrink`。
中位曝光 < 8% 的组合标注 ⚠（样本太薄，夏普不可信）。

产物（同目录）：`_param_sweep_report.md` · `_param_sweep_results.jsonl` · `_param_sweep_sharpe.png`
运行：`python strategies/tech_indicators/v2_macd_kdj/research/param_sweep/_param_sweep.py`
"""
import importlib.util
import itertools
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_V2 = os.path.dirname(os.path.dirname(_HERE))          # v2_macd_kdj
_TI = os.path.dirname(_V2)                            # tech_indicators

# 载入变种脚本（它会自己载入家族基线引擎 base）
_spec = importlib.util.spec_from_file_location("v2_macd_kdj_bt", os.path.join(_V2, "backtest.py"))
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)
base = v2.base

OUT = _HERE
ENVS = ["dif", "both"]
VOL_MODES = ["off", "shrink", "expand"]
VOL_TAG = {"off": "—", "shrink": "缩量", "expand": "放量"}
BASE_KEY = "dif|1|1|shrink"     # 旧口径：DIF>0 + 回踩 + MA20 + 缩量
PREV_KEY = "dif|0|1|off"       # 上一版默认（无回踩、MA20、无量能）


def label(res):
    return f"{res['env']}|{int(res['use_pullback'])}|{int(res['use_ma_support'])}|{res['vol_mode']}"


def load_pool():
    """一次性装载 54 只标的（指标 + 收盘），后续各组合复用。"""
    ind, lk = base.load()
    pool = []
    for code, r in ind.items():
        if code not in lk:
            continue
        close = base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= base.WARMUP + 2:
            continue
        pool.append({"code": code, "close": close, "dates": dates, "r": r,
                     "long": dates[0] <= base.COHORT_2015})
    return pool


def run_pool(pool, **kw):
    rows = []
    for p in pool:
        sig = v2.build_variant(p["close"], p["r"], **kw)
        m, _eq, trades = base.backtest(p["close"], sig, p["dates"], p["code"])
        bh, _bheq = base.backtest_bh(p["close"], p["dates"], p["code"])
        rows.append({"code": p["code"], "long": p["long"], "m": m, "bh": bh, "trades": trades})
    return rows


def summarize(rows):
    a = base._agg(rows)
    return {"ann": a["ann"], "dd": a["dd"], "sharpe": a["sharpe"], "exposure": a["exposure"],
            "beat_ret": a["beat_ret"], "beat_dd": a["beat_dd"],
            "trades": a["pooled"]["n"], "win_rate": a["pooled"]["win_rate"],
            "n_funds": a["n_funds"]}


def row_md(idx, res, mark=""):
    warn = " ⚠" if res["exposure"] < 0.08 else ""
    return (f"| {idx} | {res['env']} | {'✅' if res['use_pullback'] else '—'} | "
            f"{'✅' if res['use_ma_support'] else '—'} | {VOL_TAG[res['vol_mode']]} | "
            f"{base.pct(res['ann'])} | {base.pct(res['dd'])} | **{res['sharpe']:.3f}** | "
            f"{res['exposure']:.0%}{warn} | {res['beat_ret']:.0%} | {res['beat_dd']:.0%} | "
            f"{res['trades']} | {base.pct(res['win_rate'])} | {res['sharpe_long']:.2f} | "
            f"{res['win_funds']:.0%} | {res['d_sharpe']:+.3f} |{mark}")


def _plot(labels, sharpes, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa
        print("matplotlib 不可用，跳过作图:", e)
        return
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(labels) + 2.4))
    y = np.arange(len(labels))
    ax.barh(y, sharpes, color="#0a7")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("全池中位夏普")
    ax.set_title("v2 MACD+KDJ · 环境 × 回踩 × MA × 量能（24 组）")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print("图:", path)


def main():
    pool = load_pool()
    print(f"标的池: {len(pool)} 只（2015 起长历史 {sum(p['long'] for p in pool)} 只）")

    results, all_rows = [], {}
    for env, up, um, vol in itertools.product(
            ENVS, [True, False], [True, False], VOL_MODES):
        cfg = {"env": env, "use_pullback": up, "use_ma_support": um, "vol_mode": vol,
               "pullback_n": v2.PULLBACK_N, "support_ma": v2.SUPPORT_MA,
               "vol_ratio": v2.VOL_RATIO}
        rows = run_pool(pool, **cfg)
        all_rows[label(cfg)] = rows
        s = summarize(rows)
        s["sharpe_long"] = summarize([r for r in rows if r["long"]])["sharpe"]
        cfg.update({k: round(v, 4) if isinstance(v, float) else v
                    for k, v in s.items() if k != "sharpe_long"})
        cfg["sharpe_long"] = round(s["sharpe_long"], 3)
        results.append(cfg)
        print(f"  {label(cfg):22s} sharpe={s['sharpe']:.3f} ann={s['ann']:.2%} "
              f"dd={s['dd']:.2%} exp={s['exposure']:.0%} trades={s['trades']}")

    # 逐标的对比旧口径（dif|1|1|shrink）
    base_sh = {x["code"]: x["m"]["sharpe"] for x in all_rows[BASE_KEY]}
    for r_ in results:
        sh = {x["code"]: x["m"]["sharpe"] for x in all_rows[label(r_)]}
        common = sorted(set(sh) & set(base_sh))
        r_["win_funds"] = sum(sh[c] > base_sh[c] + 1e-9 for c in common) / float(len(common))
        r_["d_sharpe"] = float(np.mean([sh[c] - base_sh[c] for c in common]))

    results.sort(key=lambda x: (-x["sharpe"], -x["dd"]))
    best = results[0]
    by_label = {label(r_): r_ for r_ in results}

    def g(env, up, um, vol):
        return by_label[f"{env}|{int(up)}|{int(um)}|{vol}"]

    # ---- 阶段 2：数值参数边际（强制开启该过滤，其余沿用最优组）----
    sens_pb, sens_ma, sens_vr = [], [], []
    for n_pb in [5, 10, 20, 30]:
        cfg = {"env": best["env"], "pullback_n": n_pb, "support_ma": best["support_ma"],
               "use_pullback": True, "use_ma_support": best["use_ma_support"],
               "vol_mode": best["vol_mode"], "vol_ratio": best["vol_ratio"]}
        rows = run_pool(pool, **cfg)
        s = summarize(rows)
        s["sharpe_long"] = summarize([r for r in rows if r["long"]])["sharpe"]
        sens_pb.append({"pullback_n": n_pb, **s})
        print(f"  [回踩窗口] N={n_pb:>2d}  sharpe={s['sharpe']:.3f} ann={s['ann']:.2%} "
              f"dd={s['dd']:.2%} exp={s['exposure']:.0%}")
    for ma in [20, 60]:
        cfg = {"env": best["env"], "pullback_n": best["pullback_n"], "support_ma": ma,
               "use_pullback": best["use_pullback"], "use_ma_support": True,
               "vol_mode": best["vol_mode"], "vol_ratio": best["vol_ratio"]}
        rows = run_pool(pool, **cfg)
        s = summarize(rows)
        s["sharpe_long"] = summarize([r for r in rows if r["long"]])["sharpe"]
        sens_ma.append({"support_ma": ma, **s})
        print(f"  [支撑均线] MA{ma}  sharpe={s['sharpe']:.3f} ann={s['ann']:.2%} "
              f"dd={s['dd']:.2%} exp={s['exposure']:.0%}")
    for vr in [1.0, 1.1, 1.2, 1.5]:
        cfg = {"env": best["env"], "pullback_n": best["pullback_n"],
               "support_ma": best["support_ma"], "use_pullback": best["use_pullback"],
               "use_ma_support": best["use_ma_support"],
               "vol_mode": "expand", "vol_ratio": vr}
        rows = run_pool(pool, **cfg)
        s = summarize(rows)
        s["sharpe_long"] = summarize([r for r in rows if r["long"]])["sharpe"]
        sens_vr.append({"vol_ratio": vr, **s})
        print(f"  [放量阈值] ×{vr:g}  sharpe={s['sharpe']:.3f} ann={s['ann']:.2%} "
              f"dd={s['dd']:.2%} exp={s['exposure']:.0%}")

    # ---- 主效应（24 组平衡设计）----
    def effect(pred):
        on = [r_["sharpe"] for r_ in results if pred(r_)]
        off = [r_["sharpe"] for r_ in results if not pred(r_)]
        return float(np.mean(on) - np.mean(off)), len(on), len(off)

    effects = [
        ("环境 both（DIF>0 且 DEA>0）", effect(lambda r_: r_["env"] == "both"), "对照 dif"),
        ("回踩过滤（未创新高）", effect(lambda r_: r_["use_pullback"]), "对照 关"),
        ("MA20 支撑", effect(lambda r_: r_["use_ma_support"]), "对照 关"),
        ("量能=放量", effect(lambda r_: r_["vol_mode"] == "expand"), "对照 缩量+不筛"),
        ("量能=缩量", effect(lambda r_: r_["vol_mode"] == "shrink"), "对照 放量+不筛"),
    ]

    # ---- 产品 ----
    def dump(obj):
        return json.dumps(obj, ensure_ascii=False)

    with open(os.path.join(OUT, "_param_sweep_results.jsonl"), "w", encoding="utf-8") as f:
        for r_ in results:
            f.write(dump({"stage": 1, "combo": label(r_),
                          **{k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in r_.items()}}) + "\n")
        for r_ in sens_pb:
            f.write(dump({"stage": "2a", "combo": label(best) + "+回踩强制开",
                          "param": "pullback_n",
                          **{k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in r_.items()}}) + "\n")
        for r_ in sens_ma:
            f.write(dump({"stage": "2b", "param": "support_ma",
                          **{k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in r_.items()}}) + "\n")
        for r_ in sens_vr:
            f.write(dump({"stage": "2c", "param": "vol_ratio（放量强制开）",
                          **{k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in r_.items()}}) + "\n")

    bh_rows = all_rows[label(best)]
    bh_ann = float(np.median([x["bh"]["ann"] for x in bh_rows]))
    bh_dd = float(np.median([x["bh"]["dd"] for x in bh_rows]))
    bh_sh = float(np.median([x["bh"]["sharpe"] for x in bh_rows]))

    prev = by_label[PREV_KEY]
    old = by_label[BASE_KEY]
    d_env, _, _ = effect(lambda r_: r_["env"] == "both")
    d_pb, _, _ = effect(lambda r_: r_["use_pullback"])
    d_ma, _, _ = effect(lambda r_: r_["use_ma_support"])
    d_exp, _, _ = effect(lambda r_: r_["vol_mode"] == "expand")
    d_shr, _, _ = effect(lambda r_: r_["vol_mode"] == "shrink")

    L = [
        "# v2 MACD+KDJ · 环境判据 × 回踩 × MA × 量能 参数扫描",
        "> 由 `_param_sweep.py` 生成。全池 54 只场内 ETF · 各自全历史（第 61 个交易日起）· "
        "0/1 多头/空仓 · 信号 T+1 收盘成交 · 未计佣金滑点 · 无风险利率 0。",
        "> 排序主键 = 全池中位夏普（同分看中位最大回撤）；末三列 = 2015 起长历史子样本中位夏普、"
        f"逐标的胜出（54 只里夏普高于旧口径 `{BASE_KEY}` 的占比）、平均夏普差（vs 旧口径）。",
        "> 量能三档：`off`（不筛）/ `shrink`（5日均量<20日均量）/ `expand`（5日均量>20日均量×阈值，"
        "阈值默认 1.0，见 2c）。⚠ = 中位曝光 < 8%。**模拟结果，非投资建议。**",
        "",
        "## 一、全因子 24 组",
        "",
        "| # | env | 回踩 | MA | 量能 | 中位年化 | 中位回撤 | 中位夏普 | 中位曝光 | 跑赢BH | 回撤更小 | 交易 | 胜率 | 长历史夏普 | 逐标的胜出 | Δ夏普 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r_ in enumerate(results, 1):
        mark = " **★最优**" if r_ is best else (" **←上一版默认**" if label(r_) == PREV_KEY else "")
        L.append(row_md(i, r_, mark))
    L.append(f"| — | 买入持有 | — | — | — | {base.pct(bh_ann)} | {base.pct(bh_dd)} | "
             f"{bh_sh:.2f} | 100% | — | — | 1 | — | — | — | — |")

    L += [
        "",
        "## 二、主效应（24 组平衡设计：开的一半 vs 关的一半，平均中位夏普之差）",
        "",
        "| 因子 | 组数 | 对照 | 平均夏普差 | 判断 |",
        "|---|---|---|---|---|",
    ]
    for name, (d, n_on, n_off), ctrl in effects:
        verdict = "正贡献" if d > 0.02 else ("负贡献" if d < -0.02 else "噪声级（|Δ|≤0.02）")
        L.append(f"| {name} | {n_on} 组 | {ctrl}（{n_off} 组） | {d:+.3f} | {verdict} |")

    L += [
        "",
        "## 三、关键口径对照",
        "",
        "| 口径 | combo | 中位年化 | 中位回撤 | 中位夏普 | 中位曝光 | 交易 | 长历史夏普 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for tag, k in [("旧口径（回踩+MA+缩量）", BASE_KEY),
                   ("上一版默认（无回踩、MA20、无量能）", PREV_KEY),
                   ("本次最优（全因子第 1 名）", label(best)),
                   ("同配比 + 缩量（对照）",
                    label(g(best["env"], best["use_pullback"], best["use_ma_support"], "shrink")))]:
        r_ = by_label.get(k)
        if r_ is None:
            continue
        L.append(f"| {tag} | {k} | {base.pct(r_['ann'])} | {base.pct(r_['dd'])} | "
                 f"{r_['sharpe']:.3f} | {r_['exposure']:.0%} | {r_['trades']} | "
                 f"{r_['sharpe_long']:.2f} |")

    L += [
        "",
        f"## 四、数值参数敏感度（最优组 `{label(best)}`，参数强制开启后单变量扫描）",
        "",
        "### 4a 回踩窗口 N",
        "",
        "| N | 中位年化 | 中位回撤 | 中位夏普 | 中位曝光 | 交易 | 长历史夏普 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r_ in sens_pb:
        L.append(f"| {r_['pullback_n']} | {base.pct(r_['ann'])} | {base.pct(r_['dd'])} | "
                 f"{r_['sharpe']:.3f} | {r_['exposure']:.0%} | {r_['trades']} | "
                 f"{r_['sharpe_long']:.2f} |")
    L += [
        "",
        "### 4b 支撑均线（指标库仅有 MA20 / MA60 两列）",
        "",
        "| 支撑均线 | 中位年化 | 中位回撤 | 中位夏普 | 中位曝光 | 交易 | 长历史夏普 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r_ in sens_ma:
        L.append(f"| MA{r_['support_ma']} | {base.pct(r_['ann'])} | {base.pct(r_['dd'])} | "
                 f"{r_['sharpe']:.3f} | {r_['exposure']:.0%} | {r_['trades']} | "
                 f"{r_['sharpe_long']:.2f} |")
    L += [
        "",
        "### 4c 放量阈值（5日均量 / 20日均量 的倍数门槛；放量强制开）",
        "",
        "| 5/20 均量 > | 中位年化 | 中位回撤 | 中位夏普 | 中位曝光 | 交易 | 长历史夏普 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r_ in sens_vr:
        L.append(f"| {r_['vol_ratio']:g}× | {base.pct(r_['ann'])} | {base.pct(r_['dd'])} | "
                 f"{r_['sharpe']:.3f} | {r_['exposure']:.0%} | {r_['trades']} | "
                 f"{r_['sharpe_long']:.2f} |")

    best_exp = g(best["env"], best["use_pullback"], best["use_ma_support"], "expand")
    L += [
        "",
        "## 五、结论",
        "",
        f"1. **全因子最优 `{label(best)}`**：中位夏普 {best['sharpe']:.3f}、年化 {base.pct(best['ann'])}、"
        f"回撤 {base.pct(best['dd'])}、曝光 {best['exposure']:.0%}、交易 {best['trades']} 笔；"
        f"上一版默认 `{PREV_KEY}` 为 {prev['sharpe']:.3f}，旧口径 `{BASE_KEY}` 为 {old['sharpe']:.3f}。",
        "",
        f"2. **放量 vs 缩量**：主效应 放量 {d_exp:+.3f}、缩量 {d_shr:+.3f}。"
        f"在最优环境 dif 下同配比对比：放量 `{label(best_exp)}` 中位夏普 {best_exp['sharpe']:.3f}"
        f"（年化 {base.pct(best_exp['ann'])}、回撤 {base.pct(best_exp['dd'])}、"
        f"曝光 {best_exp['exposure']:.0%}、交易 {best_exp['trades']}），"
        f"不筛量能 `{PREV_KEY}` 为 {prev['sharpe']:.3f}，"
        f"缩量 `{label(old)}` 为 {old['sharpe']:.3f}。"
        f"→ 放量相对不筛量能 {('更好' if best_exp['sharpe'] > prev['sharpe'] else '更差')}"
        f" {abs(best_exp['sharpe'] - prev['sharpe']):.3f} 夏普。",
        f"3. **放量阈值**：1.0× / 1.1× / 1.2× / 1.5× 的中位夏普分别为 "
        f"{' / '.join(f'{x:.3f}' for x in [r_['sharpe'] for r_ in sens_vr])}，"
        "阈值越高、交易越少，方向上看不出单调改进就说明是被噪声驱动。",
        f"4. 其他因子维持上一版结论：环境 both {d_env:+.3f}、回踩 {d_pb:+.3f}、MA20 {d_ma:+.3f}。",
        f"5. **绝对水平别忘**：最优也只有 {best['sharpe']:.3f}，买入持有中位 夏普 {bh_sh:.2f} / "
        f"年化 {base.pct(bh_ann)} / 回撤 {base.pct(bh_dd)}；这类择时的作用是压回撤，不是提收益。",
        "",
        "> 机械规则输出，**非投资建议**。",
    ]

    with open(os.path.join(OUT, "_param_sweep_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    _plot([label(r_) for r_ in results], [r_["sharpe"] for r_ in results],
          os.path.join(OUT, "_param_sweep_sharpe.png"))
    print("报告:", os.path.join(OUT, "_param_sweep_report.md"))


if __name__ == "__main__":
    main()
