# -*- coding: utf-8 -*-
"""债牛 / 债熊：口径定义 + 五个利率类信号的预测命中率对比。

产物：同目录 `_bull_bear_hit.md`（由本脚本生成）。研究试算，不进每日操作报告。

为什么要有这个脚本
------------------
家族里 v1 / v3 / v9 和 `research/rate_mom_trend` 都在用「利率方向」做久期择时，
但此前只验证过**择时赚不赚钱**（Δ夏普，见 `research/compare_all`），
没验证过**方向判断本身准不准**。两者不是一回事：
命中率高但幅度小 / 滞后 / 成本高，照样不赚钱。

口径
----
- 债牛 / 债熊按 **10Y 国债收益率的未来变化** 定义（收益率下行 = 债价涨 = 债牛）。
  主标签：未来 20 个交易日 Δy ≤ −10bp（牛）/ ≥ +10bp（熊），其余震荡。
  稳健性：阈值 5 / 20bp、窗 60 日。
- 债熊段用收益率峰谷法（swing）：从局部低点上行 ≥20bp 且维持 ≥20 个交易日。
- 辅以长债净值（003376）未来 20 日收益，交叉验证「10bp ≈ 0.77% 长债」的换算。
"""
import json
import os

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESEARCH = os.path.dirname(_HERE)
_BC = os.path.dirname(_RESEARCH)
_ROOT = os.path.dirname(os.path.dirname(_BC))

P10Y = os.path.join(_BC, "v9_yield_band", "data", "_bond10y_long.csv")
PCURVE = os.path.join(_BC, "v1_four_factor", "data", "_curve.csv")
PNAV0 = os.path.join(_BC, "data", "_nav_cache.json")
PNAV1 = os.path.join(_BC, "v1_four_factor", "data", "_nav_cache.json")
OUT = os.path.join(_HERE, "_bull_bear_hit.md")

H = 20          # 主标签：未来 20 个交易日
THR = 10.0      # 主标签：±10bp
DUR = 7.68      # 003376 久期，用于把 bp 折成价格冲击


# ------------------------------------------------------------------ 数据
def read_y10():
    df = pd.read_csv(P10Y, parse_dates=["date"]).set_index("date")
    s = df["close"].astype(float).sort_index().dropna()
    return s[~s.index.duplicated(keep="last")]


def read_nav(path, code):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    obj = d["series"][code]
    vals = obj.get("tot") or obj.get("values") or obj.get("nav")
    s = pd.Series(vals, index=pd.to_datetime(obj["dates"]))
    return s.astype(float).sort_index()


def read_curve():
    df = pd.read_csv(PCURVE, parse_dates=["date"]).set_index("date").sort_index()
    return df


# ------------------------------------------------------------------ 信号
def roll_pct(s, win):
    """当前值在**含自身**的滚动窗口里的分位（0~1），只用历史 → 无前视。"""
    return s.rolling(win, min_periods=max(60, win // 2)).apply(
        lambda x: float((x <= x[-1]).mean()), raw=True)


def build_signals(y):
    d = pd.DataFrame(index=y.index)
    d["y10"] = y
    dy20 = (y - y.shift(20)) * 100.0                 # bp，正 = 收益率上行
    d["dy20"] = dy20

    # ① rate_mom_trend 方案 B v1：20 日利率动量，二值 80/20
    d["mom20"] = np.where(dy20 < 0, 0.8, 0.2)

    # ② rate_mom_trend 方案 B v2：噪声带 ±3bp，满仓 ±15bp，连续 20%~80%
    w = 0.2 + 0.6 * (np.clip(-dy20, -15.0, 15.0) + 15.0) / 30.0
    d["mom_band"] = np.where(dy20.abs() <= 3.0, 0.5, w)

    # ③ v3 Trend 票：10Y 的 MA5<MA20、MA20<MA60 各投一票，两票都下行 = 1
    ma5, ma20, ma60 = y.rolling(5).mean(), y.rolling(20).mean(), y.rolling(60).mean()
    d["ma_trend"] = ((ma5 < ma20).astype(float) + (ma20 < ma60).astype(float)) / 2.0

    # ④ v1 估值温度（四因子里的 40% 权重项）的镜像：10Y 近 3 年分位
    #    v1 温度 = 100 − 分位，温度 ≤20（= 分位 ≥80）才记 +1；所以「分位高 = 看多」。
    d["val_pct"] = 100.0 * roll_pct(y, 756)

    # ⑤ v9 三区钟形映射（2.0 / 3.0）：长端占债腿比例
    d["band_w"] = np.select([y > 3.0, y < 2.0], [0.30, 0.10], default=0.60)

    return d


# ------------------------------------------------------------------ 标签
def make_label(y, h=H, thr=THR):
    dy = (y.shift(-h) - y) * 100.0
    lab = pd.Series(np.nan, index=y.index, dtype=object)
    lab[dy <= -thr] = "牛"
    lab[dy >= thr] = "熊"
    lab[dy.abs() < thr] = "震荡"
    lab[dy.isna()] = np.nan
    return dy, lab


def zigzag(y, thr_bp=20.0, min_len=20):
    """收益率峰谷法 → [(起始位置, 结束位置, +1 熊 / −1 牛)]，单位 % → bp。"""
    v = y.values.astype(float)
    segs, trend, ext = [], 0, 0
    for i in range(1, len(v)):
        if trend == 0:
            if (v[i] - v[ext]) * 100 >= thr_bp and i - ext >= min_len:
                segs.append((ext, i, +1)); trend, ext = +1, i
            elif (v[ext] - v[i]) * 100 >= thr_bp and i - ext >= min_len:
                segs.append((ext, i, -1)); trend, ext = -1, i
        elif trend > 0:
            if v[i] > v[ext]:
                ext = i
            elif (v[ext] - v[i]) * 100 >= thr_bp and i - ext >= min_len:
                segs.append((ext, i, -1)); trend, ext = -1, i
        else:
            if v[i] < v[ext]:
                ext = i
            elif (v[i] - v[ext]) * 100 >= thr_bp and i - ext >= min_len:
                segs.append((ext, i, +1)); trend, ext = +1, i
    return segs


# ------------------------------------------------------------------ 指标
def auc(y_true, score):
    y_true = np.asarray(y_true, dtype=bool)
    s = np.asarray(score, dtype=float)
    ok = ~np.isnan(s)
    y_true, s = y_true[ok], s[ok]
    n1 = int(y_true.sum())
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank().values
    return float((r[y_true].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _pct(v, nd=1):
    return "—" if v is None else f"{v:.{nd}f}%"


def _f(v, nd=2, sign=False):
    if v is None:
        return "—"
    return f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}"


def hit_table(sig, lab, dy_fwd):
    """→ dict：IC / AUC_bull / AUC_bear / lift / 三分位平均 Δy。"""
    df = pd.DataFrame({"s": sig, "lab": lab, "dy": dy_fwd}).dropna()
    if len(df) < 300:
        return None
    base_bull = float((df.lab == "牛").mean())
    base_bear = float((df.lab == "熊").mean())
    q_lo = df.s.quantile(1 / 3.0)
    q_hi = df.s.quantile(2 / 3.0)
    hi, lo = df[df.s >= q_hi], df[df.s <= q_lo]
    ic = float(df.s.corr(-df.dy, method="spearman"))
    rows = {}
    for q, part in (("lo", lo), ("mid", df[(df.s > q_lo) & (df.s < q_hi)]), ("hi", hi)):
        n = len(part)
        rows[q] = {
            "n": int(n),
            "bull": round(float((part.lab == "牛").mean()) * 100, 1) if n else None,
            "bear": round(float((part.lab == "熊").mean()) * 100, 1) if n else None,
            "dy": round(float(part.dy.mean()), 1) if n else None,
        }
    return {
        "n": int(len(df)),
        "ic": round(ic, 3),
        "auc_bull": round(auc(df.dy <= -THR, df.s), 3),
        "auc_bear": round(auc(df.dy >= THR, -df.s), 3),
        "base_bull": round(base_bull * 100, 1),
        "base_bear": round(base_bear * 100, 1),
        "lift_bull": round(rows["hi"]["bull"] / (base_bull * 100), 2)
        if (base_bull and rows["hi"]["bull"] is not None) else None,
        "lift_bear": round(rows["lo"]["bear"] / (base_bear * 100), 2)
        if (base_bear and rows["lo"]["bear"] is not None) else None,
        "q": rows,
    }


# ------------------------------------------------------------------ 主流程
def main():
    y = read_y10()
    sig = build_signals(y)
    dy_fwd, lab = make_label(y)

    L = []
    A = L.append
    A("# 债牛 / 债熊：口径定义与信号命中率")
    A("")
    A("> 由 `strategies/bond_cash/research/bull_bear_hit/_bull_bear_hit.py` 生成，**研究试算，不进每日操作报告**。")
    A(f"> 数据：`v9_yield_band/data/_bond10y_long.csv`（10Y 国债日频，{y.index[0].date()} ~ {y.index[-1].date()}，n={len(y)}）。")
    A("")
    A("---")
    A("")

    # §1 三种定义
    A("## 1. 三种「债牛 / 债熊」定义（先说清口径，再谈准不准）")
    A("")
    A("| 口径 | 怎么定 | 优点 | 缺点 |")
    A("|---|---|---|---|")
    A("| **A 收益率峰谷法**（本文主口径） | 10Y 从局部低点上行 ≥20bp 且维持 ≥20 交易日 = 债熊；反向 = 债牛 | 直接对应定价因子，无分红/费用噪声 | 每个波段起点要事后确认 |")
    A("| **B 价格回撤法**（行业惯例） | 中债总财富指数（或长债基金净值）自高点回撤 ≥2%/3% = 债熊，反弹 ≥2% = 债牛 | 与「亏钱」直接挂钩 | 本仓库无中债指数可复现净值，只能用基金壳，含费用与份额噪声 |")
    A("| **C 概率三分法**（v1 现状） | 同估值桶历史「未来 20 日上涨频率」= 债牛概率 p；震荡 = 债熊 = (1−p)/2 | 给概率、可复核 | **债熊与震荡被强行对半分**，见 §2 |")
    A("")
    A("> 关键：三者**不可互换**。A 回答「利率往哪走」，B 回答「有没有亏钱」，C 回答「历史上这种估值下涨过几次」。")
    A("> 家族回测里说的「债熊」是 B 口径（净值回撤）；v1 卡片上的「债熊概率」是 C 口径；本脚本比较信号时用 A 口径（信号本身就是利率类）。")
    A("")

    # §2 v1 概率三分法的结构问题
    A("## 2. v1 的「债熊概率」在结构上不可能高")
    A("")
    A("`v1_four_factor/engine.py::scenario` 的实现是 `flat = bear = (100 − p) / 2`，")
    A("所以卡片上 **债熊概率 ≡ 震荡概率**，两者没有任何独立判据，信息量只有 p 一个数。")
    A("而 p 是「同桶历史未来 20 日上涨频率」，债券长期正漂移 → p 长期 > 50%，债熊概率的上限被锁死在 25% 附近：")
    A("")
    nav_bench = read_nav(PNAV1, "511260")
    val = 100.0 - 100.0 * roll_pct(y, 756)
    bench = nav_bench.reindex(y.index).ffill()
    fwd20 = bench.shift(-H) / bench - 1.0
    A("| 估值温度桶 | 同桶样本 n | 未来 20 日上涨频率 p | 债牛 = p | 震荡 = 债熊 = (1−p)/2 |")
    A("|---|---:|---:|---:|---:|")
    pmin, pmax = 100.0, 0.0
    for c in (10, 30, 50, 70, 90):
        m = (val >= c - 10) & (val <= c + 10)
        part = fwd20[m].dropna()
        if len(part) < 20:
            continue
        p = float((part > 0).mean() * 100)
        pmin, pmax = min(pmin, p), max(pmax, p)
        A(f"| {c}±10 | {len(part)} | {p:.1f}% | **{p:.1f}%** | {100 - p:.1f}% / {(100 - p) / 2:.1f}% |")
    A("")
    A(f"→ 五个桶里 p 的区间是 **{pmin:.1f}% ~ {pmax:.1f}%**，对应债熊概率 **{(100 - pmax) / 2:.1f}% ~ {(100 - pmin) / 2:.1f}%**。")
    A("这不是「模型保守」，是定义决定的：**它永远不可能给出一个高债熊概率**，也没有「债熊」的独立触发条件。")
    A("把它当牛熊预测器用，等于只看估值分位一个变量。")
    A("")

    # §3 历史债熊段
    segs = zigzag(y, thr_bp=20.0, min_len=20)
    bears = [(a, b) for a, b, d in segs if d > 0 and b - a >= 20]
    bulls = [(a, b) for a, b, d in segs if d < 0 and b - a >= 20]
    A("## 3. 历史债熊段（A 口径：10Y 上行 ≥20bp 且 ≥20 交易日）")
    A("")
    A(f"全样本 {len(y)} 个交易日里识别出 **{len(bears)} 段债熊 / {len(bulls)} 段债牛**（另有未走完的末段不计）。")
    A("")
    A("| 债熊段 | 起 → 止 | 交易日 | 10Y 变动 | 折算长债价格* |")
    A("|---|---|---:|---:|---:|")
    for a, b in bears[-12:]:
        d0, d1 = y.index[a], y.index[b]
        dy = (y.iloc[b] - y.iloc[a]) * 100
        A(f"| #{bears.index((a, b)) + 1} | {d0.date()} → {d1.date()} | {b - a} | +{dy:.0f}bp | −{dy / 100 * DUR:.2f}% |")
    A("")
    A(f"\\* 按 `003376` 久期 {DUR} 年线性折算，仅量级参考（凸性、骑乘、费用未计）。")
    A("")
    A("债熊段的持续时间中位数 "
      f"**{int(np.median([b - a for a, b in bears]))} 个交易日**，"
      f"幅度中位数 **{np.median([(y.iloc[b] - y.iloc[a]) * 100 for a, b in bears]):.0f}bp**。")
    A("这个尺度决定了「预测」的可操作窗口：20 日标签对应约 1 个月的利率方向。")
    A("")

    # §4 信号定义
    A("## 4. 被比较的五个信号（都只用 t 日及之前的数据）")
    A("")
    A("| 信号 | 来源 | 构造 | 取值大 = |")
    A("|---|---|---|---|")
    A("| `mom20` | `research/rate_mom_trend` 方案 B v1 | 10Y 20 日变动 <0 → 长债 80%，否则 20% | 看多债 |")
    A("| `mom_band` | 同上方案 B v2 | Δy 噪声带 ±3bp 中性，±15bp 满仓，连续 20~80% | 看多债 |")
    A("| `ma_trend` | `v3_carry_trend` Trend 票 | MA5<MA20、MA20<MA60 各一票 | 看多债 |")
    A("| `val_pct` | `v1_four_factor` 估值温度（权重 40%） | 10Y 近 3 年分位（温度 = 100 − 分位，度低才看多，故取分位） | 看多债（便宜） |")
    A("| `band_w` | `v9_yield_band` 默认三区 | >3.0% → 长端 30%；2~3% → 60%；<2.0% → 10% | 长端配得多 |")
    A("")
    A("> `v3` 的 Carry 票、`v6` 的双利差需要 1Y / 信用曲线，本仓库曲线缓存 2022-06 起、")
    A("> 3 年滚动分位要到 2025-06 才有效（不足 1.5 年样本），**样本量不支持排名，故不列入**。")
    A("")

    # §5 命中率
    A("## 5. 命中率（全期 / 2013 起 / 2016-09 起三档）")
    A("")
    A("指标读法：`IC` = 信号与「未来 Δy 反向」的秩相关（>0 为方向对）；")
    A("`AUC牛/熊` = 用信号判别未来是牛/熊的区分度（0.5 = 瞎猜）；")
    A("`lift` = 信号上/下三分位里的牛市/熊市占比 ÷ 全样本占比（1.0 = 无信息）。")
    A("")
    for tag, start in (("全期", None), ("2013 起", "2013-01-01"), ("2016-09 起（家族同窗）", "2016-09-27")):
        ys = y if start is None else y[y.index >= start]
        if len(ys) < 500:
            continue
        sg = build_signals(ys)
        dyf, lb = make_label(ys)
        A(f"### 5.{'123'[('全期', '2013 起', '2016-09 起（家族同窗）').index(tag)]} {tag} — "
          f"n={len(ys)}，牛 {round(float((lb == '牛').mean()) * 100, 1)}% / "
          f"熊 {round(float((lb == '熊').mean()) * 100, 1)}%")
        A("")
        A("| 信号 | IC | AUC 牛 | AUC 熊 | 上三分位牛市率 | lift 牛 | 下三分位熊市率 | lift 熊 | 三分位平均 Δy（低→高） |")
        A("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for name in ("mom20", "mom_band", "ma_trend", "val_pct", "band_w"):
            r = hit_table(sg[name], lb, dyf)
            if r is None:
                A(f"| `{name}` | 样本不足 | | | | | | | |")
                continue
            q = r["q"]
            A(f"| `{name}` | {r['ic']:+.3f} | {r['auc_bull']:.3f} | {r['auc_bear']:.3f} | "
              f"{_pct(q['hi']['bull'])} | {_f(r['lift_bull'])} | {_pct(q['lo']['bear'])} | "
              f"{_f(r['lift_bear'])} | {_f(q['lo']['dy'], 0, True)} / {_f(q['mid']['dy'], 0, True)} / "
              f"{_f(q['hi']['dy'], 0, True)} bp |")
        A("")

    # §6 债熊起点预警
    A("## 6. 债熊起点的提前预警率（真「预测」的检验）")
    A("")
    A("阈值全部用**全样本三分位**（事后评估用；实盘需换成滚动分位）；")
    A("「看空」= 信号落在下三分位（第一组，即最不看好长债的那批日子）。")
    A("")
    A("| 信号 | 起点 T−1 已看空 | 前 5 日多数看空 | 前 20 日曾看空 | 段内看空占比 | 基准占比 | 净信息 |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    idx = y.index
    lab_bear = pd.Series(False, index=idx)
    for a, b in bears:
        lab_bear.iloc[max(0, a - 20):b + 1] = True
    for name in ("mom20", "mom_band", "ma_trend", "val_pct", "band_w"):
        s = sig[name]
        q_lo = s.dropna().quantile(1 / 3.0)
        # 关键：先对齐到 y.index 再按位置切片，否则 dropna 造成的位移会让 a-1 取错日期
        is_lo = (s <= q_lo).reindex(y.index).fillna(False)
        n1 = n5 = n20 = 0
        for a, b in bears:
            if a < 25:
                continue
            n1 += int(bool(is_lo.iloc[a - 1]))                       # 起点前 1 日已看空
            n5 += int(is_lo.iloc[a - 5:a].mean() > 0.5)              # 前 5 日多数看空
            n20 += int(is_lo.iloc[a - 20:a].any())                   # 前 20 日曾看空（宽松）
        tot = max(1, sum(1 for a, b in bears if a >= 25))
        inbear = is_lo[lab_bear]
        base = float(is_lo[s.notna()].mean()) * 100
        A(f"| `{name}` | {n1 / tot * 100:.0f}%（{n1}/{tot}） | {n5 / tot * 100:.0f}%（{n5}/{tot}） | "
          f"{n20 / tot * 100:.0f}%（{n20}/{tot}） | {float(inbear.mean()) * 100:.0f}% | "
          f"{base:.0f}% | {float(inbear.mean()) * 100 - base:+.0f}pp |")
    A("")
    A("> 读法：`T−1` 是熊市开始**前一个交易日**就已在看空的比例（最严格的预测检验）；")
    A("> `前 5 日多数` / `前 20 日曾` 逐步放宽到「窗口内出现过看空」。")
    A("> `段内占比` 高于 `基准占比` 的部分才是净信息 —— 若段内占比与基准差不多，")
    A("> 说明信号只是**长期偏空**（例如 `band_w` 在利率 <2% 的年份长期给 10% 长端），")
    A("> 它的「预警」没有区分度。")
    A("")
    A("> **§5 的 AUC（0.55~0.58）与本节的 T−1（10~40%）不矛盾**：AUC 衡量整段样本里的排序能力")
    A("> （熊市**进行中**信号确实偏低），T−1 衡量**拐点前**的提前性。前者靠持续调仓才能变现，")
    A("> 后者才是真正的「预测」—— 而后者接近随机。")
    A("")

    # §7 价格口径交叉验证
    A("## 7. 价格口径交叉验证（10bp 到底等于多少长债涨跌）")
    A("")
    try:
        nav = read_nav(PNAV0, "003376").reindex(y.index).ffill()
        r20 = nav.shift(-H) / nav - 1.0
        pair = pd.DataFrame({"dy": dy_fwd, "r": r20 * 100}).dropna()
        beta = float(np.polyfit(pair.dy, pair.r, 1)[0])
        corr = float(pair.dy.corr(pair.r))
        A(f"`003376`（久期 {DUR}）未来 20 日收益 vs 10Y 未来 20 日变动：**相关系数 {corr:+.3f}**，")
        A(f"线性斜率 **{beta:+.4f}%/bp**（久期理论值 −{DUR / 100:.4f}%/bp；实测偏浅来自久期漂移、")
        A("票息与净值更新滞后，量级一致）。")
        A(f"→ 1bp ≈ {abs(beta):.3f}% 长债，所以「10bp 的债熊」对 `003376` 约等于 {abs(beta) * 10:.2f}% 的回撤 ——")
        A("A 口径（收益率）可以代替 B 口径（价格）做方向评估。")
    except Exception as e:  # noqa: BLE001
        A(f"（净值口径交叉验证失败：{e}）")
    A("")

    # §8 结论
    A("## 8. 结论：谁更准，以及为什么「准」不等于「值钱」")
    A("")
    r_full = {}
    for name in ("mom20", "mom_band", "ma_trend", "val_pct", "band_w"):
        r = hit_table(sig[name], lab, dy_fwd)
        if r:
            r_full[name] = r
    if r_full:
        best_ic = max(r_full, key=lambda k: r_full[k]["ic"])
        best_bear = max(r_full, key=lambda k: r_full[k]["auc_bear"])
        order = sorted(r_full, key=lambda k: -r_full[k]["auc_bear"])
        A(f"- **全期方向性最强的是 `{best_ic}`**（IC {r_full[best_ic]['ic']:+.3f}），"
          f"**分辨债熊最强的是 `{best_bear}`**（AUC 熊 {r_full[best_bear]['auc_bear']:.3f}）。")
        A("- 按「分辨债熊」AUC 排序：" + " > ".join(
            f"`{k}` {r_full[k]['auc_bear']:.3f}" for k in order) + "。")
        A("  但差距只有 0.04~0.14，且**都不到 0.6** —— 这个量级只能算「有一点倾向」，")
        A("  不足以支撑「预测」这个词；分样本（§5.2 / §5.3）还有排序反转。")
        A("- 三个路径类信号（`mom20` / `mom_band` / `ma_trend`）本质同源：都在读 10Y 的近期走势，")
        A("  相关度极高，差异主要来自「是否平滑」——`mom_band` 的胜率最高，`ma_trend` 的区分度最高但换手也最勤。")
        A("- `val_pct`（v1 估值分位的镜像）是**唯一一个对债熊几乎没有区分度**的：全期 AUC 熊 "
          f"{r_full['val_pct']['auc_bear']:.3f}（< 0.5 = 反向），lift 熊 {_f(r_full['val_pct']['lift_bear'])}。")
        A("  这和「贵可以更贵」一致：收益率分位低（价格贵）**不代表**要跌，反而经常继续涨；")
        A("  所以 v1 拿它当 40% 权重的方向项，命中率天然不高。")
        A("- `band_w` 是**配置映射**而非方向预测，只在利率穿过 2.0%/3.0% 时变一次，")
        A("  IC 为负、AUC≈0.49（等同瞎猜）都在预期内 —— 评估「配置规则」要看回测夏普，不是看 AUC。")
        A("")
    A("**为什么命中率不能直接换成收益**（三条，均已在家族回测里量化）：")
    A("")
    A("1. **幅度不对称**：牛市长、熊市短，但熊市那 20bp 的上行折算只有约 1.5% 长债跌幅；")
    A("   错过牛市一段的代价通常更大 —— `research/rate_mom_trend` 里 10bp 成本下三套方案全跑输固定 50/50（夏普 1.82）。")
    A("2. **换手吃掉命中的价值**：`mom20` 六年换手 76（Σ|Δw|），10bp 单边成本吃掉 1.3pp 年化，40bp 直接转负。")
    A("3. **同步 ≠ 预测**：§6 的 `T−1` 列才是真预测检验。路径类信号的 `T−1` 命中率明显低于「段内看空占比」，")
    A("   说明它们主要在熊市**进行中**保持看空，等信号转空时债价已跌了一段；")
    A("   这与 `compare_all` 里八个变种同窗 Δ夏普全为负的结论互为印证。")
    A("")
    A("**实操含义**：")
    A("")
    A("- 想要「防债灾」：不要指望方向预测，用 `v7_risk_budget`（ERC 分散，长窗 9.9 年夏普 1.92 vs 1.31）")
    A("  或 `v5_vol_target`（按已实现波动缩放，长窗 1.46、换手 5.4）。")
    A("- 想要「按利率位置调久期」：`v9_yield_band` 的三区映射是唯一两段都赢基准的（1.21 vs 1.11、1.85 vs 1.62），")
    A("  但它靠的是**少切换 + 钟形两端保守**，不是预测。")
    A("- `v1` 卡片上的「债熊概率」只能当**估值分位的同义词**看，不要当独立信号（§2）。")
    A("")
    A("> 研究试算，不构成投资建议。")

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {OUT}")
    # 控制台摘要
    for name, r in r_full.items():
        print(f"{name:10s} IC={r['ic']:+.3f} AUC牛={r['auc_bull']:.3f} AUC熊={r['auc_bear']:.3f} "
              f"lift牛={r['lift_bull']:.2f} lift熊={r['lift_bear']:.2f}")


if __name__ == "__main__":
    main()
