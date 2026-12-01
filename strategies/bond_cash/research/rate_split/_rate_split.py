# -*- coding: utf-8 -*-
"""V7 的利率腿拆成长 / 中 / 短三档，扫描最优比例。

背景
----
v7 的利率腿现在是 `003376` 35% + `001512` 65% 固定（`rule.CFG["rate_mix"]`），
设计时刻意不拆——怕「把 3 只利率债拆开算 = 偷偷做久期择时」。
本次把利率腿换成三档：

    长 `003376`（7-10 国开，久期 7.68）
    中 `001512`（3-5 国债，久期 ≈3.7）
    短 `002864`（广发安泽短债 A，久期 <1）

**ERC 仍在门派层（利率 / 信用 / 转债）求解**，利率腿内部按固定比例合成一条腿后
再进 ERC —— 所以这不是「让 ERC 做久期择时」，而是「给利率腿一个更细的静态结构」。
比例变了会改变利率腿的波动，ERC 的权重会随之变化，这一点在每组里都重算。

口径：与 v7 完全一致（60 日协方差 + 0.30 收缩、约束 rate≥50%/credit≤50%/conv≤16.7%、
月末调仓、T+1 承担、单边 10bp、rf 1.40%、窗口 2016-09 起）。

用法: python strategies/bond_cash/research/rate_split/_rate_split.py
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESEARCH = os.path.dirname(_HERE)
_BC = os.path.dirname(_RESEARCH)
_V7 = os.path.join(_BC, "v7_risk_budget")
OUT = os.path.join(_HERE, "_rate_split.md")

for _p in (_V7,):
    while _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)
for _m in ("rule", "data", "engine"):
    sys.modules.pop(_m, None)

import rule      # noqa: E402
import data      # noqa: E402
import engine    # noqa: E402

CFG = rule.CFG
LONG, MID, SHORT = "003376", "001512", "002864"
CREDIT, CONV = CFG["credit_leg"], CFG["conv_leg"]
FEE = CFG["fee_side"]


# ------------------------------------------------------------------ 数据
def load_all():
    codes = [LONG, MID, SHORT, CREDIT, CONV]
    navs = {}
    for c in codes:
        try:
            navs[c] = data.load_nav(c)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] {c} 失败 {type(exc).__name__}: {exc}")
    # 002864 不在 v7 universe 里，缓存缺时回退家族 v0 缓存
    if SHORT not in navs:
        fam = os.path.join(_BC, "data", "_nav_cache.json")
        with io.open(fam, encoding="utf-8") as f:
            d = json.load(f)["series"][SHORT]
        navs[SHORT] = pd.Series(d["tot"], index=pd.to_datetime(d["dates"])).astype(float).sort_index()
    idx = navs[LONG].index
    for c in codes:
        idx = idx.union(navs[c].index)
    px = pd.DataFrame({c: navs[c].reindex(idx).ffill() for c in codes}, index=idx).dropna()
    return px


def run(rets, start):
    """与 engine.backtest 同口径：ERC 权重 shift(1)、按 Σ|Δw| 计成本。"""
    w = engine.build_weights(rets).shift(1).ffill().bfill()
    gross = (w.values * rets.values).sum(axis=1)
    turn = np.abs(np.diff(w.values, axis=0)).sum(axis=1)
    net = pd.Series(gross - np.concatenate([[0.0], turn * FEE]), index=rets.index)
    m = engine.metrics(net[net.index >= start])
    m["turn"] = float(pd.Series(np.concatenate([[0.0], turn]), index=rets.index)
                      .reindex(net.index[net.index >= start]).sum())
    m["avg_rate"] = float(w[engine.BLOCKS[0]][w.index >= start].mean())
    m["calmar"] = m["cagr"] / abs(m["mdd"]) if abs(m["mdd"]) > 1e-9 else float("nan")
    return m


def main():
    px = load_all()
    r = px.pct_change().dropna()
    credit = r[CREDIT]
    conv = r[CONV]

    grid_l = [0.0, 0.10, 0.20, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    grid_s = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
    start0 = r.index[min(CFG["warmup"], len(r) - 1)]
    cache = {}

    def eval_combo(L, M, S):
        key = (round(L, 4), round(M, 4), round(S, 4))
        if key in cache:
            return cache[key]
        rate = L * r[LONG] + M * r[MID] + S * r[SHORT]
        rets = pd.DataFrame({"rate": rate, "credit": credit, "conv": conv}).dropna()
        start = rets.index[min(CFG["warmup"], len(rets) - 1)]
        m = run(rets, start)
        out = dict(L=key[0], M=key[1], S=key[2], **m)
        cache[key] = out
        return out

    combos = [(round(L, 2), round(1 - L - S, 2), round(S, 2))
              for L in grid_l for S in grid_s if L + S <= 1 + 1e-9]
    rows = [eval_combo(L, M, S) for L, M, S in combos]
    df = pd.DataFrame(rows)

    base = pd.Series(eval_combo(0.35, 0.65, 0.0))
    best_sh = df.sort_values("sharpe", ascending=False).iloc[0]
    best_ca = df.sort_values("calmar", ascending=False).iloc[0]
    # 可执行口径：年化不低于现状（容许 0.05pp 误差）的前提下，夏普最高
    cand_same = df[df.cagr >= base.cagr - 0.05].sort_values("sharpe", ascending=False)
    best_same = cand_same.iloc[0] if not cand_same.empty else best_sh

    L = []
    A = L.append
    A("# V7 利率腿：长 / 中 / 短久期拆分与最优比例")
    A("")
    A("> 由 `strategies/bond_cash/research/rate_split/_rate_split.py` 生成，**研究试算，不进每日操作报告**。")
    A(f"> 窗口 {r.index[CFG['warmup']]:%Y-%m-%d} ~ {r.index[-1]:%Y-%m-%d}（{len(r) - CFG['warmup']} 交易日）；"
      "ERC 仍在门派层、利率腿内部按固定比例合成；月末调仓、单边 10bp、rf 1.40%。")
    A("")
    A("三档：长 `003376`（7-10 国开，久期 7.68）/ 中 `001512`（3-5 国债，久期 ≈3.7）/ "
      "短 `002864`（短债 A，久期 <1）。")
    A("")
    A("---")
    A("")
    A("## 1. 原口径与极端对照")
    A("")
    A("| 长:中:短 | 年化 | 波动 | 夏普 | 最大回撤 | 卡玛 | 平均利率腿 | 换手 |")
    A("|---|---:|---:|---:|---:|---:|---:|---:|")
    picks = [
        ("**原 35:65:0**（2026-11-30 前）", 0.35, 0.65, 0.0),
        ("纯长 100:0:0", 1.0, 0.0, 0.0),
        ("纯中 0:100:0", 0.0, 1.0, 0.0),
        ("纯短 0:0:100", 0.0, 0.0, 1.0),
        ("三档等权 33:33:33", 1 / 3, 1 / 3, 1 / 3),
    ]
    for name, l_, m_, s_ in picks:
        x = eval_combo(l_, m_, s_)
        A(f"| {name} | {x['cagr']:+.2f}% | {x['vol']:.2f}% | **{x['sharpe']:.2f}** | "
          f"{x['mdd']:+.2f}% | {x['calmar']:.2f} | {x['avg_rate']*100:.0f}% | {x['turn']:.1f} |")
    A("")

    A("## 2. 全网格（夏普）")
    A("")
    A("行 = 长端占比，列 = 短端占比，中端 = 1 − 长 − 短（空格 = 该组合不存在）。")
    A("")
    A("| 长 \\ 短 | " + " | ".join(f"{s*100:.0f}%" for s in grid_s) + " |")
    A("|---|" + "---:|" * len(grid_s))
    for l_ in grid_l:
        cells = []
        for s_ in grid_s:
            m_ = round(1 - l_ - s_, 2)
            if m_ < -1e-9:
                cells.append("")
                continue
            d = df[(df.L.sub(round(l_, 2)).abs() < 1e-9) & (df.S.sub(round(s_, 2)).abs() < 1e-9)]
            cells.append(f"{d.iloc[0].sharpe:.2f}" if not d.empty else "")
        A(f"| **{l_*100:.0f}%** | " + " | ".join(cells) + " |")
    A("")

    A("## 3. 三个「最优」口径")
    A("")
    A("| 口径 | 长:中:短 | 夏普 | 年化 | 波动 | 回撤 | 卡玛 | 换手 |")
    A("|---|---|---:|---:|---:|---:|---:|---:|")
    A(f"| **① 夏普最高**（会牺牲收益） | {best_sh.L*100:.0f}:{best_sh.M*100:.0f}:{best_sh.S*100:.0f} | "
      f"**{best_sh.sharpe:.2f}** | {best_sh.cagr:+.2f}% | {best_sh.vol:.2f}% | {best_sh.mdd:+.2f}% | "
      f"{best_sh.calmar:.2f} | {best_sh.turn:.1f} |")
    A(f"| **② 年化不降 + 夏普最高**（推荐） | {best_same.L*100:.0f}:{best_same.M*100:.0f}:"
      f"{best_same.S*100:.0f} | **{best_same.sharpe:.2f}** | {best_same.cagr:+.2f}% | "
      f"{best_same.vol:.2f}% | {best_same.mdd:+.2f}% | {best_same.calmar:.2f} | {best_same.turn:.1f} |")
    A(f"| ③ 卡玛最高 | {best_ca.L*100:.0f}:{best_ca.M*100:.0f}:{best_ca.S*100:.0f} | "
      f"{best_ca.sharpe:.2f} | {best_ca.cagr:+.2f}% | {best_ca.vol:.2f}% | {best_ca.mdd:+.2f}% | "
      f"**{best_ca.calmar:.2f}** | {best_ca.turn:.1f} |")
    A(f"| — 原口径 35:65:0（2026-11-30 前） | 35:65:0 | {base.sharpe:.2f} | {base.cagr:+.2f}% | "
      f"{base.vol:.2f}% | {base.mdd:+.2f}% | {base.calmar:.2f} | {base.turn:.1f} |")
    A("")
    A("> ② 的定义：在 `年化 ≥ 原口径 − 0.05pp` 的约束下取夏普最高。")
    A("> ① 的短端会顶到网格上界，说明样本内「短端越多夏普越高」，但那是拿年化换波动，不适合当推荐。")
    A("")
    A("> ✅ **已落地**：2026-11-30 用户指令，口径② 写入 `strategies/bond_cash/v7_risk_budget/rule.py`"
      "（`rate_mix = {\"003376\": 0.40, \"002864\": 0.60}`），V7 之后按 40/0/60 执行；"
      "口径① 未采用。")
    A("")
    if best_sh.S >= max(grid_s) - 1e-9 or best_sh.L >= max(grid_l) - 1e-9:
        A(f"> ⚠ **① 落在网格边界**（短 {best_sh.S:.0%} / 长 {best_sh.L:.0%}），"
          "说明样本内「短端更多」仍单调改善。这是低波动算术优势的延续，")
        A("> 边界解通常意味着再往外推会更好 —— 也就是过拟合，不能直接采用；见 §4/§5。")
        A("")
    A("Top 10（按夏普）：")
    A("")
    A("| # | 长:中:短 | 年化 | 波动 | 夏普 | 回撤 | 卡玛 | 平均利率腿 |")
    A("|---:|---|---:|---:|---:|---:|---:|---:|")
    for i, (_, x) in enumerate(df.sort_values("sharpe", ascending=False).head(10).iterrows(), 1):
        A(f"| {i} | {x.L*100:.0f}:{x.M*100:.0f}:{x.S*100:.0f} | {x.cagr:+.2f}% | {x.vol:.2f}% | "
          f"**{x.sharpe:.2f}** | {x.mdd:+.2f}% | {x.calmar:.2f} | {x.avg_rate*100:.0f}% |")
    A("")

    # 分段
    A("## 4. 分段稳健性（原口径 vs 三口径）")
    A("")
    A("| 区间 | 方案 | 年化 | 波动 | 夏普 | 回撤 | 卡玛 |")
    A("|---|---|---:|---:|---:|---:|---:|")
    segs = [("2016-09~2020-12", None, pd.Timestamp("2020-12-31")),
            ("2021-01~至今", pd.Timestamp("2021-01-01"), None)]
    cand = [("原 35:65:0", 0.35, 0.65, 0.0),
            (f"① 夏普最高 {best_sh.L*100:.0f}:{best_sh.M*100:.0f}:{best_sh.S*100:.0f}",
             best_sh.L, best_sh.M, best_sh.S),
            (f"② 推荐 {best_same.L*100:.0f}:{best_same.M*100:.0f}:{best_same.S*100:.0f}",
             best_same.L, best_same.M, best_same.S)]
    for tag, s0, s1 in segs:
        for name, l_, m_, s_ in cand:
            rate = l_ * r[LONG] + m_ * r[MID] + s_ * r[SHORT]
            rets = pd.DataFrame({"rate": rate, "credit": credit, "conv": conv}).dropna()
            w = engine.build_weights(rets).shift(1).ffill().bfill()
            gross = (w.values * rets.values).sum(axis=1)
            turn = np.abs(np.diff(w.values, axis=0)).sum(axis=1)
            net = pd.Series(gross - np.concatenate([[0.0], turn * FEE]), index=rets.index)
            net = net[net.index >= rets.index[CFG["warmup"]]]
            if s0 is not None:
                net = net[net.index >= s0]
            if s1 is not None:
                net = net[net.index <= s1]
            m = engine.metrics(net)
            ca = m["cagr"] / abs(m["mdd"]) if abs(m["mdd"]) > 1e-9 else float("nan")
            A(f"| {tag} | {name} | {m['cagr']:+.2f}% | {m['vol']:.2f}% | **{m['sharpe']:.2f}** | "
              f"{m['mdd']:+.2f}% | {ca:.2f} |")
    A("")

    A("## 5. 结论")
    A("")
    A(f"- **已采用 ②（2026-11-30 写入 `v7_risk_budget/rule.py`）**：长 {best_same.L:.0%} / "
      f"中 {best_same.M:.0%} / 短 {best_same.S:.0%}。"
      f"夏普 {base.sharpe:.2f} → **{best_same.sharpe:.2f}**，年化 {base.cagr:+.2f}% → "
      f"{best_same.cagr:+.2f}%（差 {best_same.cagr - base.cagr:+.2f}pp，在容忍内），"
      f"回撤 {base.mdd:+.2f}% → **{best_same.mdd:+.2f}%**，卡玛 {base.calmar:.2f} → "
      f"**{best_same.calmar:.2f}**。这是「几乎不牺牲收益把波动压下去」，不是加杠杆。")
    A(f"- **① 只是样本内上界，不是推荐**：长 {best_sh.L:.0%} / 中 {best_sh.M:.0%} / 短 {best_sh.S:.0%} "
      f"的夏普 {best_sh.sharpe:.2f} 更高，但年化掉到 {best_sh.cagr:+.2f}%"
      f"（比原口径少 {base.cagr - best_sh.cagr:.2f}pp），且短端顶到网格上界 70%——边界解 = 过拟合信号。")
    A(f"- **中端（3-5 年）最容易被替代**：既没有长端的久期弹性、也没有短端的防守，"
      f"在 ② 里被压到 {best_same.M:.0%}。长端留 {best_same.L:.0%} 是为了保住年化，不是为提高夏普。")
    A(f"- 网格夏普区间 **{df.sharpe.min():.2f} ~ {df.sharpe.max():.2f}**，短端比例与夏普基本单调正相关"
      "（低波动算术优势）。这条单调性只在这段债牛样本里成立，别外推。")
    A(f"- **必须同时看年化**：纯短（0:0:100）夏普 {eval_combo(0.0, 0.0, 1.0)['sharpe']:.2f} 更高，"
      f"但年化只有 {eval_combo(0.0, 0.0, 1.0)['cagr']:+.2f}% —— 那是「少赚」换来的平稳，不是免费的；"
      "且短端换手显著更高（见 §1 换手列），扣真实申赎费后差距会缩小。")
    A("- **不要外推**：这段样本含 2016-17 债熊与 2022 赎回潮，但整体仍是债牛；")
    A("  「短端越多越好」的结论要用 2025 那种债熊段单独复核，且要扣申赎费与赎回 T+1 到账的摩擦。")
    A("")
    A("> 研究试算，不构成投资建议。")

    os.makedirs(_HERE, exist_ok=True)
    with io.open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[ok] {OUT}")
    print(f"base 35/65/0 sh={base.sharpe:.2f} cagr={base.cagr:+.2f} mdd={base.mdd:+.2f}")
    print(f"best  L/M/S={best_sh.L:.2f}/{best_sh.M:.2f}/{best_sh.S:.2f} "
          f"sh={best_sh.sharpe:.2f} cagr={best_sh.cagr:+.2f} mdd={best_sh.mdd:+.2f}")
    print(f"same  L/M/S={best_same.L:.2f}/{best_same.M:.2f}/{best_same.S:.2f} "
          f"sh={best_same.sharpe:.2f} cagr={best_same.cagr:+.2f} mdd={best_same.mdd:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
