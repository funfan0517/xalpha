# -*- coding: utf-8 -*-
"""技术指标策略 · 每日「专属最优组合 × v20 波动层」仓位清单。

流程（每日收盘信号 → 次日收盘执行）：
  1. 每只标的用其**训练段 ≤2022-12-31** 选出的专属最优组合（`combo_per_leg` 18 种组合里
     按训练段夏普选一种）算出当日**策略仓位**；
  2. 每只标的按 `v20_vol_layer` 的 ER 自适应波动层算出当日**波动仓位**（逐标的 `TV_BY_LEG`）；
  3. 最终目标仓位：
     - 若该标的的专属最优组合**已经含有波动层**（`VL_ONLY / VL_FIX20 / *_VL`），
       则 **最终目标仓位 = 策略仓位**（不重复叠加）；
     - 若不含波动层（8 种方向组合），则 **最终目标仓位 = 策略仓位 × 该标的波动仓位**。

输出 `_daily_top5_report.md` 与 `_daily_top5.jsonl`：列出各标的的策略仓位、波动仓位、
最终目标仓位，按最终目标仓位降序排列，最终目标仓位 >0.2 的标 ★。

口径说明：
- 专属最优组合只在训练段选择，检验段不重选；波动层只借用 v20 的目标仓位序列，
  回测/选择口径与 `combo_per_leg` 一致（`base.backtest`：T+1、5bp、365 日历日）。
- v20 自身报告用 0.1% 成本与 252 日年化，数字不直接横比。
- 模拟结果，非投资建议。研究产物，**不进每日看板/调度**；若采纳需另行固化 daily 脚本
  （按 §9 纪律，须用户明确同意才上板）。

用法：python strategies/tech_indicators/research/daily_top5/_daily_top5.py
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))           # research/daily_top5
_RES = os.path.dirname(_HERE)                                # research
_TI = os.path.dirname(_RES)                                  # strategies/tech_indicators
_ROOT = os.path.dirname(os.path.dirname(_TI))                # 仓库根
for _p in (_ROOT, _TI, os.path.join(_RES, "strategy_compare")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pool  # noqa: E402
import _sig9 as S  # noqa: E402  strategy_compare 的 9 策略适配器（同一口径，勿另抄一份）

base = S.base
LABELS, BH = S.LABELS, S.BH
TRAIN_END = "2022-12-31"
FULL = ("1900-01-01", "9999-12-31")
TRAIN = ("1900-01-01", TRAIN_END)
TEST = ("2023-01-01", "9999-12-31")
MIN_DAYS = 60
WARMUP = base.WARMUP
OUT_MD = os.path.join(_HERE, "_daily_top5_report.md")
OUT_JSONL = os.path.join(_HERE, "_daily_top5.jsonl")
# 最终目标仓位标注阈值（>0.2 标 ★）
MARK_TH = 0.2
COMBO_NAMES = ["TOP1", "TOP2_AVG", "TOP3_AVG", "TOP3_W", "TOP2_OR",
               "TOP3_POS", "TOP3_ALL", "TOP3_MAJ",
               "VL_ONLY", "VL_FIX20",
               "TOP1_VL", "TOP2_AVG_VL", "TOP3_AVG_VL", "TOP3_W_VL", "TOP2_OR_VL",
               "TOP3_POS_VL", "TOP3_ALL_VL", "TOP3_MAJ_VL"]
# 已经包含波动层的组合：最终目标仓位不再乘 v20 波动仓位
VL_COMBOS = frozenset(c for c in COMBO_NAMES if "VL" in c)


def _win(eq, dates, trades, d0, d1):
    # base.backtest 的 eq 从 dates[WARMUP:] 起算，下标须与日期序列同起点
    dts = dates[WARMUP:]
    idx = [i for i, d in enumerate(dts) if d0 <= d <= d1]
    if len(idx) < MIN_DAYS:
        return None
    i0, i1 = idx[0], idx[-1]
    seg = np.asarray(eq[i0:i1 + 1], dtype=float)
    seg = seg / seg[0]
    tr = [t for t in trades if d0 <= t["entry_date"] <= d1]
    m = base._metrics(seg, tr, dates=dts[i0:i1 + 1])
    if m["vol"] < 1e-8:      # 纯货基直线的夏普无横比意义
        m["sharpe"] = 0.0
    return m


def _rank(res, bh, win):
    cand = []
    for lb in LABELS:
        m = res[lb].get(win)
        b = bh.get(win)
        if m is None or b is None:
            continue
        cand.append((lb, m["ann"] - b["ann"], m["sharpe"]))
    cand.sort(key=lambda x: (-x[1], -x[2]))
    return [x[0] for x in cand[:3]]


def _blend(sigs, top, delta, vl_ad, vl_fix):
    """与 combo_per_leg.py::_blend 同口径：对目标仓位序列合成，不在净值层合成。"""
    a, b, c = (sigs[x] for x in top)
    pos = [sigs[x] for x in top if delta.get(x, 0.0) > 0.0]
    n_pos = len(pos)
    if n_pos:
        votes = np.sum([(s > 0).astype(float) for s in pos], axis=0)
        all_vote = (votes >= n_pos).astype(float)
        maj_vote = (votes >= n_pos / 2.0).astype(float)
    else:
        all_vote = maj_vote = np.zeros(len(a), dtype=float)
    pos_avg = np.mean(pos, axis=0) if n_pos >= 2 else a
    top3_w = 0.5 * a + 0.25 * b + 0.25 * c
    top2_or = np.maximum(a, b)
    return {
        "TOP1": a,
        "TOP2_AVG": (a + b) / 2.0,
        "TOP3_AVG": (a + b + c) / 3.0,
        "TOP3_W": top3_w,
        "TOP2_OR": top2_or,
        "TOP3_POS": pos_avg,
        "TOP3_ALL": all_vote,
        "TOP3_MAJ": maj_vote,
        "VL_ONLY": vl_ad,                              # 纯 v20 自适应波动层，无方向
        "VL_FIX20": vl_fix,                            # 固定 TV20 对照
        "TOP1_VL": a * vl_ad,                          # 方向 × 波动层
        "TOP2_AVG_VL": (a + b) / 2.0 * vl_ad,
        "TOP3_AVG_VL": (a + b + c) / 3.0 * vl_ad,
        "TOP3_W_VL": top3_w * vl_ad,
        "TOP2_OR_VL": top2_or * vl_ad,
        "TOP3_POS_VL": pos_avg * vl_ad,
        "TOP3_ALL_VL": all_vote * vl_ad,
        "TOP3_MAJ_VL": maj_vote * vl_ad,
    }


def prepare():
    """逐标的：9 策略 sig + 训练段选专属最优组合 + 记录 v20 波动仓位序列。"""
    ind, lk = base.load()
    meta = {x["code"]: x for x in _pool.rows()}
    items = []
    for code, r in ind.items():
        if code not in lk:
            continue
        close = base._arr(lk[code]["close"])
        dates = lk[code]["dates"]
        if len(close) != len(dates) or len(close) <= WARMUP + MIN_DAYS:
            continue
        sigs = S.sig_set(close, r, code, dates)
        res = {}
        for lb, sig in sigs.items():
            if lb == BH:
                m, eq = base.backtest_bh(close, dates, code)
                tr = []
            else:
                m, eq, tr = base.backtest(close, sig, dates, code)
            res[lb] = {"m": m, "eq": eq}
            for wn, (d0, d1) in (("full", FULL), ("train", TRAIN), ("test", TEST)):
                res[lb][wn] = _win(eq, dates, tr, d0, d1)
        top3 = _rank(res, res[BH], "train")
        if len(top3) < 3:
            continue                       # 训练段不足（2023 后上市），与 combo_per_leg 同过滤
        delta_top3 = {lb: res[lb]["train"]["ann"] - res[BH]["train"]["ann"] for lb in top3}
        vl_ad = S.v20_vol(code, dates, adaptive=True)
        vl_fix = S.v20_vol(code, dates, adaptive=False)
        blends = _blend(sigs, top3, delta_top3, vl_ad, vl_fix)

        # 逐标的专属最优组合：只用训练段回测夏普选（年化次级），检验段不重选
        combo_train = {}
        for name, sig in blends.items():
            m, eq, tr = base.backtest(close, np.asarray(sig, float), dates, code)
            combo_train[name] = _win(eq, dates, tr, *TRAIN)
        ranked = [(name, m["sharpe"], m["ann"]) for name, m in combo_train.items() if m]
        ranked.sort(key=lambda x: (-x[1], -x[2], COMBO_NAMES.index(x[0])))
        if not ranked:
            continue
        combo_best, combo_sharpe, _ = ranked[0]

        items.append(dict(
            code=code, name=meta.get(code, {}).get("inner_name", code),
            theme=meta.get(code, {}).get("theme", "其他"),
            dates=dates, combo_best=combo_best,
            has_vl=combo_best in VL_COMBOS,
            combo_sig=np.asarray(blends[combo_best], float),
            vl=np.asarray(vl_ad, float),
            blends={k: np.asarray(v, float) for k, v in blends.items()},
            combo_sharpe_train=round(combo_sharpe, 4),
            combo_train={k: (round(v["sharpe"], 4), round(v["ann"], 4)) if v else None
                         for k, v in combo_train.items()}))
    if not items:
        raise RuntimeError("没有可分析的标的，检查行情库/池")
    return items


def main():
    items = prepare()
    cal = max(items, key=lambda x: len(x["dates"]))["dates"]
    cal_dt = pd.to_datetime(cal)
    t_last = len(cal) - 1
    asof = cal[-1]

    rows = []
    for it in items:
        dt = pd.to_datetime(it["dates"])
        strat = float(pd.Series(it["combo_sig"], index=dt)
                      .reindex(cal_dt).fillna(0.0).iloc[t_last])
        vol = float(pd.Series(it["vl"], index=dt)
                    .reindex(cal_dt).fillna(0.0).iloc[t_last])
        final = strat if it["has_vl"] else strat * vol
        rows.append(dict(code=it["code"], name=it["name"], theme=it["theme"],
                         combo_best=it["combo_best"], has_vl=bool(it["has_vl"]),
                         strategy_pos=strat, vol_pos=vol, final_pos=final,
                         marked=final > MARK_TH,
                         combo_sharpe_train=it["combo_sharpe_train"]))
    rows.sort(key=lambda x: (-x["final_pos"], -x["strategy_pos"], x["code"]))

    for r in rows:
        for k in ("strategy_pos", "vol_pos", "final_pos"):
            r[k] = round(r[k], 4)

    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(dict(asof=asof, pool_n=len(rows), threshold=MARK_TH,
                                rows=rows,
                                picks={r["code"]: r for r in rows},
                                rule="final = strategy_pos if has_vl else strategy_pos * vol_pos"),
                           ensure_ascii=False) + "\n")

    marked = [r for r in rows if r["marked"]]
    L = [
        "# 技术指标策略 · 每日「专属最优组合 × v20 波动层」仓位清单", "",
        f"> 由 `strategies/tech_indicators/research/daily_top5/_daily_top5.py` 生成（{asof}）。",
        f"> {len(rows)} 只标的（第三类池，2023 后上市无训练段的剔除）· "
        "信号 T 日收盘出、T+1 收盘成交 · 仓位阈值：最终目标仓位 >0.2 标 ★。", "",
        "## 0. 规则", "",
        "1. **策略仓位**：每只标的用训练段 ≤2022-12-31 从 `combo_per_leg` 18 种组合里"
        "按训练段回测夏普选出的专属最优组合，取当日目标仓位。",
        "2. **波动仓位**：每只标的用 `v20_vol_layer` 的 ER 自适应波动层"
        "（逐标的 `TV_BY_LEG` + ER20 0.40/0.30 滞回 + vol20 + 10pp/5日死区）算当日目标仓位。",
        "3. **最终目标仓位**：若专属最优组合已含波动层（`VL_ONLY / VL_FIX20 / *_VL`），"
        "最终目标仓位 = 策略仓位；否则 最终目标仓位 = 策略仓位 × 该标的波动仓位。", "",
        "## 1. 今日仓位（" + asof + " 收盘信号 → 次日收盘执行）", "",
        "| 排名 | 代码 | 名称 | 主题 | 专属最优组合 | 含波动层 | 策略仓位 | 波动仓位 | 最终目标仓位 | 标记 |",
        "|---:|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for i, r in enumerate(rows, 1):
        mark = "★ >0.2" if r["marked"] else ""
        L.append(f"| {i} | {r['code']} | {r['name']} | {r['theme']} | {r['combo_best']} | "
                 f"{'是' if r['has_vl'] else '否'} | {r['strategy_pos']:.3f} | "
                 f"{r['vol_pos']:.3f} | {r['final_pos']:.3f} | {mark} |")
    L += ["", f"最终目标仓位 >0.2 的标的共 **{len(marked)}** 只"
          + ("：" + "、".join(f"{r['name']}({r['code']})" for r in marked) if marked else "。"), "",
          "## 2. 边界与读法", "",
          "- 专属最优组合只在训练段选择，检验段不重选；v20 波动层只借用目标仓位序列。",
          "- 组合口径引用 `v20_vol_layer`（逐标的 `TV_BY_LEG`），但本清单不做新旧方案横比；"
          "回测/选择仍走 `base.backtest`（T+1、5bp、365 日历日），与 v20 自身 0.1% 成本/"
          "252 日年化报告不可直接横比。",
          "- 机械规则输出，非投资建议。研究产物，**不进每日看板/调度**；"
          "若采纳为每日流程，需另行固化脚本并经用户同意上板（§9 纪律）。", ""]

    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L))
    print(f"[top5 仓位] {len(rows)} 只标的 · 最终目标仓位 >{MARK_TH} 共 {len(marked)} 只 · "
          f"报告 -> {OUT_MD}")
    print(f"[top5 仓位] 明细 -> {OUT_JSONL}")


if __name__ == "__main__":
    main()
