# -*- coding: utf-8 -*-
"""V18 全池 54 只逐标的横截面回测（供 compare_all.py 的 A 表）。

与 `backtest.py` 的区别：
- `backtest.py` = **七腿目标带组合**（策略本体，B 表读它）
- 本脚本 = **54 只逐标的独立跑**，每只按 v18 规则给「带内仓位 0/50/100%」，
  单票满仓、T+1 开盘成交，输出逐票一行，用于与家族其它变种做横截面中位数对比。

口径（2026-12-11 家族统一）：单边 5bp、空仓货基 1.40%、年化/波动/夏普按 365 日历日、
第 61 根起。**注意**：v18 的成交仍是 T+1 开盘（规则需要开盘价），A 表会标注。

产物：`backtest/_v18_pool_bt.jsonl`、`backtest/_v18_pool_bt.md`。
用法：`python strategies/tech_indicators/v18_volume_notes/backtest_pool.py`
"""
import io
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import ohlcv                                  # noqa: E402
import vol_notes as vn                        # noqa: E402

sys.path.insert(0, os.path.dirname(_HERE))
import _pool                                  # noqa: E402

NAME_OF = {r["code"]: r.get("name") or r.get("inner_name") or r["code"]
           for r in _pool.rows()}

OUTDIR = os.path.join(_HERE, "backtest")
JSONL = os.path.join(OUTDIR, "_v18_pool_bt.jsonl")
MD = os.path.join(OUTDIR, "_v18_pool_bt.md")


def _bh(df, idx):
    s = df["close"].astype(float)
    s = s / s.iloc[0]
    return s.reindex(idx).ffill()


def one(code):
    df = ohlcv.frame_code(code)
    sim = vn.state_series(df, code)
    nav, ret, w, _ = vn.run_leg(sim["mult"], df.loc[sim.index])
    if len(nav) <= 61:
        return None
    nav = nav.iloc[60:]
    ret = ret.reindex(nav.index).fillna(0.0)
    w = w.reindex(nav.index).fillna(0.0)
    bh = _bh(df, nav.index)
    m, b = vn.perf(nav), vn.perf(bh)
    ts = vn.trade_stats(ret, w)
    return dict(kind="row", strategy="v18", code=code,
                name=NAME_OF.get(code, code),
                start=str(nav.index[0].date()), end=str(nav.index[-1].date()),
                ann=round(m["ann"], 4), mdd=round(m["mdd"], 4),
                sharpe=round(m.get("sharpe", 0.0), 3),
                expo=round(float(np.mean(w)), 3),
                trades=int(ts.get("n", 0)), win=round(float(ts.get("win_rate", 0.0)), 4),
                bh_ann=round(b["ann"], 4), bh_mdd=round(b["mdd"], 4))


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rows, fails = [], {}
    for code in ohlcv.POOL_CODES:
        try:
            r = one(code)
            if r:
                rows.append(r)
        except Exception as exc:  # noqa: BLE001
            fails[code] = f"{type(exc).__name__}: {exc}"

    # 54 只等权组合（B 表用；逐票收益等权，未投部分已由 run_leg 计货基）
    navs = []
    for r in rows:
        try:
            df = ohlcv.frame_code(r["code"])
            sim = vn.state_series(df, r["code"])
            nav, ret, _, _ = vn.run_leg(sim["mult"], df.loc[sim.index])
            navs.append(ret.reindex(nav.index).iloc[60:].rename(r["code"]))
        except Exception:  # noqa: BLE001
            continue
    pool = None
    if navs:
        ret = navs[0].to_frame()
        for s in navs[1:]:
            ret = ret.join(s, how="outer")
        rp = ret.mean(axis=1).fillna(0.0)
        navp = (1.0 + rp).cumprod()
        mp = vn.perf(navp)
        pool = dict(kind="pool_all", strategy="v18", name="54 只等权（逐票 v18 规则）",
                    start=str(navp.index[0].date()), end=str(navp.index[-1].date()),
                    ann=round(mp["ann"], 4), mdd=round(mp["mdd"], 4),
                    sharpe=round(mp.get("sharpe", 0.0), 3), n=len(navs))

    with io.open(JSONL, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if pool:
            f.write(json.dumps(pool, ensure_ascii=False) + "\n")

    anns = [r["ann"] for r in rows]
    L = ["# V18 全池 54 只逐标的回测（A 表口径）", "",
         "> 由 `backtest_pool.py` 生成。每只独立跑 v18 规则、单票满仓、T+1 开盘成交；",
         "> 单边 5bp + 空仓货基 1.40% + 365 日历日；第 61 根起。", "",
         f"> 有效 {len(rows)} 只 · 中位年化 {np.median(anns) * 100:+.2f}% · "
         f"失败 {len(fails)} 只"
         + (f"（{', '.join(sorted(fails))}）" if fails else ""), "",
         "| 代码 | 名称 | 区间 | 年化 | 回撤 | 夏普 | 曝光 | 笔数 | 胜率 | 买入持有 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda x: -x["ann"]):
        L.append(f"| `{r['code']}` | {r['name']} | {r['start']}~{r['end']} | "
                 f"{vn.fmt_pct(r['ann'])} | {vn.fmt_pct(r['mdd'])} | {r['sharpe']:.2f} | "
                 f"{vn.fmt_pct(r['expo'], 0)} | {r['trades']} | {vn.fmt_pct(r['win'], 1)} | "
                 f"{vn.fmt_pct(r['bh_ann'])} / {vn.fmt_pct(r['bh_mdd'])} |")
    if pool:
        L += ["", f"> 54 只等权组合：年化 {vn.fmt_pct(pool['ann'])} / "
                  f"回撤 {vn.fmt_pct(pool['mdd'])} / 夏普 {pool['sharpe']:.2f}（{pool['n']} 只）"]
    L += ["", "**模拟结果，非投资建议。**"]
    with io.open(MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print(f"有效 {len(rows)} 只 · 中位年化 {np.median(anns) * 100:+.2f}% · 失败 {len(fails)}")
    for c, e in sorted(fails.items()):
        print(f"  [失败] {c}: {e}")
    print(f"-> {JSONL}")
    print(f"-> {MD}")


if __name__ == "__main__":
    main()
