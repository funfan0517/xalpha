# -*- coding: utf-8 -*-
"""v22 每日操作 · 第三类 A 股行业主题 ETF · BOLL20/2 + RSI20 超跌均值回归。

逐标的给出今日动作（买入 / 卖出 / 持有 / 空仓，信号 T+1 收盘成交），
并**标记「年化差」为正（策略跑赢躺平）的标的**（★）。

产物：
  - daily/_v22_daily.json   机器可读（顶层 as_of/summary/legs/edge_positive）
  - daily/_v22_daily.md     人读的操作菜单

用法：
  python strategies/tech_indicators/v22_boll_rsi_reversion/daily/_v22_daily.py
  python .../_v22_daily.py --no-refresh     # 跳过联网刷新，只读本地库

机械规则输出，非投资建议。
"""
import argparse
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

_HERE = os.path.dirname(os.path.abspath(__file__))
_V22 = os.path.dirname(_HERE)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(_V22)))
_DATA = os.path.join(_ROOT, "data", "tools")
for _p in (_V22, _DATA):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as _data      # noqa: E402
import engine             # noqa: E402

OUT_MD = os.path.join(_HERE, "_v22_daily.md")
OUT_JSON = os.path.join(_HERE, "_v22_daily.json")
ORDER = {"买入": 0, "卖出": 1, "持有": 2, "空仓": 3}


def _edge(code, s):
    """年化差 = 策略年化 − 买入持有年化（同 backtest 逐票口径，首笔成交起）。"""
    tk, nk = engine.simulate({code: s})
    if tk:
        d0 = min(pd.Timestamp(t["entry_date"]) for t in tk)
        nk = nk.loc[nk.index >= d0]
        bhk = (s / s.iloc[0]).reindex(nk.index).ffill()
    else:
        bhk = s / s.iloc[0]
    return engine.perf(nk)["ann"], engine.perf(bhk)["ann"], len(tk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-refresh", action="store_true", help="跳过联网刷新")
    args = ap.parse_args()

    if not args.no_refresh:
        try:
            import _refresh_data  # noqa: PLC0415
            latest, fails = _refresh_data.ensure_fresh()
            if fails:
                print(f"  [warn] refresh fails: {fails}")
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] 行情刷新失败，改用本地库: {type(exc).__name__}: {exc}")

    d = _data.load()
    legs = []
    for code, s in d.items():
        s = s.astype("float64").dropna()
        st = engine.latest_state(code, s)
        st_ann, bh_ann, n_tr = _edge(code, s)
        edge = st_ann - bh_ann
        legs.append(dict(
            code=code, theme=_data.META[code]["theme"], name=_data.META[code]["name"],
            state=st["state"], action=st["action"], pctb=st["pctb"], rsi=st["rsi"],
            hold_days=st["hold_days"], entry_date=st["entry_date"], entry_px=st["entry_px"],
            ret_since_entry=st["ret_since_entry"], trades=n_tr,
            strategy_ann=round(st_ann, 4), bh_ann=round(bh_ann, 4),
            edge_ann=round(edge, 4), edge_positive=bool(edge > 0),
        ))

    as_of = max(s.index[-1] for s in d.values()).strftime("%Y-%m-%d")
    cnt = {k: sum(1 for x in legs if x["action"] == k) for k in ORDER}
    pos_edge = [x for x in legs if x["edge_positive"]]
    legs_sorted = sorted(legs, key=lambda x: (ORDER[x["action"]], -x["edge_ann"], x["code"]))

    doc = dict(
        as_of=as_of, variant="v22", caliber="优化版 RSI20 / 无止损",
        pool="README 第三类 A 股行业主题（31 只场内 ETF）",
        summary=dict(n=len(legs), buy=cnt["买入"], sell=cnt["卖出"], hold=cnt["持有"],
                     flat=cnt["空仓"], edge_pos=len(pos_edge), edge_neg=len(legs) - len(pos_edge)),
        legs=legs_sorted,
        edge_positive=[x["code"] for x in pos_edge],
        note="信号 T 日收盘判定、T+1 收盘成交；★ = 年化差为正（策略跑赢躺平）。非投资建议。",
    )
    with io.open(OUT_JSON, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)

    def _pct(x):
        return "—" if x is None or not np.isfinite(x) else f"{x:+.2%}"

    def _pp(x):
        return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.2f}pp"

    L = [
        f"# v22 每日操作 · 第三类 A 股行业主题 ETF（数据日 {as_of}）", "",
        f"> 口径：**{doc['caliber']}**（BOLL20/2 + `%b<0.1` 且 `RSI20<30` 买入；"
        f"`%b>0.9` 或 `RSI20>70` 卖出；不设止损、90 根超时）。"
        f"信号 T 日收盘判定、**T+1 收盘成交**。机械规则输出，非投资建议。", "",
        f"**今日汇总**：买入 {cnt['买入']} · 卖出 {cnt['卖出']} · 持有 {cnt['持有']} · "
        f"空仓 {cnt['空仓']}；**★ 跑赢躺平 {len(pos_edge)}/{len(legs)} 只**。", "",
        "## ★ 年化差为正（策略跑赢躺平）的标的", "",
    ]
    if pos_edge:
        for x in sorted(pos_edge, key=lambda z: -z["edge_ann"]):
            L.append(f"- ★ **{x['theme']}** `{x['code']}` · 年化差 {_pp(x['edge_ann'])}"
                     f"（策略 {_pct(x['strategy_ann'])} vs 持有 {_pct(x['bh_ann'])}）"
                     f" · 今日 **{x['action']}**")
    else:
        L.append("- （无）")
    L += [
        "", "## 今日操作（动作固定为 买入 / 卖出 / 持有 / 空仓）", "",
    ]
    for k in ORDER:
        xs = [x for x in legs_sorted if x["action"] == k]
        if not xs:
            continue
        names = "、".join(f"{'★' if x['edge_positive'] else ''}{x['theme']}({x['code']})" for x in xs)
        L.append(f"- **{k}（{len(xs)}）**：{names}")
    L += [
        "", "## 全部标的明细", "",
        "| ★ | 主题 | 代码 | 笔数 | 状态 | 动作 | %b | RSI20 | 持仓天 | 浮盈 | 策略年化 | 持有年化 | 年化差 |",
        "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for x in legs_sorted:
        pctb = "—" if x["pctb"] is None else f"{x['pctb']:.3f}"
        rsi = "—" if x["rsi"] is None else f"{x['rsi']:.1f}"
        hold = x["hold_days"] if x["state"] == "hold" else "—"
        fl = _pct(x["ret_since_entry"]) if x["ret_since_entry"] is not None else "—"
        L.append(f"| {'★' if x['edge_positive'] else ''} | {x['theme']} | `{x['code']}` | "
                 f"{x['trades']} | {'持有' if x['state'] == 'hold' else '空仓'} | {x['action']} | "
                 f"{pctb} | {rsi} | {hold} | {fl} | "
                 f"{_pct(x['strategy_ann'])} | {_pct(x['bh_ann'])} | {_pp(x['edge_ann'])} |")
    L += [
        "", "## 读法", "",
        "- **★** = 全历史回测里「策略年化 − 买入持有年化」为正，即这条规则在该标的上跑赢躺平；",
        "  没有 ★ 的标的说明历史上超跌反弹跑不赢直接持有，交易它主要是**降低回撤/踏空风险**的权衡。",
        "- 动作 买入/卖出 都是**今日收盘信号、次日收盘成交**；持有/空仓为当前状态。",
        "- 组合层最多 15 只等权；今日若买入超过 15 只，次日按入场 `%b` 取最强 15 只。",
        "- 数据源 `data/market/_long_klines.json`（前复权收盘）；数据日见标题。", "",
        "> 机械规则输出，非投资建议。",
    ]
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")

    print("WROTE", OUT_JSON)
    print("WROTE", OUT_MD)
    print(f"  as_of={as_of} 买{cnt['买入']} 卖{cnt['卖出']} 持{cnt['持有']} 空{cnt['空仓']} "
          f"| ★{len(pos_edge)}/{len(legs)}")


if __name__ == "__main__":
    main()
