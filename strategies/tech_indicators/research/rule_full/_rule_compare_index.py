# -*- coding: utf-8 -*-
"""按 doc/_strategy_rule.md 对 31 只行业指数代理做长周期对照（独立研究产物）。

本脚本独立于 ETF 口径的 `_rule_compare.py`，不改动 `data/market/_long_klines.json` /
`data/market/_indicators_hist.json` / `data/reference/_universe.md`，也不进入每日看板与调度：
- 标的：`data/reference/_universe.md` 第三类「A 股行业主题」31 只场内 ETF 各自跟踪的**场内指数**
  （按 `_universe.md` 指数代码列取场内指数；302/306/307 取「场内」口径）；
- 数据：指数日线从公开源获取（中证指数官方 / 国证指数官方 / 新浪），清洗发布前
  稀疏占位行后计算与家族一致的技术指标（MA/MACD/KDJ/BOLL + 成交量）；
- 口径：复用 `_rule_compare.py` 的阶段一/阶段二实现（规则 §3 同尺记账、300 根预热、
  70/30 切段、三闸、留出验收、§5.2 自适应层扫描、§12 增量检验）；
- 对照：读取同目录 `_rule_compare.jsonl`（ETF 口径），逐标的列出 ETF 与指数代理的
  配置/观察差异；这是**指数代理研究口径**，不代表 ETF 可交易口径。

⚠ 代理口径边界（务必保留标注）：
1. 指数是**价格指数**（不含分红），ETF 前复权价含分红，两者收益/回撤有差异；
2. 指数成交量是**成分股合计口径**，不是 ETF 二级市场成交量（v4/v6/v17 的量能判断
   会受影响，v17 部分按 ETF 代码配置的波动层/许可参数也未按指数重标）；
3. 指数不可直接交易，无 ETF 折溢价、跟踪误差、申赎与流动性约束；本报告仅用于长周期
   研究对照，不写入每日操作报告，不替代 ETF 口径定级。

产物（相对本文件）：
- `_rule_compare_index.md`：数据来源与清洗、阶段一全表、ETF vs 指数代理对照、
  阶段二组合结果、口径与维护说明；
- `_rule_compare_index.jsonl`：逐条判定字段（stage=1/2），附 `proxy=True` 与指数元数据。

用法：python strategies/tech_indicators/research/strategy_compare/_rule_compare_index.py
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
from datetime import date

import numpy as np
import pandas as pd
import requests

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(_HERE))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import _rule_compare as RC  # noqa: E402

OUT_MD = os.path.join(_HERE, "_rule_compare_index.md")
OUT_JSONL = os.path.join(_HERE, "_rule_compare_index.jsonl")
ETF_JSONL = os.path.join(_HERE, "_rule_compare.jsonl")
UNIVERSE_MD = os.path.join(_ROOT, "data", "reference", "_universe.md")

SINA_URL = ("https://money.finance.sina.com.cn/quotes_service/api/"
            "json_v2.php/CN_MarketData.getKLineData")
MIN_BARS = 1392  # 规则最小样本所需：300 预热 + 764 选择段 + embargo/留出边界


def parse_universe():
    """解析 `data/reference/_universe.md` 第三类「A 股行业主题」31 行 → 场内 ETF + 场内指数。"""
    rows = []
    for ln in open(UNIVERSE_MD, encoding="utf-8"):
        if not re.match(r"^\|3\d\d\|", ln):
            continue
        cols = ln.split("|")
        code, name, theme = cols[5].strip(), cols[6].strip(), cols[2].strip()
        index_name, idx_field = cols[7].strip(), cols[8].strip()
        m = re.search(r"([0-9A-Z]+\.[A-Z]+)\s*\(场内", idx_field)
        codes = re.findall(r"([0-9A-Z]+\.[A-Z]+)", idx_field)
        index_code = m.group(1) if m else (codes[0] if codes else "")
        if not code or not index_code:
            continue
        rows.append(dict(etf_code=code, etf_name=name, theme=theme,
                         index_name=index_name, index_code=index_code))
    return rows


def _clean(df):
    """统一列名、去空、去重、排序，并剔除发布前稀疏占位行（首行到次行 >20 天）。"""
    df = df.copy()
    df["date"] = df["date"].astype(str)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df = df.dropna(subset=["date", "close", "volume"])
    df = df[(df["close"] > 0) & (df["volume"] > 0)]
    df = df.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    while len(df) >= 2:
        gap = (pd.Timestamp(df["date"].iloc[1]) - pd.Timestamp(df["date"].iloc[0])).days
        if gap > 20:
            df = df.iloc[1:].reset_index(drop=True)
        else:
            break
    return df


def _fetch_sina(index_code):
    num, suf = index_code.split(".")
    pref = "sz" if suf == "SZ" else "sh"
    r = requests.get(
        SINA_URL,
        params={"symbol": pref + num, "scale": 240, "ma": "no", "datalen": "5000"},
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"},
        timeout=25,
    )
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, list) or not data:
        raise RuntimeError(f"sina empty: {pref}{num}")
    return pd.DataFrame({
        "date": [x["day"] for x in data],
        "close": [float(x["close"]) for x in data],
        "volume": [float(x["volume"]) for x in data],
    })


def _fetch_csindex(index_code):
    import akshare as ak
    num = index_code.split(".")[0]
    d = ak.stock_zh_index_hist_csindex(symbol=num, start_date="19900101", end_date="20261217")
    return pd.DataFrame({
        "date": d["日期"].astype(str).tolist(),
        "close": pd.to_numeric(d["收盘"], errors="coerce").tolist(),
        "volume": pd.to_numeric(d["成交量"], errors="coerce").tolist(),
    })


def _fetch_cni(index_code):
    import akshare as ak
    num = index_code.split(".")[0]
    d = ak.index_hist_cni(symbol=num, start_date="19900101", end_date="20261217")
    return pd.DataFrame({
        "date": d["日期"].astype(str).tolist(),
        "close": pd.to_numeric(d["收盘价"], errors="coerce").tolist(),
        "volume": pd.to_numeric(d["成交量"], errors="coerce").tolist(),
    })


def fetch_index(index_code):
    """按源取指数长历史；返回 (DataFrame, source)。样本不足会增加官方源回退。"""
    errs = []
    order = []
    if index_code.endswith(".CSI"):
        order = [("csi", _fetch_csindex)]
    elif index_code == "980027.SZ":
        # 新浪该指数仅有 2024-12 之后约 482 根，改走国证官方
        order = [("cni", _fetch_cni), ("sina", _fetch_sina)]
    else:
        order = [("sina", _fetch_sina), ("cni", _fetch_cni), ("csi", _fetch_csindex)]
    for src, fn in order:
        try:
            df = _clean(fn(index_code))
            if len(df) >= MIN_BARS:
                return df, src
            errs.append(f"{src}: bars={len(df)}<{MIN_BARS}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{src}: {type(e).__name__}: {str(e)[:120]}")
    raise RuntimeError(f"{index_code} 指数数据不可用（{'; '.join(errs)}）")


def build_indicator_row(df):
    """由指数日线计算与家族一致的指标字典 + dates/close（供 `_sig9` 策略使用）。"""
    dates = df["date"].astype(str).tolist()
    close = df["close"].astype(float).tolist()
    volume = [int(round(float(v))) for v in df["volume"]]
    c = pd.Series(close, dtype="float64")

    def sl(s):
        return [None if pd.isna(v) else round(float(v), 6) for v in s]

    e1, e2 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    dif = e1 - e2
    dea = dif.ewm(span=9).mean()
    hist = dif - dea
    roll = c.rolling(9)
    lo, hi = roll.min(), roll.max()
    rsv = (c - lo) / (hi - lo)
    rsv = rsv.where(hi != lo, 0.5)
    k = rsv.rolling(3).mean()
    d = k.rolling(3).mean()
    j = 3 * k - 2 * d
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    r = {
        "dates": dates,
        "MA5": sl(c.rolling(5).mean()), "MA10": sl(c.rolling(10).mean()),
        "MA20": sl(c.rolling(20).mean()), "MA60": sl(c.rolling(60).mean()),
        "DIF": sl(dif), "DEA": sl(dea), "HIST": sl(hist),
        "K": sl(k * 100), "D": sl(d * 100), "J": sl(j * 100),
        "BOLL_UPPER": sl(mid + 2 * sd), "BOLL_MID": sl(mid), "BOLL_LOWER": sl(mid - 2 * sd),
        "volume": volume,
    }
    return r, dates, close


def load_etf_baseline():
    """读取同目录 ETF 口径 `_rule_compare.jsonl` 的阶段一定级摘要。"""
    if not os.path.exists(ETF_JSONL):
        return None
    rows = [json.loads(line) for line in open(ETF_JSONL, encoding="utf-8") if line.strip()]
    out = {}
    for r in rows:
        if r.get("stage") != 1:
            continue
        rec = out.setdefault(r["code"], {"tiers": {}, "conf": [], "obs": [], "sample_ok": r["sample_ok"]})
        rec["tiers"][r["tier"]] = rec["tiers"].get(r["tier"], 0) + 1
        if r["tier"] == "配置":
            rec["conf"].append(r["label"])
        elif r["tier"] == "观察":
            rec["obs"].append(r["label"])
    return out


def build_md(summary, s1, s2, etf):
    L = ["# 31 只行业指数代理 · 长周期对照（doc/_strategy_rule.md 同口径）", ""]
    L.append(f"> 生成 {date.today()} · 脚本 `strategies/tech_indicators/research/strategy_compare/_rule_compare_index.py` · "
             "规则 `doc/_strategy_rule.md`（同 `_rule_compare.py` 阶段一/二实现）。")
    L.append("> **指数代理研究口径**：非 ETF 实盘口径，不写入每日看板/调度。指数为价格指数（不含分红），"
             "成交量为成分股合计口径；v4/v6/v17 量能判断与 v17 按 ETF 代码配置的参数未按指数重标。"
             "模拟结果，非投资建议。")
    L.append("")
    L.append("## 0. 数据来源、清洗与整体口径")
    L.append("")
    L.append("| 项 | 说明 |")
    L.append("|---|---|")
    L.append("| 标的池 | `data/reference/_universe.md` 第三类 31 只场内 ETF 对应的**场内指数**（302/306/307 取场内口径） |")
    L.append("| 指数历史源 | 中证指数官方 `stock_zh_index_hist_csindex`（.CSI）、国证指数官方 `index_hist_cni`（980027 等）、"
             "新浪 `CN_MarketData.getKLineData`（.SZ/.SH）；按可用性与样本长度回退 |")
    L.append("| 清洗规则 | 去空/非正价格与成交量、按日期去重排序、剔除发布前稀疏占位行（首行到次行间隔 >20 天）；"
             f"要求 ≥{MIN_BARS} 根（与规则最小样本同门槛） |")
    L.append("| 策略与切段 | 复用 `_rule_compare.py`：W=300、选择70:留出30、选择段三等段、embargo=5、"
             "三闸、留出验收、弱势豁免、阶段二固定候选集与增量检验 |")
    L.append("| 执行/记账 | 同规则 §3：252 日年化、空仓 1.40% 计息、10pp 阈值、7 日 FIFO 锁仓、"
             "仅 <7 自然日卖出 1.5% 费用（锁仓后正常路径恒 0） |")
    L.append("| 与 ETF 口径关系 | 独立研究报告；不复用 ETF 定级，不修改 `data/` 或 ETF 产物 |")
    L.append("")
    L.append("### 0.1 各指数历史区间与样本")
    L.append("")
    rows = []
    for it in summary:
        rows.append([
            it["etf_code"], it["etf_name"], it["index_code"], it["source"],
            str(it["bars"]), it["first"], it["last"],
            f"{it['seg_lens'][0]}/{it['seg_lens'][1]}/{it['seg_lens'][2]}",
            str(it["hold_len"]),
        ])
    L += [RC.fmt(["ETF代码", "标的", "跟踪指数", "源", "bars", "起始", "截止",
                  "选择段三段根数", "留出根数"], rows), ""]
    L.append("## 1. 阶段一：指数代理定级总览")
    L.append("")
    conf = [r for r in s1 if r["tier"] == "配置"]
    obs = [r for r in s1 if r["tier"] == "观察"]
    L.append(f"- 31 只指数代理全部样本充足；共 {len(s1)} 条策略判定：**配置 {len(conf)}、观察 {len(obs)}、"
             f"不参与 {len(s1) - len(conf) - len(obs)}**。")
    if conf:
        L.append("- **配置清单**（标的·指数策略·选择段Δ夏普）：" + "、".join(
            f"{r['name']}·{r['label']}({RC.num(r['delta_full'], 2)})" for r in conf))
    else:
        L.append("- **配置清单**：无。")
    if obs:
        L.append("- **观察清单**（三闸过、留出未过）：" + "、".join(
            f"{r['name']}·{r['label']}(留出Δ{RC.num(r['holdout']['delta_sharpe'], 2)})" for r in obs))
    L.append("")
    L.append("### 1.1 ETF 口径 vs 指数代理口径（逐标的对照）")
    L.append("")
    if etf is None:
        L.append("- 未找到同目录 `_rule_compare.jsonl`，跳过 ETF 对照列。")
    else:
        cmp_rows, changed = [], 0
        for it in summary:
            code = it["etf_code"]
            e = etf.get(code, {})
            e_conf = sorted(e.get("conf", []))
            i_conf = sorted(it["conf"])
            i_obs = sorted(it["obs"])
            ch = "是" if e_conf != i_conf else "否"
            if e_conf != i_conf:
                changed += 1
            cmp_rows.append([
                code, it["etf_name"], it["index_code"],
                "是" if e.get("sample_ok") else "否",
                "、".join(e_conf) if e_conf else "—",
                "、".join(i_conf) if i_conf else "—",
                "、".join(i_obs) if i_obs else "—",
                ch,
            ])
        L.append(f"- 配置集发生变化的标的：**{changed}/31**；"
                 f"ETF 配置总数 {sum(len(e.get('conf', [])) for e in etf.values())} → "
                 f"指数代理配置总数 {sum(len(it['conf']) for it in summary)}。")
        L.append("")
        L += [RC.fmt(["ETF代码", "标的", "跟踪指数", "ETF样本充足", "ETF配置", "指数代理配置",
                      "指数代理观察", "配置变化"], cmp_rows), ""]
    L.append("### 1.2 阶段一全表（指数代理口径）")
    L.append("")
    s1rows = []
    for r in s1:
        s1rows.append([
            r["tier"], r["name"], r["label"],
            "/".join(f"{x:+.2f}" for x in r["delta_seg"]), RC.num(r["delta_full"], 2),
            RC.pct(r["cur"]["mdd"], 1), RC.pct(r["cur"]["expo"], 0), f"{r['tpy_sel']:.0f}",
            f"{int(r['gate1'])}{int(r['gate2'])}{int(r['gate3'])}",
            RC.num(r["holdout"]["delta_sharpe"], 2), RC.fail_reason(r),
        ])
    L += [RC.fmt(["定级", "标的", "策略", "三段Δ", "整体Δ", "MDD", "暴露", "换手",
                  "闸1/2/3", "留出Δ", "未过原因"], s1rows), ""]
    L.append("## 2. 阶段二：组合优化（仅指数代理配置级成分≥2 的标的）")
    L.append("")
    started = sorted({r["code"] for r in s2})
    if not started:
        L.append("- 无标的配置级策略达到 2 个，阶段二未启动。")
    else:
        adopt = [r for r in s2 if r["tier"] == "采纳"]
        watch = [r for r in s2 if r["tier"] == "观察"]
        L.append(f"- 启动标的 {len(started)} 只：" + "、".join(
            f"{next(r['name'] for r in s2 if r['code'] == c)}（{c}）" for c in started))
        L.append(f"- 候选判定：**采纳 {len(adopt)}、观察 {len(watch)}、不参与 {len(s2) - len(adopt) - len(watch)}**。")
        if adopt:
            L.append("- **采纳清单**：" + "、".join(
                f"{r['name']}: {'/'.join(r['components'])}→{r['candidate']}" for r in adopt))
        else:
            L.append("- **采纳清单**：无。")
        s2rows = []
        for r in s2:
            s2rows.append([
                r["tier"], r["name"], "/".join(r["components"]), r["candidate"],
                RC.num(r["delta_full"], 2), RC.num(r["holdout"]["delta_sharpe"], 2),
                "/".join("%+.2f" % r["incremental"][k] for k in
                         ("sel_gain", "hold_gain", "mdd_gain", "tpy_gain", "expo_gain")),
                (f"{r['frozen_tv'][0]:.0%}/{r['frozen_tv'][1]:.0%}" if r["frozen_tv"] else "—"),
                RC.fail_reason(r),
            ])
        L += ["", RC.fmt(["定级", "标的", "成分(A/B/C)", "组合候选", "整体Δ", "留出Δ",
                          "增量(选/留/MDD/tpy/expo)", "冻结TV", "未过原因"], s2rows)]
    L.append("")
    L.append("## 3. 口径边界与维护")
    L.append("")
    L.append("1. **不要混用**：本报告是指数代理研究口径，不是 ETF 实盘口径；生产每日操作报告继续使用 "
             "ETF 31 只池与 `_rule_compare.*` / 家族扫描产物。")
    L.append("2. **代理差异**：指数不含分红、成交量为成分股合计口径；v4/v6/v17 的量能信号和 v17 按 "
             "ETF 代码配置的参数（cap_map/vol_layer）未按指数重新标定。")
    L.append("3. **窗口差异**：指数历史普遍长于对应 ETF（如部分中证指数从 2005 年、国证指数从 2009 年起），"
             "选择段/留出段与 ETF 口径不同，因此定级差异是口径与样本窗口差异，不可直接归因于某一策略。")
    L.append("4. **结果解读**：指数代理阶段一用于长周期稳健性对照；若 ETF 自身样本不足，指数代理结论只能作"
             "研究预筛，待 ETF 累计到 1392 根后按 ETF 口径复核，且上线须遵守项目授权纪律。")
    L.append("5. **重跑**：`python strategies/tech_indicators/research/strategy_compare/_rule_compare_index.py`；"
             "本脚本需联网取指数历史（中证/国证官方或新浪）。")
    L.append("")
    return "\n".join(L)


def main():
    specs = parse_universe()
    if len(specs) != 31:
        raise RuntimeError(f"期望 31 只行业标的，实际解析到 {len(specs)}")
    etf = load_etf_baseline()
    names = {}
    summary, s1, s2 = [], [], []
    for sp in specs:
        code = sp["etf_code"]
        names[code] = sp["etf_name"]
        print(f"[index_proxy] fetch {code} {sp['etf_name']} <- {sp['index_code']} ...", flush=True)
        df, src = fetch_index(sp["index_code"])
        r, dates, close = build_indicator_row(df)
        lk = {code: {"dates": dates, "close": close}}
        RC.NAMES = names
        rows = RC.evaluate_stage1(code, r, lk, names)
        if not rows:
            raise RuntimeError(f"{code} 阶段一无结果")
        meta = dict(proxy=True, index_code=sp["index_code"], index_name=sp["index_name"],
                    index_source=src, index_bars=len(df), index_first=dates[0],
                    index_last=dates[-1], etf_code=code, etf_name=sp["etf_name"], theme=sp["theme"])
        for row in rows:
            row.update(meta)
        s1 += rows

        rows2 = []
        conf_n = sum(1 for x in rows if x["tier"] == "配置")
        if conf_n >= 2:
            _frozen, rows2 = RC.evaluate_stage2(code, r, rows, lk, names)
            for row in rows2:
                row.update(meta)
        s2 += rows2

        conf = sorted(x["label"] for x in rows if x["tier"] == "配置")
        obs = sorted(x["label"] for x in rows if x["tier"] == "观察")
        summary.append(dict(
            etf_code=code, etf_name=sp["etf_name"], theme=sp["theme"],
            index_code=sp["index_code"], index_name=sp["index_name"], source=src,
            bars=len(df), first=dates[0], last=dates[-1],
            seg_lens=rows[0]["seg_lens"], hold_len=rows[0]["hold_len"],
            conf=conf, obs=obs,
        ))
        print(f"[index_proxy] {code} bars={len(df)} src={src} 配置={conf} 观察={obs}", flush=True)

    md = build_md(summary, s1, s2, etf)
    with io.open(OUT_MD, "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    with io.open(OUT_JSONL, "w", encoding="utf-8", newline="\n") as f:
        for row in s1 + s2:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"[index_proxy] 阶段一 {len(s1)} 条（配置 {sum(1 for r in s1 if r['tier']=='配置')}）· "
          f"阶段二 {len(s2)} 条（采纳 {sum(1 for r in s2 if r['tier']=='采纳')}）→ {OUT_MD}")


if __name__ == "__main__":
    main()
