# -*- coding: utf-8 -*-
"""12 只扩充标的 · 每日操作报告（最终执行策略 + 表现 + 今日仓位）。

单一权威口径：`../comparison/_final_selection.json`（含 2026-12-29 用户指定覆盖：
#208 恒生指数 = 开层 v13、#210 港股银行 = 开层 v12）。
基准 / 自适应波动层对照取自 `../layer_on/_daily_report.json`（两口径共用）。

产物（同目录）：
- `_daily_ops.md`：一页总表 + 逐标的执行明细与表现；
- `_daily_ops.json`：机读每日操作仓位与指标。

用法：python strategies/vol_legs/research/leg_rank_universe12/daily/_daily_ops.py
机械规则输出，非投资建议；按 AGENTS.md §9 未写入任何每日看板/调度配置。
"""
from __future__ import annotations

import io
import json
import os
from datetime import date

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_SRC = os.path.join(_ROOT, "comparison", "_final_selection.json")
_ON = os.path.join(_ROOT, "layer_on", "_daily_report.json")
_OUT_MD = os.path.join(_HERE, "_daily_ops.md")
_OUT_JSON = os.path.join(_HERE, "_daily_ops.json")


def pct(x, digits=2):
    return "—" if x is None else f"{float(x) * 100:.{digits}f}%"


def num(x, digits=3):
    return "—" if x is None else f"{float(x):.{digits}f}"


def sgn(x, digits=3):
    return "—" if x is None else f"{float(x):+.{digits}f}"


def pos(x):
    return "—" if x is None else f"{float(x) * 100:.1f}%"


def diff(x):
    return "—" if x is None else f"{float(x) * 100:+.1f}pp"


def cell(x):
    return str(x).replace("|", "\\|") if x is not None else "—"


def _load(path):
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def _brief(r):
    """基准 / 波动层对照的精简字段。"""
    return dict(
        today=r.get("today"), prev=r.get("prev"), diff=r.get("diff"),
        last_change=r.get("last_change"),
        ann=r.get("ann"), mdd=r.get("mdd"), sharpe=r.get("sharpe"),
        calmar=r.get("calmar"), expo=r.get("expo"), tpy=r.get("tpy"),
        delta_sel=r.get("delta_sel"), delta_hold=r.get("delta_hold"),
        cutoff=r.get("cutoff"),
    )


def _row(label, r):
    return [
        cell(label), pos(r.get("today")), diff(r.get("diff")),
        cell(r.get("last_change")), pct(r.get("ann")), pct(r.get("mdd")),
        num(r.get("sharpe")), num(r.get("calmar")), pct(r.get("expo")),
        "—" if r.get("tpy") is None else f"{float(r['tpy']):.1f}",
        sgn(r.get("delta_sel")), sgn(r.get("delta_hold")),
    ]


HEAD = ["角色", "今日仓位", "较前日", "最近调仓日", "年化", "最大回撤",
        "夏普", "Calmar", "平均仓位", "换手/年", "选择Δ", "留出Δ"]
SEP = ["|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]


def build():
    sel = _load(_SRC)
    on = _load(_ON)
    on_by = {lg["leg"]: {r["role"]: r for r in lg.get("compare", [])} for lg in on["legs"]}
    cutoffs = sorted({lg.get("cutoff") for lg in on["legs"] if lg.get("cutoff")})

    legs, lines, blocks = [], [], []
    for s in sel["selections"]:
        leg = s["leg"]
        num_id = s.get("num", int(str(leg).lstrip("u")))
        bench = _brief(on_by.get(leg, {}).get("基准策略", {}))
        vol = _brief(on_by.get(leg, {}).get("波动层策略", {}))
        rec = dict(
            num=num_id, leg=leg, name=s["name"],
            index_code=s.get("index_code", ""),
            off_code=s.get("off_code", ""), off_name=s.get("off_name", ""),
            inner_code=s.get("inner_code", ""),
            mode=s["mode"], kind=s["kind"], short=s["short"],
            strategy_label=f"{s['kind']}（{s['short']}）",
            gate=s.get("gate"), path=s.get("path", ""),
            base_strategies=s.get("base_strategies", "—"),
            status=s.get("status"), override=bool(s.get("override", False)),
            reason=s.get("reason", ""), sample_ok=bool(s.get("sample_ok", False)),
            expo_ge_20=bool(s.get("expo_ge_20", False)),
            today=s.get("today"), prev=s.get("prev"), diff=s.get("diff"),
            last_change=s.get("last_change"), cutoff=s.get("cutoff"),
            ann=s.get("ann"), mdd=s.get("mdd"), sharpe=s.get("sharpe"),
            calmar=s.get("calmar"), expo=s.get("expo"), tpy=s.get("tpy"),
            delta_sel=s.get("delta_sel"), delta_hold=s.get("delta_hold"),
            benchmark=bench, vol_layer=vol,
        )
        legs.append(rec)

        tags = []
        if rec["override"]:
            tags.append("用户指定")
        if not rec["expo_ge_20"] and rec["short"] != "买入持有":
            tags.append("⚠<20%")
        if rec["gate"] == "观察":
            tags.append("观察级")
        if not rec["sample_ok"]:
            tags.append("样本不足")
        tag_txt = "；".join(tags) if tags else "—"

        lines.append([
            f"#{num_id}", rec["name"],
            (f"`{rec['off_code']}` {rec['off_name']}" if rec["off_code"] else "—"),
            f"`{rec['inner_code']}`" if rec["inner_code"] else "—",
            rec["mode"], cell(rec["strategy_label"]),
            cell(rec["gate"] or "—"), cell(rec["base_strategies"]),
            pos(rec["today"]), diff(rec["diff"]), cell(rec["last_change"]),
            pct(rec["ann"]), pct(rec["mdd"]), num(rec["sharpe"]),
            pct(rec["expo"]), "—" if rec["tpy"] is None else f"{rec['tpy']:.1f}",
            sgn(rec["delta_sel"]), sgn(rec["delta_hold"]), tag_txt,
        ])

        detail = ["|" + "|".join(HEAD) + "|"] + SEP
        detail.append("|" + "|".join(_row(rec["strategy_label"], rec)) + "|")
        detail.append("|" + "|".join(_row("基准（买入持有）", bench)) + "|")
        detail.append("|" + "|".join(_row("自适应波动层（叠加基准，对照）", vol)) + "|")
        blocks += [
            f"### #{num_id} {rec['name']}（{leg} · `{rec['index_code']}`）",
            "",
            f"- **最终执行**：{rec['mode']} {rec['strategy_label']} · 级别 `"
            f"{rec['gate'] or '—'}` · 基础策略 `{rec['base_strategies']}` · "
            f"今日 **{pos(rec['today'])}**（较前日 {diff(rec['diff'])}，"
            f"最近调仓日 {rec['last_change'] or '—'}，数据截止 {rec['cutoff'] or '—'}）。",
            f"- **执行标的**：场外 `{rec['off_code']}` {rec['off_name']}"
            + (f"；场内代理 `{rec['inner_code']}`" if rec["inner_code"] else "；无场内代理") + "。",
            f"- **选择依据**：{rec['reason']}。",
            "",
            "\n".join(detail),
            "",
        ]

    today_vals = [r["today"] for r in legs if r["today"] is not None]
    n_long = sum(1 for r in legs if (r["today"] or 0) > 0.01)
    L = [
        "# 每日操作 · 12 只扩充标的最终执行策略与今日仓位",
        "",
        f"> 生成 {date.today()} · 由 `strategies/vol_legs/research/leg_rank_universe12/daily/_daily_ops.py`"
        " 读取 `comparison/_final_selection.json` 生成 · 机械规则输出，非投资建议。",
        f"> 行情截止：**{'、'.join(cutoffs) if cutoffs else '—'}**；"
        "若行情未刷新到当前交易日，以下为缓存最新已收盘 bar 的机械结果，执行前请先刷新行情并重跑。",
        "> **2026-12-29 用户指定覆盖**：#208 恒生指数 = 开层 `v13`、#210 港股银行 = 开层 `v12`"
        "（均为观察级、留出Δ<0，按明确指令执行）。",
        "",
        "## 1. 今日操作总表",
        "",
        "|#|标的|场外执行|场内代理|最终口径|最终执行策略|级别|基础策略|今日仓位|较前日|最近调仓日|年化|回撤|夏普|平均仓位|换手/年|选择Δ|留出Δ|备注|",
        "|---|---|---|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    L += ["|" + "|".join(map(str, r)) + "|" for r in lines]
    L += [
        "",
        f"> 今日有仓位标的 **{n_long}/{len(legs)}** 只；12 只目标仓位简单合计 "
        f"**{sum(today_vals) * 100:.1f}%**（等权单腿口径，未做跨腿相关性与账户总敞口约束，不是账户组合建议）。",
        "",
        "## 2. 逐标的执行明细与表现",
        "",
        "> 每标的给出最终执行策略、买入持有基准、自适应波动层（叠加基准，对照）三行同尺表现；"
        "Δ夏普均相对「满仓买入持有（不叠层）」基准。",
        "",
    ]
    L += blocks
    L += [
        "## 3. 口径与边界",
        "",
        "1. **今日仓位口径**：最新已收盘 bar 对应的实际执行仓位（已过 10pp 幅度阈值与 7 日锁仓，"
        "空仓按年化 1.40% 货基计息）；T+1 收盘出信号，执行按场外基金净值申赎（`off_code`）。",
        "2. **价格口径**：真实指数收盘（`data/market/_universe_index_klines.json`），"
        "不含分红再投、场内溢价与汇率/QDII 跟踪误差，实盘对账需折算；"
        "v12/v13/v22/v23 的量能指标用 `data/market/_universe_index_ohlcv.json`。",
        "3. **观察级 / 样本不足**：#205/#206/#207 样本不足只描述不参与定级；"
        "#208/#210 为观察级（留出Δ<0），按用户指定执行，建议控制仓位并复核。",
        "4. **≤20% 暴露标记**：#105/#111/#112 平均仓位低于 20%（AGENTS.md §11 暴露约束），"
        "冻结闸1 已按开层减半门槛验收且夏普已扣除货基计息，是否按 20% 硬门槛降档由用户决定。",
        "5. **未上板声明（AGENTS.md §9）**：本目录仅为每日操作报告产物，"
        "未改 `pipeline/strategies.json`、`run_daily_all.ps1` 与任何看板配置。",
        "",
    ]
    with io.open(_OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    payload = dict(
        generated=str(date.today()), cutoffs=cutoffs,
        source="comparison/_final_selection.json",
        rule="最终执行策略见 comparison/_final_selection.json（含 2026-12-29 用户指定覆盖）",
        note="机械规则输出，非投资建议；按 AGENTS.md §9 未上板。",
        stats=dict(
            legs=len(legs), with_position=n_long,
            today_sum=sum(today_vals),
            layer_on=sum(1 for r in legs if r["mode"] == "开层"),
            layer_off=sum(1 for r in legs if r["mode"] == "关层"),
            benchmark=sum(1 for r in legs if r["short"] == "买入持有"),
        ),
        legs=legs,
    )
    with io.open(_OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    print(f"[daily_ops] {len(legs)} 只标的，今日有仓位 {n_long} 只，合计 {sum(today_vals) * 100:.1f}%"
          f" → {os.path.relpath(_OUT_MD, os.path.dirname(_ROOT))}")
    return payload


if __name__ == "__main__":
    build()
