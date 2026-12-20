# -*- coding: utf-8 -*-
"""新旧两代策略同标的对比：每标的 12 条策略画到一张图，并选出最优策略。

新策略 = `leg_rank_v2`（三段一致性 + 留出验收 + 增量检验，`_strategy_rule.md`）；
旧策略 = `leg_rank`（简单版双闸门，`_strategy_rule_simple.md`）。两者信号与收益
数字口径相同、仅选取/判定规则不同，可直接横向对比（见两份简单版规则说明）。

每个标的的 12 条策略 = 每代 6 条：基准、波动层、开层最优单体、开层最优组合、
关层最优单体、关层最优组合。基准与波动层在两代下完全相同 → 只画一条并标注。
其余 8 条按「代」区分线型（新=实线 / 旧=虚线）、按角色区分颜色。

最优策略判定（机械规则，非投资建议）：在 8 条可执行策略（排除基准/波动层两个对照）
中按全样本（预热后）夏普降序取第一；夏普并列时依次按 Calmar、最大回撤（越浅越好）排序。
两代同分并列时同时列出。

用法：python strategies/vol_legs/research/strategy_compare/_strategy_compare.py [leg ...]
产物：同目录 `_comparison_report.md` + `charts/_cross_{leg}.png`。
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))     # .../research/strategy_compare
_RES = os.path.dirname(_HERE)                          # .../research
_VL = os.path.dirname(_RES)                            # .../vol_legs
for _p in (os.path.join(_RES, "leg_rank"), os.path.join(_RES, "leg_rank_v2"), _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _combo as C  # noqa: E402
import _leg_rank as OLD  # noqa: E402
import _leg_rank_v2 as NEW  # noqa: E402

CHART_DIR = os.path.join(_HERE, "charts")
OUT_MD = os.path.join(_HERE, "_comparison_report.md")

FAMILIES = (
    ("新", NEW,
     os.path.join(_RES, "leg_rank_v2", "layer_on", "_daily_report.json"),
     os.path.join(_RES, "leg_rank_v2", "layer_off", "_daily_report_off.json"),
     "-"),
    ("旧", OLD,
     os.path.join(_RES, "leg_rank", "layer_on", "_daily_report.json"),
     os.path.join(_RES, "leg_rank", "layer_off", "_daily_report_off.json"),
     "--"),
)

# 角色 → 颜色（同一角色跨代同色，靠线型区分代）
ROLE_COLORS = {
    "基准": "#8a8a8a",
    "波动层": "#2b7bba",
    "开层单体": "#d9822b",
    "开层组合": "#7b52ab",
    "关层单体": "#c0392b",
    "关层组合": "#16a085",
}
CONTROL_ROLES = ("基准", "波动层")
EXEC_ROLES = ("开层单体", "开层组合", "关层单体", "关层组合")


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


def load_json(path):
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def role_map(leg_json):
    return {r["role"]: r for r in leg_json.get("compare", [])}


def compute_curves(leg, eng, M, layer_on):
    rows = []
    ctx = M.evaluate_leg(leg, eng, rows, layer_on)
    _, ledger = M.evaluate_combo(leg, rows, ctx, layer_on)
    return ctx["final_curves"], ctx["px"]


def nav_of(curves, role, px):
    h = curves.get(role)
    if h is None:
        return None
    hs = pd.Series(h).reindex(px.index).fillna(0.0).astype("float64").clip(0.0, 1.0)
    nav = C.nav_series(hs, px)
    return nav / nav.iloc[0]


def build_entries(leg, eng, reports):
    """返回 (entries, px)；entry 含代/角色/指标/曲线。reports[(代)] = (on_json, off_json)。"""
    entries, px_ref = [], None
    curve_cache = {}
    for fam, M, on_path, off_path, _ls in FAMILIES:
        on_d, off_d = reports[fam]
        a = role_map(next(l for l in on_d["legs"] if l["leg"] == leg))
        b = role_map(next(l for l in off_d["legs"] if l["leg"] == leg))
        if (fam, True) not in curve_cache:
            curve_cache[(fam, True)] = compute_curves(leg, eng, M, True)
            curve_cache[(fam, False)] = compute_curves(leg, eng, M, False)
        con, px_on = curve_cache[(fam, True)]
        coff, px_off = curve_cache[(fam, False)]
        if list(px_on.index) != list(px_off.index):
            raise RuntimeError(f"{leg}/{fam}: 开/关层行情轴不一致")
        px_ref = px_on
        specs = (
            ("基准", "基准策略", a, con, "基准（买入持有）"),
            ("波动层", "波动层策略", a, con, "自适应波动层（叠加基准）"),
            ("开层单体", "最优单体策略", a, con, "开层最优单体"),
            ("开层组合", "最优组合策略", a, con, "开层最优组合"),
            ("关层单体", "最优单体策略", b, coff, "关层最优单体"),
            ("关层组合", "最优组合策略", b, coff, "关层最优组合"),
        )
        for role, rk, rmap, curves, label in specs:
            r = rmap.get(rk)
            if r is None:
                continue
            nav = nav_of(curves, rk, px_on)
            short = r.get("short")
            if role == "基准":
                nm = "基准（买入持有）"
            elif role == "波动层":
                nm = "自适应波动层（叠加基准）"
            elif role == "开层组合" and r.get("inherited"):
                nm = "开层组合（沿用单体）"
            elif role == "关层组合" and r.get("inherited"):
                nm = "关层组合（沿用单体）"
            else:
                nm = f"{label}（{short}）"
            entries.append(dict(fam=fam, role=role, name=nm, row=r, nav=nav,
                                short=short, inherited=bool(r.get("inherited"))))
    return entries, px_ref


def pick_best(entries):
    """8 条可执行策略按 夏普 → Calmar → 最大回撤（浅优先）降序；并列同列。"""
    cand = [e for e in entries if e["role"] in EXEC_ROLES]
    def key(e):
        r = e["row"]
        return (-(r.get("sharpe") if r.get("sharpe") is not None else -9e9),
                -(r.get("calmar") if r.get("calmar") is not None else -9e9),
                (r.get("mdd") if r.get("mdd") is not None else -9e9))
    cand.sort(key=key)
    if not cand:
        return [], []
    top = key(cand[0])
    winners = [e for e in cand if key(e) == top]
    ranked = cand
    return winners, ranked


def plot(leg, entries, px):
    plt = OLD._stage3_plt()
    import matplotlib.dates as mdates
    fig, ax = plt.subplots(figsize=(14.0, 7.6))
    seen_control = set()
    for e in entries:
        nav = e["nav"]
        if nav is None:
            continue
        fam, role = e["fam"], e["role"]
        color = ROLE_COLORS[role]
        ls = "-" if fam == "新" else "--"
        lw = 2.1 if role in CONTROL_ROLES else 1.7
        if role in CONTROL_ROLES:
            if role in seen_control:
                continue   # 两代完全相同，只画一条
            seen_control.add(role)
            label = f"{e['name']}（两代共用）"
            ls, lw, alpha = "-", 2.1, 1.0
        else:
            label = f"{fam}·{e['name']}｜今日 {pos(e['row'].get('today'))}"
            alpha = 0.9
        ax.plot(nav.index, nav.to_numpy(), color=color, lw=lw, ls=ls,
                alpha=alpha, label=label)

    ax.axhline(1.0, color="#cccccc", lw=0.8, ls=":")
    cutoff = max((e["row"].get("cutoff") or "" for e in entries), default="") or "—"
    ax.set_title(f"{NEW.NAMES[leg]}（{leg}）· 新旧两代策略同标的对比（每代 6 条 / 共 12 条）\n"
                 f"行情截止 {cutoff} · 预热 300 根后的统计窗口 · 起点归 1 · "
                 f"新=实线 / 旧=虚线，同角色同色；基准与波动层两代相同只画一条",
                 fontsize=12.5, loc="left", color="#1b2b3a")
    ax.set_ylabel("净值（起点 = 1）", fontsize=9.5)
    ax.grid(ls="--", lw=0.5, alpha=0.3)
    locator = mdates.AutoDateLocator(maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_xlim(px.index[0], px.index[-1])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7.2, frameon=False, loc="upper left", ncol=2)
    fig.text(0.012, 0.014,
             "同尺口径：7 日锁仓 + 10pp 幅度阈值；空仓按年化 1.40% 货基计息；"
             "最优策略在 8 条可执行策略中按夏普降序选取（见报告）。机械规则输出，非投资建议。",
             fontsize=7.6, color="#5b6b7a")
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    out = os.path.join(CHART_DIR, f"_cross_{leg}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)
    return out


HEADERS = ["代", "策略", "今日持仓", "较前日", "最近调仓日", "年化", "最大回撤", "夏普",
           "Calmar", "平均仓位", "换手/年", "选择Δ", "留出Δ", "级别/路径", "说明"]


def table_row(e):
    r = e["row"]
    gate = r.get("gate") or "—"
    path = r.get("path")
    grade = f"{gate}/{path}" if path else gate
    return [
        e["fam"], cell(e["name"]), pos(r.get("today")), diff(r.get("diff")),
        cell(r.get("last_change")), pct(r.get("ann")), pct(r.get("mdd")),
        num(r.get("sharpe")), num(r.get("calmar")), pct(r.get("expo")),
        "—" if r.get("tpy") is None else f"{float(r['tpy']):.1f}",
        sgn(r.get("delta_sel")), sgn(r.get("delta_hold")),
        cell(grade), cell(r.get("note")),
    ]


def fmt_table(rows):
    sep = "|" + "|".join(
        "---:" if h in ("今日持仓", "较前日", "年化", "最大回撤", "夏普", "Calmar",
                        "平均仓位", "换手/年", "选择Δ", "留出Δ") else "---"
        for h in HEADERS) + "|"
    out = ["|" + "|".join(HEADERS) + "|", sep]
    out += ["|" + "|".join(r) + "|" for r in rows]
    return "\n".join(out)


def build(reports, all_entries, best_map, rank_map, cutoffs):
    L = [
        "# 新旧策略 · 同标的 12 策略对比报告",
        "",
        f"> 生成 {date.today()} · 口径：新=`doc/_strategy_rule.md`（leg_rank_v2，三段一致性+留出+增量检验）；"
        "旧=`doc/_strategy_rule_simple.md`（leg_rank，简单版双闸门）· "
        "由 `strategies/vol_legs/research/strategy_compare/_strategy_compare.py` "
        "读取两份对比报告的同尺产物并复用两代引擎曲线生成 · 机械规则输出，非投资建议。",
        f"> 行情截止：**{'、'.join(cutoffs) if cutoffs else '—'}**。信号与收益数字口径相同，"
        "差异仅在选取与判定规则，故可横向对比。",
        "",
        "> 每标的 12 条 = 新/旧各 6 条（基准、波动层、开层单体、开层组合、关层单体、关层组合）。"
        "基准与波动层两代完全相同，图中各只画一条。最优策略在 8 条可执行策略（排除基准/波动层两个对照）中"
        "按全样本（预热后）夏普降序选取；夏普并列依次按 Calmar、最大回撤（越浅越好）排序，两代同分并列列出。",
        "",
        "## 0. 七腿最优一览",
        "",
    ]
    win_rows = []
    for leg, _eng_entries in all_entries:
        winners = best_map[leg]
        ranked = rank_map[leg]
        best_txt = "、".join(f"{w['fam']}·{w['name']}" for w in winners) or "—"
        top_shp = ranked[0]["row"].get("sharpe") if ranked else None
        win_rows.append([
            NEW.NAMES[leg], cell(best_txt), num(top_shp),
            num(winners[0]["row"].get("calmar")) if winners else "—",
            pct(winners[0]["row"].get("mdd")) if winners else "—",
            pos(winners[0]["row"].get("today")) if winners else "—",
        ])
    L += [
        "|标的|最优可执行策略|夏普|Calmar|最大回撤|今日持仓|",
        "|---|---|---:|---:|---:|---:|",
    ]
    L += ["|" + "|".join(r) + "|" for r in win_rows]
    L += ["", "## 1. 逐标的 12 策略对比", ""]
    for leg, entries in all_entries:
        winners = best_map[leg]
        ranked = rank_map[leg]
        L.append(f"### {NEW.NAMES[leg]}（{leg}）")
        L.append("")
        L.append(f"![{NEW.NAMES[leg]} 新旧策略对比](charts/_cross_{leg}.png)")
        L.append("")
        if winners:
            L.append("> **最优（可执行）**：" +
                     "、".join(f"**{w['fam']}·{w['name']}**" for w in winners) +
                     f"　夏普 {num(winners[0]['row'].get('sharpe'))}　"
                     f"Calmar {num(winners[0]['row'].get('calmar'))}　"
                     f"最大回撤 {pct(winners[0]['row'].get('mdd'))}　"
                     f"今日持仓 {pos(winners[0]['row'].get('today'))}")
            L.append("")
        # 表格按 代→角色 固定顺序（基准/波动层/开单/开组/关单/关组），与两份对比报告一致
        order = {k: i for i, k in enumerate(
            ("基准", "波动层", "开层单体", "开层组合", "关层单体", "关层组合"))}
        ordered = sorted(entries, key=lambda e: (0 if e["fam"] == "新" else 1,
                                                 order.get(e["role"], 99)))
        L.append(fmt_table([table_row(e) for e in ordered]))
        L.append("")
        if ranked:
            L.append("> 可执行策略夏普排名（高→低）：" + " ｜ ".join(
                f"{i}. {r['fam']}·{r['name']} {num(r['row'].get('sharpe'))}"
                for i, r in enumerate(ranked, 1)))
            L.append("")
    L += [
        "## 2. 口径与边界",
        "",
        "1. **两代可比性**：两代使用相同的信号与收益计算口径（全历史算信号再对齐窗口、"
        "7 日锁仓 + 10pp 阈值、空仓按 1.40% 货基计息），差异只在阶段一/阶段二的选取与判定规则。",
        "2. **对照项**：基准（满仓买入持有）与自适应波动层在两代下完全相同（数值一致），"
        "不参与最优策略评选；图中各只画一条。",
        "3. **最优判定**：8 条可执行策略按全样本（预热 300 根后）夏普降序，"
        "并列依次按 Calmar、最大回撤（越浅越好）；两代同分并列列出。"
        "这是机械排序口径，不等于统计显著性证明，也不是自动上线依据。",
        "4. **非账户组合**：各腿目标仓位简单相加不等于账户整体风险敞口；"
        "跨腿相关性、总杠杆与同时持仓上限不在本规则内。",
        "",
    ]
    with io.open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def main():
    legs = [a.lower() for a in sys.argv[1:]] or list(NEW.LEGS)
    unknown = [x for x in legs if x not in NEW.LEGS]
    if unknown:
        raise SystemExit(f"未知标的 {unknown}；可选：{list(NEW.LEGS)}")
    reports = {}
    for fam, _M, on_path, off_path, _ls in FAMILIES:
        reports[fam] = (load_json(on_path), load_json(off_path))
    cutoffs = sorted({lg.get("cutoff") for d in reports["新"] for lg in d["legs"]
                      if lg.get("cutoff")})
    eng = C.Engines()
    all_entries, best_map, rank_map = [], {}, {}
    for leg in legs:
        entries, px = build_entries(leg, eng, reports)
        winners, ranked = pick_best(entries)
        best_map[leg], rank_map[leg] = winners, ranked
        out = plot(leg, entries, px)
        all_entries.append((leg, entries))
        print(f"[strategy_compare] {leg}: {len(entries)} 条 -> {out}；"
              f"最优 {[w['name'] for w in winners]}")
    build(reports, all_entries, best_map, rank_map, cutoffs)
    print(f"[strategy_compare] 报告 -> {OUT_MD}")


if __name__ == "__main__":
    main()
