# -*- coding: utf-8 -*-
"""V20：第一/二类 21 条真实指数的两档 TV 网格标定（首扫 + reopt 复扫）。

以 ER10/20（趋势 20% / 震荡 10%）为基准扫 35 对网格（趋势 0~40% × 震荡 0~20%，
步长 5%，lo≤hi），按 AGENTS.md §11 双路径判定（A 常规增强型 / B 回撤改善型，
两条路径均要求平均仓位暴露 ≥20%）；再以每只首扫「最佳通过档（全样本夏普差最大）」
为新基准复扫同样 35 对，检验网格内局部最优。

2026-12-24 用户授权落地 18 条通过档至 `vol_layer.TV_BY_LEG`，并指定首扫通过、
reopt 又给出 B 路径回撤改善档的 4 只（沪深300 / 上证50 / 上证指数 / 中证500）
取 B 路径档；0 通过的 3 只（创业板50 / 英国富时100 / 恒生指数）维持全局 20%/10%。

只做研究与留档；本脚本不写 `vol_layer.py`。产物：`_probe_tv_grid_first2.md`。
用法：python strategies/tech_indicators/v20_vol_layer/research/probe_tv_grid_first2/_probe_tv_grid_first2.py
"""
import importlib.util
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V20 = os.path.dirname(_RES)
sys.path.insert(0, _V20)

import rule  # noqa: E402

_P = os.path.join(_RES, "probe_tv_grid_303040", "_probe_tv_grid_303040.py")
_sf = importlib.util.spec_from_file_location("ptv303040", _P)
g = importlib.util.module_from_spec(_sf)
sys.modules["ptv303040"] = g
_sf.loader.exec_module(g)

OUT = os.path.join(_HERE, "_probe_tv_grid_first2.md")
LEGS = list(rule.INDEX_ORDER)          # 第一/二类 21 条真实指数
BASE0 = (0.20, 0.10)                   # 首扫基准 = 全局 ER10/20
# 2026-12-24 用户指定：这 4 只取 reopt 的 B 路径（回撤改善型）档，而非首扫最大夏普档
B_PATH_LEGS = {
    "000300.SH",   # #101 沪深 300
    "000016.SH",   # #103 上证 50
    "000001.SH",   # #104 上证指数
    "000905.SH",   # #105 中证500
}


def scan(leg, base):
    """以 base 为基准扫 35 对，返回 (基准指标, 逐对结果, 通过档列表)。"""
    c = g.pb.ctx(leg)
    edges = g.edges_of(c["n"])
    nb, sb = g.pb.run_pair(c, *base)
    b = g.seg_metrics(nb, sb, edges)
    res = {}
    for p in g.PAIRS:
        nav, st = g.pb.run_pair(c, *p)
        mm = g.seg_metrics(nav, st, edges)
        res[p] = (mm, g.judge(mm, b))
    passes = [p for p in g.PAIRS if res[p][1]["ok"]]
    return b, res, passes


def main():
    data = {}
    for leg in LEGS:
        b0, r0, p0 = scan(leg, BASE0)
        base1 = max(p0, key=lambda x: r0[x][1]["gfull"]) if p0 else BASE0
        if p0:
            b1, r1, p1 = scan(leg, base1)
        else:
            b1, r1, p1 = b0, r0, p0
        # 最终档：用户指定的 4 只取 reopt B 路径，其余取首扫最大夏普通过档
        if leg in B_PATH_LEGS and p1:
            bp = [p for p in p1 if "B" in r1[p][1]["path"]]
            final = (max(bp, key=lambda x: r1[x][1]["gfull"]) if bp
                     else max(p1, key=lambda x: r1[x][1]["gfull"]))
            src = "reopt B 路径（用户指定）"
            fin_j, fin_b, fin_mm = r1[final][1], b1, r1[final][0]
        elif p0:
            final = base1
            src = "首扫通过档（全样本夏普最优）"
            fin_j, fin_b, fin_mm = r0[final][1], b0, r0[final][0]
        else:
            final = None
            src = "0 对通过，沿用全局 20%/10%"
            fin_j, fin_b, fin_mm = None, b0, None
        data[leg] = dict(b0=b0, r0=r0, p0=p0, base1=base1, b1=b1, r1=r1, p1=p1,
                         final=final, src=src, fin_j=fin_j, fin_b=fin_b, fin_mm=fin_mm)

    adopted = [l for l in LEGS if data[l]["final"] is not None]
    n_new = sum(len(data[l]["p1"]) for l in LEGS if data[l]["p0"])
    L = [
        "# V20 · 第一/二类 21 条真实指数两档 TV 网格标定（首扫 + reopt 复扫）", "",
        "> 生成 2026-12-24 · 池 = `rule.INDEX_ORDER`（_universe.md 第一/二类 101–113、"
        "201–210 除去 203/204/211–213 的 21 条真实指数）；"
        "首扫基准 = 全局 ER10/20（趋势 20% / 震荡 10%），35 对网格（趋势 0~40% × 震荡 0~20%，"
        "步长 5%，lo≤hi），判定按 AGENTS.md §11 双路径（A 常规增强 / B 回撤改善，"
        "均要求平均仓位暴露 ≥20%），预热 300 根后前 30% / 中 30% / 后 40% 分段。",
        "> reopt 复扫以首扫「最佳通过档（全样本夏普差最大）」为新基准再扫 35 对；"
        "2026-12-24 用户授权落地 18 条至 `vol_layer.TV_BY_LEG`，其中 4 只"
        "（沪深300 / 上证50 / 上证指数 / 中证500）按用户指定取 reopt B 路径回撤改善档；"
        "0 通过的 3 只维持全局 20%/10%。", "",
        "## 1. 首扫总览（基准 ER10/20）", "",
        "| 标的 | 通过/35 | 最佳通过档 | 全Δ夏普 | 前/中/后Δ | MDD差(pp) | 仓位 | 路径/未通过原因 |",
        "|---|---:|---|---:|---|---:|---|---|",
    ]
    for leg in LEGS:
        d = data[leg]
        nm = rule.LEGS[leg]["name"]
        p = d["base1"] if d["p0"] else max(
            (q for q in g.PAIRS if q != BASE0), key=lambda x: d["r0"][x][1]["gfull"])
        mm, j = d["r0"][p]
        L.append(f"| #{rule.LEGS[leg]['num']:3d} {nm} | {len(d['p0'])} | {g.fmt_pair(p)} | "
                 f"{j['gfull']:+.2f} | {j['g1']:+.2f} / {j['g2']:+.2f} / {j['g3']:+.2f} | "
                 f"{(mm['full_mdd'] - d['b0']['full_mdd']) * 100:+.1f} | "
                 f"{d['b0']['avg_pos']:.0%}→{mm['avg_pos']:.0%} | {j['path'] or g.reason(j)} |")
    L += ["", "## 2. reopt 复扫总览（以首扫最佳通过档为新基准）", "",
          "| 标的 | 新基准 | 新增通过/35 | 最佳非基准候选 | 全Δ夏普 | 前/中/后Δ | MDD差(pp) | 路径/未通过原因 |",
          "|---|---|---:|---|---:|---|---:|---|"]
    for leg in LEGS:
        d = data[leg]
        nm = rule.LEGS[leg]["name"]
        if not d["p0"]:
            L.append(f"| #{rule.LEGS[leg]['num']:3d} {nm} | {g.fmt_pair(BASE0)} | 0 | "
                     "—（首扫 0 通过，不换基准） | — | — | — | — |")
            continue
        p = (max(d["p1"], key=lambda x: d["r1"][x][1]["gfull"]) if d["p1"]
             else max((q for q in g.PAIRS if q != d["base1"]),
                      key=lambda x: d["r1"][x][1]["gfull"]))
        mm, j = d["r1"][p]
        L.append(f"| #{rule.LEGS[leg]['num']:3d} {nm} | {g.fmt_pair(d['base1'])} | "
                 f"{len(d['p1'])} | {g.fmt_pair(p)} | {j['gfull']:+.2f} | "
                 f"{j['g1']:+.2f} / {j['g2']:+.2f} / {j['g3']:+.2f} | "
                 f"{(mm['full_mdd'] - d['b1']['full_mdd']) * 100:+.1f} | "
                 f"{j['path'] or g.reason(j)} |")
    L += ["", "## 3. 最终落地 `TV_BY_LEG`（18 条）", "",
          "| 类别 | # | 指数代码 | 标的 | 趋势档 / 震荡档 | 来源 |",
          "|---|---:|---|---|---|---|"]
    for leg in adopted:
        num = rule.LEGS[leg]["num"]
        cat = "第一类 宽基指数 / 另类" if num < 200 else "第二类 全球 / 跨境 QDII"
        L.append(f"| {cat} | {num} | `{leg}` | {rule.LEGS[leg]['name']} | "
                 f"{data[leg]['final'][0]:.0%} / {data[leg]['final'][1]:.0%} | "
                 f"{data[leg]['src']} |")
    L += ["", "## 4. 结论与边界", "",
          f"- 首扫：{len(LEGS)} 条中 {sum(1 for l in LEGS if data[l]['p0'])} 条有通过档；"
          f"reopt 复扫：这 {sum(1 for l in LEGS if data[l]['p0'])} 个新基准共新增通过 {n_new} 对，"
          "其中 4 对为 B 路径回撤改善档（沪深300 / 上证50 / 上证指数 / 中证500，用户指定取此档）；"
          "其余 14 只 0 新增通过，说明首扫档在 35 对网格内已是局部最优。",
          "- 0 通过 3 只（创业板50、英国富时100、恒生指数）不写覆盖，沿用全局 20%/10%。",
          "- 覆盖档全部来自同一份样本内网格（网格内最大值存在过拟合风险）；"
          "英国富时100 / 德国DAX / 日经225 免费日频源仅约 4 年，稳定性低；"
          "不等于样本外有效。是否落地须经用户明确指令（AGENTS.md §9）。", ""]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("WROTE", OUT)
    print(f"首扫通过 {sum(1 for l in LEGS if data[l]['p0'])}/{len(LEGS)} · "
          f"reopt 新增 {n_new} 对 · 最终落地 {len(adopted)} 条")
    for leg in LEGS:
        d = data[leg]
        print(f"  #{rule.LEGS[leg]['num']:3d} {rule.LEGS[leg]['name']:14s} "
              + (f"{d['final'][0]:.0%}/{d['final'][1]:.0%}  {d['src']}"
                 if d["final"] else "—  0 对通过，沿用全局 20%/10%"))


if __name__ == "__main__":
    main()
