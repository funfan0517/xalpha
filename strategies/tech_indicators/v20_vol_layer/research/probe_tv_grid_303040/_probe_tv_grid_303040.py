# -*- coding: utf-8 -*-
"""V20：按 2026-12-16 §11 双路径判定标准（预热后 30%/30%/40% 三段）
以 ER10/20（趋势 20% / 震荡 10%）为基准，重扫 全池两档 TV 网格。

判定标准（AGENTS.md §11，路径 A / B 满足其一即有效，均要求平均仓位暴露 >=20%）：
- 路径 A（常规增强型）：
  1) 预热 300 根后前 30% / 中 30% / 后 40% 三段夏普都高于基准；
  2) 全样本（预热后）夏普绝对增幅 > 0.1；
  3) 最大回撤不明显变差（新 MDD >= 旧 MDD - 2pp）。
- 路径 B（回撤改善型，2026-12-16 补充）：
  1) 三段夏普绝对增幅都 > -0.1（无明显变差）；
  2) 全样本夏普绝对增幅 > -0.1；
  3) 最大回撤大幅改善（新 MDD > 旧 MDD + 5pp）。
不重叠块 t + BH-FDR 仅参考，不作门槛。

网格：趋势档 0%~40%（步长 5%，9 档）× 震荡档 0%~20%（步长 5%，5 档），
lo <= hi，共 35 对（lo=hi 即固定 TV；lo=0 即震荡态空仓）。
基准固定为全池 ER10/20（TV=20%/10%，不随 TV_BY_LEG 生产覆盖变化）。
只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_tv_grid_303040.md`。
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
_P7030 = os.path.join(_RES, "probe_tv_platform_7030", "_probe_tv_platform_7030.py")
_sf = importlib.util.spec_from_file_location("ptv7030", _P7030)
pb = importlib.util.module_from_spec(_sf)
sys.modules["ptv7030"] = pb
_sf.loader.exec_module(pb)

import numpy as np  # noqa: E402

OUT = os.path.join(_HERE, "_probe_tv_grid_303040.md")
LEGS = pb.LEGS
W = pb.W
PAIRS = pb.PAIRS
SEG_FRAC = (0.30, 0.30, 0.40)
GAIN_MIN = 0.10
MDD_TOL = 0.02
MIN_EXPOSURE = 0.20


def edges_of(n):
    post = n - W
    a = W + int(post * SEG_FRAC[0])
    b = W + int(post * (SEG_FRAC[0] + SEG_FRAC[1]))
    return [W, a, b, n]


def seg_metrics(nav, st, edges):
    full = pb.pt.perf(nav.iloc[W:])
    segs = [pb.pt.perf(nav.iloc[edges[i]:edges[i + 1]]) for i in range(3)]
    return dict(
        full_sh=float(full["sharpe"]) if np.isfinite(full["sharpe"]) else -9.0,
        full_mdd=float(full["mdd"]),
        sh1=float(segs[0]["sharpe"]) if np.isfinite(segs[0]["sharpe"]) else -9.0,
        sh2=float(segs[1]["sharpe"]) if np.isfinite(segs[1]["sharpe"]) else -9.0,
        sh3=float(segs[2]["sharpe"]) if np.isfinite(segs[2]["sharpe"]) else -9.0,
        avg_pos=float(st.iloc[W:].mean()),
        n_tr=int((st.diff().abs() > 1e-12).iloc[W:].sum()),
        nav=nav,
    )


def judge(m, b):
    g1 = m["sh1"] - b["sh1"]
    g2 = m["sh2"] - b["sh2"]
    g3 = m["sh3"] - b["sh3"]
    gfull = m["full_sh"] - b["full_sh"]
    mdd_ok = m["full_mdd"] >= b["full_mdd"] - MDD_TOL
    exp_ok = m["avg_pos"] >= MIN_EXPOSURE - 1e-9
    ok_a = (g1 > 0) and (g2 > 0) and (g3 > 0) and (gfull > GAIN_MIN) and mdd_ok and exp_ok
    mdd_better = m["full_mdd"] - b["full_mdd"] > 0.05
    ok_b = ((g1 > -0.1) and (g2 > -0.1) and (g3 > -0.1)
            and (gfull > -0.1) and mdd_better and exp_ok)
    path = "A+B" if (ok_a and ok_b) else ("A" if ok_a else ("B" if ok_b else ""))
    return dict(g1=g1, g2=g2, g3=g3, gfull=gfull,
                mdd_ok=mdd_ok, exp_ok=exp_ok,
                ok_a=ok_a, ok_b=ok_b, path=path, ok=bool(path))


def reason(j):
    if j["ok"]:
        return f"通过({j['path']})"
    why = []
    for name, val in (("前30%", j["g1"]), ("中30%", j["g2"]), ("后40%", j["g3"])):
        if not (val > 0):
            why.append(f"{name} {val:+.2f}")
    if not (j["gfull"] > GAIN_MIN):
        why.append(f"全样本 {j['gfull']:+.2f}≤0.1")
    if not j["mdd_ok"]:
        why.append("MDD 恶化>2pp")
    if not j["exp_ok"]:
        why.append("仓位暴露<20%")
    return "；".join(why)


def fmt_pair(p):
    return f"{p[0] * 100:.1f}%/{p[1] * 100:.1f}%"


def clusters(cells):
    cells = set(cells)
    hi_i = {v: i for i, v in enumerate(pb.HI_GRID)}
    lo_i = {v: i for i, v in enumerate(pb.LO_GRID)}
    seen, out = set(), []
    for start in sorted(cells):
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for cand in cells:
                if cand in seen:
                    continue
                if (abs(hi_i[cand[0]] - hi_i[cur[0]]) <= 1
                        and abs(lo_i[cand[1]] - lo_i[cur[1]]) <= 1):
                    seen.add(cand)
                    stack.append(cand)
        out.append(sorted(comp))
    return out


def main():
    data = {}
    for leg in LEGS:
        c = pb.ctx(leg)
        edges = edges_of(c["n"])
        hi0, lo0 = 0.20, 0.10          # 本轮固定基准 ER10/20（不随生产 TV_BY_LEG 变化）
        nb, sb = pb.run_pair(c, hi0, lo0)
        b = seg_metrics(nb, sb, edges)
        nav_p, st_p, _ = pb.pt.vl.build(leg, TV=0.20, TV_LOW=0.10, TV_BY_LEG={})
        sanity = float((nb - pb.pt.vl.run_leg(st_p, nav_p)).abs().max())
        res = {}
        for p in PAIRS:
            nav, st = pb.run_pair(c, *p)
            mm = seg_metrics(nav, st, edges)
            res[p] = (mm, judge(mm, b))
        passes = [p for p in PAIRS if res[p][1]["ok"]]
        others = [p for p in PAIRS if p != (hi0, lo0)]
        top = sorted(others, key=lambda p: -res[p][1]["gfull"])[:5]
        data[leg] = dict(base=(hi0, lo0), b=b, sanity=sanity, edges=edges,
                         res=res, passes=passes, top=top)

    max_sanity = max(v["sanity"] for v in data.values())
    lines = [
        "# V20 · 按 §11 双路径标准重扫两档 TV 网格（基准 ER10/20）", "",
        "> 问题：§11 判定标准为预热后三段（30%/30%/40%），路径 A（常规增强型）+ 路径 B"
        "（回撤改善型）满足其一即有效；以 ER10/20（趋势 20% / 震荡 10%）为基准重扫 全池。",
        "> 方法见 `README.md` §3.3。", "",
        "## 0. 方法与判定（AGENTS.md §11）", "",
        "- **路径 A（常规增强型）**：三段夏普都高于基准；全样本（预热后）夏普绝对增幅 > 0.1；"
        "新 MDD >= 旧 MDD − 2pp；",
        "- **路径 B（回撤改善型，2026-12-16 补充）**：三段夏普绝对增幅都 > -0.1（无明显变差）；"
        "全样本夏普绝对增幅 > -0.1；新 MDD > 旧 MDD + 5pp（最大回撤大幅改善）；",
        "- 两条路径均要求修改后平均仓位暴露 >= 20%（预热后逐日仓位均值）；",
        "- 不重叠块 t + BH-FDR 仅参考，不作门槛。",
        "- 网格：趋势档 0%~40%（步长 5%，9 档）× 震荡档 0%~20%（步长 5%，5 档），"
        "lo≤hi，共 35 对（lo=hi=固定 TV；lo=0=震荡态空仓）。",
        "- 基准固定为全池 ER10/20（趋势 20% / 震荡 10%）；"
        f"基准净值与 `vol_layer.build()` 逐位对齐：全池最大净值差 {max_sanity:.3e}。",
        "- 仅做研究，不改 `vol_layer.py` / 任何策略产物。", "",
        "## 1. 基准现状（ER10/20 · 趋势20%/震荡10%）", "",
        "| 腿 | 全样本夏普 | 前30% | 中30% | 后40% | 全样本MDD | 平均仓位 | 调仓 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for leg in LEGS:
        v = data[leg]
        b = v["b"]
        hi0, lo0 = v["base"]
        lines.append(
            f"| {pb.pt.LEG_NAMES[leg]} | {b['full_sh']:.2f} | {b['sh1']:.2f} | "
            f"{b['sh2']:.2f} | {b['sh3']:.2f} | {b['full_mdd']:.1%} | "
            f"{b['avg_pos']:.1%} | {b['n_tr']} |")
    lines.append("")

    lines += ["## 2. 扫描总览", "",
              "| 腿 | 通过/35 | 最佳通过档(若有) | 全样本差 | 前30%差 | 中30%差 | 后40%差 | "
              "MDD差(pp) | 仓位(基准→候选) |",
              "|---|---:|---|---:|---:|---:|---:|---:|---|"]
    pass_legs = []
    for leg in LEGS:
        v = data[leg]
        b = v["b"]
        if v["passes"]:
            pass_legs.append(leg)
            p = max(v["passes"], key=lambda x: v["res"][x][1]["gfull"])
            mm, j = v["res"][p]
            lines.append(
                f"| {pb.pt.LEG_NAMES[leg]} | {len(v['passes'])} | {fmt_pair(p)} | "
                f"{j['gfull']:+.2f} | {j['g1']:+.2f} | {j['g2']:+.2f} | {j['g3']:+.2f} | "
                f"{(mm['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{mm['avg_pos']:.1%} |")
        else:
            p = v["top"][0]
            mm, j = v["res"][p]
            lines.append(
                f"| {pb.pt.LEG_NAMES[leg]} | 0 | —（最高非基准 {fmt_pair(p)}） | "
                f"{j['gfull']:+.2f} | {j['g1']:+.2f} | {j['g2']:+.2f} | {j['g3']:+.2f} | "
                f"{(mm['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{mm['avg_pos']:.1%} |")
    lines.append("")

    if pass_legs:
        lines += ["## 3. 通过方案明细", ""]
        for leg in pass_legs:
            v = data[leg]
            b = v["b"]
            ps = sorted(v["passes"], key=lambda p: -v["res"][p][1]["gfull"])
            lines += [f"### {pb.pt.LEG_NAMES[leg]}（通过 {len(ps)}/35）", "",
                      "| 趋势档/震荡档 | 全样本差 | 前30%差 | 中30%差 | 后40%差 | "
                      "MDD(候选) | MDD差(pp) | 仓位(基准→候选) | 原因 |",
                      "|---|---:|---:|---:|---:|---:|---:|---|---|"]
            for p in ps:
                mm, j = v["res"][p]
                lines.append(
                    f"| {fmt_pair(p)} | {j['gfull']:+.2f} | {j['g1']:+.2f} | "
                    f"{j['g2']:+.2f} | {j['g3']:+.2f} | {mm['full_mdd']:.1%} | "
                    f"{(mm['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                    f"{b['avg_pos']:.1%}→{mm['avg_pos']:.1%} | {reason(j)} |")
            lines.append("")
            comps = clusters(ps)
            lines += ["连续平台块：", "",
                      "| 平台块 | 趋势档范围 | 震荡档范围 | 格数 | 最高全样本差 | 含 lo=0 |",
                      "|---|---|---|---:|---:|---|"]
            for idx, comp in enumerate(sorted(comps, key=lambda x: -len(x)), 1):
                his = sorted({p[0] for p in comp})
                los = sorted({p[1] for p in comp})
                bg = max(v["res"][p][1]["gfull"] for p in comp)
                lines.append(
                    f"| #{idx} | {his[0] * 100:.1f}%~{his[-1] * 100:.1f}% | "
                    f"{los[0] * 100:.1f}%~{los[-1] * 100:.1f}% | {len(comp)} | "
                    f"{bg:+.2f} | {'是' if los[0] == 0 else '否'} |")
            lines.append("")

    lines += ["## 4. 各腿前 5 个非基准候选（按全样本夏普差排序）", ""]
    for leg in LEGS:
        v = data[leg]
        b = v["b"]
        lines += [f"### {pb.pt.LEG_NAMES[leg]}（基准 {fmt_pair(v['base'])}）", "",
                  "| 趋势档/震荡档 | 全样本差 | 前30%差 | 中30%差 | 后40%差 | "
                  "MDD差(pp) | 仓位变化 | 分段全过 | 原因 |",
                  "|---|---:|---:|---:|---:|---:|---|---|---|"]
        for p in v["top"]:
            mm, j = v["res"][p]
            all3 = (j["g1"] > 0) and (j["g2"] > 0) and (j["g3"] > 0)
            lines.append(
                f"| {fmt_pair(p)} | {j['gfull']:+.2f} | {j['g1']:+.2f} | "
                f"{j['g2']:+.2f} | {j['g3']:+.2f} | "
                f"{(mm['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{mm['avg_pos']:.1%} | "
                f"{'✓' if all3 else '✗'} | {reason(j)} |")
        lines.append("")

    total = sum(len(data[l]["passes"]) for l in LEGS)
    lines += ["## 5. 结论", "",
              f"- 35 对网格 × {len(LEGS)} 只标的，相对 ER10/20 基准共 **{len(pass_legs)}/{len(LEGS)} 只、{total} 对通过**。"]
    for leg in LEGS:
        v = data[leg]
        b = v["b"]
        ps = v["passes"]
        if ps:
            rows = sorted(ps, key=lambda p: -v["res"][p][1]["gfull"])
            for p in rows[:5]:
                mm, j = v["res"][p]
                lines.append(
                    f"- **{pb.pt.LEG_NAMES[leg]}** 通过 {fmt_pair(p)}："
                    f"全样本 {j['gfull']:+.2f}、前30% {j['g1']:+.2f}、中30% {j['g2']:+.2f}、"
                    f"后40% {j['g3']:+.2f}、MDD {mm['full_mdd']:.1%}"
                    f"（{'+' if mm['full_mdd'] >= b['full_mdd'] else ''}"
                    f"{(mm['full_mdd'] - b['full_mdd']) * 100:.1f}pp）、"
                    f"仓位 {b['avg_pos']:.1%}→{mm['avg_pos']:.1%}。")
            if len(rows) > 5:
                lines.append(f"  （另有 {len(rows) - 5} 对通过未列出；完整列表见 §3。）")
        else:
            p = v["top"][0]
            mm, j = v["res"][p]
            lines.append(
                f"- **{pb.pt.LEG_NAMES[leg]}** 0 对通过；最高非基准 {fmt_pair(p)}："
                f"全样本 {j['gfull']:+.2f}、前30% {j['g1']:+.2f}、中30% {j['g2']:+.2f}、"
                f"后40% {j['g3']:+.2f}，未通过原因：{reason(j)}。")
    lines += ["", "> 本探针只给结论，未改任何策略代码。"
                  "是否写入 `TV_BY_LEG` / `TV` / `TV_LOW` 须经用户明确指令（AGENTS.md §9）。"]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    print(f"通过标的 {len(pass_legs)}/{len(LEGS)}，共 {total} 对")
    for leg in LEGS:
        v = data[leg]
        p = (max(v["passes"], key=lambda x: v["res"][x][1]["gfull"])
             if v["passes"] else v["top"][0])
        j = v["res"][p][1]
        print("%-8s 通过%2d/35 代表%s 全%+.2f 前%+.2f 中%+.2f 后%+.2f 仓位%.0f%%→%.0f%%"
              % (pb.pt.LEG_NAMES[leg], len(v["passes"]), fmt_pair(p),
                 j["gfull"], j["g1"], j["g2"], j["g3"],
                 v["b"]["avg_pos"] * 100, v["res"][p][0]["avg_pos"] * 100))


if __name__ == "__main__":
    main()
