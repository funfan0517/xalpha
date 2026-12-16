# -*- coding: utf-8 -*-
"""V10：以 2026-12-16 落地后的当前生产档为基准（vol_layer.tv_pair 逐腿读取），
按 AGENTS.md §11 双路径（A 常规增强型 / B 回撤改善型）标准复扫 35 对两档 TV 网格。

只做研究，不改 vol_layer.py / 任何策略产物。产物：`_probe_tv_grid_303040_reopt.md`。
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
_P = os.path.join(_RES, "probe_tv_grid_303040", "_probe_tv_grid_303040.py")
_sf = importlib.util.spec_from_file_location("ptv303040", _P)
g = importlib.util.module_from_spec(_sf)
sys.modules["ptv303040"] = g
_sf.loader.exec_module(g)

OUT = os.path.join(_HERE, "_probe_tv_grid_303040_reopt.md")
LEGS = g.LEGS
PAIRS = g.PAIRS


def main():
    data = {}
    for leg in LEGS:
        c = g.pb.ctx(leg)
        edges = g.edges_of(c["n"])
        hi0, lo0 = g.pb.pt.vl.tv_pair(leg)
        hi0, lo0 = float(hi0), float(lo0)
        nb, sb = g.pb.run_pair(c, hi0, lo0)
        b = g.seg_metrics(nb, sb, edges)
        nav_p, st_p, _ = g.pb.pt.vl.build(leg)
        sanity = float((nb - g.pb.pt.vl.run_leg(st_p, nav_p)).abs().max())
        res = {}
        for p in PAIRS:
            nav, st = g.pb.run_pair(c, *p)
            mm = g.seg_metrics(nav, st, edges)
            res[p] = (mm, g.judge(mm, b))
        passes = [p for p in PAIRS if res[p][1]["ok"]]
        others = [p for p in PAIRS if p != (hi0, lo0)]
        top = sorted(others, key=lambda p: -res[p][1]["gfull"])[:5]
        data[leg] = dict(base=(hi0, lo0), b=b, sanity=sanity, edges=edges,
                         res=res, passes=passes, top=top)

    max_sanity = max(v["sanity"] for v in data.values())
    lines = [
        "# V10 · 落地后以新生产档为基准复扫两档 TV 网格（§11 双路径标准）", "",
        "> 问题：按 `probe_tv_grid_303040` 通过候选落地逐腿覆盖后，"
        "以新生产档为基准再扫 35 对，看是否有进一步通过方案。",
        "> 判定标准（AGENTS.md §11）：路径 A = 三段夏普都高于基准 + 全样本增幅 > 0.1 + MDD 恶化 ≤2pp；"
        "路径 B = 三段夏普绝对增幅 > -0.1 + 全样本增幅 > -0.1 + MDD 改善 > 5pp；"
        "两条路径均要求平均仓位暴露 ≥ 20%。", "",
        f"- 基准净值与 `vol_layer.build()` 逐位对齐：7 腿最大净值差 {max_sanity:.3e}。",
        "- 仅做研究，不改 `vol_layer.py` / 任何策略产物。", "",
        "## 1. 当前生产基准", "",
        "| 腿 | 基准档(趋势/震荡) | 全样本夏普 | 前30% | 中30% | 后40% | 全样本MDD | 平均仓位 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for leg in LEGS:
        v = data[leg]
        b = v["b"]
        lines.append(
            f"| {g.pb.pt.LEG_NAMES[leg]} | {g.fmt_pair(v['base'])} | {b['full_sh']:.2f} | "
            f"{b['sh1']:.2f} | {b['sh2']:.2f} | {b['sh3']:.2f} | "
            f"{b['full_mdd']:.1%} | {b['avg_pos']:.1%} |")
    lines += ["", "## 2. 复扫总览", "",
              "| 腿 | 通过/35 | 最佳非基准候选 | 全样本差 | 前30%差 | 中30%差 | 后40%差 | "
              "MDD差(pp) | 仓位(基准→候选) | 原因 |",
              "|---|---:|---|---:|---:|---:|---:|---:|---|---|"]
    total = 0
    for leg in LEGS:
        v = data[leg]
        b = v["b"]
        total += len(v["passes"])
        p = (max(v["passes"], key=lambda x: v["res"][x][1]["gfull"])
             if v["passes"] else v["top"][0])
        mm, j = v["res"][p]
        lines.append(
            f"| {g.pb.pt.LEG_NAMES[leg]} | {len(v['passes'])} | {g.fmt_pair(p)} | "
            f"{j['gfull']:+.2f} | {j['g1']:+.2f} | {j['g2']:+.2f} | {j['g3']:+.2f} | "
            f"{(mm['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
            f"{b['avg_pos']:.1%}→{mm['avg_pos']:.1%} | {g.reason(j)} |")

    lines += ["", "## 3. 结论", ""]
    if total == 0:
        lines.append("- 7 腿均 0 对新增通过方案，当前配置为该 35 对网格下的局部最优。")
    else:
        for leg in LEGS:
            v = data[leg]
            if not v["passes"]:
                continue
            ps = sorted(v["passes"], key=lambda p: -v["res"][p][1]["gfull"])
            for p in ps:
                mm, j = v["res"][p]
                lines.append(
                    f"- **{g.pb.pt.LEG_NAMES[leg]}** 通过 {g.fmt_pair(p)}："
                    f"全样本 {j['gfull']:+.2f}、前30% {j['g1']:+.2f}、中30% {j['g2']:+.2f}、"
                    f"后40% {j['g3']:+.2f}、仓位 {v['b']['avg_pos']:.1%}→{mm['avg_pos']:.1%}。")
    lines += ["", "> 是否继续改档须经用户明确指令（AGENTS.md §9）。"]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    print(f"新增通过合计 {total} 对")
    for leg in LEGS:
        v = data[leg]
        p = (max(v["passes"], key=lambda x: v["res"][x][1]["gfull"])
             if v["passes"] else v["top"][0])
        j = v["res"][p][1]
        print("%-8s 基准%s 通过%2d/35 代表%s 全%+.2f 前%+.2f 中%+.2f 后%+.2f %s"
              % (g.pb.pt.LEG_NAMES[leg], g.fmt_pair(v["base"]), len(v["passes"]),
                 g.fmt_pair(p), j["gfull"], j["g1"], j["g2"], j["g3"],
                 "通过" if j["ok"] else g.reason(j)))


if __name__ == "__main__":
    main()
