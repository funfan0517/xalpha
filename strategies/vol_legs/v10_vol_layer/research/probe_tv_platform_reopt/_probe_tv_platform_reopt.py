# -*- coding: utf-8 -*-
"""V10：以 2026-12-16 新生产档为基准，按同一 35 对网格复扫各腿两档 TV。

新生产基准（直接从 `vol_layer.tv_pair(leg)` 读取，不写死）：
- 中证A500 / 沪深300 / 科创50：趋势 20% / 震荡 0%（0/20）
- 恒生科技：20% / 5%
- 纳指100 / 标普500 / 黄金：全局 15% / 5%

网格与判定沿用 `probe_tv_platform_7030` 与 AGENTS.md §11：
趋势档 0%~40%（步长 5%）× 震荡档 0%~20%（步长 5%），lo≤hi，共 35 对；
前 70%/后 30% 两段夏普都更高、全样本夏普增幅 >0.1、MDD 恶化 ≤2pp、平均仓位暴露 ≥20%。
不重叠块 t + BH-FDR 仅参考，不作门槛。只做研究，不改生产。
产物：`_probe_tv_platform_reopt.md`（本目录）。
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

OUT = os.path.join(_HERE, "_probe_tv_platform_reopt.md")
LEGS = pb.LEGS
W = pb.W
SPLIT = pb.SPLIT
CUT_CHECK = pb.CUT_CHECK
PAIRS = pb.PAIRS


def main():
    out = {}
    for leg in LEGS:
        c = pb.ctx(leg)
        cut = W + int((c["n"] - W) * SPLIT)
        hi0, lo0 = pb.pt.vl.tv_pair(leg)
        hi0, lo0 = float(hi0), float(lo0)
        nb, sb = pb.run_pair(c, hi0, lo0)
        b = pb.metrics(nb, sb, cut)
        nav_p, st_p, _ = pb.pt.vl.build(leg)
        nv_p = pb.pt.vl.run_leg(st_p, nav_p)
        sanity = float((nb - nv_p).abs().max())
        res = {}
        for p in PAIRS:
            nav, st = pb.run_pair(c, *p)
            mm = pb.metrics(nav, st, cut)
            res[p] = (mm, pb.judge(mm, b))
        passes = [p for p in PAIRS if res[p][1]["ok"]]
        robust = [p for p in passes
                  if all(pb.eval_at(res[p][0]["nav"], nb, cf, res[p][0]["avg_pos"])["ok"]
                         for cf in CUT_CHECK)]
        others = [p for p in PAIRS if p != (hi0, lo0)]
        top = sorted(others, key=lambda p: -res[p][1]["gain_full"])[:5]
        out[leg] = dict(base=(hi0, lo0), b=b, sanity=sanity, res=res,
                        passes=passes, robust=robust, top=top)

    max_sanity = max(v["sanity"] for v in out.values())
    lines = [
        "# V10 · 新生产基准下复扫各腿两档 TV（35 对网格 + §11 五条）", "",
        "> 目的：2026-12-16 用户指定把中证A500 / 沪深300 / 科创50 改为 `趋势20% / 震荡0%`（0/20）、"
        "其他不变后，以新生产档为基准按同一网格再优化各腿两档。",
        "> 方法已纳入自适应波动层设计（`README.md` §3.3）。", "",
        "## 0. 方法与基准对齐", "",
        "- 网格：趋势档 0%~40%（步长 5%，9 档）× 震荡档 0%~20%（步长 5%，5 档），lo≤hi，共 35 对。",
        "- 判定（AGENTS.md §11 五条，须同时满足）：前 70% 夏普更高、后 30% 夏普更高、"
        "全样本夏普增幅 >0.1、MDD 恶化 ≤2pp、**修改后平均仓位暴露 ≥20%**。",
        "- 基准 = 当前 `vol_layer.tv_pair(leg)`；基准净值与 `vol_layer.build()` 逐位对齐："
        f"7 腿最大净值差 {max_sanity:.3e}。",
        "- 仅做研究，不改 `vol_layer.py` / 任何策略产物。", "",
        "## 1. 新生产基准现状", "",
        "| 腿 | 生产档(趋势/震荡) | 全样本夏普 | 前70% | 后30% | 全样本MDD | 平均仓位 | 调仓 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for leg in LEGS:
        v = out[leg]
        b = v["b"]
        hi0, lo0 = v["base"]
        lines.append(
            f"| {pb.pt.LEG_NAMES[leg]} | {hi0 * 100:.1f}%/{lo0 * 100:.1f}% | "
            f"{b['full_sh']:.2f} | {b['pre_sh']:.2f} | {b['post_sh']:.2f} | "
            f"{b['full_mdd']:.1%} | {b['avg_pos']:.1%} | {b['n_tr']} |")
    lines.append("")

    lines += ["## 2. 复扫总览：是否还有进一步可改的档位", "",
              "| 腿 | 通过/35 | 三切点全过 | 最高非基准档 | 全样本差 | 前70%差 | 后30%差 | "
              "MDD差(pp) | 仓位(基准→候选) | 未通过原因 |",
              "|---|---:|---:|---|---:|---:|---:|---:|---|---|"]
    total_pass = 0
    for leg in LEGS:
        v = out[leg]
        b = v["b"]
        total_pass += len(v["passes"])
        p = v["top"][0]
        mm, j = v["res"][p]
        lines.append(
            f"| {pb.pt.LEG_NAMES[leg]} | {len(v['passes'])} | {len(v['robust'])} | "
            f"{pb.fmt_pair(p)} | {j['gain_full']:+.2f} | {j['gain_pre']:+.2f} | "
            f"{j['gain_post']:+.2f} | {(mm['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
            f"{b['avg_pos']:.1%}→{mm['avg_pos']:.1%} | {pb.fmt_reason(j)} |")
    lines.append("")

    lines += ["## 3. 各腿前 5 个非基准候选（按全样本夏普差排序）", ""]
    for leg in LEGS:
        v = out[leg]
        b = v["b"]
        lines += [f"### {pb.pt.LEG_NAMES[leg]}（基准 {pb.fmt_pair(v['base'])}）", "",
                  "| 候选档(趋势/震荡) | 全样本差 | 前70%差 | 后30%差 | MDD差(pp) | "
                  "仓位变化 | §11 五条 | 原因 |",
                  "|---|---:|---:|---:|---:|---|---|---|"]
        for p in v["top"]:
            mm, j = v["res"][p]
            lines.append(
                f"| {pb.fmt_pair(p)} | {j['gain_full']:+.2f} | {j['gain_pre']:+.2f} | "
                f"{j['gain_post']:+.2f} | {(mm['full_mdd'] - b['full_mdd']) * 100:+.1f} | "
                f"{b['avg_pos']:.1%}→{mm['avg_pos']:.1%} | "
                f"{'✓' if j['ok'] else '✗'} | {pb.fmt_reason(j)} |")
        lines.append("")

    lines += ["## 4. 结论", "",
              f"- 35 对网格 × 7 腿，相对新生产基准共 **{total_pass} 对新增通过方案**。"]
    if total_pass == 0:
        lines.append(
            "- 7 条腿均无进一步满足 §11 五条（含平均仓位暴露 ≥20%）的档位："
            "当前配置（A500/沪深300/科创50 为 20%/0%，恒科 20%/5%，其余 15%/5%）"
            "在该 35 对网格下已是局部最优，不再调整。")
    else:
        for leg in LEGS:
            if out[leg]["passes"]:
                bp = max(out[leg]["passes"],
                         key=lambda p: out[leg]["res"][p][1]["gain_full"])
                j = out[leg]["res"][bp][1]
                lines.append(
                    f"- **{pb.pt.LEG_NAMES[leg]}**：新增通过 {pb.fmt_pair(bp)}"
                    f"（全样本 {j['gain_full']:+.2f}、前段 {j['gain_pre']:+.2f}、"
                    f"后段 {j['gain_post']:+.2f}）；需用户批准后才改生产。")
    lines += ["", "> 判定方法见 `README.md` §3.3；本探针未改任何策略代码。"]
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("WROTE " + OUT)
    for leg in LEGS:
        v = out[leg]
        p = v["top"][0]
        j = v["res"][p][1]
        print("%-8s 基准%s 通过%2d/35 最高候选%s 全%+.2f 前%+.2f 后%+.2f 仓位%.0f%%→%.0f%%"
              % (pb.pt.LEG_NAMES[leg], pb.fmt_pair(v["base"]), len(v["passes"]),
                 pb.fmt_pair(p), j["gain_full"], j["gain_pre"], j["gain_post"],
                 v["b"]["avg_pos"] * 100, v["res"][p][0]["avg_pos"] * 100))


if __name__ == "__main__":
    main()
