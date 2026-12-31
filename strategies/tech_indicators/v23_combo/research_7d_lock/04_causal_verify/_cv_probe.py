#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""V23 · 04 步探索：分块/净化交叉验证（blocked & purged CV）诊断。

别人推荐的三条防过拟合方法里，「参数平台」已在 04 步 §3 邻域实现（并用 nb_ratio
在 `_scheme_probe` 里量化过），「滚动样本外」已在 `_scheme_probe` 的 8 折 walk-forward
实现；本脚本补上唯一缺的**分块交叉验证**，且按时间序列口径加净化间隔（ embargo ）：

  - 把有效区间（预热后）按交易日等分为 5 块；
  - 每折以 1 块为留出测试块、其余 4 块拼接为训练块，训练/测试交界两侧各剔除
    EMBARGO 根（覆盖 7 日锁仓 + T+1 成交 + 指标窗口的溢出）；
  - 每折在**只用训练块**的前提下，按 3 种预注册规则从已冻结的 23 个核心机制里选：
      A. 训练块 ΔSharpe 最高（现行排序的等价键）
      B. 训练块逐块最差 ΔSharpe 最高（maximin 稳健键）
      C. 训练块多键共识前 3（Δ / 最差块 / 块胜率各取名次求和）
  - 在留出块上评估所选策略的 ΔSharpe 及其在 23 个机制中的百分位（1=最好）；
    百分位消除了「该块锚定本身强弱」的影响。

⚠ 23 个机制本身是 03 步用全样本选出来的，因此本 CV 测的是「在这 23 个里再选」
的泛化能力，对全搜索 1173 个配置的选择偏差是**乐观下界**，不能当作独立验收。

不改 01~03 步，不改 `_causal_verify.*`；研究产物，不进每日操作报告 / 调度（AGENTS §9/§11）。

用法：python strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_cv_probe.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_V23 = os.path.dirname(_RES)
_OPT = os.path.join(_RES, "03_combo_opt")
for _p in (_HERE, _RES, _V23, _OPT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _causal_verify as CV  # noqa: E402
import _locked_common as C  # noqa: E402
import _combo_opt as CO  # noqa: E402

OUT_MD = os.path.join(_HERE, "_cv_probe.md")
OUT_JSON = os.path.join(_HERE, "_cv_probe.json")
OPT_JSON = os.path.join(_OPT, "_combo_opt.json")
CV_JSON = os.path.join(_HERE, "_causal_verify.json")
N_FOLDS = 5
EMBARGO = 20  # 交易日，覆盖 7 自然日锁仓 + T+1 成交 + 指标滚动溢出


def md_table(header, rows):
    lines = ["| " + " | ".join(str(h) for h in header) + " |"]
    lines.append("|" + "---|" * len(header))
    for r in rows:
        lines.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(lines)


def main():
    opt = json.load(open(OPT_JSON, encoding="utf-8"))
    cv = json.load(open(CV_JSON, encoding="utf-8"))
    panel = C.load_panel()
    cores = list(cv["cores"])
    anchor = opt["anchor"]
    start0 = panel["W"] + 1
    D = panel["D"]

    ret = {}
    for lab in [anchor] + cores:
        w = CO.build_from_label(lab, panel)
        h, pen = C._locked_decision(w, panel, ret_cost=True)
        ret[lab] = CV._locked_port_ret(h, pen, panel)

    def shp_cat(lab, segs):
        """拼接多个不重叠区间的日收益，按 bar 数 365 折算夏普（同一口径可比）。"""
        r = np.concatenate([ret[lab][a:b] for a, b in segs])
        eq = np.cumprod(1.0 + r)
        return float(panel["cost"].perf(eq)["sharpe"])

    # 5 个等长连续块（有效区间 [start0, D)）
    edges = np.linspace(start0, D, N_FOLDS + 1).round().astype(int)
    blocks = [(int(edges[k]), int(edges[k + 1])) for k in range(N_FOLDS)]

    records = []
    for k, (ta, tb) in enumerate(blocks):
        test_segs = [(ta, tb)]
        train_segs = []
        for j, (a, b) in enumerate(blocks):
            if j == k:
                continue
            aa = a + (EMBARGO if j > k else 0)
            bb = b - (EMBARGO if j < k else 0)
            if bb - aa >= 20:
                train_segs.append((aa, bb))
        # 训练块每块单独算 Δ，用于 maximin / 块胜率
        train_blocks = []
        for a, b in train_segs:
            anc = shp_cat(anchor, [(a, b)])
            train_blocks.append({lab: shp_cat(lab, [(a, b)]) - anc for lab in cores})
        # 训练整体 Δ
        anc_tr = shp_cat(anchor, train_segs)
        tr_d = {lab: shp_cat(lab, train_segs) - anc_tr for lab in cores}
        # 留出块 Δ 与名次（1 = 最好）
        anc_te = shp_cat(anchor, test_segs)
        te_d = {lab: shp_cat(lab, test_segs) - anc_te for lab in cores}
        te_rank = {lab: i + 1 for i, lab in enumerate(sorted(cores, key=lambda l: -te_d[l]))}
        n_tb = len(train_blocks)
        min_blk = {
            lab: min(tb[lab] for tb in train_blocks) for lab in cores
        }
        win_blk = {
            lab: sum(tb[lab] > 0 for tb in train_blocks) / n_tb for lab in cores
        }
        # 规则 A：训练整体 ΔSharpe 第一
        pick_a = max(cores, key=lambda l: tr_d[l])
        # 规则 B：逐训练块最差 ΔSharpe 第一
        pick_b = max(cores, key=lambda l: (min_blk[l], tr_d[l]))
        # 规则 C：三键（训练 Δ / 最差块 / 块胜率）名次求和最小，取前三
        ranks = {
            "d": {lab: i + 1 for i, lab in enumerate(sorted(cores, key=lambda l: -tr_d[l]))},
            "m": {lab: i + 1 for i, lab in enumerate(sorted(cores, key=lambda l: -min_blk[l]))},
            "w": {lab: i + 1 for i, lab in enumerate(sorted(cores, key=lambda l: -win_blk[l]))},
        }
        borda = {
            lab: ranks["d"][lab] + ranks["m"][lab] + ranks["w"][lab] for lab in cores
        }
        pick_c = sorted(cores, key=lambda l: borda[l])[:3]
        records.append(
            {
                "fold": k + 1,
                "test_range": [int(ta), int(tb)],
                "all_test_mean": float(np.mean(list(te_d.values()))),
                "all_test_median": float(np.median(list(te_d.values()))),
                "train_pick_A": pick_a,
                "train_pick_A_test_d": te_d[pick_a],
                "train_pick_A_test_rank": te_rank[pick_a],
                "train_pick_B": pick_b,
                "train_pick_B_test_d": te_d[pick_b],
                "train_pick_B_test_rank": te_rank[pick_b],
                "train_pick_C_top3": pick_c,
                "train_pick_C_test_d_mean": float(np.mean([te_d[l] for l in pick_c])),
                "train_pick_C_test_rank_mean": float(np.mean([te_rank[l] for l in pick_c])),
            }
        )

    def agg(key):
        v = np.array([r[key] for r in records], dtype=float)
        return {
            "mean": float(v.mean()),
            "median": float(np.median(v)),
            "best_rank_hits": int(np.sum(v <= 5)),
            "n": int(len(v)),
        }

    summary = {
        "A_训练Δ最高": {
            "test_d": agg("train_pick_A_test_d"),
            "test_rank": agg("train_pick_A_test_rank"),
            "picks": [r["train_pick_A"] for r in records],
        },
        "B_训练最差块最高": {
            "test_d": agg("train_pick_B_test_d"),
            "test_rank": agg("train_pick_B_test_rank"),
            "picks": [r["train_pick_B"] for r in records],
        },
        "C_三键共识top3": {
            "test_d": agg("train_pick_C_test_d_mean"),
            "test_rank": agg("train_pick_C_test_rank_mean"),
            "picks": [r["train_pick_C_top3"] for r in records],
        },
        "全23机制均值(随机对照)": {
            "test_d": agg("all_test_mean"),
            "test_rank": {"mean": 12.0, "median": 12.0},
        },
        "全23机制中位": {"test_d": agg("all_test_median")},
    }
    result = {
        "anchor": anchor,
        "n_folds": N_FOLDS,
        "embargo_bars": EMBARGO,
        "blocks": blocks,
        "records": records,
        "summary": summary,
        "caveat": "23 个核心机制来自全样本 03 步筛选，本 CV 仅检验在这 23 个内再选的泛化，属乐观下界",
    }
    json.dump(result, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    L = [
        "# V23 · 04 步 · 分块/净化交叉验证（blocked & purged CV）",
        "",
        "> 脚本 `strategies/tech_indicators/v23_combo/research_7d_lock/04_causal_verify/_cv_probe.py`"
        f" · 锚定 **{anchor}** · {N_FOLDS} 折按交易日等分（有效区间 `W+1..D`），"
        f"训练/测试交界两侧各净化 {EMBARGO} 根",
        "> ⚠ 23 个核心机制本身是 03 步全样本筛出来的，本 CV 只检验「在这 23 个里再选」的泛化，"
        "对全搜索 1173 个配置的选择偏差是乐观下界，不能当作独立验收。",
        "> 研究产物，不进每日操作报告 / 调度（AGENTS §9/§11）；模拟结果，非投资建议。",
        "",
        "## 1. 逐折结果（ΔSharpe 相对锚定；名次 1 = 留出块 23 个里最好）",
        "",
        md_table(
            [
                "折",
                "全池均Δ",
                "A 训练Δ选",
                "A 留出Δ/名次",
                "B 最差块选",
                "B 留出Δ/名次",
                "C 共识top3留出Δ/均名次",
            ],
            [
                [
                    r["fold"],
                    f"{r['all_test_mean']:+.3f}",
                    f"`{r['train_pick_A'][:26]}`",
                    f"{r['train_pick_A_test_d']:+.3f} / {r['train_pick_A_test_rank']}",
                    f"`{r['train_pick_B'][:26]}`",
                    f"{r['train_pick_B_test_d']:+.3f} / {r['train_pick_B_test_rank']}",
                    f"{r['train_pick_C_test_d_mean']:+.3f} / {r['train_pick_C_test_rank_mean']:.1f}",
                ]
                for r in records
            ],
        ),
        "",
        "## 2. 汇总（名次 ≤5 记为命中前 5）",
        "",
        md_table(
            ["规则", "留出Δ均值", "留出Δ中位", "留出均名次", "前5命中/折数"],
            [
                [
                    name,
                    f"{s['test_d']['mean']:+.3f}",
                    f"{s['test_d']['median']:+.3f}",
                    f"{s['test_rank']['mean']:.1f}" if "mean" in s.get("test_rank", {}) else "—",
                    f"{s['test_rank']['best_rank_hits']}/{N_FOLDS}"
                    if "best_rank_hits" in s.get("test_rank", {})
                    else "—",
                ]
                for name, s in summary.items()
            ],
        ),
        "",
        "> 研究产物，模拟结果，非投资建议。",
    ]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print("written", OUT_MD, OUT_JSON)
    for name, s in summary.items():
        print(
            name,
            "Δmean",
            round(s["test_d"]["mean"], 3),
            "Δmed",
            round(s["test_d"]["median"], 3),
            "rank",
            s.get("test_rank", {}).get("mean"),
            "top5",
            s.get("test_rank", {}).get("best_rank_hits"),
        )
    for r in records:
        print(
            "fold",
            r["fold"],
            "A",
            r["train_pick_A"][:32],
            round(r["train_pick_A_test_d"], 3),
            r["train_pick_A_test_rank"],
            "| B",
            r["train_pick_B"][:32],
            round(r["train_pick_B_test_d"], 3),
            r["train_pick_B_test_rank"],
            "| C",
            round(r["train_pick_C_test_d_mean"], 3),
            round(r["train_pick_C_test_rank_mean"], 1),
        )


if __name__ == "__main__":
    main()
