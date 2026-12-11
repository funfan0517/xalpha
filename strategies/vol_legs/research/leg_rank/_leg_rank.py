# -*- coding: utf-8 -*-
"""波动资产 · **一个流程**：先挑每腿最优三策略，再在前三之上找更优组合。

2026-12-10 合并：原来的 `research/best_by_leg/`（挑前三）与 `research/beat_best/`
（前三之上找组合）是两份独立流程、两套口径；现在收成一个入口、一份报告、**一把尺子**。

## 流程

1. **第一段（`_pick.py`）**：把家族里每个变种的原生引擎在七腿价格上重算，统一
   `7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓货基 1.40%`，按同尺夏普排出每腿前三
   （买入持有也参赛）；
2. **第二段（`_combo.py`）**：拿**本轮前三**构造组合/叠加候选（E2/E3 等权、
   MIN2/MAX2 双确认、ROT 月末轮动、SW MA200 切换、E2×TV10/15/20），同一把尺子重算，
   **全样本夏普 ≥ ★1+0.02 且后段 ≥ ★1后段+0.02** 才判「超越」；
3. 两段合并成一份 `_leg_rank.md`（§0~§7），机读见 `_leg_rank.jsonl`
   （第一段逐行）与 `_leg_rank_adopted.jsonl`（第二段落地的每腿采用项）。

## 费率口径（2026-12-10 用户指定，全仓库统一）

场外基金：**申购免费；7 个自然日内不满期的份额不许卖**（FIFO 顺延到满期），
满 7 天赎回免费、无佣金滑点；破锁才收 1.5%。实现 = `strategies/_exec_gate.py::gate`，
与 v12 / v14~v20 的回测、日报完全同一套。

## 窗口

`YEARS=None`（默认）→ 各腿全历史；`research/leg_rank_5y/_leg_rank_5y.py`（5 年）与
`research/leg_rank_3y/_leg_rank_3y.py`（3 年）是薄壳，把 `YEARS` 改掉再调 `main()`，
产出各自目录的 `_leg_rank_5y.*` / `_leg_rank_3y.*`。**同一份代码、同一套口径**，
三个窗口的差异只来自样本区间。3y 只做近期敏感性检验，不上看板、不进每日调度。

跑一次：
```
python strategies/vol_legs/research/leg_rank/_leg_rank.py
python strategies/vol_legs/research/leg_rank_5y/_leg_rank_5y.py
python strategies/vol_legs/research/leg_rank_3y/_leg_rank_3y.py
```

> 模拟结果，非投资建议。
"""
import io
import json
import os
import re
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))     # .../research/leg_rank
_RES = os.path.dirname(_HERE)                          # .../research
_VL = os.path.dirname(_RES)                            # strategies/vol_legs
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _VL not in sys.path:
    sys.path.insert(0, _VL)

import _pick as P  # noqa: E402
import _combo as C  # noqa: E402

YEARS = None                    # None = 全历史；5y 薄壳改成 5
WORD = "全历史"
OUT_MD = os.path.join(_HERE, "_leg_rank.md")
OUT_JSONL = os.path.join(_HERE, "_leg_rank.jsonl")          # 第一段逐行（`_pick` 写）
OUT_ADOPTED = os.path.join(_HERE, "_leg_rank_adopted.jsonl")  # 第二段落地项
OUT_PNG = os.path.join(_HERE, "_leg_rank_grid.png")

# 第二段的章节编号接在第一段（§0~§3）之后
_RENUM = (
    ("## 0. 口径与判定", "## 5. 组合段：口径与判定"),
    ("### 引擎加载自检", "### 5.1 引擎加载自检"),
    ("## 汇总", "## 6. 汇总：能超越的腿"),
    ("## 落地汇总：七条腿当前用哪支（含超越项）", "## 7. 落地汇总：七条腿当前用哪支"),
    ("## 结论与边界", "## 8. 结论与边界"),
)


def tops_from(picked):
    """`picked` -> `{leg: [(key, label), ...]}`（前三，顺序参与候选构造）。"""
    out = {}
    for leg in P.LEGS:
        info = picked.get(leg)
        if not info or not info["top"]:
            continue
        out[leg] = [(r["vx"], r["label"]) for r in info["top"]]
    return out


def renumber(md):
    """把第二段的章节号接到第一段后面，腿节降一级（`## 中证A500` → `###`）。"""
    for a, b in _RENUM:
        md = md.replace(a, b)
    return re.sub(r"^## (.+? —— 当前 ★1)", r"### \1", md, flags=re.M)


def adopted_records(detail, tops):
    """第二段落地的每腿采用项（供 `_daily_positions_5y.py` 之类取当日目标仓位）。"""
    recs = []
    for leg, d in detail.items():
        rows = tops.get(leg) or []
        if not rows:
            continue
        best = d["best"]
        ev = d["ev"]
        base_label = rows[0][1]
        idx = 0
        if best:
            idx = next((i for i, x in enumerate(ev) if x[0] == best[0]), 0)
        recs.append(dict(
            leg=leg, leg_name=C.NAMES[leg],
            top3=[dict(key=k, vx=k, label=lab) for k, lab in rows],
            base_key=rows[0][0], base_label=base_label,
            base_sharpe=d["base_f"]["sharpe"], base_post=d["base_p"]["sharpe"],
            adopted=(best[0] if best else base_label),
            adopted_kind=(best[0].split("→")[0].split(" ")[0] if best else "BASE"),
            adopted_idx=idx,
            attr=(d.get("attr") or None),
            sharpe=(best[2]["sharpe"] if best else d["base_f"]["sharpe"]),
            ann=(best[2]["ann"] if best else d["base_f"]["ann"]),
            mdd=(best[2]["mdd"] if best else d["base_f"]["mdd"]),
            post=(best[3]["sharpe"] if best else d["base_p"]["sharpe"]),
            start=str(d["px"].index[0].date()), end=str(d["px"].index[-1].date()),
        ))
    return recs


def main():
    print(f"=== 合并流程（{WORD}）：① 挑前三 → ② 找组合 ===")
    # 中间产物跟着 `OUT_MD` 走：5y 薄壳把 OUT_MD 指到 leg_rank_5y/，这里的 body 也落那边，
    # 否则 5y 会覆盖全历史版的 `_pick_body.md` / `_combo_body.md`（读起来完全同名的两份数）。
    _stem = OUT_MD[:-3] if OUT_MD.endswith(".md") else OUT_MD
    body_pick = _stem + "_pick_body.md"
    body_combo = _stem + "_combo_body.md"
    P.OUT_JSONL = OUT_JSONL
    P.OUT_MD = body_pick
    eng = C.Engines()
    _rows, picked, md_pick = P.run(eng=eng, years=YEARS, write=True)
    tops = tops_from(picked)
    if not tops:
        raise SystemExit("没有可参赛的腿，检查各变种产物是否齐全")
    md_combo, detail = C.run(tops=tops, eng=eng, years=YEARS, write=True,
                             out_md=body_combo, out_png=OUT_PNG)

    # ---- 合并成一份报告
    body_pick = md_pick.split("\n", 1)[1].lstrip("\n") if md_pick.startswith("#") else md_pick
    body_combo = renumber(md_combo)
    head = [f"# 波动资产 · 每腿最优三策略 + 前三之上的组合加强（{WORD}）", "",
            "> 由一个流程生成：**① 逐腿同尺重排前三 → ② 用前三构造组合候选**。"
            "两段共用同一把尺子（7 日锁仓 + 10pp 阈值 + 300 根预热 + 空仓货基 1.40%），"
            "所以「前三」与「组合」的夏普可直接对比。"
            + ("窗口版：`research/leg_rank_5y/_leg_rank_5y.py`（5 年）、"
               "`research/leg_rank_3y/_leg_rank_3y.py`（3 年，只做敏感性检验，不上看板）。"
               if YEARS is None else "全历史版：`research/leg_rank/_leg_rank.py`（同一份代码）。"),
            "> 模拟结果，非投资建议。", ""]
    md = "\n".join(head) + "\n" + body_pick + "\n" + body_combo
    with io.open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)
    recs = adopted_records(detail, tops)
    with io.open(OUT_ADOPTED, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[ok] {OUT_MD}")
    print(f"[ok] {OUT_ADOPTED}")
    print(f"[ok] {OUT_PNG}")
    return md


if __name__ == "__main__":
    main()
