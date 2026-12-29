# -*- coding: utf-8 -*-
"""标的池扩充研究 · 12 只新增标的的选规则重研（复用 leg_rank_v2 全套冻结口径）。

标的来自 `data/reference/_universe.md` 的 #104/#105/#106/#107/#108/#111/#112/
#205/#206/#207/#208/#210，价格用真实指数收盘（`_universe_index_klines.json`），
OHLCV 用 `data/market/_universe_index_ohlcv.json`（`_universe12.py` 维护）。

**不改动原七腿与 `leg_rank_v2` 的任何代码/产物**：
- 在本进程内把 `_combo.vdata.series_for_leg`、`_combo.NAMES/CODES`、`_leg_rank_v2.LEGS/OLD_TOP`
  切换到 12 只扩充标的；
- `U12Engines` 继承 `_combo.Engines`，纯价格引擎（v1/v2/v3/v7/v10）直接复用，
  依赖 `frame(leg)` 的引擎（v12/v13/v22/v23）注入 `_universe12.frame(leg)`；
- v5 黄金专属规则不参与（12 只标的中无黄金），其余 9 支引擎、阶段一三闸 +
  闸2 一致性 + 闸3 换手 + 留出段、阶段二组合优化、阶段三每日操作报告完全同尺。

产物（与 `leg_rank_v2` 同构，放在本目录）：
- `layer_on/`：`_leg_rank_universe12.md` / `.jsonl` / `_combo.jsonl`
  + `_daily_report.md` / `_daily_report.json` + `charts/`；
- `layer_off/`：`_leg_rank_universe12_off.*` / `_daily_report_off.*` + `charts/`。

重跑：
    python strategies/vol_legs/research/leg_rank_universe12/_leg_rank_universe12.py
    python strategies/vol_legs/research/leg_rank_universe12/_leg_rank_universe12.py --off
模拟结果，非投资建议。
"""
from __future__ import annotations

import io
import json
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_RES = os.path.dirname(_HERE)
_VL = os.path.dirname(_RES)
_LR2 = os.path.join(_RES, "leg_rank_v2")
for _p in (_HERE, _LR2, _VL):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _universe12 as U  # noqa: E402
import _leg_rank_v2 as LR  # noqa: E402
import _combo as C  # noqa: E402

# ---------------------------------------------------------------- 同尺口径注入
os.environ["XALPHA_VOL_LAYER_OFF"] = "1"

_ORIG_SERIES = C.vdata.series_for_leg


def _patched_series(leg):
    return U.series(leg) if leg in U.BY_CODE else _ORIG_SERIES(leg)


C.vdata.series_for_leg = _patched_series
C.NAMES.update(U.NAMES)
C.CODES.update(U.CODES)
LR.LEGS = U.LEGS
LR.NAMES = C.NAMES
LR.OLD_TOP.update({leg: [] for leg in U.LEGS})

# 引擎内部按 leg 查名称/数据时，给 12 只标的打上同尺入口（不改磁盘文件）
import _idxcache as IDXC  # noqa: E402
import rule as VLRULE  # noqa: E402
import v12_octo_trend.rule as R12  # noqa: E402
import v13_quad_9grid.rule as R13  # noqa: E402
import v12_octo_trend.data as D12  # noqa: E402
import v13_quad_9grid.data as D13  # noqa: E402

_ORIG_IDX_FRAME = IDXC.frame
_ORIG_D12_FRAME = D12.frame
_ORIG_D13_FRAME = D13.frame
R12.NAMES.update(U.NAMES)
R13.NAMES.update(U.NAMES)


def _patched_idx_frame(leg, *a, **kw):
    return U.frame(leg) if leg in U.BY_CODE else _ORIG_IDX_FRAME(leg, *a, **kw)


def _patched_d12_frame(leg, *a, **kw):
    return U.frame(leg) if leg in U.BY_CODE else _ORIG_D12_FRAME(leg, *a, **kw)


def _patched_d13_frame(leg, *a, **kw):
    return U.frame(leg) if leg in U.BY_CODE else _ORIG_D13_FRAME(leg, *a, **kw)


IDXC.frame = _patched_idx_frame
D12.frame = _patched_d12_frame
D13.frame = _patched_d13_frame


class U12Engines(C.Engines):
    """与 `_combo.Engines` 完全同尺，仅把 12 只标的的 OHLCV 指向 `_universe12.frame`。"""

    def __init__(self):
        super().__init__()
        # Engines 的隔离导入让每个引擎持有各自的 `data` 模块实例，逐一注入 series_for_leg
        for mod in self.mods.values():
            vd = getattr(mod, "vdata", None)
            if vd is not None:
                vd.series_for_leg = _patched_series
        # `_ctx()` 隔离导入会重建 rule，给 v12/v13 的引擎内 rule 注册名称
        for k in ("v12", "v13"):
            getattr(self.mods[k], "rule").NAMES.update(U.NAMES)
        # v23 的隔离上下文会重导 `_idxcache`，故直接改其模块级 frame 走本数据层
        m23 = self.mods["v23"]
        orig = m23.frame

        def _frame23(leg):
            return U.frame(leg) if leg in U.BY_CODE else orig(leg)

        m23.frame = _frame23

    def hold(self, key, leg, px):
        if leg not in U.BY_CODE:
            return super().hold(key, leg, px)
        if key == "bh":
            return pd.Series(1.0, index=px.index, dtype="float64")
        if key in ("v1", "v2", "v3", "v7", "v10"):
            # 纯价格引擎 / 走 series_for_leg，已注入，与七腿完全同一段代码
            return super().hold(key, leg, px)
        if key == "v12":
            with self._ctx(key):
                r = self.mods[key].backtest_leg(leg, df=U.frame(leg))
                h = r["w"].reindex(px.index).ffill().fillna(0.0).shift(1).fillna(0.0)
        elif key == "v13":
            with self._ctx(key):
                sm = self.mods[key].state_machine(U.frame(leg), callback_add=True)
                h = sm["w"].reindex(px.index).ffill().fillna(0.0).shift(1).fillna(0.0)
        elif key in ("v22", "v23"):
            with self._ctx(key):
                h = self.mods[key].state_series(leg).reindex(px.index).ffill().fillna(0.0)
        else:
            raise KeyError(f"{leg} 不支持引擎 {key}")
        return h.reindex(px.index).fillna(0.0).clip(0.0, 1.0)


_OUT_ON = os.path.join(_HERE, "layer_on")
_OUT_OFF = os.path.join(_HERE, "layer_off")


def _out_paths(layer_on=True):
    d = _OUT_ON if layer_on else _OUT_OFF
    cdir = os.path.join(d, "charts")
    sfx = "" if layer_on else "_off"
    base = "_leg_rank_universe12" + sfx
    return dict(
        md=os.path.join(d, base + ".md"),
        jsonl=os.path.join(d, base + ".jsonl"),
        daily_md=os.path.join(d, "_daily_report" + sfx + ".md"),
        daily_json=os.path.join(d, "_daily_report" + sfx + ".json"),
        chart_dir=cdir,
    )


def _preface(layer_on):
    tag = "统一开自适应波动层" if layer_on else "关自适应波动层（对照）"
    lines = [
        f"> **扩充标的口径（{tag}）**：本报告的 12 只标的取自 "
        "`data/reference/_universe.md` 的 #104/#105/#106/#107/#108/#111/#112/"
        "#205/#206/#207/#208/#210，由 `pipeline.universe.parse()` 派生；"
        "判定口径、超参、阶段一/二/三逻辑与 `leg_rank_v2` 完全冻结一致，"
        "仅把数据层换为真实指数 OHLCV（`data/market/_universe_index_ohlcv.json`）。",
        "> 与七腿的差异：① 无黄金腿，v5 不参与；② 12 只标的无逐腿定制 TV，"
        "开层波动层统一用全局默认 `ER10/20` 两档（20%/10%），不做事后调档；"
        "③ FTSE.GI / GDAXI.GI / N225.GI 仅约 1000 根、且上游成交量有 11%~28% 缺失，"
        "按冻结口径判「样本不足」只描述不参与定级，其量能类信号仅供参考；"
        "④ 中证系列首行基日占位 `2005-01-01` 已剔除，收盘一律以 `_universe_index_klines.json` 为准。",
        "",
        "|标的|编号|场外代码|场内代理|跟踪指数|根数|量覆盖|",
        "|---|---|---|---|---|---:|---:|",
    ]
    for m in U.META:
        s = U.series(m["code"])
        lines.append(
            f"|{m['name']}|#{m['num']}|{m['off_code']}|{m['inner_code'] or '—'}|"
            f"`{m['index_code']}`|{len(s)}|{U.volume_coverage(m['code']):.0%}|")
    lines.append("")
    return "\n".join(lines) + "\n"


def main(layer_on=True):
    eng = U12Engines()
    rows, combo_rows, ledgers, grid_items = [], [], [], []
    sfx = "" if layer_on else "_off"
    P = _out_paths(layer_on)
    for leg in U.LEGS:
        print(f"[leg_rank_universe12] {leg} ({U.NAMES[leg]}) ...", flush=True)
        ctx = LR.evaluate_leg(leg, eng, rows, layer_on)
        crows, ledger = LR.evaluate_combo(leg, rows, ctx, layer_on)
        combo_rows += crows
        chart_name = f"_curves_{leg}{sfx}.png"
        LR.plot_leg_curves(leg, ledger.get("final_compare", []),
                           ctx.get("final_curves", {}), ctx["px"],
                           os.path.join(P["chart_dir"], chart_name), layer_on)
        ledger["chart"] = "charts/" + chart_name
        ledger["meta"] = U.BY_CODE[leg]
        ledger["volume_coverage"] = U.volume_coverage(leg)
        grid_items.append((leg, ledger.get("final_compare", []),
                           ctx.get("final_curves", {}), ctx["px"]))
        ledgers.append(ledger)
        print(f"[leg_rank_universe12]   stage2 {leg}: {len(crows)} candidates, "
              f"adopted={ledger.get('adopted')}", flush=True)
    grid_name = f"_curves_grid{sfx}.png"
    LR.plot_grid_curves(grid_items, os.path.join(P["chart_dir"], grid_name), layer_on,
                        head="12 标的四策略同尺净值 · 总图")
    grid_chart = "charts/" + grid_name

    body = LR.build_md(rows, layer_on, combo_rows, ledgers)
    # 换标题并插入扩充标的口径段（保持下文节号与 leg_rank_v2 对齐）
    body = body.replace("# 波动资产 · 选规则重研", "# 标的池扩充 · 选规则重研", 1)
    body = body.replace(
        "> 与原报告（旧 `leg_rank/_leg_rank_pick_body.md`，目录已删除）的差异：**所有候选统一叠加 V10 自适应波动层后再排名**；"
        "原报告是关层口径（V10 退化为买入持有）。模拟结果，非投资建议。",
        "> 本报告沿用 `leg_rank_v2` 的冻结口径与同尺引擎（`_combo.py`）；开层/关层两版并列，"
        "与七腿原研究一一对应，仅标的池与数据层扩充。模拟结果，非投资建议。", 1)
    body = body.replace("## 0. 冻结超参（看结果前定好）",
                        _preface(layer_on) + "## 0. 冻结超参（看结果前定好）", 1)
    body = body.replace("strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py",
                        "strategies/vol_legs/research/leg_rank_universe12/_leg_rank_universe12.py")
    daily_md = LR.build_daily_report(ledgers, layer_on, grid_chart)
    daily_md = daily_md.replace("七腿", "12 标的").replace(
        "strategies/vol_legs/research/leg_rank_v2/_leg_rank_v2.py",
        "strategies/vol_legs/research/leg_rank_universe12/_leg_rank_universe12.py")
    payload = LR.build_daily_payload(ledgers, layer_on, grid_chart)
    payload["universe"] = U.META
    with io.open(P["md"], "w", encoding="utf-8") as f:
        f.write(body)
    with io.open(P["jsonl"], "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with io.open(P["jsonl"].replace(".jsonl", "_combo.jsonl"), "w", encoding="utf-8") as f:
        for lg in ledgers:
            f.write(json.dumps(lg, ensure_ascii=False, sort_keys=True) + "\n")
        for r in combo_rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with io.open(P["daily_md"], "w", encoding="utf-8") as f:
        f.write(daily_md)
    with io.open(P["daily_json"], "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    n_conf = sum(1 for r in rows if r["tier"] == "配置")
    n_adopt = sum(1 for r in combo_rows if r["tier"] == "采纳")
    print(f"[leg_rank_universe12] 阶段一 {len(rows)} 条（配置 {n_conf}）；"
          f"阶段二候选 {len(combo_rows)} 条（采纳 {n_adopt}）→ {P['md']}")
    print(f"[leg_rank_universe12] 阶段三每日操作报告 → {P['daily_md']}")
    write_summary()
    return rows, combo_rows


def write_summary():
    """两口径跑完后生成一页总览 `_summary.md`（读机读产物，不重算）。"""
    on, off = _out_paths(True), _out_paths(False)
    if not (os.path.exists(on["daily_json"]) and os.path.exists(off["daily_json"])):
        return
    from datetime import date

    def _load(path):
        with io.open(path, encoding="utf-8") as f:
            return json.load(f)

    def _stage1(path):
        out = {}
        with io.open(path, encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                out.setdefault(r["leg"], []).append(r)
        return out

    def _ledgers(path):
        out = {}
        with io.open(path, encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if r.get("record_type") == "ledger":
                    out[r["leg"]] = r
        return out

    s1_on, s1_off = _stage1(on["jsonl"]), _stage1(off["jsonl"])
    ld_on = _ledgers(on["jsonl"].replace(".jsonl", "_combo.jsonl"))
    ld_off = _ledgers(off["jsonl"].replace(".jsonl", "_combo.jsonl"))
    d_on = {x["leg"]: x for x in _load(on["daily_json"])["legs"]}
    d_off = {x["leg"]: x for x in _load(off["daily_json"])["legs"]}

    def _best(rws):
        conf = [r for r in rws if r["tier"] == "配置"]
        if not conf:
            return "—"
        b = max(conf, key=lambda r: r["delta_full"])
        return f"{b['key']}（Δ{b['delta_full']:+.2f}）"

    def _today(d, role):
        for r in d.get("recommendations", []):
            if r["role"] == role:
                return "—" if r.get("today") is None else f"{r['today'] * 100:.1f}%"
        return "—"

    lines = [
        "# 标的池扩充 · 12 只新增标的选规则研究 一页总览",
        "",
        f"> 生成 {date.today()} · 脚本 `strategies/vol_legs/research/leg_rank_universe12/_leg_rank_universe12.py`"
        " · 口径与 `leg_rank_v2` 完全冻结一致（见 `layer_on/_leg_rank_universe12.md` §0）· 机械规则输出，非投资建议。",
        "",
        "> **不构成日内/每日操作看板上板**：按 AGENTS.md §9，本目录仅为研究产物，"
        "未改 `pipeline/strategies.json` 与任何每日调度脚本。",
        "",
        "|#|标的|指数|根数|量覆盖|样本|开层最优单体|开层采纳组合|开层今日组合|关层最优单体|关层采纳组合|关层今日组合|",
        "|---|---|---|---:|---:|---|---|---|---|---|---|---|",
    ]
    for m in U.META:
        leg = m["code"]
        s = U.series(leg)
        ok = all(r["sample_ok"] for r in s1_on.get(leg, []))
        rec_on = d_on.get(leg, {})
        rec_off = d_off.get(leg, {})
        lines.append("|" + "|".join([
            f"#{m['num']}", m["name"], f"`{m['index_code']}`", str(len(s)),
            f"{U.volume_coverage(leg):.0%}", "够" if ok else "不足",
            _best(s1_on.get(leg, [])), (ld_on.get(leg) or {}).get("adopted") or "—",
            _today(rec_on, "最优组合策略"),
            _best(s1_off.get(leg, [])), (ld_off.get(leg) or {}).get("adopted") or "—",
            _today(rec_off, "最优组合策略"),
        ]) + "|")
    lines += [
        "",
        "> 「最优单体」= 阶段一配置级中 Δ夏普最高者；「采纳组合」= 阶段二全闸 + 增量通过的第 1 项"
        "（无则沿用最优单体）；「今日组合」= 最新已收盘 bar 对应执行仓位（10pp 阈值 + 7 日锁仓）。"
        "样本不足的标的只描述、不参与定级。",
        "",
        "明细：`layer_on/_leg_rank_universe12.md` / `layer_off/_leg_rank_universe12_off.md`"
        "（阶段一+阶段二+35 对扫描全表）、`layer_on/_daily_report.md` / `layer_off/_daily_report_off.md`"
        "（阶段三逐标的今日持仓与净值图）、`charts/`。",
        "",
        "**开/关层对比与每日操作最终执行策略**：`comparison/_comparison_report.md`"
        "（一页最终执行总表 + 逐标的 6 行对比 + 同尺净值图）、`comparison/_final_selection.json`（机读）；"
        "每日操作产物见 `daily/_daily_ops.md` / `daily/_daily_ops.json`。",
        "",
    ]
    with io.open(os.path.join(_HERE, "_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[leg_rank_universe12] 一页总览 → {os.path.join(_HERE, '_summary.md')}")


if __name__ == "__main__":
    main(layer_on=("--off" not in sys.argv))
