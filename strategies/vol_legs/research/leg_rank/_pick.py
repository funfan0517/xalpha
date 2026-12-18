# -*- coding: utf-8 -*-
"""波动资产 · 各标的「策略表现 × 前三名」清单（只读产物，不重跑回测）。

回答两个问题：
1. **七条腿 × 家族里每一支策略的表现各是多少** —— §1 全量表（年化 / 回撤 / 夏普 / 仓位 / 样本）；
2. **每只标的排前三的是哪三支** —— §0 前三名表（排序看夏普，含买入持有基准）。

## 它怎么算「最优」

1. 把家族里**每个变种自己的回测产物**（`backtest/_*_bt.jsonl`）读进来，取各变种的**默认口径那一行**
   （变种名里带「默认」/`gate=是` 等标记；v6 已统一场内 `518880` 单口径，见 `rows_v6()`；
   v5 黄金仓位规则见 `rows_v5()`；v12 取 v12.1 生效口径、七腿全部参赛，见 `rows_v12()`）；
2. 每个标的内部，只保留**样本年数 ≥ 该标的最长样本 75%** 的行参与选优
   —— 短样本（如 v13 的科创50 / 恒生科技只有约 5 年）照样列出来，
   但标 `·短样本` 且**不参与选优**，否则「1 年样本 + 夏普 1.5」会挤掉 15 年样本 + 夏普 0.6；
3. 选优规则：**同尺夏普最高**（同分看年化）。买入持有也是候选 —— 长牛里所有时机策略都跑输时，
   「最优策略」就该诚实地是「一直拿着」；
4. 另列「最高年化」标记（`↑`），因为夏普最优与收益最高常常不是同一支（v3 vs v1/v2）；
5. 每只标的列**前三名**（`★1 / ★2 / ★3`）—— 第一名常常是「回撤最小」，第二名/第三名才是
   收益端的选择，只看第一名会漏掉真正想买的那支。

## 排名口径 = 同尺重算（2026-12-10 起）

**用户要求：选 ★1 时必须统一按同尺。** 过去本脚本只做横向汇编（读各变种产物里的原生含费夏普），
而各变种的原生费率（V12/V13 单边 5bp、V7~V10 单边 10bp、A类往返 60bp）、预热窗口、
是否过执行层 10pp 阈值都不一样 —— 同一支策略会算出两个数，**★1 因此换号**。

现在排名一律走 `apply_same_ruler()`：直接复用同目录 `_combo.py` 的 `Engines` / `step` /
`lock` / `metrics`，口径 = **真实指数价 · 全历史算信号再对齐窗口 · 300 根预热 · 选择段 70%
（打分排名）/ 留出段 30%（第二道闸门）· 7 个自然日锁仓
（不满期份额不卖、FIFO 顺延，破锁才收 1.5%，申购免费、满 7 天免费）· 空仓货基 1.40% ·
先过执行层 10pp 幅度阈值再锁仓**。阶段一双闸门：候选 vs 恒持，选择段整体与留出段各 +0.02，
只过选择段者视为过拟合不进前三。各变种自己的含费夏普保留在「原生夏普」列，仅作对照。

没有同尺实现的变种不参赛（标 `·无同尺`）：`v4`（股债层）、主策略阶梯
（组合层产物，无逐腿权重序列）。`v7` / `v22` / `v23` 自 2026-12-16 起接入同尺实现。
基准 `BH` 用恒持 1.0 直接算。

⚠ 研究对比口径（2026-12-16 用户指定）：`_combo.Engines` 会设置
`XALPHA_VOL_LAYER_OFF=1`，各引擎的自适应波动层统一关闭后再排名；因此 `v10`
（整支规则就是波动层）在同尺下退化为恒满仓，等同于买入持有。

产出（本目录 = `strategies/vol_legs/research/leg_rank/`）：
- `_leg_rank_pick_body.md`  本阶段的正文（中间产物；全历史版由 `_leg_rank.py` 与组合段
  合并成 `_leg_rank.md`，窗口版对应 `_leg_rank_5y_pick_body.md`）
- `_leg_rank.jsonl` 机读结果（每行 = 一个 标的×策略；含 `rank` / `short` 标记）

> 2026-12-10 起本文件是**合并流程的第一段**（挑前三），第二段「在前三之上找组合」在
> `_combo.py`，由 `_leg_rank.py` 串起来跑。窗口榜有一份薄壳：
> `research/leg_rank_5y/_leg_rank_5y.py`（同一套代码，只换窗口，只做敏感性检验）。

跑一次：`python strategies/vol_legs/research/leg_rank/_leg_rank.py`（两段一起跑）

> 模拟结果，非投资建议。
"""
import io
import json
import math
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))     # .../research/leg_rank
_RES = os.path.dirname(_HERE)                          # .../research
_VL = os.path.dirname(_RES)                            # strategies/vol_legs
_ROOT = os.path.dirname(os.path.dirname(_VL))          # 仓库根（推导，不写死）
if _VL not in sys.path:
    sys.path.insert(0, _VL)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pandas as pd  # noqa: E402

import rule  # noqa: E402  （参数权威源：腿名 / 执行代码 / 目标带）

# 同尺引擎（2026-12-10 用户要求：先挑前三，再找组合，**两段同一把尺子**）。
# 引擎与组合候选都在同目录 `_combo.py`：7 日锁仓、全历史算信号再对齐窗口、300 根预热、
# 选择段 70% / 留出段 30% 双闸门、执行层 10pp 幅度阈值，指标记账完全一致 ——
# 否则「前三」与「组合」的夏普不可比。
import _combo as T3  # noqa: E402

OUT_MD = os.path.join(_HERE, "_leg_rank_pick_body.md")   # 中间产物，由 `_leg_rank.py` 合并
OUT_JSONL = os.path.join(_HERE, "_leg_rank.jsonl")

LEGS = rule.LEG_ORDER
MAX_SHORT_RATIO = 0.75          # 兜底（缺 start 时用）：样本 < 该腿最长样本的 75% → 短样本
MIN_YEARS = 3.0                 # 绝对下限：不到 3 年的样本一律不选优（连一轮牛熊都盖不住）
MAX_SHORT_GAP = 4.0             # 起点比该腿最早起点晚 4 年以上 → 短样本（缺掉的那段足够改变结论）
GATE = 0.02                     # 阶段一双闸门：选择段整体 / 留出段各 +0.02（基准 = 恒持 BH）


# ================================================================ 读产物
def _num(x):
    """-> float 或 None（把 NaN / 非数统一成 None）。"""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _load_jsonl(rel):
    path = os.path.join(_VL, rel.replace("/", os.sep))
    if not os.path.exists(path):
        print(f"  [WARN] 缺产物: {rel}")
        return []
    rows = []
    with io.open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_json(rel):
    path = os.path.join(_VL, rel.replace("/", os.sep))
    if not os.path.exists(path):
        print(f"  [WARN] 缺产物: {rel}")
        return {}
    with io.open(path, encoding="utf-8") as f:
        return json.load(f)


def _years(start, end, fallback=None):
    y = _num(fallback)
    if y is not None and y > 0:
        return y
    try:
        from datetime import date
        a = date.fromisoformat(str(start)[:10])
        b = date.fromisoformat(str(end)[:10])
        return (b - a).days / 365.25
    except Exception:  # noqa: BLE001
        return None


def mk(leg, vx, label, r, src, *, ann=None, mdd=None, sharpe=None, calmar=None,
       vol=None, exposure=None, trades=None, start=None, end=None, years=None,
       fee="", layer="leg", bench=False, note=""):
    """统一成一行。字段缺失就留 None，表格里显示「—」。

    ⚠ **含费优先**：V1 / V2 / V3 的产物把零费当主列、含费放 `*_fee`。
    只要调用方没显式指定 ann/sharpe/mdd，这里自动取含费字段，
    保证清单里所有行是同一把尺子（否则高换手的 MA20 会被系统性高估）。
    """
    use_fee = ann is None and r.get("ann_fee") is not None
    a = _num(ann if ann is not None else (r.get("ann_fee") if use_fee else r.get("ann")))
    m = _num(mdd if mdd is not None else
             (r.get("mdd_fee") if (use_fee and r.get("mdd_fee") is not None) else r.get("mdd")))
    s = _num(sharpe if sharpe is not None else
             (r.get("sharpe_fee") if (use_fee and r.get("sharpe_fee") is not None) else r.get("sharpe")))
    c = _num(calmar if calmar is not None else r.get("calmar"))
    if c is None and a is not None and m is not None and m < -1e-9:
        c = a / abs(m)
    st = start or r.get("start")
    en = end or r.get("end")
    return dict(
        leg=leg, leg_name=rule.LEGS[leg]["name"], vx=vx, label=label,
        ann=a, mdd=m, sharpe=s, calmar=c,
        vol=_num(vol if vol is not None else r.get("vol")),
        exposure=_num(exposure if exposure is not None else
                      (r.get("exposure") if r.get("exposure") is not None else r.get("expo"))),
        trades=(trades if trades is not None else
                (r.get("trades") if r.get("trades") is not None else
                 (r.get("acts") if r.get("acts") is not None else r.get("actions")))),
        start=str(st)[:10] if st else None,
        end=str(en)[:10] if en else None,
        years=_years(st, en, years if years is not None else r.get("years")),
        fee=fee, layer=layer, bench=bench, note=note, src=src,
        rank=None,      # 由 pick() 回填：1/2/3 = 该标的前三名，None = 未进排名
    )


# ---------------------------------------------------------------- 各变种适配器
def rows_ladder():
    """主策略单腿（回撤阶梯 vs 一次性满仓）；只有 a500/hs300/ndx/spx 有独立单腿产物。"""
    d = _load_json("backtest/_vol_legs_bt.json")
    out = []
    for leg, blk in (d.get("singles") or {}).items():
        if leg not in rule.LEGS:
            continue
        band = rule.LEGS[leg]["band"]
        w = blk.get("window") or [None, None]
        L = blk.get("ladder") or {}
        expo = None
        if _num(blk.get("avg_invested")) is not None and band:
            expo = _num(blk["avg_invested"]) / band
        out.append(mk(leg, "ladder", "主策略 · 回撤阶梯（单腿）", L, "backtest/_vol_legs_bt.json",
                      start=w[0], end=w[1], exposure=expo, trades=blk.get("trades"),
                      fee="含费（rule 费率）",
                      note="带内份额按阶梯补，创新高归零；未投按货基计息"))
    return out


def rows_simple(rel, vx, label, fee, note="", min_trades=1, fee_adj=True):
    """v1_1 / v2 / v3 这类「7 腿 × 1 行」的产物。

    ⚠ 这三个产物把**零费**当主列（`ann` / `sharpe`），含费另列 `ann_fee` / `sharpe_fee`。
    本清单统一用**含费**（A 类腿 0.10% 买 + 0.50% 卖，换手高的策略会被吃掉几个 pp），
    否则清单会系统性高估 MA20 这类高换手策略（沪深300 腿上零费 +4.23% → 含费 -4.28%）。
    零费口径仍可在各自产物的 `ann` / `sharpe` 字段里看到。
    """
    out = []
    for r in _load_jsonl(rel):
        leg = r.get("leg")
        if leg not in rule.LEGS:
            continue
        if min_trades and (r.get("trades") or 0) < min_trades:
            continue
        kw = {}
        if fee_adj and r.get("ann_fee") is not None:
            kw = dict(ann=r.get("ann_fee"), sharpe=r.get("sharpe_fee"),
                      mdd=(r.get("mdd_fee") if r.get("mdd_fee") is not None else r.get("mdd")))
        out.append(mk(leg, vx, label, r, rel, fee=fee, note=note, **kw))
    return out


def rows_v4():
    """沪深300 × 国债的 ERP 通道（层次不同：不是这条腿的择时，是股债摆仓）。"""
    rows = _load_jsonl("v4_erp_band/backtest/_v4_erp_band_bt.jsonl")
    # 该产物把 start/end/years 只写在第一行（元信息行），默认行只有 ann/mdd/sharpe
    meta = next((r for r in rows if r.get("years") and r.get("start")), {})
    start, end, years = meta.get("start"), meta.get("end"), meta.get("years")
    out = []
    for r in rows:
        name = str(r.get("name") or "")
        if "默认" not in name or _num(r.get("ann")) is None:
            continue
        out.append(mk("hs300", "v4", "V4 ERP 股债通道（默认）", r,
                      "v4_erp_band/backtest/_v4_erp_band_bt.jsonl",
                      start=start, end=end, years=years,
                      fee="含费（月末回锚）", layer="股债",
                      note="沪深300 vs 国债的 0/100 摆仓，不是这条腿的择时；不参与选优"))
    return out


def rows_v5():
    """黄金仓位规则 V5（风险预算 × 实际利率闸门 → 六档目标仓位）。

    2026-11-18 重写：旧 v5.0「三因子计分 → 三档」已整体删除，只剩两件有证据的事
    —— **波动目标的风险预算** + **实际利率水平（FRED DFII10）闸门**。

    与本清单的其它黄金口径**同层可比**：它回答的也是「投给黄金的这笔钱该拿几成」
    （连续 0~100%），不是「买不买黄金」，所以 `layer="leg"` 正常参赛。

    ⚠ **费率档不同**：V5 用场内万 2.5 单边（`score.FEE`、`SLIP=0`）。
    """
    out = []
    for r in _load_jsonl("v5_gold_score/backtest/_v5_gold_score_bt.jsonl"):
        if r.get("key") != "strategy":      # bh / half / cash / group=ablation_or_sens 都不是策略行
            continue
        out.append(mk("gold", "v5", "V5 黄金仓位（风险预算 × 利率闸门）", r,
                      "v5_gold_score/backtest/_v5_gold_score_bt.jsonl",
                      fee="含费（场内万 2.5 单边 · 空仓货基 1.40%）",
                      note="实际利率（FRED DFII10）水平闸门；不预测方向，只做风险归一化"))
    return out


def _default_cfg(name):
    """从产物变种名里抽出「默认口径」的配置描述。

    为什么要抽而不是写死：这几个变种的**默认档换过一次**（v10 2026-11-17 把固定 TV20 换成
    `ER20/10 + 5日死区`、v7 加了日频离场、v9 换成「月末 + 快减 + 快补」）。写死的标签会在
    产物更新后**静默说谎**，而变种名每次回测都会重写 —— 直接跟着它走。
    """
    s = str(name or "").replace("*", "").strip()
    for k in ("默认：", "默认:"):
        if k in s:
            return s.split(k, 1)[1].strip()
    if s.startswith("本变种默认"):
        return s[len("本变种默认"):].strip().strip("（）").strip() or "默认口径"
    s = s.replace("· 默认", "").replace("默认", "").strip(" ·")
    return s.replace(" ）", "）").strip() or "默认口径"


def rows_us(rel, vx, desc, note=""):
    """v7 / v8 / v9 / v10：全七腿（2026-11-17 起由 ndx/spx 两腿扩到 `rule.LEG_ORDER`），
    取每腿变种名里「默认」的那一行，标签里的配置描述从产物名里抽（见 `_default_cfg`）。

    产物里常有「上一版默认」「旧默认」「… 对照」这类行，不能靠 `"默认" in variant` 简单筛 ——
    必须先排除对照行，再优先取明确写了「本变种默认 / 默认：」的，其次取带「（… 默认）」的。
    """
    picked = {}
    for r in _load_jsonl(rel):
        leg = r.get("leg")
        if leg not in rule.LEGS:
            continue
        name = str(r.get("variant") or "")
        if "默认" not in name or "上一版" in name or "旧默认" in name or "对照" in name:
            continue
        prev = picked.get(leg)
        rank = 2 if ("本变种默认" in name or "默认：" in name or "默认:" in name) else 1
        if prev is None or rank > prev[0]:
            picked[leg] = (rank, r)
    out = []
    for leg, (_rank, r) in picked.items():
        cfg = _default_cfg(r.get("variant"))
        if desc:
            label = f"{vx.upper()} {desc}"
            if cfg and cfg != desc:
                label += f" · {cfg}"
        else:                       # 没有家族描述时直接用产物配置名
            label = f"{vx.upper()} {cfg}" if cfg else vx.upper()
        out.append(mk(leg, vx, label, r, rel,
                      fee="统一单边 0.10% / 空仓 1.40%", note=note))
    return out


def rows_v13():
    """2026-11-10 取消「文档版 / 回调加仓」两版并列后，jsonl 行不再带 `ver` 字段；
    旧的 `r.get("ver") != "文档版"` 筛选会把全部行丢掉，故已删除。"""
    out = []
    for r in _load_jsonl("v13_quad_9grid/backtest/_v13_quad_9grid_bt.jsonl"):
        leg = r.get("leg")
        if leg not in rule.LEGS:
            continue
        out.append(mk(leg, "v13", "V13 趋势九宫格（回调加仓）", r,
                      "v13_quad_9grid/backtest/_v13_quad_9grid_bt.jsonl",
                      fee="含费（单边 5bp · 空仓货基 1.40%）",
                      note="真实指数收盘（黄金 518880）；许可上限层，不是 0/1 择时"))
    return out


def rows_v12():
    """八态趋势：**七腿全部参与排序**（2026-11-18 执行范围由「只做沪深300」扩到全七腿）。

    产物里 `ann/mdd/sharpe` = v12.1 生效口径（`rule.OPT=True` + `CAP_OPT` + 按腿波动层
    `rule.VOL_LAYER`）, `ann_spec/*_spec` = 规格口径；本清单取**生效口径**（与每日信号同一份代码），
    规格口径见 `v12_octo_trend/backtest/_v12_octo_trend_bt.md` §1b。

    注意两处口径：① `z_th`/`rvol` 仍是规格在沪深300 上的标定值（a500/hs300 有按腿的
    `CAP_OPT`，其余五腿走规格 `CAP`）；② **波动层自 2026-11-19 起按腿不同**
    （a500/hs300/hkt = ER20 自适应 20%/10% + 死区、gold = 固定 TV10 + 死区、
    kc50 = 固定 TV20 + 死区、ndx/spx 不加，见 `v12_octo_trend/research/er_vol_layer/`），
    所以这一行是「同一套八态判定 + 各自的波动层」，不是「同一套完整参数」；
    ③ `expo` 是「平均许可」（带内允许仓位），不是实际成交后的平均仓位 ——
    与 v13 的同名列不完全同义，跨行比仓位时注意。
    """
    out = []
    for r in _load_jsonl("v12_octo_trend/backtest/_v12_octo_trend_bt.jsonl"):
        leg = r.get("leg")
        if leg not in rule.LEGS:
            continue
        out.append(mk(leg, "v12", "V12 八态趋势（许可上限）", r,
                      "v12_octo_trend/backtest/_v12_octo_trend_bt.jsonl",
                      exposure=r.get("expo"), trades=r.get("acts"),
                      fee="含费（单边 5bp · 空仓货基 1.40%）",
                      note="八态 → 带内许可上限；七腿均执行（额度按 Δ夏普排）"))
    return out


def rows_bh():
    """买入持有基准：取 v1_1 产物里的 bh_*（该腿价格的全历史，口径 = 真实指数）。"""
    out = []
    for r in _load_jsonl("v1_price_volume/v1_1_ma20/backtest/_v1_1_ma20_bt.jsonl"):
        leg = r.get("leg")
        if leg not in rule.LEGS:
            continue
        out.append(mk(leg, "BH", "买入持有（基准）", r,
                      "v1_price_volume/v1_1_ma20/backtest/_v1_1_ma20_bt.jsonl",
                      ann=r.get("bh_ann"), mdd=r.get("bh_mdd"), sharpe=r.get("bh_sharpe"),
                      vol=r.get("bh_vol"), exposure=1.0, trades=0,
                      fee="不计费", bench=True,
                      note="这条腿的价格全历史；"
                           "所有时机策略的及格线"))
    return out


def rows_v22():
    """V22 七腿 MACD + KDJ 波段（vol_legs 家族，2026-12-10 从 `tech_indicators/v2_macd_kdj` 复制）。

    规则：`DIF>0` 且 `收盘>MA20` 且 KDJ 金叉（K 上穿 D）入场；`DIF` 跌破 0 离场；
    持仓中水上死叉不动。默认档 = 该目录参数扫描最优 `dif|0|1|expand`。
    产物按腿（`backtest/_v22_macd_kdj_bt.jsonl`，71 行 = 7 腿 × 10 档），这里只取**默认档**。

    ⚠ 别与 `strategies/tech_indicators/v22_boll_rsi_reversion/` 搞混：那是科技家族的
    布林 %b + RSI 超卖回归（按 ETF 逐票、不按七腿），与本排行无关。
    """
    rows = _load_jsonl("v22_macd_kdj/backtest/_v22_macd_kdj_bt.jsonl")
    out = []
    for r in rows:
        leg = r.get("leg")
        if leg not in LEGS:
            continue
        if not str(r.get("variant", "")).startswith("**V22 默认"):
            continue
        out.append(mk(leg, "v22", "V22 MACD + KDJ 波段（DIF>0 + MA20 + 金叉）", r,
                      "v22_macd_kdj", fee="原生（单边 10bp）",
                      note="DIF 破轴离场；水上死叉不动"))
    return out


def rows_v23():
    """V23 七腿 BOLL + KDJ + MACD 黄金三角（vol_legs 家族，2026-12-11 从
    `tech_indicators/v4_boll_kdj_macd` 复制）：四重共振买入 / DIF 破轴或跌破中轨卖出。

    产物 `v23_boll_kdj_macd/backtest/_v23_boll_kdj_macd_bt.jsonl` 每行一腿 + 末行
    `{"checks": ...}` 汇总（无 `leg` 字段，跳过）；这里直接取逐腿默认档。
    """
    out = []
    for r in _load_jsonl("v23_boll_kdj_macd/backtest/_v23_boll_kdj_macd_bt.jsonl"):
        leg = r.get("leg")
        if leg not in LEGS:
            continue
        out.append(mk(leg, "v23", "V23 BOLL+KDJ+MACD 黄金三角（四重共振）", r,
                      "v23_boll_kdj_macd/backtest/_v23_boll_kdj_macd_bt.jsonl",
                      fee="原生（单边 10bp）",
                      note="MACD>0+红柱放大 / BOLL 回踩中轨站稳 / KDJ 近5日金叉 / 近3日放量；"
                           "DIF 破轴或跌破中轨离场"))
    return out


def collect():
    rows = []
    for fn in (rows_ladder, rows_bh, rows_v5, rows_v12, rows_v13, rows_v22, rows_v23,
               lambda: rows_simple("v1_price_volume/v1_1_ma20/backtest/_v1_1_ma20_bt.jsonl",
                                   "v1", "V1 MA20 穿越（下车）",
                                   "含费（A 类 0.10/0.50 · C 类 0）",
                                   "走或留：价格站上/跌破 MA20（V1 的默认实现，真实指数口径）"),
               lambda: rows_simple("v2_boll_breakout/backtest/_v2_boll_breakout_bt.jsonl",
                                   "v2", "V2 BOLL(35,2) 上轨突破",
                                   "含费（A 类 0.10/0.50 · C 类 0）",
                                   "上穿买入 / 跌回中轨卖出；换手最低"),
               lambda: rows_simple("v3_macd_boll/backtest/_v3_macd_boll_bt.jsonl",
                                   "v3", "V3 MACD + BOLL 开口突破",
                                   "含费（A 类 0.10/0.50 · C 类 0）",
                                   "MACD 定多空 + 布林开口入场；追涨型"),
               rows_v4,
               lambda: rows_us("v7_golden_cross/backtest/_v7_us_gate_bt.jsonl",
                               "v7", "每周末定仓",
                               "自适应波动+金叉：每周末按 ER20 切两档 TV、MA50/200 日频金叉/离场，全七腿"),
               lambda: rows_us("v10_vol_layer/backtest/_v10_vol_layer_bt.jsonl",
                               "v10", "波动层",
                               "无方向；仓位随 vol20，TV 随 ER20 在 20%/10% 间切换；全七腿")):
        got = fn()
        print(f"  {fn.__name__ if hasattr(fn, '__name__') else 'adapter'}: {len(got)} 行")
        rows.extend(got)
    return rows


# ================================================================ 同尺重算
SR_FIELDS = ("ann", "mdd", "sharpe", "calmar", "vol", "exposure", "trades")


def apply_same_ruler(rows, eng=None, years=None):
    """把参与排名的行换成**同一把尺子**（2026-12-18 起对齐 `doc/_strategy_rule_legacy.md`）。

    口径与组合段 `_combo.py` **逐项对齐**：
      · 价格 `data.series_for_leg()`（六腿真实指数 + 黄金场内 518880）；
      · **在标的全历史上算信号，再对齐到统计窗口** —— 带状态机的候选（v5/v7/v12/v13/
        v22/v23）也从全历史跑完，窗口起点是延续仓位、不是从零建仓（这是两份规则收益数字
        可直接横比的前提）；只有 v1/v2/v3/v10 由 `eng.hold` 直接吃全历史价格生成滚动信号；
      · 预热 300 根；统计窗口按时间切**选择段前 70%**（打分排名）/
        **留出段后 30%**（第二道闸门），切点取 `_combo.CUT`；
      · 执行层 7 自然日锁仓（FIFO 顺延、申购免费、满 7 天赎回免费、破锁才收 1.5%）、
        空仓货基 1.40%、先过 10pp 幅度阈值（latch）再锁仓；
      · 每段都在**整段先锁仓再切段**（`T3.lock` → `T3.metrics(..., locked=True)`），
        主字段 ann/mdd/sharpe 等取**选择段**口径，`sharpe_hold` = 留出段夏普（闸门）、
        `sharpe_full` = 全样本夏普（对照）；原生含费夏普留在 `nat_*` 列。

    `years` 给定（5 / 3）时只换统计窗口，选前三的规则完全一样。没有同尺实现的变种不参赛
    （v4 股债层、主策略阶梯）；`v7`/`v22`/`v23` 已接入。基准 `BH` 用恒持 1.0 直接算。
    """
    eng = eng or T3.Engines()
    for r in rows:
        r["sr"] = False
    for leg in LEGS:
        try:
            px_full = T3.vdata.series_for_leg(leg).dropna().astype("float64")
        except Exception as exc:  # noqa: BLE001
            print(f"    [同尺] {leg} 取价失败：{type(exc).__name__}: {exc}")
            continue
        if len(px_full) <= T3.WARMUP + 30:
            continue
        # 统计窗口 = 全历史去掉 WARMUP 根预热；窗口榜再取末端 N 年
        px = px_full.iloc[min(T3.WARMUP, len(px_full) - 2):]
        if years:
            w0 = px.index[-1] - pd.DateOffset(years=int(years))
            px = px.loc[px.index >= w0]
            if len(px) < 250:
                print(f"    [同尺] {leg} 窗口不足 {years} 年，跳过")
                continue
        cut = px.index[int(len(px) * T3.CUT)]
        for r in [x for x in rows if x["leg"] == leg]:
            vx = r["vx"]
            if vx == "BH":
                h_full = pd.Series(1.0, index=px_full.index)
            elif vx in T3.ENGINE_SPECS:
                try:
                    # 全历史算信号，再对齐到统计窗口（窗口起点为延续仓位）
                    h_full = eng.hold(vx, leg, px_full)
                except Exception as exc:  # noqa: BLE001
                    print(f"    [同尺] {leg}/{vx} 引擎失败：{type(exc).__name__}: {exc}")
                    continue
            else:
                continue
            h = T3.step(h_full.reindex(px.index).fillna(0.0))
            h_lock = T3.lock(h, px)
            sel = T3.metrics(h_lock.loc[:cut], px.loc[:cut], locked=True)
            holdout = T3.metrics(h_lock.loc[cut:], px.loc[cut:], locked=True)
            full = T3.metrics(h_lock, px, locked=True)
            if not sel or not (sel["sharpe"] == sel["sharpe"]):  # NaN / 样本不足
                continue
            for k in SR_FIELDS:
                r["nat_" + k] = r.get(k)
            d = h_lock.diff().fillna(h_lock)          # 成交按锁仓后的实际仓位算
            r.update(ann=sel["ann"], mdd=sel["mdd"], sharpe=sel["sharpe"],
                     calmar=sel["calmar"], vol=sel["vol"], exposure=sel["expo"],
                     trades=int((d.abs() > 1e-9).sum()))
            r["sharpe_sel"] = sel["sharpe"]
            r["sharpe_hold"] = holdout["sharpe"]
            r["sharpe_full"] = full["sharpe"]
            r["cut"] = str(cut.date())
            r["start"] = str(px.index[0].date())
            r["end"] = str(px.index[-1].date())
            r["years"] = _years(r["start"], r["end"])
            r["fee"] = "同尺（7 日锁仓 + 10pp 阈值 · 选择段打分）"
            r["src"] = f"{r['src']} · 同尺重算"
            r["sr"] = True


# ================================================================ 选优
TOP_N = 3


def pick(rows, years=None):
    """-> {leg: dict(rows=..., top=[...], best=..., best_ann=..., max_years=...)}。

    同时给每行回填 `rank`（1 ~ 3 = 该标的前三名，None = 未进排名），
    `_leg_rank.jsonl` 依赖这个字段做机读筛选。
    """
    # 窗口榜里所有同尺行的样本就是窗口本身：按日历截窗后会略短于名义年数，
    # 若仍套绝对 MIN_YEARS=3.0 会把全部策略判成短样本（只剩 BH）。窗口模式按窗口
    # 长度留 0.15 年容差；全历史仍是 3.0，口径不变。
    min_years = min(MIN_YEARS, float(years) - 0.15) if years else MIN_YEARS
    out = {}
    for leg in LEGS:
        mine = [r for r in rows if r["leg"] == leg and r["ann"] is not None]
        if not mine:
            continue
        legs_only = [r for r in mine if r["layer"] == "leg"]
        # 只拿**同尺重算过**的行做「最早起点 / 最长样本」的基准：
        # 窗口榜里原生行仍带全历史 start（如 ladder），混进来会把所有人判成短样本。
        pool = [r for r in legs_only if r.get("sr")] or legs_only
        max_years = max((r["years"] or 0.0) for r in pool) or 0.0
        starts = [d for d in (r["start"] for r in pool) if d]
        earliest = min(starts) if starts else None

        def _gap_years(d):
            if not d or not earliest:
                return None
            try:
                from datetime import date
                return (date.fromisoformat(d[:10]) - date.fromisoformat(earliest[:10])).days / 365.25
            except Exception:  # noqa: BLE001
                return None

        for r in mine:
            gap = _gap_years(r["start"])
            short = (r["years"] or 0.0) < min_years
            if gap is not None:
                short = short or gap > MAX_SHORT_GAP
            else:   # 缺 start：退回「样本占最长样本比例」的弱判据
                short = short or (r["years"] or 0.0) < MAX_SHORT_RATIO * max_years
            r["short"] = short
            r["start_gap"] = gap
        # ---- 阶段一双闸门：候选 vs 恒持基准（选择段整体 + 留出段各 +0.02）----
        # 基准 = 满仓买入持有（BH），不是任何策略；BH 自身不参与闸门、恒留作兜底锚。
        bh = next((r for r in mine if r["vx"] == "BH"), None)
        bh_sel = bh.get("sharpe_sel") if bh else None
        bh_hold = bh.get("sharpe_hold") if bh else None
        for r in mine:
            r["gate"] = "—"
            r["gate_sel"] = None
            r["gate_hold"] = None
        # 基准缺任一闸门指标时无法判定，只保留 BH 作锚（不静默放过任何候选）
        can_gate = bh is not None and bh_sel is not None and bh_hold is not None
        for r in mine:
            if r["bench"] or not r.get("sr") or r["short"]:
                continue
            if r["layer"] != "leg" or (r["trades"] or 0) <= 0:
                continue
            s, hd = r.get("sharpe_sel"), r.get("sharpe_hold")
            r["gate_sel"] = None if s is None or bh_sel is None else s - bh_sel
            r["gate_hold"] = None if hd is None or bh_hold is None else hd - bh_hold
            if not can_gate or s is None or hd is None:
                continue
            if s >= bh_sel + GATE and hd >= bh_hold + GATE:
                r["gate"] = "过闸"
            elif s >= bh_sel + GATE:
                r["gate"] = "选择段↑·留出段↓"   # 过拟合：留出段不复现，不进前三
        eligible = [r for r in mine
                    if r["layer"] == "leg" and r.get("sr") and not r["short"]
                    and (r["bench"] or r.get("gate") == "过闸")]
        if not eligible:
            eligible = [r for r in mine if r["layer"] == "leg" and r.get("sr") and r["bench"]]
        # 名次只看选择段（r["sharpe"] 已是选择段同尺夏普）；BH 作锚排在过闸候选之后
        eligible.sort(key=lambda r: (r["sharpe"] if r["sharpe"] is not None else -99,
                                     r["ann"]), reverse=True)
        for i, r in enumerate(eligible[:TOP_N], 1):
            r["rank"] = i
        ann_sorted = sorted(eligible, key=lambda r: r["ann"], reverse=True)
        out[leg] = dict(rows=sorted(mine, key=lambda r: (r["sharpe"] if r["sharpe"] is not None else -99,
                                                         r["ann"]), reverse=True),
                        top=eligible[:TOP_N],
                        best=eligible[0] if eligible else None,
                        best_ann=ann_sorted[0] if ann_sorted else None,
                        max_years=max_years,
                        bh=bh)
    return out


# ================================================================ 渲染
def pct(x, nd=2, sign=False):
    if x is None:
        return "—"
    return (f"{x:+.{nd}%}" if sign else f"{x:.{nd}%}")


def f2(x):
    return "—" if x is None else f"{x:.2f}"


def _vs_bh(r, bh):
    """相对同腿买入持有的年化差（pp/年）文字；基准本身返回「基准」。"""
    if not bh or bh.get("ann") is None or r.get("ann") is None:
        return "—"
    if r.get("bench"):
        return "基准本身"
    return f"{(r['ann'] - bh['ann']) * 100:+.2f}pp/年"


def render(picked, rows, years=None):
    # 窗口榜按日历截窗后实际略短于名义年数；下限与 pick() 同一算法。
    min_years = min(MIN_YEARS, float(years) - 0.15) if years else MIN_YEARS
    min_txt = f"{min_years:.1f}" if years else f"{MIN_YEARS:.0f}"
    gen = None
    try:
        import datetime
        gen = datetime.date.today().isoformat()
    except Exception:  # noqa: BLE001
        gen = "—"

    L = []
    L.append("# 波动资产 · 各标的策略表现与前三名")
    L.append("")
    L.append(f"> 生成 {gen} · 本文件由 `strategies/vol_legs/research/leg_rank/_leg_rank.py` 生成"
             "（第一段：逐腿挑前三；第二段在同一把尺子上找组合，见后半篇）。")
    L.append("> 重跑：`python strategies/vol_legs/research/leg_rank/_leg_rank.py`"
             "（任一变种回测产物更新后重跑一次即可）；窗口版："
             "`python strategies/vol_legs/research/leg_rank_5y/_leg_rank_5y.py`。")
    L.append("> 七条腿的定义与执行代码见 `strategies/vol_legs/README.md` §2.1；"
             "本文件 = 该家族**所有变种的横向汇编**（前三名 / 全量明细 / 组合加强）。"
             "模拟结果，非投资建议。")
    L.append("")

    # ---- 一页结论：每标的前三名
    L.append("## 0. 一页结论 · 每只标的的前三名策略")
    L.append("")
    L.append("先过**阶段一双闸门**（候选 vs 恒持基准：选择段整体与留出段夏普各 ≥ 恒持 +0.02），"
             "过闸候选再按**选择段同尺夏普**降序排前三（同分看年化）；买入持有作基准锚、恒留排名。"
             "场外执行口径：**7 个自然日锁仓**（不满期份额不卖、FIFO 顺延，破锁才收 1.5%）+ "
             "执行层 10pp 阈值 + 300 根预热 + **全历史算信号再对齐窗口**，见 §3-①。"
             "进排名的四个条件：样本 ≥ "
             f"{min_txt} 年、起点不晚于该腿最早起点 {MAX_SHORT_GAP:.0f} 年、"
             "必须是该腿的仓位规则、**必须有同尺实现**（`·短样本` / `·股债层` / `·诊断` / "
             "`·无同尺` 一律不参赛）。**只过选择段、留出段不复现**的标 `选择段↑·留出段↓`，只列不进前三。")
    L.append("")
    L.append("> 除「原生夏普」外全部为**同尺**口径，主指标夏普 = **选择段**同尺夏普；"
             "「原生夏普」= 该变种自己产物里的含费夏普，仅作对照、**不参与排名**。"
            "「相对买入持有」= 同尺年化差（pp/年）。")
    L.append("")
    L.append("| 标的 | 执行代码 | 名次 | 策略 | 年化 | 最大回撤 | 选择段夏普 | 留出段夏普 | 原生夏普 | Calmar "
             "| 平均仓位 | 笔数 | 样本 | 相对买入持有 |")
    L.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for leg in LEGS:
        info = picked.get(leg)
        name = rule.LEGS[leg]["name"]
        code = rule.LEGS[leg]["exec"]
        if not info or not info["top"]:
            L.append(f"| **{name}** | `{code}` | — | 无可用产物 | — | — | — | — | — | — | — | — |")
            continue
        bh = info["bh"]
        for i, r in enumerate(info["top"], 1):
            expo = "—" if r["exposure"] is None else f"{r['exposure']:.0%}"
            trades = "—" if r["trades"] is None else str(r["trades"])
            yrs = "—" if r["years"] is None else f"{r['years']:.1f}y"
            hold_shp = "—" if r.get("sharpe_hold") is None else f2(r["sharpe_hold"])
            L.append(f"| **{name}** | `{code}` | **★{i}** | {r['label']} | {pct(r['ann'])} "
                     f"| {pct(r['mdd'])} | **{f2(r['sharpe'])}** | {hold_shp} "
                     f"| {f2(r.get('nat_sharpe'))} | {f2(r['calmar'])} | {expo} "
                     f"| {trades} | {yrs} | {_vs_bh(r, bh)} |")
    L.append("")
    L.append("**及格线：买入持有（同腿价格全历史，不计费）**")
    L.append("")
    L.append("| 标的 | 年化 | 最大回撤 | 选择段夏普 | 留出段夏普 | Calmar | 样本 |")
    L.append("|---|---:|---:|---:|---:|---:|---|")
    for leg in LEGS:
        bh = (picked.get(leg) or {}).get("bh")
        if not bh:
            continue
        yrs = "—" if bh["years"] is None else f"{bh['years']:.1f}y"
        bh_hold = "—" if bh.get("sharpe_hold") is None else f2(bh["sharpe_hold"])
        L.append(f"| {rule.LEGS[leg]['name']} | {pct(bh['ann'])} | {pct(bh['mdd'])} "
                 f"| {f2(bh['sharpe'])} | {bh_hold} | {f2(bh['calmar'])} | {yrs} |")
    L.append("")
    L.append("> 落在及格线以下的择时策略（相对买入持有为负）**不如一直拿着**。")
    L.append(">")
    L.append("> 怎么用：只做一支 → 取 ★1；要收益 → 往后翻，年化最高的常常在 ★2/★3（代价是回撤翻倍）；"
             "要控回撤 → 直接挑回撤最浅的那支，名次不重要。")
    L.append("")

    # ---- 各腿最高年化与夏普最优不一致的提示
    diff = [leg for leg in LEGS
            if picked.get(leg) and picked[leg]["best"] and picked[leg]["best_ann"]
            and picked[leg]["best"]["vx"] != picked[leg]["best_ann"]["vx"]]
    if diff:
        L.append("**夏普最优 ≠ 收益最高**（换收益要付回撤代价，按自己的目标取）：")
        for leg in diff:
            i = picked[leg]
            top = i["best_ann"]
            rk = f"，前三第 {top['rank']}" if top.get("rank") else "，未进前三"
            L.append(f"- {rule.LEGS[leg]['name']}：夏普最优 **{i['best']['label']}**"
                     f"（{pct(i['best']['ann'])} / {pct(i['best']['mdd'])} / {f2(i['best']['sharpe'])}）"
                     f" vs 收益最高 **{top['label']}**"
                     f"（{pct(top['ann'])} / {pct(top['mdd'])} / {f2(top['sharpe'])}{rk}）")
        L.append("")

    # ---- 分标的明细
    L.append("## 1. 分标的候选明细")
    L.append("")
    L.append(f"`名次` = 该标的前三名（**同尺**夏普，且样本 ≥ {min_txt} 年、起点不晚于该腿最早起点 "
             f"{MAX_SHORT_GAP:.0f} 年）；`↑` = 同尺年化最高；`·短样本` = 样本不够只列不选；"
             "`·诊断` = 该变种没在这条腿上标定阈值（不参赛）；`·股债层` / `·同窗口基准` 同理；"
             "`·无同尺` = 没有接同尺引擎、只列不选。"
             "**本表主指标全为同尺口径**，「原生夏普」列是该变种自己产物里的含费夏普（对照用）。")
    L.append("")
    for leg in LEGS:
        info = picked.get(leg)
        if not info:
            continue
        L.append(f"### {rule.LEGS[leg]['name']}（`{rule.LEGS[leg]['exec']}` · "
                 f"{rule.LEGS[leg]['role']} · 带 {rule.LEGS[leg]['band']:g}pp）")
        L.append("")
        L.append("| 策略 | 名次 | 年化 | 最大回撤 | 夏普 | 原生夏普 | Calmar | 波动 | 平均仓位 | 笔数 "
                 "| 样本 | 费率口径 | 出处 |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|")
        for r in info["rows"]:
            mark = ""
            if info["best_ann"] is not None and r is info["best_ann"]:
                mark += " ↑"
            if r["short"]:
                mark += " ·短样本"
            if not r.get("sr"):
                mark += " ·无同尺"
            if r["layer"] == "股债":
                mark += " ·股债层"
            elif r["layer"] == "诊断":
                mark += " ·诊断"
            elif r["layer"] == "基准对照":
                mark += " ·同窗口基准"
            rank = f"**{r['rank']}**" if r.get("rank") else "—"
            trades = "—" if r["trades"] is None else str(r["trades"])
            yrs = "—" if r["years"] is None else f"{r['years']:.1f}y"
            expo = "—" if r["exposure"] is None else f"{r['exposure']:.0%}"
            L.append(f"| {r['label']}{mark} | {rank} | {pct(r['ann'])} | {pct(r['mdd'])} "
                     f"| {f2(r['sharpe'])} | {f2(r.get('nat_sharpe'))} "
                     f"| {f2(r['calmar'])} | {pct(r['vol'])} | {expo} "
                     f"| {trades} | {yrs} | {r['fee']} | `{r['src']}` |")
        L.append("")

    # ---- 未纳入
    L.append("## 2. 没有进清单的策略及原因")
    L.append("")
    L.append("| 变种 | 为什么不参与排序 |")
    L.append("|---|---|")
    L.append("| 主策略阶梯 | **没有同尺实现**（2026-12-10 起）："
             "排名要求同一把尺子（赎回费口径 + 10pp 阈值），这条还没有接进 `apply_same_ruler()`，"
             "明细表里保留原生数字并标 `·无同尺`，但**不参与 ★1~★3 排名** |")
    L.append("| `v4_erp_band` ERP 股债通道 | **层次不同**：它管「沪深300 与国债之间摆 0/100」，"
             "不是沪深300 这条腿的择时，故列在明细表里但不参与选优（带 `·股债层` 标记） |")
    L.append("| `v13` 的部分腿 | 真实指数可用数据起点晚：科创50 / 恒生科技的 V13 只有约 5 年"
             "（A500 / 沪深300 自 2006-03 起为长样本）。短样本一律标 `·短样本`，只列不选 |")
    L.append("| `v12_octo_trend` 的阈值出处 | 2026-11-18 起**七腿全部参与排序**（执行范围由「只做沪深300」扩到"
             "全七腿，价格与量能都是同源真实指数）。但 `z_th` / `rvol` 仍是规格在沪深300 上的标定值 —— "
             "两折样本外检验里七腿无一能稳定赢过原值（`v12_octo_trend/research/opt_7legs`），"
             "所以**八态判定**是「同一套规则铺到七腿」，不是各自标定的规则。"
             "2026-11-19 起**波动层按腿分开**（`rule.VOL_LAYER`，见 `research/er_vol_layer/`），"
             "所以 V12 这一行已经不是「完整一套参数」—— 它是「同一套八态 + 各自的波动层」。"
             "七腿 Δ夏普全为正但差距大（科创50 最高、纳指最低 ±0.05 量级），"
             "排序每次重跑都可能微调，拿不准就看 v12 回测 §1c 的当期排序 |")
    L.append("| `v6_gold`（2026-12-16 按用户要求删除） | 原黄金三口径 A/B/C 与 B 加均线闸门研究均已移除，代码与结论留在 git 历史，不进候选 |")
    L.append("| `v4_erp_band/research/stop_overlay` V4 加止损 | 研究结论：`ma` 解冻 10 档全部不过卡玛基准，"
             "`erp` 解冻能把回撤 -38.96% → -21.41% 但年化 -4.28pp（等于换成更保守的产品），"
             "**建议保持关闭**（`atr_stop.CFG['enabled']=False`），不进候选 |")
    L.append("| 主策略的科创50 / 恒生科技 / 黄金腿 | 主策略只有组合层复权净值，"
             "**没有这三条腿的独立单腿产物**（`_vol_legs_bt.json::singles` 只有 4 条腿），"
             "故主策略在这三条腿上无法与变种同尺比较 |")
    L.append("")

    # ---- 口径
    L.append("## 3. 口径与维护")
    L.append("")
    L.append("> **① 排名口径 = 同尺重算 + 双闸门（2026-12-18 起对齐规则文档）**："
             "`apply_same_ruler()` 直接复用同目录 `_combo.py` 的 "
             "`Engines` / `step` / `lock` / `metrics` —— "
             "真实指数价、**在标的全历史上算信号再对齐到统计窗口**（窗口起点为延续仓位、"
             "不是从零建仓）、300 根预热、统计窗口切**选择段 70%**（打分排名）/"
             "**留出段 30%**（第二道闸门）、"
             "**7 个自然日锁仓（不满期份额不卖、卖单 FIFO 顺延到满期，申购免费、"
             "满 7 天赎回免费、无佣金滑点；破锁才收 1.5%）**、"
             "空仓货基 1.40%、**先过执行层 10pp 幅度阈值再锁仓**。"
             "**阶段一双闸门**：候选的选择段整体与留出段夏普各 ≥ 恒持基准 +0.02 才进前三，"
             "只过选择段的标 `选择段↑·留出段↓`、视为过拟合不进前三；买入持有作基准锚、恒留排名，"
             "无人过闸时 ★1 即买入持有。留出段每轮只判一次、不据此回头调参。"
             "本文件的「前三」与本报告后半篇的「组合」用的是同一把尺子，`★1` 就是在这把尺子下选出的。"
             "各变种自己的含费夏普退到「原生夏普」列，仅作对照、**不影响名次**。"
             "**锁仓的影响要说清**：它把「7 天内不能卖」变成硬约束，短线反复进出的策略"
             "会被拖住减仓（滞后损失），但省掉全部赎回费 —— 七腿实测（v12，2026-12-10）"
             "锁仓 7/7 优于「照卖付 1.5%」，所以全仓库统一走锁仓。")
    L.append("")
    L.append("1. **价格口径分三组**：V1 / V2 / V3 / V7~V10 / V12 / V13 / 主策略 = 真实指数"
             "（六条指数腿走真实指数，黄金走场内 518880）；V4 = 各自固定口径"
             "（V4 沪深300 指数 × ERP），V5 用场内 518880 黄金。"
             "跨口径比较时先看「费率口径」列，别把两组的年化直接相减。")
    L.append("2. **「原生夏普」列一律取含费**：V1 / V2 / V3 的产物把零费当主列（`ann` / `sharpe`）、"
             "含费放在 `ann_fee` / `sharpe_fee`，本清单**取含费**（A 类腿 0.10% 买 + 0.50% 卖）；"
             "V7~V12 / V13 / 主策略的默认口径本身含费；V4 含月末回锚费用。"
             "差异极大，别忽略：A 类腿一年 12~15 笔、单笔往返 0.6%，一年就吃掉 7~9pp，"
             "能把跑赢买入持有的腿直接打成负的（逐腿「年化拖累」见 v1 报告的「成本」表）。"
             "**但「都含费」≠「费率相同」**：V13 单边 5bp、V7~V10 单边 10bp、A 类往返 60bp、"
             "黄金场内佣金+滑点约 16bp 往返。所以这一列**只用来判断「引擎有没有加载错」**，"
             "不能用来排名 —— 2026-11-17 那版「换手线性外推估费率敏感性」的结论已作废，"
             "现在由 §3-① 的同尺重算直接给出统一成本下的名次。")
    L.append("3. **样本必须看**：`规则信号用全历史算、统计窗口另截` 是仓库惯例，"
             "各行 `start`/`end` 差异很大（科创50/恒生科技约 5~6 年，"
             "A500/沪深300/美股约 20~22 年，黄金约 12 年；V12 的科创50/恒生科技自 2021 起、"
             "黄金自 2014-09 起，与 V13 同量级）。年化差 ±3pp 内属抽样噪声；"
             "V13 普遍晚入市约 1 年，避开 2005~2006 段，跨策略夏普不宜当作同窗口精确对账。")
    L.append("4. **A500 与沪深300 不是两份独立证据**：现在是两条独立指数序列"
             "（`SH000510` vs `SH000300`，无桥接段），但成分重叠约八成、结论高度相关，"
             "别当成两个互不相干的市场来加总（见 `README.md` §2.1）。")
    L.append("5. **维护方式**：某变种重跑回测 → 重跑 `_leg_rank.py` → 清单与组合段一起更新。"
             "新增变种时只需在 `_pick.py` 的 `collect()` 里加一个适配器"
             "（取它的 `backtest/_*_bt.jsonl` 并筛出默认口径那一行；非执行腿给 `layer=\"诊断\"`），"
             "并在 `_combo.py` 的 `ENGINE_SPECS` / `Engines.hold()` 里接上同尺实现，"
             "同时在本文件 §2 说明它是否参与排序。")
    L.append("6. **名次会随产物变动**：排名按夏普，样本/口径一改就可能换位（±0.05 夏普内的差别等于噪声）。"
             "要机读就把 `_leg_rank.jsonl`（窗口版为 `_leg_rank_5y.jsonl`）"
             "的 `rank` 字段当索引用，"
             "别在别处硬写策略名。")
    L.append("7. **美股两腿的指数价还要再打一次折**：表里是 `.NDX`/`.INX` 指数收盘，实盘走场外 QDII A 类"
             "（`270042`/`017641`），要再减约 **1.3pp/年**（分红漏损 + 汇率 + 跟踪误差）。"
             "这条对**所有变种同等打折**，所以名次不变；但拿「场内 513100/513500」的实盘去对表时，"
             "别忘了两边差的就是这 1.3pp。")
    L.append("8. **结算口径的唯一差异**：V9 的权重自 **t+2** 起承担收益（决策日收盘 → 次日收盘成交 → 再隔一日），"
             "其余变种是 t+1。同一条规则 V9 会少赚一点、也更保守 —— 0.05 以内的夏普差别当胜负。")
    L.append("9. **每日流程里的位置**：本清单是**横向决策参考**，不是每日信号。"
             "每日动作仍由 `run_daily_vol_legs.ps1` 产出（主策略七腿 + 变种层 v2/v3/v4/v12）。")
    L.append("")
    return "\n".join(L) + "\n"


def run(eng=None, years=None, out_md=None, out_jsonl=None, write=True):
    """第一段：读产物 → 同尺重算 → 选前三 → 渲染正文。

    返回 `(rows, picked, md)`：`rows` 的 `rank` 已回填（1~3），`picked[leg]["top"]` 是前三行；
    `_leg_rank.py` 拿它构造组合段的基线。`write=True` 时写 `_leg_rank_pick_body.md` 与 `_leg_rank.jsonl`
    （单独跑本文件时用；合并入口传 `write=False` 自己拼 md）。
    """
    print("读取各变种回测产物 …")
    rows = collect()
    print(f"共 {len(rows)} 行（标的 × 策略）")
    print("同尺重算（7 日锁仓 + 10pp 阈值 + 300 根预热）…"
          + (f" 窗口 {years} 年" if years else ""))
    apply_same_ruler(rows, eng=eng, years=years)
    print(f"  可参赛 {sum(1 for r in rows if r.get('sr'))} 行 / 共 {len(rows)} 行")
    picked = pick(rows, years=years)
    md = render(picked, rows, years=years)
    if write:
        with io.open(out_md or OUT_MD, "w", encoding="utf-8") as f:
            f.write(md)
        with io.open(out_jsonl or OUT_JSONL, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[ok] {out_md or OUT_MD}")
        print(f"[ok] {out_jsonl or OUT_JSONL}")
    print("")
    print("每标的前三名（夏普）：")
    for leg in LEGS:
        info = picked.get(leg)
        if not info or not info["top"]:
            print(f"  {rule.LEGS[leg]['name']:<5} —")
            continue
        print(f"  {rule.LEGS[leg]['name']}")
        for i, r in enumerate(info["top"], 1):
            yrs = f"{r['years']:.1f}y" if r["years"] is not None else "—"
            print(f"    ★{i} {r['label']:<34} "
                  f"年化 {r['ann']:+.2%} · 回撤 {r['mdd']:.2%} · 夏普 {r['sharpe']:.2f} · {yrs}")
    return rows, picked, md


def main():
    run()


if __name__ == "__main__":
    main()
