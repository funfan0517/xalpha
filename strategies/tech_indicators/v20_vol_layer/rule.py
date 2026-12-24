# -*- coding: utf-8 -*-
"""V20 · 自适应波动层（参数权威源）· 标的 = 第三类 31 只行业 ETF + 第一/二类 21 只真实指数。

**来源**：`strategies/vol_legs/v10_vol_layer/` 的整套副本（2026-12-16 按用户要求复制进
技术指标家族，编号 V20）。规则、阈值、死区、时序、成本口径一律照搬 V10；标的池与数据来源：

| 段 | 标的 | 信号价 | 执行通道 |
|---|---|---|---|
| ① 第三类「A 股行业主题」31 只 | `../_pool.py` = `_universe.md` 第三类场内 ETF | 场内 ETF 前复权收盘（`data/market/_long_klines.json`） | 场内 ETF 本身 |
| ② 第一类「宽基/另类」13 只 + 第二类「全球/QDII」8 只（2026-12-24 用户要求接入） | `_universe.md`「指数代码」列解析出的 **21 条真实指数** | 真实指数收盘（`index_data.py` → `data/market/_universe_index_klines.json`） | 场外基金 `off_code`（有场内代理的行另记 `inner`） |

**排除说明（2026-12-24 用户决定）**：
- `#211–#213` 为主动 QDII，无跟踪指数，不参与「信号用真实指数」口径；
- `#203 SP500EWTR.SPI` / `#204 SPOEXEUT.SPI` 两条标普等权总回报指数无免费可直连的
  日频历史源；为严格保持「信号 = 真实指数」，用户决定仅接入 21 只，不引入 ETF 代理。
  若将来接入，需同时更新 `EXCLUDE` 与 `index_data.SOURCES`。

逐标的 TV 覆盖 `vol_layer.TV_BY_LEG`：2026-12-16 落地 22 只 ETF，2026-12-24 按
`research/probe_tv_grid_first2/` 落地第一/二类 18 条真实指数；其余 9 只 ETF + 3 条指数
沿用全局 20%/10%。按 AGENTS.md §9 本变种不上板，不单独出卡。

机械规则输出，非投资建议。
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))          # v20_vol_layer/
_PARENT = os.path.dirname(_HERE)                             # strategies/tech_indicators/
_STRAT = os.path.dirname(_PARENT)                            # strategies/
_ROOT = os.path.dirname(_STRAT)                              # 仓库根
for _p in (_STRAT, _ROOT, _PARENT, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _pool  # noqa: E402  家族唯一池定义（data/reference/_universe.md 第三类）
from pipeline import universe  # noqa: E402

EXCLUDE = {203, 204, 211, 212, 213}   # 主动无跟踪指数 + 无免费真实指数日频历史源（见模块说明）

# ---------------------------------------------------------------- 标的（家族池，31 只 ETF）
ROWS = _pool.rows()
ETF_ORDER = [r["code"] for r in ROWS]                        # 31 只场内代码

# ---------------------------------------------------------------- 新标的（21 条真实指数）
NEW_ROWS = []
for _r in universe.parse():
    if str(_r["num"])[0] not in ("1", "2") or _r["num"] in EXCLUDE:
        continue
    _codes = universe.index_codes(_r["index_code"])
    if len(_codes) != 1:
        raise ValueError(f"#{_r['num']} {_r['theme']} 指数代码列应恰有 1 条真实指数，实际 {_codes}")
    NEW_ROWS.append(dict(_r, index_code=_codes[0]))
INDEX_ORDER = [r["index_code"] for r in NEW_ROWS]            # 21 条真实指数（_universe.md 行序）

LEG_ORDER = ETF_ORDER + INDEX_ORDER                         # 52 条，key = ETF 代码或真实指数代码
NAMES = {r["code"]: (r.get("inner_name") or r.get("off_name") or r["code"]) for r in ROWS}
NAMES.update({r["index_code"]: r["theme"] for r in NEW_ROWS})

# 标的池三类（派生自 _universe.md / pipeline.universe.LABEL 的前三类），供每日前五分类排序
CAT_ORDER = [label for _keys, label in universe.LABEL[:3]]
CAT_TITLE = {
    "宽基/另类": "第一类 宽基指数 / 另类",
    "全球/QDII": "第二类 全球 / 跨境 QDII",
    "A股行业": "第三类 A 股行业主题",
}

# LEGS 保持 V10 的形状：leg -> {name, idx, ...}；key 就是 ETF 代码或真实指数代码。
# band 在 V10 是组合层目标带，本变种只做逐标的回测、不叠加组合带位，留 0 兼容字段读取。
LEGS = {r["code"]: dict(name=NAMES[r["code"]], idx=r["code"], band=0.0, exec=r["code"],
                        exec_name=NAMES[r["code"]], venue="场内", signal="etf_close",
                        cat=r["cat"], num=r["idx"])
        for r in ROWS}
for _r in NEW_ROWS:
    _c = _r["index_code"]
    LEGS[_c] = dict(
        name=NAMES[_c], idx=_c, band=0.0,
        exec=_r["off_code"], exec_name=_r["off_name"],
        inner=_r["inner_code"], inner_name=_r["inner_name"],
        cat=_r["cat"], num=_r["num"], theme=_r["theme"],
        venue="场外" + ("/场内" if _r["inner_code"] else ""),
        signal="index",
    )

# ---------------------------------------------------------------- 冻结参数（照搬 V10）
CASH_ANNUAL = 0.014         # 空仓计息（货基 1.40%，与 vol_legs / 家族同口径）
PRICE_SOURCE = "mixed"      # 原 31 只 ETF 前复权收盘 + 新 21 只真实指数收盘
VOL_METRIC_PERIODS = 252    # V10 的 vol20 年化系数（√252），本变种沿用 V10 规则口径


def _self_check():
    assert len(LEG_ORDER) == len(set(LEG_ORDER)), "池内有重复代码"
    assert len(INDEX_ORDER) == len(set(INDEX_ORDER)), "真实指数有重复代码"
    print(f"V20 池 = 第三类 {len(ETF_ORDER)} 只 ETF（ETF 前复权收盘）"
          f" + 第一/二类 {len(INDEX_ORDER)} 条真实指数 = {len(LEG_ORDER)} 只")
    for c in ETF_ORDER:
        print(f"  ETF   {c:8s} {NAMES[c]}")
    for r in NEW_ROWS:
        c = r["index_code"]
        print(f"  INDEX #{r['num']:3d} {c:12s} {NAMES[c]:14s} 执行 {r['off_code']} {r['off_name']}"
              + (f" / 场内 {r['inner_code']}" if r["inner_code"] else ""))
    print(f"空仓 {CASH_ANNUAL:.2%} · 价格 {PRICE_SOURCE} · vol 年化 √{VOL_METRIC_PERIODS}")


if __name__ == "__main__":
    _self_check()
