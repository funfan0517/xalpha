# -*- coding: utf-8 -*-
"""技术指标家族的**唯一标的池定义**（v1~v18 / v22 共用）。

池 = `data/reference/_universe.md` **第三类「A 股行业主题」**中有场内 ETF 对应的 **31 只**
（2026-12-11 按用户要求，从「前四类 54 只」收窄到第三类，以便在纯行业主题上综合对比）。

**不纳入**：
- 第一类宽基（量由做市与申赎套利主导）、第二类 QDII（量被外汇额度/溢价套利污染）、
  第四类策略因子/商品 —— 2026-12-11 前曾用「前四类 54 只」，现统一收窄；
- 第五类「主动/量化」无场内代理；第六类「债券」风险属性与权益择时不同源。

实际可回测的标的还要同时满足：该代码在 `data/market/_indicators_hist.json` 与
`data/market/_long_klines.json` 里有数据（缺数据的会被 `load()` 跳过）。

需要改池子时**只改 `data/reference/_universe.md`**（增删标的的行），这里不放任何硬编码代码。
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 仓库根
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from pipeline import universe  # noqa: E402

CATS = (3,)                  # 第三类「A 股行业主题」（31 只）


def rows():
    """场内映射行（第三类 31 只），字段见 pipeline.universe.inner_rows。"""
    return universe.inner_rows_cats(CATS)


def allowed_codes():
    """允许进入回测/扫描的场内代码集合。"""
    return {r["code"] for r in rows()}
