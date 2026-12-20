# -*- coding: utf-8 -*-
"""研究对比用的「冻结快照」行情加载器（仅供 research 下的对比脚本使用）。

背景：data/_long_klines.json 会被日常流程/本目录脚本的 ensure_fresh() 随时追加当天
bar；盘中或收盘后联网刷新会让部分标的带上 2026-12-18 半根、另一部分仍停在 12-17。
rule_full 重跑必须锁定**已收盘**快照，否则结论会混入数据截止日差异的噪声。

做法：
1. 临时把 base._refresh_data.ensure_fresh 置空，读取缓存时不联网、不改缓存文件；
2. 把每只标的的 lk/ind 一起裁到 <= CUTOFF（CUTOFF 取全池共同的最新已收盘日），
   dates/close/各指标同步截断，保持长度一致；
3. 返回裁剪后的 (ind, lk)，与 base.load() 的返回结构一致。

CUTOFF 与 strategy_compare/_rule_compare.jsonl 基线一致（2026-12-17），便于用
rule_full 重跑结果与基线逐字段比对验证口径未漂移。

用法：from _frozen_load import frozen_load; ind, lk = frozen_load()
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))              # research
_SC = os.path.join(_HERE, "strategy_compare")
_PARENT = os.path.dirname(_HERE)                                # strategies/tech_indicators
for _p in (_HERE, _SC, _PARENT, os.path.dirname(_PARENT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _sig9 as S  # noqa: E402

CUTOFF = "2026-12-17"    # 与既有基线 _rule_compare.jsonl 的 end 一致；全池共同已收盘日


def frozen_load(cutoff=CUTOFF):
    """返回裁剪到 cutoff 的 (ind, lk)；不联网、不写缓存。"""
    rd = S.base._refresh_data
    orig = rd.ensure_fresh
    rd.ensure_fresh = lambda: None
    try:
        ind, lk = S.load()                 # 走 base.load()：过滤前四类、读 lk + ind
    finally:
        rd.ensure_fresh = orig

    def _cut(obj):
        dates = obj["dates"]
        keep = [i for i, d in enumerate(dates) if str(d)[:10] <= cutoff]
        n = len(keep)
        if n == len(dates):
            return obj
        out = {}
        for k, v in obj.items():
            out[k] = [v[i] for i in keep] if isinstance(v, list) and len(v) == len(dates) else v
        return out

    ind = {c: _cut(v) for c, v in ind.items()}
    lk = {c: _cut(v) for c, v in lk.items() if c in ind}
    ends = {str(v["dates"][-1])[:10] for v in lk.values() if v.get("dates")}
    print(f"[frozen_load] cutoff={cutoff} · 标的 {len(ind)} · 末尾日期集合={sorted(ends)}")
    return ind, lk
