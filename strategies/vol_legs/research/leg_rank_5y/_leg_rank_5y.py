# -*- coding: utf-8 -*-
"""波动资产 · **近五年窗口**的「挑前三 + 找组合」——`research/leg_rank/` 的薄壳。

逻辑只有一份（`research/leg_rank/_leg_rank.py`）：本文件只把窗口从「全历史」换成 5 年、
输出改到本目录。为什么这么做：

- 两个窗口各维护一份脚本，改一处口径（费率、锁仓、切窗基点）必然漏改另一份，
  而两份产物长得一模一样，**漏改不会报错、只会静默给出两套数**；
- 薄壳只覆盖 `YEARS` / `WORD` / `OUT_*`，口径天然一致。

## 与全历史版的关键区别

| | 全历史（`leg_rank`） | **近五年（本目录）** |
|---|---|---|
| 窗口 | 各腿全部样本（2006/2014/2021 起） | **各自最后交易日往前 5 年** |
| 行情 | 含 2008、2015、2018 | **含 2022 年 A 股与美股同步大跌、港股续跌** |
| 夏普标准误 | ≈ ±0.1 | **≈ ±0.22** |

⚠ 5 年窗口里「★1 的排名」与「超越项的挑选」用的是同一段数据，属窗口敏感性检验；
**与全历史版冲突时以全历史版为准**。

产出（本目录）：
- `_leg_rank_5y.md`           正文（§0~§7，与全历史版同结构）
- `_leg_rank_5y.jsonl`        第一段逐行（标的 × 策略，含 `rank` / `short`）
- `_leg_rank_5y_adopted.jsonl` 第二段落地项（`_daily_positions_5y.py` 读它）
- `_leg_rank_5y_grid.png`     七腿总览图

跑一次：`python strategies/vol_legs/research/leg_rank_5y/_leg_rank_5y.py`

> 模拟结果，非投资建议。
"""
import importlib.util
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))     # .../research/leg_rank_5y
_RES = os.path.dirname(_HERE)                          # .../research
_SRC = os.path.join(_RES, "leg_rank", "_leg_rank.py")


def _load_src():
    spec = importlib.util.spec_from_file_location("_leg_rank", _SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    m = _load_src()
    m.YEARS = 5
    m.WORD = "近五年"
    m.OUT_MD = os.path.join(_HERE, "_leg_rank_5y.md")
    m.OUT_JSONL = os.path.join(_HERE, "_leg_rank_5y.jsonl")
    m.OUT_ADOPTED = os.path.join(_HERE, "_leg_rank_5y_adopted.jsonl")
    m.OUT_PNG = os.path.join(_HERE, "_leg_rank_5y_grid.png")
    m.main()


if __name__ == "__main__":
    main()
