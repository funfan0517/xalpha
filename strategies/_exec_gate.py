# -*- coding: utf-8 -*-
"""场外执行门槛（唯一实现）：信号口径仓位 -> 场外可成交仓位。

## 为什么要有这一层
**信号口径**（v12 家族）= 真实指数 / 场内 ETF 日线，T 日收盘出决策。
**执行口径** = **场外基金**：申购、赎回都 T+1 确认，赎回按**份额持有期**收费，
持有不足 7 个自然日收 1.5% 惩罚性赎回费。

所以「信号该减多少」和「今天实际能减多少」不是一回事，必须分开记账。本模块只做
**执行层**：不动八态判定、许可表、波动层，也不改任何 `w` 的语义 —— `w` 永远是信号口径，
`gate(w, px)` 才是可成交口径。

## 口径
FIFO 批次账本：
- 加仓不受限，按日记录 `[买入日, 份额]`；
- 减仓只卖「已满 `MIN_HOLD_DAYS` 个自然日」的批次，未满期的卖单顺延到满期为止；
- `gate(..., ret_cost=True)` 额外返回逐日惩罚费（正常锁仓恒为 0，只有破锁才非 0）。

## 谁在用
`vol_legs` 家族（v12 / v14~v21）与 `tech_indicators/v17_octo_trend`；各策略只引用本模块，
**不要各自复制一份**（口径漂移的代价是账对不上）。
"""
import numpy as np
import pandas as pd

MIN_HOLD_DAYS = 7          # 场外持有不足 7 个自然日赎回费 1.5%；0 = 场内 ETF 口径（不锁）
REDEEM_FEE_7D = 0.015      # 惩罚性赎回费


def gate(w, px, min_hold=None, ret_cost=False):
    """信号口径仓位 -> 场外可执行仓位（同 index）。

    `min_hold=None` 用模块默认（7 自然日）；`min_hold=0` 原样返回（场内口径）。
    `ret_cost=True` 返回 `(仓位, 逐日惩罚费)`。
    """
    min_hold = MIN_HOLD_DAYS if min_hold is None else int(min_hold)
    w = w.reindex(px.index).fillna(0.0).astype(float).clip(0.0, 1.0)
    if min_hold <= 0:
        return (w.copy(), pd.Series(0.0, index=w.index)) if ret_cost else w.copy()
    lots, cur, out = [], 0.0, np.zeros(len(w))
    pen = np.zeros(len(w))
    for k, (t, tgt) in enumerate(w.items()):
        tgt = float(tgt)
        dlt = tgt - cur
        if dlt > 1e-12:                     # 加仓：不受持有期约束
            lots.append([t, dlt])
            cur = tgt
        elif dlt < -1e-12:                  # 减仓：只卖满期批次
            avail = sum(q for dt, q in lots if (t - dt).days >= min_hold)
            rem = min(-dlt, avail)
            while rem > 1e-12 and lots:      # FIFO：老批次在前，必然先满期
                dt, qq = lots[0]
                use = min(qq, rem)
                if (t - dt).days < min_hold:  # 防御：理论上进不来（avail 已过滤）
                    pen[k] += use * REDEEM_FEE_7D
                lots[0][1] -= use
                rem -= use
                if lots[0][1] <= 1e-12:
                    lots.pop(0)
            cur -= min(-dlt, avail)
        out[k] = cur
    we = pd.Series(out, index=w.index)
    if ret_cost:
        return we, pd.Series(pen, index=w.index)
    return we


def penalty(w, index, min_hold=None, fee=None):
    """**按持有期收费**（FIFO）：卖出未满 `min_hold` 自然日的份额，按 `fee` 计赎回费。

    与 `gate` 的区别：`gate` 是「不许卖」（锁仓、卖单顺延），本函数是「照卖但收费」。
    2026-12-10 用户指定：**主口径采用后者** —— 费率只有一条「不足 7 自然日赎回 1.5%，
    其余全部免费」，所以仓位不受约束，成本按批次持有期计。
    """
    min_hold = MIN_HOLD_DAYS if min_hold is None else int(min_hold)
    fee = REDEEM_FEE_7D if fee is None else float(fee)
    w = pd.Series(w).reindex(index).fillna(0.0).astype(float).clip(0.0, 1.0)
    out = np.zeros(len(w))
    if min_hold <= 0 or len(w) == 0:
        return pd.Series(out, index=w.index)
    lots, prev = [], 0.0
    for i, (t, cur) in enumerate(w.items()):
        cur = float(cur)
        dlt = cur - prev
        if dlt > 1e-12:                          # 加仓：免费
            lots.append([t, dlt])
        elif dlt < -1e-12:                       # 减仓：未满期部分收费
            need = -dlt
            while need > 1e-12 and lots:
                lot = lots[0]
                use = min(need, lot[1])
                if (t - lot[0]).days < min_hold:
                    out[i] += use * fee
                lot[1] -= use
                need -= use
                if lot[1] <= 1e-12:
                    lots.pop(0)
            if need > 1e-12:                     # 卖出多于已记批次（窗口首日在建仓）
                out[i] += need * fee
        prev = cur
    return pd.Series(out, index=w.index)


def run_offshore(df, w, cash_annual, fee_side=0.0, trading_days=252, min_hold=None,
                 lock=False, lag=1):
    """**场外执行口径**净值。

    `lock=True`（**v12 / v14~v20 现行唯一口径**）：仓位先过 `gate`（锁仓、卖单 FIFO
    顺延到满期），正常路径零赎回费，破锁才收费，另加 `fee_side`（v12 为 0）。
    `lock=False`（函数默认，仅为兼容旧研究）：仓位不受约束、照卖，卖出时按 FIFO 批次
    收「不足 `min_hold` 自然日赎回费」（`penalty`）。实测七腿 7/7 不如锁仓
    （七腿等权 夏普 0.72 vs 1.12），见 `v12_octo_trend/rule.py::CHANGELOG`。

    `lag`：仓位生效时滞（交易日）。`1` = 旧的「T 日收盘成交」口径（vol_legs 现有产物用它，
    保持默认不动）；`2` = 「T+1 日收盘成交」—— tech_indicators 的 V17 用它（2026-12-10
    统一口径），换手费用同步滞后 `lag-1` 期，记在成交日。
    """
    px = df["close"]
    if lock:
        we_raw, pen = gate(w, px, min_hold, ret_cost=True)
    else:
        we_raw = w.reindex(px.index).fillna(0.0).astype(float).clip(0.0, 1.0)
        pen = penalty(we_raw, px.index, min_hold)
    ret = px.pct_change().fillna(0.0)
    lag = max(int(lag), 1)
    we = we_raw.shift(lag).fillna(0.0)
    dw = we_raw.diff().fillna(we_raw).abs()
    if lag > 1:                                  # 费用记在成交日（决策日 + lag - 1）
        dw = dw.shift(lag - 1).fillna(0.0)
    cash_d = (1.0 + cash_annual) ** (1.0 / trading_days) - 1.0
    port = we * ret + (1.0 - we) * cash_d - dw * fee_side - pen
    return (1.0 + port).cumprod()
