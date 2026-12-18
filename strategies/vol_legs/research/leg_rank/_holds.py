# -*- coding: utf-8 -*-
"""leg_rank 全历史采用项的 Holds 桥与已收盘 bar 过滤。

供 `leg_rank/_daily_positions.py`（全期每日卡）与
`strategies/permanent/research/combo_timed/_combo_timed.py` 复用：
- `_load_bb()` 加载同目录 `_combo.py` 的纯函数与 `Engines`；
- `Holds` 覆盖 7 个变种（v7 在这里补齐），网格口径与 `leg_rank/_combo.py` 一致；
- `closed_series()` 丢掉盘中未收盘的半成品 bar。
"""
import contextlib
import datetime
import importlib
import importlib.util
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
except Exception:  # noqa: BLE001
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # .../research/leg_rank
_RES = os.path.dirname(_HERE)                               # .../research
_VL = os.path.dirname(_RES)                                 # strategies/vol_legs
_ROOT = os.path.dirname(os.path.dirname(_VL))               # 仓库根
if _VL not in sys.path:
    sys.path.insert(0, _VL)

SRC_BB = os.path.join(_HERE, "_combo.py")

# 需要从 sys.path 隔离的目录（自带 engine.py / data.py 会污染解析）。
_SHADOW = set()


# ---------------------------------------------------------------- 盘中半成品 bar
# 各市场的收盘时刻（含 5 分钟缓冲）：A 股/场内黄金 15:00，港股 16:00。
# 美股（ndx/spx）的 bar 日期是美东交易日，北京白天时它不会等于「今天」，走默认分支即可。
_CLOSE_AT = {"a500": (15, 5), "hs300": (15, 5), "kc50": (15, 5), "gold": (15, 5),
             "hkt": (16, 15)}


def closed_series(px, leg=None):
    """去掉「今天且未收盘」的最后一根 bar。

    `data.series_for_leg` 在盘中会带出当天的半成品 K 线：用它算「今日决策」会得到
    一个随盘中价乱跳的仓位。**信号与仓位一律只用已收盘的 bar**，所以按 leg 的
    收盘时刻丢最后一根。
    """
    if len(px) == 0:
        return px
    last = px.index[-1]
    if getattr(last, "date", lambda: None)() != datetime.date.today():
        return px
    now = datetime.datetime.now()
    hh, mm = _CLOSE_AT.get(leg or "", (15, 5))
    if (now.hour, now.minute) < (hh, mm):
        print(f"  [未收盘] {leg or '—'} 丢掉 {last.date()} 的半成品 bar（现在 {now:%H:%M}）")
        return px.iloc[:-1]
    return px


# ---------------------------------------------------------------- 加载组合引擎
def _load_bb():
    """按路径加载 `_combo.py`（只取纯函数与 Engines，不跑它的 main）。"""
    spec = importlib.util.spec_from_file_location("_leg_rank_combo", SRC_BB)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def isolated(sub):
    """隔离 sys.path / sys.modules（仓库里多个 data.py、rule.py/engine.py）。"""
    d = os.path.join(_VL, sub.replace("/", os.sep))
    names = ("data", "rule", "engine", "ma20", "boll", "macd_boll", "factors", "score",
             "gold", "us_gate", "golden_cross", "vol_target", "vol_layer")
    old_path = sys.path[:]
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    shadow = {os.path.abspath(p) for p in _SHADOW}
    sys.path[:] = [p for p in sys.path
                   if os.path.abspath(p) not in shadow
                   and os.path.abspath(p) != os.path.abspath(d)]
    sys.path.insert(0, d)
    if _VL not in sys.path:
        sys.path.append(_VL)
    try:
        yield
    finally:
        sys.path[:] = old_path
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


# ---------------------------------------------------------------- hold 桥
class Holds:
    """复用 `Engines` 覆盖 7 个变种；v7 在这里补齐。"""

    def __init__(self, bb):
        self.bb = bb
        self.eng = bb.Engines()
        self.extra = {}
        for key, sub in (("v7", "v7_golden_cross"),):
            with isolated(sub):
                mod = importlib.import_module("us_gate")
            self.extra[key] = (mod, sub)

    def get(self, key, leg, px, lag=True):
        """`lag=True`（默认）→ 「t 日收益对应的仓位」（= 决策 shift 1 天）；
        `lag=False` → 「t 日**收盘决策**」（T+1 起生效，供每日卡取当日目标仓位）。"""
        if key.lower() == "bh":
            return pd.Series(1.0, index=px.index)
        h = self._raw(key, leg, px)
        return h.shift(1).fillna(0.0).clip(0.0, 1.0) if lag else h

    def _raw(self, key, leg, px):
        """各引擎 `hold()` 里 `.shift(1)` 之前的那根 = 该日收盘做出的仓位决策。"""
        if key == "v7":
            m, sub = self.extra[key]
            with isolated(sub):
                h = m.build(leg, VOL_LAYER_ON=False)[1]   # 仅日频金叉/离场，波动层关闭
        else:
            m = self.eng.mods[key]
            with self.eng._ctx(key):
                if key == "v1":
                    h = pd.Series(m.signal(px)[0], index=px.index)
                elif key == "v2":
                    h = m.weight(px, m.signal(px)[0])
                elif key == "v3":
                    h = m.weight(px, m.signal(px))
                elif key == "v5":
                    F = importlib.import_module("factors")
                    # 用调用方的 px（已截掉盘中 bar），别再去 data 里取一份原始序列
                    df5 = m.run(pd.DataFrame({"close": px}), F.read_rate())
                    h = df5["state"]
                elif key == "v10":
                    # state_daily[t] = target_raw[t-1]（T+2 生效）
                    h = m.state_daily(px.index, leg)
                elif key == "v12":
                    h = m.backtest_leg(leg, df=self.eng.dmods[key].frame(leg))["w"]
                elif key == "v13":
                    h = m.state_machine(self.eng.dmods[key].frame(leg), callback_add=True)["w"]
                elif key == "v22":
                    # 七腿 MACD+KDJ：`target_series` 是「t 日收盘决策」（未 shift），
                    # 与 `_combo.Engines.hold("v22")` 用的 `state_series`（= target.shift(1)）同源。
                    h = m.target_series(leg).reindex(px.index).ffill().fillna(0.0)
                elif key == "v23":
                    # 七腿 BOLL+KDJ+MACD 黄金三角：与 v22 同为 target_series / state_series。
                    h = m.target_series(leg).reindex(px.index).ffill().fillna(0.0)
                else:
                    raise KeyError(key)
        # 与 `Engines.hold` 的 fillna 语义对齐：V10 的缺失默认满仓（1.0），其余归零
        h = pd.Series(h).reindex(px.index)
        h = h.ffill().fillna(1.0 if key == "v10" else 0.0)
        return h.astype(float).clip(0.0, 1.0)

    def native_fee(self, key, leg):
        """自检用原生费率：BH=0；v7=单边 10bp。"""
        if key.lower() == "bh":
            return 0.0
        if key in ("v7", "v22", "v23"):
            return 0.001
        return self.bb.native_fee(key, leg, self.eng)
