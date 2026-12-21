# -*- coding: utf-8 -*-
r"""标的池与行情面板（三个策略共用）。

标的池唯一入口是 data/reference/_universe.md（由 pipeline/universe.py 派生），**禁止在此硬编码**。

两条数据路径, 保持与原实现一致（无损合并阶段不改变任何取数口径）:
  * load_bars(code)  —— 逐标的 `xa.get_daily` 原始日线。
  * load_panels()    —— 全池宽表面板, 本地缓存（命中缓存时不联网）。

**收盘口径（2026-12-02 起）**：`load_panels` 默认只返回**已收盘**的 bar
（判据 `data/tools/_market_clock.py`：A 股 15:05）。上游在盘中给的当天半根
（成交量只有全天的 5~6 成）会让「量比 / 资金衰竭 / 放量上涨」一类门槛与灯失真，
而扫描结果是要进每日操作报告的，报告必须按收盘价出。盘中口径只在
`pipeline/intraday_preview.py` 里用 `intraday=True` 显式打开（写临时缓存）。
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import pandas as pd

import xalpha as xa

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # strategies/tech_indicators
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)
import _pool  # noqa: E402  家族唯一池定义（_universe.md 前四类）

START = "2015-01-01"          # 抓取起点（提前给指标 warm-up）
SAMPLE_FROM = START           # 样本窗口起点与家族一致：各自最长可用历史（第 61 根起）
# 面板缓存: 命中则离线, --refresh 或文件缺失时联网抓取。
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "_lights_klines.json")

_FIELDS = ("open", "high", "low", "close", "volume")

# 唯一池: data/reference/_universe.md 中「有场内对应」且属于**前四类**的行（唯一实现见 ../_pool.py）
ALL_POOL = _pool.rows()

# ---- 标的池口径 ----
# 2026-09-10 收窄: 只留 A 股行业（按类别审计, 只有行业 +2.6% 正超额; 宽基 -1.2% /
#   全球QDII -8.5% / 策略商品 -8.5% / 债券 -4.1%; QDII/商品是长期单边上涨资产,
#   降低暴露都是负贡献）。当时把 KEEP_CATS=("A股行业",)。
# 2026-09-16 放开: 用户要求纳入「其他基金」, 选定 宽基/另类 + 策略/商品 两类
#   (避开全球QDII 与债券单边上涨类)。这两个类别下有场内代码的恰好 8 只:
#   宽基/另类 563360/588000/510300/515810 + 策略商品 515080(红利)/159201(自由现金流)
#   /161226(白银)/518880(黄金)。其余无场内代码的行(008163/007760 等) 本就不在内池。
#   故调整 KEEP_CATS 为以下三类, 池子 23 -> 31 只; 下游一切按 POOL 驱动, 无需改别处。
# 2026-10-28 并入 tech_indicators 家族成为变种 v10: **标的池与家族统一**（data/market/_indicators_hist.json
#   ∩ data/market/_long_klines.json 的全池场内 ETF），故 KEEP_CATS 置 None 恢复全池。
# 2026-10-28 池口径再收窄: 全家族统一为 _universe.md **前四类**（54 只, 见 ../_pool.py）。
#   往下游一切仍按 POOL 驱动, 无需改别处。
KEEP_CATS = None

POOL = [r for r in ALL_POOL if KEEP_CATS is None or r["cat"] in KEEP_CATS]
CATS = {r["code"]: r["cat"] for r in POOL}
NAMES = {r["code"]: r["inner_name"] for r in POOL}
THEMES = {r["code"]: r["theme"] for r in POOL}
CODES = [r["code"] for r in POOL]


def sh(code):
    """6 位场内代码 -> xalpha 前缀格式（SH/SZ）。"""
    return ("SH" if code.startswith(("5", "6", "9")) else "SZ") + code


def _clock():
    """按**路径**加载 `data/tools/_market_clock.py`（半成品 bar 的唯一判据）。

    不写成 `import _market_clock`：那需要把 `data/` 挂到 sys.path，而那里有
    `_refresh_data.py` 等模块，与本家族按脚本目录解析的 `import data` 容易串味。
    """
    name = "_xalpha_market_clock_lights"
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    import importlib.util
    path = os.path.join(_ROOT, "data", "tools", "_market_clock.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


def load_bars(code, start=START):
    """标的代码 -> 日线 DataFrame(date/open/high/low/close/volume, 升序, RangeIndex)。"""
    df = xa.get_daily(sh(code), start=start)
    df = df.dropna(subset=["close", "open", "high", "low", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def fetch_all(codes=None):
    """并发抓取全池日线 -> {code: {dates, open, high, low, close, volume}}。

    与 v17_octo_trend 一样用 6 路线程池（单标的一次 HTTP、互不依赖）；写缓存仍在调用方主线程，
    返回时按传入顺序重排，保持面板列序稳定。
    """
    want = list(codes or CODES)
    got = {}
    with ThreadPoolExecutor(max_workers=min(6, len(want) or 1)) as ex:
        futs = {ex.submit(load_bars, code): code for code in want}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                df = fut.result()
            except Exception as e:  # noqa: BLE001 - 单标的失败仅记录，不影响全池
                print(f"[warn] {code} 抓取失败: {type(e).__name__}: {e}", file=sys.stderr)
                continue
            node = {"dates": [str(d.date()) for d in df["date"]]}
            for f in _FIELDS:
                node[f] = [float(x) for x in df[f].to_list()]
            got[code] = node
    return {c: got[c] for c in want if c in got}


def load_panels(refresh=False, cache=CACHE, ffill=False, intraday=False):
    """OHLCV 宽表: {field: DataFrame(index=日期, columns=code)}。

    `intraday=False`（**默认 = 收盘口径**）: 丢掉每个标的尾部**尚未收盘**的 bar
    （判据 `data/tools/_market_clock.py`，A 股 15:05）。盘中跑到 14:xx 时上游给的当天半根
    成交量只有全天 5~6 成，会让「量比 / 资金衰竭 / 放量上涨」类门槛与灯失真 ——
    正式看板必须按收盘价出。旧缓存里残留的半根也会在这里被挡掉。
    `intraday=True`: 原样返回（供 `pipeline/intraday_preview.py` 的盘中预演；
    它自己会补一根今天的合成 bar，并把缓存写到临时树，不碰 `_lights_klines.json`）。

    缺失值处理:
      ffill=False（**默认**）: **保持原样**（NaN 不填）—— 统一策略用这个, 再按标的丢弃 NaN 行,
        即「标的自身交易日」序列。避免停牌日被补齐后 volume=0 污染量比类因子。
      ffill=True: 价格类前向填充（停牌沿用前收），成交量 NaN 记 0。**只用于 fix#2 的
        对照实验**（strategies/_probe_data.py 的 A vs B 对比），严禁进信号链路。

    默认值 2026-11-06 由 True 翻为 False: 原默认是「危险默认」, 新代码 `load_panels()`
    不带参数就会踩回 fix#2（停牌日 volume=0 被读成缩量）。显式传 True 的调用方仍然照常。
    """
    if not refresh and os.path.exists(cache):
        raw = json.load(open(cache, encoding="utf-8"))
        if not intraday:
            raw = _clock().trim_incomplete(raw)     # 旧缓存也可能带着半根
    else:
        raw = fetch_all()
        if raw and not intraday:
            raw = _clock().trim_incomplete(raw)     # 半根不落盘
        if raw:
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            with open(cache, "w", encoding="utf-8") as fh:
                json.dump(raw, fh, ensure_ascii=False)
    if not raw:
        sys.exit("无可用行情数据（抓取失败且无缓存）")
    keep = set(CODES)                       # 只保留当前池子, 防止旧缓存的已剔除标的混入
    raw = {k: v for k, v in raw.items() if k in keep}
    panels = {}
    for f in _FIELDS:
        ser = {}
        for code, d in raw.items():
            if f not in d:
                continue
            s = pd.Series(d[f], index=pd.to_datetime(d["dates"]), dtype=float)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            ser[code] = s
        df = pd.DataFrame(ser).sort_index()
        if not ffill:
            panels[f] = df
        else:
            panels[f] = df.fillna(0.0) if f == "volume" else df.ffill()
    return panels


def complete_end(idx, close_hour=15):
    """最后一个「已收盘」交易日（回测用，避免盘中半日 bar 污染指标）。

    若最后一根 bar 的日期就是今天且当前未到收盘（<15:00），说明它是盘中未完成 bar
    （成交量/涨幅都会失真，例如成交额只有正常日的 5~6 成），回测应回退一天。
    """
    if len(idx) == 0:
        return None
    last = idx[-1]
    now = datetime.now()
    if last.date() == now.date() and now.hour < close_hour:
        return idx[-2] if len(idx) > 1 else last
    return last
