# -*- coding: utf-8 -*-
"""盘中预演看板 · 把「最新盘中快照」当作收盘价重算 today 的操作，**不写任何数据文件**。

与收盘口径的 `data/digest/_daily_digest.html` 并存（用户 2026-11-06 要求每天出两份）：

    python pipeline/daily_digest.py        # 正式版（收盘口径，产物落盘）
    python pipeline/intraday_preview.py    # 预演版 -> data/digest/_daily_digest_intraday.html

三条铁律：
1. **只读仓库数据**。唯一写出的文件 = `data/digest/_daily_digest_intraday.html`（看板本身）；
   各策略产物一律写进系统临时目录（跑完即删），绝不覆盖 `daily/` 下的 md / json / png。
2. **不碰网络库以外的状态**：所有 `refresh_*` / `ensure_fresh` / `append_latest` 都被替换成
   空操作；进程内另设 `XALPHA_PREVIEW=1`，让会自更新缓存的模块（v5 的 FRED `_dfii10.csv`）也停手。
3. **口径必须写明**：每张卡标注 🟢（盘中价入信号）/ 🟠（盘中价 + 量能按进度折算）/ 🟡（无盘中源）。
   **操作与正式版不一致时，卡片顶部出红色加粗提示条**（`entry["diff"]`）。

用户口径（2026-11-24 定）：**A股/港股取 T+0 盘中数据，美股仍用 T+0 凌晨收盘**。

| 板块 | 预演方式 | 数据 |
|---|---|---|
| 1 永久组合 | 🟡 无盘中源 | 场外累计净值（T 日盘后披露，QDII 滞后 1~2 日） |
| 2 全期口径 | 🟡 无盘中源 | 研究产物 `_daily_positions.json`（全历史组合 + 上一收盘决策），不重算 |
| 3 风格轮动 v0/v5 | 🟢 三个指数用**自己的实时点位**接成今日 bar | `get_rt("SH000688"/"SZ399006"/"SH000922")` |
| 4 红利 V4/V14/V15 | 🟡 无盘中源 | 场外累计净值 + V14/V15 静态缓存仓位快照 |
| 5 技术指标（最优策略日频/周频 + V23×V20 叠加 + 【v23*v20_7d_lock】重点，四行） | 🟡 无盘中源 | 收盘后目录 `data/digest/board5/_tech_board5_positions.json`（rule_full 日频/周频 + V23×V20 叠加 + 【v23*v20_7d_lock】叠加锁仓执行前五★），预演不重算 |

> 2026-12-16 起板块2 只有一张「每日目标仓位」卡（全期），由收盘后研究产物直接算出，
> 预演不重算它，也不再有 v14~v20 变种卡（目录已删除）、v2/v3 临时产物不再进看板。
>
> ⚠ 2026-11-24 起行情库只存**已收盘**的 bar（`data/tools/_market_clock.py`），所以盘中序列末根是
> **T-1**。板块3 的宽表仍用 `_intraday_wide` 把实时涨幅**追加**成一根日期为今天的合成 bar，
> 不能沿用旧的 `px.iloc[-1] = 实时价` —— 那会把今天的价写到昨天的日期上，让整条信号安静地错一天。

机械规则输出，非投资建议。预演**不是**信号：收盘价一翻，结论可能整条变。
"""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import daily_digest as dd  # noqa: E402

CFG = dd.CFG
OUT_HTML = os.path.join(_ROOT, "data", "digest", "_daily_digest_intraday.html")
_TMP = None            # 临时树根（镜像仓库布局，供各 parse_* 用 _ROOT 拼接）
_LOG = []

# 盘中快照的日期标签（合成 bar 用；跨零点运行的预演不存在，脚本一次跑完就退出）
_TODAY = datetime.now().strftime("%Y-%m-%d")


# ---------------------------------------------------------------- 基础设施
def _mp(name, path):
    """按路径 import 一个模块（策略脚本多以“脚本”形式存在，不是包内模块）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tpath(rel):
    """临时树里与仓库同构的路径（自动建目录）。"""
    p = os.path.join(_TMP, rel.replace("/", os.sep))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


@contextlib.contextmanager
def _rooted(root):
    """临时把 daily_digest 的 _ROOT 指到临时树 —— 各 parse_* 的 rel 路径原样复用。"""
    old = dd._ROOT
    dd._ROOT = root
    try:
        yield
    finally:
        dd._ROOT = old


@contextlib.contextmanager
def _isolated(directory, names):
    """隔离导入：仓库里有 5 个 `data.py` / 多个 `rule.py`，全局 sys.modules 会串味。

    进入时把 ``names`` 从 sys.modules 摘掉、把 ``directory`` 顶到 sys.path[0]，
    退出时原样还原 —— 各策略脚本按「脚本所在目录」解析自己的 `import data`。
    """
    old_path = sys.path[:]
    saved = {n: sys.modules.pop(n) for n in names if n in sys.modules}
    sys.path.insert(0, directory)
    try:
        yield
    finally:
        sys.path[:] = old_path
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


@contextlib.contextmanager
def _argv(args):
    old = sys.argv[:]
    sys.argv = args
    try:
        yield
    finally:
        sys.argv = old


def _note(msg):
    _LOG.append(msg)
    print(f"[预演] {msg}")


def _pct(rt):
    """get_rt 的 percent 字段 -> 百分数浮点（'1.23%' / 1.23 / None 都吃得下）。"""
    v = rt.get("percent")
    if v is None:
        return None
    try:
        return float(str(v).replace("%", "").strip())
    except ValueError:
        return None


_RT_RAW = {}           # code -> get_rt 原始返回（含 volume），折算盘中量能用


def _bare(code):
    """`SH000300` -> `000300`（`_idxcache` 用带前缀的代码，`get_rt` 用不带前缀的）。"""
    return code[2:] if len(code) > 6 and code[:2] in ("SH", "SZ") else code


def rt_prices(codes, workers=8):
    """{code: (price, pct)} —— 取不到就跳过（返回的 dict 里没有该 code）。

    原始返回同时存进 `_RT_RAW`：`get_rt` 对指数也给 `volume`（当日累计），强弱档的
    `rvol` 折算要用它，不必为此再请求一次。约 65 只标的的 `get_rt` 互不依赖，
    用 8 路线程池并发；同一标的的备选源仍在线程内串行尝试。返回按输入顺序重排。
    """
    import xalpha as xa

    gi = _mp("gi_intraday", os.path.join(_ROOT, "_gen_indicators.py"))
    wanted = list(dict.fromkeys(codes))

    def _one(c):
        # 港股/美股代码本身就是 `get_rt` 的入参（不能再拼 SH/SZ 前缀，否则拼出来的是废代码）
        if c.startswith(("HK", ".")):
            cands = (c,)
        else:
            pref = gi.exchange_prefix(c)
            cands = (pref + c, ("SZ" if pref == "SH" else "SH") + c)
        last = None
        for full in cands:
            try:
                rt = xa.get_rt(full)
                cur = rt.get("current")
                if cur:
                    return c, (float(cur), _pct(rt) or 0.0), rt, None
            except Exception as exc:  # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
        return c, None, None, last or "无实时价"

    out, fails = {}, {}
    with ThreadPoolExecutor(max_workers=min(workers, len(wanted) or 1)) as ex:
        futs = {ex.submit(_one, c): c for c in wanted}
        for fut in as_completed(futs):
            c, val, raw, err = fut.result()
            if val is not None:
                out[c] = val
                _RT_RAW[c] = raw
                _RT_RAW[_bare(c)] = raw
            else:
                fails[c] = err
    out = {c: out[c] for c in wanted if c in out}
    if fails:
        _note(f"实时价缺失 {len(fails)} 只（沿用缓存末根）: "
              + "、".join(list(fails)[:6]))
    return out


# ---------------------------------------------------------------- 盘中量能的折算
# 八态的强弱档要 `rvol = 当日量 / 20 日均量`（阈值 1.20 / 0.85），而 14:35 只能拿到**当日累计量**。
# 折算：`当日量 ≈ 累计量 / f`，`f` = 已过交易分钟 / 当日总交易分钟。
# 实测标定（2026-11-24 14:19 沪深300）：累计 165.5 亿股 ÷ 昨日全天 203.9 亿 = 0.81，
# 同期时间进度 199/240 = 0.83 → 误差约 2%，且量纲同口径（股）。尾盘放量会让折算略低估。
_SESSIONS = {
    "CN": ((9 * 60 + 30, 11 * 60 + 30), (13 * 60, 15 * 60)),    # 240 分钟
    "HK": ((9 * 60 + 30, 12 * 60), (13 * 60, 16 * 60)),         # 330 分钟
}


def session_progress(market, now=None):
    """已过交易分钟占比：收盘后 1.0、开盘前 0.0。"""
    now = now or datetime.now()
    m = now.hour * 60 + now.minute + now.second / 60.0
    segs = _SESSIONS.get(market)
    if not segs:
        return 1.0
    total = sum(b - a for a, b in segs)
    done = sum(max(0.0, min(m, b) - a) for a, b in segs)
    return max(0.0, min(1.0, done / total)) if total else 1.0


# ---------------------------------------------------------------- 盘中 bar 的接法
# ⚠ 2026-11-24 起行情库**只存已收盘的 bar**（`data/tools/_market_clock.py`：A 股 15:05 / 港股 16:05 /
# 美股北京次日 05:05），所以 14:35 跑时序列末根是**上一交易日**。
# 旧的预演写法是 `px.iloc[-1] = 实时价`，它假设末根是「今天的半根」——在只写收盘的库里，
# 这样等于把今天的价写到昨天的日期上，**整条信号系统性错一天**（而且不会报错）。
# 正确做法：拿实时价在末尾**追加**一根日期为今天的合成 bar；旧库（末根已是今天）仍原地替换。
def _intraday_series(px, price=None, pct=None):
    """把「今日盘中」接到已收盘 Series 的末尾 -> 新 Series（末根日期 = 今天）。"""
    import pandas as pd

    if px is None or not len(px):
        return px
    px = px.copy()
    if price is None:
        price = float(px.iloc[-1]) * (1.0 + float(pct or 0.0) / 100.0)
    if str(px.index[-1].date()) == _TODAY:          # 旧库：今天那根已在，原地替换
        px.iloc[-1] = float(price)
    else:                                            # 新库：末根是 T-1，追加今日 bar
        px.loc[pd.Timestamp(_TODAY)] = float(price)
    return px


def _intraday_wide(wide, pct_by_code):
    """宽表版本：按跟踪 ETF 的实时涨幅外推今日一行（没有代理的列沿用上一收盘）。"""
    import pandas as pd

    if wide is None or not len(wide) or not pct_by_code:
        return wide
    cols = [c for c in wide.columns if c in pct_by_code]
    if not cols:
        return wide
    if str(wide.index[-1].date()) == _TODAY:        # 旧库：原地改今天那行
        for c in cols:
            prev = float(wide[c].iloc[-2]) if len(wide) >= 2 else float(wide[c].iloc[-1])
            wide.iloc[-1, wide.columns.get_loc(c)] = prev * (1 + pct_by_code[c] / 100.0)
        return wide
    row = wide.iloc[[-1]].copy()
    row.index = [pd.Timestamp(_TODAY)]
    for c in cols:
        row.at[pd.Timestamp(_TODAY), c] = float(wide[c].iloc[-1]) * (1 + pct_by_code[c] / 100.0)
    return pd.concat([wide, row])


# ---------------------------------------------------------------- 板块3 风格轮动
# 2026-11-24：三个指数**直接有实时点位**（`get_rt("SH000688"/"SZ399006"/"SH000922")` 实测可用），
# 不再用跟踪 ETF 外推 —— ETF 会掺进溢价与跟踪误差（同日 恒生科技ETF −2.27% vs 指数 −1.82%）。
_PROXY = ("000688", "399006", "000922")


def preview_growth_div(rt):
    """指数用**自己的实时点位**接成今日 bar（此前是 ETF 涨幅外推，属代理口径）。"""
    gd = os.path.join(_ROOT, "strategies", "growth_div_rotation")
    pct = {idx: rt[idx][1] for idx in _PROXY if idx in rt}

    def patched_loader(orig):
        def load_wide(codes=None, **kw):
            # 指数库末根是 T-1（只存已收盘）-> 追加今日一行，别覆盖昨天那行
            return _intraday_wide(orig(codes=codes, **kw), pct)
        return load_wide

    # v0
    with _isolated(os.path.join(gd, "v0"), ("data", "factors", "engine", "rule")):
        m0 = _mp("ip_gd0", os.path.join(gd, "v0", "scan.py"))
    m0.datamod.append_latest = lambda *a, **k: None       # 增量写 _gd_index_klines.json
    m0.datamod.load_wide = patched_loader(m0.datamod.load_wide)
    m0.OUT_MD = _tpath("strategies/growth_div_rotation/v0/daily/_signal_report.md")
    m0.OUT_JSON = _tpath("strategies/growth_div_rotation/v0/daily/_gd_signal.json")
    # v0 已下板(card=false), 预演不再出卡, 只重算进临时树供自检。它 scan.py 末尾 print(txt)
    # 会把整份"明日建议"打到日志, 与正式版 v5 的口径并列时容易被误读成冲突信号, 故静默 stdout。
    with _argv(["scan"]), contextlib.redirect_stdout(io.StringIO()):
        m0.main()

    # v5
    with _isolated(os.path.join(gd, "v5_vol_target"), ("data", "factors", "engine", "rule")):
        m5 = _mp("ip_gd5", os.path.join(gd, "v5_vol_target", "scan.py"))
    m5.data.append_latest = lambda *a, **k: None
    m5.data.load_wide = patched_loader(m5.data.load_wide)
    m5.OUT_MD = _tpath("strategies/growth_div_rotation/v5_vol_target/daily/_gd_v5_daily.md")
    m5.OUT_JSON = _tpath("strategies/growth_div_rotation/v5_vol_target/daily/_gd_v5_signal.json")
    # 预演不重画 PNG：`build()` 里 `os.path.relpath(CHART, 仓库根)` 不能接受跨盘符的临时路径，
    # 所以 CHART 保持原值，只把重画函数短路（否则会真的覆盖 backtest/_v5_alloc.png）。
    m5._redraw = lambda *a, **k: None
    with _argv(["scan"]):
        m5.main()
    # 板块3 仓位目录（临时树）：用盘中重算的 _gd_v5_signal.json 生成，供 parse_gd_v5 读取
    gen3 = _mp("ip_board3_positions",
               os.path.join(gd, "research", "_board3_positions.py"))
    gen3.run(signal_path=m5.OUT_JSON,
             out_dir=os.path.join(_TMP, "data", "digest", "board3"),
             write_md=False)

    miss = [k for k in _PROXY if k not in pct]
    _note("风格轮动：指数用**实时点位**接成今日 bar"
          + (f"（缺 {', '.join(miss)}，沿用缓存末根）" if miss else ""))


# ---------------------------------------------------------------- 组装
def _mark(entry, tone, text):
    """给卡片打口径标记：🟢 盘中价入信号 / 🟡 无盘中源。"""
    entry["data"] = f"{tone} {text}" + (f" · {entry['data']}" if entry.get("data") else "")
    entry["note"] = (entry.get("note") or "") + (
        "\n\n> **盘中预演**：" + text + "。收盘价一翻，本条可能整条变——只用于提前准备，不作为成交依据。")
    return entry


_ACT_TXT = {"buy": "买入", "sell": "卖出", "hold": "持有",
            "watch": "观察", "avoid": "回避", "none": "无动作"}


def _row_key(row):
    """行的身份：优先「代码/策略名」列（板块4/3 那类没有代码的卡退到名称列）。"""
    c = str(row.get("c") or "").strip()
    if c and c not in ("—", "-"):
        return c
    return str(row.get("n") or "").strip()


def _row_txt(row):
    """一行操作的文字表述：动作文案（如「20pp → 0pp」「买入 1」）。"""
    a = str(row.get("a") or "").strip()
    return a or _ACT_TXT.get(str(row.get("act")), "")


def attach_diff(entries, base):
    """逐卡逐行比对「预演 vs 正式版」的操作，不一致就挂到 `entry["diff"]`（前端加粗加红）。"""
    total = 0
    for key, ent in entries.items():
        old = base.get(key) or {}
        prev = {_row_key(r): r for r in (old.get("rows") or []) if not r.get("sep")}
        items = []
        for r in ent.get("rows") or []:
            if r.get("sep"):
                continue
            kb = _row_key(r)
            o = prev.get(kb)
            if not o:
                continue
            if (r.get("act"), _row_txt(r)) == (o.get("act"), _row_txt(o)):
                continue
            ko = _row_key(o)
            was = _row_txt(o) if ko == kb else f"{ko} {_row_txt(o)}"
            now = _row_txt(r) if ko == kb else f"{kb} {_row_txt(r)}"
            items.append(f"{kb[:30]}：正式版 {was} → 预演 {now}")
        if items:
            ent["diff"] = items
            total += len(items)
    if total:
        _note(f"与正式版比对：**{total} 处操作不一致**（卡片顶部红色提示）")
    else:
        _note("与正式版比对：无操作差异")


def main():
    global _TMP
    # 预演**不写任何数据文件**：置位给各策略的数据层看（如 v5 的 FRED 缓存刷新会检查它）
    os.environ["XALPHA_PREVIEW"] = "1"
    # 临时树必须与仓库**同盘符**：好几个脚本会算 os.path.relpath(产物, 仓库根)，
    # 跨盘符会抛 ValueError('path is on mount ...')；放仓库同级目录，跑完即删。
    try:
        _TMP = tempfile.mkdtemp(prefix="xalpha_preview_", dir=os.path.dirname(_ROOT))
    except OSError:
        _TMP = tempfile.mkdtemp(prefix="xalpha_preview_")
    cfg = json.loads(dd._read(CFG))["strategies"]
    entries = {}

    # 先取要用的实时价（板块3 的三个指数；失败只影响对应卡片）
    rt = rt_prices(list(_PROXY))

    # 各策略重算（全部落在临时树）；板块5 自 2026-12-29 起四行（最优策略日频/周频 + V23×V20 叠加 + 【v23*v20_7d_lock】重点），无盘中源，不重算
    blocks = [
        ("板块3 风格轮动", lambda: preview_growth_div(rt)),
    ]
    ok = {}
    for name, fn in blocks:
        try:
            fn()
            ok[name] = True
        except Exception as exc:  # noqa: BLE001
            ok[name] = False
            _note(f"{name} 预演失败，退回收盘口径：{type(exc).__name__}: {exc}")
            traceback.print_exc()

    # 收盘口径的卡片（无盘中源的板块直接复用；失败的板块也复用）
    # **过滤规则必须与 dd.collect() 一致**：daily.enabled=false 整卡撤掉、daily.card=false 不单独
    # 出卡。漏了这一步，被停用的策略也会进 runs.strategies，前端发现它不在任何板块的 keys 里，
    # 就归进「其他（未认领板块）」——2026-11-09 用户在看板上看到这块多余的分组。
    for key, parser in dd.PARSERS.items():
        meta = cfg.get(key) or {}
        if not dd._card_on(meta):
            _note(f"{key}: daily.enabled/card 已关，预演不出卡（与收盘口径一致）")
            continue
        try:
            entries[key] = parser(meta)
        except Exception as exc:  # noqa: BLE001
            _note(f"{key} 收盘口径解析失败：{type(exc).__name__}: {exc}")

    # 正式版（收盘口径）快照：重算完逐卡逐行比对，**操作不一致**的要在卡片顶部红色提醒
    base = copy.deepcopy(entries)

    # 用临时树覆盖可预演板块的卡片
    # 板块3 自 2026-11-23 起只出 v5 一张卡（v0 已下板）：v0 产物仍在临时树里重算，
    # 但**不回填 entries** —— 否则已撤掉的卡会被覆盖回来。
    # 板块5 四行 = 最优策略日频/周频 + V23×V20 叠加 + 【v23*v20_7d_lock】重点（无盘中源），
    # 卡片直接沿用收盘口径解析结果（读仓库真实 board5 目录）。
    with _rooted(_TMP):
        if ok.get("板块3 风格轮动") and "gd_v5" in entries:
            try:
                entries["gd_v5"] = dd.PARSERS["gd_v5"](cfg["gd_v5"])
            except Exception as exc:  # noqa: BLE001
                _note(f"gd_v5 预演解析失败，保留收盘口径：{type(exc).__name__}: {exc}")

    # 口径标注
    t = datetime.now().strftime("%H:%M")
    for key in ("gd_v5",):
        if key in entries:
            _mark(entries[key], "🟢", f"盘中价入信号（{t} 快照当收盘）")
    if "tech_indicators" in entries:
        _mark(entries["tech_indicators"], "🟡",
              "无盘中源（板块5 为最优策略日频/周频 + V23×V20 叠加 + 【v23*v20_7d_lock】重点四行，沿用上一收盘产物）")
        entries["tech_indicators"]["note"] += (
            "\n\n> **本卡盘中口径（2026-12-29 起四行）**："
            "`data/digest/board5/_tech_board5_positions.json`（`rule_full/daily/_daily_ops.md`、"
            "`rule_full/weekly/_weekly_ops.md`、"
            "`v23_combo/research/06_v23×v20/daily/_overlay_daily.json` 与 "
            "`research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.json`）由收盘后生成，"
            "预演版**不重算**，沿用上一收盘/上周信号；V20 波动层日频/月频两行已撤出板块5"
            "（每日产物仍由 `run_daily_tech_indicators.ps1` 第 1 步刷新）；其余策略（V2/V3/V6/V7/V11/V17/V22）"
            "与旧 daily_top5 仍移出板块5。")
    # 板块6 只有 V7 上板（2026-11-21 起）；其余变种停用后不会出现在 entries 里，
    # 这里仍一并列出 —— 万一哪天重新上板，口径标注不会漏。
    for key in ("permanent", "vol_legs", "vol_universe12", "dividend_summary", "dividend", "dividend_v14", "dividend_v15", "bond_cash",
                "bond_cash_v1", "bond_cash_v2", "bond_cash_v3", "bond_cash_v4",
                "bond_cash_v5", "bond_cash_v6", "bond_cash_v7", "bond_cash_v8"):
        if key in entries:
            _mark(entries[key], "🟡", "无盘中数据源（场外净值/月度估值/美股未开盘），沿用上一收盘")

    # 预演不重画产物图：卡片里的图是收盘口径画的，硬塞进来会被误读成"盘中图"
    for key, ent in entries.items():
        if ent.get("img") or ent.get("imgs"):
            ent["img"], ent["imgs"] = "", []
            ent["note"] = (ent.get("note") or "") + (
                "\n\n> 预演版不重画产物 PNG（图是收盘口径的，塞进来会被误读）。")


    # 板块2 的「全期口径」卡与「扩充12标的最终执行策略」卡：**不重算**。
    # 后者读 `leg_rank_universe12/daily/_daily_ops.md` 全量开/关层研究快照，同样沿用上一收盘。
    # 它读 `_board2_positions.py` 按人工指定表算出的收盘后仓位目录（每日只按指定策略重算，
    # 不再每日跑全量开/关层对比），预演只沿用该产物；且七条腿口径混杂（A股 15:00 / 港股 16:00 /
    # 美股次日凌晨），本来就不存在统一的盘中快照。
    if "vol_full" in entries:
        _mark(entries["vol_full"], "🟡",
              "无盘中源（按人工指定表的每日仓位来自收盘后重算产物，七腿含 A股/港股/美股），沿用上一收盘")
        entries["vol_full"]["note"] += (
            "\n\n> 本卡是**全历史窗口**的全期口径，预演版不重算"
            "（每日重算走 `_board2_positions.py` 只算指定策略），只沿用上一收盘的仓位快照。")

    # 与正式版逐行比对（用户要求：某个操作不一致时必须额外提醒）
    attach_diff(entries, base)

    _emit(entries)
    shutil.rmtree(_TMP, ignore_errors=True)
    _TMP = None
    os.environ.pop("XALPHA_PREVIEW", None)


def _assets(entries):
    """只读内嵌：把卡片引用的图编码成 data URI（**不**往 data/digest/assets 写副本）。"""
    import base64
    import mimetypes
    out = {}
    for ent in entries.values():
        rels = [ent.get("img") or ""] + [x.get("path") or "" for x in (ent.get("imgs") or [])]
        for rel in rels:
            if not rel or rel in out:
                continue
            full = os.path.join(_ROOT, rel.replace("/", os.sep))
            if not os.path.exists(full):
                continue
            mime = mimetypes.guess_type(full)[0] or "image/png"
            out[rel] = "data:%s;base64,%s" % (
                mime, base64.b64encode(open(full, "rb").read()).decode("ascii"))
    return out


_BANNER = (
    '<div style="position:sticky;top:0;z-index:99;background:#fff4e5;border-bottom:1px solid #f0c48a;'
    'padding:8px 16px;font:13px/1.6 -apple-system,Segoe UI,Microsoft YaHei,sans-serif;color:#8a4b00">'
    '<b>盘中预演</b> · 用最新盘中快照当作收盘价重算，<b>不写任何数据文件</b>；'
    '收盘价一翻结论可能整条变，<b>不作为成交依据</b>。正式版见 <code>data/digest/_daily_digest.html</code>。'
    '<br>🟢=盘中价入信号 · 🟠=盘中价 + 量能按交易进度折算（强弱档可能翻转）'
    ' · 🟡=无盘中源（沿用上一收盘）'
    ' · <span style="color:#c62828;font-weight:800">红色提示条 = 该卡有操作与正式版不一致</span></div>'
)


def _emit(entries):
    doc = json.loads(dd._read(CFG))
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    day = datetime.now().strftime("%Y-%m-%d")
    payload = {
        "generated": now,
        "dates": [day],
        "blocks": dd._blocks(doc),
        "root": os.path.relpath(_ROOT, os.path.dirname(OUT_HTML)).replace("\\", "/"),
        "assets": _assets(entries),
        "runs": {day: {"run_at": now, "strategies": entries}},
        "intraday": True,
    }
    data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html = dd._HTML_TMPL.replace("__DATA__", data)
    html = html.replace("<body>", "<body>" + _BANNER, 1)
    html = html.replace("每日操作汇总 · XAlpha", "每日操作汇总（盘中预演） · XAlpha", 1)
    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"[预演] 看板 -> {dd_rel(OUT_HTML)}")


def dd_rel(path):
    return os.path.relpath(path, _ROOT).replace("\\", "/")


if __name__ == "__main__":
    main()
