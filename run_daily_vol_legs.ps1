# 波动资产操作规则 v1.3(A500 5 / 纳指100 10 / 标普500 10 / 科创50 2.5 / 恒生科技 2.5 / 黄金 10 = 40pp) · 每日操作 - 双击运行

# 口径: 信号 + 回测 + 记账 **全部用该市场真实指数收盘**; 黄金用场内 518880; 无口径开关
# ⚠ 跑的时间点决定「哪条腿的数据齐了」，已不会再有「写半根」的风险（2026-11-24 起）:
#    指数库/长库只写**已收盘**的 bar, 判据统一在 `data/tools/_market_clock.py`
#    (A 股 15:05 / 港股 16:05 / 美股 bar 收盘于北京次日 05:05), 逐代码按市场判:
#    - **15:05 之后**跑: A 股三腿 + 黄金是当日收盘; 美股是昨夜收盘(正常, QDII 次日成交);
#      **恒生科技仍停在上一交易日**(港股 16:00 才收盘), 日报脚注会显示它的日期落后一天。
#    - **16:05 之后**跑: 七腿全部是各自最新收盘, 推荐最完整 —— 推荐这个时间。
# 盘后运行(2026-12-22 用户要求：每日操作报告的策略与数据都用当天最新已收盘，不冻结):
# 每日操作唯一执行口径 = `strategies\vol_legs\research\specified_strategy\`（人工指定表 `_vol_board2_picks.md` + `daily\`）:
# [1/4] scan.py --force: 刷新指数库(SH000510/SH000300/.NDX/.INX/SH000688/HKHSTECH/518880)
#       与黄金长库，输出 v0「下一交易日该下单的那一笔」报告。
# [2/4] research\specified_strategy\daily\_board2_positions.py: 按人工指定表只算这些策略的今日仓位与指标
#       -> strategies\vol_legs\research\specified_strategy\_vol_board2_positions.json + picks.md 自动区，
#          并同步纯展示副本到 data\digest\board2\（_vol_board2_positions.json + _vol_board2_picks.md，看板只读这里）。
#       (2026-12-22 起不再每日重跑 _leg_rank_v2.py 全量开/关层对比；需要重算对比报告时手动跑)
# [3/4] research\specified_strategy\daily\_daily_ops.py: 生成整个 vol_legs 大策略的每日操作报告
#       -> strategies\vol_legs\research\specified_strategy\daily\_daily_ops.md。
# [3.5/4] research\specified_strategy\daily\_plot_curves.py: 按人工指定表画七腿对比图 + 整体总览图
#       -> strategies\vol_legs\research\specified_strategy\charts\_curves_{leg}.png + _curves_grid.png
#       （总览图由 daily_digest.py 嵌入板块2 卡片下方，每日随本脚本重画）。
# [4/4] _board1_positions.py: 板块1 六条波动腿跟随板块2 主策略，同步刷新总策略卡目录
# `research/leg_rank/` 与 `research/strategy_compare/` 已按用户要求删除。
# 不再每日跑(2026-12-16 起原 v14~v20 七个单标的策略目录已删除，看板不再读各基础引擎
# daily 产物与七张单腿图；需要时手跑各策略自己的 daily/research 脚本):
#   python strategies\vol_legs\v4_erp_band\daily\_daily_scan.py
#   python strategies\vol_legs\v2_boll_breakout\research\_plot_leg.py --leg a500 --leg hs300 --leg kc50
# 参数权威源 strategies/vol_legs/rule.py::CFG 与 v3_macd_boll/macd_boll.py; 口径说明 strategies/vol_legs/README.md
# Usage: powershell -ExecutionPolicy Bypass -File run_daily_vol_legs.ps1
#        已有存量持仓时校准起点: ... -File run_daily_vol_legs.ps1 --hold a500=2.5,hs300=2.5,ndx=10,spx=10,kc50=2.5,hkt=2.5,gold=10
#        口径固定: 六腿真实指数 + 黄金场内 518880, 不再有切换开关
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
# 输出用 UTF-8, 否则中文经 subprocess 捕获会乱码
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "[1/4] Recomputing 7-leg actions on real index closes (A500 2.5 / HS300 2.5 / NDX 10 / SPX 10 / STAR50 2.5 / HSTECH 2.5 / Gold 518880 10)..."
python -W ignore strategies\vol_legs\scan.py --force @args
if ($LASTEXITCODE -ne 0) { throw "vol_legs scan failed" }

Write-Host "[2/4] 板块2 人工指定策略仓位目录 (strategies\vol_legs\research\specified_strategy\_vol_board2_positions.json)..."
python -W ignore strategies\vol_legs\research\specified_strategy\daily\_board2_positions.py
if ($LASTEXITCODE -ne 0) { throw "board2 positions failed" }

Write-Host "[3/4] vol_legs 每日操作报告 (strategies\vol_legs\research\specified_strategy\daily\_daily_ops.md)..."
python -W ignore strategies\vol_legs\research\specified_strategy\daily\_daily_ops.py
if ($LASTEXITCODE -ne 0) { throw "vol_legs daily ops failed" }

Write-Host "[3.5/4] 板块2 指定策略对比图 (charts\_curves_{leg}.png + _curves_grid.png)..."
python -W ignore strategies\vol_legs\research\specified_strategy\daily\_plot_curves.py
if ($LASTEXITCODE -ne 0) { throw "specified curves failed" }

Write-Host "[4/4] 板块1 总策略卡仓位目录 (data\digest\board1\_core_board1_positions.json)..."
python -W ignore strategies\permanent\research\_board1_positions.py
if ($LASTEXITCODE -ne 0) { throw "board1 positions failed" }

Write-Host ""
Write-Host "Done."
Write-Host "  Report  : strategies\vol_legs\daily\_vol_legs_report.md"
Write-Host "  Snapshot: strategies\vol_legs\daily\_vol_legs_signal.json"
Write-Host "  Universe: strategies\vol_legs\daily\_universe_vol_legs_active.md"
Write-Host "  FullCmp : 未在每日流程重跑（需要时手跑 python strategies\vol_legs\research\leg_rank_v2\_leg_rank_v2.py [--off]）"
Write-Host "  Board2  : strategies\vol_legs\research\specified_strategy\_vol_board2_positions.json (+ picks.md)"
Write-Host "  Board2Display: data\digest\board2\_vol_board2_positions.json (+ picks.md, 纯展示副本)"
Write-Host "  DailyOps: strategies\vol_legs\research\specified_strategy\daily\_daily_ops.md (唯一执行口径目录: research\specified_strategy\)"
Write-Host "  Board1  : data\digest\board1\_core_board1_positions.json (+ picks.md)"
Write-Host "  Digest  : run_daily_all.ps1 末尾会跑 python pipeline\daily_digest.py, 汇总到 data\digest\_daily_digest.html"
Write-Host "  Note    : signal on real index closes; six index legs execute via OTC A-class funds, gold"
Write-Host "            via on-exchange 518880. Place the OTC order BEFORE 15:00 next trading day;"
Write-Host "            QDII NAV prints T+1~T+2 -- do not cancel inside the window."
Write-Host "  Note    : index cache = data\market\_global_index_klines.json / _cn_index_klines.json /"
Write-Host "            _us_index_klines.json + data\market\_long_klines.json (gold 518880)."
Write-Host "            No bridging funds, no second price caliber."

# 单独跑本脚本时, 顺手把各变种产物汇总进看板; 若由 run_daily_all.ps1 批量调用则跳过(它末尾统一 digest)。
if (-not $env:XA_DAILY_BATCH) {
    Write-Host ""
    Write-Host "[digest] 汇总每日操作 -> data\digest\_daily_digest.html"
    python -W ignore (Join-Path $PSScriptRoot "pipeline\daily_digest.py")
    if ($LASTEXITCODE -ne 0) { Write-Warning "汇总失败: 各变种产物已生成, 但看板未更新" }
}
