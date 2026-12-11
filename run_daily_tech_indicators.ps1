# 技术指标(大策略家族)每日操作 - 双击运行
# 盘后运行: 口径自检 -> v9/v10 各自扫描(scan_out.jsonl) -> v22 每日操作(★年化差)
#           -> 固定 6 策略 MACD/V3/V6/V7/V9/V10 汇总表 -> 变种 v17 八态趋势每日仓位
# 只跑看板板块5 要的产物（2026-11-25 用户要求「和看板无关的策略不要执行」）:
#   _panel.py 自检 · v9/v10 的 scan_out.jsonl · v22 的 _v22_daily.json/.md ·
#   _daily_recommend.md · v17_octo_daily.json
# v9/v10 的 md/html/png 报告（_scan_report.py）看板不读，不再每日跑；需要时手动:
#   python strategies\tech_indicators\v9_right_side\_scan_report.py
#   python strategies\tech_indicators\v10_lights\_scan_report.py
# 用法: powershell -ExecutionPolicy Bypass -File run_daily_tech_indicators.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"

# [0] 口径闸门: 停牌污染(fix#2) / volume-dates 错位 / 日期索引异常。
# 只读本地缓存、不联网, 秒级; 违规直接中断 —— 让「顺手加个 ffill」当天就响,
# 而不是三个月后回测数字对不上再倒查。
Write-Host "[0/6] 数据口径自检 (strategies\_panel.py)..."
python -W ignore strategies\_panel.py
if ($LASTEXITCODE -ne 0) { throw "面板口径自检失败, 先看上面 [ERROR] 项" }

# v9/v10 的 scan.py 各自写 scan_out.jsonl，_daily_recommend.py 只读这两份 jsonl。
Write-Host "[1/6] 变种9 右侧买入 · 全池扫描 (五票确认)..."
python -W ignore strategies\tech_indicators\v9_right_side\scan.py
if ($LASTEXITCODE -ne 0) { throw "v9 scan failed" }

Write-Host "[2/6] 变种10 亮灯 · 全池扫描 (门槛+灯评分)..."
python -W ignore strategies\tech_indicators\v10_lights\scan.py
if ($LASTEXITCODE -ne 0) { throw "v10 scan failed" }

# v22 行业主题 ETF：逐只动作（买/卖/持/空）+ ★ 年化差为正。放 v10 之后，行情已刷新。
Write-Host "[3/6] 变种22 行业主题ETF · 每日操作 (BOLL20/2+RSI20 超跌, 标记★跑赢躺平)..."
python -W ignore strategies\tech_indicators\v22_boll_rsi_reversion\daily\_v22_daily.py
if ($LASTEXITCODE -ne 0) { throw "v22 daily failed" }

Write-Host "[4/6] 生成技术指标每日操作建议 (MACD / V3 / V6 / V7 / V9 / V10)..."
python -W ignore strategies\tech_indicators\daily\_daily_recommend.py
if ($LASTEXITCODE -ne 0) { throw "tech_indicators daily failed" }

Write-Host "[5/6] 变种17 八态趋势 · 每日仓位 (家族池 ETF, 联网增量刷新约 1min)..."
python -W ignore strategies\tech_indicators\v17_octo_trend\daily\_daily_scan.py
if ($LASTEXITCODE -ne 0) { throw "v17 daily scan failed" }

Write-Host "[6/6] 完成"
Write-Host ""
Write-Host "Done. 报告: strategies\tech_indicators\daily\_daily_recommend.md"
Write-Host "      V22: strategies\tech_indicators\v22_boll_rsi_reversion\daily\_v22_daily.md"
Write-Host "      V17: strategies\tech_indicators\v17_octo_trend\daily\_v17_octo_daily.md"
Write-Host "      看板: data\_daily_digest.html 板块5（v9/v10 的 dashboard html 需手动跑 _scan_report.py）"
Write-Host "[i] 固定 6 策略各跑一遍, 全池 = _universe.md 第三类(31 只, 见 _pool.py)不做 A/B 分级; 信号用收盘(盘后), 执行用 T+1 收盘."
Write-Host "[i] v9/v10 是状态机型变种, 由各自 scan.py 先落盘, 汇总脚本只读产物."
Write-Host "[i] v22 = 第三类 31 只行业主题 ETF, 逐只动作 + ★(年化差>0, 策略跑赢躺平)."
Write-Host "[i] 机械规则, 非投资建议."
