# 技术指标(大策略家族)每日操作 - 双击运行
# 盘后运行: 口径自检 -> v22 每日操作(★年化差) -> v17 八态趋势每日仓位 -> 11 策略每日操作汇总
# 2026-12-11 用户改版: 每日汇总 = V2/V3/V4/V5/V6/V7/V11/V13/V15/V17/V22,
#   每个策略只列「有效标的 ★」(全历史策略年化 > 买入持有年化)。v9/v10 不再进每日表, 已从调度移除。
# 只跑看板板块5 要的产物（2026-11-25 用户要求「和看板无关的策略不要执行」）:
#   _panel.py 自检 · v22 的 _v22_daily.json/.md · v17_octo_daily.json/.md · _daily_recommend.md
# 想补 v9/v10 的扫描/报告（看板不读）, 手动跑:
#   python strategies\tech_indicators\v9_right_side\scan.py
#   python strategies\tech_indicators\v10_lights\scan.py
# 用法: powershell -ExecutionPolicy Bypass -File run_daily_tech_indicators.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"

# [0] 口径闸门: 停牌污染(fix#2) / volume-dates 错位 / 日期索引异常。
# 只读本地缓存、不联网, 秒级; 违规直接中断 —— 让「顺手加个 ffill」当天就响,
# 而不是三个月后回测数字对不上再倒查。
Write-Host "[0/4] 数据口径自检 (strategies\_panel.py)..."
python -W ignore strategies\_panel.py
if ($LASTEXITCODE -ne 0) { throw "面板口径自检失败, 先看上面 [ERROR] 项" }

# v22 / v17 是状态机型, 汇总脚本只读它们的产物, 必须先落盘。
Write-Host "[1/4] 变种22 行业主题ETF · 每日操作 (BOLL20/2+RSI20 超跌, 标记★跑赢躺平)..."
python -W ignore strategies\tech_indicators\v22_boll_rsi_reversion\daily\_v22_daily.py
if ($LASTEXITCODE -ne 0) { throw "v22 daily failed" }

Write-Host "[2/4] 变种17 八态趋势 · 每日仓位 (家族池 ETF, 联网增量刷新约 1min)..."
python -W ignore strategies\tech_indicators\v17_octo_trend\daily\_daily_scan.py
if ($LASTEXITCODE -ne 0) { throw "v17 daily scan failed" }

Write-Host "[3/4] 生成 11 策略每日操作汇总 (只列各策略的 ★ 有效标的)..."
python -W ignore strategies\tech_indicators\daily\_daily_recommend.py
if ($LASTEXITCODE -ne 0) { throw "tech_indicators daily failed" }

Write-Host "[4/4] 完成"
Write-Host ""
Write-Host "Done. 汇总: strategies\tech_indicators\daily\_daily_recommend.md"
Write-Host "      逐策略: strategies\tech_indicators\v2_macd_kdj/daily, v3_macd_boll/daily, v4_boll_kdj_macd/daily, v5_regime_switch/daily, v6_score_wf/daily, v7_style_route/daily, v11_ma/daily, v13_macd/daily, v15_boll/daily"
Write-Host "      V22: strategies\tech_indicators\v22_boll_rsi_reversion\daily\_v22_daily.md"
Write-Host "      V17: strategies\tech_indicators\v17_octo_trend\daily\_v17_octo_daily.md"
Write-Host "      看板: data\_daily_digest.html 板块5（v9/v10 的 dashboard html 需手动跑 _scan_report.py）"
Write-Host "[i] 11 策略: V2/V3/V4/V5/V6/V7/V11/V13/V15/V17/V22; 全池 = _universe.md 第三类(31 只, 见 _pool.py)."
Write-Host "[i] ★ = 该策略在该标的上全历史年化跑赢买入持有（附 Δpp）, 只是历史优势, 不是今日买卖信号."
Write-Host "[i] V17/V22 是状态机型, 由各自 scan/daily 先落盘, 汇总脚本只读产物; 盘中不重算."
Write-Host "[i] 机械规则, 非投资建议."
