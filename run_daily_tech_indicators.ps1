# 技术指标(大策略家族)每日操作 - 双击运行
# 盘后运行: 口径自检 -> v22 每日操作(★年化差) -> v17 八态趋势每日仓位 -> v20 波动层每日仓位 -> 7 策略每日操作汇总
# 2026-12-11 用户改版: 每日汇总 = V2/V3/V6/V7/V11/V17/V22,
#   每个策略只列「有效标的 ★」(全历史策略年化 > 买入持有年化)。v9/v10/v4/v5/v13/v15 不再进每日表, 已从调度移除。
# 2026-12-16 用户要求: v20 波动层按仓位降序、前五重点标注, 并把前五(连带仓位)挂进板块5 技术指标卡片;
#   故把 v20 每日扫描并入本 runner(产物 daily/_v20_vol_layer_daily.json 供 daily_digest 读取)。
# 只跑看板板块5 要的产物（2026-11-25 用户要求「和看板无关的策略不要执行」）:
#   _panel.py 自检 · v22 的 _v22_daily.json/.md · v17_octo_daily.json/.md · v20_vol_layer_daily.json/.md · _daily_recommend.md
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
Write-Host "[0/5] 数据口径自检 (strategies\_panel.py)..."
python -W ignore strategies\_panel.py
if ($LASTEXITCODE -ne 0) { throw "面板口径自检失败, 先看上面 [ERROR] 项" }

# v22 / v17 是状态机型, 汇总脚本只读它们的产物, 必须先落盘。
Write-Host "[1/5] 变种22 行业主题ETF · 每日操作 (BOLL20/2+RSI20 超跌, 标记★跑赢躺平)..."
python -W ignore strategies\tech_indicators\v22_boll_rsi_reversion\daily\_v22_daily.py
if ($LASTEXITCODE -ne 0) { throw "v22 daily failed" }

Write-Host "[2/5] 变种17 八态趋势 · 每日仓位 (家族池 ETF, 联网增量刷新约 1min)..."
python -W ignore strategies\tech_indicators\v17_octo_trend\daily\_daily_scan.py
if ($LASTEXITCODE -ne 0) { throw "v17 daily scan failed" }

Write-Host "[3/5] 变种20 ER 自适应波动层 · 每日仓位 (第三类31只ETF, 按仓位降序/前五入板块5卡...)"
python -W ignore strategies\tech_indicators\v20_vol_layer\daily\_daily_scan.py
if ($LASTEXITCODE -ne 0) { throw "v20 daily scan failed" }

Write-Host "[4/5] 生成 7 策略每日操作汇总 (只列各策略的 ★ 有效标的)..."
python -W ignore strategies\tech_indicators\daily\_daily_recommend.py
if ($LASTEXITCODE -ne 0) { throw "tech_indicators daily failed" }

Write-Host "[5/5] 完成"
Write-Host ""
Write-Host "Done. 汇总: strategies\tech_indicators\daily\_daily_recommend.md"
Write-Host "      逐策略: strategies\tech_indicators\v2_macd_kdj/daily, v3_macd_boll/daily, v6_score_wf/daily, v7_style_route/daily, v11_ma/daily"
Write-Host "      V22: strategies\tech_indicators\v22_boll_rsi_reversion\daily\_v22_daily.md"
Write-Host "      V17: strategies\tech_indicators\v17_octo_trend\daily\_v17_octo_daily.md"
Write-Host "      V20: strategies\tech_indicators\v20_vol_layer\daily\_v20_vol_layer_daily.md"
Write-Host "      看板: data\digest\_daily_digest.html 板块5（v9/v10 的 dashboard html 需手动跑 _scan_report.py）"
Write-Host "[i] 7 策略: V2/V3/V6/V7/V11/V17/V22; 全池 = _universe.md 第三类(31 只, 见 _pool.py)."
Write-Host "[i] ★ = 该策略在该标的上全历史年化跑赢买入持有（附 Δpp）, 只是历史优势, 不是今日买卖信号."
Write-Host "[i] V17/V22 是状态机型, 由各自 scan/daily 先落盘, 汇总脚本只读产物; 盘中不重算."
Write-Host "[i] V20 波动层前五随板块5 卡片展示(不单出卡), 按现仓降序标注; 机械规则, 非投资建议."
