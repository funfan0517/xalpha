# 红利基金每日操作(V4 · RSI14 择时 + V14 · 逐标的最优策略仓位 + V15 · 双因子温度分位闸) - 双击运行
# V4 标的池: 全池 10 只(2026-11-20 起, strategies/dividend/pool.py::TIMING_POOL_ALL)
#  注意 「池 10 只」不等于「持 10 只」: 每期只持 RSI 最低 2 只, 其余权重 0
#  规则: 板块 RSI14 均值 >=70 清仓 / >=50 减半 / 其余满仓; 横截面取 RSI 最低 2 只等权
#  输出: 今日该持什么(当前生效信号) + 预览 + 下一个决策点 + 逐只最优策略(RSI择时/买入持有)
# V14 (2026-12-26 用户要求替换板块4 原 V9 卡片): 7 类红利标的按第 6 步「收益 + 三段稳定性」
#   综合分选出的稳健最适配策略决定每日操作仓位; 静态缓存快照, 不联网/不刷新缓存
# V15 (2026-12-28 用户要求在板块4 新开卡片): 7 类红利标的 Q=sqrt(T_amt_chg*T_dd) 分位闸
#   + 横截面选最冷 1 只(组合层单标的集中持仓); 静态缓存快照, 不联网/不刷新缓存
# 2026-11-25 用户要求「和看板无关的策略不要执行」: 只跑看板要读的三份 json ——
#   V4 daily.py（内部已调 fit 并写 _v4_fit.json）、V14 daily.py 与 V15 signal.py；随后生成板块4 仓位目录。
# 逐标的图 / dashboard HTML / 独立 fit.py 都不进看板，不再每日跑；需要时手动:
#   python strategies\dividend\v4_rsi\chart.py
#   python strategies\dividend\v4_rsi\dashboard.py
#   python strategies\dividend\v9_temp5\charts.py --refresh
#   python strategies\dividend\v9_temp5\dashboard.py
#   python strategies\dividend\v4_rsi\fit.py
# Usage: powershell -ExecutionPolicy Bypass -File run_daily_dividend.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

# python 的 logger.warning 走 stderr; PS 5.1 在 $ErrorActionPreference="Stop" 下会把 native
# 命令的 stderr 当成 terminating error 直接中断脚本(2026-11-09 「561060 赎回费信息异常」这条
# warning 就让整个红利流程在第一行停住, 实际 python 退出码 0)。这里先把 stderr 合进输出流
# 再打印, $LASTEXITCODE 仍是 python 真实退出码。
function Invoke-Py {
    param([Parameter(ValueFromRemainingArguments = $true)][string[]]$PyArgs)
    # 函数内赋值 = 局部作用域, 不影响脚本级 Stop; 但只靠 2>&1 在 PS 5.1 下仍会抛
    # NativeCommandError, 必须把 ErrorActionPreference 降成 Continue 才真正压得住。
    $ErrorActionPreference = "Continue"
    & python -W ignore @PyArgs 2>&1 | ForEach-Object { Write-Host "$_" }
    return $LASTEXITCODE
}

Write-Host "[1/4] V4 RSI14 timing signal (10-fund dividend pool, hold only top-2)..."
$rc = Invoke-Py strategies\dividend\v4_rsi\daily.py --refresh
if ($rc -ne 0) { throw "dividend v4 signal failed (exit $rc)" }

Write-Host ""
Write-Host "[2/4] V14 per-target position from stability-selected best strategy (7 dividend indexes, static cache snapshot)..."
$rc = Invoke-Py strategies\dividend\v14_combo\daily.py
if ($rc -ne 0) { throw "dividend v14 daily failed (exit $rc)" }

Write-Host ""
Write-Host "[3/4] V15 dual-factor temperature gate + coldest single target (7 dividend indexes, static cache snapshot)..."
$rc = Invoke-Py strategies\dividend\v15_amt_dd_xs1\signal.py
if ($rc -ne 0) { throw "dividend v15 signal failed (exit $rc)" }

Write-Host ""
Write-Host "[4/4] 生成板块4 仓位目录 (data\digest\board4\_div_board4_positions.json)..."
$rc = Invoke-Py strategies\dividend\research\_board4_positions.py
if ($rc -ne 0) { throw "board4 positions failed (exit $rc)" }

Write-Host ""
Write-Host "Done."
Write-Host "  V4 signal: strategies\dividend\v4_rsi\daily\_v4_signal.md ; JSON: strategies\dividend\v4_rsi\daily\_v4_signal.json"
Write-Host "  V4 fit:    strategies\dividend\v4_rsi\daily\_v4_fit.json （daily.py 内已写）"
Write-Host "  V14 signal: strategies\dividend\v14_combo\daily\_v14_daily_signal.md ; JSON: strategies\dividend\v14_combo\daily\_v14_daily_signal.json"
Write-Host "  V15 signal: strategies\dividend\v15_amt_dd_xs1\daily\_v15_signal.md ; JSON: strategies\dividend\v15_amt_dd_xs1\daily\_v15_signal.json"
Write-Host "  板块4     : data\digest\board4\_div_board4_picks.md + _div_board4_positions.json"
Write-Host "[i] V4 is a MONTH-END timing strategy: confirmed at month-end close, trade next open; intra-month output is preview only."
Write-Host "[i] V14 is a STATIC CACHE SNAPSHOT (not real-time): each target's position from its stability-selected best strategy."
Write-Host "[i] V15 is a STATIC CACHE SNAPSHOT (not real-time): cross-sectional single-holding (coldest 1) with a quantile temperature gate."
Write-Host "[i] 逐标的图 / dashboard HTML / 独立 fit.py 不进看板, 手动命令见本脚本头注释."
