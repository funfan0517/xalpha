# 技术指标(大策略家族)每日操作 - 双击运行
# 盘后运行: 口径自检 -> v20 波动层每日仓位 -> rule_full 策略判定+指数快照刷新(最新已收盘) -> rule_full 每日操作(最优策略前五) -> 板块5 仓位目录生成
# 2026-12-21 用户改版: 板块5 保留 V20 波动层 + 最优策略仓位前五, 其余策略(V2/V3/V6/V7/V11/V17/V22)移出看板与每日调度;
#   旧研究目录 research/daily_top5/ 已删除, 改为喂入 research/rule_full/daily/_daily_ops.md 的最优策略前五及仓位;
#   v20 波动层按仓位降序、前五重点标注(见 data/digest/board5/_tech_board5_picks.md)。
# 只跑看板板块5 要的产物(2026-11-25 用户要求「和看板无关的策略不要执行」):
#   _panel.py 自检 · v20_vol_layer_daily.json/.md · rule_full/_rule_full.jsonl + _index_klines.json
#   · rule_full/daily/_daily_ops.md · data/digest/board5/_tech_board5_positions.json
# 其余策略的回测/研究产物保留, 需要时手动跑各目录脚本(如 v17/daily/_daily_scan.py、v22/daily/_v22_daily.py、daily/_daily_recommend.py)
# 用法: powershell -ExecutionPolicy Bypass -File run_daily_tech_indicators.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

# [0/5] 口径闸门: 停牌污染(fix#2) / volume-dates 错位 / 日期索引异常。
# 只读本地缓存、不联网, 秒级; 违规直接中断 —— 让「顺手加个 ffill」当天就响,
# 而不是三个月后回测数字对不上再倒查。
Write-Host "[0/5] 数据口径自检 (strategies\_panel.py)..."
python -W ignore strategies\_panel.py
if ($LASTEXITCODE -ne 0) { throw "面板口径自检失败, 先看上面 [ERROR] 项" }

# [1/5] V20 波动层每日仓位(家族池 31 只 ETF)
Write-Host "[1/5] 变种20 ER 自适应波动层 · 每日仓位 (第三类31只ETF, 按仓位降序/前五入板块5卡...)"
python -W ignore strategies\tech_indicators\v20_vol_layer\daily\_daily_scan.py
if ($LASTEXITCODE -ne 0) { throw "v20 daily scan failed" }

# [2/5] rule_full 策略判定 + 指数快照刷新(2026-12-22 用户要求不冻结, 每日取最新已收盘日)
Write-Host "[2/5] rule_full 策略定级 + 指数快照刷新 (最新已收盘日, 判定写 _rule_full.jsonl...)"
python -W ignore strategies\tech_indicators\research\rule_full\_rule_full.py
if ($LASTEXITCODE -ne 0) { throw "rule_full failed" }

# [3/5] rule_full 每日操作(最优策略夏普≥0.60 按总仓位降序, 前五入板块5卡)
Write-Host "[3/5] rule_full 每日操作 (最优策略夏普≥0.60 标的仓位排序, 前五入板块5卡...)"
python -W ignore strategies\tech_indicators\research\rule_full\daily\_daily_ops.py
if ($LASTEXITCODE -ne 0) { throw "rule_full daily ops failed" }

# [4/5] 板块5 仓位目录(读 V20 每日产物 + rule_full 每日操作表, 供看板 render)
Write-Host "[4/5] 生成板块5 仓位目录 (data\digest\board5\_tech_board5_positions.json)..."
python -W ignore strategies\tech_indicators\research\_board5_positions.py
if ($LASTEXITCODE -ne 0) { throw "board5 positions failed" }

Write-Host "[5/5] 完成"
Write-Host ""
Write-Host "Done. 板块5 维护表: data\digest\board5\_tech_board5_picks.md"
Write-Host "      板块5 仓位目录: data\digest\board5\_tech_board5_positions.json"
Write-Host "      V20: strategies\tech_indicators\v20_vol_layer\daily\_v20_vol_layer_daily.md"
Write-Host "      最优策略前五: strategies\tech_indicators\research\rule_full\daily\_daily_ops.md"
Write-Host "      看板: data\digest\_daily_digest.html 板块5（V20 波动层 + 最优策略仓位前五）"
Write-Host "[i] 全池 = _universe.md 第三类(31 只, 见 _pool.py)."
Write-Host "[i] V20 波动层按现仓降序标注前五 ①~⑤; 最优策略前五按总仓位降序; 机械规则, 非投资建议."
