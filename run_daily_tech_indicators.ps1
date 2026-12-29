# 技术指标(大策略家族)每日操作 - 双击运行
# 盘后运行: 口径自检 -> V20 波动层每日扫描(刷新 ETF + 真实指数两路行情) -> rule_full 策略判定+指数快照刷新(最新已收盘) -> rule_full 每日操作(最优策略前五) -> V23×V20 叠加每日操作(板块5 第 3 行★) -> V23×V20 叠加(7日锁仓)每日操作(板块5 新增行) -> 板块5 仓位目录生成
# 2026-12-29 用户要求: 板块5 去掉 V20 波动层日频/月频两行(V20 每日扫描仍保留, 只负责刷新行情与产物),
#   并把 V23×V20 叠加行重点标注(琥珀底 ★); 板块5 当时为三行 =
#   最优策略-日频-总仓位前五 + 最优策略-周频-总仓位前五★ + V23×V20 叠加-今日仓位前五★。
# 2026-12-29 用户要求: 板块5 追加一行 【v23*v20_7d_lock】叠加锁仓执行前五(读 research_7d_lock/
#   06_v23×v20_7d_lock/_v20_overlay.json, 7 日 FIFO 锁仓口径), 产物由本脚本第 [5/7] 步刷新;
#   板块5 自 2026-12-29 起四行 = 最优策略日频 + 最优策略周频★ + V23×V20 叠加★ + 【v23*v20_7d_lock】。
# 2026-12-29 用户最新要求: 取消 V23×V20 叠加-今日仓位前五★ 的重点标注, 重点标注改为
#   【v23*v20_7d_lock】叠加锁仓执行前五(琥珀底 ★; 仅看板标注变更, 本脚本步骤不变)。
# 2026-12-29 稍早用户要求: 板块5 卡片追加第 5 行 `MACD+BOLL+波动层`(展示 v23_combo/research/06_v23×v20/daily/_overlay_daily.md
#   中今日仓位前五), 产物由本脚本第 [4/6] 步刷新; 当时板块5 为五行。
# 2026-12-24 用户要求: 把 V20 每日操作重新加入板块5 卡片并重点标注(琥珀底 ★); V20 池已扩至 52 只
#   (31 只行业 ETF + 21 条真实指数, 信号用真实指数计算), 产物由本脚本第 [1/6] 步刷新。
# 2026-12-22 用户改版: 板块5 移除 V20 波动层 -> 2026-12-24 已恢复 -> 2026-12-29 再次撤出看板行
#   （产物/行情刷新保留）; V2/V3/V6/V7/V11/V17/V22 与旧研究目录 research/daily_top5/ 仍移出看板与每日调度。
# 只跑看板板块5 要的产物(2026-11-25 用户要求「和看板无关的策略不要执行」):
#   _panel.py 自检 · v20_vol_layer/daily/_v20_vol_layer_daily.{md,json}(行情刷新; 产物不再上卡)
#   · rule_full/_rule_full.jsonl + _index_klines.json · rule_full/daily/_daily_ops.md
#   · v23_combo/research/06_v23×v20/daily/_overlay_daily.{md,json} + _overlay_bt.jsonl
#   · v23_combo/research_7d_lock/06_v23×v20_7d_lock/_v20_overlay.{md,json} + _v20_overlay_bt.jsonl
#   · data/digest/board5/_tech_board5_positions.json
# 用法: powershell -ExecutionPolicy Bypass -File run_daily_tech_indicators.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8

# [0/7] 口径闸门: 停牌污染(fix#2) / volume-dates 错位 / 日期索引异常。
# 只读本地缓存、不联网, 秒级; 违规直接中断 —— 让「顺手加个 ffill」当天就响,
# 而不是三个月后回测数字对不上再倒查。
Write-Host "[0/7] 数据口径自检 (strategies\_panel.py)..."
python -W ignore strategies\_panel.py
if ($LASTEXITCODE -ne 0) { throw "面板口径自检失败, 先看上面 [ERROR] 项" }

# [1/7] V20 波动层每日扫描(刷新 ETF 前复权 + 21 条真实指数两路行情; 产物不再上板块5 卡片)
Write-Host "[1/7] V20 波动层每日扫描 (52 只 = 31 ETF + 21 真实指数, 刷新两路行情...)"
python -W ignore strategies\tech_indicators\v20_vol_layer\daily\_daily_scan.py
if ($LASTEXITCODE -ne 0) { throw "v20 daily scan failed" }

# [2/7] rule_full 策略判定 + 指数快照刷新(2026-12-22 用户要求不冻结, 每日取最新已收盘日)
Write-Host "[2/7] rule_full 策略定级 + 指数快照刷新 (最新已收盘日, 判定写 _rule_full.jsonl...)"
python -W ignore strategies\tech_indicators\research\rule_full\_rule_full.py
if ($LASTEXITCODE -ne 0) { throw "rule_full failed" }

# [3/7] rule_full 每日操作(最优策略夏普≥0.60, 含今日/波动层/总仓位三个展示章节)
Write-Host "[3/7] rule_full 每日操作 (最优策略夏普≥0.60 标的仓位排序, 前五入板块5卡...)"
python -W ignore strategies\tech_indicators\research\rule_full\daily\_daily_ops.py
if ($LASTEXITCODE -ne 0) { throw "rule_full daily ops failed" }

# [4/7] V23×V20 叠加每日操作(板块5 第 3 行★ 的数据源; 读 _overlay_daily.json 今日仓位前五)
Write-Host "[4/7] V23×V20 叠加每日操作 (MACD+BOLL[pow2] × V20 全局 20%/10% 缩放...)"
python -W ignore strategies\tech_indicators\v23_combo\research\06_v23×v20\daily\_overlay_daily.py
if ($LASTEXITCODE -ne 0) { throw "v23 overlay daily failed" }

# [5/7] V23×V20 叠加(7日锁仓口径)每日操作(板块5 新增行【v23*v20_7d_lock】的数据源;
#       读 _v20_overlay.json 的【叠加锁仓执行仓位】前五)
Write-Host "[5/7] V23×V20 叠加(7日锁仓)每日操作 (7日FIFO锁仓 + 7日内卖出1.5%, 按叠加锁仓执行仓位降序...)"
python -W ignore strategies\tech_indicators\v23_combo\research_7d_lock\06_v23×v20_7d_lock\_v20_overlay.py
if ($LASTEXITCODE -ne 0) { throw "v23 v20 7d_lock overlay failed" }

# [6/7] 板块5 仓位目录(读 rule_full 每日操作表 + V23 叠加产物, 供看板 render)
Write-Host "[6/7] 生成板块5 仓位目录 (data\digest\board5\_tech_board5_positions.json)..."
python -W ignore strategies\tech_indicators\research\_board5_positions.py
if ($LASTEXITCODE -ne 0) { throw "board5 positions failed" }

Write-Host "[7/7] 完成"
Write-Host ""
Write-Host "Done. 板块5 维护表: data\digest\board5\_tech_board5_picks.md"
Write-Host "      板块5 仓位目录: data\digest\board5\_tech_board5_positions.json"
Write-Host "      V20 每日操作: strategies\tech_indicators\v20_vol_layer\daily\_v20_vol_layer_daily.md"
Write-Host "      V23×V20 叠加每日操作: strategies\tech_indicators\v23_combo\research\06_v23×v20\daily\_overlay_daily.md"
Write-Host "      V23×V20 叠加(7日锁仓)每日操作: strategies\tech_indicators\v23_combo\research_7d_lock\06_v23×v20_7d_lock\_v20_overlay.md"
Write-Host "      最优策略每日操作: strategies\tech_indicators\research\rule_full\daily\_daily_ops.md"
Write-Host "      看板: data\digest\_daily_digest.html 板块5（最优策略日频/周频★ + V23×V20 叠加 + 【v23*v20_7d_lock】重点，四行）"
Write-Host "[i] V20 全池 = 31 只行业 ETF + 21 条真实指数 = 52 只（产物仅作行情刷新与备查, 不再上卡）."
Write-Host "[i] 板块5 中【v23*v20_7d_lock】叠加锁仓执行前五行为重点标注(琥珀底 ★); 机械规则, 非投资建议."
