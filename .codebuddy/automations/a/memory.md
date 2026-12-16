# 四灯A类每日信号 · 执行记忆

## 2026-12-14（首次执行，失败）
- 按指令运行 `powershell -ExecutionPolicy Bypass -File run_daily_4d.ps1`，报「-File 形式参数的实际参数 run_daily_4d.ps1 不存在」；`4d/_inner_report.md` 也不存在（Bash + PowerShell Test-Path 双重确认）。
- 原因：脚本与产物已随仓库重构移除。`2a461cd`（2026-09-08）把 `4d/` 迁到 `strategies/four_lights/`，`5152b78`（2026-09-11）删除 `run_daily_4d.ps1` 与 `_inner_*` 系列，改为 `run_daily_lights.ps1` / `lights` 参数化策略；当前树中 `strategies/four_lights/` 整个目录已不存在。全 G 盘 maxdepth 7 未找到 `run_daily_4d.ps1` 或 `_inner_report.md`。
- 任务口径（四灯 趋势/主力/持续力/热度 亮2/偏多1/灭0、A类 6 只 588000/515230/562500/516160/513180/512200）对应历史 `4d/_inner_report.md`，git 历史可见；当前无等价生成器，故未产出任何信号，也未重试（非网络失败）。
- 遵守「不要修改任何文件」：未创建/修改任何仓库文件，仅写本自动化记忆文件。
- 待用户决策：恢复历史脚本与生成器（会改动仓库），或把自动化指向现行 `lights` 策略/新路径，或停用该自动化。
