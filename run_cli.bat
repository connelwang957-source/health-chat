@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

REM 杏林大健康 AI 问答系统 —— 命令行入口
REM   run_cli.bat                        交互式（默认 hybrid：自动选路）
REM   run_cli.bat -q "感冒有什么症状？"    单次提问
REM   run_cli.bat --mode agent            指定形态（agent 是 ReAct，需要 LLM Key）
REM   run_cli.bat --mode rag --cache      组合使用

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到 .venv\Scripts\python.exe。
    echo        请先在本目录创建虚拟环境并执行：pip install -r requirements.txt
    pause
    exit /b 1
)

powershell -NoProfile -Command "$ok = Test-NetConnection 127.0.0.1 -Port 7687 -InformationLevel Quiet -WarningAction SilentlyContinue; if(-not $ok){ Write-Host '[提示] 7687 端口没有 Neo4j，图谱相关回答会降级。' }"

if "%DEEPSEEK_API_KEY%"=="" if "%LLM_API_KEY%"=="" (
    echo [提示] 未检测到 DEEPSEEK_API_KEY / LLM_API_KEY，将使用模板回答。
)

".venv\Scripts\python.exe" -X utf8 main.py %*
echo.
pause