@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

REM 杏林大健康 AI 问答系统 —— Web 服务（FastAPI + 单文件前端）
REM   界面     http://127.0.0.1:8000/
REM   接口文档 http://127.0.0.1:8000/docs
REM   依赖探活 http://127.0.0.1:8000/health

if not exist ".venv\Scripts\python.exe" (
    echo [错误] 未找到 .venv\Scripts\python.exe。
    echo        请先在本目录创建虚拟环境并执行：pip install -r requirements.txt
    pause
    exit /b 1
)

echo [1/3] 检查依赖端口（Neo4j 7687 / Milvus 19530 / Redis 6379）...
powershell -NoProfile -Command "foreach($p in 7687,19530,6379){ $ok = Test-NetConnection 127.0.0.1 -Port $p -InformationLevel Quiet -WarningAction SilentlyContinue; if($ok){ Write-Host ('      ' + $p + '  OK') } else { Write-Host ('      ' + $p + '  未启动（对应功能会降级）') } }"

echo [2/3] 检查 8000 端口...
powershell -NoProfile -Command "if (Test-NetConnection 127.0.0.1 -Port 8000 -InformationLevel Quiet -WarningAction SilentlyContinue) { exit 0 } else { exit 1 }"
if not errorlevel 1 (
    echo       已有服务在 8000 端口运行，直接打开浏览器。
    powershell -NoProfile -Command "Start-Process 'http://127.0.0.1:8000/'"
    exit /b 0
)

if "%DEEPSEEK_API_KEY%"=="" if "%LLM_API_KEY%"=="" (
    echo [提示] 未检测到 DEEPSEEK_API_KEY / LLM_API_KEY：
    echo        问答会退化为模板回答（事实仍然来自图谱/文献，但没有自然语言润色）。
)

echo [3/3] 启动 Web 服务 ...
echo       地址：http://127.0.0.1:8000/   （Ctrl+C 停止）
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 6; Start-Process 'http://127.0.0.1:8000/'"
".venv\Scripts\python.exe" -X utf8 -m xinglin.interfaces.web --mode hybrid --host 127.0.0.1 --port 8000
echo.
echo [服务已退出] 若上方有报错，请截图反馈。
pause