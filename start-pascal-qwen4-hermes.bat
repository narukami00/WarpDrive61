@echo off
setlocal EnableDelayedExpansion

set "REL=huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF"
set "BODY=%USERPROFILE%\.lmstudio\models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
if not exist "%BODY%" set "BODY=F:\AI Models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
set "TABLE=%USERPROFILE%\.lmstudio\models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"
if not exist "%TABLE%" set "TABLE=F:\AI Models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"

set "PORT=8787"
set "OPEN_BROWSER=0"
set "EXTRA_ARGS="

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--browser" (
  set "OPEN_BROWSER=1"
  shift
  goto :parse_args
)
if /I "%~1"=="--no-browser" (
  set "OPEN_BROWSER=0"
  shift
  goto :parse_args
)
if /I "%~1"=="--port" (
  if "%~2"=="" (
    echo [warp61] ERROR: --port requires a value.
    exit /b 2
  )
  set "PORT=%~2"
  set "EXTRA_ARGS=!EXTRA_ARGS! --port %~2"
  shift
  shift
  goto :parse_args
)
set "EXTRA_ARGS=!EXTRA_ARGS! %1"
shift
goto :parse_args

:args_done
set "SERVER_FLAGS="
if "%OPEN_BROWSER%"=="0" set "SERVER_FLAGS=--no-browser"

echo ========================================================================
echo  WarpDrive61 Qwen4 + Hermes (warp61) Launcher
echo ========================================================================

call :probe_health
if not errorlevel 1 (
  echo [warp61] Qwen4 server already responding on http://127.0.0.1:%PORT%/health
  goto :ensure_bridge
)

if not exist "%~dp0moe\target\release\warp-qwen4.exe" (
  echo [warp61] Building warp-qwen4.exe ...
  call "%~dp0moe\build.bat" qwen4
  if errorlevel 1 (
    echo [warp61] ERROR: build failed.
    pause
    exit /b 1
  )
)

echo [warp61] Starting Qwen4 server on 127.0.0.1:%PORT% ...
start "WarpDrive61 Qwen4 Server" cmd /k python -u "%~dp0moe\server.py" --model "%BODY%" --qwen4 "%TABLE%" %SERVER_FLAGS% %EXTRA_ARGS%

echo [warp61] Waiting for http://127.0.0.1:%PORT%/health ...
set /a WAIT_COUNT=0
:wait_health
call :probe_health
if not errorlevel 1 (
  echo [warp61] Qwen4 server is ready.
  goto :ensure_bridge
)
set /a WAIT_COUNT+=1
if %WAIT_COUNT% GEQ 90 (
  echo [warp61] WARNING: server did not answer /health within 180s; check the server window.
  goto :ensure_bridge
)
timeout /t 2 /nobreak >nul
goto :wait_health

:ensure_bridge
echo [warp61] Ensuring WSL2 loopback bridge on port %PORT% ...
set "WSL_SCRIPT=/mnt/f/__Projects/_Research/Warp Drive 61/moe/start-warp61-bridge.sh"
where wsl >nul 2>&1
if errorlevel 1 (
  echo [warp61] WARNING: wsl.exe not found on PATH; skipped WSL2 bridge startup.
  goto :summary
)

wsl -e bash -lc "WARP61_PORT=%PORT% WARP61_TARGET_PORT=%PORT% bash '%WSL_SCRIPT%' start"
if errorlevel 1 (
  echo [warp61] WARNING: WSL2 bridge failed to start. Check: wsl -e bash -lc "bash '%WSL_SCRIPT%' logs"
) else (
  wsl -e bash -lc "WARP61_PORT=%PORT% WARP61_TARGET_PORT=%PORT% bash '%WSL_SCRIPT%' check" >nul 2>&1
  if errorlevel 1 (
    echo [warp61] WARNING: bridge started, but /health probe via bridge failed (server may still be loading).
  ) else (
    echo [warp61] WSL2 bridge health check passed.
  )
)

:summary
echo.
echo ========================================================================
echo  Ready URLs and Commands
echo ========================================================================
echo  Web / Health  : http://127.0.0.1:%PORT%/health
echo  OpenAI API    : http://127.0.0.1:%PORT%/v1
echo  WSL2 Bridge   : 127.0.0.1:%PORT% -^> Windows 127.0.0.1:%PORT%
echo  Hermes CLI    : wsl -e bash -lc "hermes -p warp61 chat"
echo  Inside WSL2   : hermes -p warp61 chat
echo  Bridge Status : wsl -e bash -lc "bash '%WSL_SCRIPT%' status"
echo ========================================================================
echo.
endlocal
exit /b 0

:probe_health
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing -TimeoutSec 2 'http://127.0.0.1:%PORT%/health'; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
exit /b %errorlevel%
