@echo off
setlocal EnableDelayedExpansion

set "REL=huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF"
set "BODY=%USERPROFILE%\.lmstudio\models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
if not exist "%BODY%" set "BODY=F:\AI Models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
set "TABLE=%USERPROFILE%\.lmstudio\models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"
if not exist "%TABLE%" set "TABLE=F:\AI Models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"

set "PORT=8787"
set "OPEN_BROWSER=1"
set "CHECK_GATEWAY=1"
set "NO_PAUSE=0"
set "EXTRA_ARGS="
set "EXIT_CODE=0"

:parse_args
if "%~1"=="" goto :args_done
if /I "%~1"=="--no-browser" (
  set "OPEN_BROWSER=0"
  shift
  goto :parse_args
)
if /I "%~1"=="--browser" (
  set "OPEN_BROWSER=1"
  shift
  goto :parse_args
)
if /I "%~1"=="--no-gateway" (
  set "CHECK_GATEWAY=0"
  shift
  goto :parse_args
)
if /I "%~1"=="--no-pause" (
  set "NO_PAUSE=1"
  shift
  goto :parse_args
)
if /I "%~1"=="--port" (
  if "%~2"=="" (
    echo [warp61] ERROR: --port requires a value.
    set "EXIT_CODE=2"
    goto :finish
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
set "WSL_BRIDGE_SCRIPT=/mnt/f/__Projects/_Research/Warp Drive 61/moe/start-warp61-bridge.sh"
set "WSL_GATEWAY_SCRIPT=/mnt/f/__Projects/_Research/Warp Drive 61/moe/start-warp61-gateway.sh"
set "SERVER_STATUS=DOWN"
set "SERVER_MODEL=unknown"
set "SERVER_CTX=unknown"
set "SERVER_VISION=unknown"
set "BRIDGE_STATUS=SKIPPED"
set "GATEWAY_STATUS=SKIPPED"

echo ========================================================================
echo  WarpDrive61 + Sunna (warp61) Unified Launcher
echo ========================================================================

rem --- Step 1: Ensure Qwen4 80K + Native Vision Server ---
call :probe_health
set "PROBE_RC=!ERRORLEVEL!"
if "!PROBE_RC!"=="0" (
  echo [1/4] Qwen4 server already READY on http://127.0.0.1:%PORT% ^(ctx=!SERVER_CTX!, nativeVision=!SERVER_VISION!^)
  goto :step_browser
)
if "!PROBE_RC!"=="2" (
  echo [1/4] Qwen4 server is responding on port %PORT% ^(status=!HEALTH_STATE!^); waiting for ready...
  goto :wait_health
)

if not exist "%BODY%" (
  echo [1/4] ERROR: model body GGUF not found: %BODY%
  set "EXIT_CODE=1"
  goto :finish
)
if not exist "%TABLE%" (
  echo [1/4] ERROR: model table GGUF not found: %TABLE%
  set "EXIT_CODE=1"
  goto :finish
)

if not exist "%~dp0moe\target\release\warp-qwen4.exe" (
  echo [1/4] Building warp-qwen4.exe ...
  call "%~dp0moe\build.bat" qwen4
  if errorlevel 1 (
    echo [1/4] ERROR: build failed.
    set "EXIT_CODE=1"
    goto :finish
  )
)

echo [1/4] Starting Qwen4 server on 127.0.0.1:%PORT% ...
start "WarpDrive61 Qwen4 Server" cmd /k python -u "%~dp0moe\server.py" --model "%BODY%" --qwen4 "%TABLE%" --no-browser %EXTRA_ARGS%

echo [1/4] Waiting for http://127.0.0.1:%PORT%/health to report status=ready ...
:wait_health
set /a WAIT_COUNT=0
:wait_health_loop
call :probe_health
set "PROBE_RC=!ERRORLEVEL!"
if "!PROBE_RC!"=="0" (
  echo [1/4] Qwen4 server is READY ^(ctx=!SERVER_CTX!, nativeVision=!SERVER_VISION!^).
  goto :step_browser
)
set /a WAIT_COUNT+=1
if !WAIT_COUNT! GEQ 90 (
  echo [1/4] WARNING: server did not report status=ready within 180s; check the server window.
  set "SERVER_STATUS=TIMEOUT"
  set "EXIT_CODE=1"
  goto :step_bridge
)
timeout /t 2 /nobreak >nul
goto :wait_health_loop

rem --- Step 2: Open Live Web Harness UI ---
:step_browser
if "%OPEN_BROWSER%"=="1" (
  echo [2/4] Opening Web Harness UI: http://127.0.0.1:%PORT%/
  start "" "http://127.0.0.1:%PORT%/"
) else (
  echo [2/4] Skipping browser launch ^(--no-browser^).
)

rem --- Step 3: Ensure WSL2 Loopback Bridge ---
:step_bridge
where wsl >nul 2>&1
if errorlevel 1 (
  echo [3/4] WARNING: wsl.exe not found on PATH; skipping WSL2 bridge and gateway.
  set "BRIDGE_STATUS=WSL_MISSING"
  if "%CHECK_GATEWAY%"=="1" set "GATEWAY_STATUS=WSL_MISSING"
  goto :summary
)

echo [3/4] Ensuring WSL2 loopback bridge on port %PORT% ...
wsl -e bash -lc "WARP61_PORT=%PORT% WARP61_TARGET_PORT=%PORT% bash '%WSL_BRIDGE_SCRIPT%' start"
if errorlevel 1 (
  echo [3/4] ERROR: WSL2 bridge failed to start.
  set "BRIDGE_STATUS=FAILED"
  set "EXIT_CODE=1"
) else (
  wsl -e bash -lc "WARP61_PORT=%PORT% WARP61_TARGET_PORT=%PORT% bash '%WSL_BRIDGE_SCRIPT%' check" >nul 2>&1
  if errorlevel 1 (
    echo [3/4] WARNING: bridge started, but /health check via bridge failed.
    set "BRIDGE_STATUS=UNVERIFIED"
    set "EXIT_CODE=1"
  ) else (
    echo [3/4] WSL2 bridge health check passed ^(127.0.0.1:%PORT% reachable from WSL2^).
    set "BRIDGE_STATUS=OK (127.0.0.1:%PORT%)"
  )
)

rem --- Step 4: Ensure WSL2 Hermes Gateway (Sunna) ---
if "%CHECK_GATEWAY%"=="0" (
  echo [4/4] Skipping Hermes gateway check ^(--no-gateway^).
  set "GATEWAY_STATUS=SKIPPED (--no-gateway)"
  goto :summary
)

echo [4/4] Ensuring WSL2 Hermes gateway ^(warp61:telegram^) ...
wsl -e bash -lc "bash '%WSL_GATEWAY_SCRIPT%' ensure"
if errorlevel 1 (
  echo [4/4] ERROR: Hermes gateway ensure failed. Check: wsl -e bash -lc "bash '%WSL_GATEWAY_SCRIPT%' logs"
  set "GATEWAY_STATUS=FAILED"
  set "EXIT_CODE=1"
) else (
  wsl -e bash -lc "bash '%WSL_GATEWAY_SCRIPT%' check" >nul 2>&1
  if errorlevel 1 (
    echo [4/4] WARNING: warp61:telegram did not confirm connected state.
    set "GATEWAY_STATUS=DEGRADED"
    set "EXIT_CODE=1"
  ) else (
    set "GATEWAY_STATUS=CONNECTED (warp61:telegram)"
  )
)

:summary
echo.
echo ========================================================================
echo  WarpDrive61 + Sunna Summary
echo ========================================================================
echo  Web Harness   : http://127.0.0.1:%PORT%/
echo  OpenAI /v1    : http://127.0.0.1:%PORT%/v1
echo  Health Check  : http://127.0.0.1:%PORT%/health
echo  Server Status : !SERVER_STATUS! (model=!SERVER_MODEL!, ctx=!SERVER_CTX!)
echo  Native Vision : !SERVER_VISION!
echo  WSL2 Bridge   : !BRIDGE_STATUS!
echo  Telegram Bot  : !GATEWAY_STATUS!
echo  Quick CLI     : wsl -e bash -lc "hermes -p warp61 chat"
echo ========================================================================
echo.

:finish
if "%NO_PAUSE%"=="0" (
  echo Press any key to close this launcher window...
  pause >nul
)
endlocal & exit /b %EXIT_CODE%

:probe_health
set "HEALTH_STATE=down"
set "SERVER_STATUS=DOWN"
set "SERVER_MODEL=unknown"
set "SERVER_CTX=unknown"
set "SERVER_VISION=unknown"
set "TMP_HEALTH=%TEMP%\warp61_health_%RANDOM%.txt"
powershell -NoProfile -Command "try { $r = Invoke-RestMethod -UseBasicParsing -TimeoutSec 3 'http://127.0.0.1:%PORT%/health'; $st = [string]$r.status; $ctx = [string]$r.context; $nv = [string]$r.nativeVision; $md = [string]$r.model; Write-Output ($st + '|' + $ctx + '|' + $nv + '|' + $md); if ($st -eq 'ready') { exit 0 } else { exit 2 } } catch { exit 1 }" > "%TMP_HEALTH%" 2>nul
set "PS_RC=!ERRORLEVEL!"
if exist "%TMP_HEALTH%" (
  for /f "usebackq tokens=1-4 delims=|" %%A in ("%TMP_HEALTH%") do (
    set "HEALTH_STATE=%%A"
    set "SERVER_CTX=%%B"
    set "SERVER_VISION=%%C"
    set "SERVER_MODEL=%%D"
  )
  del /q "%TMP_HEALTH%" >nul 2>&1
)
if "!PS_RC!"=="0" (
  set "SERVER_STATUS=READY"
  exit /b 0
)
if "!PS_RC!"=="2" (
  set "SERVER_STATUS=!HEALTH_STATE!"
  exit /b 2
)
exit /b 1
