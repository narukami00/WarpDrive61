@echo off
setlocal
set "VBS=%~dp0WarpDrive61-Tray.vbs"
set "TRAY_PY=%~dp0moe\warp_tray.py"

if exist "%VBS%" (
  where wscript.exe >nul 2>&1
  if not errorlevel 1 (
    wscript.exe //nologo "%VBS%" %*
    exit /b 0
  )
)

if exist "C:\Python313\pythonw.exe" (
  start "" "C:\Python313\pythonw.exe" "%TRAY_PY%" %*
) else (
  start "" pythonw.exe "%TRAY_PY%" %*
)
exit /b 0
