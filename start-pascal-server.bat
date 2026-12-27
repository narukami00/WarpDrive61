@echo off
setlocal
if not exist "%~dp0moe\target\release\warp-moe.exe" (
  call "%~dp0moe\build.bat"
  if errorlevel 1 exit /b 1
)
python -u "%~dp0moe\server.py" %*
if errorlevel 1 pause
