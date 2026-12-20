@echo off
setlocal
title Pascal - Gemma 4 E4B on Quadro P4000
if not exist "%~dp0pascal\target\release\pascal.exe" (
  call "%~dp0pascal\build.bat"
  if errorlevel 1 goto failed
)
"%~dp0pascal\target\release\pascal.exe" %*
if errorlevel 1 goto failed
exit /b 0
:failed
pause
exit /b 1
