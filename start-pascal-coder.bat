@echo off
setlocal
title WarpDrive61 - Cyber-Tiel-Coder
if not exist "%~dp0moe\target\release\warp-moe.exe" (
  call "%~dp0moe\build.bat"
  if errorlevel 1 goto failed
)
"%~dp0moe\target\release\warp-moe.exe" %*
if errorlevel 1 goto failed
exit /b 0
:failed
if "%~1"=="" pause
exit /b 1
