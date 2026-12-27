@echo off
setlocal
python "%~dp0moe\coding.py" %*
if errorlevel 1 pause
