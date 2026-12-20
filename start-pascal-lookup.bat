@echo off
rem Use prompt lookup for tasks that reuse long passages of the input.
call "%~dp0start-pascal-gemma.bat" --lookup %*
exit /b %errorlevel%
