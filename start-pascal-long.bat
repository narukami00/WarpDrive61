@echo off
rem Keep the model loaded to reuse the prompt cache for follow-up questions.
call "%~dp0start-pascal-gemma.bat" --ctx 102400 %*
exit /b %errorlevel%
