@echo off
setlocal
set "APP=%~dp0moe\target\release\warp-qwen4.exe"
set "REL=huihui-ai\Huihui-Qwen4-35B-A3B-abliterated-GGUF"
set "BODY=%USERPROFILE%\.lmstudio\models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
if not exist "%BODY%" set "BODY=F:\AI Models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
set "TABLE=%USERPROFILE%\.lmstudio\models\%REL%\Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf"
if not exist "%APP%" (
  call "%~dp0moe\build.bat" qwen4
  if errorlevel 1 exit /b 1
)
"%APP%" --model "%BODY%" --qwen4 "%TABLE%" %*
exit /b %errorlevel%
