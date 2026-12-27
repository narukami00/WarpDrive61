@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "..\pascal\.toolchain\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll" (
  python -m pip install --target "..\pascal\.toolchain" nvidia-cuda-nvrtc-cu12==12.6.85
  if errorlevel 1 goto failed
)
python compile.py || goto failed
if /i "%~1"=="qwen4" (
  python compile.py --qwen4 || goto failed
  cargo +stable-x86_64-pc-windows-gnu build --release --offline --features qwen4 --target-dir target\qwen4-build || goto failed
  if not exist "target\release" mkdir "target\release"
  copy /y "target\qwen4-build\release\warp-moe.exe" "target\release\warp-qwen4.exe" >nul || goto failed
) else (
  cargo +stable-x86_64-pc-windows-gnu build --release --offline || goto failed
)
popd
exit /b 0
:failed
popd
exit /b 1
