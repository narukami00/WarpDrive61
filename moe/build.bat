@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist "..\pascal\.toolchain\nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll" (
  python -m pip install --target "..\pascal\.toolchain" nvidia-cuda-nvrtc-cu12==12.6.85
  if errorlevel 1 goto failed
)
python compile.py || goto failed
cargo +stable-x86_64-pc-windows-gnu build --release --offline || goto failed
popd
exit /b 0
:failed
popd
exit /b 1
