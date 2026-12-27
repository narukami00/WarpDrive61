"""Build device-only CUDA, without Visual Studio or the CUDA SDK."""
import ctypes as c
import os
import sys
from pathlib import Path
os.chdir(Path(__file__).parent)
src, dst = 'moe.cu', 'moe.cubin'
if sys.argv[1:] == ["--qwen4"]:
    dst = "target/qwen4.cubin"
    Path("target").mkdir(exist_ok=True)
elif sys.argv[1:]:
    raise SystemExit("usage: python compile.py [--qwen4]")
folder = Path('../pascal/.toolchain/nvidia/cuda_nvrtc/bin').resolve()
if not folder.exists():
    raise SystemExit('Run python -m pip install --target ../pascal/.toolchain nvidia-cuda-nvrtc-cu12==12.6.85')
with os.add_dll_directory(str(folder)):
    builtins = c.WinDLL(str(folder / 'nvrtc-builtins64_126.dll'))
    lib = c.WinDLL(str(folder / 'nvrtc64_120_0.dll'))
    prog = c.c_void_p()
    def check(code):
        if code:
            raise RuntimeError(f'NVRTC error {code}')
    source = '\n'.join(Path(name).read_text(encoding='utf-8-sig')
                       for name in (src, 'prefill.cu'))
    if dst == "target/qwen4.cubin":
        source += chr(10) + Path("qwen4.cu").read_text(encoding="utf8")
    check(lib.nvrtcCreateProgram(c.byref(prog), source.encode(), src.encode(), 0, None, None))
    opts = [b'-arch=sm_61', b'--std=c++17', b'--use_fast_math']
    err = lib.nvrtcCompileProgram(prog, len(opts), (c.c_char_p * len(opts))(*opts))
    def read(field):
        n = c.c_size_t()
        check(getattr(lib,'nvrtcGet'+field+'Size')(prog,c.byref(n)))
        buf = c.create_string_buffer(n.value)
        check(getattr(lib,'nvrtcGet'+field)(prog,buf))
        return buf.raw
    print(read('ProgramLog').decode().rstrip(chr(0)))
    check(err)
    binary = read('CUBIN')
    Path(dst).write_bytes(binary)
    print('sm_61 device code:',len(binary),'bytes')
