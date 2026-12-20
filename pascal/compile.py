"""Build device-only CUDA, without Visual Studio or the CUDA SDK."""
import ctypes as c
import os
import sys
from pathlib import Path
os.chdir(Path(__file__).parent)
sources = {'--baseline-v3': ('baseline-v3/kernels.cu', 'baseline-v3/pascal.cubin'),
           '--candidate': ('target/candidate.cu', 'target/candidate.cubin'),
           '--bandwidth': ('bandwidth.cu', 'target/bandwidth.cubin')}
if sys.argv[1:] and (len(sys.argv) != 2 or sys.argv[1] not in sources):
    raise SystemExit('Usage: python compile.py [--candidate | --bandwidth | --baseline-v3]')
src, dst = sources[sys.argv[1]] if sys.argv[1:] else ('kernels.cu', 'pascal.cubin')
Path(dst).parent.mkdir(exist_ok=True)
folder = Path('.toolchain/nvidia/cuda_nvrtc/bin').resolve()
if not folder.exists():
    raise SystemExit('Run python -m pip install --target .toolchain nvidia-cuda-nvrtc-cu12==12.6.85')
with os.add_dll_directory(str(folder)):
    builtins = c.WinDLL(str(folder / 'nvrtc-builtins64_126.dll'))
    lib = c.WinDLL(str(folder / 'nvrtc64_120_0.dll'))
    prog = c.c_void_p()
    def check(code):
        if code:
            raise RuntimeError(f'NVRTC error {code}')
    check(lib.nvrtcCreateProgram(c.byref(prog), Path(src).read_bytes(), src.encode(), 0, None, None))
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
