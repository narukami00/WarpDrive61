"""Check decode and prefill outputs against the previous release, byte for byte."""
from pathlib import Path
import ctypes as c
from random import Random
from struct import pack
import micro as gpu

rng = Random(437)
current = gpu.module
old = gpu.new('ModuleLoadData', Path('baseline-v3/pascal.cubin').read_bytes())
w, x, y = gpu.w, gpu.x, gpu.y
src = gpu.alloc(16 << 20)


def upload(ptr, data):
    gpu.call('MemcpyHtoD_v2', gpu.U(ptr), data, gpu.U(len(data)))


def read(ptr, length):
    buf = c.create_string_buffer(length)
    gpu.call('MemcpyDtoH_v2', buf, gpu.U(ptr), gpu.U(length))
    return buf.raw


def check(bits, n):
    rows = 256
    count = rows*n
    blocks = count//256
    raw = bytearray()
    for _ in range(blocks):
        if bits == 4:
            raw.extend(pack('<ee', rng.random()/20, rng.random()/20))
            raw.extend(rng.randbytes(140))
        else:
            raw.extend(rng.randbytes(208))
            raw.extend(pack('<e', rng.uniform(-1, 1)/1000))
    upload(src, bytes(raw))
    for i in range(64):
        act = rng.randbytes(n)
        act += b''.join(pack('<ff', rng.random()/20, rng.uniform(-5, 5)) for _ in range(n//32))
        upload(x + i*16384, act)
    lanes = 8 if bits == 4 and n <= 2560 else 16
    outputs = []
    for module in (old, current):
        gpu.module = module
        # Exercise nonzero offsets used by the streamed tensor loader.
        bs = 144 if bits == 4 else 210
        for b in (0, blocks//2):
            gpu.test(f'pack{bits}', blocks//2, 1, 64, src+b*bs, w, b*256, count, reps=1)
        values = []
        two_rows = (bits == 4 and n != 256) or (module == current and bits == 6 and n == 2560)
        nt = 256 if module == current and n == 10240 else 128
        for kernel, size, threads, batch in (
            (f'm{bits}_{n}', rows*lanes//nt//(2 if two_rows else 1), nt, 1),
            (f'v{bits}_{n}', rows*lanes//256, 128, 4),
            (f'b{bits}_{n}', rows//32, 128, 8),
            (f'tile{bits}_48', rows//64, 128, 64),
        ):
            gpu.test(kernel, size, 1, threads, w, x, y, rows, n, reps=1)
            values.append(read(y, batch*rows*4))
        outputs.append(values)
    for batch, a, b in zip((1, 4, 8, 64), *outputs):
        assert a == b, (bits, n, batch)
    print(f'Q{bits} width {n}: batches 1, 4, 8 and 64 match')


for bits, n in [(4,256),(4,2048),(4,2560),(4,4096),(4,10240),(6,2560),(6,10240)]:
    check(bits, n)

# Use a nonuniform FP16 cache. Check the partial softmax and the full
# 512-dimensional weighted values of every head, including masked tails.
values = b''.join(pack('<e', rng.uniform(-1, 1)) for _ in range(4096*17))
for i in range(0, 102400 * 4096, len(values)*16):
    upload(w+i, values * 16)
upload(x, b''.join(pack('<f', rng.uniform(-0.25, 0.25)) for _ in range(4096)))
for length in (1, 63, 64, 65, 8200, 50004, 99984):
    upload(src, pack('<II', 0, length-1))
    tiles = (length+63)//64
    partial = []
    for module, nt in [(old, 256), (current, 128)]:
        gpu.module = module
        gpu.test('decode_global', tiles, 2, nt, src, x, w, y, 102400, reps=1)
        partial.append(read(y, 8*tiles*514*4))
    assert partial[0] == partial[1], length
    print(f'Global decode partials match at {length} tokens')

