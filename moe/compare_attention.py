"""Compare the current attention kernels with a trusted cubin from commit 52bc3c2.

Run on the idle P4000 after building both revisions. Requires NumPy and Windows.
Both paths use identical inputs. Timings include packing on every trial, even
though the full runner typically reuses a packed key cache for multiple slices.
"""
import argparse
import csv
import ctypes as c
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parent
u64 = c.c_uint64
gpu = c.WinDLL('nvcuda')


def check(rc):
    if rc:
        raise RuntimeError(f'CUDA driver error {rc}')


def handle(fn, *args):
    result = u64()
    check(fn(c.byref(result), *args))
    return result


def alloc(size):
    return handle(gpu.cuMemAlloc_v2, u64(size))


def upload(array):
    data = np.ascontiguousarray(array)
    buf = alloc(data.nbytes)
    check(gpu.cuMemcpyHtoD_v2(buf, u64(data.ctypes.data), u64(data.nbytes)))
    return buf


def kernel(module, name, gx, gy, threads, *args):
    func = handle(gpu.cuModuleGetFunction, module, name.encode())
    params = [x if isinstance(x, u64) else u64(x) for x in args]
    ptrs = (u64 * len(args))(*map(c.addressof, params))

    def launch():
        # Keep the parameter storage alive as long as the launch closure.
        assert len(params) == len(ptrs)
        check(gpu.cuLaunchKernel(func, gx, gy, 1, threads, 1, 1, 0, None, ptrs, None))
    return launch


def measure(ops, dst, rows, repeat):
    def run(it):
        start = perf_counter()
        for _ in range(it):
            for op in ops:
                op()
        check(gpu.cuCtxSynchronize())
        return (perf_counter() - start) * 1000 / it
    # Poison output before running each implementation to catch missing writes.
    check(gpu.cuMemsetD8_v2(dst, 255, u64(rows * 4096 * 4)))
    run(2)
    ms = median(run(repeat) for _ in range(5))
    y = np.empty((rows, 4096), np.float32)
    check(gpu.cuMemcpyDtoH_v2(u64(y.ctypes.data), dst, u64(y.nbytes)))
    if not np.isfinite(y).all():
        raise ValueError('Non-finite attention output')
    return y, ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path, help='path to a trusted 52bc3c2 moe.cubin')
    args = parser.parse_args()
    check(gpu.cuInit(0))
    ctx = handle(gpu.cuDevicePrimaryCtxRetain, 0)
    check(gpu.cuCtxSetCurrent(ctx))
    modules = [handle(gpu.cuModuleLoadData, path.read_bytes())
               for path in (args.baseline, ROOT / 'moe.cubin')]
    rng = np.random.default_rng(61)
    limit, rows = 131072, 32
    x = rng.standard_normal((rows, 4096), dtype=np.float32)
    x[1] *= 10
    x[2] = 0
    q = upload(x)
    gate = upload(rng.standard_normal((rows, 8192), dtype=np.float32))
    kv = upload(rng.standard_normal((limit, 1024), dtype=np.float32).astype(np.float16))
    keys = alloc(limit * 1024)
    tq = alloc(rows * 4096 * 4)
    scores = alloc(rows * 64 * (limit + limit//128))
    stats = alloc(rows * 16 * 8)
    partial = alloc(rows * 16 * limit)
    out = alloc(rows * 4096 * 4)
    records = []
    for end, n in [(1025, 19), (30000, 32), (50000, 32), (75000, 32),
                   (100006, 32), (131072, 29)]:
        off = end - n
        pitch = (end + 1023) // 1024 * 1024
        tiles = (end + 63) // 64
        pos = upload(np.array([end-1], dtype=np.float32))
        for phase in ('decode', 'prefill'):
            outputs, times = [], []
            for updated, mod in enumerate(modules):
                ops = []

                def add(*params):
                    ops.append(kernel(mod, *params))

                if phase == 'decode':
                    add('grouped', tiles, 2, 64 if updated else 256, pos, q, kv, partial)
                    if updated:
                        add('merge_long', 64, 1, 64, pos, partial, gate, out, tiles)
                    else:
                        add('merge', 16, 1, 256, pos, partial, gate, out, tiles)
                else:
                    if updated:
                        add('pack_keys', 32, pitch//64, 256, kv, keys, end)
                        add('pack_queries', 32, 4, 256, q, tq, n)
                        add('scores', pitch//128, 4, 256, off, n, tq, keys, scores, pitch)
                        add('stats', 512, 1, 1024, off, n, scores, pitch, stats)
                        add('values', pitch//512, 4, 256, off, n, scores, kv, partial, pitch, stats)
                    else:
                        add('scores', pitch//128, 4, 256, off, n, q, kv, scores, pitch)
                        add('normalize', 512, 1, 1024, off, n, scores, pitch)
                        add('values', pitch//512, 4, 256, off, n, scores, kv, partial, pitch)
                    add('combine', n*16, 1, 256, off, n, partial, out, pitch, gate)
                count = 1 if phase == 'decode' else n
                y, ms = measure(ops, out, count, 10 if count == 1 else 3)
                outputs.append(y)
                times.append(round(ms, 4))
            old, new = outputs
            different = np.count_nonzero(old.view(np.uint32) != new.view(np.uint32))
            delta = float(np.abs(old - new).max())
            records.append([end, phase, count, *times, old.size, different, delta])
            print(*records[-1], flush=True)
    with (ROOT / 'target' / 'attention.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['context', 'phase', 'queries', 'old_ms', 'new_ms',
                         'output_floats', 'nonidentical_floats', 'max_abs_error'])
        writer.writerows(records)
    if any(row[-2] for row in records):
        raise SystemExit('Attention outputs differ. Inspect target/attention.csv.')


if __name__ == '__main__':
    main()
