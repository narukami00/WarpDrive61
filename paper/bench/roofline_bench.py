"""Measured hardware roofline micro-benchmarks on Quadro P4000 + i7-7820HQ (DDR4 + PCIe + GDDR5).

Uses nvcuda.dll directly via ctypes (no extra packages) for GDDR5 DtoD and PCIe H2D/D2H
(both pageable and pinned, matching WarpDrive61's 1.81 MiB expert transfers and 256 MiB bulk),
plus multi-threaded C/AVX2-compiled (or Rust) or numpy DDR4 streaming read bandwidth.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import tempfile
import time
from pathlib import Path

DEFAULT_OUT_PATH = Path(__file__).resolve().parents[1] / "data" / "phase2" / "roofline.json"


def bench_cuda_bandwidth() -> dict:
    cu = ctypes.WinDLL("nvcuda.dll")
    cu.cuInit(0)
    dev = ctypes.c_int()
    cu.cuDeviceGet(ctypes.byref(dev), 0)
    ctx = ctypes.c_void_p()
    cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev)

    def check(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"{name} failed with CUDA error {rc}")

    # 1. GDDR5 DtoD copy bandwidth (256 MiB -> reads 256 + writes 256 = 512 MiB effective)
    nbytes = 256 * 1024 * 1024
    d_a = ctypes.c_uint64()
    d_b = ctypes.c_uint64()
    check(cu.cuMemAlloc_v2(ctypes.byref(d_a), ctypes.c_size_t(nbytes)), "cuMemAlloc a")
    check(cu.cuMemAlloc_v2(ctypes.byref(d_b), ctypes.c_size_t(nbytes)), "cuMemAlloc b")
    check(cu.cuMemsetD32_v2(d_a, 0x3F800000, ctypes.c_size_t(nbytes // 4)), "cuMemset")
    cu.cuCtxSynchronize()

    # Warmup
    check(cu.cuMemcpyDtoD_v2(d_b, d_a, ctypes.c_size_t(nbytes)), "DtoD warm")
    cu.cuCtxSynchronize()
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        check(cu.cuMemcpyDtoD_v2(d_b, d_a, ctypes.c_size_t(nbytes)), "DtoD")
    cu.cuCtxSynchronize()
    dt = time.perf_counter() - t0
    dtod_gb_s = (2.0 * nbytes * iters) / dt / 1e9

    # 2. PCIe H2D & D2H pinned (64 MiB bulk + 1.81 MiB expert-sized chunks x 64)
    pbytes = 64 * 1024 * 1024
    h_pin = ctypes.c_void_p()
    check(cu.cuMemAllocHost_v2(ctypes.byref(h_pin), ctypes.c_size_t(pbytes)), "cuMemAllocHost")
    ctypes.memset(h_pin, 0x5A, pbytes)

    check(cu.cuMemcpyHtoD_v2(d_a, h_pin, ctypes.c_size_t(pbytes)), "H2D pin warm")
    cu.cuCtxSynchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        check(cu.cuMemcpyHtoD_v2(d_a, h_pin, ctypes.c_size_t(pbytes)), "H2D pin")
    cu.cuCtxSynchronize()
    h2d_pin_gb_s = (pbytes * iters) / (time.perf_counter() - t0) / 1e9

    check(cu.cuMemcpyDtoH_v2(h_pin, d_a, ctypes.c_size_t(pbytes)), "D2H pin warm")
    cu.cuCtxSynchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        check(cu.cuMemcpyDtoH_v2(h_pin, d_a, ctypes.c_size_t(pbytes)), "D2H pin")
    cu.cuCtxSynchronize()
    d2h_pin_gb_s = (pbytes * iters) / (time.perf_counter() - t0) / 1e9

    # 3. PCIe H2D pageable (matching direct mmap UploadStream transfers of 1.81 MiB experts)
    h_page = (ctypes.c_ubyte * pbytes)()
    ctypes.memset(h_page, 0x33, pbytes)
    check(cu.cuMemcpyHtoD_v2(d_a, h_page, ctypes.c_size_t(pbytes)), "H2D page warm")
    cu.cuCtxSynchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        check(cu.cuMemcpyHtoD_v2(d_a, h_page, ctypes.c_size_t(pbytes)), "H2D page")
    cu.cuCtxSynchronize()
    h2d_page_gb_s = (pbytes * iters) / (time.perf_counter() - t0) / 1e9

    # Expert-sized 1.81 MiB (1,900,544 B) chunked pageable H2D (32 experts = 58 MiB)
    ex_sz = 1_900_544
    n_ex = 32
    t0 = time.perf_counter()
    for _ in range(5):
        for k in range(n_ex):
            off = k * ex_sz
            check(
                cu.cuMemcpyHtoD_v2(
                    ctypes.c_uint64(d_a.value + off),
                    ctypes.c_void_p(ctypes.addressof(h_page) + off),
                    ctypes.c_size_t(ex_sz),
                ),
                "H2D ex",
            )
    cu.cuCtxSynchronize()
    h2d_expert_gb_s = (ex_sz * n_ex * 5) / (time.perf_counter() - t0) / 1e9

    cu.cuMemFreeHost(h_pin)
    cu.cuMemFree_v2(d_a)
    cu.cuMemFree_v2(d_b)
    cu.cuCtxDestroy_v2(ctx)
    return {
        "gddr5_dtod_gb_s": round(dtod_gb_s, 2),
        "pcie_h2d_pinned_gb_s": round(h2d_pin_gb_s, 2),
        "pcie_d2h_pinned_gb_s": round(d2h_pin_gb_s, 2),
        "pcie_h2d_pageable_gb_s": round(h2d_page_gb_s, 2),
        "pcie_h2d_expert181mib_pageable_gb_s": round(h2d_expert_gb_s, 2),
    }


def bench_ddr4_bandwidth() -> dict:
    """Compile and run a tiny 8-thread AVX2 C microbenchmark for true host DDR4 streaming read BW."""
    gcc = Path(r"F:\__Projects\_Research\Warp Drive 61\pascal\.toolchain\w64devkit\bin\gcc.exe")
    if not gcc.exists():
        # Fallback to PATH gcc
        gcc = Path("gcc")
    c_src = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <windows.h>
#include <immintrin.h>

static uint8_t *g_buf;
static size_t g_chunk;
static int g_iters;
static volatile uint64_t g_sink = 0;

DWORD WINAPI worker(LPVOID arg) {
    int tid = (int)(intptr_t)arg;
    const uint8_t *p = g_buf + (size_t)tid * g_chunk;
    __m256i acc0 = _mm256_setzero_si256();
    __m256i acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256();
    __m256i acc3 = _mm256_setzero_si256();
    for (int it = 0; it < g_iters; it++) {
        for (size_t i = 0; i < g_chunk; i += 128) {
            acc0 = _mm256_xor_si256(acc0, _mm256_loadu_si256((const __m256i*)(p + i)));
            acc1 = _mm256_xor_si256(acc1, _mm256_loadu_si256((const __m256i*)(p + i + 32)));
            acc2 = _mm256_xor_si256(acc2, _mm256_loadu_si256((const __m256i*)(p + i + 64)));
            acc3 = _mm256_xor_si256(acc3, _mm256_loadu_si256((const __m256i*)(p + i + 96)));
        }
    }
    acc0 = _mm256_xor_si256(_mm256_xor_si256(acc0, acc1), _mm256_xor_si256(acc2, acc3));
    uint64_t tmp[4];
    _mm256_storeu_si256((__m256i*)tmp, acc0);
    InterlockedAdd64((volatile LONG64*)&g_sink, (LONG64)(tmp[0] ^ tmp[1] ^ tmp[2] ^ tmp[3]));
    return 0;
}

double run_threads(int nt, size_t total, int iters) {
    g_chunk = (total / nt) & ~(size_t)127;
    g_iters = iters;
    HANDLE hs[16];
    LARGE_INTEGER freq, t0, t1;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    for (int i = 0; i < nt; i++) hs[i] = CreateThread(NULL, 0, worker, (LPVOID)(intptr_t)i, 0, NULL);
    WaitForMultipleObjects(nt, hs, TRUE, INFINITE);
    QueryPerformanceCounter(&t1);
    for (int i = 0; i < nt; i++) CloseHandle(hs[i]);
    double sec = (double)(t1.QuadPart - t0.QuadPart) / (double)freq.QuadPart;
    return ((double)g_chunk * nt * iters) / sec / 1e9;
}

int main(void) {
    size_t total = 512ULL * 1024 * 1024;
    g_buf = (uint8_t*)VirtualAlloc(NULL, total, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    for (size_t i = 0; i < total; i += 4096) g_buf[i] = (uint8_t)(i >> 12);
    run_threads(8, total, 1); // warm
    double bw1 = run_threads(1, total, 4);
    double bw4 = run_threads(4, total, 6);
    double bw8 = run_threads(8, total, 6);
    printf("{\"ddr4_read_1t_gb_s\": %.2f, \"ddr4_read_4t_gb_s\": %.2f, \"ddr4_read_8t_gb_s\": %.2f, \"sink\": %llu}\n",
           bw1, bw4, bw8, (unsigned long long)g_sink);
    VirtualFree(g_buf, 0, MEM_RELEASE);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cfile = Path(td) / "ddr4_bw.c"
        exe = Path(td) / "ddr4_bw.exe"
        cfile.write_text(c_src, encoding="utf8")
        subprocess.run([str(gcc), "-O3", "-mavx2", str(cfile), "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe)], text=True).strip()
        return json.loads(out)


def query_cuda_theoretical_gddr5() -> dict:
    cu = ctypes.WinDLL("nvcuda.dll")
    cu.cuInit(0)
    dev = ctypes.c_int()
    cu.cuDeviceGet(ctypes.byref(dev), 0)
    mem_khz = ctypes.c_int()
    bus_bits = ctypes.c_int()
    cu.cuDeviceGetAttribute(ctypes.byref(mem_khz), 36, dev)
    cu.cuDeviceGetAttribute(ctypes.byref(bus_bits), 37, dev)
    peak_gb_s = round((mem_khz.value / 1e6) * 2.0 * (bus_bits.value / 8.0), 3)
    return {"mem_clock_khz": mem_khz.value, "bus_width_bits": bus_bits.value, "gddr5_rated_gb_s": peak_gb_s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-path", type=Path, default=DEFAULT_OUT_PATH)
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file")
    ap.add_argument("--stream-gb-s", type=float, default=None, help="Optional measured pascal/bandwidth.cu stream read GB/s")
    args = ap.parse_args()
    out_path = args.out_path.resolve()
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Refusing to overwrite frozen archive {out_path}; pass --out-path or --overwrite")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dev_specs = query_cuda_theoretical_gddr5()
    res = {
        "cuda_device_specs": dev_specs,
        "cuda_pcie": bench_cuda_bandwidth(),
        "ddr4_avx2": bench_ddr4_bandwidth(),
        "gddr5_streaming_read_from_pascal_bandwidth_cu_gb_s": args.stream_gb_s,
        "gddr5_streaming_read_note": "Measure separately via pascal/bandwidth.cu and pass --stream-gb-s (archived P4000 run = 173.12 GB/s)",
        "theoretical_peaks": {
            "quadro_p4000_mobile_gddr5_gb_s": dev_specs["gddr5_rated_gb_s"],
            "pcie_3_x16_unidir_gb_s": 15.75,
            "ddr4_2400_dual_channel_gb_s": 38.4,
        },
    }
    out_path.write_text(json.dumps(res, indent=2), encoding="utf8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
