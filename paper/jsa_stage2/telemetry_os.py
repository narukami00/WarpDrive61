"""Windows OS, process, and persistent GPU telemetry collector for WarpDrive61 JSA Stage 2.

Zero third-party dependencies (pure Python 3.11+ stdlib + ctypes Win32 APIs).
Synchronized to the exact same Windows QPC clock (`QueryPerformanceCounter`) used
by the Rust `study.rs` engine adapter. Every unavailable or unsupported field is
emitted as `null` with an explicit field-specific reason in `missing_reasons_json`.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import hashlib
import json
import os
import platform
import queue
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Windows QPC monotonic clock (identical ticks to Rust study.rs)
# ---------------------------------------------------------------------------

_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_psapi = ctypes.WinDLL("psapi", use_last_error=True)


def qpc_freq() -> int:
    f = ctypes.c_int64()
    if not _kernel32.QueryPerformanceFrequency(ctypes.byref(f)):
        raise OSError("QueryPerformanceFrequency failed")
    return int(f.value)


def qpc_now() -> int:
    v = ctypes.c_int64()
    if not _kernel32.QueryPerformanceCounter(ctypes.byref(v)):
        raise OSError("QueryPerformanceCounter failed")
    return int(v.value)


def qpc_delta_ns(start: int, end: int, freq: int) -> int:
    return int(((max(0, end - start)) * 1_000_000_000) // freq)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Win32 structs for GetProcessMemoryInfo, GetProcessTimes, GetProcessIoCounters,
# GlobalMemoryStatusEx, GetPerformanceInfo, GetSystemTimes
# ---------------------------------------------------------------------------

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
PROCESS_VM_READ = 0x0010


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class PERFORMANCE_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", wt.DWORD),
        ("ProcessCount", wt.DWORD),
        ("ThreadCount", wt.DWORD),
    ]


class FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]


def _ft_to_u64(ft: FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def query_system_memory() -> dict[str, int | None]:
    out: dict[str, int | None] = {
        "physical_available_bytes": None,
        "commit_total_bytes": None,
        "commit_limit_bytes": None,
        "file_cache_bytes": None,
    }
    ms = MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(ms)
    if _kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        out["physical_available_bytes"] = int(ms.ullAvailPhys)
    pi = PERFORMANCE_INFORMATION()
    pi.cb = ctypes.sizeof(pi)
    if _psapi.GetPerformanceInfo(ctypes.byref(pi), pi.cb):
        ps = int(pi.PageSize)
        out["commit_total_bytes"] = int(pi.CommitTotal) * ps
        out["commit_limit_bytes"] = int(pi.CommitLimit) * ps
        out["file_cache_bytes"] = int(pi.SystemCache) * ps
    return out


def query_system_times_100ns() -> tuple[int, int, int] | None:
    idle, kernel, user = FILETIME(), FILETIME(), FILETIME()
    if not _kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    ):
        return None
    return (_ft_to_u64(idle), _ft_to_u64(kernel), _ft_to_u64(user))


# ---------------------------------------------------------------------------
# Optional PDH helper for host paging / disk / CPU clock / per-PID GPU bytes
# ---------------------------------------------------------------------------

class PdhSampler:
    """Lightweight Windows PDH counter sampler; gracefully marks unsupported counters null."""

    def __init__(self) -> None:
        self.available = False
        self._pdh = None
        self._query = ctypes.c_void_p()
        self._counters: dict[str, ctypes.c_void_p] = {}
        self.init_errors: dict[str, str] = {}
        try:
            pdh = ctypes.WinDLL("pdh.dll")
            pdh.PdhOpenQueryW.argtypes = [wt.LPCWSTR, ctypes.c_size_t, ctypes.POINTER(ctypes.c_void_p)]
            pdh.PdhOpenQueryW.restype = wt.LONG
            pdh.PdhAddEnglishCounterW.argtypes = [
                ctypes.c_void_p,
                wt.LPCWSTR,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            pdh.PdhAddEnglishCounterW.restype = wt.LONG
            pdh.PdhCollectQueryData.argtypes = [ctypes.c_void_p]
            pdh.PdhCollectQueryData.restype = wt.LONG
            pdh.PdhCloseQuery.argtypes = [ctypes.c_void_p]
            pdh.PdhCloseQuery.restype = wt.LONG
            if pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query)) != 0:
                self.init_errors["pdh"] = "PdhOpenQueryW_failed"
                return
            self._pdh = pdh
            wanted = {
                "host_page_reads_s": r"\Memory\Page Reads/sec",
                "host_pages_input_s": r"\Memory\Pages Input/sec",
                "host_pages_output_s": r"\Memory\Pages Output/sec",
                "disk_read_Bps": r"\PhysicalDisk(_Total)\Disk Read Bytes/sec",
                "disk_write_Bps": r"\PhysicalDisk(_Total)\Disk Write Bytes/sec",
                "cpu_clock_pct": r"\Processor Information(_Total)\% Processor Performance",
            }
            for key, path in wanted.items():
                h = ctypes.c_void_p()
                rc = pdh.PdhAddEnglishCounterW(self._query, path, 0, ctypes.byref(h))
                if rc == 0:
                    self._counters[key] = h
                else:
                    self.init_errors[key] = f"pdh_add_rc_{rc & 0xffffffff:x}"
            if self._counters:
                pdh.PdhCollectQueryData(self._query)
                self.available = True
        except Exception as exc:
            self.init_errors["pdh"] = f"pdh_init_error:{type(exc).__name__}"

    def sample(self, base_cpu_mhz: float | None) -> tuple[dict[str, float | None], dict[str, str]]:
        vals: dict[str, float | None] = {
            "host_page_reads_s": None,
            "host_pages_input_s": None,
            "host_pages_output_s": None,
            "disk_read_Bps": None,
            "disk_write_Bps": None,
            "cpu_clock_mhz": None,
        }
        reasons: dict[str, str] = {}
        if not self.available or self._pdh is None:
            for k in vals:
                reasons[k] = self.init_errors.get("pdh", "pdh_unavailable")
            return vals, reasons

        class PDH_FMT_COUNTERVALUE(ctypes.Structure):
            class _U(ctypes.Union):
                _fields_ = [("longValue", wt.LONG), ("doubleValue", ctypes.c_double)]

            _fields_ = [("CStatus", wt.DWORD), ("u", _U)]

        PDH_FMT_DOUBLE = 0x00000200
        rc = self._pdh.PdhCollectQueryData(self._query)
        if rc != 0:
            for k in vals:
                reasons[k] = f"pdh_collect_rc_{rc & 0xffffffff:x}"
            return vals, reasons
        for key in (
            "host_page_reads_s",
            "host_pages_input_s",
            "host_pages_output_s",
            "disk_read_Bps",
            "disk_write_Bps",
        ):
            h = self._counters.get(key)
            if h is None:
                reasons[key] = self.init_errors.get(key, "counter_not_added")
                continue
            cv = PDH_FMT_COUNTERVALUE()
            r = self._pdh.PdhGetFormattedCounterValue(h, PDH_FMT_DOUBLE, None, ctypes.byref(cv))
            if r == 0 and cv.CStatus in (0, 1):
                vals[key] = float(cv.u.doubleValue)
            else:
                reasons[key] = f"pdh_fmt_rc_{r & 0xffffffff:x}"
        h_clk = self._counters.get("cpu_clock_pct")
        if h_clk is not None and base_cpu_mhz is not None:
            cv = PDH_FMT_COUNTERVALUE()
            r = self._pdh.PdhGetFormattedCounterValue(h_clk, PDH_FMT_DOUBLE, None, ctypes.byref(cv))
            if r == 0 and cv.CStatus in (0, 1):
                vals["cpu_clock_mhz"] = float(base_cpu_mhz * cv.u.doubleValue / 100.0)
            else:
                reasons["cpu_clock_mhz"] = f"pdh_fmt_rc_{r & 0xffffffff:x}"
        else:
            reasons["cpu_clock_mhz"] = "base_mhz_or_counter_unavailable"
        return vals, reasons

    def close(self) -> None:
        if self._pdh is not None and self._query:
            try:
                self._pdh.PdhCloseQuery(self._query)
            except Exception:
                pass
            self._query = ctypes.c_void_p()


def query_base_cpu_mhz() -> float | None:
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as k:
            val, _ = winreg.QueryValueEx(k, "~MHz")
            return float(val)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Process & OS 200 ms Sampler Thread (`sample` record family)
# ---------------------------------------------------------------------------

class ProcessOsSampler:
    """Polls target PID + Windows host counters every 200 ms and at explicit boundaries."""

    def __init__(
        self,
        out_path: Path,
        common: dict[str, Any],
        pid: int,
        interval_s: float = 0.2,
    ) -> None:
        self.out_path = out_path
        self.common = dict(common)
        self.pid = pid
        self.interval_s = interval_s
        self.freq = qpc_freq()
        self.base_cpu_mhz = query_base_cpu_mhz()
        self.pdh = PdhSampler()
        self.ncpu = os.cpu_count() or 1
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._seq = 0
        self._sample_seq = 0
        self._prev_qpc: int | None = None
        self._prev_proc_cpu_100ns: int | None = None
        self._prev_sys_times: tuple[int, int, int] | None = None
        self._prev_fault_u32: int | None = None
        self._fault_wraps = 0
        self._handle = _kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, int(pid)
        )
        self._fh = out_path.open("w", encoding="utf8", newline="\n")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.missed_samples = 0

    def start(self) -> None:
        self.sample_now("launch_boundary")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)
        self.sample_now("exit_boundary")
        with self._lock:
            self._fh.flush()
            self._fh.close()
        if self._handle:
            _kernel32.CloseHandle(self._handle)
            self._handle = None
        self.pdh.close()

    def _run(self) -> None:
        next_t = time.perf_counter() + self.interval_s
        while not self._stop.is_set():
            now = time.perf_counter()
            if now > next_t + self.interval_s:
                self.missed_samples += int((now - next_t) / self.interval_s)
                next_t = now
            wait = max(0.0, next_t - now)
            if self._stop.wait(wait):
                break
            self.sample_now("periodic_200ms")
            next_t += self.interval_s

    def sample_now(self, phase: str) -> None:
        with self._lock:
            if self._fh.closed:
                return
            t_qpc = qpc_now()
            self._seq += 1
            self._sample_seq += 1
            reasons: dict[str, str] = {}

            ws = peak_ws = priv = pf = peak_pf = fault_u64 = None
            if self._handle:
                pmc = PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = ctypes.sizeof(pmc)
                if _psapi.GetProcessMemoryInfo(self._handle, ctypes.byref(pmc), pmc.cb):
                    ws = int(pmc.WorkingSetSize)
                    peak_ws = int(pmc.PeakWorkingSetSize)
                    priv = int(pmc.PrivateUsage)
                    pf = int(pmc.PagefileUsage)
                    peak_pf = int(pmc.PeakPagefileUsage)
                    cur_f = int(pmc.PageFaultCount)
                    if self._prev_fault_u32 is not None and cur_f < self._prev_fault_u32:
                        self._fault_wraps += 1
                    self._prev_fault_u32 = cur_f
                    fault_u64 = (self._fault_wraps << 32) + cur_f
                else:
                    for k in (
                        "working_set_bytes",
                        "peak_working_set_bytes",
                        "private_usage_bytes",
                        "pagefile_usage_bytes",
                        "peak_pagefile_usage_bytes",
                        "fault_count_u32",
                    ):
                        reasons[k] = "process_exited_or_access_denied"
            else:
                for k in (
                    "working_set_bytes",
                    "peak_working_set_bytes",
                    "private_usage_bytes",
                    "pagefile_usage_bytes",
                    "peak_pagefile_usage_bytes",
                    "fault_count_u32",
                ):
                    reasons[k] = "open_process_failed"

            cpu_u = cpu_k = None
            proc_cpu_pct = None
            if self._handle:
                ct, et, kt, ut = FILETIME(), FILETIME(), FILETIME(), FILETIME()
                if _kernel32.GetProcessTimes(
                    self._handle,
                    ctypes.byref(ct),
                    ctypes.byref(et),
                    ctypes.byref(kt),
                    ctypes.byref(ut),
                ):
                    cpu_u = _ft_to_u64(ut)
                    cpu_k = _ft_to_u64(kt)
                    tot_100ns = cpu_u + cpu_k
                    if self._prev_proc_cpu_100ns is not None and self._prev_qpc is not None:
                        dt_100ns = qpc_delta_ns(self._prev_qpc, t_qpc, self.freq) / 100.0
                        if dt_100ns > 0:
                            proc_cpu_pct = min(
                                100.0 * self.ncpu,
                                100.0 * max(0, tot_100ns - self._prev_proc_cpu_100ns) / dt_100ns,
                            )
                        else:
                            reasons["process_cpu_pct"] = "zero_dt"
                    else:
                        reasons["process_cpu_pct"] = "initial_sample"
                    self._prev_proc_cpu_100ns = tot_100ns
                else:
                    reasons["cpu_user_100ns"] = "get_process_times_failed"
                    reasons["cpu_kernel_100ns"] = "get_process_times_failed"
                    reasons["process_cpu_pct"] = "get_process_times_failed"
            else:
                reasons["cpu_user_100ns"] = "open_process_failed"
                reasons["cpu_kernel_100ns"] = "open_process_failed"
                reasons["process_cpu_pct"] = "open_process_failed"

            ro = wo = rb = wb = None
            if self._handle:
                ioc = IO_COUNTERS()
                if _kernel32.GetProcessIoCounters(self._handle, ctypes.byref(ioc)):
                    ro = int(ioc.ReadOperationCount)
                    wo = int(ioc.WriteOperationCount)
                    rb = int(ioc.ReadTransferCount)
                    wb = int(ioc.WriteTransferCount)
                else:
                    for k in ("read_ops", "write_ops", "read_bytes", "write_bytes"):
                        reasons[k] = "get_process_io_counters_failed"
            else:
                for k in ("read_ops", "write_ops", "read_bytes", "write_bytes"):
                    reasons[k] = "open_process_failed"

            sys_mem = query_system_memory()
            for k, v in sys_mem.items():
                if v is None:
                    reasons[k] = "win32_mem_query_failed"

            host_cpu_pct = None
            st = query_system_times_100ns()
            if st is not None:
                if self._prev_sys_times is not None:
                    d_idle = max(0, st[0] - self._prev_sys_times[0])
                    d_kern = max(0, st[1] - self._prev_sys_times[1])
                    d_user = max(0, st[2] - self._prev_sys_times[2])
                    d_tot = d_kern + d_user
                    if d_tot > 0:
                        host_cpu_pct = 100.0 * max(0, d_tot - d_idle) / d_tot
                    else:
                        reasons["host_cpu_pct"] = "zero_system_dt"
                else:
                    reasons["host_cpu_pct"] = "initial_sample"
                self._prev_sys_times = st
            else:
                reasons["host_cpu_pct"] = "get_system_times_failed"

            pdh_vals, pdh_reasons = self.pdh.sample(self.base_cpu_mhz)
            reasons.update(pdh_reasons)
            reasons["gpu_pid_dedicated_bytes"] = "per_pid_wddm_pdh_not_sampled_in_200ms_loop"
            reasons["gpu_pid_shared_bytes"] = "per_pid_wddm_pdh_not_sampled_in_200ms_loop"
            self._prev_qpc = t_qpc

            rec = {
                "record": "sample",
                "study_id": self.common["study_id"],
                "run_id": self.common["run_id"],
                "attempt_id": self.common["attempt_id"],
                "process_id": self.common["process_id"],
                "request_id": None,
                "phase": phase,
                "missing_reasons_json": json.dumps(
                    {**reasons, "request_id": "process_level_periodic_sample"},
                    sort_keys=True,
                ),
                "event_seq": self._seq,
                "qpc": t_qpc,
                "qpc_frequency_hz": self.freq,
                "sample_seq": self._sample_seq,
                "working_set_bytes": ws,
                "peak_working_set_bytes": peak_ws,
                "private_usage_bytes": priv,
                "pagefile_usage_bytes": pf,
                "peak_pagefile_usage_bytes": peak_pf,
                "fault_count_u32": fault_u64,
                "cpu_user_100ns": cpu_u,
                "cpu_kernel_100ns": cpu_k,
                "read_ops": ro,
                "write_ops": wo,
                "read_bytes": rb,
                "write_bytes": wb,
                "physical_available_bytes": sys_mem["physical_available_bytes"],
                "commit_total_bytes": sys_mem["commit_total_bytes"],
                "commit_limit_bytes": sys_mem["commit_limit_bytes"],
                "file_cache_bytes": sys_mem["file_cache_bytes"],
                "gpu_pid_dedicated_bytes": None,
                "gpu_pid_shared_bytes": None,
                "host_cpu_pct": host_cpu_pct,
                "process_cpu_pct": proc_cpu_pct,
                "host_page_reads_s": pdh_vals["host_page_reads_s"],
                "host_pages_input_s": pdh_vals["host_pages_input_s"],
                "host_pages_output_s": pdh_vals["host_pages_output_s"],
                "disk_read_Bps": pdh_vals["disk_read_Bps"],
                "disk_write_Bps": pdh_vals["disk_write_Bps"],
                "cpu_clock_mhz": pdh_vals["cpu_clock_mhz"],
            }
            self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


# ---------------------------------------------------------------------------
# Persistent 1 Hz `nvidia-smi` GPU Telemetry Sampler (`gpu` record family)
# ---------------------------------------------------------------------------

GPU_QUERY_FIELDS = [
    "clocks.gr",
    "clocks.sm",
    "clocks.mem",
    "temperature.gpu",
    "power.draw",
    "power.limit",
    "utilization.gpu",
    "utilization.memory",
    "pstate",
    "clocks_event_reasons.active",
    "pcie.link.gen.current",
    "pcie.link.width.current",
    "memory.used",
    "memory.free",
    "memory.total",
]


def _parse_nv_float(raw: str) -> float | None:
    s = raw.strip()
    if not s or "N/A" in s or "Not Supported" in s or s == "[Unknown Error]":
        return None
    try:
        v = float(s)
        return v if v == v else None
    except ValueError:
        return None


def _parse_nv_mib_to_bytes(raw: str) -> int | None:
    v = _parse_nv_float(raw)
    if v is None:
        return None
    return int(round(v * 1024.0 * 1024.0))


def query_gpu_compute_apps(exclude_pids: set[int] | None = None) -> list[dict[str, Any]]:
    """Return active pure-Compute (`Type == C`) GPU processes on Windows WDDM.

    On WDDM, `--query-compute-apps` includes desktop shell `C+G` processes
    (LockApp, SearchApp, WindowsTerminal, etc.) with `[N/A]` memory. Parsing
    `nvidia-smi` table rows filters strictly for pure `C` compute workloads
    (excluding our target PID) while scrubbing paths for privacy.
    """
    exclude_pids = exclude_pids or set()
    try:
        out = subprocess.check_output(
            ["nvidia-smi"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        return []
    apps = []
    for line in out.splitlines():
        m = re.match(r"^\|\s*\d+\s+\S+\s+\S+\s+(\d+)\s+(C|G|C\+G)\s+(.+?)\s+(\S+)\s*\|$", line)
        if not m:
            continue
        pid = int(m.group(1))
        ptype = m.group(2)
        if pid in exclude_pids:
            continue
        if ptype == "C":
            apps.append({"pid": pid, "type": ptype, "used_mib": _parse_nv_float(m.group(4).replace("MiB", ""))})
    return apps


def query_gpu_snapshot_once() -> dict[str, Any]:
    """Single-shot nvidia-smi query for idle gate & hardware inventory."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,uuid,driver_version,pcie.link.gen.max,pcie.link.width.max,"
        + ",".join(GPU_QUERY_FIELDS),
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.PIPE, timeout=10).strip()
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    return {
        "name": parts[0],
        "uuid": parts[1],
        "driver_version": parts[2],
        "pcie_max": f"Gen{parts[3]}x{parts[4]}",
        "graphics_mhz": _parse_nv_float(parts[5]),
        "sm_mhz": _parse_nv_float(parts[6]),
        "mem_mhz": _parse_nv_float(parts[7]),
        "temp_C": _parse_nv_float(parts[8]),
        "power_W": _parse_nv_float(parts[9]),
        "power_limit_W": _parse_nv_float(parts[10]),
        "gpu_busy_pct": _parse_nv_float(parts[11]),
        "mem_busy_pct": _parse_nv_float(parts[12]),
        "pstate": parts[13] if "N/A" not in parts[13] else None,
        "clocks_event_reasons": parts[14] if "Not Supported" not in parts[14] else None,
        "pcie_gen_width": f"Gen{parts[15]}x{parts[16]}"
        if "N/A" not in parts[15] and "N/A" not in parts[16]
        else None,
        "vram_used_bytes": _parse_nv_mib_to_bytes(parts[17]),
        "vram_free_bytes": _parse_nv_mib_to_bytes(parts[18]),
        "vram_total_bytes": _parse_nv_mib_to_bytes(parts[19]),
    }


def wait_for_idle_gpu(
    baseline_temp_c: float | None,
    window_s: int = 60,
    max_wait_s: int = 900,
    max_avg_util_pct: float = 5.0,
    temp_tol_c: float = 3.0,
) -> tuple[bool, dict[str, Any]]:
    """Enforce contract §3 idle gate (with prospective Amendment A1 WDDM P8 clock normalization)."""
    t0 = time.monotonic()
    samples: list[dict[str, Any]] = []
    temp_available = True
    while True:
        snap = query_gpu_snapshot_once()
        other = query_gpu_compute_apps()
        if snap["temp_C"] is None:
            temp_available = False
        raw_u = snap["gpu_busy_pct"]
        gr_mhz = snap["graphics_mhz"]
        norm_u = (
            raw_u * (gr_mhz / 1252.0)
            if (raw_u is not None and gr_mhz is not None and gr_mhz > 0)
            else raw_u
        )
        samples.append(
            {
                "t": time.monotonic() - t0,
                "raw_util": raw_u,
                "norm_util": norm_u,
                "power_W": snap["power_W"],
                "temp_C": snap["temp_C"],
                "other_n": len(other),
            }
        )
        req_window = window_s if temp_available else 120
        if len(samples) >= req_window:
            tail = samples[-req_window:]
            raw_utils = [s["raw_util"] for s in tail if s["raw_util"] is not None]
            norm_utils = [s["norm_util"] for s in tail if s["norm_util"] is not None]
            pwrs = [s["power_W"] for s in tail if s["power_W"] is not None]
            avg_raw = sum(raw_utils) / len(raw_utils) if raw_utils else 100.0
            avg_norm = sum(norm_utils) / len(norm_utils) if norm_utils else 100.0
            avg_pwr = sum(pwrs) / len(pwrs) if pwrs else None
            no_other = all(s["other_n"] == 0 for s in tail)
            pwr_ok = (avg_pwr is None) or (avg_pwr <= 12.0)
            temp_ok = True
            if temp_available and baseline_temp_c is not None:
                cur_t = tail[-1]["temp_C"]
                temp_ok = cur_t is not None and abs(cur_t - baseline_temp_c) <= temp_tol_c
            if avg_norm <= max_avg_util_pct and pwr_ok and no_other and temp_ok:
                return True, {
                    "waited_s": round(time.monotonic() - t0, 2),
                    "avg_norm_util_pct": round(avg_norm, 2),
                    "avg_raw_util_pct": round(avg_raw, 2),
                    "avg_power_W": round(avg_pwr, 2) if avg_pwr is not None else None,
                    "temp_C": tail[-1]["temp_C"],
                    "baseline_temp_C": baseline_temp_c,
                    "temp_sensor_available": temp_available,
                    "other_compute_apps": 0,
                }
        if time.monotonic() - t0 >= max_wait_s:
            return False, {
                "waited_s": round(time.monotonic() - t0, 2),
                "last_sample": samples[-1] if samples else None,
                "reason": "idle_gate_timeout_15min",
            }
        time.sleep(1.0)


class PersistentGpuSampler:
    """Single looping `nvidia-smi -l 1` process writing schema-compliant `gpu` JSONL rows."""

    def __init__(self, out_path: Path, common: dict[str, Any], target_pid: int) -> None:
        self.out_path = out_path
        self.common = dict(common)
        self.target_pid = target_pid
        self.freq = qpc_freq()
        self._seq = 0
        self._fh = out_path.open("w", encoding="utf8", newline="\n")
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.sample_count = 0

    def start(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=" + ",".join(GPU_QUERY_FIELDS),
            "--format=csv,noheader,nounits",
            "-l",
            "1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf8",
            errors="replace",
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _emit_line(self, parts: list[str], phase: str, other_apps: list[dict[str, Any]] | None) -> None:
        if len(parts) < len(GPU_QUERY_FIELDS):
            return
        t_qpc = qpc_now()
        self._seq += 1
        self.sample_count += 1
        reasons: dict[str, str] = {
            "request_id": "process_level_1hz_gpu_sample",
            "pcie_rx_kBps": "not_exposed_by_nvidia_smi_query_gpu_wddm",
            "pcie_tx_kBps": "not_exposed_by_nvidia_smi_query_gpu_wddm",
        }
        g_mhz = _parse_nv_float(parts[0])
        sm_mhz = _parse_nv_float(parts[1])
        m_mhz = _parse_nv_float(parts[2])
        temp_c = _parse_nv_float(parts[3])
        pwr_w = _parse_nv_float(parts[4])
        plim_w = _parse_nv_float(parts[5])
        g_busy = _parse_nv_float(parts[6])
        m_busy = _parse_nv_float(parts[7])
        pstate = parts[8].strip() if "N/A" not in parts[8] and "Not Supported" not in parts[8] else None
        clk_r = parts[9].strip() if "N/A" not in parts[9] and "Not Supported" not in parts[9] else None
        pcie_gw = (
            f"Gen{parts[10].strip()}x{parts[11].strip()}"
            if "N/A" not in parts[10] and "N/A" not in parts[11]
            else None
        )
        v_used = _parse_nv_mib_to_bytes(parts[12])
        v_free = _parse_nv_mib_to_bytes(parts[13])
        v_tot = _parse_nv_mib_to_bytes(parts[14])

        for name, val in [
            ("graphics_mhz", g_mhz),
            ("sm_mhz", sm_mhz),
            ("mem_mhz", m_mhz),
            ("temp_C", temp_c),
            ("power_W", pwr_w),
            ("power_limit_W", plim_w),
            ("gpu_busy_pct", g_busy),
            ("mem_busy_pct", m_busy),
            ("pstate", pstate),
            ("clocks_event_reasons", clk_r),
            ("pcie_gen_width", pcie_gw),
            ("vram_used_bytes", v_used),
            ("vram_free_bytes", v_free),
            ("vram_total_bytes", v_tot),
        ]:
            if val is None:
                reasons[name] = "nvidia_smi_unsupported_or_na"
        if other_apps is None:
            reasons["other_processes_json"] = "queried_at_boundaries_only"

        rec = {
            "record": "gpu",
            "study_id": self.common["study_id"],
            "run_id": self.common["run_id"],
            "attempt_id": self.common["attempt_id"],
            "process_id": self.common["process_id"],
            "request_id": None,
            "phase": phase,
            "missing_reasons_json": json.dumps(reasons, sort_keys=True),
            "event_seq": self._seq,
            "qpc": t_qpc,
            "qpc_frequency_hz": self.freq,
            "graphics_mhz": g_mhz,
            "sm_mhz": sm_mhz,
            "mem_mhz": m_mhz,
            "temp_C": temp_c,
            "power_W": pwr_w,
            "power_limit_W": plim_w,
            "gpu_busy_pct": g_busy,
            "mem_busy_pct": m_busy,
            "pcie_rx_kBps": None,
            "pcie_tx_kBps": None,
            "pstate": pstate,
            "clocks_event_reasons": clk_r,
            "pcie_gen_width": pcie_gw,
            "other_processes_json": json.dumps(other_apps) if other_apps is not None else None,
            "vram_used_bytes": v_used,
            "vram_free_bytes": v_free,
            "vram_total_bytes": v_tot,
        }
        self._fh.write(json.dumps(rec, separators=(",", ":")) + "\n")

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        first = True
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            parts = [p.strip() for p in line.split(",")]
            if first:
                other = query_gpu_compute_apps({self.target_pid})
                self._emit_line(parts, "launch_boundary", other)
                first = False
            else:
                self._emit_line(parts, "periodic_1hz", None)

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        # Final boundary sample
        try:
            cmd = [
                "nvidia-smi",
                "--query-gpu=" + ",".join(GPU_QUERY_FIELDS),
                "--format=csv,noheader,nounits",
            ]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
            other = query_gpu_compute_apps({self.target_pid})
            self._emit_line([p.strip() for p in out.splitlines()[0].split(",")], "exit_boundary", other)
        except Exception:
            pass
        self._fh.flush()
        self._fh.close()


def collect_host_provenance(cuda_bin_dir: Path, warp_exe: Path) -> dict[str, Any]:
    """Collect hardware, OS, driver, power plan, and loaded module SHA-256 inventory."""
    gpu_info: dict[str, Any] = {}
    try:
        gpu_info = query_gpu_snapshot_once()
    except Exception as exc:
        gpu_info = {"error": str(exc)}

    power_plan = "unknown"
    try:
        pout = subprocess.check_output(
            ["powercfg", "/getactivescheme"], text=True, stderr=subprocess.DEVNULL, timeout=5
        ).strip()
        power_plan = pout
    except Exception:
        pass

    boot_id = "unknown"
    try:
        tick_ms = int(_kernel32.GetTickCount64())
        boot_epoch_s = int(time.time() - tick_ms / 1000.0)
        boot_id = f"boot_{boot_epoch_s}"
    except Exception:
        pass

    modules: dict[str, str] = {}
    if warp_exe.is_file():
        modules[warp_exe.name] = sha256_file(warp_exe)
    nvcuda = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvcuda.dll"
    if nvcuda.is_file():
        modules["nvcuda.dll"] = sha256_file(nvcuda)
    if cuda_bin_dir.is_dir():
        for name in (
            "llama-server.exe",
            "llama-server-impl.dll",
            "llama.dll",
            "llama-common.dll",
            "ggml.dll",
            "ggml-base.dll",
            "ggml-cuda.dll",
            "cudart64_12.dll",
            "cublas64_12.dll",
            "cublasLt64_12.dll",
            "libomp.dll",
        ):
            p = cuda_bin_dir / name
            if p.is_file():
                modules[name] = sha256_file(p)

    return {
        "host_boot_id": boot_id,
        "power_plan": power_plan,
        "os_driver_cuda": {
            "platform": platform.platform(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "gpu_driver": gpu_info.get("driver_version"),
            "gpu_uuid": gpu_info.get("uuid"),
        },
        "hardware": {
            "cpu_count_logical": os.cpu_count(),
            "base_cpu_mhz": query_base_cpu_mhz(),
            "gpu_name": gpu_info.get("name"),
            "gpu_vram_total_bytes": gpu_info.get("vram_total_bytes"),
            "pcie_max": gpu_info.get("pcie_max"),
            "pcie_current": gpu_info.get("pcie_gen_width"),
        },
        "loaded_modules_sha256": modules,
        "gpu_uuid": gpu_info.get("uuid"),
    }
