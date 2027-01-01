"""SSD prefix cache inspector, pinning, and eviction for WarpDrive61.

Mirrors the on-disk layout defined in ``src/worker/cache.rs``:
- Directory: ``WARP_Q4_CACHE_DIR`` (if non-empty) else ``%LOCALAPPDATA%\\WarpDrive61``,
  with subdirectory ``prefix-v1``.
- Limit: ``WARP_Q4_CACHE_MIB`` (default 4096 MiB, clamped to 65536 MiB).
- Files per slot ``0..11``: ``slot-{i}.snap``, ``slot-{i}.kv``, optional
  ``slot-{i}.prev``, and optional pin marker ``slot-{i}.pin``.
"""
from __future__ import annotations

import os
import struct
import tempfile
from pathlib import Path
from typing import Any

SLOTS = 12
HEADER_SIZE = 128
MIB = 1 << 20
DEFAULT_LIMIT_MIB = 4096
BUDGETS = (4096, 6144, 8192, 12288, 16384)
MAX_LIMIT_MIB = 65536
SUBDIR = "prefix-v1"


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve the ``prefix-v1`` cache directory matching ``src/worker/cache.rs``."""
    if cache_dir is not None:
        return Path(cache_dir)
    env_dir = os.environ.get("WARP_Q4_CACHE_DIR", "").strip()
    if env_dir:
        base = Path(env_dir)
    else:
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if not local_app_data:
            raise FileNotFoundError("LOCALAPPDATA is not set and WARP_Q4_CACHE_DIR is empty")
        base = Path(local_app_data) / "WarpDrive61"
    return base / SUBDIR


def resolve_limit_mib(cache_dir=None) -> int:
    """Return configured cache limit in MiB matching ``src/worker/cache.rs``."""
    raw = os.environ.get("WARP_Q4_CACHE_MIB", "").strip()
    if not raw:
        try:
            with (resolve_cache_dir(cache_dir) / "limit-mib").open("rb") as fp:
                data = fp.read(17).strip()
            if data.isdigit() and len(data) <= 16 and int(data) in BUDGETS:
                return int(data)
        except OSError:
            pass
        return DEFAULT_LIMIT_MIB
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_LIMIT_MIB
    if value < 0:
        return DEFAULT_LIMIT_MIB
    return min(value, MAX_LIMIT_MIB)


def _validate_slot(slot: Any) -> int:
    if isinstance(slot, bool) or not isinstance(slot, int):
        raise ValueError(f"Invalid slot index: {slot!r}")
    if not (0 <= slot < SLOTS):
        raise ValueError(f"Slot index out of range (0..{SLOTS - 1}): {slot}")
    return slot


def parse_slot_header(raw_128_bytes: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Parse a 128-byte ``slot-{i}.snap`` header matching ``Entry::header()``.

    Layout:
      [0..32]    tag    (sha256)
      [32..64]   base   (sha256)
      [64..96]   tail   (sha256)
      [96..100]  len    (u32 LE)
      [100..104] skip   (u32 LE)
      [104..108] pos    (u32 LE)
      [108..112] sum    (u32 LE)
      [112..120] bytes  (u64 LE, KV bytes)
      [120..124] crc    (u32 LE)
      [124]      shared (u8)
    """
    buf = bytes(raw_128_bytes)
    if len(buf) < HEADER_SIZE:
        raise ValueError(f"Header too short: expected {HEADER_SIZE} bytes, got {len(buf)}")
    tag = buf[0:32]
    base = buf[32:64]
    tail = buf[64:96]
    length, skip, pos, checksum = struct.unpack_from("<IIII", buf, 96)
    kv_bytes, header_crc, shared = struct.unpack_from("<QIB", buf, 112)
    return {
        "tag": tag.hex(),
        "base": base.hex(),
        "tail": tail.hex(),
        "len": length,
        "skip": skip,
        "pos": pos,
        "sum": checksum,
        "kvBytes": kv_bytes,
        "crc": header_crc,
        "shared": shared != 0,
    }


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def list_slots(cache_dir: str | Path | None = None) -> dict[str, Any]:
    """Inspect all ``slot-0..11`` entries in the SSD prefix cache directory."""
    try:
        root = resolve_cache_dir(cache_dir)
    except FileNotFoundError:
        return {
            "dir": "",
            "limitMiB": resolve_limit_mib(),
            "totalBytes": 0,
            "slotCount": 0,
            "slots": [],
        }

    slots: list[dict[str, Any]] = []
    total_all = 0

    if root.is_dir():
        for i in range(SLOTS):
            snap_path = root / f"slot-{i}.snap"
            if not snap_path.is_file():
                continue
            try:
                with snap_path.open("rb") as fh:
                    raw = fh.read(HEADER_SIZE)
                header = parse_slot_header(raw)
                st = snap_path.stat()
            except (OSError, ValueError):
                continue

            kv_path = root / f"slot-{i}.kv"
            prev_path = root / f"slot-{i}.prev"
            pin_path = root / f"slot-{i}.pin"

            snap_size = st.st_size
            kv_file_size = _file_size(kv_path)
            prev_size = _file_size(prev_path)
            slot_total = snap_size + kv_file_size + prev_size
            total_all += slot_total

            slots.append(
                {
                    "slot": i,
                    "tokens": header["pos"],
                    "kvBytes": header["kvBytes"],
                    "totalBytes": slot_total,
                    "shared": header["shared"],
                    "pinned": pin_path.exists(),
                    "hasPrev": prev_path.is_file(),
                    "modifiedAt": st.st_mtime,
                    "tagPrefix": header["tag"][:12],
                }
            )

    slots.sort(key=lambda item: (item["pinned"], item["modifiedAt"]), reverse=True)
    return {
        "dir": str(root),
        "limitMiB": resolve_limit_mib(root),
        "budgetsMiB": [] if os.getenv("WARP_Q4_CACHE_MIB") else list(BUDGETS),
        "totalBytes": total_all,
        "slotCount": len(slots),
        "slots": slots,
    }


def set_budget(mib: int, cache_dir=None) -> dict[str, Any]:
    """Update the cap for subsequent saves without clearing any slots."""
    if os.getenv("WARP_Q4_CACHE_MIB"):
        raise ValueError("WARP_Q4_CACHE_MIB overrides the saved budget.")
    if type(mib) is not int or mib not in BUDGETS:
        raise ValueError("Unsupported SSD cache budget")
    root = resolve_cache_dir(cache_dir)
    if list_slots(root)["totalBytes"] > mib * MIB:
        raise ValueError("Clear unneeded slots before lowering the budget below current usage.")
    _atomic_marker(root / "limit-mib", str(mib).encode("ascii"))
    return list_slots(root)


def _atomic_marker(pin_path: Path, payload: bytes) -> None:
    pin_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".pin-", dir=str(pin_path.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, pin_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def toggle_pin(
    slot: int,
    pinned: bool | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Pin or unpin a cache slot via an atomic ``slot-{slot}.pin`` marker file."""
    idx = _validate_slot(slot)
    root = resolve_cache_dir(cache_dir)
    snap_path = root / f"slot-{idx}.snap"
    if not snap_path.is_file():
        raise FileNotFoundError(f"Cache slot {idx} does not exist")

    pin_path = root / f"slot-{idx}.pin"
    target = (not pin_path.exists()) if pinned is None else bool(pinned)
    if target:
        _atomic_marker(pin_path, b"1")
    else:
        pin_path.unlink(missing_ok=True)
    return list_slots(cache_dir=root)


def evict_slot(
    slot: int,
    cache_dir: str | Path | None = None,
    *,
    busy: bool = False,
) -> dict[str, Any]:
    """Delete ``slot-{slot}.{snap,kv,prev,pin}`` unless the worker is busy."""
    if busy:
        raise ValueError("Cannot evict cache slot while worker is busy")
    idx = _validate_slot(slot)
    root = resolve_cache_dir(cache_dir)
    for ext in ("snap", "kv", "prev", "pin"):
        (root / f"slot-{idx}.{ext}").unlink(missing_ok=True)
    return list_slots(cache_dir=root)
