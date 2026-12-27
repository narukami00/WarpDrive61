"""Native Qwen4-35B-A3B vision encoder (qwen3vl_merger) running on CPU via PyTorch.

Loads Unsloth/Qwen4's official ``mmproj-F16.gguf`` (~899 MiB) directly into RAM so
all 8 GiB of GPU VRAM stay dedicated to ``warp-qwen4.exe``. Outputs exact
``[ny * nx, 2048]`` float32 visual embeddings matching llama.cpp's ``mtmd``
``mtmd_graph_qwen3vl`` (27-layer ViT + 2D Vision RoPE + 2x2 spatial merger MLP,
no DeepStack layers).
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import struct
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_MMPROJ_CANDIDATES = (
    Path(r"F:\AI Models\WarpDrive-Vision\Qwen4-35B-A3B\mmproj-F16.gguf"),
    Path(__file__).resolve().parent / "mmproj-F16.gguf",
)

# Default vision token budget per image: 576 merged tokens ~= 768x768 px (~1.5-2.5s CPU).
DEFAULT_MAX_TOKENS = 576
DEFAULT_MIN_TOKENS = 64
CACHE_LIMIT = 24
DISK_CACHE_LIMIT = 128
DISK_CACHE_MAGIC = b"W4VE"
DEFAULT_DISK_CACHE_DIR = Path(__file__).resolve().parent / "target" / "vision_cache"


def _resolve_disk_cache(cache_dir: str | Path | bool | None) -> Path | None:
    if cache_dir is False or cache_dir == "":
        return None
    if cache_dir is not None and cache_dir is not True:
        return Path(cache_dir)
    env = os.environ.get("WARP_Q4_VISION_CACHE_DIR")
    if env is not None:
        cleaned = env.strip()
        if not cleaned or cleaned.lower() in ("0", "off", "false", "none"):
            return None
        return Path(cleaned)
    return DEFAULT_DISK_CACHE_DIR


def default_mmproj_path() -> Path | None:
    env = os.environ.get("WARP_Q4_MMPROJ", "").strip()
    if env:
        p = Path(env)
        return p if p.is_file() else None
    for cand in DEFAULT_MMPROJ_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _read_gguf(path: Path) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]], int]:
    """Parse GGUF header -> (metadata, tensors[name] = (dims_ggml, ggml_type, rel_offset), data_offset)."""
    fmts = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }

    def read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    def read_val(f, t: int):
        if t in fmts:
            fmt = fmts[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if t == 8:
            return read_str(f)
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            return [read_val(f, et) for _ in range(ln)]
        raise ValueError(f"Unsupported GGUF value type {t}")

    with open(path, "rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path}")
        meta: dict[str, Any] = {}
        for _ in range(nkv):
            k = read_str(f)
            t = struct.unpack("<I", f.read(4))[0]
            meta[k] = read_val(f, t)
        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(nt):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, off)
        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_offset = (pos + align - 1) // align * align
    return meta, tensors, data_offset


def smart_resize(
    width: int,
    height: int,
    factor: int = 32,
    min_pixels: int = DEFAULT_MIN_TOKENS * 32 * 32,
    max_pixels: int = DEFAULT_MAX_TOKENS * 32 * 32,
) -> tuple[int, int]:
    """Exact Qwen3VL smart_resize matching llama.cpp's mtmd_image_preprocessor_qwen3vl."""
    h = float(height)
    w = float(width)
    h_bar = int(round(h / factor)) * factor
    w_bar = int(round(w / factor)) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = int(math.floor(h / beta / factor)) * factor
        w_bar = int(math.floor(w / beta / factor)) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / max(1.0, h * w))
        h_bar = int(math.ceil(h * beta / factor)) * factor
        w_bar = int(math.ceil(w * beta / factor)) * factor
    return max(factor, w_bar), max(factor, h_bar)


class Qwen4VisionEncoder:
    """CPU PyTorch implementation of Qwen4-35B-A3B's qwen3vl_merger vision encoder."""

    def __init__(
        self,
        mmproj_path: str | Path,
        threads: int | None = None,
        cache_dir: str | Path | bool | None = None,
    ):
        import torch

        self.path = Path(mmproj_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"mmproj not found: {self.path}")
        if threads is None:
            threads = max(1, min(4, (os.cpu_count() or 4)))
        torch.set_num_threads(threads)
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int], tuple[np.ndarray, int, int]] = OrderedDict()
        self._disk_dir = _resolve_disk_cache(cache_dir)
        st = self.path.stat()
        self._model_fp = hashlib.sha256(
            f"{self.path.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8")
        ).hexdigest()[:8]

        t0 = time.monotonic()
        meta, tensors, data_offset = _read_gguf(self.path)
        self.patch_size = int(meta.get("clip.vision.patch_size", 16))
        self.merge_size = int(meta.get("clip.vision.spatial_merge_size", 2))
        self.n_embd = int(meta.get("clip.vision.embedding_length", 1152))
        self.n_head = int(meta.get("clip.vision.attention.head_count", 16))
        self.d_head = self.n_embd // self.n_head
        self.n_layer = int(meta.get("clip.vision.block_count", 27))
        self.proj_dim = int(meta.get("clip.vision.projection_dim", 2048))
        self.eps = float(meta.get("clip.vision.attention.layer_norm_epsilon", 1e-6))
        self.mean = [float(x) for x in meta.get("clip.vision.image_mean", [0.5, 0.5, 0.5])]
        self.std = [float(x) for x in meta.get("clip.vision.image_std", [0.5, 0.5, 0.5])]
        deepstack = meta.get("clip.vision.is_deepstack_layers", [])
        if any(deepstack):
            raise ValueError("DeepStack layers are not supported by this encoder")

        # Memory-map the file once and load weights into float32/bfloat16 tensors.
        raw = np.memmap(self.path, mode="r")

        def load(name: str, dtype=torch.float32) -> torch.Tensor:
            dims_ggml, ttype, rel_off = tensors[name]
            # GGML dims are reversed relative to C/PyTorch row-major order.
            shape = tuple(int(d) for d in reversed(dims_ggml))
            n = 1
            for d in shape:
                n *= d
            start = data_offset + rel_off
            if ttype == 0:  # F32
                arr = np.frombuffer(raw[start : start + n * 4], dtype=np.float32).reshape(shape)
                return torch.from_numpy(arr.copy()).to(dtype)
            if ttype == 1:  # F16
                arr = np.frombuffer(raw[start : start + n * 2], dtype=np.float16).reshape(shape)
                return torch.from_numpy(arr.copy()).to(dtype)
            raise ValueError(f"Unsupported tensor type {ttype} for {name}")

        # Temporal Conv3D (kt=2) for static images = sum of both Conv2D kernels.
        w0 = load("v.patch_embd.weight", torch.float32)
        if "v.patch_embd.weight.1" in tensors:
            w1 = load("v.patch_embd.weight.1", torch.float32)
            self.patch_w = (w0 + w1).contiguous()
        else:
            self.patch_w = w0.contiguous()
        self.patch_b = load("v.patch_embd.bias", torch.float32)

        pos = load("v.position_embd.weight", torch.float32)  # [2304, 1152]
        side = int(round(math.sqrt(pos.shape[0])))
        assert side * side == pos.shape[0]
        # [1, 1152, side, side] for F.interpolate(bilinear, align_corners=True)
        self.pos_grid = pos.reshape(side, side, self.n_embd).permute(2, 0, 1).unsqueeze(0).contiguous()

        self.blocks = []
        for il in range(self.n_layer):
            p = f"v.blk.{il}"
            self.blocks.append({
                "ln1_w": load(f"{p}.ln1.weight"),
                "ln1_b": load(f"{p}.ln1.bias"),
                "qkv_w": load(f"{p}.attn_qkv.weight"),
                "qkv_b": load(f"{p}.attn_qkv.bias"),
                "o_w": load(f"{p}.attn_out.weight"),
                "o_b": load(f"{p}.attn_out.bias"),
                "ln2_w": load(f"{p}.ln2.weight"),
                "ln2_b": load(f"{p}.ln2.bias"),
                "up_w": load(f"{p}.ffn_up.weight"),
                "up_b": load(f"{p}.ffn_up.bias"),
                "down_w": load(f"{p}.ffn_down.weight"),
                "down_b": load(f"{p}.ffn_down.bias"),
            })
        self.post_ln_w = load("v.post_ln.weight")
        self.post_ln_b = load("v.post_ln.bias")
        self.mm0_w = load("mm.0.weight")
        self.mm0_b = load("mm.0.bias")
        self.mm2_w = load("mm.2.weight")
        self.mm2_b = load("mm.2.bias")

        # 2D Vision RoPE inverse frequencies (theta=10000, d_head/4 = 18 per axis)
        half_rot = self.d_head // 4
        self.inv_freq = 10000.0 ** (-torch.arange(0, half_rot, dtype=torch.float32) / float(half_rot))
        self.load_seconds = time.monotonic() - t0
        del raw

    def preprocess(
        self,
        image: Image.Image,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        min_tokens: int = DEFAULT_MIN_TOKENS,
        exact_size: tuple[int, int] | None = None,
    ) -> tuple[Any, int, int]:
        """Resize & normalize a PIL image -> (tensor [1, 3, H, W], nx_merged, ny_merged)."""
        import torch

        rgb = image.convert("RGB")
        factor = self.patch_size * self.merge_size
        if exact_size is not None:
            tw, th = exact_size
            assert tw % factor == 0 and th % factor == 0
        else:
            tw, th = smart_resize(
                rgb.width,
                rgb.height,
                factor=factor,
                min_pixels=min_tokens * factor * factor,
                max_pixels=max_tokens * factor * factor,
            )
        if (rgb.width, rgb.height) != (tw, th):
            rgb = rgb.resize((tw, th), Image.Resampling.BICUBIC)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        for c in range(3):
            arr[..., c] = (arr[..., c] - self.mean[c]) / self.std[c]
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
        return tensor, tw // factor, th // factor

    def encode_tensor(self, img_tensor, nx: int, ny: int) -> np.ndarray:
        """Encode normalized [1, 3, H, W] tensor -> contiguous float32 [ny * nx, 2048]."""
        import torch
        import torch.nn.functional as F

        m = self.merge_size
        py, px = ny * m, nx * m
        n_pos = py * px
        with torch.inference_mode():
            # Conv3D temporal merge (kt=2) on static image
            x = F.conv2d(img_tensor, self.patch_w, self.patch_b, stride=self.patch_size)
            # [1, C, py, px] -> [ny, nx, m(dy), m(dx), C] -> [n_pos, C]
            x = x.squeeze(0).permute(1, 2, 0).reshape(ny, m, nx, m, self.n_embd)
            x = x.permute(0, 2, 1, 3, 4).reshape(n_pos, self.n_embd)

            # Resize absolute position embeddings with bilinear align_corners=True
            if self.pos_grid.shape[2] == py and self.pos_grid.shape[3] == px:
                pos = self.pos_grid
            else:
                pos = F.interpolate(self.pos_grid, size=(py, px), mode="bilinear", align_corners=True)
            pos = pos.squeeze(0).permute(1, 2, 0).reshape(ny, m, nx, m, self.n_embd)
            pos = pos.permute(0, 2, 1, 3, 4).reshape(n_pos, self.n_embd)
            x = x + pos

            # 2D Vision RoPE coordinates in exact 2x2 merged block order
            ty = torch.arange(ny, dtype=torch.float32)
            tx = torch.arange(nx, dtype=torch.float32)
            dy = torch.arange(m, dtype=torch.float32)
            dx = torch.arange(m, dtype=torch.float32)
            gy, gx, ldy, ldx = torch.meshgrid(ty, tx, dy, dx, indexing="ij")
            y_pos = (gy * m + ldy).reshape(n_pos)
            x_pos = (gx * m + ldx).reshape(n_pos)
            angles = torch.cat([y_pos[:, None] * self.inv_freq[None, :], x_pos[:, None] * self.inv_freq[None, :]], dim=-1)
            cos = angles.cos().unsqueeze(1)  # [n_pos, 1, d_head/2]
            sin = angles.sin().unsqueeze(1)
            half = self.d_head // 2

            for blk in self.blocks:
                h = F.layer_norm(x, (self.n_embd,), blk["ln1_w"], blk["ln1_b"], self.eps)
                qkv = F.linear(h, blk["qkv_w"], blk["qkv_b"])
                q, k, v = qkv.split(self.n_embd, dim=-1)
                q = q.reshape(n_pos, self.n_head, self.d_head)
                k = k.reshape(n_pos, self.n_head, self.d_head)
                v = v.reshape(n_pos, self.n_head, self.d_head)
                q0, q1 = q[..., :half], q[..., half:]
                k0, k1 = k[..., :half], k[..., half:]
                q = torch.cat([q0 * cos - q1 * sin, q0 * sin + q1 * cos], dim=-1)
                k = torch.cat([k0 * cos - k1 * sin, k0 * sin + k1 * cos], dim=-1)
                # [1, n_head, n_pos, d_head]
                attn = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                )
                attn = attn.squeeze(0).transpose(0, 1).reshape(n_pos, self.n_embd)
                x = x + F.linear(attn, blk["o_w"], blk["o_b"])

                h = F.layer_norm(x, (self.n_embd,), blk["ln2_w"], blk["ln2_b"], self.eps)
                ffn = F.linear(F.gelu(F.linear(h, blk["up_w"], blk["up_b"]), approximate="tanh"), blk["down_w"], blk["down_b"])
                x = x + ffn

            x = F.layer_norm(x, (self.n_embd,), self.post_ln_w, self.post_ln_b, self.eps)
            x = x.reshape(ny * nx, self.n_embd * m * m)
            x = F.linear(F.gelu(F.linear(x, self.mm0_w, self.mm0_b), approximate="tanh"), self.mm2_w, self.mm2_b)
            return np.ascontiguousarray(x.numpy(), dtype=np.float32)

    def _disk_path(self, sha: str, max_tokens: int) -> Path | None:
        if self._disk_dir is None:
            return None
        return self._disk_dir / f"{self._model_fp}_{sha}_{max_tokens}.bin"

    def _disk_load(self, sha: str, max_tokens: int) -> tuple[np.ndarray, int, int] | None:
        path = self._disk_path(sha, max_tokens)
        if path is None:
            return None
        try:
            raw = path.read_bytes()
        except OSError:
            return None
        if len(raw) < 16 or raw[:4] != DISK_CACHE_MAGIC:
            return None
        nx, ny, proj_dim = struct.unpack("<III", raw[4:16])
        if nx < 1 or ny < 1 or proj_dim != self.proj_dim:
            return None
        expected = 16 + nx * ny * proj_dim * 4
        if len(raw) != expected:
            return None
        emb = np.frombuffer(raw, dtype="<f4", offset=16).reshape(nx * ny, proj_dim).copy()
        try:
            os.utime(path, None)
        except OSError:
            pass
        return emb, nx, ny

    def _disk_save(self, sha: str, max_tokens: int, emb: np.ndarray, nx: int, ny: int) -> None:
        path = self._disk_path(sha, max_tokens)
        if path is None or self._disk_dir is None:
            return
        try:
            self._disk_dir.mkdir(parents=True, exist_ok=True)
            header = DISK_CACHE_MAGIC + struct.pack("<III", nx, ny, self.proj_dim)
            payload = np.ascontiguousarray(emb, dtype="<f4").tobytes()
            tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
            try:
                tmp.write_bytes(header + payload)
                os.replace(tmp, path)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            entries = sorted(
                self._disk_dir.glob("*.bin"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            )
            excess = len(entries) - DISK_CACHE_LIMIT
            for old in entries[: max(0, excess)]:
                try:
                    old.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def encode_bytes(
        self,
        raw_bytes: bytes,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> tuple[np.ndarray, int, int, str]:
        """Encode encoded image bytes (PNG/JPEG/WebP) with RAM + disk LRU caching.

        Returns ``(embeddings_f32[ny*nx, 2048], nx, ny, sha16)``.
        """
        sha = hashlib.sha256(raw_bytes).hexdigest()[:16]
        key = (sha, max_tokens)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                emb, nx, ny = cached
                return emb, nx, ny, sha
        disk_hit = self._disk_load(sha, max_tokens)
        if disk_hit is not None:
            emb, nx, ny = disk_hit
            with self._lock:
                self._cache[key] = (emb, nx, ny)
                self._cache.move_to_end(key)
                while len(self._cache) > CACHE_LIMIT:
                    self._cache.popitem(last=False)
            return emb, nx, ny, sha
        img = Image.open(io.BytesIO(raw_bytes))
        tensor, nx, ny = self.preprocess(img, max_tokens=max_tokens)
        with self._lock:
            # Double-check after releasing lock for PIL decode
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                emb, nx, ny = cached
                return emb, nx, ny, sha
            emb = self.encode_tensor(tensor, nx, ny)
            self._cache[key] = (emb, nx, ny)
            while len(self._cache) > CACHE_LIMIT:
                self._cache.popitem(last=False)
        self._disk_save(sha, max_tokens, emb, nx, ny)
        return emb, nx, ny, sha

    def encode_path(self, path: str | Path, max_tokens: int = DEFAULT_MAX_TOKENS) -> tuple[np.ndarray, int, int, str]:
        return self.encode_bytes(Path(path).read_bytes(), max_tokens=max_tokens)

    def encode_data_url(self, url: str, max_tokens: int = DEFAULT_MAX_TOKENS) -> tuple[np.ndarray, int, int, str]:
        if url.startswith("data:"):
            head, _, payload = url.partition(",")
            if ";base64" in head:
                return self.encode_bytes(base64.b64decode(payload), max_tokens=max_tokens)
            return self.encode_bytes(payload.encode("utf-8"), max_tokens=max_tokens)
        p = Path(url)
        if p.is_file():
            return self.encode_path(p, max_tokens=max_tokens)
        raise ValueError(f"Unsupported image_url (expected data: URI or local file): {url[:64]}")


_SINGLETON_LOCK = threading.Lock()
_SINGLETON: Qwen4VisionEncoder | None = None
_SINGLETON_FAILED = False


def get_encoder(mmproj_path: str | Path | None = None) -> Qwen4VisionEncoder | None:
    global _SINGLETON, _SINGLETON_FAILED
    if _SINGLETON is not None:
        return _SINGLETON
    if _SINGLETON_FAILED and mmproj_path is None:
        return None
    with _SINGLETON_LOCK:
        if _SINGLETON is not None:
            return _SINGLETON
        path = Path(mmproj_path) if mmproj_path is not None else default_mmproj_path()
        if path is None or not path.is_file():
            _SINGLETON_FAILED = True
            return None
        _SINGLETON = Qwen4VisionEncoder(path)
        return _SINGLETON


if __name__ == "__main__":
    import sys

    mm = default_mmproj_path()
    assert mm is not None, "mmproj-F16.gguf not found"
    enc = Qwen4VisionEncoder(mm)
    print(f"Loaded {mm.name} in {enc.load_seconds:.2f}s (layers={enc.n_layer}, embd={enc.n_embd}, proj={enc.proj_dim})")
    if len(sys.argv) > 1:
        t0 = time.monotonic()
        emb, nx, ny, sha = enc.encode_path(sys.argv[1])
        dt = time.monotonic() - t0
        print(f"Encoded {sys.argv[1]} -> grid={nx}x{ny} ({nx*ny} tok), shape={emb.shape}, sha={sha}, time={dt:.2f}s")
        print(f"  mean={emb.mean():.5f} std={emb.std():.5f} min={emb.min():.4f} max={emb.max():.4f}")
        print(f"  tok0[:8]={np.round(emb[0, :8], 5).tolist()}")
