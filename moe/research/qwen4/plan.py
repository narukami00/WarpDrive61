"""Offline planning and preflight. No GPU, inference runtime or network access."""
import argparse
import hashlib
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path

INVENTORY = json.loads(Path(__file__).with_name("inventory.json").read_text(encoding="utf8"))
QUANTS = sorted({f["path"].split("/")[0] for f in INVENTORY["files"]})
MIB = 1 << 20
GIB = 1 << 30
# GGML type -> (name, elements per block, bytes per block)
TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 8: ("Q8_0", 32, 34),
         10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
         12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
         14: ("Q6_K", 256, 210), 20: ("IQ4_NL", 32, 18),
         23: ("IQ4_XS", 256, 136), 30: ("BF16", 1, 2)}


def shards(quant):
    pair = sorted((f for f in INVENTORY["files"] if f["path"].startswith(quant + "/")),
                  key=lambda f: f["path"])
    if len(pair) != 2:
        raise ValueError("expected a pair of shards")
    return pair


def plan():
    print("GiB             body    table   total")
    for q in sorted(QUANTS, key=lambda q: shards(q)[0]["bytes"]):
        a, b = [x["bytes"] / GIB for x in shards(q)]
        print(f"{q:14} {a:5.2f}   {b:5.2f}   {a+b:5.2f}")
    print("Position   FP16 KV MiB  pooled keys MiB   four-token blocks to score/layer")
    for n in (8192, 30000, 50000, 100000):
        blocks = (n + 3) // 4
        print(f"{n:8} {10*2*2*256*2*n/MIB:12.1f} {10*128*2*blocks/MIB:16.1f} {blocks:14}")
    print("Illustrative routed CPU weight reads, 36 CPU layers x 8 experts")
    for k in (11, 12, 13, 14):
        name, group, size = TYPES[k]
        mib = 36 * 8 * 3 * 2048 * 512 // group * size / MIB
        print(f"{name}: {mib:.1f} MiB/token, {mib*50/1024:.2f} GiB/s at 50 tok/s")


def header(f):
    """Read just the GGUF v3 directory. Skip large tokenizer arrays."""
    def take(n, skip=False):
        if n < 0 or f.tell() + n > 128 * MIB:
            raise ValueError("unexpected header size")
        if skip:
            f.seek(n, 1)
            return
        data = f.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF")
        return data

    def number(fmt):
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def string():
        return take(number("Q")).decode()

    def value(kind, count=1, skip=False):
        if kind == 8:
            if not skip:
                return string()
            for _ in range(count):
                take(number("Q"), True)
        elif kind == 9 and not skip:
            value(number("I"), number("Q"), True)
        else:
            if kind >= 13 or kind == 9:
                raise ValueError("invalid metadata type")
            fmt = "BbHhIif?xxQqd"[kind]
            if not skip:
                return number(fmt)
            take(count * struct.calcsize("<" + fmt), True)

    if take(4) != b"GGUF" or number("I") != 3:
        raise ValueError("expected GGUF v3")
    nt, nm = number("Q"), number("Q")
    meta = {}
    for _ in range(nm):
        key = string()
        meta[key] = value(number("I"))
    tensors = {}
    for _ in range(nt):
        name, rank = string(), number("I")
        if rank not in range(1, 5) or name in tensors:
            raise ValueError("invalid tensor directory")
        shape = tuple(number("Q") for _ in range(rank))
        tensors[name] = (shape, number("I"))
        number("Q")  # offset
    return meta, tensors


def prediction_blocks(meta, tensors):
    """Inventory only the trailing NextN blocks declared by this GGUF."""
    n = meta.get("qwen4exp.nextn_predict_layers", 0)
    end = meta.get("qwen4exp.block_count", 0)
    if not 0 <= n <= end or n > 64:
        raise ValueError("inconsistent prediction layer count")
    result = {}
    for i in range(end - n, end):
        sizes = Counter()
        for key, (shape, kind) in tensors.items():
            if not key.startswith(f"blk.{i}."):
                continue
            sizes["tensors"] += 1
            if kind not in TYPES:
                sizes["unknown"] += 1
                continue
            name, block, width = TYPES[kind]
            if shape[0] % block:
                raise ValueError(f"invalid block width for {key}")
            size = math.prod(shape) // block * width
            sizes[name] += size
            sizes["routed" if "_exps." in key else "other"] += size
        result[i] = sizes
    return result


def inspect(folder, quant, verify, table=None, variant="standard"):
    pair = shards(quant)
    if variant != "standard":
        if quant != "UD-Q4_K_S":
            raise ValueError("only Q4_K_S pinned for this variant")
        meta_file = Path(__file__).with_name(variant + ".json")
        pair = json.loads(meta_file.read_text(encoding="utf8"))["files"]
    tensors = {}
    for index, spec in enumerate(pair):
        path = folder / Path(spec["path"]).name
        if index and table is not None:
            path = table
        if path.stat().st_size != spec["bytes"]:
            raise ValueError(f"{path.name}: size differs from pinned revision")
        with path.open("rb") as f:
            meta, part = header(f)
            if verify:
                f.seek(0)
                if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
                    raise ValueError(f"{path.name}: checksum mismatch")
        if meta.get("split.no") != index or meta.get("split.count") != 2:
            raise ValueError("unexpected split metadata")
        if index == 0 and meta.get("general.architecture") != "qwen4exp":
            raise ValueError("unexpected architecture")
        if index == 0:
            model = meta
        if tensors.keys() & part.keys():
            raise ValueError("duplicate tensor across shards")
        tensors.update(part)
        print(path.name, len(part), "tensors")
    counts = Counter()
    for name, (shape, kind) in tensors.items():
        match = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down|gate_up)_exps\.weight", name)
        if match and int(match[1]) < 40:
            counts[(match[2], shape, kind)] += 1
    if not counts:
        raise ValueError("no recognized routed experts")
    for (role, shape, k), n in sorted(counts.items()):
        label = TYPES[k][0] if k in TYPES else f"GGML type {k}"
        expected = (512, 2048, 256) if role == "down" else (2048, 512, 256)
        reuse = k in (12, 13, 14, 23) and shape == expected and role != "gate_up"
        print(n, role, shape, label, "CPU candidate for reuse" if reuse else "needs review")
    for layer, sizes in prediction_blocks(model, tensors).items():
        print(f"NextN blk.{layer} (excluded from ordinary decode): {dict(sizes)}")
        if not sizes["unknown"]:
            print(f"Serialized prediction weights: {sizes['routed'] + sizes['other']:,} bytes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, help="directory containing both GGUF files")
    p.add_argument("--table", type=Path, help="explicit second shard path on another drive")
    p.add_argument("--variant", choices=["standard", "huihui", "swift"], default="standard")
    p.add_argument("--quant", choices=QUANTS, default="UD-Q4_K_S")
    p.add_argument("--verify", action="store_true", help="also hash both full files")
    args = p.parse_args()
    if args.verify and not args.folder:
        p.error("--verify needs --folder")
    plan()
    if args.folder:
        try:
            inspect(args.folder, args.quant, args.verify, args.table, args.variant)
        except (OSError, ValueError) as exc:
            p.error(str(exc))
