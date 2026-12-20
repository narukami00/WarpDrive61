"""Estimate the matrix and KV read budget of one greedy decode step.

This counts the runner's packed representations. It does not use file size,
predict actual DRAM transactions or time a kernel. For this Gemma GGUF only.
"""
from collections import defaultdict
from pathlib import Path
from struct import unpack

MODEL = next(Path(__file__).resolve().parent.parent.glob('llmfan46/*/*Q4_K_M.gguf'))


def u32(f):
    return unpack('<I', f.read(4))[0]


def u64(f):
    return unpack('<Q', f.read(8))[0]


def name(f):
    return f.read(u64(f)).decode('utf-8')


def skip(f, kind, count=1):
    if kind == 8:
        for _ in range(count):
            f.seek(u64(f), 1)
    elif kind == 9:
        for _ in range(count):
            skip(f, u32(f), u64(f))
    else:
        f.seek(count * (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)[kind], 1)


def matrix_sizes(compact=True):
    sizes = defaultdict(int)
    with MODEL.open('rb') as f:
        assert f.read(4) == b'GGUF' and u32(f) == 3
        n_tables, n_metadata = u64(f), u64(f)
        for _ in range(n_metadata):
            name(f)
            skip(f, u32(f))
        for _ in range(n_tables):
            key = name(f)
            dims = [u64(f) for _ in range(u32(f))]
            kind, _ = u32(f), u64(f)
            # Host-side layer embeddings are looked up a single row at a time.
            if len(dims) != 2 or key == 'per_layer_token_embd.weight':
                continue
            assert kind in (12, 14, 30), (key, dims, kind)
            label = {12: 'Q4_K', 14: 'Q6_K', 30: 'BF16'}[kind]
            if key == 'token_embd.weight':
                label += ' output'
            size = {12: 148, 14: 210, 30: 512} if compact else {12: 160, 14: 224, 30: 512}
            sizes[label] += dims[0] * dims[1] * size[kind] // 256
    return sizes


def cache_bytes(length):
    # One FP16 K and V per each of two KV heads for each layer that
    # attends. Shared KV layers read the same data again. This assumes
    # perfect reuse across query heads within a layer.
    return 2 * 2 * 2 * (7 * 512 * length + 35 * 256 * min(length, 512))


if __name__ == '__main__':
    sizes = matrix_sizes()
    for label, value in sorted(sizes.items()):
        print(f'{label:16s} {value:14,d} bytes')
    weights = sum(sizes.values())
    previous = sum(matrix_sizes(False).values())
    print(f'Packed matrices  {weights:14,d} bytes')
    print(f'Weights saved per step {previous-weights:,} bytes ({1-weights/previous:.2%})')
    print('Context    Matrix + KV (GB/step)     GB/s at 50 tokens/s')
    for length in (256, 8192, 16384, 32768, 50004, 65536, 99984):
        traffic = (weights + cache_bytes(length)) / 1e9
        print(f'{length:7d}           {traffic:7.3f}                  {traffic*50:6.1f}')

