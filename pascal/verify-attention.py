"""Compare the long-prompt attention kernels against a double-precision CPU oracle.

The cache repeats after 23 positions. Counting those entries lets us check the
exact softmax on a 100K history without requiring NumPy or a second GPU.
"""
import ctypes as c
from math import exp
from random import Random
from struct import pack
from micro import U, alloc, call, test, w, x, y

D = 512
PERIOD = 23
BATCH = 32
PITCH = 102400
STATE = 2207
rng = Random(1234)


def write(ptr, data):
    call("MemcpyHtoD_v2", U(ptr), data, U(len(data)))


def vector():
    return [rng.randrange(-16, 17) / 32 for _ in range(D)]


# Keys and values use exactly representable FP16 inputs.
records = [[vector() for _ in range(4)] for _ in range(PERIOD)]
queries = [vector() for _ in range(8 * BATCH)]
write(x, b"".join(pack("<512f", *q) for q in queries))
pages = b"".join(pack("<512e", *v) for entry in records for v in entry) * 64
for i in range(0, PITCH * 4096, len(pages)):
    write(w + i, pages[: PITCH * 4096 - i])

keys = alloc(PITCH*2048)
chunk=bytearray()
for base in range(0,64*PERIOD,64):
    for h in range(2):
        for d in range(D):
            chunk.extend(pack('<64e',*(records[(base+t)%PERIOD][h][d] for t in range(64))))
for i in range(0,PITCH*2048,len(chunk)):
    write(keys+i, bytes(chunk[:PITCH*2048-i]))
state = alloc(4 * BATCH * STATE)
scores = alloc(4 * 8 * BATCH * PITCH)
partial = alloc(4 * 8 * BATCH * PITCH // 2)


def check(start):
    write(state, b"".join(pack("<II", 0, start+i) + bytes(4 * STATE - 8)
                          for i in range(BATCH)))
    test("scores16", PITCH//128, BATCH//8, 128, state, x, keys, scores, PITCH, reps=1)
    test("soft1024", 8*BATCH, 1, 1024, state, scores, PITCH, reps=1)
    test("values16", PITCH//256, BATCH//8, 128, state, scores, w, partial, PITCH, reps=1)
    test("sumPV", 8*BATCH, 1, 512, state, partial, y, PITCH, reps=1)
    actual = (c.c_float * (BATCH*8*D))()
    call("MemcpyDtoH_v2", actual, U(y), U(c.sizeof(actual)))
    worst = 0.0
    for i in (0, 1, 7, 14, 15, 16, 17, BATCH-1):
        length = start + i + 1
        for h in range(8):
            q = queries[8*i+h]
            k = h//4
            weights = [exp(sum(a*b for a,b in zip(q, item[k]))) *
                       ((length + PERIOD-1-j)//PERIOD) for j,item in enumerate(records)]
            z = sum(weights)
            for d in (0,1,7,15,30,63,64,151,390,511):
                expected = sum(p*entry[2+k][d] for p,entry in zip(weights,records))/z
                delta = abs(actual[(8*i+h)*D+d] - expected)
                assert delta < 2e-5, (start, i, h, d, delta, expected)
                worst = max(worst, delta)
    print(f"positions {start}..{start+BATCH-1}   max absolute error {worst:.3g}")


for pos in (0, 47, 1017, 8181, 32759, 99952, PITCH-BATCH):
    check(pos)
