"""Check local prefill across the 512-token boundary and 768-slot wraparound."""
import ctypes as c
from math import exp
from random import Random
from struct import pack
from micro import U, alloc, call, test, w, x, y

D = 256
RING = 768
PERIOD = 19
BATCH = 256
rng = Random(92)


def vector():
    return [rng.randrange(-16, 17) / 32 for _ in range(D)]


def write(ptr, data):
    call('MemcpyHtoD_v2', U(ptr), data, U(len(data)))


records = [[vector() for _ in range(4)] for _ in range(PERIOD)]
rows = [b''.join(pack('<256e', *v) for v in entry) for entry in records]
queries = [vector() for _ in range(8 * BATCH)]
write(x, b''.join(pack('<256f', *q) for q in queries))
state = alloc(4 * BATCH * 2207)
scores = alloc(4 * 8 * BATCH * 576)


def check(start):
    slots = [bytes(2048)] * RING
    for i in range(max(0, start-511), start+BATCH):
        slots[i % RING] = rows[i % PERIOD]
    write(w, b''.join(slots))
    write(state, b''.join(pack('<II', 0, start+i) + bytes(8820) for i in range(BATCH)))
    test('local_scores', 9, BATCH//8, 128, state, x, w, scores, reps=1)
    test('soft_local', 8*BATCH, 1, 192, scores, reps=1)
    test('local_values', 4, BATCH//8, 128, state, scores, w, y, reps=1)
    actual = (c.c_float * (BATCH*8*D))()
    call('MemcpyDtoH_v2', actual, U(y), U(c.sizeof(actual)))
    worst = 0
    for i in (0, 1, 7, 14, 15, 16, 17, 63, 127, 128, 240, 255):
        end = start+i+1
        first = max(0, end-512)
        for h in range(8):
            q = queries[8*i+h]
            k = h//4
            weights = [exp(sum(a*b for a,b in zip(q, item[k]))) *
                       ((end+PERIOD-1-j)//PERIOD - (first+PERIOD-1-j)//PERIOD)
                       for j,item in enumerate(records)]
            z = sum(weights)
            for d in (0,1,7,15,30,63,64,151,211,255):
                expected = sum(p*entry[2+k][d] for p,entry in zip(weights,records))/z
                delta = abs(actual[(8*i+h)*D+d] - expected)
                assert delta < 2e-5, (start, i, h, d, delta, expected)
                worst = max(worst, delta)
    print(f'local positions {start}..{start+BATCH-1}   max absolute error {worst:.3g}')


for pos in (0, 501, 749, 8192, 99952):
    check(pos)

