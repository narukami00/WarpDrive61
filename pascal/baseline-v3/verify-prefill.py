"""Compare the large-batch DP4A kernels with independent scalar dot products."""
import ctypes as c
from random import Random
from struct import pack
from micro import U, call, test, w, x, y

rng = Random(61)


def write(ptr, data):
    call('MemcpyHtoD_v2', U(ptr), data, U(len(data)))


def check(bits, n, rows, batch):
    # Exact binary scalings keep all intermediate values representable in FP32.
    data = rng.randbytes(n * rows * (2 if bits == 4 else 3) // 4)
    if bits == 4:
        scales = [((i%9+1)/64, -(i%7)/32) for i in range(n*rows//32)]
        raw = b''.join(pack('<ee', *p) for p in scales)
    else:
        scales = [(i%9-4)/64 for i in range(n*rows//16)]
        raw = pack(f'<{len(scales)}e', *scales)
    write(w, data + raw)
    inputs = []
    for j in range(batch):
        v = [rng.randrange(-12, 13) for _ in range(n)]
        inputs.append(v)
        payload = pack(f'<{n}b', *v)
        payload += b''.join(pack('<ff', 0.125, sum(v[i:i+32])/8) for i in range(0,n,32))
        write(x+16384*j, payload)
    test(f'tile{bits}_48', rows//64, batch//64, 128, w,x,y,rows,n,reps=1)
    out = (c.c_float*(rows*batch))()
    call('MemcpyDtoH_v2',out,U(y),U(c.sizeof(out)))
    for j in [0,1,11,31,59,63,batch//2,batch-1]:
        for r in [0,1,3,16,41,63,rows//2,rows-1]:
            target = 0.0
            for col, a in enumerate(inputs[j]):
                offset = r*n+col
                if bits==4:
                    group, i = divmod(offset,32)
                    u = (data[group*16+i%16] >> (i//16*4)) & 15
                    scale,bias = scales[group]
                    target += (scale*u+bias)*a/8
                else:
                    group, i = divmod(offset,16)
                    lo = (data[group*8+i%8] >> (i//8*4)) & 15
                    hi = (data[n*rows//2+group*4+i%4] >> (i//4*2)) & 3
                    target += (lo+hi*16-32)*scales[group]*a/8
            assert out[j*rows+r]==target, (bits,j,r,target,out[j*rows+r])
    print(f'PASS Q{bits}, {batch} x {n} by {rows}')


for bits, n in [(4,256),(4,2048),(4,2560),(4,4096),(4,10240),(6,2560),(6,10240)]:
    check(bits, n, 256, 256)

