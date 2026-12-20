"""Compare decode and speculative projections bit-for-bit on seeded synthetic inputs.
Run with python verify-kernels.py from the project directory after compiling CUDA.
"""
from micro import U, c, call, test, w, x, y
import random
def upload(p,v):call('MemcpyHtoD_v2',U(p),v,U(len(v)))
def read(p,n):
    a=c.create_string_buffer(n)
    call('MemcpyDtoH_v2',a,U(p),U(n))
    return a.raw
m=256
random.seed(7)
for bits,n,L in [(4,256,8),(4,2048,8),(4,2560,8),(4,4096,16),(4,10240,16),(6,2560,16),(6,10240,16)]:
    data=random.randbytes(n*m*(2 if bits==4 else 3)//4)
    data+=bytes(i%60 for i in random.randbytes(n*m//8))
    upload(w,data)
    v=random.randbytes(n)+bytes((i%30+30) if k%4==3 else i for k,i in enumerate(random.randbytes(n//4)))
    upload(x,(v+bytes(16384-len(v)))*4)
    test(f'm{bits}_{n}',m*L//128//(2 if bits==4 and n!=256 else 1),1,128,w,x,y,m,reps=2)
    a=read(y,4*m)
    test(f'v{bits}_{n}',m*L//256,1,128,w,x,y,m,reps=2)
    b=read(y,16*m)
    assert a*4==b, f'Q{bits} width {n}: verification results differ'
    print(f'PASS Q{bits} width {n}, {m} rows x 4')
