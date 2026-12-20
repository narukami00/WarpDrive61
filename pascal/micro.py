"""CUDA microbenchmarks on synthetic buffers. Times are per kernel launch."""
import ctypes as c
from pathlib import Path
import sys
lib=c.WinDLL('nvcuda')
U=c.c_uint64
def call(name,*a):
    rc=getattr(lib,'cu'+name)(*a)
    if rc:raise RuntimeError(name,rc)
def new(name,*args):
    p=U()
    call(name,c.byref(p),*args)
    return p.value
call('Init',0)
context=new('DevicePrimaryCtxRetain',0)
call('CtxSetCurrent',U(context))
binary = 'target/candidate.cubin' if '--candidate' in sys.argv else 'pascal.cubin'
if __name__ == '__main__' and 'bandwidth' in sys.argv:
    binary = 'target/bandwidth.cubin'
module = new('ModuleLoadData', Path(binary).read_bytes())
def alloc(n):
    p=new('MemAlloc_v2',U(n))
    call('MemsetD8_v2',U(p),51,U(n))
    return p
w=alloc(620<<20)
x=alloc(64<<20)
y=alloc(64<<20)
stream=U(new('StreamCreate',1))
a,b=[U(new('EventCreate',0)) for _ in range(2)]
def test(kernel,grid,blocks,threads,*args,reps=100):
    f=U(new('ModuleGetFunction',U(module),kernel.encode()))
    params=(U*len(args))(*args)
    pointers=(U*len(args))(*(c.addressof(params)+8*i for i in range(len(args))))
    def launch():call('LaunchKernel',f,grid,blocks,1,threads,1,1,0,stream,pointers,0)
    call('StreamBeginCapture_v2',stream,0)
    for _ in range(reps):launch()
    graph=U()
    call('StreamEndCapture',stream,c.byref(graph))
    instance=U(new('GraphInstantiateWithFlags',graph,U(0)))
    if reps>1:call('GraphLaunch',instance,stream)
    call('EventRecord',a,stream)
    call('GraphLaunch',instance,stream)
    call('EventRecord',b,stream)
    call('EventSynchronize',b)
    call('GraphExecDestroy',instance)
    call('GraphDestroy',graph)
    t=c.c_float()
    call('EventElapsedTime',c.byref(t),a,b)
    return t.value*1e3/reps
def report(name,grid,blocks,threads,n,m,batch,bits):
    t=test(name,grid,blocks,threads,w,x,y,m,n,reps=30 if m>100000 or batch>1 else 170)
    weight_bytes = (148 if bits == 4 else 210)/256 if batch == 1 else (.625 if bits == 4 else .875)
    print(f'{name:17} {n:5}x{m:6} {t:7.1f} us   {2*n*m*batch/t/1e6:5.2f} TOPS  {n*m*weight_bytes/t/1e3:5.1f} GB/s',flush=True)
if __name__=='__main__':
    if 'bandwidth' in sys.argv:
        from random import Random
        from statistics import median
        rng = Random(61)
        size = 512 << 20
        for offset in range(0, size, 8 << 20):
            chunk = rng.randbytes(8 << 20)
            call('MemcpyHtoD_v2', U(w + offset), chunk, U(len(chunk)))
        for block in (128, 256, 512):
            times = [test('stream_read', size // (block * 8 * 16), 1, block,
                          w, x, reps=32) for _ in range(5)]
            print(f'{block} threads, 512 MiB, median of five 32-pass runs '
                  f'{size / median(times) / 1000:.2f} GB/s')
    if 'prefill' in sys.argv:
        for bits,n,m in [(4,2560,10240),(4,10240,2560),(6,10240,2560)]:
            report(f'b{bits}_{n}',m//32,1,128,n,m,8,bits)
            for r,k in [(4,8)]:
                report(f'tile{bits}_{r}{k}',m//64,1,4096//(r*k),n,m,64,bits)
    if 'decode' in sys.argv:
        for bits,n,m,lanes in [(4,2560,10240,8),(4,10240,2560,16),(6,10240,2560,16),(6,2560,262144,16),(4,2560,2048,8),(4,2560,512,8),(4,256,2560,8)]:
            nt = 256 if n == 10240 else 128
            two = (bits == 4 and n != 256) or (bits == 6 and n == 2560)
            report(f'm{bits}_{n}',m*lanes//nt//(2 if two else 1),1,nt,n,m,1,bits)
