//! Minimal bindings to the Windows NVIDIA driver. Compute and optional cache uploads use separate streams.
use std::{
    collections::HashMap,
    ffi::{c_void, CStr, CString},
    ptr::null_mut,
};
pub type Ptr = u64;
type Handle = usize;
#[link(name = "nvcuda", kind = "raw-dylib")]
extern "system" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(d: *mut i32, n: i32) -> i32;
    fn cuDeviceGetName(s: *mut i8, n: i32, d: i32) -> i32;
    fn cuDeviceGetAttribute(a: *mut i32, k: i32, d: i32) -> i32;
    fn cuDevicePrimaryCtxRetain(h: *mut Handle, d: i32) -> i32;
    fn cuCtxSetCurrent(h: Handle) -> i32;
    fn cuGetErrorString(e: i32, s: *mut *const i8) -> i32;
    fn cuModuleLoadData(h: *mut Handle, p: *const u8) -> i32;
    fn cuModuleGetFunction(f: *mut Handle, h: Handle, s: *const i8) -> i32;
    fn cuMemAlloc_v2(p: *mut Ptr, n: usize) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuMemFree_v2(p: Ptr) -> i32;
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn cuMemHostAlloc(p: *mut *mut u8, n: usize, flags: u32) -> i32;
    fn cuMemFreeHost(p: *mut u8) -> i32;
    fn cuMemcpyDtoHAsync_v2(p: *mut u8, s: Ptr, n: usize, stream: Handle) -> i32;
    fn cuMemcpyHtoDAsync_v2(p: Ptr, s: *const u8, n: usize, stream: Handle) -> i32;
    fn cuMemsetD32Async(p: Ptr, value: u32, n: usize, stream: Handle) -> i32;
    fn cuMemcpyDtoDAsync_v2(p: Ptr, s: Ptr, n: usize, stream: Handle) -> i32;
    fn cuStreamCreate(h: *mut Handle, flags: u32) -> i32;
    fn cuStreamDestroy_v2(h: Handle) -> i32;
    fn cuStreamSynchronize(h: Handle) -> i32;
    fn cuLaunchKernel(
        f: Handle,
        x: u32,
        y: u32,
        z: u32,
        b: u32,
        by: u32,
        bz: u32,
        sm: u32,
        s: Handle,
        args: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
    fn cuStreamBeginCapture_v2(s: Handle, mode: i32) -> i32;
    fn cuStreamEndCapture(s: Handle, g: *mut Handle) -> i32;
    fn cuGraphInstantiateWithFlags(e: *mut Handle, g: Handle, flags: u64) -> i32;
    fn cuGraphDestroy(g: Handle) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuGraphExecDestroy(e: Handle) -> i32;
    fn cuGraphLaunch(e: Handle, s: Handle) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuEventCreate(e: *mut Handle, flags: u32) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuEventDestroy_v2(e: Handle) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuEventRecord(e: Handle, s: Handle) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuEventRecordWithFlags(e: Handle, s: Handle, flags: u32) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuEventSynchronize(e: Handle) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuEventElapsedTime(ms: *mut f32, start: Handle, end: Handle) -> i32;
    #[cfg(feature = "qwen4")]
    fn cuStreamWaitEvent(s: Handle, e: Handle, flags: u32) -> i32;
}
#[cfg(feature = "qwen4")]
pub struct Event(Handle);
#[cfg(feature = "qwen4")]
impl Drop for Event {
    fn drop(&mut self) {
        unsafe {
            cuEventDestroy_v2(self.0);
        }
    }
}
#[track_caller]
fn check(e: i32) {
    if e != 0 {
        unsafe {
            let mut s = std::ptr::null();
            cuGetErrorString(e, &mut s);
            assert!(!s.is_null(), "CUDA error {e}");
            panic!("CUDA {e}: {}", CStr::from_ptr(s).to_string_lossy());
        }
    }
}
const INPUT_BYTES: usize = 8208;
const RESULT_BYTES: usize = 8256;
const HOT: usize = 8192;
#[cfg(feature = "qwen4")]
const CPU_EX_OFF: usize = INPUT_BYTES + RESULT_BYTES + HOT * 4;
#[cfg(feature = "qwen4")]
const CPU_EX_BYTES: usize = 8 * 2048 * 4;
#[cfg(feature = "qwen4")]
const STAGING: usize = CPU_EX_OFF + CPU_EX_BYTES;
#[cfg(not(feature = "qwen4"))]
const STAGING: usize = INPUT_BYTES + RESULT_BYTES + HOT * 4;
// Alternating pinned buffers. Only one upload is in flight. The caller
// may checksum its source while the GPU is reading it. The next read
// fills a disjoint buffer before waiting to reuse the previous one.
#[cfg(feature = "qwen4")]
pub(crate) struct UploadPair<'g> {
    gpu: &'g Gpu,
    base: *mut u8,
    block: usize,
    offset: usize,
    pending: bool,
}

#[cfg(feature = "qwen4")]
impl<'g> UploadPair<'g> {
    pub(crate) fn new(gpu: &'g Gpu, block: usize) -> Option<Self> {
        let bytes = block.checked_mul(2)?;
        let mut base = null_mut();
        unsafe {
            let status = cuMemHostAlloc(&mut base, bytes, 0);
            if status == 2 {
                // CUDA_ERROR_OUT_OF_MEMORY: use the pageable path.
                return None;
            }
            check(status);
            std::ptr::write_bytes(base, 0, bytes);
        }
        Some(Self {
            gpu,
            base,
            block,
            offset: 0,
            pending: false,
        })
    }

    pub(crate) fn read_upload(
        &mut self,
        source: &mut impl std::io::Read,
        dst: Ptr,
        n: usize,
    ) -> std::io::Result<&[u8]> {
        assert!(n <= self.block);
        // The previous call either used the opposite half, or failed
        // before enqueuing a copy. Never alias a pending DMA for writing.
        let buf = unsafe { std::slice::from_raw_parts_mut(self.base.add(self.offset), n) };
        source.read_exact(buf)?;
        if self.pending {
            self.gpu.sync();
        }
        self.gpu.upload_async_ptr(dst, buf.as_ptr(), n);
        self.offset = self.block - self.offset;
        self.pending = true;
        Ok(buf)
    }
}

#[cfg(feature = "qwen4")]
impl Drop for UploadPair<'_> {
    fn drop(&mut self) {
        // Also drain on short reads and rejected segment boundaries.
        if self.pending {
            self.gpu.sync();
        }
        Gpu::free_pinned(self.base);
    }
}

// During a project exchange the upload of page i-1 can overlap the
// download of page i. Two alternating upload buffers, one download buffer.
// Synchronize before reversing direction on the SAME device range.
#[cfg(feature = "qwen4")]
pub(crate) struct ExchangePipe<'g> {
    gpu: &'g Gpu,
    stream: UploadStream,
    base: *mut u8,
    block: usize,
    offset: usize,
}
#[cfg(feature = "qwen4")]
impl<'g> ExchangePipe<'g> {
    pub(crate) fn new(gpu: &'g Gpu, words: usize) -> Option<Self> {
        let block = words.checked_mul(4)?;
        let mut base = null_mut();
        if unsafe { cuMemHostAlloc(&mut base, block.checked_mul(3)?, 0) } != 0 {
            return None;
        }
        Some(Self {
            gpu,
            stream: UploadStream::new(gpu.context()),
            base,
            block,
            offset: 0,
        })
    }

    pub(crate) fn exchange(&mut self, addr: Ptr, buf: &mut [f32], save: usize, load: usize) {
        let n = save.max(load);
        assert!(n <= buf.len() && n <= self.block / 4);
        // All calls use disjoint device spans, traversed exactly once.
        // The last upload references the opposite buffer until stream.sync().
        unsafe {
            let down = self.base.add(2 * self.block);
            let up = self.base.add(self.offset);
            if save != 0 {
                self.gpu.capture_dtoh_ptr(down, addr, save * 4);
            }
            if load != 0 {
                std::ptr::copy_nonoverlapping(buf.as_ptr().cast::<u8>(), up, load * 4);
            }
            self.gpu.sync();
            self.stream.sync();
            if load != 0 {
                self.stream
                    .copy_async(addr, std::slice::from_raw_parts(up, load * 4));
            }
            if save != 0 {
                std::ptr::copy_nonoverlapping(down, buf.as_mut_ptr().cast::<u8>(), save * 4);
            }
        }
        self.offset = self.block - self.offset;
    }
}

#[cfg(feature = "qwen4")]
impl Drop for ExchangePipe<'_> {
    fn drop(&mut self) {
        self.gpu.sync();
        self.stream.sync();
        Gpu::free_pinned(self.base);
    }
}

pub struct Gpu {
    context: Handle,
    staging: *mut u8,
    module: Handle,
    stream: Handle,
    funcs: HashMap<String, Handle>,
}
impl Gpu {
    pub fn new() -> Self {
        Self::from_cubin(include_bytes!("../moe.cubin"))
    }
    pub(crate) fn from_cubin(cubin: &'static [u8]) -> Self {
        unsafe {
            check(cuInit(0));
            let mut d = 0;
            check(cuDeviceGet(&mut d, 0));
            let mut name = [0; 128];
            check(cuDeviceGetName(name.as_mut_ptr(), 128, d));
            let attr = |k| {
                let mut v = 0;
                check(cuDeviceGetAttribute(&mut v, k, d));
                v
            };
            eprintln!(
                "{} sm_{}{} ({} SMs)",
                CStr::from_ptr(name.as_ptr()).to_string_lossy(),
                attr(75),
                attr(76),
                attr(16)
            );
            assert_eq!(
                (attr(75), attr(76)),
                (6, 1),
                "This build targets Pascal 6.1"
            );
            let mut ctx = 0;
            check(cuDevicePrimaryCtxRetain(&mut ctx, d));
            check(cuCtxSetCurrent(ctx));
            let mut stream = 0;
            check(cuStreamCreate(&mut stream, 1));
            let mut module = 0;
            check(cuModuleLoadData(&mut module, cubin.as_ptr()));
            let mut staging = null_mut();
            check(cuMemHostAlloc(&mut staging, STAGING, 0));
            std::ptr::write_bytes(staging, 0, STAGING);
            Self {
                context: ctx,
                staging,
                module,
                stream,
                funcs: HashMap::new(),
            }
        }
    }
    pub fn free(&self) -> usize {
        self.mem_info().0
    }
    pub fn mem_info(&self) -> (usize, usize) {
        unsafe {
            let (mut f, mut t) = (0, 0);
            check(cuMemGetInfo_v2(&mut f, &mut t));
            (f, t)
        }
    }
    pub fn alloc(&self, n: usize) -> Ptr {
        unsafe {
            let mut p = 0;
            check(cuMemAlloc_v2(&mut p, n));
            p
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn free_mem(&self, p: Ptr) {
        if p != 0 {
            unsafe { check(cuMemFree_v2(p)) }
        }
    }
    pub fn upload(&self, p: Ptr, v: &[u8]) {
        unsafe {
            check(cuMemcpyHtoDAsync_v2(p, v.as_ptr(), v.len(), self.stream));
            self.sync()
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn upload_async_ptr(&self, p: Ptr, src: *const u8, bytes: usize) {
        if bytes == 0 {
            return;
        }
        unsafe {
            check(cuMemcpyHtoDAsync_v2(p, src, bytes, self.stream));
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn alloc_pinned(&self, bytes: usize) -> *mut u8 {
        unsafe {
            let mut ptr = null_mut();
            check(cuMemHostAlloc(&mut ptr, bytes, 0));
            ptr
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn free_pinned(ptr: *mut u8) {
        if !ptr.is_null() {
            unsafe {
                let _ = cuMemFreeHost(ptr);
            }
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn capture_dtoh_ptr(&self, dst: *mut u8, src: Ptr, bytes: usize) {
        if bytes == 0 {
            return;
        }
        unsafe {
            check(cuMemcpyDtoHAsync_v2(dst, src, bytes, self.stream));
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn destroy_graph(e: Handle) {
        if e != 0 {
            unsafe {
                let _ = cuGraphExecDestroy(e);
            }
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn wait_event(&self, e: &Event) {
        unsafe { check(cuStreamWaitEvent(self.stream, e.0, 0)) }
    }
    pub fn copy(&self, dst: Ptr, src: Ptr, n: usize) {
        unsafe { check(cuMemcpyDtoDAsync_v2(dst, src, n, self.stream)) }
    }
    pub fn clear(&self, p: Ptr, n: usize) {
        unsafe { check(cuMemsetD32Async(p, 0, n, self.stream)) }
    }
    pub fn floats(&self, p: Ptr, v: &[f32]) {
        self.upload(p, unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v))
        })
    }
    pub fn read(&self, p: Ptr, v: &mut [f32]) {
        unsafe {
            check(cuMemcpyDtoHAsync_v2(
                v.as_mut_ptr().cast(),
                p,
                std::mem::size_of_val(v),
                self.stream,
            ));
            self.sync()
        }
    }
    pub fn sync(&self) {
        unsafe { check(cuStreamSynchronize(self.stream)) }
    }
    pub fn launch(&mut self, name: &str, x: u32, y: u32, b: u32, args: &mut [u64]) {
        unsafe {
            let f = *self.funcs.entry(name.into()).or_insert_with(|| {
                let mut f = 0;
                check(cuModuleGetFunction(
                    &mut f,
                    self.module,
                    CString::new(name).unwrap().as_ptr(),
                ));
                f
            });
            let mut params = [null_mut(); 24];
            for (i, arg) in args.iter_mut().enumerate() {
                params[i] = std::ptr::from_mut(arg).cast();
            }
            check(cuLaunchKernel(
                f,
                x,
                y,
                1,
                b,
                1,
                1,
                0,
                self.stream,
                params.as_mut_ptr(),
                null_mut(),
            ));
        }
    }
    // GPU graph nodes hold stable page-locked addresses for the lifetime of this runner.
    pub fn capture_input(&self, p: Ptr) {
        unsafe {
            check(cuMemcpyHtoDAsync_v2(
                p,
                self.staging,
                INPUT_BYTES,
                self.stream,
            ))
        }
    }
    pub fn capture_result(&self, p: Ptr, n: usize) {
        assert!(n <= RESULT_BYTES);
        unsafe {
            check(cuMemcpyDtoHAsync_v2(
                self.staging.add(INPUT_BYTES),
                p,
                n,
                self.stream,
            ))
        }
    }
    pub fn capture_hot(&self, p: Ptr) {
        unsafe {
            check(cuMemcpyDtoHAsync_v2(
                self.staging.add(INPUT_BYTES + RESULT_BYTES),
                p,
                HOT * 4,
                self.stream,
            ))
        }
    }
    pub fn finish_hot(&self) -> Box<[f32; HOT]> {
        self.sync();
        let mut v = Box::new([0.; HOT]);
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES + RESULT_BYTES).cast::<f32>(),
                v.as_mut_ptr(),
                HOT,
            )
        }
        v
    }
    pub fn run(&self, graph: Handle, input: &[f32; 2052], out: &mut [f32; 2064]) {
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr().cast::<u8>(), self.staging, INPUT_BYTES)
        }
        self.replay(graph);
        self.sync();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
    pub fn begin(&self) {
        // CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1 so background UploadStream never conflicts.
        unsafe { check(cuStreamBeginCapture_v2(self.stream, 1)) }
    }
    pub fn end(&self) -> Handle {
        unsafe {
            let (mut g, mut e) = (0, 0);
            check(cuStreamEndCapture(self.stream, &mut g));
            check(cuGraphInstantiateWithFlags(&mut e, g, 0));
            check(cuGraphDestroy(g));
            e
        }
    }
    pub fn replay(&self, e: Handle) {
        unsafe { check(cuGraphLaunch(e, self.stream)) }
    }
    #[cfg(feature = "qwen4")]
    pub fn event(&self) -> Event {
        unsafe {
            let mut e = 0;
            check(cuEventCreate(&mut e, 0));
            Event(e)
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn record(&self, e: &Event) {
        unsafe { check(cuEventRecord(e.0, self.stream)) }
    }
    #[cfg(feature = "qwen4")]
    pub fn record_external(&self, e: &Event) {
        // CU_EVENT_RECORD_EXTERNAL = 1: updates external event from inside a captured graph.
        unsafe { check(cuEventRecordWithFlags(e.0, self.stream, 1)) }
    }
    #[cfg(feature = "qwen4")]
    pub fn sync_event(&self, e: &Event) {
        unsafe { check(cuEventSynchronize(e.0)) }
    }
    #[cfg(feature = "qwen4")]
    pub fn run_until(&self, graph: Handle, ready: &Event, input: &[f32; 2052], out: &mut [f32; 2064]) {
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr().cast::<u8>(), self.staging, INPUT_BYTES)
        }
        self.replay(graph);
        self.sync_event(ready);
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn run_until_timed(
        &self,
        graph: Handle,
        ready: &Event,
        input: &[f32; 2052],
        out: &mut [f32; 2064],
        start: &Event,
        end: &Event,
    ) {
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr().cast::<u8>(), self.staging, INPUT_BYTES)
        }
        self.record(start);
        self.replay(graph);
        self.record(end);
        self.sync_event(ready);
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn staging_cpu_ex_mut(&self) -> &mut [[f32; 2048]; 8] {
        unsafe { &mut *self.staging.add(CPU_EX_OFF).cast::<[[f32; 2048]; 8]>() }
    }
    #[cfg(feature = "qwen4")]
    pub fn capture_cpu_ex(&self, p: Ptr) {
        self.upload_ranks(p, 0xff)
    }
    // Keep each rank at its original offset. One contiguous DMA covers
    // the misses. The finish kernel reads GPU results for all other slots.
    #[cfg(feature = "qwen4")]
    pub fn upload_ranks(&self, p: Ptr, mask: u8) {
        if mask == 0 {
            return;
        }
        let rank_bytes = CPU_EX_BYTES / 8;
        let start = mask.trailing_zeros() as usize * rank_bytes;
        let end = CPU_EX_BYTES - mask.leading_zeros() as usize * rank_bytes;
        unsafe {
            check(cuMemcpyHtoDAsync_v2(
                p + start as u64,
                self.staging.add(CPU_EX_OFF + start),
                end - start,
                self.stream,
            ))
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn run_until_ex(&self, graph: Handle, ready: &Event, out: &mut [f32; 2064]) {
        self.replay(graph);
        self.sync_event(ready);
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn run_until_ex_timed(
        &self,
        graph: Handle,
        ready: &Event,
        out: &mut [f32; 2064],
        start: &Event,
        end: &Event,
    ) {
        self.record(start);
        self.replay(graph);
        self.record(end);
        self.sync_event(ready);
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn run_ex(&self, graph: Handle, out: &mut [f32; 2064]) {
        self.replay(graph);
        self.sync();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn run_ex_timed(
        &self,
        graph: Handle,
        out: &mut [f32; 2064],
        start: &Event,
        end: &Event,
    ) {
        self.record(start);
        self.replay(graph);
        self.record(end);
        self.sync();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn elapsed_ms(&self, start: &Event, end: &Event) -> f32 {
        unsafe {
            let mut ms = 0f32;
            check(cuEventElapsedTime(&mut ms, start.0, end.0));
            ms
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn run_timed(
        &self,
        graph: Handle,
        input: &[f32; 2052],
        out: &mut [f32; 2064],
        start: &Event,
        end: &Event,
    ) {
        unsafe {
            std::ptr::copy_nonoverlapping(input.as_ptr().cast::<u8>(), self.staging, INPUT_BYTES)
        }
        self.record(start);
        self.replay(graph);
        self.record(end);
        self.sync();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr().cast::<u8>(),
                RESULT_BYTES,
            )
        }
    }
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            cuStreamSynchronize(self.stream);
            cuMemFreeHost(self.staging);
        }
    }
}
// The primary context outlives the loader. Its stream is nonblocking so
// generation can continue until all newly selected rows are ready.
pub struct UploadStream(Handle);
impl Gpu {
    pub fn context(&self) -> usize {
        self.context
    }
}
impl UploadStream {
    pub fn new(ctx: usize) -> Self {
        unsafe {
            check(cuCtxSetCurrent(ctx));
            let mut s = 0;
            check(cuStreamCreate(&mut s, 1));
            Self(s)
        }
    }
    pub fn copy(&self, dst: Ptr, data: &[u8]) {
        unsafe {
            check(cuMemcpyHtoDAsync_v2(dst, data.as_ptr(), data.len(), self.0));
            check(cuStreamSynchronize(self.0))
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn copy_async(&self, dst: Ptr, data: &[u8]) {
        unsafe {
            check(cuMemcpyHtoDAsync_v2(dst, data.as_ptr(), data.len(), self.0));
        }
    }
    #[cfg(feature = "qwen4")]
    pub fn record(&self, e: &Event) {
        unsafe { check(cuEventRecord(e.0, self.0)) }
    }
    #[cfg(feature = "qwen4")]
    pub fn wait_event(&self, e: &Event) {
        unsafe { check(cuStreamWaitEvent(self.0, e.0, 0)) }
    }
    #[cfg(feature = "qwen4")]
    pub fn sync(&self) {
        unsafe { check(cuStreamSynchronize(self.0)) }
    }
}
impl Drop for UploadStream {
    fn drop(&mut self) {
        unsafe {
            cuStreamDestroy_v2(self.0);
        }
    }
}
