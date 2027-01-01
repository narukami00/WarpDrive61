//! Minimal bindings to the Windows NVIDIA driver. All launches use one nonblocking stream.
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
    fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32;
    fn cuMemHostAlloc(p: *mut *mut u8, n: usize, flags: u32) -> i32;
    fn cuMemFreeHost(p: *mut u8) -> i32;
    fn cuMemcpyDtoHAsync_v2(p: *mut u8, s: Ptr, n: usize, stream: Handle) -> i32;
    fn cuMemcpyHtoDAsync_v2(p: Ptr, s: *const u8, n: usize, stream: Handle) -> i32;
    fn cuMemcpyDtoH_v2(p: *mut u8, s: Ptr, n: usize) -> i32;
    fn cuStreamCreate(h: *mut Handle, flags: u32) -> i32;
    fn cuStreamSynchronize(h: Handle) -> i32;
    fn cuEventCreate(e: *mut Handle, flags: u32) -> i32;
    fn cuEventRecord(e: Handle, s: Handle) -> i32;
    fn cuEventSynchronize(e: Handle) -> i32;
    fn cuEventDestroy_v2(e: Handle) -> i32;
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
    fn cuGraphLaunch(e: Handle, s: Handle) -> i32;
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
const INPUT_BYTES: usize = 4 * (8 + crate::gguf::PLE_ROW);
const PREFILL_BYTES: usize = 256 * (8 + crate::gguf::PLE_ROW);
const RESULT_BYTES: usize = 16;
pub struct Gpu {
    staging: *mut u8,
    prefill_host: [*mut u8; 2],
    prefill_events: [Handle; 2],
    prefill_pending: [bool; 2],
    module: Handle,
    stream: Handle,
    funcs: HashMap<String, Handle>,
}
impl Gpu {
    pub fn new() -> Self {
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
            check(cuModuleLoadData(
                &mut module,
                include_bytes!("../pascal.cubin").as_ptr(),
            ));
            let mut staging = null_mut();
            check(cuMemHostAlloc(&mut staging, INPUT_BYTES + RESULT_BYTES, 0));
            let mut prefill_host = [null_mut(); 2];
            let mut prefill_events = [0; 2];
            for i in 0..2 {
                check(cuMemHostAlloc(&mut prefill_host[i], PREFILL_BYTES, 0));
                check(cuEventCreate(&mut prefill_events[i], 2)); // CU_EVENT_DISABLE_TIMING
            }
            Self {
                staging,
                prefill_host,
                prefill_events,
                prefill_pending: [false; 2],
                module,
                stream,
                funcs: HashMap::new(),
            }
        }
    }
    pub fn free(&self) -> usize {
        unsafe {
            let (mut f, mut t) = (0, 0);
            check(cuMemGetInfo_v2(&mut f, &mut t));
            f
        }
    }
    pub fn alloc(&self, n: usize) -> Ptr {
        unsafe {
            let mut p = 0;
            check(cuMemAlloc_v2(&mut p, n));
            p
        }
    }
    pub fn upload(&self, p: Ptr, v: &[u8]) {
        unsafe {
            check(cuMemcpyHtoDAsync_v2(p, v.as_ptr(), v.len(), self.stream));
            self.sync()
        }
    }
    pub fn prefill_slot_mut(&mut self, slot: usize, len: usize) -> &mut [u8] {
        assert!(slot < 2 && len <= PREFILL_BYTES);
        unsafe {
            if self.prefill_pending[slot] {
                check(cuEventSynchronize(self.prefill_events[slot]));
                self.prefill_pending[slot] = false;
            }
            std::slice::from_raw_parts_mut(self.prefill_host[slot], len)
        }
    }
    pub fn upload_prefill_async(&mut self, p: Ptr, slot: usize, len: usize) {
        assert!(slot < 2 && len <= PREFILL_BYTES);
        unsafe {
            check(cuMemcpyHtoDAsync_v2(
                p,
                self.prefill_host[slot],
                len,
                self.stream,
            ));
            check(cuEventRecord(self.prefill_events[slot], self.stream));
            self.prefill_pending[slot] = true;
        }
    }
    pub fn download(&self, p: Ptr, v: &mut [u8]) {
        self.sync();
        unsafe { check(cuMemcpyDtoH_v2(v.as_mut_ptr(), p, v.len())) }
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
    pub fn capture_input(&self, p: Ptr, batch: u32) {
        let n = batch as usize * (8 + crate::gguf::PLE_ROW);
        assert!(n <= INPUT_BYTES);
        unsafe { check(cuMemcpyHtoDAsync_v2(p, self.staging, n, self.stream)) }
    }
    pub fn capture_result(&self, p: Ptr, batch: u32) {
        assert!(batch <= 4);
        unsafe {
            check(cuMemcpyDtoHAsync_v2(
                self.staging.add(INPUT_BYTES),
                p,
                4 * batch as usize,
                self.stream,
            ))
        }
    }
    pub fn decode(&mut self, graph: Handle, input: &[u8], out: &mut [u8]) {
        assert!(input.len() <= INPUT_BYTES && out.len() <= RESULT_BYTES);
        // The stream is synchronized before either pinned region can be reused.
        unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), self.staging, input.len()) }
        self.replay(graph);
        self.sync();
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.staging.add(INPUT_BYTES),
                out.as_mut_ptr(),
                out.len(),
            )
        }
    }
    pub fn begin(&self) {
        unsafe { check(cuStreamBeginCapture_v2(self.stream, 0)) }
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
}
impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            cuStreamSynchronize(self.stream);
            cuMemFreeHost(self.staging);
            for i in 0..2 {
                cuEventDestroy_v2(self.prefill_events[i]);
                cuMemFreeHost(self.prefill_host[i]);
            }
        }
    }
}
