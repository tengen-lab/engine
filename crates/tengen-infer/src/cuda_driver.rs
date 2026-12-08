use crate::{CudaDevice, DeviceInfo};
use anyhow::{bail, ensure, Context, Result};
use libloading::Library;
use std::{
    ffi::{c_char, c_int, c_uint, c_void, CStr, CString},
    ptr,
    sync::Arc,
};

type Handle = *mut c_void;
const CUDA_ERROR_NO_DEVICE: i32 = 100;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;
const DRIVER_MINIMUM: &str = "CUDA 11.8 requires an NVIDIA R520 driver or later (Linux 520.61.05+); RTX 50 series requires R570 or later";

fn driver_install_hint() -> &'static str {
    let release = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
    if release.to_ascii_lowercase().contains("microsoft") {
        "On WSL2, install or update the NVIDIA Windows host driver and use its WSL-provided libcuda.so.1"
    } else {
        "Install or update the Linux NVIDIA driver, including libcuda.so.1 and its PTX JIT compiler"
    }
}
macro_rules! driver {
    ($($field:ident: $name:literal ($($arg:ty),*)),* $(,)?)=>{
        struct Api { _lib: Library, $( $field: unsafe extern "C" fn($($arg),*)->c_int, )* }
        impl Api {
            fn load()->Result<Self>{
                let lib=unsafe{Library::new("libcuda.so.1")}.with_context(||format!("NVIDIA driver not found (libcuda.so.1). {}",driver_install_hint()))?;
                unsafe {Ok(Self{$($field:*lib.get(concat!($name,"\0").as_bytes()).with_context(||format!("NVIDIA driver lacks {}. {DRIVER_MINIMUM}. {}",$name,driver_install_hint()))?,)* _lib:lib})}
            }
        }
    }
}
driver! {
    init:"cuInit"(c_uint), version:"cuDriverGetVersion"(*mut c_int), count:"cuDeviceGetCount"(*mut c_int),
    device:"cuDeviceGet"(*mut c_int,c_int),
    name:"cuDeviceGetName"(*mut c_char,c_int,c_int), uuid:"cuDeviceGetUuid"(*mut [u8;16],c_int),
    total:"cuDeviceTotalMem_v2"(*mut usize,c_int), attr:"cuDeviceGetAttribute"(*mut c_int,c_int,c_int),
    create:"cuCtxCreate_v2"(*mut Handle,c_uint,c_int), destroy:"cuCtxDestroy_v2"(Handle),
    push:"cuCtxPushCurrent_v2"(Handle), pop:"cuCtxPopCurrent_v2"(*mut Handle),
    load:"cuModuleLoadDataEx"(*mut Handle,*const c_void,c_uint,*mut c_uint,*mut Handle),
    function:"cuModuleGetFunction"(*mut Handle,Handle,*const c_char),
    alloc:"cuMemAlloc_v2"(*mut u64,usize), free:"cuMemFree_v2"(u64),
    upload:"cuMemcpyHtoD_v2"(u64,*const c_void,usize),
    ctx_sync:"cuCtxSynchronize"(),
    host_alloc:"cuMemHostAlloc"(*mut *mut c_void,usize,c_uint), host_free:"cuMemFreeHost"(*mut c_void),
    stream_create:"cuStreamCreate"(*mut Handle,c_uint), stream_destroy:"cuStreamDestroy_v2"(Handle),
    stream_sync:"cuStreamSynchronize"(Handle),
    upload_async:"cuMemcpyHtoDAsync_v2"(u64,*const c_void,usize,Handle),
    download_async:"cuMemcpyDtoHAsync_v2"(*mut c_void,u64,usize,Handle),
    capture_begin:"cuStreamBeginCapture_v2"(Handle,c_uint),
    capture_end:"cuStreamEndCapture"(Handle,*mut Handle),
    graph_instantiate:"cuGraphInstantiate_v2"(*mut Handle,Handle,*mut Handle,*mut c_char,usize),
    graph_launch:"cuGraphLaunch"(Handle,Handle),
    graph_exec_destroy:"cuGraphExecDestroy"(Handle),
    graph_destroy:"cuGraphDestroy"(Handle),
    launch:"cuLaunchKernel"(Handle,c_uint,c_uint,c_uint,c_uint,c_uint,c_uint,c_uint,Handle,*mut Handle,*mut Handle),
    error:"cuGetErrorName"(c_int,*mut *const c_char),
}

impl Api {
    fn check(&self, code: i32, action: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        let mut text = ptr::null();
        unsafe { (self.error)(code, &mut text) };
        let msg = if text.is_null() {
            "unknown error".into()
        } else {
            unsafe { CStr::from_ptr(text) }.to_string_lossy()
        };
        if code == 2 {
            return Err(crate::OutOfMemory(format!("{action}: insufficient GPU memory ({msg})")).into());
        }
        match code {
            34 => bail!(
                "{action}: found a CUDA stub instead of the NVIDIA driver. {}",
                driver_install_hint()
            ),
            35 | 36 | 222 => bail!(
                "{action}: NVIDIA driver is too old ({msg}). {DRIVER_MINIMUM}. {}",
                driver_install_hint()
            ),
            CUDA_ERROR_NO_DEVICE => bail!("{action}: no NVIDIA GPU visible ({msg}); check CUDA_VISIBLE_DEVICES and device support. {DRIVER_MINIMUM}. {}",driver_install_hint()),
            221 => bail!(
                "{action}: NVIDIA driver PTX JIT compiler is missing ({msg}). {}",
                driver_install_hint()
            ),
            803 => bail!(
                "{action}: incompatible NVIDIA driver components ({msg}). {DRIVER_MINIMUM}. {}",
                driver_install_hint()
            ),
            _ => bail!("{action}: {msg} (CUDA error {code})"),
        }
    }
    fn describe(&self, ordinal: usize) -> Result<(CudaDevice, i32)> {
        unsafe {
            let mut version = 0;
            self.check(
                (self.version)(&mut version),
                "reading CUDA driver API version",
            )?;
            ensure!(
                version >= 11080,
                "NVIDIA driver is too old (CUDA API {version}). {DRIVER_MINIMUM}. {}",
                driver_install_hint()
            );
            let mut dev = 0;
            self.check(
                (self.device)(&mut dev, ordinal.try_into()?),
                &format!("selecting CUDA device {ordinal}"),
            )?;
            let (mut major, mut minor) = (0, 0);
            self.check(
                (self.attr)(&mut major, 75, dev),
                "reading compute capability",
            )?;
            self.check(
                (self.attr)(&mut minor, 76, dev),
                "reading compute capability",
            )?;
            let cc = 10 * major + minor;
            let mut name = [0; 256];
            let mut uuid = [0; 16];
            let mut bytes = 0;
            self.check((self.name)(name.as_mut_ptr(), 256, dev), "reading GPU name")?;
            self.check((self.uuid)(&mut uuid, dev), "reading GPU UUID")?;
            self.check((self.total)(&mut bytes, dev), "reading GPU memory")?;
            let uuid = uuid
                .iter()
                .enumerate()
                .fold(String::from("GPU-"), |mut s, (i, v)| {
                    use std::fmt::Write;
                    if [4, 6, 8, 10].contains(&i) {
                        s.push('-');
                    }
                    let _ = write!(s, "{v:02x}");
                    s
                });
            let driver_version = std::fs::read_to_string("/proc/driver/nvidia/version")
                .ok()
                .and_then(|s| {
                    s.split_whitespace()
                        .find(|s| {
                            s.split('.').count() >= 3
                                && s.bytes().all(|v| v == b'.' || v.is_ascii_digit())
                        })
                        .map(str::to_owned)
                })
                .unwrap_or_else(|| format!("CUDA {}.{}", version / 1000, version % 1000 / 10));
            Ok((
                CudaDevice {
                    info: DeviceInfo {
                        name: CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned(),
                        uuid,
                        memory_bytes: bytes as u64,
                        driver_version,
                    },
                    api_version: version,
                    compute_capability: cc,
                },
                dev,
            ))
        }
    }
}

pub(crate) fn inspect(ordinal: usize) -> Result<Option<CudaDevice>> {
    let api = Api::load()?;
    let status = unsafe { (api.init)(0) };
    if status == CUDA_ERROR_NO_DEVICE {
        return Ok(None);
    }
    api.check(status, "initializing NVIDIA driver")?;
    let mut count = 0;
    api.check(unsafe { (api.count)(&mut count) }, "counting CUDA devices")?;
    if count == 0 {
        return Ok(None);
    }
    Ok(Some(api.describe(ordinal)?.0))
}

pub(crate) struct ContextHandle {
    api: Api,
    ctx: Handle,
    pub info: DeviceInfo,
    pub sm: i32,
}
// Every operation pushes the private context on the calling thread before accessing its resources.
unsafe impl Send for ContextHandle {}
unsafe impl Sync for ContextHandle {}

impl ContextHandle {
    pub fn create(index: usize) -> Result<Arc<Self>> {
        let api = Api::load()?;
        api.check(unsafe { (api.init)(0) }, "initializing NVIDIA driver")?;
        let (device, dev) = api.describe(index)?;
        let sm = device.compute_capability;
        ensure!(
            sm >= 60,
            "CUDA device SM {sm} requires compute capability 6.0 or later"
        );
        let mut ctx = ptr::null_mut();
        unsafe {
            api.check((api.create)(&mut ctx, 0, dev), "creating CUDA context")?;
            let mut old = ptr::null_mut();
            api.check(
                (api.pop)(&mut old),
                "releasing CUDA context from opening thread",
            )?;
        }
        Ok(Arc::new(Self {
            api,
            ctx,
            info: device.info,
            sm,
        }))
    }
    pub fn enter(&self) -> Result<Current<'_>> {
        self.api
            .check(unsafe { (self.api.push)(self.ctx) }, "binding CUDA context")?;
        Ok(Current(self))
    }
    pub fn module(&self, name: &str, ptx: &str) -> Result<Handle> {
        let image = CString::new(ptx)?;
        let mut module = ptr::null_mut();
        self.api.check(
            unsafe {
                (self.api.load)(
                    &mut module,
                    image.as_ptr().cast(),
                    0,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            },
            &format!("loading embedded {name}.ptx"),
        )?;
        Ok(module)
    }
    pub fn kernel(&self, module: Handle, name: &str) -> Result<Handle> {
        let mut f = ptr::null_mut();
        let key = CString::new(name)?;
        self.api.check(
            unsafe { (self.api.function)(&mut f, module, key.as_ptr()) },
            name,
        )?;
        Ok(f)
    }
    pub fn allocate(self: &Arc<Self>, bytes: usize) -> Result<Buffer> {
        let mut ptr = 0;
        self.api.check(
            unsafe { (self.api.alloc)(&mut ptr, bytes) },
            "allocating GPU buffer",
        )?;
        Ok(Buffer {
            context: self.clone(),
            ptr,
        })
    }
    pub fn upload<T>(&self, dst: u64, data: &[T]) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.upload)(dst, data.as_ptr().cast(), std::mem::size_of_val(data)) },
            "copying input to GPU",
        )?;
        // Default-stream pageable HtoD must be context-synced before CU_STREAM_NON_BLOCKING reads it.
        self.api
            .check(unsafe { (self.api.ctx_sync)() }, "synchronizing GPU upload")
    }
    pub fn stream(self: &Arc<Self>) -> Result<Stream> {
        let mut h = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.stream_create)(&mut h, CU_STREAM_NON_BLOCKING) },
            "creating CUDA stream",
        )?;
        Ok(Stream {
            context: self.clone(),
            handle: h,
        })
    }
    pub fn alloc_pinned(self: &Arc<Self>, bytes: usize) -> Result<PinnedBuffer> {
        let mut raw = ptr::null_mut();
        let alloc_bytes = bytes.max(1);
        self.api.check(
            unsafe { (self.api.host_alloc)(&mut raw, alloc_bytes, CU_MEMHOSTALLOC_PORTABLE) },
            "allocating pinned host memory",
        )?;
        unsafe { ptr::write_bytes(raw.cast::<u8>(), 0, alloc_bytes) };
        Ok(PinnedBuffer {
            context: self.clone(),
            ptr: raw.cast(),
            bytes,
        })
    }
    /// Both ranges must survive every replay. The pinned source must stay immutable during transfer.
    pub unsafe fn upload_async_raw(
        &self, stream: &Stream, dst: u64, src: *const u8, bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.upload_async)(dst, src.cast(), bytes, stream.handle) },
            "async HtoD copy",
        )
    }
    /// Both ranges must survive every replay. The pinned destination is exclusive to the transfer.
    pub unsafe fn download_async_raw(
        &self, stream: &Stream, dst: *mut u8, src: u64, bytes: usize,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        self.api.check(
            unsafe { (self.api.download_async)(dst.cast(), src, bytes, stream.handle) },
            "async DtoH copy",
        )
    }
    pub fn launch_on<const N: usize>(
        &self,
        stream: Handle,
        name: &str,
        kernel: Handle,
        grid: [u32; 3],
        block: [u32; 3],
        shared: usize,
        args: [u64; N],
    ) -> Result<()> {
        // On Linux x86-64, the little-endian low word also supplies a PTX .u32 parameter.
        let mut params = args
            .each_ref()
            .map(|a| ptr::from_ref(a).cast_mut().cast::<c_void>());
        self.api.check(
            unsafe {
                (self.api.launch)(
                    kernel,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    shared as u32,
                    stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            name,
        )
    }
    pub fn begin_capture(&self, stream: &Stream) -> Result<()> {
        self.api.check(
            unsafe { (self.api.capture_begin)(stream.handle, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "beginning CUDA graph capture",
        )
    }
    pub fn end_capture_and_instantiate(self: &Arc<Self>, stream: &Stream) -> Result<GraphExec> {
        let mut graph = ptr::null_mut();
        self.api.check(
            unsafe { (self.api.capture_end)(stream.handle, &mut graph) },
            "ending CUDA graph capture",
        )?;
        let mut exec = ptr::null_mut();
        let inst_res = self.api.check(
            unsafe { (self.api.graph_instantiate)(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0) },
            "instantiating CUDA graph",
        );
        unsafe { (self.api.graph_destroy)(graph) };
        inst_res?;
        Ok(GraphExec {
            context: self.clone(),
            handle: exec,
        })
    }
    pub fn launch_graph(&self, stream: &Stream, exec: &GraphExec) -> Result<()> {
        self.api.check(
            unsafe { (self.api.graph_launch)(exec.handle, stream.handle) },
            "launching CUDA graph",
        )
    }
}
impl Drop for ContextHandle {
    fn drop(&mut self) {
        unsafe { (self.api.destroy)(self.ctx) };
    }
}
pub(crate) struct Current<'a>(&'a ContextHandle);
impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut h = ptr::null_mut();
        unsafe { (self.0.api.pop)(&mut h) };
    }
}
pub(crate) struct Buffer {
    context: Arc<ContextHandle>,
    pub ptr: u64,
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.enter() {
            unsafe { (self.context.api.free)(self.ptr) };
        }
    }
}
pub(crate) struct Stream {
    context: Arc<ContextHandle>,
    pub handle: Handle,
}
impl Stream {
    pub fn sync(&self) -> Result<()> {
        self.context
            .api
            .check(unsafe { (self.context.api.stream_sync)(self.handle) }, "synchronizing CUDA stream")
    }
}
impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.enter() {
            unsafe { (self.context.api.stream_destroy)(self.handle) };
        }
    }
}
pub(crate) struct PinnedBuffer {
    context: Arc<ContextHandle>,
    pub ptr: *mut u8,
    pub bytes: usize,
}
unsafe impl Send for PinnedBuffer {}
impl PinnedBuffer {
    pub unsafe fn as_slice_mut(&mut self) -> &mut [u8] {
        std::slice::from_raw_parts_mut(self.ptr, self.bytes)
    }
}
impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.enter() {
            unsafe { (self.context.api.host_free)(self.ptr.cast()) };
        }
    }
}
pub(crate) struct GraphExec {
    context: Arc<ContextHandle>,
    handle: Handle,
}
unsafe impl Send for GraphExec {}
impl Drop for GraphExec {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.enter() {
            unsafe { (self.context.api.graph_exec_destroy)(self.handle) };
        }
    }
}
