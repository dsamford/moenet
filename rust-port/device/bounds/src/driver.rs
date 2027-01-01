//! The part of the CUDA driver API that the worker calls. Everything runs at
//! once, on host memory.
use crate::{
    lanes::{self, Start},
    memory::Region,
};
use std::{
    collections::BTreeMap,
    ffi::{c_char, c_int, c_uint, c_void, CStr},
    io::Write,
    sync::{atomic::Ordering::Relaxed, Mutex},
};

type Handle = *mut c_void;
/// Distance between allocations, so that a wrong stride lands in neither.
const GAP: usize = 1 << 30;

struct Memory {
    bytes: usize,
    label: String,
    /// (offset, bytes) of each part, in order, if this is an arena.
    parts: Vec<(u64, u64)>,
}
#[derive(Default)]
struct Seen {
    launches: u64,
    groups: u32,
    threads: u32,
    shared: u32,
    /// Per buffer: bytes, one past the highest byte touched, read, written.
    /// Of several weight buffers the one that was used closest to its end.
    buffers: BTreeMap<String, (u64, u64, bool, bool)>,
}
struct Driver {
    memory: BTreeMap<u64, Memory>,
    /// Page-locked host blocks, start to bytes.
    host: BTreeMap<u64, usize>,
    seen: BTreeMap<String, Seen>,
    /// Kernel to the hash of its PTX in the module that was loaded.
    texts: BTreeMap<String, String>,
    next: u64,
    count: usize,
}
static DRIVER: Mutex<Driver> = Mutex::new(Driver {
    memory: BTreeMap::new(),
    host: BTreeMap::new(),
    seen: BTreeMap::new(),
    texts: BTreeMap::new(),
    next: 0,
    count: 0,
});

extern "C" {
    fn mmap(
        at: *mut c_void,
        bytes: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(at: *mut c_void, bytes: usize) -> c_int;
    fn mprotect(at: *mut c_void, bytes: usize, prot: c_int) -> c_int;
}

fn stop(what: &str) -> ! {
    eprintln!("cuda_bounds: VIOLATION {what}");
    // Not exit: the report below would wait for the lock this thread holds.
    // SAFETY: ends the process at once.
    unsafe { _exit(99) }
}

/// The worker writes one line per arena it lays out, `bytes start:bytes ...`.
fn parts(bytes: usize) -> Vec<(u64, u64)> {
    let Some(path) = std::env::var_os("MOENET_ARENA_MAP") else {
        return vec![];
    };
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let line = text
        .lines()
        .rev()
        .find(|l| l.split(' ').next() == Some(&bytes.to_string()));
    line.map_or(vec![], |l| {
        let number = |s: &str| s.parse::<u64>().expect("arena map");
        l.split(' ')
            .skip(1)
            .map(|p| p.split_once(':').expect("arena map"))
            .map(|(a, b)| (number(a), number(b)))
            .collect()
    })
}

/// Projections differ by weight kind (argument 7) and by how jobs reach them
/// (argument 8: 0 dense, 1 and 2 through an expert index).
fn variant(s: &Start) -> String {
    match s.name {
        n if n.ends_with("project") || n.ends_with("_bf16") || n.ends_with("project_sixteen") => {
            format!(
                "{n} kind {} {}",
                s.args[7],
                if s.args[8] == 0 { "dense" } else { "routed" }
            )
        }
        "matrix_pack" => format!("matrix_pack kind {} width {}", s.args[3], s.args[4]),
        n => n.into(),
    }
}

impl Driver {
    fn find(&self, at: u64) -> Option<(u64, &Memory)> {
        self.memory
            .range(..=at)
            .next_back()
            .filter(|(start, m)| at < **start + m.bytes as u64)
            .map(|(start, m)| (*start, m))
    }
    fn whole(&self, at: u64, name: &str) -> Region {
        let Some((start, m)) = self.find(at) else {
            stop(&format!("{name}: pointer to no allocation"))
        };
        Region::new(start, m.bytes as u64, m.label.clone())
    }
    /// The buffers this launch names. Of an arena these are the parts that
    /// hold one of the word offsets among the arguments.
    fn regions(&self, s: &Start) -> Vec<Region> {
        let Some((base, arena)) = self.find(s.arena) else {
            stop(&format!("{}: arena pointer", s.name))
        };
        let mut out = vec![];
        if arena.parts.is_empty() {
            out.push(Region::new(base, arena.bytes as u64, arena.label.clone()));
        }
        for (i, &(start, bytes)) in arena.parts.iter().enumerate() {
            if s.args
                .iter()
                .any(|&w| (start..start + bytes).contains(&(u64::from(w) * 4)))
            {
                out.push(Region::new(base + start, bytes, format!("arena part {i}")));
            }
        }
        if s.weights != s.arena {
            // Uploads use a bare stretch of the idle arena as their source.
            out.push(self.whole(s.weights, s.name));
        }
        if s.name.starts_with("matrix_bundle") {
            for p in s.args[8..].chunks(4).filter(|p| p[0] != 0) {
                out.push(self.whole(u64::from(p[3]) << 32 | u64::from(p[2]), s.name));
            }
        }
        out
    }
    fn launch(&mut self, s: &Start) {
        let regions = self.regions(s);
        let begun = std::time::Instant::now();
        let result = lanes::run(s, &regions);
        if begun.elapsed().as_secs() >= 5 {
            eprintln!(
                "cuda_bounds: {} took {:?}, {} x {}",
                variant(s),
                begun.elapsed(),
                s.groups,
                s.threads
            );
        }
        if let Err(e) = result {
            let args = s.args.map(|w| w.to_string()).join(",");
            stop(&format!(
                "{e}\ncuda_bounds: groups {} threads {} args {args}",
                s.groups, s.threads
            ));
        }
        let seen = self.seen.entry(variant(s)).or_default();
        seen.launches += 1;
        (seen.groups, seen.threads) = (seen.groups.max(s.groups), seen.threads.max(s.threads));
        seen.shared = seen.shared.max(s.shared);
        for r in &regions {
            let label = if r.label.starts_with("buffer") {
                "weights"
            } else {
                &r.label
            };
            let new = (
                r.end - r.start,
                r.high.load(Relaxed),
                r.read.load(Relaxed),
                r.wrote.load(Relaxed),
            );
            // An unused small buffer must not hide the one that was used.
            if new.1 == 0 {
                continue;
            }
            let old = seen.buffers.entry(label.into()).or_insert(new);
            (old.2, old.3) = (old.2 | new.2, old.3 | new.3);
            if new.0 - new.1 < old.0 - old.1 {
                (old.0, old.1) = (new.0, new.1);
            }
        }
    }
}
/// Whether these bytes lie in one live page-locked block.
fn host(at: u64, bytes: usize) -> bool {
    let d = DRIVER.lock().unwrap();
    d.host
        .range(..=at)
        .next_back()
        .is_some_and(|(start, n)| at + bytes as u64 <= start + *n as u64)
}
fn range(at: u64, bytes: usize, what: &str) {
    let d = DRIVER.lock().unwrap();
    if d.find(at)
        .is_none_or(|(start, m)| at + bytes as u64 > start + m.bytes as u64)
    {
        stop(&format!(
            "host {what} of {bytes} bytes outside an allocation"
        ));
    }
}

extern "C" fn report() {
    let d = DRIVER.lock().unwrap();
    eprintln!(
        "cuda_bounds: {} kernels, {} launches, every access inside its buffers",
        d.seen.len(),
        d.seen.values().map(|s| s.launches).sum::<u64>()
    );
    let Some(path) = std::env::var_os("MOENET_BOUNDS_LOG") else {
        return;
    };
    let mut file = std::fs::File::options()
        .create(true)
        .append(true)
        .open(path)
        .expect("bounds log");
    let named = |v: &str| std::env::var(v).unwrap_or_default();
    for (name, s) in &d.seen {
        let (kernel, form) = name.split_once(' ').unwrap_or((name, ""));
        let buffers = s.buffers.iter().map(|(name, b)| {
            let access = match (b.2, b.3) {
                (true, true) => "rw",
                (true, _) => "r",
                _ => "w",
            };
            serde_json::json!({"name": name, "bytes": b.0, "last": b.1 - 1, "access": access})
        });
        let line = serde_json::json!({
            "maker": "cuda", "method": "cpu", "kernel": kernel,
            "case": format!("{} {form}", named("MOENET_BOUNDS_CASE")).trim(),
            "settings": named("MOENET_BOUNDS_SETTINGS"), "side": "end",
            "launches": s.launches, "groups": s.groups, "threads": s.threads,
            "buffers": buffers.collect::<Vec<_>>(), "local_bytes": s.shared, "result": "pass",
            "text": d.texts.get(kernel), "commit": named("MOENET_BOUNDS_COMMIT"),
        });
        writeln!(file, "{line}").expect("bounds log");
    }
}
extern "C" {
    fn atexit(f: extern "C" fn()) -> c_int;
    fn _exit(code: c_int) -> !;
}

macro_rules! ok {
    ($($name:ident($($t:ty),*);)*) => { $(
        #[no_mangle] #[allow(non_snake_case, clippy::missing_safety_doc)]
        pub unsafe extern "C" fn $name($(_: $t),*) -> c_int { 0 }
    )* };
}
ok! {
    cuCtxDestroy_v2(Handle);
    cuCtxSynchronize();
    cuEventRecord(Handle, Handle); cuEventSynchronize(Handle); cuStreamQuery(Handle); cuEventDestroy_v2(Handle); cuStreamDestroy_v2(Handle);
    cuCtxEnablePeerAccess(Handle, c_uint); cuStreamWaitEvent(Handle, Handle, c_uint);
}
thread_local!(static STACK: std::cell::RefCell<Vec<Handle>> = const { std::cell::RefCell::new(vec![]) });

#[allow(non_snake_case, clippy::missing_safety_doc)]
mod api {
    use super::*;
    unsafe fn text(to: *mut c_char, n: c_int, s: &str) {
        let n = s.len().min(n as usize - 1);
        std::ptr::copy_nonoverlapping(s.as_ptr().cast(), to, n);
        *to.add(n) = 0;
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuInit(_: c_uint) -> c_int {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            atexit(report);
        });
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuGetErrorName(_: c_int, s: *mut *const c_char) -> c_int {
        *s = c"CPU".as_ptr();
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuDeviceGet(d: *mut c_int, i: c_int) -> c_int {
        *d = i;
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuDeviceGetName(s: *mut c_char, n: c_int, _: c_int) -> c_int {
        text(
            s,
            n,
            &std::env::var("MOENET_BOUNDS_NAME").unwrap_or("CPU".into()),
        );
        0
    }
    /// SM89 unless MOENET_BOUNDS_SM names another target.
    #[no_mangle]
    pub unsafe extern "C" fn cuDeviceGetAttribute(v: *mut c_int, a: c_int, _: c_int) -> c_int {
        let sm =
            std::env::var("MOENET_BOUNDS_SM").map_or(89, |s| s.parse().expect("MOENET_BOUNDS_SM"));
        *v = match a {
            75 => sm / 10,
            76 => sm % 10,
            16 => 128,
            _ => 0,
        };
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuDeviceGetPCIBusId(s: *mut c_char, n: c_int, d: c_int) -> c_int {
        text(s, n, &format!("0000:{:02x}:00.0", d + 1));
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuDeviceCanAccessPeer(v: *mut c_int, _: c_int, _: c_int) -> c_int {
        *v = 1;
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuCtxCreate_v2(c: *mut Handle, _: c_uint, _: c_int) -> c_int {
        *c = Box::into_raw(Box::new(0u64)).cast();
        STACK.with_borrow_mut(|s| s.push(*c));
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuCtxPushCurrent_v2(c: Handle) -> c_int {
        STACK.with_borrow_mut(|s| s.push(c));
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuCtxPopCurrent_v2(c: *mut Handle) -> c_int {
        *c = STACK.with_borrow_mut(|s| s.pop()).expect("context stack");
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuModuleLoadData(m: *mut Handle, image: *const c_void) -> c_int {
        // Binary images are refused, so that the worker takes its PTX.
        let Some(image) = CStr::from_ptr(image.cast())
            .to_str()
            .ok()
            .filter(|s| s.contains(".entry"))
        else {
            return 200;
        };
        DRIVER.lock().unwrap().texts.extend(crate::texts(image));
        *m = Box::into_raw(Box::new(0u64)).cast();
        0
    }
    /// Globals exist only in modules that check themselves. Their kernels run
    /// here from source, so the fault word stays zero.
    #[no_mangle]
    pub unsafe extern "C" fn cuModuleGetGlobal_v2(
        p: *mut u64,
        n: *mut usize,
        _: Handle,
        _: *const c_char,
    ) -> c_int {
        *n = 1 << 17;
        cuMemAlloc_v2(p, *n)
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuCtxGetCurrent(c: *mut Handle) -> c_int {
        *c = STACK
            .with_borrow(|s| s.last().copied())
            .unwrap_or(std::ptr::null_mut());
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuModuleGetFunction(
        f: *mut Handle,
        _: Handle,
        name: *const c_char,
    ) -> c_int {
        let name = CStr::from_ptr(name).to_str().unwrap();
        if crate::kernels::find(name).is_none() {
            return 500;
        }
        *f = Box::into_raw(Box::new(name.to_string())).cast();
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuOccupancyMaxActiveBlocksPerMultiprocessor(
        n: *mut c_int,
        _: Handle,
        threads: c_int,
        _: usize,
    ) -> c_int {
        *n = 1024 / threads;
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> c_int {
        *total = 48 << 30;
        *free = 47 << 30;
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemAlloc_v2(p: *mut u64, bytes: usize) -> c_int {
        let mut d = DRIVER.lock().unwrap();
        if d.next == 0 {
            // Reserve addresses only. 0x4022: private, anonymous, no reserve.
            d.next = mmap(std::ptr::null_mut(), 64 << 40, 0, 0x4022, -1, 0) as u64;
            if d.next as i64 <= 0 {
                stop("no address space")
            }
        }
        let at = d.next;
        d.next += (bytes.next_multiple_of(1 << 21) + GAP) as u64;
        if mprotect(at as *mut c_void, bytes.next_multiple_of(4096), 3) != 0 {
            return 2;
        }
        let parts = parts(bytes);
        let (n, kind) = (d.count, if parts.is_empty() { "buffer" } else { "arena" });
        d.count += 1;
        d.memory.insert(
            at,
            Memory {
                bytes,
                label: format!("{kind} {n} ({bytes} bytes)"),
                parts,
            },
        );
        *p = at;
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemFree_v2(p: u64) -> c_int {
        let Some(m) = DRIVER.lock().unwrap().memory.remove(&p) else {
            stop("free of an unknown buffer")
        };
        munmap(p as *mut c_void, m.bytes.next_multiple_of(4096))
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemsetD8_v2(p: u64, x: u8, n: usize) -> c_int {
        range(p, n, "clear");
        // A new allocation is zero already and may be far larger than RAM.
        if x != 0 {
            std::ptr::write_bytes(p as *mut u8, x, n)
        }
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemcpyHtoD_v2(p: u64, from: *const c_void, n: usize) -> c_int {
        range(p, n, "write");
        std::ptr::copy_nonoverlapping(from.cast::<u8>(), p as *mut u8, n);
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemcpyHtoDAsync_v2(
        p: u64,
        from: *const c_void,
        n: usize,
        _: Handle,
    ) -> c_int {
        // A queued copy reads later, so only page-locked memory will do.
        if !host(from as u64, n) {
            stop(&format!(
                "queued write of {n} bytes from outside every host block"
            ))
        }
        cuMemcpyHtoD_v2(p, from, n)
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemcpyDtoH_v2(to: *mut c_void, p: u64, n: usize) -> c_int {
        range(p, n, "read");
        if host(to as u64, 1) && !host(to as u64, n) {
            stop(&format!("read of {n} bytes past the end of a host block"))
        }
        std::ptr::copy_nonoverlapping(p as *const u8, to.cast::<u8>(), n);
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemcpyPeerAsync(
        to: u64,
        _: Handle,
        from: u64,
        _: Handle,
        n: usize,
        _: Handle,
    ) -> c_int {
        range(to, n, "peer write");
        range(from, n, "peer read");
        std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, n);
        0
    }
    /// Mapped memory is one more checked buffer, at the same address for both.
    #[no_mangle]
    pub unsafe extern "C" fn cuMemHostAlloc(p: *mut Handle, n: usize, flags: c_uint) -> c_int {
        if flags & 2 != 0 {
            let mut at = 0;
            let status = cuMemAlloc_v2(&mut at, n);
            *p = at as Handle;
            return status;
        }
        // Its own mapping with a closed page behind it.
        let room = n.next_multiple_of(4096);
        let at = mmap(std::ptr::null_mut(), room + 4096, 3, 0x4022, -1, 0);
        if at as i64 <= 0 {
            return 2;
        }
        mprotect(at.byte_add(room), 4096, 0);
        DRIVER.lock().unwrap().host.insert(at as u64, n);
        *p = at;
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemHostGetDevicePointer_v2(
        p: *mut u64,
        host: Handle,
        _: c_uint,
    ) -> c_int {
        *p = host as u64;
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuMemFreeHost(p: Handle) -> c_int {
        if DRIVER.lock().unwrap().memory.contains_key(&(p as u64)) {
            return cuMemFree_v2(p as u64);
        }
        let Some(n) = DRIVER.lock().unwrap().host.remove(&(p as u64)) else {
            stop("free of an unknown host block")
        };
        munmap(p, n.next_multiple_of(4096) + 4096)
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuEventCreate(e: *mut Handle, _: c_uint) -> c_int {
        *e = Box::into_raw(Box::new(0u64)).cast();
        0
    }
    #[no_mangle]
    pub unsafe extern "C" fn cuLaunchKernel(
        f: Handle,
        x: c_uint,
        y: c_uint,
        z: c_uint,
        a: c_uint,
        b: c_uint,
        c: c_uint,
        shared: c_uint,
        _: Handle,
        p: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> c_int {
        let name = &*f.cast::<String>();
        if (y, z, b, c) != (1, 1, 1, 1) {
            stop(&format!("{name}: only one-dimensional launches are known"))
        }
        let arg = |i: usize| *p.add(i);
        DRIVER.lock().unwrap().launch(&Start {
            name,
            groups: x,
            threads: a,
            shared,
            arena: *arg(0).cast(),
            weights: *arg(1).cast(),
            args: *arg(2).cast(),
        });
        0
    }
}
