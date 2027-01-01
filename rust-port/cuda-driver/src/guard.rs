//! Puts `bounds` between the worker and the CUDA driver. The worker's own
//! code stays as it is, only the driver's entry points are replaced.
use super::{
    bounds::{self, Site, BUFFERS, FAULT, TABLE},
    Driver, Handle, Status,
};
use libloading::Library;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::{c_char, c_void, CStr, CString},
    ptr::null_mut,
    sync::{Mutex, MutexGuard, OnceLock},
};

/// CUDA_ERROR_ILLEGAL_ADDRESS and CUDA_ERROR_INVALID_IMAGE.
const ILLEGAL: Status = 700;
const IMAGE: Status = 200;

macro_rules! real {
    ($($name:ident($($param:ty),*)),* $(,)?) => {
        #[derive(Clone, Copy)]
        struct Real {
            $($name: unsafe extern "system" fn($($param),*) -> Status,)*
            current: unsafe extern "system" fn(*mut Handle) -> Status,
            global: unsafe extern "system" fn(*mut u64, *mut usize, Handle, *const c_char) -> Status,
        }
    };
}
real! {
    destroy(Handle),
    sync(),
    load_module(*mut Handle, *const c_void),
    function(*mut Handle, Handle, *const c_char),
    alloc(*mut u64, usize),
    free(u64),
    upload(u64, *const c_void, usize),
    download(*mut c_void, u64, usize),
    launch(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut *mut c_void, *mut *mut c_void),
}
static REAL: OnceLock<Real> = OnceLock::new();
fn real() -> &'static Real {
    REAL.get().expect("the driver is open")
}

struct Module {
    context: usize,
    table: u64,
    fault: u64,
    sites: Vec<Site>,
    shared: BTreeSet<String>,
    buffers: Vec<(u64, u64)>,
    /// What the card's table holds: version of the buffers, whole arenas.
    holds: Option<(u64, bool)>,
}
type Live = (u64, Vec<(u64, u64)>, usize);
#[derive(Default)]
struct State {
    /// Start to bytes, the parts inside, and the context.
    live: BTreeMap<u64, Live>,
    version: u64,
    modules: BTreeMap<usize, Module>,
    functions: BTreeMap<usize, (usize, String)>,
    launches: u64,
    /// Kernel to launches, most groups, most threads, most bytes allowed.
    seen: BTreeMap<String, (u64, u32, u32, u64)>,
    violation: Option<String>,
}
static STATE: Mutex<Option<State>> = Mutex::new(None);
struct Locked(MutexGuard<'static, Option<State>>);
impl std::ops::Deref for Locked {
    type Target = State;
    fn deref(&self) -> &State {
        self.0.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for Locked {
    fn deref_mut(&mut self) -> &mut State {
        self.0.as_mut().unwrap()
    }
}
fn state() -> Locked {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.get_or_insert_with(State::default);
    Locked(s)
}

/// The first violation since the last call, for tests.
#[allow(dead_code)]
pub fn violation() -> Option<String> {
    state().violation.take()
}
static OFF: AtomicBool = AtomicBool::new(false);
/// Leaves the kernels as they are, for a timing. Only before the driver is
/// opened for the first time.
#[allow(dead_code)]
pub fn off() {
    OFF.store(true, Ordering::Relaxed);
}
pub(super) fn armed() -> bool {
    !OFF.load(Ordering::Relaxed)
}
/// Launches with checks so far.
#[allow(dead_code)]
pub fn launches() -> u64 {
    state().launches
}
/// Allows only the first half of each buffer, as a planted error.
#[allow(dead_code)]
pub fn halve() {
    let mut s = state();
    for (bytes, parts, _) in s.live.values_mut() {
        *parts = vec![(0, *bytes / 32 * 16)];
    }
    s.version += 1;
}
/// Checks count only these bytes from `start` as live, for planted faults.
#[allow(dead_code)]
pub fn narrow(start: u64, parts: Vec<(u64, u64)>) {
    let mut s = state();
    s.live.get_mut(&start).expect("a live buffer").1 = parts;
    s.version += 1;
}

/// Mapped system memory that kernels may read too. It lives as long as the
/// current context, or until `unmapped`.
#[allow(dead_code)]
pub fn mapped(at: u64, bytes: usize) {
    let mut s = state();
    // SAFETY: the driver is loaded.
    let context = unsafe { context() };
    s.live.insert(at, (bytes as u64, vec![], context));
    s.version += 1;
}
#[allow(dead_code)]
pub fn unmapped(at: u64) {
    let mut s = state();
    s.live.remove(&at);
    s.version += 1;
}

/// The parts of an arena of this size, as `arena_map` lists them.
fn parts(bytes: usize) -> Vec<(u64, u64)> {
    let Some(path) = std::env::var_os("MOENET_ARENA_MAP") else {
        return vec![];
    };
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let size = bytes.to_string();
    let line = text
        .lines()
        .rev()
        .find(|l| l.split(' ').next() == Some(&size));
    let number = |s: &str| s.parse::<u64>().expect("arena map");
    line.map_or(vec![], |l| {
        l.split(' ')
            .skip(1)
            .map(|p| p.split_once(':').expect("arena map"))
            .map(|(a, b)| (number(a), number(b)))
            .collect()
    })
}

pub(super) fn wrap(d: &mut Driver, library: &Library) -> Result<(), String> {
    if std::env::var_os("MOENET_CUDA_GRAPH").is_some_and(|v| v != "off") {
        return Err("bounds checks don't cover recorded graphs, unset MOENET_CUDA_GRAPH".into());
    }
    // SAFETY: names and signatures as in cuda.h, the library stays loaded.
    let (current, global) = unsafe {
        (
            *library
                .get(b"cuCtxGetCurrent\0")
                .map_err(|e| e.to_string())?,
            *library
                .get(b"cuModuleGetGlobal_v2\0")
                .map_err(|e| e.to_string())?,
        )
    };
    let _ = REAL.set(Real {
        destroy: d.destroy,
        sync: d.sync,
        load_module: d.load_module,
        function: d.function,
        alloc: d.alloc,
        free: d.free,
        upload: d.upload,
        download: d.download,
        launch: d.launch,
        current,
        global,
    });
    (d.destroy, d.sync, d.load_module, d.function) = (destroy, sync, load_module, function);
    (d.alloc, d.free, d.download, d.launch) = (alloc, free, download, launch);
    eprintln!("cuda_bounds,on");
    Ok(())
}

// SAFETY of all below: each has the contract of the driver call it stands
// for. Extra calls use the same context and memory of its own module.
unsafe fn context() -> usize {
    let mut c = null_mut();
    // SAFETY: as above.
    let _ = unsafe { (real().current)(&mut c) };
    c as usize
}

/// Reads the error word of every module in this context, once it is idle.
unsafe fn check(s: &mut State) -> Status {
    // SAFETY: as above.
    let context = unsafe { context() };
    for m in s
        .modules
        .values()
        .filter(|m| m.context == context && m.holds.is_some())
    {
        let mut fault = [0u32; 8];
        // SAFETY: the module's own 32-byte global.
        let status = unsafe { (real().download)(fault.as_mut_ptr().cast(), m.fault, 32) };
        if status != 0 {
            return status;
        }
        if let Some(what) = bounds::describe(&fault, &m.sites, &m.buffers) {
            eprintln!("cuda_bounds,{what}");
            s.violation.get_or_insert(what);
            // SAFETY: as above, so that a test can go on.
            let _ = unsafe { (real().upload)(m.fault, [0u32; 8].as_ptr().cast(), 32) };
            return ILLEGAL;
        }
    }
    0
}

unsafe extern "system" fn destroy(c: Handle) -> Status {
    let mut s = state();
    eprintln!("cuda_bounds,launches,{}", s.launches);
    for (name, (launches, groups, threads, bytes)) in std::mem::take(&mut s.seen) {
        eprintln!("cuda_bounds,kernel,{name},{launches},{groups},{threads},{bytes}");
    }
    // A context takes its buffers with it, and the driver gives out their
    // addresses again.
    s.modules.retain(|_, m| m.context != c as usize);
    s.live.retain(|_, b| b.2 != c as usize);
    s.version += 1;
    // SAFETY: as above.
    unsafe { (real().destroy)(c) }
}
unsafe extern "system" fn sync() -> Status {
    let mut s = state();
    // SAFETY: as above.
    unsafe {
        match (real().sync)() {
            0 => check(&mut s),
            e => e,
        }
    }
}
unsafe extern "system" fn download(to: *mut c_void, from: u64, n: usize) -> Status {
    let mut s = state();
    // SAFETY: as above.
    unsafe {
        match (real().download)(to, from, n) {
            0 => check(&mut s),
            e => e,
        }
    }
}
unsafe extern "system" fn alloc(p: *mut u64, n: usize) -> Status {
    // SAFETY: as above.
    let status = unsafe { (real().alloc)(p, n) };
    if status == 0 {
        let mut s = state();
        // SAFETY: the driver has set it.
        let (at, context) = unsafe { (*p, context()) };
        s.live.insert(at, (n as u64, parts(n), context));
        s.version += 1;
    }
    status
}
unsafe extern "system" fn free(p: u64) -> Status {
    let mut s = state();
    s.live.remove(&p);
    s.version += 1;
    // SAFETY: as above.
    unsafe { (real().free)(p) }
}
unsafe extern "system" fn load_module(m: *mut Handle, image: *const c_void) -> Status {
    // SAFETY: an image is text with a NUL, or begins with its magic number.
    let source = unsafe { CStr::from_ptr(image.cast()) };
    let Some(source) = source.to_str().ok().filter(|s| s.contains(".address_size")) else {
        eprintln!("cuda_bounds,refused a module that is not PTX");
        return IMAGE;
    };
    let (source, sites) = match bounds::instrument(source) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("cuda_bounds,{e}");
            return IMAGE;
        }
    };
    // SAFETY: as above.
    unsafe { load(m, source, sites) }
}
/// Loads an instrumented module.
pub(super) unsafe fn load(m: *mut Handle, source: String, sites: Vec<Site>) -> Status {
    let source = CString::new(source).expect("PTX has no NUL");
    let (mut table, mut fault, mut bytes) = (0, 0, 0);
    // SAFETY: as above. Both globals are in every instrumented module.
    unsafe {
        let mut status = (real().load_module)(m, source.as_ptr().cast());
        for (at, name) in [(&mut table, TABLE), (&mut fault, FAULT)] {
            if status == 0 {
                let name = CString::new(name).unwrap();
                status = (real().global)(at, &mut bytes, *m, name.as_ptr());
            }
        }
        if status != 0 {
            return status;
        }
        eprintln!("cuda_bounds,checked instructions,{}", sites.len());
        let shared = sites
            .iter()
            .filter(|s| s.text.contains(".shared"))
            .map(|s| s.kernel.clone())
            .collect();
        state().modules.insert(
            *m as usize,
            Module {
                context: context(),
                table,
                fault,
                sites,
                shared,
                buffers: vec![],
                holds: None,
            },
        );
    }
    0
}
unsafe extern "system" fn function(f: *mut Handle, m: Handle, name: *const c_char) -> Status {
    // SAFETY: as above.
    let status = unsafe { (real().function)(f, m, name) };
    if status == 0 {
        // SAFETY: as above.
        let (f, name) = unsafe { (*f as usize, CStr::from_ptr(name)) };
        let name = name.to_string_lossy().into_owned();
        state().functions.insert(f, (m as usize, name));
    }
    status
}
#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn launch(
    f: Handle,
    x: u32,
    y: u32,
    z: u32,
    a: u32,
    b: u32,
    c: u32,
    shared: u32,
    stream: Handle,
    args: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> Status {
    let mut s = state();
    let (module, name) = s.functions[&(f as usize)].clone();
    // Uploads are staged in the arena across the parts of its later use.
    let (version, whole) = (s.version, name == "matrix_pack");
    let State { live, modules, .. } = &mut *s;
    let m = modules.get_mut(&module).expect("a loaded module");
    if m.shared.contains(&name) && shared != bounds::shared_bytes(&name) {
        let checked = bounds::shared_bytes(&name);
        eprintln!("cuda_bounds,{name} asks for {shared} shared bytes, {checked} are checked");
        return ILLEGAL;
    }
    if m.holds != Some((version, whole)) {
        m.buffers = live
            .iter()
            .filter(|(_, b)| b.2 == m.context)
            .flat_map(|(&at, (bytes, parts, _))| match parts {
                p if whole || p.is_empty() => vec![(at, at + bytes)],
                p => p.iter().map(|(i, n)| (at + i, at + i + n)).collect(),
            })
            .collect();
        if m.buffers.len() > BUFFERS {
            eprintln!("cuda_bounds,more than {BUFFERS} buffers");
            return ILLEGAL;
        }
        let mut table = vec![m.buffers.len() as u64];
        table.extend(m.buffers.iter().flat_map(|b| [b.0, b.1]));
        // SAFETY: as above. Nothing runs while the table changes.
        let status = unsafe {
            match (real().sync)() {
                0 => (real().upload)(m.table, table.as_ptr().cast(), table.len() * 8),
                e => e,
            }
        };
        if status != 0 {
            return status;
        }
        m.holds = Some((version, whole));
    }
    let bytes = m.buffers.iter().map(|b| b.1 - b.0).sum();
    s.launches += 1;
    let seen = s.seen.entry(name).or_default();
    *seen = (
        seen.0 + 1,
        seen.1.max(x * y * z),
        seen.2.max(a * b * c),
        seen.3.max(bytes),
    );
    // SAFETY: as above.
    unsafe { (real().launch)(f, x, y, z, a, b, c, shared, stream, args, extra) }
}
