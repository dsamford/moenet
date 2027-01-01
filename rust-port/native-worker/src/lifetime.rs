//! Install before opening any runtime. No process-global mutations after
//! library or worker thread startup. Input is local files, never a socket.
use moenet_reference::Result;
#[cfg(any(unix, windows))]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(any(unix, windows))]
static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn finish_batch(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

/// Windows has no signal that a program can catch and that another one can
/// send. The launcher makes an event, and names it in MOENET_STOP_EVENT. The
/// wait below never blocks. It costs one system call per boundary.
#[cfg(windows)]
mod event {
    use super::*;
    use std::{ffi::c_void, os::windows::ffi::OsStrExt, ptr::null_mut, sync::atomic::AtomicPtr};

    type Handler = unsafe extern "system" fn(u32) -> i32;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenEventW(access: u32, inherit: i32, name: *const u16) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
        fn SetConsoleCtrlHandler(handler: Option<Handler>, add: i32) -> i32;
    }

    /// Open until the process ends. Null without a launcher.
    static EVENT: AtomicPtr<c_void> = AtomicPtr::new(null_mut());

    /// Windows calls this on a thread of its own.
    unsafe extern "system" fn finish_batch(kind: u32) -> i32 {
        STOP.store(true, Ordering::Relaxed);
        // After a closed window, logoff or shutdown, Windows ends the process
        // as soon as this returns, or after some seconds.
        if kind >= 2 {
            loop {
                std::thread::park();
            }
        }
        1
    }

    pub fn install() -> Result<()> {
        if let Some(name) = std::env::var_os("MOENET_STOP_EVENT") {
            const SYNCHRONIZE: u32 = 0x0010_0000;
            let name: Vec<u16> = name.encode_wide().chain([0]).collect();
            // SAFETY: the name ends with 0 and lives during the call.
            let handle = unsafe { OpenEventW(SYNCHRONIZE, 0, name.as_ptr()) };
            if handle.is_null() {
                return Err("cannot open the launcher's stop event".into());
            }
            EVENT.store(handle, Ordering::Relaxed);
        }
        // SAFETY: the handler only touches a static and its own thread.
        if unsafe { SetConsoleCtrlHandler(Some(finish_batch), 1) } == 0 {
            return Err("cannot install batch stop".into());
        }
        Ok(())
    }

    pub fn is_set() -> bool {
        let handle = EVENT.load(Ordering::Relaxed);
        // SAFETY: the handle is never closed. 0 ms only looks.
        !handle.is_null() && unsafe { WaitForSingleObject(handle, 0) } == 0
    }
}

pub fn start() -> Result<()> {
    #[cfg(windows)]
    event::install()?;
    #[cfg(target_os = "linux")]
    {
        let keys: Vec<_> = ["HSA_USERPTR_FOR_PAGED_MEM", "HSA_USE_SVM"]
            .into_iter()
            .filter(|k| std::env::var_os(k).is_some())
            .collect();
        for (k, v) in moenet_reference::roster::queue_defaults(true, &keys) {
            // This binary is still single-threaded. The parent and other workers
            // keep their original environments.
            std::env::set_var(k, v);
        }
    }
    #[cfg(unix)]
    unsafe {
        // No driver calls, heap operations, IO or unwinding in a signal handler.
        // Restart interrupted syscalls. The owner checks STOP at boundaries
        // and the HIP worker also polls it while waiting on device streams.
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = finish_batch as *const () as usize;
        action.sa_flags = libc::SA_RESTART;
        libc::sigemptyset(&mut action.sa_mask);
        for sig in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            if libc::sigaction(sig, &action, std::ptr::null_mut()) != 0 {
                return Err("cannot install batch stop".into());
            }
        }
    }
    Ok(())
}
/// Read from ordinary worker code only. The handlers just set STOP.
pub fn cancelled() -> bool {
    #[cfg(unix)]
    {
        STOP.load(Ordering::Relaxed)
    }
    #[cfg(windows)]
    {
        STOP.load(Ordering::Relaxed) || event::is_set()
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

pub fn boundary() -> Result<()> {
    if cancelled() {
        return Err("stopped at safe boundary, incomplete run".into());
    }
    Ok(())
}
