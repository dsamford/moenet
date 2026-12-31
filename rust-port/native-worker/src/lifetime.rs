//! Install before opening any runtime. No process-global mutations after
//! library or worker thread startup. Input is local files, never a socket.
use moenet_reference::Result;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(unix)]
static STOP: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn finish_batch(_: libc::c_int) {
    STOP.store(true, Ordering::Relaxed);
}

pub fn start() -> Result<()> {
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
/// Read from ordinary worker code only. The signal handler just sets STOP.
pub fn cancelled() -> bool {
    #[cfg(unix)]
    {
        STOP.load(Ordering::Relaxed)
    }
    #[cfg(not(unix))]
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
