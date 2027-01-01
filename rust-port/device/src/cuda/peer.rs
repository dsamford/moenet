//! A destination-owned, nonblocking stream pulls from an enabled source.
//! Cross-context events order both queues. No host fence on the success path.
use super::{cleanup, Device, Driver, Handle, Library, Result};
use std::{
    ptr::null_mut,
    sync::{Arc, Weak},
};

type CanAccess = unsafe extern "system" fn(*mut i32, i32, i32) -> i32;
type Enable = unsafe extern "system" fn(Handle, u32) -> i32;
type Create = unsafe extern "system" fn(*mut Handle, u32) -> i32;
type Record = unsafe extern "system" fn(Handle, Handle) -> i32;
type Wait = unsafe extern "system" fn(Handle, Handle, u32) -> i32;
type Destroy = unsafe extern "system" fn(Handle) -> i32;
type CopyPeer = unsafe extern "system" fn(u64, Handle, u64, Handle, usize, Handle) -> i32;

#[derive(Clone, Copy)]
struct Symbols {
    can_access: CanAccess,
    enable: Enable,
    create_stream: Create,
    create_event: Create,
    record: Record,
    wait: Wait,
    copy: CopyPeer,
    destroy_stream: Destroy,
    destroy_event: Destroy,
}
impl Symbols {
    fn load(lib: &Library) -> Result<Self> {
        // SAFETY: ABI declarations from cuda.h. The destination holds the
        // driver library for the entire lifetime of these function pointers.
        unsafe {
            macro_rules! load {
                ($name:literal, $ty:ty) => {
                    *lib.get::<$ty>(concat!($name, "\0").as_bytes())
                        .map_err(|e| e.to_string())?
                };
            }
            Ok(Self {
                can_access: load!("cuDeviceCanAccessPeer", CanAccess),
                enable: load!("cuCtxEnablePeerAccess", Enable),
                create_stream: load!("cuStreamCreate", Create),
                create_event: load!("cuEventCreate", Create),
                record: load!("cuEventRecord", Record),
                wait: load!("cuStreamWaitEvent", Wait),
                copy: load!("cuMemcpyPeerAsync", CopyPeer),
                destroy_stream: load!("cuStreamDestroy_v2", Destroy),
                destroy_event: load!("cuEventDestroy_v2", Destroy),
            })
        }
    }
}

// Context handles (and device ordinals) can be recycled. Only cache
// immutable denials and successful grants while the source token is live.
pub(super) struct Endpoint {
    gpu: i32,
    token: Arc<()>,
    access: Vec<(Weak<()>, bool)>,
    symbols: Option<Symbols>,
    stream: Handle,
    event: Handle,
}

impl Endpoint {
    pub(super) fn new(gpu: i32) -> Self {
        Self {
            gpu,
            token: Arc::new(()),
            access: Vec::new(),
            symbols: None,
            stream: null_mut(),
            event: null_mut(),
        }
    }

    pub(super) fn active(&self) -> bool {
        !self.event.is_null()
    }

    fn cached(&mut self, src: &Self) -> Option<bool> {
        if self.gpu == src.gpu {
            return Some(false);
        }
        self.access.retain(|(token, _)| token.strong_count() != 0);
        self.access
            .iter()
            .find(|(key, _)| key.as_ptr() == Arc::as_ptr(&src.token))
            .map(|&(_, value)| value)
    }

    fn link(&mut self, api: &Driver, lib: &Library, src: &Device) -> Result<bool> {
        if let Some(value) = self.cached(&src.peer) {
            return Ok(value);
        }
        let f = match self.symbols {
            Some(f) => f,
            None => *self.symbols.insert(Symbols::load(lib)?),
        };
        let mut supported = 0;
        // SAFETY: the destination is current and both devices were obtained
        // via cuDeviceGet. Access is directional, destination reads source.
        api.check("query peer", unsafe {
            (f.can_access)(&mut supported, self.gpu, src.peer.gpu)
        })?;
        let status = match supported {
            0 => None,
            // SAFETY: src is live, flags must be zero. Access is released
            // by CUDA when either private context is destroyed.
            1 => Some(unsafe { (f.enable)(src.ctx.raw, 0) }),
            _ => return Err("invalid CUDA peer capability".into()),
        };
        let allowed = match status {
            Some(0 | 704) => true,         // SUCCESS or PEER_ACCESS_ALREADY_ENABLED
            None | Some(217) => false,     // PEER_ACCESS_UNSUPPORTED
            Some(711) => return Ok(false), // TOO_MANY_PEERS can be temporary
            Some(code) => {
                api.check("enable peer", code)?;
                unreachable!()
            }
        };
        self.access.push((Arc::downgrade(&src.peer.token), allowed));
        eprintln!("cuda_peer_access,{},{},{}", self.gpu, src.peer.gpu, allowed);
        Ok(allowed)
    }

    fn event(&mut self, api: &Driver, f: Symbols) -> Result<Handle> {
        if self.event.is_null() {
            let mut event = null_mut();
            // SAFETY: called in the owning context, CU_EVENT_DISABLE_TIMING.
            api.check("create peer event", unsafe {
                (f.create_event)(&mut event, 2)
            })?;
            self.event = event;
            // A source that never pulls has no symbols of its own.
            self.symbols = Some(f);
        }
        Ok(self.event)
    }

    pub(super) fn drain(&self, api: &Driver) -> Result<()> {
        if self.active() {
            // SAFETY: on teardown a context may still owe another context
            // its source allocation. Its default stream contains a wait for
            // that DMA. Context destruction then releases stream and event.
            api.check("finish peer transfers", unsafe { (api.sync)() })?;
        }
        Ok(())
    }
}

impl Endpoint {
    /// Called with the context current, once it is idle.
    pub(super) fn close(&mut self, api: &Driver) {
        let Some(f) = self.symbols else { return };
        // SAFETY: made in this context and used for the last time. CUDA keeps
        // an event alive for streams of other contexts that still wait on it.
        unsafe {
            if !self.stream.is_null() {
                let stream = std::mem::replace(&mut self.stream, null_mut());
                cleanup(api.check("destroy peer stream", (f.destroy_stream)(stream)));
            }
            if !self.event.is_null() {
                let event = std::mem::replace(&mut self.event, null_mut());
                cleanup(api.check("destroy peer event", (f.destroy_event)(event)));
            }
        }
    }
}

impl Device {
    /// A true result orders the copy between prior and subsequent work on
    /// *both* GPUs. False means the topology cannot provide a direct link and
    /// no copy was submitted. A driver error must abort the run.
    pub fn try_peer_copy(
        &mut self,
        dst: u32,
        dst_offset: usize,
        src: &mut Self,
        src_buf: u32,
        src_offset: usize,
        len: usize,
    ) -> Result<bool> {
        let target = self.buffer(dst)?;
        target.writable()?;
        let to = target.at(dst_offset, len)?;
        let from = src.buffer(src_buf)?.at(src_offset, len)?;
        if len == 0 {
            return Err("empty CUDA peer transfer".into());
        }
        src.ctx.check_live()?;
        self.submit()?;
        src.submit()?;
        self.ctx.run(|api| {
            if !self.peer.link(api, &self.library, src)? {
                return Ok(false);
            }
            let f = self.peer.symbols.expect("enabled CUDA peer symbols");
            if self.peer.stream.is_null() {
                let mut stream = null_mut();
                // SAFETY: CU_STREAM_NON_BLOCKING in the destination context.
                // A NULL-stream peer copy could serialize both devices.
                api.check("create peer stream", unsafe {
                    (f.create_stream)(&mut stream, 1)
                })?;
                self.peer.stream = stream;
            }
            let stream = self.peer.stream;
            let fence = self.peer.event(api, f)?;
            let ready = src.ctx.run(|driver| {
                let event = src.peer.event(driver, f)?;
                // SAFETY: source context and source default stream.
                driver.check("record peer producer", unsafe {
                    (f.record)(event, null_mut())
                })?;
                Ok(event)
            })?;
            // SAFETY: the destination is current again. CUDA permits a stream
            // to wait on a foreign event. Each wait takes a snapshot of the
            // event's last record, so the fence can be re-recorded below.
            unsafe {
                api.check("record peer destination", (f.record)(fence, null_mut()))?;
                api.check("wait for peer destination", (f.wait)(stream, fence, 0))?;
                api.check("wait for peer producer", (f.wait)(stream, ready, 0))?;
            }
            let submitted = (|| -> Result<()> {
                // SAFETY: both byte ranges were checked against owned buffers.
                // Destination consumers and source reuse wait for the copy.
                // On failure drain the destination or quarantine both contexts.
                unsafe {
                    api.check(
                        "peer DMA",
                        (f.copy)(to, self.ctx.raw, from, src.ctx.raw, len, stream),
                    )?;
                    api.check("record peer completion", (f.record)(fence, stream))?;
                    api.check("order peer consumer", (f.wait)(null_mut(), fence, 0))?;
                }
                src.ctx.run(|driver| {
                    // SAFETY: the source stream can reuse its allocation only
                    // after the destination has finished reading those bytes.
                    driver.check("order peer source reuse", unsafe {
                        (f.wait)(null_mut(), fence, 0)
                    })
                })
            })();
            if let Err(e) = submitted {
                // A failed source-context pop may have changed the current
                // context. Explicitly push the destination for the drain.
                if let Err(drain) = self.ctx.run(|driver| self.peer.drain(driver)) {
                    // The source may lack a completion wait. Synchronizing it
                    // alone cannot authorize reusing or freeing its buffers.
                    self.ctx.quarantined.set(true);
                    src.ctx.quarantined.set(true);
                    return Err(format!("{e}; {drain}; both CUDA contexts quarantined"));
                }
                return Err(e);
            }
            Ok(true)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn directed_access_expires_with_the_source_context() {
        let mut dst = Endpoint::new(1);
        assert_eq!(dst.cached(&Endpoint::new(1)), Some(false));
        let mut src = Endpoint::new(0);
        assert_eq!(dst.cached(&src), None);
        dst.access.push((Arc::downgrade(&src.token), true));
        assert_eq!(dst.cached(&src), Some(true));
        assert_eq!(src.cached(&dst), None);
        drop(src);
        let replacement = Endpoint::new(0);
        assert_eq!(dst.cached(&replacement), None);
        assert!(dst.access.is_empty());
    }
}
