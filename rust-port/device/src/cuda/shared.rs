//! Copies between this GPU and any other through a host buffer that both
//! drivers know, see `moenet_accelerator::Device::copy_to`. They run on the
//! default stream, in order with the launches.
use super::{cleanup, Context, Device, Driver, Handle, Library, Result};
use moenet_accelerator::{Done, Outside, Unregister};
use std::{cell::RefCell, ptr::null_mut, rc::Rc};

type Status = i32;
#[derive(Clone, Copy)]
struct Symbols {
    register: unsafe extern "system" fn(Handle, usize, u32) -> Status,
    unregister: unsafe extern "system" fn(Handle) -> Status,
    inward: unsafe extern "system" fn(u64, Handle, usize, Handle) -> Status,
    outward: unsafe extern "system" fn(Handle, u64, usize, Handle) -> Status,
    create: unsafe extern "system" fn(*mut Handle, u32) -> Status,
    record: unsafe extern "system" fn(Handle, Handle) -> Status,
    query: unsafe extern "system" fn(Handle) -> Status,
    destroy: unsafe extern "system" fn(Handle) -> Status,
}
impl Symbols {
    fn load(lib: &Library) -> Result<Self> {
        macro_rules! load {
            ($name:literal) => {
                // SAFETY: declarations from cuda.h. `Driver` keeps the
                // library loaded for the whole process.
                *unsafe { lib.get(concat!($name, "\0").as_bytes()) }.map_err(|e| e.to_string())?
            };
        }
        Ok(Self {
            register: load!("cuMemHostRegister_v2"),
            unregister: load!("cuMemHostUnregister"),
            inward: load!("cuMemcpyHtoDAsync_v2"),
            outward: load!("cuMemcpyDtoHAsync_v2"),
            create: load!("cuEventCreate"),
            record: load!("cuEventRecord"),
            query: load!("cuEventQuery"),
            destroy: load!("cuEventDestroy_v2"),
        })
    }
}

/// The address of each buffer, by its number.
type Table = Rc<RefCell<Vec<u64>>>;

struct Gpu {
    ctx: Rc<Context>,
    name: String,
    pci: Option<String>,
    calls: Symbols,
    buffers: Table,
}
struct Event(Rc<Context>, Symbols, Handle);
impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: the only handle. CUDA keeps an event that is still in use.
        let end = |api: &Driver| api.check("close event", unsafe { (self.1.destroy)(self.2) });
        cleanup(self.0.run(end));
    }
}
impl Gpu {
    fn at(&self, buffer: usize, at: usize) -> Result<u64> {
        let table = self.buffers.borrow();
        Ok(table.get(buffer).ok_or("unknown CUDA buffer")? + at as u64)
    }
}
impl Outside for Gpu {
    fn name(&self) -> &str {
        &self.name
    }
    fn pci(&self) -> Option<String> {
        self.pci.clone()
    }
    fn register(&mut self, pages: *mut u8, bytes: usize) -> Result<Option<Unregister>> {
        const PORTABLE: u32 = 1;
        let calls = self.calls;
        let status = self.ctx.run(|_| {
            // SAFETY: whole live pages. Their owner keeps them until the
            // closure below has run.
            Ok(unsafe { (calls.register)(pages.cast(), bytes, PORTABLE) })
        })?;
        if status != 0 {
            eprintln!("card_copy,CUDA refused host memory with status {status}");
            return Ok(None);
        }
        let ctx = Rc::clone(&self.ctx);
        Ok(Some(Box::new(move || {
            // SAFETY: registered once in this context, and every queue that
            // used the pages has drained.
            let end = |api: &Driver| {
                api.check("unregister host memory", unsafe {
                    (calls.unregister)(pages.cast())
                })
            };
            let result = ctx.run(end);
            let good = result.is_ok();
            cleanup(result);
            good
        })))
    }
    fn queue(
        &mut self,
        buffer: usize,
        at: usize,
        host: *mut u8,
        bytes: usize,
        inward: bool,
    ) -> Result<Done> {
        let (gpu, host, f) = (self.at(buffer, at)?, host.cast(), self.calls);
        let event = self.ctx.run(|api| {
            // SAFETY: the caller has checked both ranges, and both live until
            // the default stream has drained.
            let status = unsafe {
                if inward {
                    (f.inward)(gpu, host, bytes, null_mut())
                } else {
                    (f.outward)(host, gpu, bytes, null_mut())
                }
            };
            api.check("copy with host memory", status)?;
            let mut event = null_mut();
            // SAFETY: a valid output pointer, and CU_EVENT_DISABLE_TIMING.
            api.check("create event", unsafe { (f.create)(&mut event, 2) })?;
            let event = Event(Rc::clone(&self.ctx), f, event);
            // SAFETY: a live event and this context's default stream.
            api.check("record event", unsafe { (f.record)(event.2, null_mut()) })?;
            if cfg!(windows) {
                // The driver there may hold commands back to send several at
                // once. A query sends them. The wait below reads the result.
                // SAFETY: as above.
                let _ = unsafe { (f.query)(event.2) };
            }
            Ok(event)
        })?;
        Ok(Box::new(move || {
            const NOT_READY: i32 = 600;
            event.0.run(|api| {
                // SAFETY: a live event, recorded once.
                match unsafe { (event.1.query)(event.2) } {
                    NOT_READY => Ok(false),
                    status => api.check("query event", status).map(|()| true),
                }
            })
        }))
    }
    fn read(&mut self, buffer: usize, at: usize, to: &mut [u8]) -> Result<()> {
        let from = self.at(buffer, at)?;
        self.ctx.run(|api| {
            // SAFETY: the caller has checked the range. Waits for the copy.
            api.check("read", unsafe {
                (api.download)(to.as_mut_ptr().cast(), from, to.len())
            })
        })
    }
    fn write(&mut self, buffer: usize, at: usize, from: &[u8]) -> Result<()> {
        let to = self.at(buffer, at)?;
        self.ctx.run(|api| {
            // SAFETY: the caller has checked the range. CUDA has taken the
            // bytes when it returns.
            api.check("write", unsafe {
                (api.upload)(to, from.as_ptr().cast(), from.len())
            })
        })
    }
    fn finish(&mut self) -> Result<()> {
        // SAFETY: waits for this context.
        self.ctx
            .run(|api| api.check("finish", unsafe { (api.sync)() }))
    }
}

/// This GPU as the other drivers see it, from the first copy on.
pub(super) struct Link {
    gpu: moenet_accelerator::Device,
    buffers: Table,
}
impl Link {
    pub(super) fn expects(&self) -> bool {
        self.gpu.expects()
    }
    pub(super) fn arrive(&mut self) -> Result<()> {
        self.gpu.arrive()
    }
}
impl Device {
    /// For one copy from here or, with `into`, to a buffer.
    pub fn for_copies(&mut self, into: Option<u32>) -> Result<&mut moenet_accelerator::Device> {
        if let Some(buf) = into {
            self.buffer(buf)?.writable()?;
        }
        // Recorded launches come first.
        self.submit()?;
        if self.link.is_none() {
            let buffers = Table::default();
            let gpu = Gpu {
                ctx: Rc::clone(&self.ctx),
                name: self.name.clone(),
                pci: self.pci.clone(),
                calls: Symbols::load(&self.library)?,
                buffers: Rc::clone(&buffers),
            };
            let gpu = moenet_accelerator::Device::outside("CUDA", Box::new(gpu));
            self.link = Some(Box::new(Link { gpu, buffers }));
        }
        let link = self.link.as_mut().ok_or("no link")?;
        let known = link.buffers.borrow().len();
        let new = &self.buffers[known..];
        link.buffers.borrow_mut().extend(new.iter().map(|b| b.ptr));
        // Host buffers stay out: no byte of them is in range.
        let size = |b: &super::Buffer| if b.host.is_some() { 0 } else { b.bytes };
        link.gpu.outside_buffers(self.buffers.iter().map(size));
        Ok(&mut link.gpu)
    }
}
