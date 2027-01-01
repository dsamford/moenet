//! Small copies to and from the card through page-locked memory.
//!
//! For more than a few KiB from ordinary memory the runtime locks the pages
//! of the caller's slice for each copy and lets them go afterwards. That
//! takes hundreds of microseconds, the copy itself less than ten. So the
//! bytes go through one buffer that stays locked. Switch:
//! MOENET_HIP_COPY=pinned|direct.
use super::*;

/// 16 rows of the widest model fit. Weights are larger and go directly.
pub(super) const ROOM: usize = 256 << 10;

pub(super) struct Bounce {
    on: bool,
    pub(super) memory: Ptr,
}

impl Bounce {
    pub(super) fn new() -> Result<Self> {
        let on = match std::env::var("MOENET_HIP_COPY").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("direct") => false,
            Ok("pinned") => true,
            _ => return Err("expected MOENET_HIP_COPY=pinned or direct".into()),
        };
        Ok(Self::set(on))
    }
    pub(super) fn set(on: bool) -> Self {
        Self {
            on,
            memory: null_mut(),
        }
    }
}

impl Host {
    /// Takes the locked buffer if this copy should go through it. It comes
    /// back only after the copy reported success. After a failure nobody
    /// knows whether the card still uses it, so it is never used or freed
    /// again: it stays locked until the process ends.
    fn take_locked(&mut self, bytes: usize) -> Result<Option<Ptr>> {
        if !self.bounce.on || bytes == 0 || bytes > ROOM {
            return Ok(None);
        }
        let mut memory = std::mem::replace(&mut self.bounce.memory, null_mut());
        if memory.is_null() {
            self.select()?;
            // SAFETY: a valid output pointer. `release` frees the memory.
            self.api.check("allocate locked host memory", unsafe {
                (self.api.host_alloc)(&mut memory, ROOM, SHARED)
            })?;
            if memory.is_null() {
                return Err("HIP returned no host memory".into());
            }
        }
        Ok(Some(memory))
    }

    /// A blocking copy to the card. The caller has waited for its work.
    pub(super) fn upload(&mut self, to: Ptr, data: &[u8]) -> Result<()> {
        let locked = self.take_locked(data.len())?;
        let mut from = data.as_ptr();
        if let Some(memory) = locked {
            // SAFETY: the buffer has room for the slice and nobody uses it.
            unsafe {
                memory
                    .cast::<u8>()
                    .copy_from_nonoverlapping(from, data.len())
            };
            from = memory.cast();
        }
        // SAFETY: the caller checked the device region, and the host memory
        // lives until the copy has returned.
        let copied = self.api.check("upload", unsafe {
            (self.api.copy)(to, from.cast(), data.len(), 1)
        });
        self.put_back(locked, copied)
    }

    /// A blocking copy from the card. The caller has waited for its work.
    pub(super) fn readback(&mut self, from: Ptr, dst: &mut [u8]) -> Result<()> {
        let locked = self.take_locked(dst.len())?;
        let to = locked.unwrap_or(dst.as_mut_ptr().cast());
        // SAFETY: as in `upload`.
        let copied = self.api.check("readback", unsafe {
            (self.api.copy)(to, from, dst.len(), 2)
        });
        if let (Some(memory), Ok(())) = (locked, &copied) {
            // SAFETY: the copy is complete and has filled this many bytes.
            unsafe {
                memory
                    .cast::<u8>()
                    .copy_to_nonoverlapping(dst.as_mut_ptr(), dst.len());
            }
        }
        self.put_back(locked, copied)
    }

    fn put_back(&mut self, locked: Option<Ptr>, copied: Result<()>) -> Result<()> {
        match (locked, &copied) {
            (Some(memory), Ok(())) => self.bounce.memory = memory,
            (Some(_), Err(_)) => self.bounce.on = false,
            (None, _) => (),
        }
        copied
    }
}
