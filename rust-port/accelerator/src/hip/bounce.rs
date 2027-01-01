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
    /// The locked buffer if this copy should go through it.
    fn bounce(&mut self, bytes: usize) -> Result<Option<Ptr>> {
        if !self.bounce.on || bytes == 0 || bytes > ROOM {
            return Ok(None);
        }
        if self.bounce.memory.is_null() {
            self.select()?;
            let mut memory = null_mut();
            // SAFETY: a valid output pointer. `release` frees the memory.
            self.api.check("allocate locked host memory", unsafe {
                (self.api.host_alloc)(&mut memory, ROOM, SHARED)
            })?;
            if memory.is_null() {
                return Err("HIP returned no host memory".into());
            }
            self.bounce.memory = memory;
        }
        Ok(Some(self.bounce.memory))
    }

    /// A blocking copy to the card. The caller has waited for its work.
    pub(super) fn upload(&mut self, to: Ptr, data: &[u8]) -> Result<()> {
        let locked = self.bounce(data.len())?;
        // SAFETY: the caller checked the device region. The buffer has room
        // for the slice, and no earlier copy still uses it: all of them
        // block until they are complete.
        self.api.check("upload", unsafe {
            let mut from = data.as_ptr();
            if let Some(memory) = locked {
                memory
                    .cast::<u8>()
                    .copy_from_nonoverlapping(from, data.len());
                from = memory.cast();
            }
            (self.api.copy)(to, from.cast(), data.len(), 1)
        })
    }

    /// A blocking copy from the card. The caller has waited for its work.
    pub(super) fn readback(&mut self, from: Ptr, dst: &mut [u8]) -> Result<()> {
        let locked = self.bounce(dst.len())?;
        let to = locked.unwrap_or(dst.as_mut_ptr().cast());
        // SAFETY: as in `upload`.
        self.api.check("readback", unsafe {
            (self.api.copy)(to, from, dst.len(), 2)
        })?;
        if let Some(memory) = locked {
            // SAFETY: the copy is complete and has filled this many bytes.
            unsafe {
                memory
                    .cast::<u8>()
                    .copy_to_nonoverlapping(dst.as_mut_ptr(), dst.len());
            }
        }
        Ok(())
    }
}
