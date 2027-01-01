//! Small copies to and from the card through page-locked memory.
//!
//! Copies of more than 64 KiB from ordinary memory take the runtime 110 to
//! 155 us longer than from page-locked memory (R9700, 192 KiB, HIP 10.1), and
//! four rows of Nano between two cards are 144 KiB. So the bytes go through
//! one buffer per opened card that stays locked. MOENET_HIP_COPY=direct
//! switches it off.
use super::*;
use std::sync::atomic::{compiler_fence, Ordering};

/// 16 rows of the widest model fit. Weights are larger and go directly.
pub(super) const ROOM: usize = 256 << 10;

pub(super) struct Bounce {
    on: bool,
    pub(super) memory: Ptr,
}

impl Bounce {
    pub(super) fn new() -> Result<Self> {
        let on = match std::env::var("MOENET_HIP_COPY").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("pinned") => true,
            Ok("direct") => false,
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
            eprintln!(
                "hip_copy,pinned,device,{},locked_host_bytes,{ROOM}",
                self.ordinal
            );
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
        self.put_back(locked, data.len(), copied)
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
        self.put_back(locked, dst.len(), copied)
    }

    /// Nothing of a request stays behind in the buffer: the bytes just
    /// copied are erased before it goes back.
    fn put_back(&mut self, locked: Option<Ptr>, used: usize, copied: Result<()>) -> Result<()> {
        match (locked, &copied) {
            (Some(memory), Ok(())) => {
                // SAFETY: the copy is complete, so nobody else uses it.
                // The fence keeps the store, although nobody reads it here.
                unsafe { memory.cast::<u8>().write_bytes(0, used) };
                std::hint::black_box(memory);
                compiler_fence(Ordering::SeqCst);
                self.bounce.memory = memory;
            }
            (Some(_), Err(_)) => self.bounce.on = false,
            (None, _) => (),
        }
        copied
    }
}
