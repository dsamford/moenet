//! Byte-for-byte verification of explicit peer copies. The consumer reads
//! the mapped producer independently of the DMA engine. Only compact
//! acknowledgement words cross to the host, never the activation payload.
use super::{Arguments, Host, PeerCopy, Ptr, Result, WORDS};
use std::ptr::null_mut;

pub(super) const ENTRY: &str = "peer_verify";
const THREADS: u32 = 256;
const MAX_GROUPS: usize = 256;
const SCRATCH: usize = MAX_GROUPS * size_of::<u64>();

pub(super) struct Verifier {
    pub status: Ptr,
    serial: u64,
}

impl Default for Verifier {
    fn default() -> Self {
        Self {
            status: null_mut(),
            serial: 0,
        }
    }
}

pub(super) struct Check {
    kernel: Ptr,
    groups: u32,
    stamp: u64,
}

impl Host {
    /// Resolve before submitting a peer copy. Old images may still run
    /// staged sessions, but cannot perform an unchecked direct transfer.
    pub(super) fn prepare_check(&mut self, len: usize) -> Result<Check> {
        self.select()?;
        let kernel = self.entry(ENTRY)?;
        if self.threads < THREADS || self.groups == 0 || len == 0 {
            return Err("unsupported HIP peer verification geometry".into());
        }
        if self.verifier.status.is_null() {
            let mut ptr = null_mut();
            // SAFETY: the address is private to this host and never
            // becomes a public device allocation handle.
            self.api.check("allocate peer status", unsafe {
                (self.api.alloc)(&mut ptr, SCRATCH)
            })?;
            if ptr.is_null() {
                return Err("missing HIP peer status allocation".into());
            }
            self.verifier.status = ptr;
        }
        let groups = len
            .div_ceil(THREADS as usize * 16)
            .min(MAX_GROUPS)
            .min(self.groups as usize) as u32;
        let stamp = !self.verifier.serial;
        if stamp == 0 {
            return Err("HIP peer verification counter exhausted".into());
        }
        self.verifier.serial += 1;
        Ok(Check {
            kernel,
            groups,
            stamp,
        })
    }

    /// This private entry point consumes an internal destination address.
    /// The public launch API cannot dispatch it with untrusted parameters.
    pub(super) fn compare_peer(&self, src: &Host, copy: &PeerCopy, check: &Check) -> Result<()> {
        let dst = self.allocations[copy.dst].wrapping_byte_add(copy.dst_at.start);
        let mut params = [0u32; WORDS];
        for (index, n) in [dst.addr(), copy.src_at.start, copy.src_at.len()]
            .into_iter()
            .enumerate()
        {
            params[2 * index] = n as u32;
            params[2 * index + 1] = ((n as u64) >> 32) as u32;
        }
        params[6] = check.groups;
        params[7] = check.stamp as u32;
        params[8] = (check.stamp >> 32) as u32;
        params[WORDS - 1] = THREADS;
        // SAFETY: the private status buffer is at least groups * 8 bytes.
        // Clear on this stream before comparing, even on the first use.
        self.api.check("clear peer status", unsafe {
            (self.api.clear)(
                self.verifier.status,
                0,
                check.groups as usize * 8,
                self.queue.stream,
            )
        })?;
        self.launch_native(
            check.kernel,
            Arguments {
                arena: self.verifier.status,
                weights: src.allocations[copy.src],
                params,
            },
            check.groups,
            THREADS,
            false,
        )
    }

    pub(super) fn read_check(&self, check: Check) -> Result<()> {
        let mut status = [0u64; MAX_GROUPS];
        let count = check.groups as usize;
        // SAFETY: the group drain completed and restored this host's
        // device. This synchronous read borrows the initialized array.
        self.api.check("read peer status", unsafe {
            (self.api.copy)(
                status.as_mut_ptr().cast(),
                self.verifier.status,
                count * 8,
                2,
            )
        })?;
        if status[..count].iter().any(|&value| value != check.stamp) {
            return Err("HIP peer copy verification failed".into());
        }
        self.queue.ready()
    }
}
