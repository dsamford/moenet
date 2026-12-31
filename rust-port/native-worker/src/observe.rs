//! mnb_expert_read_v2 only reports data after the device completed a batch.
//! Copy no pointers or raw expert lists into reports. Check complete windows
//! and keep a position-indexed digest to verify replay under overlap.
use crate::{
    abi::*,
    device::{check, Device},
};
use moenet_reference::Result;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
};

type Sink = unsafe extern "C" fn(Ptr, i32, u32, u32, *const i32, f32, f32, f32) -> i32;
type Read = unsafe extern "C" fn(Ptr, Option<Sink>, Ptr) -> i32;
pub struct Observer {
    read: Read,
    expected: Vec<i32>,
    seen: usize,
    pos: usize,
    rows: usize,
    ids: BTreeMap<(i32, usize), [u8; 32]>,
    concurrent: bool,
    timed: usize,
    sums: [f64; 3],
}
impl Observer {
    pub fn enable(d: &Device, h: Ptr, blocks: Vec<i32>, backend: &str) -> Result<Option<Self>> {
        let concurrent = std::env::var_os("MOENET_EXPERT_OVERLAP").as_deref() == Some("1".as_ref());
        let requested = std::env::var_os("MNB_EXPERT_FILE").is_some_and(|s| !s.is_empty());
        if concurrent && !matches!(backend, "cuda" | "hip") {
            return Err("backend lacks native branch overlap".into());
        }
        if !requested || blocks.is_empty() {
            return Ok(None);
        }
        let read = unsafe {
            *d.lib
                .get::<Read>(b"mnb_expert_read_v2\0")
                .map_err(|_| "missing native expert recorder")?
        };
        unsafe { check(read(h, None, ptr::null_mut()), "enable recorder")? }
        Ok(Some(Self {
            read,
            expected: blocks,
            seen: 0,
            pos: 0,
            rows: 0,
            ids: BTreeMap::new(),
            concurrent,
            timed: 0,
            sums: [0.; 3],
        }))
    }
    pub fn observe(&mut self, h: Ptr, pos: usize, rows: usize) -> Result<()> {
        self.seen = 0;
        self.pos = pos;
        self.rows = rows;
        let read = self.read;
        unsafe {
            check(
                read(h, Some(sink), ptr::from_mut(self).cast()),
                "route replay",
            )?
        };
        if self.seen != self.expected.len() {
            return Err("incomplete native expert report".into());
        }
        Ok(())
    }
    fn record(&mut self, b: i32, ids: &[i32], times: [f32; 3]) -> Result<()> {
        if self.expected.get(self.seen) != Some(&b) || ids.len() != self.rows * 10 {
            return Err("out of order expert window".into());
        }
        for (row, selected) in ids.chunks_exact(10).enumerate() {
            let mut digest = Sha256::new();
            for (i, id) in selected.iter().enumerate() {
                if !(0..512).contains(id) || selected[..i].contains(id) {
                    return Err("bad routing IDs".into());
                }
                digest.update(id.to_le_bytes());
            }
            let hash = digest.finalize().into();
            if self
                .ids
                .insert((b, self.pos + row), hash)
                .is_some_and(|old| old != hash)
            {
                return Err("routing IDs changed across replay".into());
            }
        }
        let [work, main, both] = times;
        let counts = times == [-1.; 3];
        if !times.iter().all(|v| v.is_finite())
            || !(counts
                || work >= 0.
                    && (if self.concurrent {
                        main >= 0. && both >= 0. && both <= work.min(main)
                    } else {
                        main == -1. && both == -1.
                    }))
        {
            return Err("invalid overlap timing".into());
        }
        if !counts {
            self.timed += 1;
            for (a, v) in self.sums.iter_mut().zip(times) {
                *a += v.max(0.) as f64
            }
        }
        self.seen += 1;
        Ok(())
    }
    pub fn report(&self) {
        eprintln!(
            "expert_windows,{},timed,{},concurrent,{},device_ms,{:?}",
            self.ids.len(),
            self.timed,
            self.concurrent,
            self.sums
        );
    }
}
unsafe extern "C" fn sink(
    ctx: Ptr,
    b: i32,
    r: u32,
    k: u32,
    ids: *const i32,
    a: f32,
    m: f32,
    i: f32,
) -> i32 {
    // v2 supplies a transient array of r*k integers synchronously on this thread.
    if ctx.is_null() || ids.is_null() || !ids.is_aligned() || !(1..=16).contains(&r) || k != 10 {
        return -1;
    }
    let ok = catch_unwind(AssertUnwindSafe(|| unsafe {
        let o = &mut *ctx.cast::<Observer>();
        r as usize == o.rows
            && o.record(b, slice::from_raw_parts(ids, (r * k) as usize), [a, m, i])
                .is_ok()
    }));
    if matches!(ok, Ok(true)) {
        0
    } else {
        -1
    }
}
