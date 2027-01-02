//! Every allocation, the parts of an arena, and the pointer type that checks
//! each access against them.
use crate::lanes::{self, block};
use std::{
    marker::PhantomData,
    ops::{Deref, DerefMut},
    sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
};

/// A range a kernel may use: an allocation or one named part of an arena.
pub struct Region {
    pub start: u64,
    pub end: u64,
    pub label: String,
    /// One past the highest byte that was touched, from the start, and how.
    pub high: AtomicU64,
    pub read: AtomicBool,
    pub wrote: AtomicBool,
}
impl Region {
    pub fn new(start: u64, bytes: u64, label: String) -> Self {
        Region {
            start,
            end: start + bytes,
            label,
            high: 0.into(),
            read: false.into(),
            wrote: false.into(),
        }
    }
    /// Whether the final byte was read or written.
    pub fn last(&self) -> bool {
        self.high.load(Relaxed) == self.end - self.start
    }
}

/// A device address. Arithmetic is free, every access is checked.
pub struct P<T>(u64, PhantomData<T>);
impl<T> Clone for P<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for P<T> {}
impl<T> P<T> {
    pub fn at(address: u64) -> Self {
        P(address, PhantomData)
    }
    /// # Safety
    /// None needed, the name and contract follow the raw pointer method.
    pub unsafe fn add(self, n: usize) -> Self {
        P::at(
            self.0
                .wrapping_add((n as u64).wrapping_mul(size_of::<T>() as u64)),
        )
    }
    pub fn cast_const(self) -> Self {
        self
    }
    pub fn cast<U>(self) -> P<U> {
        P::at(self.0)
    }
    /// # Safety
    /// The access is checked first.
    pub unsafe fn read(self) -> T {
        check(
            self.0,
            size_of::<T>() as u64,
            align_of::<T>() as u64,
            "read",
        );
        (self.0 as *const T).read()
    }
}
impl<T> Deref for P<T> {
    type Target = T;
    fn deref(&self) -> &T {
        check(
            self.0,
            size_of::<T>() as u64,
            align_of::<T>() as u64,
            "read",
        );
        // SAFETY: inside a live allocation and aligned.
        unsafe { &*(self.0 as *const T) }
    }
}
impl<T> DerefMut for P<T> {
    fn deref_mut(&mut self) -> &mut T {
        check(
            self.0,
            size_of::<T>() as u64,
            align_of::<T>() as u64,
            "write",
        );
        // SAFETY: inside a live allocation and aligned. One OS thread runs a
        // block, and two blocks never own the same word.
        unsafe { &mut *(self.0 as *mut T) }
    }
}

#[inline]
fn check(at: u64, size: u64, align: u64, what: &'static str) {
    let b = block();
    // SAFETY: the launch outlives its blocks.
    let regions = unsafe { &*b.regions };
    let inside = |r: &Region| at >= r.start && at + size <= r.end;
    let i = b.recent as usize;
    let i = if i < regions.len() && inside(&regions[i]) {
        i
    } else if let Some(i) = regions.iter().position(inside) {
        b.recent = i as u32;
        i
    } else {
        return lanes::fail(describe(regions, at, size, what));
    };
    if at % align != 0 {
        return lanes::fail(format!(
            "misaligned {size}-byte {what} in {}",
            regions[i].label
        ));
    }
    let (r, high) = (&regions[i], at + size - regions[i].start);
    if r.high.load(Relaxed) < high {
        r.high.fetch_max(high, Relaxed);
    }
    let used = if what == "read" { &r.read } else { &r.wrote };
    if !used.load(Relaxed) {
        used.store(true, Relaxed);
    }
}

fn describe(regions: &[Region], at: u64, size: u64, what: &str) -> String {
    let before = regions
        .iter()
        .filter(|r| r.start <= at)
        .max_by_key(|r| r.start);
    let after = regions
        .iter()
        .filter(|r| r.start > at)
        .min_by_key(|r| r.start);
    let mut text = format!("{size}-byte {what} outside every buffer");
    if let Some(r) = before {
        text += &format!(
            ", {} bytes past the end of {}",
            at.max(r.end) - r.end,
            r.label
        );
    }
    if let Some(r) = after {
        text += &format!(", {} bytes before the start of {}", r.start - at, r.label);
    }
    text
}
