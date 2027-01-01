//! Which bytes of a model file a block is, how many blocks are on their way,
//! and when a received file is complete. The controller runs exactly these
//! functions. Hashing, files and sockets are outside the proof.
// Verus wants these forms.
#![allow(clippy::assign_op_pattern, clippy::manual_div_ceil)]
use vstd::prelude::*;

verus! {

pub const BLOCK: u64 = 4 << 20;
/// Blocks that may be asked for and not received yet.
pub const WINDOW: u64 = 4;
/// 16 TiB. So no product or sum here can overflow.
pub const LARGEST: u64 = 1 << 44;

pub open spec fn count(bytes: int) -> int { (bytes + 0x3f_ffff) / 0x40_0000 }

pub fn blocks(bytes: u64) -> (n: u64)
    requires bytes <= LARGEST,
    ensures n == count(bytes as int), n <= 0x40_0000,
{
    assert(LARGEST == 0x1000_0000_0000 && BLOCK == 0x40_0000) by (compute);
    (bytes + (BLOCK - 1)) / BLOCK
}

/// Where a block starts and its length. Blocks follow each other without a
/// gap, and the last one ends with the file.
pub fn span(bytes: u64, index: u64) -> (r: Option<(u64, usize)>)
    requires bytes <= LARGEST,
    ensures
        r is Some <==> index < count(bytes as int),
        r matches Some((at, n)) ==> {
            &&& at == index * 0x40_0000
            &&& 0 < n <= 0x40_0000
            &&& at + n <= bytes
            &&& (index + 1 < count(bytes as int) ==> n == 0x40_0000)
            &&& (index + 1 == count(bytes as int) ==> at + n == bytes)
        },
{
    assert(LARGEST == 0x1000_0000_0000 && BLOCK == 0x40_0000) by (compute);
    if index >= blocks(bytes) {
        return None;
    }
    let at = index * BLOCK;
    let left = bytes - at;
    Some((at, if left < BLOCK { left as usize } else { BLOCK as usize }))
}

/// One file on its way in. Its blocks are written in order.
pub struct Progress { bytes: u64, total: u64, done: u64, asked: u64 }

impl Progress {
    pub closed spec fn wf(self) -> bool {
        &&& self.bytes <= LARGEST
        &&& self.total == count(self.bytes as int)
        &&& self.total <= 0x40_0000
        &&& self.done <= self.asked <= self.total
        &&& self.asked - self.done <= WINDOW
    }
    pub closed spec fn size(self) -> int { self.bytes as int }
    pub closed spec fn written(self) -> int { self.done as int }
    pub closed spec fn requested(self) -> int { self.asked as int }

    /// None for a file that is too large.
    pub fn new(bytes: u64) -> (p: Option<Self>)
        ensures
            p is Some <==> bytes <= LARGEST,
            p matches Some(p) ==> p.wf() && p.size() == bytes && p.written() == 0 && p.requested() == 0,
    {
        if bytes > LARGEST {
            return None;
        }
        Some(Progress { bytes, total: blocks(bytes), done: 0, asked: 0 })
    }

    /// The next block to ask for.
    pub fn ask(&mut self) -> (r: Option<u64>)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).size() == old(self).size(), final(self).written() == old(self).written(),
            r matches Some(i) ==> i == old(self).requested() && i < count(final(self).size()) && final(self).requested() == i + 1,
            r is None ==> final(self).requested() == old(self).requested(),
    {
        if self.asked == self.total || self.asked - self.done >= WINDOW {
            return None;
        }
        self.asked = self.asked + 1;
        Some(self.asked - 1)
    }

    /// Where the next answer belongs. None if nothing was asked.
    pub fn expects(&self) -> (r: Option<(u64, usize)>)
        requires self.wf(),
        ensures
            r is Some <==> self.written() < self.requested(),
            r matches Some((at, n)) ==> at == self.written() * 0x40_0000 && 0 < n <= 0x40_0000 && at + n <= self.size(),
    {
        if self.done == self.asked { None } else { span(self.bytes, self.done) }
    }

    /// The expected block is in the file.
    pub fn wrote(&mut self) -> (ok: bool)
        requires old(self).wf(),
        ensures
            final(self).wf(), final(self).size() == old(self).size(), final(self).requested() == old(self).requested(),
            ok == (old(self).written() < old(self).requested()),
            final(self).written() == old(self).written() + if ok { 1int } else { 0int },
    {
        if self.done == self.asked {
            return false;
        }
        self.done = self.done + 1;
        true
    }

    pub fn is_whole(&self) -> (r: bool)
        requires self.wf(),
        ensures r == (self.written() == count(self.size())),
    {
        self.done == self.total
    }

    pub fn done(&self) -> (n: u64)
        ensures n == self.written(),
    {
        self.done
    }

    /// Whether the file may get its final name: all blocks are written, and
    /// the digest over all of them is the one in the layout.
    pub fn accept(&self, got: (u128, u128), pinned: (u128, u128)) -> (ok: bool)
        requires self.wf(),
        ensures ok == (self.written() == count(self.size()) && got == pinned),
    {
        self.is_whole() && got.0 == pinned.0 && got.1 == pinned.1
    }
}

} // verus!

#[allow(dead_code)]
pub fn check() {
    for bytes in [0, 1, BLOCK - 1, BLOCK, BLOCK + 1, 3 * BLOCK, 9 * BLOCK + 7, LARGEST - 1, LARGEST] {
        let n = blocks(bytes);
        assert!(span(bytes, n).is_none());
        for i in (0..n.min(10)).chain(n.saturating_sub(3)..n) {
            let (at, len) = span(bytes, i).unwrap();
            assert_eq!(at + len as u64, if i + 1 == n { bytes } else { (i + 1) * BLOCK });
        }
    }
    assert!(Progress::new(LARGEST + 1).is_none());
    let mut p = Progress::new(6 * BLOCK + 5).unwrap();
    assert!(p.expects().is_none() && !p.wrote());
    let mut asked = 0;
    while !p.is_whole() {
        while let Some(i) = p.ask() {
            assert_eq!(i, asked);
            asked += 1;
        }
        assert!(asked <= p.done() + WINDOW && !p.accept((1, 2), (1, 2)));
        assert_eq!(p.expects().unwrap().0, p.done() * BLOCK);
        assert!(p.wrote());
    }
    assert!(asked == 7 && p.accept((1, 2), (1, 2)) && !p.accept((1, 2), (1, 3)) && !p.accept((0, 2), (1, 2)));
    println!("Passed block spans, the window and the order of a received model file.");
}
