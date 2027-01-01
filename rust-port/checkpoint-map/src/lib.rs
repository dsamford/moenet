//! Small OS boundary for immutable, local checkpoints. Never expose
//! a mapping from a caller-provided (possibly writable or shared) handle.
//! The guard outlives the view, even after the GGUF index is dropped.
use std::{fs::File, io, path::Path};

#[cfg(all(windows, target_pointer_width = "64"))]
mod paging;
#[cfg(all(windows, target_pointer_width = "64"))]
pub use paging::{memory, prefetch, PinGuard};
#[cfg(not(all(windows, target_pointer_width = "64")))]
pub fn memory() -> Option<(u64, u64, u64)> {
    None
}
#[cfg(not(all(windows, target_pointer_width = "64")))]
pub fn prefetch(_: &[&[u8]]) -> bool {
    false
}

#[cfg(all(windows, target_pointer_width = "64"))]
#[derive(Debug)]
pub struct Mapping {
    view: memmap2::Mmap,
    _guard: File,
}

#[cfg(all(windows, target_pointer_width = "64"))]
impl Mapping {
    /// Use only local, immutable regular files. Never replace or modify
    /// a checkpoint through a writable mapping or a nonlocal filesystem.
    pub fn open(path: &Path) -> io::Result<(File, Self)> {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        let file = File::options()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() == 0 || meta.len() > isize::MAX as u64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid checkpoint extent",
            ));
        }
        let view = Self::map_guarded(&file)?;
        Ok((file.try_clone()?, Self { view, _guard: file }))
    }

    fn map_guarded(file: &File) -> io::Result<memmap2::Mmap> {
        // SAFETY: open denies concurrent write and delete sharing before
        // inspecting the file. Keep that same read handle alive until after
        // unmapping. No write-capable handle or mutable view is exposed.
        // As with the fork, storage must honor Windows sharing semantics
        // and have no external writable views for the mapping's lifetime.
        unsafe { memmap2::MmapOptions::new().map(file) }
    }

    /// Return touched pages to Windows between independent streamed blocks.
    /// The original immutable handle remains open. A failed replacement
    /// preserves the old mapping, and exclusive access rules out live slices.
    pub fn renew(&mut self) -> io::Result<()> {
        let fresh = Self::map_guarded(&self._guard)?;
        if fresh.len() != self.view.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint length changed",
            ));
        }
        self.view = fresh;
        Ok(())
    }

    pub fn bytes(&self) -> &[u8] {
        &self.view
    }
}

#[cfg(not(all(windows, target_pointer_width = "64")))]
#[derive(Debug)]
pub enum Mapping {}

#[cfg(not(all(windows, target_pointer_width = "64")))]
impl Mapping {
    pub fn open(_: &Path) -> io::Result<(File, Self)> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "read-only mapping requires 64-bit Windows",
        ))
    }

    pub fn bytes(&self) -> &[u8] {
        match *self {}
    }
}
