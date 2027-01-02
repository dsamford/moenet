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
    // Rust drops fields in declaration order. Unmap before releasing
    // the last read lease, even when a window outlives the main view.
    view: memmap2::Mmap,
    guard: std::sync::Arc<File>,
    extent: Option<(u64, usize)>,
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
        let view = Self::map_guarded(&file, None)?;
        Ok((
            file.try_clone()?,
            Self {
                view,
                guard: std::sync::Arc::new(file),
                extent: None,
            },
        ))
    }

    fn map_guarded(file: &File, window: Option<(u64, usize)>) -> io::Result<memmap2::Mmap> {
        let mut options = memmap2::MmapOptions::new();
        if let Some((offset, length)) = window {
            // memmap2 aligns the OS view and exposes just the requested bytes.
            options.offset(offset).len(length);
        }
        // SAFETY: open denies concurrent write and delete sharing before
        // inspecting the file. Keep that same read handle alive until after
        // unmapping. No write-capable handle or mutable view is exposed.
        // As with the fork, storage must honor Windows sharing semantics
        // and have no external writable views for the mapping's lifetime.
        unsafe { options.map(file) }
    }

    /// Independently droppable view, relative to this mapping. No read of
    /// the parent payload and no new path lookup or change to its address.
    pub fn window(&self, range: std::ops::Range<usize>) -> io::Result<Self> {
        if range.is_empty() || range.end > self.view.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid checkpoint window",
            ));
        }
        // The root length is at most isize::MAX and every exposed
        // descendant range is contained in its parent.
        let base = self.extent.map_or(0, |(start, _)| start);
        let extent = Some((base + range.start as u64, range.len()));
        let view = Self::map_guarded(&self.guard, extent)?;
        Ok(Self {
            view,
            guard: self.guard.clone(),
            extent,
        })
    }

    /// Return touched pages to Windows between independent streamed blocks.
    /// The original immutable handle remains open. A failed replacement
    /// preserves the old mapping, and exclusive access rules out live slices.
    pub fn renew(&mut self) -> io::Result<()> {
        let fresh = Self::map_guarded(&self.guard, self.extent)?;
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
