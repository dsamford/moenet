//! Opt-in, same-host, trusted coordinator only. One bounded file beside a
//! private plan. A 16-byte pipe notification transfers exclusive ownership
//! of the slot. Never mix mappings with ordinary reads on Windows.
use moenet_reference::{prefill::slot_span, Result};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
    sync::Mutex,
};

pub(super) struct Slots {
    depth: u32,
    width: u32,
    file: Mutex<File>,
    #[cfg(not(windows))]
    path: std::path::PathBuf,
}

#[cfg(not(windows))]
impl Drop for Slots {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Slots {
    pub fn create(plan: &Path, depth: u32, payload: u32) -> Result<Self> {
        let width = payload.checked_add(16).ok_or("local frame overflow")?;
        let (_, size) = slot_span(depth, depth, width).ok_or("invalid local window")?;
        let mut name = plan.as_os_str().to_owned();
        name.push(".slots");
        let path = std::path::PathBuf::from(name);
        let mut opts = File::options();
        opts.create_new(true).read(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            // FILE_ATTRIBUTE_TEMPORARY and FILE_FLAG_DELETE_ON_CLOSE.
            opts.attributes(0x100).custom_flags(0x04000000);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts
            .open(&path)
            .map_err(|_| "cannot create exclusive local slots")?;
        let slots = Self {
            depth,
            width,
            file: Mutex::new(file),
            #[cfg(not(windows))]
            path,
        };
        slots
            .file
            .lock()
            .unwrap()
            .set_len(u64::from(size))
            .map_err(|_| "cannot size local slots")?;
        Ok(slots)
    }

    fn at(&self, seq: u32, len: usize) -> Result<std::sync::MutexGuard<'_, File>> {
        let (start, end) =
            slot_span(seq, self.depth, self.width).ok_or("invalid local sequence")?;
        if len == 0 || len > (end - start - 16) as usize {
            return Err("invalid local frame size".into());
        }
        let mut file = self.file.lock().map_err(|_| "local slots unavailable")?;
        file.seek(SeekFrom::Start(u64::from(start)))
            .map_err(|_| "local seek failed")?;
        Ok(file)
    }

    pub fn take(&self, seq: u32, header: &[u8; 16], data: &mut [u8]) -> Result<()> {
        let mut file = self.at(seq, data.len())?;
        let mut tag = [0; 16];
        file.read_exact(&mut tag).map_err(|_| "missing local tag")?;
        if tag != *header {
            return Err("stale local slot".into());
        }
        file.read_exact(data)
            .map_err(|_| "short local payload".into())
    }

    pub fn give(&self, seq: u32, mut header: [u8; 16], data: &[f32]) -> Result<()> {
        let mut file = self.at(seq, std::mem::size_of_val(data))?;
        header[0] ^= 0x80; // reply tag cannot be mistaken for a fresh request
        file.write_all(&header)
            .and_then(|_| super::queue::write_words(&mut *file, data))
            .map_err(|_| "local reply failed".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_and_aliasing_slots_are_rejected() {
        let p = std::env::temp_dir().join(format!(
            "moenet-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let s = Slots::create(&p, 2, 12).unwrap();
        assert!(Slots::create(&p, 2, 12).is_err());
        let mut dst = [0; 12];
        let mut h = [0; 16];
        h[0] = 0x4d;
        assert!(s.take(1, &h, &mut dst).is_err());
        s.give(1, h, &[1., 2., 3.]).unwrap();
        assert!(s.take(1, &h, &mut dst).is_err());
        h[0] ^= 0x80;
        s.take(1, &h, &mut dst).unwrap();
        assert_eq!(&dst[4..8], &2f32.to_le_bytes());
        assert!(s.take(2, &h, &mut dst).is_err());
        assert!(s.give(1, h, &[0.; 4]).is_err());
        assert!(s.give(0, h, &[0.]).is_err());
        h[4] = 3;
        assert!(s.take(3, &h, &mut dst).is_err());
        drop(s);
        assert!(Slots::create(&p, 2, 12).is_ok());
    }
}
