//! Read parts of one file on several threads.
//!
//! One thread gets 1 to 2 GB/s from a file that is already in memory on our
//! ZFS pool, four get 6 GB/s, so a single reader holds up a graphics card.
use crate::Result;
use std::fs::File;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};

/// For each card that loads. Several cards may load at once.
pub const THREADS: usize = 4;
/// One piece of a large tensor.
const PIECE: usize = 8 << 20;

/// Fill every buffer from its place in the file. Places count from the start
/// of the file, so the threads share the handle and nobody's position. After
/// an error the contents of the buffers are unknown.
pub(crate) fn fill(file: &File, jobs: Vec<(u64, &mut [u8])>) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let threads = THREADS.min(jobs.len());
    let jobs = Mutex::new(jobs.into_iter());
    let failed = AtomicBool::new(false);
    let work = || -> Result<()> {
        while !failed.load(Ordering::Relaxed) {
            let job = jobs.lock().map_err(|_| "failed file reader")?.next();
            let Some((at, data)) = job else { break };
            if let Err(e) = file.read_exact_at(data, at) {
                failed.store(true, Ordering::Relaxed);
                return Err(format!("cannot read {} bytes at {at}: {e}", data.len()));
            }
        }
        Ok(())
    };
    if threads < 2 {
        return work();
    }
    std::thread::scope(|s| {
        // The caller reads as well, so a thread that cannot start costs time only.
        let more: Vec<_> = (1..threads)
            .filter_map(|_| std::thread::Builder::new().spawn_scoped(s, work).ok())
            .collect();
        let mut result = work();
        for t in more {
            let other = t.join().map_err(|_| "a file reader panicked".to_string());
            result = result.and(other.and_then(|r| r));
        }
        result
    })
}

/// One range in pieces.
pub(crate) fn whole(file: &File, at: u64, data: &mut [u8]) -> Result<()> {
    at.checked_add(data.len() as u64)
        .ok_or("file range overflow")?;
    let pieces = data.chunks_mut(PIECE).enumerate();
    fill(
        file,
        pieces.map(|(i, d)| (at + (i * PIECE) as u64, d)).collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_come_from_their_places_and_a_short_file_fails() {
        let path = std::env::temp_dir().join(format!("moenet-readers-{}", std::process::id()));
        let bytes: Vec<u8> = (0..2 * PIECE + 4099)
            .map(|i| (i * 31 % 251) as u8)
            .collect();
        std::fs::write(&path, &bytes).unwrap();
        let file = File::open(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let mut data = vec![0; bytes.len() - 7];
        whole(&file, 7, &mut data).unwrap();
        assert!(data == bytes[7..]);
        assert!(whole(&file, 8, &mut data).is_err());
        assert!(whole(&file, u64::MAX, &mut data).is_err());
        whole(&file, 0, &mut []).unwrap();
        // Any order, and more jobs than threads.
        let mut parts = vec![vec![0; 1000]; 9];
        let place = |i: usize| (9 - i) * 1237;
        let jobs = parts.iter_mut().enumerate();
        fill(
            &file,
            jobs.map(|(i, d)| (place(i) as u64, &mut d[..])).collect(),
        )
        .unwrap();
        for (i, d) in parts.iter().enumerate() {
            assert!(d[..] == bytes[place(i)..place(i) + 1000]);
        }
        let mut two = [vec![0; 10], vec![0; 10]];
        let [a, b] = &mut two;
        assert!(fill(&file, vec![(0, a), (bytes.len() as u64, b)]).is_err());
    }
}
