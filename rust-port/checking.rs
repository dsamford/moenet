// Model files that are used while their digests are still being calculated.
// The directory is read before that, so its parsers bound every size and
// offset themselves. Nothing that follows from the weights may leave the
// program before `Checks::finish`.

/// The digests that are still missing. Dropping them stops the calculation.
#[must_use]
struct Checks(Vec<Check>);

#[cfg(unix)]
struct Check {
    file: File,
    before: [i64; 7],
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    result: Option<std::thread::JoinHandle<Result<()>>>,
}
#[cfg(not(unix))]
struct Check {
    file: File,
}

/// Reads at positions of its own, so the loader can seek in the same file.
#[cfg(unix)]
struct Positioned(File, u64);
#[cfg(unix)]
impl Read for Positioned {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = std::os::unix::fs::FileExt::read_at(&self.0, buf, self.1)?;
        self.1 += n as u64;
        Ok(n)
    }
}

/// What changes if somebody writes to the file or replaces it.
#[cfg(unix)]
fn identity(m: &std::fs::Metadata) -> [i64; 7] {
    use std::os::unix::fs::MetadataExt;
    let (inode, size) = (m.ino() as i64, m.size() as i64);
    [
        m.dev() as i64,
        inode,
        size,
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    ]
}

/// Like `open_shards`, but the files are checked while they are in use.
#[cfg(unix)]
fn open_checking(shards: &[Artifact]) -> Result<(Vec<Gguf>, Checks)> {
    let (mut files, mut checks) = (vec![], Checks(vec![]));
    for shard in shards {
        let mut file = pinned(&shard.file, &shard.sha256)?;
        let again = || file.try_clone().map_err(|_| "cannot share pinned file");
        let (read, keep) = (again()?, again()?);
        let before = identity(&file.metadata().map_err(|_| "cannot stat pinned file")?);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (hash, stopped) = (shard.sha256.clone(), stop.clone());
        let work = move || {
            let from = Positioned(read.try_clone().map_err(|_| "cannot share pinned file")?, 0);
            digest(&read, from, &hash, || {
                if stopped.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err("the file check was given up".into());
                }
                lifetime::boundary()
            })
        };
        let result = std::thread::Builder::new()
            .name("file check".into())
            .spawn(work)
            .map_err(|_| "cannot start the file check")?;
        checks.0.push(Check {
            file: keep,
            before,
            stop,
            result: Some(result),
        });
        files.push(if Rad::starts(&mut file)? {
            Gguf::from_rad(Rad::read(file)?, Family::Nano)?
        } else {
            Gguf::read(file)?
        });
    }
    Ok((files, checks))
}

/// Elsewhere the loader and a check can't share one open file.
#[cfg(not(unix))]
fn open_checking(shards: &[Artifact]) -> Result<(Vec<Gguf>, Checks)> {
    checked(open_shards(shards)?, shards)
}

/// Files whose digests are already known to be right.
#[cfg(not(unix))]
fn checked(files: Vec<Gguf>, shards: &[Artifact]) -> Result<(Vec<Gguf>, Checks)> {
    let open = |s: &Artifact| File::open(&s.file).map_err(|_| "cannot open pinned file");
    let all = shards.iter().map(|s| Ok(Check { file: open(s)? }));
    Ok((files, Checks(all.collect::<Result<_>>()?)))
}

impl Checks {
    /// The first file, from its beginning. Not while weights are loaded.
    fn first(&self) -> Result<File> {
        let file = self.0.first().ok_or("no model file")?;
        let mut file = file
            .file
            .try_clone()
            .map_err(|_| "cannot share pinned file")?;
        std::io::Seek::rewind(&mut file).map_err(|_| "cannot read pinned file")?;
        Ok(file)
    }

    /// Waits until all files are known to be the right ones.
    #[cfg(unix)]
    fn finish(mut self) -> Result<()> {
        let start = Instant::now();
        for c in &mut self.0 {
            let result = c.result.take().ok_or("the file check is missing")?;
            result.join().map_err(|_| "the file check failed")??;
            let after = c.file.metadata().map_err(|_| "cannot stat pinned file")?;
            if identity(&after) != c.before {
                return Err("a model file was changed while it was loaded".into());
            }
        }
        eprintln!("file_check_wait_ns,{}", start.elapsed().as_nanos());
        Ok(())
    }
    #[cfg(not(unix))]
    fn finish(self) -> Result<()> {
        Ok(())
    }
}

#[cfg(unix)]
impl Drop for Checks {
    fn drop(&mut self) {
        for c in &self.0 {
            c.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        for r in self.0.iter_mut().filter_map(|c| c.result.take()) {
            let _ = r.join();
        }
    }
}

#[cfg(all(test, unix))]
mod checking_tests {
    use super::*;

    /// One tensor of 32 values with 8 bits each, after `name`.
    fn file(folder: &Path, name: &str) -> (PathBuf, Vec<u8>) {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        [1, 0, name.len() as u64]
            .iter()
            .for_each(|n| b.extend(n.to_le_bytes()));
        b.extend(name.as_bytes());
        b.extend(1u32.to_le_bytes());
        b.extend(32u64.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 34, 7);
        let path = folder.join(name);
        std::fs::write(&path, &b).unwrap();
        (path, b)
    }

    fn open(path: &Path, bytes: &[u8]) -> Result<(Vec<Gguf>, Checks)> {
        let sha256 = format!("{:x}", Sha256::digest(bytes));
        open_checking(&[Artifact {
            file: path.into(),
            sha256,
        }])
    }

    #[test]
    fn a_file_counts_only_after_its_whole_digest() {
        let folder = std::env::temp_dir().join(format!("checking-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (path, good) = file(&folder, "output.weight");
        let (mut files, checks) = open(&path, &good).unwrap();
        let mut first = vec![];
        checks.first().unwrap().read_to_end(&mut first).unwrap();
        assert_eq!(first, good);
        assert!(files[0].load_tensor("output.weight", 1 << 20).is_ok());
        checks.finish().unwrap();

        // Only the last weight is wrong, so the file opens and loads.
        let mut bad = good.clone();
        *bad.last_mut().unwrap() ^= 1;
        std::fs::write(&path, &bad).unwrap();
        let (mut files, checks) = open(&path, &good).unwrap();
        assert!(files[0].load_tensor("output.weight", 1 << 20).is_ok());
        assert_eq!(checks.finish().unwrap_err(), "artifact digest mismatch");

        // The right file, but somebody writes to it before the end.
        std::fs::write(&path, &good).unwrap();
        let (_, mut checks) = open(&path, &good).unwrap();
        let result = checks.0[0].result.take().unwrap().join().unwrap();
        checks.0[0].result = Some(std::thread::spawn(move || result));
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&path, &good).unwrap();
        assert!(checks.finish().unwrap_err().contains("was changed"));
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn a_damaged_directory_is_refused_before_anything_is_reserved() {
        let folder = std::env::temp_dir().join(format!("header-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (path, good) = file(&folder, "output.weight");
        // Every single byte of the directory, and numbers as large as possible.
        for at in 0..good.len() - 34 {
            for value in [0, 0x7f, 0xff] {
                let mut bad = good.clone();
                bad[at] = value;
                if bad == good {
                    continue;
                }
                std::fs::write(&path, &bad).unwrap();
                // A few stay valid, like another name. The digest finds those.
                if let Ok((_, checks)) = open(&path, &good) {
                    assert!(checks.finish().is_err(), "byte {at}");
                }
            }
        }
        for at in [8, 16, 24, 49, 61] {
            let mut bad = good.clone();
            bad[at..at + 8].fill(0xff);
            std::fs::write(&path, &bad).unwrap();
            assert!(open(&path, &good).is_err(), "number at {at}");
        }
        std::fs::remove_dir_all(&folder).unwrap();
    }
}
