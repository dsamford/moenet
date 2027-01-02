#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    file: PathBuf,
    sha256: String,
}
#[cfg(any(windows, test))]
fn shard_override(value: Option<&std::ffi::OsStr>) -> Result<Option<bool>> {
    match value.map(std::ffi::OsStr::to_str) {
        None | Some(Some("auto")) => Ok(None),
        Some(Some("0")) => Ok(Some(false)),
        Some(Some("1")) => Ok(Some(true)),
        _ => Err("MOENET_CUDA_SHARD_READS must be auto, 0 or 1".into()),
    }
}
fn open_shards(shards: &[Artifact]) -> Result<Vec<Gguf>> {
    // The standalone native worker includes this file without a cuda feature.
    #[cfg(windows)]
    #[allow(unexpected_cfgs)]
    if cfg!(feature = "cuda") && shards.len() == 3 {
        if shard_override(std::env::var_os("MOENET_CUDA_SHARD_READS").as_deref())? == Some(true) {
            return shard_triplet(2, |i, check| open_shard(&shards[i], check));
        }
    }
    shards
        .iter()
        .map(|s| open_shard(s, lifetime::boundary))
        .collect()
}

// The caller reads shard zero. If a helper cannot start, the caller also
// reads that shard in turn. A failure cancels only higher indices, so the
// earliest error in checkpoint order wins even if a later one arrives first.
#[cfg(any(windows, test))]
fn shard_triplet<T: Send>(
    helpers: usize,
    read: impl Fn(usize, &dyn Fn() -> Result<()>) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let failed = AtomicUsize::new(3);
    let load = |i| {
        let check = || {
            lifetime::boundary()?;
            if i > failed.load(Ordering::Acquire) {
                return Err("earlier checkpoint shard failed".into());
            }
            Ok(())
        };
        check()?;
        read(i, &check).inspect_err(|_| {
            failed.fetch_min(i, Ordering::Release);
        })
    };
    std::thread::scope(|scope| {
        let workers = [1, 2].map(|i| {
            let load = &load;
            if i <= helpers {
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || load(i))
                    .ok()
            } else {
                None
            }
        });
        let mut results = vec![load(0)];
        for (i, worker) in workers.into_iter().enumerate() {
            // Always join both helpers, including after a failed first read.
            results.push(match worker {
                Some(handle) => handle
                    .join()
                    .unwrap_or_else(|_| Err("checkpoint reader failed".into())),
                None => load(i + 1),
            });
        }
        results.into_iter().collect()
    })
}

fn open_shard(shard: &Artifact, boundary: impl Fn() -> Result<()>) -> Result<Gguf> {
    // Hold a read lease from before hashing through guarded mapping
    // creation. Both qualification runs borrow these exact views.
    #[cfg(windows)]
    let _guard = {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        File::options()
            .read(true)
            .share_mode(FILE_SHARE_READ)
            .open(&shard.file)
            .map_err(|_| "cannot guard pinned checkpoint")?
    };
    verify_with(&shard.file, &shard.sha256, boundary)?;
    if Rad::magic(&shard.file)? {
        return Gguf::from_rad(Rad::open(&shard.file)?, Family::Nano);
    }
    #[cfg(windows)]
    let file = Gguf::open_mapped(&shard.file)?;
    #[cfg(not(windows))]
    let file = Gguf::open(&shard.file)?;
    Ok(file)
}

fn verify(path: &Path, hash: &str) -> Result<()> {
    verify_with(path, hash, lifetime::boundary)
}

fn verify_with(path: &Path, hash: &str, boundary: impl Fn() -> Result<()>) -> Result<()> {
    if !path.is_absolute()
        || !path.is_file()
        || hash.len() != 64
        || !hash.bytes().all(|x| x.is_ascii_hexdigit())
    {
        return Err("expected an absolute path and a trusted SHA-256".into());
    }
    let mut file = File::open(path).map_err(|_| "cannot open pinned file")?;
    // Length selects the I/O strategy only. Always authenticate through EOF.
    let large = file.metadata().is_ok_and(|m| m.len() >= 64 << 20);
    let sha = hash_stream(&mut file, 4 << 20, large, boundary)?;
    if !format!("{:x}", sha.finalize()).eq_ignore_ascii_case(hash) {
        return Err("artifact digest mismatch".into());
    }
    Ok(())
}

fn hash_stream(
    file: &mut impl Read,
    chunk: usize,
    large: bool,
    mut boundary: impl FnMut() -> Result<()>,
) -> Result<Sha256> {
    let mut read = |buf: &mut [u8]| -> Result<usize> {
        boundary()?;
        file.read(buf).map_err(|_| "cannot hash pinned file".into())
    };
    // One ordered SHA state. The caller owns all reads, including error
    // and cancellation handling. A helper hashes one buffer while the next
    // read fills the other. No copies, independent chunk hashes or seeks.
    if large {
        use std::sync::mpsc::sync_channel;
        const FAILED: &str = "pinned file hash worker failed";
        let digest = std::thread::scope(|scope| -> Result<Option<Sha256>> {
            let (submit, pending) = sync_channel::<(Vec<u8>, usize)>(1);
            let (recycle, available) = sync_channel(2);
            let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                let mut sha = Sha256::new();
                for (buf, n) in pending {
                    sha.update(&buf[..n]);
                    // The receiver can disappear on read error or cancellation.
                    if recycle.send(buf).is_err() {
                        break;
                    }
                }
                sha
            });
            // No input has been consumed if the OS declined the helper.
            let Ok(worker) = worker else { return Ok(None) };
            let mut buf = vec![0; chunk];
            let mut spare = Some(vec![0; chunk]);
            loop {
                let n = read(&mut buf)?;
                if n == 0 {
                    break;
                }
                submit.send((buf, n)).map_err(|_| FAILED)?;
                buf = match spare.take() {
                    Some(next) => next,
                    None => available.recv().map_err(|_| FAILED)?,
                };
            }
            drop(submit);
            Ok(Some(worker.join().map_err(|_| FAILED)?))
        })?;
        if let Some(sha) = digest {
            return Ok(sha);
        }
    }
    let mut buf = vec![0; chunk];
    let mut sha = Sha256::new();
    loop {
        let n = read(&mut buf)?;
        if n == 0 {
            return Ok(sha);
        }
        sha.update(&buf[..n]);
    }
}

#[cfg(test)]
mod artifact_tests {
    use super::*;

    #[test]
    fn shard_auto_is_absence_not_a_forced_parallel_read() {
        use std::ffi::OsStr;
        assert_eq!(shard_override(None).unwrap(), None);
        assert_eq!(shard_override(Some(OsStr::new("auto"))).unwrap(), None);
        assert_eq!(shard_override(Some(OsStr::new("0"))).unwrap(), Some(false));
        assert_eq!(shard_override(Some(OsStr::new("1"))).unwrap(), Some(true));
        for bad in ["", "2", "auto "] {
            assert!(shard_override(Some(OsStr::new(bad))).is_err());
        }
    }

    #[test]
    fn shard_order_survives_partial_and_full_fallback() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for helpers in 0..=2 {
            let calls = [const { AtomicUsize::new(0) }; 3];
            let files = shard_triplet(helpers, |i, check| {
                check()?;
                calls[i].fetch_add(1, Ordering::Relaxed);
                Ok(10 - i)
            })
            .unwrap();
            assert_eq!(files, [10, 9, 8]);
            assert_eq!(calls.map(AtomicUsize::into_inner), [1, 1, 1]);
        }
    }

    #[test]
    fn shard_error_is_ordered_and_stops_unstarted_reads() {
        for helpers in 0..=2 {
            let result = shard_triplet(helpers, |i, check| {
                check()?;
                if i == 0 {
                    Ok(i)
                } else {
                    Err(format!("bad shard {i}"))
                }
            });
            assert_eq!(result.unwrap_err(), "bad shard 1");
        }
        let result = shard_triplet::<()>(0, |i, _| {
            assert_eq!(i, 0);
            Err("first shard failed".into())
        });
        assert_eq!(result.unwrap_err(), "first shard failed");
    }

    #[test]
    fn digest_matches_serial_across_short_reads_and_sha_padding() {
        let bytes = (0..259).map(|i| (i * 31) as u8).collect::<Vec<_>>();
        for n in [0, 1, 3, 55, 56, 63, 64, 65, 127, 128, 259] {
            let input = &bytes[..n];
            let (first, rest) = input.split_at(n.min(3));
            for large in [false, true] {
                let sha = hash_stream(&mut first.chain(rest), 16, large, || Ok(())).unwrap();
                assert_eq!(sha.finalize(), Sha256::digest(input));
            }
        }
    }

    #[test]
    fn incomplete_stream_never_returns_a_digest() {
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("read failed"))
            }
        }
        for large in [false, true] {
            let bytes = &[3; 71][..];
            let result = hash_stream(&mut bytes.chain(Broken), 16, large, || Ok(()));
            assert_eq!(result.err().as_deref(), Some("cannot hash pinned file"));
            let mut remaining = bytes;
            let mut reads = 0;
            let stopped = hash_stream(&mut remaining, 16, large, || {
                reads += 1;
                if reads == 3 {
                    return Err("stopped".into());
                }
                Ok(())
            });
            assert_eq!(stopped.err().as_deref(), Some("stopped"));
            assert_eq!(remaining.len(), 71 - 32);
        }
    }
}
