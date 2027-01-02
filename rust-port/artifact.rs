#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    file: PathBuf,
    sha256: String,
}
fn open_shards(shards: &[Artifact]) -> Result<Vec<Gguf>> {
    let mut files = Vec::new();
    for shard in shards {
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
        verify(&shard.file, &shard.sha256)?;
        if Rad::magic(&shard.file)? {
            files.push(Gguf::from_rad(Rad::open(&shard.file)?, Family::Nano)?);
            continue;
        }
        #[cfg(windows)]
        let file = Gguf::open_mapped(&shard.file)?;
        #[cfg(not(windows))]
        let file = Gguf::open(&shard.file)?;
        files.push(file);
    }
    Ok(files)
}

fn pinned(path: &Path, hash: &str) -> Result<File> {
    if !path.is_absolute()
        || !path.is_file()
        || hash.len() != 64
        || !hash.bytes().all(|x| x.is_ascii_hexdigit())
    {
        return Err("expected an absolute path and a trusted SHA-256".into());
    }
    File::open(path).map_err(|_| "cannot open pinned file".into())
}

fn verify(path: &Path, hash: &str) -> Result<()> {
    let file = pinned(path, hash)?;
    digest(&file, &file, hash, lifetime::boundary)
}

fn digest(
    file: &File,
    mut from: impl Read,
    hash: &str,
    boundary: impl FnMut() -> Result<()>,
) -> Result<()> {
    // Length selects the I/O strategy only. Always authenticate through EOF.
    let large = file.metadata().is_ok_and(|m| m.len() >= 64 << 20);
    let sha = hash_stream(&mut from, 4 << 20, large, boundary)?;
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
