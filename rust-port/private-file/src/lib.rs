//! Read-only boundary for keyed expert lists. The caller selects a trusted
//! directory. The final component must itself be a private regular file.
//! No paths, file contents or OS diagnostics are propagated to the caller.
#![deny(unsafe_op_in_unsafe_fn)]

use std::path::Path;

#[cfg(any(unix, windows))]
const MAX_BYTES: u64 = 1 << 24;
const INVALID: &str = "Private experts: expected a single regular list file of at most 16 MiB";

/// Check the same open file before and after a bounded read. No second
/// path lookup is used for either the access decision or the data.
#[cfg(any(unix, windows))]
pub fn read(path: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let mut file = platform::open(path)?;
    let len = platform::check(&file)?;
    if len > MAX_BYTES {
        return Err(INVALID.into());
    }
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes).map_err(|_| INVALID)?;
    if file.read(&mut [0]).map_err(|_| INVALID)? != 0 || platform::check(&file)? != len {
        return Err(INVALID.into());
    }
    Ok(bytes)
}

#[cfg(not(any(unix, windows)))]
pub fn read(_: &Path) -> Result<Vec<u8>, String> {
    Err(INVALID.into())
}

#[cfg(unix)]
mod platform {
    use super::{Path, INVALID, MAX_BYTES};
    use std::fs::{symlink_metadata, File, Metadata, OpenOptions};
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};

    fn validate(m: &Metadata) -> Result<u64, &'static str> {
        if !m.is_file() || m.nlink() != 1 || m.len() > MAX_BYTES {
            return Err(INVALID);
        }
        // SAFETY: getuid has no parameters or preconditions. Use the
        // caller's real UID, matching the coordinator's process.getuid().
        if m.uid() != unsafe { libc::getuid() } || m.mode() & 0o077 != 0 {
            return Err("Private experts: expected a list owned by this account with chmod 600");
        }
        Ok(m.len())
    }

    pub(super) fn open(path: &Path) -> Result<File, &'static str> {
        // Avoid opening devices in the normal case. The handle check is
        // authoritative if another process replaces the directory entry.
        validate(&symlink_metadata(path).map_err(|_| INVALID)?)?;
        OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_NOCTTY)
            .open(path)
            .map_err(|_| INVALID)
    }

    pub(super) fn check(file: &File) -> Result<u64, &'static str> {
        validate(&file.metadata().map_err(|_| INVALID)?)
    }
}

#[cfg(windows)]
#[path = "windows.rs"]
mod platform;

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::*;
    use std::fs::{self, OpenOptions};
    use std::io::Write;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    struct Temp(PathBuf);
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fixture() -> (Temp, PathBuf) {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("moenet-test-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("private [test] 'α.json");
        let temp = Temp(dir);
        #[cfg(windows)]
        let mut file = platform::fixture(&path);
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&path)
                .unwrap()
        };
        file.write_all(b"synthetic").unwrap();
        (temp, path)
    }

    #[test]
    fn only_a_single_regular_file_is_accepted() {
        let (dir, path) = fixture();
        assert_eq!(read(&path).unwrap(), b"synthetic");
        assert!(read(&dir.0).is_err());
        let other = path.with_extension("copy");
        fs::hard_link(&path, &other).unwrap();
        assert!(read(&path).is_err());
        assert!(read(&other).is_err());
        fs::remove_file(other).unwrap();
        let file = OpenOptions::new().write(true).open(&path).unwrap();
        file.set_len(MAX_BYTES + 1).unwrap();
        drop(file);
        assert!(read(&path).is_err());
    }

    #[test]
    fn errors_are_redacted() {
        let (dir, path) = fixture();
        let alias = dir.0.join("another.json");
        #[cfg(unix)]
        {
            use std::os::unix::fs::{symlink, PermissionsExt};
            symlink(&path, &alias).unwrap();
            assert!(read(&alias).is_err());
            fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
        }
        #[cfg(windows)]
        {
            // Creating symlinks can require elevated privileges.
            if std::os::windows::fs::symlink_file(&path, &alias).is_ok() {
                assert!(read(&alias).is_err());
            } else {
                eprintln!("Windows symlink check skipped: fixture creation unavailable");
            }
            fs::remove_file(&path).unwrap();
        }
        let error = read(&path).unwrap_err();
        assert!(!error.contains("synthetic"));
        assert!(!error.contains("private [test]"));
    }
}
