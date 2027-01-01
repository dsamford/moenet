//! The few Windows calls that the controller needs and that have no safe
//! form: who may open a folder or a pipe, the free space of a disk, and a stop
//! request for a program.
//! All unsafe code of the controller on Windows is in this file.
#![cfg(windows)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    ffi::{c_void, OsStr},
    fs::{File, OpenOptions},
    io::{Error, Result},
    os::windows::{
        ffi::OsStrExt,
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    path::Path,
    ptr::{null, null_mut},
};
use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};
use windows_sys::Win32::{
    Foundation::{GetLastError, LocalFree, ERROR_ALREADY_EXISTS, ERROR_SUCCESS},
    Security::{
        Authorization::{
            ConvertSecurityDescriptorToStringSecurityDescriptorW, ConvertSidToStringSidW,
            ConvertStringSecurityDescriptorToSecurityDescriptorW, GetSecurityInfo, SetSecurityInfo,
            SDDL_REVISION_1, SE_FILE_OBJECT,
        },
        GetSecurityDescriptorDacl, GetTokenInformation, TokenUser, DACL_SECURITY_INFORMATION,
        GROUP_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION, PROTECTED_DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR,
        SECURITY_ATTRIBUTES, SECURITY_MAX_SID_SIZE, TOKEN_QUERY, TOKEN_USER,
    },
    Storage::FileSystem::{
        GetDiskFreeSpaceExW, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, READ_CONTROL, WRITE_DAC,
    },
    System::Threading::{CreateEventW, GetCurrentProcess, OpenProcessToken, SetEvent},
};

/// Memory from the system that LocalFree releases.
struct Local(*mut c_void);

impl Drop for Local {
    fn drop(&mut self) {
        // SAFETY: only built from a successful call that gives one
        // LocalAlloc block to its caller. Nothing else frees it.
        unsafe { LocalFree(self.0) };
    }
}

fn wide(s: impl AsRef<OsStr>) -> Result<Vec<u16>> {
    let mut v: Vec<u16> = s.as_ref().encode_wide().collect();
    if v.contains(&0) {
        return Err(std::io::ErrorKind::InvalidInput.into());
    }
    v.push(0);
    Ok(v)
}

/// SAFETY: `p` is a text that ends with 0.
unsafe fn text(p: *const u16) -> String {
    let mut n = 0;
    // SAFETY: the caller promises the 0 at the end, so all reads are inside.
    unsafe {
        while *p.add(n) != 0 {
            n += 1;
        }
        String::from_utf16_lossy(std::slice::from_raw_parts(p, n))
    }
}

/// The account of this process, as S-1-...
pub fn user() -> Result<String> {
    #[repr(C)]
    struct Buffer {
        token: TOKEN_USER,
        sid: [u8; SECURITY_MAX_SID_SIZE as usize],
    }
    let mut b = Buffer { token: TOKEN_USER::default(), sid: [0; SECURITY_MAX_SID_SIZE as usize] };
    let (mut token, mut written, mut out) = (null_mut(), 0, null_mut());
    // SAFETY: each output is a live variable of the right type and size. The
    // token is owned at once. The SID lies in `b`, which outlives its use.
    unsafe {
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return Err(Error::last_os_error());
        }
        let token = OwnedHandle::from_raw_handle(token);
        let size = size_of::<Buffer>() as u32;
        let to = (&raw mut b).cast();
        if GetTokenInformation(token.as_raw_handle(), TokenUser, to, size, &mut written) == 0
            || ConvertSidToStringSidW(b.token.User.Sid, &mut out) == 0
        {
            return Err(Error::last_os_error());
        }
        let out = Local(out.cast());
        Ok(text(out.0.cast()))
    }
}

/// A file or folder itself, never what a link points to.
fn open(path: &Path, access: u32) -> Result<File> {
    OpenOptions::new()
        .access_mode(access)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
}

/// Whether this is Wine, a replacement for Windows, which has no real rights.
#[cfg(any(test, feature = "wine"))]
pub fn wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    let ntdll: Vec<u16> = "ntdll.dll\0".encode_utf16().collect();
    // SAFETY: both names end with 0, and ntdll is never unloaded.
    unsafe { GetProcAddress(GetModuleHandleW(ntdll.as_ptr()), c"wine_get_version".as_ptr().cast()).is_some() }
}

/// Bytes that this user may still write into this folder.
pub fn free(dir: &Path) -> Result<u64> {
    let dir = wide(dir)?;
    let mut n = 0;
    // The system reads a text that ends with zero, and writes one number.
    if unsafe { GetDiskFreeSpaceExW(dir.as_ptr(), &mut n, null_mut(), null_mut()) } == 0 {
        return Err(Error::last_os_error());
    }
    Ok(n)
}

/// Made up, see the feature's comment in Cargo.toml.
#[cfg(feature = "wine")]
pub fn rights(path: &Path) -> Result<String> {
    if !wine() {
        return Err(Error::other("this program is for tests under Wine only"));
    }
    drop(open(path, READ_CONTROL)?);
    Ok(format!("O:{0}G:{0}D:P(A;OICI;FA;;;{0})", user()?))
}

/// Owner, group and rights of a file or folder in Windows' text form (SDDL).
#[cfg(not(feature = "wine"))]
pub fn rights(path: &Path) -> Result<String> {
    real_rights(path)
}

#[cfg_attr(feature = "wine", allow(dead_code))]
fn real_rights(path: &Path) -> Result<String> {
    let file = open(path, READ_CONTROL)?;
    let what = OWNER_SECURITY_INFORMATION | GROUP_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION;
    let (mut sd, mut out) = (null_mut(), null_mut());
    // SAFETY: the file stays open during the call. The two outputs are
    // blocks that belong to us after success, and are freed once.
    unsafe {
        let (none, no) = (null_mut(), null_mut());
        let e = GetSecurityInfo(file.as_raw_handle(), SE_FILE_OBJECT, what, none, null_mut(), no, null_mut(), &mut sd);
        if e != ERROR_SUCCESS {
            return Err(Error::from_raw_os_error(e as i32));
        }
        let sd = Local(sd);
        if ConvertSecurityDescriptorToStringSecurityDescriptorW(sd.0, SDDL_REVISION_1, what, &mut out, null_mut()) == 0 {
            return Err(Error::last_os_error());
        }
        let out = Local(out.cast());
        Ok(text(out.0.cast()))
    }
}

fn descriptor(sddl: &str) -> Result<Local> {
    let sddl = wide(sddl)?;
    let mut sd: PSECURITY_DESCRIPTOR = null_mut();
    // SAFETY: the text ends with 0. The result belongs to us after success.
    unsafe {
        if ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.as_ptr(), SDDL_REVISION_1, &mut sd, null_mut()) == 0 {
            return Err(Error::last_os_error());
        }
    }
    Ok(Local(sd))
}

/// Only the account `user` may open this folder and what will be in it. The
/// folder no longer inherits rights. What is in it already stays as it is.
pub fn protect(dir: &Path, user: &str) -> Result<()> {
    let sd = descriptor(&format!("D:P(A;OICI;FA;;;{user})"))?;
    let file = open(dir, READ_CONTROL | WRITE_DAC)?;
    let (mut present, mut list, mut default) = (0, null_mut(), 0);
    // SAFETY: the list points into `sd`, which lives until the end. An
    // absent list would mean "everybody", so it is refused.
    unsafe {
        if GetSecurityDescriptorDacl(sd.0, &mut present, &mut list, &mut default) == 0 {
            return Err(Error::last_os_error());
        }
        if present == 0 || list.is_null() {
            return Err(std::io::ErrorKind::InvalidData.into());
        }
        let what = DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION;
        match SetSecurityInfo(file.as_raw_handle(), SE_FILE_OBJECT, what, null_mut(), null_mut(), list, null()) {
            ERROR_SUCCESS => Ok(()),
            e => Err(Error::from_raw_os_error(e as i32)),
        }
    }
}

/// Runs `f` with attributes that name this account only.
fn only_me<T>(access: &str, f: impl FnOnce(*const SECURITY_ATTRIBUTES) -> Result<T>) -> Result<T> {
    let sd = descriptor(&format!("D:P(A;;{access};;;{})", user()?))?;
    f(&SECURITY_ATTRIBUTES {
        nLength: size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0,
        bInheritHandle: 0,
    })
}

/// One end of a local pipe that only this account can open.
pub fn pipe(name: &str, first: bool) -> Result<NamedPipeServer> {
    only_me("GA", |a| {
        let mut options = ServerOptions::new();
        options.first_pipe_instance(first).reject_remote_clients(true);
        // SAFETY: the attributes and their descriptor live during the call,
        // and the system copies them.
        unsafe { options.create_with_security_attributes_raw(name, a.cast_mut().cast()) }
    })
}

/// Asks another program to stop between two batches. Once set, it stays set.
pub struct Stop(OwnedHandle);

impl Stop {
    /// The name must be new. Programs of this account in this login session
    /// can open it.
    pub fn new(name: &str) -> Result<Self> {
        let name = wide(name)?;
        only_me("GA", |a| {
            // SAFETY: the attributes and the name live during the call. The
            // new handle is owned at once.
            unsafe {
                let h = CreateEventW(a, 1, 0, name.as_ptr());
                let e = GetLastError();
                if h.is_null() {
                    return Err(Error::from_raw_os_error(e as i32));
                }
                let h = OwnedHandle::from_raw_handle(h);
                if e == ERROR_ALREADY_EXISTS {
                    return Err(Error::from_raw_os_error(e as i32));
                }
                Ok(Self(h))
            }
        })
    }

    pub fn set(&self) -> Result<()> {
        // SAFETY: the handle is an event that this struct owns.
        if unsafe { SetEvent(self.0.as_raw_handle()) } == 0 {
            return Err(Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("moenet-{name}-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn a_protected_folder_names_one_account() {
        if wine() {
            return eprintln!("SKIPPED: Wine doesn't keep rights");
        }
        let (dir, me) = (temp("rights"), user().unwrap());
        assert!(me.starts_with("S-1-"));
        protect(&dir, &me).unwrap();
        let text = rights(&dir).unwrap();
        println!("{text}");
        let list = text.split_once("D:").unwrap().1;
        assert!(list.starts_with('P') && list.matches('(').count() == 1 && list.contains(";OICI;FA;;;"), "{text}");
        // A new file gets the same single entry from its folder.
        let file = dir.join("key");
        std::fs::write(&file, "x").unwrap();
        let text = rights(&file).unwrap();
        println!("{text}");
        assert!(text.split_once("D:").unwrap().1.matches('(').count() == 1, "{text}");
        assert!(protect(&dir, "nobody").is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_folder_has_free_space() {
        assert!(free(&std::env::temp_dir()).unwrap() > 0);
        assert!(free(Path::new("C:\\moenet-no-such-folder")).is_err());
    }

    #[test]
    fn a_stop_name_is_used_once() {
        let name = format!("Local\\moenet-test-{}", std::process::id());
        let stop = Stop::new(&name).unwrap();
        assert!(Stop::new(&name).is_err());
        stop.set().unwrap();
        drop(stop);
        Stop::new(&name).unwrap();
        assert!(Stop::new("a\0b").is_err());
    }
}
