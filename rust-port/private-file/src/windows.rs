use super::{Path, INVALID};
use std::fs::{File, OpenOptions};
use std::mem::{offset_of, size_of};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Component, Prefix};
use std::ptr::null_mut;
use windows_sys::Win32::{
    Foundation::{GetLastError, LocalFree, ERROR_NO_TOKEN, ERROR_SUCCESS, GENERIC_READ},
    Security::{
        Authorization::{GetSecurityInfo, SE_FILE_OBJECT},
        EqualSid, GetAce, GetLengthSid, GetSecurityDescriptorControl, GetTokenInformation,
        IsValidAcl, IsValidSid, TokenUser, ACCESS_ALLOWED_ACE, ACE_HEADER,
        DACL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
        SECURITY_MAX_SID_SIZE, SE_DACL_PRESENT, SE_DACL_PROTECTED, TOKEN_QUERY, TOKEN_USER,
    },
    Storage::FileSystem::{
        GetFileInformationByHandle, GetFileType, BY_HANDLE_FILE_INFORMATION,
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_SHARE_READ, FILE_TYPE_DISK, READ_CONTROL,
    },
    System::{
        SystemServices::ACCESS_ALLOWED_ACE_TYPE,
        Threading::{GetCurrentProcess, GetCurrentThread, OpenProcessToken, OpenThreadToken},
    },
};

const DENIED: &str = "Private experts: a protected current-user-only ACL is required";

pub(super) fn open(path: &Path) -> Result<File, &'static str> {
    // No UNC paths, device namespaces or alternate data streams.
    for part in path.components() {
        match part {
            Component::Prefix(p)
                if !matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)) =>
            {
                return Err(INVALID)
            }
            Component::Normal(s) if s.encode_wide().any(|c| c == u16::from(b':')) => {
                return Err(INVALID)
            }
            _ => {}
        }
    }
    OpenOptions::new()
        .read(true)
        .access_mode(GENERIC_READ | READ_CONTROL)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .map_err(|_| DENIED)
}

pub(super) fn check(file: &File) -> Result<u64, &'static str> {
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the borrowed file keeps the handle alive and the output
    // struct has the layout required by GetFileInformationByHandle.
    let regular = unsafe {
        GetFileType(file.as_raw_handle()) == FILE_TYPE_DISK
            && GetFileInformationByHandle(file.as_raw_handle(), &mut info) != 0
    };
    if !regular
        || info.nNumberOfLinks != 1
        || info.dwFileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY) != 0
    {
        return Err(INVALID);
    }
    // SAFETY: with_user supplies a validated SID alive for the callback.
    if !with_user(|user| unsafe { private_acl(file, user) }) {
        return Err(DENIED);
    }
    Ok((u64::from(info.nFileSizeHigh) << 32) | u64::from(info.nFileSizeLow))
}

// Keep TOKEN_USER and the SID referenced by its pointer in a single
// aligned buffer for the whole callback. Honor an impersonating thread.
fn with_user(check: impl FnOnce(PSID) -> bool) -> bool {
    #[repr(C)]
    struct Buffer {
        token: TOKEN_USER,
        extra: [u8; SECURITY_MAX_SID_SIZE as usize],
    }
    let mut buffer = Buffer {
        token: TOKEN_USER::default(),
        extra: [0; SECURITY_MAX_SID_SIZE as usize],
    };
    let mut raw = null_mut();
    let mut written = 0;
    // SAFETY: pseudo-handles are borrowed only. A successful token open
    // returns one owned handle. GetTokenInformation writes at most the
    // given capacity and returns a self-contained TOKEN_USER on success.
    unsafe {
        if OpenThreadToken(GetCurrentThread(), TOKEN_QUERY, 1, &mut raw) == 0
            && (GetLastError() != ERROR_NO_TOKEN
                || OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw) == 0)
        {
            return false;
        }
        let token = OwnedHandle::from_raw_handle(raw);
        if GetTokenInformation(
            token.as_raw_handle(),
            TokenUser,
            std::ptr::from_mut(&mut buffer).cast(),
            size_of::<Buffer>() as u32,
            &mut written,
        ) == 0
        {
            return false;
        }
        let sid = buffer.token.User.Sid;
        !sid.is_null() && IsValidSid(sid) != 0 && check(sid)
    }
}

struct Descriptor(PSECURITY_DESCRIPTOR);

impl Drop for Descriptor {
    fn drop(&mut self) {
        // SAFETY: GetSecurityInfo returns one allocation owned by us.
        unsafe {
            LocalFree(self.0);
        }
    }
}

// SAFETY: user must refer to a valid SID for the lifetime of this call.
unsafe fn private_acl(file: &File, user: PSID) -> bool {
    let (mut owner, mut acl, mut sd) = (null_mut(), null_mut(), null_mut());
    let (mut control, mut revision) = (0, 0);
    let mut entry = null_mut();
    // SAFETY: file and token are live through the call. The owner, ACL
    // and ACE are views into the returned descriptor, released only after
    // the checks. Validate the ACL before reading even the first header.
    unsafe {
        if GetSecurityInfo(
            file.as_raw_handle(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            null_mut(),
            &mut acl,
            null_mut(),
            &mut sd,
        ) != ERROR_SUCCESS
            || sd.is_null()
        {
            return false;
        }
        let sd = Descriptor(sd);
        let required = SE_DACL_PRESENT | SE_DACL_PROTECTED;
        if owner.is_null()
            || IsValidSid(owner) == 0
            || EqualSid(owner, user) == 0
            || GetSecurityDescriptorControl(sd.0, &mut control, &mut revision) == 0
            || control & required != required
            || acl.is_null()
            || IsValidAcl(acl) == 0
            || (*acl).AceCount != 1
            || GetAce(acl, 0, &mut entry) == 0
            || entry.is_null()
        {
            return false;
        }
        let header = entry.cast::<ACE_HEADER>().read_unaligned();
        let start = offset_of!(ACCESS_ALLOWED_ACE, SidStart);
        let len = GetLengthSid(owner) as usize;
        if u32::from(header.AceType) != ACCESS_ALLOWED_ACE_TYPE
            || header.AceFlags != 0
            || usize::from(header.AceSize) != start + len
        {
            return false;
        }
        // Compare exactly the SID bytes in the validated allow ACE. Never
        // infer the size of the variable-length tail from the Rust struct.
        std::slice::from_raw_parts(entry.cast::<u8>().add(start), len)
            == std::slice::from_raw_parts(owner.cast::<u8>(), len)
    }
}

#[cfg(test)]
pub(super) fn fixture(path: &Path) -> File {
    use windows_sys::Win32::{
        Foundation::GENERIC_WRITE,
        Security::{
            AddAccessAllowedAce, AddAccessDeniedAce, Authorization::SetSecurityInfo, InitializeAcl,
            ACL_REVISION, PROTECTED_DACL_SECURITY_INFORMATION,
        },
        Storage::FileSystem::{FILE_ALL_ACCESS, FILE_WRITE_ATTRIBUTES, WRITE_DAC, WRITE_OWNER},
    };
    // Only modify the initially empty, exclusively created test file.
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .share_mode(0)
        .access_mode(GENERIC_READ | GENERIC_WRITE | WRITE_DAC | WRITE_OWNER)
        .open(path)
        .unwrap();
    let grant = |deny: bool, allow: bool| {
        with_user(|user| {
            // SAFETY: storage holds the aligned ACL and two maximum-length
            // ACEs. SetSecurityInfo copies it while the user SID is live.
            let mut storage = [0u32; 64];
            let acl = storage.as_mut_ptr().cast();
            unsafe {
                if InitializeAcl(acl, std::mem::size_of_val(&storage) as u32, ACL_REVISION) == 0 {
                    return false;
                }
                // Windows may coalesce duplicate allow entries. Use a
                // distinct deny ACE that cannot merge with the user grant.
                if deny && AddAccessDeniedAce(acl, ACL_REVISION, FILE_WRITE_ATTRIBUTES, user) == 0 {
                    return false;
                }
                if allow && AddAccessAllowedAce(acl, ACL_REVISION, FILE_ALL_ACCESS, user) == 0 {
                    return false;
                }
                SetSecurityInfo(
                    file.as_raw_handle(),
                    SE_FILE_OBJECT,
                    OWNER_SECURITY_INFORMATION
                        | DACL_SECURITY_INFORMATION
                        | PROTECTED_DACL_SECURITY_INFORMATION,
                    user,
                    null_mut(),
                    acl,
                    null_mut(),
                ) == ERROR_SUCCESS
            }
        })
    };
    // Exercise empty, deny-only, and multi-entry ACLs on the same open
    // handle before writing a byte. No parent permissions are assumed.
    for (deny, allow) in [(false, false), (true, false), (true, true)] {
        assert!(grant(deny, allow));
        assert_eq!(check(&file).unwrap_err(), DENIED);
    }
    assert!(grant(false, true));
    assert_eq!(
        check(&file).expect("fixture requires a host that honors protected per-file DACLs"),
        0
    );
    file
}
