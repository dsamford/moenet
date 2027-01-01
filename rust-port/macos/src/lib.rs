//! macOS calls that have no safe form. None needs administrator rights.
#![cfg(target_os = "macos")]
#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    ffi::{c_char, c_int, c_void, CStr},
    io::{Error, Result},
    ptr::null_mut,
};

extern "C" {
    fn sysctlbyname(name: *const c_char, old: *mut c_void, len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
}

/// The system's build number. It changes with every update.
pub fn build() -> Result<String> {
    let mut text = [0u8; 256];
    let mut len = text.len();
    // SAFETY: the name ends with 0, and the system writes at most `len` bytes
    // into `text`. Nothing is set.
    let status = unsafe { sysctlbyname(c"kern.osversion".as_ptr(), text.as_mut_ptr().cast(), &mut len, null_mut(), 0) };
    if status != 0 {
        return Err(Error::last_os_error());
    }
    let text = CStr::from_bytes_until_nul(&text).ok().and_then(|t| t.to_str().ok());
    match text {
        Some(t) if !t.is_empty() => Ok(t.into()),
        _ => Err(Error::other("unexpected build number of macOS")),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_system_answers() {
        assert!(super::build().unwrap().starts_with(|c: char| c.is_ascii_digit()));
    }
}
