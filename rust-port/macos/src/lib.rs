//! The few macOS calls that have no safe form: the system's build number, and
//! the request to stay awake. None needs administrator rights.
#![cfg(target_os = "macos")]
#![deny(unsafe_op_in_unsafe_fn)]

use std::{
    ffi::{c_char, c_int, c_void, CStr},
    io::{Error, Result},
    ptr::{null, null_mut},
};

type CfString = *const c_void;

extern "C" {
    fn sysctlbyname(name: *const c_char, old: *mut c_void, len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFStringCreateWithCString(allocator: *const c_void, text: *const c_char, encoding: u32) -> CfString;
    fn CFRelease(object: *const c_void);
}

#[link(name = "IOKit", kind = "framework")]
extern "C" {
    fn IOPMAssertionCreateWithName(kind: CfString, level: u32, name: CfString, id: *mut u32) -> c_int;
    fn IOPMAssertionRelease(id: u32) -> c_int;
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

struct Text(CfString);

impl Text {
    fn new(text: &CStr) -> Result<Self> {
        const UTF8: u32 = 0x0800_0100;
        // SAFETY: the text ends with 0 and is copied. Null is the usual allocator.
        let s = unsafe { CFStringCreateWithCString(null(), text.as_ptr(), UTF8) };
        if s.is_null() { Err(Error::other("no memory for a text")) } else { Ok(Self(s)) }
    }
}

impl Drop for Text {
    fn drop(&mut self) {
        // SAFETY: from a successful Create call, and released once.
        unsafe { CFRelease(self.0) };
    }
}

/// The Mac doesn't go to sleep by itself as long as this exists. The display
/// may. A closed lid, an empty battery or its owner still send it to sleep.
pub struct Awake(u32);

impl Awake {
    pub fn new() -> Result<Self> {
        const ON: u32 = 255;
        let kind = Text::new(c"PreventUserIdleSystemSleep")?;
        let name = Text::new(c"moenet session")?;
        let mut id = 0;
        // SAFETY: both texts live during the call, which writes one number.
        match unsafe { IOPMAssertionCreateWithName(kind.0, ON, name.0, &mut id) } {
            0 => Ok(Self(id)),
            code => Err(Error::other(format!("macOS refuses to stay awake, code {code:#x}"))),
        }
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        // SAFETY: the number of one successful call, released once.
        unsafe { IOPMAssertionRelease(self.0) };
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_system_answers() {
        assert!(super::build().unwrap().starts_with(|c: char| c.is_ascii_digit()));
        drop(super::Awake::new().unwrap());
    }
}
