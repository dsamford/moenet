use super::abi::*;
use libloading::Library;
use moenet_reference::{binding::Pci, Result};
use serde::Deserialize;
use std::{
    ffi::{CStr, CString},
    path::{Path, PathBuf},
    ptr,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Card {
    pub backend: String,
    pub library: PathBuf,
    pub sha256: String,
    pub index: i32,
    pub arch: String,
    pub product: String,
    pub pci: Option<String>,
    pub path: String,
    pub budget_mib: u64,
}

pub struct Device {
    pub api: Api,
    pub lib: Library,
    pub handle: Ptr,
    pub limit: u64,
    pub pci: Option<Pci>,
    pub path: CString,
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe { (self.api.close)(self.handle) }
    }
}

fn field(bytes: &[u8]) -> Result<&str> {
    let n = bytes
        .iter()
        .position(|&v| v == 0)
        .ok_or("unterminated device field")?;
    std::str::from_utf8(&bytes[..n]).map_err(|_| "invalid device field".into())
}
pub fn check(code: i32, operation: &str) -> Result<()> {
    if code != 0 {
        Err(format!("native {operation} failed"))
    } else {
        Ok(())
    }
}
fn load(file: &Path, backend: &str, hash: &str) -> Result<(Library, Api)> {
    if !matches!(backend, "cuda" | "hip" | "metal" | "sycl") {
        return Err("native GPU backend required".into());
    }
    super::verify(file, hash)?;
    // SAFETY: the local operator pins a trusted library and its dependency search path.
    // The name, ABI version, exported interfaces and selected path must all agree.
    unsafe {
        let lib = library(file)?;
        let api = Api::bind(&lib)?;
        let name = (api.name)();
        if (api.version)() != 1
            || name.is_null()
            || CStr::from_ptr(name).to_bytes() != backend.as_bytes()
        {
            return Err("wrong native backend identity or ABI".into());
        }
        Ok((lib, api))
    }
}
fn info(api: &Api, index: i32) -> Result<Info> {
    // SAFETY: Info is all integers and fixed arrays, zero-filled according to v1.
    unsafe {
        if index < 0 || index >= (api.count)() {
            return Err("GPU index out of range".into());
        }
        let mut v: Info = std::mem::zeroed();
        v.size = size_of::<Info>() as u32;
        check((api.query)(index, &mut v), "device query")?;
        if v.flags & (1 << 18) != 0 || v.total == 0 || v.free > v.total {
            return Err("CPU reference or invalid GPU memory report".into());
        }
        Ok(v)
    }
}

pub fn probe(file: &Path, backend: &str, hash: &str) -> Result<()> {
    let (_lib, api) = load(file, backend, hash)?;
    let count = unsafe { (api.count)() };
    if !(1..=256).contains(&count) {
        return Err("no usable GPU".into());
    }
    for index in 0..count {
        let v = info(&api, index)?;
        println!(
            "{}",
            serde_json::json!({"backend":backend,"index":index,"arch":field(&v.arch)?,
            "product":field(&v.name)?,"driver":field(&v.driver)?,"paths":field(&v.paths)?,
            "free_bytes":v.free,"total_bytes":v.total,"max_allocation":v.max_alloc,
            "flags":v.flags,"subgroups":v.subgroups,"tile":v.tile})
        );
    }
    Ok(())
}

fn path_allowed(
    backend: &str,
    arch: &str,
    path: &str,
    flags: u64,
    groups: u32,
    tile: [u32; 3],
) -> bool {
    if flags & (1 << 18) != 0 {
        return false;
    }
    let matrix = flags & 8 != 0;
    let dot = flags & 4 != 0;
    match (backend, path) {
        ("cuda", "matrix") => matrix && groups & 32 != 0 && tile == [16, 8, 32],
        ("cuda", "dot") => dot && groups & 32 != 0,
        ("hip", "matrix") => {
            matrix && arch.starts_with("gfx12") && groups & 32 != 0 && tile == [16, 16, 16]
        }
        ("hip", "dot" | "dot-wave") => {
            dot && groups & (32 | 64) != 0 && (arch != "gfx950" || groups & 64 != 0)
        }
        ("sycl", "matrix") => matrix && matches!(tile, [8, 8 | 16, 32]) && groups & tile[1] != 0,
        ("metal", "matrix") => {
            matrix && groups & 32 != 0 && flags & (1 << 17) != 0 && !tile.contains(&0)
        }
        ("metal", "simd") => groups & 32 != 0 && flags & (1 << 17) != 0,
        _ => false,
    }
}
impl Device {
    pub fn open(c: &Card, multi: bool) -> Result<Self> {
        let (lib, api) = load(&c.library, &c.backend, &c.sha256)?;
        let i = info(&api, c.index)?;
        if c.arch.is_empty()
            || c.product.is_empty()
            || field(&i.arch)? != c.arch
            || field(&i.name)? != c.product
            || !field(&i.paths)?.split(',').any(|s| s == c.path)
            || !path_allowed(&c.backend, &c.arch, &c.path, i.flags, i.subgroups, i.tile)
        {
            return Err("physical device or compiled path mismatch".into());
        }
        if i.flags & (1 << 10) == 0 {
            return Err("missing logit-router support".into());
        }
        let pci = if let Some(id) = &c.pci {
            let expected = Pci::parse(id)?;
            let mut addr = [0u8; 32];
            unsafe {
                let location = Location::bind(&lib)?;
                check(
                    (location.location)(c.index, addr.as_mut_ptr().cast(), addr.len()),
                    "location",
                )?;
            }
            if Pci::parse(field(&addr)?)? != expected {
                return Err("PCI mismatch".into());
            }
            Some(expected)
        } else if multi || unsafe { (api.count)() } > 1 {
            return Err("explicit PCI binding required".into());
        } else {
            None
        };
        let limit = c
            .budget_mib
            .checked_mul(1 << 20)
            .ok_or("GPU budget overflow")?;
        let free = if i.free == 0 { i.total } else { i.free };
        if limit == 0 || limit > free.saturating_sub(2 << 30) {
            return Err("insufficient GPU headroom".into());
        }
        if i.free == 0 {
            eprintln!("free_memory_unknown,external_headroom_check_required");
        }
        let path = CString::new(c.path.as_str()).map_err(|_| "invalid path")?;
        let opts = Open {
            size: size_of::<Open>() as u32,
            index: c.index,
            threads: 0,
            reserved: 0,
            path: path.as_ptr(),
            options: ptr::null(),
        };
        let mut handle = ptr::null_mut();
        unsafe { check((api.open)(&opts, &mut handle), "device open")? };
        if handle.is_null() {
            return Err("null device".into());
        }
        let dev = Self {
            lib,
            api,
            handle,
            limit,
            pci,
            path,
        };
        dev.verify_path()?;
        eprintln!(
            "native,{},{},{},{},{}",
            c.backend,
            c.arch,
            c.path,
            c.index,
            field(&i.driver)?
        );
        Ok(dev)
    }
    pub fn verify_path(&self) -> Result<()> {
        let p = unsafe { (self.api.path)(self.handle) };
        if p.is_null() || unsafe { CStr::from_ptr(p) } != self.path.as_c_str() {
            return Err("native path changed".into());
        }
        Ok(())
    }
    pub fn usage(&self, f: unsafe extern "C" fn(Ptr, *mut Memory) -> i32, h: Ptr) -> Result<()> {
        let mut mem = Memory {
            size: size_of::<Memory>() as u32,
            ..Default::default()
        };
        unsafe { check(f(h, &mut mem), "memory")? };
        let bytes = mem.weights as u128 + mem.state as u128 + mem.scratch as u128;
        if mem.weights == 0 || bytes > self.limit as u128 {
            return Err("actual allocation exceeds budget or no weights loaded".into());
        }
        eprintln!(
            "allocation_bytes,{},{},{},{}",
            mem.weights, mem.state, mem.scratch, mem.host
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_generation_or_software_shortcut() {
        assert!(path_allowed("cuda", "sm_120", "matrix", 8, 32, [16, 8, 32]));
        assert!(path_allowed("hip", "gfx1201", "matrix", 8, 32, [16; 3]));
        assert!(path_allowed("hip", "gfx950", "dot", 4, 64, [0; 3]));
        assert!(!path_allowed("hip", "gfx950", "matrix", 8, 64, [16; 3]));
        assert!(!path_allowed("hip", "gfx950", "dot", 4, 32, [0; 3]));
        assert!(path_allowed(
            "sycl",
            "intel_gpu_bmg_g31",
            "matrix",
            8,
            16,
            [8, 16, 32]
        ));
        assert!(!path_allowed(
            "sycl",
            "intel_gpu_bmg_g21",
            "matrix",
            8,
            8,
            [8, 16, 32]
        ));
        assert!(path_allowed(
            "metal",
            "apple_gpu",
            "simd",
            1 << 17,
            32,
            [0; 3]
        ));
        assert!(!path_allowed(
            "metal",
            "apple_gpu",
            "matrix",
            1 << 17,
            32,
            [16; 3]
        ));
        for gpu in ["cuda", "hip", "metal", "sycl", "cpu"] {
            assert!(!path_allowed(gpu, "any", "baseline", 0, 32, [0; 3]));
            assert!(!path_allowed(gpu, "any", "matrix", 0, 32, [16, 8, 32]));
            assert!(!path_allowed(
                gpu,
                "any",
                "matrix",
                u64::MAX,
                32,
                [16, 8, 32]
            ));
        }
    }
}
