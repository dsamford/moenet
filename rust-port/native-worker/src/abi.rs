//! Private ABI v1 bindings for 69345d1, runtime/backend/moenet_backend.h.
//! Only load local, trusted, reviewed libraries. Device calls are thread-affine.
use libloading::Library;
use moenet_reference::Result;
use std::ffi::{c_char, c_void};
use std::path::Path;
pub type Ptr = *mut c_void;
pub type Name = *const c_char;
pub type Status = i32;

#[repr(C)]
pub struct Info {
    pub size: u32,
    reserved: u32,
    pub flags: u64,
    pub total: u64,
    pub free: u64,
    pub max_alloc: u64,
    pub subgroups: u32,
    pub tile: [u32; 3],
    pub name: [u8; 96],
    pub arch: [u8; 32],
    pub driver: [u8; 64],
    pub paths: [u8; 128],
}
#[repr(C)]
pub struct Open {
    pub size: u32,
    pub index: i32,
    pub threads: i32,
    pub reserved: u32,
    pub path: Name,
    pub options: Name,
}
#[repr(C)]
pub struct Layer {
    pub id: i32,
    pub mixer: u32,
    pub ffn: u32,
    pub reserved: u32,
}
#[repr(C)]
pub struct Desc {
    pub size: u32,
    pub parts: u32,
    pub layers: *const Layer,
    pub count: u32,
    pub capacity: u32,
    pub rows: u32,
    pub rollback: u32,
    pub dims: [u32; 17],
    pub params: [f32; 5],
}
#[repr(C)]
pub struct Tensor {
    pub size: u32,
    pub kind: u32,
    pub block: i32,
    pub reserved: u32,
    pub name: Name,
    pub k: u64,
    pub n: u64,
    pub m: u64,
    pub data: *const c_void,
    pub bytes: u64,
}
#[derive(Default)]
#[repr(C)]
pub struct Memory {
    pub size: u32,
    pub reserved: u32,
    pub weights: u64,
    pub state: u64,
    pub scratch: u64,
    pub host: u64,
}
#[repr(C)]
pub struct PoolDesc {
    pub size: usize,
    pub latent: u32,
    pub width: u32,
    pub jobs: u32,
    pub clamp: f32,
}
#[repr(C)]
pub struct Job {
    pub slot: u32,
    pub row: u32,
}
#[repr(C)]
pub struct Helpers {
    pub context: Ptr,
    pub start: unsafe extern "C" fn(Ptr, i32, u32, *const i32, *const f32) -> i32,
    pub finish: unsafe extern "C" fn(Ptr, *mut i32, *mut f32) -> i32,
}
const _: () = {
    assert!(usize::BITS == 64 && cfg!(target_endian = "little"));
    assert!(size_of::<Info>() == 376 && size_of::<Desc>() == 120);
    assert!(size_of::<Open>() == 32 && size_of::<Tensor>() == 64);
    assert!(size_of::<Layer>() == 16 && size_of::<Memory>() == 40);
    assert!(size_of::<PoolDesc>() == 24 && size_of::<Job>() == 8 && size_of::<Helpers>() == 24);
};

macro_rules! bindings {
    ($ty:ident, $($field:ident:$symbol:ident($($arg:ty),*) -> $ret:ty),+ $(,)?)=>{
        pub struct $ty {$(pub $field:unsafe extern "C" fn($($arg),*)->$ret,)+}
        impl $ty {
            // SAFETY: the library is pinned to the audited C ABI and must outlive all bindings.
            pub unsafe fn bind(lib:&Library)->Result<Self>{
                unsafe {Ok(Self{$($field:*lib.get::<unsafe extern "C" fn($($arg),*)->$ret>(
                    concat!(stringify!($symbol),"\0").as_bytes()
                ).map_err(|_|concat!("missing native export ",stringify!($symbol)))?,)+})}
            }
        }
    };
}
bindings!(Api,
    version:mnb_abi_version()->u32,
    name:mnb_backend_name()->Name,
    count:mnb_device_count()->i32,
    query:mnb_device_query(i32,*mut Info)->Status,
    open:mnb_open(*const Open,*mut Ptr)->Status,
    path:mnb_path(Ptr)->Name,
    close:mnb_close(Ptr)->(),
    create:mnb_segment_create(Ptr,*const Desc,*mut Ptr)->Status,
    destroy:mnb_segment_destroy(Ptr)->(),
    upload:mnb_segment_tensor(Ptr,*const Tensor)->Status,
    ready:mnb_segment_finish(Ptr)->Status,
    decode:mnb_segment_decode(Ptr,u32,u32,*const f32,*mut f32)->Status,
    reset:mnb_segment_reset(Ptr)->Status,
    rollback:mnb_segment_rollback(Ptr,u32)->Status,
    memory:mnb_segment_memory(Ptr,*mut Memory)->Status,
);
bindings!(Location,location:mnb_device_location(i32,*mut c_char,usize)->Status);
bindings!(Place,place:mnb_place_experts_v1(Ptr,i32,*const i32,*const Helpers)->Status);
bindings!(PoolApi,
    create:mnb_pool_create_v1(Ptr,*const PoolDesc,*mut Ptr)->Status,
    destroy:mnb_pool_destroy_v1(Ptr)->(),
    upload:mnb_pool_tensor_v1(Ptr,*const Tensor,*const u32,u32)->Status,
    start:mnb_pool_start_v1(Ptr,i32,*const Job,u32,*const f32)->Status,
    finish:mnb_pool_finish_v1(Ptr,*mut *const f32,*mut [f64;3])->Status,
    memory:mnb_pool_memory_v1(Ptr,*mut Memory)->Status,
);

pub unsafe fn library(file: &Path) -> Result<Library> {
    if !file.is_absolute() || !file.is_file() {
        return Err("require absolute native library".into());
    }
    #[cfg(windows)]
    let lib = unsafe {
        use libloading::os::windows::{
            Library as Win, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
            LOAD_LIBRARY_SEARCH_USER_DIRS,
        };
        Win::load_with_flags(
            file,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR
                | LOAD_LIBRARY_SEARCH_SYSTEM32
                | LOAD_LIBRARY_SEARCH_USER_DIRS,
        )
        .map(Into::into)
    };
    #[cfg(not(windows))]
    let lib = unsafe { Library::new(file) };
    lib.map_err(|_| "native library or a dependency unavailable".into())
}
