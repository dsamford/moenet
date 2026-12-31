//! Link CUDA's device math without nvcc, a C++ host or runtime compilation.
//! Emit plain PTX functions for libdevice's precise single-precision operations.
use libloading::Library;
use std::{
    ffi::{c_char, c_void, CString},
    path::Path,
    ptr::null_mut,
};

pub fn math(root: &Path) -> String {
    type Program = *mut c_void;
    type Status = i32;
    type Add = unsafe extern "C" fn(Program, *const u8, usize, *const c_char) -> Status;
    let dll = if cfg!(windows) {
        "nvvm/bin/x64/nvvm64_40_0.dll"
    } else {
        "nvvm/lib64/libnvvm.so"
    };
    let trusted = root.join(dll).canonicalize().expect("CUDA 13.2 libnvvm");
    let bc = std::fs::read(root.join("nvvm/libdevice/libdevice.10.bc")).expect("CUDA libdevice");
    // SAFETY: the SDK is trusted by the build operator. Buffer lifetimes span
    // compilation and the result/log buffers use the API's own byte lengths.
    unsafe {
        let lib = Library::new(trusted).unwrap();
        let create = lib
            .get::<unsafe extern "C" fn(*mut Program) -> Status>(b"nvvmCreateProgram")
            .unwrap();
        let destroy = lib
            .get::<unsafe extern "C" fn(*mut Program) -> Status>(b"nvvmDestroyProgram")
            .unwrap();
        let add = lib.get::<Add>(b"nvvmAddModuleToProgram").unwrap();
        let lazy = lib.get::<Add>(b"nvvmLazyAddModuleToProgram").unwrap();
        let compile = lib
            .get::<unsafe extern "C" fn(Program, i32, *const *const c_char) -> Status>(
                b"nvvmCompileProgram",
            )
            .unwrap();
        let mut prog = null_mut();
        assert_eq!(create(&mut prog), 0);
        let mut src=String::from("target datalayout = \"e-i64:64-i128:128-v16:16-v32:32-n16:32:64\"\ntarget triple = \"nvptx64-nvidia-cuda\"\n");
        for f in ["expf", "log1pf", "tanhf"] {
            src.push_str(&format!("declare float @__nv_{f}(float)\ndefine float @native_{f}(float %x) {{\n %v = call float @__nv_{f}(float %x)\n ret float %v\n}}\n"));
        }
        src.push_str("!nvvmir.version = !{!0}\n!0 = !{i32 2, i32 0, i32 3, i32 2}\n");
        assert_eq!(add(prog, src.as_ptr(), src.len(), c"math".as_ptr()), 0);
        assert_eq!(lazy(prog, bc.as_ptr(), bc.len(), c"libdevice".as_ptr()), 0);
        let opts = [CString::new("-arch=compute_75").unwrap()];
        let args = opts.each_ref().map(|v| v.as_ptr());
        let status = compile(prog, 1, args.as_ptr());
        let name = if status == 0 {
            "CompiledResult"
        } else {
            "ProgramLog"
        };
        let mut bytes = 0;
        let size = lib
            .get::<unsafe extern "C" fn(Program, *mut usize) -> Status>(
                format!("nvvmGet{name}Size").as_bytes(),
            )
            .unwrap();
        let get = lib
            .get::<unsafe extern "C" fn(Program, *mut u8) -> Status>(
                format!("nvvmGet{name}").as_bytes(),
            )
            .unwrap();
        assert_eq!(size(prog, &mut bytes), 0);
        let mut data = vec![0; bytes];
        assert_eq!(get(prog, data.as_mut_ptr()), 0);
        assert_eq!(destroy(&mut prog), 0);
        let ptx = String::from_utf8(data).unwrap();
        assert_eq!(status, 0, "NVVM: {ptx}");
        assert!(ptx.contains("native_expf"), "missing libdevice functions");
        ptx.trim_end_matches('\0').to_string()
    }
}
