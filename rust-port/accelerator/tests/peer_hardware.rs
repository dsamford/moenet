//! Run explicitly with the trusted device build's output directory. A
//! missing directed edge fails this test. No path through host payloads.
use moenet_accelerator::Device;
use std::{env, fs, path::PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn device(backend: &str, index: usize) -> Result<Device> {
    let dir =
        PathBuf::from(env::var_os("MOENET_TEST_GPU_DIR").ok_or("missing MOENET_TEST_GPU_DIR")?);
    let ordinal =
        env::var(format!("MOENET_TEST_GPU_{index}")).map_or(Ok(index), |text| text.parse())?;
    let gpu = if backend == "hip" {
        let mut images = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            let name = path.file_name().unwrap().to_string_lossy();
            if name.starts_with("hip-gfx") && name.ends_with(".hsaco") {
                images.push(fs::read(path)?);
            }
        }
        Device::open_hip(
            ordinal,
            &images.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )?
    } else {
        Device::open("intel", ordinal, &fs::read(dir.join("intel.cl"))?)?
    };
    eprintln!("peer {index}: {} {:?}", gpu.name(), gpu.pci());
    Ok(gpu)
}

#[path = "../../tests/native/peer_roundtrip.rs"]
mod peer_roundtrip;
fn flush(gpu: &mut Device) -> Result<()> {
    Ok(gpu.flush()?)
}
fn round_trip(backend: &str) -> Result<()> {
    peer_roundtrip::exchange(device(backend, 0)?, device(backend, 1)?)
}

#[test]
#[ignore = "requires two available HIP GPUs with bidirectional peer access"]
fn hip_peer() -> Result<()> {
    // This ignored test runs in its own process, outside moenet-gpu.
    moenet_accelerator::enable_hip_worker_watchdog();
    round_trip("hip")
}

#[test]
#[ignore = "requires two Intel GPUs with Level Zero P2P and OpenCL external memory"]
fn intel_peer() -> Result<()> {
    round_trip("intel")
}
