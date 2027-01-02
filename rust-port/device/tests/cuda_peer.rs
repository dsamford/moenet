//! Explicit two-card DMA test independent of any model and expert routing.
#![cfg(feature = "cuda")]
#[allow(dead_code)]
#[path = "../src/cuda.rs"]
mod cuda;
#[cfg(windows)]
#[allow(dead_code)]
#[path = "../../device_bounds.rs"]
mod device_bounds;
#[allow(dead_code)]
#[path = "../src/host_room.rs"]
mod host_room;
#[path = "../../tests/native/peer_roundtrip.rs"]
mod peer_roundtrip;
use cuda::Device;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn flush(_: &mut Device) -> Result<()> {
    // CUDA submits in stream order without an explicit clFlush equivalent.
    Ok(())
}
fn device(index: usize) -> Result<Device> {
    let ordinal =
        std::env::var(format!("MOENET_TEST_GPU_{index}")).map_or(Ok(index), |s| s.parse())?;
    let gpu = Device::open(
        ordinal,
        include_bytes!(concat!(env!("OUT_DIR"), "/segment.ptx")),
        include_bytes!(concat!(env!("OUT_DIR"), "/matrix.ptx")),
    )?;
    eprintln!("peer {index}: {} {:?}", gpu.name(), gpu.pci());
    Ok(gpu)
}
#[test]
#[ignore = "requires two available CUDA GPUs with bidirectional peer access"]
fn cuda_peer() -> Result<()> {
    peer_roundtrip::exchange(device(0)?, device(1)?)
}
