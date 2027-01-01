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

/// Experts kept in the other card's memory come back unchanged.
#[test]
#[ignore = "requires two available HIP GPUs with bidirectional peer access"]
fn hip_store() -> Result<()> {
    const EXPERT: usize = 3_342_336;
    const KEPT: usize = 12;
    const SLOTS: usize = 5;
    moenet_accelerator::enable_hip_worker_watchdog();
    let (mut reader, mut other) = (device("hip", 0)?, device("hip", 1)?);
    let expert = |id: usize| -> Vec<u8> {
        let word = |i: usize| ((id * EXPERT + i) as u32).wrapping_mul(0x9e37_79b1);
        (0..EXPERT / 4)
            .flat_map(|i| word(i).to_le_bytes())
            .collect()
    };
    let slots = reader.alloc(SLOTS * EXPERT)?;
    let kept = reader
        .store_beside(&mut other, KEPT * EXPERT)?
        .ok_or("no direct way between these cards")?;
    for id in 0..KEPT {
        let slot = (slots, id % SLOTS * EXPERT);
        reader.write(slot.0, slot.1, &expert(id))?;
        reader.store_save(slot, (kept, id * EXPERT), EXPERT)?;
    }
    for round in 0..20 {
        let id = |slot: usize| (round * 7 + slot * 5) % KEPT;
        for slot in 0..SLOTS {
            let to = (slots, slot * EXPERT);
            reader.store_load(to, (kept, id(slot) * EXPERT), EXPERT)?;
        }
        // The other card's own work changes nothing.
        other.finish()?;
        for slot in 0..SLOTS {
            let mut got = vec![0; EXPERT];
            reader.read(slots, slot * EXPERT, &mut got)?;
            if got != expert(id(slot)) {
                return Err(format!("round {round}, slot {slot}: wrong bytes").into());
            }
        }
    }
    // The reader still has its weights after the other card's queue ends.
    drop(other);
    reader.store_load((slots, 0), (kept, 3 * EXPERT), EXPERT)?;
    let mut got = vec![0; EXPERT];
    reader.read(slots, 0, &mut got)?;
    (got == expert(3))
        .then_some(())
        .ok_or("wrong bytes after the other card closed")?;
    Ok(())
}
