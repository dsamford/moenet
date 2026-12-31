//! Shared by the native CUDA, HIP and Intel transfer qualification tests.
use super::{flush, Device, Result};

pub(super) fn exchange(mut origin: Device, mut other: Device) -> Result<()> {
    let a = origin.pci().ok_or("missing origin PCI")?;
    let b = other.pci().ok_or("missing destination PCI")?;
    assert_ne!(a, b, "peer test requires distinct physical devices");
    // Span multiple Intel transfer buffers with an odd tail. Byte offsets
    // differ on each hop. Surround both outputs with untouched sentinels.
    let lengths = [1, 257, 8192, (8 << 20) + 19];
    let size: usize = lengths.iter().sum();
    let input = origin.alloc(size + 13)?;
    let output = origin.alloc(size + 12)?;
    let relay = other.alloc(size + 17)?;
    let payload: Vec<u8> = (0..size)
        .map(|i| {
            let x = (i as u32).wrapping_mul(0x9e37_79b9);
            (x ^ (x >> 17)) as u8
        })
        .collect();
    origin.write(input, 13, &payload)?;
    origin.write(output, 0, &vec![0x5a; size + 12])?;
    other.write(relay, 0, &vec![0xa5; size + 17])?;
    let mut offset = 0;
    for len in lengths {
        assert!(other.try_peer_copy(relay, 7 + offset, &mut origin, input, 13 + offset, len)?);
        flush(&mut other)?;
        assert!(origin.try_peer_copy(output, 3 + offset, &mut other, relay, 7 + offset, len)?);
        flush(&mut origin)?;
        offset += len;
    }
    // A source-side overwrite must not race the transfer back to origin.
    other.write(relay, 7 + size - 1, &[!payload[size - 1]])?;
    let mut got = vec![0; size + 17];
    other.read(relay, 0, &mut got)?;
    assert_eq!(&got[..7], &[0xa5; 7]);
    assert_eq!(&got[size + 7..], &[0xa5; 10]);
    assert_eq!(
        got[7..size + 6]
            .iter()
            .zip(&payload)
            .position(|(a, b)| a != b),
        None
    );
    assert!(origin.try_peer_copy(output, 3, &mut other, relay, 7 + size - 1, 1)?);
    drop(other);
    origin.read(output, 0, &mut got[..size + 12])?;
    assert_eq!(&got[..3], &[0x5a; 3]);
    assert_eq!(got[3], !payload[size - 1]);
    assert_eq!(&got[size + 3..size + 12], &[0x5a; 9]);
    assert_eq!(
        got[4..size + 3]
            .iter()
            .zip(&payload[1..])
            .position(|(a, b)| a != b),
        None
    );
    Ok(())
}
