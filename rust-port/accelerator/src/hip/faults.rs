//! Exercise real Device -> Host -> Drop paths against in-process HIP stubs.
//! No runtime is loaded and no allocation, copy or GPU work is performed.
use super::*;
use crate::Device;
use std::cell::RefCell;

#[derive(Default)]
struct Trace {
    copy_error: bool,
    wait_error: usize,
    waits: usize,
    fault: Option<i32>,
    seen: Vec<&'static str>,
}
thread_local! {
    static TRACE: RefCell<Trace> = RefCell::default();
}

unsafe extern "C" fn wait(_: Ptr, _: Ptr, _: u32) -> i32 {
    TRACE.with_borrow_mut(|t| {
        t.seen.push("wait");
        t.waits += 1;
        if t.wait_error == t.waits {
            400
        } else {
            0
        }
    })
}

unsafe extern "C" fn copy_peer(_: Ptr, _: i32, _: *const c_void, _: i32, _: usize, _: Ptr) -> i32 {
    TRACE.with_borrow_mut(|t| {
        t.seen.push("copy");
        if t.copy_error {
            700
        } else {
            0
        }
    })
}

unsafe extern "C" fn query(stream: Ptr) -> i32 {
    TRACE.with_borrow_mut(|t| {
        t.seen.push(if stream.addr() == 1 {
            "source"
        } else {
            "destination"
        });
        if stream.addr() == 2 {
            t.fault.unwrap_or(0)
        } else {
            0
        }
    })
}

unsafe extern "C" fn release(_: Ptr) -> i32 {
    TRACE.with_borrow_mut(|t| t.seen.push("release"));
    0
}

unsafe extern "C" fn read_or_write(_: Ptr, _: *const c_void, _: usize, _: i32) -> i32 {
    TRACE.with_borrow_mut(|t| t.seen.push("host transfer"));
    0
}

fn device(ordinal: i32) -> Device {
    let mut api = Api::stub();
    api.wait_event = wait;
    api.copy_peer = copy_peer;
    api.query = query;
    api.free = release;
    api.unload = release;
    api.destroy = release;
    api.copy = read_or_write;
    let mut watch = Watch::new().unwrap();
    watch.timeout = std::time::Duration::from_secs(1);
    let handle = std::ptr::without_provenance_mut(ordinal as usize + 1);
    let host = Host {
        api,
        ordinal,
        watch,
        queue: Queue::new(ordinal, handle),
        module: handle,
        allocations: vec![handle],
        arch: TARGETS[0],
        name: "test".into(),
        threads: 256,
        groups: 1024,
        limit: 64,
        kernels: BTreeMap::new(),
        peer_access: BTreeMap::from([(1 - ordinal, true)]),
        image: vec![],
    };
    Device {
        driver: Box::new(host),
        sizes: vec![64],
        pending: None,
        failed: false,
    }
}

fn run(
    trace: Trace,
    source_first: bool,
    step: impl FnOnce(&mut Device, &mut Device),
) -> Vec<&'static str> {
    TRACE.with(|t| t.replace(trace));
    let (mut src, mut dst) = (device(0), device(1));
    assert!(src.is_hip() && dst.is_hip());
    step(&mut src, &mut dst);
    if source_first {
        drop(src);
        drop(dst);
    } else {
        drop(dst);
        drop(src);
    }
    TRACE.with(|t| t.take().seen)
}

fn check_release(seen: &[&str]) {
    let first = seen.iter().position(|s| *s == "release").unwrap();
    assert!(seen[..first].contains(&"source") && seen[..first].contains(&"destination"));
    assert_eq!(seen.iter().filter(|&&s| s == "release").count(), 6);
}

#[test]
fn successful_dma_stays_async_until_first_host_boundary_or_drop() {
    for source_first in [false, true] {
        let seen = run(Trace::default(), source_first, |src, dst| {
            assert!(dst.try_peer_copy(0, 0, src, 0, 0, 64).unwrap());
            TRACE.with_borrow(|t| assert_eq!(t.seen, ["wait", "copy", "wait"]));
        });
        check_release(&seen);
    }
}

#[test]
fn forward_copy_and_reverse_errors_stop_both_devices_even_after_clean_drain() {
    for source_first in [false, true] {
        for phase in 0..=2 {
            let trace = Trace {
                copy_error: phase == 0,
                wait_error: phase,
                ..Trace::default()
            };
            let seen = run(trace, source_first, |src, dst| {
                let e = dst.try_peer_copy(0, 0, src, 0, 0, 64).unwrap_err();
                assert!(e.contains(if phase == 0 {
                    "peer copy"
                } else {
                    "wait peer event"
                }));
                assert!(src.read(0, 0, &mut [0; 64]).is_err());
                assert!(dst.write(0, 0, &[0; 64]).is_err());
                assert!(dst.try_peer_copy(0, 0, src, 0, 0, 64).is_err());
            });
            assert_eq!(seen.contains(&"copy"), phase != 1);
            assert!(!seen.contains(&"host transfer"));
            check_release(&seen);
        }
    }
}

#[test]
fn delayed_fault_blocks_stale_read_and_every_free_in_both_drop_orders() {
    for source_first in [false, true] {
        for wait_error in [0, 2] {
            let trace = Trace {
                fault: Some(700),
                wait_error,
                ..Trace::default()
            };
            let seen = run(trace, source_first, |src, dst| {
                let result = dst.try_peer_copy(0, 0, src, 0, 0, 64);
                if wait_error == 0 {
                    assert!(result.unwrap());
                    assert!(src.finish().unwrap_err().contains("700"));
                } else {
                    let message = result.unwrap_err();
                    assert!(message.contains("wait peer event") && message.contains("700"));
                }
                let mut output = [0xaa; 64];
                assert!(dst.read(0, 0, &mut output).is_err());
                assert_eq!(output, [0xaa; 64]);
                assert!(src.flush().is_err());
            });
            assert!(!seen.contains(&"release"));
            assert!(!seen.contains(&"host transfer"));
        }
    }
}

#[test]
fn source_drop_reports_late_error_to_the_surviving_reader() {
    TRACE.with(|t| {
        t.replace(Trace {
            fault: Some(700),
            ..Trace::default()
        })
    });
    let (mut src, mut dst) = (device(0), device(1));
    assert!(dst.try_peer_copy(0, 0, &mut src, 0, 0, 64).unwrap());
    // Exactly the final transfer in peer_roundtrip: no explicit finish
    // between submission and dropping the source allocation.
    drop(src);
    let mut data = [0xaa; 64];
    assert!(dst.read(0, 0, &mut data).is_err());
    assert_eq!(data, [0xaa; 64]);
    drop(dst);
    let seen = TRACE.with(|t| t.take().seen);
    assert!(!seen.contains(&"release"));
    assert!(!seen.contains(&"host transfer"));
}
