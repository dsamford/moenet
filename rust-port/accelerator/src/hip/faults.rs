//! Exercise real Device -> Host -> Drop paths against in-process HIP stubs.
//! The payload and verification result are modeled in host memory. No
//! runtime is loaded and no GPU work is performed.
use super::*;
use crate::Device;
use std::cell::RefCell;

const SOURCE: usize = 0x1000_0000;
const DESTINATION: usize = 0x2000_0000;
const STATUS: usize = 0x3000_0000;

#[derive(Default)]
struct Trace {
    copy_error: bool,
    wait_error: usize,
    waits: usize,
    fault: Option<i32>,
    seen: Vec<&'static str>,
    copies: usize,
    lost: usize,
    corrupt_tail: bool,
    stale_status: bool,
    skip_read: bool,
    omit_kernel: bool,
    src: Vec<u8>,
    dst: Vec<u8>,
    status: Vec<u64>,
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

unsafe extern "C" fn copy_peer(
    dst: Ptr,
    _: i32,
    src: *const c_void,
    _: i32,
    len: usize,
    _: Ptr,
) -> i32 {
    TRACE.with_borrow_mut(|t| {
        t.seen.push("copy");
        t.copies += 1;
        if t.copy_error {
            return 700;
        }
        if t.lost != t.copies {
            let out = dst.addr() - DESTINATION;
            let from = src.addr() - SOURCE;
            t.dst[out..out + len].copy_from_slice(&t.src[from..from + len]);
            if t.corrupt_tail {
                t.dst[out + len - 1] ^= 1;
            }
        }
        0
    })
}

unsafe extern "C" fn alloc(ptr: *mut Ptr, n: usize) -> i32 {
    TRACE.with_borrow_mut(|t| t.status.resize(n / 8, 0));
    // SAFETY: Host::prepare_check provides a live pointer-sized output.
    unsafe {
        *ptr = std::ptr::without_provenance_mut(STATUS);
    }
    0
}

unsafe extern "C" fn clear(_: Ptr, _: i32, _: usize, _: Ptr) -> i32 {
    TRACE.with_borrow_mut(|t| {
        if !t.stale_status {
            t.status.fill(0);
        }
    });
    0
}

unsafe extern "C" fn launch(
    _: Ptr,
    groups: u32,
    _: u32,
    _: u32,
    threads: u32,
    _: u32,
    _: u32,
    _: u32,
    _: Ptr,
    _: *mut Ptr,
    extra: *mut Ptr,
) -> i32 {
    // SAFETY: Host::launch_native supplies a stack-local argument buffer
    // at the second entry of the HIP extra array until this call returns.
    let args = unsafe { &*(*extra.add(1)).cast::<Arguments>() };
    if args.arena.addr() != STATUS
        || args.weights.addr() != SOURCE
        || threads != 256
        || groups != args.params[6]
    {
        return 400;
    }
    let value = |i: usize| u64::from(args.params[i]) | (u64::from(args.params[i + 1]) << 32);
    TRACE.with_borrow_mut(|t| {
        t.seen.push("verify");
        if !t.stale_status {
            let dst = value(0) as usize - DESTINATION;
            let src = value(2) as usize;
            let len = value(4) as usize;
            // Independent equality oracle. A single failing group is enough.
            let n = groups as usize;
            t.status[..n].fill(value(7));
            if t.dst[dst..dst + len] != t.src[src..src + len] {
                t.status[n - 1] = 0;
            }
        }
    });
    0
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

unsafe extern "C" fn query_mark(_: Ptr) -> i32 {
    TRACE.with_borrow(|t| t.fault.unwrap_or(0))
}

unsafe extern "C" fn release(_: Ptr) -> i32 {
    TRACE.with_borrow_mut(|t| t.seen.push("release"));
    0
}

unsafe extern "C" fn read_or_write(dst: Ptr, src: *const c_void, n: usize, kind: i32) -> i32 {
    TRACE.with_borrow_mut(|t| {
        if src.addr() == STATUS && kind == 2 {
            t.seen.push("status");
            if !t.skip_read {
                // SAFETY: status is a separate initialized buffer of at
                // least n bytes. Host::read_check owns its output slice.
                unsafe {
                    std::ptr::copy_nonoverlapping(t.status.as_ptr().cast::<u8>(), dst.cast(), n);
                }
            }
        } else {
            t.seen.push("host transfer");
        }
    });
    0
}

unsafe extern "C" fn host_alloc(out: *mut Ptr, bytes: usize, flags: u32) -> i32 {
    assert_eq!(flags, SHARED);
    // Real memory, because the CPU reads and writes it directly.
    let memory = Box::leak(vec![0xaau8; bytes].into_boxed_slice());
    // SAFETY: the caller passes a valid output pointer.
    unsafe { *out = memory.as_mut_ptr().cast() };
    0
}

unsafe extern "C" fn host_free(_: Ptr) -> i32 {
    TRACE.with_borrow_mut(|t| t.seen.push("release shared"));
    0
}

fn host(ordinal: i32) -> (Host, usize) {
    let mut api = Api::stub();
    api.wait_event = wait;
    api.copy_peer = copy_peer;
    api.query = query;
    api.query_event = query_mark;
    api.free = release;
    api.unload = release;
    api.destroy = release;
    api.copy = read_or_write;
    api.launch = launch;
    api.host_alloc = host_alloc;
    api.host_free = host_free;
    api.alloc = alloc;
    api.clear = clear;
    let mut watch = Watch::new().unwrap();
    watch.timeout = std::time::Duration::from_secs(1);
    let handle = std::ptr::without_provenance_mut(ordinal as usize + 1);
    let base = if ordinal == 0 { SOURCE } else { DESTINATION };
    let size = TRACE.with_borrow(|t| t.src.len().max(64));
    let mut kernels = BTreeMap::new();
    if !TRACE.with_borrow(|t| t.omit_kernel) {
        kernels.insert(verify::ENTRY.to_string(), handle);
    }
    let host = Host {
        api,
        ordinal,
        watch,
        queue: Queue::new(ordinal, handle),
        side: null_mut(),
        marks: VecDeque::new(),
        marked: 0,
        ahead: VecDeque::new(),
        turned: None,
        apart: Cell::new(false),
        module: handle,
        allocations: vec![std::ptr::without_provenance_mut(base)],
        arch: TARGETS[0],
        name: "test".into(),
        threads: 256,
        groups: 1024,
        limit: size,
        kernels,
        verifier: verify::Verifier::default(),
        peer_access: BTreeMap::from([(1 - ordinal, true)]),
        image: vec![],
        shared: vec![],
        bounce: bounce::Bounce::set(false),
        blocks: vec![],
    };
    (host, size)
}

fn device(ordinal: i32) -> Device {
    let (host, size) = host(ordinal);
    Device {
        driver: Box::new(host),
        sizes: vec![size],
        blocks: vec![],
        pending: None,
        failed: false,
    }
}

fn run(
    mut trace: Trace,
    source_first: bool,
    step: impl FnOnce(&mut Device, &mut Device),
) -> Vec<&'static str> {
    if trace.src.is_empty() {
        trace.src = vec![0x5a; 64];
    }
    trace.dst = vec![0xa5; trace.src.len()];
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
    check_releases(seen, 7);
}

fn check_releases(seen: &[&str], count: usize) {
    let first = seen.iter().position(|s| *s == "release").unwrap();
    assert!(seen[..first].contains(&"source") && seen[..first].contains(&"destination"));
    assert_eq!(seen.iter().filter(|&&s| s == "release").count(), count);
}

#[test]
fn successful_dma_verifies_before_reverse_wait_and_reuse() {
    for source_first in [false, true] {
        let seen = run(Trace::default(), source_first, |src, dst| {
            assert!(dst.try_peer_copy(0, 0, src, 0, 0, 64).unwrap());
            TRACE.with_borrow(|t| {
                assert_eq!(
                    t.seen,
                    [
                        "wait",
                        "copy",
                        "verify",
                        "wait",
                        "destination",
                        "source",
                        "status"
                    ]
                )
            });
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
                    assert!(result.unwrap_err().contains("700"));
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
fn a_mark_that_fails_or_never_comes_blocks_every_read_and_free() {
    for (fault, text) in [(700, "700"), (600, "timed out")] {
        let trace = Trace {
            fault: Some(fault),
            ..Trace::default()
        };
        let seen = run(trace, false, |_, dst| {
            let mark = dst.mark().unwrap();
            assert!(dst.reach(mark).unwrap_err().contains(text));
            let mut output = [0xaa; 64];
            assert!(dst.read_beside(0, 0, &mut output).is_err());
            assert_eq!(output, [0xaa; 64]);
            assert!(dst.write_beside(0, 0, &[0; 64]).is_err());
        });
        // Only the other device, which had no work, lets go of its memory.
        assert_eq!(seen.iter().filter(|&&s| s == "release").count(), 3);
    }
    run(Trace::default(), false, |_, dst| {
        for want in 1..=3 {
            assert_eq!(dst.mark().unwrap(), want);
        }
        dst.reach(2).unwrap();
        dst.reach(1).unwrap();
        dst.reach(3).unwrap();
        assert!(dst.reach(4).unwrap_err().contains("unknown"));
    });
}

#[test]
fn source_drop_reports_late_error_to_the_surviving_reader() {
    TRACE.with(|t| {
        t.replace(Trace {
            fault: Some(700),
            src: vec![1; 64],
            dst: vec![0; 64],
            ..Trace::default()
        })
    });
    let (mut src, mut dst) = (device(0), device(1));
    assert!(dst.try_peer_copy(0, 0, &mut src, 0, 0, 64).is_err());
    drop(src);
    let mut data = [0xaa; 64];
    assert!(dst.read(0, 0, &mut data).is_err());
    assert_eq!(data, [0xaa; 64]);
    drop(dst);
    let seen = TRACE.with(|t| t.take().seen);
    assert!(!seen.contains(&"release"));
    assert!(!seen.contains(&"host transfer"));
}

#[test]
fn dropping_any_one_of_six_successful_submissions_stops_both_endpoints() {
    for lost in 1..=6 {
        let seen = run(
            Trace {
                lost,
                ..Trace::default()
            },
            lost % 2 == 0,
            |src, dst| {
                for i in 1..=lost {
                    // Disjoint ranges prevent a lost copy matching a previous one.
                    let result =
                        dst.try_peer_copy(0, 1 + (i - 1) * 10, src, 0, 3 + (i - 1) * 10, 9);
                    if i < lost {
                        assert!(result.unwrap());
                    } else {
                        assert!(result.unwrap_err().contains("verification failed"));
                    }
                }
                assert!(src.write(0, 0, &[0]).is_err());
                assert!(dst.read(0, 0, &mut [0]).is_err());
            },
        );
        assert_eq!(seen.iter().filter(|&&s| s == "verify").count(), lost);
        assert!(!seen.contains(&"host transfer"));
        check_release(&seen);
    }
}

#[test]
fn every_shape_detects_a_single_corrupt_tail_bit() {
    for len in [1, 15, 16, 17, 257, 4096, 4097, 8192, (8 << 20) + 19] {
        let trace = Trace {
            src: vec![0x5a; len + 13],
            corrupt_tail: true,
            ..Trace::default()
        };
        let seen = run(trace, false, |src, dst| {
            assert!(dst
                .try_peer_copy(0, 7, src, 0, 13, len)
                .unwrap_err()
                .contains("verification failed"));
        });
        assert!(seen.contains(&"status"));
    }
}

#[test]
fn stale_or_missing_completion_can_never_pass_and_old_images_fail_before_dma() {
    for stale in [true, false] {
        run(Trace::default(), false, |src, dst| {
            assert!(dst.try_peer_copy(0, 0, src, 0, 0, 64).unwrap());
            TRACE.with_borrow_mut(|t| {
                t.stale_status = stale;
                t.skip_read = !stale;
            });
            assert!(dst
                .try_peer_copy(0, 0, src, 0, 0, 64)
                .unwrap_err()
                .contains("verification failed"));
        });
    }
    let seen = run(
        Trace {
            omit_kernel: true,
            ..Trace::default()
        },
        true,
        |src, dst| {
            assert!(dst
                .try_peer_copy(0, 0, src, 0, 0, 64)
                .unwrap_err()
                .contains("missing HIP kernel"));
        },
    );
    assert!(!seen.contains(&"copy"));
    run(Trace::default(), true, |_, dst| {
        assert!(dst
            .launch(verify::ENTRY, [1, 1, 1], 256, &[0, 0], &[0; 32])
            .is_err());
    });
}

unsafe extern "C" fn record(_: Ptr, _: Ptr) -> i32 {
    TRACE.with_borrow_mut(|t| t.seen.push("record"));
    0
}

#[test]
fn fence_records_both_devices_before_either_waits() {
    for source_first in [false, true] {
        let seen = run(Trace::default(), source_first, |src, dst| {
            for d in [&mut *src, &mut *dst] {
                let host: &mut dyn std::any::Any = d.driver.as_mut();
                host.downcast_mut::<Host>().unwrap().api.record_event = record;
            }
            for _ in 0..1000 {
                assert!(dst.exchange_fence(src).unwrap());
            }
            TRACE.with_borrow_mut(|t| {
                assert_eq!(t.seen.len(), 4000);
                for fence in t.seen.chunks(4) {
                    assert_eq!(fence, ["record", "record", "wait", "wait"]);
                }
                t.seen.clear();
            });
            // One drain covers both devices.
            src.finish().unwrap();
            TRACE.with_borrow(|t| assert_eq!(t.seen, ["source", "destination"]));
        });
        check_releases(&seen, 6);
    }
}

#[test]
fn fence_errors_stop_both_devices() {
    for phase in 1..=2 {
        let trace = Trace {
            wait_error: phase,
            ..Trace::default()
        };
        run(trace, false, |src, dst| {
            assert!(dst
                .exchange_fence(src)
                .unwrap_err()
                .contains("wait peer event"));
            assert!(src.read(0, 0, &mut [0; 64]).is_err());
            assert!(dst.write(0, 0, &[0; 64]).is_err());
            assert!(src.exchange_fence(dst).is_err());
        });
    }
}

#[test]
fn shared_host_is_cleared_checked_and_freed_once_by_its_last_user() {
    for source_first in [false, true] {
        let seen = run(Trace::default(), source_first, |src, dst| {
            assert_eq!(dst.shared_host(src, 96).unwrap(), Some((1, 1)));
            for d in [&mut *src, &mut *dst] {
                let mut out = [1; 96];
                d.read(1, 0, &mut out).unwrap();
                assert_eq!(out, [0; 96]);
                assert!(d.read(1, 1, &mut out).is_err());
                assert!(d.write(1, 90, &[0; 7]).is_err());
            }
            TRACE.with_borrow_mut(|t| t.seen.clear());
            src.write(1, 5, &[7, 8, 9]).unwrap();
            let mut out = [0; 5];
            dst.read(1, 4, &mut out).unwrap();
            assert_eq!(out, [0, 7, 8, 9, 0]);
            // Every CPU access first waits for both devices, each time.
            TRACE.with_borrow(|t| {
                assert_eq!(t.seen, ["source", "destination", "destination", "source"])
            });
            assert!(!dst.try_peer_copy(1, 0, src, 0, 0, 64).unwrap());
            assert!(!dst.try_peer_copy(0, 0, src, 1, 0, 64).unwrap());
            assert_eq!(dst.shared_host(src, 1).unwrap(), Some((2, 2)));
            assert!(dst.shared_host(src, 0).is_err());
        });
        check_releases(&seen, 6);
        assert_eq!(seen.iter().filter(|&&s| s == "release shared").count(), 2);
        let first = seen.iter().position(|&s| s == "release shared").unwrap();
        assert!(seen[..first].contains(&"source") && seen[..first].contains(&"destination"));
    }
}

#[test]
fn shared_host_survives_a_quarantined_user() {
    for source_first in [false, true] {
        let trace = Trace {
            fault: Some(700),
            ..Trace::default()
        };
        let seen = run(trace, source_first, |src, dst| {
            assert!(dst.shared_host(src, 64).unwrap().is_some());
            assert!(dst.exchange_fence(src).unwrap());
            assert!(dst.finish().is_err());
        });
        assert!(!seen.contains(&"release shared"));
    }
}

// Every copy the stub made: direction, host address and size.
thread_local! {
    static COPIES: std::cell::RefCell<Vec<(i32, usize, usize)>> = const { std::cell::RefCell::new(vec![]) };
}

unsafe extern "C" fn moving(dst: Ptr, src: *const c_void, n: usize, kind: i32) -> i32 {
    let host = if kind == 1 { src.addr() } else { dst.addr() };
    COPIES.with_borrow_mut(|c| c.push((kind, host, n)));
    // SAFETY: the test passes real memory on both sides.
    unsafe { dst.cast::<u8>().copy_from_nonoverlapping(src.cast(), n) };
    0
}

#[test]
fn small_copies_use_the_locked_buffer_and_large_ones_do_not() {
    for on in [false, true] {
        COPIES.take();
        let mut card = vec![0u8; bounce::ROOM + 64];
        let (mut host, _) = host(0);
        host.api.copy = moving;
        host.bounce = bounce::Bounce::set(on);
        let at: Ptr = card.as_mut_ptr().cast();
        for n in [1, 4097, bounce::ROOM, bounce::ROOM + 1] {
            let sent: Vec<u8> = (0..n).map(|i| (i * 7 + n) as u8).collect();
            let mut back = vec![0u8; n];
            host.upload(at.wrapping_byte_add(3), &sent).unwrap();
            host.readback(at.wrapping_byte_add(3), &mut back).unwrap();
            assert!(sent == back);
            if !host.bounce.memory.is_null() {
                // SAFETY: the stub's live, initialized buffer of this size.
                let left = unsafe {
                    std::slice::from_raw_parts(host.bounce.memory.cast::<u8>(), bounce::ROOM)
                };
                // The stub fills new memory with 0xaa.
                let used = n.min(bounce::ROOM);
                assert!(
                    left[..used].iter().all(|b| *b == 0),
                    "{n} bytes left behind"
                );
            }
            let locked = host.bounce.memory.addr();
            let made = COPIES.take();
            assert_eq!(made.len(), 2);
            for (kind, side, bytes) in made {
                assert_eq!(bytes, n);
                let direct = if kind == 1 {
                    sent.as_ptr().addr()
                } else {
                    back.as_ptr().addr()
                };
                let expected = if on && n <= bounce::ROOM {
                    locked
                } else {
                    direct
                };
                assert_eq!(side, expected);
            }
        }
        assert_eq!(!host.bounce.memory.is_null(), on);
        TRACE.with_borrow_mut(|t| t.seen.clear());
        drop(host);
        let freed =
            TRACE.with_borrow(|t| t.seen.iter().filter(|s| **s == "release shared").count());
        assert_eq!(freed, usize::from(on));
    }
}

unsafe extern "C" fn broken(_: Ptr, _: *const c_void, _: usize, _: i32) -> i32 {
    999
}

#[test]
fn locked_buffer_is_neither_reused_nor_freed_after_a_failed_copy() {
    for reading in [false, true] {
        let mut card = vec![0u8; 8192];
        let (mut host, _) = host(0);
        host.bounce = bounce::Bounce::set(true);
        host.api.copy = moving;
        let at: Ptr = card.as_mut_ptr().cast();
        let mut data = vec![7u8; 8192];
        host.upload(at, &data).unwrap();
        let locked = host.bounce.memory;
        assert!(!locked.is_null());
        host.api.copy = broken;
        let failed = if reading {
            host.readback(at, &mut data)
        } else {
            host.upload(at, &data)
        };
        assert!(failed.is_err());
        assert!(host.bounce.memory.is_null());
        // Later copies go directly, and the buffer is not freed.
        COPIES.take();
        host.api.copy = moving;
        host.readback(at, &mut data).unwrap();
        assert_eq!(COPIES.take(), [(2, data.as_ptr().addr(), 8192)]);
        TRACE.with_borrow_mut(|t| t.seen.clear());
        drop(host);
        assert!(!TRACE.with_borrow(|t| t.seen.contains(&"release shared")));
    }
}

#[test]
fn idle_tells_running_from_complete_and_a_failed_query_ends_the_device() {
    for (fault, want) in [
        (None, Some(true)),
        (Some(600), Some(false)),
        (Some(700), None),
    ] {
        let trace = Trace {
            fault,
            ..Trace::default()
        };
        let seen = run(trace, false, |_, dst| {
            assert_eq!(dst.idle().ok(), want);
            // One query, no wait.
            assert_eq!(TRACE.with_borrow(|t| t.seen.len()), 1);
            if fault == Some(700) {
                // A later good answer doesn't make the device safe again.
                TRACE.with_borrow_mut(|t| t.fault = None);
                assert!(dst.idle().is_err() && dst.finish().is_err());
            }
        });
        // Only the other device, which had no work, lets go of its memory.
        if fault == Some(700) {
            assert_eq!(seen.iter().filter(|&&s| s == "release").count(), 3);
        }
    }
}

// Two cards with real memory, for weights kept beside another card.
thread_local! {
    static LOG: RefCell<Vec<String>> = const { RefCell::new(vec![]) };
    static BROKEN: RefCell<Option<usize>> = const { RefCell::new(None) };
}
fn note(text: String) {
    LOG.with_borrow_mut(|l| l.push(text));
}
unsafe extern "C" fn card_copy(
    dst: Ptr,
    to: i32,
    src: *const c_void,
    from: i32,
    n: usize,
    q: Ptr,
) -> i32 {
    note(format!("copy {from}>{to} on {}", q.addr() - 1));
    // SAFETY: both are ranges of leaked boxes, checked by Device.
    unsafe { std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst.cast(), n) };
    0
}
unsafe extern "C" fn card_alloc(out: *mut Ptr, n: usize) -> i32 {
    // SAFETY: a valid output pointer.
    unsafe {
        *out = Box::leak(vec![0u8; n].into_boxed_slice())
            .as_mut_ptr()
            .cast()
    };
    0
}
unsafe extern "C" fn card_free(at: Ptr) -> i32 {
    // The cards' first buffers hold 64 bytes, the kept block starts with 7.
    // SAFETY: a leaked box.
    note(format!("free {}", unsafe { *at.cast::<u8>() }));
    0
}
unsafe extern "C" fn card_query(q: Ptr) -> i32 {
    note(format!("idle? {}", q.addr() - 1));
    if BROKEN.with_borrow(|b| *b == Some(q.addr())) {
        700
    } else {
        0
    }
}
unsafe extern "C" fn card_destroy(q: Ptr) -> i32 {
    note(format!("gone {}", q.addr() - 1));
    0
}
unsafe extern "C" fn much_memory(free: *mut usize, total: *mut usize) -> i32 {
    // SAFETY: two valid output pointers.
    unsafe { (*free, *total) = (RESERVE + 64, RESERVE + 64) };
    0
}
fn cards() -> (Device, Device) {
    LOG.take();
    BROKEN.take();
    TRACE.take();
    let card = |ordinal: i32| {
        let (mut h, size) = host(ordinal);
        h.api.copy_peer = card_copy;
        h.api.alloc = card_alloc;
        h.api.free = card_free;
        h.api.query = card_query;
        h.api.destroy = card_destroy;
        h.api.memory = much_memory;
        let bytes = vec![ordinal as u8 + 1; size].into_boxed_slice();
        h.allocations = vec![Box::leak(bytes).as_mut_ptr().cast()];
        Device {
            driver: Box::new(h),
            sizes: vec![size],
            blocks: vec![],
            pending: None,
            failed: false,
        }
    };
    (card(0), card(1))
}
fn memory(d: &mut Device) -> &mut [u8] {
    let h = (d.driver.as_mut() as &mut dyn std::any::Any)
        .downcast_mut::<Host>()
        .unwrap();
    // SAFETY: the 64 leaked bytes of this card, used by one thread.
    unsafe { std::slice::from_raw_parts_mut(h.allocations[0].cast(), 64) }
}
fn position(log: &[String], what: &str) -> usize {
    log.iter().position(|l| l == what).expect(what)
}

#[test]
fn weights_beside_come_back_and_are_freed_once_by_the_reader() {
    for neighbour_first in [false, true] {
        let (mut other, mut reader) = cards();
        assert_eq!(reader.store_beside(&mut other, 64), Ok(Some(0)));
        assert_eq!(reader.store_beside(&mut other, 65), Ok(None));
        memory(&mut reader)[..8].copy_from_slice(&[7, 1, 2, 3, 4, 5, 6, 8]);
        reader.store_save((0, 0), (0, 0), 5).unwrap();
        reader.store_save((0, 5), (0, 21), 3).unwrap();
        memory(&mut reader).fill(0);
        assert!(reader.store_load((0, 0), (0, 62), 3).is_err());
        reader.store_load((0, 30), (0, 21), 3).unwrap();
        reader.store_load((0, 9), (0, 0), 5).unwrap();
        let got = memory(&mut reader);
        assert_eq!(
            (&got[9..14], &got[30..33]),
            (&[7, 1, 2, 3, 4][..], &[5, 6, 8][..])
        );
        assert_eq!(got.iter().filter(|&&b| b != 0).count(), 8);
        assert_eq!(memory(&mut other), [1; 64]);
        twice_each(&["copy 1>0 on 1", "copy 0>1 on 1"]);
        if neighbour_first {
            drop(other);
            // Its stream is gone. The block is not.
            reader.store_load((0, 40), (0, 0), 5).unwrap();
            reader.finish().unwrap();
            drop(reader);
        } else {
            drop(reader);
            drop(other);
        }
        let log = LOG.take();
        assert_eq!(log.iter().filter(|l| *l == "free 7").count(), 1);
        let gone = position(&log, "gone 0");
        assert!(!log[gone..].contains(&"idle? 0".to_string()));
        assert!(position(&log, "idle? 0") < position(&log, "free 7"));
        assert!(position(&log, "free 7") < position(&log, "gone 1"));
    }
}
fn twice_each(copies: &[&str]) {
    let log = LOG.with_borrow(Clone::clone);
    for c in copies {
        assert!(log.iter().filter(|l| l == c).count() == 2, "{log:?}");
    }
}

#[test]
fn a_failure_on_either_card_ends_both_and_frees_no_kept_weights() {
    for (broken, neighbour_first) in [(1, false), (1, true), (2, false), (2, true)] {
        // During a copy.
        let (mut other, mut reader) = cards();
        reader.store_beside(&mut other, 64).unwrap();
        reader.store_save((0, 0), (0, 0), 64).unwrap();
        reader.store_load((0, 0), (0, 0), 64).unwrap();
        BROKEN.set(Some(broken));
        assert!(reader.finish().is_err());
        assert!(reader.store_load((0, 0), (0, 0), 64).is_err());
        assert!(other.finish().is_err());
        if neighbour_first {
            drop(other);
            drop(reader);
        } else {
            drop(reader);
            drop(other);
        }
        assert!(!LOG.take().iter().any(|l| l.starts_with("free")));
    }
    // The neighbour fails alone, while nothing is copied. The next load
    // must not start, and its memory stays.
    let (mut other, mut reader) = cards();
    reader.store_beside(&mut other, 64).unwrap();
    memory(&mut reader)[0] = 7;
    reader.store_save((0, 0), (0, 0), 64).unwrap();
    memory(&mut reader)[0] = 9;
    BROKEN.set(Some(1));
    assert!(other.finish().is_err());
    LOG.take();
    assert!(reader.store_load((0, 0), (0, 0), 64).is_err());
    assert!(reader.finish().is_err());
    drop(reader);
    drop(other);
    let log = LOG.take();
    assert!(!log.iter().any(|l| l.starts_with("copy")));
    assert!(log.contains(&"free 9".to_string()));
    assert!(!log.contains(&"free 7".to_string()), "{log:?}");
}
