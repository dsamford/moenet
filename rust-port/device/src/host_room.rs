//! System memory that an expert store may still page-lock. Every backend asks
//! here before each block, so that none of them fills a small machine.

/// Stays available beside the store.
pub(crate) const SPARE: u64 = 8 << 30;

fn field(text: &str, key: &str) -> Option<u64> {
    let mut words = text
        .lines()
        .map(str::split_whitespace)
        .find_map(|mut w| (w.next() == Some(key)).then_some(w))?;
    words.next()?.parse().ok()
}

/// What is left above the reserve, from the texts of the kernel's files. No
/// reading means no store, not an unlimited one.
fn left(
    meminfo: Option<&str>,
    [max, now, stat]: [Option<&str>; 3],
    reserve: impl Fn(u64) -> u64,
) -> u64 {
    let kib = |key| field(meminfo?, key)?.checked_mul(1024);
    let (Some(mut room), Some(mut total)) = (kib("MemAvailable:"), kib("MemTotal:")) else {
        return 0;
    };
    // A container can have less than the machine. Its file cache is free.
    let number = |t: Option<&str>| t?.trim().parse::<u64>().ok();
    if let (Some(max), Some(now), Some(stat)) = (number(max), number(now), stat) {
        let cache = ["active_file", "inactive_file"]
            .iter()
            .filter_map(|k| field(stat, k))
            .sum();
        room = room.min(max.saturating_sub(now.saturating_sub(cache)));
        total = total.min(max);
    }
    room.saturating_sub(reserve(total))
}

#[cfg(target_os = "linux")]
fn now(reserve: impl Fn(u64) -> u64) -> u64 {
    let read = |p: &str| std::fs::read_to_string(p).ok();
    left(
        read("/proc/meminfo").as_deref(),
        [
            read("/sys/fs/cgroup/memory.max").as_deref(),
            read("/sys/fs/cgroup/memory.current").as_deref(),
            read("/sys/fs/cgroup/memory.stat").as_deref(),
        ],
        reserve,
    )
}

/// Windows has its own admission, so far only in the CUDA store.
#[cfg(not(target_os = "linux"))]
fn now(reserve: impl Fn(u64) -> u64) -> u64 {
    left(None, [None; 3], reserve)
}

fn unasked(total: u64) -> u64 {
    SPARE.max(total / 20 * 3)
}

/// For a store that the plan asks for.
pub(crate) fn room() -> u64 {
    now(|_| SPARE)
}
/// For a store that nobody asked for. It leaves at least 15% of the memory.
pub(crate) fn unasked_room() -> u64 {
    now(unasked)
}

#[test]
fn a_store_leaves_memory_to_a_small_machine_and_a_small_container() {
    let gib = |n: u64| n << 30;
    let info = |n: u64| format!("MemTotal: {} kB\nMemAvailable:  {} kB\n", 80 << 20, n << 20);
    let (small, large) = (info(7), info(64));
    let bare = |text| left(Some(text), [None; 3], |_| SPARE);
    assert_eq!(bare(&small), 0);
    assert_eq!(bare(&large), gib(56));
    assert_eq!(bare("MemTotal: 64 kB"), 0);
    assert_eq!(left(None, [None; 3], |_| SPARE), 0);
    // Nobody asked: 15% of 80 GiB stay free, and 8 GiB of less.
    assert_eq!(left(Some(&large), [None; 3], unasked), gib(52));
    assert_eq!(unasked(gib(40)), SPARE);
    // 20 GiB allowed, 6 used, of which 2 are file cache.
    let (max, now) = (gib(20).to_string(), gib(6).to_string());
    let stat = format!("anon 5\nactive_file {}\ninactive_file {}", gib(1), gib(1));
    let boxed = |max: &str, reserve: fn(u64) -> u64| {
        left(Some(&large), [Some(max), Some(&now), Some(&stat)], reserve)
    };
    assert_eq!(boxed(&max, |_| SPARE), gib(8));
    assert_eq!(boxed(&max, unasked), gib(8));
    assert_eq!(boxed("max\n", |_| SPARE), gib(56));
}
