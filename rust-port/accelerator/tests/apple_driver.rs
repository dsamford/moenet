//! The Metal driver against a model of memory. On a Mac, or on Linux with
//! the emulated runtime in `tests/apple`, which says nothing about speed.
#![cfg(any(target_os = "macos", apple_emulated))]
use moenet_accelerator::Device;
use std::time::{Duration, Instant};

// Region `to` becomes a mix of itself, region `from` and a region of the weights.
const SOURCE: &str = "#include <metal_stdlib>
using namespace metal;
kernel void mix(device uint *a [[buffer(0)]], device const uint *w [[buffer(1)]], constant uint *p [[buffer(2)]],
                uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]) {
    const uint i = g.x * 32u + t;
    a[p[0] + i] = (a[p[0] + i] * 31u) ^ (a[p[1] + i] + w[p[2] + i] + p[3]);
}
#ifdef MOENET_APPLE_MATRIX
kernel void matrix_project(device uint *a [[buffer(0)]]) { a[0] = 0; }
#if MOENET_APPLE_MATRIX == 10
kernel void mix_tensor(device uint *a [[buffer(0)]], device const uint *w [[buffer(1)]], constant uint *p [[buffer(2)]],
                uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]) {
    const uint i = g.x * 32u + t;
    a[p[0] + i] = (a[p[0] + i] * 31u) ^ (a[p[1] + i] + w[p[2] + i] + p[3]);
}
#endif
#endif
kernel void spin(device uint *a [[buffer(0)]], device const uint *w [[buffer(1)]], constant uint *p [[buffer(2)]],
                 uint t [[thread_index_in_threadgroup]], uint3 g [[threadgroup_position_in_grid]]) {
    const uint i = g.x * 32u + t;
    uint x = i;
    for (uint k = 0; k < p[1]; ++k) x = x * 1664525u + w[x % 64u];
    a[p[0] + i] = x;
}
";
const WORDS: usize = 64; // of one region
const REGIONS: usize = 24;

struct Random(u64);
impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }
}
fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
struct Memory {
    arena: Vec<u32>,
    weights: Vec<u32>,
}
impl Memory {
    fn mix(&mut self, to: usize, from: usize, w: usize, salt: u32) {
        for i in 0..WORDS {
            let x = self.arena[from * WORDS + i]
                .wrapping_add(self.weights[w * WORDS + i])
                .wrapping_add(salt);
            let a = &mut self.arena[to * WORDS + i];
            *a = a.wrapping_mul(31) ^ x;
        }
    }
}
struct Run {
    gpu: Device,
    arena: u32,
    weights: u32,
    memory: Memory,
}
impl Run {
    fn open() -> Self {
        let mut gpu = Device::open("metal", 0, SOURCE.as_bytes()).unwrap();
        let fill = |seed: u32| -> Vec<u32> {
            (0..(WORDS * REGIONS) as u32)
                .map(|i| (i + seed).wrapping_mul(2_654_435_761))
                .collect()
        };
        let memory = Memory {
            arena: fill(1),
            weights: fill(7),
        };
        let size = WORDS * REGIONS * 4;
        let arena = gpu.alloc(size).unwrap();
        let weights = gpu.alloc(size).unwrap();
        gpu.write(arena, 0, &bytes(&memory.arena)).unwrap();
        gpu.write(weights, 0, &bytes(&memory.weights)).unwrap();
        Self {
            gpu,
            arena,
            weights,
            memory,
        }
    }
    fn launch(&mut self, beside: bool, to: usize, from: usize, w: usize, salt: u32) {
        let mut p = [0; 32];
        p[..4].copy_from_slice(&[to as u32, from as u32, w as u32, 0].map(|x| x * WORDS as u32));
        p[3] = salt;
        let (buffers, groups) = ([self.arena, self.weights], [WORDS as u32 / 32, 1, 1]);
        if beside {
            self.gpu.launch_beside("mix", groups, 32, &buffers, &p)
        } else {
            self.gpu.launch("mix", groups, 32, &buffers, &p)
        }
        .unwrap();
        self.memory.mix(to, from, w, salt);
    }
    fn check(&mut self) {
        let mut seen = vec![0; WORDS * REGIONS * 4];
        self.gpu.read(self.arena, 0, &mut seen).unwrap();
        assert!(
            seen == bytes(&self.memory.arena),
            "wrong bytes in the arena"
        );
    }
}

/// Regions 0 to 15 belong to ordinary work, 16 to 23 to transfers beside it.
fn random(seed: u64, steps: usize, every: bool) {
    let mut run = Run::open();
    let beside = run.gpu.transfers_beside();
    let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    for step in 0..steps as u32 {
        match r.below(20) {
            0 => run.gpu.flush().unwrap(),
            1 => {
                run.gpu.idle().unwrap();
            }
            2 => run.gpu.finish().unwrap(),
            3 | 4 if beside => {
                // New input into a region that an earlier launch used.
                let at = 16 + r.below(8);
                run.launch(false, r.below(16), at, 0, step);
                let mark = run.gpu.mark().unwrap();
                for _ in 0..r.below(4) {
                    run.launch(false, r.below(16), r.below(16), r.below(24), step);
                }
                run.gpu.reach(mark).unwrap();
                let data: Vec<u32> = (0..WORDS as u32).map(|i| i * step).collect();
                run.gpu
                    .write_beside(run.arena, at * WORDS * 4, &bytes(&data))
                    .unwrap();
                run.memory.arena[at * WORDS..][..WORDS].copy_from_slice(&data);
                run.launch(false, r.below(16), at, 1, step);
            }
            5 | 6 if beside => {
                // A result is read while later launches run.
                let at = 16 + r.below(8);
                run.launch(false, at, r.below(16), 2, step);
                let mark = run.gpu.mark().unwrap();
                for _ in 0..r.below(70) {
                    run.launch(false, r.below(16), r.below(16), r.below(24), step);
                }
                run.gpu.reach(mark).unwrap();
                let mut seen = vec![0; WORDS * 4];
                run.gpu
                    .read_beside(run.arena, at * WORDS * 4, &mut seen)
                    .unwrap();
                assert!(seen == bytes(&run.memory.arena[at * WORDS..][..WORDS]));
            }
            7..=10 => {
                // Two that share only what both read.
                let (a, from) = (r.below(8), r.below(4));
                run.launch(false, a, 12 + from, 3, step);
                run.launch(true, 8 + r.below(4), 12 + from, 3, step);
            }
            _ => {
                for _ in 0..r.below(30) {
                    run.launch(false, r.below(16), r.below(16), r.below(24), step);
                    if every {
                        run.gpu.finish().unwrap();
                    }
                }
            }
        }
    }
    run.check();
}

#[test]
fn batches_marks_pairs_and_transfers_give_the_bytes_of_one_launch_after_another() {
    for seed in 1..=40 {
        random(seed, 60, false);
    }
    random(1, 60, true);
}

#[test]
fn thousands_of_launches_without_a_wait() {
    let mut run = Run::open();
    for i in 0..9000 {
        run.launch(false, i % 16, (i * 7 + 3) % 24, i % 24, i as u32);
    }
    run.check();
}

#[test]
fn a_shared_buffer_has_one_content_for_two_queues() {
    let mut a = Run::open();
    let mut b = Device::open("metal", 0, SOURCE.as_bytes()).unwrap();
    let lent = a.gpu.lend(a.weights, &mut b).unwrap().expect("one device");
    let arena = b.alloc(WORDS * REGIONS * 4).unwrap();
    b.write(arena, 0, &bytes(&a.memory.arena)).unwrap();
    let mut p = [0; 32];
    p[1] = WORDS as u32;
    for _ in 0..3 {
        b.launch("mix", [2, 1, 1], 32, &[arena, lent], &p).unwrap();
        a.memory.mix(0, 1, 0, 0);
    }
    // The lender may close first.
    let expected = bytes(&a.memory.arena);
    drop(a);
    let mut seen = vec![0; expected.len()];
    b.read(arena, 0, &mut seen).unwrap();
    assert!(seen == expected);
}

/// From the second library, with the same buffers and order.
#[test]
fn kernels_with_tensor_operations_run_where_the_system_has_them() {
    let mut run = Run::open();
    #[cfg(apple_emulated)]
    {
        let set = |name| std::env::var(name).ok();
        let old = set("APPLE_EMULATED_MACOS").is_some_and(|v| v.starts_with("14."));
        let refused = set("APPLE_EMULATED_NO_TENSORS").is_some();
        assert_eq!(run.gpu.tensors(), !old && !refused);
        let apple9 = set("APPLE_EMULATED_FAMILY").is_some_and(|f| f != "10");
        let matrix = run.gpu.matrix_info().map(|m| m.0);
        let expected = match (apple9, old || refused) {
            (true, _) => Some("simdgroup-f32"),
            (false, false) => Some("tensor-int8"),
            (false, true) => None,
        };
        assert_eq!(matrix, expected);
    }
    println!("tensors: {}", run.gpu.tensors());
    let mut p = [0; 32];
    p[1] = WORDS as u32;
    let buffers = [run.arena, run.weights];
    for _ in 0..3 {
        let result = run.gpu.launch("mix_tensor", [2, 1, 1], 32, &buffers, &p);
        if !run.gpu.tensors() {
            assert!(result.unwrap_err().contains("tensors unavailable"));
            return;
        }
        result.unwrap();
        run.memory.mix(0, 1, 0, 0);
        run.launch(false, 1, 0, 0, 5);
    }
    run.check();
}

#[test]
fn closing_with_work_in_flight_is_safe() {
    for n in [1, 63, 64, 65, 500] {
        let mut run = Run::open();
        for i in 0..n {
            run.launch(false, i % 16, (i + 1) % 16, 0, 0);
        }
        if n % 2 == 0 {
            run.gpu.flush().unwrap();
        }
    }
}

/// The processor writes 64 bytes on both sides of 128 that the GPU writes.
/// A cache line of Apple's processors has 128 bytes.
#[test]
fn neighbours_in_one_cache_line_keep_their_values() {
    let mut run = Run::open();
    let mut p = [0; 32];
    p[..2].copy_from_slice(&[16, WORDS as u32]);
    for round in 0..500u32 {
        for _ in 0..20 {
            run.gpu
                .launch("mix", [1, 1, 1], 32, &[run.arena, run.weights], &p)
                .unwrap();
            for i in 0..32 {
                let x = run.memory.arena[WORDS + i].wrapping_add(run.memory.weights[i]);
                let a = &mut run.memory.arena[16 + i];
                *a = a.wrapping_mul(31) ^ x;
            }
        }
        run.gpu.flush().unwrap();
        for at in [0, 48] {
            let data = [round * 2 + at as u32; 16];
            run.gpu
                .write_beside(run.arena, at * 4, &bytes(&data))
                .unwrap();
            run.memory.arena[at..][..16].copy_from_slice(&data);
        }
        run.check();
    }
}

/// 256 threads, which write regions `to` to `to + 3`.
fn spin(run: &mut Run, beside: bool, to: usize, loops: u32) {
    let mut p = [0; 32];
    p[..2].copy_from_slice(&[(to * WORDS) as u32, loops]);
    let buffers = [run.arena, run.weights];
    if beside {
        run.gpu.launch_beside("spin", [8, 1, 1], 32, &buffers, &p)
    } else {
        run.gpu.launch("spin", [8, 1, 1], 32, &buffers, &p)
    }
    .unwrap();
}
/// Milliseconds: the middle of 30.
fn middle(mut run: impl FnMut() -> Duration) -> f64 {
    let mut all: Vec<_> = (0..30).map(|_| run()).collect();
    all.sort();
    all[15].as_secs_f64() * 1e3
}

/// Do two launches at the same time cost less than one after the other?
#[test]
#[ignore = "a measurement"]
fn measure_pairs() {
    let mut run = Run::open();
    for beside in [false, true, false, true] {
        let ms = middle(|| {
            let start = Instant::now();
            for _ in 0..20 {
                spin(&mut run, false, 0, 2000);
                spin(&mut run, beside, 4, 2000);
            }
            run.gpu.finish().unwrap();
            start.elapsed()
        });
        println!("20 pairs, beside {beside}: {ms:.3} ms");
    }
}

#[test]
#[ignore = "a measurement"]
fn measure_calls() {
    let mut run = Run::open();
    let ms = middle(|| {
        let start = Instant::now();
        std::hint::black_box(run.gpu.free_bytes());
        start.elapsed()
    });
    println!("free_bytes: {ms:.4} ms");
    for every in [1, 8, 64, 1024] {
        let ms = middle(|| {
            let start = Instant::now();
            for i in 0..1024 {
                run.launch(false, i % 16, (i + 1) % 16, 0, 0);
                if (i + 1) % every == 0 {
                    run.gpu.flush().unwrap();
                }
            }
            run.gpu.finish().unwrap();
            start.elapsed()
        });
        println!("1024 tiny launches, flush every {every}: {ms:.3} ms");
    }
}

/// Once as it is and once with MOENET_GPU_KEEP_AWAKE=0.
#[test]
#[ignore = "a measurement"]
fn measure_pauses() {
    let mut run = Run::open();
    for pause in [0, 10, 40, 150, 300, 2000] {
        let ms = middle(|| {
            std::thread::sleep(Duration::from_millis(pause));
            let start = Instant::now();
            for _ in 0..20 {
                spin(&mut run, false, 0, 5000);
            }
            run.gpu.finish().unwrap();
            start.elapsed()
        });
        println!("20 launches after a pause of {pause} ms: {ms:.3} ms");
    }
}

/// The screen may stand still for seconds.
#[test]
#[cfg(target_os = "macos")]
#[ignore = "one launch that runs for minutes"]
fn a_launch_that_runs_too_long_ends_with_an_error() {
    let mut run = Run::open();
    spin(&mut run, false, 0, u32::MAX);
    let start = Instant::now();
    let error = run.gpu.finish().unwrap_err();
    println!("after {:?}: {error}", start.elapsed());
    assert!(run.gpu.finish().is_err());
}

#[test]
#[cfg(apple_emulated)]
fn memory_figures_are_used() {
    let gpu = Device::open("metal", 0, SOURCE.as_bytes()).unwrap();
    let free = gpu.free_bytes().unwrap();
    // 64 GiB, of which 48 are the working set and 48 are free. 4 are the
    // reserve, and the callers keep 2 of those. Builds with `driver-tests`
    // keep only half a GiB.
    let halves = if cfg!(feature = "driver-tests") {
        99
    } else {
        92
    };
    let most = halves << 29;
    assert!(free <= most && free > most - (1 << 30), "{free}");
    assert_eq!(gpu.pci().as_deref(), Some("metal:0"));
}

/// APPLE_EMULATED_FAIL is the number of a command buffer, 1 to 60.
#[test]
#[cfg(apple_emulated)]
#[ignore = "needs a planted failure"]
fn a_failed_command_buffer_ends_the_session() {
    let mut run = Run::open();
    let mut p = [0; 32];
    p[1] = WORDS as u32;
    let mut error = None;
    for _ in 0..4000 {
        let result = run
            .gpu
            .launch("mix", [2, 1, 1], 32, &[run.arena, run.weights], &p);
        if let Err(e) = result {
            error = Some(e);
            break;
        }
    }
    let error = error.or_else(|| run.gpu.finish().err()).expect("no error");
    assert!(
        error.contains("a planted failure") && error.contains("code 1"),
        "{error}"
    );
    eprintln!("{error}");
    // Nothing is accepted after it.
    assert!(run.gpu.finish().is_err());
    assert!(run.gpu.read(run.arena, 0, &mut [0; 4]).is_err());
}

/// With work like between two machines: a batch, then a pause.
#[test]
#[ignore = "takes seconds"]
fn pauses_with_the_keep_awake_thread() {
    let mut a = Run::open();
    let mut b = Run::open();
    for i in 0..60 {
        for run in [&mut a, &mut b] {
            for j in 0..100 {
                run.launch(false, j % 16, (i + j) % 24, j % 24, i as u32);
            }
            run.check();
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// The keep-awake thread asks for residency after half a second.
#[test]
fn a_new_buffer_during_a_pause() {
    let mut run = Run::open();
    run.launch(false, 0, 1, 2, 3);
    run.check();
    run.gpu.alloc(64).unwrap();
    std::thread::sleep(Duration::from_millis(900));
    run.launch(false, 3, 2, 1, 0);
    run.check();
}
