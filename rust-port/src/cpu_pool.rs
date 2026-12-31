//! Opt-in row parallelism. A pool belongs to its caller and leaves the
//! global Rayon pool alone. Keep each dot product and every expert merge
//! in the same order as the serial reference.
use crate::Result;
use std::cell::Cell;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

pub struct CpuPool(rayon::ThreadPool);

impl CpuPool {
    pub fn new(threads: usize) -> Result<Self> {
        if threads == 0 || threads > rayon::max_num_threads() {
            return Err("invalid CPU thread count".into());
        }
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|n| format!("moenet-cpu-{n}"))
            .start_handler(move |_| ACTIVE.set(threads > 1))
            .build()
            .map(Self)
            .map_err(|e| e.to_string())
    }

    /// Run an inference call on this pool. Reuse the pool over the session.
    /// Separately spawned helper threads keep serial matrix multiplication.
    pub fn run<T: Send>(&self, operation: impl FnOnce() -> T + Send) -> T {
        self.0.install(operation)
    }
}

pub(crate) fn active() -> bool {
    ACTIVE.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{row_bytes, DType, Weight};

    #[test]
    fn pool_is_scoped_and_preserves_every_row_bit() {
        assert!(CpuPool::new(0).is_err());
        let pool = CpuPool::new(3).unwrap();
        assert!(pool.run(active));
        assert!(!active());
        let (k, rows) = (512, 2061);
        let x: Vec<_> = (0..2 * k).map(|i| ((i % 47) as f32 - 20.) / 13.).collect();
        for kind in [
            DType::IQ2XXS,
            DType::Q8_0,
            DType::MxFp4,
            DType::Q6K,
            DType::F32,
        ] {
            let stride = row_bytes(kind, k).unwrap();
            let mut data: Vec<u8> = (0..rows * stride).map(|i| (i % 109) as u8).collect();
            if kind == DType::MxFp4 {
                for b in data.chunks_exact_mut(17) {
                    b[0] = 127;
                }
            }
            let w = Weight::new(kind, k, rows, 1, data).unwrap();
            let run = || {
                w.linear(&x, 0, false)
                    .unwrap()
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            let expected = run();
            assert_eq!(pool.run(run), expected);
            assert_ne!(expected[0], expected[1]);
        }
    }
}
