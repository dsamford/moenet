//! Kernels that only run with two cards, with sampling or in a fusion that
//! CUDA doesn't select. Each part has exactly the size the worker gives it,
//! with a gap around it. The last byte of every part must be used, and one
//! word less must be refused.
use cuda::{
    lanes::{run, Start},
    memory::Region,
};
mod log;

const GAP: usize = 64;
/// What the worker asks for.
const SHARED: u32 = 4096;

struct Parts {
    data: Vec<u32>,
    at: Vec<(&'static str, usize, usize)>,
}
impl Parts {
    /// Names and words, filled with `fill(part, word)`.
    fn new(parts: &[(&'static str, usize)], fill: impl Fn(usize, usize) -> u32) -> Self {
        let (mut at, mut data) = (vec![], vec![0; GAP]);
        for (p, &(name, words)) in parts.iter().enumerate() {
            at.push((name, data.len(), words));
            data.extend((0..words).map(|w| fill(p, w)));
            data.extend([0; GAP]);
        }
        Self { data, at }
    }
    fn word(&self, part: usize) -> u32 {
        self.at[part].1 as u32
    }
    fn part(&self, part: usize) -> &[u32] {
        &self.data[self.at[part].1..][..self.at[part].2]
    }
    /// `cut` takes a word from the end of one part.
    fn start(
        &mut self,
        grid: (&str, u32, u32, u32),
        args: &[u32],
        cut: Option<usize>,
        case: &str,
    ) -> Result<(), String> {
        let arena = self.data.as_mut_ptr() as u64;
        let regions = (self.at.iter().enumerate())
            .map(|(i, &(name, at, words))| {
                let words = words - usize::from(cut == Some(i));
                Region::new(arena + at as u64 * 4, words as u64 * 4, name.into())
            })
            .collect::<Vec<_>>();
        let mut all = [0; 32];
        all[..args.len()].copy_from_slice(args);
        let (name, groups, threads, shared) = grid;
        let launch = Start {
            name,
            groups,
            threads,
            shared,
            arena,
            weights: arena,
            args: all,
        };
        run(&launch, &regions)?;
        for r in &regions {
            assert!(r.last(), "{name} {case}: last byte of {} unused", r.label);
        }
        log::passed(case, &launch, &regions);
        Ok(())
    }
}

/// The good start, then one with a word less for each part.
fn both(
    parts: impl Fn() -> Parts,
    grid: (&str, u32, u32, u32),
    args: impl Fn(&Parts) -> Vec<u32>,
    case: &str,
) -> Parts {
    for cut in 0..parts().at.len() {
        let mut p = parts();
        let a = args(&p);
        assert!(p.start(grid, &a, Some(cut), case).is_err(), "{case} {cut}");
    }
    let mut p = parts();
    let a = args(&p);
    p.start(grid, &a, None, case).unwrap();
    p
}

fn number(_: usize, w: usize) -> u32 {
    (w as f32 * 0.25 + 1.).to_bits()
}

#[test]
fn transfer_boxes() {
    for rows in [1usize, 5, 16, 128, 1024, 2048] {
        let words = rows * 1024 * 4;
        let p = both(
            || Parts::new(&[("from", words), ("to", words)], number),
            ("resid_move", words.div_ceil(4096) as u32, 256, SHARED),
            |p| vec![p.word(0), p.word(1), words as u32],
            &format!("{rows} rows"),
        );
        assert_eq!(p.part(0), p.part(1));
        let p = both(
            || Parts::new(&[("residual", words), ("flags", rows)], number),
            ("resid_check", rows as u32, 256, SHARED),
            |p| vec![p.word(0), p.word(1), 4096],
            &format!("{rows} rows"),
        );
        assert!(p.part(1).iter().all(|x| *x == 0));
    }
}

#[test]
fn joined_halves() {
    for (rows, n) in [
        (1usize, 512usize),
        (5, 1000),
        (16, 4096),
        (128, 2304),
        (2048, 512),
    ] {
        let count = rows * n;
        let p = both(
            || Parts::new(&[("halves", 2 * count), ("joined", 2 * count)], number),
            ("tensor_join", count.div_ceil(256) as u32, 256, SHARED),
            |p| vec![p.word(0), p.word(1), n as u32, count as u32],
            &format!("{rows} rows of {n}"),
        );
        let (from, to) = (p.part(0), p.part(1));
        for i in 0..count {
            let at = i / n * 2 * n + i % n;
            assert_eq!((to[at], to[at + n]), (from[i], from[count + i]));
        }
    }
}

#[test]
fn summed_experts() {
    for (rows, latent) in [(1, 1024), (5, 1024), (16, 1000), (128, 1024), (2048, 1024)] {
        let sizes = [
            ("products", rows * 10 * latent),
            ("probabilities", rows * 10),
            ("combined", rows * latent),
        ];
        // The worker rounds some grids up, those groups must do nothing.
        let p = both(
            || Parts::new(&sizes, |_, w| ((w % 7) as f32).to_bits()),
            ("expert_sum", rows as u32 + 7, 128, SHARED),
            |p| vec![p.word(0), p.word(1), p.word(2), latent as u32, rows as u32],
            &format!("{rows} rows of {latent}"),
        );
        let f = |p: &[u32], i: usize| f32::from_bits(p[i]);
        for at in [0, latent - 1, rows * latent - 1] {
            let (row, e) = (at / latent, at % latent);
            let want = (0..10).fold(0., |v, i| {
                f(p.part(1), row * 10 + i) * f(p.part(0), (row * 10 + i) * latent + e) + v
            });
            assert_eq!(f(p.part(2), at), want);
        }
    }
}

#[test]
fn sampled_tokens() {
    for (rows, k, top_p) in [(1, 32, 1.), (8, 32, 0.9), (8, 1, 0.5), (7, 31, 1.)] {
        // The last token of 32 is read only if it is picked.
        let draw = if k == 32 && top_p == 1. { 1.0f32 } else { 0.3 };
        let parts = || {
            Parts::new(&[("sorted", rows * 64), ("tokens", rows)], |p, w| {
                match w % 64 {
                    _ if p == 1 => u32::MAX,
                    i @ 0..32 => 1000 + i as u32,
                    i => (-(i as f32) * 0.01).to_bits(),
                }
            })
        };
        let mut args = vec![k, 1f32.to_bits(), f32::to_bits(top_p)];
        args.extend([draw.to_bits(); 8]);
        let grid = ("df_sample", rows as u32, 256, SHARED);
        let with = |p: &Parts| [vec![p.word(0), p.word(1)], args.clone()].concat();
        let case = format!("{rows} rows, {k} candidates");
        let p = if k == 32 {
            both(parts, grid, with, &case)
        } else {
            // Fewer candidates leave the end of a row alone.
            let mut p = parts();
            let arena = p.data.as_mut_ptr() as u64;
            let regions = [0, 1].map(|i| {
                let (name, at, words) = p.at[i];
                Region::new(arena + at as u64 * 4, words as u64 * 4, name.into())
            });
            let mut all = [0; 32];
            let a = with(&p);
            all[..a.len()].copy_from_slice(&a);
            let (name, groups, threads, shared) = grid;
            let launch = Start {
                name,
                groups,
                threads,
                shared,
                arena,
                weights: arena,
                args: all,
            };
            run(&launch, &regions).unwrap();
            log::passed(&case, &launch, &regions);
            p
        };
        assert!(p.part(1).iter().all(|t| (1000..1000 + k).contains(t)));
    }
}
