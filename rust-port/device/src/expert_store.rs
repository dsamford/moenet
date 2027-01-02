//! Budget of the page-locked expert store on HIP, Intel and later sources.
//! Each paged layer gets an equal share, so that no layer depends on the file
//! alone. CUDA has its own store.
use super::*;

/// System memory that stays available beside the store.
pub(super) const SPARE: u64 = 8 << 30;
/// One host block. Small enough that a system that locks less than hoped
/// still gives most of it, and never less than one expert.
const BLOCK: u64 = 256 << 20;

/// `"auto"` or a number of MiB.
pub(super) fn limit<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<u64>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Limit {
        Mib(u64),
        Word(String),
    }
    match Limit::deserialize(d)? {
        Limit::Mib(n) => Ok(Some(n)),
        // Any number means at most. What is free decides.
        Limit::Word(w) if w == "auto" => Ok(Some(u64::MAX >> 20)),
        Limit::Word(_) => Err(serde::de::Error::custom(
            "expert_store_mib must be a number or \"auto\"",
        )),
    }
}

pub(super) struct Budget {
    left: u64,
    layers: u64,
    used: u64,
    open: bool,
}

impl Budget {
    pub(super) fn new(mib: u64, layers: usize) -> Result<Self> {
        Ok(Self {
            left: mib.checked_mul(1 << 20).ok_or("expert store overflow")?,
            layers: layers as u64,
            used: 0,
            open: true,
        })
    }
    /// Whole experts of `size` bytes for the next layer.
    pub(super) fn share(&mut self, size: u64) -> usize {
        let room = if self.open { room() } else { 0 };
        let n = share(self.left.min(room), self.layers, size);
        self.layers = self.layers.saturating_sub(1);
        n
    }
    /// A block for at most `want` experts, and how many it has. None once
    /// the system locks no more. The plan goes on with what it has.
    pub(super) fn block(
        &mut self,
        gpu: &mut Gpu,
        want: usize,
        size: u64,
    ) -> Result<Option<(u32, usize)>> {
        let mut n = (BLOCK / size).max(1).min(want as u64);
        while self.open && n > 0 {
            let bytes = n.checked_mul(size).ok_or("expert block overflow")?;
            if let Some(id) =
                gpu.store(usize::try_from(bytes).map_err(|_| "expert block overflow")?)?
            {
                self.left = self.left.saturating_sub(bytes);
                self.used += bytes;
                return Ok(Some((id, n as usize)));
            }
            n /= 2;
        }
        if self.open {
            self.open = false;
            eprintln!("expert_store,refused,locked_bytes,{}", self.used);
        }
        Ok(None)
    }
    pub(super) fn report(&self, kept: usize, experts: usize) {
        eprintln!(
            "expert_store,locked_bytes,{},experts,{kept},of,{experts},the rest comes from the file",
            self.used
        );
    }
}

fn share(free: u64, layers: u64, size: u64) -> usize {
    (free / layers.max(1) / size.max(1)).min(512) as usize
}

/// The experts to keep, the most used first, then the others by number.
pub(super) fn choose(order: Option<&Vec<u16>>, count: usize) -> Result<Vec<usize>> {
    let mut seen = [false; 512];
    let mut ids = Vec::with_capacity(512);
    for &id in order.into_iter().flatten() {
        let s = seen
            .get_mut(id as usize)
            .ok_or("expert_order has an unknown expert")?;
        if std::mem::replace(s, true) {
            return Err("expert_order names an expert twice".into());
        }
        ids.push(id as usize);
    }
    ids.extend((0..512).filter(|&i| !seen[i]));
    ids.truncate(count);
    Ok(ids)
}

#[cfg(target_os = "linux")]
fn room() -> u64 {
    let read = |p: &str| std::fs::read_to_string(p).ok();
    let number = |p: &str| read(p)?.trim().parse::<u64>().ok();
    let field = |text: &str, key: &str| -> Option<u64> {
        let line = text
            .lines()
            .find(|l| l.split_whitespace().next() == Some(key))?;
        line.split_whitespace().nth(1)?.parse().ok()
    };
    // No reading means no store, not an unlimited one.
    let Some(free) = read("/proc/meminfo").and_then(|t| field(&t, "MemAvailable:")) else {
        return 0;
    };
    let mut room = free.saturating_mul(1024);
    // A container can have less than the machine. Its file cache is free.
    let group = "/sys/fs/cgroup";
    if let (Some(max), Some(now), Some(stat)) = (
        number(&format!("{group}/memory.max")),
        number(&format!("{group}/memory.current")),
        read(&format!("{group}/memory.stat")),
    ) {
        let cache = ["active_file", "inactive_file"]
            .iter()
            .filter_map(|k| field(&stat, k))
            .sum();
        room = room.min(max.saturating_sub(now.saturating_sub(cache)));
    }
    room.saturating_sub(SPARE)
}

#[cfg(not(target_os = "linux"))]
fn room() -> u64 {
    // Windows admission so far exists only in the CUDA store.
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layers_share_the_budget_and_never_exceed_it() {
        assert_eq!(share(0, 3, 10), 0);
        assert_eq!(share(299, 3, 10), 9);
        assert_eq!(share(u64::MAX, 1, 1), 512);
        // Flash's pair of matrices, 33 routed layers, 100 GB.
        assert_eq!(share(100_000_000_000, 33, 11_698_176), 259);
        let mut b = Budget::new(100, 2).unwrap();
        b.open = false;
        assert_eq!(b.share(1), 0);
        assert!(Budget::new(u64::MAX, 1).is_err());
    }

    #[test]
    fn the_order_comes_first_and_is_checked() {
        assert_eq!(choose(None, 3).unwrap(), [0, 1, 2]);
        assert_eq!(choose(Some(&vec![511, 1]), 4).unwrap(), [511, 1, 0, 2]);
        assert_eq!(choose(Some(&vec![7]), 512).unwrap().len(), 512);
        assert!(choose(Some(&vec![512]), 1).is_err());
        assert!(choose(Some(&vec![4, 4]), 1).is_err());
    }

    #[test]
    fn a_limit_is_a_number_or_auto() {
        #[derive(Deserialize)]
        struct S {
            #[serde(default, deserialize_with = "limit")]
            n: Option<u64>,
        }
        let read = |t: &str| serde_json::from_str::<S>(t).map(|s| s.n);
        assert_eq!(read("{}").unwrap(), None);
        assert_eq!(read(r#"{"n":64}"#).unwrap(), Some(64));
        assert!(Budget::new(read(r#"{"n":"auto"}"#).unwrap().unwrap(), 1).is_ok());
        for bad in [r#"{"n":"all"}"#, r#"{"n":-1}"#, r#"{"n":1.5}"#] {
            assert!(read(bad).is_err());
        }
    }
}
