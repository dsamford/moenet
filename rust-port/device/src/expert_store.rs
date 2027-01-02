//! Budget of the page-locked expert store on HIP, Intel and later sources.
//! Each paged layer gets an equal share, so that no layer depends on the file
//! alone. CUDA has its own store.
use super::*;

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

/// What all stages of this process take from the system's memory. Stages that
/// load at the same time would otherwise count the same free memory twice.
pub(super) struct Host(Mutex<Shares>);
struct Shares {
    /// Paged layers that have no share yet, in all stages.
    layers: u64,
    /// Given to layers, but not locked yet.
    promised: u64,
}

impl Host {
    pub(super) fn new(layers: usize) -> Self {
        let layers = layers as u64;
        Self(Mutex::new(Shares {
            layers,
            promised: 0,
        }))
    }
    fn shares(&self) -> std::sync::MutexGuard<'_, Shares> {
        // Only numbers, which are right after every step.
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
    /// Experts of `size` bytes for one layer, of at most `most` bytes.
    fn promise(&self, most: u64, size: u64, room: impl FnOnce() -> u64) -> (usize, u64) {
        let mut s = self.shares();
        let free = room().saturating_sub(s.promised);
        let n = share(most.min(free / s.layers.max(1)), 1, size);
        s.layers = s.layers.saturating_sub(1);
        let bytes = n as u64 * size;
        s.promised += bytes;
        (n, bytes)
    }
    fn keep(&self, bytes: u64) {
        let mut s = self.shares();
        s.promised = s.promised.saturating_sub(bytes);
    }
}

pub(super) struct Budget<'a> {
    host: &'a Host,
    /// Of this stage's promise, what is not locked yet.
    promised: u64,
    left: u64,
    layers: u64,
    used: u64,
    open: bool,
    /// Nanoseconds for page-locking, for reading experts and packing them on
    /// the card, and for copying them back.
    locking: u64,
    pub(super) filling: u64,
    /// The part of `filling` that waited for the file.
    pub(super) reading: u64,
    pub(super) saving: u64,
}

impl Drop for Budget<'_> {
    fn drop(&mut self) {
        self.host.keep(self.promised);
    }
}

impl<'a> Budget<'a> {
    pub(super) fn new(mib: u64, layers: usize, host: &'a Host) -> Result<Self> {
        Ok(Self {
            host,
            promised: 0,
            left: mib.checked_mul(1 << 20).ok_or("expert store overflow")?,
            layers: layers as u64,
            used: 0,
            open: true,
            locking: 0,
            filling: 0,
            reading: 0,
            saving: 0,
        })
    }
    /// Whole experts of `size` bytes for the next layer.
    pub(super) fn share(&mut self, size: u64) -> usize {
        self.host.keep(std::mem::take(&mut self.promised));
        let room = || {
            if self.open {
                crate::host_room::room()
            } else {
                0
            }
        };
        let most = self.left / self.layers.max(1);
        let (n, bytes) = self.host.promise(most, size, room);
        self.promised = bytes;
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
            let began = std::time::Instant::now();
            let id = gpu.store(usize::try_from(bytes).map_err(|_| "expert block overflow")?)?;
            self.locking += began.elapsed().as_nanos() as u64;
            if let Some(id) = id {
                self.left = self.left.saturating_sub(bytes);
                self.used += bytes;
                let locked = bytes.min(self.promised);
                self.promised -= locked;
                self.host.keep(locked);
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
    pub(super) fn report(&self, card: usize, kept: usize, experts: usize) {
        let rest = if kept < experts {
            ",the rest comes from the file"
        } else {
            ""
        };
        eprintln!(
            "expert_store,locked_bytes,{},experts,{kept},of,{experts}{rest}",
            self.used
        );
        eprintln!(
            "expert_store_ns,card,{card},lock,{},fill,{},of_it_reading,{},save,{}",
            self.locking, self.filling, self.reading, self.saving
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
        let host = Host::new(2);
        let mut b = Budget::new(100, 2, &host).unwrap();
        b.open = false;
        assert_eq!(b.share(1), 0);
        assert!(Budget::new(u64::MAX, 1, &host).is_err());
    }

    #[test]
    fn stages_that_load_together_never_get_the_same_memory() {
        // Two stages with two paged layers each, and 100 bytes in all.
        let host = Host::new(4);
        let (a, first) = host.promise(u64::MAX, 1, || 100);
        let (b, second) = host.promise(u64::MAX, 1, || 100);
        assert_eq!((a, b), (25, 25));
        // The first locks its share. The system then has 25 less.
        host.keep(first);
        let (c, third) = host.promise(u64::MAX, 1, || 75);
        assert_eq!(c, 25);
        // The second gives its share back, for example after an error.
        host.keep(second);
        let (d, last) = host.promise(u64::MAX, 1, || 75);
        assert_eq!(d, 50);
        host.keep(third + last);
        assert_eq!(host.shares().promised, 0);
        // The plan's own limit counts as well.
        assert_eq!(Host::new(1).promise(7, 2, || 100), (3, 6));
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
        assert!(Budget::new(read(r#"{"n":"auto"}"#).unwrap().unwrap(), 1, &Host::new(1)).is_ok());
        for bad in [r#"{"n":"all"}"#, r#"{"n":-1}"#, r#"{"n":1.5}"#] {
            assert!(read(bad).is_err());
        }
    }
}
