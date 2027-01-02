//! Test aid for `bounds`. With `MOENET_ARENA_MAP=FILE` the parts of an arena
//! lie apart and FILE lists them, so that the checker notices an access that
//! leaves its part. Without it, and without the feature, nothing changes.
#[cfg(feature = "qualification")]
mod map {
    use std::{collections::BTreeMap, io::Write, sync::Mutex};
    const GUARD: u32 = 4096;
    type Parts = Vec<(u32, u32)>;
    // By cursor: an arena is often laid out in two steps.
    static MAP: Mutex<BTreeMap<u32, Parts>> = Mutex::new(BTreeMap::new());

    /// The cursor after a part that was reserved at `cursor`.
    pub fn after(cursor: u32, start: u32, end: u32) -> u32 {
        if std::env::var_os("MOENET_ARENA_MAP").is_none() {
            return end;
        }
        let next = end.checked_add(GUARD).expect("guarded arena size");
        let mut map = MAP.lock().unwrap();
        let mut parts = map.get(&cursor).cloned().unwrap_or_default();
        parts.push((start, end));
        map.insert(next, parts);
        next
    }
    /// Where a part that ends at `end` meets the next one at `next`.
    pub fn meets(end: u32, next: u32) -> u32 {
        if std::env::var_os("MOENET_ARENA_MAP").is_some() && end.checked_add(GUARD) == Some(next) {
            return end;
        }
        next
    }
    /// Lists the arena of this size, before it is allocated.
    pub fn publish(words: u32) -> Result<(), String> {
        let Some(path) = std::env::var_os("MOENET_ARENA_MAP") else {
            return Ok(());
        };
        let map = MAP.lock().unwrap();
        let parts = map.get(&words).ok_or("arena without a map")?;
        let mut line = (u64::from(words) * 4).to_string();
        for (start, end) in parts {
            line += &format!(" {}:{}", u64::from(*start) * 4, u64::from(end - start) * 4);
        }
        std::fs::File::options()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| writeln!(f, "{line}"))
            .map_err(|e| format!("arena map: {e}"))
    }
}
#[cfg(feature = "qualification")]
pub(crate) use map::{after, meets, publish};

#[cfg(not(feature = "qualification"))]
pub(crate) fn after(_: u32, _: u32, end: u32) -> u32 {
    end
}
#[cfg(not(feature = "qualification"))]
pub(crate) fn meets(_: u32, next: u32) -> u32 {
    next
}
#[cfg(not(feature = "qualification"))]
pub(crate) fn publish(_: u32) -> Result<(), String> {
    Ok(())
}
