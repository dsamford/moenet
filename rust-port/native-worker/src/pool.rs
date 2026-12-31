//! Owner callbacks submit every participating pool before waiting for any.
//! Each native pool is single-flight. All error paths invalidate this session.
use crate::{
    abi::*,
    device::{check, Card, Device},
    TensorRef,
};
use moenet_reference::{Config, Family, Result};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr, slice,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Helper {
    pub device: Card,
    pub blocks: BTreeMap<i32, Vec<u32>>,
}

struct Lane {
    dev: Device,
    api: PoolApi,
    handle: Ptr,
    ids: BTreeMap<i32, Vec<u32>>,
    jobs: Vec<Job>,
    positions: Vec<i32>,
}
impl Drop for Lane {
    fn drop(&mut self) {
        unsafe { (self.api.destroy)(self.handle) }
    }
}

#[derive(Clone)]
pub struct Map {
    pub slots: [i32; 512],
    helper: [Option<(usize, u32)>; 512],
}
impl Map {
    fn new() -> Self {
        Self {
            slots: [0; 512],
            helper: [None; 512],
        }
    }
    fn assign(&mut self, lane: usize, ids: &[u32]) -> Result<()> {
        if ids.is_empty() || ids.len() > 512 {
            return Err("invalid helper list".into());
        }
        for (slot, &id) in ids.iter().enumerate() {
            let v = self
                .helper
                .get_mut(id as usize)
                .ok_or("bad logical expert ID")?;
            if v.replace((lane, slot as u32)).is_some() {
                return Err("duplicate helper ownership".into());
            }
        }
        self.refresh();
        Ok(())
    }
    fn refresh(&mut self) {
        let mut next = 0;
        for (id, dst) in self.slots.iter_mut().enumerate() {
            if self.helper[id].is_some() {
                *dst = -1
            } else {
                *dst = next;
                next += 1
            }
        }
    }
}

#[derive(Default)]
pub struct Exchange {
    lanes: Vec<Lane>,
    pub maps: BTreeMap<i32, Map>,
    latent: usize,
    active: usize,
    failed: bool,
    pub delegated: u64,
}
impl Exchange {
    pub fn prepare(family: Family, first: usize, end: usize, helpers: &[Helper]) -> Result<Self> {
        let mut exchange = Self {
            latent: family.config().latent,
            ..Self::default()
        };
        for (index, h) in helpers.iter().enumerate() {
            if h.blocks.is_empty() {
                return Err("empty helper".into());
            }
            for (&b, ids) in &h.blocks {
                if !(first..end).contains(&(b as usize)) || !family.routed().contains(&(b as usize))
                {
                    return Err("helper block outside owner".into());
                }
                exchange
                    .maps
                    .entry(b)
                    .or_insert_with(Map::new)
                    .assign(index, ids)?;
            }
        }
        Ok(exchange)
    }
    pub fn open(
        &mut self,
        d: &Config,
        helpers: &[Helper],
        pci: &mut BTreeSet<moenet_reference::binding::Pci>,
    ) -> Result<()> {
        for helper in helpers {
            let dev = Device::open(&helper.device, true)?;
            if !pci.insert(dev.pci.ok_or("missing helper PCI")?) {
                return Err("duplicate physical GPU".into());
            }
            let count = helper.blocks.values().map(Vec::len).sum::<usize>() as u64;
            let bytes = count * (d.latent * d.expert_width / 32 * 17 * 2) as u64;
            if bytes > dev.limit {
                return Err("helper weights exceed budget".into());
            }
            let desc = PoolDesc {
                size: size_of::<PoolDesc>(),
                latent: d.latent as u32,
                width: d.expert_width as u32,
                jobs: 160,
                clamp: d.relu_clamp,
            };
            let mut handle = ptr::null_mut();
            let api = unsafe { PoolApi::bind(&dev.lib)? };
            unsafe {
                check(
                    (api.create)(dev.handle, &desc, &mut handle),
                    "create helper",
                )?
            };
            if handle.is_null() {
                return Err("null native pool".into());
            }
            self.lanes.push(Lane {
                dev,
                api,
                handle,
                ids: helper.blocks.clone(),
                jobs: Vec::with_capacity(160),
                positions: Vec::with_capacity(160),
            });
        }
        Ok(())
    }
    pub fn upload(&self, t: &TensorRef<'_>) -> Result<()> {
        for lane in &self.lanes {
            if let Some(ids) = lane.ids.get(&t.raw.block) {
                unsafe {
                    check(
                        (lane.api.upload)(lane.handle, &t.raw, ids.as_ptr(), ids.len() as u32),
                        "helper tensor",
                    )?
                }
            }
        }
        Ok(())
    }
    pub fn audit(&self) -> Result<()> {
        for lane in &self.lanes {
            lane.dev.verify_path()?;
            lane.dev.usage(lane.api.memory, lane.handle)?;
        }
        Ok(())
    }
    pub fn callbacks(&mut self) -> Helpers {
        Helpers {
            context: ptr::from_mut(self).cast(),
            start,
            finish,
        }
    }
    fn submit(&mut self, b: i32, ids: &[i32], x: &[f32]) -> Result<usize> {
        if self.active != 0
            || ids.len() > 160
            || !ids.len().is_multiple_of(10)
            || x.len() != ids.len() / 10 * self.latent
            || !x.iter().all(|v| v.is_finite())
        {
            return Err("invalid helper input".into());
        }
        let map = self.maps.get(&b).ok_or("unknown placed block")?;
        for lane in &mut self.lanes {
            lane.jobs.clear();
            lane.positions.clear();
        }
        for (pos, &id) in ids.iter().enumerate() {
            if let Some((index, slot)) =
                *map.helper.get(id as usize).ok_or("invalid selected ID")?
            {
                let lane = &mut self.lanes[index];
                lane.jobs.push(Job {
                    slot,
                    row: (pos / 10) as u32,
                });
                lane.positions.push(pos as i32);
                self.active += 1;
            }
        }
        for lane in &self.lanes {
            if !lane.jobs.is_empty() {
                unsafe {
                    check(
                        (lane.api.start)(
                            lane.handle,
                            b,
                            lane.jobs.as_ptr(),
                            lane.jobs.len() as u32,
                            x.as_ptr(),
                        ),
                        "helper start",
                    )?
                };
            }
        }
        Ok(self.active)
    }
    fn collect(&mut self, jobs: &mut [i32], output: &mut [f32]) -> Result<usize> {
        let mut offset = 0;
        for lane in &self.lanes {
            if lane.jobs.is_empty() {
                continue;
            }
            let mut data = ptr::null();
            let mut time = [0.; 3];
            unsafe {
                check(
                    (lane.api.finish)(lane.handle, &mut data, &mut time),
                    "helper finish",
                )?
            };
            let count = lane.jobs.len();
            if data.is_null() || !data.is_aligned() {
                return Err("missing native products".into());
            }
            // The v1 pool keeps exactly count * latent products valid until the next start.
            let values = unsafe { slice::from_raw_parts(data, count * self.latent) };
            if !values.iter().all(|v| v.is_finite()) {
                return Err("nonfinite native products".into());
            }
            output[offset * self.latent..(offset + count) * self.latent].copy_from_slice(values);
            jobs[offset..offset + count].copy_from_slice(&lane.positions);
            offset += count;
        }
        if offset != self.active {
            return Err("incomplete helpers".into());
        }
        self.active = 0;
        self.delegated += offset as u64;
        Ok(offset)
    }
}

// Only called synchronously by the trusted v1 owner. No Rust reference to
// the exchange is held across decode. Its box outlives the owner's segment.
unsafe fn guarded(ctx: Ptr, f: impl FnOnce(&mut Exchange) -> Result<usize>) -> i32 {
    if ctx.is_null() {
        return -1;
    }
    let e = unsafe { &mut *ctx.cast::<Exchange>() };
    if e.failed {
        return -1;
    }
    match catch_unwind(AssertUnwindSafe(|| f(e))) {
        Ok(Ok(n)) => n as i32,
        _ => {
            e.failed = true;
            -1
        }
    }
}
unsafe extern "C" fn start(ctx: Ptr, b: i32, rows: u32, ids: *const i32, x: *const f32) -> i32 {
    unsafe {
        guarded(ctx, |e| {
            if !(1..=16).contains(&rows)
                || ids.is_null()
                || x.is_null()
                || !x.is_aligned()
                || !ids.is_aligned()
            {
                return Err("invalid native batch".into());
            }
            e.submit(
                b,
                slice::from_raw_parts(ids, rows as usize * 10),
                slice::from_raw_parts(x, rows as usize * e.latent),
            )
        })
    }
}
unsafe extern "C" fn finish(ctx: Ptr, jobs: *mut i32, y: *mut f32) -> i32 {
    unsafe {
        guarded(ctx, |e| {
            if e.active == 0
                || jobs.is_null()
                || y.is_null()
                || !jobs.is_aligned()
                || !y.is_aligned()
            {
                return Err("no outstanding helper jobs".into());
            }
            e.collect(
                slice::from_raw_parts_mut(jobs, e.active),
                slice::from_raw_parts_mut(y, e.active * e.latent),
            )
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn logical_ids_are_distinct_from_dense_local_and_helper_slots() {
        let mut m = Map::new();
        m.assign(0, &[511, 3, 1]).unwrap();
        m.assign(1, &[7, 2]).unwrap();
        assert_eq!(m.helper[1], Some((0, 2)));
        assert_eq!(m.helper[2], Some((1, 1)));
        assert_eq!(&m.slots[..9], &[0, -1, -1, -1, 1, 2, 3, -1, 4]);
        assert!(m.clone().assign(2, &[8, 8]).is_err());
        assert!(m.clone().assign(2, &[2]).is_err());
        assert!(m.assign(2, &[512]).is_err());
    }
    #[test]
    fn invalid_callback_poison_is_permanent() {
        let mut e = Exchange::default();
        let h = e.callbacks();
        unsafe {
            assert_eq!((h.start)(h.context, 3, 17, ptr::null(), ptr::null()), -1);
        }
        assert!(e.failed);
    }
}
