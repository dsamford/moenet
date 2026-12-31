//! Expert placement. CPU lanes share immutable storage. An explicitly bound lane executes externally.
use crate::{
    experts,
    math::{act, rms_norm},
    router::route_with,
    weights::LatentRow,
    Config, Result, Weights,
};
use std::thread;

#[derive(Clone, Debug)]
pub struct Pool {
    /// Stable per-lane tables in packed matrix order.
    packed: Vec<Vec<u32>>,
    address: Vec<(usize, u32)>,
    pub(crate) executors: std::collections::BTreeMap<usize, crate::execution::Lane>,
}

impl Pool {
    pub fn whole(experts: usize) -> Result<Self> {
        if !(1..=65536).contains(&experts) {
            return Err("invalid bank size".into());
        }
        let n = experts as u32;
        Ok(Self {
            packed: vec![(0..n).collect()],
            executors: Default::default(),
            address: (0..n).map(|id| (0, id)).collect(),
        })
    }
    /// DAA8 Nano and Flash each support 15 nonempty aligned suffixes.
    pub fn suffix(moved: u32) -> Result<Self> {
        let first = experts::suffix_boundary_512(moved).ok_or("invalid suffix")?;
        Ok(Self {
            packed: vec![(0..first).collect(), (first..512).collect()],
            executors: Default::default(),
            address: (0..512)
                .map(|id| {
                    let (side, index) = experts::matrix(id, first, 512);
                    (usize::from(side), index)
                })
                .collect(),
        })
    }
    /// Explicit disjoint expert lists. The first lane owns every remaining ID.
    pub fn explicit(n: u32, helpers: &[Vec<u32>]) -> Result<Self> {
        // At most 36 active routed groups in the larger Flash roster.
        if n == 0 || n > 512 || helpers.len() > 35 {
            return Err("unsupported explicit pool size".into());
        }
        let mut assigned = vec![false; n as usize];
        for lane in helpers {
            if lane.is_empty() || lane.windows(2).any(|w| w[0] >= w[1]) {
                return Err("expected ascending nonempty helper list".into());
            }
            for &id in lane {
                if id >= n || std::mem::replace(&mut assigned[id as usize], true) {
                    return Err("duplicate or invalid logical expert".into());
                }
            }
        }
        let owner: Vec<_> = (0..n).filter(|&id| !assigned[id as usize]).collect();
        if owner.is_empty() {
            return Err("empty owner".into());
        }
        let mut packed = vec![owner];
        packed.extend_from_slice(helpers);
        let mut flat = Vec::new();
        let mut cuts = Vec::new();
        let mut slots = vec![0; n as usize];
        for lane in &packed {
            for &id in lane {
                slots[id as usize] = flat.len() as u32;
                flat.push(id);
            }
            cuts.push(flat.len() as u32);
        }
        let address = (0..n)
            .map(|id| {
                experts::address(&flat, &slots, &cuts, n, id)
                    .ok_or_else(|| "inconsistent expert map".to_string())
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            packed,
            address,
            executors: Default::default(),
        })
    }
    pub fn lanes(&self) -> &[Vec<u32>] {
        &self.packed
    }
    pub fn location(&self, id: u32) -> Option<(usize, u32)> {
        self.address.get(id as usize).copied()
    }
    pub(crate) fn len(&self) -> usize {
        self.address.len()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    /// Use the numerical NVFP4 reference for representable expert projections only.
    pub fp4_decoded: bool,
    /// Allow independent routed and mixer branches, and independent helper lanes.
    pub overlap: bool,
    /// Capture ordered selections for the completed batch. Private, disabled by default.
    pub observe: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Selection {
    pub block: usize,
    pub position: usize,
    pub rows: usize,
    pub k: usize,
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Job {
    local: u32,
    row: usize,
    slot: usize,
}

pub(crate) struct Branch {
    pub output: Vec<f32>,
    pub selected: Option<Selection>,
}

pub(crate) fn routed(
    d: &Config,
    w: &Weights,
    pool: &Pool,
    q: &[f32],
    block: usize,
    position: usize,
    opt: Options,
) -> Result<Branch> {
    pool.validate_execution(d, block, w.ggml, opt.fp4_decoded)?;
    let k = d.experts_used;
    let [logits, latent] = w.projections(["ffn_gate_inp.weight", "ffn_latent_down.weight"], q)?;
    let bias = w.values("exp_probs_b.bias")?;
    let rows = q.len() / d.width;
    let mut jobs = vec![Vec::new(); pool.packed.len()];
    let mut weights = Vec::with_capacity(rows * k);
    let mut ids = Vec::with_capacity(if opt.observe { rows * k } else { 0 });
    for (index, row) in logits.chunks_exact(d.experts).enumerate() {
        for (id, weight) in route_with(
            row,
            bias,
            k,
            d.expert_scale,
            d.ranking,
            w.ggml.then_some(crate::math::ggml_exp),
        )? {
            let (lane, local) = pool.location(id).ok_or("unmapped expert")?;
            jobs[lane].push(Job {
                local,
                row: index,
                slot: weights.len(),
            });
            if opt.observe {
                ids.push(id);
            }
            weights.push(weight);
        }
    }
    #[cfg(feature = "mapped")]
    w.hint_experts(
        jobs.iter()
            .enumerate()
            .filter(|(i, _)| !pool.executors.contains_key(i))
            .flat_map(|(lane, group)| {
                group
                    .iter()
                    .map(move |j| pool.packed[lane][j.local as usize] as usize)
            }),
    );
    let inputs: Vec<_> = latent.chunks_exact(d.latent).map(LatentRow::new).collect();
    let product = |job: &Job,
                   up: &crate::weights::Weight,
                   u: usize,
                   down: &crate::weights::Weight,
                   v: usize|
     -> Result<(usize, Vec<f32>)> {
        let mut h = inputs[job.row].project(up, u, opt.fp4_decoded)?;
        if w.ggml {
            crate::math::ggml_act(&mut h, d.relu_clamp)?;
        } else {
            act(&mut h, d.relu_clamp)?;
        }
        Ok((job.slot, down.linear(&h, v, opt.fp4_decoded)?))
    };
    // Group within a lane, keep the original slot for the ordered reduction.
    // Matrix storage is shared so a row needs no expanded helper input copy.
    let execute = |lane: usize, mut batch: Vec<Job>| -> Result<Vec<(usize, Vec<f32>)>> {
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(backend) = pool.executors.get(&lane) {
            // Forward only rows that this lane actually uses, once per row.
            let mut rows = Vec::new();
            let mut previous = None;
            let mut requests = Vec::with_capacity(batch.len());
            for j in &batch {
                if previous != Some(j.row) {
                    rows.extend_from_slice(&latent[j.row * d.latent..(j.row + 1) * d.latent]);
                    previous = Some(j.row);
                }
                requests.push(crate::expert_wire::Job {
                    row: rows.len() / d.latent - 1,
                    id: pool.packed[lane][j.local as usize],
                });
            }
            let timer = crate::profile::start();
            let values = backend.0.execute(block, &requests, &rows)?;
            crate::profile::finish(timer, |p, elapsed| p.expert_products += elapsed);
            if values.len() != batch.len() * d.latent || values.iter().any(|x| !x.is_finite()) {
                return Err("invalid expert products".into());
            }
            return Ok(batch
                .iter()
                .zip(values.chunks_exact(d.latent))
                .map(|(j, v)| (j.slot, v.to_vec()))
                .collect());
        }
        batch.sort_unstable_by_key(|j| (j.local, j.slot));
        // A single-lane decoder owns the cache for this dispatch. Bound
        // each joined group by its retained pairs. If even one pair cannot
        // fit, use the already admitted streamed slot for just that job.
        #[cfg(feature = "parallel")]
        if rows == 1 && pool.packed.len() == 1 && batch.len() > 1 && crate::cpu_pool::active() {
            if let Some(cache) = &w.cache {
                use rayon::prelude::*;
                let keys: Vec<_> = batch
                    .iter()
                    .map(|j| (block, pool.packed[lane][j.local as usize] as usize))
                    .collect();
                let (hits, width) = {
                    let mut cache = cache.lock().map_err(|_| "failed expert cache")?;
                    (
                        cache.batch(&keys, w.ggml)?,
                        w.mapped_pair_bytes().map(|n| cache.wave(n, keys.len())),
                    )
                };
                let compute =
                    |jobs: &[Job], pairs: &[(crate::weights::Weight, crate::weights::Weight)]| {
                        let timer = crate::profile::start();
                        let products: Result<Vec<_>> = jobs
                            .par_iter()
                            .zip(pairs.par_iter())
                            .map(|(job, (up, down))| product(job, up, 0, down, 0))
                            .collect();
                        crate::profile::finish(timer, |p, elapsed| p.expert_products += elapsed);
                        products
                    };
                if let Some(pairs) = hits {
                    return compute(&batch, &pairs);
                }
                if let Some(width) = width.filter(|&n| n > 0) {
                    let mut products = Vec::with_capacity(batch.len());
                    for (jobs, group) in batch.chunks(width).zip(keys.chunks(width)) {
                        let mut views = Vec::with_capacity(group.len());
                        for &(_, expert) in group {
                            let ((up, _), (down, _)) =
                                w.expert_pair(block, expert, Default::default())?;
                            views.push((up.into_owned(), down.into_owned()));
                        }
                        products.extend(compute(jobs, &views)?);
                    }
                    return Ok(products);
                }
            }
        }
        let mut results = Vec::with_capacity(batch.len());
        let groups: Vec<_> = batch.chunk_by(|a, b| a.local == b.local).collect();
        let profile_reader = w.prefetch && crate::profile::start().is_some();
        crate::prefetch::pipeline(
            groups.len(),
            w.prefetch,
            |index, (a, b)| {
                let expert = pool.packed[lane][groups[index][0].local as usize] as usize;
                let read = || w.expert_pair(block, expert, (a, b));
                if profile_reader {
                    let (pair, stats) = crate::profile::measure(read);
                    Ok((pair?, Some(stats)))
                } else {
                    Ok((read()?, None))
                }
            },
            |index, (((up, u), (down, v)), stats)| {
                if let Some(p) = stats {
                    crate::profile::include_reads(p);
                }
                let timer = crate::profile::start();
                for job in groups[index] {
                    results.push(product(job, &up, u, &down, v)?);
                }
                crate::profile::finish(timer, |p, elapsed| p.expert_products += elapsed);
                let recycle = |weight: std::borrow::Cow<'_, crate::weights::Weight>| match weight {
                    std::borrow::Cow::Owned(w) => w.into_buffer(),
                    std::borrow::Cow::Borrowed(_) => Vec::new(),
                };
                Ok((recycle(up), recycle(down)))
            },
        )?;
        Ok(results)
    };
    let mut products = vec![None; weights.len()];
    let mut scatter = |batch: Vec<(usize, Vec<f32>)>| -> Result<()> {
        for (slot, value) in batch {
            if products[slot].replace(value).is_some() {
                return Err("duplicate product".into());
            }
        }
        Ok(())
    };
    if opt.overlap && jobs.len() > 1 {
        thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::new();
            for (lane, batch) in jobs.into_iter().enumerate().filter(|(_, x)| !x.is_empty()) {
                let run = &execute;
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || run(lane, batch))
                        .map_err(|e| e.to_string())?,
                );
            }
            for handle in handles.into_iter().rev() {
                scatter(handle.join().map_err(|_| "CPU expert lane panicked")??)?;
            }
            Ok(())
        })?;
    } else {
        for (lane, batch) in jobs.into_iter().enumerate() {
            scatter(execute(lane, batch)?)?;
        }
    }
    let mut z = vec![0f32; rows * d.latent];
    let norm = w.values("ffn_routed_norm.weight")?;
    for (t, row) in z.chunks_exact_mut(d.latent).enumerate() {
        if w.ggml {
            for j in t * k..(t + 1) * k {
                let value = products[j].as_ref().ok_or("missing product")?;
                for (v, &p) in row.iter_mut().zip(value) {
                    *v += weights[j] * p;
                }
            }
            crate::math::ggml_norm(row, norm, d.rms_eps);
            continue;
        }
        for (e, v) in row.iter_mut().enumerate() {
            let mut sum = 0.;
            for j in t * k..(t + 1) * k {
                let value = products[j].as_ref().ok_or("missing product")?;
                sum += f64::from(weights[j]) * f64::from(value[e]);
            }
            *v = sum as f32;
        }
        rms_norm(row, norm, f64::from(d.rms_eps));
    }
    let output = w.linear("ffn_latent_up.weight", &z)?;
    let selected = opt.observe.then_some(Selection {
        block,
        position,
        rows,
        k,
        ids,
        weights,
    });
    Ok(Branch { output, selected })
}
