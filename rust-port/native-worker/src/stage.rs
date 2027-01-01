use crate::{
    abi::*,
    device::{check, Card, Device},
    pool::{Exchange, Helper},
};
use moenet_reference::{
    binding::Pci,
    gguf::Gguf,
    load::{self, Limits},
    weights::{DType, Weight},
    Family, Ffn, MixerKind, Result,
};
use serde::Deserialize;
use std::{collections::BTreeSet, ffi::CString, marker::PhantomData, ptr};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub first: usize,
    pub end: usize,
    pub device: Card,
    transfer: Option<String>,
    #[serde(default)]
    pub helpers: Vec<Helper>,
}

impl Stage {
    // The reference ABI exposes only contiguous host residuals.
    #[allow(dead_code)] // also compiled by the block comparison binary
    pub fn validate_incoming(&self, _prev: Option<&Self>) -> Result<()> {
        match self.transfer.as_deref() {
            None | Some("auto" | "staged") => Ok(()),
            _ => Err("reference ABI requires staged residual transfer".into()),
        }
    }
}

pub struct TensorRef<'a> {
    pub raw: Tensor,
    _name: CString,
    _weight: PhantomData<&'a Weight>,
}
impl<'a> TensorRef<'a> {
    fn new(w: &'a Weight, block: i32, name: &str) -> Result<Self> {
        let kind = match w.kind() {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::BF16 => 30,
            DType::Q8_0 => 8,
            DType::MxFp4 => 39,
            _ => return Err("unsupported native tensor format".into()),
        };
        let (k, n, m) = w.shape();
        let name = CString::new(name).map_err(|_| "invalid tensor name")?;
        let raw = Tensor {
            size: size_of::<Tensor>() as u32,
            kind,
            block,
            reserved: 0,
            name: name.as_ptr(),
            k: k as u64,
            n: n as u64,
            m: m as u64,
            data: w.encoded().as_ptr().cast(),
            bytes: w.encoded().len() as u64,
        };
        Ok(Self {
            raw,
            _name: name,
            _weight: PhantomData,
        })
    }
}

pub struct Segment {
    dev: Device,
    handle: Ptr,
    exchange: Box<Exchange>,
    _layers: Vec<Layer>,
    stride: usize,
    capacity: usize,
    rows: usize,
    pos: usize,
    high: usize,
    observer: Option<crate::observe::Observer>,
}
impl Drop for Segment {
    fn drop(&mut self) {
        unsafe { (self.dev.api.destroy)(self.handle) }
    }
}
pub fn preflight(stage: &Stage, family: Family, files: &[Gguf], limits: Limits) -> Result<u64> {
    let e = Exchange::prepare(family, stage.first, stage.end, &stage.helpers)?;
    let mut bytes = load::segment_bytes(family, files, stage.first..stage.end, limits)?;
    let c = family.config();
    for block in stage.first..stage.end {
        for s in c.shapes(family.block(block)?)? {
            let name = format!("blk.{block}.{}", s.name);
            let kind = files
                .iter()
                .find_map(|f| f.tensor_shape(&name).ok())
                .ok_or("missing tensor")?
                .0;
            if s.m == 512 {
                if kind != DType::MxFp4 {
                    return Err("expected MXFP4 checkpoint".into());
                }
                if let Some(map) = e.maps.get(&(block as i32)) {
                    let moved = map.slots.iter().filter(|&&x| x < 0).count();
                    bytes = bytes
                        .checked_sub((s.k / 32 * 17 * s.n * moved) as u64)
                        .ok_or("invalid byte accounting")?;
                }
            } else if !matches!(
                kind,
                DType::F32 | DType::F16 | DType::BF16 | DType::Q8_0 | DType::MxFp4
            ) {
                return Err("unsupported native matrix".into());
            }
        }
    }
    if bytes
        > stage
            .device
            .budget_mib
            .checked_mul(1 << 20)
            .ok_or("budget overflow")?
    {
        return Err("stage exceeds planned memory".into());
    }
    Ok(bytes)
}
impl Segment {
    #[allow(dead_code)] // also compiled by the block comparison binary
    pub fn connect(stages: &mut [Self]) -> Result<()> {
        if stages.windows(2).any(|p| p[0].stride != p[1].stride) {
            return Err("incompatible reference stage widths".into());
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn pipeline(stages: &mut [Self], pos: usize, input: &[f32]) -> Result<Vec<f32>> {
        let (first, tail) = stages.split_first_mut().ok_or("missing reference stage")?;
        let mut x = first.decode(pos, input)?;
        for next in tail {
            x = next.decode(pos, &x)?;
        }
        Ok(x)
    }

    pub fn new(
        stage: &Stage,
        family: Family,
        files: &mut [Gguf],
        limits: Limits,
        multi: bool,
        pci: &mut BTreeSet<Pci>,
    ) -> Result<Self> {
        let dev = Device::open(&stage.device, multi)?;
        if let Some(p) = dev.pci {
            if !pci.insert(p) {
                return Err("duplicate physical device".into());
            }
        }
        let d = family.config();
        let mut exchange = Box::new(Exchange::prepare(
            family,
            stage.first,
            stage.end,
            &stage.helpers,
        )?);
        exchange.open(&d, &stage.helpers, pci)?;
        let mut layers = Vec::new();
        for b in stage.first..stage.end {
            let block = family.block(b)?;
            layers.push(Layer {
                id: b as i32,
                mixer: match block.mixer {
                    MixerKind::Attention => 1,
                    MixerKind::Recurrent => 2,
                },
                ffn: match block.ffn {
                    Ffn::None => 0,
                    Ffn::Dense => 1,
                    Ffn::Routed => 2,
                },
                reserved: 0,
            });
        }
        let desc = Desc {
            size: size_of::<Desc>() as u32,
            parts: 1 | if family == Family::Flash { 1 << 16 } else { 0 },
            layers: layers.as_ptr(),
            count: layers.len() as u32,
            capacity: limits.capacity as u32,
            rows: limits.max_rows as u32,
            rollback: limits.max_rollback as u32,
            dims: [
                d.width,
                d.streams,
                d.heads,
                d.head_dim,
                d.index_heads,
                d.index_dim,
                d.index_top_k,
                d.rnn_heads,
                d.rnn_key,
                d.rnn_value,
                d.rnn_steps,
                d.rnn_conv,
                d.dense_width,
                d.experts,
                d.experts_used,
                d.expert_width,
                d.latent,
            ]
            .map(|v| v as u32),
            params: [
                d.rms_eps,
                d.norm_eps,
                d.expert_scale,
                d.relu_clamp,
                d.decay_min,
            ],
        };
        let mut handle = ptr::null_mut();
        unsafe {
            check(
                (dev.api.create)(dev.handle, &desc, &mut handle),
                "segment creation",
            )?
        }
        if handle.is_null() {
            return Err("null segment".into());
        }
        let mut seg = Self {
            dev,
            handle,
            exchange,
            _layers: layers,
            stride: d.width * d.streams,
            capacity: limits.capacity,
            rows: limits.max_rows,
            pos: 0,
            high: 0,
            observer: None,
        };
        if !seg.exchange.maps.is_empty() {
            let placement = unsafe { Place::bind(&seg.dev.lib)? };
            let calls = seg.exchange.callbacks();
            for (&b, m) in &seg.exchange.maps {
                // v1 copies the table and callbacks, while the boxed context remains live.
                unsafe {
                    check(
                        (placement.place)(handle, b, m.slots.as_ptr(), &calls),
                        "placement",
                    )?
                }
            }
        }
        for b in stage.first..stage.end {
            for s in d.shapes(family.block(b)?)? {
                crate::lifetime::boundary()?;
                let full = format!("blk.{b}.{}", s.name);
                // segment_bytes already checked uniqueness across aligned shards.
                let file = files
                    .iter_mut()
                    .find(|f| f.tensor_bytes(&full).is_ok())
                    .ok_or("missing block tensor")?;
                let weight = file.load_tensor(&full, limits.max_bytes)?;
                let tensor = TensorRef::new(&weight, b as i32, s.name)?;
                if s.m == 512 {
                    seg.exchange.upload(&tensor)?
                }
                // The ABI completes all reads of host bytes before returning.
                unsafe { check((seg.dev.api.upload)(handle, &tensor.raw), "weight upload")? }
            }
        }
        unsafe { check((seg.dev.api.ready)(handle), "segment finish")? }
        seg.audit()?;
        seg.observer = crate::observe::Observer::enable(
            &seg.dev,
            handle,
            seg._layers
                .iter()
                .filter(|l| l.ffn == 2)
                .map(|l| l.id)
                .collect(),
            &stage.device.backend,
        )?;
        Ok(seg)
    }
    pub fn audit(&self) -> Result<()> {
        self.dev.verify_path()?;
        self.dev.usage(self.dev.api.memory, self.handle)?;
        self.exchange.audit()?;
        if let Some(o) = &self.observer {
            o.report()
        }
        eprintln!("helper_jobs,{}", self.exchange.delegated);
        Ok(())
    }
    pub fn reset(&mut self) -> Result<()> {
        unsafe { check((self.dev.api.reset)(self.handle), "reset")? }
        self.pos = 0;
        self.high = 0;
        Ok(())
    }
    pub fn rollback(&mut self, pos: usize) -> Result<()> {
        if pos > self.pos || self.high - pos > 7 {
            return Err("rollback beyond shared window".into());
        }
        unsafe { check((self.dev.api.rollback)(self.handle, pos as u32), "rollback")? }
        self.pos = pos;
        Ok(())
    }
    /// The shared runner hands results back for reuse. Here every result is
    /// a new vector, so there is nothing to keep.
    #[allow(dead_code)] // also compiled by the block comparison binary
    pub fn recycle(&mut self, _out: Vec<f32>) {}
    pub fn decode(&mut self, pos: usize, x: &[f32]) -> Result<Vec<f32>> {
        let rows = x.len() / self.stride;
        if pos != self.pos
            || !x.len().is_multiple_of(self.stride)
            || !(1..=self.rows).contains(&rows)
            || rows > self.capacity - pos
            || !x.iter().all(|v| v.is_finite())
        {
            return Err("invalid segment input".into());
        }
        let mut y = vec![f32::NAN; x.len()];
        // Contiguous rows of the declared stream width, disjoint input and output.
        // This executable discards the entire pipeline on any failure.
        unsafe {
            check(
                (self.dev.api.decode)(
                    self.handle,
                    pos as u32,
                    rows as u32,
                    x.as_ptr(),
                    y.as_mut_ptr(),
                ),
                "decode",
            )?
        }
        if !y.iter().all(|v| v.is_finite()) {
            return Err("invalid segment output".into());
        }
        if let Some(o) = &mut self.observer {
            o.observe(self.handle, pos, rows)?
        }
        self.pos += rows;
        self.high = self.high.max(self.pos);
        Ok(y)
    }
}
