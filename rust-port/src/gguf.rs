//! Bounded, little-endian GGUF v2/v3 reader for native NemoChonk CPU segments.
//! Opening validates the directory, not the model identity or payload hashes.
//! Selected payloads are either copied into vectors or borrowed from an
//! immutable checkpoint whose mapping outlives every selected view.
use crate::rad::{Drafter, Listing, Rad};
use crate::weights::{row_bytes, DType, Weight};
use crate::{Family, Result, Weights};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Take};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

const MAX_HEADER: u64 = 128 * 1024 * 1024;
const MAX_ENTRIES: u64 = 100_000;
const MAX_LIST: u64 = 4096;
const MAX_RETAINED_VALUES: u64 = 1 << 18;

enum Field {
    Numbers(Vec<f64>),
    Text(String),
    Skipped,
}

struct Tensor {
    kind: DType,
    k: usize,
    n: usize,
    m: usize,
    offset: u64,
    bytes: u64,
}

impl Tensor {
    fn load(&self, file: &mut (impl Read + Seek)) -> Result<Weight> {
        self.load_into(file, Vec::new())
    }

    fn load_into(&self, file: &mut (impl Read + Seek), mut data: Vec<u8>) -> Result<Weight> {
        let size = usize::try_from(self.bytes).map_err(|_| "GGUF tensor exceeds address space")?;
        file.seek(SeekFrom::Start(self.offset))
            .map_err(|e| e.to_string())?;
        if data.len() == size {
            // Every matrix within a bank has the same encoded length. Reuse
            // committed pages but never expose an incomplete replacement.
            file.read_exact(&mut data).map_err(|e| e.to_string())?;
        } else {
            data.clear();
            data.try_reserve_exact(size)
                .map_err(|_| "cannot allocate GGUF tensor")?;
            file.take(self.bytes)
                .read_to_end(&mut data)
                .map_err(|e| e.to_string())?;
            if data.len() != size {
                return Err("truncated GGUF payload".into());
            }
        }
        Weight::new(self.kind, self.k, self.n, self.m, data)
    }
}

// Limit the complete header, including skipped tokenizer metadata. Buffering
// avoids one system call per vocabulary entry. No vocabulary data is retained.
struct Header<R>(Take<BufReader<R>>);

impl<R: Read> Header<R> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.0
            .read_exact(&mut bytes)
            .map_err(|_| "truncated or excessive GGUF header")?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }

    fn skip(&mut self, mut bytes: u64) -> Result<()> {
        if bytes > self.0.limit() {
            return Err("invalid GGUF metadata length".into());
        }
        while bytes > 0 {
            let n = self
                .0
                .fill_buf()
                .map_err(|e| e.to_string())?
                .len()
                .min(bytes as usize);
            if n == 0 {
                return Err("truncated GGUF metadata".into());
            }
            self.0.consume(n);
            bytes -= n as u64;
        }
        Ok(())
    }

    fn name(&mut self) -> Result<String> {
        let len = self.u64()?;
        if !(1..=256).contains(&len) {
            return Err("invalid GGUF name length".into());
        }
        let mut buf = vec![0; len as usize];
        self.0
            .read_exact(&mut buf)
            .map_err(|_| "truncated GGUF string")?;
        if buf.contains(&0) {
            return Err("NUL in GGUF name".into());
        }
        String::from_utf8(buf).map_err(|_| "invalid UTF-8 in GGUF key or name".into())
    }

    fn number(&mut self, ty: u32) -> Result<f64> {
        let v = match ty {
            0 => u8::from_le_bytes(self.bytes()?) as f64,
            1 => i8::from_le_bytes(self.bytes()?) as f64,
            2 => u16::from_le_bytes(self.bytes()?) as f64,
            3 => i16::from_le_bytes(self.bytes()?) as f64,
            4 => self.u32()? as f64,
            5 => i32::from_le_bytes(self.bytes()?) as f64,
            6 => f32::from_le_bytes(self.bytes()?) as f64,
            7 => match self.bytes::<1>()?[0] {
                b @ 0..=1 => b as f64,
                _ => return Err("invalid GGUF boolean".into()),
            },
            10 => self.u64()? as f64,
            11 => i64::from_le_bytes(self.bytes()?) as f64,
            12 => f64::from_le_bytes(self.bytes()?),
            _ => return Err("unknown GGUF number type".into()),
        };
        if !v.is_finite() {
            return Err("nonfinite GGUF model parameter".into());
        }
        Ok(v)
    }

    fn field(&mut self, key: &str, remaining: &mut u64) -> Result<Field> {
        let ty = self.u32()?;
        let identity = matches!(key, "general.architecture" | "nemochonk.router_bias_space");
        if identity && ty != 8 || key == "general.alignment" && ty != 4 {
            return Err(format!("invalid GGUF type for {key}"));
        }
        if identity {
            return Ok(Field::Text(self.name()?));
        }
        let (item, count) = if ty == 9 {
            (self.u32()?, self.u64()?)
        } else {
            (ty, 1)
        };
        if item == 8 {
            if count > self.0.limit() / 8 {
                return Err("oversized GGUF string array".into());
            }
            for _ in 0..count {
                let len = self.u64()?;
                self.skip(len)?;
            }
            return Ok(Field::Skipped);
        }
        let width = match item {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            _ => return Err("unsupported GGUF metadata type".into()),
        };
        if !(key.starts_with("nemochonk.")
            || key.starts_with("split.")
            || key == "general.alignment")
        {
            self.skip(count.checked_mul(width).ok_or("GGUF array size overflow")?)?;
            return Ok(Field::Skipped);
        }
        if count == 0 || count > MAX_LIST || count > *remaining {
            return Err(format!("invalid GGUF model parameter count for {key}"));
        }
        *remaining -= count;
        let values = (0..count)
            .map(|_| self.number(item))
            .collect::<Result<Vec<_>>>()?;
        Ok(Field::Numbers(values))
    }

    fn tensor(&mut self) -> Result<Tensor> {
        let rank = self.u32()?;
        if !(1..=4).contains(&rank) {
            return Err("invalid GGUF tensor rank".into());
        }
        let mut shape = [1usize; 4];
        for (i, dim) in shape.iter_mut().enumerate().take(rank as usize) {
            let value = self.u64()?;
            let max = [1 << 24, 1 << 24, 1 << 16, 1][i];
            if !(1..=max).contains(&value) {
                return Err("invalid GGUF tensor dimensions".into());
            }
            *dim = value as usize;
        }
        let [k, n, m, _] = shape;
        let kind = match self.u32()? {
            0 => DType::F32,
            1 => DType::F16,
            8 => DType::Q8_0,
            12 => DType::Q4K,
            13 => DType::Q5K,
            14 => DType::Q6K,
            16 => DType::IQ2XXS,
            17 => DType::IQ2XS,
            19 => DType::IQ1S,
            22 => DType::IQ2S,
            23 => DType::IQ4XS,
            30 => DType::BF16,
            39 => DType::MxFp4,
            ty => return Err(format!("unsupported native GGUF tensor type {ty}")),
        };
        let bytes = (row_bytes(kind, k)? as u64)
            .checked_mul(n as u64)
            .and_then(|b| b.checked_mul(m as u64))
            .ok_or("GGUF tensor size overflow")?;
        Ok(Tensor {
            kind,
            k,
            n,
            m,
            offset: self.u64()?,
            bytes,
        })
    }
}

/// From this size on `load_large` reads on several threads.
#[cfg(unix)]
const LARGE: u64 = 32 << 20;

/// Directory and open source for one GGUF. A shard may contain a partial block.
pub struct Gguf<R = File> {
    // Directory-only estimates discard the source before returning. Even an
    // accidental load of a tensor present in the prefix cannot succeed.
    file: Option<R>,
    #[cfg(feature = "mapped")]
    mapping: Option<Arc<moenet_checkpoint_map::Mapping>>,
    fields: BTreeMap<String, Field>,
    tensors: BTreeMap<String, Tensor>,
    blocks: BTreeSet<usize>,
    rad: Option<Box<RadSource>>,
}

/// A RAD file behind the directory of a GGUF. Blocks are converted whole, so
/// the tensors of the last one wait here until they are asked for.
struct RadSource {
    rad: Rad,
    family: Family,
    /// Holds the MTP drafter's block instead of the trunk.
    mtp: bool,
    block: Option<(usize, Weights)>,
}

impl RadSource {
    fn whole(&mut self, id: usize) -> Result<Weights> {
        if self.mtp {
            return self.rad.load_mtp(self.family);
        }
        self.rad.load_block(self.family, id, u64::MAX)
    }

    fn load(&mut self, name: &str) -> Result<Weight> {
        let Some((id, short)) = name
            .strip_prefix("blk.")
            .and_then(|s| s.split_once('.'))
            .and_then(|(id, short)| Some((id.parse::<usize>().ok()?, short)))
        else {
            return self.rad.global(self.family, name);
        };
        if let Some((held, weights)) = &mut self.block {
            if *held == id {
                if let Some(w) = weights.map.remove(short) {
                    return Ok(w);
                }
            }
        }
        // Free the previous block before reading the next one.
        self.block = None;
        let mut weights = self.whole(id)?;
        let w = weights
            .map
            .remove(short)
            .ok_or_else(|| format!("missing RAD tensor {name}"))?;
        self.block = Some((id, weights));
        Ok(w)
    }
}

/// Raw GGUF v3 directory ranges for offline, byte-preserving repacking.
/// All ranges index the exact prefix supplied to `repack_layout`. Tensor
/// entries are in file order, with contiguous, 32-byte aligned payloads.
#[derive(Default)]
pub struct RepackLayout {
    pub header_bytes: usize,
    pub fields: Vec<(String, Range<usize>)>,
    /// Tensor name, raw GGUF entry (including offset), padded payload size.
    pub tensors: Vec<(String, Range<usize>, u64)>,
}

impl Gguf {
    /// Validate the layout only. The repacker must authenticate either the
    /// exact bytes consumed or the resulting layers against independent pins.
    pub fn repack_layout(prefix: &[u8], full: u64) -> Result<RepackLayout> {
        let mut layout = RepackLayout::default();
        Gguf::index_with_layout(
            std::io::Cursor::new(prefix),
            Some((prefix.len() as u64, full)),
            Some(&mut layout),
        )?;
        Ok(layout)
    }

    /// Map a trusted immutable local checkpoint. Directory-only headers
    /// never enter this path. Failure to protect the file is a hard error.
    #[cfg(feature = "mapped")]
    pub fn open_mapped(path: &Path) -> Result<Self> {
        let (file, map) = moenet_checkpoint_map::Mapping::open(path).map_err(|e| e.to_string())?;
        let len = map.bytes().len() as u64;
        crate::resident::view(0, len, len).ok_or("invalid mapping size")?;
        let index = Gguf::parse(std::io::Cursor::new(map.bytes()))?;
        Ok(Self {
            file: Some(file),
            fields: index.fields,
            tensors: index.tensors,
            blocks: index.blocks,
            mapping: Some(Arc::new(map)),
            rad: None,
        })
    }
    /// Discard resident pages without re-opening the checkpoint by name.
    /// Call only once all live tensor views of this shard have been dropped.
    #[cfg(all(feature = "mapped", windows, target_pointer_width = "64"))]
    pub fn renew_mapping(&mut self) -> Result<()> {
        let map = self.mapping.as_mut().ok_or("expected mapped checkpoint")?;
        Arc::get_mut(map)
            .ok_or("checkpoint still has live tensor views")?
            .renew()
            .map_err(|e| e.to_string())
    }

    pub fn open(path: &Path) -> Result<Self> {
        Self::read(File::open(path).map_err(|e| e.to_string())?)
    }

    /// Every size and offset is checked against the file, so its digest may
    /// still be unknown.
    pub fn read(file: File) -> Result<Self> {
        Self::parse(file)
    }

    /// Present a RAD file as the single checkpoint of its model.
    pub fn from_rad(rad: Rad, family: Family) -> Result<Self> {
        let listing = rad.listing(family)?;
        Self::over_rad(rad, family, listing, false)
    }

    /// The MTP drafter in the same RAD file, like a GGUF of its own.
    pub fn mtp(&self) -> Result<Self> {
        let source = self.rad.as_ref().ok_or("the drafter needs a RAD file")?;
        let listing = source.rad.mtp_listing(source.family)?;
        Self::over_rad(source.rad.share()?, source.family, listing, true)
    }

    fn container(&mut self) -> Result<&mut Rad> {
        let r = self.rad.as_mut().ok_or("the drafter needs a RAD file")?;
        Ok(&mut r.rad)
    }

    /// Whether this is a target that brings its own drafters.
    pub fn has_drafters(&self) -> bool {
        self.rad.as_ref().is_some_and(|r| !r.mtp)
    }

    /// Whether this is the MTP drafter from a target's file.
    pub fn has_mtp(&self) -> bool {
        self.rad.as_ref().is_some_and(|r| r.mtp)
    }

    /// The 2-bit matrix of the MTP drafter in the same file.
    pub fn draft_head(&mut self, n: usize, k: usize) -> Result<Weight> {
        self.container()?.draft_head(n, k)
    }

    /// The DFlash2 drafter in the same file, in the file's own names.
    pub fn dflash_listing(&self) -> Result<Drafter> {
        let r = self.rad.as_ref().ok_or("the drafter needs a RAD file")?;
        r.rad.dflash_listing()
    }

    pub fn dflash(&mut self, name: &str) -> Result<Weight> {
        self.container()?.dflash(name)
    }

    fn over_rad(rad: Rad, family: Family, listing: Listing, mtp: bool) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        for (name, (kind, [k, n, m])) in listing {
            let bytes = (row_bytes(kind, k)? as u64)
                .checked_mul(n as u64)
                .and_then(|b| b.checked_mul(m as u64))
                .ok_or("RAD tensor size overflow")?;
            let tensor = Tensor {
                kind,
                k,
                n,
                m,
                offset: 0,
                bytes,
            };
            tensors.insert(name, tensor);
        }
        Ok(Self {
            file: None,
            #[cfg(feature = "mapped")]
            mapping: None,
            fields: BTreeMap::new(),
            tensors,
            blocks: if mtp {
                BTreeSet::from([family.blocks()])
            } else {
                (0..family.blocks()).collect()
            },
            rad: Some(Box::new(RadSource {
                rad,
                family,
                mtp,
                block: None,
            })),
        })
    }

    pub(crate) fn header_image(path: &Path, header_bytes: u64, full_bytes: u64) -> Result<Self> {
        Self::index(
            File::open(path).map_err(|e| e.to_string())?,
            Some((header_bytes, full_bytes)),
        )
    }

    fn source(&self) -> Result<&File> {
        self.file
            .as_ref()
            .ok_or_else(|| "GGUF header has no payload source".into())
    }

    pub(crate) fn share(&self) -> Result<Arc<Mutex<File>>> {
        Ok(Arc::new(Mutex::new(
            self.source()?.try_clone().map_err(|e| e.to_string())?,
        )))
    }
    /// `load_tensor`, with several threads for a large one.
    pub fn load_large(&mut self, name: &str, limit_bytes: u64) -> Result<Weight> {
        #[cfg(feature = "mapped")]
        if self.mapping.is_some() {
            return self.load_tensor(name, limit_bytes);
        }
        #[cfg(unix)]
        if self.rad.is_none() {
            let t = self.tensor(name)?;
            if (LARGE..=limit_bytes).contains(&t.bytes) {
                let size =
                    usize::try_from(t.bytes).map_err(|_| "GGUF tensor exceeds address space")?;
                let mut data = Vec::new();
                data.try_reserve_exact(size)
                    .map_err(|_| "cannot allocate GGUF tensor")?;
                data.resize(size, 0);
                crate::readers::whole(self.source()?, t.offset, &mut data)?;
                return Weight::new(t.kind, t.k, t.n, t.m, data);
            }
        }
        self.load_tensor(name, limit_bytes)
    }
    /// Keep a checked tensor view alive after the GPU loader drops its GGUF
    /// directory. No path is re-opened and no whole expert bank is copied.
    #[cfg(feature = "device-rows")]
    pub fn device_bank(&self, name: &str) -> Result<DeviceBank> {
        Ok(DeviceBank(self.bank(name, &self.share()?)?))
    }
    pub(crate) fn bank(&self, name: &str, source: &Arc<Mutex<File>>) -> Result<Bank> {
        let t = self.tensor(name)?;
        let len = self.source()?.metadata().map_err(|e| e.to_string())?.len();
        Ok(Bank {
            #[cfg(feature = "mapped")]
            mapping: self.mapping.clone(),
            source: Arc::clone(source),
            offset: t.offset,
            shape: (t.k, t.n, t.m),
            stride: t.bytes / t.m as u64,
            kind: t.kind,
            len,
        })
    }
}

#[cfg(feature = "device-rows")]
pub struct DeviceBank(Bank);

#[cfg(feature = "device-rows")]
impl DeviceBank {
    /// Give a wave of GPU uploads its own view of the complete encoded
    /// bank. Demand reads and hints use the same rebased extent. Dropping
    /// this bank unmaps only the temporary view, after all borrows end.
    #[cfg(all(feature = "mapped", windows, target_pointer_width = "64"))]
    pub fn window(&self) -> Result<Self> {
        self.try_window()?
            .ok_or_else(|| "expected mapped expert bank".into())
    }

    /// An unavailable mapping is optional. Extent and arithmetic errors must
    /// propagate even when the caller can read from the original bank.
    #[cfg(all(feature = "mapped", windows, target_pointer_width = "64"))]
    pub fn try_window(&self) -> Result<Option<Self>> {
        let bank = &self.0;
        let Some(owner) = bank.mapping.as_ref() else {
            return Ok(None);
        };
        let (start, stride) = bank.span(0)?;
        let bytes = stride
            .checked_mul(bank.shape.2 as u64)
            .ok_or("oversized expert bank")?;
        let (lo, hi) = crate::resident::view(start, bytes, owner.bytes().len() as u64)
            .ok_or("invalid mapped expert bank")?;
        let Ok(view) = owner.window(lo..hi) else {
            return Ok(None);
        };
        Ok(Some(Self(Bank {
            mapping: Some(Arc::new(view)),
            source: Arc::clone(&bank.source),
            offset: 0,
            len: bytes,
            shape: bank.shape,
            stride,
            kind: bank.kind,
        })))
    }

    /// Advise the OS about upcoming encoded matrices without acquiring a
    /// file cursor or copying bytes. Only the eventual demand read can
    /// validate the transfer. Invalid or unmapped ranges receive no hint.
    #[cfg(feature = "mapped")]
    pub fn hint_encoded(&self, budget: u64, ids: impl IntoIterator<Item = usize>) {
        crate::paging::hint(
            budget,
            ids.into_iter().filter_map(|id| self.0.mapped_data(id)),
        );
    }

    /// One encoded matrix in GGUF order. Unix uses positioned reads because
    /// cloned descriptors share a cursor, including with other layer banks.
    /// Several encoded matrices at once into `out`, on more than one thread.
    /// False if this bank has no such way, and `encoded` has to serve.
    pub fn encoded_many(&self, ids: &[usize], out: &mut [Vec<u8>]) -> Result<bool> {
        #[cfg(feature = "mapped")]
        if self.0.mapping.is_some() {
            return Ok(false);
        }
        #[cfg(unix)]
        {
            if out.len() < ids.len() {
                return Err("too few buffers for expert matrices".into());
            }
            let source = self.0.source.lock().map_err(|_| "failed expert bank")?;
            let file = source.try_clone().map_err(|e| e.to_string())?;
            drop(source);
            let mut jobs = Vec::with_capacity(ids.len());
            for (&id, data) in ids.iter().zip(out) {
                let (offset, bytes) = self.0.span(id)?;
                let len = usize::try_from(bytes).map_err(|_| "oversized expert matrix")?;
                let more = len.saturating_sub(data.len());
                data.try_reserve_exact(more)
                    .map_err(|_| "cannot allocate expert matrix")?;
                data.resize(len, 0);
                jobs.push((offset, &mut data[..]));
            }
            crate::readers::fill(&file, jobs)?;
            Ok(true)
        }
        #[cfg(not(unix))]
        {
            let _ = (ids, out);
            Ok(false)
        }
    }

    pub fn encoded<'a>(&'a self, id: usize, scratch: &'a mut Vec<u8>) -> Result<&'a [u8]> {
        #[cfg(feature = "mapped")]
        if let Some(bytes) = self.0.mapped_data(id) {
            return Ok(bytes);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let (offset, bytes) = self.0.span(id)?;
            let len = usize::try_from(bytes).map_err(|_| "oversized expert matrix")?;
            scratch.clear();
            scratch
                .try_reserve_exact(len)
                .map_err(|_| "cannot allocate expert matrix")?;
            scratch.resize(len, 0);
            self.0
                .source
                .lock()
                .map_err(|_| "failed expert bank")?
                .read_exact_at(scratch, offset)
                .map_err(|e| e.to_string())?;
            Ok(scratch)
        }
        #[cfg(not(unix))]
        {
            let _ = (scratch, self.0.span(id)?);
            Err("device paging requires a guarded checkpoint mapping".into())
        }
    }
}

/// Immutable expert bank. One file lock protects the seek/read pair across
/// all cloned handles. Loader ownership ends before the first dispatch.
#[derive(Debug, Clone)]
pub(crate) struct Bank {
    #[cfg(feature = "mapped")]
    mapping: Option<Arc<moenet_checkpoint_map::Mapping>>,
    source: Arc<Mutex<File>>,
    offset: u64,
    pub shape: (usize, usize, usize),
    stride: u64,
    kind: DType,
    len: u64,
}
impl Bank {
    #[cfg(any(feature = "parallel", feature = "mapped"))]
    pub(crate) fn mapped(&self) -> bool {
        #[cfg(feature = "mapped")]
        return self.mapping.is_some();
        #[cfg(not(feature = "mapped"))]
        false
    }
    pub(crate) fn matrix_bytes(&self) -> u64 {
        self.stride
    }

    #[cfg(feature = "mapped")]
    pub(crate) fn mapped_data(&self, id: usize) -> Option<&[u8]> {
        let data = self.mapping.as_ref()?.bytes();
        let (offset, len) = self.span(id).ok()?;
        let (lo, hi) = crate::resident::view(offset, len, data.len() as u64)?;
        data.get(lo..hi)
    }

    fn span(&self, id: usize) -> Result<(u64, u64)> {
        let (_, _, m) = self.shape;
        crate::quant::matrix_span(
            self.offset,
            self.stride,
            u32::try_from(m).map_err(|_| "bank too large")?,
            u32::try_from(id).map_err(|_| "invalid expert")?,
            self.len,
        )
        .ok_or_else(|| "expert outside source".into())
    }

    pub fn matrix(&self, id: usize, buffer: Vec<u8>) -> Result<Weight> {
        let (k, n, _) = self.shape;
        let (offset, bytes) = self.span(id)?;
        #[cfg(feature = "mapped")]
        if let Some(mapping) = &self.mapping {
            let w = Weight::mapped(self.kind, (k, n, 1), mapping, offset, bytes)?;
            crate::profile::view(bytes);
            return Ok(w);
        }
        let timer = crate::profile::start();
        let mut f = self.source.lock().map_err(|_| "failed expert bank")?;
        let weight = Tensor {
            kind: self.kind,
            k,
            n,
            m: 1,
            offset,
            bytes,
        }
        .load_into(&mut *f, buffer)?;
        crate::profile::finish(timer, |p, elapsed| {
            p.expert_reads += elapsed;
            p.bytes_read += bytes;
            p.matrices += 1;
        });
        Ok(weight)
    }
}

impl<R: Read + Seek> Gguf<R> {
    pub(crate) fn parse(file: R) -> Result<Self> {
        Self::index(file, None)
    }

    fn index(file: R, image: Option<(u64, u64)>) -> Result<Self> {
        Self::index_with_layout(file, image, None)
    }

    fn index_with_layout(
        mut file: R,
        image: Option<(u64, u64)>,
        mut layout: Option<&mut RepackLayout>,
    ) -> Result<Self> {
        let actual = file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
        file.rewind().map_err(|e| e.to_string())?;
        let (limit, size) = match image {
            Some((header, full)) if header <= MAX_HEADER && header <= actual && actual <= full => {
                (header, full)
            }
            Some(_) => return Err("wrong GGUF header image length".into()),
            None => (actual.min(MAX_HEADER), actual),
        };
        // Cap the underlying reader as well, so buffering cannot read a
        // single byte beyond the designated header on a partial image.
        let mut header = Header(BufReader::new((&mut file).take(limit)).take(limit));
        let magic = header.bytes::<4>()?;
        let version = header.u32()?;
        if magic != *b"GGUF" || !matches!(version, 2 | 3) || image.is_some() && version != 3 {
            return Err("expected little-endian GGUF v2 or v3".into());
        }
        let count = header.u64()?;
        let keys = header.u64()?;
        if count == 0 || count > MAX_ENTRIES || keys > MAX_ENTRIES {
            return Err("invalid GGUF directory counts".into());
        }
        let mut fields = BTreeMap::new();
        let mut remaining = MAX_RETAINED_VALUES;
        for _ in 0..keys {
            let start = limit - header.0.limit();
            let key = header.name()?;
            let field = header.field(&key, &mut remaining)?;
            if let Some(raw) = layout.as_deref_mut() {
                raw.fields.push((
                    key.clone(),
                    start as usize..(limit - header.0.limit()) as usize,
                ));
            }
            if fields.insert(key, field).is_some() {
                return Err("duplicate GGUF metadata key".into());
            }
        }
        if fields.contains_key("prism.hadamard.version") {
            return Err("rotated GGUF tensors are unsupported".into());
        }
        let align = match fields.get("general.alignment") {
            Some(Field::Numbers(v)) => v[0] as u64,
            _ => 32,
        };
        if !align.is_power_of_two() || align > 1 << 20 {
            return Err("invalid GGUF alignment".into());
        }
        let mut tensors = BTreeMap::new();
        let mut blocks = BTreeSet::new();
        let mut payload = 0;
        for _ in 0..count {
            let start = limit - header.0.limit();
            let name = header.name()?;
            if let Some(rest) = name.strip_prefix("blk.") {
                let (id, short) = rest
                    .split_once('.')
                    .ok_or("invalid GGUF block tensor name")?;
                let block = id.parse::<usize>().map_err(|_| "invalid GGUF block ID")?;
                if short.is_empty() || id != block.to_string() {
                    return Err("noncanonical GGUF tensor name".into());
                }
                blocks.insert(block);
            }
            let tensor = header.tensor()?;
            if let Some(raw) = layout.as_deref_mut() {
                if tensor.offset != payload {
                    return Err("noncontiguous or out-of-order GGUF tensor".into());
                }
                let span = tensor
                    .bytes
                    .checked_next_multiple_of(align)
                    .ok_or("tensor alignment overflow")?;
                payload = payload.checked_add(span).ok_or("payload overflow")?;
                raw.tensors.push((
                    name.clone(),
                    start as usize..(limit - header.0.limit()) as usize,
                    span,
                ));
            }
            if tensors.insert(name, tensor).is_some() {
                return Err("duplicate GGUF tensor".into());
            }
        }
        let start = (limit - header.0.limit()).next_multiple_of(align);
        if let Some(raw) = layout {
            if start > limit || align != 32 {
                return Err("truncated directory or unsupported repack alignment".into());
            }
            raw.header_bytes = start as usize;
        } else if image.is_some() && (start != limit || align != 32) {
            return Err("wrong Flash directory extent or alignment".into());
        }
        let mut spans = Vec::with_capacity(tensors.len());
        for t in tensors.values_mut() {
            if t.offset % align != 0 {
                return Err("misaligned GGUF tensor".into());
            }
            t.offset = start
                .checked_add(t.offset)
                .ok_or("GGUF tensor offset overflow")?;
            let end = t
                .offset
                .checked_add(t.bytes)
                .ok_or("GGUF tensor end overflow")?;
            if end > size {
                return Err("GGUF tensor exceeds file".into());
            }
            spans.push((t.offset, end));
        }
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err("overlapping GGUF tensors".into());
        }
        if image.is_some() {
            let mut next = start;
            for (offset, end) in spans {
                if offset != next {
                    return Err("noncontiguous Flash tensor layout".into());
                }
                next = end
                    .checked_next_multiple_of(align)
                    .ok_or("GGUF alignment overflow")?;
            }
            if next != size {
                return Err("wrong declared Flash shard extent".into());
            }
        }
        Ok(Self {
            file: image.is_none().then_some(file),
            #[cfg(feature = "mapped")]
            mapping: None,
            fields,
            tensors,
            blocks,
            rad: None,
        })
    }

    fn field(&self, key: &str) -> Option<&Field> {
        if key.starts_with("nemochonk.") || key.starts_with("general.") || key.starts_with("split.")
        {
            self.fields.get(key)
        } else {
            self.fields.get(&format!("nemochonk.{key}"))
        }
    }

    /// The family whose geometry a RAD file was checked against on opening.
    pub(crate) fn rad_family(&self) -> Option<Family> {
        self.rad.as_ref().map(|r| r.family)
    }

    pub fn text(&self, key: &str) -> Result<&str> {
        match self.field(key) {
            Some(Field::Text(s)) => Ok(s),
            _ => Err(format!("missing GGUF identity field {key}")),
        }
    }

    pub fn has(&self, key: &str) -> bool {
        matches!(self.field(key), Some(Field::Numbers(_)))
    }

    pub(crate) fn has_field(&self, key: &str) -> bool {
        self.field(key).is_some()
    }

    pub(crate) fn numbers(&self, key: &str) -> Result<&[f64]> {
        match self.field(key) {
            Some(Field::Numbers(v)) => Ok(v),
            _ => Err(format!("missing GGUF number {key}")),
        }
    }

    pub fn value(&self, key: &str, index: usize) -> Result<f64> {
        let v = self.numbers(key)?;
        v.get(if v.len() == 1 { 0 } else { index })
            .copied()
            .ok_or_else(|| format!("short GGUF list {key}"))
    }

    pub(crate) fn tensor_names(&self) -> impl ExactSizeIterator<Item = &str> + '_ {
        self.tensors.keys().map(String::as_str)
    }

    pub(crate) fn continuation(&self) -> bool {
        self.fields.keys().all(|key| key.starts_with("split."))
    }

    pub fn blocks(&self) -> impl Iterator<Item = usize> + '_ {
        self.blocks.iter().copied()
    }

    fn tensor(&self, name: &str) -> Result<&Tensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor {name}"))
    }

    pub fn tensor_shape(&self, name: &str) -> Result<(DType, usize, usize, usize)> {
        let t = self.tensor(name)?;
        Ok((t.kind, t.k, t.n, t.m))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<u64> {
        Ok(self.tensor(name)?.bytes)
    }

    pub fn load_tensor(&mut self, name: &str, limit_bytes: u64) -> Result<Weight> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing GGUF tensor {name}"))?;
        if t.bytes > limit_bytes {
            return Err("GGUF tensor exceeds weight budget".into());
        }
        if let Some(rad) = &mut self.rad {
            let w = rad.load(name)?;
            // Device and host budgets rest on the directory.
            if (w.kind(), w.shape()) != (t.kind, (t.k, t.n, t.m)) {
                return Err(format!("RAD directory differs from tensor {name}"));
            }
            return Ok(w);
        }
        #[cfg(feature = "mapped")]
        if let Some(owner) = &self.mapping {
            return Weight::mapped(t.kind, (t.k, t.n, t.m), owner, t.offset, t.bytes);
        }
        t.load(
            self.file
                .as_mut()
                .ok_or("GGUF header has no payload source")?,
        )
    }

    /// Size excludes file padding, all other blocks and any decoded scratch.
    pub fn block_bytes(&self, block: usize) -> Result<u64> {
        if !self.blocks.contains(&block) {
            return Err(format!("missing GGUF block {block}"));
        }
        let prefix = format!("blk.{block}.");
        // The validated, non-overlapping file spans already bound the sum.
        Ok(self
            .tensors
            .iter()
            .filter(|(s, _)| s.starts_with(&prefix))
            .map(|(_, t)| t.bytes)
            .sum())
    }

    pub fn load_block(&mut self, block: usize, limit_bytes: u64) -> Result<Weights> {
        if self.block_bytes(block)? > limit_bytes {
            return Err("GGUF block exceeds weight budget".into());
        }
        if let Some(r) = &mut self.rad {
            return r.whole(block);
        }
        let prefix = format!("blk.{block}.");
        let mut selected: Vec<_> = self
            .tensors
            .iter()
            .filter_map(|(s, t)| s.strip_prefix(&prefix).map(|short| (short, t)))
            .collect();
        selected.sort_unstable_by_key(|(_, t)| t.offset);
        let file = self
            .file
            .as_mut()
            .ok_or("GGUF header has no payload source")?;
        let mut weights = Weights::new();
        for (short, t) in selected {
            #[cfg(feature = "mapped")]
            if let Some(owner) = &self.mapping {
                weights.insert(
                    short,
                    Weight::mapped(t.kind, (t.k, t.n, t.m), owner, t.offset, t.bytes)?,
                )?;
                continue;
            }
            weights.insert(short, t.load(file)?)?;
        }
        Ok(weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn string(file: &mut Vec<u8>, s: &str) {
        file.extend((s.len() as u64).to_le_bytes());
        file.extend(s.as_bytes());
    }

    fn prefix(nt: u64, nk: u64) -> Vec<u8> {
        let mut h = b"GGUF".to_vec();
        h.extend(3u32.to_le_bytes());
        h.extend(nt.to_le_bytes());
        h.extend(nk.to_le_bytes());
        h
    }

    fn tensor(file: &mut Vec<u8>, name: &str, shape: &[u64], ty: u32, offset: u64) {
        string(file, name);
        file.extend((shape.len() as u32).to_le_bytes());
        for dim in shape {
            file.extend(dim.to_le_bytes());
        }
        file.extend(ty.to_le_bytes());
        file.extend(offset.to_le_bytes());
    }

    fn parse(bytes: Vec<u8>) -> Result<Gguf<Cursor<Vec<u8>>>> {
        Gguf::parse(Cursor::new(bytes))
    }

    #[cfg(all(
        feature = "device-rows",
        feature = "mapped",
        windows,
        target_pointer_width = "64"
    ))]
    #[test]
    fn independent_expert_window_is_bounded_and_holds_the_original_lease() {
        use std::{fs, io::Write};
        let mut contents = prefix(1, 0);
        tensor(&mut contents, "blk.0.weights", &[8192, 1, 2], 0, 0);
        // A non-page-aligned bank spanning the Windows 64 KiB boundary.
        let start = contents.len().next_multiple_of(32);
        contents.resize(start, 0);
        contents.extend((0..65536u32).map(|i| (i ^ (i >> 9)) as u8));
        let root = std::env::var_os("MOENET_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = root.join(format!(
            "moenet-window-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut writer = File::create_new(&path).unwrap();
        writer.write_all(&contents).unwrap();
        drop(writer);
        let plain = Gguf::open(&path).unwrap();
        assert!(plain
            .device_bank("blk.0.weights")
            .unwrap()
            .window()
            .is_err());
        drop(plain);
        let gguf = Gguf::open_mapped(&path).unwrap();
        let bank = gguf.device_bank("blk.0.weights").unwrap();
        let child = bank.window().unwrap();
        let mut scratch = Vec::new();
        let original = bank.encoded(0, &mut scratch).unwrap().as_ptr();
        assert_ne!(original, child.encoded(0, &mut scratch).unwrap().as_ptr());
        let mapping = child.0.mapping.as_ref().unwrap();
        assert_eq!(mapping.bytes(), &contents[start..]);
        assert!(mapping.window(0..0).is_err());
        assert!(mapping.window(1..usize::MAX).is_err());
        assert!(mapping.window(65536..65537).is_err());
        let mut tail = mapping.window(65530..65536).unwrap();
        tail.renew().unwrap();
        assert_eq!(tail.bytes(), &contents[start + 65530..]);
        let next = child.window().unwrap();
        drop((gguf, bank, child));
        next.hint_encoded(1 << 20, [1, 2, usize::MAX]);
        assert_eq!(
            next.encoded(0, &mut scratch).unwrap(),
            &contents[start..start + 32768]
        );
        assert_eq!(
            next.encoded(1, &mut scratch).unwrap(),
            &contents[start + 32768..]
        );
        assert!(next.encoded(2, &mut scratch).is_err());
        assert!(next.encoded(usize::MAX, &mut scratch).is_err());
        assert!(scratch.is_empty());
        drop(next);
        // Only the nested mapping still holds the read lease.
        assert!(File::options().write(true).open(&path).is_err());
        drop(tail);
        drop(File::options().write(true).open(&path).unwrap());
        fs::remove_file(path).unwrap();
    }

    #[cfg(all(feature = "mapped", windows, target_pointer_width = "64"))]
    #[test]
    fn mapping_protects_clones_and_rejects_writers_and_truncation() {
        use std::{fs, io::Write};
        let mut contents = prefix(2, 0);
        tensor(&mut contents, "blk.0.weights", &[2, 1, 2], 0, 0);
        tensor(&mut contents, "output.weight", &[2, 1], 0, 32);
        let start = contents.len().next_multiple_of(32);
        contents.resize(start + 40, 0);
        for (offset, value) in [(0, 1f32), (4, -2.), (8, 3.), (12, 4.), (32, 5.), (36, 6.)] {
            contents[start + offset..start + offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let root = std::env::var_os("MOENET_TEST_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        let path = root.join(format!(
            "moenet-mapped-{}-{}.gguf",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut writer = File::create_new(&path).unwrap();
        writer.write_all(&contents).unwrap();
        writer.flush().unwrap();
        assert!(Gguf::open_mapped(&path).is_err());
        drop(writer);
        let mut copied = Gguf::open(&path).unwrap();
        let mut mapped = Gguf::open_mapped(&path).unwrap();
        assert!(mapped.load_tensor("output.weight", 7).is_err());
        assert!(copied.renew_mapping().is_err());
        let before = mapped.load_tensor("output.weight", 8).unwrap();
        assert!(mapped.renew_mapping().is_err());
        let expected = before.floats().unwrap();
        drop(before);
        mapped.renew_mapping().unwrap();
        assert!(File::options().write(true).open(&path).is_err());
        let head = mapped.load_tensor("output.weight", 8).unwrap();
        assert_eq!(head.floats().unwrap(), expected);
        assert_eq!(
            head.floats().unwrap(),
            copied
                .load_tensor("output.weight", 8)
                .unwrap()
                .floats()
                .unwrap()
        );
        let bank = mapped
            .bank("blk.0.weights", &mapped.share().unwrap())
            .unwrap();
        let full = mapped.load_block(0, 16).unwrap();
        assert!(bank.matrix(2, vec![]).is_err());
        assert!(bank.mapped_data(2).is_none());
        assert_eq!(bank.mapped_data(0), Some(&contents[start..start + 8]));
        assert_eq!(bank.mapped_data(1), Some(&contents[start + 8..start + 16]));
        #[cfg(feature = "device-rows")]
        {
            let device = mapped.device_bank("blk.0.weights").unwrap();
            let mut scratch = Vec::new();
            device.hint_encoded(0, [0]);
            device.hint_encoded(1 << 20, [1, 2, usize::MAX]);
            assert_eq!(
                device.encoded(1, &mut scratch).unwrap(),
                &contents[start + 8..start + 16]
            );
            assert!(device.encoded(2, &mut scratch).is_err());
            assert!(scratch.is_empty());
        }
        let mut w = Weights::new();
        w.banks.insert("ffn_up_exps.weight".into(), bank.clone());
        w.banks.insert("ffn_down_exps.weight".into(), bank.clone());
        w.paging = Some(Arc::new(crate::paging::Experts::new(1 << 20, 2)));
        let (_, first) = crate::profile::measure(|| w.hint_experts([1, 1].into_iter()));
        let (_, again) = crate::profile::measure(|| w.hint_experts([1].into_iter()));
        // The OS can decline a hint, or the memory guard can suppress it.
        assert!(matches!(first.page_ranges, 0 | 2));
        assert!(first.page_charged <= 1 << 20);
        assert_eq!(again.page_ranges, 0);
        assert!(w.paging.as_ref().unwrap().first(0));
        drop(w);
        let (last, p) = crate::profile::measure(|| bank.matrix(1, vec![]).unwrap());
        assert_eq!(
            (p.mapped_matrices, p.mapped_bytes, p.matrices, p.bytes_read),
            (1, 8, 0, 0)
        );
        assert_eq!(
            last.row(0, 0).unwrap(),
            full.get("weights").unwrap().row(1, 0).unwrap()
        );
        let clone = last.clone();
        drop((bank, head, copied, mapped, full, last));
        assert!(File::options().write(true).open(&path).is_err());
        assert_eq!(clone.floats().unwrap(), [3., 4.]);
        assert!(clone.into_buffer().is_empty());
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(contents.len() as u64 - 1)
            .unwrap();
        assert!(Gguf::open_mapped(&path).is_err());
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn matrix_replacement_overwrites_every_byte_or_fails() {
        let tensor = Tensor {
            kind: DType::F32,
            k: 2,
            n: 1,
            m: 1,
            offset: 4,
            bytes: 8,
        };
        let bytes: Vec<_> = [8.0f32, -3.0, 5.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let data = vec![0xff; 8];
        let address = data.as_ptr();
        let w = tensor.load_into(&mut Cursor::new(&bytes), data).unwrap();
        assert_eq!(w.floats().unwrap(), [-3.0, 5.0]);
        let recycled = w.into_buffer();
        assert_eq!(recycled.as_ptr(), address);
        assert!(tensor
            .load_into(&mut Cursor::new(&bytes[..11]), recycled)
            .is_err());
    }

    #[test]
    fn indexed_metadata_and_selected_payloads() {
        let mut file = prefix(5, 7);
        for (key, val) in [
            ("general.architecture", "nemochonk"),
            ("nemochonk.router_bias_space", "logit"),
        ] {
            string(&mut file, key);
            file.extend(8u32.to_le_bytes());
            string(&mut file, val);
        }
        for (key, val) in [
            ("general.alignment", 64u32),
            ("nemochonk.embedding_length", 5632),
        ] {
            string(&mut file, key);
            file.extend(4u32.to_le_bytes());
            file.extend(val.to_le_bytes());
        }
        string(&mut file, "tokenizer.ggml.tokens");
        file.extend(9u32.to_le_bytes());
        file.extend(8u32.to_le_bytes());
        file.extend(2u64.to_le_bytes());
        string(&mut file, &"x".repeat(8193));
        string(&mut file, "");
        string(&mut file, "nemochonk.ssm.decay_min");
        file.extend(6u32.to_le_bytes());
        file.extend((-20f32).to_le_bytes());
        string(&mut file, "nemochonk.attention.head_count_kv");
        file.extend(9u32.to_le_bytes());
        file.extend(4u32.to_le_bytes());
        file.extend(4u64.to_le_bytes());
        for x in [0u32, 0, 0, 1] {
            file.extend(x.to_le_bytes());
        }
        tensor(
            &mut file,
            "blk.3.ffn_up_exps.weight",
            &[32, 1, 2, 1],
            39,
            64,
        );
        tensor(&mut file, "blk.3.attn_norm.weight", &[2], 0, 0);
        tensor(&mut file, "blk.30.ssm_a.weight", &[4], 1, 128);
        tensor(&mut file, "token_embd.weight", &[1, 1], 30, 192);
        tensor(&mut file, "output.weight", &[32, 1], 8, 256);
        let start = file.len().next_multiple_of(64);
        file.resize(start + 290, 0);
        file[start..start + 4].copy_from_slice(&2.0f32.to_le_bytes());
        file[start + 192..start + 194].copy_from_slice(&0x3f80u16.to_le_bytes());
        let mut reader = parse(file).unwrap();
        assert_eq!(reader.text("general.architecture").unwrap(), "nemochonk");
        assert_eq!(reader.text("router_bias_space").unwrap(), "logit");
        assert!(reader.has("ssm.decay_min"));
        assert_eq!(reader.value("ssm.decay_min", 0).unwrap(), -20.);
        assert_eq!(reader.value("embedding_length", 30).unwrap(), 5632.);
        assert_eq!(reader.value("attention.head_count_kv", 3).unwrap(), 1.);
        assert!(reader.value("attention.head_count_kv", 4).is_err());
        assert_eq!(reader.blocks().collect::<Vec<_>>(), [3, 30]);
        assert_eq!(reader.block_bytes(3).unwrap(), 42);
        assert_eq!(reader.block_bytes(30).unwrap(), 8);
        assert!(reader.block_bytes(7).is_err());
        assert_eq!(
            reader.tensor_shape("blk.3.ffn_up_exps.weight").unwrap(),
            (DType::MxFp4, 32, 1, 2)
        );
        assert_eq!(reader.tensor_bytes("output.weight").unwrap(), 34);
        assert!(reader.load_tensor("output.weight", 33).is_err());
        assert_eq!(
            reader
                .load_tensor("token_embd.weight", 2)
                .unwrap()
                .floats()
                .unwrap(),
            [1.]
        );
        let before = reader.file.as_ref().unwrap().position();
        assert!(reader.load_block(3, 41).is_err());
        assert_eq!(reader.file.as_ref().unwrap().position(), before);
        let weights = reader.load_block(3, 42).unwrap();
        assert_eq!(
            weights.get("attn_norm.weight").unwrap().floats().unwrap(),
            [2., 0.]
        );
        assert_eq!(
            reader.file.as_ref().unwrap().position(),
            (start + 64 + 34) as u64
        );
        reader.file.as_mut().unwrap().get_mut().pop();
        assert!(reader.load_tensor("output.weight", 34).is_err());
    }

    #[test]
    fn malformed_headers_rejected_before_payload_allocation() {
        for (name, shape, ty, offset) in [
            ("blk.03.w", &[1][..], 0, 0),
            ("blk.0.", &[1], 0, 0),
            ("blk.0.w", &[], 0, 0),
            ("blk.0.w", &[1, 1, 1, 2], 0, 0),
            ("blk.0.w", &[1, 0], 1, 0),
            ("blk.0.w", &[1 << 24, 1 << 24, 1 << 16], 0, 0),
            ("blk.0.w", &[1], 39, 0),
            ("blk.0.w", &[1], 99, 0),
            ("blk.0.w", &[1], 0, 1),
            ("blk.0.w", &[1], 0, u64::MAX - 31),
        ] {
            let mut h = prefix(1, 0);
            tensor(&mut h, name, shape, ty, offset);
            h.resize(256, 0);
            assert!(parse(h).is_err());
        }
        for (name, offset) in [("blk.0.w", 32), ("blk.1.w", 0)] {
            let mut h = prefix(2, 0);
            tensor(&mut h, "blk.0.w", &[1], 0, 0);
            tensor(&mut h, name, &[1], 0, offset);
            h.resize(256, 0);
            assert!(parse(h).is_err());
        }
        for (keys, align) in [(1, 0u32), (1, 48), (2, 32)] {
            let mut h = prefix(1, keys);
            for _ in 0..keys {
                string(&mut h, "general.alignment");
                h.extend(4u32.to_le_bytes());
                h.extend(align.to_le_bytes());
            }
            tensor(&mut h, "blk.0.w", &[1], 0, 0);
            h.resize(256, 0);
            assert!(parse(h).is_err());
        }
        for ty in [8u32, 9, 10] {
            let mut h = prefix(1, 1);
            string(&mut h, "tokenizer.ggml.tokens");
            h.extend(9u32.to_le_bytes());
            h.extend(ty.to_le_bytes());
            h.extend(u64::MAX.to_le_bytes());
            assert!(parse(h).is_err());
        }
    }

    #[test]
    fn header_images_have_no_tensor_payload_and_require_exact_extents() {
        let mut h = prefix(1, 0);
        tensor(&mut h, "blk.3.w", &[1], 0, 0);
        let size = h.len().next_multiple_of(32);
        h.resize(size, 0);
        let lead = size as u64;
        let full = lead + 32;
        // A real file of this length cannot cover the tensor.
        assert!(parse(h.clone()).is_err());
        let index = |bytes, cap| Gguf::index(Cursor::new(bytes), Some((lead, cap)));
        assert!(index(h[..size - 1].to_vec(), full).is_err());
        assert!(index(h.clone(), full - 1).is_err());
        assert!(index(h.clone(), full + 32).is_err());
        for bytes in [h.clone(), [h, vec![0; 4]].concat()] {
            let mut directory = index(bytes, full).unwrap();
            assert_eq!(directory.tensor_bytes("blk.3.w").unwrap(), 4);
            assert!(directory.file.is_none());
            assert!(directory.load_tensor("blk.3.w", 4).is_err());
            assert!(directory.load_block(3, 4).is_err());
        }
    }

    #[test]
    fn every_truncated_prefix_of_v2_fails() {
        let mut h = prefix(1, 0);
        h[4] = 2;
        tensor(&mut h, "blk.1.w", &[1], 0, 0);
        h.resize(h.len().next_multiple_of(32) + 4, 0);
        assert!(parse(h.clone()).is_ok());
        for end in 0..h.len() {
            assert!(parse(h[..end].to_vec()).is_err());
        }
    }
}
