//! Offline preparation for residual workers. Supply an authenticated local
//! checkpoint plan and a new directory: prepare_layers PLAN OUT FIRST END.
//! FIRST..END uses physical blocks. The published prepared.json supplies the
//! family, shards and layer_files fields for a worker plan. Keep that local
//! manifest trusted. Workers still hash every byte of every admitted layer.
//!
//! The benchmark groups have independent output pins. Other ranges hash
//! each whole source through EOF in the same pass that copies its tensors.
//! There is no conversion, dequantization or source modification.
use moenet_reference::{
    gguf::{Gguf, RepackLayout},
    load::{segment_bytes, Limits},
    Family,
};
use serde::Deserialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Pin = (u64, &'static str);

// runtime/wan/{gpu-model,flash-model}.mjs. Flash revision 0ae3ff0.
const NANO: Pin = (
    53_382_640_032,
    "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347",
);
const NANO_Q8: Pin = (
    54_137_614_752,
    "6abdca52ee5db052907890cdff35285d7d67b234e27f82c216920b3c2710403b",
);
const NANO_IQ2: Pin = (
    26_760_020_512,
    "72a642e0b534291b6af359d08813d31d674d33cd0c5312ee035c0dc081b55839",
);
const FLASH: [Pin; 3] = [
    (
        98_845_376_256,
        "b99aee8b758e19103b687a1f8404d747ce7c7a60214745b8b0235cc3b8cbc4e9",
    ),
    (
        98_826_193_664,
        "7e22b353c5f738161ba0a637bef88ecda761139e3ab076f176ceeb63828cbed6",
    ),
    (
        35_673_117_280,
        "b26ae2e422fd06e88257489a2d2ae50cda6ad30cd44469837f7098b9dd18e8b8",
    ),
];

// runtime/wan/layer-hashes.mjs and tests/native/segment-diff.mjs.
fn output_pin(first_source: Pin, part: usize) -> Option<Pin> {
    match (first_source, part) {
        (NANO, 0) => Some((
            1_799_095_744,
            "4f6ac2201b6fcd6ffb22ff516c4f62c371565cffb09ddb1b2312beac9b59516d",
        )),
        (NANO, 1) => Some((
            1_834_312_288,
            "ebe9a166d92ba056b6f6303791aa63c83c673f48ecdb747d840330d02b75cc6f",
        )),
        (source, 0) if source == FLASH[0] => Some((
            6_232_566_400,
            "ab78ebd21d957dd7ecdc90a72f006e97524d3db17baf4c76ea9b95ce7f970ce8",
        )),
        _ => None,
    }
}

#[derive(Deserialize)]
struct Artifact {
    file: PathBuf,
    sha256: String,
}

#[derive(Deserialize)]
struct Plan {
    family: String,
    shards: Vec<Artifact>,
}

impl Plan {
    fn resolve(&self) -> Result<(Family, &[Pin])> {
        let pins: &[Pin] = match (self.family.as_str(), self.shards.as_slice()) {
            ("nano", [s]) if s.sha256 == NANO_Q8.1 => &[NANO_Q8],
            ("nano", [s]) if s.sha256 == NANO_IQ2.1 => &[NANO_IQ2],
            ("nano", [_]) => &[NANO],
            ("flash", [_, _, _]) => &FLASH,
            _ => {
                return Err(
                    "expected one Nano monolith or three ordered Flash target shards".into(),
                )
            }
        };
        for (s, pin) in self.shards.iter().zip(pins) {
            if !s.file.is_absolute() || s.sha256 != pin.1 {
                return Err("wrong original checkpoint pin, shard order or path".into());
            }
        }
        Ok((
            if pins.len() == 1 {
                Family::Nano
            } else {
                Family::Flash
            },
            pins,
        ))
    }
}

struct Source {
    file: File,
    header: Vec<u8>,
    layout: RepackLayout,
    pin: Pin,
}

impl Source {
    fn open(path: &Path, pin: Pin) -> Result<Self> {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        if !meta.is_file() || meta.len() != pin.0 {
            return Err("wrong source file type or length".into());
        }
        // Each supported v3 directory fits in this prefix. Reuse the exact
        // bytes from which the validated layout was derived for hashing.
        let mut header = vec![0; pin.0.min(32 << 20) as usize];
        file.read_exact(&mut header)?;
        let layout = Gguf::repack_layout(&header, pin.0)?;
        header.truncate(layout.header_bytes);
        Ok(Self {
            file,
            header,
            layout,
            pin,
        })
    }
}

struct Group {
    name: String,
    span: Range<usize>,
    pin: Option<Pin>,
}

fn groups(family: Family, source: Pin, span: Range<usize>) -> Result<Vec<Group>> {
    let routes = family.routed();
    if span.is_empty()
        || !routes.contains(&span.start)
        || !(routes.contains(&span.end) || span.end == family.blocks() - 2)
    {
        return Err("FIRST and exclusive END must bound complete routed groups".into());
    }
    let cuts = (1..=routes.len() as u32).collect::<Vec<_>>();
    let prefix = if family == Family::Nano { "" } else { "flash-" };
    Ok(family
        .stages(&cuts)?
        .into_iter()
        .enumerate()
        .filter(|(_, r)| span.contains(&r.start))
        .map(|(part, span)| Group {
            name: format!("{prefix}layer-{:02}.gguf", part + 1),
            span,
            pin: output_pin(source, part),
        })
        .collect())
}

fn block(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

fn header(family: Family, inputs: &[Source], span: &Range<usize>) -> Result<Vec<u8>> {
    let first = &inputs[0];
    let mut bytes = first.header[..24].to_vec();
    let mut nkeys = 0u64;
    let mut count = None;
    for (name, entry) in &first.layout.fields {
        // Match the standalone fork files. Flash drops its source split
        // metadata. Nano retains it and corrects the local tensor count.
        if family == Family::Flash && name.starts_with("split.") {
            continue;
        }
        bytes.extend_from_slice(&first.header[entry.clone()]);
        if name == "split.tensors.count" {
            let tag = entry.start + 8 + name.len();
            if entry.end != tag + 8 || !matches!(&first.header[tag..tag + 4], [4 | 5, 0, 0, 0]) {
                return Err("unexpected split.tensors.count type".into());
            }
            count = Some(bytes.len() - 4);
        }
        nkeys += 1;
    }
    let mut tensors = 0u64;
    let mut offset = 0u64;
    for source in inputs {
        for (name, info, size) in &source.layout.tensors {
            if block(name).is_some_and(|b| span.contains(&b)) {
                bytes.extend_from_slice(&source.header[info.start..info.end - 8]);
                bytes.extend_from_slice(&offset.to_le_bytes());
                offset = offset.checked_add(*size).ok_or("output offset overflow")?;
                tensors += 1;
            }
        }
    }
    if tensors == 0 {
        return Err("empty group".into());
    }
    bytes[8..16].copy_from_slice(&tensors.to_le_bytes());
    bytes[16..24].copy_from_slice(&nkeys.to_le_bytes());
    if let Some(pos) = count {
        bytes[pos..pos + 4].copy_from_slice(&u32::try_from(tensors)?.to_le_bytes());
    }
    bytes.resize(bytes.len().next_multiple_of(32), 0);
    Ok(bytes)
}

struct Output {
    group: Group,
    file: File,
    hash: Sha256,
}

impl Output {
    fn write(&mut self, buf: &[u8]) -> Result<()> {
        self.file.write_all(buf)?;
        self.hash.update(buf);
        Ok(())
    }
}

fn transfer(src: &mut Source, outputs: &mut [Output], buffer: &mut [u8]) -> Result<()> {
    let mut source_hash = outputs
        .iter()
        .any(|o| o.group.pin.is_none())
        .then(|| Sha256::new_with_prefix(&src.header));
    src.file
        .seek(SeekFrom::Start(src.layout.header_bytes as u64))?;
    for (name, _, size) in &src.layout.tensors {
        let mut owner =
            block(name).and_then(|b| outputs.iter_mut().find(|o| o.group.span.contains(&b)));
        if owner.is_none() && source_hash.is_none() {
            src.file.seek(SeekFrom::Current(i64::try_from(*size)?))?;
            continue;
        }
        let mut left = *size;
        while left > 0 {
            let n = left.min(buffer.len() as u64) as usize;
            let buf = &mut buffer[..n];
            src.file.read_exact(buf)?;
            if let Some(h) = &mut source_hash {
                h.update(&*buf);
            }
            if let Some(o) = &mut owner {
                o.write(buf)?;
            }
            left -= n as u64;
        }
    }
    if src.file.stream_position()? != src.pin.0
        || src.file.read(&mut [0])? != 0
        || src.file.metadata()?.len() != src.pin.0
    {
        return Err("source length changed during preparation".into());
    }
    if let Some(h) = source_hash {
        if format!("{:x}", h.finalize()) != src.pin.1 {
            return Err("source SHA-256 mismatch".into());
        }
    }
    Ok(())
}

fn finish(output: Output, path: &Path, family: Family) -> Result<String> {
    let digest = format!("{:x}", output.hash.finalize());
    let size = output.file.metadata()?.len();
    if let Some((bytes, pin)) = output.group.pin {
        if bytes != size || digest != pin {
            return Err(format!("unexpected size or SHA-256 for {}", output.group.name).into());
        }
    }
    output.file.sync_all()?;
    drop(output.file);
    let mut stored = Sha256::new();
    let mut reader = io::BufReader::with_capacity(4 << 20, File::open(path)?);
    if io::copy(&mut reader, &mut stored)? != size || format!("{:x}", stored.finalize()) != digest {
        return Err("stored layer failed verification".into());
    }
    let gguf = Gguf::open(path)?;
    if !gguf.blocks().eq(output.group.span.clone()) {
        return Err("wrong physical blocks in output".into());
    }
    let limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    segment_bytes(family, &[gguf], output.group.span, limits)?;
    Ok(digest)
}

fn materialize(plan: Plan, span: Range<usize>, stage: &Path, dest: &Path) -> Result<()> {
    let (family, pins) = plan.resolve()?;
    let selected = groups(family, pins[0], span)?;
    let mut sources = plan
        .shards
        .iter()
        .zip(pins)
        .map(|(s, pin)| Source::open(&s.file, *pin))
        .collect::<Result<Vec<_>>>()?;
    let mut outputs = Vec::new();
    for group in selected {
        let file = File::create_new(stage.join(&group.name))?;
        let mut out = Output {
            group,
            file,
            hash: Sha256::new(),
        };
        out.write(&header(family, &sources, &out.group.span)?)?;
        outputs.push(out);
    }
    let mut buffer = vec![0; 4 << 20];
    for source in &mut sources {
        transfer(source, &mut outputs, &mut buffer)?;
    }
    let mut shards = Vec::new();
    for out in outputs {
        let name = out.group.name.clone();
        let digest = finish(out, &stage.join(&name), family)?;
        eprintln!("{name} {digest}");
        shards.push(json!({"file":dest.join(name), "sha256":digest}));
    }
    let manifest = json!({"family":plan.family,"layer_files":true,"shards":shards});
    let mut file = File::create_new(stage.join("prepared.json"))?;
    serde_json::to_writer_pretty(&mut file, &manifest)?;
    file.sync_all()?;
    Ok(())
}

fn publish(dest: &Path, build: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    let name = dest.file_name().ok_or("expected new output directory")?;
    let stage = dest.with_file_name(format!(
        ".{}.partial-{}",
        name.to_string_lossy(),
        std::process::id()
    ));
    let missing = || match fs::symlink_metadata(dest) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
        Ok(_) => Err(io::Error::other("output directory already exists")),
    };
    missing()?;
    let dir = &mut fs::DirBuilder::new();
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(dir, 0o700);
    dir.create(&stage)?;
    let result = build(&stage).and_then(|()| {
        missing()?;
        fs::rename(&stage, dest)?;
        Ok(())
    });
    if result.is_err() {
        fs::remove_dir_all(stage)?;
    }
    result
}

fn main() -> Result<()> {
    let args = env::args_os().collect::<Vec<_>>();
    let [_, plan, out, first, end] = args.as_slice() else {
        return Err("usage: prepare_layers PLAN.json NEW_DIR FIRST END".into());
    };
    let mut bytes = Vec::new();
    File::open(plan)?
        .take((16 << 20) + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 16 << 20 {
        return Err("oversized checkpoint plan".into());
    }
    let plan: Plan = serde_json::from_slice(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes))?;
    let dest = std::path::absolute(out)?;
    dest.to_str().ok_or("output path must be valid UTF-8")?;
    let span = first.to_str().ok_or("invalid FIRST")?.parse()?
        ..end.to_str().ok_or("invalid END")?.parse()?;
    publish(&dest, |tmp| materialize(plan, span, tmp, &dest))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(b: &mut Vec<u8>, name: &str) {
        b.extend((name.len() as u64).to_le_bytes());
        b.extend(name.as_bytes());
    }

    fn fixture(names: &[&str], seed: u8) -> Vec<u8> {
        let mut bytes = b"GGUF\x03\0\0\0".to_vec();
        bytes.extend((names.len() as u64).to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        field(&mut bytes, "tokenizer.ggml.model");
        bytes.extend(8u32.to_le_bytes());
        field(&mut bytes, "unchanged!");
        field(&mut bytes, "split.tensors.count");
        bytes.extend(5u32.to_le_bytes());
        bytes.extend((names.len() as u32).to_le_bytes());
        for (i, name) in names.iter().enumerate() {
            field(&mut bytes, name);
            bytes.extend(1u32.to_le_bytes());
            bytes.extend(32u64.to_le_bytes());
            bytes.extend(39u32.to_le_bytes()); // MXFP4, 17 bytes and 15 bytes of padding.
            bytes.extend((32 * i as u64).to_le_bytes());
        }
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend((0..names.len() * 32).map(|i| seed.wrapping_add(i as u8)));
        bytes
    }

    #[test]
    fn ranges_require_complete_groups_and_cover_each_trunk_once() -> Result<()> {
        for (family, pin) in [(Family::Nano, NANO), (Family::Flash, FLASH[0])] {
            let span = 3..family.blocks() - 2;
            let layers = groups(family, pin, span.clone())?;
            assert_eq!(layers.len(), family.routed().len());
            assert!(layers.iter().flat_map(|g| g.span.clone()).eq(span));
            assert_eq!(layers[2].span, 5..7);
            for bad in [0..3, 3..3, 3..6, 6..7, 7..family.blocks()] {
                assert!(groups(family, pin, bad).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn repack_requires_complete_ordered_directory_and_payload_extent() -> Result<()> {
        let mut bytes = fixture(&["blk.3.up", "blk.3.down"], 5);
        let size = bytes.len() as u64;
        let layout = Gguf::repack_layout(&bytes, size)?;
        assert!(Gguf::repack_layout(&bytes[..layout.header_bytes - 1], size).is_err());
        assert!(Gguf::repack_layout(&bytes, size + 1).is_err());
        let end = layout.tensors[1].1.end;
        bytes[end - 8..end].copy_from_slice(&64u64.to_le_bytes());
        assert!(Gguf::repack_layout(&bytes, size + 32).is_err());
        Ok(())
    }

    #[test]
    fn byte_exact_repack_across_shards_and_fail_closed_publication() -> Result<()> {
        let root = env::temp_dir().join(format!("moenet-prepare-{}", std::process::id()));
        fs::create_dir(&root)?;
        let dest = root.join("out");
        let result = publish(&dest, |stage| {
            let a = fixture(&["blk.3.skip", "blk.24.up"], 35);
            let b = fixture(&["blk.24.down", "blk.25.skip"], 99);
            let mut sources = vec![];
            for (name, bytes, digest) in [
                (
                    "a",
                    &a,
                    "677c1b10c7ef4645197bab7268b2b9f5cf82ff10a64f1f126c66a511eff2c4d3",
                ),
                (
                    "b",
                    &b,
                    "66b2eed97aa52a599e6e0158d89676f8cb8838483cc206808ced4b3491c1b29f",
                ),
            ] {
                let path = stage.join(name);
                fs::write(&path, bytes)?;
                sources.push(Source::open(&path, (bytes.len() as u64, digest))?);
            }
            let nano = header(Family::Nano, &sources[..1], &(24..25))?;
            let expected = fixture(&["blk.24.up"], 0);
            assert_eq!(nano, expected[..expected.len() - 32]);
            let path = stage.join("layer");
            let mut outputs = [Output {
                group: Group {
                    name: "test".into(),
                    span: 24..25,
                    pin: None,
                },
                file: File::create_new(&path)?,
                hash: Sha256::new(),
            }];
            outputs[0].write(&header(Family::Flash, &sources, &(24..25))?)?;
            for src in &mut sources {
                transfer(src, &mut outputs, &mut [0; 7])?;
            }
            let bytes = fs::read(&path)?;
            let index = Gguf::repack_layout(&bytes, bytes.len() as u64)?;
            assert_eq!(index.fields.len(), 1);
            assert_eq!(index.fields[0].0, "tokenizer.ggml.model");
            assert_eq!(
                &bytes[index.fields[0].1.clone()],
                &a[sources[0].layout.fields[0].1.clone()]
            );
            assert_eq!(index.tensors[0].0, "blk.24.up");
            assert_eq!(index.tensors[1].0, "blk.24.down");
            let payload = &bytes[index.header_bytes..];
            assert_eq!(&payload[..32], &a[a.len() - 32..]);
            assert_eq!(&payload[32..], &b[b.len() - 64..b.len() - 32]);
            // Unselected corruption is still fatal without independent output pins.
            let mut changed = a.clone();
            changed[sources[0].layout.header_bytes] ^= 1;
            fs::write(stage.join("a"), changed)?;
            let err = transfer(&mut sources[0], &mut outputs, &mut [0; 5]).unwrap_err();
            assert!(err.to_string().contains("SHA-256"));
            let [mut output] = outputs;
            output.group.pin = Some((output.file.metadata()?.len(), NANO.1));
            let err = finish(output, &path, Family::Flash).unwrap_err();
            assert!(err.to_string().contains("SHA-256"));
            Err("do not publish".into())
        });
        assert_eq!(result.unwrap_err().to_string(), "do not publish");
        assert_eq!(fs::read_dir(&root)?.count(), 0);
        publish(&dest, |stage| {
            Ok(fs::write(stage.join("sentinel"), "kept")?)
        })?;
        assert!(publish(&dest, |_| panic!("must never overwrite")).is_err());
        assert_eq!(fs::read_to_string(dest.join("sentinel"))?, "kept");
        fs::remove_dir_all(root)?;
        Ok(())
    }
}
