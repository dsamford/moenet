//! Full target prefill on cards smaller than the checkpoint. One contiguous
//! stage stays resident while every causal tile passes through it. Intermediate
//! binary32 rows are streamed through two private files, never a sliding KV.
use super::*;
use moenet_reference::tokenizer::Tokenizer;
use serde_json::json;
use std::fs;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Long {
    model: PathBuf,
    rows: usize,
    tile: usize,
    stages: Vec<Stage>,
}

struct Probe {
    row: usize,
    origin: usize,
    label: String,
    expected: u32,
}
fn fixture(t: &Tokenizer, n: usize) -> Result<(Vec<u32>, Vec<Probe>)> {
    let encode = |s: &str| t.encode(s, false, false);
    let mut ids=t.prompt("Archive of assigned letters. Each named station has exactly one permanent letter. Copy its letter when asked.\n")?;
    let records = [
        ("Kestrel Harbor", " G"),
        ("Scarlet Maple", " R"),
        ("Topaz Viaduct", " F"),
        ("Juniper Basin", " W"),
        ("Orbit Canyon", " H"),
        ("Copper Tundra", " Q"),
    ];
    let mut points = Vec::new();
    let mut seed = 0x31ffc21bu32;
    // Independently encoded chunks make token positions unambiguous.
    let padding = encode("\n")?;
    if padding.len() != 1 {
        return Err("expected one newline".into());
    }
    let mut distractors = Vec::new();
    for i in 0..2048 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let label = (b'A' + ((seed >> 20) % 26) as u8) as char;
        distractors.push(encode(&format!(
            "Record {i}. Station {:08X} has permanent letter {label}.\n",
            seed
        ))?);
    }
    let mut fill = |buf: &mut Vec<u32>, end: usize| -> Result<()> {
        if buf.len() > end {
            return Err("context too small for probes".into());
        }
        while buf.len() < end {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let line = &distractors[(seed >> 21) as usize];
            if buf.len() + line.len() > end {
                buf.resize(end, padding[0]);
                break;
            }
            buf.extend_from_slice(line);
        }
        Ok(())
    };
    let mut origins = vec![];
    for (i, (name, value)) in records.iter().enumerate() {
        let at = match i {
            0 => 128,
            1 => 256,
            2 => 384,
            3 => n / 3,
            4 => n / 2,
            _ => n * 3 / 4,
        };
        fill(&mut ids, at)?;
        origins.push(ids.len());
        ids.extend(encode(&format!(
            "Important record. Station {name} has permanent letter{value}.\n"
        ))?);
    }
    // Six widely separated facts. The oldest is queried at the very last
    // position. Finish earlier questions only AFTER scoring, so the model
    // never sees an example that teaches copying the next filler instead.
    for i in [3, 1, 5, 4, 2, 0] {
        let (name, value) = records[i];
        let q=encode(&format!("\nConsult the archive. What is the permanent letter of station {name}?\nStation {name} has permanent letter"))?;
        let expected = encode(value)?;
        if expected.len() != 1 {
            return Err("expected a single letter token".into());
        }
        let end = n - (6 - 1 - points.len()) * 96;
        fill(&mut ids, end - q.len())?;
        ids.extend(q);
        points.push(Probe {
            origin: origins[i],
            row: ids.len() - 1,
            label: name.into(),
            expected: expected[0],
        });
        if i != 0 {
            ids.extend(encode(&format!("{value}.\n"))?);
        }
    }
    if ids.len() != n {
        return Err("incorrect fixture length".into());
    }
    Ok((ids, points))
}

fn put(path: &Path, v: &serde_json::Value) -> Result<()> {
    File::create_new(path)
        .and_then(|mut f| f.write_all(v.to_string().as_bytes()))
        .map_err(|e| e.to_string())
}
fn bytes(x: &[f32]) -> &[u8] {
    // SAFETY: f32 has no uninitialized padding. Both ends are in this process.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), std::mem::size_of_val(x)) }
}

pub fn run(input: &Path, dir: &Path) -> Result<()> {
    const PIN: &str = "ddd9c24d20d8d7b0d7c0a0f20a57f547eb09296ad45817645e0c3a2baa1d6347";
    let p: Long =
        serde_json::from_reader(File::open(input).map_err(|e| e.to_string())?.take(1 << 20))
            .map_err(|e| e.to_string())?;
    let f = Family::Nano;
    let d = f.config();
    let stride = d.width * d.streams;
    let mut first = 0;
    for s in &p.stages {
        s.validate_incoming(None)?;
        if s.first != first || s.end <= s.first || s.end > f.blocks() {
            return Err("invalid long stage".into());
        }
        first = s.end;
    }
    if first != f.blocks() || !(4096..=1048576).contains(&p.rows) || !(1..=4096).contains(&p.tile) {
        return Err("invalid long context geometry".into());
    }
    let limits = Limits {
        capacity: p.rows,
        max_rows: p.tile,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    fs::create_dir(dir).map_err(|e| e.to_string())?;
    let start = Instant::now();
    verify(&p.model, PIN)?;
    let tok = Tokenizer::open(&p.model)?;
    let (ids, points) = fixture(&tok, p.rows)?;
    let id_hash = format!(
        "{:x}",
        Sha256::digest(
            ids.iter()
                .flat_map(|id| id.to_le_bytes())
                .collect::<Vec<_>>()
        )
    );
    #[cfg(windows)]
    let mut files = [Gguf::open_mapped(&p.model)?];
    #[cfg(not(windows))]
    let mut files = [Gguf::open(&p.model)?];
    let mut allocations = vec![];
    for s in &p.stages {
        allocations.push(stage::preflight(s, f, &files, limits)?);
    }
    let info = json!({"input_tokens":ids.len(),"tokens_sha256":id_hash,"model_sha256":PIN,"device_bytes":allocations,"tile":p.tile,
      "spool_peak_bytes":(p.stages.len()-1).min(2)*stride*4*p.rows,"setup_ms":start.elapsed().as_millis()});
    eprintln!("{info}");
    put(&dir.join("input.json"), &info)?;
    let embedding = load::global(&mut files, "token_embd.weight", 4 << 30)?;
    let read = load::global(&mut files, "hc_head_read.weight", 1 << 20)?.floats()?;
    let norm = load::global(&mut files, "output_norm.weight", 1 << 20)?.floats()?;
    let head = load::global(&mut files, "output.weight", 4 << 30)?;
    let mut scores = vec![];
    let mut previous = None;
    for (i, s) in p.stages.iter().enumerate() {
        while dir.join("pause-after").exists() {
            lifetime::boundary()?;
            std::thread::sleep(std::time::Duration::from_secs(3))
        }
        let last = i + 1 == p.stages.len();
        let mut seg = Segment::new(
            s,
            f,
            &mut files,
            limits,
            !s.helpers.is_empty(),
            &mut BTreeSet::new(),
        )?;
        let in_path = dir.join(format!("pass-{i}.f32"));
        let out_path = dir.join(format!("pass-{}.f32", i + 1));
        let mut source = if i == 0 {
            None
        } else {
            Some(File::open(&in_path).map_err(|e| e.to_string())?)
        };
        let mut sink = if last {
            None
        } else {
            Some(File::create_new(&out_path).map_err(|e| e.to_string())?)
        };
        let mut input_sha = Sha256::new();
        let mut output_sha = Sha256::new();
        let mut x = vec![0.0; p.tile * stride];
        let began = Instant::now();
        for (tile, chunk) in ids.chunks(p.tile).enumerate() {
            let pos = tile * p.tile;
            let x = &mut x[..chunk.len() * stride];
            if let Some(file) = &mut source {
                // SAFETY: the entire range is initialized and every f32 bit pattern valid.
                let raw = unsafe {
                    std::slice::from_raw_parts_mut(x.as_mut_ptr().cast(), std::mem::size_of_val(x))
                };
                file.read_exact(raw).map_err(|e| e.to_string())?;
                input_sha.update(raw);
            } else {
                for (&id, row) in chunk.iter().zip(x.chunks_exact_mut(stride)) {
                    for (v, dst) in embedding
                        .row(0, id as usize)?
                        .iter()
                        .zip(row.chunks_exact_mut(d.streams))
                    {
                        dst.fill(*v)
                    }
                }
            }
            let y = seg.decode(pos, x)?;
            output_sha.update(bytes(&y));
            if let Some(file) = &mut sink {
                file.write_all(bytes(&y)).map_err(|e| e.to_string())?;
            } else {
                for q in points
                    .iter()
                    .filter(|q| q.row >= pos && q.row < pos + chunk.len())
                {
                    let row = q.row - pos;
                    let hidden = readout(
                        &y[stride * row..stride * (row + 1)],
                        &read,
                        &norm,
                        d.rms_eps,
                    )?;
                    let logits = head.linear(&hidden, 0, false)?;
                    if !logits.iter().all(|x| x.is_finite()) {
                        return Err("invalid logits".into());
                    }
                    let mut best = 0;
                    for j in 1..logits.len() {
                        if logits[j] > logits[best] {
                            best = j
                        }
                    }
                    let target = logits[q.expected as usize];
                    let rank = 1 + logits.iter().filter(|&&v| v > target).count();
                    let answer = |id| {
                        tok.decode(&[id], false)
                            .map(|v| String::from_utf8_lossy(&v).into_owned())
                    };
                    scores.push(json!({"input_length":q.row+1,"origin":q.origin,"name":q.label,"gold":answer(q.expected)?,"gold_id":q.expected,"rank":rank,"prediction":answer(best as u32)?,"predicted_id":best,"correct":best==q.expected as usize,"logits_sha256":format!("{:x}",Sha256::digest(bytes(&logits)))}));
                }
            }
            if tile % 16 == 0 || pos + chunk.len() == p.rows {
                eprintln!(
                    "long_progress,{i},{},{},{},{}",
                    s.first,
                    s.end,
                    pos + chunk.len(),
                    began.elapsed().as_millis()
                );
            }
        }
        if let Some(hash) = previous {
            if input_sha.finalize() != hash {
                return Err("corrupt interstage residuals".into());
            }
        }
        let digest = output_sha.finalize();
        let summary = json!({"first":s.first,"end":s.end,"rows":p.rows,"residual_sha256":format!("{digest:x}"),"elapsed_ms":began.elapsed().as_millis()});
        seg.audit()?;
        put(&dir.join(format!("stage-{i}.json")), &summary)?;
        previous = Some(digest);
        drop(source);
        if i > 0 {
            fs::remove_file(in_path).map_err(|e| e.to_string())?;
        }
    }
    if scores.len() != points.len() {
        return Err("incomplete retrieval".into());
    }
    let report = json!({"model":"Nano MXFP4","tokens":ids.len(),"blocks":f.blocks(),"probes":scores,"wall_ms":start.elapsed().as_millis()});
    put(&dir.join("result.json"), &report)?;
    println!("{report}");
    Ok(())
}
