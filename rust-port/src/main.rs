//! Tokenization, checkpoint validation and CPU execution.
use moenet_reference::gguf::Gguf;
use moenet_reference::load::{load_segment, segment_bytes, Limits};
use moenet_reference::tokenizer::Tokenizer;
use moenet_reference::{ExpertRead, Family, Segment, Target};
use std::ffi::OsString;
use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;
use std::process::ExitCode;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const HELP: &str = "\
moenet-reference estimate        FAMILY START END MIB FILE...
moenet-reference segment         FAMILY START END MIB FILE...
moenet-reference target-estimate FAMILY MIB FILE...
moenet-reference generate        FAMILY COUNT PROMPT_CSV MIB FILE...
moenet-reference stream-estimate FAMILY MIB FILE...
moenet-reference stream-generate FAMILY COUNT PROMPT_CSV MIB FILE...
moenet-reference complete        FAMILY COUNT MIB FILE... < prompt.txt
moenet-reference tokenize        FILE < prompt.txt
moenet-reference detokenize      FILE TOKEN_CSV
moenet-reference trace           FAMILY TOKEN_CSV MIB FILE... > logits.f32
moenet-reference trace-ggml      FAMILY TOKEN_CSV MIB FILE... > logits.f32
moenet-reference headers         flash MIB PART1.meta PART2.meta PART3.meta

FAMILY is nano or flash. Use zero-based block indices with END exclusive.
Pass trusted GGUF paths, including all parts of a split GGUF. MIB is a
positive integer budget for encoded weights and persistent mixer state.
Allow extra memory for scratch and decoded constants. Estimates print the
required bytes as a decimal integer without loading tensor payloads.

segment reads and writes little-endian f32 [row][hidden][stream] with no
header. Pipe 1 to 4096 rows starting at position 0, then close stdin.
Each row has 3072 (Nano) or 5632 (Flash) hidden units and 3 interleaved
streams. Discard any partial output if the process fails.

generate takes a nonempty comma-separated prompt of decimal token IDs.
It prints COUNT new IDs as CSV. No automatic stop tokens or tokenization.
stream-generate, complete and trace load expert matrices on demand. Pass the
metadata-bearing shard first. complete prints raw generated pieces, stopping
at EOG. tokenize uses the fork prompt policy. detokenize renders controls.
trace writes one vocabulary row per forced token as little-endian f32.
Set MOENET_PROFILE_TRACE to time each decode on stderr. Builds with the
parallel feature support MOENET_CPU_THREADS for parallel matrix rows.
MOENET_PREFETCH_EXPERTS=1 overlaps streamed expert reads using two pairs.
MOENET_EXPERT_CACHE_MIB reserves part of MIB for retained pairs.
MOENET_CPU_OVERLAP=1 overlaps routed experts and the main branch.
MOENET_PAGE_MIB bounds first-use hints for mapped streamed targets.
MOENET_MAPPED=1 selects read-only views of immutable local checkpoints
on 64-bit Windows with the mapped feature. Never edit a mapped file.
MOENET_GGML=1 enables the GGML CPU profile on generation and segments.
MOENET_TRACE_PASSES (1..16) repeats the forced trace with warm weights.";

fn arg<'a>(args: &mut &'a [OsString], name: &str) -> Result<&'a str> {
    let (head, rest) = args
        .split_first()
        .ok_or_else(|| format!("missing {name}"))?;
    *args = rest;
    head.to_str()
        .ok_or_else(|| format!("invalid {name}").into())
}

fn budget(mib: &str) -> Result<u64> {
    mib.parse::<u64>()?
        .checked_mul(1 << 20)
        .filter(|&n| n > 0)
        .ok_or_else(|| "invalid MiB budget".into())
}

fn prompt(csv: &str, count: usize, capacity: usize) -> Result<Vec<u32>> {
    let mut ids = Vec::new();
    for field in csv.split(',') {
        let id = field.parse::<u32>()?;
        // The last generated token does not require a further decode.
        if id >= 262144 || count == 0 || count > capacity - ids.len() {
            return Err("invalid token ID, generation count or context length".into());
        }
        ids.push(id);
    }
    Ok(ids)
}

fn read_tile(input: &mut impl Read, stride: usize, rows: usize) -> Result<Vec<f32>> {
    let mut raw = Vec::new();
    let bytes = rows * stride * 4;
    // Probe for excess input even when the context is exactly full.
    input.take(bytes.max(1) as u64).read_to_end(&mut raw)?;
    if raw.len() > bytes || raw.len() % (stride * 4) != 0 {
        return Err("incomplete activation row or context overflow".into());
    }
    Ok(raw
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn stream(mut segment: Segment, out: &mut impl Write) -> Result<()> {
    let mut input = io::stdin().lock();
    let d = segment.config();
    let (stride, tile, capacity) = (d.width * d.streams, d.max_rows, d.capacity);
    loop {
        let pos = segment.end();
        let x = read_tile(&mut input, stride, tile.min(capacity - pos))?;
        if x.is_empty() {
            return if pos == 0 {
                Err("empty activation input".into())
            } else {
                Ok(())
            };
        }
        let y = segment.decode(pos, &x)?;
        let bytes: Vec<u8> = y.into_iter().flat_map(f32::to_le_bytes).collect();
        out.write_all(&bytes)?;
    }
}

fn run(mut args: &[OsString]) -> Result<()> {
    let mut out = io::stdout().lock();
    let cmd = arg(&mut args, "command")?;
    if matches!(cmd, "--help" | "-h") {
        writeln!(out, "{HELP}")?;
        return Ok(());
    }
    let input = || -> Result<String> {
        let mut text = String::new();
        io::stdin().take((16 << 20) + 1).read_to_string(&mut text)?;
        if text.is_empty() || text.len() > 16 << 20 {
            return Err("prompt must contain 1 to 16777216 bytes".into());
        }
        Ok(text)
    };
    if cmd == "tokenize" || cmd == "detokenize" {
        let path = arg(&mut args, "vocabulary GGUF")?;
        let tok = Tokenizer::open(Path::new(path))?;
        if cmd == "tokenize" && args.is_empty() {
            let ids = tok.prompt(&input()?)?;
            writeln!(
                out,
                "{}",
                ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
            )?;
        } else if cmd == "detokenize" && args.len() == 1 {
            let ids = prompt(arg(&mut args, "token IDs")?, 1, 1 << 20)?;
            out.write_all(&tok.decode(&ids, true)?)?;
        } else {
            return Err("invalid tokenizer arguments".into());
        }
        return Ok(());
    }
    let family = match arg(&mut args, "family")? {
        "nano" => Family::Nano,
        "flash" => Family::Flash,
        _ => return Err("expected family nano or flash".into()),
    };
    let d = family.config();
    let mode = match std::env::var("MOENET_PREFETCH_EXPERTS").as_deref() {
        Ok("1") => ExpertRead::Prefetch,
        Ok("0") | Err(std::env::VarError::NotPresent) => ExpertRead::Serial,
        _ => return Err("expected MOENET_PREFETCH_EXPERTS=0 or 1".into()),
    };
    let mode = match std::env::var("MOENET_EXPERT_CACHE_MIB").as_deref() {
        Ok("0") | Err(std::env::VarError::NotPresent) => mode,
        Ok(value) => ExpertRead::Resident {
            bytes: budget(value)?,
            prefetch: mode == ExpertRead::Prefetch,
        },
        _ => return Err("invalid expert cache budget".into()),
    };
    let ggml = match std::env::var("MOENET_GGML").as_deref() {
        Ok("1") => true,
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        _ => return Err("expected MOENET_GGML=0 or 1".into()),
    };
    let overlap = match std::env::var("MOENET_CPU_OVERLAP").as_deref() {
        Ok("0") | Err(std::env::VarError::NotPresent) => false,
        Ok("1") => true,
        _ => return Err("expected MOENET_CPU_OVERLAP=0 or 1".into()),
    };
    let page_bytes = match std::env::var("MOENET_PAGE_MIB").as_deref() {
        Ok("0") | Err(std::env::VarError::NotPresent) => 0,
        Ok(mib) => budget(mib)?,
        _ => return Err("invalid page budget".into()),
    };
    if page_bytes > 0
        && (!matches!(
            cmd,
            "trace" | "trace-ggml" | "stream-generate" | "complete" | "stream-estimate"
        ) || std::env::var("MOENET_MAPPED").as_deref() != Ok("1"))
    {
        return Err("page hints require a mapped streamed target".into());
    }
    let opener = match std::env::var("MOENET_MAPPED").as_deref() {
        Ok("0") | Err(std::env::VarError::NotPresent) => Gguf::open,
        #[cfg(feature = "mapped")]
        Ok("1") => Gguf::open_mapped,
        #[cfg(not(feature = "mapped"))]
        Ok("1") => return Err("rebuild with --features mapped".into()),
        _ => return Err("expected MOENET_MAPPED=0 or 1".into()),
    };
    let open = |args: &mut &[OsString]| -> Result<_> {
        let limits = Limits {
            capacity: d.capacity,
            max_rows: d.max_rows,
            max_rollback: d.max_rollback,
            max_bytes: budget(arg(args, "MiB budget")?)?,
        };
        if args.is_empty() {
            return Err("missing GGUF path".into());
        }
        let files = args
            .iter()
            .map(|p| {
                let path = Path::new(p);
                opener(path).map_err(|e| format!("{}: {e}", path.display()))
            })
            .collect::<moenet_reference::Result<Vec<_>>>()?;
        Ok((limits, files))
    };
    match cmd {
        "headers" if family == Family::Flash => {
            let limits = Limits {
                capacity: d.capacity,
                max_rows: d.max_rows,
                max_rollback: d.max_rollback,
                max_bytes: budget(arg(&mut args, "MiB budget")?)?,
            };
            let paths = args
                .iter()
                .map(std::path::PathBuf::from)
                .collect::<Vec<_>>();
            let n = moenet_reference::load::flash_headers(&paths, limits)?;
            writeln!(out, "{n} bytes (header estimate only, payloads unchecked)")?;
        }
        "estimate" | "segment" => {
            let start = arg(&mut args, "start block")?.parse::<usize>()?;
            let end = arg(&mut args, "exclusive end block")?.parse::<usize>()?;
            if start >= end || end > family.blocks() {
                return Err("invalid block range".into());
            }
            let (limits, mut files) = open(&mut args)?;
            if cmd == "estimate" {
                writeln!(
                    out,
                    "{}",
                    segment_bytes(family, &files, start..end, limits)?
                )?;
            } else {
                if io::stdin().is_terminal() || out.is_terminal() {
                    return Err("redirect binary stdin and stdout for segment".into());
                }
                let mut segment = load_segment(family, &mut files, start..end, limits)?;
                segment.configure(moenet_reference::Options {
                    overlap,
                    ..Default::default()
                })?;
                if ggml {
                    segment.ggml_products()?;
                }
                stream(segment, &mut out)?;
            }
        }
        "target-estimate" | "stream-estimate" => {
            let (limits, files) = open(&mut args)?;
            let bytes = if cmd == "stream-estimate" {
                Target::streamed_bytes_with(family, &files, limits, mode)?
            } else {
                Target::bytes(family, &files, limits)?
            };
            writeln!(out, "{bytes}")?;
        }
        "trace" | "trace-ggml" => {
            if out.is_terminal() {
                return Err("redirect binary logits".into());
            }
            let ids = prompt(arg(&mut args, "forced CSV")?, 1, d.capacity)?;
            let (limits, files) = open(&mut args)?;
            let mut target = Target::streamed_with(family, files, limits, mode)?
                .with_overlap(overlap)?
                .with_page_budget(page_bytes)?;
            if cmd == "trace-ggml" {
                target = target.with_ggml_products()?;
            }
            let profile = std::env::var_os("MOENET_PROFILE_TRACE").is_some();
            let passes = std::env::var("MOENET_TRACE_PASSES")
                .unwrap_or_else(|_| "1".into())
                .parse::<usize>()?;
            if !(1..=16).contains(&passes) {
                return Err("expected 1 to 16 trace passes".into());
            }
            for pass in 0..passes {
                if pass != 0 {
                    target.reset();
                }
                if profile {
                    eprintln!("pass,{pass}");
                }
                for (pos, &id) in ids.iter().enumerate() {
                    let logits = if profile {
                        let (scores, p) = target.profile_logits(&[id])?;
                        eprintln!("decode_ns,{pos},{}", p.total.as_nanos());
                        eprintln!(
                            "components,{pos},{},{},{},{},{}",
                            p.matrices,
                            p.bytes_read,
                            p.expert_reads.as_nanos(),
                            p.expert_products.as_nanos(),
                            p.head.as_nanos()
                        );
                        eprintln!(
                            "cache,{pos},{},{},{},{},{}",
                            p.cache_hits,
                            p.cache_misses,
                            p.cache_evictions,
                            p.cache_bytes,
                            p.cache_saved_bytes
                        );
                        if p.mapped_matrices != 0 {
                            eprintln!("mapped,{pos},{},{}", p.mapped_matrices, p.mapped_bytes);
                        }
                        if page_bytes != 0 {
                            eprintln!(
                                "paging,{pos},{},{},{}",
                                p.page_ranges, p.page_charged, p.page_failures
                            );
                        }
                        scores
                    } else {
                        target.logits(&[id])?
                    };
                    let raw: Vec<u8> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
                    out.write_all(&raw)?;
                }
            }
        }
        "complete" => {
            let count = arg(&mut args, "generation count")?.parse::<usize>()?;
            let path = args.get(1).ok_or("missing vocabulary GGUF")?;
            let (limits, files) = open(&mut args)?;
            let tok = Tokenizer::open(Path::new(path))?;
            let ids = tok.prompt(&input()?)?;
            if count == 0 || ids.len() > limits.capacity || count - 1 > limits.capacity - ids.len()
            {
                return Err("invalid generation count or insufficient context".into());
            }
            let mut target = Target::streamed_with(family, files, limits, mode)?
                .with_overlap(overlap)?
                .with_page_budget(page_bytes)?;
            if ggml {
                target = target.with_ggml_products()?;
            }
            let result = target.generate(&ids, count, tok.eog())?;
            out.write_all(&tok.decode(&result, false)?)?;
        }
        "generate" | "stream-generate" => {
            let count = arg(&mut args, "generation count")?.parse::<usize>()?;
            let ids = prompt(arg(&mut args, "prompt CSV")?, count, d.capacity)?;
            let (limits, mut files) = open(&mut args)?;
            let mut target = if cmd == "generate" {
                Target::from_gguf(family, &mut files, limits)?
            } else {
                Target::streamed_with(family, files, limits, mode)?
            }
            .with_overlap(overlap)?
            .with_page_budget(page_bytes)?;
            if ggml {
                target = target.with_ggml_products()?;
            }
            let tokens = target.generate(&ids, count, &[])?;
            writeln!(
                out,
                "{}",
                tokens
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )?;
        }
        _ => return Err("unknown command".into()),
    }
    out.flush()?;
    Ok(())
}

fn execute() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if let Some(value) = std::env::var_os("MOENET_CPU_THREADS") {
        let n: usize = value.to_str().ok_or("invalid CPU thread count")?.parse()?;
        if n != 1 {
            #[cfg(feature = "parallel")]
            {
                let pool = moenet_reference::CpuPool::new(n)?;
                // Convert the CLI's non-Send error on the worker itself.
                return pool
                    .run(|| run(&args).map_err(|e| e.to_string()))
                    .map_err(Into::into);
            }
            #[cfg(not(feature = "parallel"))]
            return Err("multiple CPU threads require --features parallel".into());
        }
    }
    run(&args)
}

fn main() -> ExitCode {
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("moenet-reference: {e}. See --help");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_limits_before_loading() {
        assert_eq!(budget("1").unwrap(), 1 << 20);
        assert!(budget("0").is_err());
        assert!(budget(&u64::MAX.to_string()).is_err());
        assert_eq!(prompt("0,262143", 2, 3).unwrap(), [0, 262143]);
        for bad in ["", "1,", "-1", "2,,3", "262144", "0,1,2"] {
            assert!(prompt(bad, 2, 3).is_err());
        }
        assert!(prompt("1", 0, 3).is_err());
        assert!(prompt("1", usize::MAX, 3).is_err());
    }

    #[test]
    fn tile_reader_preserves_rows_and_rejects_truncation_and_overflow() {
        let bytes = [1f32, -2., 3., 4.].map(f32::to_le_bytes).concat();
        let mut input = bytes.as_slice();
        assert_eq!(read_tile(&mut input, 2, 1).unwrap(), [1., -2.]);
        assert_eq!(read_tile(&mut input, 2, 2).unwrap(), [3., 4.]);
        assert!(read_tile(&mut input, 2, 0).unwrap().is_empty());
        assert!(read_tile(&mut &bytes[1..], 2, 2).is_err());
        assert!(read_tile(&mut &bytes[..], 2, 0).is_err());
    }
}
