//! Standalone, resident HIP operator with the cuda_experts binary fixture ABI.
mod hip;

use std::{
    ffi::OsString,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::PathBuf,
    time::Instant,
};
type Result<T> = std::result::Result<T, String>;
const USAGE: &str = "moenet-hip-experts nano|flash matrix|dot ROWS USED EXPERTS WARM_RUNS INPUT OUTPUT [DEVICE [mxfp4|q8_0|f16]]";

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| format!("fixture I/O: {}", e.kind()))
}

#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Format {
    Mx = 17,
    Q8 = 34,
    F16 = 64,
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    k: usize,
    n: usize,
    rows: usize,
    used: usize,
    experts: usize,
    format: Format,
    matrix: bool,
}
impl Shape {
    fn jobs(self) -> usize {
        self.rows * self.used
    }
    fn bytes(self) -> usize {
        self.k * self.n / 32 * self.format as usize
    }
    fn bank(self) -> usize {
        2 * self.experts * self.bytes()
    }
    fn tail(self) -> usize {
        4 * self.rows * (self.k + self.used)
    }
    fn validate_matrix(self, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.bytes() {
            return Err("wrong matrix size".into());
        }
        let bad_half = |b: &[u8]| b[1] & 0x7c == 0x7c;
        let invalid = match self.format {
            Format::Mx => bytes
                .chunks_exact(17)
                .any(|b| b[0] < 2 && b[1..].iter().any(|v| v & 0x77 != 0)),
            Format::Q8 => bytes.chunks_exact(34).any(bad_half),
            Format::F16 => bytes.chunks_exact(2).any(bad_half),
        };
        if invalid {
            return Err("invalid HIP scale or nonfinite weight".into());
        }
        Ok(())
    }
}

struct Args {
    shape: Shape,
    repeats: usize,
    ordinal: i32,
    input: PathBuf,
    output: PathBuf,
}

impl Args {
    fn parse(args: &[OsString]) -> Result<Self> {
        let [family, mode, rows, used, experts, warm, input, output, rest @ ..] = args else {
            return Err(USAGE.into());
        };
        let (k, n) = match family.to_str() {
            Some("nano") => (768, 4096),
            Some("flash") => (1536, 7168),
            _ => return Err(USAGE.into()),
        };
        let matrix = match mode.to_str() {
            Some("matrix") => true,
            Some("dot") => false,
            _ => return Err(USAGE.into()),
        };
        let number = |s: &OsString, lo: usize, hi: usize| {
            s.to_str()
                .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
                .and_then(|s| s.parse::<usize>().ok())
                .filter(|v| (lo..=hi).contains(v))
                .ok_or_else(|| USAGE.to_owned())
        };
        let rows = number(rows, 1, 16)?;
        let used = number(used, 1, 10)?;
        let experts = number(experts, used, 512)?;
        let repeats = number(warm, 1, 100_000)?;
        let ordinal = rest
            .first()
            .map(|s| number(s, 0, 65535))
            .transpose()?
            .unwrap_or_default() as i32;
        let format = match rest {
            [] | [_] => Format::Mx,
            [_, kind] if kind == "mxfp4" => Format::Mx,
            [_, kind] if kind == "q8_0" => Format::Q8,
            [_, kind] if kind == "f16" => Format::F16,
            _ => return Err(USAGE.into()),
        };
        Ok(Self {
            shape: Shape {
                k,
                n,
                rows,
                used,
                experts,
                format,
                matrix,
            },
            ordinal,
            repeats,
            input: input.into(),
            output: output.into(),
        })
    }
}

// One group per distinct matrix. A row may name each expert once, so the
// admitted row limit is also a bound on the number of slots per group.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Group {
    expert: u32,
    count: u32,
    slots: [u32; 16],
}
const _: () = assert!(size_of::<Group>() == 72);
struct Batch {
    latent: Vec<u8>,
    groups: Vec<Group>,
}
impl Batch {
    fn read(s: Shape, file: &mut File) -> Result<Self> {
        if io(file.metadata())?.len() != (s.bank() + s.tail()) as u64 {
            return Err("wrong fixture length".into());
        }
        io(file.seek(SeekFrom::Start(s.bank() as u64)))?;
        let mut tail = vec![0; s.tail()];
        io(file.read_exact(&mut tail))?;
        io(file.rewind())?;
        Self::parse(s, tail)
    }
    fn parse(s: Shape, mut tail: Vec<u8>) -> Result<Self> {
        if tail.len() != s.tail() {
            return Err("invalid fixture tail".into());
        }
        let ids = tail.split_off(4 * s.rows * s.k);
        finite(&tail)?;
        let mut map = [usize::MAX; 512];
        let mut groups = Vec::with_capacity(s.jobs());
        for (row, words) in ids.chunks_exact(4 * s.used).enumerate() {
            let mut seen = [false; 512];
            for (i, v) in words.chunks_exact(4).enumerate() {
                let id = u32::from_le_bytes(v.try_into().unwrap()) as usize;
                if id >= s.experts || std::mem::replace(&mut seen[id], true) {
                    return Err("invalid expert assignment".into());
                }
                if map[id] == usize::MAX {
                    map[id] = groups.len();
                    groups.push(Group {
                        expert: id as u32,
                        ..Group::default()
                    });
                }
                let group = &mut groups[map[id]];
                group.slots[group.count as usize] = (row * s.used + i) as u32;
                group.count += 1;
            }
        }
        Ok(Self {
            latent: tail,
            groups,
        })
    }
}

fn finite(bytes: &[u8]) -> Result<()> {
    if bytes
        .chunks_exact(4)
        .any(|b| !f32::from_le_bytes(b.try_into().unwrap()).is_finite())
    {
        return Err("nonfinite HIP input or output".into());
    }
    Ok(())
}

#[cfg(any(target_os = "linux", test))]
fn queue_defaults(svm: bool, userptr: bool) -> Option<[(&'static str, &'static str); 2]> {
    (!svm && !userptr).then_some([("HSA_USE_SVM", "0"), ("HSA_USERPTR_FOR_PAGED_MEM", "0")])
}

#[cfg(target_os = "linux")]
fn prepare_queues() -> Result<()> {
    use std::os::unix::process::CommandExt;
    // Re-exec once, with the whole pair in the new environment. No HIP
    // library or worker threads exist yet. An empty explicit value counts.
    if let Some(pair) = queue_defaults(
        std::env::var_os("HSA_USE_SVM").is_some(),
        std::env::var_os("HSA_USERPTR_FOR_PAGED_MEM").is_some(),
    ) {
        let e = std::process::Command::new(io(std::env::current_exe())?)
            .args(std::env::args_os().skip(1))
            .envs(pair)
            .exec();
        return Err(format!("HIP queue setup failed: {}", e.kind()));
    }
    Ok(())
}

fn main() -> Result<()> {
    #[cfg(target_os = "linux")]
    prepare_queues()?;
    let a = Args::parse(&std::env::args_os().skip(1).collect::<Vec<_>>())?;
    let mut file = io(File::open(&a.input))?;
    let batch = Batch::read(a.shape, &mut file)?;
    let begin = Instant::now();
    let gpu = hip::Operator::load(a.shape, a.ordinal, &mut file)?;
    let load = begin.elapsed().as_nanos();
    let run = || -> Result<_> {
        let start = Instant::now();
        let out = gpu.run(&batch)?;
        Ok((out, start.elapsed().as_nanos()))
    };
    let (first, first_ns) = run()?;
    finite(&first)?;
    let mut timings = Vec::with_capacity(a.repeats);
    for _ in 0..a.repeats {
        let (out, ns) = run()?;
        if out != first {
            return Err("warm replay changed product bits".into());
        }
        timings.push(ns);
    }
    let mut output = io(File::create_new(a.output))?;
    io(output.write_all(&first))?;
    io(output.flush())?;
    println!("load_ns,{load}\nfirst_ns,{first_ns}");
    for (i, ns) in timings.iter().enumerate() {
        println!("warm_ns,{i},{ns}")
    }
    Ok(())
}

#[cfg(test)]
mod tests;
