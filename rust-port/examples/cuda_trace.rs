//! Run a full mapped target against CUDA experts. `local` runs in process,
//! `wire` uses TCP loopback, `process` starts a CUDA worker on private OS
//! pipes, and `split` assigns IDs 0..256 to the CPU and 256..512 to that child.
//!
//! For an externally managed worker, connect binary stdin/stdout to a trusted
//! mutually authenticated and confidential channel with deadlines. For example,
//! `cuda_trace nano worker-stdio 0 2048 8 SHA256 0 1 MODEL.gguf` serves every
//! routed bank. Use `worker-split-stdio` for the upper half. Supply all three
//! Flash paths in order. The fields `0 1` are fixed placeholders. Bind the
//! corresponding coordinator's `Remote::new` to the same digest, GGML profile,
//! family and a fresh nonzero MOENET_WORKER_EPOCH per external connection.
//! The CLI defaults to epoch 1 for isolated local pipes. Keep stderr separate,
//! close the write side to finish, and require a successful worker exit.
//! For a separate coordinator use `coordinator-stdio` or
//! `coordinator-split-stdio`. Supply MOENET_WORKER_EPOCH on both sides
//! and a fresh private MOENET_LOGITS_FILE path on the coordinator.
//! Each host opens its own files. Only worker frames cross the channel.
//! MOENET_CUDA_ROWS chooses 1..16 contiguous tokens per decode call (default
//! 1). Every position is written. MOENET_CUDA_KERNEL selects grouped, direct
//! or auto (default). The numerical profile is unchanged.
//! No listener is opened by any stdio mode. `load_ns` for process modes
//! includes child spawn. Worker initialization may overlap the first decode
//! and is also reported separately as `worker_load_ns`.
//! Supply the authenticated digest for previously verified, immutable shards.
//! This example does not hash the checkpoints as part of the timed trace.
//! Discard all output if the process exits unsuccessfully.
#[path = "../trace_tile.rs"]
mod trace_tile;

use moenet_reference::{
    cuda::{Cuda, Kernel},
    execution::{loopback, serve, Executor, Remote},
    expert_wire::{Profile, Session},
    gguf::Gguf,
    load::Limits,
    CpuPool, ExpertRead, Family, Pool, Result, Target,
};
use std::{
    collections::BTreeMap,
    ffi::OsString,
    io::{self, IsTerminal, Read, Write},
    path::Path,
    process::{Child, Command, ExitCode, Stdio},
    sync::Arc,
    time::Instant,
};

const USAGE:&str="cuda_trace <nano|flash> <local|wire|process|split|worker-stdio|worker-split-stdio|coordinator-stdio|coordinator-split-stdio> <device> <gpu-MiB> <threads> <sha256-hex> <ids-CSV> <passes> <files...>";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Local,
    Wire,
    Process,
    Split,
    Worker,
    SplitWorker,
    Coordinator,
    SplitCoordinator,
}

impl Mode {
    fn split(self) -> bool {
        matches!(
            self,
            Self::Split | Self::SplitWorker | Self::SplitCoordinator
        )
    }
    fn coordinator(self) -> bool {
        matches!(self, Self::Coordinator | Self::SplitCoordinator)
    }
    fn worker(self) -> bool {
        matches!(self, Self::Worker | Self::SplitWorker)
    }
    fn label(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Wire => "wire",
            Self::Process | Self::Worker => "process",
            Self::Split | Self::SplitWorker => "split",
            Self::Coordinator => "coordinator-stdio",
            Self::SplitCoordinator => "coordinator-split-stdio",
        }
    }
}

struct Pipes<R, W> {
    reader: R,
    writer: W,
}
impl<R: Read, W> Read for Pipes<R, W> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.reader.read(buf)
    }
}
impl<R, W: Write> Write for Pipes<R, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.writer.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

struct Run<'a> {
    session: Session,
    mode: Mode,
    ordinal: u32,
    budget: u64,
    threads: usize,
    ids: Vec<u32>,
    passes: usize,
    paths: &'a [OsString],
}
impl<'a> Run<'a> {
    fn parse(args: &'a [OsString]) -> Result<Self> {
        let [family, transport, device, gpu_mib, threads, digest, ids, passes, paths @ ..] = args
        else {
            return Err(USAGE.into());
        };
        let family = match family.to_str() {
            Some("nano") if paths.len() == 1 => Family::Nano,
            Some("flash") if paths.len() == 3 => Family::Flash,
            _ => {
                return Err(
                    "expected nano with one shard or flash with three ordered shards".into(),
                )
            }
        };
        let mode = match transport.to_str() {
            Some("local") => Mode::Local,
            Some("wire") => Mode::Wire,
            Some("process") => Mode::Process,
            Some("split") => Mode::Split,
            Some("worker-stdio") => Mode::Worker,
            Some("worker-split-stdio") => Mode::SplitWorker,
            Some("coordinator-stdio") => Mode::Coordinator,
            Some("coordinator-split-stdio") => Mode::SplitCoordinator,
            _ => return Err(USAGE.into()),
        };
        let ordinal = device
            .to_str()
            .and_then(|s| s.parse().ok())
            .ok_or("invalid CUDA ordinal")?;
        let budget = gpu_mib
            .to_str()
            .and_then(|s| s.parse::<u64>().ok())
            .and_then(|n| n.checked_mul(1 << 20))
            .filter(|n| *n > 0)
            .ok_or("invalid GPU budget")?;
        let threads = threads
            .to_str()
            .and_then(|s| s.parse().ok())
            .filter(|n| *n > 0)
            .ok_or("invalid CPU thread count")?;
        let passes = passes
            .to_str()
            .and_then(|s| s.parse().ok())
            .filter(|n| (1..=16).contains(n))
            .ok_or("expected 1..16 passes")?;
        let hex = digest
            .to_str()
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or("expected 64 hex digest digits")?;
        let mut digest = [0; 32];
        for (i, b) in digest.iter_mut().enumerate() {
            *b = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).map_err(|_| "invalid digest")?;
        }
        let session = Session {
            family,
            profile: Profile::Ggml,
            digest,
            epoch: 1,
        };
        let capacity = family.config().capacity;
        let mut tokens = Vec::new();
        for field in ids.to_str().ok_or("expected token CSV")?.split(',') {
            let id = field.parse::<u32>().map_err(|_| "invalid forced token")?;
            if id >= 262144 || tokens.len() >= capacity {
                return Err("token or context out of range".into());
            }
            tokens.push(id);
        }
        if mode.worker() && (ids.to_str() != Some("0") || passes != 1) {
            return Err("worker mode requires fixed 0 1 placeholders".into());
        }
        Ok(Self {
            session,
            mode,
            ordinal,
            budget,
            threads,
            ids: tokens,
            passes,
            paths,
        })
    }

    fn open(&self) -> Result<Vec<Gguf>> {
        self.paths
            .iter()
            .map(|path| {
                #[cfg(windows)]
                let gguf = Gguf::open_mapped(Path::new(path));
                #[cfg(not(windows))]
                let gguf = Gguf::open(Path::new(path));
                gguf.map_err(|_| "failed to open a checkpoint shard".to_string())
            })
            .collect()
    }

    fn worker_args(&self) -> Vec<OsString> {
        let family = match self.session.family {
            Family::Nano => "nano",
            Family::Flash => "flash",
        };
        let mode = if self.mode.split() {
            "worker-split-stdio"
        } else {
            "worker-stdio"
        };
        let digest: String = self
            .session
            .digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        // Whitelist the worker settings. Forced IDs and repeat counts stay on
        // the coordinator. The checkpoint files must already exist locally.
        let mut args = vec![
            family.into(),
            mode.into(),
            self.ordinal.to_string().into(),
            (self.budget >> 20).to_string().into(),
            self.threads.to_string().into(),
            digest.into(),
            "0".into(),
            "1".into(),
        ];
        args.extend_from_slice(self.paths);
        args
    }

    fn spawn(&self) -> Result<(Child, Arc<dyn Executor>)> {
        let mut command =
            Command::new(std::env::current_exe().map_err(|_| "cannot find worker executable")?);
        command
            .args(self.worker_args())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        let mut child = command.spawn().map_err(|_| "cannot launch expert worker")?;
        let (writer, reader) = match (child.stdin.take(), child.stdout.take()) {
            (Some(writer), Some(reader)) => (writer, reader),
            partial => {
                drop(partial);
                let _ = child.wait();
                return Err("cannot bind worker pipes".into());
            }
        };
        let remote = Remote::new(Pipes { reader, writer }, self.session);
        Ok((child, Arc::new(remote)))
    }

    fn open_gpu(&self) -> Result<Cuda> {
        let first = if self.mode.split() { 256 } else { 0 };
        let grants = self
            .session
            .family
            .routed()
            .iter()
            .map(|&b| (b, (first..512).collect()))
            .collect();
        let kernel = match std::env::var("MOENET_CUDA_KERNEL").as_deref() {
            Ok("direct") => Kernel::Direct,
            Ok("grouped") => Kernel::Grouped,
            Ok("auto") | Err(std::env::VarError::NotPresent) => Kernel::Auto,
            _ => return Err("expected auto, direct or grouped CUDA kernel".into()),
        };
        Cuda::checkpoint_with_kernel(
            self.session,
            self.open()?,
            self.ordinal,
            self.budget,
            grants,
            kernel,
        )
    }

    fn report_device(&self, gpu: &Cuda) -> Result<()> {
        let (major, minor) = gpu.capability()?;
        eprintln!("kernel,sm_{major}{minor},{:?}", gpu.kernel()?);
        eprintln!(
            "cuda,{:?},{},{},{},{}",
            self.session.family,
            self.mode.label(),
            self.ordinal,
            self.threads,
            gpu.device_name()?
        );
        Ok(())
    }

    fn worker(&self) -> Result<()> {
        if io::stdin().is_terminal() || io::stdout().is_terminal() {
            return Err("worker requires private binary pipes".into());
        }
        let start = Instant::now();
        let gpu = self.open_gpu()?;
        self.report_device(&gpu)?;
        eprintln!("worker_load_ns,{}", start.elapsed().as_nanos());
        serve(
            Pipes {
                reader: io::stdin().lock(),
                writer: io::stdout().lock(),
            },
            &gpu,
        )?;
        eprintln!("cuda_cumulative,worker,{:?}", gpu.stats()?);
        Ok(())
    }

    fn execute(&self) -> Result<()> {
        if io::stdout().is_terminal() {
            return Err("redirect binary logits to a file".into());
        }
        let family = self.session.family;
        let d = family.config();
        let limits = Limits {
            capacity: d.capacity,
            max_rows: d.max_rows,
            max_rollback: d.max_rollback,
            max_bytes: match family {
                Family::Nano => 16384,
                Family::Flash => 42000,
            } << 20,
        };
        let start = Instant::now();
        let target = Target::streamed_with(family, self.open()?, limits, ExpertRead::Serial)?
            .with_overlap(true)?
            .with_page_budget(0)?
            .with_ggml_products()?;
        let loaded = Instant::now();
        if self.mode.coordinator() {
            if io::stdin().is_terminal() {
                return Err("coordinator requires private binary pipes".into());
            }
            let endpoint = Remote::new(
                Pipes {
                    reader: io::stdin(),
                    writer: io::stdout(),
                },
                self.session,
            );
            return self.trace(
                target,
                Arc::new(endpoint),
                None,
                [start, loaded, Instant::now()],
            );
        }
        if matches!(self.mode, Mode::Process | Mode::Split) {
            let (mut child, exec) = self.spawn()?;
            // The entire target and every remote clone are owned by trace.
            // Returning from it drops the pipe writer before we wait, even
            // when binding, decode, or writing the trace failed.
            let result = self.trace(target, exec, None, [start, loaded, Instant::now()]);
            let status = child.wait().map_err(|_| "cannot reap expert worker")?;
            if !status.success() {
                return Err("CUDA worker failed, discard trace".into());
            }
            return result;
        }
        let gpu = Arc::new(self.open_gpu()?);
        let ready = Instant::now();
        let exec: Arc<dyn Executor> = if self.mode == Mode::Wire {
            loopback(gpu.clone())?
        } else {
            gpu.clone()
        };
        self.trace(target, exec, Some(&gpu), [start, loaded, ready])
    }

    fn trace(
        &self,
        target: Target,
        exec: Arc<dyn Executor>,
        gpu: Option<&Cuda>,
        [start, loaded, ready]: [Instant; 3],
    ) -> Result<()> {
        let mut out: Box<dyn Write> = if self.mode.coordinator() {
            // stdout carries only MEW1. A failed run leaves an untrusted
            // partial trace. Never truncate a checkpoint or previous run.
            let path = std::env::var_os("MOENET_LOGITS_FILE")
                .ok_or("missing private coordinator output")?;
            Box::new(std::fs::File::create_new(path).map_err(|_| "cannot create trace")?)
        } else {
            Box::new(io::stdout().lock())
        };
        let pools = self
            .session
            .family
            .routed()
            .iter()
            .map(|&b| {
                let pool = if self.mode.split() {
                    Pool::suffix(256)?.on(1, exec.clone())?
                } else {
                    Pool::whole(512)?.on(0, exec.clone())?
                };
                Ok((b, pool))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let mut target = target.with_experts(self.session, pools)?;
        drop(exec);
        let bound = Instant::now();
        if let Some(gpu) = gpu {
            self.report_device(gpu)?;
        }
        eprintln!(
            "load_ns,{},{},{}",
            (loaded - start).as_nanos(),
            (ready - loaded).as_nanos(),
            (bound - ready).as_nanos()
        );
        let tile = match std::env::var("MOENET_CUDA_ROWS") {
            Ok(value) => value
                .parse::<usize>()
                .ok()
                .filter(|n| (1..=16).contains(n))
                .ok_or("expected 1..16 CUDA rows")?,
            Err(std::env::VarError::NotPresent) => 1,
            Err(_) => return Err("invalid CUDA rows".into()),
        };
        eprintln!("tile_rows,{tile}");
        let capacity = target.segment().config().capacity;
        let mut raw = Vec::with_capacity(262144 * 4 * tile);
        for pass in 0..self.passes {
            if pass > 0 {
                target.reset()
            }
            eprintln!("pass,{pass}");
            let mut pos = 0;
            while pos < self.ids.len() {
                let (end, values) = trace_tile::next(pos, self.ids.len(), tile, capacity)
                    .ok_or("invalid decode tile")?;
                let (logits, p) = target.profile_logits(&self.ids[pos..end])?;
                if target.segment().end() != end {
                    return Err("unexpected decode position".into());
                }
                if logits.len() != values {
                    return Err("unexpected vocabulary length".into());
                }
                eprintln!("decode_ns,{pos},{}", p.total.as_nanos());
                eprintln!(
                    "components,{pos},{},{},{},{},{}",
                    p.matrices,
                    p.bytes_read,
                    p.expert_reads.as_nanos(),
                    p.expert_products.as_nanos(),
                    p.head.as_nanos()
                );
                raw.clear();
                raw.extend(logits.into_iter().flat_map(f32::to_le_bytes));
                out.write_all(&raw)
                    .map_err(|_| "failed to write binary trace")?;
                pos = end;
            }
            if let Some(gpu) = gpu {
                eprintln!("cuda_cumulative,{pass},{:?}", gpu.stats()?);
            }
        }
        drop(target);
        out.flush()
            .map_err(|_| "failed to flush binary trace".into())
    }
}

fn run() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    let mut config = Run::parse(&args)?;
    if config.mode.worker()
        || config.mode.coordinator()
        || matches!(config.mode, Mode::Process | Mode::Split)
    {
        if let Some(epoch) = std::env::var_os("MOENET_WORKER_EPOCH") {
            config.session.epoch = epoch
                .to_str()
                .and_then(|v| v.parse().ok())
                .filter(|n| *n > 0)
                .ok_or("invalid worker epoch")?;
        } else if config.mode.coordinator() {
            return Err("an external coordinator requires MOENET_WORKER_EPOCH".into());
        }
        if config.mode.worker() {
            return config.worker();
        }
    }
    CpuPool::new(config.threads)?.run(|| config.execute())
}
fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("cuda_trace: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preflight_rejects_bad_settings_before_device_access() {
        let mut args = [
            "nano",
            "local",
            "0",
            "2048",
            "8",
            &"aF".repeat(32),
            "0,262143",
            "2",
            "unused",
        ]
        .map(OsString::from)
        .to_vec();
        let cfg = Run::parse(&args).unwrap();
        assert_eq!(cfg.session.digest, [0xaf; 32]);
        assert_eq!(cfg.budget, 2u64 << 30);
        assert_eq!(cfg.ids, [0, 262143]);
        for (i, bad) in [
            (0, "flash"),
            (1, "remote"),
            (2, "-1"),
            (3, "18446744073709551615"),
            (4, "0"),
            (5, "a"),
            (6, "1,"),
            (6, "262144"),
            (7, "17"),
        ] {
            let mut invalid = args.clone();
            invalid[i] = bad.into();
            assert!(Run::parse(&invalid).is_err());
        }
        args[0] = "flash".into();
        args[1] = "wire".into();
        args.extend([OsString::from("part2"), OsString::from("part3")]);
        assert!(Run::parse(&args).unwrap().mode == Mode::Wire);
        for (mode, worker) in [
            ("process", "worker-stdio"),
            ("split", "worker-split-stdio"),
            ("coordinator-stdio", "worker-stdio"),
            ("coordinator-split-stdio", "worker-split-stdio"),
        ] {
            args[1] = mode.into();
            let c = Run::parse(&args).unwrap();
            let child = c.worker_args();
            let w = Run::parse(&child).unwrap();
            assert_eq!(child[1].to_str(), Some(worker));
            assert_eq!(w.ids, [0]);
            assert_eq!(w.passes, 1);
            assert!(w.session == c.session);
            assert_eq!(w.paths, c.paths);
            assert_eq!(w.budget, c.budget);
            assert!(w.mode.worker());
            assert_eq!(w.mode.split(), c.mode.split());
            args[1] = worker.into();
            assert!(Run::parse(&args).is_err());
        }
    }
}
