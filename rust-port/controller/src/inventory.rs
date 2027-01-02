//! Which cards this computer has, and a ready offer file for them.
use crate::{crypto, offer, Result};
use serde_json::{json, Value};
use std::{
    fs::{File, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
};

/// The engine's names for the makers' drivers.
const BACKENDS: [&str; 4] = ["cuda", "hip", "intel", "metal"];
/// So many numbers in a row without a usable card end the search. An old card
/// before a usable one, or one without kernels here, isn't the end.
const GAP: usize = 3;
const MOST: usize = 16;
/// Less memory than this isn't worth a place in the offer: about one layer
/// with its states.
const SMALL: u64 = 4096;
const CAPACITY: u32 = 65536;

#[derive(Debug, PartialEq)]
struct Found {
    backend: &'static str,
    index: usize,
    product: String,
    pci: Option<String>,
    free_mib: Option<u64>,
}

impl Found {
    fn new(backend: &'static str, index: usize, v: &Value) -> Option<Self> {
        let product: String = v["product"].as_str()?.into();
        let pci = v["pci"].as_str().filter(|p| !p.is_empty()).map(String::from);
        Some(Self { backend, index, product, pci, free_mib: v["free"].as_u64().map(|n| n >> 20) })
    }

    /// What is free now, without the part that `offer` always leaves.
    fn budget(&self) -> Option<u64> {
        self.free_mib.map(|n| n.saturating_sub(offer::HEADROOM >> 20) / 256 * 256)
    }

    /// Why the file doesn't name it.
    fn unfit(&self) -> Option<&'static str> {
        match (&self.pci, self.budget()) {
            (None, _) => Some("its driver tells no address, which an offer needs"),
            (_, None) => Some("its driver doesn't tell its free memory"),
            (_, Some(n)) if n < SMALL => Some("too little free memory"),
            _ => None,
        }
    }

    fn line(&self) -> String {
        let mib = |n: Option<u64>| n.map_or("unknown".into(), |n| format!("{n} MiB"));
        let end = self.unfit().map(|why| format!(", not in the file: {why}")).unwrap_or_default();
        format!("{} {}: {}, {}, {} free, suggested budget {}{end}", self.backend, self.index, self.product, self.pci.as_deref().unwrap_or("no address"), mib(self.free_mib), mib(self.budget()))
    }

    fn device(&self) -> Value {
        json!({"backend": self.backend, "index": self.index, "product": self.product, "pci": self.pci, "budget_mib": self.budget()})
    }
}

/// What a failed look at a number means. None: nothing worth telling.
fn reason(why: &str) -> Option<&str> {
    let absent = ["(100)", "(101)", "was not found", "requested Apple GPU", "requires a real Apple GPU"];
    (!absent.iter().any(|a| why.contains(a))).then_some(why)
}

/// Each look is an engine of its own, so a driver's fault ends only that one.
async fn search(engine: &Path) -> (Vec<Found>, Vec<String>) {
    let (mut found, mut notes) = (vec![], vec![]);
    for backend in BACKENDS {
        let (mut misses, mut before) = (0, String::new());
        for index in 0..MOST {
            match offer::probe(engine, backend, index).await {
                Ok(v) => {
                    misses = 0;
                    match Found::new(backend, index, &v) {
                        Some(f) => found.push(f),
                        None => notes.push(format!("{backend} {index}: unexpected answer from the engine")),
                    }
                }
                Err(e) => {
                    misses += 1;
                    let why = e.to_string();
                    if why.contains("was not built") {
                        notes.push(format!("{backend}: this engine is built without it"));
                        break;
                    }
                    if let Some(why) = reason(&why).filter(|w| *w != before) {
                        notes.push(format!("{backend} {index}: {why}"));
                    }
                    before = why;
                    if misses == GAP {
                        break;
                    }
                }
            }
        }
    }
    (found, notes)
}

/// An eighth of the memory for waiting batches, at most as in the README.
fn waiting(memory_mib: Option<u64>) -> u64 {
    memory_mib.map_or(4096, |m| (m / 8 / 256 * 256).clamp(1024, 8192))
}

#[cfg(target_os = "linux")]
fn memory() -> Option<u64> {
    let all = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: u64 = all.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.trim().strip_suffix(" kB")?.parse().ok()?;
    Some(kib >> 10)
}

#[cfg(all(unix, not(target_os = "linux")))]
fn memory() -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse::<u64>().ok().map(|b| b >> 20)
}

#[cfg(windows)]
fn memory() -> Option<u64> {
    let root = std::env::var_os("SystemRoot")?;
    let out = std::process::Command::new(Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
        .args(["-NoProfile", "-NonInteractive", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse::<u64>().ok().map(|b| b >> 20)
}

fn digest(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut sha = Sha256::new();
    let mut file = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let mut buf = vec![0; 4 << 20];
    loop {
        match std::io::Read::read(&mut file, &mut buf)? {
            0 => return Ok(crypto::hex(&sha.finalize())),
            n => sha.update(&buf[..n]),
        }
    }
}

/// The largest first, because an offer has a limit. Then their usual order.
fn chosen(found: &[Found]) -> Vec<&Found> {
    let mut all: Vec<(usize, &Found)> = found.iter().enumerate().filter(|(_, f)| f.unfit().is_none()).collect();
    all.sort_by_key(|(i, f)| (std::cmp::Reverse(f.budget()), *i));
    all.truncate(offer::CARDS);
    all.sort_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, f)| f).collect()
}

/// A new file, never an old one. Only its owner can read it.
fn create(path: &Path, text: &str) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path).map_err(|e| match e.kind() {
        ErrorKind::AlreadyExists => exists(path),
        _ => format!("cannot write {}: {e}", path.display()),
    })?;
    let done = file.write_all(text.as_bytes()).and_then(|()| file.sync_all());
    if let Err(e) = done {
        drop(file);
        let _ = std::fs::remove_file(path);
        return Err(format!("cannot write {}: {e}", path.display()).into());
    }
    Ok(())
}

fn exists(path: &Path) -> String {
    format!("{} exists already and stays as it is. Name another file", path.display())
}

/// The list as text. With `to`, also writes an offer for this model file.
pub async fn run(engine: &Path, to: Option<(PathBuf, PathBuf)>) -> Result<String> {
    if !engine.is_file() {
        return Err(format!("there is no engine {}", engine.display()).into());
    }
    if let Some((model, file)) = &to {
        // Before the long checksum.
        if file.symlink_metadata().is_ok() {
            return Err(exists(file).into());
        }
        if !model.is_file() {
            return Err(format!("there is no model {}", model.display()).into());
        }
    }
    let (found, notes) = search(engine).await;
    let mut text: Vec<String> = found.iter().map(Found::line).collect();
    if found.is_empty() {
        text.push("no usable card found".into());
    }
    text.extend(notes.into_iter().map(|n| format!("note: {n}")));
    let Some((model, file)) = to else { return Ok(text.join("\n")) };
    let cards = chosen(&found);
    if cards.is_empty() {
        return Err(format!("{}\nno file written", text.join("\n")).into());
    }
    eprintln!("moenet_waiting,the model file's checksum takes a while");
    let (e, m) = (engine.to_path_buf(), model.clone());
    let (engine_sha, model_sha) = tokio::task::spawn_blocking(move || Ok::<_, crate::Error>((digest(&e)?, digest(&m)?))).await??;
    let offer = json!({
        "engine": {"file": engine, "sha256": engine_sha},
        "model": {"file": model, "sha256": model_sha},
        "device": cards.iter().map(|f| f.device()).collect::<Vec<_>>(),
        "capacity": CAPACITY,
        "available_mib": waiting(memory()),
    });
    // The same check as at the start of `work`.
    serde_json::from_value::<offer::Allowed>(offer.clone())?.check()?;
    create(&file, &format!("{}\n", serde_json::to_string_pretty(&offer)?))?;
    let fit = found.iter().filter(|f| f.unfit().is_none()).count();
    if fit > cards.len() {
        text.push(format!("note: an offer has at most {} cards, so the file names the largest ones", offer::CARDS));
    }
    text.push(format!("Wrote {}. Every session uses all cards in it, so delete those that you want to keep for yourself. Check the limits, then start `moenet-net work --state DIR --offer {}`", file.display(), file.display()));
    Ok(text.join("\n"))
}

#[cfg(test)]
#[path = "inventory_tests.rs"]
mod tests;
