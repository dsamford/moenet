//! Coverage lines of launches without the driver. The text digest is filled
//! in from the built modules by whoever collects the lines.
use cuda::{lanes::Start, memory::Region};
use std::{io::Write, sync::atomic::Ordering::Relaxed};

pub fn passed(case: &str, s: &Start, regions: &[Region]) {
    let Some(path) = std::env::var_os("MOENET_BOUNDS_LOG") else {
        return;
    };
    let buffers = regions.iter().filter(|r| r.high.load(Relaxed) > 0).map(|r| {
        let access = match (r.read.load(Relaxed), r.wrote.load(Relaxed)) {
            (true, true) => "rw",
            (true, _) => "r",
            _ => "w",
        };
        let last = r.high.load(Relaxed) - 1;
        serde_json::json!({"name": r.label, "bytes": r.end - r.start, "last": last, "access": access})
    });
    let line = serde_json::json!({
        "maker": "cuda", "method": "cpu", "kernel": s.name, "case": case,
        "settings": "direct launch", "side": "both", "launches": 1, "groups": s.groups,
        "threads": s.threads, "buffers": buffers.collect::<Vec<_>>(),
        "local_bytes": s.shared, "result": "pass",
        "commit": std::env::var("MOENET_BOUNDS_COMMIT").unwrap_or_default(),
    });
    let mut file = std::fs::File::options()
        .create(true)
        .append(true)
        .open(path)
        .expect("bounds log");
    writeln!(file, "{line}").expect("bounds log");
}
