//! Resident Metal expert comparison. A run has no CPU fallback.
#[cfg(any(test, target_os = "macos"))]
mod fixture;
#[cfg(target_os = "macos")]
mod metal;

const USAGE: &str = "moenet-metal-experts nano|flash matrix|direct ROWS USED EXPERTS WARM_RUNS INPUT OUTPUT [0 [mxfp4|q8_0|f16]]";

#[cfg(target_os = "macos")]
fn run() -> Result<(), String> {
    use fixture::{Case, JobMap};
    use std::{fs::File, io::Write, time::Instant};
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let case = Case::parse(&args)?;
    let (mut source, inputs, ids) = case.read()?;
    let map = JobMap::new(&case, &ids)?;
    let start = Instant::now();
    let mut engine = metal::Engine::load(&case, &map, &mut source)?;
    let load = start.elapsed().as_nanos();
    let start = Instant::now();
    let first = engine.execute(&inputs)?;
    let first_ns = start.elapsed().as_nanos();
    let mut times = Vec::with_capacity(case.repeats);
    for _ in 0..case.repeats {
        let start = Instant::now();
        let values = engine.execute(&inputs)?;
        times.push(start.elapsed().as_nanos());
        if first != values {
            return Err("Metal warm replay changed output bits".into());
        }
    }
    eprintln!("metal layout={:?} weights={:?} rows={} used={} experts={} k={} n={} group_width={} groups={} device=0",
        case.mode,case.dtype,case.rows,case.used,case.experts,case.k,case.n,map.width,map.groups.len());
    let mut file =
        File::create_new(&case.output).map_err(|_| "cannot create a fresh product file")?;
    file.write_all(&first)
        .and_then(|_| file.flush())
        .map_err(|_| "product write failed")?;
    println!("load_ns,{load}\nfirst_ns,{first_ns}");
    for (i, ns) in times.into_iter().enumerate() {
        println!("warm_ns,{i},{ns}");
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn run() -> Result<(), String> {
    Err("requires macOS with a real unified Apple GPU".into())
}

fn main() -> std::process::ExitCode {
    if std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == "--help")
    {
        println!("{USAGE}");
        return std::process::ExitCode::SUCCESS;
    }
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::FAILURE
        }
    }
}
