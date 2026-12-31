//! Intel Arc Pro expert-pair oracle. No CPU implementation or fallback.
mod api;
mod plan;
mod xmx;

use plan::Case;
use std::{fs::File, io::Write, time::Instant};

type Result<T> = std::result::Result<T, String>;
const USAGE:&str="moenet-intel-experts nano|flash matrix|direct ROWS USED EXPERTS WARM_RUNS INPUT OUTPUT [DEVICE [mxfp4|q8_0|f16]]";

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        println!("{USAGE}");
        return Ok(());
    }
    let case = Case::parse(&args)?;
    let (mut bank, x, ids) = case.read()?;
    let start = Instant::now();
    let engine = xmx::Engine::load(&case, &ids, &mut bank)?;
    let load = start.elapsed().as_nanos();
    let start = Instant::now();
    let first = engine.execute(&x)?;
    let cold = start.elapsed().as_nanos();
    let mut times = Vec::with_capacity(case.repeats);
    for _ in 0..case.repeats {
        let start = Instant::now();
        let values = engine.execute(&x)?;
        times.push(start.elapsed().as_nanos());
        if first != values {
            return Err("Intel GPU replay changed output bits".into());
        }
    }
    let mut file = File::create_new(&case.output).map_err(|_| "need a fresh output path")?;
    file.write_all(&first)
        .and_then(|_| file.flush())
        .map_err(|_| "cannot write product")?;
    println!("load_ns,{load}\nfirst_ns,{cold}");
    for (i, t) in times.into_iter().enumerate() {
        println!("warm_ns,{i},{t}")
    }
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::FAILURE
        }
    }
}
