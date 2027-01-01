//! Direct Rust GPU worker. No Moenet library or system compiler at runtime.
#[macro_use]
#[path = "../../log_line.rs"]
mod log_line;
#[cfg(feature = "bounds")]
mod bounds_check;
#[cfg(feature = "cuda")]
mod cuda;
// The proof statement and executable use the same remainder expression.
mod arena_map;
#[allow(clippy::manual_is_multiple_of)]
#[path = "../../device_bounds.rs"]
mod device_bounds;
mod driver;
#[path = "../../native-worker/src/lifetime.rs"]
mod lifetime;
#[cfg(feature = "qualification")]
mod long;
#[path = "../../matrix_bounds.rs"]
mod matrix_bounds;
mod prefill;
mod private;
mod reach;
#[cfg(feature = "qualification")]
mod resident_check;
mod stage;
#[cfg(all(feature = "cuda", feature = "qualification"))]
mod step_check;
include!("../../file_runner.rs");

#[cfg(test)]
mod context_tests;

fn main() -> Result<()> {
    lifetime::start()?;
    #[cfg(feature = "hip")]
    {
        moenet_accelerator::set_hip_cancel_check(lifetime::cancelled);
        moenet_accelerator::enable_hip_worker_watchdog();
    }
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    match args.as_slice() {
        #[cfg(feature = "bounds")]
        [cmd, model, widths @ ..] if cmd == "bounds" && widths.len() < 2 => {
            bounds_check::run(Path::new(model), widths.first().map(String::as_str))
        }
        [cmd, plan] if cmd=="prefill" => prefill::serve(Path::new(plan)),
        #[cfg(feature = "qualification")]
        [cmd,eager,paged,dir] if cmd=="resident-check"=>resident_check::run(Path::new(eager),Path::new(paged),Path::new(dir)),
        // Grows with every change of the messages between two engines.
        [cmd] if cmd == "version" => {
            println!("{}", serde_json::json!({"session":2}));
            Ok(())
        }
        [cmd] if cmd == "reach" => reach::run(),
        [cmd, config] if cmd == "serve" => stage::serve::run(Path::new(config)),
        [cmd,plan,out] if cmd=="generate"=>stage::generate::run(Path::new(plan),Path::new(out)),
        #[cfg(feature="qualification")]
        [cmd,plan,dir] if cmd=="long"=>long::run(Path::new(plan),Path::new(dir)),
        #[cfg(feature="qualification")]
        [cmd, plan,input,out,repeats] if cmd=="draft-check" => stage::draft::check(Path::new(plan),Path::new(input),Path::new(out),repeats),
        [cmd, plan] if cmd=="draft-serve" => stage::draft::serve(Path::new(plan)),
        [cmd, plan, path] if cmd == "draft" => stage::draft::run(Path::new(plan),Path::new(path)),
        [cmd, backend, index] if cmd == "probe" => {
            let mut dev = driver::Gpu::open(backend, index.parse().map_err(|_| "bad ordinal")?)?;
            let matrix = dev.select_path("auto")?;
            let precise = backend == "hip" && dev.architecture().as_deref() == Some("gfx1201");
            let attention = if precise {
                &["exact", "precise"][..]
            } else {
                &["exact"]
            };
            println!(
                "{}",
                serde_json::json!({"backend":backend,"product":dev.name(),"pci":dev.pci(),"free":dev.free_bytes(),"max_allocation":dev.max_allocation(),"matrix":dev.matrix_info(),"architecture":dev.architecture(),"automatic":if matrix {"matrix"}else{"direct"},"attention":attention})
            );
            Ok(())
        }
        [cmd, backend, rest @ ..] if cmd == "check" => stage::operators::run(backend, rest),
        #[cfg(all(feature = "cuda", feature = "qualification"))]
        [cmd, plan] if cmd == "steps" => step_check::run(Path::new(plan)),
        [cmd, plan, path] if cmd == "run" => {
            let f = File::open(plan).map_err(|_| "cannot read plan")?;
            // One million decimal token IDs and ordinary JSON indentation.
            if f.metadata().map_err(|_| "cannot stat plan")?.len() > 16 << 20 {
                return Err("plan too large".into());
            }
            let p = serde_json::from_reader(std::io::BufReader::new(f))
                .map_err(|e| format!("invalid plan: {e}"))?;
            stream(p, Path::new(path))
        }
        _ => Err(
            "expected version, serve CONFIG.json, generate REQUEST.json NEW_OUTPUT.json, prefill PLAN.json, probe BACKEND ORDINAL, check BACKEND ..., draft PLAN.json NEW_OUTPUT.json or run PLAN.json NEW_OUTPUT.f32"
                .into(),
        ),
    }
}
