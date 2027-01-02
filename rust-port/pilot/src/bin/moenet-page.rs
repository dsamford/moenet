//! Runs inside the container: /in holds page.html, steps.json and task.json,
//! /out takes the pictures and trace.json.
use moenet_pilot::page;
use serde_json::{json, Value};
use std::{env, fs, path::Path, process::exit};

fn read(name: &str) -> Result<Value, String> {
    let text = fs::read(format!("/in/{name}")).map_err(|e| format!("{name}: {e}"))?;
    serde_json::from_slice(&text).map_err(|e| format!("{name}: {e}"))
}
fn work() -> Result<(), String> {
    let html = fs::read("/in/page.html").map_err(|e| e.to_string())?;
    let html = String::from_utf8(html).map_err(|_| "page.html is no UTF-8")?;
    let task = read("task.json")?;
    let checks = task["checks"].as_array().ok_or("missing checks")?;
    let browser = env::var("CHROMIUM").unwrap_or("chromium".into());
    let out = Path::new("/out");
    let mut trace = page::run(&browser, &html, &read("steps.json")?, checks.len(), out)?;
    trace["checks"] = json!(page::summary(&trace, checks));
    let text = serde_json::to_vec_pretty(&trace).map_err(|e| e.to_string())?;
    fs::write(out.join("trace.json"), text).map_err(|e| e.to_string())
}
fn main() {
    if let Err(e) = work() {
        eprintln!("{e}");
        exit(1);
    }
}
