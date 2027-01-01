//! `moenet-net LINK.json`: what the engine starts for a remote part. It gets a
//! connected worker from the running coordinator and carries the session on
//! standard input and output, like `moenet-transport` does on a dialled link.
use crate::{
    client::heartbeat,
    platform,
    state::{self, Control},
    wire::{get, put, LIMITS, MEMBER, STEP},
    Result,
};
use moenet_transport::relay;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use tokio::{
    io::{self, AsyncBufReadExt, BufReader},
    time::{sleep, timeout},
};

/// direction, protocol and the two digests are what the engine checks.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    direction: String,
    protocol: String,
    plan_sha256: String,
    /// Of the worker's public key.
    peer_sha256: String,
    /// The coordinator's folder and the worker's code.
    state: PathBuf,
    worker: String,
    timeout_ms: u64,
    /// For a worker with an offer. Without it the worker's owner has set the plan.
    assignment: Option<String>,
}

/// The coordinator's answers that may change by themselves.
pub const BUSY: &str = "this worker already runs a session";
pub const AWAY: &str = "this worker isn't connected";
pub const RENEWING: &str = "this worker has to renew its certificate first";
/// Before the code of a worker whose part failed. `session` reads it in the
/// engine's log, because engines differ in what they say themselves.
pub const PART: &str = "moenet_part_failed,";
/// A worker connects again after each session. All links of a chain have to
/// meet, so each waits instead of failing at once.
const WAIT: Duration = Duration::from_secs(30);
const AGAIN: Duration = Duration::from_millis(250);

/// A worker may first have to ask its card.
const ANSWER: Duration = Duration::from_secs(100);

pub async fn call(folder: &Path, mut command: Value) -> Result<(platform::Stream, Value)> {
    let none = "no running coordinator with this state folder";
    let c: Control = state::load(&Control::path(folder)).map_err(|_| none)?;
    command["token"] = json!(c.token);
    let mut s = timeout(STEP, platform::connect(&c.pipe)).await.map_err(|_| none)?.map_err(|_| none)?;
    put(&mut s, &command).await?;
    let mut answer: Value = timeout(ANSWER, get(&mut s, 16 * MEMBER))
        .await
        .map_err(|_| "the coordinator doesn't answer")??;
    if let Some(e) = answer["error"].as_str() {
        return Err(e.into());
    }
    Ok((s, answer["value"].take()))
}

pub async fn run(path: &Path) -> Result<()> {
    let link: Link = state::load(path)?;
    if link.direction != "dial" || link.protocol != "moenet-prefill/2" {
        return Err("expected direction dial and protocol moenet-prefill/2".into());
    }
    if !LIMITS.contains(&link.timeout_ms) {
        return Err("timeout_ms must be between 1000 and 600000".into());
    }
    let idle = Duration::from_millis(link.timeout_ms);
    let command = json!({
        "command": "open",
        "id": link.worker,
        "peer_sha256": link.peer_sha256,
        "plan_sha256": link.plan_sha256,
        "timeout_ms": link.timeout_ms,
        "assignment": link.assignment,
    });
    let end = Instant::now() + idle.min(WAIT);
    let open = async {
        loop {
            match call(&link.state, command.clone()).await {
                Ok((s, _)) => return Ok(s),
                Err(e) if Instant::now() < end && [BUSY, AWAY, RENEWING].contains(&e.to_string().as_str()) => sleep(AGAIN).await,
                Err(e) => return Err(e),
            }
        }
    };
    // The engine may end meanwhile. No worker starts anything for nobody.
    let mut stdin = BufReader::new(io::stdin());
    let gone = async {
        if stdin.fill_buf().await.is_ok_and(|b| !b.is_empty()) {
            std::future::pending::<()>().await;
        }
    };
    let socket = tokio::select! {
        s = open => s,
        _ = gone => return Err("the engine has ended".into()),
    };
    let timing = relay::Timing { idle, heartbeat: Some(heartbeat(idle)) };
    let part = async { relay::run(socket?, stdin, io::stdout(), timing, None).await };
    part.await.inspect_err(|e| eprintln!("{PART}{},{e}", link.worker))
}
