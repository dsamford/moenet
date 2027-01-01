//! Why a worker's last session ended, from a fixed list. The other side of a
//! closed connection can't tell a decision from a fault.
use crate::{crypto, modules::Desk, Final, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

pub const NAME: &str = "farewell";
const SECOND: Duration = Duration::from_secs(1);

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum End {
    Done,
    /// The worker's owner stopped it.
    Stopped,
    /// Its engine or the connection failed. The details are in its own log.
    Failed,
}

pub struct Last {
    pub end: End,
    /// Of the last line about it. A hostile worker can't fill the disk.
    line: Instant,
}

pub fn after(session: &Result<()>, stopped: bool) -> Value {
    json!(match session {
        _ if stopped => End::Stopped,
        Ok(()) => End::Done,
        Err(_) => End::Failed,
    })
}

/// On the coordinator.
pub fn receive(desk: &Desk, code: u128, body: Value) -> Result<()> {
    let end: End = serde_json::from_value(body)?;
    let mut ends = desk.ends.borrow_mut();
    let recent = ends.get(&code).map(|l| l.line).filter(|t| t.elapsed() < SECOND);
    if recent.is_none() {
        eprintln!("moenet_ended,{},{end:?}", crypto::code_text(code));
    }
    ends.insert(code, Last { end, line: recent.unwrap_or_else(Instant::now) });
    Ok(())
}

pub fn command(desk: &Desk, body: Value) -> Result<Value> {
    let code = crypto::parse_code(body["id"].as_str().unwrap_or_default())?;
    let ends = desk.ends.borrow();
    let end = ends.get(&code).ok_or_else(|| Final("this worker hasn't ended a session since the coordinator started".into()))?;
    Ok(json!(match end.end {
        End::Done => "The last session ended in order",
        End::Stopped => "The worker's owner stopped it",
        End::Failed => "The worker's engine or the connection failed. The worker's own log says more",
    }))
}
