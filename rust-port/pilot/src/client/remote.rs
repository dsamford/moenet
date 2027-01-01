//! Keep the measured session settings distinct from the nominal plan.
//! Copy only public numeric fields and labels, never a raw worker record.
use super::{count, positive};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Format {
    Float32,
    Int8,
}

#[derive(Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Attention {
    Exact,
    Precise,
}

#[derive(Deserialize, Serialize)]
struct Peer {
    first: u32,
    end: u32,
    frame_rows: u32,
    worker_tile_rows: u32,
    effective_tile_rows: u32,
    window_frames: u32,
    tile_window_frames: u32,
    link_format: Format,
    feature_format: Format,
    residual_only: bool,
    attention: Attention,
}

pub(super) fn check(policy: &Value, service: &Value) -> Result<Option<Value>, String> {
    let flash = service["family"] == "flash";
    let n = count(&service["remoteCount"])?;
    let Some(data) = policy.get("remote_prompt") else {
        // Earlier Nano services predate this evidence. Flash has always
        // required a handshake with an explicit family and attention mode.
        if flash && n > 0 {
            return Err("Missing Flash worker evidence".into());
        }
        return Ok(None);
    };
    let bad = "Invalid negotiated remote prompt settings";
    if n == 0 || n > 36 || data.as_array().map(Vec::len) != Some(n as usize) {
        return Err(bad.into());
    }
    let peers: Vec<Peer> = serde_json::from_value(data.clone()).map_err(|_| bad)?;
    let mut width = positive(&policy["coordinator_rows"])?;
    for peer in &peers {
        width = width.min(u64::from(peer.worker_tile_rows));
    }
    let mut end = 3;
    for p in &peers {
        let features = matches!(p.feature_format, Format::Int8);
        let exact = features || flash || matches!(p.link_format, Format::Int8);
        if p.first < end
            || p.first >= p.end
            || p.end > (if flash { 50 } else { 38 })
            || p.frame_rows != 16
            || !(16..=1024).contains(&p.worker_tile_rows)
            || !p.worker_tile_rows.is_multiple_of(16)
            || u64::from(p.effective_tile_rows) != width
            || !width.is_multiple_of(16)
            || !(1..=128).contains(&p.window_frames)
            || p.tile_window_frames != p.window_frames.max(p.effective_tile_rows / 16)
            || (p.residual_only && features)
            || (flash && !p.residual_only)
            || (exact && p.attention != Attention::Exact)
            || p.attention != peers[0].attention
        {
            return Err(bad.into());
        }
        end = p.end;
    }
    serde_json::to_value(peers)
        .map(Some)
        .map_err(|_| bad.into())
}
