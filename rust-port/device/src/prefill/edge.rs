//! The trusted, site-local launcher resolves the private v2 route and
//! supplies the exact moenet-border-v1 approval(s). On this pipe both
//! request and route are zero. The network launcher binds them per session.
use super::{stage::Borders, Admission, Artifact, Family, Result};
use moenet_reference::{border::Session, hierarchy::Padding};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{env, io::Read};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Approvals {
    layout: Artifact,
    route_sha256: String,
    first: Option<String>,
    second: Option<String>,
}

#[derive(Deserialize)]
struct Layout {
    layers: Vec<Layer>,
}
#[derive(Deserialize)]
struct Layer {
    layer: usize,
    routed: usize,
    sha256: String,
}

fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

fn share(line: &str, model: &str, route: &str, block: usize) -> Result<Session> {
    let parts = line.split_ascii_whitespace().collect::<Vec<_>>();
    let ["moenet-border-v1", m, r, layer, b, padding, ids] = parts.as_slice() else {
        return Err("invalid border approval".into());
    };
    let idx = Family::Flash
        .routed()
        .iter()
        .position(|&i| i == block)
        .ok_or("not a routed block")?
        + 1;
    if *m != model
        || *r != route
        || !digest(model)
        || !digest(route)
        || *layer != idx.to_string()
        || *b != block.to_string()
    {
        return Err("border approval does not match pinned model, route or adjacent block".into());
    }
    let pad = match *padding {
        "none" => Padding::None,
        "bucket16" => Padding::Bucket16,
        "full" => Padding::Full,
        _ => return Err("invalid border padding".into()),
    };
    let held = ids
        .split(',')
        .map(|s| {
            s.parse::<u32>()
                .ok()
                .filter(|i| i.to_string() == s)
                .ok_or("invalid border id")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Session::new(idx, [0; 16], pad, &held)
}

impl Admission {
    pub(super) fn sends(&self) -> bool {
        self.border.as_ref().is_some_and(|b| b.first.is_some())
    }
    pub(super) fn borders(&self, f: Family) -> Result<Borders> {
        let approved = self.border.as_ref();
        for (key, expected) in [
            (
                "MNB_BORDER_FIRST",
                approved.and_then(|b| b.first.as_deref()),
            ),
            (
                "MNB_BORDER_SECOND",
                approved.and_then(|b| b.second.as_deref()),
            ),
            (
                "MNB_BORDER_GGUF",
                self.shards
                    .last()
                    .filter(|_| self.sends())
                    .and_then(|a| a.file.to_str()),
            ),
        ] {
            if let Some(actual) = env::var_os(key) {
                if expected.is_none() || actual.to_str() != expected {
                    return Err(format!("unapproved {key}"));
                }
            }
        }
        let Some(b) = approved else {
            return Ok(Borders::default());
        };
        if f != Family::Flash
            || !self.layer_files
            || self.local_slots
            || b.first.is_none() && b.second.is_none()
            || !b.layout.file.is_absolute()
            || !b.layout.file.is_file()
            || env::var_os("MNB_MODEL_SHA256")
                .is_some_and(|v| v.to_str() != Some(b.layout.sha256.as_str()))
        {
            return Err(
                "expected a Flash border with pinned standalone files and pipe transport".into(),
            );
        }
        let mut raw = Vec::new();
        std::fs::File::open(&b.layout.file)
            .and_then(|file| file.take(1048577).read_to_end(&mut raw))
            .map_err(|_| "cannot read Flash border layout")?;
        if raw.len() > 1048576 || format!("{:x}", Sha256::digest(&raw)) != b.layout.sha256 {
            return Err("Flash border layout mismatch".into());
        }
        let layout: Layout = serde_json::from_slice(&raw).map_err(|_| "invalid Flash layout")?;
        let routed = f.routed();
        let first = routed
            .iter()
            .position(|&i| i == self.stage.first)
            .ok_or("missing routed block")?;
        for (i, file) in self.shards.iter().enumerate() {
            let layer = layout
                .layers
                .get(first + i)
                .ok_or("missing Flash layer pin")?;
            if layer.layer != first + i + 1
                || Some(&layer.routed) != routed.get(first + i)
                || layer.sha256 != file.sha256
            {
                return Err("standalone layer not bound to approved Flash layout".into());
            }
        }
        let edge = |s: &Option<String>, block| {
            s.as_ref()
                .map(|v| share(v, &b.layout.sha256, &b.route_sha256, block))
                .transpose()
        };
        Ok(Borders {
            incoming: edge(&b.second, self.stage.first)?,
            outgoing: edge(&b.first, self.stage.end)?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn approval_is_directional_and_model_bound() {
        let m = "a".repeat(64);
        let r = "b".repeat(64);
        let line = format!("moenet-border-v1 {m} {r} 2 4 bucket16 0,7,19");
        assert!(share(&line, &m, &r, 4).is_ok());
        assert!(share(&line, &m, &r, 3).is_err());
        assert!(share(&line, &r, &m, 4).is_err());
        for bad in ["7,0", "1,1", "01", "5000", "+1", "1,", "1 2"] {
            assert!(share(&line.replace("0,7,19", bad), &m, &r, 4).is_err());
        }
    }
}
