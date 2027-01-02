//! Control messages: a 32-bit big-endian length and JSON, as in mainline.
//! The length is checked before memory is reserved. Unknown fields in a
//! stranger's message are errors.
use crate::{crypto, offer::Offer, rules, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{net::IpAddr, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt},
    time::timeout,
};

pub const ENROL: &[u8] = b"moenet-enrol/2";
pub const PEER: &[u8] = b"moenet-peer/1";
/// Takes a member of an older enrolment over, see former.rs.
pub const UPGRADE: &[u8] = b"moenet-upgrade/1";
/// Messages refuse fields they don't know, so new ones are only sent after
/// this was agreed. A coordinator with the newer one ignores what it doesn't
/// know in an offer.
pub const TUNNEL: &[u8] = b"moenet-tunnel/4";
pub const TUNNEL_3: &[u8] = b"moenet-tunnel/3";

/// Version of messages and files. The algorithms are `crypto::SUITE`.
pub const VERSION: u32 = 2;

/// Before approval, and after it. A key and a signature need 7 KiB.
pub const STRANGER: u32 = 12 << 10;
pub const MEMBER: u32 = 64 << 10;
pub const STEP: Duration = Duration::from_secs(10);

/// A session's limit for silence, in ms.
pub const LIMITS: std::ops::RangeInclusive<u64> = 1000..=600_000;

/// `None` is a sign of life.
pub async fn read(r: &mut (impl AsyncRead + Unpin), max: u32) -> Result<Option<Vec<u8>>> {
    let length = r.read_u32().await?;
    match rules::body(length, max) {
        Some(0) => Ok(None),
        Some(n) => {
            let mut b = vec![0; n];
            r.read_exact(&mut b).await?;
            Ok(Some(b))
        }
        None => Err("invalid control message length".into()),
    }
}

/// serde's own text quotes the input, which must not reach a log.
pub fn parse<T: DeserializeOwned>(b: &[u8]) -> Result<T> {
    serde_json::from_slice(b).map_err(|_| "invalid control message".into())
}

pub async fn get<T: DeserializeOwned>(r: &mut (impl AsyncRead + Unpin), max: u32) -> Result<T> {
    parse(&read(r, max).await?.ok_or("unexpected sign of life")?)
}

pub async fn put(w: &mut (impl AsyncWrite + Unpin), message: &impl Serialize) -> Result<()> {
    let body = serde_json::to_vec(message)?;
    let n = u32::try_from(body.len()).map_err(|_| "control message too large")?;
    if !matches!(rules::body(n, MEMBER), Some(1..)) {
        return Err("control message too large".into());
    }
    let mut b = n.to_be_bytes().to_vec();
    b.extend(body);
    write(w, &b).await
}

pub async fn beat(w: &mut (impl AsyncWrite + Unpin)) -> Result<()> {
    write(w, &[0; 4]).await
}

/// Bytes that aren't JSON, at most `MEMBER`.
pub async fn frame(w: &mut (impl AsyncWrite + Unpin), b: &[u8]) -> Result<()> {
    let mut all = Vec::with_capacity(4 + b.len());
    all.extend((b.len() as u32).to_be_bytes());
    all.extend(b);
    write(w, &all).await
}

async fn write(w: &mut (impl AsyncWrite + Unpin), b: &[u8]) -> Result<()> {
    timeout(STEP, async {
        w.write_all(b).await?;
        w.flush().await
    })
    .await
    .map_err(|_| "the other side doesn't read")??;
    Ok(())
}

#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Address {
    pub host: String,
    pub port: u16,
}

impl Address {
    /// An address that somebody can dial.
    pub fn check(&self) -> Result<()> {
        let ok = match self.host.parse::<IpAddr>() {
            Ok(ip) => !ip.to_canonical().is_unspecified(),
            Err(_) => dns(&self.host),
        };
        if !ok || self.port == 0 {
            return Err("expected an IP address or host name, and a port".into());
        }
        Ok(())
    }
}

pub fn dns(s: &str) -> bool {
    s.len() <= 253
        && s.split('.').all(|p| {
            let edge = |c: Option<&u8>| c.is_some_and(u8::is_ascii_alphanumeric);
            let b = p.as_bytes();
            b.len() <= 63
                && edge(b.first())
                && edge(b.last())
                && b.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'-')
        })
}

/// What the owner decides about.
#[derive(Clone, Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub version: u32,
    pub suite: String,
    /// SubjectPublicKeyInfo in base64.
    pub public_key: String,
    pub name: String,
    pub devices: Vec<String>,
}

impl Request {
    pub fn new(spki: &[u8], name: &str, devices: &[String]) -> Result<Self> {
        let r = Self {
            version: VERSION,
            suite: crypto::SUITE.into(),
            public_key: crypto::to_base64(spki),
            name: name.into(),
            devices: devices.to_vec(),
        };
        r.check()?;
        Ok(r)
    }

    /// Returns the public key.
    pub fn check(&self) -> Result<Vec<u8>> {
        if self.version != VERSION || self.suite != crypto::SUITE {
            return Err("another moenet version or other algorithms. Enrol with the same version".into());
        }
        if !dns(&self.name) {
            return Err("invalid worker name".into());
        }
        let device = |d: &String| d.len() <= 24 && dns(d) && !d.contains('.');
        let d = &self.devices;
        if d.is_empty()
            || d.len() > 28
            || !d.iter().all(device)
            || (1..d.len()).any(|i| d[..i].contains(&d[i]))
        {
            return Err("invalid worker cards".into());
        }
        crypto::from_base64(&self.public_key, 1974)
    }

    pub fn digest(&self) -> Result<rules::Digest> {
        Ok(crypto::sha(&serde_json::to_vec(self)?))
    }
}

/// First message of an enrolment.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Enrol {
    pub request: Request,
    pub signature: String,
}

/// The owner's answer. Empty if it is no.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granted: Option<Granted>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct Granted {
    pub ca: String,
    pub certificate: String,
}

/// The answer to a member of an older enrolment: a new certificate and the
/// coordinator's new pin, or a reason.
#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct Move {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub granted: Option<Granted>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<NoMove>,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum NoMove {
    Revoked,
    /// Another key has this member's place already.
    Taken,
    /// The owner has to say yes first.
    Approval,
    Failed,
}

/// "I have saved my files", first from the worker, then from the coordinator.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Saved {
    pub proof: String,
}

/// First message on a tunnel connection.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hello {
    pub proof: String,
    pub purpose: Purpose,
}

/// A worker holds one connection of each kind.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Purpose {
    /// Waits for a session, then carries the engine's bytes.
    Work,
    /// Carries `Note`s in both directions, also during a session.
    Notes,
    /// Only asks how its address looks from outside, and ends.
    Observe,
    /// The worker's owner wants model files.
    Fetch,
    /// The coordinator's owner wants model files, and this worker's owner
    /// shares them.
    Serve,
}

/// A small message of one module, see modules.rs.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Note {
    pub module: String,
    pub body: serde_json::Value,
}

/// Why a worker isn't accepted. `Revoked` and `Connected` are proven. The
/// others can't be, so the worker doesn't rely on them.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Refusal {
    Unknown,
    Revoked,
    Proof,
    Connected,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Welcome {
    pub accepted: bool,
    /// Always there, except for `Unknown` and `Proof`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<Refusal>,
}

/// Coordinator to waiting worker.
#[derive(Serialize, Deserialize, Clone)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Ask {
    /// Start your engine. `plan_sha256` names the owner's own plan file, or
    /// the exact bytes of `assignment`.
    Open {
        plan_sha256: String,
        timeout_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        assignment: Option<String>,
    },
    /// Say what your owner allows. Answer: `Offered`.
    Offer {},
    /// Answer with `Took`, for the time of one round trip.
    Echo {},
    /// `BURST` messages follow. Answer with `Took`.
    Take {},
    /// Send `BURST` messages.
    Give {},
    /// Your new certificate. Answer: `Renewed`.
    Renew(Granted),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offered {
    /// None without an offer, or if the card can't be used now.
    pub offer: Option<Offer>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Renewed {
    pub saved: bool,
}

/// Time between the middle and the last message of a burst.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Took {
    pub ms: f64,
}

/// A burst has 64 messages of 60 KiB. The first half opens the TCP window.
pub const BURST: usize = 64;
pub const PIECE: usize = 60 << 10;

pub async fn burst(w: &mut (impl AsyncWrite + Unpin)) -> Result<()> {
    let mut b = (PIECE as u32).to_be_bytes().to_vec();
    b.resize(4 + PIECE, 0);
    for _ in 0..BURST {
        write(w, &b).await?;
    }
    Ok(())
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum NotOpened {
    /// The worker's owner set another plan, or none.
    Plan,
    /// The program or the plan file is missing or changed.
    Files,
    /// Outside of what the owner allows.
    Offer,
    /// The card is missing, another one, or full.
    Card,
    Timeout,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Opened {
    pub open: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<NotOpened>,
}

#[cfg(test)]
#[path = "wire_tests.rs"]
mod tests;
