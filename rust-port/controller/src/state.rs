//! The private folder of one coordinator or one worker. Everything is in
//! `enrolment-2`. Other algorithms or records get another folder.
use crate::{
    crypto::{self, Authority, Key, Role, Secret},
    platform,
    rules::Digest,
    wire::{Address, Granted, Request},
    Result,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
};

const LARGEST: u64 = 1 << 20;

pub fn read(path: &Path) -> Result<String> {
    let bad = |_| format!("cannot read {}", path.display());
    let mut s = String::new();
    File::open(path).map_err(bad)?.take(LARGEST + 1).read_to_string(&mut s).map_err(bad)?;
    if s.len() as u64 > LARGEST {
        return Err(format!("{} is too large", path.display()).into());
    }
    Ok(s)
}

pub fn load<T: DeserializeOwned>(path: &Path) -> Result<T> {
    // Without serde's text, which may quote the file.
    serde_json::from_str(&read(path)?)
        .map_err(|e| format!("{} is damaged in line {}", path.display(), e.line()).into())
}

/// Complete or not at all, also after a power cut.
pub fn write(path: &Path, data: &str) -> Result<()> {
    let random = crypto::hex(&crypto::random::<16>()?);
    let mut name = path.file_name().ok_or("expected a file name")?.to_owned();
    name.push(format!(".{random}.tmp"));
    let temp = path.with_file_name(name);
    let done = (|| {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut f = options.open(&temp)?;
        f.write_all(data.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&temp, path)?;
        #[cfg(unix)]
        File::open(path.parent().unwrap_or(Path::new(".")))?.sync_all()?;
        std::io::Result::Ok(())
    })();
    if let Err(e) = done {
        let _ = std::fs::remove_file(&temp);
        return Err(format!("cannot save {}: {e}", path.display()).into());
    }
    Ok(())
}

pub fn save(path: &Path, value: &impl Serialize) -> Result<()> {
    write(path, &(serde_json::to_string_pretty(value)? + "\n"))
}

pub fn folder(state: &Path) -> PathBuf {
    state.join("enrolment-2")
}

/// The coordinator's identity.
pub struct Identity {
    pub authority: Authority,
    pub key: Key,
    pub cert: String,
    pub cert_der: Vec<u8>,
}

impl Identity {
    pub fn open(state: &Path) -> Result<Self> {
        let parent = folder(state);
        let dir = parent.join("authority");
        if !dir.exists() {
            Self::create(&parent, &dir)?;
        }
        let text = |f: &str| read(&dir.join(f));
        let authority = Authority::load(Key::from_pem(&text("ca.key")?)?, text("ca.crt")?)?;
        let key = Key::from_pem(&text("coordinator.key")?)?;
        let cert = text("coordinator.crt")?;
        let cert_der = crypto::cert_der(&cert)?;
        crypto::has_role(&cert_der, Role::Coordinator)?;
        if crypto::spki_of(&cert_der)? != key.spki() {
            return Err("the coordinator's key and certificate don't belong together".into());
        }
        for der in [&cert_der, &crypto::cert_der(&authority.ca)?] {
            crypto::in_force(der)?;
        }
        Ok(Self { authority, key, cert, cert_der })
    }

    /// In a folder of its own first. A crash can't leave half an identity.
    fn create(parent: &Path, dir: &Path) -> Result<()> {
        let temp = parent.join(format!("authority.{}.tmp", crypto::hex(&crypto::random::<8>()?)));
        platform::private_dir(&temp)?;
        let authority = Authority::create()?;
        let key = Key::new()?;
        write(&temp.join("ca.key"), &authority.key_pem())?;
        write(&temp.join("ca.crt"), &authority.ca)?;
        write(&temp.join("coordinator.key"), &key.pem())?;
        let cert = authority.issue(Role::Coordinator, &key.spki())?;
        write(&temp.join("coordinator.crt"), &cert)?;
        std::fs::rename(&temp, dir)?;
        Ok(())
    }
}

/// workers/CODE.json. A revoked worker keeps only its request, so that the
/// same key can't enrol again.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub request: Request,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub member: Option<Member>,
}

/// The certificate, and what both sides took from the approved connection.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub certificate: String,
    pub secret: String,
}

impl Member {
    pub fn digest(&self) -> Result<Digest> {
        Ok(crypto::sha(&crypto::cert_der(&self.certificate)?))
    }
}

pub fn record_path(state: &Path, code: u128) -> PathBuf {
    folder(state).join("workers").join(crypto::code_text(code) + ".json")
}

pub fn records(state: &Path) -> Result<Vec<(u128, Record)>> {
    let dir = folder(state).join("workers");
    platform::private_dir(&dir)?;
    let mut all = vec![];
    for entry in std::fs::read_dir(&dir)? {
        let path = entry?.path();
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        let Some(code) = name.strip_suffix(".json").and_then(|n| crypto::parse_code(n).ok()) else {
            continue;
        };
        let r: Record = load(&path)?;
        let wrong = || format!("{} is not this worker's record", path.display());
        let spki = r.request.check().map_err(|_| wrong())?;
        if crypto::code(&spki) != code {
            return Err(wrong().into());
        }
        if let Some(m) = &r.member {
            Secret::from_text(&m.secret).map_err(|_| wrong())?;
            if crypto::spki_of(&crypto::cert_der(&m.certificate)?)? != spki {
                return Err(wrong().into());
            }
        }
        all.push((code, r));
    }
    all.sort_by_key(|(code, _)| *code);
    Ok(all)
}

/// Where the running coordinator's local programs find it.
#[derive(Serialize, Deserialize)]
pub struct Control {
    pub pipe: String,
    pub token: String,
}

impl Control {
    pub fn path(state: &Path) -> PathBuf {
        folder(state).join("control.json")
    }
}

/// The worker's own record of what it asked for, and where.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Enrolment {
    pub server: Address,
    pub pin: String,
    pub request: Request,
}

impl Enrolment {
    pub fn path(state: &Path) -> PathBuf {
        folder(state).join("request.json")
    }
}

/// The worker's side of an approved enrolment, in one file, so that a crash
/// can't leave a part of it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Membership {
    ca: String,
    certificate: String,
    secret: String,
}

/// What a worker shows to its coordinator.
pub struct Credentials {
    pub key: Key,
    pub cert_der: Vec<u8>,
    pub ca_der: Vec<u8>,
    pub secret: Secret,
}

impl Credentials {
    pub fn path(state: &Path) -> PathBuf {
        folder(state).join("member.json")
    }

    pub fn key_path(state: &Path) -> PathBuf {
        folder(state).join("worker.key")
    }

    pub fn load(state: &Path) -> Result<Self> {
        let key = Key::from_pem(&read(&Self::key_path(state))?)?;
        let m: Membership = load(&Self::path(state))?;
        Self::check(key, &m.ca, &m.certificate, Secret::from_text(&m.secret)?)
    }

    pub fn check(key: Key, ca: &str, certificate: &str, secret: Secret) -> Result<Self> {
        let (ca_der, cert_der) = (crypto::cert_der(ca)?, crypto::cert_der(certificate)?);
        crypto::has_role(&cert_der, Role::Worker)?;
        if crypto::spki_of(&cert_der)? != key.spki() {
            return Err("the certificate belongs to another key".into());
        }
        if !crypto::parse(&ca_der)?.is_ca() {
            return Err("expected an authority".into());
        }
        for der in [&cert_der, &ca_der] {
            crypto::in_force(der)?;
        }
        Ok(Self { key, cert_der, ca_der, secret })
    }

    pub fn save(&self, state: &Path, g: &Granted) -> Result<()> {
        let m = Membership {
            ca: g.ca.clone(),
            certificate: g.certificate.clone(),
            secret: self.secret.text().to_string(),
        };
        save(&Self::path(state), &m)
    }
}

/// One program per folder, also from two containers on one computer. The
/// system gives the lock back however the process ends.
pub struct Lock(#[allow(dead_code)] File);

impl Lock {
    pub fn take(state: &Path) -> Result<Self> {
        platform::private_dir(state)?;
        let dir = folder(state);
        platform::private_dir(&dir)?;
        let f = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("lock"))?;
        f.try_lock().map_err(|_| "another moenet program uses this state folder. End it first")?;
        Ok(Self(f))
    }
}

#[cfg(test)]
#[path = "state_tests.rs"]
pub mod tests;
