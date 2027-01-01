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
use zeroize::Zeroizing;
use std::{
    fs::{File, OpenOptions},
    io::{Read, Write},
    net::IpAddr,
    path::{Path, PathBuf},
};

const LARGEST: u64 = 1 << 20;

/// It may hold a secret. So there is one buffer, which never moves, and it
/// is wiped.
pub fn read(path: &Path) -> Result<Zeroizing<String>> {
    let bad = |_| format!("cannot read {}", path.display());
    let f = File::open(path).map_err(bad)?;
    let n = f.metadata().map_err(bad)?.len();
    if n > LARGEST {
        return Err(format!("{} is too large", path.display()).into());
    }
    let mut b = Zeroizing::new(vec![0; n as usize + 1]);
    let mut at = 0;
    while at < b.len() {
        match (&f).read(&mut b[at..]).map_err(bad)? {
            0 => break,
            n => at += n,
        }
    }
    if at as u64 > n {
        return Err(format!("{} is being changed", path.display()).into());
    }
    b.truncate(at);
    let text = String::from_utf8(std::mem::take(&mut *b));
    text.map(Zeroizing::new).map_err(|e| {
        drop(Zeroizing::new(e.into_bytes()));
        format!("{} isn't text", path.display()).into()
    })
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
    // Large enough for every file with a secret, so that it never moves.
    let mut b = Zeroizing::new(Vec::with_capacity(1 << 16));
    serde_json::to_writer_pretty(&mut *b, value)?;
    b.push(b'\n');
    write(path, std::str::from_utf8(&b)?)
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

/// Days before its end at which a certificate is replaced. Half of a leaf's
/// life, so a worker may be away for two weeks.
pub const RENEW: i64 = 15;
const RENEW_CA: i64 = 60;

impl Identity {
    pub fn open(state: &Path) -> Result<Self> {
        let parent = folder(state);
        let dir = parent.join("authority");
        if !dir.exists() {
            Self::create(&parent, &dir)?;
        }
        let text = |f: &str| read(&dir.join(f));
        let authority = Authority::load(Key::from_pem(&text("ca.key")?)?, text("ca.crt")?.to_string())?;
        let key = Key::from_pem(&text("coordinator.key")?)?;
        let cert = text("coordinator.crt")?.to_string();
        let cert_der = crypto::cert_der(&cert)?;
        crypto::has_role(&cert_der, Role::Coordinator)?;
        if crypto::spki_of(&cert_der)? != key.spki() {
            return Err("the coordinator's key and certificate don't belong together".into());
        }
        crypto::signed_by(&cert_der, &crypto::cert_der(&authority.ca)?)?;
        let mut id = Self { authority, key, cert, cert_der };
        id.renew(state)?;
        Ok(id)
    }

    /// What workers pin. It stays the same for as long as this folder exists.
    pub fn pin(&self) -> Digest {
        crypto::sha(&self.key.spki())
    }

    /// New certificates for the same two keys, if it is time. After a crash
    /// between the two files they still belong together.
    pub fn renew(&mut self, state: &Path) -> Result<bool> {
        let dir = folder(state).join("authority");
        let ca = crypto::old(&crypto::cert_der(&self.authority.ca)?, RENEW_CA)?;
        if ca {
            let new = Authority::certify(self.authority.key.clone())?;
            write(&dir.join("ca.crt"), &new.ca)?;
            self.authority = new;
        }
        if !ca && !crypto::old(&self.cert_der, RENEW)? {
            return Ok(false);
        }
        let cert = self.authority.issue(Role::Coordinator, &self.key.spki())?;
        write(&dir.join("coordinator.crt"), &cert)?;
        self.cert_der = crypto::cert_der(&cert)?;
        self.cert = cert;
        Ok(true)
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
/// same key can't enrol again, and a key that proves the refusal to it.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    pub request: Request,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub member: Option<Member>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub farewell: Option<Zeroizing<String>>,
    /// It came from an older enrolment. This stays after `revoke`, so that
    /// the old key never brings in a second one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upgraded: Option<Upgraded>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Upgraded {
    /// The old signature algorithm.
    pub from: String,
    /// The worker's code in the older program.
    pub code: String,
    /// The digest of its old public key.
    pub key: String,
    /// The day, in UTC.
    pub on: String,
}

impl Record {
    pub fn former(&self) -> Result<Option<Digest>> {
        self.upgraded.as_ref().map(|u| crypto::digest(&u.key)).transpose()
    }
}

/// older.json: whom the owner shut out before they moved here. The older
/// program's own files are never changed.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShutOut {
    /// Digests of old public keys.
    keys: Vec<String>,
    /// The owner said no to somebody who asked to join. They may have an older
    /// key too.
    #[serde(default)]
    pub denied: bool,
}

impl ShutOut {
    fn path(state: &Path) -> PathBuf {
        folder(state).join("older.json")
    }

    pub fn load(state: &Path) -> Result<Self> {
        let path = Self::path(state);
        let all: Self = if path.try_exists()? { load(&path)? } else { Self::default() };
        for k in &all.keys {
            crypto::digest(k)?;
        }
        Ok(all)
    }

    pub fn has(&self, key: Digest) -> bool {
        self.keys.contains(&crypto::text(key))
    }

    /// Nothing to remember without an older enrolment.
    pub fn deny(&mut self, state: &Path) -> Result<()> {
        if !self.denied && state.join("authority").try_exists()? {
            self.denied = true;
            save(&Self::path(state), self).inspect_err(|_| self.denied = false)?;
        }
        Ok(())
    }

    pub fn add(&mut self, state: &Path, key: Digest) -> Result<()> {
        if !self.has(key) {
            self.keys.push(crypto::text(key));
        }
        save(&Self::path(state), self)
    }
}

/// The certificate, and what both sides took from the approved connection.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Member {
    pub certificate: String,
    pub secret: Zeroizing<String>,
    /// Its last address, which has places of its own at the door.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub address: Option<IpAddr>,
}

impl Member {
    /// Stays the same when the certificate is renewed.
    pub fn identity(&self) -> Result<Digest> {
        crypto::identity(&crypto::cert_der(&self.certificate)?)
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
            if crypto::spki_of(&crypto::cert_der(&m.certificate)?)? != spki || r.farewell.is_some() {
                return Err(wrong().into());
            }
        }
        r.former().map_err(|_| wrong())?;
        if let Some(s) = &r.farewell {
            Secret::from_text(s).map_err(|_| wrong())?;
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
    secret: Zeroizing<String>,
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
        crypto::signed_by(&ca_der, &ca_der)?;
        crypto::signed_by(&cert_der, &ca_der)?;
        Ok(Self { key, cert_der, ca_der, secret })
    }

    /// For new ones. An old one may have ended: it can still be renewed.
    pub fn in_force(&self) -> Result<()> {
        crypto::in_force(&self.ca_der)?;
        crypto::in_force(&self.cert_der)
    }

    pub fn save(&self, state: &Path, g: &Granted) -> Result<()> {
        let m = Membership {
            ca: g.ca.clone(),
            certificate: g.certificate.clone(),
            secret: self.secret.text(),
        };
        save(&Self::path(state), &m)
    }

    /// New certificates from the coordinator, on a connection where both
    /// sides proved the secret. Keys, authority and secret stay the same.
    pub fn renew(&self, state: &Path, g: &Granted) -> Result<()> {
        let new = Self::check(self.key.clone(), &g.ca, &g.certificate, self.secret.clone())?;
        new.in_force()?;
        if crypto::spki_of(&new.ca_der)? != crypto::spki_of(&self.ca_der)? {
            return Err("the new certificate has another authority".into());
        }
        if crypto::end(&new.cert_der)? < crypto::end(&self.cert_der)? {
            return Err("the new certificate ends earlier".into());
        }
        new.save(state, g)
    }

    /// The coordinator said that it doesn't know us. That may be wrong, so
    /// nothing is deleted.
    pub fn set_aside(state: &Path) -> Result<()> {
        let end = crypto::hex(&crypto::random::<4>()?);
        std::fs::rename(Self::path(state), folder(state).join(format!("member.{end}.old")))?;
        Ok(())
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
        platform::one_engine(state)?;
        Ok(Self(f))
    }
}

#[cfg(test)]
#[path = "state_tests.rs"]
pub mod tests;
