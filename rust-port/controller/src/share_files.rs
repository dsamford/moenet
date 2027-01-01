//! Model folders: the list of files that both owners know by its digest,
//! reading what may be shared, and writing what arrives.
//!
//! Everything here waits for disks, so it runs outside the program's loop.
use crate::{
    crypto,
    platform,
    rules::{same, Digest},
    share_rules::{span, Progress, BLOCK, LARGEST},
    Final, Result,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::{
    collections::HashSet,
    fs::{File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

/// The names under which a folder keeps its list.
const LISTS: [&str; 3] = ["layers.json", "flash-layout.json", OWN];
const OWN: &str = "moenet-files.json";
/// With its quotes it still fits into one message.
pub const LIST: usize = 48 << 10;
const MAX_FILES: usize = 512;
/// The lists of the published splits.
const KNOWN: [(&str, &str); 3] = [
    ("mxfp4", "2176d7c9d2a7f87e1154e84a8fbfebe42a3d049f731160b4f840ad48b28ac64f"),
    ("mxfp4-q8", "54420f4924cd1d9a2d63cd529c823993872c95232644614fd6d7a0fd802d4b3b"),
    ("flash", "77f18527a223e373a93b3a8cf8c90fe5cc2a625545c573fa041f38d14537924a"),
];
const LICENSE: (u64, &str) = (3010, "6fe2ba6703c7530629e338d7e6cbb5e31a3bce8140872798fd75f21f2f70d38b");
/// A file that arrives is saved for good at least this often.
const SYNC: u64 = 256 << 20;
/// Left free on the disk.
const SPARE: u64 = 1 << 30;

fn fatal(s: impl Into<String>) -> crate::Error {
    Final(s.into()).into()
}

/// A known model's name, or the SHA-256 of any other list.
pub fn model(s: &str) -> Result<Digest> {
    match KNOWN.iter().find(|k| k.0 == s) {
        Some(k) => crypto::digest(k.1),
        None => crypto::digest(s).map_err(|_| "expected mxfp4, mxfp4-q8, flash, or the SHA-256 of a list of files".into()),
    }
}

pub struct Item {
    pub part: String,
    pub file: String,
    pub bytes: u64,
    pub sha256: Digest,
}

pub struct Layout {
    /// Of the list itself, without a path.
    pub name: &'static str,
    pub text: String,
    pub sha256: Digest,
    pub items: Vec<Item>,
}

#[derive(Serialize, Deserialize)]
struct Entry {
    #[serde(default)]
    part: String,
    file: String,
    bytes: u64,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Own {
    kind: String,
    files: Vec<Entry>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Layers {
    license: String,
    spine: String,
    spine_bytes: u64,
    spine_sha256: String,
    head: Entry,
    tail: Option<Entry>,
    layers: Vec<Entry>,
}

#[derive(Deserialize)]
struct Flash {
    license: Entry,
    spine: Entry,
    mtp: Entry,
    layers: Vec<Entry>,
    tail: Entry,
}

/// A single file in any folder, on Linux and Windows alike.
fn safe(name: &str) -> bool {
    let b = name.as_bytes();
    let stem = name.split('.').next().unwrap_or_default().to_ascii_lowercase();
    let device = ["con", "prn", "aux", "nul"].contains(&stem.as_str())
        || stem.len() == 4 && (stem.starts_with("com") || stem.starts_with("lpt")) && stem.as_bytes()[3].is_ascii_digit();
    let lower = name.to_ascii_lowercase();
    (1..=128).contains(&b.len())
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || b"._-".contains(c))
        && !name.ends_with('.')
        && !device
        && !lower.ends_with(".partial")
        && !lower.ends_with(".blocks")
}

impl Layout {
    /// A stranger may have sent the text. It counts only with this digest.
    pub fn parse(text: &str, sha256: Digest) -> Result<Self> {
        if text.len() > LIST || !same(crypto::sha(text.as_bytes()), sha256) {
            return Err(fatal("the other side sent another list of files"));
        }
        let bad = |_| fatal("damaged list of files");
        let kind = serde_json::from_str::<serde_json::Value>(text).map_err(bad)?["kind"].take();
        let (name, all) = match kind.as_str() {
            Some("moenet-files-v1") => (OWN, serde_json::from_str::<Own>(text).map_err(bad)?.files),
            Some("moenet-layers-v1") => {
                let l: Layers = serde_json::from_str(text).map_err(bad)?;
                let license = Entry { part: String::new(), file: l.license, bytes: LICENSE.0, sha256: LICENSE.1.into() };
                let spine = Entry { part: String::new(), file: l.spine, bytes: l.spine_bytes, sha256: l.spine_sha256 };
                ("layers.json", named(license, spine, l.head, l.layers, l.tail))
            }
            Some("moenet-flash-layout-v1") => {
                let f: Flash = serde_json::from_str(text).map_err(bad)?;
                ("flash-layout.json", named(f.license, f.spine, f.mtp, f.layers, Some(f.tail)))
            }
            _ => return Err(fatal("unknown kind of list of files")),
        };
        let mut items = vec![];
        let mut names = HashSet::from([name.to_string()]);
        let mut parts = HashSet::new();
        for e in all {
            if !safe(&e.file)
                || !safe(&e.part)
                || !(1..=LARGEST).contains(&e.bytes)
                || !names.insert(e.file.to_ascii_lowercase())
                || !parts.insert(e.part.clone())
            {
                return Err(fatal("invalid file in the list of files"));
            }
            items.push(Item { part: e.part, file: e.file, bytes: e.bytes, sha256: crypto::digest(&e.sha256)? });
        }
        if items.is_empty() || items.len() > MAX_FILES {
            return Err(fatal("expected 1 to 512 files in the list of files"));
        }
        Ok(Self { name, text: text.into(), sha256, items })
    }

    /// The list with this digest in a folder.
    pub fn read(dir: &Path, sha256: Digest) -> Result<Self> {
        for name in LISTS {
            if let Some(text) = small(&dir.join(name))? {
                if same(crypto::sha(text.as_bytes()), sha256) {
                    return Self::parse(&text, sha256);
                }
            }
        }
        Err(fatal(format!("{} has no list of files with SHA-256 {}", dir.display(), crypto::text(sha256))))
    }

    /// `all`, or a list such as `spine,mtp,1-12,tail`. The license always
    /// comes along.
    pub fn choose(&self, parts: &str) -> Result<Vec<usize>> {
        let find = |p: &str| {
            let i = self.items.iter().position(|i| i.part == p);
            i.ok_or_else(|| fatal(format!("this model has no part {p:?}")))
        };
        let mut all = HashSet::new();
        for p in parts.split(',').map(str::trim) {
            if p == "all" {
                all.extend(0..self.items.len());
                continue;
            }
            let range = p.split_once('-').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?)));
            match range {
                Some((a, b)) if a <= b && b - a < MAX_FILES => {
                    for n in a..=b {
                        all.insert(find(&n.to_string())?);
                    }
                }
                _ => drop(all.insert(find(p)?)),
            }
        }
        all.extend(self.items.iter().position(|i| i.part == "license"));
        let mut all: Vec<_> = all.into_iter().collect();
        all.sort();
        Ok(all)
    }

    /// Puts the list beside the files. Another one there means another model.
    pub fn save(&self, dir: &Path) -> Result<()> {
        let path = dir.join(self.name);
        match small(&path)? {
            Some(t) if t == self.text => Ok(()),
            Some(_) => Err(fatal(format!("{} belongs to another model. Use another folder", path.display()))),
            None => crate::state::write(&path, &self.text).map_err(|e| fatal(e.to_string())),
        }
    }
}

fn named(license: Entry, spine: Entry, mtp: Entry, layers: Vec<Entry>, tail: Option<Entry>) -> Vec<Entry> {
    let part = |part: &str, e| Entry { part: part.into(), ..e };
    let mut all = vec![part("license", license), part("spine", spine), part("mtp", mtp)];
    all.extend(layers.into_iter().enumerate().map(|(i, e)| part(&(i + 1).to_string(), e)));
    all.extend(tail.map(|t| part("tail", t)));
    all
}

/// Opens a regular file, never what a link points to.
fn plain(path: &Path, options: &mut OpenOptions) -> io::Result<File> {
    #[cfg(unix)]
    {
        use rustix::fs::OFlags;
        // A pipe must not keep us waiting either.
        let flags = OFlags::NOFOLLOW | OFlags::NONBLOCK;
        std::os::unix::fs::OpenOptionsExt::custom_flags(options, flags.bits() as _);
    }
    #[cfg(windows)]
    std::os::windows::fs::OpenOptionsExt::custom_flags(options, 0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    let f = options.open(path)?;
    if !f.metadata()?.is_file() {
        return Err(io::Error::other("expected a regular file"));
    }
    Ok(f)
}

/// None if there is no such file.
fn existing(path: &Path) -> Result<Option<File>> {
    match plain(path, OpenOptions::new().read(true)) {
        Ok(f) => Ok(Some(f)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(fatal(format!("cannot open {}: {e}", path.display()))),
    }
}

fn small(path: &Path) -> Result<Option<String>> {
    let Some(f) = existing(path)? else { return Ok(None) };
    let mut text = String::new();
    let n = f.take(LIST as u64 + 1).read_to_string(&mut text);
    if !matches!(n, Ok(n) if n <= LIST) {
        return Err(fatal(format!("{} isn't a list of files", path.display())));
    }
    Ok(Some(text))
}

fn read_at(f: &File, b: &mut [u8], at: u64) -> io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(f, b, at);
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < b.len() {
            match std::os::windows::fs::FileExt::seek_read(f, &mut b[done..], at + done as u64)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                n => done += n,
            }
        }
        Ok(())
    }
}

fn digest(h: Sha256) -> Digest {
    let b: [u8; 32] = h.finalize().into();
    let half = |r: std::ops::Range<usize>| b[r].iter().fold(0, |n, x| n << 8 | u128::from(*x));
    Digest { hi: half(0..16), lo: half(16..32) }
}

/// Hashes a file: each block and the whole.
fn hash(f: &File, bytes: u64) -> io::Result<(Vec<Digest>, Digest)> {
    let mut whole = Sha256::new();
    let mut all = vec![];
    let mut b = vec![0; BLOCK as usize];
    while let Some((at, n)) = span(bytes, all.len() as u64) {
        read_at(f, &mut b[..n], at)?;
        whole.update(&b[..n]);
        all.push(crypto::sha(&b[..n]));
    }
    Ok((all, digest(whole)))
}

/// `moenet-net layout`: a list for files that no published list has.
pub fn describe(dir: &Path, files: &str) -> Result<Digest> {
    let mut own = Own { kind: "moenet-files-v1".into(), files: vec![] };
    for name in files.split(',').map(str::trim) {
        let f = existing(&dir.join(name))?.ok_or_else(|| fatal(format!("there is no {name}")))?;
        let bytes = f.metadata()?.len();
        if bytes > LARGEST {
            return Err(fatal(format!("{name} is too large")));
        }
        let sha256 = crypto::text(hash(&f, bytes)?.1);
        own.files.push(Entry { part: name.into(), file: name.into(), bytes, sha256 });
    }
    let text = serde_json::to_string(&own)?;
    let sha256 = crypto::sha(text.as_bytes());
    Layout::parse(&text, sha256)?.save(dir)?;
    Ok(sha256)
}

/// What an owner shares: these parts of this list, and nothing else.
pub struct Folder {
    pub layout: Layout,
    files: Vec<Option<Mutex<State>>>,
    dir: PathBuf,
}

/// A file is hashed once before its first block leaves.
enum State {
    New,
    Good(Arc<Good>),
    Bad,
}

/// Its content was the one in the list. Each block is compared again before
/// it leaves, because somebody may change the file later.
struct Good {
    file: File,
    blocks: Vec<Digest>,
}

impl Folder {
    pub fn open(dir: &Path, sha256: Digest, parts: &str) -> Result<Self> {
        let layout = Layout::read(dir, sha256)?;
        let chosen = layout.choose(parts)?;
        let mut files = vec![];
        for (i, item) in layout.items.iter().enumerate() {
            let here = chosen.contains(&i)
                && existing(&dir.join(&item.file))?.is_some_and(|f| f.metadata().is_ok_and(|m| m.len() == item.bytes));
            files.push(here.then(|| Mutex::new(State::New)));
        }
        let f = Self { layout, files, dir: dir.into() };
        if f.has().is_empty() {
            return Err(fatal(format!("{} has none of these files in their right size", dir.display())));
        }
        Ok(f)
    }

    /// Positions in the list.
    pub fn has(&self) -> Vec<u16> {
        (0..).zip(&self.files).filter(|(_, f)| f.is_some()).map(|(i, _)| i).collect()
    }

    /// The position of an asked block's file.
    pub fn find(&self, sha256: Digest, index: u64) -> Option<usize> {
        let found = |i: &usize| same(self.layout.items[*i].sha256, sha256) && self.files[*i].is_some();
        let i = (0..self.files.len()).find(found)?;
        span(self.layout.items[i].bytes, index).map(|_| i)
    }

    fn good(&self, i: usize) -> Result<Arc<Good>> {
        let item = &self.layout.items[i];
        let state = self.files[i].as_ref().ok_or("this file isn't shared")?;
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*state, State::New) {
            *state = State::Bad;
            let path = self.dir.join(&item.file);
            let file = existing(&path)?.ok_or("a shared file is missing")?;
            let (blocks, whole) = hash(&file, item.bytes)?;
            if file.metadata()?.len() == item.bytes && same(whole, item.sha256) {
                *state = State::Good(Arc::new(Good { file, blocks }));
            } else {
                eprintln!("moenet_warning,{} isn't the file in the list, and stays here", path.display());
            }
        }
        match &*state {
            State::Good(g) => Ok(g.clone()),
            _ => Err("a shared file is damaged".into()),
        }
    }

    pub fn block(&self, i: usize, index: u64) -> Result<(Digest, Vec<u8>)> {
        let good = self.good(i)?;
        let (at, n) = span(self.layout.items[i].bytes, index).ok_or("no such block")?;
        let mut b = vec![0; n];
        read_at(&good.file, &mut b, at)?;
        let d = crypto::sha(&b);
        if !good.blocks.get(index as usize).is_some_and(|g| same(*g, d)) {
            return Err("a shared file has changed".into());
        }
        Ok((d, b))
    }
}

/// A file on its way in, as NAME.partial. NAME.blocks has the digests of its
/// blocks, so that a start after a crash finds the part that is good.
pub struct Incoming {
    dir: PathBuf,
    name: String,
    sha256: Digest,
    file: File,
    journal: File,
    whole: Sha256,
    pub progress: Progress,
    unsaved: u64,
}

fn beside(dir: &Path, name: &str, end: &str) -> PathBuf {
    dir.join(format!("{name}.{end}"))
}

impl Incoming {
    /// None if the file is already there.
    pub fn open(dir: &Path, item: &Item) -> Result<Option<Self>> {
        let (path, journal) = (beside(dir, &item.file, "partial"), beside(dir, &item.file, "blocks"));
        if present(dir, item)? {
            // A crash between the last two steps leaves these.
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(&journal);
            return Ok(None);
        }
        let open = |p: &Path| {
            plain(p, OpenOptions::new().read(true).write(true).create(true).truncate(false))
                .map_err(|e| fatal(format!("cannot write {}: {e}", p.display())))
        };
        let file = open(&path)?;
        // Not for good: our own last attempt may still be ending.
        file.try_lock().map_err(|_| format!("another program is writing {}", path.display()))?;
        let mut s = Self {
            dir: dir.into(),
            name: item.file.clone(),
            sha256: item.sha256,
            file,
            journal: open(&journal)?,
            whole: Sha256::new(),
            progress: Progress::new(item.bytes).ok_or("this file is too large")?,
            unsaved: 0,
        };
        s.resume(item.bytes).map_err(|e| s.failed(e))?;
        Ok(Some(s))
    }

    fn resume(&mut self, bytes: u64) -> io::Result<()> {
        let have = self.file.metadata()?.len().min(bytes);
        let mut b = vec![0; BLOCK as usize];
        let (mut i, mut end, mut old) = (0, 0, [0; 32]);
        while let Some((at, n)) = span(bytes, i) {
            if at + n as u64 > have || (&self.journal).read_exact(&mut old).is_err() {
                break;
            }
            read_at(&self.file, &mut b[..n], at)?;
            if Sha256::digest(&b[..n])[..] != old {
                break;
            }
            self.whole.update(&b[..n]);
            self.progress.ask();
            self.progress.wrote();
            (i, end) = (i + 1, at + n as u64);
        }
        self.file.set_len(end)?;
        self.file.seek(SeekFrom::Start(end))?;
        self.journal.set_len(32 * i)?;
        self.journal.seek(SeekFrom::Start(32 * i))?;
        Ok(())
    }

    fn failed(&self, e: io::Error) -> crate::Error {
        fatal(format!("cannot write {}: {e}", beside(&self.dir, &self.name, "partial").display()))
    }

    /// The expected block, with the digest that came with it.
    pub fn put(&mut self, sha256: Digest, b: &[u8]) -> Result<()> {
        let (_, n) = self.progress.expects().ok_or("nobody asked for this block")?;
        if b.len() != n || !same(crypto::sha(b), sha256) {
            return Err("a block arrived damaged".into());
        }
        let save = |s: &mut Self| {
            s.file.write_all(b)?;
            s.journal.write_all(&[sha256.hi.to_be_bytes(), sha256.lo.to_be_bytes()].concat())?;
            s.unsaved += n as u64;
            if s.unsaved >= SYNC {
                s.file.sync_data()?;
                s.unsaved = 0;
            }
            Ok(())
        };
        save(self).map_err(|e| self.failed(e))?;
        self.whole.update(b);
        self.progress.wrote();
        Ok(())
    }

    /// Gives the file its name if it is the one in the list.
    pub fn finish(self) -> Result<()> {
        let (path, journal) = (beside(&self.dir, &self.name, "partial"), beside(&self.dir, &self.name, "blocks"));
        let (got, pinned) = (digest(self.whole.clone()), self.sha256);
        if !self.progress.accept((got.hi, got.lo), (pinned.hi, pinned.lo)) {
            drop(self.file);
            let _ = std::fs::remove_file(&journal);
            let _ = std::fs::remove_file(&path);
            return Err(fatal(format!("{} arrived with a wrong SHA-256 and was deleted. The other side is damaged, or not honest", self.name)));
        }
        let name = self.dir.join(&self.name);
        let publish = || {
            self.file.sync_all()?;
            // Never over an existing file.
            match std::fs::hard_link(&path, &name) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => return Err(e),
                // Some file systems have no such links.
                Err(_) if std::fs::symlink_metadata(&name).is_err() => std::fs::rename(&path, &name)?,
                Err(e) => return Err(e),
                Ok(()) => std::fs::remove_file(&path)?,
            }
            let _ = std::fs::remove_file(&journal);
            #[cfg(unix)]
            File::open(&self.dir)?.sync_all()?;
            Ok(())
        };
        publish().map_err(|e| fatal(format!("cannot save {}: {e}", name.display())))
    }
}

/// Whether the file has its final name. It only got that after its whole
/// content was checked.
fn present(dir: &Path, item: &Item) -> Result<bool> {
    let path = dir.join(&item.file);
    match existing(&path)? {
        None => Ok(false),
        Some(f) if f.metadata()?.len() == item.bytes => Ok(true),
        Some(_) => Err(fatal(format!("{} has another size than in the list. Move it away first", path.display()))),
    }
}

/// Files of this choice that are still missing. Fails without enough space.
pub fn missing(dir: &Path, layout: &Layout, chosen: &[usize]) -> Result<Vec<usize>> {
    let (mut all, mut need) = (vec![], 0u64);
    for &i in chosen {
        let item = &layout.items[i];
        if !present(dir, item)? {
            let part = existing(&beside(dir, &item.file, "partial"))?.map_or(Ok(0), |f| f.metadata().map(|m| m.len()))?;
            need = need.saturating_add(item.bytes.saturating_sub(part));
            all.push(i);
        }
    }
    let free = platform::free(dir).map_err(|e| fatal(format!("cannot tell how much space is left: {e}")))?;
    if need > 0 && need.saturating_add(SPARE) > free {
        let gb = |n| n as f64 / 1e9;
        return Err(fatal(format!("not enough space in {}: {:.1} GB and 1 GB spare needed, {:.1} GB free", dir.display(), gb(need), gb(free))));
    }
    Ok(all)
}

/// Checks files that are there against the list.
pub fn verify(dir: &Path, item: &Item) -> Result<()> {
    let path = dir.join(&item.file);
    let good = match existing(&path)? {
        Some(f) => same(hash(&f, item.bytes)?.1, item.sha256),
        None => false,
    };
    if !good {
        return Err(fatal(format!("{} isn't the file in the list. Move it away, then run this again", path.display())));
    }
    Ok(())
}

#[cfg(test)]
#[path = "share_files_tests.rs"]
pub mod tests;
