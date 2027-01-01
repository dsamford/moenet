//! Model files between the owners, in both directions. One side asks, the
//! other side gives. The worker opens the connection in both cases.
//!
//! Nobody names a path: both owners choose a model, which is a list of files
//! with their SHA-256, and the one who asks names a file's digest and the
//! number of a block. That says enough for asking several givers later.
use crate::{
    class::MBPS,
    client::{login, meanwhile, refused},
    crypto,
    limit::{Budget, Limited},
    link,
    modules::{Desk, Here},
    platform,
    rules::{pause, Digest},
    server::{carry, message, ticker},
    share_files::{missing, model, verify, Folder, Incoming, Layout},
    share_rules::WINDOW,
    state::{self, Credentials, Enrolment},
    wire::{self, put, Address, Purpose},
    Final, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, HashSet},
    fs::{File, OpenOptions},
    future::Future,
    path::{Path, PathBuf},
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncWrite, AsyncWriteExt},
    sync::{mpsc, oneshot, watch},
    task::{spawn_blocking, spawn_local, AbortHandle},
    time::{interval, sleep, timeout, Instant},
};

pub const NAME: &str = "files";
const VERSION: u32 = 1;
/// For a worker to open its connection after the coordinator's owner asked.
const COME: Duration = Duration::from_secs(30);
/// Both sides give a sign of life every 5 s, also during a pause.
const SILENT: Duration = Duration::from_secs(30);
/// Of a block, in one message. With its length it is one TLS record, and one
/// step of a limit. So many transfers can share a low one.
const PIECE: usize = (16 << 10) - 4;
const LOOK: Duration = Duration::from_secs(1);

const TAKEN: &str = "files are on their way between these two already";
const LATE: &str = "the worker didn't open its connection";

/// From the side that asks.
#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
enum Ask {
    /// First: which model. Answer: `Opened`, then the list itself.
    Open { version: u32, model: String },
    /// Answer: `Block`, then its bytes in messages of any length.
    Block { file: String, index: u64 },
    /// Wait before the next block, or go on.
    Hold { on: bool },
    /// The last message.
    Done {},
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Opened {
    /// Positions in the list.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    files: Vec<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refused: Option<Why>,
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
enum Why {
    Version,
    /// The owner doesn't share this model with this side.
    NotShared,
    /// Another transfer with the same worker is running.
    Busy,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    /// None if the file can't be read, or has changed.
    sha256: Option<String>,
}

/// Coordinator to worker, as a note.
#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
enum Call {
    /// My owner asks for files. Open a connection to give them.
    Bring {},
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
enum Say {
    NotShared {},
}

/// What one owner shares.
pub struct Options {
    pub dir: PathBuf,
    pub model: String,
    pub parts: String,
    /// Upload limit for files in Mbit/s, for all connections together. The
    /// limits for the line count as well.
    pub mbps: Option<u32>,
    /// Also while this side runs a session.
    pub during: bool,
}

pub struct Shared {
    folder: Folder,
    during: bool,
    budget: Arc<Budget>,
}

impl Shared {
    pub fn open(o: &Options) -> Result<Self> {
        if o.mbps.is_some_and(|m| !MBPS.contains(&m)) {
            return Err(Final("expected a limit between 1 and 100000 Mbit/s".into()).into());
        }
        let folder = Folder::open(&o.dir, model(&o.model)?, &o.parts)?;
        eprintln!("moenet_sharing,{},{} files", crypto::text(folder.layout.sha256), folder.has().len());
        Ok(Self { folder, during: o.during, budget: Arc::new(Budget::new(o.mbps)) })
    }
}

/// Held while a worker runs a session. Its owner's other programs see it too,
/// and the system takes it back if the program is killed.
pub fn running(state: &Path) -> Option<File> {
    let f = flag(state)?;
    f.lock().ok()?;
    Some(f)
}

fn flag(state: &Path) -> Option<File> {
    let path = state::folder(state).join("session.lock");
    OpenOptions::new().write(true).create(true).truncate(false).open(path).ok()
}

fn in_session(state: &Path) -> bool {
    flag(state).is_some_and(|f| f.try_lock_shared().is_err())
}

/// The side that gives. It only ever holds one block.
async fn give<R: AsyncRead + Unpin>(
    r: R,
    mut w: impl AsyncWrite + Unpin,
    shared: std::result::Result<Arc<Shared>, Why>,
    busy: &impl Fn() -> bool,
) -> Result<()> {
    let (mut r, m) = message(r).await;
    let Ask::Open { version, model } = wire::parse(&m?)? else { return Err("expected a model first".into()) };
    let shared = shared.and_then(|s| match version {
        VERSION if model == crypto::text(s.folder.layout.sha256) => Ok(s),
        VERSION => Err(Why::NotShared),
        _ => Err(Why::Version),
    });
    let shared = match shared {
        Ok(s) => s,
        Err(why) => {
            put(&mut w, &Opened { files: vec![], refused: Some(why) }).await?;
            let _ = timeout(wire::STEP, w.shutdown()).await;
            return Ok(());
        }
    };
    let mut w = Limited::new(w, shared.budget.clone());
    let folder = &shared.folder;
    put(&mut w, &Opened { files: folder.has(), refused: None }).await?;
    wire::frame(&mut w, folder.layout.text.as_bytes()).await?;
    let held = AtomicBool::new(false);
    let (send, mut asked) = mpsc::channel(WINDOW as usize);
    let reads = async {
        loop {
            let m;
            (r, m) = message(r).await;
            match wire::parse(&m?)? {
                Ask::Block { file, index } => {
                    let i = folder.find(crypto::digest(&file)?, index).ok_or("asked for something that isn't shared")?;
                    send.try_send((i, index)).map_err(|_| "asked for too many blocks at once")?;
                }
                Ask::Hold { on } => held.store(on, Ordering::Relaxed),
                Ask::Done {} => return Result::Ok(()),
                Ask::Open { .. } => return Err("asked for a second model".into()),
            }
        }
    };
    let writes = async {
        loop {
            let (i, index) = meanwhile(&mut w, asked.recv()).await?.ok_or("nobody asks")?;
            let wait = || held.load(Ordering::Relaxed) || !shared.during && busy();
            while wait() {
                meanwhile(&mut w, sleep(Duration::from_millis(250))).await?;
            }
            let s = shared.clone();
            let read = spawn_blocking(move || s.folder.block(i, index));
            let (sha256, b) = match meanwhile(&mut w, read).await?? {
                Ok(b) => b,
                Err(e) => {
                    put(&mut w, &Block { sha256: None }).await?;
                    return Err(e);
                }
            };
            put(&mut w, &Block { sha256: Some(crypto::text(sha256)) }).await?;
            for piece in b.chunks(PIECE) {
                wire::frame(&mut w, piece).await?;
            }
        }
    };
    tokio::select! {
        // The other side may hang up right after its `Done`.
        biased;
        r = reads => r,
        r = writes => r,
    }
}

/// One block of `n` bytes.
async fn block<R: AsyncRead + Unpin>(r: R, n: usize) -> (R, Result<(Digest, Vec<u8>)>) {
    let (mut r, m) = message(r).await;
    let head = m.and_then(|m| {
        let none = || Final("the other side can't read this file, or it has changed there".into());
        crypto::digest(&wire::parse::<Block>(&m)?.sha256.ok_or_else(none)?)
    });
    let sha256 = match head {
        Ok(d) => d,
        Err(e) => return (r, Err(e)),
    };
    let mut all = Vec::with_capacity(n);
    while all.len() < n {
        let m;
        (r, m) = message(r).await;
        match m {
            Ok(m) if m.len() <= n - all.len() => all.extend(m),
            Ok(_) => return (r, Err("a block is longer than its file".into())),
            Err(e) => return (r, Err(e)),
        }
    }
    (r, Ok((sha256, all)))
}

/// `moenet-net fetch`, on either side.
pub struct Fetch {
    pub state: PathBuf,
    /// On the coordinator: from whom.
    pub worker: Option<String>,
    pub model: String,
    pub parts: String,
    pub to: PathBuf,
    pub during: bool,
    /// Reads all files again at the end, also those that were there.
    pub verify: bool,
}

/// Connects again until everything is there, or trying again can't help.
pub async fn fetch(f: Fetch, mut stop: watch::Receiver<bool>) -> Result<()> {
    let model = model(&f.model)?;
    std::fs::create_dir_all(&f.to)?;
    let mut failures = 0;
    loop {
        let got = Cell::new(false);
        let result = tokio::select! {
            r = attempt(&f, model, &got) => r,
            _ = stop.wait_for(|s| *s) => return Err("stopped. The same command goes on from here".into()),
        };
        match result {
            Ok((layout, chosen)) => return finish(f, layout, chosen).await,
            Err(e) if e.is::<Final>() => return Err(e),
            Err(e) => eprintln!("moenet_files_offline,{e}"),
        }
        failures = if got.get() { 0 } else { failures + 1 };
        let ms = pause(failures, u32::from_ne_bytes(crypto::random()?));
        tokio::select! {
            _ = sleep(Duration::from_millis(ms)) => (),
            _ = stop.wait_for(|s| *s) => (),
        }
    }
}

async fn finish(f: Fetch, layout: Layout, chosen: Vec<usize>) -> Result<()> {
    if f.verify {
        spawn_blocking(move || chosen.iter().try_for_each(|i| verify(&f.to, &layout.items[*i]))).await??;
    }
    eprintln!("moenet_files,complete");
    Ok(())
}

async fn attempt(f: &Fetch, model: Digest, got: &Cell<bool>) -> Result<(Layout, Vec<usize>)> {
    let Some(worker) = &f.worker else {
        let e: Enrolment = state::load(&Enrolment::path(&f.state))
            .map_err(|_| Final("enrol this worker first with `join`. On the coordinator add --worker".into()))?;
        let c = Credentials::load(&f.state)?;
        c.in_force()?;
        let tls = login(&e.server, crypto::digest(&e.pin)?, &c, Purpose::Fetch).await?;
        // `work` has to outlive a mistake here. This command can simply end.
        let tls = tls.map_err(|r| Final(refused(r).to_string()))?;
        return take(tls, f, model, got, async || in_session(&f.state)).await;
    };
    let (s, _) = link::call(&f.state, json!({"command": NAME, "id": worker})).await.map_err(|e| {
        match e.to_string() {
            s if [TAKEN, LATE, link::AWAY].contains(&s.as_str()) => e,
            s => Final(s).into(),
        }
    })?;
    let busy = async || {
        let list = link::call(&f.state, json!({"command": "list"})).await;
        let workers = list.ok().and_then(|(_, v)| v["workers"].as_array().cloned());
        workers.is_some_and(|w| w.iter().any(|w| w["status"] == "running"))
    };
    take(s, f, model, got, busy).await
}

/// The side that asks. It writes only into its own folder, and only files
/// that its owner chose.
async fn take(
    s: impl AsyncRead + AsyncWrite + Unpin,
    f: &Fetch,
    model: Digest,
    got: &Cell<bool>,
    busy: impl AsyncFn() -> bool,
) -> Result<(Layout, Vec<usize>)> {
    let (r, mut w) = io::split(s);
    put(&mut w, &Ask::Open { version: VERSION, model: crypto::text(model) }).await?;
    let (r, m) = message(r).await;
    let o: Opened = wire::parse(&m?)?;
    match o.refused {
        None => (),
        Some(Why::Busy) => return Err(TAKEN.into()),
        Some(Why::NotShared) => return Err(Final("the other owner doesn't share this model".into()).into()),
        Some(Why::Version) => return Err(Final("the other side has another version of moenet-net".into()).into()),
    }
    let (mut r, m) = message(r).await;
    let text = String::from_utf8(m?).map_err(|_| "the list of files isn't text")?;
    let (to, parts) = (f.to.clone(), f.parts.clone());
    let plan = spawn_blocking(move || {
        let layout = Layout::parse(&text, model)?;
        let chosen = layout.choose(&parts)?;
        let need = missing(&to, &layout, &chosen)?;
        let lacks = need.iter().filter(|i| !o.files.contains(&(**i as u16)));
        let lacks: Vec<_> = lacks.map(|i| layout.items[*i].part.clone()).collect();
        if !lacks.is_empty() {
            return Err(Final(format!("the other owner doesn't have or share: {}", lacks.join(", "))).into());
        }
        layout.save(&to)?;
        Result::Ok((Arc::new(layout), chosen, need))
    });
    let (layout, chosen, need) = meanwhile(&mut w, plan).await???;
    let mut beat = ticker();
    let mut look = interval(LOOK);
    let mut held = false;
    for i in need {
        let item = &layout.items[i];
        let (to, all) = (f.to.clone(), layout.clone());
        let open = spawn_blocking(move || Incoming::open(&to, &all.items[i]));
        let Some(mut file) = meanwhile(&mut w, open).await??? else { continue };
        let from = file.progress.done() * crate::share_rules::BLOCK;
        eprintln!("moenet_file,{},{} of {} MB are here", item.file, from / 1_000_000, item.bytes / 1_000_000);
        let (begin, mut line, mut bytes) = (Instant::now(), Instant::now(), 0);
        while !file.progress.is_whole() {
            if !f.during && (held || file.progress.expects().is_none()) && busy().await != held {
                held = !held;
                put(&mut w, &Ask::Hold { on: held }).await?;
            }
            while let Some(index) = if held { None } else { file.progress.ask() } {
                put(&mut w, &Ask::Block { file: crypto::text(item.sha256), index }).await?;
            }
            let Some((_, n)) = file.progress.expects() else {
                meanwhile(&mut w, sleep(LOOK)).await?;
                continue;
            };
            let mut reading = Box::pin(block(r, n));
            let (sha256, b) = loop {
                tokio::select! {
                    (back, b) = &mut reading => {
                        r = back;
                        break b?;
                    }
                    _ = beat.tick() => wire::beat(&mut w).await?,
                    _ = look.tick(), if !f.during => if busy().await != held {
                        held = !held;
                        put(&mut w, &Ask::Hold { on: held }).await?;
                    },
                }
            };
            bytes += n;
            let save = spawn_blocking(move || file.put(sha256, &b).map(|()| file));
            file = meanwhile(&mut w, save).await???;
            got.set(true);
            if line.elapsed() > SILENT {
                line = Instant::now();
                let rate = bytes as f64 * 8e-6 / begin.elapsed().as_secs_f64();
                eprintln!("moenet_file,{},{:.1}%,{rate:.0} Mbit/s", item.file, 100. * (from as f64 + bytes as f64) / item.bytes as f64);
            }
        }
        meanwhile(&mut w, spawn_blocking(move || file.finish())).await???;
        let rate = bytes as f64 * 8e-6 / begin.elapsed().as_secs_f64();
        eprintln!("moenet_file,{},complete,{rate:.0} Mbit/s", item.file);
    }
    put(&mut w, &Ask::Done {}).await?;
    let _ = timeout(wire::STEP, w.shutdown()).await;
    Ok((Arc::into_inner(layout).ok_or("the list of files is still in use")?, chosen))
}

/// The coordinator's end.
#[derive(Default)]
pub struct Shelf {
    share: RefCell<Option<(Arc<Shared>, Who)>>,
    /// Local programs that wait for a worker's connection.
    waiting: RefCell<HashMap<u128, (u64, platform::Stream)>>,
    /// One transfer per worker. It ends with this sender.
    moving: RefCell<HashMap<u128, Moving>>,
    next: Cell<u64>,
}

struct Moving {
    id: u64,
    giving: bool,
    _end: oneshot::Sender<()>,
}

enum Who {
    All,
    These(HashSet<u128>),
}

struct Place {
    desk: Rc<Desk>,
    code: u128,
    id: u64,
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut all = self.desk.files.moving.borrow_mut();
        if all.get(&self.code).is_some_and(|m| m.id == self.id) {
            all.remove(&self.code);
        }
    }
}

impl Shelf {
    fn id(&self) -> u64 {
        self.next.replace(self.next.get() + 1)
    }

    fn for_worker(&self, code: u128) -> std::result::Result<Arc<Shared>, Why> {
        match &*self.share.borrow() {
            Some((s, Who::All)) => Ok(s.clone()),
            Some((s, Who::These(w))) if w.contains(&code) => Ok(s.clone()),
            _ => Err(Why::NotShared),
        }
    }
}

fn enter(desk: &Rc<Desk>, code: u128, giving: bool) -> Option<(Place, oneshot::Receiver<()>)> {
    let mut all = desk.files.moving.borrow_mut();
    if all.contains_key(&code) {
        return None;
    }
    let ((end, ended), id) = (oneshot::channel(), desk.files.id());
    all.insert(code, Moving { id, giving, _end: end });
    Some((Place { desk: desk.clone(), code, id }, ended))
}

/// Until the transfer ends, somebody ends it, or the certificate does.
async fn limited(work: impl Future<Output = Result<()>>, ended: oneshot::Receiver<()>, left: Duration) -> Result<()> {
    tokio::select! {
        r = work => r,
        _ = ended => Err("the transfer was ended here".into()),
        _ = sleep(left) => Err("the worker's certificate has expired".into()),
    }
}

/// A worker wants files from this coordinator.
pub async fn asked(
    desk: Rc<Desk>,
    s: impl AsyncRead + AsyncWrite + Unpin,
    code: u128,
    left: Duration,
    busy: impl Fn() -> bool,
) -> Result<()> {
    let (r, w) = io::split(s);
    let w = Limited::new(w, desk.links.line(code));
    let Some((_place, ended)) = enter(&desk, code, true) else {
        return give(r, w, Err(Why::Busy), &busy).await;
    };
    eprintln!("moenet_files,{} asks for files", crypto::code_text(code));
    limited(give(r, w, desk.files.for_worker(code), &busy), ended, left).await
}

/// A worker brings the files that this coordinator's owner asked for.
pub async fn brought(desk: Rc<Desk>, s: impl AsyncRead + AsyncWrite + Unpin, code: u128, left: Duration) -> Result<()> {
    let waiting = desk.files.waiting.borrow_mut().remove(&code);
    let (_, mut local) = waiting.ok_or("nobody asked this worker for files")?;
    let Some((_place, ended)) = enter(&desk, code, false) else {
        return put(&mut local, &json!({"error": TAKEN})).await;
    };
    put(&mut local, &json!({"value": "open"})).await?;
    let ((r, w), (local_r, local_w)) = (io::split(s), io::split(local));
    let work = async {
        tokio::try_join!(carry(local_r, w, SILENT), carry(r, local_w, SILENT))?;
        Ok(())
    };
    limited(work, ended, left).await
}

/// The owner's `fetch --worker`. It gets the worker's connection or an error.
pub fn bring(desk: Rc<Desk>, code: u128, mut local: platform::Stream) {
    let free = !desk.files.moving.borrow().contains_key(&code) && !desk.files.waiting.borrow().contains_key(&code);
    let why = match free {
        false => Some(TAKEN),
        true if desk.send(code, NAME, json!(Call::Bring {})) => None,
        true => Some(link::AWAY),
    };
    spawn_local(async move {
        if let Some(why) = why {
            let _ = put(&mut local, &json!({"error": why})).await;
            return;
        }
        let id = desk.files.id();
        desk.files.waiting.borrow_mut().insert(code, (id, local));
        sleep(COME).await;
        if desk.files.waiting.borrow().get(&code).is_some_and(|w| w.0 == id) {
            turn_away(&desk, code, LATE);
        }
    });
}

fn turn_away(desk: &Desk, code: u128, why: &'static str) {
    if let Some((_, mut local)) = desk.files.waiting.borrow_mut().remove(&code) {
        spawn_local(async move { put(&mut local, &json!({"error": why})).await });
    }
}

/// A note from a worker.
pub fn receive(desk: &Desk, code: u128, body: Value) -> Result<()> {
    let Say::NotShared {} = serde_json::from_value(body).map_err(|_| "invalid note about files")?;
    turn_away(desk, code, "this worker's owner doesn't share files. That needs `work --share`");
    Ok(())
}

/// This worker was revoked.
pub fn gone(desk: &Desk, code: u128) {
    desk.files.moving.borrow_mut().remove(&code);
    desk.files.waiting.borrow_mut().remove(&code);
}

pub fn stop(desk: &Desk) {
    desk.files.moving.borrow_mut().clear();
    desk.files.waiting.borrow_mut().clear();
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
enum Order {
    Share { dir: PathBuf, model: String, parts: String, mbps: Option<u32>, during: bool, workers: String },
    Unshare {},
}

/// The coordinator's owner shares files, or stops that.
pub fn command(desk: &Desk, body: Value) -> Result<Value> {
    let order = serde_json::from_value(body).map_err(|_| "invalid command about files")?;
    let share = match order {
        Order::Unshare {} => None,
        Order::Share { dir, model, parts, mbps, during, workers } => {
            let who = match workers.as_str() {
                "all" => Who::All,
                list => Who::These(list.split(',').map(crypto::parse_code).collect::<Result<_>>()?),
            };
            Some((Arc::new(Shared::open(&Options { dir, model, parts, mbps, during })?), who))
        }
    };
    // Whoever gets files by the old rule asks again under the new one.
    desk.files.moving.borrow_mut().retain(|_, m| !m.giving);
    let text = match &share {
        Some((s, _)) => format!("Sharing {} files until the coordinator stops", s.folder.has().len()),
        None => "Sharing no files".into(),
    };
    *desk.files.share.borrow_mut() = share;
    Ok(text.into())
}

/// `moenet-net share` and `unshare`. `workers` is `all` or a list of codes.
pub async fn share(state: &Path, o: Option<(Options, String)>) -> Result<String> {
    let order = match o {
        Some((o, workers)) => {
            Order::Share { dir: o.dir, model: o.model, parts: o.parts, mbps: o.mbps, during: o.during, workers }
        }
        None => Order::Unshare {},
    };
    let (_, v) = link::call(state, json!({"command": "module", "module": NAME, "body": order})).await?;
    Ok(v.as_str().unwrap_or_default().into())
}

/// The worker's end.
pub struct Files {
    shared: Option<Arc<Shared>>,
    state: PathBuf,
    server: Address,
    pin: Digest,
    task: Mutex<Option<AbortHandle>>,
}

impl Files {
    pub fn new(shared: Option<Arc<Shared>>, state: PathBuf, server: Address, pin: Digest) -> Self {
        Self { shared, state, server, pin, task: Mutex::default() }
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        if let Some(t) = self.task.get_mut().ok().and_then(Option::take) {
            t.abort();
        }
    }
}

/// A note from the coordinator.
pub fn answer(here: &Here, body: Value) -> Result<()> {
    let Call::Bring {} = serde_json::from_value(body).map_err(|_| "invalid note about files")?;
    let f = &here.files;
    let Some(shared) = f.shared.clone() else {
        here.send(NAME, json!(Say::NotShared {}));
        return Ok(());
    };
    let (state, server, pin, line) = (f.state.clone(), f.server.clone(), f.pin, here.line.clone());
    let task = tokio::spawn(async move {
        let result = async {
            let c = Credentials::load(&state)?;
            c.in_force()?;
            let tls = login(&server, pin, &c, Purpose::Serve).await?.map_err(refused)?;
            eprintln!("moenet_files,the coordinator's owner asks for files");
            let (r, w) = io::split(tls);
            give(r, Limited::new(w, line), Ok(shared), &|| in_session(&state)).await
        };
        match result.await {
            Ok(()) => eprintln!("moenet_files,done"),
            Err(e) => eprintln!("moenet_files_offline,{e}"),
        }
    });
    // The coordinator allows one at a time, so an older one is dead.
    let mut old = f.task.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(t) = old.replace(task.abort_handle()) {
        t.abort();
    }
    Ok(())
}

#[cfg(test)]
#[path = "share_tests.rs"]
mod tests;
