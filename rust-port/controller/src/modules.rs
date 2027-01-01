//! Features beside the sessions, each in a file of its own. Their small
//! messages share one more connection per worker, which also lives during a
//! session. A new module adds one line to `receive`, `command` and `answer`.
//!
//! A note may get lost when a connection ends. Modules that can't live with
//! that ask again. Both sides treat each note as written by a stranger: a
//! member can be broken or hostile.
use crate::{
    class::{self, Ends, Line, Links},
    client::{login, refused},
    crypto, farewell, peers, report, share,
    rules::{pause, Digest},
    server::ticker,
    state::Credentials,
    wire::{self, put, Address, Note, Purpose, MEMBER},
    Result,
};
use serde_json::Value;
use std::{
    cell::{Cell, RefCell},
    collections::HashMap,
    path::PathBuf,
    rc::Rc,
    sync::Arc,
    time::Duration,
};
use tokio::{
    io::{self, AsyncRead, AsyncWrite, AsyncWriteExt},
    sync::mpsc,
    task::JoinHandle,
    time::{sleep, timeout},
};

/// Notes that may wait for a slow connection. Then `send` drops them.
const QUEUE: usize = 32;
const LOST: Duration = Duration::from_secs(15);
/// A connection is renewed after this time, and with it the certificate.
const DAY: Duration = Duration::from_secs(24 * 3600);

/// The coordinator's end.
#[derive(Default)]
pub struct Desk {
    places: RefCell<HashMap<u128, (u64, mpsc::Sender<Note>)>>,
    next: Cell<u64>,
    pub ends: RefCell<HashMap<u128, farewell::Last>>,
    pub links: Links,
    pub peers: peers::Broker,
    pub files: share::Shelf,
    pub reports: RefCell<report::Book>,
}

/// A note for the coordinator from the worker `code`. It must not wait.
fn receive(desk: &Desk, code: u128, note: Note) -> Result<()> {
    match note.module.as_str() {
        farewell::NAME => farewell::receive(desk, code, note.body),
        class::NAME => class::receive(desk, code, note.body),
        peers::NAME => peers::receive(desk, code, note.body),
        share::NAME => share::receive(desk, code, note.body),
        report::NAME => report::receive(desk, code, note.body),
        _ => Err("a note for an unknown module".into()),
    }
}

/// A local program asks a module. It must not wait for a worker.
pub fn command(desk: &Rc<Desk>, module: &str, body: Value) -> Result<Value> {
    match module {
        farewell::NAME => farewell::command(desk, body),
        class::NAME => class::command(desk, body),
        peers::NAME => peers::command(desk, body),
        share::NAME => share::command(desk, body),
        report::NAME => report::command(desk, body),
        _ => Err("unknown module".into()),
    }
}

/// What a worker's modules keep while the program runs, each in a field.
pub struct Here {
    /// Weak, because the connection ends with its last sender.
    send: mpsc::WeakSender<Note>,
    pub line: Arc<Line>,
    pub peers: Arc<peers::Peers>,
    pub files: share::Files,
    pub reports: report::Outbox,
}

impl Here {
    /// False if the connection is too slow, or ends.
    pub fn send(&self, module: &str, body: Value) -> bool {
        let note = Note { module: module.into(), body };
        self.send.upgrade().is_some_and(|s| s.try_send(note).is_ok())
    }
}

/// A note for this worker from its coordinator. It must not wait: longer work
/// belongs into a task, which answers with `Here::send`.
fn answer(here: &Arc<Here>, note: Note) -> Result<()> {
    match note.module.as_str() {
        class::NAME => class::answer(here, note.body),
        peers::NAME => peers::answer(here, note.body),
        share::NAME => share::answer(here, note.body),
        report::NAME => report::answer(here, note.body),
        _ => Err("a note for an unknown module".into()),
    }
}

impl Desk {
    pub fn new(links: Links) -> Self {
        Self { links, ..Self::default() }
    }

    /// False if this worker has no connection for notes, or a slow one.
    pub fn send(&self, code: u128, module: &str, body: Value) -> bool {
        let note = Note { module: module.into(), body };
        self.places.borrow().get(&code).is_some_and(|(_, s)| s.try_send(note).is_ok())
    }

    /// The workers with a connection for notes.
    pub fn connected(&self) -> Vec<u128> {
        self.places.borrow().keys().copied().collect()
    }

    /// Ends this worker's connection for notes.
    pub fn end(&self, code: u128) {
        peers::gone(self, code);
        share::gone(self, code);
        self.places.borrow_mut().remove(&code);
    }

    pub fn end_all(&self) {
        peers::stop(self);
        share::stop(self);
        self.places.borrow_mut().clear();
    }

    pub fn enter(self: Rc<Self>, code: u128, ends: Ends) -> Result<Place> {
        let (send, out) = mpsc::channel(QUEUE);
        let id = self.next.replace(self.next.get() + 1);
        // The old one's task ends with its sender.
        self.places.borrow_mut().insert(code, (id, send));
        peers::back(&self, code);
        // Before any wait, so that an older connection can't come between.
        let place = Place { desk: self, code, id, out };
        class::start(&place.desk, code, ends)?;
        Ok(place)
    }
}

pub struct Place {
    desk: Rc<Desk>,
    code: u128,
    id: u64,
    out: mpsc::Receiver<Note>,
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut places = self.desk.places.borrow_mut();
        if places.get(&self.code).is_some_and(|p| p.0 == self.id) {
            places.remove(&self.code);
        }
    }
}

impl Place {
    #[cfg(test)]
    pub async fn next(&mut self) -> Option<Note> {
        self.out.recv().await
    }

    pub async fn attend(mut self, tls: impl AsyncRead + AsyncWrite + Unpin) -> Result<()> {
        let (desk, code) = (self.desk.clone(), self.code);
        carry(tls, &mut self.out, |note| receive(&desk, code, note)).await
    }
}

/// Ends without an error once nobody can send any more.
async fn carry(
    tls: impl AsyncRead + AsyncWrite + Unpin,
    out: &mut mpsc::Receiver<Note>,
    mut take: impl FnMut(Note) -> Result<()>,
) -> Result<()> {
    let (mut r, mut w) = io::split(tls);
    let reads = async {
        loop {
            // None is a sign of life.
            let Some(b) = timeout(LOST, wire::read(&mut r, MEMBER)).await.map_err(|_| "silent")?? else { continue };
            take(wire::parse(&b)?)?;
        }
    };
    let writes = async {
        let mut beat = ticker();
        loop {
            let note = tokio::select! {
                n = out.recv() => match n {
                    Some(n) => n,
                    None => return timeout(LOST, w.shutdown()).await.map_err(|_| "silent")?.map_err(Into::into),
                },
                _ = beat.tick() => {
                    timeout(LOST, wire::beat(&mut w)).await.map_err(|_| "silent")??;
                    continue;
                }
            };
            timeout(LOST, put(&mut w, &note)).await.map_err(|_| "silent")??;
        }
    };
    tokio::select! {
        r = reads => r,
        r = writes => r,
        _ = sleep(DAY) => Ok(()),
    }
}

/// A worker's end, for its modules.
pub struct Notes {
    send: mpsc::Sender<Note>,
    pub here: Arc<Here>,
    task: JoinHandle<()>,
    repeat: JoinHandle<()>,
}

impl Notes {
    pub fn send(&self, module: &str, body: Value) {
        if !self.here.send(module, body) {
            eprintln!("moenet_warning,a note of {module} is lost");
        }
    }

    /// Gives the last notes a moment.
    pub async fn close(self) {
        drop(self.send);
        self.repeat.abort();
        let end = self.task.abort_handle();
        if timeout(Duration::from_secs(3), self.task).await.is_err() {
            end.abort();
        }
    }
}

/// Keeps the connection for notes until `close`.
pub fn worker(state: PathBuf, server: Address, pin: Digest, direct: peers::Options, shared: Option<Arc<share::Shared>>) -> Result<Notes> {
    let (send, mut out) = mpsc::channel(QUEUE);
    // The coordinator's code is the first half of its pin, like a worker's.
    let line = Links::open(&state)?.line(pin.hi);
    direct.notice(&state);
    let peers = Arc::new(peers::Peers::new(direct, state.clone(), server.clone(), pin));
    let here = Arc::new(Here {
        send: send.downgrade(),
        line,
        peers,
        files: share::Files::new(shared, state.clone(), server.clone(), pin),
        reports: report::Outbox::new(state.clone()),
    });
    let repeat = tokio::spawn(report::repeat(here.clone()));
    let mine = here.clone();
    let task = tokio::spawn(async move {
        let mut failures = 0;
        while !out.is_closed() || !out.is_empty() {
            let result = async {
                let c = Credentials::load(&state)?;
                // The connection for work gets it a new one first.
                c.in_force()?;
                let tls = login(&server, pin, &c, Purpose::Notes).await?.map_err(refused)?;
                failures = 0;
                let tcp = tls.get_ref().0;
                let ends = Ends { here: tcp.local_addr().ok().map(|a| a.ip()), there: tcp.peer_addr().ok().map(|a| a.ip()) };
                class::begin(&mine, ends)?;
                carry(tls, &mut out, |note| answer(&mine, note)).await
            };
            if let Err(e) = result.await {
                eprintln!("moenet_notes_offline,{e}");
            }
            failures += 1;
            let noise = crypto::random().map_or(0, u32::from_ne_bytes);
            sleep(Duration::from_millis(pause(failures, noise))).await;
        }
    });
    Ok(Notes { send, here, task, repeat })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn note(module: &str, body: Value) -> Note {
        Note { module: module.into(), body }
    }

    /// Both ends over a pipe: notes, a hostile one, and the end of a place.
    #[tokio::test]
    async fn notes_reach_their_module_and_bad_ones_end_the_connection() {
        let desk = Rc::new(Desk::default());
        let tell = |first: Note| {
            let (a, mut b) = io::duplex(1 << 16);
            let place = desk.clone().enter(7, Ends::default()).unwrap();
            async move {
                let _ = put(&mut b, &first).await;
                // The other side's end of writing isn't a note.
                let _ = b.shutdown().await;
                place.attend(a).await.unwrap_err().to_string()
            }
        };
        tell(note(farewell::NAME, "stopped".into())).await;
        assert_eq!(desk.ends.borrow()[&7].end, farewell::End::Stopped);
        assert!(tell(note("nothing", Value::Null)).await.contains("unknown module"));
        tell(note(farewell::NAME, "x\nmoenet_approved".into())).await;
        assert_eq!(desk.ends.borrow()[&7].end, farewell::End::Stopped);
        // `revoke` ends a quiet connection, and a newer place outlives an old one.
        let (a, _b) = io::duplex(1 << 10);
        let old = desk.clone().enter(7, Ends::default()).unwrap();
        let (c, _d) = io::duplex(1 << 10);
        let new = desk.clone().enter(7, Ends::default()).unwrap();
        timeout(Duration::from_secs(1), old.attend(a)).await.unwrap().unwrap();
        assert_eq!(desk.places.borrow().len(), 1);
        assert_eq!(desk.connected(), [7]);
        // The coordinator's notes go to the newer one.
        assert!(desk.send(7, farewell::NAME, Value::Null) && !desk.send(8, farewell::NAME, Value::Null));
        desk.end(7);
        timeout(Duration::from_secs(1), new.attend(c)).await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn the_last_note_leaves_before_the_end() {
        let (send, mut out) = mpsc::channel(QUEUE);
        send.try_send(note(farewell::NAME, "done".into())).unwrap();
        drop(send);
        let (a, mut b) = io::duplex(1 << 16);
        carry(a, &mut out, |_| Ok(())).await.unwrap();
        let first = loop {
            if let Some(m) = wire::read(&mut b, MEMBER).await.unwrap() { break m }
        };
        assert_eq!(wire::parse::<Note>(&first).unwrap(), note(farewell::NAME, "done".into()));
    }
}
