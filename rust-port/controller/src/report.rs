//! One report per session, the same bytes at every site. Each worker sends its
//! part as a note, `serve` joins them with the coordinator's part and sends
//! the result back. All values are whole numbers or words from fixed lists,
//! apart from the cards' product names and random session numbers. No codes,
//! addresses, paths, prompts or error texts.
use crate::{
    offer::Attention,
    crypto,
    link::call,
    modules::{Desk, Here},
    platform,
    report_rules::{add, fine, lines, place, room, shape, SITES},
    rules::pause,
    state, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    path::{Path, PathBuf},
    pin::Pin,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard, OnceLock,
    },
    task::{Context, Poll},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{self, AsyncRead, AsyncWrite, ReadBuf},
    sync::Notify,
    task::JoinHandle,
    time::{sleep, timeout},
};

pub const NAME: &str = "report";
const VERSION: u32 = 1;
/// The coordinator waits so long for missing parts after the end.
const LATE: Duration = Duration::from_secs(8);
/// The session's program waits so long for the finished report.
const PATIENCE: Duration = Duration::from_secs(10);
/// Without a word from the session's program, its session is over.
const GONE: Duration = Duration::from_secs(60);
const UPDATE: Duration = Duration::from_secs(10);
/// A worker's parts without an answer, and finished reports on disk.
const PARTS: usize = 8;
const REPORTS: usize = 100;
/// The coordinator's times for each answer, beside its reports.
const TIMES: &str = "times-";
const WEEK: Duration = Duration::from_secs(7 * 24 * 3600);
/// Digests of earlier versions of a part. One of them may be in the report.
const SENT: usize = 16;

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Reason {
    Running,
    Done,
    /// This site's owner stopped it.
    Stopped,
    /// The engine or the connection failed.
    Failed,
    /// Another plan followed, because a worker stayed away.
    Changed,
    /// The session's program ended without a word.
    Gone,
}

/// The engine's two sets of kernels.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Kernels {
    /// For this card's matrix units.
    Matrix,
    /// Portable and slow.
    Direct,
}

impl Kernels {
    /// As the owner named them. The engine's log only tells its own choice.
    pub fn named(device: &Value) -> Option<Self> {
        serde_json::from_value(device["path"].clone()).ok()
    }

    /// From one line of the engine's log.
    pub fn chosen(line: &str) -> Option<Self> {
        let word = line.strip_prefix("native_policy,auto,")?.split(',').nth(1)?;
        serde_json::from_value(json!(word)).ok()
    }
}

/// This site's cards before the session.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Tested {
    pub verdict: Verdict,
    /// The ones that the self-test ran.
    pub kernels: Option<Kernels>,
}

impl Tested {
    pub const UNKNOWN: Self = Self { verdict: Verdict::Unknown, kernels: None };
    pub const SKIPPED: Self = Self { verdict: Verdict::Skipped, kernels: None };

    /// For several cards. Different kernels can't be compared with a session's.
    pub fn and(self, o: Self) -> Self {
        let verdict = if self.verdict == o.verdict { self.verdict } else { Verdict::Unknown };
        Self { verdict, kernels: self.kernels.filter(|k| o.kernels == Some(*k)) }
    }

    /// The owner sees it at once, the others in the report.
    fn compare(self, now: Option<Kernels>) {
        if let Some(problem) = self.problem(now).filter(|_| self.verdict == Verdict::Passed) {
            eprintln!("moenet_warning,{problem}");
        }
    }

    fn problem(self, now: Option<Kernels>) -> Option<&'static str> {
        match (self.verdict, self.kernels == now && now.is_some()) {
            (Verdict::Skipped, _) => Some("the owner switched the card's self-test off"),
            (Verdict::Passed, false) => Some("the session's kernels aren't known to be the tested ones"),
            _ => None,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Verdict {
    Passed,
    /// The owner switched the test off.
    Skipped,
    /// A fixed plan, or a version without the test.
    Unknown,
}

/// What a worker knows. Empty values: its engine didn't say.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Part {
    pub first: u32,
    pub end: u32,
    pub product: String,
    pub tested: Tested,
    /// The ones in this session.
    pub kernels: Option<Kernels>,
    /// None: a fixed plan.
    pub attention: Option<Attention>,
    /// Seconds since 1970, by this site's clock.
    pub started_s: u64,
    pub ended_s: u64,
    pub reason: Reason,
    /// Connections that carried this session, one after another.
    pub links: u64,
    /// Everything inside of TLS, also frame headers and signs of life.
    pub sent_bytes: u64,
    pub received_bytes: u64,
    pub load_us: Option<u64>,
    pub device_bytes: Option<u64>,
    pub peak_bytes: Option<u64>,
    pub frames: Option<u64>,
    pub rows: Option<u64>,
    pub gpu_us: Option<u64>,
}

/// How an answer ended, in the engine's words.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "snake_case")]
pub enum Finish {
    Stop,
    ToolCalls,
    Length,
    Cancelled,
    Rule,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Answer {
    pub prompt: u64,
    pub reused: u64,
    pub output: u64,
    pub prompt_ms: u64,
    pub output_ms: u64,
    pub finish: Finish,
    /// Rounds, guesses and accepted guesses.
    pub draft: Option<[u64; 3]>,
    /// Last number of the engine's HTTP response ID. Only meaningful
    /// together with the engine instance in Own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<u32>,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct Totals {
    pub answers: u64,
    pub failed: u64,
    pub prompt: u64,
    pub reused: u64,
    pub output: u64,
    pub prompt_ms: u64,
    pub output_ms: u64,
    pub rounds: u64,
    pub guesses: u64,
    pub accepted: u64,
}

/// One worker's blocks and its link, as the coordinator sees them.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Range {
    pub first: u32,
    pub end: u32,
    /// How this link's values travelled.
    pub network: Network,
    pub rtt_us: u64,
    /// Measured before the session, to the worker and back.
    pub there_kbit: u64,
    pub back_kbit: u64,
    pub links: u64,
    pub lost: u64,
    /// From the engine, without signs of life. Empty if it didn't say.
    pub stream: Option<Stream>,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug, Default)]
#[serde(deny_unknown_fields)]
pub struct Stream {
    pub frames: u64,
    pub rows: u64,
    pub taken_back: u64,
    pub sent_bytes: u64,
    pub received_bytes: u64,
}

/// The coordinator's part.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Own {
    pub product: String,
    pub tested: Tested,
    pub kernels: Option<Kernels>,
    pub attention: Option<Attention>,
    pub context: u32,
    pub started_s: u64,
    pub ended_s: u64,
    pub reason: Reason,
    pub totals: Totals,
    pub ranges: Vec<Range>,
    /// The newest ones. `totals` counts all.
    pub answers: Vec<Answer>,
    /// Random 128-bit nonce from the running engine. The network session
    /// has a separate number, assigned before the engine starts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moenet_session: Option<String>,
    /// Not a part of the report. See `times`.
    #[serde(skip)]
    pub times: crate::times::Session,
}

/// 32-bit or 8-bit values.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Network {
    Lan,
    Wan,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(rename_all = "kebab-case")]
pub enum Site {
    NoAnswer,
    Part(Part),
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
pub struct Report {
    pub version: u32,
    pub session: String,
    pub coordinator: Own,
    /// In the order of `coordinator.ranges`.
    pub workers: Vec<Site>,
}

/// 128 random bits as 32 digits. Also part of file names.
pub fn session() -> Result<String> {
    Ok(crypto::hex(&crypto::random::<16>()?))
}

pub fn check_session(s: &str) -> Result<()> {
    crypto::parse_code(s).map(drop).map_err(|_| "invalid session number".into())
}

/// Seconds since 1970.
pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn name(s: &str) -> bool {
    s.len() <= 128 && s.bytes().all(|b| b == b' ' || b.is_ascii_graphic())
}

const BAD: &str = "invalid report";

impl Part {
    fn check(&self) -> Result<()> {
        let all = [self.started_s, self.ended_s, self.links, self.sent_bytes, self.received_bytes];
        let engine = [self.load_us, self.device_bytes, self.peak_bytes, self.frames, self.rows, self.gpu_us];
        let fine = all.into_iter().chain(engine.into_iter().flatten()).all(fine);
        if fine && name(&self.product) { Ok(()) } else { Err(BAD.into()) }
    }

    /// One line of the engine's log. Other lines are ignored.
    pub fn line(&mut self, line: &str) {
        let sum = |a: &mut Option<u64>, b| *a = Some(add(a.unwrap_or(0), b));
        if let Some([frames, rows, gpu, peak]) = numbers(line, "segment_total,") {
            sum(&mut self.frames, frames);
            sum(&mut self.rows, rows);
            sum(&mut self.gpu_us, gpu);
            if peak > 0 {
                self.peak_bytes = self.peak_bytes.max(Some(peak));
            }
        } else if let Some(k) = Kernels::chosen(line) {
            self.kernels = Some(k);
        } else if let Some([ns]) = numbers(line, "admission_and_load_ns,") {
            self.load_us = Some(ns / 1000);
            self.tested.compare(self.kernels);
        } else if let Some(bytes) = line.strip_prefix("prefill_window,").and_then(|l| l.split_once(",device_bytes,")) {
            self.device_bytes = numbers(bytes.1, "").map(|[b]| b).or(self.device_bytes);
        }
    }
}

// A linked answer has at most seven digits per token count. This saves
// enough room for the sequence number within the original LINE bound, even
// when the times and draft counters are at MOST. Older reports keep the
// original bounds on all their counters.
fn fits_context(prompt: u64, reused: u64, output: u64) -> bool {
    const LIMIT: u64 = 1 << 20;
    reused <= prompt && prompt <= LIMIT && output <= LIMIT - prompt
}

/// Recognize only the engine's own ID grammar. Never pass through an
/// arbitrary log field, even if it ends in a plausible number.
fn response(current: &mut Option<String>, id: &str, session: &str) -> Option<u32> {
    let rest = id.strip_prefix("chatcmpl-").or_else(|| id.strip_prefix("cmpl-"))?;
    let (started, seq) = rest.split_once('-')?;
    let decimal = |s: &str| s.bytes().all(|b| b.is_ascii_digit()) && (s == "0" || !s.starts_with('0'));
    if !decimal(started) || !decimal(seq) || check_session(session).is_err() {
        return None;
    }
    started.parse::<u64>().ok()?;
    let seq = seq.parse().ok()?;
    let nonce = current.get_or_insert_with(|| session.to_owned());
    (nonce == session).then_some(seq)
}

impl Own {
    fn check(&self) -> Result<()> {
        let t = &self.totals;
        let totals = [
            self.started_s, self.ended_s, t.answers, t.failed, t.prompt, t.reused, t.output, t.prompt_ms, t.output_ms,
            t.rounds, t.guesses, t.accepted,
        ];
        let range = |r: &Range| {
            let s = r.stream.clone().unwrap_or_default();
            let all = [r.rtt_us, r.there_kbit, r.back_kbit, r.links, r.lost, s.frames, s.rows, s.taken_back, s.sent_bytes, s.received_bytes];
            r.first < r.end && all.into_iter().all(fine)
        };
        if let Some(nonce) = self.moenet_session.as_deref() {
            check_session(nonce)?;
        }
        let mut seen = std::collections::HashSet::new();
        let answer = |a: &Answer| {
            if let Some(seq) = a.seq {
                if self.moenet_session.is_none() || !fits_context(a.prompt, a.reused, a.output) || !seen.insert(seq) {
                    return false;
                }
            }
            let all = [a.prompt, a.reused, a.output, a.prompt_ms, a.output_ms];
            all.into_iter().chain(a.draft.into_iter().flatten()).all(fine)
        };
        let whole = shape(self.ranges.len(), self.ranges.len(), self.answers.len());
        let good = whole && name(&self.product) && totals.into_iter().all(fine);
        if good && self.ranges.iter().all(range) && self.answers.iter().all(answer) { Ok(()) } else { Err(BAD.into()) }
    }

    fn range(&mut self, first: u64, end: u64) -> Option<&mut Range> {
        self.ranges.iter_mut().find(|r| (u64::from(r.first), u64::from(r.end)) == (first, end))
    }

    /// One line of the coordinator's engine. Other lines are ignored.
    pub fn line(&mut self, line: &str) {
        if self.times.line(line, self.answers.last()) {
            return;
        }
        let t = &mut self.totals;
        if line.starts_with("serving,") {
            self.ranges.iter_mut().for_each(|r| r.links = r.links.max(1));
            self.tested.compare(self.kernels);
        } else if let Some(k) = Kernels::chosen(line) {
            self.kernels = Some(k);
        } else if let Some([prompt, reused, output, prompt_ms, output_ms]) = numbers(line, "answer,") {
            let mut fields = line.split(',');
            let word = fields.nth(6).unwrap_or_default();
            let Ok(finish) = serde_json::from_value(json!(word)) else { return };
            let seq = fields.next().zip(fields.next())
                .filter(|_| fields.next().is_none() && fits_context(prompt, reused, output))
                .and_then(|(id, nonce)| response(&mut self.moenet_session, id, nonce));
            for (sum, x) in [
                (&mut t.answers, 1), (&mut t.prompt, prompt), (&mut t.reused, reused), (&mut t.output, output),
                (&mut t.prompt_ms, prompt_ms), (&mut t.output_ms, output_ms),
            ] {
                *sum = add(*sum, x);
            }
            if self.answers.len() >= lines(self.ranges.len().min(SITES)) {
                self.answers.remove(0);
            }
            self.answers.push(Answer { prompt, reused, output, prompt_ms, output_ms, finish, draft: None, seq });
        } else if let Some(d @ [rounds, guesses, accepted]) = numbers(line, "draft,") {
            // It follows its answer.
            let Some(a @ Answer { draft: None, .. }) = self.answers.last_mut() else { return };
            a.draft = Some(d);
            for (sum, x) in [(&mut t.rounds, rounds), (&mut t.guesses, guesses), (&mut t.accepted, accepted)] {
                *sum = add(*sum, x);
            }
        } else if let Some(failure) = line.strip_prefix("answer_failed,") {
            // Even the first request can fail. Remember which engine ran
            // it, without copying any diagnostic text or inventing a row.
            let mut fields = failure.splitn(3, ',');
            if let (Some(id), Some(nonce), Some(_)) = (fields.next(), fields.next(), fields.next()) {
                response(&mut self.moenet_session, id, nonce);
            }
            t.failed = add(t.failed, 1);
        } else if let Some([first, end]) = numbers(line, "remote_lost,") {
            self.range(first, end).into_iter().for_each(|r| r.lost = add(r.lost, 1));
        } else if let Some([first, end]) = numbers(line, "remote_back,") {
            self.range(first, end).into_iter().for_each(|r| r.links = add(r.links, 1));
        } else if let Some([first, end, frames, rows, back, sent, received]) = numbers(line, "remote_total,") {
            let Some(r) = self.range(first, end) else { return };
            let s = r.stream.get_or_insert_default();
            for (sum, x) in [
                (&mut s.frames, frames), (&mut s.rows, rows), (&mut s.taken_back, back),
                (&mut s.sent_bytes, sent), (&mut s.received_bytes, received),
            ] {
                *sum = add(*sum, x);
            }
        }
    }
}

/// The first N numbers after `start`. None if one is missing or too large.
pub fn numbers<const N: usize>(line: &str, start: &str) -> Option<[u64; N]> {
    let mut words = line.strip_prefix(start)?.split(',');
    let mut all = [0; N];
    for n in &mut all {
        *n = words.next()?.parse().ok().filter(|n| fine(*n))?;
    }
    Some(all)
}

/// Shared by the program's tasks. A panic elsewhere doesn't spoil the numbers.
pub type Shared<T> = Arc<Mutex<T>>;

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Report {
    fn check(&self) -> Result<()> {
        check_session(&self.session)?;
        self.coordinator.check()?;
        if self.version != VERSION || self.workers.len() != self.coordinator.ranges.len() {
            return Err(BAD.into());
        }
        for (w, r) in self.workers.iter().zip(&self.coordinator.ranges) {
            if let Site::Part(p) = w {
                p.check()?;
                if (p.first, p.end) != (r.first, r.end) {
                    return Err(BAD.into());
                }
            }
        }
        Ok(())
    }
}

fn digest(value: &impl Serialize) -> Result<String> {
    Ok(crypto::text(crypto::sha(&serde_json::to_vec(value)?)))
}

fn folder(folder: &Path) -> Result<PathBuf> {
    // The folder above is private.
    let dir = state::folder(folder).join("reports");
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn report(dir: &Path, session: &str) -> PathBuf {
    dir.join(format!("report-{session}.json"))
}

fn draft(dir: &Path, session: &str) -> PathBuf {
    dir.join(format!("part-{session}.json"))
}

fn keep(dir: &Path, r: &Report) -> Result<PathBuf> {
    let file = report(dir, &r.session);
    state::save(&file, r)?;
    thin(dir, "report-", REPORTS, None);
    Ok(file)
}

/// Removes the oldest files of this kind above `most`, and those older than `age`.
fn thin(dir: &Path, start: &str, most: usize, age: Option<Duration>) {
    let mut all: Vec<_> = files(dir, start).into_iter().map(|f| (f.metadata().and_then(|m| m.modified()).ok(), f)).collect();
    all.sort();
    let extra = all.len().saturating_sub(most);
    for (i, (time, file)) in all.iter().enumerate() {
        let old = || age.is_some_and(|a| time.and_then(|t| t.elapsed().ok()).is_some_and(|t| t > a));
        if i < extra || old() {
            let _ = std::fs::remove_file(file);
        }
    }
}

fn files(dir: &Path, start: &str) -> Vec<PathBuf> {
    let all = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path());
    let ours = |f: &PathBuf| {
        let name = f.file_name().and_then(|n| n.to_str());
        name.and_then(|n| n.strip_prefix(start)?.strip_suffix(".json")).is_some_and(|id| check_session(id).is_ok())
    };
    all.filter(ours).collect()
}

// The coordinator's `serve`.

/// The sessions that `serve` knows, at most `OPEN`.
#[derive(Default)]
pub struct Book(Vec<Open>);

struct Open {
    session: String,
    /// In the order of `own.ranges`.
    workers: Vec<u128>,
    own: Own,
    parts: Vec<Option<Part>>,
    seen: Instant,
    ended: Option<Instant>,
    /// The note with the finished report.
    report: Option<Value>,
}

/// From the session's program.
#[derive(Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "kebab-case", deny_unknown_fields)]
enum Ask {
    /// The first one opens the session. One with an end closes it.
    Update { session: String, workers: Vec<String>, own: Box<Own> },
    /// Answer: true once the report is finished.
    Ready { session: String },
}

/// Notes in both directions.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
enum Letter {
    /// From a worker, again until the report comes.
    Part { session: String, part: Part },
    /// To a worker.
    Report { sha256: String, report: Box<Report> },
}

impl Book {
    fn update(&mut self, session: String, workers: &[String], own: Own) -> Result<()> {
        check_session(&session)?;
        own.check()?;
        let workers = workers.iter().map(|w| crypto::parse_code(w)).collect::<Result<Vec<_>>>()?;
        if workers.len() != own.ranges.len() || (1..workers.len()).any(|i| workers[..i].contains(&workers[i])) {
            return Err(BAD.into());
        }
        let now = Instant::now();
        let ended = (own.reason != Reason::Running).then_some(now);
        if let Some(o) = self.0.iter_mut().find(|o| o.session == session) {
            if o.report.is_some() || o.ended.is_some() {
                return Ok(());
            }
            if o.workers != workers {
                return Err(BAD.into());
            }
            (o.own, o.seen, o.ended) = (own, now, ended);
            return Ok(());
        }
        let finished = self.0.iter().map(|o| o.report.is_some()).collect();
        if let Some(i) = room(&finished).map_err(|()| "too many sessions are open")? {
            self.0.remove(i);
        }
        let parts = vec![None; workers.len()];
        self.0.push(Open { session, workers, own, parts, seen: now, ended, report: None });
        Ok(())
    }

    /// A worker's part, or an answer to it if the report is there already.
    fn part(&mut self, code: u128, session: &str, part: Part) -> Result<Option<Value>> {
        part.check()?;
        // An unknown session may be one from before a restart.
        let Some(o) = self.0.iter_mut().find(|o| o.session == session) else { return Ok(None) };
        let at = place(&o.workers, code).ok_or("a part for somebody else's session")?;
        let r = &o.own.ranges[at];
        if (part.first, part.end) != (r.first, r.end) {
            return Err(BAD.into());
        }
        if o.report.is_none() {
            // An older one may arrive late.
            if o.parts[at].as_ref().is_none_or(|old| part.links > old.links || old.reason == Reason::Running) {
                o.parts[at] = Some(part);
            }
        }
        Ok(o.report.clone())
    }

    /// Reports that are finished now, with their workers.
    fn finish(&mut self) -> Vec<(Report, Value, Vec<u128>)> {
        let mut all = vec![];
        for o in self.0.iter_mut().filter(|o| o.report.is_none()) {
            let gone = o.ended.is_none() && o.seen.elapsed() > GONE;
            let complete = o.parts.iter().zip(&o.own.ranges).all(|(p, r)| {
                p.as_ref().is_some_and(|p| p.reason != Reason::Running && p.links >= r.links)
            });
            if !(gone || o.ended.is_some_and(|t| complete || t.elapsed() > LATE)) {
                continue;
            }
            if gone {
                (o.own.reason, o.own.ended_s) = (Reason::Gone, now());
            }
            let workers = o.parts.iter().map(|p| p.clone().map_or(Site::NoAnswer, Site::Part)).collect();
            let report = Report { version: VERSION, session: o.session.clone(), coordinator: o.own.clone(), workers };
            let note = digest(&report).map_err(|e| eprintln!("moenet_report,failed,{e}"));
            let note = note.map(|sha256| json!(Letter::Report { sha256, report: Box::new(report.clone()) }));
            let note = note.unwrap_or_default();
            o.report = Some(note.clone());
            all.push((report, note, o.workers.clone()));
        }
        all
    }
}

/// A note from a worker.
pub fn receive(desk: &Desk, code: u128, body: Value) -> Result<()> {
    let Ok(Letter::Part { session, part }) = serde_json::from_value(body) else { return Err(BAD.into()) };
    let report = desk.reports.borrow_mut().part(code, &session, part)?;
    if let Some(r) = report {
        desk.send(code, NAME, r);
    }
    Ok(())
}

pub fn command(desk: &Desk, body: Value) -> Result<Value> {
    let ask: Ask = serde_json::from_value(body).map_err(|_| BAD)?;
    let mut book = desk.reports.borrow_mut();
    match ask {
        Ask::Update { session, workers, own } => book.update(session, &workers, *own).map(|()| Value::Null),
        Ask::Ready { session } => Ok(json!(book.0.iter().any(|o| o.session == session && o.report.is_some()))),
    }
}

/// Finishes reports as long as `serve` runs.
pub async fn collect(desk: Rc<Desk>, state: PathBuf) {
    loop {
        sleep(Duration::from_millis(500)).await;
        let all = desk.reports.borrow_mut().finish();
        for (report, note, workers) in all {
            // This thread also relays sessions, so the disk works elsewhere.
            let state = state.clone();
            let saved = tokio::task::spawn_blocking(move || folder(&state).and_then(|dir| keep(&dir, &report))).await;
            match saved.map_err(crate::Error::from).and_then(|r| r) {
                Ok(f) => eprintln!("moenet_report,{}", f.display()),
                Err(e) => eprintln!("moenet_report,failed,{e}"),
            }
            // Others get it when they repeat their part.
            for w in workers {
                desk.send(w, NAME, note.clone());
            }
        }
    }
}

// The session's program.

/// The coordinator's numbers at the start of a session.
pub fn own(product: &str, tested: Tested, context: u32, ranges: Vec<Range>) -> Own {
    Own {
        product: product.into(), tested, kernels: None, attention: None, context, started_s: now(), ended_s: now(), reason: Reason::Running,
        totals: Totals::default(), ranges, answers: vec![], moenet_session: None, times: Default::default(),
    }
}

/// Keeps `serve` informed while the engine runs.
pub struct Teller {
    folder: PathBuf,
    pub session: String,
    workers: Vec<String>,
    pub own: Shared<Own>,
    task: JoinHandle<()>,
}

impl Teller {
    pub fn start(folder: &Path, session: String, workers: Vec<String>, own: Own) -> Self {
        let own = Arc::new(Mutex::new(own));
        let (f, s, w, o) = (folder.to_path_buf(), session.clone(), workers.clone(), own.clone());
        let task = tokio::spawn(async move {
            let mut warned = false;
            loop {
                if let Err(e) = tell(&f, &s, &w, &o).await {
                    if !std::mem::replace(&mut warned, true) {
                        eprintln!("moenet_warning,no report: {e}");
                    }
                }
                sleep(UPDATE).await;
            }
        });
        Self { folder: folder.into(), session, workers, own, task }
    }

    /// `serve` waits for the workers' parts, so that the next session can
    /// start at once.
    pub async fn end(self, reason: Reason) {
        self.task.abort();
        {
            let mut own = lock(&self.own);
            (own.reason, own.ended_s) = (reason, now());
        }
        if let Err(e) = tell(&self.folder, &self.session, &self.workers, &self.own).await {
            eprintln!("moenet_warning,the report lacks this machine's end: {e}");
        }
    }
}

async fn tell(folder: &Path, session: &str, workers: &[String], own: &Shared<Own>) -> Result<()> {
    let mut own = Box::new(lock(own).clone());
    let mut times = std::mem::take(&mut own.times);
    let mut saved = Ok(());
    if !times.is_empty() {
        times.moenet_session.clone_from(&own.moenet_session);
        let (at, name) = (folder.to_path_buf(), format!("{TIMES}{session}.json"));
        let task = tokio::task::spawn_blocking(move || {
            let dir = self::folder(&at)?;
            state::save(&dir.join(name), &times)?;
            thin(&dir, TIMES, REPORTS, None);
            Ok::<_, crate::Error>(())
        });
        saved = task.await?;
    }
    let ask = Ask::Update { session: session.into(), workers: workers.to_vec(), own };
    let asked = call(folder, json!({"command": "module", "module": NAME, "body": ask}));
    timeout(Duration::from_secs(5), asked).await.map_err(|_| "the coordinator doesn't answer")??;
    saved
}

/// Waits a moment for the finished report. Another stop signal ends this.
pub async fn wait(folder: &Path, session: &str) {
    let ready = async {
        loop {
            let ask = Ask::Ready { session: session.into() };
            match call(folder, json!({"command": "module", "module": NAME, "body": ask})).await {
                Ok((_, v)) if v == true => return true,
                Ok(_) => sleep(Duration::from_millis(200)).await,
                Err(_) => return false,
            }
        }
    };
    tokio::select! {
        r = timeout(PATIENCE, ready) => match r {
            Ok(true) => eprintln!("moenet_reported,{session}"),
            _ => eprintln!("moenet_warning,the report isn't finished"),
        },
        _ = platform::stopped() => (),
    }
}

// A worker.

/// A new part.
pub fn part((first, end): (u32, u32), product: &str, tested: Tested) -> Part {
    Part {
        first, end, product: product.into(), tested, kernels: None, attention: None, started_s: now(), ended_s: now(), reason: Reason::Running, links: 0,
        sent_bytes: 0, received_bytes: 0, load_us: None, device_bytes: None, peak_bytes: None, frames: None, rows: None,
        gpu_us: None,
    }
}

/// A part on disk, until the report comes.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Draft {
    /// Always true. This is only what this site knows.
    incomplete: bool,
    session: String,
    /// False for a fixed plan, which has no common report.
    send: bool,
    part: Part,
    /// Digests of the versions that may have been sent.
    sent: Vec<String>,
}

/// The parts of a worker that still have no report.
pub struct Outbox {
    state: PathBuf,
    /// One change on disk at a time.
    disk: Mutex<()>,
    new: Notify,
    /// Of this worker's card.
    pub tested: OnceLock<crate::selftest::Results>,
    /// A report is being checked. Others are dropped meanwhile.
    busy: AtomicBool,
}

impl Outbox {
    pub fn new(state: PathBuf) -> Self {
        Self { state, disk: Mutex::default(), new: Notify::new(), tested: OnceLock::new(), busy: AtomicBool::new(false) }
    }

    /// A connection starts to carry this session. Without a number it has a
    /// fixed plan. Earlier connections of the same session count as well.
    pub fn begin(&self, session: Option<&str>, blocks: (u32, u32), product: &str, tested: Tested) -> Result<Running> {
        let number = session.map_or_else(self::session, |s| check_session(s).map(|()| s.into()))?;
        let old = folder(&self.state).and_then(|d| state::load::<Draft>(&draft(&d, &number))).ok();
        let mut part = old.map(|d| d.part).filter(|p| (p.first, p.end) == blocks).unwrap_or_else(|| self::part(blocks, product, tested));
        part.links = add(part.links, 1);
        (part.reason, part.tested) = (Reason::Running, tested);
        self.save(&number, session.is_some(), &part)?;
        self.new.notify_one();
        Ok(Running { session: number, send: session.is_some(), part: Arc::new(Mutex::new(part)) })
    }

    /// The note for the coordinator, if it still needs one.
    pub fn end(&self, r: &Running, reason: Reason) -> Option<Value> {
        let part = {
            let mut p = lock(&r.part);
            (p.reason, p.ended_s) = (reason, now());
            p.clone()
        };
        if let Err(e) = self.save(&r.session, r.send, &part) {
            eprintln!("moenet_warning,the report's part isn't saved: {e}");
        }
        self.new.notify_one();
        (r.send && !self.finished(&r.session)).then(|| json!(Letter::Part { session: r.session.clone(), part }))
    }

    /// Whether the session's report is here.
    fn finished(&self, session: &str) -> bool {
        folder(&self.state).is_ok_and(|d| report(&d, session).exists())
    }

    fn save(&self, session: &str, send: bool, part: &Part) -> Result<()> {
        let _one = lock(&self.disk);
        let dir = folder(&self.state)?;
        if report(&dir, session).exists() {
            return Ok(());
        }
        let file = draft(&dir, session);
        let mut sent = state::load::<Draft>(&file).map_or(vec![], |d| d.sent);
        sent.push(digest(part)?);
        sent.drain(..sent.len().saturating_sub(SENT));
        state::save(&file, &Draft { incomplete: true, session: session.into(), send, part: part.clone(), sent })?;
        thin(&dir, "part-", PARTS, Some(WEEK));
        Ok(())
    }

    /// The report for a part of this worker. Everything else is refused.
    /// None if it is here already: after a reconnection it may come twice.
    fn accept(&self, sha256: &str, r: &Report) -> Result<Option<PathBuf>> {
        r.check()?;
        if digest(r)? != sha256 {
            return Err("damaged report".into());
        }
        let _one = lock(&self.disk);
        let dir = folder(&self.state)?;
        if report(&dir, &r.session).exists() {
            return Ok(None);
        }
        let file = draft(&dir, &r.session);
        let d: Draft = state::load(&file).map_err(|_| "a report for an unknown session")?;
        let mut ours = false;
        for (w, range) in r.workers.iter().zip(&r.coordinator.ranges) {
            ours |= match w {
                Site::Part(p) => d.sent.contains(&digest(p)?),
                Site::NoAnswer => (range.first, range.end) == (d.part.first, d.part.end),
            };
        }
        if !ours {
            return Err("the report changes this worker's part".into());
        }
        let saved = keep(&dir, r)?;
        std::fs::remove_file(&file)?;
        Ok(Some(saved))
    }

    fn waiting(&self) -> Vec<Value> {
        let _one = lock(&self.disk);
        let Ok(dir) = folder(&self.state) else { return vec![] };
        thin(&dir, "part-", PARTS, Some(WEEK));
        let all = files(&dir, "part-").into_iter().filter_map(|f| state::load::<Draft>(&f).ok()).filter(|d| d.send);
        all.map(|d| json!(Letter::Part { session: d.session, part: d.part })).collect()
    }

    /// Gives the report of the last session a moment to arrive.
    pub async fn settle(&self, session: &str) {
        let here = async {
            while !self.finished(session) {
                sleep(Duration::from_millis(100)).await;
            }
        };
        let _ = timeout(Duration::from_secs(3), here).await;
    }
}

/// A session on this worker.
#[derive(Clone)]
pub struct Running {
    pub session: String,
    pub send: bool,
    pub part: Shared<Part>,
}

/// Sends the parts again until their reports come, later and later.
pub async fn repeat(here: Arc<Here>) {
    let mut tries = 0u32;
    loop {
        for note in here.reports.waiting() {
            here.send(NAME, note);
        }
        let noise = crypto::random().map_or(0, u32::from_ne_bytes);
        let wait = pause(tries, noise) * u64::from(1 + tries / 8).min(20);
        tokio::select! {
            _ = sleep(Duration::from_millis(wait)) => tries = tries.saturating_add(1),
            _ = here.reports.new.notified() => tries = 0,
        }
    }
}

/// A note from the coordinator. The disk may be slow, so a task does it. One
/// at a time, and with a pause after a bad one: a hostile coordinator can
/// fill neither the memory nor the log. A dropped report comes again.
pub fn answer(here: &Arc<Here>, body: Value) -> Result<()> {
    let Ok(Letter::Report { sha256, report }) = serde_json::from_value(body) else { return Err(BAD.into()) };
    if here.reports.busy.swap(true, Ordering::Relaxed) {
        return Ok(());
    }
    let here = here.clone();
    tokio::spawn(async move {
        let same = here.clone();
        let saved = tokio::task::spawn_blocking(move || same.reports.accept(&sha256, &report)).await;
        match saved.map_err(crate::Error::from).and_then(|r| r) {
            Ok(Some(f)) => eprintln!("moenet_report,{}", f.display()),
            again => {
                if let Err(e) = again {
                    eprintln!("moenet_warning,{e}");
                }
                sleep(Duration::from_secs(1)).await;
            }
        }
        here.reports.busy.store(false, Ordering::Relaxed);
    });
    Ok(())
}

/// Counts what goes through a session's connection.
pub struct Counted<S>(pub S, pub Shared<Part>);

impl<S: AsyncRead + Unpin> AsyncRead for Counted<S> {
    fn poll_read(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let before = b.filled().len();
        let r = Pin::new(&mut self.0).poll_read(c, b);
        let n = b.filled().len().saturating_sub(before);
        if n > 0 {
            let mut p = lock(&self.1);
            p.received_bytes = add(p.received_bytes, n as u64);
        }
        r
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Counted<S> {
    fn poll_write(mut self: Pin<&mut Self>, c: &mut Context<'_>, b: &[u8]) -> Poll<io::Result<usize>> {
        let r = Pin::new(&mut self.0).poll_write(c, b);
        if let Poll::Ready(Ok(n)) = r {
            let mut p = lock(&self.1);
            p.sent_bytes = add(p.sent_bytes, n as u64);
        }
        r
    }
    fn poll_flush(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(c)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(c)
    }
}

// For the owner.

pub fn word(value: &impl Serialize) -> String {
    json!(value).as_str().unwrap_or_default().replace(['-', '_'], " ")
}

fn per_second(n: u64, ms: u64) -> String {
    if ms == 0 { "-".into() } else { format!("{:.1}", n as f64 * 1000. / ms as f64) }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

impl std::fmt::Display for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let Part { first, end, product, reason, links, .. } = self;
        if end > first {
            write!(f, "blocks {first} to {}, {product}", end - 1)?;
        } else {
            write!(f, "a fixed plan")?;
        }
        write!(f, "\n    end: {}, {links} connections, ", word(reason))?;
        write!(f, "{} s, ", self.ended_s.saturating_sub(self.started_s))?;
        write!(f, "sent {:.1} MiB, received {:.1} MiB", mib(self.sent_bytes), mib(self.received_bytes))?;
        if let Some(us) = self.load_us {
            write!(f, ", loaded in {:.1} s", us as f64 / 1e6)?;
        }
        if let Some(b) = self.peak_bytes.or(self.device_bytes) {
            write!(f, ", {:.0} MiB on the card", mib(b))?;
        }
        if let (Some(n), Some(rows), Some(us)) = (self.frames, self.rows, self.gpu_us) {
            write!(f, "\n    {n} batches, {rows} rows, card busy for {:.1} s", us as f64 / 1e6)?;
        }
        write!(f, "{}", used(self.kernels, self.attention))?;
        if let Some(problem) = self.tested.problem(self.kernels) {
            write!(f, "\n    WARNING: {problem}")?;
        }
        Ok(())
    }
}

/// What calculated, as a line of its own.
fn used(kernels: Option<Kernels>, attention: Option<Attention>) -> String {
    let all: Vec<_> = kernels.map(|k| word(&k)).into_iter().chain(attention.map(|a| word(&a) + " attention")).collect();
    if all.is_empty() { String::new() } else { format!("\n    kernels: {}", all.join(", ")) }
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let (c, t) = (&self.coordinator, &self.coordinator.totals);
        writeln!(f, "Session {}: {}, {} s, context {}", self.session, word(&c.reason), c.ended_s.saturating_sub(c.started_s), c.context)?;
        writeln!(f, "{} answers, {} failed. Prompt {} tokens ({} kept from before), {} tokens/s. Output {} tokens, {} tokens/s",
            t.answers, t.failed, t.prompt, t.reused, per_second(t.prompt.saturating_sub(t.reused), t.prompt_ms), t.output,
            per_second(t.output, t.output_ms))?;
        if t.rounds > 0 {
            writeln!(f, "Drafts: {} rounds, {} of {} guesses accepted", t.rounds, t.accepted, t.guesses)?;
        }
        writeln!(f, "Coordinator: {}{}", c.product, used(c.kernels, c.attention))?;
        if let Some(problem) = c.tested.problem(c.kernels) {
            writeln!(f, "    WARNING: {problem}")?;
        }
        for (i, (w, r)) in self.workers.iter().zip(&c.ranges).enumerate() {
            match w {
                Site::Part(p) => write!(f, "Worker {}: {p}", i + 1)?,
                Site::NoAnswer => write!(f, "Worker {}: blocks {} to {}, no answer", i + 1, r.first, r.end.saturating_sub(1))?,
            }
            let format = match r.network { Network::Lan => "float32", Network::Wan => "int8" };
            write!(f, "\n    link: {:.1} ms there and back, {} / {} Mbit/s, lost {} times, {format}", r.rtt_us as f64 / 1000.,
                r.there_kbit / 1000, r.back_kbit / 1000, r.lost)?;
            if let Some(s) = &r.stream {
                write!(f, "\n    engine: {} batches, {} rows, {} taken back, sent {:.1} MiB, received {:.1} MiB", s.frames, s.rows,
                    s.taken_back, mib(s.sent_bytes), mib(s.received_bytes))?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

/// The newest report of this folder, and what is still without one.
pub fn show(folder_: &Path) -> Result<String> {
    let dir = state::folder(folder_).join("reports");
    let time = |f: &PathBuf| f.metadata().and_then(|m| m.modified()).ok();
    let mut text = String::new();
    if let Some(f) = files(&dir, "report-").into_iter().max_by_key(time) {
        let r: Report = state::load(&f)?;
        r.check()?;
        text = format!("{r}{}\n", f.display());
        let times = dir.join(format!("{TIMES}{}.json", r.session));
        if let Ok(t) = state::load::<crate::times::Session>(&times) {
            text += &format!("{t}{}\n", times.display());
        }
    }
    for f in files(&dir, "part-") {
        let d: Draft = state::load(&f)?;
        d.part.check()?;
        text += &format!("Incomplete, without the other sites: session {}\n    {}\n{}\n", d.session, d.part, f.display());
    }
    if text.is_empty() { Err("there is no report yet".into()) } else { Ok(text) }
}

#[cfg(test)]
#[path = "report_tests.rs"]
mod tests;
