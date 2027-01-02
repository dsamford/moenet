//! A local service: loads the model once and answers requests one after
//! another, with an HTTP interface like OpenAI's. Threads read and write the
//! connections. The thread that loaded the model is the only one that uses the
//! cards. Logs hold counts and times, never text or tokens.
use super::generate::answer::{
    self, chats, limited::Limited, Answer, Checked, Loaded, Setup, Sink, Stop, Turn,
};
use super::{draft, lifetime};
use crate::Plan;
use ask::{Ask, Limits};
use http::{Connection, Gate, Listener, Refusal};
use moenet_reference::{tokenizer::Tokenizer, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    fs::File,
    hash::{BuildHasher, Hasher},
    io::{Read, Write},
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
        mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender, TrySendError},
        Arc,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use text::{Delta, Reply};
#[path = "serve/ask.rs"]
mod ask;
#[path = "serve/chat.rs"]
mod chat;
#[path = "serve/http.rs"]
mod http;
#[cfg(test)]
#[path = "../../tests/pilot/requests.rs"]
mod pilot_requests;
#[path = "serve/text.rs"]
mod text;

/// Connections at a time, waiting ones included.
const CONNECTIONS: usize = 64;
/// How often waiting threads look for a closed client or a stop signal.
const POLL: Duration = Duration::from_millis(100);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// As for `generate`, with an empty `tokens`.
    plan: Plan,
    /// Layers on other machines, as for `generate`.
    #[serde(default)]
    remote: Vec<answer::remote::Peer>,
    /// Attention kernels, as for `generate`.
    attention: Option<crate::driver::r9700::Attention>,
    /// Most frames on the way to a remote machine during a prompt. 1: one tile
    /// at a time. Default: what the worker allows.
    #[serde(default)]
    pipeline: Option<u32>,
    draft: Option<draft::speculate::Options>,
    /// `127.0.0.1:PORT`, `[::1]:PORT` or `unix:/absolute/path`.
    listen: String,
    /// The model's name in answers and in /v1/models.
    name: Option<String>,
    /// Web origins that may use the service from a browser.
    #[serde(default)]
    origins: Vec<String>,
    /// Requests that may wait behind the running one.
    #[serde(default = "queue")]
    queue: usize,
    /// Most tokens of one answer. None: up to the end of the context.
    max_output: Option<usize>,
    #[serde(default = "body_mib")]
    body_mib: usize,
    /// To receive a request, and for each write to a slow client.
    #[serde(default = "timeout_ms")]
    timeout_ms: u64,
    /// Host memory for conversation states. 0 reads every prompt in full.
    #[serde(default = "state_mib")]
    state_mib: usize,
    /// Host memory for chats that wait while another one is on the cards. 0
    /// keeps only one. None: a quarter of the free memory, at most 16 GiB.
    chats_mib: Option<usize>,
    /// Chats with the same beginning share its states. False: only requests
    /// with the same Authorization header do.
    #[serde(default = "yes")]
    share_beginnings: bool,
    /// Stop at the end of standard input, where no signal exists.
    #[serde(default)]
    stop_with_stdin: bool,
}
static CLOSED: AtomicBool = AtomicBool::new(false);
pub(crate) fn stopping() -> bool {
    lifetime::cancelled() || CLOSED.load(Relaxed)
}
fn queue() -> usize {
    8
}
fn body_mib() -> usize {
    16
}
fn timeout_ms() -> u64 {
    30_000
}
fn yes() -> bool {
    true
}
fn state_mib() -> usize {
    1024
}

enum Event {
    Text(Delta, Vec<u32>),
    Done { finish: &'static str, usage: Usage },
    Failed(&'static str),
}
struct Usage {
    prompt: usize,
    reused: usize,
    output: usize,
    reasoning: usize,
    visible: usize,
    prefill: Duration,
    decode: Duration,
    rows: [u32; 3],
    remote: Vec<Value>,
    /// Only for an answer that reached a limit: which one.
    limited_by: Option<&'static str>,
}
impl Usage {
    fn json(&self) -> Value {
        json!({"prompt_tokens":self.prompt,"completion_tokens":self.output,
            "total_tokens":self.prompt+self.output,
            "prompt_tokens_details":{"cached_tokens":self.reused},
            "completion_tokens_details":{"reasoning_tokens":self.reasoning,
                "visible_tokens":self.visible,"control_tokens":self.output-self.reasoning-self.visible}})
    }
    fn measure(&self, out: &mut Value) {
        let [batch, width, depth] = self.rows;
        let ms = |t: Duration| t.as_micros() as f64 / 1000.;
        out["timings"] = json!({"prompt_ms":ms(self.prefill),"predicted_ms":ms(self.decode)});
        out["moenet"] = json!({"batch_rows":batch,"coordinator_rows":width,"pipeline":depth});
        if !self.remote.is_empty() {
            out["moenet"]["remote_prompt"] = json!(&self.remote);
        }
        if let Some(limit) = self.limited_by {
            out["moenet"]["limited_by"] = json!(limit);
        }
    }
}

struct Job {
    id: String,
    session: String,
    ask: Ask,
    events: Sender<Event>,
    cancel: Arc<AtomicBool>,
}

/// What the connection threads share.
struct Shared {
    tok: Arc<Tokenizer>,
    gate: Gate,
    limits: Limits,
    model: String,
    session: String,
    family: String,
    remote_count: usize,
    jobs: SyncSender<Job>,
    ready: AtomicBool,
    share: bool,
    open: AtomicUsize,
    /// Requests so far, for their IDs.
    count: AtomicU64,
    started: u64,
}

/// Turns tokens into events while the cards work.
struct Live<'a> {
    tok: &'a Tokenizer,
    reply: Reply,
    job: &'a Job,
    fault: Option<String>,
}
impl Live<'_> {
    fn send(&self, delta: Delta, ids: &[u32]) {
        if !delta.is_empty() || !ids.is_empty() {
            // A closed receiver has also set `cancel`.
            let _ = self.job.events.send(Event::Text(delta, ids.to_vec()));
        }
    }
}
impl Sink for Live<'_> {
    fn tokens(&mut self, new: &[u32]) -> bool {
        let mut delta = Delta::default();
        let mut used = 0;
        for &id in new {
            used += 1;
            match self.tok.decode(&[id], false) {
                Ok(bytes) => self.reply.push(id, &bytes, &mut delta),
                Err(e) => self.fault = Some(e),
            }
            if self.reply.stopped() || self.fault.is_some() {
                break;
            }
        }
        let ids = if self.job.ask.ids { &new[..used] } else { &[] };
        self.send(delta, ids);
        !self.reply.stopped() && self.fault.is_none()
    }
    fn cancelled(&mut self) -> bool {
        self.job.cancel.load(Relaxed) || stopping()
    }
}

/// Fewest prompt rows between two cuts at message ends.
fn cut_rows() -> Result<usize> {
    #[cfg(feature = "qualification")]
    if let Some(n) = answer::option("MOENET_CUT_ROWS")? {
        return n.parse().map_err(|_| "invalid MOENET_CUT_ROWS".into());
    }
    Ok(256)
}

/// Answer one job. An error means that the cards or the program failed.
fn work(loaded: &mut Loaded, tok: &Tokenizer, job: &Job) -> Result<()> {
    let ask = &job.ask;
    let mut live = Live {
        tok,
        reply: Reply::new(ask.marks, ask.thinking, ask.stops.clone()),
        job,
        fault: None,
    };
    let clock = Instant::now();
    crate::driver::times::start();
    let rules = ask.rules.as_ref();
    let mut limited = rules.map(|r| Limited::new(r, &ask.prompt, ask.sampling));
    let ends = ["[/INST]", "[/TOOL_RESULTS]"].map(|name| tok.control(name));
    let ends: Vec<u32> = ends.into_iter().flatten().collect();
    let turn = Turn {
        prompt: &ask.prompt,
        cap: ask.cap,
        sampling: ask.sampling,
        rule: limited.as_mut().map(|l| Checked::new(l)),
        audit: false,
        newest: Some(ask.newest),
        cuts: answer::Cuts {
            ends: &ends,
            least: cut_rows()?,
        },
        key: ask.key,
        clock,
    };
    let a: Answer = loaded.answer(turn, &mut live)?;
    if let Some(e) = live.fault.take() {
        return Err(e);
    }
    let mut rest = Delta::default();
    live.reply.end(&mut rest);
    live.send(rest, &[]);
    let (reasoning, visible) = live.reply.counts();
    let usage = Usage {
        prompt: ask.prompt.len(),
        reused: a.reused,
        output: a.tokens.len(),
        reasoning,
        visible,
        prefill: a.prefilled,
        decode: a.decoded - a.prefilled,
        rows: loaded.rows(),
        remote: loaded.remote_rows(),
        limited_by: matches!(a.stop, Stop::Cap).then_some(ask.limit),
    };
    let (finish, event) = match &a.stop {
        Stop::Eog if live.reply.calls() > 0 => ("tool_calls", None),
        Stop::Eog | Stop::Sink => ("stop", None),
        Stop::Cap => ("length", None),
        Stop::Cancelled => ("cancelled", Some("the answer was cancelled")),
        Stop::Rule(e) => ("rule", Some(broken(e))),
    };
    eprintln!(
        "answer,{},{},{},{},{},{finish},{},{}",
        usage.prompt,
        usage.reused,
        usage.output,
        usage.prefill.as_millis(),
        usage.decode.as_millis(),
        job.id,
        job.session,
    );
    if let Some(d) = loaded.draft_report() {
        eprintln!("draft,{},{},{}", d["rounds"], d["guesses"], d["accepted"]);
        if d["added"] != 0 {
            eprintln!("draft_extend,{},{}", d["added"], d["added_right"]);
        }
    }
    for l in crate::driver::times::lines() {
        eprintln!("{l}");
    }
    if let Some(l) = &limited {
        let c = l.constraint().counts();
        eprintln!(
            "constraint,{},{},{},{}",
            c.checked, c.replaced, c.cut, c.made
        );
    }
    let _ = job.events.send(match event {
        Some(message) => Event::Failed(message),
        None => Event::Done { finish, usage },
    });
    Ok(())
}

/// Why an answer could not follow its rule. Only texts that are known to quote
/// nothing go to the client.
fn broken(error: &str) -> &'static str {
    let known = moenet_reference::grammar::ENDED;
    let known = known.into_iter().find(|&e| error.contains(e));
    known.unwrap_or("the answer could not follow its rule")
}

/// Counts an open connection until its thread ends.
struct Open(Arc<Shared>);
impl Drop for Open {
    fn drop(&mut self) {
        self.0.open.fetch_sub(1, Relaxed);
    }
}

pub(crate) fn run(path: &Path) -> Result<()> {
    let file = File::open(path).map_err(|_| "cannot read the service config")?;
    let config: Config = serde_json::from_reader(file.take(16 << 20))
        .map_err(|e| format!("invalid service config: {e}"))?;
    let mut plan = config.plan;
    answer::family(&plan)?;
    if plan.shards.is_empty() || !plan.tokens.is_empty() || plan.capacity < 2 {
        return Err("the service needs a complete target and an empty token list".into());
    }
    // The plan's checks want a prompt. Every request brings its own.
    plan.tokens = vec![0];
    if config.queue > CONNECTIONS || config.timeout_ms == 0 || config.max_output == Some(0) {
        return Err("invalid queue, timeout_ms or max_output".into());
    }
    let bytes = |mib: usize| mib.checked_mul(1 << 20).ok_or("memory limit overflow");
    let (body_bytes, state_bytes) = (bytes(config.body_mib)?, bytes(config.state_mib)?);
    answer::check_layout(
        &plan.stages,
        plan.tile,
        &config.remote,
        config.draft.as_ref(),
    )?;
    // Before the model, which takes much longer to load than to find out that
    // the address is in use.
    let listener = Listener::open(&config.listen)?;
    let _name = listener.cleanup();
    let (files, checks) = crate::stage::open_target(&plan.shards, &plan.family, &plan.stages)?;
    let tok = Arc::new(Tokenizer::read(checks.first()?)?);
    let (jobs, work_list) = mpsc::sync_channel(config.queue);
    let shared = Arc::new(Shared {
        gate: Gate {
            hosts: listener.hosts()?,
            origins: config.origins,
            body_bytes,
            timeout: Duration::from_millis(config.timeout_ms),
        },
        limits: Limits {
            capacity: plan.capacity,
            output: config.max_output.unwrap_or(plan.capacity),
        },
        model: config.name.unwrap_or_else(|| plan.family.clone()),
        session: format!("{:016x}{:016x}", random(), random()),
        family: plan.family.clone(),
        remote_count: config.remote.len(),
        tok,
        jobs,
        ready: AtomicBool::new(false),
        share: config.share_beginnings,
        open: AtomicUsize::new(0),
        count: AtomicU64::new(0),
        started: now(),
    });
    let address = listener.address();
    let accepting = shared.clone();
    std::thread::spawn(move || accept(&listener, &accepting));
    // Check explicit limits before opening a card. Automatic limits depend
    // on how much host memory is left after loading all stages.
    let chat_bytes = config
        .chats_mib
        .map(|mib| chats::budget(Some(mib), 16))
        .transpose()?;
    let mut loaded = Loaded::open(
        Setup {
            longest: plan.capacity,
            plan,
            remote: config.remote,
            draft: config.draft,
            pipeline: config.pipeline,
            state_bytes,
            chat_bytes,
            many: true,
            attention: config.attention,
        },
        files,
        &shared.tok,
    )?;
    // No request is read before this.
    if let Err(e) = checks.finish() {
        loaded.close()?;
        return Err(e);
    }
    if config.stop_with_stdin {
        std::thread::spawn(|| {
            let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
            CLOSED.store(true, Relaxed);
        });
    }
    shared.ready.store(true, Relaxed);
    eprintln!("serving,{address}");
    let served = serve(&mut loaded, &shared.tok, &work_list);
    // Waiting requests lose their sender here and end with an error.
    drop(work_list);
    let end = Instant::now() + Duration::from_secs(2);
    while shared.open.load(Relaxed) > 0 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(10));
    }
    let closed = loaded.close();
    served?;
    closed?;
    eprintln!("stopped");
    Ok(())
}

/// Until a stop signal. One failed answer is reported to its client, and the
/// next one starts from an empty history. A second failure in a row ends the
/// service: the cards are then no longer trusted.
fn serve(loaded: &mut Loaded, tok: &Tokenizer, jobs: &Receiver<Job>) -> Result<()> {
    let (mut failed, mut parking) = (false, false);
    while !stopping() {
        let wait = if parking { Duration::ZERO } else { POLL };
        let job = match jobs.recv_timeout(wait) {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => {
                parking = match loaded.park() {
                    Ok(more) => more,
                    Err(_) if stopping() => false,
                    Err(e) => {
                        eprintln!("chat_not_kept,{e}");
                        if !e.starts_with(answer::remote::LOST) {
                            if failed {
                                return Err(e);
                            }
                            failed = true;
                        }
                        false
                    }
                };
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return Err("nobody accepts requests".into()),
        };
        if job.cancel.load(Relaxed) {
            continue;
        }
        match work(loaded, tok, &job) {
            Ok(()) => failed = false,
            Err(_) if stopping() => {
                let _ = job.events.send(Event::Failed("the service is stopping"));
            }
            // The cards are fine. The next answer opens the link again.
            Err(e) if e.starts_with(answer::remote::LOST) => {
                eprintln!("answer_failed,{},{},{e}", job.id, job.session);
                let _ = job
                    .events
                    .send(Event::Failed("a remote machine was lost, try again"));
            }
            Err(e) => {
                eprintln!("answer_failed,{},{},{e}", job.id, job.session);
                let _ = job.events.send(Event::Failed("the worker failed"));
                if failed {
                    return Err(format!("two answers in a row failed: {e}"));
                }
                failed = true;
            }
        }
    }
    Ok(())
}

fn now() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(0, |d| d.as_secs())
}
/// A seed for requests without one. The standard library's hash keys are
/// random for each process.
fn random() -> u64 {
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u128(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos()),
    );
    h.finish()
}

fn accept(listener: &Listener, shared: &Arc<Shared>) {
    loop {
        let Ok(mut c) = listener.accept() else {
            // For example too many open files. Do not spin.
            std::thread::sleep(POLL);
            continue;
        };
        let open = Open(shared.clone());
        if shared.open.fetch_add(1, Relaxed) >= CONNECTIONS {
            let _ = error(&mut c, None, 503, "too many connections");
            continue;
        }
        let thread = std::thread::Builder::new();
        let _ = thread.spawn(move || {
            converse(&mut c, &open.0);
            c.finish();
        });
    }
}

fn error(
    c: &mut Connection,
    origin: Option<&str>,
    status: u16,
    message: &str,
) -> std::io::Result<()> {
    let kind = if status < 500 {
        "invalid_request_error"
    } else {
        "server_error"
    };
    let body = json!({"error":{"message":message,"type":kind,"code":status}});
    whole(c, origin, status, &body)
}
fn whole(
    c: &mut Connection,
    origin: Option<&str>,
    status: u16,
    body: &Value,
) -> std::io::Result<()> {
    let body = if status == 204 {
        String::new()
    } else {
        body.to_string()
    };
    let head = http::head(status, origin, Some(body.len()));
    c.write_all((head + &body).as_bytes())
}

/// One request on its own connection.
fn converse(c: &mut Connection, shared: &Shared) {
    let r = match http::read(c, &shared.gate) {
        Ok(r) => r,
        Err(Refusal(status, message)) => {
            let _ = error(c, None, status, &message);
            return;
        }
    };
    let origin = r.origin.as_deref();
    let count = r.path == "/v1/chat/count";
    let chat = count || r.path == "/v1/chat/completions";
    let known = chat || matches!(&*r.path, "/v1/completions" | "/v1/models" | "/health");
    let _ = match (&*r.method, &*r.path) {
        ("OPTIONS", _) if known => whole(c, origin, 204, &Value::Null),
        ("GET", "/health") => {
            let ready = shared.ready.load(Relaxed);
            let body = json!({"status":if ready {"ok"} else {"loading"}});
            whole(c, origin, if ready { 200 } else { 503 }, &body)
        }
        ("GET", "/v1/models") => {
            let model = json!({"id":shared.model,"object":"model","created":shared.started,
                "owned_by":"local","context_length":shared.limits.capacity,
                "max_output":shared.limits.output,"body_bytes":shared.gate.body_bytes,
                "family":shared.family,"remote_count":shared.remote_count,
                "moenet_session":shared.session,"moenet_pilot":1});
            whole(c, origin, 200, &json!({"object":"list","data":[model]}))
        }
        ("POST", "/v1/chat/count" | "/v1/chat/completions" | "/v1/completions") => {
            let ask = ask::parse(
                &r.body,
                chat,
                &shared.tok,
                &shared.model,
                &shared.session,
                &shared.limits,
                random(),
            );
            match ask {
                // The same template, tokenizer and limits as a real request.
                // No queue slot, GPU work, answer ID or cache change.
                Ok(ask) if count => whole(
                    c,
                    origin,
                    200,
                    &json!({
                    "model":shared.model,"moenet_session":shared.session,
                    "prompt_tokens":ask.prompt.len(),"max_tokens":ask.cap,
                    "context_length":shared.limits.capacity,"max_output":shared.limits.output}),
                ),
                Ok(mut ask) => {
                    ask.key = r.key.filter(|_| !shared.share);
                    submit(c, shared, origin, chat, ask)
                }
                Err(Refusal(status, message)) => error(c, origin, status, &message),
            }
        }
        _ if known => error(c, origin, 405, "wrong method for this path"),
        _ => error(c, origin, 404, "unknown path"),
    };
}

fn submit(
    c: &mut Connection,
    shared: &Shared,
    origin: Option<&str>,
    chat: bool,
    ask: Ask,
) -> std::io::Result<()> {
    let (events, list) = mpsc::channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let n = shared.count.fetch_add(1, Relaxed);
    let out = Out {
        origin,
        chat,
        stream: ask.stream,
        usage: ask.usage,
        ids: ask.ids,
        ignored: ask.rules.as_ref().map_or(vec![], |r| r.ignored.clone()),
        id: format!(
            "{}-{}-{n}",
            if chat { "chatcmpl" } else { "cmpl" },
            shared.started
        ),
        model: &shared.model,
        session: &shared.session,
        created: now(),
    };
    let job = Job {
        id: out.id.clone(),
        session: shared.session.clone(),
        ask,
        events,
        cancel: cancel.clone(),
    };
    match shared.jobs.try_send(job) {
        Ok(()) => {}
        Err(TrySendError::Full(_)) => return error(c, origin, 503, "the queue is full"),
        Err(TrySendError::Disconnected(_)) => {
            return error(c, origin, 503, "the service is stopping")
        }
    }
    let sent = out.relay(c, &list);
    // Nobody reads the rest, whatever the reason.
    cancel.store(true, Relaxed);
    sent
}

/// How one answer is written.
struct Out<'a> {
    origin: Option<&'a str>,
    chat: bool,
    stream: bool,
    usage: bool,
    ids: bool,
    /// Keywords of the request's schema without an effect.
    ignored: Vec<String>,
    id: String,
    model: &'a str,
    session: &'a str,
    created: u64,
}
impl Out<'_> {
    fn relay(&self, c: &mut Connection, events: &Receiver<Event>) -> std::io::Result<()> {
        let mut all = Delta::default();
        let mut all_ids = vec![];
        let mut begun = false;
        loop {
            let event = match events.recv_timeout(POLL) {
                Ok(event) => event,
                Err(RecvTimeoutError::Timeout) if c.closed() => return Ok(()),
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => Event::Failed("the service is stopping"),
            };
            if let Event::Failed(message) = event {
                let body = json!({"id":self.id,"moenet_session":self.session,
                    "error":{"message":message,"type":"server_error","code":503}});
                if !begun {
                    return whole(c, self.origin, 503, &body);
                }
                return self.data(c, &body);
            }
            if self.stream && !begun {
                begun = true;
                c.write_all(http::head(200, self.origin, None).as_bytes())?;
                if self.chat {
                    let first = json!({"role":"assistant","content":""});
                    self.data(
                        c,
                        &self.chunk(json!({"index":0,"delta":first,"finish_reason":null})),
                    )?;
                }
            }
            match event {
                Event::Text(delta, ids) if self.stream => {
                    self.data(c, &self.chunk(self.part(&delta, &ids)))?;
                }
                Event::Text(delta, ids) => {
                    if c.closed() {
                        return Ok(());
                    }
                    all.add(delta);
                    all_ids.extend(ids);
                }
                Event::Done { finish, usage } if self.stream => {
                    let mut last = self.part(&Delta::default(), &[]);
                    last["finish_reason"] = json!(finish);
                    let mut last = self.chunk(last);
                    usage.measure(&mut last);
                    self.note(&mut last);
                    self.data(c, &last)?;
                    if self.usage {
                        let mut chunk = self.chunk(Value::Null);
                        chunk["choices"] = json!([]);
                        chunk["usage"] = usage.json();
                        self.data(c, &chunk)?;
                    }
                    return c.write_all(b"data: [DONE]\n\n");
                }
                Event::Done { finish, usage } => {
                    let body = self.complete(&all, &all_ids, finish, usage);
                    return whole(c, self.origin, 200, &body);
                }
                Event::Failed(_) => unreachable!(),
            }
        }
    }
    fn data(&self, c: &mut Connection, value: &Value) -> std::io::Result<()> {
        c.write_all(format!("data: {value}\n\n").as_bytes())
    }
    /// One choice of a stream with the new text.
    fn part(&self, delta: &Delta, ids: &[u32]) -> Value {
        let mut choice = json!({"index":0,"finish_reason":null});
        if self.chat {
            let mut d = json!({});
            if !delta.reasoning.is_empty() {
                d["reasoning_content"] = json!(delta.reasoning);
            }
            if !delta.content.is_empty() {
                d["content"] = json!(delta.content);
            }
            if !delta.calls.is_empty() {
                d["tool_calls"] = self.calls(&delta.calls, true);
            }
            choice["delta"] = d;
        } else {
            choice["text"] = json!(delta.content);
        }
        if self.ids {
            choice["token_ids"] = json!(ids);
        }
        choice
    }
    fn object(&self, kind: &str) -> Value {
        json!({"id":self.id,"object":kind,"created":self.created,"model":self.model,
            "moenet_session":self.session})
    }
    fn chunk(&self, choice: Value) -> Value {
        let kind = if self.chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };
        let mut out = self.object(kind);
        out["choices"] = json!([choice]);
        out
    }
    fn complete(&self, all: &Delta, ids: &[u32], finish: &str, usage: Usage) -> Value {
        let mut choice = json!({"index":0,"finish_reason":finish});
        if self.chat {
            let mut m = json!({"role":"assistant","content":all.content});
            if !all.reasoning.is_empty() {
                m["reasoning_content"] = json!(all.reasoning);
            }
            if !all.calls.is_empty() {
                m["tool_calls"] = self.calls(&all.calls, false);
                if all.content.is_empty() {
                    m["content"] = Value::Null;
                }
            }
            choice["message"] = m;
        } else {
            choice["text"] = json!(all.content);
        }
        if self.ids {
            choice["token_ids"] = json!(ids);
        }
        let mut out = self.object(if self.chat {
            "chat.completion"
        } else {
            "text_completion"
        });
        out["choices"] = json!([choice]);
        out["usage"] = usage.json();
        usage.measure(&mut out);
        self.note(&mut out);
        out
    }
    fn calls(&self, parts: &[text::Part], stream: bool) -> Value {
        let one = |p: &text::Part| {
            let mut call = json!({"function":{"arguments":p.arguments}});
            if let Some(name) = &p.name {
                // The name of a call stays unique in a conversation.
                let id = self.id.replace("chatcmpl-", "call-");
                call["id"] = json!(format!("{id}-{}", p.call));
                call["type"] = json!("function");
                call["function"]["name"] = json!(name);
            }
            if stream {
                call["index"] = json!(p.call);
            }
            call
        };
        parts.iter().map(one).collect()
    }
    fn note(&self, out: &mut Value) {
        if !self.ignored.is_empty() {
            out["ignored_schema_keywords"] = json!(self.ignored);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpStream;

    #[test]
    fn negotiated_prompt_is_distinct_from_the_local_plan() {
        let link = json!({"frame_rows":16,"effective_tile_rows":64,
            "window_frames":2,"tile_window_frames":4,"link_format":"int8"});
        let usage = Usage {
            prompt: 65,
            reused: 0,
            output: 1,
            reasoning: 0,
            visible: 1,
            prefill: Duration::ZERO,
            decode: Duration::ZERO,
            rows: [256, 256, 8],
            remote: vec![link.clone()],
            limited_by: None,
        };
        let mut out = json!({});
        usage.measure(&mut out);
        assert_eq!(out["moenet"]["remote_prompt"][0], link);
        assert_eq!(out["moenet"]["batch_rows"], 256);
        assert_eq!(out["moenet"]["pipeline"], 8);
    }

    // Exercise the real non-streaming writer with synthetic events. Neither
    // elapsed time nor the number of events says how fast a card would run.
    #[test]
    fn a_broken_rule_names_its_reason_and_quotes_nothing() {
        for reason in moenet_reference::grammar::ENDED {
            assert_eq!(broken(&format!("grammar: {reason}")), reason);
        }
        let other = broken("no token fits after secret");
        assert_eq!(other, "the answer could not follow its rule");
    }
    #[test]
    fn a_long_reply_keeps_the_last_byte_and_its_usage() {
        let listener = Listener::open("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.address()).unwrap();
        let mut c = listener.accept().unwrap();
        let reader = std::thread::spawn(move || {
            let mut text = String::new();
            client.read_to_string(&mut text).unwrap();
            text
        });
        let out = Out {
            origin: None,
            chat: true,
            stream: false,
            usage: true,
            ids: false,
            ignored: vec![],
            id: "chatcmpl-123-9".into(),
            model: "nano",
            session: "0123456789abcdef0123456789abcdef",
            created: 456,
        };
        let (send, events) = mpsc::channel();
        for _ in 0..256 {
            let d = Delta {
                content: "word".repeat(1000),
                ..Delta::default()
            };
            send.send(Event::Text(d, vec![])).unwrap();
        }
        let usage = Usage {
            prompt: 247_904,
            reused: 256,
            output: 256_000,
            reasoning: 0,
            visible: 256_000,
            prefill: Duration::from_micros(12_345),
            decode: Duration::from_secs(36_000),
            rows: [16, 64, 8],
            remote: vec![],
            limited_by: Some("max_output"),
        };
        send.send(Event::Done {
            finish: "length",
            usage,
        })
        .unwrap();
        drop(send);
        out.relay(&mut c, &events).unwrap();
        drop(c);
        let sent = reader.join().unwrap();
        let (_, json) = sent.split_once("\r\n\r\n").unwrap();
        let body: Value = serde_json::from_str(json).unwrap();
        assert_eq!(body["id"], out.id);
        assert_eq!(body["moenet_session"], out.session);
        assert_eq!(
            body["choices"][0]["message"]["content"],
            "word".repeat(256_000)
        );
        assert_eq!(body["choices"][0]["finish_reason"], "length");
        assert_eq!(
            body["usage"]["completion_tokens_details"]["visible_tokens"],
            256_000
        );
        assert_eq!(body["usage"]["total_tokens"], 503_904);
        assert_eq!(
            body["timings"],
            json!({"prompt_ms":12.345,"predicted_ms":36_000_000.})
        );
        assert_eq!(
            body["moenet"],
            json!({"batch_rows":16,"coordinator_rows":64,"pipeline":8,"limited_by":"max_output"})
        );
    }
}
