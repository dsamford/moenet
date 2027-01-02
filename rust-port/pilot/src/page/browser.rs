//! Chromium through its debugging pipe. The page gets its own document and
//! nothing else: every other request is refused and written down.
use super::R;
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, Command, Stdio},
    sync::mpsc::{channel, Receiver, RecvTimeoutError},
    thread,
    time::{Duration, Instant},
};

/// Counts as a secure origin, like a local file, but has no files behind it.
pub const ADDRESS: &str = "http://localhost/";
const REPLY: Duration = Duration::from_secs(10);
const EVENTS: usize = 200;

pub struct Browser {
    child: Child,
    to: ChildStdin,
    from: Receiver<Value>,
    next: u64,
    session: String,
    html: String,
    end: Instant,
    /// Script errors, refused requests, dialogs and navigations.
    pub events: Vec<Value>,
    /// Which answer the next dialog gets.
    pub accept: bool,
    pub loads: usize,
    pub version: String,
}
impl Browser {
    pub fn start(program: &str, html: String, limit: Duration) -> R<Self> {
        // The shell connects our two pipes to the two that Chromium expects.
        // Its own sandbox needs rights that the container does not have.
        let mut child = Command::new("sh")
            .arg("-c")
            .arg("exec \"$0\" \"$@\" 3<&0 4>&1 </dev/null >/dev/null 2>&1")
            .arg(program)
            .args([
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-extensions",
                "--disable-background-networking",
                "--disable-component-update",
                "--disable-sync",
                "--no-first-run",
                "--hide-scrollbars",
                "--force-color-profile=srgb",
                "--lang=en-US",
                "--user-data-dir=/tmp/profile",
                "--remote-debugging-pipe",
                "about:blank",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Cannot start the browser: {e}"))?;
        let to = child.stdin.take().ok_or("no pipe")?;
        let mut pipe = BufReader::new(child.stdout.take().ok_or("no pipe")?);
        let (send, from) = channel();
        thread::spawn(move || loop {
            let mut data = vec![];
            match pipe.read_until(0, &mut data) {
                Ok(n) if n > 1 => data.pop(),
                _ => return,
            };
            let Ok(v) = serde_json::from_slice(&data) else {
                return;
            };
            if send.send(v).is_err() {
                return;
            }
        });
        let mut b = Self {
            child,
            to,
            from,
            next: 0,
            session: String::new(),
            html,
            end: Instant::now() + limit,
            events: vec![],
            accept: true,
            loads: 0,
            version: String::new(),
        };
        let v = b.call("Browser.getVersion", json!({}))?;
        b.version = v["product"].as_str().unwrap_or_default().to_owned();
        let page = b.call("Target.createTarget", json!({"url":"about:blank"}))?;
        let to = json!({"targetId":page["targetId"],"flatten":true});
        let s = b.call("Target.attachToTarget", to)?;
        b.session = s["sessionId"].as_str().ok_or("no session")?.to_owned();
        for (name, args) in [
            ("Page.enable", json!({})),
            ("Runtime.enable", json!({})),
            ("Log.enable", json!({})),
            ("DOM.enable", json!({})),
            ("Accessibility.enable", json!({})),
            ("Fetch.enable", json!({"patterns":[{"urlPattern":"*"}]})),
        ] {
            b.call(name, args)?;
        }
        Ok(b)
    }
    fn note(&mut self, kind: &str, text: &str) {
        if self.events.len() < EVENTS {
            let text: String = text.chars().take(400).collect();
            self.events.push(json!({"kind":kind,"text":text}));
        }
    }
    fn send(&mut self, name: &str, args: Value) -> R<u64> {
        self.next += 1;
        let mut v = json!({"id":self.next,"method":name,"params":args});
        if !self.session.is_empty() {
            v["sessionId"] = json!(self.session);
        }
        let mut data = v.to_string().into_bytes();
        data.push(0);
        self.to
            .write_all(&data)
            .and_then(|_| self.to.flush())
            .map_err(|_| "the browser ended".to_string())?;
        Ok(self.next)
    }
    fn event(&mut self, v: &Value) -> R<()> {
        let p = &v["params"];
        match v["method"].as_str().unwrap_or_default() {
            "Fetch.requestPaused" => {
                let url = p["request"]["url"].as_str().unwrap_or_default();
                let id = &p["requestId"];
                let plain = url.split(['?', '#']).next().unwrap_or_default();
                if plain == ADDRESS && p["resourceType"] == "Document" {
                    use base64ct::{Base64, Encoding};
                    let body = Base64::encode_string(self.html.as_bytes());
                    self.loads += 1;
                    let head = json!([{"name":"Content-Type","value":"text/html; charset=utf-8"}]);
                    self.send("Fetch.fulfillRequest",
                        json!({"requestId":id,"responseCode":200,"responseHeaders":head,"body":body}))?;
                } else if url.starts_with("blob:") || url.starts_with("data:") {
                    self.send("Fetch.continueRequest", json!({"requestId":id}))?;
                } else {
                    if !url.ends_with("/favicon.ico") {
                        self.note("request refused", url);
                    }
                    // An aborted navigation leaves the page as it is.
                    let gone = p["resourceType"] == "Document";
                    let why = if gone { "Aborted" } else { "BlockedByClient" };
                    self.send(
                        "Fetch.failRequest",
                        json!({"requestId":id,"errorReason":why}),
                    )?;
                }
            }
            "Page.javascriptDialogOpening" => {
                let text = format!("{}: {}", p["type"], p["message"]);
                self.note("dialog", &text);
                let accept = self.accept;
                self.send("Page.handleJavaScriptDialog", json!({"accept":accept}))?;
            }
            "Runtime.exceptionThrown" => {
                let d = &p["exceptionDetails"];
                let text = d["exception"]["description"]
                    .as_str()
                    .or(d["text"].as_str());
                self.note("script error", text.unwrap_or("unknown"));
            }
            "Runtime.consoleAPICalled" if p["type"] == "error" => {
                let text: Vec<_> = p["args"].as_array().into_iter().flatten().collect();
                let text: Vec<_> = text
                    .iter()
                    .map(|a| a["value"].as_str().or(a["description"].as_str()))
                    .map(|t| t.unwrap_or("?"))
                    .collect();
                self.note("console error", &text.join(" "));
            }
            "Log.entryAdded" if p["entry"]["level"] == "error" => {
                let text = p["entry"]["text"].as_str().unwrap_or_default().to_owned();
                // Refused requests are already there.
                if !text.contains("ERR_BLOCKED_BY_CLIENT") {
                    self.note("browser error", &text);
                }
            }
            "Page.windowOpen" => self.note("window refused", p["url"].as_str().unwrap_or_default()),
            "Inspector.targetCrashed" => return Err("the page crashed".into()),
            _ => {}
        }
        Ok(())
    }
    /// One command with its reply. Events on the way are handled.
    pub fn call(&mut self, name: &str, args: Value) -> R<Value> {
        let id = self.send(name, args)?;
        let end = Instant::now() + REPLY;
        loop {
            let v = self.receive(end)?.ok_or("the page does not answer")?;
            if v["id"] == id {
                if let Some(e) = v["error"]["message"].as_str() {
                    return Err(format!("{name}: {e}"));
                }
                return Ok(v["result"].clone());
            }
        }
    }
    /// The next reply, or None at `end`.
    fn receive(&mut self, end: Instant) -> R<Option<Value>> {
        loop {
            let now = Instant::now();
            if now >= self.end {
                return Err("the time for this page is over".into());
            }
            let wait = end.min(self.end).saturating_duration_since(now);
            match self.from.recv_timeout(wait) {
                Ok(v) if v["id"].is_null() => self.event(&v)?,
                Ok(v) => return Ok(Some(v)),
                Err(RecvTimeoutError::Timeout) if Instant::now() < self.end => return Ok(None),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return Err("the browser ended".into()),
            }
        }
    }
    /// Let the page work.
    pub fn rest(&mut self, time: Duration) -> R<()> {
        let end = Instant::now() + time;
        while self.receive(end)?.is_some() {}
        Ok(())
    }
}
impl Drop for Browser {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
