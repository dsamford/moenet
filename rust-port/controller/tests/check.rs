//! `moenet-check`: does `moenet-net` work on this computer? Needs no card, no
//! model and no internet, and opens only ports on 127.0.0.1. Everything is in
//! a temporary folder. moenet-check [MOENET-NET]   (default: next to it)
//!
//! moenet-check card MOENET-GPU PLAN.json [TIMES]   stops the real engine at
//! TIMES moments of a prompt and of an answer (default 20 each) and looks for
//! driver faults. PLAN is one for `moenet-gpu run` that starts at block 0.
#[path = "../../transport/tests/stop.rs"]
mod stop;

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant},
};

const LIMIT: Duration = Duration::from_secs(30);

struct Run {
    child: Child,
    log: Arc<Mutex<Vec<String>>>,
}

impl Run {
    fn start(exe: &Path, args: &[&str]) -> Self {
        let mut c = Command::new(exe);
        c.args(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        // Then a stop for this program doesn't reach the check itself.
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut c, 0x200);
        let mut child = c.spawn().unwrap_or_else(|e| panic!("cannot start {}: {e}", exe.display()));
        let log = Arc::new(Mutex::new(vec![]));
        let (err, to) = (child.stderr.take().unwrap(), log.clone());
        thread::spawn(move || BufReader::new(err).lines().map_while(Result::ok).for_each(|l| to.lock().unwrap().push(l)));
        Self { child, log }
    }
    fn text(&self) -> String {
        self.log.lock().unwrap().join("\n")
    }
    /// The rest of the first line that starts so.
    fn line(&self, start: &str) -> String {
        let at = Instant::now();
        while at.elapsed() < LIMIT {
            if let Some(l) = self.log.lock().unwrap().iter().find_map(|l| l.strip_prefix(start)) {
                return l.into();
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!("no line {start} in\n{}", self.text());
    }
    fn end(&mut self, limit: Duration) -> ExitStatus {
        let at = Instant::now();
        while at.elapsed() < limit {
            if let Some(s) = self.child.try_wait().unwrap() {
                return s;
            }
            thread::sleep(Duration::from_millis(20));
        }
        panic!("didn't end within {limit:?}:\n{}", self.text());
    }
    /// What the owner does: Ctrl-Break, or SIGTERM.
    fn interrupt(&self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn GenerateConsoleCtrlEvent(event: u32, group: u32) -> i32;
            }
            // SAFETY: plain numbers. 1 is Ctrl-Break, and the group has our child only.
            assert!(unsafe { GenerateConsoleCtrlEvent(1, self.child.id()) } != 0, "Ctrl-Break can't be sent");
        }
        #[cfg(unix)]
        // SAFETY: our own child, which wasn't waited for yet.
        assert!(unsafe { libc::kill(self.child.id() as i32, libc::SIGTERM) } == 0);
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        // Only `moenet-net`, never an engine.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct Net {
    exe: PathBuf,
    root: PathBuf,
}

impl Net {
    fn path(&self, name: &str) -> String {
        self.root.join(name).to_str().unwrap().into()
    }
    fn run(&self, args: &[&str]) -> Result<String, String> {
        let out = Command::new(&self.exe).args(args).stdin(Stdio::null()).output().unwrap();
        match out.status.success() {
            true => Ok(String::from_utf8_lossy(&out.stdout).trim().into()),
            false => Err(String::from_utf8_lossy(&out.stderr).into()),
        }
    }
    fn workers(&self, server: &str) -> Value {
        serde_json::from_str::<Value>(&self.run(&["list", "--state", server]).unwrap()).unwrap()["workers"][0].clone()
    }
    fn status(&self, server: &str, wanted: &str) {
        let at = Instant::now();
        while self.workers(server)["status"] != wanted {
            assert!(at.elapsed() < LIMIT, "the worker never was {wanted}: {}", self.workers(server));
            thread::sleep(Duration::from_millis(50));
        }
    }
    fn plan(&self, name: &str, mode: &str) -> (String, String) {
        let file = self.path(name);
        fs::write(&file, mode).unwrap();
        (file, sha(mode.as_bytes()))
    }
    fn work(&self, worker: &str, plan: &(String, String)) -> Run {
        let me = std::env::current_exe().unwrap();
        let digest = sha(&fs::read(&me).unwrap());
        let me = me.to_str().unwrap();
        Run::start(&self.exe, &["work", "--state", worker, "--exe", me, "--exe-sha256", &digest, "--plan", &plan.0, "--plan-sha256", &plan.1])
    }
    fn link(&self, server: &str, plan: &(String, String)) -> Run {
        let w = self.workers(server);
        let file = self.path("link.json");
        let link = json!({"direction": "dial", "protocol": "moenet-prefill/2", "plan_sha256": plan.1,
            "peer_sha256": w["fingerprint"], "state": server, "worker": w["id"], "timeout_ms": 15000});
        fs::write(&file, link.to_string()).unwrap();
        Run::start(&self.exe, &[&file])
    }
    /// One session of 1 MiB, with the same bytes back.
    fn echo(&self, server: &str, w: &Run, plan: &(String, String)) {
        let mut l = self.link(server, plan);
        let data: Vec<u8> = (0..1_048_593u32).map(|i| (i * 7 + (i >> 9)) as u8).collect();
        let (mut input, mut output) = (l.child.stdin.take().unwrap(), l.child.stdout.take().unwrap());
        let sent = data.clone();
        let writer = thread::spawn(move || input.write_all(&sent));
        let mut back = vec![];
        output.read_to_end(&mut back).unwrap();
        writer.join().unwrap().unwrap();
        assert!(l.end(LIMIT).success(), "{}\nworker:\n{}", l.text(), w.text());
        assert!(back.len() == 24 + data.len() && back[24..] == data, "other bytes came back");
    }
}

fn sha(b: &[u8]) -> String {
    Sha256::digest(b).iter().map(|b| format!("{b:02x}")).collect()
}

/// Complete batches of the stand-in engine. None while one is running.
fn batches(plan: &str) -> Option<usize> {
    let text = fs::read_to_string(Path::new(plan).with_extension("log")).unwrap_or_default();
    (text.len().is_multiple_of(2) && text.as_bytes().chunks(2).all(|b| b == b"<>")).then_some(text.len() / 2)
}

fn until(what: &str, limit: Duration, ok: impl Fn() -> bool) {
    let at = Instant::now();
    while !ok() {
        assert!(at.elapsed() < limit, "{what}");
        thread::sleep(Duration::from_millis(50));
    }
}

fn sessions(net: &Net) {
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let address = format!("127.0.0.1:{port}");
    let (server, worker) = (net.path("server"), net.path("worker folder ä"));
    let serve = || {
        let s = Run::start(&net.exe, &["serve", "--state", &server, "--listen", &address]);
        s.line("moenet_listening,");
        s
    };
    let mut s = serve();
    let pin = s.line("moenet_pin,");
    net.run(&["enrol", "--state", &server, "--minutes", "10"]).unwrap();
    let mut join = Run::start(&net.exe, &["join", "--state", &worker, "--server", &address, "--pin", &pin, "--name", "check", "--devices", "gpu0"]);
    let code = join.line("moenet_code,")[..32].to_string();
    s.line(&format!("moenet_pending,{code}"));
    net.run(&["approve", "--state", &server, "--worker", &code]).unwrap();
    assert!(join.end(LIMIT).success(), "{}", join.text());
    println!("ok  join: state folders, local pipe, code, approval");

    let echo = net.plan("echo", "echo");
    let w = net.work(&worker, &echo);
    net.status(&server, "ready");
    net.echo(&server, &w, &echo);
    net.status(&server, "ready");
    net.echo(&server, &w, &echo);
    println!("ok  two sessions of 1 MiB through an engine without a card");

    let e = net.run(&["serve", "--state", &server, "--listen", "127.0.0.1:0"]).unwrap_err();
    assert!(e.contains("another moenet program"), "{e}");
    net.status(&server, "ready");
    s.child.kill().unwrap();
    s.child.wait().unwrap();
    drop(s);
    let mut s = serve();
    net.status(&server, "ready");
    net.echo(&server, &w, &echo);
    println!("ok  the coordinator was ended by force, the worker came back");

    // The engine is in the middle of its work, doesn't read its input, and
    // its link is lost: closed input, 5 s, then the request to stop.
    net.status(&server, "ready");
    drop(w);
    let busy = net.plan("busy", "deaf");
    let w = net.work(&worker, &busy);
    net.status(&server, "ready");
    let l = net.link(&server, &busy);
    until("the engine never started", LIMIT, || batches(&busy.0).is_none());
    drop(l);
    let at = Instant::now();
    until("the worker never came back", LIMIT, || w.text().matches("moenet_connected").count() > 1);
    let n = batches(&busy.0).expect("a batch was cut");
    assert!(at.elapsed() < Duration::from_secs(15), "took {:?}\n{}", at.elapsed(), w.text());
    println!("ok  a lost link stops a busy engine between two batches: {:.1?}, {n} complete batches", at.elapsed());
    drop(w);

    // Wine ends a program at Ctrl-Break, without asking its handler.
    if wine() {
        println!("SKIPPED  Ctrl-Break: Wine can't do it");
    } else {
        interrupts(net, &server, &worker);
    }

    // Task Manager or a crash: the engine sees its closed input.
    let echo = net.plan("echo2", "echo");
    let w = net.work(&worker, &echo);
    net.status(&server, "ready");
    let _l = net.link(&server, &echo);
    until("the engine never started", LIMIT, || batches(&echo.0).is_none());
    drop(w);
    until("the engine outlived its launcher", LIMIT, || batches(&echo.0) == Some(1));
    println!("ok  after a forced end of moenet-net, the engine ends by itself");

    // The same with an engine that doesn't see it, and a restart meanwhile.
    if cfg!(windows) {
        let deaf = net.plan("deaf2", "deaf");
        let w = net.work(&worker, &deaf);
        net.status(&server, "ready");
        let l = net.link(&server, &deaf);
        until("the engine never started", LIMIT, || batches(&deaf.0).is_none());
        drop((w, l));
        let echo = net.plan("echo3", "echo");
        let w = net.work(&worker, &echo);
        net.status(&server, "ready");
        let l = net.link(&server, &echo);
        until("the new moenet-net didn't notice the old engine", LIMIT, || w.text().contains("the last engine still works"));
        assert!(batches(&deaf.0) != Some(75) && !Path::new(&echo.0).with_extension("log").exists(), "{}", w.text());
        drop(l);
        until("the old engine never ended", LIMIT * 2, || batches(&deaf.0) == Some(75));
        net.status(&server, "ready");
        net.echo(&server, &w, &echo);
        println!("ok  a restarted moenet-net waits for the old engine");
        drop(w);
        session(net, &server, &worker);
    }

    net.run(&["stop", "--state", &server]).unwrap();
    assert!(s.end(LIMIT).success(), "{}", s.text());
    assert!(TcpStream::connect(&address).is_err());
    println!("ok  stop of the coordinator");
    rights(net, &worker);
}

/// The owner stops the worker, while it waits and while its engine works.
fn interrupts(net: &Net, server: &str, worker: &str) {
    let plan = net.plan("busy2", "deaf");
    let mut w = net.work(worker, &plan);
    net.status(server, "ready");
    w.interrupt();
    assert!(w.end(LIMIT).success(), "{}", w.text());
    println!("ok  Ctrl-Break ends a waiting worker in order");

    let mut w = net.work(worker, &plan);
    net.status(server, "ready");
    let _l = net.link(server, &plan);
    until("the engine never started", LIMIT, || batches(&plan.0).is_none());
    thread::sleep(Duration::from_secs(1));
    let at = Instant::now();
    w.interrupt();
    w.end(LIMIT);
    let n = batches(&plan.0).expect("a batch was cut");
    assert!(w.text().contains("stopped at safe boundary"), "{}", w.text());
    println!("ok  Ctrl-Break during a session: {:.1?}, {n} complete batches", at.elapsed());
}

fn wine() -> bool {
    cfg!(windows) && std::env::var_os("WINEPREFIX").is_some()
}

/// `session` ended by force while its engine works, and started again. The
/// stand-in engine opens no link, so this is only about the coordinator's card.
fn session(net: &Net, server: &str, worker: &str) {
    let me = std::env::current_exe().unwrap();
    let engine = json!({"file": me, "sha256": sha(&fs::read(&me).unwrap())});
    let model = json!({"file": me, "sha256": sha(b"a model")});
    let (offer, plan) = (net.path("offer.json"), net.path("session.json"));
    fs::write(&offer, json!({"engine": engine, "model": model, "capacity": 65536, "available_mib": 4096, "skip_selftest": true,
        "device": {"backend": "none", "index": 0, "product": "Test card", "pci": "none", "budget_mib": 60000}}).to_string()).unwrap();
    fs::write(&plan, json!({"engine": engine, "layer_ms": {"prompt": 1, "answer": 1}, "network": "wan", "timeout_ms": 15000, "skip_selftest": true,
        "serve": {"plan": {"family": "nano", "capacity": 32768, "shards": [model], "stages": [{"first": 0, "end": 40, "device": {"budget_mib": 60000}}]}}}).to_string()).unwrap();
    let _w = Run::start(&net.exe, &["work", "--state", worker, "--offer", &offer]);
    net.status(server, "ready");
    let log = Path::new(server).join("enrolment-2").join("session").join("serve.log");
    let text = || fs::read_to_string(&log).unwrap_or_default();
    let start = || Run::start(&net.exe, &["session", "--state", server, "--plan", &plan]);
    let first = start();
    first.line("moenet_serving,");
    drop(first);
    let second = start();
    if cfg!(windows) {
        until("no result", LIMIT, || second.text().contains("the last engine still works") || text().contains("end"));
        assert!(!text().contains("end"), "not noticed, or this computer is too slow for the check:\n{}", second.text());
    }
    second.line("moenet_serving,");
    if cfg!(windows) {
        assert!(text().starts_with(&format!("{}end\n", "<>".repeat(BUSY))), "two engines at once: {}", text());
        println!("ok  a restarted session waits for the old engine");
    }
    until("the engine never ended", LIMIT, || text().matches("end\n").count() == 2);
}

const BUSY: usize = 30;

/// The stand-in engine's other commands.
fn other(args: &[std::ffi::OsString]) -> Result<(), Box<dyn std::error::Error>> {
    match args[1].to_str().unwrap() {
        "version" => println!("{}", json!({"session": 1})),
        "probe" => println!("{}", json!({"product": "Test card", "pci": "none", "free": 64u64 << 30})),
        "reach" => {
            let q: Value = serde_json::from_reader(std::io::stdin())?;
            let ends: Vec<usize> = (0..28).map(|l| 28.min(l + 14)).collect();
            let all = |k: &str| q[k].as_array().unwrap().clone();
            let reach: Vec<_> = all("capacities").iter().flat_map(|c| all("rows").into_iter().map(|r| json!({"capacity": c, "rows": r, "ends": ends})).collect::<Vec<_>>()).collect();
            println!("{}", json!({ "reach": reach }));
        }
        // Like a card in a long step: it sees neither its input nor a stop.
        "serve" => {
            stop::lifetime::start()?;
            let mut log = fs::OpenOptions::new().append(true).create(true).open(Path::new(&args[2]).with_extension("log"))?;
            let _ = writeln!(std::io::stderr(), "serving,nowhere");
            for _ in 0..BUSY {
                write!(log, "<")?;
                thread::sleep(Duration::from_millis(400));
                write!(log, ">")?;
            }
            writeln!(log, "end")?;
        }
        _ => unreachable!(),
    }
    Ok(())
}

/// Others may read a key: the program must refuse to start.
fn rights(net: &Net, worker: &str) {
    let plan = net.plan("rights", "echo");
    let refuses = |what: &str| {
        let mut w = net.work(worker, &plan);
        let refused = !w.end(LIMIT).success() && w.text().contains("state folder");
        assert!(refused, "{what}: {}", w.text());
    };
    let key = Path::new(worker).join("enrolment-2").join("worker.key");
    assert!(key.is_file());
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let dir = key.parent().unwrap();
        fs::set_permissions(dir, fs::Permissions::from_mode(0o750)).unwrap();
        refuses("open folder");
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700)).unwrap();
    }
    #[cfg(windows)]
    {
        if wine() {
            return println!("SKIPPED  rights of files: Wine doesn't keep them");
        }
        let icacls = |path: &Path, args: &[&str]| {
            let exe = Path::new(&std::env::var_os("SystemRoot").unwrap()).join(r"System32\icacls.exe");
            assert!(Command::new(exe).arg(path).args(args).stdout(Stdio::null()).status().unwrap().success(), "icacls");
        };
        // S-1-5-32-545 is the group Users in every language.
        for path in [key.as_path(), key.parent().unwrap()] {
            icacls(path, &["/grant", "*S-1-5-32-545:R"]);
            refuses(&path.display().to_string());
            icacls(path, &["/remove", "*S-1-5-32-545"]);
        }
    }
    println!("ok  a state folder that others may read is refused");
}

/// Runs the plan with its first `rows` tokens, and gives the time and the
/// digest of the result.
fn complete(gpu: &Path, root: &Path, plan: &Value, rows: usize) -> (Duration, String) {
    let (file, out) = (root.join("whole.json"), root.join("whole.f32"));
    let mut plan = plan.clone();
    plan["tokens"].as_array_mut().unwrap().truncate(rows);
    fs::write(&file, plan.to_string()).unwrap();
    let at = Instant::now();
    let r = Command::new(gpu).arg("run").args([&file, &out]).stdin(Stdio::null()).output().unwrap();
    assert!(r.status.success(), "the engine failed: {}", String::from_utf8_lossy(&r.stderr));
    let (took, mut hash) = (at.elapsed(), Sha256::new());
    let (mut f, mut b) = (fs::File::open(&out).unwrap(), vec![0; 1 << 20]);
    loop {
        match f.read(&mut b).unwrap() {
            0 => break,
            n => hash.update(&b[..n]),
        }
    }
    drop(f);
    fs::remove_file(out).unwrap();
    (took, hash.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

/// Driver faults since `start`. None if this system can't tell.
fn faults(start: Instant) -> Option<String> {
    if !cfg!(windows) || wine() {
        return None;
    }
    // 4101 is "the display driver stopped responding". nvlddmkm is NVIDIA's.
    let ms = start.elapsed().as_millis() + 1000;
    let q = format!("/q:*[System[(Provider[@Name='nvlddmkm'] or EventID=4101) and TimeCreated[timediff(@SystemTime) <= {ms}]]]");
    let exe = Path::new(&std::env::var_os("SystemRoot").unwrap()).join(r"System32\wevtutil.exe");
    let r = Command::new(exe).args(["qe", "System", &q, "/c:20", "/f:text"]).output().unwrap();
    assert!(r.status.success(), "wevtutil failed");
    Some(String::from_utf8_lossy(&r.stdout).trim().into())
}

async fn card(gpu: &Path, plan: &Path, times: u32, root: &Path) {
    let start = Instant::now();
    let base: Value = serde_json::from_str(&fs::read_to_string(plan).unwrap()).unwrap();
    assert!(base.get("input").is_none(), "use a plan that starts at block 0, without input");
    for (name, tile) in [("prompt", base["tile"].as_u64().unwrap() as usize), ("answer", 4)] {
        let mut plan = base.clone();
        plan["tile"] = tile.into();
        let all = plan["tokens"].as_array().unwrap().len();
        let (load, _) = complete(gpu, root, &plan, tile);
        let (whole, digest) = complete(gpu, root, &plan, all);
        println!("{name}: {tile} rows per batch, {load:.1?} with one batch, {whole:.1?} with all");
        let work = whole.saturating_sub(load);
        assert!(work > Duration::from_millis(500), "too short, give the plan more tokens");
        let (file, out) = (root.join("stop.json"), root.join("stop.f32"));
        fs::write(&file, plan.to_string()).unwrap();
        let (mut longest, mut late) = (Duration::ZERO, 0);
        for i in 0..times {
            let _ = fs::remove_file(&out);
            let mut c = tokio::process::Command::new(gpu);
            c.arg("run").args([&file, &out]).stdin(Stdio::piped()).stderr(Stdio::piped());
            let stop = moenet_transport::stop::engine(&mut c).unwrap();
            let mut child = c.spawn().unwrap();
            let mut log = child.stderr.take().unwrap();
            tokio::time::sleep(load + work.mul_f64(0.9 * (f64::from(i) + 0.5) / f64::from(times))).await;
            let at = Instant::now();
            stop.ask(&child).unwrap();
            let status = tokio::time::timeout(Duration::from_secs(60), child.wait()).await;
            let status = status.unwrap_or_else(|_| panic!("stop {i}: still works after 60 s (process {:?})", child.id())).unwrap();
            longest = longest.max(at.elapsed());
            let mut text = String::new();
            tokio::io::AsyncReadExt::read_to_string(&mut log, &mut text).await.unwrap();
            if status.success() {
                late += 1;
            } else {
                // HIP can notice the stop first, when it is about to take more
                // work. It then waits for the card and frees everything, too.
                let ended = ["stopped at safe boundary", "HIP work cancelled"];
                let clean = ended.iter().any(|e| text.contains(e)) && !text.contains("quarantined");
                assert!(clean, "stop {i}: {status} {text}");
            }
        }
        let _ = fs::remove_file(&out);
        assert!(late * 4 <= times, "{late} of {times} runs ended before their stop");
        let (_, again) = complete(gpu, root, &plan, all);
        assert!(again == digest, "the card calculates something else after the stops");
        println!("ok  {} stops during the {name}, longest {longest:.1?}, {late} came too late, same result afterwards", times - late);
    }
    match faults(start) {
        None => println!("SKIPPED  driver messages. Look at the kernel log"),
        Some(t) if t.is_empty() => println!("ok  no message from the display driver"),
        Some(t) => panic!("driver messages:\n{t}"),
    }
}

/// `run` of the stand-in engine, to test the test above.
fn run(plan: &Path, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    stop::lifetime::start()?;
    let plan: Value = serde_json::from_str(&fs::read_to_string(plan)?)?;
    let mut f = fs::File::create_new(out)?;
    thread::sleep(Duration::from_millis(300));
    for t in plan["tokens"].as_array().unwrap().chunks(plan["tile"].as_u64().unwrap() as usize) {
        stop::lifetime::boundary()?;
        thread::sleep(Duration::from_millis(5));
        write!(f, "{t:?}")?;
    }
    Ok(())
}

fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    if args.get(1).is_some_and(|a| a == "run") {
        if let Err(e) = run(args[2].as_ref(), args[3].as_ref()) {
            eprintln!("engine: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).is_some_and(|a| ["version", "probe", "reach", "serve"].iter().any(|c| a == c)) {
        if let Err(e) = other(&args) {
            eprintln!("engine: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).is_some_and(|a| a == "prefill") {
        if let Err(e) = stop::engine(args[2].as_ref()) {
            eprintln!("engine: {e}");
            std::process::exit(3);
        }
        return;
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn AllocConsole() -> i32;
        }
        // Ctrl-Break needs a console. SAFETY: no arguments. Fails if there is one.
        unsafe { AllocConsole() };
    }
    let root = std::env::temp_dir().join(format!("moenet-check-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    println!("moenet-check on {} {}", std::env::consts::OS, std::env::consts::ARCH);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    if args.get(1).is_some_and(|a| a == "card") {
        let times = args.get(4).map_or(20, |n| n.to_str().unwrap().parse().unwrap());
        rt.block_on(card(args[2].as_ref(), args[3].as_ref(), times, &root));
    } else {
        let beside = std::env::current_exe().unwrap().with_file_name(format!("moenet-net{}", std::env::consts::EXE_SUFFIX));
        let exe = match (args.get(1), option_env!("CARGO_BIN_EXE_moenet-net")) {
            (Some(a), _) => a.into(),
            (None, Some(built)) if !beside.exists() => built.into(),
            _ => beside,
        };
        sessions(&Net { exe: std::path::absolute(exe).unwrap(), root: root.clone() });
        rt.block_on(stop::tests());
        // The card test, with this program in the engine's place.
        let plan = root.join("plan.json");
        let tokens: Vec<u32> = (0..1200).collect();
        fs::write(&plan, json!({"tile": 4, "tokens": tokens}).to_string()).unwrap();
        rt.block_on(card(&std::env::current_exe().unwrap(), &plan, 3, &root));
    }
    fs::remove_dir_all(root).unwrap();
    println!("ALL PASSED");
}
