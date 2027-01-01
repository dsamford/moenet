//! `moenet-check`: does `moenet-net` work on this computer? Needs no card, no
//! model and no internet, and opens only ports on 127.0.0.1. Everything is in
//! a temporary folder. moenet-check [MOENET-NET]   (default: next to it)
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
    (text.len() % 2 == 0 && text.as_bytes().chunks(2).all(|b| b == b"<>")).then_some(text.len() / 2)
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

fn main() {
    let args: Vec<_> = std::env::args_os().collect();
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
    let exe = args.get(1).map(PathBuf::from).or_else(|| option_env!("CARGO_BIN_EXE_moenet-net").map(PathBuf::from).filter(|p| p.exists()));
    let exe = exe.unwrap_or_else(|| std::env::current_exe().unwrap().with_file_name(format!("moenet-net{}", std::env::consts::EXE_SUFFIX)));
    let root = std::env::temp_dir().join(format!("moenet-check-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir(&root).unwrap();
    println!("moenet-check on {} {}", std::env::consts::OS, std::env::consts::ARCH);
    sessions(&Net { exe: std::path::absolute(exe).unwrap(), root: root.clone() });
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(stop::tests());
    fs::remove_dir_all(root).unwrap();
    println!("ALL PASSED");
}
