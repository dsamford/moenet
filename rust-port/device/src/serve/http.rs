//! The part of HTTP/1.1 that a local service needs: one request per
//! connection, a body with a known length, and limits for size and time.
//! Listens on loopback addresses and Unix sockets only, since there is neither
//! a login nor encryption. A web page in the user's browser can also reach
//! loopback, so foreign host names and origins are refused.
use moenet_reference::Result;
use sha2::{Digest, Sha256};
use std::{
    io::{ErrorKind, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream},
    time::{Duration, Instant},
};
#[cfg(unix)]
use std::{
    os::{
        fd::AsRawFd,
        unix::net::{UnixListener, UnixStream},
    },
    path::{Path, PathBuf},
};

const HEADER_BYTES: usize = 32 << 10;
const HEADERS: usize = 64;

pub(super) enum Listener {
    Tcp(TcpListener),
    #[cfg(unix)]
    Unix(UnixListener, PathBuf),
}
impl Listener {
    /// `127.0.0.1:PORT`, `[::1]:PORT` or `unix:/absolute/path`.
    pub(super) fn open(address: &str) -> Result<Self> {
        if let Some(path) = address.strip_prefix("unix:") {
            return Self::unix(path);
        }
        let address: SocketAddr = address
            .parse()
            .map_err(|_| "listen needs 127.0.0.1:PORT, [::1]:PORT or unix:/PATH")?;
        if !address.ip().is_loopback() {
            return Err("the service has no login and listens on loopback addresses only".into());
        }
        let listener = TcpListener::bind(address).map_err(|e| format!("cannot listen: {e}"))?;
        Ok(Self::Tcp(listener))
    }
    #[cfg(unix)]
    fn unix(path: &str) -> Result<Self> {
        use std::os::unix::fs::FileTypeExt;
        let path = Path::new(path);
        if !path.is_absolute() {
            return Err("a Unix socket needs an absolute path".into());
        }
        if let Ok(old) = path.symlink_metadata() {
            // Take over only a socket that nobody answers.
            if !old.file_type().is_socket() || UnixStream::connect(path).is_ok() {
                return Err("the socket path is in use".into());
            }
            std::fs::remove_file(path).map_err(|_| "cannot replace an old socket")?;
        }
        // SAFETY: changes only this process's mask for new files. No other
        // thread runs yet.
        let mask = unsafe { libc::umask(0o177) };
        let listener = UnixListener::bind(path);
        unsafe { libc::umask(mask) };
        let listener = listener.map_err(|e| format!("cannot listen: {e}"))?;
        Ok(Self::Unix(listener, path.into()))
    }
    #[cfg(not(unix))]
    fn unix(_: &str) -> Result<Self> {
        Err("Unix sockets are not available here".into())
    }

    pub(super) fn accept(&self) -> std::io::Result<Connection> {
        Ok(match self {
            Self::Tcp(l) => Connection::Tcp(l.accept()?.0),
            #[cfg(unix)]
            Self::Unix(l, _) => Connection::Unix(l.accept()?.0),
        })
    }
    /// Host names that a client of this listener may use. None for a Unix
    /// socket, which a browser cannot reach.
    pub(super) fn hosts(&self) -> Result<Option<Vec<String>>> {
        let port = match self {
            Self::Tcp(l) => l.local_addr().map_err(|e| e.to_string())?.port(),
            #[cfg(unix)]
            Self::Unix(..) => return Ok(None),
        };
        let names = ["127.0.0.1", "localhost", "[::1]"];
        let mut hosts: Vec<_> = names.iter().map(|n| format!("{n}:{port}")).collect();
        if port == 80 {
            hosts.extend(names.map(String::from));
        }
        Ok(Some(hosts))
    }
    pub(super) fn address(&self) -> String {
        match self {
            Self::Tcp(l) => l.local_addr().map_or("?".into(), |a| a.to_string()),
            #[cfg(unix)]
            Self::Unix(_, path) => format!("unix:{}", path.display()),
        }
    }
    /// Remove the socket's name when the service ends.
    pub(super) fn cleanup(&self) -> impl Drop {
        struct Name(#[cfg(unix)] Option<PathBuf>);
        impl Drop for Name {
            fn drop(&mut self) {
                #[cfg(unix)]
                if let Some(path) = &self.0 {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        #[cfg(unix)]
        return Name(match self {
            Self::Unix(_, path) => Some(path.clone()),
            Self::Tcp(_) => None,
        });
        #[cfg(not(unix))]
        return Name();
    }
}

pub(super) enum Connection {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}
impl Connection {
    fn timeouts(&self, read: Option<Duration>, write: Option<Duration>) -> std::io::Result<()> {
        match self {
            Self::Tcp(s) => {
                s.set_read_timeout(read)?;
                s.set_write_timeout(write)
            }
            #[cfg(unix)]
            Self::Unix(s) => {
                s.set_read_timeout(read)?;
                s.set_write_timeout(write)
            }
        }
    }
    /// Whether the client has closed the connection. Never waits.
    pub(super) fn closed(&self) -> bool {
        #[cfg(unix)]
        {
            let fd = match self {
                Self::Tcp(s) => s.as_raw_fd(),
                Self::Unix(s) => s.as_raw_fd(),
            };
            let mut byte = 0u8;
            let flags = libc::MSG_PEEK | libc::MSG_DONTWAIT;
            // SAFETY: one writable byte and an open descriptor of this object.
            let n = unsafe { libc::recv(fd, (&raw mut byte).cast(), 1, flags) };
            n == 0
                || n < 0
                    && !matches!(
                        std::io::Error::last_os_error().kind(),
                        ErrorKind::WouldBlock | ErrorKind::Interrupted
                    )
        }
        #[cfg(not(unix))]
        {
            let Self::Tcp(s) = self;
            if s.set_nonblocking(true).is_err() {
                return true;
            }
            let peeked = s.peek(&mut [0u8]);
            let _ = s.set_nonblocking(false);
            match peeked {
                Ok(n) => n == 0,
                Err(e) => e.kind() != ErrorKind::WouldBlock,
            }
        }
    }
    /// End the answer properly: a close with unread input could destroy it.
    pub(super) fn finish(mut self) {
        let _ = self.flush();
        let _ = match &self {
            Self::Tcp(s) => s.shutdown(std::net::Shutdown::Write),
            #[cfg(unix)]
            Self::Unix(s) => s.shutdown(std::net::Shutdown::Write),
        };
        let _ = self.timeouts(Some(Duration::from_millis(200)), None);
        let mut rest = [0u8; 4096];
        for _ in 0..64 {
            if !matches!(self.read(&mut rest), Ok(n) if n > 0) {
                break;
            }
        }
    }
}
impl Read for Connection {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
        }
    }
}
impl Write for Connection {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
        }
    }
}

/// An error answer: status and a message without any request text.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Refusal(pub(super) u16, pub(super) String);
pub(super) fn refuse<T>(status: u16, message: &str) -> std::result::Result<T, Refusal> {
    Err(Refusal(status, message.into()))
}

#[derive(Debug)]
pub(super) struct Request {
    pub(super) method: String,
    pub(super) path: String,
    /// An allowed origin, to repeat in the answer.
    pub(super) origin: Option<String>,
    /// Hash of the Authorization header. Nothing checks it here.
    pub(super) key: Option<[u8; 32]>,
    pub(super) body: Vec<u8>,
}

/// Who may ask, and how much.
pub(super) struct Gate {
    pub(super) hosts: Option<Vec<String>>,
    pub(super) origins: Vec<String>,
    pub(super) body_bytes: usize,
    pub(super) timeout: Duration,
}

struct Head {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
}
impl Head {
    fn parse(text: &[u8]) -> std::result::Result<Self, Refusal> {
        let bad = || Refusal(400, "malformed HTTP request".into());
        let text = std::str::from_utf8(text).map_err(|_| bad())?;
        let mut lines = text.split("\r\n");
        let mut first = lines.next().unwrap_or_default().split(' ');
        let (Some(method), Some(path), Some(version), None) =
            (first.next(), first.next(), first.next(), first.next())
        else {
            return Err(bad());
        };
        if !matches!(version, "HTTP/1.1" | "HTTP/1.0") || !path.starts_with('/') {
            return Err(bad());
        }
        let mut headers = vec![];
        for line in lines {
            let (name, value) = line.split_once(':').ok_or_else(bad)?;
            if name.is_empty()
                || !name.bytes().all(|b| b.is_ascii_graphic())
                || headers.len() == HEADERS
            {
                return Err(bad());
            }
            headers.push((name.to_ascii_lowercase(), value.trim().to_string()));
        }
        let path = path.split('?').next().unwrap_or_default();
        Ok(Self {
            method: method.into(),
            path: path.into(),
            headers,
        })
    }
    /// The only header of this name. Two of them are an error.
    fn one(&self, name: &str) -> std::result::Result<Option<&str>, Refusal> {
        let mut all = self.headers.iter().filter(|h| h.0 == name);
        let first = all.next().map(|h| h.1.as_str());
        if all.next().is_some() {
            return refuse(400, "repeated HTTP header");
        }
        Ok(first)
    }
    /// Checks everything that needs no body. Returns its length.
    fn admit(&self, gate: &Gate) -> std::result::Result<(Option<String>, usize), Refusal> {
        if let Some(hosts) = &gate.hosts {
            let host = self.one("host")?.unwrap_or_default();
            if !hosts.iter().any(|h| h.eq_ignore_ascii_case(host)) {
                return refuse(403, "foreign Host header");
            }
        }
        let origin = self.one("origin")?;
        if origin.is_some_and(|o| !gate.origins.iter().any(|a| a == o)) {
            return refuse(403, "requests from web pages need an allowed origin");
        }
        if self.one("transfer-encoding")?.is_some() {
            return refuse(411, "send the body with a Content-Length");
        }
        let length = match self.one("content-length")? {
            Some(n) if n.bytes().all(|b| b.is_ascii_digit()) => n.parse().unwrap_or(usize::MAX),
            Some(_) => return refuse(400, "invalid Content-Length"),
            None if self.method == "POST" => return refuse(411, "a Content-Length is required"),
            None => 0,
        };
        if length > gate.body_bytes {
            return refuse(413, "the request body is too large");
        }
        if self.method == "POST" {
            let kind = self.one("content-type")?.unwrap_or_default();
            let kind = kind.split(';').next().unwrap_or_default().trim();
            if !kind.eq_ignore_ascii_case("application/json") {
                return refuse(415, "send Content-Type: application/json");
            }
        }
        Ok((origin.map(String::from), length))
    }
}

/// Read one request. All reads together must end within the time limit.
pub(super) fn read(c: &mut Connection, gate: &Gate) -> std::result::Result<Request, Refusal> {
    let end = Instant::now() + gate.timeout;
    let fill = |c: &mut Connection, buf: &mut [u8]| -> std::result::Result<usize, Refusal> {
        let late = || Refusal(408, "the request took too long".into());
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(late());
        }
        let _ = c.timeouts(Some(left), Some(gate.timeout));
        match c.read(buf) {
            Ok(0) => refuse(400, "the request ended early"),
            Ok(n) => Ok(n),
            Err(e) if e.kind() == ErrorKind::Interrupted => Ok(0),
            Err(_) => Err(late()),
        }
    };
    let mut data = vec![];
    let mut buf = [0u8; 8 << 10];
    let head = loop {
        let n = fill(c, &mut buf)?;
        let from = data.len().saturating_sub(3);
        data.extend_from_slice(&buf[..n]);
        if let Some(at) = data[from..].windows(4).position(|w| w == b"\r\n\r\n") {
            break from + at;
        }
        if data.len() >= HEADER_BYTES {
            return refuse(431, "the HTTP header is too large");
        }
    };
    let parsed = Head::parse(&data[..head])?;
    let (origin, length) = parsed.admit(gate)?;
    let mut body = data.split_off(head + 4);
    if body.len() > length {
        return refuse(400, "one request per connection");
    }
    let expects = parsed.one("expect")?;
    if expects.is_some_and(|e| e.eq_ignore_ascii_case("100-continue")) && body.len() < length {
        let _ = c.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    while body.len() < length {
        let most = (length - body.len()).min(buf.len());
        let n = fill(c, &mut buf[..most])?;
        body.extend_from_slice(&buf[..n]);
    }
    let key = parsed.one("authorization")?;
    Ok(Request {
        key: key.map(|k| Sha256::digest(k.as_bytes()).into()),
        method: parsed.method,
        path: parsed.path,
        origin,
        body,
    })
}

fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        503 => "Service Unavailable",
        _ => "Internal Server Error",
    }
}
/// Status line and headers. Without a length the answer is an event stream.
pub(super) fn head(status: u16, origin: Option<&str>, length: Option<usize>) -> String {
    let mut out = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    match length {
        Some(n) => out += &format!("Content-Type: application/json\r\nContent-Length: {n}\r\n"),
        None => out += "Content-Type: text/event-stream\r\n",
    }
    if let Some(origin) = origin {
        out += &format!("Access-Control-Allow-Origin: {origin}\r\nVary: Origin\r\n");
        if status == 204 {
            out += "Access-Control-Allow-Methods: GET, POST\r\n";
            out += "Access-Control-Allow-Headers: content-type, authorization\r\n";
        }
    }
    out + "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gate() -> Gate {
        Gate {
            hosts: Some(vec!["127.0.0.1:8600".into(), "localhost:8600".into()]),
            origins: vec!["http://localhost:3000".into()],
            body_bytes: 100,
            timeout: Duration::from_millis(300),
        }
    }
    fn ask(text: &str) -> std::result::Result<Request, Refusal> {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        client.write_all(text.as_bytes()).unwrap();
        read(&mut Connection::Tcp(l.accept().unwrap().0), &gate())
    }
    fn post(headers: &str, body: &str) -> String {
        let n = body.len();
        format!("POST /v1/x?a=1 HTTP/1.1\r\n{headers}Content-Length: {n}\r\n\r\n{body}")
    }
    const HOST: &str = "Host: localhost:8600\r\n";
    const JSON: &str = "Content-Type: application/json; charset=utf-8\r\n";

    #[test]
    fn a_complete_request_passes() {
        let r = ask(&post(&format!("{HOST}{JSON}"), "{}")).unwrap();
        assert_eq!(
            (&*r.method, &*r.path, &*r.body),
            ("POST", "/v1/x", &b"{}"[..])
        );
        let r = ask(&format!("GET /health HTTP/1.1\r\n{HOST}\r\n")).unwrap();
        assert!(r.body.is_empty() && r.origin.is_none());
    }

    #[test]
    fn web_pages_and_foreign_hosts_are_refused() {
        let status = |headers: String| ask(&post(&headers, "{}")).map_err(|r| r.0);
        // A page whose own name was made to point at loopback.
        for host in ["evil.example:8600", "localhost", "127.0.0.1:8601", ""] {
            let r = status(format!("Host: {host}\r\n{JSON}"));
            assert_eq!(r.err(), Some(403), "{host}");
        }
        assert_eq!(status(JSON.into()).err(), Some(403));
        assert_eq!(status(format!("{HOST}{HOST}{JSON}")).err(), Some(400));
        for origin in ["http://evil.example", "null", "http://localhost:30001", ""] {
            let r = status(format!("{HOST}{JSON}Origin: {origin}\r\n"));
            assert_eq!(r.err(), Some(403), "{origin}");
        }
        let r = status(format!("{HOST}{JSON}Origin: http://localhost:3000\r\n")).unwrap();
        assert_eq!(r.origin.as_deref(), Some("http://localhost:3000"));
        // A form in a page can send these without asking first.
        for kind in [
            "text/plain",
            "application/x-www-form-urlencoded",
            "application/jsonp",
        ] {
            let r = status(format!("{HOST}Content-Type: {kind}\r\n"));
            assert_eq!(r.err(), Some(415), "{kind}");
        }
        assert_eq!(status(HOST.into()).err(), Some(415));
    }

    #[test]
    fn size_time_and_framing_are_limited() {
        let h = format!("{HOST}{JSON}");
        assert_eq!(ask(&post(&h, &"x".repeat(100))).unwrap().body.len(), 100);
        assert_eq!(ask(&post(&h, &"x".repeat(101))).unwrap_err().0, 413);
        let long = format!("X: {}\r\n", "y".repeat(40_000));
        assert_eq!(ask(&post(&format!("{h}{long}"), "")).unwrap_err().0, 431);
        let many = "X: y\r\n".repeat(70);
        assert_eq!(ask(&post(&format!("{h}{many}"), "")).unwrap_err().0, 400);
        // The body never comes.
        let short = format!("POST / HTTP/1.1\r\n{h}Content-Length: 9\r\n\r\nabc");
        assert_eq!(ask(&short).unwrap_err().0, 408);
        let chunked = format!("POST / HTTP/1.1\r\n{h}Transfer-Encoding: chunked\r\n\r\n");
        assert_eq!(ask(&chunked).unwrap_err().0, 411);
        assert_eq!(
            ask(&format!("POST / HTTP/1.1\r\n{h}\r\n")).unwrap_err().0,
            411
        );
        let negative = format!("POST / HTTP/1.1\r\n{h}Content-Length: -1\r\n\r\n");
        assert_eq!(ask(&negative).unwrap_err().0, 400);
        assert_eq!(ask("nonsense\r\n\r\n").unwrap_err().0, 400);
        assert_eq!(ask(&(post(&h, "{}") + "GET")).unwrap_err().0, 400);
    }

    #[test]
    fn only_loopback_and_private_sockets_listen() {
        for address in [
            "0.0.0.0:0",
            "[::]:0",
            "192.168.1.2:80",
            "localhost:1",
            "unix:relative",
        ] {
            assert!(Listener::open(address).is_err(), "{address}");
        }
        let l = Listener::open("127.0.0.1:0").unwrap();
        assert_eq!(l.hosts().unwrap().unwrap().len(), 3);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let path = std::env::temp_dir().join(format!("moenet-{}.sock", std::process::id()));
            let address = format!("unix:{}", path.display());
            let l = Listener::open(&address).unwrap();
            let mode = path.metadata().unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
            // In use, then left behind by a process that ended.
            assert!(Listener::open(&address).is_err());
            drop(l);
            let l = Listener::open(&address).unwrap();
            drop(l.cleanup());
            assert!(!path.exists());
            std::fs::write(&path, "a file").unwrap();
            assert!(Listener::open(&address).is_err());
            std::fs::remove_file(&path).unwrap();
        }
    }

    #[test]
    fn a_closed_client_is_noticed_without_waiting() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let c = Connection::Tcp(l.accept().unwrap().0);
        assert!(!c.closed());
        drop(client);
        std::thread::sleep(Duration::from_millis(50));
        assert!(c.closed());
    }
}
