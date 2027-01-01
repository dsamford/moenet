//! The native service uses one HTTP/1.1 connection and Content-Length per
//! request. Recompute the remaining deadline on every partial read or write.
use serde_json::Value;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

const HEADER: usize = 32 * 1024;
const BODY: usize = 64 * 1024 * 1024;
pub(super) const TIMEOUT: &str = "Native request timed out";

pub(super) fn address(origin: &str) -> Result<SocketAddr, String> {
    let err = "Use the coordinator's loopback HTTP origin";
    let host = origin.strip_prefix("http://").ok_or(err)?;
    let host = host.strip_suffix('/').unwrap_or(host);
    let addr: SocketAddr = match host {
        "127.0.0.1" | "[::1]" => format!("{host}:80").parse(),
        _ if host.starts_with("127.0.0.1:") || host.starts_with("[::1]:") => host.parse(),
        _ => return Err(err.into()),
    }
    .map_err(|_| err)?;
    if addr.port() == 0 {
        return Err(err.into());
    }
    Ok(addr)
}
fn left(end: Instant) -> Result<Duration, String> {
    end.checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| TIMEOUT.into())
}
fn failed(e: io::Error) -> String {
    match e.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => TIMEOUT,
        _ => "Native connection failed",
    }
    .into()
}
fn length(head: &[u8]) -> Result<usize, String> {
    let err = "Invalid native HTTP response";
    let mut lines = std::str::from_utf8(head).map_err(|_| err)?.split("\r\n");
    let mut parts = lines.next().ok_or(err)?.split_whitespace();
    if !matches!(parts.next(), Some("HTTP/1.1" | "HTTP/1.0")) || parts.next() != Some("200") {
        return Err("Native request refused".into());
    }
    let mut size = None;
    for line in lines {
        let (key, val) = line.split_once(':').ok_or(err)?;
        if key.eq_ignore_ascii_case("transfer-encoding") {
            return Err(err.into());
        }
        if key.eq_ignore_ascii_case("content-length") {
            if size.is_some() || !val.trim().bytes().all(|b| b.is_ascii_digit()) {
                return Err(err.into());
            }
            size = val.trim().parse::<usize>().ok();
            if size.is_none() {
                return Err(err.into());
            }
        }
    }
    size.filter(|s| (1..=BODY).contains(s))
        .ok_or_else(|| err.into())
}

pub(super) fn request(
    addr: SocketAddr,
    path: &str,
    data: Option<&str>,
    end: Instant,
) -> Result<Value, String> {
    let mut stream = TcpStream::connect_timeout(&addr, left(end)?).map_err(failed)?;
    let method = if data.is_some() { "POST" } else { "GET" };
    let extra = data
        .map(|s| {
            format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                s.len()
            )
        })
        .unwrap_or_default();
    let head =
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{extra}\r\n");
    for mut bytes in [head.as_bytes(), data.unwrap_or_default().as_bytes()] {
        while !bytes.is_empty() {
            stream.set_write_timeout(Some(left(end)?)).map_err(failed)?;
            match stream.write(bytes) {
                Ok(0) => return Err("Native request interrupted".into()),
                Ok(n) => bytes = &bytes[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(failed(e)),
            }
        }
    }
    let mut buf = [0; 8192];
    let mut bytes = Vec::new();
    let mut expected = None;
    loop {
        stream.set_read_timeout(Some(left(end)?)).map_err(failed)?;
        let n = match stream.read(&mut buf) {
            Ok(0) => return Err("Incomplete native HTTP response".into()),
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(failed(e)),
        };
        let from = bytes.len().saturating_sub(3);
        bytes.extend_from_slice(&buf[..n]);
        if expected.is_none() {
            let at = bytes[from..]
                .windows(4)
                .position(|w| w == b"\r\n\r\n")
                .map(|n| from + n);
            if at.unwrap_or(bytes.len()) > HEADER {
                return Err("Native HTTP header too large".into());
            }
            if let Some(i) = at {
                expected = Some(length(&bytes[..i])?);
                bytes.drain(..i + 4);
            }
        }
        if let Some(len) = expected {
            if bytes.len() > len {
                return Err("Excess native HTTP data".into());
            }
            if bytes.len() == len {
                let value = serde_json::from_slice(&bytes).map_err(|_| "Invalid native JSON")?;
                left(end)?;
                return Ok(value);
            }
        }
    }
}
