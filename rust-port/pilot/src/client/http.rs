//! The native service uses one HTTP/1.1 connection and Content-Length per
//! request. Recompute the remaining deadline on every partial read or write.
use serde_json::Value;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

const HEADER: usize = 32 * 1024;
const BODY: usize = 64 * 1024 * 1024;
const CONNECT: Duration = Duration::from_secs(60);
pub(super) const TIMEOUT: &str = "Native request timed out";
const REFUSED: &str = "Native request refused";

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
/// None without a deadline. Then only the service ends the wait. It runs on
/// this machine, so a dead one closes the connection.
fn left(end: Option<Instant>) -> Result<Option<Duration>, String> {
    end.map(|end| {
        end.checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| TIMEOUT.into())
    })
    .transpose()
}
fn failed(e: io::Error) -> String {
    match e.kind() {
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => TIMEOUT,
        _ => "Native connection failed",
    }
    .into()
}
/// `strict` refuses anything but a success, whatever else the header says.
fn length(head: &[u8], strict: bool) -> Result<(u16, usize), String> {
    let err = "Invalid native HTTP response";
    let mut lines = std::str::from_utf8(head).map_err(|_| err)?.split("\r\n");
    let mut parts = lines.next().ok_or(err)?.split_whitespace();
    if !matches!(parts.next(), Some("HTTP/1.1" | "HTTP/1.0")) {
        return Err(REFUSED.into());
    }
    let status = parts.next().and_then(|s| s.parse::<u16>().ok());
    let status = status.filter(|s| !strict || *s == 200).ok_or(REFUSED)?;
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
        .map(|n| (status, n))
        .ok_or_else(|| err.into())
}

pub(super) fn request(
    addr: SocketAddr,
    path: &str,
    data: Option<&str>,
    end: impl Into<Option<Instant>>,
) -> Result<Value, String> {
    let end = end.into();
    let (_, bytes) = send(addr, path, data, end, true)?;
    let value = serde_json::from_slice(&bytes).map_err(|_| "Invalid native JSON")?;
    left(end)?;
    Ok(value)
}

/// The status and body of any answer, for engines whose refusals are kept.
pub(super) fn exchange(
    addr: SocketAddr,
    path: &str,
    data: Option<&str>,
    end: impl Into<Option<Instant>>,
) -> Result<(u16, Vec<u8>), String> {
    send(addr, path, data, end.into(), false)
}

fn send(
    addr: SocketAddr,
    path: &str,
    data: Option<&str>,
    end: Option<Instant>,
    strict: bool,
) -> Result<(u16, Vec<u8>), String> {
    let mut stream =
        TcpStream::connect_timeout(&addr, left(end)?.unwrap_or(CONNECT)).map_err(failed)?;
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
            stream.set_write_timeout(left(end)?).map_err(failed)?;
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
        stream.set_read_timeout(left(end)?).map_err(failed)?;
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
                expected = Some(length(&bytes[..i], strict)?);
                bytes.drain(..i + 4);
            }
        }
        if let Some((status, len)) = expected {
            if bytes.len() > len {
                return Err("Excess native HTTP data".into());
            }
            if bytes.len() == len {
                return Ok((status, bytes));
            }
        }
    }
}
