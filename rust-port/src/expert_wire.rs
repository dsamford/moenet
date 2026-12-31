//! Ordered expert batches over a caller-provided duplex stream.
//!
//! MEW1 is a private Rust-to-Rust subprotocol, independent of the existing
//! Moenet worker protocol. Use a mutually authenticated, confidential stream
//! with deadlines and a fresh epoch per connection. The preflight binds the
//! two endpoints' settings before any expert IDs or activations are sent. It
//! does not authenticate the peer. Only the admitted worker and coordinator
//! should see this stream. The worker callback checks local ownership.
//!
//! All integers and raw finite binary32 values are little endian. The header
//! holds magic, kind, family, arithmetic, reserved byte, epoch, sequence,
//! checkpoint digest, native block, rows, jobs and latent width. Each job is
//! a (row, logical expert) pair. The request carries the latent matrix once.
//! The reply echoes the exact ordered jobs and contains one unweighted
//! product per job. No averaging, compression, or floating-point conversion.
//! There is at most one outstanding batch. Discard the connection on error.
use crate::{
    gpu_bounds::{wire_shape, wire_step},
    Family, Result,
};
use std::io::{ErrorKind, Read, Write};

const HELLO: u8 = 0;
const READY: u8 = 1;
const REQUEST: u8 = 2;
const RESPONSE: u8 = 3;
const HEADER: usize = 64;
const MALFORMED: &str = "invalid expert frame";
const MISMATCH: &str = "inconsistent expert session or response";
const IO: &str = "expert stream closed or failed";

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Profile {
    Cpu,
    Ggml,
    Cuda,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Session {
    pub digest: [u8; 32],
    pub family: Family,
    pub profile: Profile,
    pub epoch: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Job {
    pub row: usize,
    pub id: u32,
}

#[derive(Default)]
pub(crate) struct Shape {
    block: usize,
    rows: usize,
    jobs: usize,
    input: usize,
    output: usize,
}
impl Shape {
    fn new(s: Session, block: usize, rows: usize, jobs: usize) -> Result<Self> {
        if !s.family.routed().contains(&block) {
            return Err(MALFORMED.into());
        }
        let (input, output) = wire_shape(
            rows.try_into().map_err(|_| MALFORMED)?,
            jobs.try_into().map_err(|_| MALFORMED)?,
            s.family.config().latent as u32,
        )
        .ok_or(MALFORMED)?;
        Ok(Self {
            block,
            rows,
            jobs,
            input: input as usize,
            output: output as usize,
        })
    }

    pub(crate) fn request(s: Session, block: usize, jobs: &[Job], latent: &[f32]) -> Result<Self> {
        let shape = Self::new(
            s,
            block,
            latent.len() / s.family.config().latent,
            jobs.len(),
        )?;
        if shape.input != latent.len() {
            return Err(MALFORMED.into());
        }
        shape.check_jobs(jobs)?;
        Ok(shape)
    }

    fn check_jobs(&self, jobs: &[Job]) -> Result<()> {
        let mut seen = [[0u64; 8]; 16];
        let mut count = [0u8; 16];
        if jobs.len() != self.jobs {
            return Err(MALFORMED.into());
        }
        for &Job { row, id } in jobs {
            if row >= self.rows || count[row] >= 10 {
                return Err(MALFORMED.into());
            }
            let (index, shift) = crate::gpu_bounds::expert_bit(id).ok_or(MALFORMED)?;
            let word = &mut seen[row][index as usize];
            let bit = 1u64 << shift;
            if *word & bit != 0 {
                return Err(MALFORMED.into());
            }
            *word |= bit;
            count[row] += 1;
        }
        Ok(())
    }

    fn header(&self, s: Session, kind: u8, seq: u64) -> [u8; HEADER] {
        let mut h = [0u8; HEADER];
        h[..4].copy_from_slice(b"MEW1");
        h[4] = kind;
        h[5] = match s.family {
            Family::Nano => 1,
            Family::Flash => 2,
        };
        h[6] = s.profile as u8;
        h[8..16].copy_from_slice(&s.epoch.to_le_bytes());
        h[16..24].copy_from_slice(&seq.to_le_bytes());
        h[24..56].copy_from_slice(&s.digest);
        for (dst, value) in h[56..].chunks_exact_mut(2).zip([
            self.block,
            self.rows,
            self.jobs,
            s.family.config().latent,
        ]) {
            dst.copy_from_slice(&(value as u16).to_le_bytes());
        }
        h
    }
}

fn number(bytes: &[u8]) -> usize {
    u16::from_le_bytes([bytes[0], bytes[1]]) as usize
}

// A clean EOF is allowed only between frames. Partial reads are fatal.
fn read_header(stream: &mut impl Read) -> Result<Option<[u8; HEADER]>> {
    let mut h = [0; HEADER];
    loop {
        match stream.read(&mut h[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(IO.into()),
        }
    }
    stream.read_exact(&mut h[1..]).map_err(|_| IO)?;
    Ok(Some(h))
}
fn expect(stream: &mut impl Read, header: [u8; HEADER]) -> Result<()> {
    if read_header(stream)? != Some(header) {
        return Err(MISMATCH.into());
    }
    Ok(())
}
fn send(stream: &mut impl Write, b: &[u8]) -> Result<()> {
    stream
        .write_all(b)
        .and_then(|()| stream.flush())
        .map_err(|_| IO.into())
}
fn encode(scratch: &mut Vec<u8>, h: [u8; HEADER], jobs: &[Job], x: &[f32], n: usize) -> Result<()> {
    if x.len() != n || !x.iter().all(|v| v.is_finite()) {
        return Err(MALFORMED.into());
    }
    scratch.clear();
    let len = crate::gpu_bounds::frame_bytes(jobs.len(), n).ok_or(MALFORMED)?;
    scratch
        .try_reserve(len)
        .map_err(|_| "expert frame allocation failed")?;
    scratch.extend_from_slice(&h);
    for j in jobs {
        scratch.extend_from_slice(&(j.row as u16).to_le_bytes());
        scratch.extend_from_slice(&(j.id as u16).to_le_bytes());
    }
    for v in x {
        scratch.extend_from_slice(&v.to_le_bytes())
    }
    if scratch.len() != len {
        return Err(MALFORMED.into());
    }
    Ok(())
}
fn values(stream: &mut impl Read, scratch: &mut Vec<u8>, n: usize) -> Result<Vec<f32>> {
    // n is derived solely from checked rows, jobs and the pinned family.
    scratch.resize(4 * n, 0);
    stream.read_exact(scratch).map_err(|_| IO)?;
    let mut out = Vec::with_capacity(n);
    for b in scratch.chunks_exact(4) {
        let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        if !v.is_finite() {
            return Err(MALFORMED.into());
        }
        out.push(v)
    }
    Ok(out)
}

pub struct Client<S> {
    stream: Option<S>,
    session: Session,
    sequence: u64,
    scratch: Vec<u8>,
}
impl<S: Read + Write> Client<S> {
    pub fn new(stream: S, session: Session) -> Self {
        Self {
            stream: Some(stream),
            session,
            sequence: 0,
            scratch: vec![],
        }
    }
    pub(crate) fn end(&mut self) {
        self.stream.take();
    }
    pub fn session(&self) -> Session {
        self.session
    }
    /// Supply one full latent row per token. Rows may be shared by multiple
    /// jobs. The output matrix has jobs.len() rows in the supplied order.
    /// Any error invalidates this client and drops its stream.
    pub fn execute(&mut self, block: usize, jobs: &[Job], latent: &[f32]) -> Result<Vec<f32>> {
        let mut stream = self.stream.take().ok_or(IO)?;
        let s = self.session;
        let seq = wire_step(self.sequence).ok_or(MALFORMED)?;
        let shape = Shape::request(s, block, jobs, latent)?;
        encode(
            &mut self.scratch,
            shape.header(s, REQUEST, seq),
            jobs,
            latent,
            shape.input,
        )?;
        if self.sequence == 0 {
            send(&mut stream, &Shape::default().header(s, HELLO, 0))?;
            expect(&mut stream, Shape::default().header(s, READY, 0))?;
        }
        send(&mut stream, &self.scratch)?;
        expect(&mut stream, shape.header(s, RESPONSE, seq))?;
        let mut descriptors = [0; 4 * 160];
        let echo = &mut descriptors[..4 * shape.jobs];
        stream.read_exact(echo).map_err(|_| IO)?;
        if echo != &self.scratch[HEADER..HEADER + 4 * shape.jobs] {
            return Err(MISMATCH.into());
        }
        let output = values(&mut stream, &mut self.scratch, shape.output)?;
        self.sequence = seq;
        self.stream = Some(stream);
        Ok(output)
    }
}

/// Serve one admitted connection until the coordinator closes its side.
/// The callback validates the local expert grant before performing work.
/// A failed call ends this connection. No error details are sent to the peer.
pub fn serve<S: Read + Write>(
    mut stream: S,
    session: Session,
    mut run: impl FnMut(usize, &[Job], &[f32]) -> Result<Vec<f32>>,
) -> Result<()> {
    let hello = Shape::default();
    // No execution is required when a helper has no assigned jobs.
    let Some(h) = read_header(&mut stream)? else {
        return Ok(());
    };
    if h != hello.header(session, HELLO, 0) {
        return Err(MISMATCH.into());
    }
    send(&mut stream, &hello.header(session, READY, 0))?;
    let mut seq = 0;
    let mut scratch = Vec::new();
    let mut jobs = vec![];
    while let Some(h) = read_header(&mut stream)? {
        seq = wire_step(seq).ok_or(MALFORMED)?;
        let shape = Shape::new(
            session,
            number(&h[56..]),
            number(&h[58..]),
            number(&h[60..]),
        )?;
        if h != shape.header(session, REQUEST, seq) {
            return Err(MISMATCH.into());
        }
        scratch.resize(4 * shape.jobs, 0);
        stream.read_exact(&mut scratch).map_err(|_| IO)?;
        jobs.clear();
        for b in scratch.chunks_exact(4) {
            jobs.push(Job {
                row: number(b),
                id: number(&b[2..]) as u32,
            });
        }
        shape.check_jobs(&jobs)?;
        let input = values(&mut stream, &mut scratch, shape.input)?;
        let output = run(shape.block, &jobs, &input)?;
        encode(
            &mut scratch,
            shape.header(session, RESPONSE, seq),
            &jobs,
            &output,
            shape.output,
        )?;
        send(&mut stream, &scratch)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Cursor};
    use std::net::{TcpListener, TcpStream};
    use std::time::Duration;

    const SESSION: Session = Session {
        digest: [9; 32],
        family: Family::Nano,
        profile: Profile::Ggml,
        epoch: 42,
    };
    const JOBS: [Job; 2] = [Job { row: 0, id: 511 }, Job { row: 0, id: 0 }];

    // A CPU mock copies row data and a small exact tag identifying the job.
    fn project(f: Family, jobs: &[Job], input: &[f32]) -> Vec<f32> {
        let d = f.config().latent;
        let mut out = vec![];
        for &Job { row, id } in jobs {
            out.push(id as f32);
            out.extend_from_slice(&input[row * d + 1..(row + 1) * d]);
        }
        out
    }
    fn tune(stream: &TcpStream) {
        let wait = Some(Duration::from_secs(10));
        stream.set_read_timeout(wait).unwrap();
        stream.set_write_timeout(wait).unwrap();
        stream.set_nodelay(true).unwrap();
    }
    #[test]
    fn loopback_preserves_each_slot_and_all_finite_bits() {
        for family in [Family::Nano, Family::Flash] {
            let s = Session {
                family,
                profile: if family == Family::Flash {
                    Profile::Ggml
                } else {
                    Profile::Cpu
                },
                ..SESSION
            };
            let block = *family.routed().last().unwrap();
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (worker, _) = listener.accept().unwrap();
            tune(&socket);
            tune(&worker);
            let task = std::thread::spawn(move || {
                let mut calls = 0;
                serve(worker, s, |b, jobs, latent| {
                    assert_eq!(b, block);
                    calls += 1;
                    Ok(project(family, jobs, latent))
                })
                .unwrap();
                calls
            });
            let mut client = Client::new(socket, s);
            for rows in [1, 16, 2] {
                let mut latent = vec![];
                for r in 0..rows {
                    let mut row = vec![r as f32; family.config().latent];
                    row[1] = -0.;
                    row[2] = f32::from_bits(1);
                    row[3] = f32::MAX;
                    row[4] = f32::MIN;
                    latent.extend(row);
                }
                let jobs = (0..10)
                    .flat_map(|j| (0..rows).rev().map(move |row| Job { row, id: 511 - j }))
                    .collect::<Vec<_>>();
                let out = client.execute(block, &jobs, &latent).unwrap();
                assert!(out
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(project(family, &jobs, &latent).iter().map(|v| v.to_bits())));
            }
            drop(client);
            assert_eq!(task.join().unwrap(), 3);
        }
    }

    // Separate input and output halves make damaged-frame tests deterministic.
    #[derive(Default)]
    struct Duplex {
        input: Cursor<Vec<u8>>,
        sent: Vec<u8>,
    }
    impl Duplex {
        fn from(bytes: Vec<u8>) -> Self {
            Self {
                input: Cursor::new(bytes),
                ..Self::default()
            }
        }
    }
    impl Read for Duplex {
        fn read(&mut self, b: &mut [u8]) -> io::Result<usize> {
            let n = b.len().min(11);
            self.input.read(&mut b[..n])
        }
    }
    impl Write for Duplex {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.sent.write(&b[..b.len().min(23)])
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    fn fixture(reply: bool) -> Vec<u8> {
        let (hello, kind, n) = if reply {
            (READY, RESPONSE, 1536)
        } else {
            (HELLO, REQUEST, 768)
        };
        let mut out = Shape::default().header(SESSION, hello, 0).to_vec();
        let mut body = vec![];
        let shape = Shape::new(SESSION, 3, 1, JOBS.len()).unwrap();
        encode(
            &mut body,
            shape.header(SESSION, kind, 1),
            &JOBS,
            &vec![1.; n],
            n,
        )
        .unwrap();
        out.extend(body);
        out
    }
    #[test]
    fn corrupt_reply_is_terminal_even_if_a_valid_frame_follows() {
        let good = fixture(true);
        let mut client = Client::new(Duplex::from(good.clone()), SESSION);
        assert_eq!(
            client.execute(3, &JOBS, &[1.; 768]).unwrap(),
            vec![1.; 1536]
        );
        for offset in [
            0, 5, 6, 7, 8, 24, 64, 68, 80, 120, 124, 126, 128, 130, 132, 134,
        ] {
            let mut bad = good.clone();
            bad[offset] ^= 1;
            bad.extend_from_slice(&good);
            let mut stream = Duplex::from(bad);
            let mut client = Client::new(&mut stream, SESSION);
            assert!(client.execute(3, &JOBS, &[1.; 768]).is_err());
            assert!(client.execute(3, &JOBS, &[1.; 768]).is_err());
            if offset < HEADER {
                assert_eq!(stream.sent.len(), HEADER)
            }
        }
        for end in [0, 1, 63, 64, 100, 127, 135, good.len() - 1] {
            let mut client = Client::new(Duplex::from(good[..end].to_vec()), SESSION);
            assert!(client.execute(3, &JOBS, &[1.; 768]).is_err());
        }
        let mut nan = good;
        nan[136..140].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Client::new(Duplex::from(nan), SESSION)
            .execute(3, &JOBS, &[1.; 768])
            .is_err());
    }

    #[test]
    fn reject_wrong_session_unbounded_geometry_and_invalid_jobs_before_work() {
        let good = fixture(false);
        for offset in [
            5, 6, 7, 8, 16, 24, 64, 68, 69, 70, 71, 72, 80, 88, 121, 123, 125, 126, 127, 128, 131,
        ] {
            let mut bad = good.clone();
            bad[offset] ^= 0xff;
            let mut stream = Duplex::from(bad);
            assert!(serve(&mut stream, SESSION, |_, _, _| panic!()).is_err());
            assert!(stream.input.position() <= 136);
        }
        for end in [1, 63, 65, 120, 129, good.len() - 1] {
            assert!(serve(
                Duplex::from(good[..end].to_vec()),
                SESSION,
                |_, _, _| panic!()
            )
            .is_err());
        }
        let mut dup = good.clone();
        dup.copy_within(128..132, 132);
        assert!(serve(Duplex::from(dup), SESSION, |_, _, _| panic!()).is_err());
        let mut inf = good;
        inf[136..140].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        assert!(serve(Duplex::from(inf), SESSION, |_, _, _| panic!()).is_err());
    }

    #[test]
    fn replay_and_failed_worker_never_write_an_extra_product() {
        let good = fixture(false);
        let mut replay = good.clone();
        replay.extend_from_slice(&good[64..]);
        let mut stream = Duplex::from(replay);
        let mut calls = 0;
        assert!(serve(&mut stream, SESSION, |_, _, _| {
            calls += 1;
            Ok(vec![1.; 1536])
        })
        .is_err());
        assert_eq!(calls, 1);
        assert_eq!(stream.sent, fixture(true));
        for failure in [
            Err("private error details".to_string()),
            Ok(vec![0.; 768]),
            Ok(vec![f32::NAN; 1536]),
        ] {
            let mut stream = Duplex::from(good.clone());
            assert!(serve(&mut stream, SESSION, |_, _, _| failure.clone()).is_err());
            assert_eq!(stream.sent, Shape::default().header(SESSION, READY, 0));
        }
    }

    #[test]
    fn invalid_local_batch_never_opens_the_session() {
        let mut stream = Duplex::default();
        let too_many = (0..11).map(|id| Job { row: 0, id }).collect::<Vec<_>>();
        for (block, jobs, latent) in [
            (2, JOBS.as_slice(), &[0.; 768][..]),
            (3, &[], &[0.; 768]),
            (3, &[JOBS[0]; 2], &[0.; 768]),
            (3, &too_many, &[0.; 1536]),
            (3, &[Job { row: 1, id: 3 }], &[0.; 768]),
            (3, &[Job { row: 0, id: 512 }], &[0.; 768]),
            (3, &JOBS, &[0.; 767]),
            (3, &JOBS, &[0.; 769]),
            (3, &JOBS, &[f32::NAN; 768]),
        ] {
            assert!(Client::new(&mut stream, SESSION)
                .execute(block, jobs, latent)
                .is_err());
        }
        let mut client = Client::new(&mut stream, SESSION);
        client.sequence = u64::MAX;
        assert!(client.execute(3, &JOBS, &[0.; 768]).is_err());
        assert!(stream.sent.is_empty());
    }
}
