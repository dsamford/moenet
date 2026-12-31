//! Flash border workers, matching the direct MBL1 protocol at e3406d8.
//!
//! The previous worker sends its choice and unweighted FP32 expert products
//! immediately after the ordinary activation frame. The receiving worker owns
//! the layer, its state, and the final ordered weighted sum. Only whole
//! messages are negotiated, never split, joined, quantized or relayed ones.
//!
//! On both peers, parse the authenticated v2 route with [crate::private::Route::parse],
//! call [crate::private::Route::admit_borders] on the actual inventory and
//! negotiated links, then [crate::private::Admitted::local_borders] with the
//! local private list. The returned sessions are keyed by native block.
//! Use [Session::pack] at the sending worker and [Receiver::read] at the
//! owner with the batch identity of the preceding frame. The stream must
//! already be authenticated, confidential and subject to a deadline. The
//! fingerprint prefix checks binding only. On failure discard both workers'
//! request state and the stream. Never retry a possibly applied frame.
use crate::{
    border_bounds::{follows, layout, selected, Layout},
    hierarchy::{Format, Formats, Padding},
    Family, Result,
};
use std::{collections::BTreeMap, io::Read};

const HEADER: usize = 48;
const INVALID: &str = "invalid Flash border message";
const IO: &str = "Flash border stream closed or failed";
const INVALID_LINK: &str = "incompatible Flash border link";

/// Evidence for one hop between consecutive sites, including the return
/// hop to the coordinator. Worker capabilities apply to the two actual
/// cards of that hop (last at the sender and first at the receiver).
pub struct Hop<'a> {
    pub from: &'a str,
    pub to: &'a str,
    pub formats: Formats,
    pub direct: bool,
    pub sends_border: bool,
    pub accepts_border: bool,
    /// For a sender with a download limit, the cached one-based groups
    /// and the number of additional groups it can fetch, including the
    /// owner's first one. None means the worker has the full checkpoint.
    pub sender_fetch: Option<(&'a [u32], usize)>,
}

/// Evidence negotiated for this exact authenticated route. Every hop must
/// carry FP32. A border additionally requires a direct link, both worker
/// acknowledgements and a one-frame-at-a-time execution policy.
pub struct Transport<'a> {
    pub fingerprint: [u8; 32],
    pub hops: &'a [Hop<'a>],
    pub joined: bool,
}

impl Transport<'_> {
    pub(crate) fn check(&self, sites: &[&str]) -> Result<()> {
        if self.joined || self.hops.len() != sites.len() || sites.len() < 3 {
            return Err(INVALID_LINK.into());
        }
        for (i, h) in self.hops.iter().enumerate() {
            if h.from != sites[i]
                || h.to != sites[(i + 1) % sites.len()]
                || h.formats.prefill != Format::Float32
                || h.formats.decode != Format::Float32
            {
                return Err(INVALID_LINK.into());
            }
        }
        Ok(())
    }

    pub(crate) fn confirm(&self, first: &str, second: &str, begin: u32, layer: u32) -> Result<()> {
        let hop = self
            .hops
            .iter()
            .find(|h| {
                h.from == first && h.to == second && h.direct && h.sends_border && h.accepts_border
            })
            .ok_or(INVALID_LINK)?;
        if let Some((cached, limit)) = hop.sender_fetch {
            if (begin..=layer).filter(|i| !cached.contains(i)).count() > limit {
                return Err("insufficient download budget for Flash border".into());
            }
        }
        Ok(())
    }
}

/// All sets for this site, keyed by native block. On a shared layer
/// exclude the border's held IDs from local work before using local pools.
pub struct LocalAssignment {
    pub pools: BTreeMap<usize, crate::Pool>,
    pub borders: BTreeMap<usize, Session>,
}

/// Request and sequence are the sealed peer values. At the local native
/// worker boundary the request and route prefix are zero and the batch
/// number is the local worker's own sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batch {
    pub request: u32,
    pub batch: u32,
    pub position: u32,
    pub rows: usize,
}

/// Private tensors in canonical row-major order. Each place is a flattened
/// index into ids and weights. Each product has exactly 1,536 FP32 values.
#[derive(Clone)]
pub struct Message {
    pub ids: Vec<u32>,
    pub weights: Vec<f32>,
    pub places: Vec<u32>,
    pub products: Vec<f32>,
}

#[derive(Clone)]
pub struct Session {
    layer: usize,
    route: [u8; 16],
    padding: Padding,
    held: Vec<u32>,
    mask: [bool; 512],
}

impl Session {
    /// Low-level constructor for an already admitted worker assignment.
    /// `layer` is a one-based routed group number, not a native block.
    pub fn new(layer: usize, route: [u8; 16], padding: Padding, held: &[u32]) -> Result<Self> {
        if !(1..=Family::Flash.routed().len()).contains(&layer)
            || !(1..=480).contains(&held.len())
            || held.windows(2).any(|w| w[0] >= w[1])
            || held.last().is_some_and(|&id| id >= 512)
        {
            return Err("invalid Flash border assignment".into());
        }
        let mut mask = [false; 512];
        for &id in held {
            mask[id as usize] = true;
        }
        Ok(Self {
            layer,
            route,
            padding,
            held: held.to_vec(),
            mask,
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }
    pub fn block(&self) -> usize {
        Family::Flash.routed()[self.layer - 1]
    }
    pub fn held(&self) -> &[u32] {
        &self.held
    }
    pub fn padding(&self) -> Padding {
        self.padding
    }

    /// Local worker pipes use a zero fingerprint. Only the launcher
    /// translates between worker ordinals and sealed peer identities.
    pub fn worker(&self) -> Self {
        let mut worker = self.clone();
        worker.route = [0; 16];
        worker
    }

    /// Translate the local worker's header in place. The trusted worker
    /// produces the body and the owner validates it before using it.
    pub fn seal(&self, b: Batch, number: u32, frame: &mut [u8]) -> Result<()> {
        self.translate(b, number, frame, true)
    }

    /// Check the authenticated peer envelope before replacing it with
    /// the receiving worker's local sequence. The receiver must still
    /// validate all tensors with [Receiver::accept] or [Receiver::read].
    pub fn to_worker(&self, b: Batch, number: u32, frame: &mut [u8]) -> Result<()> {
        self.translate(b, number, frame, false)
    }

    fn translate(&self, b: Batch, number: u32, frame: &mut [u8], seal: bool) -> Result<()> {
        let h = frame.get(..HEADER).ok_or(INVALID)?;
        let n = u16::from_le_bytes([h[20], h[21]]) as usize;
        let x = self.layout(b.rows, n)?;
        let peer = self.header(b, n, x.bytes);
        let mut local = peer;
        local[8..12].copy_from_slice(&number.to_le_bytes());
        local[24..].fill(0);
        let (from, to) = if seal {
            (&local, &peer)
        } else {
            (&peer, &local)
        };
        if frame.len() != x.bytes || h != from {
            return Err(INVALID.into());
        }
        frame[..HEADER].copy_from_slice(to);
        Ok(())
    }

    fn layout(&self, rows: usize, n: usize) -> Result<Layout> {
        layout(
            rows,
            n,
            self.padding == Padding::Bucket16,
            self.padding == Padding::Full,
        )
        .ok_or_else(|| INVALID.into())
    }

    /// Ascending flattened jobs for the sender's experts, including repeated
    /// use of an expert across rows. Empty selections still need a message.
    pub fn places(&self, ids: &[u32]) -> Result<Vec<u32>> {
        selected(ids, &self.mask).ok_or_else(|| INVALID.into())
    }

    fn check(
        &self,
        rows: usize,
        ids: &[u32],
        weights: &[f32],
        n: usize,
        products: &[f32],
    ) -> Result<Layout> {
        let x = self.layout(rows, n)?;
        if ids.len() != 10 * rows
            || weights.len() != ids.len()
            || products.len() != n * 1536
            || weights.iter().any(|&w| !w.is_finite() || w < 0.0)
            || products.iter().any(|v| !v.is_finite())
        {
            return Err(INVALID.into());
        }
        Ok(x)
    }

    /// Also validate messages constructed directly by a host callback.
    pub fn validate(&self, rows: usize, message: &Message) -> Result<()> {
        let Message {
            ids,
            weights,
            places,
            products,
        } = message;
        self.check(rows, ids, weights, places.len(), products)?;
        if self.places(ids)? != *places {
            return Err(INVALID.into());
        }
        Ok(())
    }

    fn header(&self, b: Batch, n: usize, bytes: usize) -> [u8; HEADER] {
        let mut h = [0; HEADER];
        h[..4].copy_from_slice(b"MBL1");
        h[4..8].copy_from_slice(&((bytes - HEADER) as u32).to_le_bytes());
        h[8..12].copy_from_slice(&b.batch.to_le_bytes());
        h[12..16].copy_from_slice(&b.position.to_le_bytes());
        h[16] = b.rows as u8;
        h[17] = 10;
        h[18..20].copy_from_slice(&(self.layer as u16).to_le_bytes());
        h[20..22].copy_from_slice(&(n as u16).to_le_bytes());
        h[24..28].copy_from_slice(&b.request.to_le_bytes());
        h[32..].copy_from_slice(&self.route);
        h
    }

    pub fn pack(
        &self,
        b: Batch,
        ids: &[u32],
        weights: &[f32],
        products: &[f32],
    ) -> Result<Vec<u8>> {
        let places = self.places(ids)?;
        let x = self.check(b.rows, ids, weights, places.len(), products)?;
        let mut frame = Vec::with_capacity(x.bytes);
        frame.extend_from_slice(&self.header(b, places.len(), x.bytes));
        for &id in ids {
            frame.extend_from_slice(&(id as u16).to_le_bytes());
        }
        for &w in weights {
            frame.extend_from_slice(&w.to_le_bytes());
        }
        for j in places {
            frame.extend_from_slice(&(j as u16).to_le_bytes());
        }
        frame.resize(x.products, 0);
        for &v in products {
            frame.extend_from_slice(&v.to_le_bytes());
        }
        frame.resize(x.bytes, 0);
        Ok(frame)
    }

    /// Compare every header byte, including reserved bytes and part/format,
    /// before allocating or reading a body of attacker-controlled length.
    fn inspect(&self, b: Batch, h: &[u8]) -> Result<(usize, Layout)> {
        if h.len() != HEADER {
            return Err(INVALID.into());
        }
        let n = u16::from_le_bytes([h[20], h[21]]) as usize;
        let x = self.layout(b.rows, n)?;
        if h != self.header(b, n, x.bytes) {
            return Err(INVALID.into());
        }
        Ok((n, x))
    }

    fn unpack(&self, b: Batch, frame: &[u8]) -> Result<Message> {
        let (n, x) = self.inspect(b, frame.get(..HEADER).ok_or(INVALID)?)?;
        let end_places = x.places + 2 * n;
        if frame.len() != x.bytes
            || frame[end_places..x.products].iter().any(|&v| v != 0)
            || frame[x.end..].iter().any(|&v| v != 0)
        {
            return Err(INVALID.into());
        }
        let words = |s: &[u8]| {
            s.as_chunks::<2>()
                .0
                .iter()
                .map(|&v| u16::from_le_bytes(v) as u32)
                .collect()
        };
        let floats = |s: &[u8]| {
            s.as_chunks::<4>()
                .0
                .iter()
                .map(|&v| f32::from_le_bytes(v))
                .collect()
        };
        let msg = Message {
            ids: words(&frame[HEADER..x.weights]),
            weights: floats(&frame[x.weights..x.places]),
            places: words(&frame[x.places..end_places]),
            products: floats(&frame[x.products..x.end]),
        };
        self.validate(b.rows, &msg)?;
        Ok(msg)
    }
}

/// A failure permanently closes this receiver. The owning worker may
/// already have mutated attention or recurrent state.
pub struct Receiver {
    session: Session,
    last: Option<(u32, u32)>,
    broken: bool,
}

impl Receiver {
    pub fn new(session: Session) -> Self {
        Self {
            session,
            last: None,
            broken: false,
        }
    }

    fn begin(&mut self, b: Batch) -> Result<()> {
        if std::mem::replace(&mut self.broken, true)
            || !follows(self.last, b.request, b.batch)
            || !(1..=16).contains(&b.rows)
        {
            return Err(INVALID.into());
        }
        self.last = Some((b.request, b.batch));
        Ok(())
    }

    fn finish(&mut self, b: Batch, frame: &[u8]) -> Result<Message> {
        let message = self.session.unpack(b, frame)?;
        self.broken = false;
        Ok(message)
    }

    pub fn accept(&mut self, b: Batch, frame: &[u8]) -> Result<Message> {
        self.begin(b)?;
        self.finish(b, frame)
    }

    /// Accept intervening MNT1 heartbeat headers on the direct peer link.
    /// Read exactly one MBL1 frame, leaving the next activation untouched.
    pub fn read(&mut self, b: Batch, stream: &mut impl Read) -> Result<Message> {
        self.begin(b)?;
        let mut h = [0; HEADER];
        loop {
            stream.read_exact(&mut h[..16]).map_err(|_| IO)?;
            if &h[..8] != b"MNT1\x06\0\0\0" {
                break;
            }
            if h[8..16] != [0; 8] {
                return Err(INVALID.into());
            }
        }
        stream.read_exact(&mut h[16..]).map_err(|_| IO)?;
        let (_, x) = self.session.inspect(b, &h)?;
        let mut frame = vec![0; x.bytes];
        frame[..HEADER].copy_from_slice(&h);
        stream.read_exact(&mut frame[HEADER..]).map_err(|_| IO)?;
        self.finish(b, &frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    const B: Batch = Batch {
        request: 0x12345678,
        batch: 70001,
        position: 65535,
        rows: 3,
    };
    fn fixture(p: Padding) -> (Session, Message) {
        let s = Session::new(12, std::array::from_fn(|i| i as u8), p, &[0, 3, 7, 511]).unwrap();
        let ids = (0..10).cycle().take(30).collect();
        let weights = (0..30)
            .map(|i| if i == 0 { -0.0 } else { i as f32 / 16.0 })
            .collect();
        let places = vec![0, 3, 7, 10, 13, 17, 20, 23, 27];
        let mut products = (0..9 * 1536)
            .map(|i| ((i % 8192) as f32 - 4096.0) * 0.03125)
            .collect::<Vec<_>>();
        products[..4].copy_from_slice(&[f32::from_bits(1), -0.0, -0.625, f32::MAX]);
        (
            s,
            Message {
                ids,
                weights,
                places,
                products,
            },
        )
    }

    #[test]
    fn native_all_vectors_and_worker_boundary() {
        // Independent hashes from e3406d8 host/border.hpp::pack(ALL),
        // MSVC x64, using the inputs in fixture(). Includes alignment,
        // padding, signed zero, smallest subnormal and max finite FP32.
        for (padding, hash) in [
            (
                Padding::None,
                "c9ee908986764a347abbdd281932d26b10c1d6a053ac3a7e846e5ddfc98452b6",
            ),
            (
                Padding::Bucket16,
                "1565c082f8676b7f4ed56f4d4b530b085c81356aa460bc1fb8e9bfa042993075",
            ),
            (
                Padding::Full,
                "552b568a04e69f2015d03736b550fd44910cfcae9bf552bbbb8e584a818cd1e2",
            ),
        ] {
            let (s, m) = fixture(padding);
            let mut frame = s.pack(B, &m.ids, &m.weights, &m.products).unwrap();
            assert_eq!(format!("{:x}", Sha256::digest(&frame)), hash);
            let peer = frame.clone();
            let x = Receiver::new(s.clone()).accept(B, &frame).unwrap();
            assert_eq!(x.ids, m.ids);
            assert_eq!(x.places, m.places);
            assert!(x
                .weights
                .iter()
                .chain(&x.products)
                .map(|v| v.to_bits())
                .eq(m.weights.iter().chain(&m.products).map(|v| v.to_bits())));
            s.to_worker(B, 9, &mut frame).unwrap();
            let local = Batch {
                request: 0,
                batch: 9,
                ..B
            };
            assert_eq!(
                frame,
                s.worker()
                    .pack(local, &m.ids, &m.weights, &m.products)
                    .unwrap()
            );
            assert!(s.seal(B, 8, &mut frame).is_err());
            s.seal(B, 9, &mut frame).unwrap();
            assert_eq!(frame, peer);
            assert!(s
                .to_worker(Batch { request: 1, ..B }, 9, &mut frame)
                .is_err());
        }
    }

    #[test]
    fn corrupt_envelope_choice_places_floats_or_padding_poison_receiver() {
        let (s, m) = fixture(Padding::Bucket16);
        let good = s.pack(B, &m.ids, &m.weights, &m.products).unwrap();
        let fail = |frame: &[u8]| {
            let mut r = Receiver::new(s.clone());
            assert!(r.accept(B, frame).is_err());
            assert!(r.accept(B, &good).is_err());
        };
        for n in [0, 16, 47, 48, good.len() - 1] {
            fail(&good[..n]);
        }
        let mut bad = good.clone();
        bad.push(0);
        fail(&bad);
        // Header, duplicate IDs, invalid places, alignment and tail.
        for pos in (0..HEADER).chain([50, 228, 246, 247, good.len() - 1]) {
            let mut bad = good.clone();
            bad[pos] ^= 1;
            fail(&bad);
        }
        for (at, value) in [(108, -1.0), (112, f32::NAN), (248, f32::INFINITY)] {
            let mut bad = good.clone();
            bad[at..at + 4].copy_from_slice(&value.to_le_bytes());
            fail(&bad);
        }
        assert!(s.pack(B, &m.ids, &m.weights, &m.products[1..]).is_err());
        assert!(s.pack(B, &m.ids[..20], &m.weights, &m.products).is_err());
        assert!(s.places(&[512; 10]).is_err());
        assert!(s.places(&[0; 10]).is_err());
        for held in [&[][..], &[0, 0], &[8, 7], &[512]] {
            assert!(Session::new(1, [0; 16], Padding::None, held).is_err());
        }
    }

    #[test]
    fn stream_handles_beats_rollback_empty_jobs_and_request_changes() {
        let s = Session::new(1, [0; 16], Padding::None, &[511]).unwrap();
        let ids = (0..10).collect::<Vec<_>>();
        let frame = |b| s.pack(b, &ids, &[1.0; 10], &[]).unwrap();
        let b = Batch { rows: 1, ..B };
        let next = Batch {
            position: 0,
            batch: b.batch + 1,
            ..b
        };
        let new = Batch {
            request: 0,
            batch: 0,
            ..next
        };
        let mut data = b"MNT1\x06\0\0\0\0\0\0\0\0\0\0\0".to_vec();
        data.extend(frame(b));
        data.extend(frame(next));
        data.extend(frame(new));
        data.push(99);
        let mut stream = data.as_slice();
        let mut r = Receiver::new(s.clone());
        for batch in [b, next, new] {
            assert!(r.read(batch, &mut stream).unwrap().products.is_empty());
        }
        assert_eq!(stream, [99]);
        assert!(r.accept(new, &frame(new)).is_err());
        let mut r = Receiver::new(s);
        let mut truncated = &data[..data.len() - 2];
        r.read(b, &mut truncated).unwrap();
        r.read(next, &mut truncated).unwrap();
        assert!(r.read(new, &mut truncated).is_err());
        assert!(r.read(b, &mut data.as_slice()).is_err());
    }

    #[test]
    fn full_batch_of_real_products_and_no_products_match_estimator() {
        let b = Batch { rows: 16, ..B };
        let ids = (0..10).cycle().take(160).collect::<Vec<_>>();
        for padding in [Padding::None, Padding::Bucket16, Padding::Full] {
            for held in [vec![511], (0..10).collect::<Vec<_>>()] {
                let s = Session::new(36, [1; 16], padding, &held).unwrap();
                let n = if held.len() == 1 { 0 } else { 160 };
                let frame = s.pack(b, &ids, &[0.0; 160], &vec![1.0; n * 1536]).unwrap();
                let estimate = crate::hierarchy::Border {
                    model: Family::Flash,
                    rows: 16,
                    relay: false,
                    split: false,
                    padding,
                };
                assert_eq!(frame.len() as u64, estimate.bytes(n).unwrap());
                assert_eq!(Receiver::new(s).accept(b, &frame).unwrap().places.len(), n);
            }
        }
    }
}
