//! Adaptive prefill admission, shared by Nano and Flash.
//!
//! A window bounds frames in flight. Each stage independently offers a
//! maximum native prompt width and may compute fewer rows when fewer frames
//! are ready. An offer alone never permits the sender to write ahead.
use crate::{prefill_bounds as bounds, Family, Result};
use serde::{Deserialize, Serialize};
use std::str::FromStr;

pub use bounds::{can_append, reply_span, slot_span, Credits};

pub const MAX_DEPTH: u32 = 128;
pub const MAX_JOIN_ROWS: u32 = 1024;
pub const MAX_PREFILL_ROWS: u32 = 2 * MAX_JOIN_ROWS;
pub const DEFAULT_QUEUE_MIB: u32 = 2048;
const LEGACY_DEPTH: u32 = 16;
const DEFAULT_DEPTH: u32 = 5;

/// A missing or unknown version selects the compatibility path. A v1
/// offer of zero means no capacity and cannot be treated as missing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Offer {
    pub v: u32,
    pub rows: u32,
}

impl Offer {
    fn valid(self) -> bool {
        self.v == 1 && self.rows <= MAX_PREFILL_ROWS && self.rows.is_multiple_of(8)
    }

    fn cap(self, rows: u32, depth: u32) -> Result<u32> {
        if self.v != 1 {
            return Err("missing local prefill capacity".into());
        }
        bounds::narrow(rows, depth, self.rows).ok_or_else(|| "invalid prefill offer".into())
    }
}

/// Caller supplies the smaller of the OS and process memory allowances and
/// the configured MOENET_PREFILL_QUEUE_MIB cap. Price the expanded FP32
/// streams on every link, including compressed links and relay copies.
pub fn offer(
    family: Family,
    cards: u32,
    relays: u32,
    available: u64,
    queue_mib: u32,
) -> Result<Offer> {
    offer_with_readouts(family, cards, relays, available, queue_mib, 0)
}

/// Price the DFlash2 feature buffers separately from the three residual
/// streams. At most one readout per block is live in a queued response.
pub fn offer_with_readouts(
    family: Family,
    cards: u32,
    relays: u32,
    available: u64,
    queue_mib: u32,
    taps: u32,
) -> Result<Offer> {
    if taps > 4 || (taps != 0 && family != Family::Nano) {
        return Err("invalid prefill readout count".into());
    }
    if cards == 0 {
        return Err("empty prefill host".into());
    }
    let cfg = family.config();
    let payload = 8 * cfg.width as u64 * cfg.streams as u64 * 4;
    let copies = 4 + 2 * u64::from(cards) + 2 * u64::from(relays);
    let price = (payload + 16 + 4096)
        .checked_mul(copies)
        .ok_or("prefill copy cost overflow")?;
    // Include a TAP1 header even for an interval with no selected layers
    // in the existing 4096-byte per-copy framing allowance.
    let price = price
        .checked_add(8 * 3072 * 4 * u64::from(taps))
        .ok_or("readout cost overflow")?;
    let rows = bounds::host_rows(available, queue_mib, price)
        .ok_or("MOENET_PREFILL_QUEUE_MIB must be in 1..=4096")?;
    Ok(Offer { v: 1, rows })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Pipeline {
    #[default]
    Default,
    Auto,
    Fixed(u32),
}

impl FromStr for Pipeline {
    type Err = String;

    fn from_str(text: &str) -> Result<Self> {
        if text == "auto" {
            return Ok(Self::Auto);
        }
        match text.parse::<u32>() {
            Ok(n @ 1..=MAX_DEPTH) if text == n.to_string() => Ok(Self::Fixed(n)),
            _ => Err("pipeline must be auto or an integer in 1..=128".into()),
        }
    }
}

/// A missing plan field gets Pipeline::Default via serde(default) in the
/// caller. Explicit auto and fixed depths have different legacy behavior.
impl<'de> Deserialize<'de> for Pipeline {
    fn deserialize<D: serde::Deserializer<'de>>(decoder: D) -> std::result::Result<Self, D::Error> {
        struct Depth;
        impl serde::de::Visitor<'_> for Depth {
            type Value = Pipeline;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("auto or an integer in 1..=128")
            }
            fn visit_u64<E: serde::de::Error>(self, n: u64) -> std::result::Result<Pipeline, E> {
                if !(1..=u64::from(MAX_DEPTH)).contains(&n) {
                    return Err(E::invalid_value(serde::de::Unexpected::Unsigned(n), &self));
                }
                Ok(Pipeline::Fixed(n as u32))
            }
            fn visit_str<E: serde::de::Error>(self, s: &str) -> std::result::Result<Pipeline, E> {
                match s {
                    "auto" => Ok(Pipeline::Auto),
                    _ => Err(E::invalid_value(serde::de::Unexpected::Str(s), &self)),
                }
            }
        }
        decoder.deserialize_any(Depth)
    }
}

/// Take one snapshot per session. Keep the selected depth fixed until all
/// replies drain and the resident session is released.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub rows: u32,
    pub depth: u32,
    pub upgraded: bool,
    pub max_depth: u32,
}

/// decoder_rows is the advertised row budget (2048, earlier 1024, or
/// zero when absent), not a count of frames. Set legacy to the minimum
/// original pipeline limit across peers, usually 16, or 8 for older Nano.
pub fn negotiate(
    family: Family,
    rows: u32,
    requested: Pipeline,
    peers: &[Offer],
    local: Offer,
    decoder_rows: u32,
    legacy: u32,
) -> Result<Window> {
    if !matches!(rows, 8 | 16) || !(1..=LEGACY_DEPTH).contains(&legacy) {
        return Err("invalid prefill frame or legacy pipeline depth".into());
    }
    let upgraded = matches!(decoder_rows, 1024 | 2048) && peers.iter().all(|o| o.v == 1);
    let limit = if upgraded {
        (decoder_rows / rows).min(MAX_DEPTH)
    } else {
        legacy
    };
    let mut max_depth = local.cap(rows, limit)?;
    for peer in peers.iter().filter(|o| o.v == 1) {
        max_depth = peer.cap(rows, max_depth)?;
    }
    let ask = match requested {
        Pipeline::Default if !upgraded => DEFAULT_DEPTH,
        Pipeline::Auto | Pipeline::Default => max_depth,
        Pipeline::Fixed(d) => {
            let bound = if upgraded { MAX_DEPTH } else { LEGACY_DEPTH };
            if !(1..=bound).contains(&d) {
                return Err("pipeline depth exceeds protocol limit".into());
            }
            d
        }
    };
    let depth = ask.min(max_depth);
    if depth == 0 || (family == Family::Flash && depth < 2) {
        return Err("insufficient prefill depth or queue memory".into());
    }
    Ok(Window {
        rows,
        depth,
        upgraded,
        max_depth,
    })
}

impl Window {
    fn validate(self) -> Result<()> {
        let bound = if self.upgraded {
            MAX_DEPTH
        } else {
            LEGACY_DEPTH
        };
        if !matches!(self.rows, 8 | 16)
            || self.depth == 0
            || self.depth > self.max_depth
            || self.max_depth > bound
        {
            return Err("invalid prefill window".into());
        }
        Ok(())
    }

    /// Verify a received assignment against this worker's actual offer.
    pub fn check_offer(self, local: Offer) -> Result<()> {
        self.validate()?;
        if self.upgraded && (!local.valid() || self.window_rows() > local.rows) {
            return Err("unnegotiated or oversized prefill window".into());
        }
        Ok(())
    }

    /// Confirm the launched decoder, even after probing the program's
    /// marker. The probe alone is insufficient for an extended window.
    pub fn check_decoder(
        self,
        batch_rows: u32,
        depth: u32,
        prefill_window_rows: u32,
    ) -> Result<()> {
        self.validate()?;
        if self.rows != batch_rows || self.depth != depth {
            return Err("decoder frame width or pipeline mismatch".into());
        }
        if depth > LEGACY_DEPTH
            && (!matches!(prefill_window_rows, 1024 | 2048)
                || self.window_rows() > prefill_window_rows)
        {
            return Err("decoder did not confirm the extended prefill window".into());
        }
        Ok(())
    }

    pub fn window_rows(self) -> u32 {
        self.rows.saturating_mul(self.depth)
    }

    /// Stale replies after rejected speculative tokens keep their original
    /// drain limit even on a decoder with a deeper prompt pipeline.
    pub fn verify_depth(self) -> u32 {
        self.depth.min(LEGACY_DEPTH)
    }

    /// Offer a local ceiling after placement. A valid offer can only shrink
    /// when the worker checks its actual allocation. An unsupported path
    /// keeps its original wire width.
    pub fn join_rows(
        self,
        backend: &str,
        split: bool,
        border: bool,
        row_bytes: u64,
        spare_bytes: u64,
        ceiling: u32,
    ) -> Result<u32> {
        self.validate()?;
        if !self.upgraded {
            return Ok(self.rows);
        }
        let width = bounds::select_join(self.depth, row_bytes, spare_bytes, ceiling)
            .ok_or("MOENET_GPU_JOIN_ROWS must be a power of two in 16..=4096")?;
        if self.rows != 16
            || split
            || border
            || !matches!(backend, "cuda" | "hip" | "intel" | "sycl")
        {
            return Ok(self.rows);
        }
        Ok(width)
    }

    /// Only a positive, bounded child acknowledgement permits joining.
    /// Missing support keeps exactly one frame per GPU call.
    pub fn accept_worker(self, offered: u32, confirmed: Option<u32>) -> Result<u32> {
        self.validate()?;
        if offered != self.rows
            && (!self.upgraded
                || self.rows != 16
                || !offered.is_power_of_two()
                || !(32..=MAX_JOIN_ROWS).contains(&offered)
                || offered > self.window_rows() / 2)
        {
            return Err("invalid native join offer".into());
        }
        match confirmed {
            None | Some(16) => Ok(self.rows),
            Some(n) if n >= self.rows && n <= offered && n.is_power_of_two() => Ok(n),
            _ => Err("invalid native join acknowledgement".into()),
        }
    }
}

/// Match the launcher's exact strings. Explicit 16, leading zeros and
/// unsupported widths must not silently select another numerical graph.
pub fn coordinator_rows(f: Family, frame: u32, depth: u32, setting: Option<&str>) -> Result<u32> {
    let request = match setting {
        None => 0,
        Some("64") => 64,
        Some("128") => 128,
        Some("256") => 256,
        _ => return Err("MOENET_COORDINATOR_ROWS must be 64, 128 or 256".into()),
    };
    bounds::coordinator(f == Family::Nano, frame, depth, request).ok_or_else(|| {
        "invalid frame or pipeline for coordinator width (wide requires Nano and 16-row frames)"
            .into()
    })
}

/// One coordinator call. Neither the network nor verification inherits its width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoordinatorBatch {
    position: u32,
    end: u32,
    frame: u32,
}

impl CoordinatorBatch {
    pub fn new(position: u32, rows: u32, width: u32, frame: u32) -> Result<Self> {
        let end = position
            .checked_add(rows)
            .ok_or("coordinator position overflow")?;
        if !(width == frame || (frame == 16 && matches!(width, 64 | 128 | 256)))
            || rows > width
            || bounds::frame_step(position, end, frame).is_none()
        {
            return Err("invalid coordinator batch".into());
        }
        Ok(Self {
            position,
            end,
            frame,
        })
    }
    pub fn rows(&self) -> u32 {
        self.end - self.position
    }
    pub fn position(&self) -> u32 {
        self.position
    }
    pub fn frames(&self) -> impl Iterator<Item = (u32, u32)> {
        let Self {
            mut position,
            end,
            frame,
        } = *self;
        std::iter::from_fn(move || {
            let first = position;
            let (n, next) = bounds::frame_step(first, end, frame)?;
            position = next;
            Some((first, n))
        })
    }
    /// Absolute exclusive prefixes, without duplicating aligned final rows.
    pub fn checkpoints(&self) -> impl Iterator<Item = u32> {
        let end = self.end;
        ((self.position / 64 + 1) * 64..end)
            .step_by(64)
            .chain(std::iter::once(end))
    }
    /// Produce the exact MSG1/2 headers and scalar ranges for transport.
    /// Width is per row (three streams forward, one for a normalized return).
    pub fn split(
        &self,
        first: u32,
        block: u32,
        stride: usize,
    ) -> Result<Vec<([u8; 16], std::ops::Range<usize>)>> {
        if stride == 0 || stride.checked_mul(self.rows() as usize).is_none() {
            return Err("invalid coordinator stride".into());
        }
        self.frames()
            .enumerate()
            .map(|(i, (position, rows))| {
                let seq = first
                    .checked_add(i as u32)
                    .ok_or("coordinator sequence exhausted")?;
                let start = (position - self.position) as usize * stride;
                let h = Frame {
                    seq,
                    position,
                    rows,
                }
                .header(block)?;
                Ok((h, start..start + rows as usize * stride))
            })
            .collect()
    }
}

/// One local worker's prompt stream. Keep the coordinator's numerical
/// width unchanged. Only a confirmed worker may receive several complete
/// frames before earlier replies arrive. A new request needs a new stream.
pub struct Prompt {
    credits: bounds::Credits,
    rows: u32,
    tokens: u32,
    first: u32,
    failed: bool,
}

/// Wire identity. The worker returns these exact fields in submission order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Frame {
    pub seq: u32,
    pub position: u32,
    pub rows: u32,
}

impl Frame {
    pub fn header(self, block: u32) -> Result<[u8; 16]> {
        if self.seq == 0 || !(1..=16).contains(&self.rows) || self.position > 1_048_576 - self.rows
        {
            return Err("invalid prompt frame".into());
        }
        let (magic, packed) = if self.position < 65536 {
            (0x3147534d, self.position << 16 | self.rows)
        } else {
            (0x3247534d, self.position << 6 | (self.rows - 1))
        };
        let mut header = [0; 16];
        for (dst, field) in header
            .chunks_exact_mut(4)
            .zip([magic, self.seq, block, packed])
        {
            dst.copy_from_slice(&field.to_le_bytes());
        }
        Ok(header)
    }
}

impl Prompt {
    /// Call after validating decoder readiness. The offer and the worker's
    /// answer are distinct. No response selects the serial fallback.
    pub fn new(
        window: Window,
        offered: u32,
        confirmed: Option<u32>,
        first: u32,
        tokens: u32,
        capacity: u32,
    ) -> Result<Self> {
        let cap = window.accept_worker(offered, confirmed)?;
        if first == 0
            || tokens == 0
            || tokens > capacity
            || capacity > 1_048_576
            || first
                .checked_add(tokens.div_ceil(window.rows) - 1)
                .is_none()
        {
            return Err("invalid prompt length or sequence range".into());
        }
        Ok(Self {
            credits: bounds::Credits::open(window.depth, cap > 16),
            rows: window.rows,
            tokens,
            first,
            failed: false,
        })
    }

    fn frame(&self, ordinal: u32) -> Option<Frame> {
        let position = ordinal * self.rows;
        (position < self.tokens).then(|| Frame {
            seq: self.first + ordinal,
            position,
            rows: self.rows.min(self.tokens - position),
        })
    }

    /// None means collect more replies or finish. Once a submission is
    /// issued, a write failure must abandon this stream.
    pub fn submit(&mut self) -> Result<Option<Frame>> {
        if self.failed {
            return Err("prompt stream failed".into());
        }
        let Some(frame) = self.frame(self.credits.sent) else {
            return Ok(None);
        };
        Ok(self.credits.submit(frame.rows == 16).then_some(frame))
    }

    /// Return a credit only after reading one complete reply including the
    /// payload. Any stale, duplicate or out-of-order reply poisons the stream.
    pub fn collect(&mut self, block: u32, header: &[u8; 16]) -> Result<Frame> {
        if !self.failed {
            let ordinal = self.credits.retired;
            if let Some(f) = self.frame(ordinal) {
                if f.header(block)? == *header && self.credits.collect(ordinal) {
                    return Ok(f);
                }
            }
        }
        self.failed = true;
        Err("prompt reply order or identity changed".into())
    }

    pub fn complete(&self) -> bool {
        !self.failed && self.frame(self.credits.retired).is_none()
    }
}

/// Sender for an acknowledged worker. One local batch at a time, with
/// multiple independent wire frames in flight. Caller supplies the existing
/// authenticated transport, its send queue and its cancellation deadline.
pub struct NanoCoordinator {
    prompt: Prompt,
    width: u32,
    block: u32,
    row_bytes: usize,
    return_bytes: usize,
}

impl NanoCoordinator {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        window: Window,
        offered: u32,
        confirmed: Option<u32>,
        setting: Option<&str>,
        first: u32,
        tokens: u32,
        capacity: u32,
        block: u32,
        normalized: bool,
    ) -> Result<Self> {
        let width = coordinator_rows(Family::Nano, window.rows, window.depth, setting)?;
        let prompt = Prompt::new(window, offered, confirmed, first, tokens, capacity)?;
        let d = Family::Nano.config();
        let row_bytes = d.width * d.streams * 4;
        let return_bytes = if normalized { d.width * 4 } else { row_bytes };
        Ok(Self {
            prompt,
            width,
            block,
            row_bytes,
            return_bytes,
        })
    }

    pub fn next_batch(&self) -> Result<Option<CoordinatorBatch>> {
        if self.prompt.failed {
            return Err("failed coordinator stream".into());
        }
        let Some(f) = self.prompt.frame(self.prompt.credits.retired) else {
            return Ok(None);
        };
        let rows = self.width.min(self.prompt.tokens - f.position);
        CoordinatorBatch::new(f.position, rows, self.width, self.prompt.rows).map(Some)
    }

    /// Call send only with a bounded, duplex sender. It must consume/copy
    /// the provided bytes before returning. Receive fills one entire reply
    /// before returning its header. Any error poisons the entire stream.
    pub fn exchange(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        mut send: impl FnMut([u8; 16], &[u8]) -> Result<()>,
        mut receive: impl FnMut(&mut [u8]) -> Result<[u8; 16]>,
    ) -> Result<()> {
        let result = (|| {
            let b = self.next_batch()?.ok_or("completed coordinator stream")?;
            if input.len() != b.rows() as usize * self.row_bytes
                || output.len() != b.rows() as usize * self.return_bytes
            {
                return Err("incorrect coordinator payload size".into());
            }
            let seq = self.prompt.first + self.prompt.credits.retired;
            let requests = b.split(seq, self.block, self.row_bytes)?;
            let replies = b.split(seq, self.block, self.return_bytes)?;
            let mut sent = 0;
            for (expected, range) in &replies {
                while sent < requests.len() {
                    let Some(frame) = self.prompt.submit()? else {
                        break;
                    };
                    let (header, span) = &requests[sent];
                    if frame.header(self.block)? != *header {
                        return Err("coordinator submit order changed".into());
                    }
                    send(*header, &input[span.clone()])?;
                    sent += 1;
                }
                let h = receive(&mut output[range.clone()])?;
                if h != *expected {
                    return Err("coordinator reply mismatch".into());
                }
                self.prompt.collect(self.block, &h)?;
            }
            Ok(())
        })();
        self.prompt.failed |= result.is_err();
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Family::{Flash, Nano};
    use Pipeline::{Auto, Default, Fixed};

    #[test]
    fn coordinator_width_is_local_and_explicit() {
        for family in [Nano, Flash] {
            for frame in [8, 16] {
                assert_eq!(coordinator_rows(family, frame, 1, None), Ok(frame));
                for depth in [1, 3, 4, 7, 8, 15, 16, 128, 129] {
                    for (value, n) in [("64", 64), ("128", 128), ("256", 256)] {
                        let got = coordinator_rows(family, frame, depth, Some(value));
                        assert_eq!(
                            got.ok(),
                            (family == Nano && frame == 16 && depth <= 128 && depth * 16 >= n)
                                .then_some(n)
                        );
                    }
                }
            }
        }
        for value in ["", "016", "16", "32", " 64", "064", "+128", "512"] {
            assert!(coordinator_rows(Nano, 16, 128, Some(value)).is_err());
        }
    }

    #[test]
    fn coordinator_covers_every_frame_and_prefix_once() {
        for start in [0, 65408, 65520, 1048320] {
            for rows in 1..=256 {
                let batch = CoordinatorBatch::new(start, rows, 256, 16).unwrap();
                let mut end = start;
                let spans = batch.split(5, 3, 3).unwrap();
                let back = batch.split(5, 3, 1).unwrap();
                assert_eq!(spans.len() as u32, rows.div_ceil(16));
                for (i, (pos, n)) in batch.frames().enumerate() {
                    assert_eq!(pos, end);
                    assert_eq!(
                        spans[i].0,
                        Frame {
                            seq: 5 + i as u32,
                            position: pos,
                            rows: n
                        }
                        .header(3)
                        .unwrap()
                    );
                    assert_eq!(spans[i].0, back[i].0);
                    assert_eq!(spans[i].1, back[i].1.start * 3..back[i].1.end * 3);
                    assert_eq!(
                        back[i].1,
                        (pos - start) as usize..(pos - start + n) as usize
                    );
                    end += n;
                }
                assert_eq!(end, start + rows);
                assert!(batch
                    .checkpoints()
                    .eq((start + 1..=end).filter(|x| x % 64 == 0 || *x == end)));
            }
        }
        let b = CoordinatorBatch::new(0, 256, 256, 16).unwrap();
        assert!(b.split(u32::MAX, 3, 1).is_err());
        assert!(b.split(0, 3, 1).is_err());
        assert!(b.split(1, 3, usize::MAX).is_err());
        assert!(CoordinatorBatch::new(1048570, 7, 64, 16).is_err());
        assert!(CoordinatorBatch::new(0, 65, 64, 16).is_err());
        assert!(CoordinatorBatch::new(0, 64, 64, 8).is_err());
    }

    #[test]
    fn coordinator_frames_are_credited_and_reassembled_in_order() -> Result<()> {
        use std::cell::RefCell;
        use std::collections::VecDeque;
        let window = negotiate(Nano, 16, Fixed(16), &[FULL], FULL, 2048, 16)?;
        let d = Nano.config();
        let stride = d.streams * d.width * 4;
        for (wide, normalized, confirmed) in [
            ("256", false, Some(128)),
            ("64", true, None),
            ("128", true, Some(128)),
        ] {
            let mut coordinator = NanoCoordinator::new(
                window,
                128,
                confirmed,
                Some(wide),
                1,
                273,
                4096,
                3,
                normalized,
            )?;
            let queue = RefCell::new(VecDeque::new());
            let returning = if normalized { d.width * 4 } else { stride };
            let mut high = 0;
            let mut seq = 1;
            while let Some(batch) = coordinator.next_batch()? {
                let mut request = vec![0; batch.rows() as usize * stride];
                for (row, data) in request.chunks_mut(stride).enumerate() {
                    data.fill(((batch.position() as usize + row) % 251) as u8);
                }
                let mut result = vec![0; batch.rows() as usize * returning];
                coordinator.exchange(
                    &request,
                    &mut result,
                    |h, data| {
                        let frame_rows = (273 - (seq - 1) * 16).min(16);
                        assert_eq!(
                            h,
                            Frame {
                                seq,
                                position: (seq - 1) * 16,
                                rows: frame_rows
                            }
                            .header(3)?
                        );
                        assert_eq!(data.len(), frame_rows as usize * stride);
                        let mut q = queue.borrow_mut();
                        if frame_rows < 16 {
                            assert!(q.is_empty());
                        }
                        q.push_back((
                            h,
                            data.chunks(stride)
                                .flat_map(|r| r[..returning].iter().copied())
                                .collect::<Vec<_>>(),
                        ));
                        high = high.max(q.len());
                        seq += 1;
                        Ok(())
                    },
                    |dst| {
                        let (h, data) = queue.borrow_mut().pop_front().unwrap();
                        dst.copy_from_slice(&data);
                        Ok(h)
                    },
                )?;
                for (x, y) in request.chunks(stride).zip(result.chunks(returning)) {
                    assert_eq!(y, &x[..returning]);
                }
            }
            assert_eq!(seq, 19);
            assert_eq!(
                high,
                if confirmed.is_some() {
                    wide.parse::<usize>().unwrap() / 16
                } else {
                    1
                }
            );
            assert!(queue.borrow().is_empty());
        }
        Ok(())
    }

    #[test]
    fn bad_response_or_incomplete_delivery_ends_the_coordinator_stream() -> Result<()> {
        let w = negotiate(Nano, 16, Fixed(16), &[FULL], FULL, 2048, 16)?;
        let open = || NanoCoordinator::new(w, 128, Some(128), Some("256"), 42, 1, 4096, 3, false);
        let x = vec![0; 3 * 3072 * 4];
        for mode in 0..4 {
            let mut c = open()?;
            let mut y = vec![0; x.len() - usize::from(mode == 3)];
            assert!(c
                .exchange(
                    &x,
                    &mut y,
                    |_, _| if mode == 0 {
                        Err("closed".into())
                    } else {
                        Ok(())
                    },
                    |_| if mode == 1 {
                        Err("incomplete".into())
                    } else {
                        Ok([0; 16])
                    }
                )
                .is_err());
            assert!(c.next_batch().is_err());
        }
        Ok(())
    }

    const FULL: Offer = Offer { v: 1, rows: 2048 };
    const MIB: u64 = 1 << 20;

    #[test]
    fn host_reserves_full_frames_and_copies_before_advertising() {
        // runtime/wan/prefill-capacity.mjs prefillOffer at 5f5854e.
        // (local cards, relays, available MiB, queue cap MiB, Nano, Flash)
        for (cards, relays, available, cap, n, f) in [
            (1, 0, 65536, 2048, 2048, 2048),
            (1, 0, 256, 2048, 72, 40),
            (1, 0, 65536, 64, 296, 160),
            (2, 1, 65536, 64, 176, 96),
            (3, 2, 2048, 2048, 256, 136),
            (9, 1, 2048, 2048, 144, 80),
        ] {
            for (family, rows) in [(Nano, n), (Flash, f)] {
                let got = offer(family, cards, relays, available * MIB, cap).unwrap();
                assert_eq!(got, Offer { v: 1, rows });
                assert_eq!(
                    serde_json::to_value(got).unwrap(),
                    serde_json::json!({"v":1,"rows":rows})
                );
            }
        }
        for invalid in [0, 4097, u32::MAX] {
            assert!(offer(Nano, 1, 0, u64::MAX, invalid).is_err());
        }
        assert!(offer(Nano, 0, 0, u64::MAX, 2048).is_err());
        assert_eq!(offer(Flash, 1, 0, 0, 2048).unwrap().rows, 0);
        assert_eq!(
            offer(Flash, u32::MAX, u32::MAX, u64::MAX, 4096)
                .unwrap()
                .rows,
            0
        );
        let first = (8 * 36864 + 16 + 4096) * 6 * 16;
        assert_eq!(offer(Nano, 1, 0, first - 1, 2048).unwrap().rows, 0);
        assert_eq!(offer(Nano, 1, 0, first, 2048).unwrap().rows, 8);
        let full = first + 8 * 3072 * 4 * 4 * 16;
        assert_eq!(
            offer_with_readouts(Nano, 1, 0, full - 1, 2048, 4)
                .unwrap()
                .rows,
            0
        );
        assert_eq!(
            offer_with_readouts(Nano, 1, 0, full, 2048, 4).unwrap().rows,
            8
        );
        assert!(offer_with_readouts(Nano, 1, 0, full, 2048, 5).is_err());
        assert!(offer_with_readouts(Flash, 1, 0, full, 2048, 1).is_err());
    }

    #[test]
    fn both_families_preserve_offer_minima_and_ready_handshake() {
        for family in [Nano, Flash] {
            for rows in [8, 16] {
                let choose = |request, peers: &[Offer], decoder, legacy| {
                    negotiate(family, rows, request, peers, FULL, decoder, legacy)
                };
                let extended = choose(Default, &[FULL], 2048, 16).unwrap();
                assert_eq!(extended.depth, 128);
                assert_eq!(extended.window_rows(), 128 * rows);
                assert_eq!(extended.verify_depth(), 16);
                assert!(extended.upgraded);
                assert!(extended.check_decoder(rows, 128, 128 * rows).is_ok());
                assert!(extended.check_decoder(24 - rows, 128, 2048).is_err());
                assert!(extended.check_decoder(rows, 129, 2048).is_err());
                assert!(extended.check_decoder(rows, 128, u32::MAX).is_err());
                assert_eq!(extended.check_decoder(rows, 128, 1024).is_ok(), rows == 8);
                assert_eq!(choose(Auto, &[FULL], 1024, 16).unwrap().depth, 1024 / rows);
                assert_eq!(choose(Fixed(12), &[FULL], 2048, 16).unwrap().depth, 12);
                let smaller = Offer { v: 1, rows: 344 };
                let w = choose(Fixed(128), &[smaller, FULL], 2048, 16).unwrap();
                assert_eq!(w.depth, 344 / rows);
                assert_eq!(w.max_depth, w.depth);
                assert!(w.check_offer(smaller).is_ok());
                assert!(extended.check_offer(smaller).is_err());
                assert!(w.check_offer(Offer::default()).is_err());
                assert_eq!(
                    negotiate(family, rows, Auto, &[FULL], smaller, 2048, 16).unwrap(),
                    w
                );
                let old = choose(Default, &[FULL], 0, 16).unwrap();
                assert_eq!(old.depth, 5);
                assert!(!old.upgraded);
                assert_eq!(old.verify_depth(), 5);
                assert!(old.check_decoder(rows, 5, 0).is_ok());
                assert_eq!(
                    choose(Auto, &[Offer::default(), FULL], 2048, 8)
                        .unwrap()
                        .depth,
                    8
                );
                assert_eq!(
                    choose(Auto, &[Offer { v: 2, rows: 7 }], 2048, 16)
                        .unwrap()
                        .depth,
                    16
                );
                assert!(choose(Fixed(17), &[Offer::default()], 2048, 16).is_err());
                for bad in [0, 1, 7, 2049, 2056, u32::MAX] {
                    assert!(choose(
                        Default,
                        &[Offer::default(), Offer { v: 1, rows: bad }],
                        2048,
                        16
                    )
                    .is_err());
                }
                assert_eq!(choose(Fixed(1), &[], 2048, 16).is_ok(), family == Nano);
                assert_eq!(
                    choose(Auto, &[Offer { v: 1, rows }], 2048, 16).is_ok(),
                    family == Nano
                );
            }
        }
    }

    #[test]
    fn bad_depths_cannot_upgrade_a_session() {
        assert_eq!(serde_json::from_str::<Pipeline>(r#""auto""#).unwrap(), Auto);
        assert_eq!(serde_json::from_str::<Pipeline>("128").unwrap(), Fixed(128));
        for bad in [
            r#""128""#,
            r#""AUTO""#,
            "null",
            "0",
            "-1",
            "1.1",
            "129",
            "4294967298",
            "true",
        ] {
            assert!(serde_json::from_str::<Pipeline>(bad).is_err());
        }
        assert_eq!("auto".parse::<Pipeline>().unwrap(), Auto);
        assert_eq!("128".parse::<Pipeline>().unwrap(), Fixed(128));
        for bad in ["", " 2", "+2", "02", "2.5", "0", "129"] {
            assert!(bad.parse::<Pipeline>().is_err());
        }
        for invalid in [0, 17, u32::MAX] {
            assert!(negotiate(Nano, 16, Auto, &[], FULL, 0, invalid).is_err());
            assert!(negotiate(Nano, invalid, Auto, &[], FULL, 2048, 16).is_err());
        }
        for depth in [0, 129, u32::MAX] {
            assert!(negotiate(Nano, 16, Fixed(depth), &[], FULL, 2048, 16).is_err());
            let forged = Window {
                rows: 16,
                depth,
                upgraded: true,
                max_depth: depth,
            };
            assert!(forged.check_offer(FULL).is_err());
            assert!(forged.check_decoder(16, depth, 2048).is_err());
            assert!(forged.accept_worker(1024, Some(1024)).is_err());
        }
    }

    #[test]
    fn every_native_stage_must_fit_two_groups_and_acknowledge_its_limit() {
        for (family, bytes) in [(Nano, 36864_u64), (Flash, 67584)] {
            let window =
                |depth| negotiate(family, 16, Fixed(depth), &[FULL], FULL, 2048, 16).unwrap();
            let ample = window(128);
            let cost = |width: u32| 256 * MIB + 28 * bytes * u64::from(width);
            for backend in ["hip", "cuda", "sycl", "intel"] {
                for width in [32, 64, 128, 256, 512, 1024] {
                    let join = |spare| {
                        ample
                            .join_rows(backend, false, false, bytes, spare, 4096)
                            .unwrap()
                    };
                    assert_eq!(join(cost(width)), width);
                    assert_eq!(join(cost(width) - 1), width / 2);
                }
            }
            for (depth, width) in [
                (2, 16),
                (4, 32),
                (12, 64),
                (16, 128),
                (64, 512),
                (128, 1024),
            ] {
                let w = window(depth);
                let cap = w
                    .join_rows("cuda", false, false, bytes, cost(1024), 1024)
                    .unwrap();
                assert_eq!(cap, width);
                assert_eq!(w.accept_worker(cap, None).unwrap(), 16);
                assert_eq!(w.accept_worker(cap, Some(16)).unwrap(), 16);
                assert_eq!(w.accept_worker(cap, Some(cap)).unwrap(), cap);
                assert!(w.accept_worker(cap, Some(cap * 2)).is_err());
                assert!(w.accept_worker(cap * 2, Some(cap)).is_err());
            }
            assert_eq!(ample.accept_worker(1024, Some(64)).unwrap(), 64);
            for cap in [0, 8, 17, 48, 4097, u32::MAX] {
                assert!(ample
                    .join_rows("cuda", false, false, bytes, cost(1024), cap)
                    .is_err());
                assert!(ample.accept_worker(1024, Some(cap)).is_err());
            }
            for (backend, split, border) in [
                ("cuda", true, false),
                ("hip", false, true),
                ("metal", false, false),
            ] {
                assert_eq!(
                    ample
                        .join_rows(backend, split, border, bytes, cost(1024), 1024)
                        .unwrap(),
                    16
                );
            }
            for bad in [0, u64::MAX] {
                assert_eq!(
                    ample
                        .join_rows("hip", false, false, bad, u64::MAX, 1024)
                        .unwrap(),
                    16
                );
            }
            let small = negotiate(family, 8, Auto, &[FULL], FULL, 2048, 16).unwrap();
            assert_eq!(
                small
                    .join_rows("cuda", false, false, bytes, cost(1024), 1024)
                    .unwrap(),
                8
            );
            assert!(small.accept_worker(32, Some(32)).is_err());
        }
    }

    #[test]
    fn groups_preserve_every_word_and_reject_discontinuities() {
        for frames in 1..=64 {
            let total = frames * 16;
            let start = 1048576 - total;
            for stride in [3072, 5632, 9216, 16896] {
                let mut cursor = 0;
                for offset in (0..total).step_by(16) {
                    let (lo, hi) = reply_span(total, offset, 16, stride).unwrap();
                    assert_eq!(lo, cursor);
                    cursor = hi;
                    assert_eq!(
                        can_append(start, offset, start + offset, 16, 1024, 1048576),
                        offset > 0
                    );
                }
                assert_eq!(cursor, total * stride);
                assert_eq!(reply_span(total, total, 16, stride), None);
            }
        }
        for tail in 1..16 {
            assert_eq!(reply_span(tail, 0, tail, 7), Some((0, tail * 7)));
            assert_eq!(reply_span(32, 0, tail, 7), None);
            // The last frame of a tile that a coordinator named can be short.
            let total = 32 + tail;
            assert_eq!(
                reply_span(total, 32, tail, 7),
                Some((32 * 7, total * 7))
            );
            assert_eq!(reply_span(total, 16, 16, 7), Some((16 * 7, 32 * 7)));
            assert!(!can_append(4, 16, 20, tail, 32, 4096));
        }
        assert!(!can_append(4, 16, 19, 16, 32, 4096));
        assert!(!can_append(4, 16, 21, 16, 32, 4096));
        assert!(!can_append(4, 16, 20, 16, 32, 35));
        assert!(!can_append(4, 16, 20, 16, 16, 4096));
        assert!(!can_append(u32::MAX - 15, 16, 0, 16, 32, 4096));
        assert!(!can_append(4, u32::MAX, 3, 16, u32::MAX, u32::MAX));
        assert_eq!(reply_span(32, u32::MAX, 16, 1), None);
        assert_eq!(reply_span(32, 8, 16, 1), None);
        assert_eq!(reply_span(32, 0, 16, u32::MAX), None);
    }

    #[test]
    fn sender_requires_ack_drains_before_tail_and_poison_on_reorder() {
        for family in [Nano, Flash] {
            let window = negotiate(family, 16, Fixed(4), &[FULL], FULL, 2048, 16).unwrap();
            for ack in [None, Some(16), Some(32)] {
                let mut prompt = Prompt::new(window, 32, ack, 51, 81, 4096).unwrap();
                let mut queue = std::collections::VecDeque::new();
                let mut responses = 0;
                while !prompt.complete() {
                    while let Some(f) = prompt.submit().unwrap() {
                        if f.rows < 16 {
                            assert!(queue.is_empty());
                        }
                        queue.push_back(f);
                        assert!(queue.len() <= if ack == Some(32) { 4 } else { 1 });
                    }
                    let f = queue.pop_front().unwrap();
                    assert_eq!(prompt.collect(3, &f.header(3).unwrap()).unwrap(), f);
                    responses += 1;
                }
                assert_eq!(responses, 6);
                assert!(prompt.submit().unwrap().is_none());
            }
            let mut p = Prompt::new(window, 32, Some(32), 1, 32, 4096).unwrap();
            let one = p.submit().unwrap().unwrap();
            let two = p.submit().unwrap().unwrap();
            assert!(p.collect(3, &two.header(3).unwrap()).is_err());
            assert!(p.collect(3, &one.header(3).unwrap()).is_err());
            assert!(p.submit().is_err());
            assert!(!p.complete());
            assert!(Prompt::new(window, 32, Some(32), u32::MAX, 32, 4096).is_err());
        }
    }
}
