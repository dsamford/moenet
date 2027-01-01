//! The local residual protocol uses little-endian MSG1/MSG2 and optional
//! EXS1 marks. Validate a whole frame before publishing it to the executor.
use super::{slots::Slots, Settings};
use crate::stage::remote_wire::control::{Control, Guard};
use moenet_reference::border::{Batch, Message, Receiver};
use moenet_reference::{Result, Window};
use std::sync::Arc;
use std::{io::Read, time::Instant};

const MSG1: u32 = 0x3147534d;
const MSG2: u32 = 0x3247534d;
const EXS1: u32 = 0x31535845;

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub(super) enum Action {
    Reset,
    Rewind,
    Append,
}

pub(super) struct Frame {
    pub header: [u8; 16],
    pub seq: u32,
    pub pos: u32,
    pub rows: u32,
    pub action: Action,
    pub join: bool,
    /// Inside a tile: the rows that still miss after this frame.
    pub tile: Option<u32>,
    /// The reply has no features.
    pub plain: bool,
    pub data: Vec<f32>,
    pub ready: Instant,
    pub received: Instant,
    pub incoming: Option<Message>,
}

/// One message for the executor. A control message gives the buffer back.
pub(super) enum Input {
    Frame(Frame),
    Control(Control, Vec<f32>),
}

impl Frame {
    pub fn batch(&self) -> Batch {
        Batch {
            request: 0,
            batch: self.seq,
            position: self.pos,
            rows: self.rows as usize,
        }
    }
}

pub(super) struct Reader<R> {
    pub slots: Option<Arc<Slots>>,
    pub border: Option<Receiver>,
    input: R,
    settings: Settings,
    state: Window,
    last: u32,
    previous: u32,
    prompt: u32,
    marked: bool,
    require_reset: bool,
    prefill: bool,
    guard: Option<Guard>,
}

fn header(input: &mut impl Read) -> Result<Option<[u8; 16]>> {
    let mut h = [0; 16];
    loop {
        match input.read(&mut h[..1]) {
            Ok(0) => return Ok(None),
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err("worker header read failed".into()),
        }
    }
    input
        .read_exact(&mut h[1..])
        .map_err(|_| "truncated frame header")?;
    Ok(Some(h))
}

fn fields(h: &[u8; 16]) -> [u32; 4] {
    std::array::from_fn(|i| u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap()))
}

fn decode(magic: u32, packed: u32) -> Result<(u32, u32)> {
    match magic {
        MSG1 => Ok((packed >> 16, packed & 65535)),
        MSG2 if packed >> 6 >= 65536 => Ok((packed >> 6, 1 + (packed & 63))),
        _ => Err("unknown or noncanonical frame".into()),
    }
}

impl<R: Read> Reader<R> {
    pub fn new(input: R, settings: Settings) -> Self {
        Self {
            input,
            slots: None,
            border: None,
            settings,
            state: Window::seek(0, settings.capacity, settings.rollback),
            last: 0,
            previous: 0,
            prompt: settings.prompt,
            marked: false,
            require_reset: true,
            prefill: false,
            guard: settings.offer.map(|o| Guard::new(o, settings.capacity)),
        }
    }

    fn mark(&mut self, kind: u32, n: u32, pad: u32) -> Result<()> {
        if !self.settings.marks || n > self.settings.capacity || pad != 0 {
            return Err("unnegotiated or invalid EXS1".into());
        }
        match (kind, self.marked) {
            (1, false) => {
                self.marked = true;
                self.prompt = n;
            }
            (2, true) => {
                self.marked = false;
                self.prompt = 0;
            }
            _ => return Err("unexpected stream boundary".into()),
        }
        self.require_reset = true;
        self.prefill = false;
        Ok(())
    }
    /// A state or tile message. True: the executor must see it.
    fn control(&mut self, seq: u32, c: Control) -> Result<bool> {
        let guard = self.guard.as_mut().ok_or("unnegotiated control message")?;
        if seq <= self.last {
            return Err("invalid control sequence".into());
        }
        self.last = seq;
        guard.control(c, (!self.require_reset).then_some(self.state.end))?;
        if let Control::Restore { pos, .. } = c {
            let s = self.settings;
            self.state = Window::seek(pos, s.capacity, s.rollback);
            self.prefill = false;
        }
        Ok(!matches!(c, Control::Tile { .. }))
    }
    pub fn next(&mut self, mut data: Vec<f32>) -> Result<Option<Input>> {
        let s = self.settings;
        loop {
            let Some(header) = header(&mut self.input)? else {
                return if self.marked || self.guard.as_ref().is_some_and(Guard::open) {
                    Err("unfinished stream or tile".into())
                } else {
                    Ok(None)
                };
            };
            let [magic, seq, block, packed] = fields(&header);
            if magic == EXS1 {
                self.mark(seq, block, packed)?;
                continue;
            }
            if let Some(c) = Control::parse(fields(&header)) {
                let (seq, c) = c?;
                if self.control(seq, c)? {
                    return Ok(Some(Input::Control(c, data)));
                }
                continue;
            }
            let magic = match s.remote {
                Some(c) => c.canonical_magic(magic)?,
                None => magic,
            };
            let (pos, rows) = decode(magic, packed)?;
            let received = Instant::now();
            if seq <= self.last
                || (self.slots.is_some() && self.last.checked_add(1) != Some(seq))
                || block != s.block
                || rows == 0
                || rows > s.tile
                || pos + rows > s.capacity
                || (self.require_reset && pos != 0)
            {
                return Err("invalid worker sequence, block or range".into());
            }
            let action = if pos == 0 {
                self.state = Window::seek(0, s.capacity, s.rollback);
                self.prefill = self.prompt > 0;
                self.require_reset = false;
                Action::Reset
            } else if pos != self.state.end {
                if (!s.cross_batch && pos <= self.previous) || !self.state.rewind(pos) {
                    return Err("gap or invalid rewind".into());
                }
                self.prefill = false;
                Action::Rewind
            } else {
                Action::Append
            };
            let tile = match &mut self.guard {
                Some(g) => g.frame(rows, action == Action::Reset, action == Action::Append)?,
                None => None,
            };
            if !self.state.append(pos, rows) {
                return Err("invalid frame progression".into());
            }
            // Once verification, a short tail or a rollback begins, even a
            // later full-width verification remains a single invocation.
            self.prefill &= rows == s.tile && pos + rows <= self.prompt;
            let join = tile.is_some() || self.prefill && s.tile == 16 && s.cap > 16;
            self.last = seq;
            self.previous = pos;
            let words = (rows * s.stride) as usize;
            let compressed = s.remote.filter(|c| c.packed());
            if let Some(c) = compressed {
                if self.slots.is_some() || self.border.is_some() {
                    return Err("incompatible packed frame".into());
                }
                data = c.read_packed(&mut self.input, rows)?;
                if data.len() != words {
                    return Err("invalid packed stream width".into());
                }
            }
            let raw = compressed.is_none();
            if raw {
                data.resize(words, 0.);
                // SAFETY: initialized binary32 storage, no padding or invalid bit
                // patterns. No frame is exposed after a partial read.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), 4 * words)
                };
                if let Some(slots) = &self.slots {
                    slots.take(seq, &header, bytes)?;
                } else {
                    self.input
                        .read_exact(bytes)
                        .map_err(|_| "truncated frame payload")?;
                }
                #[cfg(target_endian = "big")]
                for v in &mut data {
                    *v = f32::from_bits(v.to_bits().swap_bytes());
                }
            }
            if data
                .iter()
                .map(|v| v.to_bits() & 0x7fff_ffff)
                .max()
                .unwrap_or(0)
                >= 0x7f80_0000
            {
                return Err("nonfinite worker input".into());
            }
            let incoming = self
                .border
                .as_mut()
                .map(|r| {
                    r.read(
                        Batch {
                            request: 0,
                            batch: seq,
                            position: pos,
                            rows: rows as usize,
                        },
                        &mut self.input,
                    )
                })
                .transpose()?;
            return Ok(Some(Input::Frame(Frame {
                received,
                incoming,
                header,
                seq,
                pos,
                rows,
                action,
                join,
                tile: tile.map(|t| t.0),
                plain: tile.is_some_and(|t| t.1),
                data,
                ready: Instant::now(),
            })));
        }
    }
}
