//! Worker-local prompt telemetry matching the negotiated BATCH contract.
//! The caller supplies the complete prompt slice from a successful request,
//! including its short tail. Use from_worker to rebase native markers
//! in a resident Flash request. Never feed discarded or verified output
//! frames into a prompt report.
use super::phase::{Device, PhaseHistory, Point, Sample, Scope, MAX_US};
use crate::{admission, hierarchy::Cost, prefill, Family, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Window {
    pub rows: u8,
    pub depth: u8,
    /// Actual worker acknowledgement, in rows. Use the wire width for a
    /// worker processing one frame at a time.
    pub cap: u16,
    pub prompt_tokens: u32,
}

impl Window {
    /// Link the decoder's negotiated frame and depth to a worker's
    /// actual acknowledgement. The reported width cannot upgrade a session.
    pub fn from_ack(negotiated: prefill::Window, cap: u32, prompt_tokens: u32) -> Option<Self> {
        let cap = negotiated.accept_worker(cap, Some(cap)).ok()?;
        let window = Self {
            rows: negotiated.rows.try_into().ok()?,
            depth: negotiated.depth.try_into().ok()?,
            cap: cap.try_into().ok()?,
            prompt_tokens,
        };
        window.valid().then_some(window)
    }

    fn valid(self) -> bool {
        matches!(self.rows, 8 | 16)
            && (1..=prefill::MAX_DEPTH).contains(&u32::from(self.depth))
            && (1..=1_048_576).contains(&self.prompt_tokens)
            && (self.cap == u16::from(self.rows)
                || (self.rows == 16
                    && self.cap >= 32
                    && self.cap.is_power_of_two()
                    && self.cap <= 8 * u16::from(self.depth)))
    }
}

/// Original frame timings. Preserve these even when the optional markers fail.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub seq: u32,
    pub pos: u32,
    pub rows: u8,
    pub service_us: u32,
    pub gpu_us: Option<u32>,
}

/// One physical launch. The timings printed after the row count in BATCH
/// lines are worker service, backend decode, gathering and queue time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Execution {
    pub seq: u32,
    pub frames: u8,
    pub rows: u16,
    pub service_us: u32,
    pub decode_us: Option<u32>,
    pub wait_us: Option<u32>,
    pub queued_us: Option<u32>,
}

// The worker writes milliseconds with at most three decimal places. Parse
// them as integer microseconds so NaN, exponents and negative waits fail.
fn micros(field: &str) -> Option<u32> {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let (whole, fraction) = if let Some((whole, frac)) = field.split_once('.') {
        if frac.len() > 3 || !digits(frac) {
            return None;
        }
        (
            whole,
            frac.parse::<u32>().ok()? * 10u32.pow(3 - frac.len() as u32),
        )
    } else {
        (field, 0)
    };
    if !digits(whole) {
        return None;
    }
    let us = whole
        .parse::<u32>()
        .ok()?
        .checked_mul(1000)?
        .checked_add(fraction)?;
    (us < MAX_US).then_some(us)
}

fn integer(s: &str) -> Option<u32> {
    s.bytes()
        .all(|b| b.is_ascii_digit())
        .then_some(s.parse::<u32>().ok()?)
}

fn marker(line: &str) -> Option<Execution> {
    if line.len() > 256 {
        return None;
    }
    let mut fields = line.strip_prefix("MOENET_GPU_BATCH ")?.split(' ');
    let seq = integer(fields.next()?)?;
    let frames = u8::try_from(integer(fields.next()?)?).ok()?;
    let rows = u16::try_from(integer(fields.next()?)?).ok()?;
    let service_us = micros(fields.next()?)?;
    let decode = micros(fields.next()?)?;
    let wait = micros(fields.next()?)?;
    let queued = micros(fields.next()?)?;
    (fields.next().is_none() && frames > 0 && decode > 0 && decode <= service_us && wait <= queued)
        .then_some(Execution {
            seq,
            frames,
            rows,
            service_us,
            decode_us: Some(decode),
            wait_us: Some(wait),
            queued_us: Some(queued),
        })
}

pub struct Report<'a> {
    window: Window,
    frames: &'a [Frame],
    launches: Vec<Execution>,
}

impl<'a> Report<'a> {
    /// Bind raw SEGMENT timings to the coordinator's original frame
    /// observations. Both marker kinds use the same worker sequence base.
    /// Lines from a previous resident request may arrive after its release.
    pub fn from_worker(
        window: Window,
        frames: &'a mut [Frame],
        stderr: &str,
        base: u32,
    ) -> Result<Self> {
        if !window.valid()
            || frames.len() != window.prompt_tokens.div_ceil(u32::from(window.rows)) as usize
        {
            return Err("invalid prompt shape".into());
        }
        let mut gpu = Vec::with_capacity(frames.len());
        let mut groups = Vec::new();
        for line in stderr.lines() {
            let (kind, body) = line.split_once(' ').unwrap_or((line, ""));
            if !matches!(
                kind,
                "MOENET_GPU_BATCH" | "MOENET_GPU_SEGMENT" | "MOENET_GPU_JOIN"
            ) {
                continue;
            }
            let (seq, rest) = body.split_once(' ').ok_or("short timing marker")?;
            let seq = integer(seq).ok_or("invalid timing sequence")?;
            if seq == 0 || line.len() > 256 {
                return Err("invalid worker timing".into());
            }
            if seq <= base {
                continue;
            }
            let local = seq - base;
            if kind == "MOENET_GPU_BATCH" {
                if frames.get(gpu.len()).map(|f| f.seq) != Some(local)
                    || groups.len() >= frames.len()
                {
                    return Err("BATCH not ahead of matching SEGMENT".into());
                }
                let mut run = marker(line).ok_or("invalid BATCH marker")?;
                run.seq = local;
                groups.push(run);
            } else {
                let f = frames.get(gpu.len()).ok_or("extra prompt segment")?;
                let mut fields = rest.split(' ');
                if kind != "MOENET_GPU_SEGMENT"
                    || f.seq != local
                    || fields.next().and_then(integer) != Some(f.pos)
                    || fields.next().and_then(integer) != Some(u32::from(f.rows))
                {
                    return Err("invalid worker segment".into());
                }
                let us = fields
                    .next()
                    .and_then(micros)
                    .ok_or("invalid segment timing")?;
                if fields.next().is_some() || f.gpu_us.is_some_and(|v| v != us) {
                    return Err("mismatched worker timing".into());
                }
                gpu.push(us);
            }
        }
        if gpu.len() != frames.len() {
            return Err("incomplete prompt segments".into());
        }
        for (frame, us) in frames.iter_mut().zip(gpu) {
            frame.gpu_us = Some(us);
        }
        Self::partition(window, frames, groups.into_iter().map(Some))
    }

    /// Accept only a lossless partition of this worker's prompt. A missing
    /// marker cannot be recovered from amortized SEGMENT timings. If this
    /// fails, invalidate this worker's prompt sample alone.
    pub fn parse(window: Window, frames: &'a [Frame], stderr: &str) -> Result<Self> {
        let groups = stderr
            .lines()
            .filter(|line| {
                line.starts_with("MOENET_GPU_BATCH") || line.starts_with("MOENET_GPU_JOIN ")
            })
            .map(marker);
        Self::partition(window, frames, groups)
    }

    fn partition(
        window: Window,
        frames: &'a [Frame],
        mut markers: impl Iterator<Item = Option<Execution>>,
    ) -> Result<Self> {
        if !window.valid()
            || frames.len() != window.prompt_tokens.div_ceil(u32::from(window.rows)) as usize
            || frames[0].seq == 0
        {
            return Err("invalid prompt offer or frame count".into());
        }
        for (i, frame) in frames.iter().enumerate() {
            let pos = i as u32 * u32::from(window.rows);
            if frames[0].seq.checked_add(i as u32) != Some(frame.seq)
                || frame.pos != pos
                || u32::from(frame.rows) != (window.prompt_tokens - pos).min(u32::from(window.rows))
            {
                return Err("misaligned prompt frames".into());
            }
        }
        let mut launches = Vec::new();
        let mut at = 0;
        while let Some(frame) = frames.get(at) {
            let exec = if window.cap > 16 {
                let run = markers
                    .next()
                    .flatten()
                    .ok_or("missing or malformed BATCH timing")?;
                let end = at + usize::from(run.frames);
                if run.seq != frame.seq
                    || run.rows > window.cap
                    || end > frames.len()
                    || run.rows != u16::from(frame.rows) * u16::from(run.frames)
                    || (run.frames > 1
                        && !prefill::can_append(
                            frame.pos,
                            16 * u32::from(run.frames - 1),
                            frames[end - 1].pos,
                            u32::from(frames[end - 1].rows),
                            window.cap.into(),
                            window.prompt_tokens,
                        ))
                {
                    return Err(
                        "BATCH marker does not cover whole, contiguous prompt frames".into(),
                    );
                }
                run
            } else {
                if !(1..MAX_US).contains(&frame.service_us)
                    || frame.gpu_us.is_some_and(|us| !(1..MAX_US).contains(&us))
                {
                    return Err("missing or invalid singleton timing".into());
                }
                Execution {
                    seq: frame.seq,
                    frames: 1,
                    rows: frame.rows.into(),
                    service_us: frame.service_us.max(frame.gpu_us.unwrap_or(0)),
                    decode_us: frame.gpu_us,
                    wait_us: None,
                    queued_us: None,
                }
            };
            at += usize::from(exec.frames);
            launches.push(exec);
        }
        if markers.next().is_some() {
            return Err("unexpected prompt timing marker".into());
        }
        Ok(Self {
            window,
            frames,
            launches,
        })
    }

    pub fn executions(&self) -> &[Execution] {
        &self.launches
    }

    /// Only these frame samples enter per-frame GPU and pipe distributions.
    pub fn single_frames(&self) -> impl Iterator<Item = &Frame> {
        self.launches
            .iter()
            .filter(|e| e.frames == 1)
            .map(|e| &self.frames[(e.seq - self.frames[0].seq) as usize])
    }

    pub fn busy_percent(&self, elapsed_us: u64) -> Option<f64> {
        if elapsed_us == 0 || self.launches.len() != self.frames.len() {
            return None;
        }
        let service: u64 = self.frames.iter().map(|f| u64::from(f.service_us)).sum();
        (service <= elapsed_us).then_some(100. * service as f64 / elapsed_us as f64)
    }

    fn points(&self) -> BTreeMap<u16, Measurement> {
        let mut groups = BTreeMap::<_, Vec<_>>::new();
        for e in &self.launches {
            // Short tails remain visible in the report but do not price a full frame.
            if e.rows >= u16::from(self.window.rows) {
                groups.entry(e.rows).or_default().push(e);
            }
        }
        groups
            .into_iter()
            .map(|(width, group)| {
                let service = median(group.iter().map(|e| e.service_us).collect());
                // A BATCH service interval already includes the final blocks.
                // Its difference from decode is not JS dispatch overhead.
                let fixed = if group
                    .iter()
                    .all(|e| e.queued_us.is_none() && e.decode_us.is_some())
                {
                    median(
                        group
                            .iter()
                            .map(|e| e.service_us.saturating_sub(e.decode_us.unwrap()))
                            .collect(),
                    )
                } else {
                    0
                };
                let fixed = if fixed < service { fixed } else { 0 };
                (
                    width,
                    Measurement {
                        body: service - fixed,
                        fixed,
                        count: group.len() as u32,
                    },
                )
            })
            .collect()
    }
}

fn median(mut values: Vec<u32>) -> u32 {
    values.sort_unstable();
    let mid = values.len() / 2;
    (values[mid] + values[values.len() - 1 - mid]).div_ceil(2)
}

struct Measurement {
    body: u32,
    fixed: u32,
    count: u32,
}

/// Route in chain order. Mark a Flash border once on the upstream worker.
/// Both it and the downstream owner are excluded, including a middle
/// worker that receives one border and sends the next.
#[derive(Clone, Copy)]
pub struct Assignment<'a> {
    pub device: Device<'a>,
    pub layers: u8,
    pub cap: u16,
    /// Split owner or local helper.
    pub split: bool,
    pub border_after: bool,
}

pub struct Observation<'a> {
    /// None for a missing or malformed optional prompt timing table.
    pub prompt: Option<&'a Report<'a>>,
    pub generation: &'a [Point],
}

fn exposed(route: &[Assignment<'_>], i: usize) -> bool {
    route[i].split || route[i].border_after || (i > 0 && route[i - 1].border_after)
}

/// Price of one physical invocation at a particular width or, for the
/// aggregate, the corresponding amortized charge for one wire frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rate {
    pub layer_us: u32,
    pub fixed_us: u32,
    pub tail_us: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Cut {
    layers: u8,
    tail: bool,
    // Distinguish a single width from a mixed request at the same cut.
    width: u16,
}

#[derive(Default)]
struct Entry {
    prior: Option<(Cut, Rate)>,
    confirmed: Option<(Cut, Rate)>,
    plain: Option<u32>,
}

impl Entry {
    fn observe(&mut self, cut: Cut, rate: Rate, count: u32) {
        if count < 8 || rate.layer_us == 0 {
            return;
        }
        if let Some((old, p)) = self.prior.replace((cut, rate)) {
            if old == cut
                && admission::phase_agrees(
                    p.layer_us,
                    rate.layer_us,
                    p.fixed_us + p.tail_us,
                    rate.fixed_us + rate.tail_us,
                    cut.layers,
                )
            {
                let avg = Rate {
                    layer_us: (p.layer_us + rate.layer_us).div_ceil(2),
                    fixed_us: (p.fixed_us + rate.fixed_us).div_ceil(2),
                    tail_us: (p.tail_us + rate.tail_us).div_ceil(2),
                };
                self.confirmed = Some((cut, avg));
                if !cut.tail {
                    self.plain = Some(avg.layer_us);
                }
            }
        }
    }
}

#[derive(Default)]
struct Card {
    cap: u16,
    // 0 is the amortized price. Other keys are actual execution widths.
    by_width: BTreeMap<u16, Entry>,
}

/// One connection, model, checkpoint, context bucket and roster. Allocate
/// a fresh tracker on reconnect. The supported policy is ready-v1, no wait.
/// Changing depth invalidates the prompt curve and preserves verification.
pub struct History<'a> {
    generation: PhaseHistory<'a>,
    cards: Vec<Card>,
    depth: u8,
}

impl<'a> History<'a> {
    pub fn new(scope: Scope<'a>, devices: &[Device<'a>]) -> Option<Self> {
        Some(Self {
            generation: PhaseHistory::new(scope, devices)?,
            cards: devices.iter().map(|_| Card::default()).collect(),
            depth: 0,
        })
    }

    /// Submit one completed, successful request. All physical and logical
    /// identities must match before updating either phase.
    pub fn record(
        &mut self,
        scope: Scope<'_>,
        sequence: u64,
        depth: u8,
        head: bool,
        route: &[Assignment<'_>],
        reports: &[Observation<'_>],
    ) -> bool {
        if route.len() != reports.len()
            || route.len() != self.cards.len()
            || scope.model == Family::Flash && depth < 2
        {
            return false;
        }
        let mut common = None;
        let mut samples = Vec::new();
        for (i, (&a, r)) in route.iter().zip(reports).enumerate() {
            let blocked = exposed(route, i);
            let window = Window {
                rows: scope.rows,
                depth,
                cap: a.cap,
                prompt_tokens: 1,
            };
            if !window.valid()
                || blocked && a.cap > 16
                || a.border_after && (scope.model != Family::Flash || i + 1 == route.len())
            {
                return false;
            }
            if let Some(p) = r.prompt {
                let key = (p.frames[0].seq, p.window.prompt_tokens);
                if common.replace(key).is_some_and(|prev| prev != key)
                    || p.window
                        != (Window {
                            prompt_tokens: key.1,
                            ..window
                        })
                {
                    return false;
                }
            }
            samples.push(Sample {
                device: a.device,
                layers: a.layers,
                exposed: blocked,
                prompt: None,
                generation: r.generation,
            });
        }
        if !self.generation.record(scope, sequence, head, &samples) {
            return false;
        }
        if self.depth != depth {
            self.cards.fill_with(Card::default);
            self.depth = depth;
        }
        let points: Vec<_> = reports
            .iter()
            .enumerate()
            .map(|(i, r)| {
                if exposed(route, i) {
                    return BTreeMap::new();
                }
                if self.cards[i].cap != route[i].cap {
                    self.cards[i] = Card {
                        cap: route[i].cap,
                        ..Card::default()
                    };
                }
                r.prompt.map(Report::points).unwrap_or_default()
            })
            .collect();
        for (i, widths) in points.iter().enumerate() {
            let a = route[i];
            let tail = head && i + 1 == route.len();
            let mut cut = Cut {
                layers: a.layers,
                tail,
                width: 0,
            };
            let mut sums = [0u64; 3];
            let (mut launches, mut frames) = (0u32, 0u32);
            for (&width, p) in widths {
                // Estimate terminal work before amortization. A 48-row
                // launch can only use a control that also executed 48 rows.
                let layers = u32::from(a.layers);
                let bucket = self.cards[i].by_width.entry(width).or_default();
                let tail_us = if tail {
                    let control = bucket.plain.or_else(|| {
                        let controls = (0..i)
                            .filter_map(|k| {
                                let b = route[k];
                                (a.device.id.0 != route[0].device.id.0
                                    && b.device.id.0 == a.device.id.0
                                    && b.device.worker == a.device.worker
                                    && !a.device.worker.arch.is_empty()
                                    && b.device.binary_digest == a.device.binary_digest
                                    && b.device.driver == a.device.driver)
                                    .then_some(())?;
                                let body = points[k].get(&width)?.body;
                                Some((body + u32::from(b.layers) / 2) / u32::from(b.layers))
                            })
                            .collect::<Vec<_>>();
                        (!controls.is_empty()).then(|| median(controls))
                    });
                    let Some(control) = control else {
                        // Do not transfer a terminal charge from a different
                        // width, or average a partially calibrated mix.
                        launches = 0;
                        break;
                    };
                    p.body.saturating_sub(control.saturating_mul(layers))
                } else {
                    0
                };
                let rate = Rate {
                    layer_us: (p.body - tail_us + layers / 2) / layers,
                    fixed_us: p.fixed,
                    tail_us,
                };
                if rate.layer_us == 0 {
                    launches = 0;
                    break;
                }
                cut.width = width;
                bucket.observe(cut, rate, p.count);
                launches += p.count;
                frames += p.count * u32::from(width / u16::from(scope.rows));
                for (sum, n) in sums
                    .iter_mut()
                    .zip([rate.layer_us, rate.fixed_us, rate.tail_us])
                {
                    *sum += u64::from(n) * u64::from(p.count);
                }
            }
            if launches >= 8 {
                let [layer_us, fixed_us, tail_us] =
                    sums.map(|n| ((n + u64::from(frames) / 2) / u64::from(frames)) as u32);
                if widths.len() > 1 {
                    cut.width = 0;
                }
                self.cards[i].by_width.entry(0).or_default().observe(
                    cut,
                    Rate {
                        layer_us,
                        fixed_us,
                        tail_us,
                    },
                    launches,
                );
            }
        }
        true
    }

    /// Return only measurements for the exact active roster. A clean
    /// worker next to a blocked stage can still supply its own price.
    pub fn rates(
        &self,
        scope: Scope<'_>,
        depth: u8,
        head: bool,
        route: &[Assignment<'_>],
        width: Option<u16>,
    ) -> Option<Vec<Option<Rate>>> {
        let devices: Vec<_> = route.iter().map(|a| a.device).collect();
        if self.depth != depth || !self.generation.matches(scope, &devices) || width == Some(0) {
            return None;
        }
        Some(
            route
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    if exposed(route, i) || self.cards[i].cap != a.cap {
                        return None;
                    }
                    let (cut, rate) = self.cards[i].by_width.get(&width.unwrap_or(0))?.confirmed?;
                    (cut.tail == (head && i + 1 == route.len())).then_some(rate)
                })
                .collect(),
        )
    }

    pub fn costs(
        &self,
        scope: Scope<'_>,
        depth: u8,
        head: bool,
        route: &[Assignment<'_>],
    ) -> Option<Vec<Cost>> {
        let prices = self.rates(scope, depth, head, route, None)?;
        let devices: Vec<_> = route.iter().map(|a| a.device).collect();
        let layers: Vec<_> = route.iter().map(|a| a.layers).collect();
        let mut prompt = Vec::new();
        for (&n, p) in layers.iter().zip(prices) {
            if n == 0 {
                return None;
            }
            let r = p?;
            prompt.push(
                (f64::from(r.layer_us) * f64::from(n) + f64::from(r.tail_us + r.fixed_us)) / 1000.,
            );
        }
        self.generation
            .costs_with_prompt(scope, &devices, &layers, head, Some(&prompt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        binding::{Backend, Worker},
        placement::Kernel,
        roster::phase::{Binding, Draft},
    };

    fn frames(count: u32) -> Vec<Frame> {
        (0..count)
            .map(|i| Frame {
                seq: 51 + i,
                pos: i * 16,
                rows: 16,
                service_us: 999_000,
                gpu_us: Some(1_000),
            })
            .collect()
    }

    fn window(tokens: u32) -> Window {
        Window {
            rows: 16,
            depth: 128,
            cap: 1024,
            prompt_tokens: tokens,
        }
    }

    fn markers(groups: &[u32], layers: u32, tail: u32) -> String {
        let mut seq = 51;
        let mut lines = String::new();
        for &frames in groups {
            let ms = (1 + frames) * layers;
            lines += &format!(
                "MOENET_GPU_BATCH {seq} {frames} {} {} {ms} 0.25 9000.001\r\n",
                frames * 16,
                ms + tail
            );
            seq += frames;
        }
        lines
    }

    #[test]
    fn flash_rebases_both_markers_and_ignores_prior_request() {
        let negotiated = prefill::Window {
            rows: 16,
            depth: 128,
            max_depth: 128,
            upgraded: true,
        };
        let w = Window::from_ack(negotiated, 1024, 32).unwrap();
        assert!(Window::from_ack(negotiated, 2048, 32).is_none());
        let log="MOENET_GPU_JOIN_ROWS 1024\nMOENET_GPU_BATCH 99 1 16 1 1 0 0\nMOENET_GPU_SEGMENT 99 0 16 1\nMOENET_GPU_BATCH 151 2 32 2.4 2.1 0 0\nMOENET_GPU_SEGMENT 151 0 16 1.2\nMOENET_GPU_SEGMENT 152 16 16 1.2\n";
        let mut f = frames(2);
        f.iter_mut().for_each(|frame| frame.gpu_us = None);
        let report = Report::from_worker(w, &mut f, log, 100).unwrap();
        assert_eq!(report.executions()[0].seq, 51);
        assert_eq!(report.executions()[0].service_us, 2400);
        assert_eq!(f[1].gpu_us, Some(1200));
        assert!(Report::from_worker(w, &mut f, log, 99).is_err());
        assert!(Report::from_worker(w, &mut f, &format!("{log}MOENET_GPU_BATCH"), 100).is_err());
        for malformed in [
            log.replace("152 16", "152 0"),
            log.replace("151 2", "152 2"),
            log.replace("1.2\n", "1.3\n"),
        ] {
            assert!(Report::from_worker(w, &mut f, &malformed, 100).is_err());
        }
    }

    #[test]
    fn parse_once_ignore_amortized_gpu_and_queued_service() {
        let mut f = frames(67);
        f.last_mut().unwrap().rows = 5;
        let input = markers(&[64, 1, 1], 2, 1)
            + "MOENET_GPU_SEGMENT 116 1040 16 1.0\nMOENET_GPU_BATCH 117 1 5 5 3 0 0\n";
        let r = Report::parse(window(1061), &f, &input).unwrap();
        assert_eq!(
            r.single_frames().map(|v| v.seq).collect::<Vec<_>>(),
            [115, 116, 117]
        );
        assert_eq!(r.busy_percent(90_000_000), None);
        assert_eq!(r.executions().len(), 4);
        assert_eq!(
            r.executions()[0],
            Execution {
                seq: 51,
                frames: 64,
                rows: 1024,
                service_us: 131_000,
                decode_us: Some(130_000),
                wait_us: Some(250),
                queued_us: Some(9_000_001)
            }
        );
        let points = r.points();
        assert_eq!(points.len(), 2);
        assert_eq!(points[&1024].count, 1);
        assert_eq!(points[&16].count, 2);
        assert_eq!(points[&16].body, 5000);
        assert_eq!(points[&16].fixed, 0);
    }

    #[test]
    fn malformed_or_partial_executions_do_not_train() {
        let mut f = frames(2);
        for s in [
            "",
            "51 2 32 1 -1 0 0",
            "51 2 32 1 0 0 0",
            "51 2 32 1 1 1 0",
            "51 2 32 inf 1 0 0",
            "51 2 32 1 2 0 0",
            "51 2 31 1 1 0 0",
            "51 2 32 1 1 0 0 extra",
            "51 2 32 1 1 0 0\nMOENET_GPU_BATCH 51 2 32 1 1 0 0",
            "51 1 16 1 1 0 0",
            "52 2 32 1 1 0 0",
            "51 3 48 1 1 0 0",
            "51 1 16 1 1 0 0\nMOENET_GPU_BATCH 51 1 16 1 1 0 0",
            "51 2 32 600000 1 0 0",
            "51 2 32 1 1 0.00001 1",
        ] {
            assert!(
                Report::parse(window(32), &f, &format!("MOENET_GPU_BATCH {s}")).is_err(),
                "{s}"
            );
        }
        assert!(Report::parse(
            Window {
                depth: 16,
                ..window(32)
            },
            &f,
            &markers(&[2], 2, 0)
        )
        .is_err());
        f[1].pos += 1;
        assert!(Report::parse(window(32), &f, &markers(&[2], 2, 0)).is_err());
        f[1].pos -= 1;
        f[1].rows = 12;
        assert!(Report::parse(window(28), &f, "MOENET_GPU_BATCH 51 2 28 2 2 0 0").is_err());
        f[0].seq = u32::MAX;
        f[1].seq = 0;
        assert!(Report::parse(window(28), &f, "").is_err());
    }

    #[test]
    fn legacy_singletons_keep_paired_dispatch_and_only_nonoverlapping_busy_time() {
        let f = [
            Frame {
                seq: 10,
                pos: 0,
                rows: 8,
                service_us: 1200,
                gpu_us: Some(900),
            },
            Frame {
                seq: 11,
                pos: 8,
                rows: 8,
                service_us: 1000,
                gpu_us: Some(1100),
            },
        ];
        let r = Report::parse(
            Window {
                rows: 8,
                cap: 8,
                depth: 5,
                prompt_tokens: 16,
            },
            &f,
            "",
        )
        .unwrap();
        assert_eq!(r.busy_percent(4400), Some(50.));
        assert_eq!(r.busy_percent(2000), None);
        let p = r.points();
        assert_eq!((p[&8].body, p[&8].fixed), (1000, 150));
    }

    fn rig(
        model: Family,
        n: usize,
    ) -> (Scope<'static>, Vec<Assignment<'static>>, History<'static>) {
        let nano = model == Family::Nano;
        let scope = Scope {
            model,
            profile: if nano { "mxfp4" } else { "flash-mxfp4" },
            rows: 16,
            verify_rows: 4,
            digest: [1; 32],
            draft: nano.then(|| Draft::new("adaptive", None, 4096)),
        };
        let devices: Vec<_> = (0..n)
            .map(|i| Device {
                id: (u32::from(i > 0), i as u32),
                binding: Binding::Remote([i as u8; 32]),
                worker: Worker {
                    backend: Backend::Hip,
                    arch: "gfx1201",
                    path: Kernel::Matrix,
                    int8: true,
                    expert_pool_v1: true,
                    nano_split_v1: true,
                    flash_ipc: true,
                },
                binary_digest: [2; 32],
                driver: "fixture",
            })
            .collect();
        let history = History::new(scope, &devices).unwrap();
        let route = devices
            .into_iter()
            .enumerate()
            .map(|(i, device)| Assignment {
                device,
                layers: if i == 0 {
                    (model.routed().len() - (n - 1) * 8) as u8
                } else {
                    8
                },
                cap: 1024,
                split: false,
                border_after: false,
            })
            .collect();
        (scope, route, history)
    }

    #[test]
    fn both_models_count_launches_match_terminal_widths_and_keep_generation() {
        const MIX: [u32; 8] = [2, 3, 2, 2, 3, 2, 3, 1];
        let f = frames(18);
        for model in [Family::Nano, Family::Flash] {
            let (scope, mut route, mut h) = rig(model, 4);
            let make = |cap, depth| {
                let w = Window {
                    cap,
                    depth,
                    ..window(288)
                };
                let local = Report::parse(w, &f, &markers(&[1; 18], 4, 0)).unwrap();
                let other = Report::parse(w, &f, &markers(&MIX, 8, 0)).unwrap();
                let tail = Report::parse(w, &f, &markers(&MIX, 8, 9)).unwrap();
                [local, other, tail]
            };
            let gen = [Point {
                rows: 4,
                batches: 8,
                service_us: 8000,
            }];
            let tail = [Point {
                rows: 4,
                batches: 8,
                service_us: 10000,
            }];
            let reports = make(1024, 128);
            let observations = [
                Observation {
                    prompt: Some(&reports[0]),
                    generation: &gen,
                },
                Observation {
                    prompt: Some(&reports[1]),
                    generation: &gen,
                },
                Observation {
                    prompt: Some(&reports[1]),
                    generation: &gen,
                },
                Observation {
                    prompt: Some(&reports[2]),
                    generation: &tail,
                },
            ];
            assert!(h.record(scope, 1, 128, true, &route, &observations));
            assert!(!h.record(scope, 1, 128, true, &route, &observations));
            assert!(h.costs(scope, 128, true, &route).is_none());
            assert!(h.record(scope, 2, 128, true, &route, &observations));
            let prices = h.rates(scope, 128, true, &route, None).unwrap();
            assert_eq!(
                prices[1],
                Some(Rate {
                    layer_us: 1444,
                    fixed_us: 0,
                    tail_us: 0
                })
            );
            // 8 launches at 9ms of terminal work across 18 frames.
            assert_eq!(prices[3].unwrap().tail_us, 4000);
            assert_eq!(h.costs(scope, 128, true, &route).unwrap()[3].decode_ms, 10.);
            // Only four 32-row executions. Eight duplicated frame lines
            // cannot independently confirm a rate for physical width 32.
            assert!(h.rates(scope, 128, true, &route, Some(32)).unwrap()[1].is_none());
            let short = make(128, 16);
            let no_gen: Vec<_> = [0, 1, 1, 2]
                .map(|i| Observation {
                    prompt: Some(&short[i]),
                    generation: &[],
                })
                .into();
            route.iter_mut().for_each(|a| a.cap = 128);
            assert!(h.record(scope, 3, 16, true, &route, &no_gen));
            assert!(h.costs(scope, 16, true, &route).is_none());
            assert!(h.record(scope, 4, 16, true, &route, &no_gen));
            assert_eq!(h.costs(scope, 16, true, &route).unwrap()[3].decode_ms, 10.);
            assert!(h.costs(scope, 128, true, &route).is_none());
        }
    }

    #[test]
    fn both_flash_border_endpoints_blocked_without_poisoning_clean_history() {
        let f = frames(16);
        let (scope, mut route, mut h) = rig(Family::Flash, 4);
        let joined = Report::parse(window(256), &f, &markers(&[2; 8], 8, 0)).unwrap();
        let single = Report::parse(
            Window {
                cap: 16,
                ..window(256)
            },
            &f,
            "",
        )
        .unwrap();
        let ordinary = route
            .iter()
            .map(|_| Observation {
                prompt: Some(&joined),
                generation: &[],
            })
            .collect::<Vec<_>>();
        for n in 1..=2 {
            assert!(h.record(scope, n, 128, false, &route, &ordinary));
        }
        let clean = h.rates(scope, 128, false, &route, None).unwrap();
        assert!(clean.iter().all(Option::is_some));
        let normal = route.clone();
        route[1].border_after = true;
        route[2].border_after = true;
        assert!(!h.record(scope, 3, 128, false, &route, &ordinary));
        for a in &mut route[1..] {
            a.cap = 16;
        }
        let blocked = route
            .iter()
            .enumerate()
            .map(|(i, _)| Observation {
                prompt: Some(if i == 0 { &joined } else { &single }),
                generation: &[],
            })
            .collect::<Vec<_>>();
        for n in 3..=4 {
            assert!(h.record(scope, n, 128, false, &route, &blocked));
        }
        assert_eq!(
            h.rates(scope, 128, false, &route, None).unwrap(),
            [clean[0], None, None, None]
        );
        assert_eq!(h.rates(scope, 128, false, &normal, None).unwrap(), clean);
        route[1].device.binary_digest = [0; 32];
        assert!(!h.record(scope, 5, 128, false, &route, &blocked));
        assert!(h.rates(scope, 128, false, &route, None).is_none());
    }
}
