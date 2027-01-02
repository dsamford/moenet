//! Local target path for the Nano coordinator. Head and tail operate on
//! the whole prompt tile. The middle sees the original 16-row frames,
//! including when all three regions reside in a single device arena.
use super::*;
use moenet_reference::prefill::{coordinator_rows, CoordinatorBatch, MAX_DEPTH};
use std::ops::Range;

/// Only homogeneous, local Nano requests can change the rows seen by
/// every layer. The coordinator and wire protocols have separate limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Local {
    Frame,
    Hip,
    Cuda,
    Intel,
}

impl Local {
    pub(super) fn policy(
        family: Family,
        standalone: bool,
        stages: &[Stage],
        draft: Option<&str>,
    ) -> Self {
        if !standalone || family != Family::Nano || stages.is_empty() {
            return Self::Frame;
        }
        let backend = stages[0].device.backend.as_str();
        if draft.is_some_and(|b| b != backend)
            || !stages
                .iter()
                .flat_map(Stage::cards)
                .all(|c| c.backend == backend)
        {
            return Self::Frame;
        }
        match backend {
            "cuda" => Self::Cuda,
            "hip" => Self::Hip,
            "intel" => Self::Intel,
            _ => Self::Frame,
        }
    }

    pub(super) fn ceiling(self, tokens: usize) -> usize {
        match self {
            Self::Cuda => exchange_bounds::cuda_prompt_cap(tokens),
            Self::Hip | Self::Intel => 256,
            Self::Frame => 16,
        }
    }
}

/// The caller checks the last candidate so its error reaches the user.
pub(super) fn choose(ceiling: usize, mut fits: impl FnMut(usize) -> bool) -> usize {
    [512, 256, 128, 64]
        .into_iter()
        .find(|&rows| rows <= ceiling && fits(rows))
        .unwrap_or(16)
}

#[derive(Clone, Copy)]
pub(super) struct Prompt {
    pub(super) frame: u32,
    pub(super) depth: u32,
    pub(super) width: u32,
}

impl Prompt {
    pub(super) fn new(
        f: Family,
        tile: usize,
        pipeline: Option<u32>,
        setting: Option<&str>,
    ) -> Result<Self> {
        let frame = u32::try_from(tile).map_err(|_| "generation tile overflow")?;
        let depth = pipeline.unwrap_or(1);
        if !(1..=MAX_DEPTH).contains(&depth) {
            return Err("invalid coordinator pipeline depth".into());
        }
        let width = if setting.is_some() {
            if pipeline.is_none() {
                return Err("MOENET_COORDINATOR_ROWS requires an explicit pipeline".into());
            }
            coordinator_rows(f, frame, depth, setting)?
        } else {
            // Existing local target plans can also have non-wire tiles.
            frame
        };
        Ok(Self {
            frame,
            depth,
            width,
        })
    }

    /// Tiles go out in frames, which need their own alignment.
    pub(super) fn framed(&self) -> bool {
        self.width != self.frame
    }
    pub(super) fn batch(&self, pos: usize, rows: usize) -> Result<Option<CoordinatorBatch>> {
        if !self.framed() {
            return Ok(None);
        }
        let pos = u32::try_from(pos).map_err(|_| "position overflow")?;
        let rows = u32::try_from(rows).map_err(|_| "prompt length overflow")?;
        Ok(Some(CoordinatorBatch::new(
            pos, rows, self.width, self.frame,
        )?))
    }
}

// The fork audits absolute prefix lengths. A short final prompt still gets
// its own checkpoint, and the next-token decision never advances a cursor.
pub(super) fn checkpoints(
    batch: Option<&CoordinatorBatch>,
    pos: usize,
    rows: usize,
    total: usize,
) -> Vec<usize> {
    let wanted = |at: &usize| at.is_multiple_of(64) || *at == total;
    match batch {
        Some(b) => b
            .checkpoints()
            .map(|at| at as usize)
            .filter(wanted)
            .collect(),
        None => (pos + 1..=pos + rows).filter(wanted).collect(),
    }
}

/// Last tile end of an overlapped prefill that leaves at least `window` rows
/// for a drafter.
pub(super) fn overlap_end(bounds: &[usize], total: usize, window: usize) -> Option<usize> {
    let most = total.saturating_sub(window);
    bounds.iter().copied().rfind(|&n| n <= most)
}

// Return local layer indices, absolute positions and row counts. A stage
// may start or end anywhere, even partway through the first or last blocks.
pub(super) fn schedule(
    span: Range<usize>,
    batch: &CoordinatorBatch,
    mut run: impl FnMut(Range<usize>, u32, u32) -> Result<()>,
) -> Result<()> {
    let head = Family::Nano.routed()[0].clamp(span.start, span.end) - span.start;
    let tail = (Family::Nano.blocks() - 2).clamp(span.start, span.end) - span.start;
    if head > 0 {
        run(0..head, batch.position(), batch.rows())?;
    }
    if head < tail {
        for (at, n) in batch.frames() {
            run(head..tail, at, n)?;
        }
    }
    if tail < span.len() {
        run(tail..span.len(), batch.position(), batch.rows())?;
    }
    Ok(())
}

struct Tile<'a> {
    batch: &'a CoordinatorBatch,
    stride: usize,
}

impl Tile<'_> {
    fn fits(&self, s: Scratch) -> bool {
        let rows = u64::from(self.batch.rows());
        // s.x, s.ids and s.latent are the next allocations in the arena.
        // The peer check consumes one full u32 status per row, not a mask.
        u64::from(s.residual) + rows * self.stride as u64 <= u64::from(s.x)
            && u64::from(s.logits) + rows <= u64::from(s.ids)
            && u64::from(s.hidden) + VOCAB as u64 <= u64::from(s.latent)
    }

    fn run(&self, stage: &mut Segment, d: &Config) -> Result<()> {
        if stage.twin.is_some() {
            return Err("half_width stages do not support joined prefill yet".into());
        }
        if !stage.remote.is_empty() {
            return super::remote::run(
                stage,
                self.batch.position() as usize,
                self.batch.rows() as usize,
                Some(self.batch),
            );
        }
        let span = stage.layers[0].block.id..stage.layers.last().unwrap().block.id + 1;
        let base = stage.ctx.s.residual;
        // Only the residual is sliced. Every other scratch allocation is
        // reused from its start, and each layer retains its own full history.
        let result = schedule(span, self.batch, |range, at, rows| {
            stage.ctx.s.residual = base + (at - self.batch.position()) * self.stride as u32;
            let layers = &stage.layers[range];
            for (i, layer) in layers.iter().enumerate() {
                lifetime::boundary()?;
                stage.ctx.block(
                    layer,
                    layers.get(i + 1),
                    d,
                    at,
                    rows,
                    &mut stage.helpers,
                    None,
                )?;
            }
            Ok(())
        });
        stage.ctx.s.residual = base;
        result
    }

    fn relay(&self, src: &mut Segment, dst: &mut Segment) -> Result<()> {
        let (from, src_offset) = src.residual();
        let (to, dst_offset) = dst.residual();
        for (at, rows) in self.batch.frames() {
            lifetime::boundary()?;
            let offset = (at - self.batch.position()) as usize * self.stride * 4;
            let bytes = rows as usize * self.stride * 4;
            let input = (from, src_offset + offset);
            let output = (to, dst_offset + offset);
            match dst.incoming {
                split::Transfer::Peer => {
                    if !dst
                        .ctx
                        .gpu
                        .try_peer_copy(output, &mut src.ctx.gpu, input, bytes)?
                    {
                        return Err("admitted coordinator peer link disappeared".into());
                    }
                }
                split::Transfer::Staged => {
                    let frame = src.ctx.read_floats((input.1 / 4) as u32, bytes / 4)?;
                    dst.ctx.gpu.write(output.0, output.1, raw(&frame))?;
                }
                split::Transfer::Auto => return Err("coordinator link was not admitted".into()),
            }
            dst.relay_bytes += bytes as u64;
        }
        if dst.incoming == split::Transfer::Peer {
            src.submit_check(self.batch.rows() as usize, self.stride)?;
        }
        Ok(())
    }
}

pub(super) fn wide(
    stages: &mut [Segment],
    input: &[f32],
    batch: &CoordinatorBatch,
) -> Result<Vec<f32>> {
    let d = Family::Nano.config();
    let stride = d.width * d.streams;
    let rows = batch.rows() as usize;
    let tile = Tile { batch, stride };
    if rows == 0
        || input.len() != rows * stride
        || !all_finite(input)
        || stages.iter().any(|stage| {
            stage.family != Family::Nano
                || stage.borders.active()
                || !tile.fits(stage.ctx.s)
                || rows > stage.max_rows
                || batch.position() != stage.window.end
                || rows > (stage.window.capacity - stage.window.end) as usize
        })
    {
        return Err("invalid coordinator input or window".into());
    }
    let (mut src, tail) = stages
        .split_first_mut()
        .ok_or("missing coordinator stage")?;
    let (arena, offset) = src.residual();
    src.ctx.gpu.write(arena, offset, raw(input))?;
    tile.run(src, &d)?;
    for dst in tail {
        tile.relay(src, dst)?;
        tile.run(dst, &d)?;
        if dst.incoming == split::Transfer::Peer && src.status(rows)?.iter().any(|&v| v != 0) {
            return Err("nonfinite coordinator frame".into());
        }
        src = dst;
    }
    let output = src.download(input.len())?;
    for stage in stages {
        if !stage.window.append(batch.position(), batch.rows()) {
            return Err("inconsistent coordinator cursor".into());
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_rows_take_the_widest_tile_that_fits() {
        for (largest, want) in [(4096, 256), (255, 128), (64, 64), (63, 16), (0, 16)] {
            assert_eq!(choose(256, |rows| rows <= largest), want);
        }
        assert_eq!(choose(16, |_| unreachable!()), 16);
    }

    #[test]
    fn local_cuda_width_is_bounded_by_prompt_and_budgets() {
        for (tokens, want) in [
            (1, 16),
            (16, 16),
            (17, 64),
            (64, 64),
            (65, 128),
            (129, 256),
            (256, 256),
            (257, 512),
            (512, 512),
            (4097, 512),
        ] {
            assert_eq!(Local::Cuda.ceiling(tokens), want);
            assert_eq!(Local::Hip.ceiling(tokens), 256);
            assert_eq!(Local::Intel.ceiling(tokens), 256);
            assert_eq!(Local::Frame.ceiling(tokens), 16);
        }
        for (budget, want) in [(512, 512), (511, 256), (255, 128), (127, 64), (63, 16)] {
            let mut checks = vec![];
            assert_eq!(
                choose(512, |n| {
                    checks.push(n);
                    n <= budget
                }),
                want
            );
            assert_eq!(
                checks,
                [512, 256, 128, 64]
                    .into_iter()
                    .filter(|&n| n >= want)
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn cuda_automatic_width_requires_local_nano_on_one_backend() {
        let card =
            |backend: &str| json!({"backend":backend,"index":0,"product":"gpu","budget_mib":16000});
        let stage = |owner: &str, helper: &str| -> Stage {
            serde_json::from_value(json!({"first":0,"end":40,"device":card(owner),
                "helpers":[{"device":card(helper),"blocks":{}}]}))
            .unwrap()
        };
        let policy = |family, standalone, target: Stage, draft: Option<&str>| {
            Local::policy(family, standalone, &[target], draft)
        };
        let cuda = || stage("cuda", "cuda");
        for draft in [None, Some("cuda")] {
            assert_eq!(policy(Family::Nano, true, cuda(), draft), Local::Cuda);
            assert_eq!(policy(Family::Nano, false, cuda(), draft), Local::Frame);
            assert_eq!(policy(Family::Flash, true, cuda(), draft), Local::Frame);
            assert_eq!(
                policy(Family::Nano, true, stage("cuda", "hip"), draft),
                Local::Frame
            );
        }
        assert_eq!(
            policy(Family::Nano, true, cuda(), Some("hip")),
            Local::Frame
        );
        assert_eq!(
            policy(Family::Nano, true, stage("hip", "hip"), Some("hip")),
            Local::Hip
        );
        assert_eq!(
            policy(Family::Nano, true, stage("intel", "intel"), None),
            Local::Intel
        );
        assert_eq!(
            policy(Family::Nano, false, stage("intel", "intel"), None),
            Local::Frame
        );
        assert_eq!(
            Local::policy(Family::Nano, true, &[cuda(), stage("hip", "hip")], None),
            Local::Frame
        );
    }

    #[test]
    fn a_helper_on_the_drafts_card_counts_against_its_room() {
        let gib = |n: u64| n << 30;
        let card = |index: u64, n: u64| json!({"backend":"hip","index":index,"product":"x","budget_mib":n*1024});
        let stage: Stage = serde_json::from_value(json!({"first":0,"end":40,"device":card(0,28),
        "helpers":[{"device":card(1,28),"blocks":{}}]}))
        .unwrap();
        let draft = |index| -> crate::stage::draft::speculate::Options {
            serde_json::from_value(json!({"device":card(index,5),"depth":3,"checkpoint":"/mtp"}))
                .unwrap()
        };
        let stages = [stage];
        // The helper needs 20 GiB at 128 rows and 24 GiB at 256. 28 are free.
        let target = |rows: usize| vec![vec![gib(1), gib(if rows == 256 { 24 } else { 20 })]];
        let choose = |d: &crate::stage::draft::speculate::Options| {
            choose(256, |rows| {
                d.beside(&stages, &target(rows), gib(28)).is_ok()
            })
        };
        assert_eq!(choose(&draft(1)), 128);
        assert_eq!(choose(&draft(0)), 256);
        assert_eq!(choose(&draft(2)), 256);
        let d = draft(1);
        assert!(d
            .beside(&stages, &[vec![u64::MAX, gib(24)]], gib(28))
            .is_err());
        // 384 MiB stay for the HIP runtime.
        let most = gib(23) - (384 << 20);
        assert!(d.beside(&stages, &[vec![0, most]], gib(28)).is_ok());
        assert!(d.beside(&stages, &[vec![0, most + 1]], gib(28)).is_err());
    }

    #[test]
    fn a_plan_without_a_tile_is_only_for_generation() {
        let plan: Plan = serde_json::from_str(
            r#"{"family":"nano","shards":[{"file":"a","sha256":"b"}],"stages":[],"tokens":[1]}"#,
        )
        .unwrap();
        assert_eq!(plan.tile, 0);
        assert!(topology(&plan, Family::Nano).is_err());
    }

    #[test]
    fn require_an_explicit_nano_window_for_wider_prompts() -> Result<()> {
        for f in [Family::Nano, Family::Flash] {
            for tile in [8, 16, 64, 512] {
                let default = Prompt::new(f, tile, None, None)?;
                assert_eq!(default.width, tile as u32);
                assert!(default.batch(0, tile)?.is_none());
            }
        }
        for setting in ["64", "128", "256"] {
            let width = setting.parse::<u32>().unwrap();
            let n = width / 16;
            assert!(Prompt::new(Family::Nano, 16, None, Some(setting)).is_err());
            assert!(Prompt::new(Family::Nano, 16, Some(n - 1), Some(setting)).is_err());
            assert!(Prompt::new(Family::Nano, 8, Some(n), Some(setting)).is_err());
            assert!(Prompt::new(Family::Flash, 16, Some(n), Some(setting)).is_err());
            let p = Prompt::new(Family::Nano, 16, Some(n), Some(setting))?;
            assert_eq!(p.width, width);
            assert!(p.batch(0, width as usize + 1).is_err());
        }
        assert!(Prompt::new(Family::Nano, 16, Some(16), Some("16")).is_err());
        Ok(())
    }

    #[test]
    fn complete_layers_advance_once_for_every_possible_stage_cut() -> Result<()> {
        for rows in [1, 15, 16, 17, 63, 64, 125, 255, 256] {
            let batch = CoordinatorBatch::new(512, rows, 256, 16)?;
            for cut in 0..=40 {
                let mut ends = [512u32; 40];
                for span in [0..cut, cut..40] {
                    let start = span.start;
                    schedule(span, &batch, |layers, at, n| {
                        assert!(n > 0 && !layers.is_empty());
                        for local in layers {
                            let layer = local + start;
                            if (3..38).contains(&layer) {
                                assert_eq!(n, (512 + rows - at).min(16));
                            } else {
                                assert_eq!((at, n), (512, rows));
                            }
                            assert_eq!(ends[layer], at);
                            ends[layer] += n;
                        }
                        Ok(())
                    })?;
                }
                assert_eq!(ends, [512 + rows; 40]);
            }
        }
        Ok(())
    }

    #[test]
    fn overlap_leaves_the_complete_drafter_window_in_serial_tiles() {
        for tile in [8, 16, 64, 128, 256, 4096] {
            for total in [1, 2047, 2048, 2049, 2303, 2304, 2305, 32768, 131071] {
                let bounds: Vec<_> = (0..total)
                    .step_by(tile)
                    .map(|at| (at + tile).min(total))
                    .collect();
                let end = overlap_end(&bounds, total, 2048).unwrap_or(0);
                assert!(end.is_multiple_of(tile) && end < total);
                assert!(end == 0 || total - end >= 2048);
                assert!(total - end < 2048 + tile || end == 0);
            }
        }
    }

    #[test]
    fn prefix_rows_are_identical_at_all_prompt_widths() -> Result<()> {
        for total in [1, 63, 64, 65, 128, 192, 256, 257, 531, 4095] {
            let mut expected = (64..=total).step_by(64).collect::<Vec<_>>();
            if expected.last() != Some(&total) {
                expected.push(total);
            }
            for setting in [None, Some("64"), Some("128"), Some("256")] {
                let plan = Prompt::new(Family::Nano, 16, Some(16), setting)?;
                let width = plan.width as usize;
                let mut positions = Vec::new();
                for pos in (0..total).step_by(width) {
                    let rows = (total - pos).min(width);
                    let batch = plan.batch(pos, rows)?;
                    let chunk = checkpoints(batch.as_ref(), pos, rows, total);
                    for &at in &chunk {
                        assert!((pos + 1..=pos + rows).contains(&at));
                    }
                    positions.extend(chunk);
                }
                assert_eq!(positions, expected);
            }
        }
        Ok(())
    }

    #[test]
    fn wide_residual_and_status_fit_only_in_the_admitted_arena() -> Result<()> {
        let family = Family::Nano;
        let d = family.config();
        let mut previous = 0;
        for rows in [16, 64, 128, 256] {
            let batch = CoordinatorBatch::new(0, rows, 256, 16)?;
            let tile = Tile {
                batch: &batch,
                stride: d.width * d.streams,
            };
            let plan = layout(
                0..40,
                family,
                Limits {
                    capacity: 4096,
                    max_rows: rows as usize,
                    max_rollback: 7,
                    max_bytes: u64::MAX,
                },
            )?;
            assert!(plan.words > previous);
            previous = plan.words;
            assert!(tile.fits(plan.s));
            let mut short = plan.s;
            short.ids = short.logits + rows - 1;
            assert!(!tile.fits(short));
            short = plan.s;
            short.x = short.residual + tile.stride as u32 * rows - 1;
            assert!(!tile.fits(short));
        }
        Ok(())
    }
}
