use crate::{
    dispatch::{routed, Branch},
    math::{act, read, write},
    mixer::Mixer,
    pipeline::Window,
    Block, Config, Ffn, Options, Pool, Result, Selection, Weights,
};

struct Layer {
    block: Block,
    weights: Weights,
    mixer: Mixer,
    pool: Option<Pool>,
}

#[cfg(test)]
#[path = "graph_tests.rs"]
mod graph_tests;

pub struct Segment {
    d: Config,
    layers: Vec<Layer>,
    window: Window,
    failed: bool,
    options: Options,
    selected: Vec<Selection>,
    #[cfg(feature = "mapped")]
    first_wave: u64,
}

impl Segment {
    pub fn new(d: Config, mut blocks: Vec<(Block, Weights)>) -> Result<Self> {
        d.validate()?;
        if blocks.is_empty()
            || blocks
                .windows(2)
                .any(|x| x[0].0.id.checked_add(1) != Some(x[1].0.id))
        {
            return Err("expected consecutive nonempty segment".into());
        }
        for (b, w) in &mut blocks {
            w.validate(&d, *b)?;
        }
        let layers = blocks
            .into_iter()
            .map(|(block, weights)| {
                let mixer = Mixer::new(block.mixer, &d)?;
                let pool = if block.ffn == Ffn::Routed {
                    Some(Pool::whole(d.experts)?)
                } else {
                    None
                };
                Ok(Layer {
                    block,
                    weights,
                    mixer,
                    pool,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let window = Window::seek(0, d.capacity as u32, d.max_rollback as u32);
        Ok(Self {
            d,
            layers,
            window,
            failed: false,
            options: Options::default(),
            selected: vec![],
            #[cfg(feature = "mapped")]
            first_wave: 0,
        })
    }
    pub fn config(&self) -> &Config {
        &self.d
    }
    pub fn ggml_products(&mut self) -> Result<()> {
        self.idle()?;
        if self.options.fp4_decoded {
            return Err("GGML and decoded FP4 are distinct arithmetic profiles".into());
        }
        if self
            .pools()
            .flat_map(|p| p.executors.values())
            .any(|l| l.0.session().profile != crate::expert_wire::Profile::Ggml)
        {
            return Err("remove incompatible executors before changing arithmetic".into());
        }
        // GGML has no product for these rows, a mixture would match neither.
        if self
            .layers
            .iter()
            .flat_map(|l| l.weights.map.values())
            .any(|w| crate::grouped::block_bytes(w.kind()).is_some())
        {
            return Err("rows with 128-wide groups have no GGML arithmetic".into());
        }
        for layer in &mut self.layers {
            layer.weights.ggml = true;
            for w in layer.weights.map.values_mut() {
                w.ggml = true;
            }
        }
        Ok(())
    }
    pub fn first_block(&self) -> usize {
        self.layers[0].block.id
    }
    pub fn last_block(&self) -> usize {
        self.layers[self.layers.len() - 1].block.id
    }

    /// Move layers into consecutive workers without copying weights or state.
    /// Cuts are exclusive counts of native blocks relative to this segment.
    pub fn partition(self, cuts: &[u32]) -> Result<Vec<Segment>> {
        self.idle()?;
        let count = u32::try_from(self.layers.len()).map_err(|_| "too many layers")?;
        if !crate::pipeline::valid_cuts(cuts, count) {
            return Err("invalid native block cuts".into());
        }
        let mut layers = self.layers.into_iter();
        let mut start = 0;
        Ok(cuts
            .iter()
            .map(|&end| {
                let n = (end - start) as usize;
                start = end;
                Segment {
                    d: self.d.clone(),
                    options: self.options,
                    layers: layers.by_ref().take(n).collect(),
                    failed: false,
                    selected: vec![],
                    #[cfg(feature = "mapped")]
                    first_wave: self.first_wave,
                    window: Window::seek(0, self.d.capacity as u32, self.d.max_rollback as u32),
                }
            })
            .collect())
    }
    pub fn end(&self) -> usize {
        self.window.end as usize
    }
    pub fn high_water(&self) -> usize {
        self.window.top as usize
    }
    pub fn failed(&self) -> bool {
        self.failed
    }
    pub fn selections(&self) -> &[Selection] {
        &self.selected
    }

    fn idle(&self) -> Result<()> {
        if self.failed || self.high_water() != 0 {
            return Err("reset before changing the admitted plan".into());
        }
        Ok(())
    }
    pub fn configure(&mut self, options: Options) -> Result<()> {
        self.idle()?;
        if options.fp4_decoded
            && (self.layers.iter().any(|l| l.weights.ggml)
                || self.pools().any(|p| !p.executors.is_empty()))
        {
            return Err("decoded FP4 requires the local CPU arithmetic profile".into());
        }
        self.options = options;
        Ok(())
    }
    pub(crate) fn overlap(&mut self, enable: bool) -> Result<()> {
        self.configure(Options {
            overlap: enable,
            ..self.options
        })
    }
    #[cfg(feature = "mapped")]
    pub(crate) fn page_budget(&mut self, bytes: u64) -> Result<()> {
        self.idle()?;
        // Two independent hint producers at most per streamed decoder.
        // Reserve up to 128 MiB for the current selected set and issue
        // next-layer dense hints from the remaining allowance.
        let (experts, dense) = crate::resident::hint_split(bytes);
        for layer in &mut self.layers {
            if bytes > 0
                && (layer
                    .weights
                    .map
                    .values()
                    .any(|w| w.mapped_data().is_none())
                    || layer.weights.banks.values().any(|b| !b.mapped())
                    || (layer.pool.is_some() && layer.weights.banks.is_empty()))
            {
                return Err("page hints require mapped streamed weights".into());
            }
            layer.weights.paging = (experts > 0 && layer.pool.is_some())
                .then(|| std::sync::Arc::new(crate::paging::Experts::new(experts, self.d.experts)));
        }
        self.first_wave = dense;
        Ok(())
    }
    pub(crate) fn pools(&self) -> impl Iterator<Item = &Pool> {
        self.layers.iter().filter_map(|l| l.pool.as_ref())
    }
    pub fn set_pool(&mut self, block: usize, pool: Pool) -> Result<()> {
        self.idle()?;
        if pool.len() != self.d.experts {
            return Err("wrong expert count".into());
        }
        crate::execution::check_sessions(
            self.layers
                .iter()
                .filter(|l| l.block.id != block)
                .filter_map(|l| l.pool.as_ref())
                .chain([&pool]),
        )?;
        let layer = self
            .layers
            .iter_mut()
            .find(|l| l.block.id == block && l.pool.is_some())
            .ok_or("unknown routed block")?;
        pool.validate_execution(&self.d, block, layer.weights.ggml, self.options.fp4_decoded)?;
        layer.pool = Some(pool);
        Ok(())
    }
    pub fn reset(&mut self) {
        self.clear(0)
    }
    /// Warm-up only. The prefix is zero state, not a replayed prompt.
    pub fn seek(&mut self, pos: usize) -> Result<()> {
        if self.failed || pos > self.d.capacity {
            return Err("invalid seek or failed segment".into());
        }
        self.clear(pos);
        Ok(())
    }
    fn clear(&mut self, pos: usize) {
        for l in &mut self.layers {
            l.mixer.clear(pos);
        }
        self.selected.clear();
        self.window = Window::seek(
            pos as u32,
            self.d.capacity as u32,
            self.d.max_rollback as u32,
        );
        self.failed = false;
    }
    pub fn rollback(&mut self, pos: usize) -> Result<()> {
        if self.failed || pos > self.end() || !self.window.rewind(pos as u32) {
            return Err("segment failed or rollback outside retained history".into());
        }
        self.selected.clear();
        Ok(())
    }
    pub(crate) fn commit(&mut self, draft: &[u32], target: &[u32]) -> Result<usize> {
        if self.failed {
            return Err("failed segment".into());
        }
        crate::pipeline::commit_prefix(&mut self.window, draft, target)
            .ok_or_else(|| "invalid verification frontier".into())
    }
    /// Row major `[row][hidden][stream]`. Errors before submission leave the
    /// segment untouched. Errors after submission require an explicit reset.
    pub fn decode(&mut self, pos: usize, input: &[f32]) -> Result<Vec<f32>> {
        self.check_input(pos, input)?;
        self.run_owned(pos, input.to_vec())
    }
    pub(crate) fn decode_owned(&mut self, pos: usize, input: Vec<f32>) -> Result<Vec<f32>> {
        self.check_input(pos, &input)?;
        self.run_owned(pos, input)
    }
    fn check_input(&self, pos: usize, input: &[f32]) -> Result<()> {
        let stride = self.d.width * self.d.streams;
        let rows = input.len() / stride;
        if self.failed
            || pos != self.end()
            || rows == 0
            || rows > self.d.max_rows
            || rows > self.d.capacity - pos
            || !input.len().is_multiple_of(stride)
            || input.iter().any(|v| !v.is_finite())
        {
            return Err("invalid decode batch, position or segment state".into());
        }
        Ok(())
    }
    fn run_owned(&mut self, pos: usize, mut x: Vec<f32>) -> Result<Vec<f32>> {
        let rows = x.len() / (self.d.width * self.d.streams);
        self.failed = true;
        self.selected.clear();
        let mut selected = vec![];
        #[cfg(feature = "mapped")]
        let dense = std::mem::take(&mut self.first_wave);
        #[cfg(feature = "mapped")]
        if dense != 0 {
            crate::paging::dense(dense, self.layers[0].weights.map.values());
        }
        let mut remaining = self.layers.iter_mut();
        // With mapping enabled, each iteration borrows the unvisited suffix.
        #[cfg_attr(not(feature = "mapped"), allow(clippy::while_let_on_iterator))]
        while let Some(layer) = remaining.next() {
            let mut run = || {
                layer.run(
                    &self.d,
                    &mut x,
                    pos,
                    self.window.base as usize,
                    self.options,
                )
            };
            #[cfg(feature = "mapped")]
            if let Some(next) = remaining.as_slice().first().filter(|_| dense != 0) {
                let prepare = || crate::paging::dense(dense, next.weights.map.values());
                #[cfg(feature = "parallel")]
                if crate::cpu_pool::active() {
                    // Hint exactly one successor while executing the current
                    // block. Join before advancing, even on a decode error.
                    let (pick, (_, hints)) = rayon::join(run, || crate::profile::measure(prepare));
                    crate::profile::include_reads(hints);
                    selected.extend(pick?);
                    continue;
                }
                prepare();
            }
            selected.extend(run()?);
        }
        if !self.window.append(pos as u32, rows as u32) {
            return Err("inconsistent segment frontier".into());
        }
        self.selected = selected;
        self.failed = false;
        Ok(x)
    }
}

impl Layer {
    fn run(
        &mut self,
        d: &Config,
        x: &mut [f32],
        pos: usize,
        base: usize,
        opt: Options,
    ) -> Result<Option<Selection>> {
        let w = &self.weights;
        let mixer = &mut self.mixer;
        let block = self.block;
        // Both reads must precede the first residual write.
        let a = read(x, d, w, "hc_attn_read.weight", "attn_norm.weight")?;
        let q = if self.pool.is_some() {
            Some(read(
                x,
                d,
                w,
                "hc_moe_read.weight",
                "ffn_pre_exp_norm.weight",
            )?)
        } else {
            None
        };
        let route = || -> Result<Option<Branch>> {
            match (&self.pool, &q) {
                (Some(pool), Some(q)) => routed(d, w, pool, q, block.id, pos, opt).map(Some),
                (None, None) => Ok(None),
                _ => Err("inconsistent plan".into()),
            }
        };
        let mut main = || -> Result<Vec<f32>> {
            let y = mixer.run(d, w, &a, pos, base)?;
            write(x, w, "hc_attn_mix.weight", "hc_attn_write.weight", &y)?;
            if block.ffn == Ffn::None {
                return Ok(Vec::new());
            }
            let f = read(x, d, w, "hc_ffn_read.weight", "ffn_norm.weight")?;
            let (up, down) = if block.ffn == Ffn::Routed {
                ("ffn_up_shexp.weight", "ffn_down_shexp.weight")
            } else {
                ("ffn_up.weight", "ffn_down.weight")
            };
            let mut h = w.linear(up, &f)?;
            if w.ggml {
                crate::math::ggml_act(&mut h, d.relu_clamp)?;
            } else {
                act(&mut h, d.relu_clamp)?;
            }
            w.linear(down, &h)
        };
        let (mut y, branch) = if opt.overlap && self.pool.is_some() {
            let profile = crate::profile::start().is_some();
            let measured = || {
                if profile {
                    let (r, p) = crate::profile::measure(route);
                    (r, Some(p))
                } else {
                    (route(), None)
                }
            };
            // Join independent branches on the existing scoped worker pool.
            // The explicit helper-lane experiment keeps its thread topology.
            #[cfg(feature = "parallel")]
            let pooled = crate::cpu_pool::active()
                && self.pool.as_ref().is_some_and(|p| p.lanes().len() == 1);
            #[cfg(not(feature = "parallel"))]
            let pooled = false;
            let (output, (routed, stats)) = if pooled {
                #[cfg(feature = "parallel")]
                {
                    rayon::join(main, measured)
                }
                #[cfg(not(feature = "parallel"))]
                unreachable!()
            } else {
                std::thread::scope(|s| -> Result<_> {
                    let handle = std::thread::Builder::new()
                        .spawn_scoped(s, measured)
                        .map_err(|e| e.to_string())?;
                    let output = main();
                    let routed = handle.join().map_err(|_| "routed branch panicked")?;
                    Ok((output, routed))
                })?
            };
            if let Some(stats) = stats {
                crate::profile::include_reads(stats);
            }
            (output?, routed?)
        } else {
            (main()?, route()?)
        };
        let mut selected = None;
        if let Some(r) = branch {
            for (v, other) in y.iter_mut().zip(r.output) {
                *v += other;
            }
            selected = r.selected;
        }
        if block.ffn != Ffn::None {
            write(x, w, "hc_ffn_mix.weight", "hc_ffn_write.weight", &y)?;
        }
        Ok(selected)
    }
}
