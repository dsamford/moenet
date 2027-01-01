//! Short batches on gfx1201: fewer launches, because a producer packs its own
//! result as the codes of the next product. Same bits as with pack_codes.
use super::graph::{bounds, Fusion};
use super::*;
use crate::driver::r9700;

/// The ids, bounds and places of one launch, as `project_input` orders them.
struct Product<'a> {
    m: &'a Matrix,
    output: u32,
    from: [u32; 2],
    mode: u32,
    activate: bool,
    jobs: u32,
    ids: u32,
}

impl Engine {
    pub(super) fn folds(&self, rows: u32) -> bool {
        (1..=16).contains(&rows)
            && self.matrix
            && !self.ggml
            && self.fusion.for_rows(rows) == Fusion::All
            && self.gpu.gfx1201(r9700::FOLD)
            && self.gpu.gfx1201(r9700::AHEAD)
    }

    /// Launch a product for every bank. `to` holds the codes, scales and
    /// blocks of a packed result.
    fn short_product(&mut self, x: &Product, to: Option<[u32; 3]>) -> Result<()> {
        let (m, s) = (x.m, self.s);
        let groups = if x.mode == 0 {
            crate::matrix_bounds::packed_grid(m.n, x.jobs, false)
        } else {
            crate::matrix_bounds::matrix_grid(m.n, x.jobs, x.mode, 64, 128)
        }
        .ok_or("invalid short product")?;
        let name = match (x.mode, to) {
            (0, None) => "amd_dense_ahead",
            (0, Some(_)) => "amd_dense_fold",
            (_, None) => "amd_expert_ahead",
            (_, Some(_)) => "amd_expert_fold",
        };
        for bank in &m.banks {
            let mut p = [0; 23];
            p[..4].copy_from_slice(&[0, x.output, x.from[0], x.from[1]]);
            p[4..8].copy_from_slice(&[m.k, m.n, m.n, m.kind]);
            p[8..12].copy_from_slice(&[x.mode, x.ids, bank.first, bank.end]);
            p[12..15].copy_from_slice(&[u32::from(x.activate), x.jobs, s.groups]);
            (p[16], p[19]) = (1, 16);
            p[20..].copy_from_slice(&to.unwrap_or_default());
            self.launch(name, groups, 128, bank.buffer, &p)?;
        }
        Ok(())
    }

    /// Both products of a dense feed-forward part whose input is packed in
    /// the scratch. Its result goes to `s.y`. False if it doesn't fit.
    pub(super) fn fold_dense(&mut self, up: &Matrix, down: &Matrix, rows: u32) -> Result<bool> {
        let s = self.s;
        let one = |m: &Matrix| {
            m.amd_packed && m.kind == 8 && matches!(&m.banks[..], [b] if (b.first, b.end) == (0, 1))
        };
        // The scratch has 4 * width bytes of codes per row. The codes of the
        // input take `up.k` of them, those of the result follow.
        if !self.folds(rows)
            || !one(up)
            || !one(down)
            || up.n != down.k
            || !up.k.is_multiple_of(256)
            || !up.n.is_multiple_of(256)
            || up.n > 3 * up.k
        {
            return Ok(false);
        }
        let to = [
            s.codes + rows * (up.k / 4),
            s.scales + rows * (up.k / 32),
            rows * (up.n / 32),
        ];
        let first = Product {
            m: up,
            output: 0,
            from: [s.codes, s.scales],
            mode: 0,
            activate: true,
            jobs: rows,
            ids: s.ids,
        };
        self.short_product(&first, Some(to))?;
        let second = Product {
            m: down,
            output: s.y,
            from: [to[0], to[1]],
            activate: false,
            ..first
        };
        self.short_product(&second, None)?;
        Ok(true)
    }

    /// Both expert products from `s.latent` to `s.products`.
    pub(super) fn fold_experts(
        &mut self,
        up: &Matrix,
        down: &Matrix,
        rows: u32,
        ids: u32,
    ) -> Result<bool> {
        let s = self.s;
        let fits = |m: &Matrix| m.amd_packed && m.kind == 39 && !m.banks.is_empty();
        let Some(arena) = s.expert.filter(|a| rows <= a.rows && up.k == a.latent) else {
            return Ok(false);
        };
        let Some((_, output)) = bounds::expert_pack(rows, up.k, up.n) else {
            return Ok(false);
        };
        let Some(blocks) = self.group_pack_blocks(up, rows) else {
            return Ok(false);
        };
        if !self.folds(rows) || !fits(up) || !fits(down) || up.n != down.k || up.k != down.n {
            return Ok(false);
        }
        let mut p = [0; 15];
        p[..4].copy_from_slice(&[s.latent, s.codes, s.scales, blocks]);
        (p[9], p[13], p[14]) = (ids, rows * 10, s.groups);
        self.op("group_pack", blocks / 8 + 1, &p)?;
        let first = Product {
            m: up,
            output: 0,
            from: [s.codes, s.scales],
            mode: 1,
            activate: true,
            jobs: rows * 10,
            ids,
        };
        self.short_product(&first, Some([arena.codes, arena.scales, output]))?;
        let second = Product {
            m: down,
            output: s.products,
            from: [arena.codes, arena.scales],
            mode: 2,
            activate: false,
            ..first
        };
        self.short_product(&second, None)?;
        Ok(true)
    }

    /// Both first reads of a routed block, packed for the products that take
    /// them. Sets what `carry` holds.
    pub(super) fn fold_pair(&mut self, l: &Layer, e: u32, rows: u32) -> Result<bool> {
        let Some([_, codes, scales]) = self.beside().filter(|_| self.folds(rows)) else {
            return Ok(false);
        };
        let first = match (&l.joined, l.block.mixer) {
            (Some((m, _)), _) => m,
            (None, MixerKind::Recurrent) => &l.matrices[RECURRENT_MIXER[0]],
            (None, MixerKind::Attention) => &l.matrices[ATTENTION_MIXER[0]],
        };
        let fits = |m: &Matrix| matches!(m.kind, 8 | 39) && m.k == e;
        let (x, q) = (fits(first), fits(&l.matrices["ffn_latent_down.weight"]));
        if !x && !q {
            return Ok(false);
        }
        let (s, v) = (self.s, &l.vectors);
        let groups = bounds::dual_read_groups(rows, e).ok_or("invalid dual read shape")?;
        let p = [
            s.residual,
            v["hc_attn_read.weight"],
            v["attn_norm.weight"],
            s.x,
            e,
            rows,
            v["hc_moe_read.weight"],
            v["ffn_pre_exp_norm.weight"],
            s.q,
            codes,
            if x { scales } else { 0 },
            s.codes,
            if q { s.scales } else { 0 },
        ];
        self.launch("amd_fold_pair", groups, 256, self.dummy, &p)?;
        (self.carry.x, self.carry.q) = (x, q);
        Ok(true)
    }
}
