//! Two-way column parallelism. Each GPU owns entire output channels and
//! consumes the identical input vector. No partial sums cross the link.
use super::*;

pub(crate) struct Parallel {
    part: Part,
}
fn partition(t: &Shape) -> bool {
    matches!(
        t.name,
        "attn_output.weight"
            | "ffn_up.weight"
            | "ffn_down.weight"
            | "ffn_up_shexp.weight"
            | "ffn_down_shexp.weight"
            | "ffn_latent_up.weight"
    )
}
impl Parallel {
    pub(crate) fn plan(helpers: &[Helper]) -> Result<Option<Self>> {
        let mut selected = helpers
            .iter()
            .enumerate()
            .filter(|(_, h)| h.tensor_parallel);
        let Some((device, h)) = selected.next() else {
            return Ok(None);
        };
        if selected.next().is_some() {
            return Err("select one tensor-parallel helper per owner".into());
        }
        Ok(Some(Self {
            part: Part {
                device: device + 1,
                transfer: h.transfer,
                traffic: Default::default(),
                ids: vec![],
                matrices: BTreeMap::new(),
            },
        }))
    }

    pub(crate) fn charge(&self, t: &Shape, size: u64, bytes: &mut [u64]) -> Result<bool> {
        if !partition(t) {
            return Ok(false);
        }
        if !t.linear || t.m != 1 || !t.n.is_multiple_of(128) || !size.is_multiple_of(8) {
            return Err("unaligned column split".into());
        }
        for i in [0, self.part.device] {
            bytes[i] = bytes[i]
                .checked_add(size / 2)
                .ok_or("column shard budget overflow")?;
        }
        Ok(true)
    }

    pub(crate) fn upload(
        &mut self,
        engines: &mut [Engine],
        t: &Shape,
        kind: u32,
        data: &[u8],
    ) -> Result<Option<Matrix>> {
        if !partition(t) {
            return Ok(None);
        }
        let shard = Shape { n: t.n / 2, ..*t };
        let (left, right) = data.split_at(data.len() / 2);
        let local = engines[0].upload(&shard, kind, left, None)?;
        let remote = engines[self.part.device].upload(&shard, kind, right, None)?;
        self.part.matrices.insert(t.name, remote);
        Ok(Some(local))
    }

    pub(crate) fn audit(&self, block: usize) {
        let t = self.part.traffic.get();
        eprintln!("column_parallel,block,{block},helper,{},matrices,{},calls,{},peer_bytes,{},staged_bytes,{}",
            self.part.device-1,self.part.matrices.len(),t.tiles,t.direct,t.staged);
    }
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn distribute(
        &mut self,
        l: &Layer,
        name: &str,
        src: u32,
        dst: u32,
        rows: u32,
        act: bool,
        helpers: &mut [Engine],
    ) -> Result<()> {
        let local = &l.matrices[name];
        let Some(p) = &l.parallel else {
            return self.project(local, src, dst, local.n, rows, 0, act);
        };
        let part = &p.part;
        let right = part
            .matrices
            .get(name)
            .ok_or("missing remote column matrix")?;
        let h = helpers
            .get_mut(part.device - 1)
            .ok_or("missing parallel device")?;
        // The mixer scratch is dead as soon as the output GEMM starts.
        // Keep the helper's packed expert return in s.hidden until collect.
        let tmp = self.s.mix;
        let input = h.s.mix;
        let output = h.s.mid;
        let n = local.n;
        if right.n != n
            || right.k != local.k
            || right.kind != local.kind
            || !exchange_bounds::column_pair(
                rows,
                local.k,
                n,
                self.s.mid - tmp,
                h.s.mid - input,
                h.s.norm - output,
            )
        {
            return Err("invalid column shard geometry".into());
        }
        let count = rows * n;
        let words = rows * local.k;
        let end = tmp + 2 * count;
        if (src < end && src + words > tmp) || (dst < end && dst + 2 * count > tmp) {
            return Err("parallel scratch alias".into());
        }
        part.copy(h, input, self, src, words as usize * 4, &mut Vec::new())?;
        h.project(right, input, output, n, rows, 0, act)?;
        h.gpu.flush()?;
        self.project(local, src, tmp, n, rows, 0, act)?;
        self.gpu.flush()?;
        part.copy(
            self,
            tmp + count,
            h,
            output,
            count as usize * 4,
            &mut Vec::new(),
        )?;
        self.op("tensor_join", count.div_ceil(256), &[tmp, dst, n, count])?;
        let mut traffic = part.traffic.get();
        traffic.tiles += 1;
        part.traffic.set(traffic);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_target_layers_have_exactly_joinable_channels() -> Result<()> {
        for f in [Family::Nano, Family::Flash] {
            let d = f.config();
            for id in 0..f.blocks() {
                let mut projections = 0;
                for t in d.shapes(f.block(id)?)? {
                    if !partition(&t) {
                        continue;
                    }
                    projections += 1;
                    assert!(t.n.is_multiple_of(128));
                    let n = t.n as u32 / 2;
                    for r in [1, 4, 16, 512, 1024, 4096] {
                        let a = d.rnn_heads as u32 * r;
                        assert!(exchange_bounds::column_pair(
                            r,
                            t.k as u32,
                            n,
                            a * 772,
                            a * 772,
                            a * 704
                        ));
                        assert!(!exchange_bounds::column_pair(
                            r,
                            t.k as u32,
                            n,
                            2 * n * r - 1,
                            a * 772,
                            a * 704
                        ));
                    }
                }
                assert_eq!(
                    projections,
                    match f.block(id)?.ffn {
                        Ffn::None => 1,
                        Ffn::Dense => 3,
                        Ffn::Routed => 4,
                    }
                );
            }
        }
        Ok(())
    }
    #[test]
    fn admission_charges_both_devices_and_rejects_duplicate_selection() -> Result<()> {
        let h: Helper = serde_json::from_value(serde_json::json!({
            "tensor_parallel":true,"transfer":"peer","blocks":{},
            "device":{"backend":"hip","index":1,"product":"gpu","budget_mib":4000}
        }))
        .unwrap();
        let p = Parallel::plan(std::slice::from_ref(&h))?.unwrap();
        assert_eq!(p.part.transfer.policy(true, true), Transfer::Peer);
        let t = Shape {
            name: "attn_output.weight",
            k: 4096,
            n: 3072,
            m: 1,
            linear: true,
        };
        let mut charges = [1, 2];
        assert!(p.charge(&t, 4096, &mut charges)?);
        assert_eq!(charges, [2049, 2050]);
        let second: Helper = serde_json::from_value(serde_json::json!({
            "tensor_parallel":true,"blocks":{},
            "device":{"backend":"hip","index":2,"product":"gpu","budget_mib":4000}
        }))
        .unwrap();
        let staged = Parallel::plan(std::slice::from_ref(&second))?.unwrap();
        assert_eq!(staged.part.transfer.policy(true, true), Transfer::Staged);
        assert!(Parallel::plan(&[h, second]).is_err());
        Ok(())
    }
}
