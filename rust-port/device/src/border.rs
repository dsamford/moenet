//! Native Flash MBL1 arithmetic. Only a compact list of unweighted binary32
//! products crosses the border. The owner still runs the ordinary ordered
//! ten-way combine, routed normalization, latent up and residual write.
use super::*;
use moenet_reference::border::Session;

#[derive(Clone, Default)]
pub(crate) struct Borders {
    pub incoming: Option<Session>,
    pub outgoing: Option<Session>,
}

impl Stage {
    pub(crate) fn border_owner(&self) -> Result<(&str, &str)> {
        let path = self
            .device
            .path
            .as_deref()
            .ok_or("missing border matrix path")?;
        if !matches!(path, "auto" | "matrix") {
            return Err("unsupported border projection path".into());
        }
        Ok((&self.device.backend, path))
    }
}

impl Borders {
    pub(super) fn active(&self) -> bool {
        self.incoming.is_some() || self.outgoing.is_some()
    }

    pub(super) fn check(&self, stage: &Stage, family: Family) -> Result<()> {
        if !self.active() {
            return Ok(());
        }
        if family != Family::Flash
            || stage.first >= stage.end
            || self
                .incoming
                .as_ref()
                .is_some_and(|s| s.block() != stage.first)
            || self
                .outgoing
                .as_ref()
                .is_some_and(|s| s.block() != stage.end)
        {
            return Err("misplaced Flash border block".into());
        }
        stage.border_owner()?;
        Ok(())
    }

    pub(super) fn check_position(&self, first: bool, last: bool) -> Result<()> {
        if !first && self.incoming.is_some() || !last && self.outgoing.is_some() {
            return Err("border session on an internal pipeline link".into());
        }
        Ok(())
    }

    pub(super) fn check_message(&self, rows: usize, message: Option<&Message>) -> Result<()> {
        match (&self.incoming, message) {
            (Some(session), Some(m)) => session.validate(rows, m),
            (None, None) => Ok(()),
            _ => Err("missing or unexpected border message".into()),
        }
    }

    pub(super) fn sends(&self, id: usize) -> bool {
        self.outgoing.as_ref().is_some_and(|s| s.block() == id)
    }

    // Both peers project the same latent from the pre-mixer residual. The
    // sender alone needs the gate. Only the receiver holds state, attention,
    // the shared FFN and the output half of the routed FFN.
    pub(super) fn shapes(&self, d: &Config, block: Block) -> Result<Vec<Shape>> {
        let mut shapes = d.shapes(block)?;
        if self.sends(block.id) {
            shapes.retain(|s| {
                matches!(
                    s.name,
                    "hc_moe_read.weight"
                        | "ffn_pre_exp_norm.weight"
                        | "ffn_gate_inp.weight"
                        | "exp_probs_b.bias"
                        | "ffn_latent_down.weight"
                        | "ffn_up_exps.weight"
                        | "ffn_down_exps.weight"
                )
            });
        } else if self
            .incoming
            .as_ref()
            .is_some_and(|s| s.block() == block.id)
        {
            shapes.retain(|s| !matches!(s.name, "ffn_gate_inp.weight" | "exp_probs_b.bias"));
        }
        Ok(shapes)
    }
}

fn slot_bytes(slots: &[u32]) -> Vec<u8> {
    slots.iter().flat_map(|s| s.to_le_bytes()).collect()
}

#[cfg(test)]
#[path = "border_tests.rs"]
mod tests;

impl Engine {
    // The route arrays are adjacent, modulo arena alignment and unused rows.
    // A single short read returns IDs and weights. Latent stays on device.
    pub(super) fn send_border(
        &mut self,
        layer: &Layer,
        d: &Config,
        rows: u32,
        session: &Session,
    ) -> Result<Message> {
        let split = layer.split.as_ref().ok_or("missing border sender map")?;
        self.moe_read(layer, d.width as u32, rows)?;
        self.route_experts(layer, d, rows)?;
        let s = self.s;
        let width = d.latent as u32;
        let jobs = rows * 10;
        let len = jobs as usize * 4;
        let weights_at = (s.probs - s.ids) as usize * 4;
        let mut route = vec![0; weights_at + len];
        self.gpu
            .read_output(self.arena, s.ids as usize * 4, &mut route)?;
        let ids = route[..len]
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect::<Vec<_>>();
        let weights = route[weights_at..]
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let places = session.places(&ids)?;
        let products = if places.is_empty() {
            Vec::new()
        } else {
            route.truncate(len);
            let pending = split.submit_ids(self, &mut [], rows, width, route)?;
            split.collect(self, &mut [], pending)?;
            let (_, bytes) = exchange_bounds::packet_span(jobs, places.len() as u32, width)
                .ok_or("invalid border packet")?;
            self.gpu
                .write(self.arena, s.logits as usize * 4, &slot_bytes(&places))?;
            self.packet("peer_pack", width, bytes)?;
            self.read_floats(s.hidden, bytes / 4)?
        };
        let message = Message {
            ids,
            weights,
            places,
            products,
        };
        session.validate(rows as usize, &message)?;
        Ok(message)
    }

    // The pipeline validated every place before any dispatch. Fill remote
    // slots while the hidden workspace is dead. Subsequent active-only
    // local launches and helper scatters write exclusively to other slots.
    pub(super) fn receive_border(
        &mut self,
        layer: &Layer,
        d: &Config,
        rows: u32,
        helpers: &mut [Engine],
        message: &Message,
    ) -> Result<split::Pending> {
        let split = layer.split.as_ref().ok_or("missing border receiver map")?;
        let s = self.s;
        let width = d.latent as u32;
        self.linear(layer, "ffn_latent_down.weight", s.q, s.latent, rows)?;
        self.gpu
            .write(self.arena, s.probs as usize * 4, raw(&message.weights))?;
        if !message.places.is_empty() {
            let (_, bytes) =
                exchange_bounds::packet_span(rows * 10, message.places.len() as u32, width)
                    .ok_or("invalid border packet")?;
            self.gpu.write(
                self.arena,
                s.logits as usize * 4,
                &slot_bytes(&message.places),
            )?;
            self.gpu
                .write(self.arena, s.hidden as usize * 4, raw(&message.products))?;
            self.packet("peer_scatter", width, bytes)?;
        }
        split.submit_ids(self, helpers, rows, width, slot_bytes(&message.ids))
    }
}
