#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    family: String,
    shards: Vec<Artifact>,
    /// `shards` are single layers of a model, for blocks with given inputs.
    #[serde(default)]
    layer_files: bool,
    stages: Vec<Stage>,
    tokens: Vec<u32>,
    /// Zero, or leaving it out, lets local generation choose. Everything else rejects it.
    #[serde(default)]
    tile: usize,
    #[serde(default = "default_context")]
    capacity: usize,
    input: Option<Artifact>,
    #[serde(default)]
    logits: bool,
    /// Where the output matrix lies. Left out, generation decides.
    #[serde(default)]
    head: Vec<HeadPart>,
}
/// The output matrix on the card of one stage. More than one part is not
/// supported yet.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct HeadPart {
    /// Index in `stages`.
    stage: usize,
}
const VOCAB: usize = 262144;
fn default_context() -> usize {
    4096
}

fn topology(p: &Plan, f: Family) -> Result<()> {
    if p.tokens.is_empty()
        || !(4096..=moenet_reference::Config::SEGMENT_CONTEXT_LIMIT).contains(&p.capacity)
        || p.tokens.len() > p.capacity
        || p.tokens.iter().any(|&x| x as usize >= VOCAB)
        || !(1..=moenet_reference::Config::SEGMENT_TILE_LIMIT).contains(&p.tile)
        || p.stages.is_empty()
        || if p.layer_files {
            p.input.is_none() || p.shards.is_empty() || p.shards.len() > f.routed().len()
        } else {
            p.shards.len() != if f == Family::Nano { 1 } else { 3 }
        }
    {
        return Err("invalid rows, vocabulary, shard count or stages".into());
    }
    let mut cursor = p.stages[0].first;
    if p.input.is_some() != (cursor != 0) {
        return Err("a nonzero first block needs exact residual input".into());
    }
    for (i, s) in p.stages.iter().enumerate() {
        if s.first != cursor || s.end <= cursor || s.end > f.blocks() {
            return Err("stages must be contiguous and nonempty".into());
        }
        s.validate_incoming(p.stages[..i].last())?;
        cursor = s.end;
    }
    if !p.head.is_empty() {
        return Err("only generate and serve take a head".into());
    }
    if p.logits && cursor != f.blocks() {
        return Err("head requires final block".into());
    }
    Ok(())
}
