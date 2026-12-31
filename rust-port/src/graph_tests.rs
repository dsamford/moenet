//! First-divergence check using the external CPU backend callback.
//! Traces contain sensitive activations. Keep both files in results/local.
use super::*;
use crate::{gguf::Gguf, load, ExpertRead, Family};
use std::{
    env,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

struct Graph {
    f: File,
    nodes: Vec<Vec<String>>,
}
impl Graph {
    fn get(&mut self, name: &str) -> Vec<f32> {
        let entry = self
            .nodes
            .iter()
            .find(|r| r[2] == name)
            .unwrap_or_else(|| panic!("absent {name}"));
        let mut bytes = vec![0; 4 * entry[1].parse::<usize>().unwrap()];
        self.f
            .seek(SeekFrom::Start(entry[0].parse().unwrap()))
            .unwrap();
        self.f.read_exact(&mut bytes).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }
    fn check(&mut self, name: &str, y: &[f32]) -> usize {
        let x = self.get(name);
        assert_eq!(x.len(), y.len(), "{name}");
        let differences = x
            .iter()
            .zip(y)
            .filter(|(v, w)| v.to_bits() != w.to_bits())
            .count();
        if differences > 0 {
            let i = x
                .iter()
                .zip(y)
                .position(|(v, w)| v.to_bits() != w.to_bits())
                .unwrap();
            eprintln!(
                "{name} {differences}/{} different at {i} {:e} vs {:e}",
                y.len(),
                x[i],
                y[i]
            );
        }
        differences
    }
}

#[test]
#[ignore = "requires MOENET_NANO_GRAPH, MOENET_GRAPH_MODEL and private graph dumps"]
fn compare_layers() -> Result<()> {
    let mut traces = Vec::new();
    let model = PathBuf::from(env::var_os("MOENET_GRAPH_MODEL").unwrap());
    let mut files = vec![Gguf::open(&model)?];
    let limits = load::Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: 12 << 30,
    };
    let emb = load::global(&mut files, "token_embd.weight", 1 << 30)?;
    let mut errors = 0;
    for (prefix, id) in [
        (Some(env::var("MOENET_NANO_GRAPH").unwrap()), 1),
        (env::var("MOENET_NANO_GRAPH_NEXT").ok(), 21424),
    ] {
        let Some(prefix) = prefix else { continue };
        let mut graph = Graph {
            f: File::open(format!("{prefix}.bin")).unwrap(),
            nodes: fs::read_to_string(format!("{prefix}.csv"))
                .unwrap()
                .lines()
                .map(|l| l.split(',').map(String::from).collect())
                .collect(),
        };
        let token = emb.row(0, id)?;
        errors += graph.check("embd", &token);
        let input: Vec<f32> = token.into_iter().flat_map(|x| [x; 3]).collect();
        traces.push((graph, input));
    }
    drop(emb);
    let mut segment = load::stream_segment(Family::Nano, files, limits, ExpertRead::Serial)?;
    segment.ggml_products()?;
    segment.configure(Options {
        observe: true,
        ..Options::default()
    })?;
    let d = segment.config().clone();
    for (i, mut stage) in segment
        .partition(&(1..=40).collect::<Vec<_>>())?
        .into_iter()
        .enumerate()
    {
        for (pos, (graph, input)) in traces.iter_mut().enumerate() {
            let before = errors;
            let a = read(
                input,
                &d,
                &stage.layers[0].weights,
                "hc_attn_read.weight",
                "attn_norm.weight",
            )?;
            errors += graph.check(&format!("attn_norm-{i}"), &a);
            let out = stage.decode(pos, input)?;
            if let Some(pick) = stage.selections().first() {
                errors += graph.check(
                    &format!("ffn_moe_topk-{i}"),
                    &pick
                        .ids
                        .iter()
                        .map(|v| f32::from_bits(*v))
                        .collect::<Vec<_>>(),
                );
                errors += graph.check(&format!("ffn_moe_weights_scaled-{i}"), &pick.weights);
            }
            let name = format!("l_out-{i}");
            if graph.check(&name, &out) != 0 {
                errors += 1;
                // Isolate each layer from errors earlier in the graph.
                *input = graph.get(&name);
            } else {
                *input = out;
            }
            if before != errors {
                eprintln!("mismatch at position {pos}, layer {i}");
            }
        }
    }
    assert_eq!(errors, 0);
    Ok(())
}
