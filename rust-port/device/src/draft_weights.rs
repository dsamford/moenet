//! Pinned standalone NemoChonk MTP checkpoints. Each file contains one
//! attention/MoE block and its own embedding and vocabulary matrices.
//! Prediction depth is controlled by the speculative loop, not layer count.
use moenet_reference::{
    gguf::Gguf,
    rad::{Rad, NANO_IQ8R_SHA256},
    weights::{row_bytes, DType},
    Block, Family, Ffn, MixerKind, Result, Shape,
};
use std::path::Path;

const VOCAB: usize = 262_144;

struct Pin {
    bytes: u64,
    header: u64,
    sha256: &'static str,
}

// Public MXFP4 heads from runtime/wan/{gpu-model,flash-model}.mjs.
fn pin(family: Family) -> Pin {
    match family {
        Family::Nano => Pin {
            bytes: 3_530_462_432,
            header: 19_184_864,
            sha256: "36ce093d088dd22895b633231b15a126de621ebe18b4b9d68d5d222734b51b19",
        },
        Family::Flash => Pin {
            bytes: 9_437_354_304,
            header: 19_184_960,
            sha256: "93dcf84e61e6549af0ecdb3f218a8ad85c6e13410ad28ffb0d6078e63e4ebf02",
        },
    }
}

pub fn block(family: Family) -> Block {
    Block {
        id: family.blocks(),
        mixer: MixerKind::Attention,
        ffn: Ffn::Routed,
    }
}

pub fn name(family: Family, key: &str) -> String {
    match key {
        "token_embd.weight" | "output.weight" => key.to_owned(),
        _ => format!("blk.{}.{key}", family.blocks()),
    }
}

/// Use the trunk's validated sparse attention and routed projection shapes.
/// MTP adds ordinary residuals and has no hyper-connection read/write tensors.
pub fn shapes(family: Family) -> Result<Vec<Shape>> {
    let config = family.config();
    let mut all = config.shapes(block(family))?;
    all.retain(|s| {
        !s.name.starts_with("hc_")
            && (family == Family::Nano || s.name != "ffn_pre_exp_norm.weight")
    });
    let e = config.width;
    for (name, k, n) in [
        ("nextn.enorm.weight", e, 1),
        ("nextn.hnorm.weight", e, 1),
        ("nextn.shared_head_norm.weight", e, 1),
        ("nextn.eh_proj.weight", 2 * e, e),
        ("token_embd.weight", e, VOCAB),
        ("output.weight", e, VOCAB),
    ] {
        all.push(Shape {
            name,
            k,
            n,
            m: 1,
            linear: n > 1,
        });
    }
    Ok(all)
}

fn kind(shape: &Shape) -> DType {
    match shape.name {
        "ffn_up_exps.weight" | "ffn_down_exps.weight" => DType::MxFp4,
        "ffn_gate_inp.weight" => DType::F32,
        "indexer.proj.weight" => DType::BF16,
        _ if shape.linear => DType::Q8_0,
        _ => DType::F32,
    }
}

// 03ee533 keeps the calibrated Nano embedding in BF16. The payload
// grows by exactly 262144 * 3072 * (64-34)/32 bytes. Keep the converted
// public test fixture on a separate, qualification-only digest.
const BF16_BYTES: u64 = 4_285_437_152;
const CALIBRATED: &str = "839d3fdb0ddebfb1094908ea9d03aaaddeb1e7343b9027da227b0b0b423211e2";
#[cfg(feature = "qualification")]
const CONVERTED: &str = "5d03089539489b228a717a253cf2f63b3f58eaa8ef3de13abbfab2bab4d283b1";

fn validate(g: &Gguf, family: Family, bf16: bool) -> Result<()> {
    let d = family.config();
    let id = family.blocks();
    let space = if family == Family::Nano {
        "score"
    } else {
        "logit"
    };
    if g.text("general.architecture")? != "nemochonk"
        || g.text("router_bias_space")? != space
        || !g.blocks().eq([id])
    {
        return Err("wrong MTP architecture, router or layer set".into());
    }
    for (key, expected) in [
        ("block_count", id + 1),
        ("nextn_predict_layers", 1),
        ("context_length", 1 << 20),
        ("embedding_length", d.width),
        ("vocab_size", VOCAB),
        ("attention.head_count", d.heads),
        ("attention.head_count_kv", 1),
        ("attention.key_length", d.head_dim),
        ("attention.value_length", d.head_dim),
        ("attention.indexer.head_count", d.index_heads),
        ("attention.indexer.key_length", d.index_dim),
        ("attention.indexer.top_k", d.index_top_k),
        ("feed_forward_length", 0),
        ("expert_count", d.experts),
        ("expert_used_count", d.experts_used),
        ("expert_shared_count", 1),
        ("expert_feed_forward_length", d.expert_width),
        ("moe_latent_size", d.latent),
        ("expert_weights_norm", 1),
        ("expert_gating_func", 2),
    ] {
        if g.value(key, id)? != expected as f64 {
            return Err(format!("wrong MTP geometry for {key}"));
        }
    }
    for (key, expected) in [
        ("attention.layer_norm_rms_epsilon", d.rms_eps),
        ("attention.layer_norm_epsilon", d.norm_eps),
        ("expert_weights_scale", d.expert_scale),
    ] {
        if g.value(key, id)? != f64::from(expected) {
            return Err(format!("wrong MTP coefficient for {key}"));
        }
    }
    let mut bytes = 0u64;
    for shape in shapes(family)? {
        let full = name(family, shape.name);
        let dtype = if bf16 && shape.name == "token_embd.weight" {
            DType::BF16
        } else {
            kind(&shape)
        };
        if g.tensor_shape(&full)? != (dtype, shape.k, shape.n, shape.m) {
            return Err(format!("wrong MTP shape or type for {full}"));
        }
        // Pinned model dimensions are bounded independently of the file.
        bytes += row_bytes(dtype, shape.k)? as u64 * shape.n as u64 * shape.m as u64;
    }
    let p = pin(family);
    let size = if bf16 { BF16_BYTES } else { p.bytes };
    if bytes != size - p.header {
        return Err("incomplete MTP tensor layout".into());
    }
    Ok(())
}

/// Authenticate the complete file before reserving any device memory.
/// Keep the checkpoint immutable until the last tensor has been uploaded.
pub fn open(family: Family, path: &Path) -> Result<Gguf> {
    if path.is_absolute() && Rad::magic(path)? {
        let rad = Rad::open_pinned(path, NANO_IQ8R_SHA256)?;
        return Gguf::from_rad(rad, family)?.mtp();
    }
    let p = pin(family);
    let len = path.metadata().map_err(|_| "missing MTP file")?.len();
    let bf16 = family == Family::Nano && len == BF16_BYTES;
    if !path.is_absolute() || (!bf16 && len != p.bytes) {
        return Err("expected an absolute path to the pinned MTP file".into());
    }
    let digest = if bf16 { CALIBRATED } else { p.sha256 };
    #[cfg(feature = "qualification")]
    let digest = if bf16 && std::env::var("MOENET_BF16_FIXTURE").as_deref() == Ok("1") {
        eprintln!("draft_embedding,converted-public-bf16-fixture");
        CONVERTED
    } else {
        digest
    };
    crate::verify(path, digest)?;
    #[cfg(windows)]
    let gguf = Gguf::open_mapped(path)?;
    #[cfg(not(windows))]
    let gguf = Gguf::open(path)?;
    validate(&gguf, family, bf16)?;
    Ok(gguf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn draft_payloads_match_both_complete_files() -> Result<()> {
        for (family, count, width) in [(Family::Nano, 29, 3072), (Family::Flash, 28, 5632)] {
            let all = shapes(family)?;
            let mut names = BTreeSet::new();
            let mut bytes = 0;
            for s in &all {
                assert!(names.insert(name(family, s.name)));
                assert!(!s.name.starts_with("hc_"));
                bytes += row_bytes(kind(s), s.k)? as u64 * s.n as u64 * s.m as u64;
            }
            if family == Family::Nano {
                let extra =
                    (row_bytes(DType::BF16, width)? - row_bytes(DType::Q8_0, width)?) * VOCAB;
                assert_eq!(pin(family).bytes + extra as u64, BF16_BYTES);
            }
            assert_eq!(names.len(), count);
            assert_eq!(pin(family).bytes, bytes + pin(family).header);
            assert_eq!(
                names.contains(&name(family, "ffn_pre_exp_norm.weight")),
                family == Family::Nano
            );
            for key in ["token_embd.weight", "output.weight", "nextn.eh_proj.weight"] {
                let s = all.iter().find(|s| s.name == key).unwrap();
                let dims = if key.starts_with("nextn.") {
                    (2 * width, width)
                } else {
                    (width, VOCAB)
                };
                assert_eq!((s.k, s.n), dims);
                assert_eq!(kind(s), DType::Q8_0);
            }
        }
        Ok(())
    }

    #[test]
    fn reject_unpinned_or_missing_draft() {
        for family in [Family::Nano, Family::Flash] {
            assert!(open(family, Path::new("mtp.gguf")).is_err());
            assert!(open(family, &std::env::current_exe().unwrap()).is_err());
        }
    }

    #[test]
    #[ignore = "requires pinned Nano and Flash MTP file paths"]
    fn authenticate_draft_checkpoints() -> Result<()> {
        for (family, var) in [
            (Family::Nano, "MOENET_MTP_NANO"),
            (Family::Flash, "MOENET_MTP_FLASH"),
        ] {
            let path = std::env::var_os(var).ok_or_else(|| format!("set {var}"))?;
            let file = open(family, Path::new(&path))?;
            let other = if family == Family::Nano {
                Family::Flash
            } else {
                Family::Nano
            };
            assert!(validate(&file, other, false).is_err());
        }
        Ok(())
    }
}
