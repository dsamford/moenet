//! Full native CPU comparisons. Uses an external process for a pinned
//! mnb backend. Its outputs stop at the final residual, before GGML logits.
use crate::{
    gguf::Gguf,
    load::{self, Limits},
    Family, Options, Result, Target,
};
use std::{env, fs, path::PathBuf, process::Command};

#[test]
#[ignore = "requires full Nano MXFP4, an external native reference and an isolated test directory"]
fn all_native_nano_blocks() -> Result<()> {
    let path = PathBuf::from(env::var_os("MOENET_NANO_MX").expect("MOENET_NANO_MX"));
    let temp = PathBuf::from(env::var_os("MOENET_TEST_DIR").expect("MOENET_TEST_DIR"));
    let adapter = env::var_os("MOENET_BLOCK_ORACLE").expect("MOENET_BLOCK_ORACLE");
    let mut files = vec![Gguf::open(&path)?];
    let limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: 10 << 30,
    };
    let cost = Target::streamed_bytes(Family::Nano, &files, limits)?;
    assert!(Target::streamed_bytes(
        Family::Nano,
        &files,
        Limits {
            max_bytes: cost - 1,
            ..limits
        }
    )
    .is_err());
    let embeddings = load::global(&mut files, "token_embd.weight", 1 << 30)?;
    let tokens = [1usize, 21424];
    let mut x = vec![];
    for token in tokens {
        for v in embeddings.row(0, token)? {
            x.extend([v; 3]);
        }
    }
    drop(embeddings);
    let input = temp.join("mx-rows.bin");
    let output = temp.join("mx-blocks.bin");
    let picks = temp.join("mx-routes.bin");
    let mut bytes = (tokens.len() as u32).to_le_bytes().to_vec();
    bytes.extend(x.iter().flat_map(|v| v.to_le_bytes()));
    fs::write(&input, bytes).map_err(|e| e.to_string())?;
    let status = Command::new(adapter)
        .arg(input)
        .arg(&output)
        .arg(&path)
        .arg(&picks)
        .arg("1")
        .status()
        .map_err(|e| e.to_string())?;
    assert!(status.success());
    let read = |p: PathBuf| -> Result<Vec<u32>> {
        let b = fs::read(p).map_err(|e| e.to_string())?;
        assert_eq!(b.len() % 4, 0);
        Ok(b.chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
            .collect())
    };
    let expected = read(output)?;
    let routes = read(picks)?;
    let mut ids = routes.iter().copied();
    // Two rows can select at most 560 unique pairs across the Nano trunk.
    let cache = 2 << 30;
    let mode = crate::ExpertRead::Resident {
        bytes: cache,
        prefetch: true,
    };
    let peak = Target::streamed_bytes_with(Family::Nano, &files, limits, mode)?;
    let buffered =
        Target::streamed_bytes_with(Family::Nano, &files, limits, crate::ExpertRead::Prefetch)?;
    assert!(buffered > cost);
    assert_eq!(peak, buffered + cache);
    assert!(Target::streamed_bytes_with(
        Family::Nano,
        &files,
        Limits {
            max_bytes: peak - 1,
            ..limits
        },
        mode
    )
    .is_err());
    let mut segment = load::stream_segment(Family::Nano, files, limits, mode)?;
    segment.configure(Options {
        observe: true,
        ..Options::default()
    })?;
    let workers = segment.partition(&(1..=40).collect::<Vec<_>>())?;
    assert_eq!(expected.len(), workers.len() * x.len());
    let mut diffs = 0;
    let mut pairs = 0;
    let mut saved = 0;
    for (i, mut worker) in workers.into_iter().enumerate() {
        let (cold, reads) = crate::profile::measure(|| worker.decode(0, &x));
        let cold = cold?;
        worker.reset();
        let (warm, hits) = crate::profile::measure(|| worker.decode(0, &x));
        x = warm?;
        assert!(x.iter().zip(&cold).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(reads.matrices, 2 * reads.cache_misses);
        assert_eq!(reads.cache_evictions, 0);
        assert_eq!(hits.cache_hits, reads.cache_misses);
        assert_eq!(hits.cache_misses, 0);
        assert_eq!(hits.bytes_read, 0);
        assert_eq!(hits.cache_saved_bytes, reads.bytes_read);
        assert_eq!(hits.cache_bytes, reads.cache_bytes);
        pairs += hits.cache_hits;
        saved += hits.cache_saved_bytes;
        if hits.cache_hits > 0 {
            assert_eq!(hits.cache_bytes, saved);
            assert!(saved <= cache);
        }
        let got = x
            .iter()
            .zip(&expected[i * x.len()..])
            .filter(|(v, e)| v.to_bits() != **e)
            .count();
        if got != 0 {
            eprintln!("block {i} has {got} residual bit differences");
        }
        diffs += got;
        for selection in worker.selections() {
            assert_eq!(ids.next(), Some(i as u32));
            for &id in &selection.ids {
                assert_eq!(ids.next(), Some(id), "block {i}");
            }
        }
    }
    assert_eq!(ids.next(), None);
    assert!((280..=560).contains(&pairs));
    eprintln!("warm replay reused {pairs} expert pairs, avoided {saved} bytes");
    eprintln!(
        "{} residuals, {diffs} mismatches, {} expert IDs",
        expected.len(),
        routes.len() - 28
    );
    assert_eq!(diffs, 0);
    Ok(())
}
