use super::*;

#[test]
fn capacity_is_opt_in_and_never_extends_the_checkpoint() {
    for (family, name, count) in [(Family::Nano, "nano", 1), (Family::Flash, "flash", 3)] {
        let shards = vec![serde_json::json!({"file":"pinned","sha256":"digest"}); count];
        let mut plan: Plan = serde_json::from_value(serde_json::json!({
            "family":name,"tile":4096,"tokens":[1,2],"shards":shards,
            "stages":[{"first":0,"end":4,"expert_slots":7,
                "device":{"backend":"cuda","product":"GPU","index":0,"budget_mib":8192}}]
        }))
        .unwrap();
        assert_eq!(plan.capacity, 4096);
        plan.tokens.resize(4097, 0);
        assert!(topology(&plan, family).is_err());
        plan.capacity = 4097;
        assert!(topology(&plan, family).is_ok());
        plan.capacity = 1 << 20;
        plan.tokens.resize(plan.capacity, 262143);
        assert!(topology(&plan, family).is_ok());
        plan.tokens.push(0);
        assert!(topology(&plan, family).is_err());
        plan.capacity += 1;
        assert!(topology(&plan, family).is_err());
        for n in [0, 4095, 1048577, usize::MAX] {
            assert_eq!(device_bounds::context(n, 1), None);
        }
        for tile in [1, 16, 256, 257, 4096] {
            assert_eq!(
                device_bounds::context(1048576, tile),
                Some((1048576, tile.min(256)))
            );
        }
        for tile in [0, 4097, u32::MAX] {
            assert_eq!(device_bounds::context(1048576, tile), None);
        }
    }
}

#[test]
fn residual_tiles_replay_the_same_order_across_short_reads() -> Result<()> {
    let root = std::env::var_os("MOENET_TEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let path = root.join(format!("moenet-tiles-{}.bin", std::process::id()));
    let x: Vec<_> = (0..4099 * 3).map(|i| (i as f32 - 77.0) * 0.25).collect();
    let bytes: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut file = File::create_new(&path).map_err(|e| e.to_string())?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    drop(file);
    let mut source = Source::Residual(File::open(&path).map_err(|e| e.to_string())?);
    let mut out = Vec::new();
    for width in [2048, 31] {
        if let Source::Residual(f) = &mut source {
            std::io::Seek::rewind(f).map_err(|e| e.to_string())?;
        }
        for expected in x.chunks(width * 3) {
            source.tile(&vec![0; expected.len() / 3], 3, 3, &mut out)?;
            assert_eq!(out, expected);
        }
        assert!(source.tile(&[0], 3, 3, &mut out).is_err());
    }
    drop(source);
    std::fs::remove_file(path).map_err(|e| e.to_string())?;
    Ok(())
}
