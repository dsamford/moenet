use super::*;

#[test]
fn flash_automatic_paging_keeps_full_residency_and_overrides() {
    for slots in [0, 1, 64, 511, 512, 513] {
        for selected in [true, false] {
            for baseline in [true, false] {
                for explicit in [true, false] {
                    for store in [0, 1, 65536] {
                        let want = selected
                            && !baseline
                            && !explicit
                            && (1..512).contains(&slots)
                            && store == 0;
                        assert_eq!(
                            upload_bounds::flash_defaults(
                                selected, baseline, explicit, slots, store
                            ),
                            want
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn heat_is_bounded_decays_and_rejects_bad_routes() -> Result<()> {
    let mut heat = [0; 512];
    for _ in 0..120 {
        observe(&mut heat, &[34; 512], Decay::Fast)?;
    }
    assert!((65_000..=65_280).contains(&heat[34]));
    assert_eq!(heat[33], 0);
    let before = heat;
    assert!(observe(&mut heat, &[0, ABSENT], Decay::Fast).is_err());
    assert_eq!(before, heat);
    for _ in 0..100 {
        observe(&mut heat, &[33], Decay::Fast)?;
    }
    assert_eq!(heat[34], 0);
    assert_ne!(heat[33], 0);
    Ok(())
}

#[test]
fn transient_admission_preserves_a_hot_owner_and_rejects_cross_layer_candidates() -> Result<()> {
    // 42 slots give two layers one persistent slot each and a 40-slot tail.
    let mut cache = Cache::new(42)?;
    let mut heat = [0; 512];
    heat[10] = 90;
    heat[11] = 15;
    cache.activate(2, 0)?;
    cache.submit(&[10], Some(&heat), |_, _| Ok(()))?;
    cache.activate(2, 1)?;
    cache.submit(&[11], Some(&heat), |_, _| Ok(()))?;
    cache.activate(2, 0)?;
    cache.submit(&[11], Some(&heat), |fills, _| {
        assert_eq!(fills.len(), 1);
        assert!(fills[0].1 >= 2);
        Ok(())
    })?;
    assert_eq!(cache.tags[..2], [10, 11]);
    cache.activate(2, 0)?;
    cache.submit(&[10], Some(&heat), |fills, _| {
        assert!(fills.is_empty());
        Ok(())
    })?;
    for (front, back, expected) in [
        (0, 41, Some(41)),
        (0, 1, Some(0)),
        (1, 41, None),
        (42, 42, None),
    ] {
        assert_eq!(
            upload_bounds::spill_choice(0, 1, 2, 42, front, back, true),
            expected
        );
    }
    // Saturate and wrap the transient tail, then simulate a failed pair.
    let ids: Vec<_> = (0..512).collect();
    cache.submit(&ids, Some(&heat), |fills, _| {
        assert!(fills.iter().all(|&(_, s)| s != 1));
        Ok(())
    })?;
    assert_eq!(cache.tags[1], 11);
    assert!(cache
        .submit(&[10], Some(&heat), |_, _| Err("stop".into()))
        .is_err());
    assert!(cache.tags.iter().all(|&id| id == ABSENT));
    Ok(())
}

#[test]
fn hot_sweeps_and_decode_return_every_job_to_its_layer_and_slot() -> Result<()> {
    let mut pool = Cache::new(128)?;
    let mut owners = [Cache::new(3)?, Cache::new(3)?];
    let mut heat = [[0; 512]; 2];
    let mut private = [vec![None; 3], vec![None; 3]];
    let mut shared = vec![None; 128];
    for cycle in 0..4 {
        for sweep in [true, false] {
            for owner in 0..2 {
                if sweep {
                    pool.window = None;
                    pool.tags.fill(ABSENT);
                }
                for rows in [1, 4, 16, 64, 3, 1] {
                    let ids: Vec<u32> = (0..rows * 10)
                        .map(|j| {
                            if j % 4 == 0 {
                                7
                            } else {
                                (j * 71 + cycle * 13 + owner as u32 * 5) % 512
                            }
                        })
                        .collect();
                    let retained = if sweep {
                        &pool.tags[..]
                    } else {
                        pool.activate(2, owner)?;
                        let (a, b, _) = pool.window.unwrap();
                        &pool.tags[a..b]
                    };
                    let scores = &mut heat[owner];
                    observe(scores, &ids, Decay::Fast)?;
                    let own = &mut owners[owner];
                    let [kept, rest] = partition(&ids, &own.tags, retained, Some(scores))?
                        .unwrap_or_else(|| {
                            [
                                Jobs {
                                    ids: ids.clone(),
                                    indices: (0..ids.len()).collect(),
                                },
                                Jobs::default(),
                            ]
                        });
                    let mut seen = vec![false; ids.len()];
                    for (cache, mem, jobs) in [
                        (&mut *own, &mut private[owner], kept),
                        (&mut pool, &mut shared, rest),
                    ] {
                        if jobs.ids.is_empty() {
                            continue;
                        }
                        cache.submit(&jobs.ids, Some(scores), |fills, map| {
                            for &(id, slot) in fills {
                                mem[slot as usize] = Some((owner, id as u32));
                            }
                            for (&job, bytes) in jobs.indices.iter().zip(map.chunks_exact(4)) {
                                let slot = u32::from_le_bytes(bytes.try_into().unwrap());
                                if slot != ABSENT {
                                    assert!(!std::mem::replace(&mut seen[job], true));
                                    assert_eq!(mem[slot as usize], Some((owner, ids[job])));
                                }
                            }
                            Ok(())
                        })?;
                    }
                    assert!(seen.into_iter().all(|v| v));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn spill_windows_keep_only_their_own_pairs_across_calls() -> Result<()> {
    for (slots, layers) in [(1, 2), (40, 36), (41, 1), (128, 2), (512, 36)] {
        let mut c = Cache::new(slots)?;
        let mut memory = vec![None; slots];
        let mut last_end = 0;
        for owner in 0..layers {
            let (first, end, tail) = upload_bounds::spill_window(slots, layers, owner).unwrap();
            assert_eq!(first, last_end);
            assert!(end <= tail && tail < slots);
            last_end = end;
        }
        for round in 0..4 {
            for owner in 0..layers {
                c.activate(layers, owner)?;
                // Repeated numeric IDs have different weights on each layer.
                let n = [8, 8, 160, 17][round];
                let ids: Vec<_> = (0..n).map(|i| (i * 7) % 111).collect();
                let mut seen = vec![false; ids.len()];
                let before = c.hits;
                c.submit(&ids, None, |fills, map| {
                    for &(id, slot) in fills {
                        memory[slot as usize] = Some((owner, id as u32));
                    }
                    for (i, slot) in map.chunks_exact(4).enumerate() {
                        let s = u32::from_le_bytes(slot.try_into().unwrap());
                        if s != ABSENT {
                            assert_eq!(memory[s as usize], Some((owner, ids[i])));
                            assert!(!std::mem::replace(&mut seen[i], true));
                        }
                    }
                    Ok(())
                })?;
                assert!(seen.into_iter().all(|v| v));
                if round == 1 {
                    assert_eq!(
                        c.hits - before,
                        ((slots.saturating_sub(40) / layers).min(8)) as u64
                    );
                }
            }
        }
    }
    assert_eq!(upload_bounds::spill_window(512, 0, 0), None);
    assert_eq!(upload_bounds::spill_window(512, 36, 36), None);
    Ok(())
}

#[test]
fn spill_prioritizes_hits_and_preserves_all_job_ordinals() -> Result<()> {
    assert!(partition(&[512, 1], &[0], &[], None).is_err());
    assert!(partition(&[7, 7, 7], &[ABSENT], &[], None)?.is_none());
    let [a, b] = partition(&[7, 7], &[ABSENT, ABSENT], &[7], None)?.unwrap();
    assert!(a.ids.is_empty());
    assert_eq!(b.indices, [0, 1]);
    let [a, b] = partition(&[3, 2, 2, 3, 1, 4, 2], &[4, ABSENT], &[], None)?.unwrap();
    assert_eq!(a.ids, [2, 2, 4, 2]);
    assert_eq!(b.ids, [3, 3, 1]);
    for persistent in [1, 3, 64, 128] {
        for extra in [1, 8, 128, 512] {
            let mut local = Cache::new(persistent)?;
            let mut temporary = Cache::new(extra)?;
            for seed in [2, 67, 2, 197, 0] {
                let ids: Vec<_> = (0..560).map(|n| (n * 37 + seed + n / 7) % 512).collect();
                let [kept, spill] = partition(&ids, &local.tags, &[], None)?.unwrap();
                let mut seen = vec![false; ids.len()];
                temporary.tags.fill(ABSENT);
                for (jobs, cache) in [(kept, &mut local), (spill, &mut temporary)] {
                    let mut physical = cache.tags.clone();
                    cache.submit(&jobs.ids, None, |fills, map| {
                        for &(id, slot) in fills {
                            physical[slot as usize] = id as u32;
                        }
                        for (&job, bytes) in jobs.indices.iter().zip(map.chunks_exact(4)) {
                            let slot = u32::from_le_bytes(bytes.try_into().unwrap());
                            if slot != ABSENT {
                                assert!(!std::mem::replace(&mut seen[job], true));
                                assert_eq!(physical[slot as usize], ids[job]);
                            }
                        }
                        Ok(())
                    })?;
                }
                assert!(seen.into_iter().all(|s| s));
            }
        }
    }
    Ok(())
}

#[test]
fn cuda_lanes_and_pools_charge_complete_experts_only() {
    for pair in [3_342_336u64, 11_698_176] {
        for slots in 1..=512 {
            assert_eq!(
                upload_bounds::pool_bytes(pair * 512, slots),
                Some(pair * slots as u64)
            );
        }
        assert_eq!(upload_bounds::pool_bytes(pair * 512 - 1, 2), None);
    }
    for slots in [0, 513, usize::MAX] {
        assert_eq!(upload_bounds::pool_bytes(512, slots), None);
    }
    for lane in [0, 1] {
        assert_eq!(
            upload_bounds::dma_lane(1, 9, 10, 16, lane),
            Some(1 + lane as u32 * 4)
        );
        assert_eq!(upload_bounds::dma_lane(1, 9, 10, 17, lane), None);
        assert_eq!(upload_bounds::dma_lane(1, 9, 11, 16, lane), None);
        assert_eq!(upload_bounds::dma_lane(1, 9, 10, usize::MAX, lane), None);
    }
    assert_eq!(upload_bounds::dma_lane(1, 9, 10, 16, 2), None);
}

#[test]
fn waves_cover_each_job_once_and_reuse_all_active_hits() -> Result<()> {
    for slots in [1, 7, 10, 27, 128, 511, 512] {
        let mut cache = Cache::new(slots)?;
        let mut pairs = vec![ABSENT; slots];
        for rows in [1usize, 16, 17, 256, 512, 3, 1] {
            let ids: Vec<_> = (0..rows * 10)
                .map(|j| ((j * 197 + j / 71 + rows) % 512) as u32)
                .collect();
            let expected: BTreeSet<_> = ids.iter().copied().collect();
            let misses = expected.iter().filter(|id| !pairs.contains(id)).count();
            let mut filled = BTreeSet::new();
            let mut products = vec![None; ids.len()];
            let before = cache.waves;
            cache.submit(&ids, None, |uploads, mapped| {
                for &(id, slot) in uploads {
                    assert!(filled.insert(id));
                    pairs[slot as usize] = id as u32;
                }
                for (j, bytes) in mapped.chunks_exact(4).enumerate() {
                    let slot = u32::from_le_bytes(bytes.try_into().unwrap());
                    if slot != ABSENT {
                        assert!(products[j].replace(pairs[slot as usize]).is_none());
                    }
                }
                Ok(())
            })?;
            assert_eq!(products, ids.iter().map(|&v| Some(v)).collect::<Vec<_>>());
            assert_eq!(pairs, cache.tags);
            assert_eq!(misses, filled.len());
            assert_eq!(cache.waves - before, expected.len().div_ceil(slots) as u64);
        }
    }
    Ok(())
}

#[test]
fn invalid_ids_fail_before_upload_and_partial_pairs_are_invalidated() -> Result<()> {
    assert!(Cache::new(0).is_err() && Cache::new(513).is_err());
    let mut cache = Cache::new(2)?;
    cache.submit(&[0, 1, 0], None, |_, _| Ok(()))?;
    cache.submit(&[2], None, |fills, _| {
        assert_eq!(fills.len(), 1);
        Ok(())
    })?;
    assert!(cache.tags.contains(&0) && cache.tags.contains(&2));
    for bad in [&[][..], &[1, 512], &[3, ABSENT]] {
        assert!(cache.submit(bad, None, |_, _| panic!()).is_err());
    }
    assert_eq!(cache.clock, 4);
    assert!(cache
        .submit(&[0, 3], None, |_, _| Err("down upload".into()))
        .is_err());
    assert_eq!(cache.tags, [ABSENT, ABSENT]);
    cache.submit(&[0, 3], None, |fills, _| {
        assert_eq!(fills.len(), 2);
        Ok(())
    })?;
    assert_eq!(upload_bounds::wave_slot(0, 1, &[0, 3]), None);
    assert_eq!(upload_bounds::wave_slot(0, ABSENT, &[0, 3]), Some(ABSENT));
    Ok(())
}

#[test]
fn runtime_pack_is_disjoint_from_all_live_ffn_buffers() -> Result<()> {
    for f in [Family::Nano, Family::Flash] {
        for max_rows in [1, 16, 17, 256, 512] {
            let s = layout(
                0..0,
                f,
                Limits {
                    capacity: 1048576,
                    max_rows,
                    max_rollback: 7,
                    max_bytes: u64::MAX,
                },
            )?
            .s;
            let room = upload_bounds::paging_room(s.partials, s.partial_words, s.products).unwrap();
            assert_eq!(
                upload_bounds::paging_room(s.partials, s.partial_words + 1, s.products),
                None
            );
            let d = f.config();
            for (base, width) in [
                (s.residual, d.width * 3),
                (s.y, d.width),
                (s.latent, d.latent),
                (s.ids, 10),
                (s.probs, 10),
                (s.hidden, d.expert_width * 10),
            ] {
                assert!(base as usize + width * max_rows <= s.partials as usize);
            }
            assert!(room >= d.expert_width / 32 * 544);
            assert!(s.partials as usize * 4 + room <= s.products as usize * 4);
            // One tile of 64 columns of every matrix, for the dot kernels.
            for id in 0..f.blocks() {
                for t in d.shapes(f.block(id)?)? {
                    if t.linear && dot::fits(t.k, t.n) {
                        assert!(t.k / 32 * 64 * 34 <= s.products as usize * 4, "{}", t.name);
                    }
                }
            }
        }
    }
    Ok(())
}

/// Small real GGUF file with independent up/down banks and nontrivial
/// per-expert data. Test the production bank reader after the directory
/// has been dropped, including a later hit and forced evictions.
fn fixture(kind: u32) -> Result<(Gguf, std::path::PathBuf)> {
    use std::io::Write;
    let root = std::env::var_os("MOENET_TEST_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let path = root.join(format!(
        "moenet-resident-{}-{:?}-{kind}.gguf",
        std::process::id(),
        std::thread::current().id()
    ));
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    let block = match kind {
        39 => 17,
        8 => 34,
        _ => 64,
    };
    let size = 512 * 64 * 2 * block;
    for (index, name) in [UP, DOWN].into_iter().enumerate() {
        bytes.extend((name.len() as u64).to_le_bytes());
        bytes.extend(name.as_bytes());
        bytes.extend(3u32.to_le_bytes());
        for dim in [64u64, 64, 512] {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(kind.to_le_bytes());
        bytes.extend(((size * index) as u64).to_le_bytes());
    }
    let start = bytes.len().next_multiple_of(32);
    bytes.resize(start + 2 * size, 0);
    let mut seed = 937u32;
    for chunk in bytes[start..].chunks_exact_mut(block) {
        for b in chunk.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        match kind {
            39 => chunk[0] = 121 + (chunk[0] % 4),
            8 => chunk[..2].copy_from_slice(&0x2000u16.to_le_bytes()),
            _ => {
                for v in chunk.chunks_exact_mut(2) {
                    v[1] = 0x28 | (v[1] & 0x83);
                }
            }
        }
    }
    let mut file = std::fs::File::create_new(&path).map_err(|e| e.to_string())?;
    file.write_all(&bytes).map_err(|e| e.to_string())?;
    drop(file);
    #[cfg(windows)]
    let gguf = Gguf::open_mapped(&path)?;
    #[cfg(not(windows))]
    let gguf = Gguf::open(&path)?;
    Ok((gguf, path))
}

#[test]
fn paged_source_matches_eager_encoded_bytes() -> Result<()> {
    for kind in [8, 39, 1] {
        let (mut file, path) = fixture(kind)?;
        let full = file.load_tensor(UP, u64::MAX)?;
        let bank = file.device_bank(UP)?;
        drop(file);
        let size = full.encoded().len() / 512;
        let mut scratch = Vec::new();
        for i in [511, 13, 0, 121, 511] {
            assert_eq!(
                bank.encoded(i, &mut scratch)?,
                &full.encoded()[i * size..(i + 1) * size]
            );
        }
        assert!(bank.encoded(512, &mut scratch).is_err());
        drop((bank, full));
        std::fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[test]
#[ignore = "requires an available native GPU"]
fn native_resident_experts() -> Result<()> {
    let backend = std::env::var("MOENET_TEST_BACKEND").unwrap_or_else(|_| "cuda".into());
    let index = std::env::var("MOENET_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid ordinal")?;
    let mut gpu = Gpu::open(&backend, index)?;
    let accelerated = gpu.select_path("auto")?;
    eprintln!(
        "resident experts on {} accelerated={accelerated}",
        gpu.name()
    );
    let plan = layout(
        0..0,
        Family::Nano,
        Limits {
            capacity: 4096,
            max_rows: 17,
            max_rollback: 7,
            max_bytes: u64::MAX,
        },
    )?;
    let s = plan.s;
    let arena = gpu.alloc(plan.words as usize * 4)?;
    let dummy = gpu.alloc(4)?;
    let mut e = Engine {
        gpu,
        arena,
        dummy,
        s,
        taps: None,
        ggml: false,
        dispatches: 0,
        shared_from: 0,
        fusion: Default::default(),
        chain: None,
        carry: Default::default(),
        fed: None,
        pool: None,
        matrix: false,
    };
    for kind in [8, 39, 1] {
        let (mut file, path) = fixture(kind)?;
        for matrix in [false, true] {
            if matrix && !accelerated {
                continue;
            }
            e.matrix = matrix;
            let mut pager = Resident::new(11)?;
            let mut full = Vec::new();
            for name in [UP, DOWN] {
                let shape = Shape {
                    name,
                    k: 64,
                    n: 64,
                    m: 512,
                    linear: true,
                };
                pager.add(&mut e, &file, name, &shape)?;
                full.push(e.upload(
                    &shape,
                    kind,
                    file.load_tensor(name, u64::MAX)?.encoded(),
                    None,
                )?);
            }
            for rows in [1u32, 1, 16, 17, 3] {
                let ids: Vec<_> = (0..rows * 10)
                    .flat_map(|j| ((j * 37 + 503) % if rows == 1 { 512 } else { 29 }).to_le_bytes())
                    .collect();
                let latent: Vec<_> = (0..rows * 64)
                    .map(|i| ((i * 137 % 89) as f32 - 38.0) / 32.0)
                    .collect();
                e.gpu.write(arena, s.latent as usize * 4, raw(&latent))?;
                e.gpu.write(arena, s.ids as usize * 4, &ids)?;
                e.experts(&full[0], &full[1], rows)?;
                let mut expected = vec![0; rows as usize * 10 * 64 * 4];
                e.gpu
                    .read_output(arena, s.products as usize * 4, &mut expected)?;
                assert!(expected.iter().any(|&v| v != 0));
                let mut actual = vec![0xa5; expected.len()];
                e.gpu.write(arena, s.products as usize * 4, &actual)?;
                pager.run(&mut e, rows)?;
                e.gpu
                    .read_output(arena, s.products as usize * 4, &mut actual)?;
                if let Some(i) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
                    panic!("kind={kind} matrix={matrix} rows={rows} mismatch at byte {i}");
                }
            }
            assert!(pager.cache.borrow().hits >= 10);
        }
        drop(file);
        std::fs::remove_file(path).map_err(|e| e.to_string())?;
    }
    e.gpu.finish()
}

/// Only headers are read. The refusal comes before a card is opened.
#[test]
#[ignore = "needs MOENET_RAD"]
fn paging_refuses_a_rad_file() -> Result<()> {
    let path = std::env::var_os("MOENET_RAD").ok_or("set MOENET_RAD")?;
    let rad = moenet_reference::rad::Rad::open(std::path::Path::new(&path))?;
    let files = [Gguf::from_rad(rad, Family::Nano)?];
    let limits = Limits {
        capacity: 4096,
        max_rows: 16,
        max_rollback: 7,
        max_bytes: u64::MAX,
    };
    let mut stage: Stage = serde_json::from_value(serde_json::json!({"first": 3, "end": 4,
        "device": {"backend": "cuda", "product": "GPU", "index": 0, "budget_mib": 30000}}))
    .map_err(|e| e.to_string())?;
    preflight(&stage, Family::Nano, &files, limits)?;
    for slots in [1, 64, 512] {
        stage.expert_slots = Some(slots);
        let e = preflight(&stage, Family::Nano, &files, limits).unwrap_err();
        assert!(e.contains(".rad files") && e.contains("MXFP4 GGUF"), "{e}");
    }
    Ok(())
}
