//! Real worker admission, framing, queue and reply slicing. Only the GPU
//! computation is replaced with an identity function.
use super::*;
use serde_json::{json, Value};
use stage::remote_wire::{Batch as Taps, FeatureFormat, FLAG};

const PIN: &str = "d990803b19a35f69d337f408883a43da5a51e9c5f430ed78024e205febe92b2e";

fn plan() -> Value {
    json!({
        "family":"flash", "target_sha256":PIN, "residual_only":true,
        "shards":[{"file":"a","sha256":"00".repeat(32)},
                  {"file":"b","sha256":"11".repeat(32)},
                  {"file":"c","sha256":"FF".repeat(32)}],
        "stage":{"first":3,"end":50,"device":{"backend":"hip","index":0,"product":"GPU","budget_mib":9000}},
        "capacity":1048576,"rows":16,"rollback":7,"network":"wan","depth":"auto",
        "prefillWindowRows":2048,"available_bytes":1u64<<36,"peers":[{"v":1,"rows":2048}]
    })
}

fn admit(plan: Value) -> Result<Settings> {
    let a: Admission = serde_json::from_value(plan).map_err(|e| e.to_string())?;
    let (f, _, s, _) = a.negotiate(2048)?;
    if let Some(kind) = a.attention {
        a.attention_fits(kind, f, s.remote)?;
    }
    Ok(s)
}

#[test]
fn binds_all_three_pins_and_requires_explicit_residuals() -> Result<()> {
    let s = admit(plan())?;
    let c = s.remote.unwrap();
    assert_eq!((c.layers(), s.stride, c.mask), (36, 3 * 5632, 0));
    assert!(c.residual_only && c.packed());
    let mut lan = plan();
    lan["network"] = "lan".into();
    assert!(!admit(lan.clone())?.remote.unwrap().packed());
    lan["link_format"] = "int8".into();
    assert!(admit(lan)?.remote.unwrap().packed());
    let mut control = plan();
    control["link_format"] = "float32".into();
    assert!(!admit(control)?.remote.unwrap().packed());
    assert_eq!(c.hello(0, 128)[..4], *b"DFR2");
    for i in 0..3 {
        let mut changed = plan();
        changed["shards"][i]["sha256"] = "cc".repeat(32).into();
        assert!(admit(changed).is_err());
    }
    let mut reversed = plan();
    reversed["shards"].as_array_mut().unwrap().reverse();
    assert!(admit(reversed).is_err());
    for (key, bad) in [
        ("target_sha256", Value::Null),
        ("dflash2_target_sha256", json!(PIN)),
        ("residual_only", json!(false)),
        ("feature_format", json!("int8")),
        ("attention", json!("precise")),
        ("local_slots", json!(true)),
        ("stream_marks", json!(true)),
        ("cross_batch", json!(true)),
        ("rows", json!(8)),
        ("rollback", json!(3)),
        ("depth", json!(1)),
        ("tile_rows", json!(48)),
    ] {
        let mut other = plan();
        other[key] = bad;
        assert!(admit(other).is_err(), "{key}");
    }
    let mut old = plan();
    old["target_sha256"] = Value::Null;
    old["dflash2_target_sha256"] = PIN.into();
    assert!(admit(old).is_err());
    // One file per routed unit. The unit starting at 5 owns block
    // 6 too, so the boundary is 7, not 6.
    let mut partial = plan();
    partial["layer_files"] = true.into();
    partial["stage"]["end"] = 7.into();
    assert_eq!(admit(partial.clone())?.remote.unwrap().layers(), 3);
    partial["stage"]["end"] = 6.into();
    assert!(admit(partial).is_err());
    Ok(())
}

#[test]
fn prices_two_expanded_tiles_before_offering_join() -> Result<()> {
    let mut v = plan();
    v["tile_rows"] = 1024.into();
    assert_eq!(admit(v.clone())?.cap, 1024);
    v["link_format"] = "int8".into();
    // 16 MiB for queues at 1/16 of the available host memory.
    v["available_bytes"] = (256u64 << 20).into();
    let s = admit(v.clone())?;
    assert_eq!(s.cap, 16);
    assert!(s.remote.unwrap().packed());
    v["available_bytes"] = (512u64 << 20).into();
    assert_eq!(admit(v.clone())?.cap, 32);
    v["link_format"] = "float32".into();
    assert_eq!(admit(v.clone())?.cap, 32);
    v["available_bytes"] = (128u64 << 20).into();
    assert!(admit(v).is_err());
    Ok(())
}

#[test]
fn truncated_last_frame_never_starts_a_partial_tile() -> Result<()> {
    for format in ["float32", "int8"] {
        let mut plan = plan();
        plan["link_format"] = format.into();
        let mut s = admit(plan)?;
        let c = s.remote.unwrap();
        s.offer = Some(control::Offer {
            tile: 32,
            slots: 0,
            chunks: 0,
            precise: false,
        });
        let mut stream = Control::Tile {
            rows: 17,
            plain: false,
        }
        .bytes(1);
        for (seq, pos, n) in [(2, 0, 16), (3, 16, 1)] {
            stream.extend(c.header(seq, pos, n)?);
            c.write_residual(&mut stream, &vec![0.; n as usize * c.stride()])?;
        }
        stream.pop();
        let out = Capture::default();
        let result = queue::serve(
            s,
            2,
            Cursor::new(stream),
            out.clone(),
            queue::Links::default(),
            |_| panic!("partial Flash tile dispatched"),
        );
        assert!(result.is_err());
        assert!(out.0.lock().unwrap().is_empty());
    }
    Ok(())
}

#[test]
fn joined_residual_frames_keep_every_stream_and_rollback_position() -> Result<()> {
    for packed in [false, true] {
        let mut v = plan();
        v["link_format"] = if packed { "int8" } else { "float32" }.into();
        let mut s = admit(v)?;
        let c = s.remote.unwrap();
        assert_eq!(c.feature_format, FeatureFormat::Float32);
        assert_eq!(c.packed(), packed);
        let stride = c.stride();
        let row_bytes = stride * if packed { 9 } else { 32 } / 8;
        assert_eq!(c.request_size(16)?, 16 + 16 * row_bytes);
        s.flags = FLAG;
        assert_eq!(s.ready(c.family, c.layers(), 1)[..4], *b"RDG4");
        s.offer = Some(control::Offer {
            tile: 64,
            slots: 1,
            chunks: 0,
            precise: false,
        });
        s.cap = 16;
        // Every INT8 group has a representable peak and distinct lane
        // values. The second quantization therefore keeps all its bytes.
        let row = |seq: u32, rows: u32| -> Vec<f32> {
            (0..rows as usize * stride)
                .map(|i| {
                    let channel = i / 3;
                    let lane = i % 3;
                    if packed {
                        let value = if channel % 32 == 0 {
                            127
                        } else {
                            ((channel + seq as usize + 17 * lane) % 253) as i32 - 126
                        };
                        value as f32 * (1 << lane) as f32
                    } else {
                        f32::from_bits(0x3f00_0000 + (seq << 19) + i as u32)
                    }
                })
                .collect()
        };
        let mut stream = Control::Tile {
            rows: 37,
            plain: false,
        }
        .bytes(1);
        let frames = [
            (2, 0, 16),
            (3, 16, 16),
            (4, 32, 5),
            (6, 37, 4),
            (7, 38, 2),
            (9, 37, 1),
            (11, 0, 1),
        ];
        let mut source = vec![];
        for (seq, pos, rows) in frames {
            match seq {
                6 => stream.extend(Control::Save { slot: 0, pos: 37 }.bytes(5)),
                9 => stream.extend(Control::Restore { slot: 0, pos: 37 }.bytes(8)),
                11 => stream.extend(Control::Drop { slot: 0 }.bytes(10)),
                _ => (),
            }
            let values = row(seq, rows);
            stream.extend(c.header(seq, pos, rows)?);
            c.write_residual(&mut stream, &values)?;
            source.extend(values);
        }
        let out = Capture::default();
        let mut seen = vec![];
        let mut start = 0;
        queue::serve(
            s,
            2,
            Cursor::new(stream),
            out.clone(),
            queue::Links::default(),
            |job| {
                let queue::Job::Rows(f, x) = job else {
                    return Ok((vec![], None));
                };
                let rows = (x.len() / stride) as u32;
                assert_eq!(x, &source[start..start + x.len()]);
                start += x.len();
                seen.push((f.action, f.pos, rows));
                let taps = Taps::capture(c, f.pos, rows, vec![])?;
                Ok((x.to_vec(), Some(queue::Extra::Taps(taps))))
            },
        )?;
        assert_eq!(
            seen,
            [
                (Action::Reset, 0, 37),
                (Action::Append, 37, 4),
                (Action::Rewind, 38, 2),
                (Action::Append, 37, 1),
                (Action::Reset, 0, 1),
            ]
        );
        assert_eq!(start, source.len());
        let output = out.0.lock().unwrap();
        let mut tail = output.as_slice();
        for (seq, pos, rows) in frames {
            let (reply, next) = tail.split_at(c.reply_size(rows)?);
            let (values, taps) = c.parse(reply, seq, pos, rows)?;
            assert!(taps.is_empty());
            assert_eq!(values, row(seq, rows));
            tail = next;
        }
        assert!(tail.is_empty());
    }
    Ok(())
}

#[test]
fn several_cards_share_one_pinned_contract() -> Result<()> {
    let mut v = plan();
    v["stage"]["end"] = 15.into();
    let card = |first: u32, end: u32, index: u32| json!({"first":first,"end":end,"device":{"backend":"hip","index":index,"product":"GPU","budget_mib":9000}});
    v["more"] = json!([card(15, 28, 1), card(28, 50, 2)]);
    v["host_cards"] = 3.into();
    let c = admit(v.clone())?.remote.unwrap();
    assert_eq!((c.first, c.end, c.layers()), (3, 50, 36));
    // A gap, and a cut inside the group of 13 and 14.
    let mut gap = v.clone();
    gap["more"][0]["first"] = 16.into();
    assert!(admit(gap).is_err());
    let mut inside = v.clone();
    inside["stage"]["end"] = 14.into();
    inside["more"][0]["first"] = 14.into();
    assert!(admit(inside).is_err());
    // Without a pin nobody checks what the cards answer.
    v["target_sha256"] = Value::Null;
    v["residual_only"] = false.into();
    v["network"] = "lan".into();
    assert!(admit(v).is_err());
    Ok(())
}
