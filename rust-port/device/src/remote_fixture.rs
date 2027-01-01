//! Test-only coordinator with real pinned TLS and disposable listener.
//! The caller supplies the worker queue so the validation-only binary
//! does not need to import the serving entry point.
use super::*;
use std::{
    io::{BufRead, BufReader},
    process::{ChildStdin, ChildStdout, Command, Stdio},
};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Case {
    Full,
    ResidualOnly,
    Int8Taps,
    Int8Both,
    Flash,
    FlashInt8,
}

// Every 32-value block has an exact scale, a signed off-grid input and
// half-way cases. The replacement rows differ from the discarded suffix.
pub(crate) fn tap_row(
    block: usize,
    pos: usize,
    replacement: bool,
    decoded_int8: bool,
) -> impl Iterator<Item = f32> {
    (0..wire::WIDTH).map(move |i| {
        let scale = (1 << ((i / 32 + block + pos) % 4)) as f32;
        let (raw, rounded) = match i % 32 {
            0 => (127., 127.),
            1 => (-3.25, -3.),
            2 => (1.5, 2.),
            3 => (-2.5, -2.),
            4 => (block as f32, block as f32),
            5 => (pos as f32, pos as f32),
            _ => {
                let x = if replacement { -17. } else { 17. };
                (x, x)
            }
        };
        scale * if decoded_int8 { rounded } else { raw }
    })
}

pub(crate) fn exercise(
    case: Case,
    serve: impl FnOnce(ChildStdout, ChildStdin, Contract) -> Result<()> + Send + 'static,
) {
    let config: Value =
        serde_json::from_reader(File::open(std::env::var_os("MOENET_DF_TEST").unwrap()).unwrap())
            .unwrap();
    let mut child = Command::new(config["transport"]["file"].as_str().unwrap())
        .arg(config["listen"].as_str().unwrap())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut log = BufReader::new(child.stderr.take().unwrap()).lines();
    let bound = log.next().unwrap().unwrap();
    let port = bound
        .strip_prefix("moenet_listening,")
        .unwrap()
        .parse::<u16>()
        .unwrap();
    let mut dial = config["dial"].clone();
    dial["address"] = json!(format!("127.0.0.1:{port}"));
    let raw = serde_json::to_vec(&dial).unwrap();
    let link = config["link"].as_str().unwrap();
    File::create_new(link).unwrap().write_all(&raw).unwrap();
    let endpoint:pipe::Endpoint=serde_json::from_value(json!({
        "transport":config["transport"],"link":{"file":link,"sha256":format!("{:x}",Sha256::digest(&raw))},
        "timeout_ms":15000
    })).unwrap();
    let family = match case {
        Case::Flash | Case::FlashInt8 => Family::Flash,
        _ => Family::Nano,
    };
    let residual_only = family == Family::Flash || case == Case::ResidualOnly;
    let int8_taps = matches!(case, Case::Int8Taps | Case::Int8Both);
    let mut contract = Contract::for_family(family, 3, family.blocks() - 2, &"ab".repeat(32))
        .unwrap()
        .with_mode(residual_only, !residual_only)
        .unwrap();
    if int8_taps {
        contract = contract.with_format(wire::FeatureFormat::Int8).unwrap();
    }
    if matches!(case, Case::Int8Both | Case::FlashInt8) {
        contract = contract.with_link(wire::FeatureFormat::Int8).unwrap();
    }
    assert_eq!(contract.mask, if residual_only { 0 } else { 15 });
    let input = child.stdout.take().unwrap();
    let output = child.stdin.take().unwrap();
    let worker = std::thread::spawn(move || serve(input, output, contract));
    let io = endpoint.open(contract).unwrap();
    let (depth, offer) = admit(&io.read().unwrap(), contract, 1048576, Some(64), 2).unwrap();
    assert_eq!(depth, 2);
    let mut r = Session::new(contract, io, depth, offer, 1048576);
    for (pos, n, kept) in [(0, 64, 64), (64, 4, 2), (66, 4, 4)] {
        // Use exact signed INT8 grid values only for the packed residual case.
        let mut residual: Vec<f32> = (0..contract.stride() * n)
            .map(|i| match case {
                Case::Int8Both | Case::FlashInt8 => {
                    let code = if (i / 3) % 32 == 0 {
                        -127.
                    } else {
                        ((i + pos) % 255) as f32 - 127.
                    };
                    code * (1 << (i % 3)) as f32
                }
                _ => -(i as f32),
            })
            .collect();
        let initial = crate::stage::raw(&residual).to_vec();
        let mut taps = vec![];
        if residual_only {
            assert!(r
                .exchange(pos, &mut residual, Some(&mut taps), false)
                .is_err());
            r.exchange(pos, &mut residual, None, false).unwrap();
            assert_eq!(crate::stage::raw(&residual), &initial);
            continue;
        }
        r.exchange(pos, &mut residual, Some(&mut taps), false)
            .unwrap();
        assert_eq!(crate::stage::raw(&residual), &initial);
        let last = vec![-0.0; kept * wire::WIDTH];
        let state =
            super::super::super::draft::speculate::combine(taps.into_iter(), pos, kept, &last)
                .unwrap();
        assert_eq!(state.len(), kept * 5 * wire::WIDTH);
        for (i, row) in state.chunks_exact(5 * wire::WIDTH).enumerate() {
            for (x, block) in row.chunks_exact(wire::WIDTH).zip([3, 12, 22, 32]) {
                let expected = tap_row(block, pos + i, pos == 66, int8_taps);
                assert!(
                    x.iter()
                        .zip(expected)
                        .all(|(v, e)| v.to_bits() == e.to_bits()),
                    "wrong tap at block {block}, row {}",
                    pos + i
                );
            }
            assert!(row[4 * wire::WIDTH..]
                .iter()
                .all(|&v| v.to_bits() == (-0f32).to_bits()));
        }
    }
    // A tile whose features nobody wants comes back without them.
    let mut residual: Vec<f32> = vec![127.; 20 * contract.stride()];
    let initial = residual.clone();
    r.exchange(70, &mut residual, None, true).unwrap();
    assert_eq!(residual, initial);
    let (_, _, sent, received) = r.totals();
    let size = |c: Contract, n| c.reply_size(n).unwrap() as u64;
    let small = size(contract.plain(), 16) + size(contract.plain(), 4);
    let full = 4 * size(contract, 16) + 2 * size(contract, 4);
    assert_eq!(received, READY as u64 + full + small);
    let request = |n| contract.request_size(n).unwrap() as u64;
    assert_eq!(sent, 5 * request(16) + 3 * request(4) + 16);
    assert_eq!((r.rows, r.rewinds, r.end, r.sequence), (92, 2, 90, 9));
    r.io.finish().unwrap();
    worker.join().unwrap().unwrap();
    assert!(
        child.wait().unwrap().success(),
        "{:?}",
        log.collect::<Vec<_>>()
    );
    // The next case binds a new listener and pins a new dial plan.
    std::fs::remove_file(link).unwrap();
}
