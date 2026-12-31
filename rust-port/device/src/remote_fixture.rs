//! Test-only coordinator with real pinned TLS and disposable listener.
//! The caller supplies the worker queue so the validation-only binary
//! does not need to import the serving entry point.
use super::*;
use std::{
    io::{BufRead, BufReader},
    process::{ChildStdin, ChildStdout, Command, Stdio},
};

pub(crate) fn exercise(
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
    let contract = Contract::new(3, 38, &"ab".repeat(32)).unwrap();
    let input = child.stdout.take().unwrap();
    let output = child.stdin.take().unwrap();
    let worker = std::thread::spawn(move || serve(input, output, contract));
    let io = endpoint.open(contract).unwrap();
    let depth = admit(&io.read().unwrap(), contract, 1048576, 64, 8).unwrap();
    assert_eq!(depth, 4);
    let mut r = Session {
        contract,
        io,
        depth,
        sequence: 0,
        end: 0,
        capacity: 1048576,
        rows: 0,
        rewinds: 0,
    };
    for (pos, n, kept) in [(0, 64, 64), (64, 4, 2), (66, 4, 4)] {
        let mut residual: Vec<f32> = (0..STRIDE * n).map(|i| -(i as f32)).collect();
        let initial = crate::stage::raw(&residual).to_vec();
        let mut taps = vec![];
        r.exchange(pos, &mut residual, Some(&mut taps)).unwrap();
        assert_eq!(crate::stage::raw(&residual), &initial);
        let last = vec![-0.0; kept * wire::WIDTH];
        let state =
            super::super::super::draft::speculate::combine(taps.into_iter(), pos, kept, &last)
                .unwrap();
        assert_eq!(state.len(), kept * 5 * wire::WIDTH);
        for (i, row) in state.chunks_exact(5 * wire::WIDTH).enumerate() {
            for (x, block) in row.chunks_exact(wire::WIDTH).zip([3, 12, 22, 32]) {
                let expected = (block * 1000 + pos + i) as f32;
                assert!(x.iter().all(|&v| v.to_bits() == expected.to_bits()));
            }
            assert!(row[4 * wire::WIDTH..]
                .iter()
                .all(|&v| v.to_bits() == (-0f32).to_bits()));
        }
    }
    assert_eq!((r.rows, r.rewinds, r.end, r.sequence), (72, 2, 70, 6));
    r.io.finish().unwrap();
    worker.join().unwrap().unwrap();
    assert!(
        child.wait().unwrap().success(),
        "{:?}",
        log.collect::<Vec<_>>()
    );
}
