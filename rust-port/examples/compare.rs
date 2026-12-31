//! Compare trace output to a same-length, same-input, unmodified external
//! oracle. Report numerical drift even if the greedy tokens agree.
use std::{
    env,
    fs::File,
    io::{BufReader, Read},
    process::ExitCode,
};
const N: usize = 262144;
fn open(path: &std::ffi::OsStr) -> std::io::Result<(BufReader<File>, u64)> {
    let file = File::open(path)?;
    let n = file.metadata()?.len();
    if n == 0 || !n.is_multiple_of((N * 4) as u64) {
        return Err(std::io::Error::other("invalid logit file length"));
    }
    Ok((BufReader::new(file), n / (4 * N) as u64))
}
fn row(r: &mut impl Read) -> std::io::Result<Vec<f64>> {
    let mut bytes = vec![0; N * 4];
    r.read_exact(&mut bytes)?;
    let values: Vec<_> = bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64)
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(std::io::Error::other("nonfinite logit"));
    }
    Ok(values)
}
fn best(r: &[f64]) -> Vec<usize> {
    let mut idx: Vec<_> = (0..N).collect();
    let cmp = |&i: &usize, &j: &usize| r[j].partial_cmp(&r[i]).unwrap().then(i.cmp(&j));
    idx.select_nth_unstable_by(10, cmp);
    idx.truncate(10);
    idx.sort_unstable_by(cmp);
    idx
}
fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let [reference, candidate] = args.as_slice() else {
        return Err("compare REFERENCE.f32 CANDIDATE.f32".into());
    };
    let (mut a, n) = open(reference)?;
    let (mut b, m) = open(candidate)?;
    if n != m {
        return Err("trace length mismatch".into());
    }
    let mut same = 0;
    println!("row,reference,candidate,ref_margin,ref_loss,top10_overlap,rmse,max_abs,cosine,kl_ref_candidate");
    for t in 0..n {
        let x = row(&mut a)?;
        let y = row(&mut b)?;
        let p = best(&x);
        let q = best(&y);
        let (first, second) = (p[0], q[0]);
        same += u64::from(first == second);
        let hits = p.iter().filter(|i| q.contains(i)).count();
        let mut sq = 0.;
        let mut max = 0f64;
        let mut dot = 0.;
        let mut xx = 0.;
        let mut yy = 0.;
        let (mut sx, mut sy, mut delta) = (0., 0., 0.);
        for (&v, &w) in x.iter().zip(&y) {
            let d = v - w;
            sq += d * d;
            max = max.max(d.abs());
            dot += v * w;
            xx += v * v;
            yy += w * w;
            let (u, z) = (v - x[first], w - y[second]);
            sx += u.exp();
            sy += z.exp();
            delta += u.exp() * (u - z);
        }
        if xx == 0. || yy == 0. {
            return Err("zero logit vector".into());
        }
        println!(
            "{t},{first},{second},{:.7},{:.7},{hits},{:.8},{max:.8},{:.10},{:.10}",
            x[first] - x[p[1]],
            x[first] - x[second],
            (sq / N as f64).sqrt(),
            dot / (xx * yy).sqrt(),
            delta / sx + (sy / sx).ln()
        );
    }
    eprintln!("{same}/{n} greedy decisions agree");
    Ok(if same == n {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(2)
    })
}
