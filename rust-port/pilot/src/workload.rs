//! Performance evidence lives outside the quality books and never awards credit.
use super::*;
use client::replay::{invoke, shape, valid_ids};

fn prepare(text: &str, label: &str, output: &str) -> R<Value> {
    let (n, cap) = shape(label)?;
    let text = fs::read_to_string(text).map_err(|e| e.to_string())?;
    let ids = engine::vocabulary()?.encode(text.trim_start_matches('\u{feff}'), true, false)?;
    ensure(
        ids.len() >= n,
        "Source is too short for the requested shape",
    )?;
    let fixture = json!({"shape":label,"prompt":ids[..n]});
    write_new(output, &fixture)?;
    Ok(json!({"fixtureSha256":hash(&fixture),"input":n,"cap":cap}))
}

fn identity(c: &Value, fixture: &Value) -> R<Value> {
    let (n, cap) = shape(fixture["shape"].as_str().unwrap_or(""))?;
    ensure(
        valid_ids(&fixture["prompt"], n),
        "Wrong prompt size or invalid ID",
    )?;
    ensure(
        c["replayProfile"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty()),
        "Set replayProfile to the target weight, attention and link precision profile",
    )?;
    Ok(
        json!({"fixtureSha256":hash(fixture),"family":c["family"],"input":n,
        "cap":cap,"profile":c["replayProfile"]}),
    )
}

// Match moenet-gpu generate's token_sha256 even for a partial UTF-8 sequence.
fn token_digest(ids: &Value) -> R<String> {
    let ids = ids.as_array().ok_or("Expected a token array")?;
    ensure((1..=1024).contains(&ids.len()), "Invalid output size")?;
    let mut bytes = Vec::with_capacity(ids.len() * 4);
    for id in ids {
        let id = id.as_u64().filter(|n| *n < 262144).ok_or("Invalid token")?;
        bytes.extend_from_slice(&(id as u32).to_le_bytes());
    }
    Ok(digest(&bytes))
}

fn reference(dir: &Path, key: &Value) -> R<(Value, Value)> {
    let summary = read(dir.join("summary.json"))?;
    let ids = read(dir.join("output.json"))?;
    ensure(
        summary["identity"] == *key,
        "Reference fixture, family or profile differs",
    )?;
    ensure(
        summary["outputSha256"] == token_digest(&ids)?
            && summary["first"]["generated"] == ids.as_array().map_or(0, Vec::len)
            && summary["first"]["generated"] == summary["warm"]["generated"]
            && summary["first"]["finish"] == summary["warm"]["finish"],
        "Reference output digest or length differs",
    )?;
    same_settings(&summary["first"], &summary["warm"])?;
    Ok((ids, summary))
}

/// Keep both repeated calls and paired starts on the same negotiated route.
/// Only fields admitted by the native client enter the comparison.
fn same_settings(a: &Value, b: &Value) -> R<()> {
    for field in ["batchRows", "coordinatorRows", "pipeline", "remotePrompt"] {
        if a.get(field).is_none() || a[field] != b[field] {
            return Err(format!("Replay settings missing or changed at {field}"));
        }
    }
    Ok(())
}

fn equal(ids: &Value, finish: &Value, other: &Value, label: &str) -> R<()> {
    let expected = ids.as_array().ok_or("Missing reference token IDs")?;
    let actual = other["ids"]
        .as_array()
        .ok_or("Missing candidate token IDs")?;
    if expected != actual {
        let at = expected
            .iter()
            .zip(actual)
            .take_while(|(a, b)| a == b)
            .count();
        return Err(format!(
            "{label} first differs at generated token {} (one-based)",
            at + 1
        ));
    }
    ensure(*finish == other["finish"], "Finish reason differs")
}

fn replay(condition: &str, file: &str, out: &Path, base: Option<&String>) -> R<Value> {
    let c = read(condition)?;
    config_ok(&c)?;
    ensure(
        !engine::external(&c),
        "Replay requires a native Rust service",
    )?;
    let fixture = read(file)?;
    let key = identity(&c, &fixture)?;
    let control = base.map(|d| reference(Path::new(d), &key)).transpose()?;
    let origin = env::var("MOENET_RUST_URL").map_err(|_| "Set MOENET_RUST_URL")?;
    let session = client::service(&origin, &c)?;
    if let Some((_, summary)) = &control {
        ensure(
            summary["window"] == session["window"]
                && summary["remoteCount"] == session["remoteCount"],
            "Reference context or remote stage count differs",
        )?;
    }
    fs::create_dir(out)
        .map_err(|_| "Use a fresh replay directory under an existing private directory")?;
    write_new(out.join("condition.json"), &c)?;
    write_new(out.join("service.json"), &session)?;
    let mut first = invoke(&origin, &c, &session, &fixture)?;
    write_new(out.join("output.json"), &first["ids"])?;
    if let Some((ids, summary)) = &control {
        same_settings(&summary["first"], &first)?;
        equal(
            ids,
            &summary["first"]["finish"],
            &first,
            "Reference comparison",
        )?;
    }
    let mut warm = invoke(&origin, &c, &session, &fixture)?;
    ensure(
        warm["sequence"].as_u64() == first["sequence"].as_u64().map(|n| n + 1),
        "Another request interrupted the pair",
    )?;
    same_settings(&first, &warm)?;
    equal(&first["ids"], &first["finish"], &warm, "Warm comparison")?;
    let output = token_digest(&first["ids"])?;
    for record in [&mut first, &mut warm] {
        record.as_object_mut().unwrap().remove("ids");
    }
    let summary = json!({"identity":key,"sourceRevision":c["sourceRevision"],"patchDigest":c["patchDigest"],
      "conditionSha256":hash(&c),"remoteCount":session["remoteCount"],"window":session["window"],
      "firstInProcess":first["sequence"]==0,"first":first,"warm":warm,"outputSha256":output,
      "referenceSummarySha256":control.map(|(_,summary)|hash(&summary))});
    write_new(out.join("summary.json"), &summary)?;
    Ok(summary)
}

pub(super) fn execute(args: &[String]) -> R<Value> {
    match args[0].as_str() {
        "workload" if args.len() == 4 => prepare(&args[1], &args[2], &args[3]),
        "replay" if matches!(args.len(), 4 | 5) => {
            replay(&args[1], &args[2], Path::new(&args[3]), args.get(4))
        }
        _ => Err(HELP.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_settings_require_the_same_negotiation_on_each_call() {
        let a = json!({"batchRows":16,"coordinatorRows":128,"pipeline":8,"sequence":0,
            "remotePrompt":[{"first":7,"end":48,"link_format":"int8"},
                {"first":48,"end":50,"link_format":"float32","worker_tile_rows":64}]});
        let mut b = a.clone();
        b["sequence"] = json!(1);
        same_settings(&a, &b).unwrap();
        for (pointer, value) in [
            ("/batchRows", json!(32)),
            ("/coordinatorRows", json!(256)),
            ("/pipeline", json!(4)),
            ("/remotePrompt/0/first", json!(5)),
            ("/remotePrompt/1/link_format", json!("int8")),
            ("/remotePrompt/1/worker_tile_rows", json!(128)),
        ] {
            let mut different = b.clone();
            *different.pointer_mut(pointer).unwrap() = value;
            assert!(same_settings(&a, &different).is_err(), "{pointer}");
        }
        b.as_object_mut().unwrap().remove("remotePrompt");
        assert!(same_settings(&a, &b).is_err());
        assert!(same_settings(&b, &b).is_err());
    }

    #[test]
    fn replay_pairs_bind_the_fixture_profile_and_all_generated_ids() {
        assert_eq!(
            token_digest(&json!([1, 258])).unwrap(),
            digest(&[1, 0, 0, 0, 2, 1, 0, 0])
        );
        assert!(token_digest(&json!([262144])).is_err());
        for (label, n, cap) in [
            ("4k", 4096, 256),
            ("16k", 16384, 1024),
            ("128k", 131072, 1024),
        ] {
            assert_eq!(shape(label), Ok((n, cap)));
        }
        let c = json!({"family":"nano","replayProfile":"weights/precise/fp32"});
        let mut fixture = json!({"shape":"4k","prompt":vec![1;4096]});
        assert!(identity(&Value::Null, &fixture).is_err());
        let key = identity(&c, &fixture).unwrap();
        fixture["prompt"][4095] = json!(2);
        assert_ne!(key, identity(&c, &fixture).unwrap());
        let ids = json!([1, 2, 3]);
        let finish = json!("stop");
        let mut second = json!({"ids":ids,"finish":"stop"});
        equal(&ids, &finish, &second, "test").unwrap();
        for mismatch in [json!([1, 2, 4]), json!([1, 2])] {
            second["ids"] = mismatch;
            assert!(equal(&ids, &finish, &second, "test")
                .unwrap_err()
                .contains("token 3"));
        }
    }
}
