//! Deterministic expansion of the frozen case cards. Replay checks both the
//! serialized turn bytes and the full keys against independent edition digests.
use crate::digest;
use serde_json::{json, Value};
use std::{collections::HashSet, fmt::Write};

struct Draw(u32);
impl Draw {
    fn next(&mut self, n: i32) -> i32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((n as u64 * self.0 as u64) >> 32) as i32
    }
    fn shuffle<T>(&mut self, list: &mut [T]) {
        for i in (1..list.len()).rev() {
            list.swap(i, self.next(i as i32 + 1) as usize);
        }
    }
}

/// The prompt and its one key: the decision, then the index, file and sheet
/// rows as the trail leads, then the qualifying readings ascending.
fn archive(item: &Value) -> (String, String) {
    let i = item["archive"]["index"].as_u64().unwrap() as usize;
    let count = item["archive"]["count"].as_u64().unwrap() as usize;
    let (x, base, other) = [
        (32, 6, 7),
        (899377374, 3, 2),
        (94, 63, 62),
        (17, 290, 291),
        (5, 1, 0),
        (2030, 0, 1),
        (50, 37, 38),
        (8, 7999999, 8000000),
        (52100, 22900, 22901),
        (13, 23, 22),
    ][i];
    let mut draw = Draw(43501 + 7919 * i as u32);
    let mut ids: Vec<_> = (100000..100000 + count * 13).collect();
    draw.shuffle(&mut ids);
    let mut rows = Vec::with_capacity(count * 8);
    let mut target = vec![];
    for index in 0..count {
        let [name, folder, sheet, a, b]: [usize; 5] = ids[ids.len() - 5..].try_into().unwrap();
        ids.truncate(ids.len() - 5);
        let version = 2 + draw.next(4);
        let vx = if index == 0 {
            x
        } else {
            x + draw.next(9) - x.min(4)
        };
        let binary = base.max(other) == 1;
        let alt = if draw.next(2) == 0 { base } else { other };
        let vy = if index == 0 {
            if item["arm"] == "counterfactual" {
                other
            } else {
                base
            }
        } else if binary {
            alt
        } else {
            alt + draw.next(5) - 2
        };
        let absent = if index == 0 {
            item["arm"] == "absent"
        } else {
            draw.next(8) == 0
        };
        let hide_x = (i + name).is_multiple_of(2);
        let signed = |hide| if absent && hide { "draft" } else { "signed" };
        let mut row = |body: String| format!("R{} {body}", ids.pop().unwrap());
        let live = if index == 0 { &mut target } else { &mut rows };
        live.push(row(format!("index {name} file {folder}")));
        live.push(row(format!("file {folder} sheet {sheet}")));
        live.push(row(format!("sheet {sheet} X {a} Y {b} revision {version}")));
        live.push(row(format!(
            "reading {a} revision {version} {} {vx}",
            signed(hide_x)
        )));
        live.push(row(format!(
            "reading {b} revision {version} {} {vy}",
            signed(!hide_x)
        )));
        rows.push(row(format!(
            "reading {b} revision {} signed {alt}",
            version - 1
        )));
        rows.push(row(format!(
            "reading {a} revision {} draft {}",
            version + 1,
            vx + 1
        )));
        rows.push(row(format!(
            "reading {b} revision {} draft {}",
            version + 1,
            if binary { 1 - alt } else { alt + 1 }
        )));
    }
    // Every row ID has six digits, so text order is number order.
    let id = |row: &String| row.split(' ').next().unwrap().to_owned();
    let mut readings: Vec<_> = target[3..]
        .iter()
        .filter(|r| r.contains(" signed "))
        .map(id)
        .collect();
    readings.sort();
    let mut cited: Vec<_> = target[..3].iter().map(id).collect();
    cited.append(&mut readings);
    draw.shuffle(&mut rows);
    let mut positions = vec![
        10 + draw.next(11),
        30 + draw.next(14),
        56 + draw.next(12),
        80 + draw.next(11),
    ];
    draw.shuffle(&mut positions);
    positions.push(item["depthPct"].as_i64().unwrap() as i32);
    let mut insertions: Vec<_> = positions.into_iter().zip(target).collect();
    insertions.sort_by_key(|(p, _)| *p);
    for (pct, row) in insertions {
        rows.insert(((count * 8 - 1) * pct as usize + 50) / 100, row);
    }
    let decision = item["expected"].as_str().unwrap().split(' ').next();
    (
        format!(
            "{} | {}",
            item["turns"][0].as_str().unwrap(),
            rows.join(" | ")
        ),
        format!("{} {}", decision.unwrap(), cited.join(" ")),
    )
}

// Counts uniquely identify the six replacement data sets.
fn record(n: usize, r: &mut Draw) -> (Vec<i32>, String) {
    match n {
        220 => {
            let (s, p, f) = (210 + r.next(21), 390 + r.next(36), 150 + r.next(50));
            let total = 12 * s + 5 * p + f;
            (
                vec![s, p, f],
                format!("{total},{},{}", total + 160, (total + 160 - 5100).max(0)),
            )
        }
        420 => {
            let (a, b, c) = (1985 + r.next(40), 1985 + r.next(40), 1978 + r.next(33));
            let p = c + r.next(2025 - c);
            let (j, h) = (a.max(b) + 71, (c + 121).min(p + 96));
            (vec![a, b, c, p], format!("{j},{h},{}", j.max(h)))
        }
        1120 => {
            let (a, b, c, d) = (10 + r.next(80), 10 + r.next(80), r.next(11), r.next(11));
            (
                vec![a, 100 - a - c, c, b, 100 - b - d, d],
                format!("{a},{b},{}", b - a),
            )
        }
        3400 => {
            let (a, b, c, d) = (r.next(21), 4 * r.next(21), 4 * r.next(21), r.next(21));
            let (x, y) = (2 * a + 3 * b / 4, c / 2 + 3 * d);
            let winner = if x == y {
                "T"
            } else if x > y {
                "A"
            } else {
                "B"
            };
            (
                vec![a, b, c, d],
                format!("{},{},{x},{y},{winner}", a + b, c + d),
            )
        }
        8300 => {
            let points: Vec<_> = (0..7).map(|_| 1 + r.next(50)).collect();
            let best = |sets: &[&str]| {
                // Positive weights make every optimum maximal. Prefer earlier
                // letter strings when several schedules have the same reward.
                let (score, ids) = sets
                    .iter()
                    .map(|s| {
                        (
                            s.bytes().map(|b| points[(b - b'A') as usize]).sum::<i32>(),
                            std::cmp::Reverse(*s),
                        )
                    })
                    .max()
                    .unwrap();
                format!("{}{score}", ids.0)
            };
            let answer = format!(
                "{}/{}",
                best(&["ADF", "AEF", "AG", "BCEF", "BCG", "BDF"]),
                best(&["AD", "AE", "BCE", "BD"])
            );
            (points, answer)
        }
        16500 => {
            let values: Vec<_> = (0..6)
                .map(|_| (if r.next(4) == 0 { -1 } else { 1 }) * (1 + r.next(8)))
                .collect();
            let works = values
                .iter()
                .filter(|&&n| n > 0)
                .collect::<HashSet<_>>()
                .len();
            (values, format!("{works}/{}/{}", 750 * works, 30000 * works))
        }
        _ => unreachable!("unrecognized register"),
    }
}
fn register(item: &mut Value) {
    let step = item["step"].as_u64().unwrap_or(1) as usize;
    let n = (item["records"].as_u64().unwrap() as usize - 1) * step;
    let mut r = Draw(101 + n as u32);
    let mut prompt = item["turns"][0].as_str().unwrap().to_owned();
    let mut key = item["expected"].as_str().unwrap().to_owned();
    for id in 1..=n {
        let (values, result) = record(n, &mut r);
        if id > 1 {
            prompt.push('|');
        }
        write!(prompt, "{id:05}:").unwrap();
        for (j, x) in values.iter().enumerate() {
            if j > 0 {
                prompt.push(',');
            }
            write!(prompt, "{x}").unwrap();
        }
        if id % step == 0 {
            write!(key, "|{id:05}:{result}").unwrap();
        }
    }
    item["turns"][0] = json!(prompt);
    item["expected"] = json!(key);
}

pub fn items() -> Result<Vec<Value>, String> {
    let mut all: Vec<Value> =
        serde_json::from_str(include_str!("../data/episodes.json")).map_err(|e| e.to_string())?;
    // Bind keys, review anchors, language and the reserve as well as prompts.
    let hash = digest(&serde_json::to_vec(&(crate::RESERVE, &all)).unwrap());
    if crate::EDITION != format!("pilot-v4-{hash}") {
        return Err("Unexpected pilot data. Check the edition and the frozen keys.".into());
    }
    let mut ids = HashSet::new();
    for row in &mut all {
        if row.get("archive").is_some() {
            let (prompt, key) = archive(row);
            row["turns"][0] = json!(prompt);
            if row["expected"] != key {
                return Err(format!("Changed evidence key {}", row["id"]));
            }
        }
        if row.get("records").is_some() {
            register(row);
            if digest(row["expected"].as_str().unwrap().as_bytes()) != row["keySha256"] {
                return Err(format!("Changed register answer {}", row["id"]));
            }
        }
        if digest(&serde_json::to_vec(&row["turns"]).unwrap()) != row["promptSha256"]
            || !ids.insert(row["id"].as_str().unwrap().to_owned())
        {
            return Err(format!("Changed or duplicate prompt {}", row["id"]));
        }
    }
    if crate::KEYS != format!("pilot-keys-v3-{}", keys(&all)) {
        return Err("Unexpected direct keys. Check the key version.".into());
    }
    Ok(all)
}
/// Every direct key. Scores under different keys never mix.
fn keys(all: &[Value]) -> String {
    let direct: Vec<_> = all
        .iter()
        .filter(|i| i["expected"].is_string())
        .map(|i| json!([i["id"], i["expected"]]))
        .collect();
    digest(&serde_json::to_vec(&direct).unwrap())
}

/// The prompt hashes of version 3, frozen. Nobody marks a case by hand.
fn version_3() -> Value {
    serde_json::from_str(include_str!("../data/prompts-v3.json")).expect("frozen prompt hashes")
}
/// Whether every turn has the same bytes as in version 3. Only then can an
/// answer from that version still count.
pub fn unchanged(item: &Value) -> bool {
    let (id, hash) = (item["id"].as_str(), &item["promptSha256"]);
    id.is_some_and(|id| hash.is_string() && version_3()[id] == *hash)
}

#[test]
fn native_edition_matches_every_frozen_prompt_and_register() {
    let all = items().unwrap();
    let main: Vec<_> = all.iter().filter(|r| r.get("parent").is_none()).collect();
    assert_eq!((main.len(), all.len()), (130, 142));
    // One line per question, and no second accepted answer anywhere.
    assert!(all.iter().all(|i| i.get("alternatives").is_none()));
    assert_eq!(
        main.iter()
            .map(|r| r["turns"].as_array().unwrap().len())
            .sum::<usize>(),
        210
    );
    for (topic, count) in [("law", 65), ("science", 64)] {
        assert_eq!(main.iter().filter(|r| r["topic"] == topic).count(), count);
    }
    for language in crate::CODE_LANGUAGES {
        let cases: Vec<_> = main
            .iter()
            .filter(|r| r["domain"] == "code" && r["language"] == language)
            .collect();
        assert_eq!(cases.len(), 2);
        assert_ne!(cases[0]["fold"], cases[1]["fold"]);
        assert_ne!(cases[0]["topic"], cases[1]["topic"]);
        for case in cases {
            assert!(case["turns"][0].as_str().unwrap().contains(language));
            assert!(!case["vectors"].as_array().unwrap().is_empty());
        }
    }
    for row in &all {
        // No case tests an output limit, so none has one.
        assert!(row.get("cap").is_none() && row.get("caps").is_none());
        if let Some(parent) = row.get("parent") {
            let full = main.iter().find(|i| &i["id"] == parent).unwrap();
            assert_eq!(row["nanoInput"], full["nanoInput"]);
        }
    }
}

#[test]
fn version_4_changes_only_the_accepted_cases() {
    let text = include_str!("../data/prompts-v3.json").replace('\r', "");
    assert_eq!(
        digest(text.as_bytes()),
        "92b5185c3bbb23791c637a910f4227921d329e99be78243e66767c9543b6b6b8"
    );
    let all = items().unwrap();
    assert_eq!(version_3().as_object().unwrap().len(), all.len());
    let mut n = [[0; 2]; 2];
    for i in &all {
        let same = unchanged(i);
        n[usize::from(i.get("parent").is_some())][usize::from(same)] += 1;
        // All evidence and revision cases have a new prompt.
        assert!(!same || !matches!(i["domain"].as_str(), Some("evidence" | "revision")));
    }
    assert_eq!(n, [[89, 41], [2, 10]]);
    let mut other = all[0].clone();
    other["promptSha256"] = json!("0");
    assert!(!unchanged(&other));
    other["id"] = json!("unknown");
    other["promptSha256"] = Value::Null;
    assert!(!unchanged(&other));
}
