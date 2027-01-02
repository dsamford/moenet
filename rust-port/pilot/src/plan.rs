//! Allocation for two private editions. No public answers enter these slots.
use serde_json::{json, Value};

/// Input and expected output. The second only sizes a case. It is no limit.
const SHAPES: [(u32, u32); 16] = [
    (512, 128),
    (1024, 512),
    (4096, 2048),
    (16384, 2048),
    (65536, 2048),
    (131072, 2048),
    (262144, 2048),
    (524288, 2048),
    (995000, 2048),
    (4096, 8192),
    (32768, 16384),
    (100000, 32768),
    (16384, 65536),
    (131072, 128000),
    (736000, 256000),
    (960000, 32000),
];

pub fn private(panels: usize) -> Vec<Value> {
    let mut slots = vec![];
    for panel in 1..=panels {
        for (domain, families, quota) in [
            (
                "facts",
                "everyday science geography culture institutions",
                "AAAAAABBBBBBCCCCCCDDDDEE",
            ),
            (
                "reasoning",
                "quantities constraints experiments tables algorithms",
                "AAAABBBBCCCCCCDDDDEEJJKK",
            ),
            (
                "evidence",
                "aliases versions exceptions joins aggregation",
                "DEFGHI",
            ),
            (
                "revision",
                "forecast procurement schedule diagnosis allocation",
                "CDEFJK",
            ),
            (
                "code",
                "fix feature refactor migration performance",
                "CCCCDDDDJJJJJJKKKKKLLMNP",
            ),
            (
                "ux",
                "form search dashboard checkout editor",
                "CCCDDDJJJJJJJJKKKKKKLLMP",
            ),
            (
                "writing",
                "brief essay guide revision report",
                "CCCCDDDDDJJJJJJKKKKLLMNO",
            ),
        ] {
            for (f, family) in families.split_whitespace().enumerate() {
                for (i, shape) in quota.bytes().enumerate() {
                    let cluster = format!("{panel}-{domain}-{family}-{}", i + 1);
                    let mut add = |arm: &str, size: u8, turns: usize, depth: Option<usize>| {
                        let (input, output) = SHAPES[(size - b'A') as usize];
                        let mut r = json!({"id":format!("{cluster}-{arm}"),"cluster":cluster,"arm":arm,
            "family":family,"domain":domain,"shape":char::from(size),"input":input,"plannedOutput":output,"turns":turns});
                        if let Some(d) = depth {
                            r["depthPct"] = json!(d);
                        }
                        // Rotate languages over families for each prompt/output
                        // shape. Every panel has 24 code slots per language.
                        if domain == "code" {
                            let languages = crate::CODE_LANGUAGES;
                            r["language"] = json!(languages[(i + f + panel - 1) % languages.len()]);
                        }
                        slots.push(r);
                    };
                    let k = i + f + panel - 1;
                    match domain {
                        "evidence" => {
                            add("short", b'C', 1, None);
                            for arm in ["long", "absent", "counterfactual"] {
                                add(arm, shape, 1, Some([5, 25, 50, 75, 95][k % 5]));
                            }
                        }
                        "revision" => {
                            for arm in ["switch", "hold"] {
                                add(arm, shape, [3, 5, 8][k % 3], None);
                                add(&format!("{arm}-single"), shape, 1, None);
                            }
                        }
                        "facts" => add(
                            if i < 12 {
                                "stable"
                            } else if i % 3 == 2 {
                                "insufficient"
                            } else {
                                "grounded"
                            },
                            shape,
                            1,
                            None,
                        ),
                        _ => add("single", shape, 1, None),
                    }
                }
            }
        }
    }
    slots
}

#[test]
fn larger_plans_are_balanced_and_fit_one_million_tokens() {
    for n in [1, 10] {
        let rows = private(n);
        assert_eq!(rows.len(), 840 * n);
        for language in crate::CODE_LANGUAGES {
            let matched: Vec<_> = rows.iter().filter(|r| r["language"] == language).collect();
            assert_eq!(matched.len(), 24 * n);
            for shape in "CDJKLMNP".chars() {
                let shape = shape.to_string();
                let count = |rows: &[&Value]| rows.iter().filter(|r| r["shape"] == shape).count();
                let code: Vec<_> = rows.iter().filter(|r| r["domain"] == "code").collect();
                assert_eq!(count(&matched) * 5, count(&code));
            }
        }
        assert_eq!(
            rows.iter()
                .map(|r| r["id"].as_str().unwrap())
                .collect::<std::collections::HashSet<_>>()
                .len(),
            rows.len()
        );
        for domain in [
            "facts",
            "reasoning",
            "evidence",
            "revision",
            "code",
            "ux",
            "writing",
        ] {
            assert_eq!(
                rows.iter().filter(|r| r["domain"] == domain).count(),
                120 * n
            );
        }
        assert!(rows.iter().all(|r| r["input"].as_u64().unwrap()
            + r["plannedOutput"].as_u64().unwrap()
            <= 1000000));
    }
}
