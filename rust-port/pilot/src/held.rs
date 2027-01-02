//! Code tests that are not in the repository yet. Five validation cases keep
//! their extra calls and planted faults in a private file until a comparison
//! is published. Everything else of these cases is public and runs as usual.
use super::*;

pub const CASES: [&str; 5] = [
    "1772df5b18c599ff",
    "1fd6406d4cec4785",
    "1aff246b9b4cd260",
    "5bff2a3dc662554d",
    "d3fd6893f32b9568",
];
/// Names the private file.
pub const FILE: &str = "MOENET_PILOT_CODE_TESTS";
const SHA256: &str = "ed18bfb7c54708f5d6af8ae3b73091ea672be4717838615974802a87308f1524";

/// The text of the private file, or none if nobody named one.
pub fn tests() -> R<Option<String>> {
    let Some(path) = std::env::var_os(FILE).filter(|p| !p.is_empty()) else {
        return Ok(None);
    };
    let text = fs::read_to_string(path).map_err(|e| format!("{FILE}: {e}"))?;
    ensure(
        digest(text.as_bytes()) == SHA256,
        &format!("{FILE} names a file with other contents"),
    )?;
    Ok(Some(text))
}
/// What to do without the file.
pub fn help(cases: &[&str]) -> String {
    format!(
        "{} cannot be graded without the private code tests. Of the 130 cases this holds only for {}. Name their file in {FILE}, or send the answers to whoever keeps it and enter the observations you get back",
        cases.join(", "),
        CASES.join(", ")
    )
}
/// Completed answers that still wait for the private tests.
pub fn waiting(study: &Value) -> Vec<&str> {
    let rows = study["rows"].as_array().into_iter().flatten();
    rows.filter(|r| r["status"] == "complete")
        .filter(|r| {
            let seen = r["observations"].as_array();
            !seen.is_some_and(|all| all.iter().any(|o| !o["passed"].is_null()))
        })
        .filter_map(|r| r["id"].as_str())
        .filter(|k| CASES.contains(k))
        .collect()
}

#[test]
fn waiting_cases_are_named_until_someone_observed_them() {
    let row = |id: &str, status: &str, passed: Value| json!({"id":id,"status":status,"observations":[{"passed":passed}]});
    let study = json!({"rows":[
        row(CASES[0], "complete", Value::Null),
        row(CASES[1], "complete", json!(false)),
        row(CASES[2], "timeout", Value::Null),
        row("3063fc5725823e60", "complete", Value::Null),
    ]});
    assert_eq!(waiting(&study), [CASES[0]]);
    let text = help(&waiting(&study));
    assert!(text.starts_with(CASES[0]) && CASES.iter().all(|c| text.contains(c)));
}
