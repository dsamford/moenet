//! The operator's side of the code check. Builds the files of an answer, runs
//! its own tests and calls its functions with the vectors of the case, each
//! call in a container of its own. The expected values never enter a
//! container, so a program cannot report a pass: it can only return the right
//! value. A code folder belongs to one answer and never names the model:
//!   task.json, src/*        from the answer
//!   try-N/report.json       one run
//!   result.json             a tester's reading, for checks that need one
use super::*;
use closed::{image_id, private_dir, Done, Job};
use std::{collections::BTreeMap, time::Duration};

const HELP: &str =
    "moenet-pilot code prepare RUN_DIR CASE FOLDER | check FOLDER | take RUN_DIR CASE FOLDER";
/// Names the files, the programs around an answer and the rules below.
const TOOL: &str = "code-check-v2";
const PLANS: &str = include_str!("../data/code-trials.json");
const BUILD: Duration = Duration::from_secs(240);
const TESTS: Duration = Duration::from_secs(120);
const CALL: Duration = Duration::from_secs(40);
const MAX_SOURCE: usize = 1 << 20;

/// Pinned public images, one per language that the cases name.
fn image(language: &str) -> &'static str {
    match language {
        "Rust" => "rust@sha256:2775a09d208ff0d7c1f50490c45b62db929e87ba1dcbc3f2132ac71a704bcdd3",
        "Go" => "golang@sha256:167053a2bb901972bf2c1611f8f52c44d5fe7e762e5cab213708d82c421614db",
        "Java" => {
            "eclipse-temurin@sha256:a23dfdaf46f0fed2a5332565fe504fc02cfe0149ca68f6a58722ab96020cf68d"
        }
        "Python" => "python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016",
        _ => "node@sha256:57701ab7c5e907b8a28c043c4ae5dad66156fc2016bc05602f07d688cf2c0202",
    }
}
fn plan(key: &str) -> R<Value> {
    let all: Value = serde_json::from_str(&plans(key)?).map_err(|e| e.to_string())?;
    let p = all[key].clone();
    ensure(p.is_object(), "No plan for this case")?;
    Ok(p)
}
/// The file with the plan of this case.
fn plans(key: &str) -> R<String> {
    if !held::CASES.contains(&key) {
        return Ok(PLANS.to_owned());
    }
    held::tests()?.ok_or_else(|| held::help(&[key]))
}

/// The name that a line gives to a file, for example `### planner.mjs`.
fn named(line: &str, wanted: &[&str]) -> Option<String> {
    let word = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
    let all: HashSet<_> = line
        .split(|c| !word(c))
        .map(|w| w.trim_matches('.'))
        .filter(|w| wanted.contains(w))
        .collect();
    (all.len() == 1).then(|| all.into_iter().next().unwrap().to_owned())
}
/// The name of a helper file that the task did not ask for, if the line holds
/// nothing else. Only source files whose name is safe in a folder.
fn helper(line: &str) -> Option<&str> {
    let name = line.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    let (stem, kind) = name.rsplit_once('.')?;
    let safe = |c: char| c.is_ascii_alphanumeric() || "._-".contains(c);
    let source = ["mjs", "js", "py", "go", "rs", "java", "json"].contains(&kind);
    (source && !stem.is_empty() && name.len() < 65 && name.chars().all(safe)).then_some(name)
}
/// The file that Java requires for the one public top-level type of a block.
fn by_class(text: &str) -> Option<String> {
    let mut names = text.lines().filter_map(|line| {
        let mut words = line.strip_prefix("public ")?.split_whitespace();
        let kind = words
            .find(|w| !["final", "abstract", "sealed", "non-sealed", "strictfp"].contains(w))?;
        let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
        let name = words.next()?.split(|c| !word(c)).next()?;
        let of_type = ["class", "interface", "enum", "record"].contains(&kind);
        (of_type && !name.is_empty()).then(|| format!("{name}.java"))
    });
    let name = names.next()?;
    names.next().is_none().then_some(name)
}
/// The wanted files among the fenced blocks, and labelled helper files. The label is in the line that
/// opens the block, in the line before it or in its first line.
fn files(answer: &str, wanted: &[&str]) -> (BTreeMap<String, String>, Vec<String>) {
    let (mut found, mut notes) = (BTreeMap::new(), vec![]);
    let (mut before, mut lines) = (String::new(), answer.lines());
    let mut more = vec![];
    while let Some(line) = lines.next() {
        let open = line.trim_start();
        let ticks = open.len() - open.trim_start_matches('`').len();
        if ticks < 3 {
            if !open.is_empty() {
                before = open.to_owned();
            }
            continue;
        }
        let info = open[ticks..].trim().to_owned();
        let name = named(&info, wanted).or_else(|| named(&before, wanted));
        // A document may show blocks of its own.
        let nests = info.to_ascii_lowercase().starts_with("m")
            || name.as_ref().is_some_and(|n| n.ends_with(".md"));
        let (mut text, mut depth) = (String::new(), 1);
        for line in lines.by_ref() {
            let t = line.trim();
            if t.starts_with(&"`".repeat(ticks)) {
                if t.chars().all(|c| c == '`') {
                    depth -= 1;
                } else if nests {
                    depth += 1;
                }
                if depth == 0 {
                    break;
                }
            }
            text.push_str(line);
            text.push('\n');
        }
        if depth > 0 {
            notes.push("a block has no end".to_owned());
        }
        let above = std::mem::take(&mut before);
        let first = text.lines().find(|l| !l.trim().is_empty());
        let comment = |l: &&str| {
            let l = l.trim();
            ["//", "#", "/*", "<!--"].iter().any(|c| l.starts_with(c))
        };
        let first = first.filter(comment).unwrap_or_default();
        match name.or_else(|| named(first, wanted)) {
            Some(name) => {
                if found.insert(name.clone(), text).is_some() {
                    notes.push(format!(
                        "{name} appears more than once, the last one counts"
                    ));
                }
            }
            None => {
                let name = [info.as_str(), &above, first].into_iter().find_map(helper);
                more.push((name.map(str::to_owned), text));
            }
        }
    }
    if found.is_empty() && wanted.len() == 1 && more.len() == 1 {
        notes.push(format!("{} has no label", wanted[0]));
        found.insert(wanted[0].to_owned(), more.remove(0).1);
    }
    // Without a label a wanted Java file is known by its public type, if only one block fits.
    for w in wanted {
        let fits =
            |m: &(Option<String>, String)| m.0.is_none() && by_class(&m.1).as_deref() == Some(*w);
        if !found.contains_key(*w) && more.iter().filter(|m| fits(m)).count() == 1 {
            let at = more.iter().position(fits).unwrap();
            notes.push(format!(
                "the answer does not name {w}, its public class does"
            ));
            found.insert((*w).to_owned(), more.remove(at).1);
        }
    }
    for (name, text) in more {
        let Some(name) = name else { continue };
        notes.push(format!("{name} is a helper file of the answer"));
        found.insert(name, text);
    }
    for w in wanted.iter().filter(|w| !found.contains_key(**w)) {
        notes.push(format!("{w} is missing"));
    }
    (found, notes)
}

fn material(item: &Value, text: &str) -> R<(BTreeMap<String, String>, Value)> {
    let plan = plan(id(item))?;
    let wanted: Vec<&str> = plan["files"]
        .as_array()
        .ok_or("Invalid plan")?
        .iter()
        .filter_map(Value::as_str)
        .collect();
    let (mut all, mut notes) = files(text, &wanted);
    if all.values().map(String::len).sum::<usize>() > MAX_SOURCE {
        notes.push("the files are too large".into());
        all.clear();
    }
    let sha: BTreeMap<_, _> = all.iter().map(|(k, v)| (k, digest(v.as_bytes()))).collect();
    let task = json!({"tool":TOOL,"plansSha256":digest(plans(id(item))?.as_bytes()),"case":id(item),"title":item["title"],
        "language":item["language"],"request":item["turns"],"checks":item["checks"],"blockers":item["blockers"],
        "files":sha,"notes":notes,"readBySomeone":plan["read"]});
    Ok((all, task))
}
fn code<'a>(items: &'a [Value], key: &str) -> R<&'a Value> {
    let item = find(items, key)?;
    ensure(item["domain"] == "code", "Only code cases have files")?;
    Ok(item)
}
fn save(dir: &Path, all: &BTreeMap<String, String>) -> R<()> {
    private_dir(dir)?;
    for (name, text) in all {
        fs::write(dir.join(name), text).map_err(|e| e.to_string())?;
    }
    Ok(())
}
fn prepare(run: &Path, key: &str, dir: &Path) -> R<Value> {
    let all = items()?;
    let item = code(&all, key)?;
    let (_, text) = pages::answer(run, &all, key)?;
    let (found, task) = material(item, &text)?;
    private_dir(dir)?;
    save(&dir.join("src"), &found)?;
    write_new(dir.join("task.json"), &task)?;
    Ok(json!({"folder":dir,"files":task["files"],"notes":task["notes"]}))
}

/// Fill in saved results and written-out sequences.
fn expand(v: &Value, saved: &BTreeMap<String, Value>, n: i64) -> R<Value> {
    let one = v.as_object().filter(|o| o.len() == 1);
    if let Some((k, x)) = one.and_then(|o| o.iter().next()) {
        match k.as_str() {
            "$i" => {
                let (a, b) = (x[0].as_i64(), x[1].as_i64());
                let (a, b) = a.zip(b).ok_or("Invalid plan")?;
                return Ok(json!(a * n + b));
            }
            "$each" => {
                let count = x[0].as_i64().ok_or("Invalid plan")?;
                return (0..count).map(|n| expand(&x[1], saved, n)).collect();
            }
            "$ref" => {
                let (name, path) = x
                    .as_str()
                    .map(|s| s.split_once('.').unwrap_or((s, "")))
                    .ok_or("Invalid plan")?;
                let from = saved.get(name).ok_or("an earlier call gave no value")?;
                return pick(from, path).ok_or_else(|| format!("no {path} in an earlier value"));
            }
            _ => {}
        }
    }
    match v {
        Value::Array(a) => a.iter().map(|x| expand(x, saved, n)).collect(),
        Value::Object(o) => o
            .iter()
            .map(|(k, x)| Ok((k.clone(), expand(x, saved, n)?)))
            .collect::<R<serde_json::Map<_, _>>>()
            .map(Value::Object),
        _ => Ok(v.clone()),
    }
}
/// `result.peaks.-1`: fields by name, entries by number, the last ones below 0.
fn pick(v: &Value, path: &str) -> Option<Value> {
    let mut at = v;
    for p in path.split('.').filter(|p| !p.is_empty()) {
        at = match (at, p.parse::<i64>()) {
            (Value::Array(a), Ok(n)) if n < 0 => {
                a.get(a.len().checked_sub(n.unsigned_abs() as usize)?)?
            }
            (Value::Array(a), Ok(n)) => a.get(n as usize)?,
            _ => at.get(p)?,
        };
    }
    Some(at.clone())
}
fn short(v: &Value) -> String {
    let s = v.to_string();
    match s.char_indices().nth(160) {
        Some((at, _)) => format!("{}…", &s[..at]),
        None => s,
    }
}

/// Every call: the vectors of the case, then the plan's own.
fn calls(item: &Value, plan: &Value) -> Vec<Value> {
    let module = plan["files"][0].clone();
    let vectors = item["vectors"].as_array().into_iter().flatten().enumerate();
    let mut all: Vec<Value> = vectors
        .map(|(n, v)| json!({"check":n+2,"module":module,"fn":v["fn"],"args":v["args"],"want":v["want"]}))
        .collect();
    all.extend(plan["probes"].as_array().into_iter().flatten().cloned());
    all
}

/// Rust and Java have no JSON, so their calls are written into the source.
fn rust_program(item: &Value) -> R<String> {
    let mut arms = String::new();
    let vectors = item["vectors"].as_array().ok_or("No vectors")?;
    for (n, v) in vectors.iter().enumerate() {
        let rows = v["args"][0].as_array().ok_or("Invalid vector")?;
        let name = v["fn"].as_str().ok_or("Invalid vector")?;
        let (kind, show) = match name {
            "peak" => ("(u32, u32)", "value.to_string()"),
            _ => ("(&str, u32, &str)", "list(&value)"),
        };
        let rows: Vec<String> = rows
            .iter()
            .map(|r| {
                let fields: Vec<_> = r
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(Value::to_string)
                    .collect();
                format!("({})", fields.join(","))
            })
            .collect();
        arms += &format!(
            "{n} => {{ let input: Vec<{kind}> = vec![{}]; let value = solution::{name}(&input); {show} }}\n",
            rows.join(",")
        );
    }
    Ok(format!(
        r#"#[allow(dead_code)]
fn list(all: &[String]) -> String {{
    let one = |s: &String| format!("\"{{}}\"", s.encode_utf16().map(|c| format!("\\u{{:04x}}", c)).collect::<String>());
    format!("[{{}}]", all.iter().map(one).collect::<Vec<_>>().join(","))
}}
fn main() {{
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).unwrap();
    let (mark, n) = line.trim().split_once(' ').unwrap();
    let value: String = match n.parse::<usize>().unwrap() {{
{arms}_ => panic!() }};
    println!("\n{{mark}}{{{{\"value\":{{value}}}}}}");
}}
"#
    ))
}
fn java_program(item: &Value) -> R<String> {
    let text = |v: &Value| -> String {
        // Escapes inside the literal, so no character can end it.
        let one = |c: u16| match c {
            0..=255 => format!("\\{c:03o}"),
            _ => format!("\\u{c:04x}"),
        };
        let all: String = v
            .as_str()
            .unwrap_or_default()
            .encode_utf16()
            .map(one)
            .collect();
        format!("\"{all}\"")
    };
    let mut arms = String::new();
    let vectors = item["vectors"].as_array().ok_or("No vectors")?;
    for (n, v) in vectors.iter().enumerate() {
        let name = v["fn"].as_str().ok_or("Invalid vector")?;
        let numbers = matches!(name, "labels" | "closedCount");
        let all = v["args"][0].as_array().ok_or("Invalid vector")?.iter();
        let all: Vec<_> = all
            .map(|x| if numbers { x.to_string() } else { text(x) })
            .collect();
        let kind = if numbers { "Integer" } else { "String" };
        let more = match &v["args"][1] {
            Value::Null => String::new(),
            q => format!(", {}", text(q)),
        };
        arms += &format!(
            "case {n} -> {{ var in = Collections.unmodifiableList(Arrays.asList(new {kind}[]{{{}}})); yield Solution.{name}(in{more}); }}\n",
            all.join(",")
        );
    }
    Ok(format!(
        r#"import java.util.*;
final class TrialCall {{
    static String json(Object v) {{
        if (v == null || v instanceof Integer) return String.valueOf(v);
        var out = new StringBuilder();
        if (v instanceof String s) {{
            for (char c : s.toCharArray()) out.append(String.format("\\u%04x", (int) c));
            return "\"" + out + "\"";
        }}
        for (Object x : (List<?>) v) out.append(out.isEmpty() ? "" : ",").append(json(x));
        return "[" + out + "]";
    }}
    public static void main(String[] none) {{
        var line = new Scanner(System.in).nextLine().split(" ");
        Object value = switch (Integer.parseInt(line[1])) {{
{arms}default -> throw new IllegalArgumentException(); }};
        System.out.println("\n" + line[0] + "{{\"value\":" + json(value) + "}}");
    }}
}}
"#
    ))
}

struct Bench<'a> {
    language: &'a str,
    image: String,
    src: PathBuf,
    drive: PathBuf,
    out: PathBuf,
}
impl Bench<'_> {
    fn go(
        &self,
        src: &Path,
        build: bool,
        args: &[&str],
        input: Vec<u8>,
        limit: Duration,
    ) -> R<Done> {
        closed::run(Job {
            image: &self.image,
            folders: &[
                (src, "/work", false),
                (&self.drive, "/driver", false),
                (&self.out, "/out", build),
            ],
            env: &[
                "GOCACHE=/out/cache",
                "GOTOOLCHAIN=local",
                "GOPROXY=off",
                "GOMAXPROCS=2",
                "PYTHONDONTWRITEBYTECODE=1",
            ],
            args,
            input,
            limit,
            memory: if build { "4g" } else { "1g" },
            processes: if build { 512 } else { 96 },
            file: if build { 400_000_000 } else { 16_000_000 },
            output: 64 << 20,
        })
    }
    /// Build steps never start the answer's code.
    fn build(&self, src: &Path, out: &str) -> R<[Result<(), String>; 2]> {
        let steps = |all: Vec<String>| -> R<Result<(), String>> {
            for step in all {
                let args: Vec<_> = step.split(' ').collect();
                let d = self.go(src, true, &args, vec![], BUILD)?;
                if let Some(why) = d.failure() {
                    let text: String = d.text().trim().chars().take(1500).collect();
                    return Ok(Err(format!("{why}: {text}")));
                }
            }
            Ok(Ok(()))
        };
        let o = format!("/out/{out}");
        let (calls, tests) = match self.language {
            "Rust" => (
                vec![
                    format!("rustc --edition=2021 -O --crate-type=rlib --crate-name=solution lib.rs -o {o}/libsolution.rlib"),
                    format!("rustc --edition=2021 -O --extern solution={o}/libsolution.rlib /driver/call.rs -o {o}/call"),
                ],
                format!("rustc --edition=2021 --test lib.rs -o {o}/tests"),
            ),
            "Go" => (
                vec![format!("sh /driver/go.sh {o}/call solution.go /driver/driver_test.go /driver/call_test.go")],
                format!("sh /driver/go.sh {o}/tests solution.go solution_test.go"),
            ),
            "Java" => (
                vec![
                    format!("javac -proc:none -d {o}/main Solution.java"),
                    format!("javac -proc:none -cp {o}/main -d {o}/call /driver/TrialCall.java"),
                ],
                format!("javac -proc:none -d {o}/tests Solution.java SolutionTest.java"),
            ),
            _ => return Ok([Ok(()), Ok(())]),
        };
        fs::create_dir(self.out.join(out)).map_err(|e| e.to_string())?;
        Ok([steps(calls)?, steps(vec![tests])?])
    }
    /// The answer's own tests, one line for each file.
    fn tests(&self, src: &Path, out: &str, plan: &Value) -> R<Vec<(bool, String)>> {
        let mut all = vec![];
        for f in plan["tests"].as_array().into_iter().flatten() {
            let f = f.as_str().ok_or("Invalid plan")?;
            let (test, name) = (format!("/out/{out}/tests"), f.trim_end_matches(".py"));
            let mark = grade::random_id();
            let task = json!({"mark":mark,"module":f}).to_string();
            let args: Vec<&str> = match self.language {
                "Rust" => vec![&test],
                "Go" => vec![&test, "-test.v"],
                "Java" => vec![
                    "java",
                    "-Xmx512m",
                    "-XX:-UsePerfData",
                    "-cp",
                    &test,
                    "SolutionTest",
                ],
                "Python" if f == "discover" => vec!["python3", "-m", "unittest", "discover", "-v"],
                "Python" => vec!["python3", "-m", "unittest", "-v", name],
                _ => vec!["node", "/driver/driver.mjs"],
            };
            if self.language == "JavaScript" && !src.join(f).is_file() {
                all.push((false, format!("{f} is missing")));
                continue;
            }
            let d = self.go(src, false, &args, task.into_bytes(), TESTS)?;
            let text = d.text();
            let number = |line: &str, after: &str| -> u64 {
                let rest = line.split(after).nth(1).unwrap_or_default().trim_start();
                let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                digits.parse().unwrap_or(0)
            };
            let sum = |after: &str| text.lines().map(|l| number(l, after)).sum();
            let count: Option<u64> = match self.language {
                "Rust" => Some(sum("test result: ok.")),
                "Go" => Some(text.lines().filter(|l| l.starts_with("--- PASS:")).count() as u64),
                "Python" => Some(sum("Ran ")),
                _ => None,
            };
            let why = if let Some(why) = d.failure() {
                Some(why)
            } else if count == Some(0) {
                Some("no test ran".into())
            } else if self.language == "JavaScript" {
                match reply(&d, &mark) {
                    Ok(v) if v["error"].is_null() => None,
                    Ok(v) => Some(format!("{}: {}", v["error"][0], v["text"])),
                    Err(why) => Some(why),
                }
            } else {
                None
            };
            let ran = count.map(|n| format!(", {n} tests")).unwrap_or_default();
            let text = text.trim();
            let from = text.char_indices().rev().nth(599).map_or(0, |(at, _)| at);
            all.push(match why {
                None => (true, format!("{f}: exit status 0{ran}")),
                Some(why) => (false, format!("{f}: {why}. Output ends: {}", &text[from..])),
            });
        }
        Ok(all)
    }
    fn call(
        &self,
        out: &str,
        n: usize,
        c: &Value,
        args: &Value,
    ) -> R<(Result<Value, String>, u64)> {
        let mark = grade::random_id();
        let task = json!({"mark":mark,"module":c["module"],"fn":c["fn"],"args":args});
        let line = format!("{mark} {n}\n");
        let program = format!("/out/{out}/call");
        let classes = format!("/out/{out}/main:/out/{out}/call");
        let (args, input): (Vec<&str>, String) = match self.language {
            "Rust" => (vec![&program], line),
            "Java" => (
                vec![
                    "java",
                    "-Xmx512m",
                    "-XX:-UsePerfData",
                    "-cp",
                    &classes,
                    "TrialCall",
                ],
                line,
            ),
            "Go" => (
                vec![&program, "-test.run=^TestTrialCall$"],
                task.to_string(),
            ),
            "Python" => (
                vec!["python3", "-I", "/driver/driver.py"],
                task.to_string() + "\n",
            ),
            _ => (vec!["node", "/driver/driver.mjs"], task.to_string()),
        };
        let d = self.go(&self.src, false, &args, input.into_bytes(), CALL)?;
        Ok((reply(&d, &mark), d.ms))
    }
}
/// The one line that starts with the mark of this call.
fn reply(d: &Done, mark: &str) -> Result<Value, String> {
    if let Some(why) = d.failure() {
        let tail: String = String::from_utf8_lossy(&d.err)
            .trim()
            .chars()
            .take(300)
            .collect();
        return Err(format!("{why}. {tail}").trim().to_owned());
    }
    let text = String::from_utf8_lossy(&d.out);
    let all: Vec<_> = text.lines().filter_map(|l| l.strip_prefix(mark)).collect();
    match all.as_slice() {
        [one] => serde_json::from_str(one).map_err(|_| "unreadable value".into()),
        [] => Err("the program ended before it returned a value".into()),
        _ => Err("more than one value".into()),
    }
}

struct Seen {
    ok: bool,
    changed: bool,
    text: String,
    /// For later calls.
    value: Value,
}
/// What one call has to show.
fn judge(c: &Value, want: &Value, args: &Value, got: Result<Value, String>, ms: u64) -> Seen {
    let inner = args.as_array().into_iter().flatten().map(short);
    let name = c["fn"].as_str().unwrap_or_default();
    let name = format!("{name}({})", inner.collect::<Vec<_>>().join(", "));
    let seen = |ok, changed, text, value| Seen {
        ok,
        changed,
        text,
        value,
    };
    let got = match got {
        Ok(v) => v,
        Err(why) => return seen(false, false, format!("{name}: {why}"), Value::Null),
    };
    // Rust and Java pass inputs that cannot change.
    let changed = !got["args"].is_null() && got["args"] != *args;
    let note = if changed {
        ", and it changed its input"
    } else {
        ""
    };
    if let Some(error) = got["error"].as_array() {
        let wanted = c["throws"].as_str();
        let ok = wanted.is_some_and(|w| error.iter().any(|e| e == w));
        let kind = error.first().and_then(Value::as_str).unwrap_or("an error");
        let text = format!("{name} raised {kind} {}{note}", short(&got["text"]));
        return seen(ok && !changed, changed, text, Value::Null);
    }
    let value = got["value"].clone();
    if let Some(w) = c["throws"].as_str() {
        let text = format!("{name} returned {} instead of {w}{note}", short(&value));
        return seen(false, changed, text, value);
    }
    let path = c["pick"].as_str().unwrap_or_default();
    let mut ok = !changed;
    let mut text = match pick(&value, path) {
        Some(v) if c.get("want").is_none() => format!("{name} returned {}", short(&v)),
        Some(v) if v == *want => format!("{name} returned {} as expected", short(&v)),
        Some(v) => {
            ok = false;
            format!("{name} returned {} instead of {}", short(&v), short(want))
        }
        None => {
            ok = false;
            format!("{name} has no {path} in {}", short(&value))
        }
    };
    if let Some(max) = c["maxMs"].as_u64() {
        ok &= ms <= max;
        text += &format!(" in {ms} ms, allowed {max}");
    }
    seen(ok, changed, text + note, value)
}

/// The answer with a planted fault and its own tests. In Rust both are in one
/// file, so the tests are the part from the last `#[cfg(test)]` on.
fn faulty(source: &BTreeMap<String, String>, plan: &Value) -> Option<BTreeMap<String, String>> {
    let (name, fault) = plan["fault"][0].as_str().zip(plan["fault"][1].as_str())?;
    let mut all = source.clone();
    let text = all.get_mut(name)?;
    let tests = match name {
        "lib.rs" => &text[text.rfind("#[cfg(test)]")?..],
        _ => "",
    };
    *text = format!("{fault}{tests}");
    Some(all)
}

fn check(dir: &Path) -> R<Value> {
    let dir = fs::canonicalize(dir).map_err(|e| e.to_string())?;
    let task = read(dir.join("task.json"))?;
    let all = items()?;
    let item = code(&all, task["case"].as_str().ok_or("Missing case")?)?;
    ensure(
        task["tool"] == TOOL && task["plansSha256"] == digest(plans(id(item))?.as_bytes()),
        "Prepared by another version",
    )?;
    let plan = plan(id(item))?;
    let mut source = BTreeMap::new();
    for (name, sha) in task["files"].as_object().ok_or("Missing files")? {
        let text = fs::read_to_string(dir.join("src").join(name)).map_err(|e| e.to_string())?;
        ensure(
            *sha == digest(text.as_bytes()),
            "A file changed after prepare",
        )?;
        source.insert(name.clone(), text);
    }
    let mut n = 1;
    while dir.join(format!("try-{n}")).exists() {
        n += 1;
    }
    let here = dir.join(format!("try-{n}"));
    private_dir(&here)?;
    let language = item["language"].as_str().ok_or("Missing language")?;
    let b = Bench {
        language,
        image: image_id(image(language))
            .map_err(|e| format!("{e}. Pull {} first", image(language)))?,
        src: here.join("src"),
        drive: here.join("driver"),
        out: here.join("out"),
    };
    save(&b.src, &source)?;
    private_dir(&b.drive)?;
    private_dir(&b.out)?;
    let kind = if item["vectors"][0]["fn"] == "minutes" {
        include_str!("trial/minutes_test.go")
    } else {
        include_str!("trial/totals_test.go")
    };
    // Go wants all files of a package in one folder.
    let go = "set -e; o=$1; shift; mkdir /tmp/p; cp \"$@\" /tmp/p; cd /tmp/p; exec go test -c -o $o *.go\n";
    let programs: Vec<(&str, String)> = match language {
        "Rust" => vec![("call.rs", rust_program(item)?)],
        "Java" => vec![("TrialCall.java", java_program(item)?)],
        "Go" => vec![
            (
                "driver_test.go",
                include_str!("trial/driver_test.go").into(),
            ),
            ("call_test.go", kind.into()),
            ("go.sh", go.into()),
        ],
        "Python" => vec![("driver.py", include_str!("trial/driver.py").into())],
        _ => vec![("driver.mjs", include_str!("trial/driver.mjs").into())],
    };
    for (name, text) in programs {
        fs::write(b.drive.join(name), text).map_err(|e| e.to_string())?;
    }

    let count = item["checks"].as_array().ok_or("Missing checks")?.len();
    let mut lines: Vec<Vec<(bool, String)>> = vec![vec![]; count];
    let mut blocker = String::new();
    let wanted = plan["files"].as_array().into_iter().flatten();
    let missing: Vec<&str> = wanted
        .filter_map(Value::as_str)
        .filter(|f| !source.contains_key(*f))
        .collect();
    let [calls_built, tests_built] = b.build(&b.src, "a")?;
    if let Err(why) = &calls_built {
        blocker = "The solution does not build with its required functions.".into();
        lines[0].push((false, format!("{blocker} {why}")));
    }
    match &tests_built {
        Ok(()) => lines[0].extend(b.tests(&b.src, "a", &plan)?),
        Err(why) => lines[0].push((false, format!("the submitted tests do not build: {why}"))),
    }
    for f in &missing {
        lines[0].push((false, format!("{f} is missing")));
    }
    let (mut saved, mut log) = (BTreeMap::new(), vec![]);
    for (n, c) in calls(item, &plan).iter().enumerate() {
        let at = c["check"].as_u64().ok_or("Invalid plan")? as usize - 1;
        let want = expand(&c["want"], &saved, 0)?;
        let not_run = |why: String| Seen {
            ok: false,
            changed: false,
            text: why,
            value: Value::Null,
        };
        let name = c["fn"].as_str().unwrap_or_default();
        let (seen, ms) = match (&calls_built, expand(&c["args"], &saved, 0)) {
            (Err(_), _) => (not_run("not run, the solution does not build".into()), 0),
            (_, Err(why)) => (not_run(format!("{name} not run: {why}")), 0),
            (_, Ok(args)) => {
                let (got, ms) = b.call("a", n, c, &args)?;
                (judge(c, &want, &args, got, ms), ms)
            }
        };
        if seen.changed {
            lines[0].push((false, format!("the input changed in {name}")));
            blocker = "A function changes its input.".into();
        }
        if let Some(name) = c["save"].as_str().filter(|_| !seen.value.is_null()) {
            saved.insert(name.to_owned(), seen.value);
        }
        log.push(json!({"check":at+1,"ok":seen.ok,"ms":ms,"text":seen.text}));
        lines[at].push((seen.ok, seen.text));
    }
    // A test file decides its own exit status, so its success says little
    // until it has also failed on a faulty solution.
    let mut notice = json!("not measured");
    if let Some(faulty) = faulty(&source, &plan).filter(|_| lines[0].iter().all(|l| l.0)) {
        let src = here.join("src-faulty");
        save(&src, &faulty)?;
        // Tests may use helpers that the faulty solution lacks. That shows nothing.
        if let [_, Ok(())] = b.build(&src, "f")? {
            notice = json!(b.tests(&src, "f", &plan)?.iter().any(|t| !t.0));
        }
    }
    let _ = fs::remove_dir_all(&b.out);
    for note in task["notes"].as_array().into_iter().flatten() {
        // A missing file has its own line already.
        if let Some(note) = note.as_str().filter(|n| !n.ends_with("is missing")) {
            lines[0].push((true, format!("files of the answer: {note}")));
        }
    }
    let notice_text = format!("the submitted tests notice a planted fault: {notice}");
    lines[0].push((true, notice_text));
    let open: Vec<u64> = plan["read"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_u64)
        .collect();
    let checks: Vec<Value> = lines
        .iter()
        .enumerate()
        .map(|(i, all)| {
            let fine = !all.is_empty() && all.iter().all(|l| l.0);
            // Measured and fine, but part of the check is for a reader.
            let read = open.contains(&(i as u64 + 1)) || i == 0 && notice != true;
            let met = if fine && read {
                Value::Null
            } else {
                json!(fine)
            };
            let text: Vec<_> = all.iter().map(|l| l.1.as_str()).collect();
            json!({"check":i+1,"met":met,"evidence":text.join("; ")})
        })
        .collect();
    let report = json!({"tool":TOOL,"task":task,"image":image(language),"imageId":b.image,"checks":checks,
        "blocker":blocker,"calls":log,"testsNoticeFault":notice,"notes":task["notes"]});
    write_new(here.join("report.json"), &report)?;
    Ok(
        json!({"try":n,"checks":checks,"blocker":blocker,"testsNoticeFault":notice,"notes":task["notes"],"folder":here}),
    )
}

/// The observations of one report. Checks for a reader need `result.json`:
/// {"try":1,"checks":{"11":{"passed":true,"evidence":"..."}},"blocker":false,
/// "blockerEvidence":""}. It can lower any check, and never raise one.
fn observations(report: &Value, given: &Value, sha: &str) -> R<(Value, Value)> {
    let told = |v: &Value| {
        v.as_str()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_owned)
    };
    let mut seen = vec![];
    for c in report["checks"].as_array().ok_or("Missing checks")? {
        let more = &given["checks"][c["check"].to_string()];
        let mut passed = c["met"].as_bool();
        let mut text = c["evidence"].as_str().unwrap_or_default().to_owned();
        if !more.is_null() {
            let one = more["passed"].as_bool().ok_or("passed is true or false")?;
            ensure(
                !one || passed != Some(false),
                &format!("Check {} failed when it ran", c["check"]),
            )?;
            let why = told(&more["evidence"]).ok_or("Every check needs its evidence")?;
            passed = Some(one);
            text = format!("{why} Measured: {text}");
        }
        let passed =
            passed.ok_or_else(|| format!("Check {} needs a reader in result.json", c["check"]))?;
        let evidence = format!("{text} [code trial {}]", &sha[..12]);
        seen.push(json!({"passed":passed,"evidence":evidence}));
    }
    let own = report["blocker"].as_str().unwrap_or_default();
    let read = given["blocker"] == true;
    let why = told(&given["blockerEvidence"]).unwrap_or_default();
    ensure(!read || !why.is_empty(), "Say where the blocker shows")?;
    let text = format!("{own} {why}").trim().to_owned();
    Ok((
        json!(seen),
        json!({"is":read || !own.is_empty(),"evidence":text}),
    ))
}
fn take(run: &Path, key: &str, dir: &Path) -> R<Value> {
    let all = items()?;
    let item = code(&all, key)?;
    let _lock = acquire(run)?;
    let (study, text) = pages::answer(run, &all, key)?;
    let (_, task) = material(item, &text)?;
    let path = dir.join("result.json");
    let given = if path.exists() {
        read(path)?
    } else {
        json!({"try":1})
    };
    let n = given["try"].as_u64().ok_or("result.json names no try")?;
    let file = dir.join(format!("try-{n}/report.json"));
    let report = read(&file)?;
    ensure(
        report["task"] == task,
        "This folder belongs to another answer",
    )?;
    let sha = digest(&fs::read(file).map_err(|e| e.to_string())?);
    let (seen, blocker) = observations(&report, &given, &sha)?;
    pages::store(run, study, key, seen, blocker, vec![])
}

pub(super) fn execute(args: &[String]) -> R<Value> {
    let all: Vec<&str> = args.iter().map(String::as_str).collect();
    match all.as_slice() {
        ["prepare", run, key, dir] => prepare(Path::new(run), key, Path::new(dir)),
        ["check", dir] => check(Path::new(dir)),
        ["take", run, key, dir] => take(Path::new(run), key, Path::new(dir)),
        _ => Err(HELP.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_found_by_their_label() {
        let want = ["a.mjs", "b.mjs", "c.mjs", "N.md"];
        let text = "**a.mjs**\n\n```js\n1\n```\n```javascript title=\"b.mjs\"\n2\n```\nThen:\n```js\n// c.mjs\n3\n```\n`N.md`\n```markdown\nRun\n```sh\nx\n```\nend\n```\nA snippet from a.mjs and b.mjs:\n```js\n9\n```\n";
        let (f, notes) = files(text, &want);
        assert_eq!(f["a.mjs"], "1\n");
        assert_eq!(f["b.mjs"], "2\n");
        assert_eq!(f["c.mjs"], "// c.mjs\n3\n");
        assert_eq!(f["N.md"], "Run\n```sh\nx\n```\nend\n");
        assert!(notes.is_empty(), "{notes:?}");
        let (f, notes) = files("```rust\nfn a() {}\n```", &["lib.rs"]);
        assert_eq!((f.len(), notes.len()), (1, 1));
        let (f, notes) = files(
            "```a.mjs\nimport './core.mjs';\n```\n```core.mjs\n4\n```\n**more.mjs**\n```js\n5\n```\nRun it like more.mjs:\n```js\n6\n```\n```js\n7\n```\n```../up.mjs\n8\n```\n```a/b.mjs\n9\n```\n",
            &["a.mjs"],
        );
        assert_eq!(f["core.mjs"], "4\n");
        assert_eq!(f["more.mjs"], "5\n");
        assert_eq!(f["up.mjs"], "8\n");
        assert_eq!((f.len(), notes.len()), (4, 3), "{f:?} {notes:?}");
        let (f, _) = files("```main.rs\nfn a() {}\n```", &["lib.rs"]);
        assert!(f.len() == 1 && f.contains_key("lib.rs"));
        let java = ["Solution.java", "SolutionTest.java"];
        let one = "```java\nimport java.util.*;\n\npublic final class Solution {\n  public static class Solved {}\n}\n```\n";
        let two = "```java\npublic class SolutionTest{\n}\n```\n";
        let (f, notes) = files(&format!("{one}{two}"), &java);
        assert!(f["Solution.java"].contains("Solved") && f["SolutionTest.java"].contains("Test{"));
        assert_eq!((f.len(), notes.len()), (2, 2), "{notes:?}");
        // Two blocks that fit, and a label that names another file, decide nothing.
        let (f, notes) = files(&format!("{one}{one}{two}"), &java);
        assert_eq!((f.len(), notes.len()), (1, 2), "{notes:?}");
        assert!(notes.contains(&"Solution.java is missing".to_owned()));
        let (f, _) = files(&format!("**Old.java**\n{one}"), &java);
        assert!(!f.contains_key("Solution.java"));
        // A label wins, and then nothing is noted.
        let (f, notes) = files(
            &format!("**Solution.java**\n{one}**SolutionTest.java**\n{two}"),
            &java,
        );
        assert!(f.len() == 2 && notes.is_empty(), "{notes:?}");
        let (f, notes) = files("nothing", &["lib.rs"]);
        assert!(f.is_empty() && notes == ["lib.rs is missing"]);
    }
    #[test]
    fn plans_fit_their_cases() {
        let all = items().unwrap();
        let cases: Vec<_> = all.iter().filter(|i| i["domain"] == "code").collect();
        assert_eq!(cases.len(), 10);
        let open = held::tests().unwrap().is_some();
        for i in cases {
            if !open && held::CASES.contains(&id(i)) {
                assert_eq!(i["fold"], "validation");
                assert!(plan(id(i)).unwrap_err().contains(held::FILE));
                continue;
            }
            let p = plan(id(i)).unwrap();
            let n = i["checks"].as_array().unwrap().len();
            let mut covered = HashSet::from([1]);
            for c in calls(i, &p) {
                let at = c["check"].as_u64().unwrap() as usize;
                covered.insert(at);
                assert!(at > 1 && at <= n);
                assert!(p["files"].as_array().unwrap().contains(&c["module"]));
            }
            assert_eq!(covered.len(), n, "{}", id(i));
            for (k, v) in i["vectors"].as_array().unwrap().iter().enumerate() {
                let check = i["checks"][k + 1].as_str().unwrap();
                assert!(check.starts_with(v["fn"].as_str().unwrap()), "{check}");
            }
        }
    }
    #[test]
    fn every_case_has_a_fault_to_plant() {
        let open = held::tests().unwrap().is_some();
        for i in items().unwrap().iter().filter(|i| i["domain"] == "code") {
            if !open && held::CASES.contains(&id(i)) {
                continue;
            }
            let p = plan(id(i)).unwrap();
            let name = p["fault"][0].as_str().unwrap().to_owned();
            let own = "fn own() {}\n#[cfg(test)]\nmod tests {}\n".to_owned();
            let all = faulty(&BTreeMap::from([(name.clone(), own)]), &p).unwrap();
            assert!(!all[&name].contains("fn own()"));
            assert_eq!(all[&name].contains("mod tests"), name == "lib.rs");
        }
        let p = plan("3063fc5725823e60").unwrap();
        let no_tests = BTreeMap::from([("lib.rs".to_owned(), "fn a() {}".to_owned())]);
        assert!(faulty(&no_tests, &p).is_none());
    }
    #[test]
    fn sequences_and_earlier_values_are_filled_in() {
        let saved = BTreeMap::from([("r".to_owned(), json!({"a":[1, 2, {"b":7}]}))]);
        let v = json!([{"$each":[3, ["A", {"$i":[-1, 9]}]]}, {"$ref":"r.a.-1.b"}]);
        let want = json!([[["A", 9], ["A", 8], ["A", 7]], 7]);
        assert_eq!(expand(&v, &saved, 0).unwrap(), want);
        assert!(expand(&json!({"$ref":"x"}), &saved, 0).is_err());
    }
    #[test]
    fn only_the_right_value_passes() {
        let c = json!({"fn":"f","want":[1],"args":[[2]]});
        let args = json!([[2]]);
        let go = |got: Value| judge(&c, &json!([1]), &args, Ok(got), 5).ok;
        assert!(go(json!({"value":[1],"args":[[2]]})));
        assert!(!go(json!({"value":[1],"args":[[3]]})));
        assert!(!go(json!({"value":[1.0]})));
        assert!(!go(json!({"passed":true})));
        assert!(!go(json!({"error":["Error"],"text":""})));
        assert!(!judge(&c, &json!([1]), &args, Err("too slow".into()), 5).ok);
        let c = json!({"fn":"f","throws":"ValueError","args":[]});
        let go = |got: Value| judge(&c, &Value::Null, &json!([]), Ok(got), 5).ok;
        assert!(go(
            json!({"error":["JSONDecodeError", "ValueError"],"text":""})
        ));
        assert!(!go(json!({"error":["TypeError"],"text":""})) && !go(json!({"value":null})));
    }
    #[test]
    fn a_reader_completes_a_report_and_never_raises_it() {
        let r = json!({"blocker":"","checks":[{"check":1,"met":true,"evidence":"a"},{"check":2,"met":null,"evidence":"b"},{"check":3,"met":false,"evidence":"c"}]});
        let sha = "0123456789abcdef";
        assert!(observations(&r, &json!({"try":1}), sha).is_err());
        let one = |k: &str, p: bool| json!({"try":1,"checks":{"2":{"passed":true,"evidence":"read"},k:{"passed":p,"evidence":"read"}}});
        let (seen, blocker) = observations(&r, &one("1", false), sha).unwrap();
        let all: Vec<_> = seen
            .as_array()
            .unwrap()
            .iter()
            .map(|o| o["passed"].clone())
            .collect();
        assert_eq!(all, [json!(false), json!(true), json!(false)]);
        assert_eq!(blocker["is"], false);
        assert!(observations(&r, &one("3", true), sha).is_err());
    }
}
