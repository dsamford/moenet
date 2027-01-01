use super::*;
use std::fs;

pub struct Dir(pub PathBuf);
impl Dir {
    pub fn new() -> Self {
        let d = std::env::temp_dir().join(format!("moenet-share-{}", crypto::hex(&crypto::random::<8>().unwrap())));
        fs::create_dir(&d).unwrap();
        Self(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn bytes(n: usize) -> Vec<u8> {
    let mut x = 7u32;
    (0..n).map(|_| { x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (x >> 24) as u8 }).collect()
}

/// A folder with two files: one of 2 blocks and a bit, and a small one.
pub fn model() -> (Dir, Digest) {
    let d = Dir::new();
    fs::write(d.0.join("a.gguf"), bytes(2 * BLOCK as usize + 5)).unwrap();
    fs::write(d.0.join("b.gguf"), bytes(100)).unwrap();
    fs::write(d.0.join("secret.txt"), "private").unwrap();
    let sha256 = describe(&d.0, "a.gguf, b.gguf").unwrap();
    (d, sha256)
}

fn error<T>(r: Result<T>) -> String {
    r.err().expect("expected an error").to_string()
}

/// All blocks from one folder into another.
fn copy(from: &Folder, to: &Path, i: usize, blocks: u64) -> Result<Option<Incoming>> {
    let Some(mut f) = Incoming::open(to, &from.layout.items[i])? else { return Ok(None) };
    for _ in 0..blocks {
        let Some(index) = f.progress.ask() else { break };
        let (d, b) = from.block(i, index)?;
        f.put(d, &b)?;
    }
    Ok(Some(f))
}

#[test]
fn the_published_lists_are_read() {
    // The same kinds as in the published splits.
    let sha = "a".repeat(64);
    let entry = |f: &str| format!(r#"{{"file":"{f}","bytes":5,"sha256":"{sha}","blocks":[1]}}"#);
    let nano = format!(
        r#"{{"kind":"moenet-layers-v1","profile":"x","license":"L.md","spine":"spine.gguf","spineBytes":7,"spineSha256":"{sha}","head":{},"tail":{},"layers":[{},{},{}]}}"#,
        entry("mtp.gguf"), entry("tail.gguf"), entry("1.gguf"), entry("2.gguf"), entry("3.gguf"));
    let l = Layout::parse(&nano, crypto::sha(nano.as_bytes())).unwrap();
    let parts: Vec<_> = l.items.iter().map(|i| i.part.as_str()).collect();
    assert_eq!(parts, ["license", "spine", "mtp", "1", "2", "3", "tail"]);
    assert_eq!((l.items[1].bytes, l.items[6].file.as_str(), l.name), (7, "tail.gguf", "layers.json"));
    assert_eq!(l.choose("2-3, mtp").unwrap(), [0, 2, 4, 5]);
    assert_eq!(l.choose("all").unwrap().len(), 7);
    for bad in ["", "4", "1-4", "0-1", "3-1", "1-999999999999", "../x", "license,"] {
        assert!(l.choose(bad).is_err(), "{bad}");
    }
    let flash = format!(
        r#"{{"kind":"moenet-flash-layout-v1","license":{},"spine":{},"mtp":{},"tail":{},"layers":[{}]}}"#,
        entry("L.md"), entry("s.gguf"), entry("m.gguf"), entry("t.gguf"), entry("1.gguf"));
    assert_eq!(Layout::parse(&flash, crypto::sha(flash.as_bytes())).unwrap().items.len(), 5);
    assert!(Layout::parse(&flash, crypto::sha(b"other")).is_err());
}

#[test]
fn a_list_names_plain_files_only() {
    let list = |files: &[(&str, &str, u64)]| {
        let files = files.iter().map(|(p, f, b)| Entry { part: p.to_string(), file: f.to_string(), bytes: *b, sha256: "b".repeat(64) });
        let text = serde_json::to_string(&Own { kind: "moenet-files-v1".into(), files: files.collect() }).unwrap();
        Layout::parse(&text, crypto::sha(text.as_bytes()))
    };
    assert!(list(&[("a", "a.gguf", 1), ("b", "b.gguf", LARGEST)]).is_ok());
    for bad in ["../a", "/a", "a/b", "a\\b", "C:a", ".a", "", "a.", "nul", "COM1.gguf", "a.partial", "a.Blocks", "a b", "\u{e4}", "moenet-files.json"] {
        assert!(list(&[("a", bad, 1)]).is_err(), "{bad}");
    }
    assert!(list(&[]).is_err());
    assert!(list(&[("a", "a", 0)]).is_err() && list(&[("a", "a", LARGEST + 1)]).is_err());
    assert!(list(&[("a", "a.gguf", 1), ("b", "A.GGUF", 1)]).is_err() && list(&[("a", "a", 1), ("a", "b", 1)]).is_err());
}

#[test]
fn a_file_arrives_after_interruptions() {
    let (from, sha256) = model();
    let to = Dir::new();
    let folder = Folder::open(&from.0, sha256, "all").unwrap();
    assert_eq!(folder.has(), [0, 1]);
    let partial = to.0.join("a.gguf.partial");
    let done = |r: Result<Option<Incoming>>| r.unwrap().unwrap().progress.done();
    assert_eq!(done(copy(&folder, &to.0, 0, 1)), 1);
    // Two programs at once.
    let first = copy(&folder, &to.0, 0, 0).unwrap();
    assert!(error(Incoming::open(&to.0, &folder.layout.items[0])).contains("another program"));
    drop(first);
    // A crash leaves more bytes than digests, or the other way round.
    let good = fs::read(&partial).unwrap();
    fs::write(&partial, [good.clone(), vec![0; 999]].concat()).unwrap();
    assert_eq!(done(copy(&folder, &to.0, 0, 0)), 1);
    assert_eq!(fs::metadata(&partial).unwrap().len(), BLOCK);
    assert_eq!(done(copy(&folder, &to.0, 0, 1)), 2);
    fs::write(&partial, &good).unwrap();
    assert_eq!(done(copy(&folder, &to.0, 0, 0)), 1);
    assert_eq!(missing(&to.0, &folder.layout, &[0, 1]).unwrap(), [0, 1]);
    // A damaged block is fetched again.
    let mut bad = good.clone();
    bad[BLOCK as usize - 1] ^= 1;
    fs::write(&partial, &bad).unwrap();
    assert_eq!(done(copy(&folder, &to.0, 0, 0)), 0);
    assert!(!to.0.join("a.gguf").exists());
    copy(&folder, &to.0, 0, 9).unwrap().unwrap().finish().unwrap();
    assert!(fs::read(to.0.join("a.gguf")).unwrap() == fs::read(from.0.join("a.gguf")).unwrap());
    let mut names: Vec<_> = fs::read_dir(&to.0).unwrap().map(|e| e.unwrap().file_name()).collect();
    names.sort();
    assert_eq!(names, ["a.gguf"]);
    assert_eq!(missing(&to.0, &folder.layout, &[0, 1]).unwrap(), [1]);
    // A crash between the last two steps.
    fs::hard_link(to.0.join("a.gguf"), &partial).unwrap();
    assert!(Incoming::open(&to.0, &folder.layout.items[0]).unwrap().is_none() && !partial.exists());
    verify(&to.0, &folder.layout.items[0]).unwrap();
    let f = fs::OpenOptions::new().write(true).open(to.0.join("a.gguf")).unwrap();
    (&f).write_all(b"?").unwrap();
    assert!(verify(&to.0, &folder.layout.items[0]).is_err());
}

#[test]
fn a_wrong_file_never_gets_its_name() {
    let (from, sha256) = model();
    let to = Dir::new();
    let folder = Folder::open(&from.0, sha256, "all").unwrap();
    let item = &folder.layout.items[0];
    let mut f = Incoming::open(&to.0, item).unwrap().unwrap();
    let b = vec![0; BLOCK as usize];
    assert!(error(f.put(crypto::sha(&b), &b)).contains("nobody asked"));
    f.progress.ask();
    assert!(error(f.put(crypto::sha(b"other"), &b)).contains("damaged"));
    assert!(error(f.put(crypto::sha(&b[1..]), &b[1..])).contains("damaged"));
    // Good digests for wrong bytes: only the whole file shows it.
    f.put(crypto::sha(&b), &b).unwrap();
    f.progress.ask();
    f.put(crypto::sha(&b), &b).unwrap();
    f.progress.ask();
    f.put(crypto::sha(&b[..5]), &b[..5]).unwrap();
    assert!(f.progress.is_whole());
    let e = f.finish().unwrap_err();
    assert!(e.is::<Final>() && e.to_string().contains("wrong SHA-256"));
    assert_eq!(fs::read_dir(&to.0).unwrap().count(), 0);
    // Not whole yet.
    let f = copy(&folder, &to.0, 0, 2).unwrap().unwrap();
    assert!(f.finish().is_err() && !to.0.join("a.gguf").exists());
    // Something else has the name, also if it comes at the last moment.
    let f = copy(&folder, &to.0, 1, 1).unwrap().unwrap();
    fs::write(to.0.join("b.gguf"), "mine").unwrap();
    assert!(error(f.finish()).contains("cannot save"));
    assert!(error(missing(&to.0, &folder.layout, &[1])).contains("another size"));
    assert_eq!(fs::read(to.0.join("b.gguf")).unwrap(), b"mine");
}

#[cfg(unix)]
#[test]
fn links_are_never_followed() {
    use std::os::unix::fs::symlink;
    let (from, sha256) = model();
    let (to, other) = (Dir::new(), Dir::new());
    let folder = Folder::open(&from.0, sha256, "all").unwrap();
    let victim = other.0.join("victim");
    fs::write(&victim, "mine").unwrap();
    for end in ["", ".partial", ".blocks"] {
        let link = to.0.join(format!("b.gguf{end}"));
        symlink(&victim, &link).unwrap();
        assert!(Incoming::open(&to.0, &folder.layout.items[1]).is_err(), "{end}");
        fs::remove_file(&link).unwrap();
    }
    symlink(&victim, to.0.join(OWN)).unwrap();
    assert!(folder.layout.save(&to.0).is_err());
    assert_eq!(fs::read(&victim).unwrap(), b"mine");
    // Nor by the one who shares.
    fs::rename(from.0.join("b.gguf"), other.0.join("b")).unwrap();
    symlink(other.0.join("b"), from.0.join("b.gguf")).unwrap();
    assert!(Folder::open(&from.0, sha256, "all").is_err() && folder.block(1, 0).is_err());
    fs::remove_file(from.0.join("b.gguf")).unwrap();
    rustix::fs::mknodat(rustix::fs::CWD, from.0.join("b.gguf"), rustix::fs::FileType::Fifo, 0o600.into(), 0).unwrap();
    assert!(Folder::open(&from.0, sha256, "all").is_err());
}

#[test]
fn only_the_files_in_the_list_leave() {
    let (from, sha256) = model();
    let folder = Folder::open(&from.0, sha256, "b.gguf").unwrap();
    let digest = |i: usize| folder.layout.items[i].sha256;
    assert_eq!((folder.has(), folder.find(digest(1), 0)), (vec![1], Some(1)));
    // Not shared, not a block, not in the list.
    assert!(folder.find(digest(0), 0).is_none() && folder.find(digest(1), 1).is_none());
    assert!(folder.find(crypto::sha(b"private"), 0).is_none() && folder.find(sha256, 0).is_none());
    assert!(folder.block(0, 0).is_err() && folder.block(1, 1).is_err());
    assert_eq!(folder.block(1, 0).unwrap().1, bytes(100));
    // Changed after the check.
    fs::write(from.0.join("b.gguf"), [1; 100]).unwrap();
    assert!(error(folder.block(1, 0)).contains("has changed"));
    // Of the right size, but another file. It isn't read a second time.
    let folder = Folder::open(&from.0, sha256, "all").unwrap();
    assert!(error(folder.block(1, 0)).contains("damaged"));
    fs::write(from.0.join("b.gguf"), bytes(100)).unwrap();
    assert!(error(folder.block(1, 0)).contains("damaged"));
    // Another size isn't even offered.
    fs::write(from.0.join("b.gguf"), [1; 99]).unwrap();
    assert_eq!(Folder::open(&from.0, sha256, "all").unwrap().has(), [0]);
    assert!(Folder::open(&from.0, sha256, "b.gguf").is_err());
    assert!(Folder::open(&from.0, crypto::sha(b"x"), "all").is_err());
}

#[test]
fn another_model_needs_another_folder() {
    let (a, one) = model();
    let layout = Layout::read(&a.0, one).unwrap();
    layout.save(&a.0).unwrap();
    assert!(error(describe(&a.0, "b.gguf")).contains("another model"));
    assert!(platform::free(&a.0).unwrap() > 0);
}
