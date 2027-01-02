//! Why HIP finds no device on Linux. AMD's runtime opens every card that the
//! kernel lists, before it applies ROCR_VISIBLE_DEVICES, and gives up if one
//! can't be opened. Docker hides the other cards, rootless Podman can't.
use std::{fs, io, path::Path};

const NODES: &str = "/sys/class/kfd/kfd/topology/nodes";

/// The render node of each AMD card that the kernel lists for this process.
fn listed(nodes: &Path) -> Vec<String> {
    let Ok(dir) = fs::read_dir(nodes) else {
        return vec![];
    };
    dir.flatten()
        .filter_map(|n| {
            // 0 is a processor. A card of another container can't be read.
            let id = fs::read_to_string(n.path().join("gpu_id")).ok()?;
            if id.trim().parse::<u32>().ok()? == 0 {
                return None;
            }
            let text = fs::read_to_string(n.path().join("properties")).ok()?;
            let minor = text
                .lines()
                .find_map(|l| l.strip_prefix("drm_render_minor "))?;
            Some(format!("/dev/dri/renderD{}", minor.trim()))
        })
        .collect()
}

fn open(path: &str) -> io::Result<()> {
    fs::File::options()
        .read(true)
        .write(true)
        .open(path)
        .map(drop)
}

/// One sentence, short enough for the 200 characters that moenet-net shows.
fn reason(cards: &[String], open: impl Fn(&str) -> io::Result<()>) -> &'static str {
    let denied =
        |r: &io::Result<()>| matches!(r, Err(e) if e.kind() == io::ErrorKind::PermissionDenied);
    match open("/dev/kfd") {
        r if denied(&r) => return "No permission for /dev/kfd, often the group render is missing",
        Err(_) => {
            return "/dev/kfd is missing here: no amdgpu driver, or not passed into the container"
        }
        Ok(()) => {}
    }
    if cards.is_empty() {
        return "The amdgpu driver lists no card for this process";
    }
    let results: Vec<_> = cards.iter().map(|c| open(c)).collect();
    if results.iter().any(denied) {
        "No permission for the render node of every AMD card, often the group render is missing"
    } else if results.iter().any(Result::is_err) {
        "AMD's runtime must open every AMD card that it sees. Pass all their render nodes into the container, choose one with ROCR_VISIBLE_DEVICES"
    } else {
        "All AMD cards can be opened. Check ROCR_VISIBLE_DEVICES and HIP_VISIBLE_DEVICES"
    }
}

pub(super) fn explain() -> &'static str {
    reason(&listed(Path::new(NODES)), open)
}

#[test]
fn names_the_cause_of_a_missing_device() {
    use io::ErrorKind::{NotFound, PermissionDenied};
    let cards = ["/dev/dri/renderD128", "/dev/dri/renderD129"].map(String::from);
    let why = |cards: &[String], bad: &str, kind: io::ErrorKind| {
        reason(cards, |p| if p == bad { Err(kind.into()) } else { Ok(()) })
    };
    let all = [
        (
            why(&cards, "/dev/dri/renderD129", NotFound),
            "every AMD card that it sees",
        ),
        (
            why(&cards, "/dev/dri/renderD128", PermissionDenied),
            "No permission for the render",
        ),
        (
            why(&cards, "/dev/kfd", PermissionDenied),
            "No permission for /dev/kfd",
        ),
        (why(&cards, "/dev/kfd", NotFound), "/dev/kfd is missing"),
        (why(&[], "", NotFound), "lists no card"),
        (why(&cards, "", NotFound), "All AMD cards"),
    ];
    for (text, part) in all {
        assert!(text.contains(part), "{text}");
        let line = format!("Error: \"HIP initialize: hipErrorNoDevice (100). {text}\"");
        assert!(line.len() <= 200, "{}: {line}", line.len());
    }
}

#[test]
fn lists_only_readable_cards() {
    let dir = std::env::temp_dir().join(format!("moenet-kfd-{}", std::process::id()));
    for (node, id, minor) in [(0, Some("0"), 0), (1, Some("55174"), 128), (2, None, 129)] {
        let node = dir.join(node.to_string());
        fs::create_dir_all(&node).unwrap();
        if let Some(id) = id {
            fs::write(node.join("gpu_id"), format!("{id}\n")).unwrap();
        }
        fs::write(
            node.join("properties"),
            format!("simd_count 1\ndrm_render_minor {minor}\n"),
        )
        .unwrap();
    }
    let found = listed(&dir);
    fs::remove_dir_all(&dir).unwrap();
    assert_eq!(found, ["/dev/dri/renderD128"]);
    assert!(listed(Path::new("/nonexistent")).is_empty());
}
