//! Log lines of programs that compute on a card. std's `eprintln!` panics
//! once nobody reads them any more, for example after the program that
//! started this one was killed, and the card may be working just then.
//! Declared first in a crate, this one replaces it in all later modules.
#[allow(unused_macros)]
macro_rules! eprintln {
    ($($arg:tt)*) => {{
        use std::io::Write as _;
        // One write per line, so that lines of two threads don't mix.
        let line = format!("{}\n", format_args!($($arg)*));
        let _ = std::io::stderr().write_all(line.as_bytes());
    }};
}

#[cfg(test)]
mod tests {
    use std::{
        io::{BufRead, BufReader, Read},
        process::{Command, Stdio},
    };

    /// The child of the test below.
    #[test]
    #[ignore]
    fn child() {
        eprintln!("first {}", 1);
        // Until the parent has closed the other end of the log.
        std::io::stdin().read_to_end(&mut vec![]).unwrap();
        eprintln!("nobody reads this");
        std::thread::spawn(|| eprintln!("nor this")).join().unwrap();
        println!("still working");
    }

    #[test]
    fn a_closed_log_ends_nothing() {
        let name = format!("{}::child", module_path!().split_once("::").unwrap().1);
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "--nocapture", &name])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let mut log = BufReader::new(child.stderr.take().unwrap());
        let mut line = String::new();
        log.read_line(&mut line).unwrap();
        assert_eq!(line, "first 1\n");
        drop(log);
        drop(child.stdin.take());
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success(), "{:?}", out.status);
        assert!(String::from_utf8_lossy(&out.stdout).contains("still working"));
    }
}
