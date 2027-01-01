//! What differs between systems: private folders, the local control channel
//! and whether another process still runs.
use crate::Result;
use std::path::Path;
use tokio::process::Child;

#[cfg(unix)]
mod system {
    use super::*;
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};
    pub use tokio::net::UnixStream as Stream;

    pub fn private_dir(dir: &Path) -> Result<()> {
        if !dir.exists() {
            std::fs::DirBuilder::new().recursive(true).mode(0o700).create(dir)?;
        }
        let m = std::fs::symlink_metadata(dir)?;
        if !m.is_dir() || m.uid() != rustix::process::getuid().as_raw() || m.mode() & 0o077 != 0 {
            return Err("use a private, user-owned state folder (0700)".into());
        }
        Ok(())
    }

    /// Keys must not end in a crash file, or be read by other programs of the
    /// same user. Programs that this one starts are not affected on Linux.
    pub fn no_dumps() -> Result<()> {
        #[cfg(target_os = "linux")]
        rustix::process::set_dumpable_behavior(rustix::process::DumpableBehavior::NotDumpable)?;
        #[cfg(not(target_os = "linux"))]
        rustix::process::setrlimit(
            rustix::process::Resource::Core,
            rustix::process::Rlimit { current: Some(0), maximum: Some(0) },
        )?;
        Ok(())
    }

    pub struct Listener(tokio::net::UnixListener, String);

    impl Listener {
        /// Inside the private folder. A path that is too long for a socket
        /// goes to the temporary folder with an unguessable name.
        pub fn bind(state: &Path, name: &str) -> Result<Self> {
            let mut path = state.join(format!("{name}.sock"));
            if path.as_os_str().len() > 100 {
                path = std::env::temp_dir().join(name);
            }
            let socket = tokio::net::UnixListener::bind(&path)?;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
            let path = path.to_str().ok_or("expected a readable state path")?.into();
            Ok(Self(socket, path))
        }

        pub fn path(&self) -> &str {
            &self.1
        }

        /// Only processes of the same user get past this.
        pub async fn accept(&mut self) -> Result<Stream> {
            let (s, _) = self.0.accept().await?;
            if s.peer_cred()?.uid() != rustix::process::getuid().as_raw() {
                return Err("another user opened the control socket".into());
            }
            Ok(s)
        }
    }

    impl Drop for Listener {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.1);
        }
    }

    pub async fn connect(path: &str) -> std::io::Result<Stream> {
        Stream::connect(path).await
    }

    pub fn host() -> String {
        rustix::system::uname().nodename().to_string_lossy().into_owned()
    }

    /// Ctrl-C or the usual stop request of a service manager.
    pub async fn stopped() {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => tokio::select! {
                _ = tokio::signal::ctrl_c() => (),
                _ = term.recv() => (),
            },
            Err(_) => drop(tokio::signal::ctrl_c().await),
        }
    }

    /// Bytes that this user may still write there.
    pub fn free(dir: &Path) -> Result<u64> {
        let s = rustix::fs::statvfs(dir)?;
        Ok(s.f_bavail.saturating_mul(s.f_frsize))
    }

    /// Asks an engine to end in order.
    pub fn stop(child: &Child) -> Result<()> {
        let pid = child.id().and_then(|n| rustix::process::Pid::from_raw(n as i32));
        // Without an ID it has already ended.
        pid.map_or(Ok(()), |pid| Ok(rustix::process::kill_process(pid, rustix::process::Signal::TERM)?))
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    use std::{
        pin::Pin,
        process::{Command, Output},
        task::{Context, Poll},
        time::Duration,
    };
    use tokio::{
        io::{AsyncRead, AsyncWrite, ReadBuf},
        net::windows::named_pipe::{ClientOptions, NamedPipeClient, NamedPipeServer, ServerOptions},
    };

    fn tool(name: &str, args: &[&str]) -> Result<Output> {
        let root = std::env::var_os("SystemRoot").ok_or("SystemRoot isn't set")?;
        let out = Command::new(Path::new(&root).join("System32").join(name)).args(args).output()?;
        if !out.status.success() {
            return Err(format!("{name} failed").into());
        }
        Ok(out)
    }

    /// A new folder inherits nothing and belongs to one user. Its rights and
    /// those of its files are checked at every start, also after a start that
    /// failed half way.
    pub fn private_dir(dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        if !std::fs::symlink_metadata(dir)?.is_dir() {
            return Err("use a private state folder".into());
        }
        let out = tool("whoami.exe", &["/user", "/fo", "csv", "/nh"])?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let sid: String = text
            .find("S-1-")
            .map(|i| text[i..].chars().take_while(|c| *c == 'S' || *c == '-' || c.is_ascii_digit()).collect())
            .ok_or("cannot identify the owner of the state folder")?;
        let path = dir.to_str().ok_or("expected a readable state path")?;
        if std::fs::read_dir(dir)?.next().is_none() {
            tool("icacls.exe", &[path, "/inheritance:r", "/grant:r", &format!("*{sid}:(OI)(CI)F")])?;
        }
        // The path goes through the environment, never into the script.
        let script = "$ErrorActionPreference='Stop'; $d=$env:MOENET_DIR; \
            [Console]::WriteLine([IO.Directory]::GetAccessControl($d).Sddl); \
            foreach($f in [IO.Directory]::GetFiles($d)){[Console]::WriteLine([IO.File]::GetAccessControl($f).Sddl)}";
        let root = std::env::var_os("SystemRoot").ok_or("SystemRoot isn't set")?;
        let out = Command::new(Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .env("MOENET_DIR", path)
            .output()?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let mut all = text.lines();
        let good = out.status.success()
            && all.next().is_some_and(|l| private_sddl(l, &sid, true))
            && all.all(|l| private_sddl(l, &sid, false));
        if !good {
            return Err(format!("other users may open {path}. Use a new state folder").into());
        }
        Ok(())
    }

    /// Windows keeps crash files only for programs that an administrator
    /// names, or sends them to Microsoft if the user agreed.
    pub fn no_dumps() -> Result<()> {
        Ok(())
    }

    pub enum Stream {
        Server(NamedPipeServer),
        Client(NamedPipeClient),
    }

    macro_rules! either {
        ($self:ident, $s:ident => $e:expr) => {
            match $self.get_mut() {
                Stream::Server($s) => $e,
                Stream::Client($s) => $e,
            }
        };
    }

    impl AsyncRead for Stream {
        fn poll_read(self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<std::io::Result<()>> {
            either!(self, s => Pin::new(s).poll_read(c, b))
        }
    }

    impl AsyncWrite for Stream {
        fn poll_write(self: Pin<&mut Self>, c: &mut Context<'_>, b: &[u8]) -> Poll<std::io::Result<usize>> {
            either!(self, s => Pin::new(s).poll_write(c, b))
        }
        fn poll_flush(self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            either!(self, s => Pin::new(s).poll_flush(c))
        }
        fn poll_shutdown(self: Pin<&mut Self>, c: &mut Context<'_>) -> Poll<std::io::Result<()>> {
            either!(self, s => Pin::new(s).poll_shutdown(c))
        }
    }

    pub struct Listener(NamedPipeServer, String);

    impl Listener {
        /// The pipe has an unguessable name. Its token is in the private folder.
        pub fn bind(_state: &Path, name: &str) -> Result<Self> {
            let path = format!(r"\\.\pipe\{name}");
            let first = ServerOptions::new().first_pipe_instance(true).create(&path)?;
            Ok(Self(first, path))
        }

        pub fn path(&self) -> &str {
            &self.1
        }

        pub async fn accept(&mut self) -> Result<Stream> {
            self.0.connect().await?;
            let next = ServerOptions::new().create(&self.1)?;
            Ok(Stream::Server(std::mem::replace(&mut self.0, next)))
        }
    }

    pub async fn connect(path: &str) -> std::io::Result<Stream> {
        const BUSY: i32 = 231;
        for _ in 0..40 {
            match ClientOptions::new().open(path) {
                Err(e) if e.raw_os_error() == Some(BUSY) => tokio::time::sleep(Duration::from_millis(50)).await,
                other => return other.map(Stream::Client),
            }
        }
        Err(std::io::ErrorKind::TimedOut.into())
    }

    pub fn host() -> String {
        std::env::var("COMPUTERNAME").unwrap_or_default()
    }

    pub async fn stopped() {
        let _ = tokio::signal::ctrl_c().await;
    }

    pub fn free(dir: &Path) -> Result<u64> {
        let script = "$ErrorActionPreference='Stop'; \
            [Console]::WriteLine([IO.DriveInfo]::new([IO.Path]::GetPathRoot($env:MOENET_DIR)).AvailableFreeSpace)";
        let root = std::env::var_os("SystemRoot").ok_or("SystemRoot isn't set")?;
        let out = Command::new(Path::new(&root).join(r"System32\WindowsPowerShell\v1.0\powershell.exe"))
            .args(["-NoProfile", "-NonInteractive", "-Command", script])
            .env("MOENET_DIR", dir)
            .output()?;
        let text = String::from_utf8_lossy(&out.stdout);
        Ok(text.trim().parse().map_err(|_| "cannot read the free space of this disk")?)
    }

    /// Windows has nothing for this. The engine ends once it has loaded.
    pub fn stop(_: &Child) -> Result<()> {
        Ok(())
    }
}

/// Windows describes rights in this text form. Only this user, administrators
/// and the system may be named, and a folder must not inherit more.
#[cfg_attr(not(windows), allow(dead_code))]
fn private_sddl(text: &str, user: &str, folder: bool) -> bool {
    // LA is the built-in administrator's own account.
    let trusted = |who: &str| who == user || who == "SY" || who == "BA" || who == "LA" && user.ends_with("-500");
    let Some((owner, rest)) = text.trim().strip_prefix("O:").and_then(|t| t.split_once("G:")) else { return false };
    let Some((_, list)) = rest.split_once("D:") else { return false };
    // The system's audit list may follow.
    let list = list.split("S:").next().unwrap_or_default();
    let Some(at) = list.find('(') else { return false };
    let (flags, entries) = list.split_at(at);
    let Some(entries) = entries.strip_prefix('(').and_then(|e| e.strip_suffix(')')) else { return false };
    trusted(owner)
        && flags.chars().all(|c| matches!(c, 'P' | 'A' | 'I' | 'R'))
        && (!folder || flags.contains('P'))
        && entries.split(")(").all(|e| {
            let parts: Vec<_> = e.split(';').collect();
            parts.len() == 6 && (parts[0] == "D" || parts[0] == "A" && trusted(parts[5]))
        })
}

pub use system::*;

#[cfg(test)]
mod tests {
    use super::private_sddl;

    #[test]
    fn only_this_user_may_open_the_folder() {
        const ME: &str = "S-1-5-21-1-2-3-1001";
        let t = |s: &str| s.replace("ME", ME);
        let ok = |s: &str, folder| private_sddl(&t(s), ME, folder);
        assert!(ok("O:MEG:S-1-5-21-1-2-3-513D:PAI(A;OICI;FA;;;ME)", true));
        assert!(ok("O:BAG:S-1-5-21-1-2-3-513D:PAI(A;OICI;FA;;;ME)(A;;FA;;;SY)(D;;FA;;;WD)S:AI(AU;SA;FA;;;WD)", true));
        assert!(ok("O:MEG:DUD:AI(A;ID;FA;;;ME)", false));
        let builtin = "O:LAG:DUD:PAI(A;OICI;FA;;;LA)";
        assert!(private_sddl(builtin, "S-1-5-21-1-2-3-500", true) && !private_sddl(builtin, ME, true));
        for bad in [
            "O:MEG:DUD:AI(A;ID;FA;;;ME)",               // inherits
            "O:MEG:DUD:PAI(A;OICI;FA;;;ME)(A;;FR;;;BU)", // users may read
            "O:MEG:DUD:PAI(A;;FR;;;WD)",
            "O:MEG:DUD:PAI(A;;FA;;;ME0)",                // another user
            "O:S-1-5-21-1-2-3-1002G:DUD:PAI(A;;FA;;;ME)",
            "O:MEG:DUD:PNO_ACCESS_CONTROL",              // everybody
            "O:MEG:DUD:P",
            "O:MEG:DU",
            "O:MEG:DUD:PAI(XA;;FA;;;ME;(WIN://x))",
            "",
        ] {
            assert!(!ok(bad, true), "{bad}");
        }
    }
}
