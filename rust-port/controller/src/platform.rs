//! What differs between systems: private folders, the local control channel
//! and whether another process still runs.
use crate::Result;
use std::path::Path;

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
}

#[cfg(windows)]
mod system {
    use super::*;
    use crate::framed::Framed;
    use moenet_windows as calls;
    use std::{
        pin::Pin,
        task::{Context, Poll},
        time::Duration,
    };
    use tokio::{
        io::{AsyncRead, AsyncWrite, ReadBuf},
        net::windows::named_pipe::{ClientOptions, NamedPipeClient, NamedPipeServer},
    };

    /// A new folder inherits nothing and belongs to one user. Its rights and
    /// those of its files are checked at every start, also after a start that
    /// failed half way.
    pub fn private_dir(dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        if !std::fs::symlink_metadata(dir)?.is_dir() {
            return Err("use a private state folder".into());
        }
        let user = calls::user()?;
        if std::fs::read_dir(dir)?.next().is_none() {
            calls::protect(dir, &user)?;
        }
        let mut good = private_sddl(&calls::rights(dir)?, &user, true);
        for f in std::fs::read_dir(dir)? {
            let f = f?;
            // Folders are checked when they are opened as state folders.
            if !f.file_type()?.is_dir() {
                good &= private_sddl(&calls::rights(&f.path())?, &user, false);
            }
        }
        if !good {
            return Err(format!("other users may open {}. Use a new state folder on an NTFS disk", dir.display()).into());
        }
        Ok(())
    }

    /// Windows keeps crash files only for programs that an administrator
    /// names, or sends them to Microsoft if the user agreed.
    pub fn no_dumps() -> Result<()> {
        Ok(())
    }

    pub enum Pipe {
        Server(NamedPipeServer),
        Client(NamedPipeClient),
    }

    macro_rules! either {
        ($self:ident, $s:ident => $e:expr) => {
            match $self.get_mut() {
                Pipe::Server($s) => $e,
                Pipe::Client($s) => $e,
            }
        };
    }

    impl AsyncRead for Pipe {
        fn poll_read(self: Pin<&mut Self>, c: &mut Context<'_>, b: &mut ReadBuf<'_>) -> Poll<std::io::Result<()>> {
            either!(self, s => Pin::new(s).poll_read(c, b))
        }
    }

    impl AsyncWrite for Pipe {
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

    pub type Stream = Framed<Pipe>;

    pub struct Listener(NamedPipeServer, String);

    impl Listener {
        /// Only this user can open the pipe. It also has an unguessable name,
        /// and its token is in the private folder.
        pub fn bind(_state: &Path, name: &str) -> Result<Self> {
            let path = format!(r"\\.\pipe\{name}");
            let first = calls::pipe(&path, true)?;
            Ok(Self(first, path))
        }

        pub fn path(&self) -> &str {
            &self.1
        }

        pub async fn accept(&mut self) -> Result<Stream> {
            self.0.connect().await?;
            let next = calls::pipe(&self.1, false)?;
            Ok(Framed::new(Pipe::Server(std::mem::replace(&mut self.0, next))))
        }
    }

    pub async fn connect(path: &str) -> std::io::Result<Stream> {
        const BUSY: i32 = 231;
        for _ in 0..40 {
            match ClientOptions::new().open(path) {
                Err(e) if e.raw_os_error() == Some(BUSY) => tokio::time::sleep(Duration::from_millis(50)).await,
                other => return other.map(|c| Framed::new(Pipe::Client(c))),
            }
        }
        Err(std::io::ErrorKind::TimedOut.into())
    }

    pub fn host() -> String {
        std::env::var("COMPUTERNAME").unwrap_or_default()
    }

    pub use moenet_windows::free;

    /// Ctrl-C, Ctrl-Break, a closed window, or the end of the login session.
    /// For the last two, Windows ends this program after some seconds. An
    /// engine has no window, sees its closed input and ends in order.
    pub async fn stopped() {
        use tokio::signal::windows as on;
        let all = || Ok::<_, std::io::Error>((on::ctrl_break()?, on::ctrl_close()?, on::ctrl_logoff()?, on::ctrl_shutdown()?));
        match all() {
            Ok((mut a, mut b, mut c, mut d)) => tokio::select! {
                _ = tokio::signal::ctrl_c() => (),
                _ = a.recv() => (),
                _ = b.recv() => (),
                _ = c.recv() => (),
                _ = d.recv() => (),
            },
            Err(_) => drop(tokio::signal::ctrl_c().await),
        }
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

/// Keeps a Mac from going to sleep by itself during a session, as long as this
/// exists. Other systems are left as their owners set them.
#[must_use]
pub struct Awake {
    #[cfg(target_os = "macos")]
    _asked: Option<moenet_macos::Awake>,
}

pub fn awake() -> Awake {
    Awake {
        #[cfg(target_os = "macos")]
        _asked: moenet_macos::Awake::new().map_err(|e| eprintln!("moenet_warning,{e}. The Mac may go to sleep during the session")).ok(),
    }
}

pub use moenet_transport::stop::{engine, one_engine, Stop};
pub use system::*;

#[cfg(test)]
mod tests {
    use super::private_sddl;

    /// The last write before a pipe is closed can get lost. It may only be
    /// the end marker.
    #[cfg(windows)]
    #[test]
    fn all_data_arrives_before_the_pipe_closes() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(async {
            let name = format!("moenet-test-{}", std::process::id());
            let mut l = super::Listener::bind(std::path::Path::new(""), &name).unwrap();
            let path = l.path().to_string();
            for (n, slow) in [(1, false), (70_000, false), (3_000_000, false), (1, true), (70_000, true), (3_000_000, true)] {
                let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
                for from_client in [true, false] {
                    let (client, server) = tokio::join!(super::connect(&path), l.accept());
                    let (mut a, mut b) = (client.unwrap(), server.unwrap());
                    if !from_client {
                        std::mem::swap(&mut a, &mut b);
                    }
                    let write = async {
                        a.write_all(&data).await.unwrap();
                        a.shutdown().await.unwrap();
                        drop(a);
                    };
                    let read = async {
                        if slow {
                            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
                        }
                        let mut got = vec![];
                        b.read_to_end(&mut got).await.unwrap();
                        assert!(got == data, "{} of {n} bytes", got.len());
                    };
                    tokio::join!(write, read);
                }
            }
        });
    }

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
