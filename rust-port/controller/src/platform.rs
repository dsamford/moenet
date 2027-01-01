//! What differs between systems: private folders, the local control channel
//! and whether another process still runs.
use crate::Result;
use std::path::Path;
use tokio::process::{Child, ChildStdin};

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

    /// Asks an engine to end in order.
    pub fn stop(child: &Child, _stdin: Option<ChildStdin>) -> Result<()> {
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

    /// Like mainline: a new folder inherits nothing and belongs to one user.
    pub fn private_dir(dir: &Path) -> Result<()> {
        if !dir.exists() {
            std::fs::create_dir_all(dir)?;
            let out = tool("whoami.exe", &["/user", "/fo", "csv", "/nh"])?;
            let text = String::from_utf8_lossy(&out.stdout).into_owned();
            let sid: String = text
                .find("S-1-")
                .map(|i| text[i..].chars().take_while(|c| *c == 'S' || *c == '-' || c.is_ascii_digit()).collect())
                .ok_or("cannot identify the owner of the state folder")?;
            let path = dir.to_str().ok_or("expected a readable state path")?;
            tool("icacls.exe", &[path, "/inheritance:r", "/grant:r", &format!("*{sid}:(OI)(CI)F")])?;
        }
        if !std::fs::symlink_metadata(dir)?.is_dir() {
            return Err("use a private state folder".into());
        }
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

    /// The end of its input is the only request that Windows has for this.
    pub fn stop(_: &Child, stdin: Option<ChildStdin>) -> Result<()> {
        drop(stdin);
        Ok(())
    }
}

pub use system::*;
