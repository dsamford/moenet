//! How a launcher asks an engine to stop between two batches. Closing the
//! engine's input comes first. This also reaches an engine that doesn't read
//! its input, for example while it loads.
use crate::Result;
use tokio::process::{Child, Command};

/// Linux and macOS: SIGTERM.
#[cfg(unix)]
pub struct Stop(());

/// Windows: an event that only this user can open. The engine finds its name
/// in MOENET_STOP_EVENT. The event exists as long as the launcher or the
/// engine holds it.
#[cfg(windows)]
pub struct Stop(moenet_windows::Stop);

#[cfg(windows)]
static FOLDER: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// From now on, only one engine at a time for this state folder. On Windows
/// an engine can outlive its launcher, because nobody kills it.
pub fn one_engine(folder: &std::path::Path) -> Result<()> {
    #[cfg(windows)]
    {
        use sha2::{Digest, Sha256};
        let path = folder.canonicalize()?;
        let digest = Sha256::digest(path.as_os_str().as_encoded_bytes());
        // Global: also for a service or a remote login of the same user.
        *FOLDER.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(format!("Global\\moenet-stop-{digest:x}"));
    }
    #[cfg(unix)]
    let _ = folder;
    Ok(())
}

/// Prepares a command before its start. Ctrl-C and a closed window are then
/// for the launcher only.
#[cfg(unix)]
pub fn engine(command: &mut Command) -> Result<Stop> {
    command.process_group(0);
    Ok(Stop(()))
}

#[cfg(windows)]
pub fn engine(command: &mut Command) -> Result<Stop> {
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x200;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    let folder = FOLDER.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let name = match folder {
        Some(name) => name,
        None => {
            let mut random = [0; 16];
            getrandom::fill(&mut random)?;
            format!("Local\\moenet-stop-{:032x}", u128::from_le_bytes(random))
        }
    };
    let stop = moenet_windows::Stop::new(&name).map_err(
        |e| -> Box<dyn std::error::Error + Send + Sync> {
            match e.kind() {
                // Also after a restart of the launcher. Two engines must not share a card.
                std::io::ErrorKind::AlreadyExists => {
                    "the last engine still works. It ends by itself after its batch".into()
                }
                _ => e.into(),
            }
        },
    )?;
    command
        .env("MOENET_STOP_EVENT", name)
        .creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    Ok(Stop(stop))
}

impl Stop {
    #[cfg(unix)]
    pub fn ask(&self, child: &Child) -> Result<()> {
        use rustix::process::{kill_process, Pid, Signal};
        // Without an ID it has already ended.
        match child
            .id()
            .and_then(|n| i32::try_from(n).ok())
            .and_then(Pid::from_raw)
        {
            Some(pid) => Ok(kill_process(pid, Signal::TERM)?),
            None => Ok(()),
        }
    }

    #[cfg(windows)]
    pub fn ask(&self, _: &Child) -> Result<()> {
        Ok(self.0.set()?)
    }
}
