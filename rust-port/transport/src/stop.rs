//! How a launcher asks an engine to stop between two batches. Closing the
//! engine's input comes first. This also reaches an engine that doesn't read
//! its input, for example while it loads.
use crate::Result;
use tokio::process::{Child, Command};

/// Linux and macOS: SIGTERM.
#[cfg(unix)]
pub struct Stop(());

/// Windows: an event with a random name, which only this user can open. The
/// engine finds its name in MOENET_STOP_EVENT.
#[cfg(windows)]
pub struct Stop(moenet_windows::Stop);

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
    let mut random = [0; 16];
    getrandom::fill(&mut random)?;
    let name = format!("Local\\moenet-stop-{:032x}", u128::from_le_bytes(random));
    let stop = moenet_windows::Stop::new(&name)?;
    command.env("MOENET_STOP_EVENT", name).creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);
    Ok(Stop(stop))
}

impl Stop {
    #[cfg(unix)]
    pub fn ask(&self, child: &Child) -> Result<()> {
        use rustix::process::{kill_process, Pid, Signal};
        // Without an ID it has already ended.
        match child.id().and_then(|n| i32::try_from(n).ok()).and_then(Pid::from_raw) {
            Some(pid) => Ok(kill_process(pid, Signal::TERM)?),
            None => Ok(()),
        }
    }

    #[cfg(windows)]
    pub fn ask(&self, _: &Child) -> Result<()> {
        Ok(self.0.set()?)
    }
}
