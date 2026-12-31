//! Same contract for local accelerators and an admitted remote expert lane.
//! Callers authenticate the checkpoint, worker and connection before use.
use crate::{
    expert_wire::{self, Client, Job, Profile, Session},
    Pool, Result, Target,
};
use std::{
    collections::BTreeMap,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex},
    time::Duration,
};

pub trait Executor: Send + Sync {
    fn session(&self) -> Session;
    /// Return one unweighted latent vector per job in the exact supplied order.
    fn execute(&self, block: usize, jobs: &[Job], latent: &[f32]) -> Result<Vec<f32>>;
}
#[derive(Clone)]
pub(crate) struct Lane(pub Arc<dyn Executor>);
impl std::fmt::Debug for Lane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("expert executor")
    }
}

pub struct Remote<S> {
    session: Session,
    client: Mutex<Client<S>>,
}
impl<S: Read + Write> Remote<S> {
    /// The owner supplies a confidential authenticated stream with deadlines.
    pub fn new(stream: S, session: Session) -> Self {
        Self {
            session,
            client: Mutex::new(Client::new(stream, session)),
        }
    }
}
impl<S: Read + Write + Send> Executor for Remote<S> {
    fn session(&self) -> Session {
        self.session
    }
    fn execute(&self, block: usize, jobs: &[Job], latent: &[f32]) -> Result<Vec<f32>> {
        self.client
            .lock()
            .map_err(|_| "failed expert session")?
            .execute(block, jobs, latent)
    }
}

pub fn serve<S: Read + Write>(stream: S, executor: &dyn Executor) -> Result<()> {
    expert_wire::serve(stream, executor.session(), |b, j, x| {
        executor.execute(b, j, x)
    })
}

/// Real TCP on this host only. Tie both socket addresses to the caller's
/// own connection before sending any data. No port is left listening.
pub fn loopback(worker: Arc<dyn Executor>) -> Result<Arc<dyn Executor>> {
    let sockets = || -> std::io::Result<_> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let client = TcpStream::connect(listener.local_addr()?)?;
        let (server, peer) = listener.accept()?;
        if peer != client.local_addr()? || server.local_addr()? != client.peer_addr()? {
            return Err(std::io::Error::other("unexpected loopback peer"));
        }
        for stream in [&client, &server] {
            stream.set_nodelay(true)?;
            stream.set_read_timeout(Some(Duration::from_secs(90)))?;
            stream.set_write_timeout(Some(Duration::from_secs(90)))?;
        }
        Ok((client, server))
    };
    let (client, server) = sockets().map_err(|_| "cannot create local expert connection")?;
    let session = worker.session();
    let handle = std::thread::Builder::new()
        .name("expert-loopback".into())
        .spawn(move || serve(server, worker.as_ref()))
        .map_err(|_| "cannot start expert worker")?;
    Ok(Arc::new(Loopback {
        remote: Remote::new(client, session),
        handle: Some(handle),
    }))
}

struct Loopback {
    remote: Remote<TcpStream>,
    handle: Option<std::thread::JoinHandle<Result<()>>>,
}
impl Executor for Loopback {
    fn session(&self) -> Session {
        self.remote.session
    }
    fn execute(&self, block: usize, jobs: &[Job], latent: &[f32]) -> Result<Vec<f32>> {
        self.remote.execute(block, jobs, latent)
    }
}
impl Drop for Loopback {
    fn drop(&mut self) {
        // Close the socket before joining the server, including unwinding.
        self.remote
            .client
            .get_mut()
            .unwrap_or_else(|p| p.into_inner())
            .end();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// A segment or composed chain must never merge different checkpoints,
/// epochs or arithmetic profiles, even if pools are installed one at a time.
pub(crate) fn check_sessions<'a>(pools: impl IntoIterator<Item = &'a Pool>) -> Result<()> {
    let mut sessions = pools
        .into_iter()
        .flat_map(|p| p.executors.values().map(|l| l.0.session()));
    if let Some(first) = sessions.next() {
        if sessions.any(|s| s != first) {
            return Err("mixed expert sessions".into());
        }
    }
    Ok(())
}

impl Pool {
    /// Bind an already-approved lane. Unbound lanes retain CPU execution.
    pub fn on(mut self, lane: usize, executor: Arc<dyn Executor>) -> Result<Self> {
        if lane >= self.lanes().len() || self.executors.insert(lane, Lane(executor)).is_some() {
            return Err("invalid or repeated accelerator lane".into());
        }
        Ok(self)
    }
    pub(crate) fn validate_execution(
        &self,
        d: &crate::Config,
        block: usize,
        ggml: bool,
        decoded: bool,
    ) -> Result<()> {
        if self.executors.is_empty() {
            return Ok(());
        }
        let s = self.executors.values().next().unwrap().0.session();
        let c = s.family.config();
        if self.executors.values().any(|l| l.0.session() != s)
            || !s.family.routed().contains(&block)
            || (
                d.width,
                d.experts,
                d.experts_used,
                d.latent,
                d.expert_width,
                d.relu_clamp,
            ) != (c.width, 512, 10, c.latent, c.expert_width, 16.)
            || decoded
            || s.profile != if ggml { Profile::Ggml } else { Profile::Cpu }
        {
            return Err("incompatible expert executor geometry or profile".into());
        }
        Ok(())
    }
}
impl Target {
    /// Supply trusted model and connection evidence. Only the selected blocks
    /// change ownership. Installation consumes the target and is atomic on error.
    pub fn with_experts(mut self, session: Session, pools: BTreeMap<usize, Pool>) -> Result<Self> {
        if pools.is_empty()
            || self.failed()
            || self.segment().first_block() != 0
            || self.segment().last_block() + 1 != session.family.blocks()
        {
            return Err("invalid expert target".into());
        }
        for (block, pool) in pools {
            if pool.executors.is_empty()
                || pool.executors.values().any(|l| l.0.session() != session)
            {
                return Err("wrong expert assignment session".into());
            }
            self.segment.set_pool(block, pool)?;
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Mock(Session);
    impl Executor for Mock {
        fn session(&self) -> Session {
            self.0
        }
        fn execute(&self, _: usize, _: &[Job], _: &[f32]) -> Result<Vec<f32>> {
            panic!("unexpected execution")
        }
    }
    #[test]
    fn reject_stale_sessions_across_individually_valid_blocks() {
        let s = Session {
            family: crate::Family::Nano,
            profile: Profile::Ggml,
            digest: [17; 32],
            epoch: 19,
        };
        let bind = |s| Pool::whole(512).unwrap().on(0, Arc::new(Mock(s))).unwrap();
        let a = bind(s);
        let cpu = Pool::whole(512).unwrap();
        let config = s.family.config();
        a.validate_execution(&config, s.family.routed()[0], true, false)
            .unwrap();
        for second in [
            s,
            Session { epoch: 20, ..s },
            Session {
                digest: [18; 32],
                ..s
            },
        ] {
            let b = bind(second);
            b.validate_execution(&config, s.family.routed()[1], true, false)
                .unwrap();
            assert_eq!(check_sessions([&a, &cpu, &b]).is_ok(), second == s);
        }
    }
}
