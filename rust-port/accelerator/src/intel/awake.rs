//! Opt-in equivalent of the discrete Intel timer in 03ee533, ported from
//! SYCL to OpenCL. MOENET_GPU_KEEP_AWAKE=50 requests the fork's interval.
//! Here unset, empty and zero leave the device alone. A completed read or
//! finish after dispatch is the available batch boundary in this driver.
use super::{status, Api, Architecture, Device, Object, Result, H};
use std::{
    ffi::OsStr,
    ptr::{null, null_mut},
    sync::{Arc, Mutex},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const HOLD: Duration = Duration::from_millis(900);
const STOP_WAIT: Duration = Duration::from_millis(100);

fn interval(raw: Option<&OsStr>, arch: Architecture) -> Result<Option<Duration>> {
    let Some(raw) = raw else { return Ok(None) };
    if arch == Architecture::Lnl || raw.is_empty() {
        return Ok(None);
    }
    let ms = raw
        .to_str()
        .filter(|s| s.bytes().all(|c| c.is_ascii_digit()))
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n <= 1000)
        .ok_or("MOENET_GPU_KEEP_AWAKE must be 0 to 1000")?;
    // The SYCL timer disarms when its first deadline is at or beyond HOLD.
    let every = Duration::from_millis(ms.into());
    Ok((ms != 0 && every < HOLD).then_some(every))
}

pub(super) enum Policy {
    Off,
    Ready(Duration),
    Running(Worker),
}

impl Policy {
    pub(super) fn from_env(d: &Device, arch: Architecture) -> Result<Self> {
        let raw = std::env::var_os("MOENET_GPU_KEEP_AWAKE");
        let Some(every) = interval(raw.as_deref(), arch)? else {
            return Ok(Self::Off);
        };
        // CL_DEVICE_HOST_UNIFIED_MEMORY. Be conservative if the query fails.
        Ok(if d.u32(0x1035) == Ok(0) {
            Self::Ready(every)
        } else {
            Self::Off
        })
    }

    pub(super) fn begin(&mut self, api: &'static Api, ctx: H, device: H) {
        if let Self::Ready(every) = *self {
            let worker = Pulse::new(api, ctx, device)
                .and_then(|pulse| Worker::start(every, move || pulse.touch()));
            *self = match worker {
                Ok(w) => Self::Running(w),
                Err(e) => {
                    eprintln!("Intel keep-awake disabled: {e}");
                    Self::Off
                }
            };
        }
        self.pause();
    }

    pub(super) fn pause(&self) {
        let _ = self.pause_for_read();
    }

    pub(super) fn pause_for_read(&self) -> Option<Instant> {
        if let Self::Running(w) = self {
            if let Gate::Idle(batch) = w.set(Gate::Busy) {
                return Some(batch);
            }
        }
        None
    }

    pub(super) fn idle(&self) {
        if let Self::Running(w) = self {
            w.set(Gate::Idle(Instant::now()));
        }
    }

    pub(super) fn resume(&self, batch: Instant) {
        if let Self::Running(w) = self {
            w.set(Gate::Idle(batch));
        }
    }
}

#[derive(Clone, Copy)]
enum Gate {
    Busy,
    Idle(Instant),
    Stop,
}

fn deadline(
    batch: Instant,
    last: Option<Instant>,
    every: Duration,
    now: Instant,
) -> Option<Instant> {
    let due = batch.max(last.unwrap_or(batch)) + every;
    let until = batch + HOLD;
    (due < until && now < until).then_some(due)
}

pub(super) struct Worker {
    gate: Arc<Mutex<Gate>>,
    task: Option<JoinHandle<()>>,
}

impl Worker {
    fn start(every: Duration, touch: impl Fn() -> Result<()> + Send + 'static) -> Result<Self> {
        let gate = Arc::new(Mutex::new(Gate::Busy));
        let state = gate.clone();
        let task = thread::Builder::new()
            .name("intel-keep-awake".into())
            .spawn(move || {
                let mut last = None;
                loop {
                    // No driver call or wait under the lock. Unpark tokens
                    // survive an update racing with the decision to park.
                    let gate = *state.lock().unwrap_or_else(|e| e.into_inner());
                    let now = Instant::now();
                    let due = match gate {
                        Gate::Stop => break,
                        Gate::Busy => None,
                        Gate::Idle(batch) => deadline(batch, last, every, now),
                    };
                    match due {
                        None => thread::park(),
                        Some(t) if t > now => thread::park_timeout(t - now),
                        Some(_) => {
                            if let Err(e) = touch() {
                                eprintln!("Intel keep-awake stopped: {e}");
                                break;
                            }
                            last = Some(Instant::now());
                        }
                    }
                }
            })
            .map_err(|_| "could not start Intel keep-awake")?;
        Ok(Self {
            gate,
            task: Some(task),
        })
    }

    fn set(&self, next: Gate) -> Gate {
        let old = std::mem::replace(
            &mut *self.gate.lock().unwrap_or_else(|e| e.into_inner()),
            next,
        );
        if !matches!(next, Gate::Busy) {
            if let Some(task) = &self.task {
                task.thread().unpark();
            }
        }
        old
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        self.set(Gate::Stop);
        if let Some(task) = self.task.take() {
            // A hung ICD must not tie the owner to this optional queue.
            // On timeout the helper retains every object it might access.
            let until = Instant::now() + STOP_WAIT;
            while !task.is_finished() {
                if Instant::now() >= until {
                    return;
                }
                thread::sleep(Duration::from_millis(1));
            }
            let _ = task.join();
        }
    }
}

// Only these independently owned objects cross the thread boundary. OpenCL
// queues and buffers retain their context; the kernel retains its program.
// No command addresses the main queue, parameters, arenas or host storage.
struct Pulse {
    api: &'static Api,
    queue: Object,
    kernel: Object,
    _word: Object,
}

// SAFETY: OpenCL permits transferring ownership between threads. No other
// thread uses these handles, including for clSetKernelArg, and the system
// loader lives in a process-wide OnceLock. Host and Object remain !Send.
unsafe impl Send for Pulse {}

impl Pulse {
    fn new(api: &'static Api, ctx: H, device: H) -> Result<Self> {
        let src = b"__kernel void tick(__global uint *word) { word[0] += 1u; }";
        let mut rc = 0;
        // SAFETY: the selected device belongs to ctx. The program is built
        // synchronously, and OpenCL copies the source and argument bytes.
        unsafe {
            let program = Object::new(
                (api.clCreateProgramWithSource)(ctx, 1, &src.as_ptr().cast(), &src.len(), &mut rc),
                api.clReleaseProgram,
                rc,
                "idle program",
            )?;
            status(
                (api.clBuildProgram)(program.0, 1, &device, null(), None, null_mut()),
                "idle build",
            )?;
            let kernel = Object::new(
                (api.clCreateKernel)(program.0, c"tick".as_ptr(), &mut rc),
                api.clReleaseKernel,
                rc,
                "idle kernel",
            )?;
            let queue = Object::new(
                (api.clCreateCommandQueue)(ctx, device, 0, &mut rc),
                api.clReleaseCommandQueue,
                rc,
                "idle queue",
            )?;
            // CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR initializes all
            // 16 words before return. No outstanding host borrow.
            let mut words = [0u32; 16];
            let word = Object::new(
                (api.clCreateBuffer)(ctx, 1 | 32, 64, words.as_mut_ptr().cast(), &mut rc),
                api.clReleaseMemObject,
                rc,
                "idle word",
            )?;
            status(
                (api.clSetKernelArg)(kernel.0, 0, size_of::<H>(), (&word.0 as *const H).cast()),
                "idle argument",
            )?;
            Ok(Self {
                api,
                queue,
                kernel,
                _word: word,
            })
        }
    }

    fn touch(&self) -> Result<()> {
        // SAFETY: the single work item reads and writes the private first
        // word. At most one command can be outstanding on this queue.
        unsafe {
            status(
                (self.api.clEnqueueNDRangeKernel)(
                    self.queue.0,
                    self.kernel.0,
                    1,
                    null(),
                    &1,
                    &1,
                    0,
                    null(),
                    null_mut(),
                ),
                "idle dispatch",
            )?;
            status((self.api.clFinish)(self.queue.0), "idle finish")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    #[test]
    fn explicit_discrete_opt_in_only() {
        let parse = |s: &str| interval(Some(OsStr::new(s)), Architecture::Bmg);
        assert_eq!(interval(None, Architecture::Bmg).unwrap(), None);
        for value in ["", "0", "00", "900", "1000"] {
            assert_eq!(parse(value).unwrap(), None);
        }
        for value in ["-1", "+1", " 1", "1 ", "1.5", "1001", "4294967296"] {
            assert!(parse(value).is_err());
        }
        for arch in [Architecture::Dg2, Architecture::Pvc, Architecture::Bmg] {
            assert_eq!(
                interval(Some(OsStr::new("050")), arch).unwrap(),
                Some(Duration::from_millis(50))
            );
        }
        assert_eq!(
            interval(Some(OsStr::new("50")), Architecture::Lnl).unwrap(),
            None
        );
    }

    #[test]
    fn touches_follow_recent_completion_and_stop_strictly_before_hold() {
        let at = Instant::now();
        let t = |ms| at + Duration::from_millis(ms);
        let every = Duration::from_millis(50);
        assert_eq!(deadline(at, None, every, at), Some(t(50)));
        assert_eq!(deadline(at, Some(t(51)), every, t(60)), Some(t(101)));
        assert_eq!(deadline(t(80), Some(t(51)), every, t(90)), Some(t(130)));
        assert_eq!(deadline(at, Some(t(849)), every, t(860)), Some(t(899)));
        assert_eq!(deadline(at, Some(t(850)), every, t(860)), None);
        assert_eq!(deadline(at, None, every, t(901)), None);
    }

    #[test]
    fn unarmed_and_busy_worker_never_submits() {
        let (sent, recv) = mpsc::channel();
        let (resume, wait) = mpsc::channel();
        let every = Duration::from_millis(3);
        let w = Worker::start(every, move || {
            sent.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(2)).unwrap();
            Ok(())
        })
        .unwrap();
        assert!(recv.recv_timeout(every * 3).is_err());
        w.set(Gate::Idle(Instant::now()));
        recv.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(w.set(Gate::Busy), Gate::Idle(_)));
        // A touch already submitted before pause is permitted to finish.
        resume.send(()).unwrap();
        assert!(recv.recv_timeout(every * 3).is_err());
        drop(w);
        assert_eq!(recv.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    }

    #[test]
    fn blocked_touch_owns_resources_until_it_returns() {
        let (entered, ready) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let w = Worker::start(Duration::from_millis(1), move || {
            entered.send(()).unwrap();
            wait.recv_timeout(Duration::from_secs(3)).unwrap();
            Ok(())
        })
        .unwrap();
        w.set(Gate::Idle(Instant::now()));
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        let start = Instant::now();
        drop(w);
        assert!(start.elapsed() < Duration::from_secs(2));
        release.send(()).unwrap();
        // No further touches, and the detached owner releases its captures.
        assert_eq!(
            ready.recv_timeout(Duration::from_secs(2)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
    }
}
