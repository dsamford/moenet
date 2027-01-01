//! Runs one kernel start. Each lane is a small fiber that leaves only at a
//! warp operation or a barrier, so lanes meet exactly where the card's do.
use crate::{
    kernels,
    memory::{Region, P},
};
use std::{
    cell::Cell,
    sync::{
        atomic::{AtomicU32, Ordering::Relaxed},
        Mutex,
    },
};

pub const WARP: u32 = 32;
const STACK: usize = 128 << 10;
const SHARED: usize = 5248;
const LANES: usize = 1024;

#[derive(Clone, Copy, PartialEq)]
enum State {
    Ready,
    Warp(&'static str),
    Barrier,
    Done,
}
pub struct Block {
    pub lane: u32,
    pub group: u32,
    pub threads: u32,
    pub regions: *const [Region],
    pub recent: u32,
    entry: kernels::Entry,
    arena: u64,
    weights: u64,
    args: [u32; 32],
    /// Bytes of shared memory the launch asked for.
    shared_bytes: u32,
    shared: [u32; SHARED],
    state: [State; LANES],
    sent: [[u32; 6]; LANES],
    got: [[u32; 6]; LANES],
    stack: [usize; LANES],
    home: usize,
    error: Option<String>,
}
thread_local!(static BLOCK: Cell<*mut Block> = const { Cell::new(std::ptr::null_mut()) });

#[allow(clippy::mut_from_ref)]
#[inline]
pub fn block() -> &'static mut Block {
    // SAFETY: only code on a lane's fiber calls this, its block is live and
    // no other OS thread has it.
    unsafe { &mut *BLOCK.get() }
}

core::arch::global_asm!(
    ".globl moenet_bounds_switch",
    "moenet_bounds_switch:",
    "push rbx",
    "push rbp",
    "push r12",
    "push r13",
    "push r14",
    "push r15",
    "mov [rdi], rsp",
    "mov rsp, rsi",
    "pop r15",
    "pop r14",
    "pop r13",
    "pop r12",
    "pop rbp",
    "pop rbx",
    "ret",
);
extern "C" {
    fn moenet_bounds_switch(save: *mut usize, load: usize);
}
unsafe extern "C" fn start() -> ! {
    let b = block();
    (b.entry)(P::at(b.arena), P::at(b.weights), kernels::Args::of(b.args));
    leave(State::Done);
    unreachable!()
}
fn leave(state: State) {
    let b = block();
    let lane = b.lane as usize;
    b.state[lane] = state;
    // SAFETY: saves this fiber and continues the scheduler below.
    unsafe { moenet_bounds_switch(&mut b.stack[lane], b.home) }
}
/// Records the first violation of the block and never returns to the kernel.
pub fn fail(what: String) {
    let b = block();
    b.error
        .get_or_insert_with(|| format!("group {} lane {}: {what}", b.group, b.lane));
    leave(State::Done);
}
pub fn across(what: &'static str, value: [u32; 6]) -> &'static [[u32; 6]] {
    let b = block();
    b.sent[b.lane as usize] = value;
    leave(State::Warp(what));
    let first = (b.lane / WARP * WARP) as usize;
    &b.got[first..first + WARP as usize]
}
pub fn barrier() {
    leave(State::Barrier)
}
fn shared_at(at: u32) -> usize {
    let b = block();
    if at % 4 != 0 {
        fail(format!("misaligned shared access at {at}"));
    }
    if at.checked_add(4).is_none_or(|end| end > b.shared_bytes) {
        fail(format!(
            "shared access at {at}, {} bytes were requested",
            b.shared_bytes
        ));
    }
    at as usize / 4
}
pub fn shared(at: u32) -> u32 {
    let i = shared_at(at);
    block().shared[i]
}
pub fn share(at: u32, x: u32) {
    let i = shared_at(at);
    block().shared[i] = x
}

impl Block {
    fn resume(&mut self, lane: usize) {
        self.lane = lane as u32;
        // SAFETY: the fiber's stack holds a saved context.
        unsafe { moenet_bounds_switch(&mut self.home, self.stack[lane]) }
    }
    fn run(&mut self, stacks: &mut [u8]) -> Result<(), String> {
        let n = self.threads as usize;
        for lane in 0..n {
            let top = (stacks.as_mut_ptr() as usize + (lane + 1) * STACK) & !15;
            // Six saved registers below the address that the switch returns to,
            // which leaves the stack as a call would.
            // SAFETY: inside this lane's stack.
            unsafe { *((top - 16) as *mut usize) = start as *const () as usize };
            self.stack[lane] = top - 64;
            self.state[lane] = State::Ready;
        }
        self.shared[..self.shared_bytes as usize / 4].fill(0x7fc0_a55a);
        loop {
            for first in (0..n).step_by(WARP as usize) {
                let warp = first..(first + WARP as usize).min(n);
                loop {
                    for lane in warp.clone() {
                        if self.state[lane] == State::Ready {
                            self.resume(lane);
                            if let Some(e) = self.error.take() {
                                return Err(e);
                            }
                        }
                    }
                    let Some(State::Warp(what)) = warp
                        .clone()
                        .map(|i| self.state[i])
                        .find(|s| matches!(s, State::Warp(_)))
                    else {
                        break;
                    };
                    // A lane that has ended is not waited for, as on a card.
                    let same = |i| {
                        matches!(self.state[i], State::Done) || self.state[i] == State::Warp(what)
                    };
                    if !warp.clone().all(same) {
                        return Err(format!(
                            "group {}: lanes of a warp wait at different operations",
                            self.group
                        ));
                    }
                    for lane in warp.clone() {
                        self.got[lane] = if self.state[lane] == State::Done {
                            [0; 6]
                        } else {
                            self.sent[lane]
                        };
                        if self.state[lane] != State::Done {
                            self.state[lane] = State::Ready;
                        }
                    }
                }
            }
            if self.state[..n].iter().all(|s| *s == State::Done) {
                return Ok(());
            }
            self.state[..n]
                .iter_mut()
                .filter(|s| **s == State::Barrier)
                .for_each(|s| *s = State::Ready);
        }
    }
}

pub struct Start<'a> {
    pub name: &'a str,
    pub groups: u32,
    pub threads: u32,
    pub shared: u32,
    pub arena: u64,
    pub weights: u64,
    pub args: [u32; 32],
}
/// Runs a start and returns its first violation.
pub fn run(s: &Start, regions: &[Region]) -> Result<(), String> {
    let entry = kernels::find(s.name).ok_or("unknown kernel")?;
    if s.threads == 0 || s.threads as usize > LANES || s.shared as usize > SHARED * 4 {
        return Err("unsupported launch".into());
    }
    // An address, so that the scoped threads can share it.
    let (shared_regions, count) = (regions.as_ptr() as usize, regions.len());
    let (next, error) = (AtomicU32::new(0), Mutex::new(None::<(u32, String)>));
    let work = || {
        let mut stacks = vec![0u8; STACK * s.threads as usize + 64];
        let mut b = Box::new(Block {
            lane: 0,
            group: 0,
            threads: s.threads,
            recent: 0,
            entry,
            regions: std::ptr::slice_from_raw_parts(shared_regions as *const Region, count),
            arena: s.arena,
            weights: s.weights,
            args: s.args,
            shared_bytes: s.shared,
            shared: [0; SHARED],
            state: [State::Done; LANES],
            sent: [[0; 6]; LANES],
            got: [[0; 6]; LANES],
            stack: [0; LANES],
            home: 0,
            error: None,
        });
        BLOCK.set(&mut *b);
        loop {
            let group = next.fetch_add(1, Relaxed);
            if group >= s.groups {
                break;
            }
            b.group = group;
            if let Err(e) = b.run(&mut stacks) {
                let mut first = error.lock().unwrap();
                if first.as_ref().is_none_or(|(g, _)| group < *g) {
                    *first = Some((group, e));
                }
                next.store(s.groups, Relaxed);
                break;
            }
        }
        BLOCK.set(std::ptr::null_mut());
    };
    let threads = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(s.groups as usize)
        .min(8);
    if threads == 1 {
        work();
    } else {
        std::thread::scope(|scope| {
            (0..threads).for_each(|_| {
                scope.spawn(work);
            })
        });
    }
    match error.into_inner().unwrap() {
        Some((_, e)) => Err(format!("{}: {e}", s.name)),
        None => Ok(()),
    }
}
