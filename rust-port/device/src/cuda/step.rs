//! One recorded graph per step, opt-in with `MOENET_CUDA_GRAPH`.
//!
//! `graph` collects the launches between two host accesses and submits them
//! as one CUDA graph on the default stream. A later step with
//! the same kernels reuses it: only nodes whose grid or arguments changed are
//! updated. `tape` collects the same way but launches one by one, which
//! separates the two effects in a comparison. Unset or `off` is today's path.
use super::{overlap, sys::Driver, Handle, Library, Result};
use std::{
    ffi::c_void,
    ptr::{from_mut, null_mut},
    sync::OnceLock,
    time::Instant,
};

pub(crate) fn overlap_requested() -> Result<bool> {
    static VALUE: OnceLock<Result<bool>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            match super::kernels::selection::explicit("MOENET_CUDA_OVERLAP")?.as_deref() {
                None | Some("0") => Ok(false),
                Some("1") if std::env::var("MOENET_CUDA_GRAPH").as_deref() == Ok("graph") => {
                    Ok(true)
                }
                Some("1") => Err("MOENET_CUDA_OVERLAP=1 needs MOENET_CUDA_GRAPH=graph".into()),
                _ => Err("MOENET_CUDA_OVERLAP must be 0 or 1".into()),
            }
        })
        .clone()
}

/// A cursor is scoped to a tape. Uploads and route reads consume the tape.
#[derive(Clone, Copy)]
pub(crate) struct Cursor {
    submitted: u64,
    len: usize,
}

/// The two ranges are [begin,mixer) and [mixer,join). Graph cache identity
/// includes these cuts because node updates cannot change dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fork {
    begin: usize,
    mixer: usize,
    join: usize,
}

impl super::Device {
    pub(crate) fn branch_cursor(&self) -> Option<Cursor> {
        let steps = self.steps.as_ref().filter(|s| s.mode == Mode::Graph)?;
        Some(Cursor {
            submitted: steps.submitted,
            len: steps.tape.len(),
        })
    }

    pub(crate) fn join_branches(&mut self, from: Cursor, mixer: Cursor) -> Result<()> {
        let steps = self.steps.as_mut().ok_or("missing CUDA graph")?;
        if mixer.submitted != steps.submitted || mixer.len >= steps.tape.len() {
            return Err("unexpected host access inside the CUDA mixer".into());
        }
        let begin = overlap::branch_start(from.submitted, mixer.submitted, from.len, mixer.len)
            .ok_or("empty CUDA expert branch")?;
        // The following launch is the block's final residual write.
        steps.forks.push(Fork {
            begin,
            mixer: mixer.len,
            join: steps.tape.len(),
        });
        Ok(())
    }
}

/// Two special edges per fork. Every other launch follows its predecessor.
/// One-based indices encode the common root as zero. Validate before any
/// driver calls, including before reusing a cached graph.
fn validate(forks: &[Fork], count: usize) -> Result<()> {
    let mut first = 0;
    for &Fork { begin, mixer, join } in forks {
        if begin < first || overlap::branch_edges(begin, mixer, join, count).is_none() {
            return Err("invalid or unjoined CUDA graph branches".into());
        }
        first = join + 1;
    }
    Ok(())
}

fn predecessors(i: usize, forks: &mut &[Fork]) -> [usize; 2] {
    if let Some(f) = forks.first() {
        if i == f.mixer {
            return [f.begin, 0];
        }
        if i == f.join {
            *forks = &forks[1..];
            return [f.mixer, f.join];
        }
    }
    [i, 0]
}

/// CUDA_KERNEL_NODE_PARAMS_v2 of the 13.2 cuda.h, used by every `_v2` call.
#[repr(C)]
struct Node {
    function: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    shared: u32,
    params: *mut *mut c_void,
    extra: *mut *mut c_void,
    kernel: Handle,
    context: Handle,
}

#[derive(Clone, PartialEq)]
pub(super) struct Call {
    pub kernel: Handle,
    pub grid: [u32; 3],
    pub threads: u32,
    pub shared: u32,
    pub arena: u64,
    pub weights: u64,
    pub packed: [u32; 32],
}

impl Call {
    /// Nodes can take a new grid and new arguments, never a new kernel here.
    fn same_kernel(&self, other: &Self) -> bool {
        (self.kernel, self.threads, self.shared) == (other.kernel, other.threads, other.shared)
    }

    pub(super) fn start(&self, api: &Driver, name: &str) -> Result<()> {
        let mut c = self.clone();
        let mut args = c.args();
        // SAFETY: every entry in this device image has the same ABI, two
        // CUdeviceptr values and a by-value 128-byte record. The driver
        // copies their bytes during dispatch. Buffers remain live through
        // completion on the context's default stream.
        api.check(name, unsafe {
            (api.launch)(
                self.kernel,
                self.grid[0],
                self.grid[1],
                self.grid[2],
                self.threads,
                1,
                1,
                self.shared,
                null_mut(),
                args.as_mut_ptr(),
                null_mut(),
            )
        })
    }

    fn args(&mut self) -> [*mut c_void; 3] {
        [
            from_mut(&mut self.arena).cast(),
            from_mut(&mut self.weights).cast(),
            from_mut(&mut self.packed).cast(),
        ]
    }

    /// Hand the driver this call as node parameters. It copies the argument
    /// bytes before returning, as `cuGraphAddKernelNode` documents.
    fn with_node<T>(&self, f: impl FnOnce(&Node) -> T) -> T {
        let mut c = self.clone();
        let mut args = c.args();
        f(&Node {
            function: self.kernel,
            grid: self.grid,
            block: [self.threads, 1, 1],
            shared: self.shared,
            params: args.as_mut_ptr(),
            extra: null_mut(),
            kernel: null_mut(),
            context: null_mut(),
        })
    }
}

macro_rules! symbols {
    ($($name:ident: $symbol:literal ($($arg:ty),*)),* $(,)?) => {
        #[derive(Clone, Copy)]
        struct Symbols { $($name: unsafe extern "system" fn($($arg),*) -> i32,)* }
        impl Symbols {
            fn load(lib: &Library) -> Result<Self> {
                // SAFETY: exact exported names and prototypes of cuda.h 13.2.
                // The device keeps the driver library for their whole use.
                unsafe {
                    Ok(Self { $($name: *lib
                        .get::<unsafe extern "system" fn($($arg),*) -> i32>(
                            concat!($symbol, "\0").as_bytes())
                        .map_err(|e| e.to_string())?,)* })
                }
            }
        }
    };
}
symbols! {
    create: "cuGraphCreate"(*mut Handle, u32),
    add: "cuGraphAddKernelNode_v2"(*mut Handle, Handle, *const Handle, usize, *const Node),
    instantiate: "cuGraphInstantiateWithFlags"(*mut Handle, Handle, u64),
    update: "cuGraphExecKernelNodeSetParams_v2"(Handle, Handle, *const Node),
    launch: "cuGraphLaunch"(Handle, Handle),
    drop_exec: "cuGraphExecDestroy"(Handle),
    drop_graph: "cuGraphDestroy"(Handle),
}

struct Graph {
    raw: Handle,
    exec: Handle,
    nodes: Vec<Handle>,
    /// What the executable graph currently holds.
    calls: Vec<Call>,
    forks: Vec<Fork>,
    used: u64,
}

/// Prompt tiles, tails and single tokens each have their own sequence.
const KEPT: usize = 8;

#[derive(Default)]
struct Counts {
    steps: u64,
    calls: u64,
    updates: u64,
    built: u64,
    update_ns: u128,
    launch_ns: u128,
    build_ns: u128,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Mode {
    Single,
    Tape,
    Graph,
}

pub(super) struct Steps {
    pub(super) mode: Mode,
    symbols: Symbols,
    tape: Vec<Call>,
    forks: Vec<Fork>,
    submitted: u64,
    overlapped: u64,
    graphs: Vec<Graph>,
    counts: Counts,
    clock: u64,
}

impl Steps {
    pub(super) fn from_env(lib: &Library) -> Result<Option<Self>> {
        overlap_requested()?;
        let mode = match std::env::var_os("MOENET_CUDA_GRAPH") {
            None => return Ok(None),
            Some(v) if v == "off" => return Ok(None),
            Some(v) if v == "tape" => Mode::Tape,
            Some(v) if v == "graph" => Mode::Graph,
            _ => return Err("MOENET_CUDA_GRAPH must be off, tape or graph".into()),
        };
        Self::new(lib, mode).map(Some)
    }

    pub(super) fn new(lib: &Library, mode: Mode) -> Result<Self> {
        Ok(Self {
            mode,
            symbols: Symbols::load(lib)?,
            tape: vec![],
            forks: vec![],
            submitted: 0,
            overlapped: 0,
            graphs: vec![],
            counts: Counts::default(),
            clock: 0,
        })
    }

    /// Called with the context current, after the last launch has ended.
    pub(super) fn close(&mut self) {
        for g in self.graphs.drain(..) {
            // SAFETY: both handles belong to this graph and are used once.
            unsafe {
                (self.symbols.drop_exec)(g.exec);
                (self.symbols.drop_graph)(g.raw);
            }
        }
    }

    pub(super) fn push(&mut self, call: Call) {
        self.tape.push(call);
    }

    pub(super) fn pending(&self) -> bool {
        !self.tape.is_empty()
    }

    /// Submit everything collected so far. The context is current.
    pub(super) fn submit(&mut self, api: &Driver) -> Result<()> {
        // A failed submission aborts the run. Never replay a partial tape.
        let tape = std::mem::take(&mut self.tape);
        let forks = std::mem::take(&mut self.forks);
        self.submitted = self
            .submitted
            .checked_add(1)
            .ok_or("CUDA tape epoch overflow")?;
        validate(&forks, tape.len())?;
        self.counts.steps += 1;
        self.counts.calls += tape.len() as u64;
        let f = self.symbols;
        if self.mode != Mode::Graph {
            let start = Instant::now();
            for call in &tape {
                call.start(api, "recorded kernel")?;
            }
            self.counts.launch_ns += start.elapsed().as_nanos();
            return Ok(());
        };
        let found = self.graphs.iter().position(|g| {
            g.forks == forks
                && g.calls.len() == tape.len()
                && g.calls.iter().zip(&tape).all(|(a, b)| a.same_kernel(b))
        });
        let index = match found {
            Some(i) => {
                let start = Instant::now();
                let g = &mut self.graphs[i];
                for ((node, old), new) in g.nodes.iter().zip(&mut g.calls).zip(tape) {
                    if *old == new {
                        continue;
                    }
                    // SAFETY: a node of this graph and a live executable. An
                    // update affects only later launches, never a running one.
                    api.check(
                        "update graph node",
                        new.with_node(|p| unsafe { (f.update)(g.exec, *node, p) }),
                    )?;
                    *old = new;
                    self.counts.updates += 1;
                }
                self.counts.update_ns += start.elapsed().as_nanos();
                i
            }
            None => {
                let start = Instant::now();
                if self.graphs.len() == KEPT {
                    let old = (0..KEPT).min_by_key(|&i| self.graphs[i].used).unwrap();
                    let g = self.graphs.swap_remove(old);
                    // SAFETY: CUDA defers the release of a running graph.
                    unsafe {
                        api.check("drop graph", (f.drop_exec)(g.exec))?;
                        api.check("drop graph", (f.drop_graph)(g.raw))?;
                    }
                }
                self.graphs.push(build(api, f, tape, forks)?);
                self.counts.built += 1;
                self.counts.build_ns += start.elapsed().as_nanos();
                self.graphs.len() - 1
            }
        };
        let start = Instant::now();
        let g = &mut self.graphs[index];
        self.clock += 1;
        g.used = self.clock;
        // SAFETY: default stream of the current context. CUDA orders repeated
        // launches of one executable graph and everything else on the stream.
        api.check("launch graph", unsafe { (f.launch)(g.exec, null_mut()) })?;
        self.overlapped += g.forks.len() as u64;
        self.counts.launch_ns += start.elapsed().as_nanos();
        Ok(())
    }

    /// Host time spent on starts since the last call, with the number of
    /// starts and submitted steps.
    #[cfg(feature = "qualification")]
    pub(super) fn take_host_cost(&mut self) -> [u64; 3] {
        let c = std::mem::take(&mut self.counts);
        [(c.update_ns + c.launch_ns) as u64, c.calls, c.steps]
    }

    pub(super) fn report(&self) {
        if self.overlapped > 0 {
            eprintln!("cuda_overlap,blocks,{}", self.overlapped);
        }
        let c = &self.counts;
        eprintln!(
            "cuda_steps,{:?},steps,{},calls,{},updates,{},built,{},update_ns,{},launch_ns,{},build_ns,{}",
            self.mode,
            c.steps, c.calls, c.updates, c.built, c.update_ns, c.launch_ns, c.build_ns
        );
    }
}

fn build(api: &Driver, f: Symbols, calls: Vec<Call>, forks: Vec<Fork>) -> Result<Graph> {
    let mut raw = null_mut();
    // SAFETY: writable handles and a live context. A failure aborts the run,
    // and the private context then releases what was created so far.
    unsafe {
        api.check("create graph", (f.create)(&mut raw, 0))?;
    }
    let mut nodes: Vec<Handle> = Vec::with_capacity(calls.len());
    let mut remaining = forks.as_slice();
    for (i, call) in calls.iter().enumerate() {
        let mut node = null_mut();
        let ids = predecessors(i, &mut remaining);
        let count = usize::from(ids[0] != 0) + usize::from(ids[1] != 0);
        let deps = ids.map(|id| if id == 0 { null_mut() } else { nodes[id - 1] });
        let before = if count == 0 {
            std::ptr::null()
        } else {
            deps.as_ptr()
        };
        // SAFETY: the dependency array lives through add. Each handle is
        // from this graph and was created before this node.
        api.check(
            "add graph node",
            call.with_node(|p| unsafe { (f.add)(&mut node, raw, before, count, p) }),
        )?;
        nodes.push(node);
    }
    let mut exec = null_mut();
    // SAFETY: a complete graph of this context.
    unsafe {
        api.check("instantiate graph", (f.instantiate)(&mut exec, raw, 0))?;
    }
    Ok(Graph {
        raw,
        exec,
        nodes,
        calls,
        forks,
        used: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branches_preserve_order_and_wait_for_both_tails() {
        for count in 3..=20 {
            for begin in 0..count - 2 {
                for mixer in begin + 1..count - 1 {
                    for join in mixer + 1..count {
                        let plan = [Fork { begin, mixer, join }];
                        validate(&plan, count).unwrap();
                        let mut rest = &plan[..];
                        let mut ancestors = vec![0u32];
                        for i in 0..count {
                            let [a, b] = predecessors(i, &mut rest);
                            assert!(a <= i && b <= i);
                            let actual = ancestors[a] | ancestors[b];
                            let mut expected = (1u32 << i) - 1;
                            if (mixer..join).contains(&i) {
                                expected ^= (1u32 << mixer) - (1u32 << begin);
                            }
                            assert_eq!(actual, expected);
                            ancestors.push(actual | (1u32 << i));
                        }
                        assert!(rest.is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn paging_and_disjoint_forks() {
        assert_eq!(overlap::branch_start(0, 0, 4, 6), Some(4));
        assert_eq!(overlap::branch_start(0, 7, 4, 2), Some(0));
        assert_eq!(overlap::branch_start(1, 1, 4, 4), None);
        let a = Fork {
            begin: 0,
            mixer: 2,
            join: 5,
        };
        let b = Fork {
            begin: 6,
            mixer: 7,
            join: 8,
        };
        assert!(validate(&[a, b], 9).is_ok());
        for (bad, n) in [(&[a, a], 9), (&[a, b], 8)] {
            assert!(validate(bad, n).is_err());
        }
        assert!(validate(&[Fork { mixer: 0, ..a }], 6).is_err());
    }

    #[test]
    fn node_parameters_match_the_driver_record() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<Node>(), 72);
        assert_eq!(offset_of!(Node, grid), 8);
        assert_eq!(offset_of!(Node, block), 20);
        assert_eq!(offset_of!(Node, shared), 32);
        assert_eq!(offset_of!(Node, params), 40);
        assert_eq!(offset_of!(Node, context), 64);
    }
}
