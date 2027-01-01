//! Two devices exchange through shared host memory, ordered by fences.
//! Assumes HIP reports events faithfully and makes coherent host memory
//! visible after an event wait. Driver calls are outside this proof.
use vstd::prelude::*;

verus! {

/// Two devices that exchange through shared memory in rounds. In round k a
/// device reads the other region of generation (k-1)%2 and writes its own
/// region of generation k%2, then both pass fence k. `passed` counts the
/// fences a stream is behind, `done` the rounds whose event it has reached.
pub struct Rounds {
    pub passed: [u64; 2],
    pub done: [u64; 2],
}

impl Rounds {
    pub open spec fn valid(&self) -> bool {
        &&& self.passed[0] <= self.done[0] <= self.passed[0] + 1
        &&& self.passed[1] <= self.done[1] <= self.passed[1] + 1
        &&& self.passed[0] <= self.done[1] && self.passed[1] <= self.done[0]
    }
    /// The device is still working inside round `passed`.
    pub open spec fn active(&self, d: int) -> bool {
        self.done[d] == self.passed[d]
    }

    /// Reach the event of the current round, or pass a fence that both reached.
    pub fn step(&mut self, d: usize, pass: bool) -> (ok: bool)
        requires old(self).valid(), d < 2, old(self).passed[d as int] < u64::MAX,
        ensures
            final(self).valid(),
            pass && old(self).active(d as int) ==> !ok,
            pass && old(self).done[1 - d as int] == old(self).passed[d as int] ==> !ok,
    {
        let round = self.passed[d];
        if pass {
            if self.done[d] == round || self.done[1 - d] == round {
                return false;
            }
            self.passed[d] = round + 1;
        } else {
            if self.done[d] != round {
                return false;
            }
            self.done[d] = round + 1;
        }
        true
    }
}

/// Whenever one device can write and the other can read, they are in the
/// same round, so they use different generations. What the reader sees has
/// been written completely.
pub proof fn two_generations(r: Rounds, writer: int)
    requires
        r.valid(), writer == 0 || writer == 1,
        r.active(writer), r.active(1 - writer), r.passed[1 - writer] > 0,
    ensures
        r.passed[0] == r.passed[1],
        (r.passed[1 - writer] - 1) % 2 != (r.passed[writer] as int) % 2,
        r.done[writer] > r.passed[1 - writer] - 1,
{}

}

pub fn check() {
    // Every reachable order of two devices over four rounds, with the data.
    let mut open = vec![(Rounds { passed: [0; 2], done: [0; 2] }, [[0u64; 2]; 2])];
    let mut seen = std::collections::BTreeSet::new();
    while let Some((r, region)) = open.pop() {
        if !seen.insert((r.passed, r.done)) {
            continue;
        }
        for d in 0..2 {
            for pass in [false, true] {
                let mut next = Rounds { passed: r.passed, done: r.done };
                let mut data = region;
                if next.done[d] >= 4 && !pass || !next.step(d, pass) {
                    continue;
                }
                let round = r.passed[d];
                if !pass {
                    // The whole round's reads and writes, at the latest here.
                    if round > 0 {
                        assert_eq!(region[1 - d][(round as usize - 1) % 2], round);
                    }
                    data[d][round as usize % 2] = round + 1;
                }
                open.push((next, data));
            }
        }
    }
    assert!(seen.contains(&([4, 4], [4, 4])) && !seen.iter().any(|(p, _)| p[0].abs_diff(p[1]) > 1));
    println!("Passed every order of two HIP devices over four fences.");
}
