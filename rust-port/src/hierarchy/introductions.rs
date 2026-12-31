//! Host-side peer scheduling from #55 and #57. Callers own the transport,
//! certificate checks, address policy and connection lifetime. Each callback
//! receives one bounded batch of eligible introductions. A successful result
//! still needs independent authorization before it can carry model traffic.
use super::MAX_WORKER_SLOTS;
use crate::{admission, Result};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub struct Participant {
    pub id: u32,
    /// Includes operator consent, certificate and endpoint validation.
    pub eligible: bool,
    /// Both local capability and the peer's advertisement are required.
    pub mesh: bool,
    pub broker: bool,
    pub ipv6: bool,
    pub named: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    Ipv6,
    Ipv4,
    Named,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attempt {
    pub from: u32,
    pub to: u32,
    pub path: Path,
    /// The second IPv4 attempt needs a fresh port observation at both ends.
    pub retry: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Connected(u64),
    Refused,
    Unreachable,
    Routers,
    NoAddress,
}

#[derive(Clone, Copy)]
pub enum Reply {
    /// The broker could not obtain usable addresses, so no dial occurred.
    Unprepared,
    /// Supply the two measured RTTs in microseconds. Invalid endpoint
    /// views after an otherwise successful exchange are a final refusal.
    Report {
        from: Status,
        to: Status,
        views_agree: bool,
    },
}

#[derive(Clone, Copy)]
struct Pair {
    a: Participant,
    b: Participant,
    status: Status,
    dialed_v4: bool,
}

impl Pair {
    fn retry(&self) -> (bool, bool) {
        admission::peer_retry(
            self.status == Status::Refused,
            matches!(self.status, Status::Connected(_)),
            self.dialed_v4,
            self.status == Status::Unreachable,
            self.a.named || self.b.named,
        )
    }

    fn attempt(self, retry: bool, path: Path, reverse: bool) -> Option<Attempt> {
        if matches!(self.status, Status::Refused | Status::Connected(_)) {
            return None;
        }
        let (a, b) = (self.a, self.b);
        let (from, to) = match path {
            Path::Ipv6 if !retry && a.broker && b.broker && a.ipv6 && b.ipv6 => (a, b),
            Path::Ipv4 if a.broker && b.broker && (!retry || self.retry().0) => (a, b),
            Path::Named if !retry || self.retry().1 => {
                let (from, to) = if b.named != reverse { (a, b) } else { (b, a) };
                if !to.named {
                    return None;
                }
                (from, to)
            }
            _ => return None,
        };
        Some(Attempt {
            from: from.id,
            to: to.id,
            path,
            retry,
        })
    }

    fn observe(&mut self, path: Path, reply: Reply) {
        let Reply::Report {
            from,
            to,
            views_agree,
        } = reply
        else {
            return;
        };
        self.dialed_v4 |= path == Path::Ipv4;
        use Status::*;
        self.status = match (from, to) {
            (Refused, _) | (_, Refused) => Refused,
            (Connected(x), Connected(y)) if x == y => {
                if views_agree {
                    Connected(x)
                } else {
                    Refused
                }
            }
            _ if path == Path::Named => Unreachable,
            (Routers, _) | (_, Routers) => Routers,
            _ => Unreachable,
        };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub pair: (u32, u32),
    pub status: Status,
}

struct Round {
    indices: Vec<usize>,
    loads: [u8; MAX_WORKER_SLOTS],
}

/// Only adjacent sites may connect without bilateral mesh negotiation.
/// Keep original adjacency across opt-outs. Finish every first round
/// before giving missed pairs their single extra opportunity.
pub fn introduce(
    roster: &[Participant],
    mesh: bool,
    mut issue: impl FnMut(&[Attempt]) -> Result<Vec<(Attempt, Reply)>>,
) -> Result<Vec<Outcome>> {
    let mut ids = BTreeSet::new();
    if roster.len() > MAX_WORKER_SLOTS || !roster.iter().all(|p| ids.insert(p.id)) {
        return Err("invalid peer roster".into());
    }
    let mut pairs = vec![];
    for (i, &a) in roster.iter().enumerate() {
        for (j, &b) in roster.iter().enumerate().skip(i + 1) {
            if a.eligible && b.eligible && (j == i + 1 || mesh && a.mesh && b.mesh) {
                pairs.push((
                    i,
                    j,
                    Pair {
                        a,
                        b,
                        status: Status::NoAddress,
                        dialed_v4: false,
                    },
                ));
            }
        }
    }
    for retry in [false, true] {
        let mut rounds: Vec<Round> = vec![];
        for (k, &(i, j, p)) in pairs.iter().enumerate() {
            if retry && p.retry() == (false, false) {
                continue;
            }
            let slot = rounds
                .iter()
                .position(|r| r.indices.len() < 28 && r.loads[i] < 7 && r.loads[j] < 7)
                .unwrap_or_else(|| {
                    rounds.push(Round {
                        indices: vec![],
                        loads: [0; MAX_WORKER_SLOTS],
                    });
                    rounds.len() - 1
                });
            let r = &mut rounds[slot];
            r.indices.push(k);
            r.loads[i] += 1;
            r.loads[j] += 1;
        }
        for round in rounds {
            for (path, reverse) in [
                (Path::Ipv6, false),
                (Path::Ipv4, false),
                (Path::Named, false),
                (Path::Named, true),
            ] {
                let (indices, requests): (Vec<_>, Vec<_>) = round
                    .indices
                    .iter()
                    .filter_map(|&k| pairs[k].2.attempt(retry, path, reverse).map(|a| (k, a)))
                    .unzip();
                if requests.is_empty() {
                    continue;
                }
                let replies = issue(&requests)?;
                if replies.len() != requests.len() {
                    return Err("incomplete introduction batch".into());
                }
                for ((k, requested), (reported, reply)) in
                    indices.into_iter().zip(requests).zip(replies)
                {
                    if reported != requested {
                        return Err("mismatched peer response".into());
                    }
                    pairs[k].2.observe(path, reply);
                }
            }
        }
    }
    Ok(pairs
        .into_iter()
        .map(|(_, _, p)| Outcome {
            pair: (p.a.id, p.b.id),
            status: p.status,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Status::*;

    fn member(id: u32) -> Participant {
        Participant {
            id,
            eligible: true,
            mesh: true,
            broker: true,
            ipv6: false,
            named: false,
        }
    }
    fn result(from: Status, to: Status) -> Reply {
        Reply::Report {
            from,
            to,
            views_agree: true,
        }
    }

    #[test]
    fn either_refusal_ends_all_paths_even_on_retry() {
        let roster = [0, 1].map(|i| Participant {
            ipv6: true,
            named: true,
            ..member(i)
        });
        let steps = [
            Path::Ipv6,
            Path::Ipv4,
            Path::Named,
            Path::Named,
            Path::Ipv4,
            Path::Named,
            Path::Named,
        ];
        for stop in 0..steps.len() {
            for end in [0, 1] {
                let mut calls = vec![];
                let outcome = introduce(&roster, false, |batch| {
                    assert_eq!(batch.len(), 1);
                    let k = calls.len();
                    let req = batch[0];
                    assert_eq!(req.retry, k >= 4);
                    assert_eq!(req.from, u32::from(matches!(k, 3 | 6)));
                    calls.push(req.path);
                    let mut replies = [Unreachable; 2];
                    if k == stop {
                        replies[end] = Refused;
                    }
                    Ok(vec![(req, result(replies[0], replies[1]))])
                })
                .unwrap();
                assert_eq!(outcome[0].status, Refused);
                assert_eq!(calls, steps[..=stop]);
            }
        }
    }

    #[test]
    fn retry_only_the_missed_pair_after_every_first_round() {
        let roster = (0..12).map(member).collect::<Vec<_>>();
        let mut calls = vec![];
        let outcome = introduce(&roster, true, |batch| {
            assert!(batch.len() <= 28);
            let mut loads = [0; 12];
            Ok(batch
                .iter()
                .map(|&a| {
                    for id in [a.from, a.to] {
                        loads[id as usize] += 1;
                        assert!(loads[id as usize] <= 7);
                    }
                    assert_eq!(a.path, Path::Ipv4);
                    assert_eq!(a.retry, calls.len() == 66);
                    calls.push((a.from, a.to));
                    let r = if (a.from, a.to) == (0, 1) && !a.retry {
                        Routers
                    } else {
                        Connected(20000)
                    };
                    (a, result(r, r))
                })
                .collect())
        })
        .unwrap();
        assert_eq!(calls.len(), 67);
        assert_eq!(calls[66], (0, 1));
        assert_eq!(outcome.len(), 66);
        assert!(outcome.iter().all(|p| p.status == Connected(20000)));
    }

    #[test]
    fn preserve_opt_outs_require_agreement_and_skip_unprepared_retries() {
        let roster = [
            member(0),
            Participant {
                eligible: false,
                ..member(1)
            },
            member(2),
        ];
        assert!(introduce(&roster, false, |_| panic!()).unwrap().is_empty());
        let mut calls = 0;
        let outcome = introduce(&roster, true, |batch| {
            calls += 1;
            Ok(vec![(batch[0], Reply::Unprepared)])
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(outcome[0].status, NoAddress);
        let outcome = introduce(&roster, true, |batch| {
            assert!(!batch[0].retry);
            Ok(vec![(
                batch[0],
                Reply::Report {
                    from: Connected(1),
                    to: Connected(1),
                    views_agree: false,
                },
            )])
        })
        .unwrap();
        assert_eq!(outcome[0].status, Refused);
        let outcome = introduce(&roster, true, |batch| {
            Ok(vec![(batch[0], result(Connected(1), Connected(2)))])
        })
        .unwrap();
        assert_eq!(outcome[0].status, Unreachable);
        assert!(introduce(&roster, true, |_| Ok(vec![])).is_err());
        assert!(introduce(&roster, true, |batch| Ok(vec![(
            Attempt { to: 1, ..batch[0] },
            result(Connected(1), Connected(1))
        )]))
        .is_err());
    }
    #[test]
    fn named_only_fallback_requires_an_operator_address() {
        let roster = [0, 1].map(|i| Participant {
            broker: false,
            named: true,
            ..member(i)
        });
        let mut calls = vec![];
        let outcome = introduce(&roster, false, |batch| {
            let req = batch[0];
            assert_eq!(req.path, Path::Named);
            calls.push((req.from, req.retry));
            let status = if calls.len() == 4 {
                Connected(3100)
            } else {
                Unreachable
            };
            Ok(vec![(req, result(status, status))])
        })
        .unwrap();
        assert_eq!(calls, [(0, false), (1, false), (0, true), (1, true)]);
        assert_eq!(outcome[0].status, Connected(3100));
    }
}
