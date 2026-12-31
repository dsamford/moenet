//! Arithmetic shared by private route admission and v2 memory reports.
use vstd::prelude::*;

verus! {

/// A refusal by either peer is final even if its counterpart timed out.
/// A second IPv4 round is reserved for pairs that actually dialed over it.
pub fn peer_retry(refused:bool, connected:bool, dialed_v4:bool, unreachable:bool, named:bool)
    -> (out:(bool,bool))
    ensures
        out.0 == (!refused && !connected && dialed_v4),
        out.1 == (!refused && !connected && named && (dialed_v4 || unreachable)),
        refused || connected ==> !out.0 && !out.1,
{
    let open = !refused && !connected;
    (open && dialed_v4, open && named && (dialed_v4 || unreachable))
}

/// A stable nonterminal sample cannot create, discard or zero a terminal
/// measurement. Two terminal samples may establish a genuine zero.
// Keep the widened quotient explicit for the pinned Verus arithmetic proof.
#[allow(clippy::manual_div_ceil)]
pub fn confirm_terminal(old:Option<u32>, terminal:bool, a:u32, b:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (terminal || old.is_some()),
        !terminal ==> out == old,
        terminal ==> out == Some(((a as int + b as int + 1) / 2) as u32),
        terminal ==> (out == Some(0) <==> a == 0 && b == 0),
{
    if terminal {
        Some(((a as u64 + b as u64 + 1) / 2) as u32)
    } else {
        old
    }
}

/// Compare two phase observations at the same proposed cut. The larger
/// observation is the denominator. Multiplication in u64 covers all 36
/// routed stages plus the terminal work at the public 600-second bound.
pub fn phase_agrees(a:u32, b:u32, tail_a:u32, tail_b:u32, layers:u8) -> (ok:bool)
    ensures
        ok ==> 0 < layers <= 36 && 0 < a <= 600000000 && 0 < b <= 600000000,
        ok ==> a + tail_a <= 600000000 && b + tail_b <= 600000000,
        ok ==> a * 9 <= b * 10 && b * 9 <= a * 10,
        ok ==> (a * layers + tail_a) * 9 <= (b * layers + tail_b) * 10,
        ok ==> (b * layers + tail_b) * 9 <= (a * layers + tail_a) * 10,
{
    if layers == 0 || layers > 36 || a == 0 || b == 0 || a > 600000000 || b > 600000000
       || tail_a > 600000000-a || tail_b > 600000000-b {return false;}
    let n=layers as u64;
    let x=a as u64;
    let y=b as u64;
    assert(x*n <= 21600000000) by(nonlinear_arith)
        requires x <= 600000000, n <= 36;
    assert(y*n <= 21600000000) by(nonlinear_arith)
        requires y <= 600000000, n <= 36;
    let p=x*n + tail_a as u64;
    let q=y*n + tail_b as u64;
    x*9 <= y*10 && y*9 <= x*10 && p*9 <= q*10 && q*9 <= p*10
}

/// Rank an additional HIP owner only when relieving a mandatory memory
/// deficit. An optional speedup must never create a shared HIP queue.
pub fn hip_priority(shared:bool, required:bool, allow:bool, prefer_unused:bool) -> (out:Option<u8>)
    ensures
        out.is_some() == (!shared || (required && allow)),
        out.is_some() ==> out.unwrap() <= 1,
        out.is_some() ==> (out.unwrap() == 1) == (shared && prefer_unused),
{
    if shared && (!required || !allow) { None }
    else { Some(if shared && prefer_unused {1} else {0}) }
}

/// An operator-filtered inventory may retain additional cards. Even those
/// cards may not alias the ordinal selected by the requested PCI address.
pub fn confirmed_ordinal(index:u16, found:usize, pci_hits:usize, ordinal_hits:usize,
                         filtered:bool, expected:usize, requested:usize) -> (ok:bool)
    ensures
        ok == (index < 65535 && index < found && pci_hits == 1 && ordinal_hits == 1
            && (filtered || (found == requested && index == expected))),
{
    index < 65535 && (index as usize) < found && pci_hits == 1 && ordinal_hits == 1
        && (filtered || (found == requested && index as usize == expected))
}

/// Count a measured drop beyond the estimate only up to the previous
/// same-layout observation. Independent of the free-memory probe itself.
pub fn retained(drop:u64, estimate:u64, previous:u64) -> (n:u64)
    ensures
        n <= drop,
        n > estimate ==> n <= previous,
        drop <= estimate || drop <= previous ==> n == drop,
        drop > estimate && drop > previous ==> (n == estimate || n == previous),
{
    let bound=if estimate > previous {estimate} else {previous};
    if drop < bound {drop} else {bound}
}

pub fn after_unload(free:u64, held:u64, cap:u64) -> (n:u64)
    ensures
        n <= cap,
        free + held <= cap ==> n == free + held,
        free + held > cap ==> n == cap,
{
    if free >= cap || held > cap-free {cap} else {free+held}
}

/// Each bank has 512 experts. The owner keeps at least 32.
pub fn moved(used:u32, add:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (add > 0 && used + add <= 480),
        out.is_some() ==> out.unwrap() == used + add && 512 - out.unwrap() >= 32,
{
    if add == 0 || used > 480 || add > 480 - used {None} else {Some(used+add)}
}

/// Validate contiguous, nonempty routed intervals without overflowing a counter.
pub fn advance(first:u32, width:u32, layers:u32) -> (out:Option<u32>)
    ensures
        out.is_some() == (width > 0 && first + width <= layers),
        out.is_some() ==> first < out.unwrap() <= layers && out.unwrap() == first+width,
{
    if width == 0 || first > layers || width > layers-first {None} else {Some(first+width)}
}

/// Charge outgoing and incoming payloads and both endpoints of every
/// directed IPC pair before asking whether the operator's reserve fits.
pub fn usage(base:u64, outgoing:u64, incoming:u64, ipc:u64, reserve:u64, cap:u64) -> (out:Option<u64>)
    ensures
        out.is_some() == (outgoing <= base && base - outgoing + incoming + ipc + reserve <= cap),
        out.is_some() ==> out.unwrap() == base - outgoing + incoming + ipc && out.unwrap()+reserve <= cap,
{
    if outgoing > base || reserve > cap {return None;}
    let room = cap-reserve;
    if ipc > room || incoming > room-ipc || base-outgoing > room-ipc-incoming {return None;}
    Some((base-outgoing)+incoming+ipc)
}

/// One aggregate allocation report per helper. Padding also consumes scratch allowance.
pub fn allocation(payload:u64, weights:u64, scratch:u64, limit:u64) -> (ok:bool)
    ensures ok == (payload <= weights && scratch > 0 && weights-payload+scratch <= limit),
{
    weights >= payload && scratch > 0 && scratch <= limit && weights-payload <= limit-scratch
}

}
