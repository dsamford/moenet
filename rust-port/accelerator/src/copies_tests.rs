use super::*;
use crate::Launch;
use std::cell::Cell;

/// A card whose transfers to host memory land only when the test says so.
struct Card {
    memory: Vec<Vec<u8>>,
    out: Pool,
    landed: Rc<Cell<bool>>,
    /// Copies to the card, and launches.
    log: Log,
}
struct Signal(Rc<Cell<bool>>);
impl Fence for Signal {
    fn done(&self) -> Result<bool> {
        Ok(self.0.get())
    }
}
impl Driver for Card {
    fn name(&self) -> &str {
        "card"
    }
    fn max_allocation(&self) -> usize {
        usize::MAX
    }
    fn allocate(&mut self, bytes: usize, _: bool) -> Result<()> {
        self.memory.push(vec![0; bytes]);
        Ok(())
    }
    fn write(&mut self, id: usize, at: Range<usize>, data: &[u8]) -> Result<()> {
        self.log.borrow_mut().push(format!("write {at:?}"));
        self.memory[id][at].copy_from_slice(data);
        Ok(())
    }
    fn read(&mut self, id: usize, at: Range<usize>, dst: &mut [u8]) -> Result<()> {
        dst.copy_from_slice(&self.memory[id][at]);
        Ok(())
    }
    fn enqueue(&mut self, call: Launch<'_>) -> Result<()> {
        self.log.borrow_mut().push(call.name.into());
        Ok(())
    }
    fn copy_out(&mut self, id: usize, at: Range<usize>) -> Result<Option<Rc<Piece>>> {
        let Some(slot) = self.out.take(|| {
            Ok(Some(
                Box::leak(vec![0u8; PIECE].into_boxed_slice()).as_mut_ptr(),
            ))
        })?
        else {
            return Ok(None);
        };
        // SAFETY: the slot has PIECE bytes.
        unsafe {
            self.out
                .at(slot)
                .copy_from_nonoverlapping(self.memory[id][at.clone()].as_ptr(), at.len())
        };
        let fence = Box::new(Signal(Rc::clone(&self.landed)));
        Ok(Some(self.out.queued(slot, at.len(), fence)))
    }
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}
impl Drop for Card {
    fn drop(&mut self) {
        for at in self.out.close() {
            // SAFETY: leaked above with this size.
            drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(at, PIECE)) });
        }
    }
}
type Log = Rc<RefCell<Vec<String>>>;
fn card(bytes: usize, landed: bool) -> (Device, Rc<Cell<bool>>, Log) {
    let (signal, log) = (Rc::new(Cell::new(landed)), Log::default());
    let mut device = Device {
        driver: Box::new(Card {
            memory: vec![],
            out: Pool::default(),
            landed: Rc::clone(&signal),
            log: Rc::clone(&log),
        }),
        sizes: vec![],
        blocks: vec![],
        pending: None,
        failed: false,
        copies: Default::default(),
    };
    device.alloc(bytes).unwrap();
    (device, signal, log)
}
fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 31 + (i >> 9)) as u8).collect()
}
fn launch(d: &mut Device) -> Result<()> {
    d.launch("step", [1, 1, 1], 32, &[0, 0], &[0; crate::WORDS])
}

#[test]
fn every_size_arrives_at_its_place_and_nowhere_else() {
    for n in [1, 4099, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 17] {
        let (mut a, ..) = card(n + 9, true);
        let (mut b, ..) = card(n + 20, true);
        let data = pattern(n);
        a.write(0, 5, &data).unwrap();
        a.copy_to((0, 5), &mut b, (0, 7), n).unwrap();
        let mut all = vec![0; n + 20];
        b.read(0, 0, &mut all).unwrap();
        assert!(all[7..7 + n] == data[..]);
        assert!(all[..7].iter().chain(&all[7 + n..]).all(|x| *x == 0));
    }
}

#[test]
fn the_call_returns_early_and_the_next_launch_waits_for_the_bytes() {
    let (mut a, landed, _) = card(64, false);
    let (mut b, _, log) = card(64, true);
    a.write(0, 0, &pattern(64)).unwrap();
    a.copy_to((0, 0), &mut b, (0, 0), 32).unwrap();
    // The source may change now.
    a.write(0, 0, &[9; 64]).unwrap();
    a.copy_to((0, 32), &mut b, (0, 32), 32).unwrap();
    b.flush().unwrap();
    assert!(!b.idle().unwrap());
    assert!(log.borrow().is_empty());
    landed.set(true);
    launch(&mut b).unwrap();
    assert_eq!(*log.borrow(), ["write 0..32", "write 32..64", "step"]);
    let mut got = [0; 64];
    b.read(0, 0, &mut got).unwrap();
    assert_eq!(got[..32], pattern(32)[..]);
    assert_eq!(got[32..], [9; 32]);
}

#[test]
fn a_chain_passes_on_what_has_just_arrived() {
    let (mut a, ..) = card(100, true);
    let (mut b, ..) = card(100, true);
    let (mut c, ..) = card(100, true);
    a.write(0, 0, &pattern(100)).unwrap();
    a.copy_to((0, 0), &mut b, (0, 0), 100).unwrap();
    b.copy_to((0, 0), &mut c, (0, 0), 100).unwrap();
    let mut got = [0; 100];
    c.read(0, 0, &mut got).unwrap();
    assert_eq!(got[..], pattern(100)[..]);
}

#[test]
fn a_copy_that_never_lands_ends_both_with_a_clear_error() {
    let (mut a, ..) = card(64, false);
    let (mut b, _, log) = card(64, true);
    b.copies.limit = Duration::from_millis(20);
    a.copy_to((0, 0), &mut b, (0, 0), 48).unwrap();
    let error = launch(&mut b).unwrap_err();
    assert!(error.contains("from card to card through system memory: 48 bytes"));
    assert!(log.borrow().is_empty());
    assert!(b.read(0, 0, &mut [0]).is_err());

    // More pieces than slots: the sender waits, and both end.
    let n = (SLOTS + 1) * PIECE;
    let (mut a, ..) = card(n, false);
    let (mut b, ..) = card(n, true);
    b.copies.limit = Duration::from_millis(20);
    assert!(a.copy_to((0, 0), &mut b, (0, 0), n).is_err());
    assert!(a.finish().is_err() && b.finish().is_err());
}

#[test]
fn slots_held_for_a_third_device_do_not_stop_a_copy() {
    let n = SLOTS * PIECE;
    let (mut a, landed, _) = card(n, false);
    let (mut b, ..) = card(n, true);
    let (mut c, ..) = card(64, true);
    a.write(0, 0, &pattern(n)).unwrap();
    a.copy_to((0, 0), &mut b, (0, 0), n).unwrap();
    a.copy_to((0, 3), &mut c, (0, 0), 64).unwrap();
    let mut got = [0; 64];
    c.read(0, 0, &mut got).unwrap();
    assert_eq!(got[..], pattern(67)[3..]);
    landed.set(true);
    let mut got = vec![0; n];
    b.read(0, 0, &mut got).unwrap();
    assert!(got == pattern(n));
}

#[test]
fn bytes_outlive_a_sender_that_closed_well_and_no_other() {
    for well in [true, false] {
        let (mut a, landed, _) = card(64, false);
        let (mut b, ..) = card(64, true);
        a.write(0, 0, &pattern(64)).unwrap();
        a.copy_to((0, 0), &mut b, (0, 0), 64).unwrap();
        landed.set(well);
        drop(a);
        let mut got = [0; 64];
        assert_eq!(b.read(0, 0, &mut got).is_ok(), well);
        assert_eq!(got[..] == pattern(64)[..], well);
    }
}

#[test]
fn ranges_are_checked_before_anything_is_sent() {
    let (mut a, ..) = card(64, true);
    let (mut b, _, log) = card(32, true);
    for (from, to, n) in [
        ((0, 0), (0, 0), 33),
        ((0, 60), (0, 0), 5),
        ((1, 0), (0, 0), 1),
        ((0, 0), (1, 0), 1),
        ((0, 0), (0, 0), 0),
        ((0, usize::MAX), (0, 0), 2),
    ] {
        assert!(a.copy_to(from, &mut b, to, n).is_err());
    }
    b.finish().unwrap();
    assert!(log.borrow().is_empty());
}

#[test]
fn only_known_words_choose_a_route() {
    for auto in [None, Some("auto"), Some("system")] {
        assert!(wish(auto) == Ok(Wish::Auto));
    }
    assert!(wish(Some("processor")) == Ok(Wish::Processor));
    for bad in ["", "direct", "on", "0"] {
        assert!(wish(Some(bad)).is_err());
    }
}
