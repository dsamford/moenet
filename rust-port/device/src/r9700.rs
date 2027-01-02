//! Per-process choice of the gfx1201 kernels. Unset selects `selection::GFX1201`.
//! Any explicit profile, also `off`, is an A/B run and leaves fusion as it is.
//! Only gfx1201 code objects export these additional entry points.
#[path = "../../amd_vocab_bounds.rs"]
pub(crate) mod vocab_bounds;

pub(crate) const MATRIX: u32 = 1;
pub(crate) const ATTENTION: u32 = 2;
pub(crate) const INDEX: u32 = 4;
pub(crate) const RECURRENT: u32 = 8;
pub(crate) const ROUTER: u32 = 16;
pub(crate) const DENSE: u32 = 32;
pub(crate) const VOCAB: u32 = 64;
pub(crate) const REUSE: u32 = 128;
pub(crate) const EXPERTS: u32 = 256;
// Experimental output head. Keep existing A/B profiles stable during qualification.
pub(crate) const SHORT: u32 = 512;
// One packed matrix for the six products of a recurrent mixer. Same bits, opt-in until qualified.
pub(crate) const JOINED: u32 = 1024;
// Products in tiles of 128 or 32 rows for wide batches. Same bits, opt-in until qualified.
pub(crate) const WIDE: u32 = 32768;
// Attention in one launch per row with a running softmax. Other last bits, opt-in until qualified.
pub(crate) const ONLINE: u32 = 8192;
// The same with about 22 instead of 11 bits for the query and the shares.
pub(crate) const PRECISE: u32 = 16384;
// Mixer and routed experts of a block at the same time. Same bits, opt-in until qualified.
pub(crate) const BESIDE: u32 = 2048;
// Load eight K32 blocks at a time in batches of up to 16 rows. Same bits, opt-in until qualified.
pub(crate) const AHEAD: u32 = 65536;
// Convolution, normalization and update of a recurrent mixer in one launch. Same bits, opt-in until qualified.
pub(crate) const SCAN: u32 = 4096;
// No clear gain on an R9700 at 128 rows, 4% at 1024.
pub(crate) const SCAN_ROWS: u32 = 128;
// Pack activated MXFP4 expert outputs directly into down-projection inputs.
pub(crate) const PACK: u32 = 131072;
// Experts in tiles of 64 jobs for wide batches. Same bits, opt-in until qualified.
pub(crate) const MANY: u32 = 1 << 18;
// Choose what runs at the same time with times that grow with the rows. Same bits, opt-in until qualified.
pub(crate) const TIMES: u32 = 1 << 23;
// Short batches: a product or read packs its own result for the next product. Same bits, opt-in until qualified.
pub(crate) const FOLD: u32 = 1 << 24;
// Two half-width cards: fetch only the other card's half, all at once. Same bits, opt-in until qualified.
pub(crate) const HALVES: u32 = 1 << 25;
pub(crate) const MANY_ROWS: u32 = 64;
// One pass over the residual from the end of a block to the start of the next. Same bits.
pub(crate) const TURN: u32 = 1 << 20;
// Index scores from binary16 queries, exact ones only near the cutoff. Same picks, opt-in until qualified.
pub(crate) const NEAR: u32 = 1 << 19;
// Products with BF16 weights in tiles, and the choice of the experts from
// rounded sums with an error bound. Same bits, opt-in until qualified.
pub(crate) const GATE: u32 = 1 << 21;
/// The router takes that choice from this many rows. Two launches need
/// longer than the earlier kernels below about 128 rows.
pub(crate) const GATE_ROWS: u32 = 256;
const ALL: u32 = EXPERTS | MATRIX | ATTENTION | INDEX | RECURRENT | ROUTER | DENSE | VOCAB | REUSE;

#[cfg(any(feature = "hip", test))]
fn items(value: &str) -> Option<u32> {
    value.split(',').try_fold(0, |flags, item| {
        let bit = match item {
            "experts" => EXPERTS,
            "matrix" => MATRIX,
            "attention" => ATTENTION,
            "index" => INDEX,
            "recurrent" => RECURRENT,
            "router" => ROUTER,
            "dense" => DENSE,
            "vocab" => VOCAB,
            "reuse" => REUSE,
            "short" => SHORT,
            "joined" => JOINED,
            "online" => ONLINE,
            "precise" => PRECISE,
            "wide" => WIDE,
            "beside" => BESIDE,
            "ahead" => AHEAD,
            "scan" => SCAN,
            "pack" => PACK,
            "many" => MANY,
            "turn" => TURN,
            "near" => NEAR,
            "gate" => GATE,
            "times" => TIMES,
            "fold" => FOLD,
            "halves" => HALVES,
            _ => return None,
        };
        (flags & bit == 0).then_some(flags | bit)
    })
}

#[cfg(any(feature = "hip", test))]
pub(crate) fn parse_profile(value: &str) -> Option<u32> {
    match value {
        "off" => Some(0),
        "all" => Some(ALL),
        // Everything qualified plus any of the opt-in items.
        _ if value.starts_with("all,") => {
            let extra = items(&value[4..])?;
            (extra
                & !(SHORT
                    | JOINED
                    | ONLINE
                    | PRECISE
                    | WIDE
                    | BESIDE
                    | AHEAD
                    | SCAN
                    | PACK
                    | MANY
                    | TURN
                    | NEAR
                    | GATE
                    | TIMES
                    | FOLD
                    | HALVES)
                == 0)
                .then_some(ALL | extra)
                .filter(|bits| bits & PRECISE == 0 || bits & ONLINE != 0)
                .filter(|bits| bits & FOLD == 0 || bits & AHEAD != 0)
                .filter(|bits| bits & TIMES == 0 || bits & BESIDE != 0)
        }
        _ => items(value)
            .filter(|bits| bits & REUSE == 0 || bits & (DENSE | VOCAB) != 0)
            .filter(|bits| bits & SHORT == 0 || bits & VOCAB != 0)
            .filter(|bits| bits & JOINED == 0 || bits & DENSE != 0)
            .filter(|bits| bits & ONLINE == 0 || bits & ATTENTION != 0)
            .filter(|bits| bits & PRECISE == 0 || bits & ONLINE != 0)
            .filter(|bits| bits & WIDE == 0 || bits & (DENSE | ROUTER) != 0)
            .filter(|bits| bits & AHEAD == 0 || bits & (DENSE | EXPERTS) != 0)
            .filter(|bits| bits & (PACK | MANY) == 0 || bits & EXPERTS != 0)
            .filter(|bits| bits & NEAR == 0 || bits & INDEX != 0)
            .filter(|bits| bits & SCAN == 0 || bits & RECURRENT != 0)
            .filter(|bits| bits & GATE == 0 || bits & ROUTER != 0)
            .filter(|bits| {
                bits & FOLD == 0 || bits & (AHEAD | EXPERTS | DENSE) == AHEAD | EXPERTS | DENSE
            })
            .filter(|bits| bits & TIMES == 0 || bits & BESIDE != 0),
    }
}

#[cfg(feature = "hip")]
static PROFILE: std::sync::OnceLock<Result<u32, String>> = std::sync::OnceLock::new();

// Price the same optional buffers during admission and allocation, even
// when a dry-run layout is constructed before the first device opens.
pub(crate) fn pack_requested() -> Result<bool, String> {
    #[cfg(feature = "hip")]
    {
        initialize()?;
        Ok(matches!(PROFILE.get(),Some(Ok(flags)) if flags & (PACK | MANY | FOLD) != 0))
    }
    #[cfg(not(feature = "hip"))]
    Ok(false)
}

/// Which attention kernels a session runs, as its start file names them.
/// `exact` writes the same bits as the earlier kernels, `precise` is
/// `online,precise`. Two programs of one session have to run the same kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Attention {
    Exact,
    Precise,
}
impl Attention {
    pub fn label(precise: bool) -> &'static str {
        if precise {
            "precise"
        } else {
            "exact"
        }
    }
}

/// `online` alone is for comparisons of kernels and has no name in a session.
#[cfg(any(feature = "hip", test))]
fn agrees(flags: u32, want: Attention) -> bool {
    flags & (ONLINE | PRECISE)
        == match want {
            Attention::Exact => 0,
            Attention::Precise => ONLINE | PRECISE,
        }
}

/// The start file names the kernels. A variable that says something else is an
/// error, so the file tells the truth. Before the first device opens.
pub(crate) fn attention(want: Attention) -> Result<(), String> {
    #[cfg(feature = "hip")]
    {
        use crate::driver::selection;
        let flags = match selection::explicit("MOENET_GFX1201")? {
            Some(value) => parse_profile(&value).ok_or("invalid MOENET_GFX1201 profile")?,
            None if selection::baseline()? => 0,
            None if want == Attention::Precise => return scored_session(),
            None if SCORED.load(std::sync::atomic::Ordering::Acquire) => ONLINE | PRECISE,
            None => 0,
        };
        if !agrees(flags, want) {
            return Err("the chosen kernels contradict the attention in the plan".into());
        }
        Ok(())
    }
    #[cfg(not(feature = "hip"))]
    match want {
        Attention::Exact => Ok(()),
        Attention::Precise => Err("precise attention needs an R9700".into()),
    }
}

/// Set before the first device opens, see `scored_session`.
#[cfg(feature = "hip")]
static SCORED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The caller's session is of the kind in which `online,precise` passed the
/// paired 840 questions: Nano with its Q8_0 weights, every card an AMD card in
/// this machine. The automatic choice then includes them. An explicit profile
/// and `MOENET_KERNELS=baseline` are not changed.
pub(crate) fn scored_session() -> Result<(), String> {
    #[cfg(feature = "hip")]
    {
        use crate::driver::selection;
        use std::sync::atomic::Ordering;
        let automatic = selection::explicit("MOENET_GFX1201")?.is_none() && !selection::baseline()?;
        // A later session of the same kind in this process changes nothing.
        if automatic && !SCORED.load(Ordering::Acquire) {
            if PROFILE.get().is_some() {
                return Err("the gfx1201 kernels were chosen before the session".into());
            }
            SCORED.store(true, Ordering::Release);
        }
    }
    Ok(())
}

#[cfg(any(feature = "hip", test))]
fn automatic(scored: bool) -> &'static str {
    use crate::driver::selection;
    if scored {
        selection::GFX1201_SCORED
    } else {
        selection::GFX1201
    }
}

#[cfg(feature = "hip")]
static CHOSEN: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Name the kernels in the log, once. Other chips don't run them.
#[cfg(feature = "hip")]
pub(super) fn announce(architecture: Option<&str>) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if let (Some("gfx1201"), Some(value)) = (architecture, CHOSEN.get()) {
        ONCE.call_once(|| eprintln!("rust_gfx1201,{value}"));
    }
}

#[cfg(feature = "hip")]
pub(super) fn initialize() -> Result<(), String> {
    PROFILE
        .get_or_init(|| {
            use crate::driver::selection;
            let explicit = selection::explicit("MOENET_GFX1201")?;
            let value = match &explicit {
                Some(value) => value,
                None if selection::baseline()? => "off",
                None => automatic(SCORED.load(std::sync::atomic::Ordering::Acquire)),
            };
            let flags = parse_profile(value).ok_or("invalid MOENET_GFX1201 profile")?;
            if flags != 0 {
                let _ = CHOSEN.set(value.to_owned());
            }
            Ok(flags)
        })
        .clone()
        .map(|_| ())
}

/// Above these row counts the wide kernels are faster: the dense products
/// in tiles of 128 rows, the router projection in tiles of 32.
pub(crate) const WIDE_ROWS: u32 = 64;
pub(crate) const WIDE_ROUTER_ROWS: u32 = 32;

/// A launch that just fills the card (256 groups of 256 threads) starts
/// about 20 us late. One idle group avoids it.
pub(crate) fn unfilled(groups: u32) -> u32 {
    groups + u32::from((253..=256).contains(&groups))
}

/// Whether this process asked for a profile, before any device is open.
pub(crate) fn requested(bit: u32) -> bool {
    #[cfg(feature = "hip")]
    if initialize().is_ok() {
        return matches!(PROFILE.get(), Some(Ok(flags)) if flags & bit != 0);
    }
    let _ = bit;
    false
}

impl super::Gpu {
    #[inline]
    pub(crate) fn gfx1201(&self, bit: u32) -> bool {
        #[cfg(feature = "hip")]
        if let Some(Ok(flags)) = PROFILE.get() {
            return flags & bit != 0
                && matches!(self, Self::Other(d) if d.architecture() == Some("gfx1201"));
        }
        let _ = (bit, ALL);
        false
    }
    /// Whether this card runs the precise attention kernels.
    pub(crate) fn precise(&self) -> Result<bool, String> {
        match (self.gfx1201(ONLINE), self.gfx1201(PRECISE)) {
            (true, false) => Err("online attention without precise is for tests only".into()),
            (online, _) => Ok(online),
        }
    }
    /// Whether this card runs any gfx1201 kernels, chosen automatically or
    /// with `MOENET_GFX1201`. Both keep fusion on, so that comparing two
    /// lists compares only the kernels.
    pub(crate) fn tuned_gfx1201(&self) -> bool {
        self.gfx1201(u32::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn short_head_grid_and_tail_writers() {
        vocab_bounds::check();
    }

    #[test]
    fn the_gfx1201_default_keeps_the_bits() {
        let flags = parse_profile(crate::driver::selection::GFX1201).unwrap();
        assert_eq!(flags & (ONLINE | PRECISE | SHORT | PACK | TURN), 0);
        assert_ne!(flags & BESIDE, 0);
        assert_eq!(automatic(false), crate::driver::selection::GFX1201);
        // A scored session adds these two and nothing else.
        assert_eq!(
            parse_profile(automatic(true)),
            Some(flags | ONLINE | PRECISE)
        );
    }

    #[test]
    fn a_start_file_and_a_variable_have_to_agree() {
        use crate::driver::selection;
        let (exact, precise) = (Attention::Exact, Attention::Precise);
        for (list, kind) in [
            (selection::GFX1201, Some(exact)),
            (selection::GFX1201_SCORED, Some(precise)),
            ("off", Some(exact)),
            ("all,joined,online", None),
        ] {
            let flags = parse_profile(list).unwrap();
            assert_eq!(agrees(flags, exact), kind == Some(exact), "{list}");
            assert_eq!(agrees(flags, precise), kind == Some(precise), "{list}");
        }
        let read = serde_json::from_str::<Attention>;
        assert_eq!(read("\"exact\"").unwrap(), exact);
        assert_eq!(read("\"precise\"").unwrap(), precise);
        assert!(read("\"online\"").is_err());
    }

    #[test]
    fn profile_is_explicit_and_composable() {
        assert_eq!(parse_profile("all"), Some(ALL));
        assert_eq!(parse_profile("off"), Some(0));
        assert_eq!(parse_profile("index,router"), Some(INDEX | ROUTER));
        assert_eq!(parse_profile("vocab,short"), Some(VOCAB | SHORT));
        assert_eq!(parse_profile("all,short"), Some(ALL | SHORT));
        assert_eq!(parse_profile("all,joined"), Some(ALL | JOINED));
        assert_eq!(
            parse_profile("all,short,joined"),
            Some(ALL | SHORT | JOINED)
        );
        assert_eq!(parse_profile("dense,joined"), Some(DENSE | JOINED));
        assert_eq!(parse_profile("all,wide"), Some(ALL | WIDE));
        assert_eq!(parse_profile("all,joined,wide"), Some(ALL | JOINED | WIDE));
        assert_eq!(parse_profile("router,wide"), Some(ROUTER | WIDE));
        assert_eq!(
            parse_profile("all,joined,online"),
            Some(ALL | JOINED | ONLINE)
        );
        assert_eq!(parse_profile("attention,online"), Some(ATTENTION | ONLINE));
        assert_eq!(parse_profile("all,beside"), Some(ALL | BESIDE));
        assert_eq!(
            parse_profile("all,joined,beside"),
            Some(ALL | JOINED | BESIDE)
        );
        assert_eq!(parse_profile("beside"), Some(BESIDE));
        assert_eq!(
            parse_profile("all,short,joined,online,precise,wide,beside"),
            Some(ALL | SHORT | JOINED | ONLINE | PRECISE | WIDE | BESIDE)
        );
        assert_eq!(parse_profile("all,ahead"), Some(ALL | AHEAD));
        assert_eq!(
            parse_profile("all,joined,ahead"),
            Some(ALL | JOINED | AHEAD)
        );
        assert_eq!(parse_profile("experts,ahead"), Some(EXPERTS | AHEAD));
        assert_eq!(parse_profile("router,ahead"), None);
        assert_eq!(parse_profile("all,scan,joined"), Some(ALL | JOINED | SCAN));
        assert_eq!(parse_profile("recurrent,scan"), Some(RECURRENT | SCAN));
        for invalid in ["scan", "dense,scan", "all,", "all,all", "all,ahead,ahead"] {
            assert_eq!(parse_profile(invalid), None);
        }
        assert_eq!(parse_profile("all,pack"), Some(ALL | PACK));
        assert_eq!(parse_profile("experts,pack"), Some(EXPERTS | PACK));
        assert_eq!(parse_profile("all,pack,pack"), None);
        assert_eq!(parse_profile("pack"), None);
        assert_eq!(parse_profile("all,many"), Some(ALL | MANY));
        assert_eq!(parse_profile("all,near"), Some(ALL | NEAR));
        assert_eq!(parse_profile("index,near"), Some(INDEX | NEAR));
        assert_eq!(parse_profile("near"), None);
        assert_eq!(parse_profile("all,turn"), Some(ALL | TURN));
        assert_eq!(parse_profile("all,fold"), None);
        assert_eq!(parse_profile("all,ahead,fold"), Some(ALL | AHEAD | FOLD));
        assert_eq!(parse_profile("all,halves"), Some(ALL | HALVES));
        assert_eq!(parse_profile("all,pack,many"), Some(ALL | PACK | MANY));
        assert_eq!(parse_profile("many"), None);
        assert_eq!(parse_profile("all,gate"), Some(ALL | GATE));
        assert_eq!(parse_profile("gate"), None);
        assert_eq!(
            parse_profile("all,beside,times"),
            Some(ALL | BESIDE | TIMES)
        );
        assert_eq!(parse_profile("all,times"), None);
        assert_eq!(parse_profile("dense,pack"), None);
        assert_eq!(
            ALL & (SHORT
                | JOINED
                | ONLINE
                | PRECISE
                | WIDE
                | BESIDE
                | AHEAD
                | SCAN
                | PACK
                | MANY
                | NEAR
                | TURN
                | GATE
                | TIMES
                | FOLD
                | HALVES),
            0
        );
        for invalid in [
            "",
            "all,index",
            "all,",
            "all,all",
            "online",
            "dense,online",
            "all,precise",
            "all,online,online",
            "all,beside,beside",
            "matrix,",
            "matrix,matrix",
            "indexer",
            "off,router",
            "reuse",
            "short",
            "dense,short",
            "joined",
            "vocab,joined",
            "wide",
            "matrix,wide",
            "vocab,short,short",
        ] {
            assert_eq!(parse_profile(invalid), None);
        }
    }
}
