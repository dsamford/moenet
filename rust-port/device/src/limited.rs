//! A grammar as the rule of one answer. Greedy answers take the best token
//! that fits. Sampled ones draw as without a grammar. If that token does not
//! fit, a second draw decides among those that do and that the first one could
//! have returned. Together this is exactly the free distribution under the
//! condition that the token fits.
use super::sampling::Options;
use super::Rule;
use crate::Result;
use moenet_reference::grammar::{values, Constraint, Rules};

pub(crate) struct Limited {
    constraint: Constraint,
    sampling: Option<Options>,
    /// Also guess what the grammar leaves hardly any choice about.
    drafts: bool,
}
impl Limited {
    pub(crate) fn new(rules: &Rules, prompt: &[u32], sampling: Option<Options>) -> Self {
        Self {
            constraint: rules.answer(prompt),
            sampling,
            drafts: std::env::var_os("MOENET_GRAMMAR_DRAFTS").is_some_and(|v| v == "1"),
        }
    }
    pub(crate) fn constraint(&self) -> &Constraint {
        &self.constraint
    }
}
impl Rule for Limited {
    fn draft(&mut self, guesses: &[u32], most: usize) -> Result<Vec<u32>> {
        if self.drafts {
            return Ok(self.constraint.draft(guesses, most)?);
        }
        let n = self.constraint.keep(guesses)?;
        Ok(guesses[..n].to_vec())
    }
    fn choose(
        &mut self,
        picked: u32,
        position: usize,
        scores: &mut dyn FnMut() -> Result<Vec<u8>>,
    ) -> Result<u32> {
        let Some(o) = self.sampling else {
            return self.constraint.choose(picked, position, scores);
        };
        if let Some(t) = self.constraint.take(picked, position)? {
            return Ok(t);
        }
        let row = values(&scores()?)?;
        let keys = o.keys(&o.kept(&row), position);
        let c = &mut self.constraint;
        let mut token = c.ranked(position, &keys, 1, f32::MIN)?.pop();
        if token.is_none() {
            // Nothing that fits is likely enough. Apply the limits again to
            // the best ones that do.
            let best = row[c.best(position, &row)? as usize];
            let (most, least) = o.reach(best);
            let ids = c.ranked(position, &row, most, least)?;
            let all = ids.into_iter().map(|t| (t, row[t as usize])).collect();
            let keys = o.keys(&o.nucleus(all), position);
            token = c.ranked(position, &keys, 1, f32::MIN)?.pop();
        }
        let token = token.ok_or("no token fits here")?;
        c.replace(token, position)?;
        Ok(token)
    }
    fn accept(&mut self, token: u32) -> Result<()> {
        Ok(self.constraint.accept(token)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VOCAB;
    use moenet_reference::grammar::{Spec, Vocabulary};
    use std::collections::BTreeMap;
    use std::sync::Arc;

    /// Single letters from 1000, the rest without text. Token 2 ends.
    struct Letters;
    impl Vocabulary for Letters {
        fn size(&self) -> usize {
            VOCAB
        }
        fn text(&self, id: u32) -> Option<&[u8]> {
            b"abcdefgh"
                .get((id as usize).checked_sub(1000)?..)?
                .get(..1)
        }
        fn ends(&self, id: u32) -> bool {
            id == 2
        }
        fn named(&self, _: &str) -> Option<u32> {
            None
        }
    }
    fn rules() -> Rules {
        let spec = Spec {
            grammar: Some("root ::= [bcd]{2}".into()),
            ..Spec::default()
        };
        spec.rules(Arc::new(Letters)).ok().flatten().unwrap()
    }
    fn row(all: &[(usize, f32)]) -> Vec<u8> {
        let mut row = vec![-50f32; VOCAB];
        for &(id, p) in all {
            row[id] = p.ln();
        }
        row.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
    /// The same draw as the engine's for a first choice, then the rule.
    fn drawn(o: Options, row: &[u8], n: usize) -> BTreeMap<u32, f64> {
        let free = o.kept(&values(row).unwrap());
        let r = rules();
        let mut out = BTreeMap::new();
        for at in 0..n {
            let first = o.free(&free, at);
            let mut l = Limited::new(&r, &[], Some(o));
            let t = l.choose(first, at, &mut || Ok(row.to_vec())).unwrap();
            *out.entry(t).or_insert(0.) += 1.;
        }
        out
    }
    /// Fewer draws without optimization. The limit does not depend on it.
    const DRAWS: usize = if cfg!(debug_assertions) { 2000 } else { 20_000 };
    /// 1001 is twice as likely as 1002 and nothing else appears. Chi-squared
    /// with one degree of freedom, limit for one wrong alarm in 10,000. Fixed
    /// before the first run with these inputs.
    #[track_caller]
    fn two_to_one(got: &BTreeMap<u32, f64>, n: usize) {
        assert_eq!(got.keys().copied().collect::<Vec<_>>(), [1001, 1002]);
        let (x, y) = (n as f64 * 2. / 3., n as f64 / 3.);
        let chi = (got[&1001] - x).powi(2) / x + (got[&1002] - y).powi(2) / y;
        eprintln!("chi-squared {chi:.2}, {got:?}");
        assert!(chi < 15.14, "{chi} {got:?}");
    }
    #[test]
    fn sampling_follows_the_condition_exactly() {
        // b, c, d fit. 1003 (d) is too unlikely for a free draw. No two are
        // equally likely: with a tie, the two best would depend on the IDs.
        let p = [
            (1000, 0.5f32),
            (1001, 0.2),
            (1002, 0.1),
            (1003, 0.0001),
            (7, 0.15),
        ];
        let row = row(&p);
        for o in [
            Options::new(1., 0, 1., Some(0.005), 5).unwrap(),
            Options::new(1., 4, 1., None, 5).unwrap(),
        ] {
            two_to_one(&drawn(o, &row, DRAWS), DRAWS);
        }
        // Only the two best are candidates: one of them fits.
        let two = Options::new(1., 2, 1., None, 5).unwrap();
        assert_eq!(
            drawn(two, &row, 500).keys().copied().collect::<Vec<_>>(),
            [1001]
        );
    }
    #[test]
    fn nothing_likely_fits() {
        let row = row(&[(1000, 1.), (1001, 2e-5), (1002, 1e-5), (1003, 1e-9)]);
        // The limits apply again to what fits.
        let min_p = Options::new(1., 0, 1., Some(0.005), 9).unwrap();
        two_to_one(&drawn(min_p, &row, DRAWS / 4), DRAWS / 4);
        let best = Options::new(1., 1, 1., None, 9).unwrap();
        let got = drawn(best, &row, 100);
        assert_eq!(got.keys().copied().collect::<Vec<_>>(), [1001]);
    }
    #[test]
    fn a_replaced_token_does_not_depend_on_the_batch() {
        let row = row(&[(1000, 0.9), (1001, 0.05), (1002, 0.05)]);
        let o = Options::new(1., 0, 1., Some(0.005), 3).unwrap();
        let mut seen = BTreeMap::new();
        for at in 0..100 {
            let mut one = Limited::new(&rules(), &[], Some(o));
            let mut all = Limited::new(&rules(), &[], Some(o));
            let choose = |l: &mut Limited, at| l.choose(1000, at, &mut || Ok(row.clone()));
            let (a, b) = (choose(&mut all, at), choose(&mut all, at + 1));
            assert_eq!(choose(&mut one, at), a);
            one.accept(a.clone().unwrap()).unwrap();
            // Asked twice, as after a dropped round.
            assert_eq!(choose(&mut one, at + 1), b);
            assert_eq!(choose(&mut one, at + 1), b);
            *seen.entry((a, b)).or_insert(0) += 1;
        }
        assert_eq!(seen.len(), 4, "{seen:?}");
    }
    #[test]
    fn greedy_takes_the_best_that_fits() {
        let row = row(&[(1000, 0.9), (1001, 0.06), (1002, 0.03)]);
        let l = &mut Limited::new(&rules(), &[], None);
        assert_eq!(l.choose(1000, 1, &mut || Ok(row.clone())), Ok(1001));
        // Only an end token fits after two letters.
        l.accept(1001).unwrap();
        l.accept(1003).unwrap();
        assert_eq!(l.choose(1000, 3, &mut || Ok(row.clone())), Ok(2));
        assert!(l.accept(1000).is_err());
    }
}
