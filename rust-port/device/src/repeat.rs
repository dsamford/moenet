//! Guesses from text that repeats. If the newest known tokens and the
//! drafter's guesses already stood earlier in the conversation, the tokens
//! that followed there are guessed too. The target checks them like any other.
use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};

/// Known tokens that must agree, besides all of the drafter's guesses.
const KNOWN: usize = 2;

pub(super) struct Repeat {
    /// The prompt and the confirmed tokens of the answer.
    known: Vec<u32>,
    prompt: usize,
    hasher: RandomState,
    /// Where the newest earlier run with this hash ends. Hashes only find a
    /// place, its tokens are compared.
    ends: HashMap<u64, usize>,
    /// Tokens of a run, from the first search on.
    run: usize,
    /// Runs that start before this are in `ends`.
    indexed: usize,
}

impl Repeat {
    pub(super) fn new(prompt: &[u32]) -> Self {
        Self {
            known: prompt.to_vec(),
            prompt: prompt.len(),
            hasher: RandomState::new(),
            ends: HashMap::new(),
            run: 0,
            indexed: 0,
        }
    }

    /// At most `most` tokens that may follow `guesses`, if the answer so far
    /// is `answer`, which only grows from call to call.
    pub(super) fn after(&mut self, answer: &[u32], guesses: &[u32], most: usize) -> Vec<u32> {
        let new = (self.known.len() - self.prompt).min(answer.len());
        self.known.extend_from_slice(&answer[new..]);
        if guesses.is_empty() || most == 0 {
            return vec![];
        }
        let run = KNOWN + guesses.len();
        if self.run == 0 {
            self.run = run;
        }
        // Fewer guesses than usual come only at the end of an answer.
        if run != self.run || self.known.len() <= run {
            return vec![];
        }
        // Leave out the newest run. A match needs at least one token behind it.
        while self.indexed + run < self.known.len() {
            let end = self.indexed + run;
            let hash = self.hasher.hash_one(&self.known[self.indexed..end]);
            self.ends.insert(hash, end);
            self.indexed += 1;
        }
        let mut wanted = self.known[self.known.len() - KNOWN..].to_vec();
        wanted.extend_from_slice(guesses);
        let Some(&end) = self.ends.get(&self.hasher.hash_one(&wanted[..])) else {
            return vec![];
        };
        if self.known[end - run..end] != wanted {
            return vec![];
        }
        let last = self.known.len().min(end + most);
        self.known[end..last].to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_what_followed_the_newest_earlier_run() {
        let prompt = [9, 1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 50, 60, 0];
        let mut r = Repeat::new(&prompt);
        assert_eq!(r.after(&[1, 2], &[3, 4], 5), [50, 60, 0, 1, 2]);
        assert_eq!(r.after(&[1, 2], &[3, 4], 2), [50, 60]);
        assert!(r.after(&[1, 2], &[3, 5], 5).is_empty());
        assert!(r.after(&[1, 2], &[3, 4], 0).is_empty());
        assert!(r.after(&[1, 2], &[], 5).is_empty());
        // Another number of guesses is not searched.
        assert!(r.after(&[1, 2], &[3], 5).is_empty());
        // The run just confirmed is now the newest one.
        let answer = [1, 2, 3, 4, 70, 1, 2];
        assert_eq!(r.after(&answer, &[3, 4], 5), [70, 1, 2]);
    }

    #[test]
    fn short_and_looping_texts() {
        let mut r = Repeat::new(&[]);
        assert!(r.after(&[5], &[5, 5], 5).is_empty());
        assert!(r.after(&[5, 5], &[5, 5], 5).is_empty());
        assert!(r.after(&[5; 4], &[5, 5], 5).is_empty());
        assert_eq!(r.after(&[5; 5], &[5, 5], 5), [5]);
        assert_eq!(r.after(&[5; 30], &[5, 5], 5), [5]);
    }

    /// Against a search through the whole text, with few distinct tokens.
    #[test]
    fn equals_a_plain_search() {
        let mut x = 7u64;
        let mut next = |n: u64| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) % n
        };
        for _ in 0..300 {
            let all: Vec<u32> = (0..200).map(|_| next(3) as u32).collect();
            let prompt = next(60) as usize;
            let depth = 1 + next(4) as usize;
            let mut r = Repeat::new(&all[..prompt]);
            let mut at = prompt;
            while at < all.len() {
                at = (at + 1 + next(8) as usize).min(all.len());
                let guesses: Vec<u32> = (0..depth).map(|_| next(3) as u32).collect();
                let most = next(7) as usize;
                let got = r.after(&all[prompt..at], &guesses, most);
                let run = KNOWN + depth;
                let mut want = vec![];
                if at > run {
                    let mut key = all[at - KNOWN..at].to_vec();
                    key.extend(&guesses);
                    if let Some(end) = (run..at).rev().find(|&e| all[e - run..e] == key) {
                        want = all[end..at.min(end + most)].to_vec();
                    }
                }
                assert_eq!(got, want);
            }
        }
    }
}
