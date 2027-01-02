//! Where the time of each answer went on the coordinator, as its engine
//! counted it. This stays in a file of its own beside the session's report:
//! the report has the same bytes at every site, and an older program would
//! refuse a field that it doesn't know.
use crate::{
    report::{numbers, Answer},
    report_rules::fine,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

/// The newest answers of a session.
const MOST: usize = 1000;
/// Shown to the owner.
const SHOWN: usize = 5;
const LINKS: usize = 16;

/// The prompt's or the output's part, in microseconds.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug, Default)]
#[serde(default)]
pub struct Phase {
    /// The coordinator's cards computed or were waited for, all added up.
    card_us: u64,
    /// Rows became bytes for the link, or the other way round.
    convert_us: u64,
    /// The engine's thread ran, and had to wait for a processor. Linux only.
    ran_us: Option<u64>,
    waited_us: Option<u64>,
}

/// From a batch's last row sent to its last row back.
#[derive(Serialize, Deserialize, Clone, PartialEq, Debug, Default)]
#[serde(default)]
pub struct Batches {
    number: u64,
    middle_us: u64,
    /// Nine tenths took at most so long.
    slow_us: u64,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct Link {
    first: u64,
    end: u64,
    prompt: Batches,
    output: Batches,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct Times {
    answer: Answer,
    prompt: Phase,
    output: Phase,
    links: Vec<Link>,
}

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug, Default)]
pub struct Session {
    pub moenet_session: Option<String>,
    answers: VecDeque<Times>,
}

fn phase(words: &[&str]) -> Option<Phase> {
    let n = |i: usize| words.get(i)?.parse().ok().filter(|n| fine(*n));
    Some(Phase { card_us: n(0)?, convert_us: n(1)?, ran_us: n(2), waited_us: n(3) })
}

impl Session {
    /// From the engine's log. These lines follow the answer's own. True: new.
    pub fn line(&mut self, line: &str, answer: Option<&Answer>) -> bool {
        if let Some(text) = line.strip_prefix("answer_times,") {
            let words: Vec<_> = text.split(',').collect();
            let (Some(answer), 8) = (answer, words.len()) else { return false };
            let (Some(prompt), Some(output)) = (phase(&words[..4]), phase(&words[4..])) else { return false };
            if self.answers.len() >= MOST {
                self.answers.pop_front();
            }
            self.answers.push_back(Times { answer: answer.clone(), prompt, output, links: vec![] });
        } else if let Some([first, end, n, middle, slow, m, mid, slowest]) = numbers(line, "link_times,") {
            let Some(t) = self.answers.back_mut().filter(|t| t.links.len() < LINKS) else { return false };
            let prompt = Batches { number: n, middle_us: middle, slow_us: slow };
            t.links.push(Link { first, end, prompt, output: Batches { number: m, middle_us: mid, slow_us: slowest } });
        } else {
            return false;
        }
        true
    }

    pub fn is_empty(&self) -> bool {
        self.answers.is_empty()
    }
}

fn ms(us: u64) -> f64 {
    us as f64 / 1000.
}

impl std::fmt::Display for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let shown = self.answers.len().min(SHOWN);
        writeln!(f, "Times of the newest {shown} of {} answers, in ms. Only this site has them.", self.answers.len())?;
        for t in self.answers.iter().skip(self.answers.len() - shown) {
            let a = &t.answer;
            let parts = [
                ("prompt", a.prompt.saturating_sub(a.reused), a.prompt_ms, &t.prompt),
                ("output", a.output, a.output_ms, &t.output),
            ];
            for (i, (name, tokens, all, p)) in parts.into_iter().enumerate() {
                write!(f, "    {name}, {tokens} tokens: {all}, own cards {:.0}, conversion {:.1}", ms(p.card_us), ms(p.convert_us))?;
                if let (Some(ran), Some(waited)) = (p.ran_us, p.waited_us) {
                    write!(f, ", processor {:.0} and {:.0} waiting for it", ms(ran), ms(waited))?;
                }
                for l in &t.links {
                    let b = [&l.prompt, &l.output][i];
                    write!(f, "; blocks {} to {}: {} batches away for {:.1}, slowest tenth from {:.1}", l.first,
                        l.end.saturating_sub(1), b.number, ms(b.middle_us), ms(b.slow_us))?;
                }
                writeln!(f)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::{self, Own};

    fn own() -> Own {
        report::own("Card", report::Tested::UNKNOWN, 32768, vec![])
    }

    #[test]
    fn times_follow_their_answer_and_stay_out_of_the_report() {
        let mut o = own();
        // Without an answer there is nothing to add them to.
        o.line("answer_times,1,2,3,4,5,6,7,8");
        assert!(o.times.is_empty());
        o.line("answer,4000,1000,20,5100,900,stop");
        o.line("draft,9,27,11");
        let before = serde_json::to_string(&o).unwrap();
        o.line("answer_times,1200000,90000,1400000,10000,300000,2000,310000,500");
        o.line("link_times,18,38,12,46000,61000,20,44500,49900");
        // From a system that doesn't count the processor's time.
        o.line("answer,7,0,1,10,0,length");
        o.line("answer_times,5,6,,,7,8,,");
        for bad in ["answer_times,1,2,3", "answer_times,x,2,3,4,5,6,7,8", "link_times,1,2", "link_times,-1,2,3,4,5,6,7,8"] {
            o.line(bad);
        }
        let all = &o.times.answers;
        assert_eq!((all.len(), all[0].links.len(), all[1].links.len()), (2, 1, 0));
        assert_eq!((all[0].answer.draft, all[1].prompt.ran_us), (Some([9, 27, 11]), None));
        let text = o.times.to_string();
        let want = "output, 20 tokens: 900, own cards 300, conversion 2.0, processor 310 and 0 waiting for it; \
            blocks 18 to 37: 20 batches away for 44.5, slowest tenth from 49.9";
        assert!(text.contains(want), "{text}");
        let saved = serde_json::to_string(&o.times).unwrap();
        assert_eq!(serde_json::from_str::<Session>(&saved).unwrap(), o.times);
        // What other sites and older programs get has no new field.
        let mut o = Own { times: Session::default(), ..o };
        o.answers.truncate(1);
        o.totals = serde_json::from_str::<Own>(&before).unwrap().totals;
        assert_eq!(serde_json::to_string(&o).unwrap(), before);
    }

    #[test]
    fn a_long_session_keeps_the_newest_times() {
        let mut o = own();
        for i in 0..MOST + 5 {
            o.line(&format!("answer,{i},0,1,1,1,stop"));
            o.line("answer_times,1,2,3,4,5,6,7,8");
            (0..2 * LINKS).for_each(|_| o.line("link_times,1,2,3,4,5,6,7,8"));
        }
        let all = &o.times.answers;
        assert_eq!((all.len(), all[0].answer.prompt, all[0].links.len()), (MOST, 5, LINKS));
    }
}
