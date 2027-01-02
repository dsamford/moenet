use super::*;
use crate::{
    report_rules::{HEAD, LINE, MOST, OPEN, SITE},
    state::tests::Folder,
};

const ID: &str = "0123456789abcdef0123456789abcdef";

fn range(first: u32, end: u32) -> Range {
    Range { first, end, network: Network::Wan, rtt_us: 42_000, there_kbit: 1, back_kbit: 2, links: 1, lost: 0, stream: None }
}

fn example() -> Own {
    own("Card", PASSED, 32768, vec![range(3, 17), range(17, 38)])
}

fn workers() -> Vec<String> {
    [5, 7].map(crypto::code_text).to_vec()
}

fn ended(first: u32, end: u32) -> Part {
    Part { reason: Reason::Done, links: 1, sent_bytes: 9, ..part((first, end), "Other card", PASSED) }
}

fn finished(book: &mut Book) -> Report {
    let (r, note, to) = book.finish().pop().unwrap();
    assert_eq!(to, [5, 7]);
    let Ok(Letter::Report { sha256, report }) = serde_json::from_value(note) else { panic!() };
    assert_eq!((digest(&r).unwrap(), &r), (sha256, &*report));
    r.check().unwrap();
    r
}

const PASSED: Tested = Tested { verdict: Verdict::Passed, kernels: Some(Kernels::Matrix) };
const LONG: Tested = Tested { verdict: Verdict::Unknown, kernels: Some(Kernels::Matrix) };

#[test]
fn the_largest_report_fits_into_a_note() {
    let size = |v: &dyn Fn() -> String| v().len();
    let text = "\\".repeat(128); // doubled in JSON
    let all = Some(MOST);
    let p = Part {
        first: u32::MAX - 1, end: u32::MAX, product: text.clone(), tested: LONG, kernels: Some(Kernels::Matrix), attention: Some(Attention::Precise), started_s: MOST, ended_s: MOST,
        reason: Reason::Running, links: MOST, sent_bytes: MOST, received_bytes: MOST, load_us: all, device_bytes: all,
        peak_bytes: all, frames: all, rows: all, gpu_us: all,
    };
    p.check().unwrap();
    let stream = Stream { frames: MOST, rows: MOST, taken_back: MOST, sent_bytes: MOST, received_bytes: MOST };
    let r = Range {
        first: u32::MAX - 1, end: u32::MAX, network: Network::Wan, rtt_us: MOST, there_kbit: MOST, back_kbit: MOST, links: MOST, lost: MOST,
        stream: Some(stream),
    };
    let a = Answer {
        prompt: MOST, reused: MOST, output: MOST, prompt_ms: MOST, output_ms: MOST, finish: Finish::ToolCalls,
        draft: Some([MOST; 3]), seq: None,
    };
    let site = Site::Part(p);
    let site_size = size(&|| json!(site).to_string()) + size(&|| json!(r).to_string()) + 2;
    assert!(site_size <= SITE, "{site_size}");
    for n in 1..=SITES {
        let totals = Totals {
            answers: MOST, failed: MOST, prompt: MOST, reused: MOST, output: MOST, prompt_ms: MOST, output_ms: MOST, rounds: MOST,
            guesses: MOST, accepted: MOST,
        };
        let coordinator = Own {
            product: text.clone(), tested: LONG, kernels: Some(Kernels::Matrix), attention: Some(Attention::Precise), context: u32::MAX, started_s: MOST, ended_s: MOST,
            reason: Reason::Running, totals, ranges: vec![r.clone(); n], answers: vec![a.clone(); lines(n)],
            moenet_session: Some(ID.into()), times: Default::default(),
        };
        let whole = Report { version: VERSION, session: ID.into(), coordinator, workers: vec![site.clone(); n] };
        whole.check().unwrap();
        let note = json!({"module": NAME, "body": Letter::Report { sha256: "a".repeat(64), report: Box::new(whole.clone()) }});
        assert!(note.to_string().len() <= crate::wire::MEMBER as usize, "{n}: {}", note.to_string().len());
        // So is the coordinator's own part, with its workers' codes.
        let ask = Ask::Update { session: ID.into(), workers: vec![ID.into(); n], own: Box::new(whole.coordinator.clone()) };
        assert!(json!({"command": "module", "token": "a".repeat(64), "module": NAME, "body": ask}).to_string().len() <= 64 << 10);
        let mut more = whole;
        more.coordinator.answers = vec![a.clone(); lines(n) + 1];
        assert!(more.check().is_err());
    }
    let answer = size(&|| json!(a).to_string()) + 1;
    assert!(answer <= LINE, "{answer}");
    // Upper bound even if the three token counts could each fill the context.
    let linked = Answer { prompt: 1 << 20, reused: 1 << 20, output: 1 << 20, seq: Some(u32::MAX), ..a };
    assert!(size(&|| json!(linked).to_string()) + 1 <= LINE);
    let mut empty = Report { version: VERSION, session: ID.into(), coordinator: own(&text, Tested::UNKNOWN, u32::MAX, vec![]), workers: vec![] };
    empty.coordinator.moenet_session = Some(ID.into());
    assert!(size(&|| json!(empty).to_string()) + 10 * 16 + 2 * 16 <= HEAD);
}

#[test]
fn engine_session_and_sequence_link_only_well_formed_answers() {
    let mut o = example();
    o.line("answer,16,0,2,30,100,stop");
    let old = serde_json::to_string(&o).unwrap();
    assert!(!old.contains("moenet_session") && !old.contains("seq"));
    assert_eq!(serde_json::from_str::<Own>(&old).unwrap(), o);
    o.line(&format!("answer,247914,0,256000,800,5700000,length,chatcmpl-1800000000-42,{ID}"));
    o.line("draft,200000,400000,56000");
    o.line(&format!("answer,990942,120,2048,9000,15000,stop,cmpl-1800000000-0,{ID}"));
    assert_eq!(o.moenet_session.as_deref(), Some(ID));
    assert_eq!(o.answers.iter().map(|a| a.seq).collect::<Vec<_>>(), [None, Some(42), Some(0)]);
    assert_eq!(o.answers[1].draft, Some([200000, 400000, 56000]));
    assert_eq!(o.totals.output, 258050);
    o.check().unwrap();
    let mut b = Book::default();
    b.update(ID.replace('0', "f"), &workers(), Own { reason: Reason::Done, ..o.clone() }).unwrap();
    for (id, first, end) in [(5, 3, 17), (7, 17, 38)] {
        b.part(id, &ID.replace('0', "f"), ended(first, end)).unwrap();
    }
    let r = finished(&mut b);
    assert_eq!(r.coordinator.moenet_session.as_deref(), Some(ID));
    assert_ne!(r.session, ID);
    assert_eq!(r.coordinator.answers[1].seq, Some(42));
    for nonce in [None, Some("../x".to_owned()), Some(ID.to_ascii_uppercase())] {
        assert!(Own { moenet_session: nonce, ..o.clone() }.check().is_err());
    }
    let mut bad = o.clone();
    bad.answers[2].seq = Some(42);
    assert!(bad.check().is_err());
    bad.answers[2].seq = Some(0);
    bad.answers[2].output = 1 << 20;
    assert!(bad.check().is_err());
}

#[test]
fn malformed_or_mixed_identifiers_do_not_escape_the_engine_log() {
    let mut o = example();
    for suffix in ["cmpl-12-42,/secret", "cmpl-12-0,abc", "cmpl-12-1,", "", "internal"] {
        o.line(&format!("answer,1,0,1,1,1,stop,{suffix}"));
    }
    for id in ["private-12-1", "cmpl-1-1/x", "cmpl-1-4294967296", "cmpl-1-+42", "chatcmpl-01-1", "cmpl-1-0-1"] {
        o.line(&format!("answer,1,0,1,1,1,stop,{id},{ID}"));
    }
    o.line(&format!("answer,1048576,0,1,1,1,length,cmpl-1-1,{ID}"));
    o.line(&format!("answer,1,0,1,1,1,stop,cmpl-1-1,{ID},extra"));
    assert!(o.moenet_session.is_none() && o.answers.iter().all(|a| a.seq.is_none()));
    o.line(&format!("answer_failed,chatcmpl-1-6,{ID},secret error"));
    assert_eq!(o.moenet_session.as_deref(), Some(ID));
    o.line(&format!("answer,1000000,0,48576,2,3,length,cmpl-1-4294967295,{ID}"));
    o.line(&format!("answer,1,0,1,1,1,stop,cmpl-1-5,{}", "a".repeat(32)));
    assert_eq!(o.answers[o.answers.len() - 2].seq, Some(u32::MAX));
    assert_eq!(o.answers.last().unwrap().seq, None);
    assert_eq!(o.totals.failed, 1);
    assert!(!json!(o).to_string().contains("secret"));
    o.check().unwrap();
}

#[test]
fn the_engines_lines_become_numbers() {
    let mut o = example();
    o.ranges.iter_mut().for_each(|r| r.links = 0);
    for l in [
        "serving,127.0.0.1:1", "answer,100,20,30,400,500,stop", "draft,10,30,25", "draft,1,1,1", "answer,1,0,1,1,1,length,later,fields",
        "answer_failed,some text", "remote_lost,17,38,text", "remote_back,17,38", "remote_lost,1,2,text",
        "remote_total,3,17,5,80,7,1000,2000", "remote_total,3,17,1,1,0,1,1", "answer,1,0,1,1,1,/home/me", "answer,-1,0,1,1,1,stop",
        "answer,9007199254740992,0,1,1,1,stop", "answer,1,2", "remote_total,3,17", "", "answer,",
    ] {
        o.line(l);
    }
    let t = &o.totals;
    assert_eq!([t.answers, t.failed, t.prompt, t.reused, t.output, t.rounds, t.guesses, t.accepted], [2, 1, 101, 20, 31, 10, 30, 25]);
    assert_eq!(o.answers.len(), 2);
    assert_eq!((o.answers[0].draft, o.answers[1].draft), (Some([10, 30, 25]), None));
    assert_eq!([o.ranges[0].links, o.ranges[1].links, o.ranges[0].lost, o.ranges[1].lost], [1, 2, 0, 1]);
    assert_eq!(o.ranges[0].stream, Some(Stream { frames: 6, rows: 81, taken_back: 7, sent_bytes: 1001, received_bytes: 2001 }));
    for i in 0..1000 {
        o.line(&format!("answer,{i},0,1,1,1,cancelled"));
    }
    assert_eq!((o.totals.answers, o.answers.len(), o.answers.last().unwrap().prompt), (1002, lines(2), 999));
    o.check().unwrap();

    let mut p = part((3, 17), "Card", PASSED);
    for l in [
        "admission_and_load_ns,5000", "prefill_window,rows,2048,depth,4,device_bytes,77", "segment_total,2,30,400,0",
        "segment_total,1,3,4,99", "segment_total,x", "other",
    ] {
        p.line(l);
    }
    assert_eq!([p.load_us, p.device_bytes, p.frames, p.rows, p.gpu_us, p.peak_bytes].map(Option::unwrap), [5, 77, 3, 33, 404, 99]);
}

#[test]
fn only_the_sessions_own_workers_have_a_part() {
    let mut b = Book::default();
    // Before the session is known, a part isn't kept.
    assert!(b.part(5, ID, ended(3, 17)).unwrap().is_none() && b.0.is_empty());
    b.update(ID.into(), &workers(), example()).unwrap();
    assert!(b.part(6, ID, ended(3, 17)).is_err());
    assert!(b.part(5, ID, ended(17, 38)).is_err());
    assert!(b.part(5, ID, Part { rows: Some(MOST + 1), ..ended(3, 17) }).is_err());
    assert!(b.part(5, ID, Part { product: "a\nb".into(), ..ended(3, 17) }).is_err());
    assert!(b.part(5, ID, Part { links: 2, ..ended(3, 17) }).unwrap().is_none());
    // An old one doesn't replace it.
    b.part(5, ID, ended(3, 17)).unwrap();
    b.part(7, ID, Part { reason: Reason::Running, ..ended(17, 38) }).unwrap();
    assert!(b.finish().is_empty());
    let mut end = example();
    end.reason = Reason::Stopped;
    b.update(ID.into(), &workers(), end).unwrap();
    // Late news of a running session don't open it again.
    b.update(ID.into(), &workers(), example()).unwrap();
    assert!(b.finish().is_empty()); // worker 7 still runs
    b.part(7, ID, ended(17, 38)).unwrap();
    let r = finished(&mut b);
    assert_eq!(r.coordinator.reason, Reason::Stopped);
    assert!(matches!(&r.workers[0], Site::Part(p) if p.links == 2));
    // Then nothing changes it, and who asks again gets it again.
    let again = b.part(5, ID, Part { links: 9, ..ended(3, 17) }).unwrap().unwrap();
    assert!(again.to_string().contains(&digest(&r).unwrap()));
    assert!(b.finish().is_empty());
}

#[test]
fn a_report_is_finished_without_the_others() {
    let past = |s| Instant::now().checked_sub(s + Duration::from_secs(1)).unwrap();
    // A worker stays away.
    let mut b = Book::default();
    b.update(ID.into(), &workers(), Own { reason: Reason::Failed, ..example() }).unwrap();
    b.part(5, ID, ended(3, 17)).unwrap();
    assert!(b.finish().is_empty());
    b.0[0].ended = Some(past(LATE));
    let r = finished(&mut b);
    assert!(matches!(r.workers[0], Site::Part(_)) && r.workers[1] == Site::NoAnswer);
    // The session's program disappears.
    let mut b = Book::default();
    b.update(ID.into(), &workers(), example()).unwrap();
    b.0[0].seen = past(GONE);
    assert_eq!(finished(&mut b).coordinator.reason, Reason::Gone);
}

#[test]
fn sessions_and_their_sizes_are_limited() {
    let mut b = Book::default();
    let id = |i: usize| crypto::code_text(i as u128);
    for i in 0..OPEN {
        b.update(id(i), &workers(), example()).unwrap();
    }
    assert!(b.update(id(OPEN), &workers(), example()).is_err());
    b.update(id(3), &workers(), Own { reason: Reason::Done, ..example() }).unwrap();
    b.0[3].ended = Some(Instant::now().checked_sub(LATE * 2).unwrap());
    finished(&mut b);
    b.update(id(OPEN), &workers(), example()).unwrap();
    assert!(b.0.len() == OPEN && b.0.iter().all(|o| o.session != id(3)));

    let same = [5, 5].map(crypto::code_text);
    for (w, own) in [(&same[..], example()), (&workers()[..1], example()), (&workers()[..], Own { ranges: vec![range(3, 17)], ..example() })] {
        assert!(Book::default().update(ID.into(), w, own).is_err());
    }
    assert!(Book::default().update("../../x".into(), &workers(), example()).is_err());
    assert!(serde_json::from_value::<Letter>(json!({"part": {"session": ID, "part": ended(3, 17), "path": "x"}})).is_err());
}

#[test]
fn a_worker_keeps_its_part_until_the_right_report_comes() {
    let f = Folder::new();
    let o = Outbox::new(f.0.clone());
    assert!(o.begin(Some("x/y"), (3, 17), "Card", PASSED).is_err());
    let first = o.begin(Some(ID), (3, 17), "Card", PASSED).unwrap();
    lock(&first.part).sent_bytes = 10;
    o.end(&first, Reason::Failed).unwrap();
    // The next connection goes on, also in a new process.
    let o = Outbox::new(f.0.clone());
    let second = o.begin(Some(ID), (3, 17), "Card", PASSED).unwrap();
    lock(&second.part).sent_bytes += 5;
    o.end(&second, Reason::Done).unwrap();
    let mine = lock(&second.part).clone();
    assert_eq!((mine.links, mine.sent_bytes, o.waiting().len()), (2, 15, 1));
    assert!(show(&f.0).unwrap().contains("Incomplete"));

    let good = Report { version: VERSION, session: ID.into(), coordinator: example(), workers: vec![Site::Part(mine.clone()), Site::NoAnswer] };
    let refused = |r: &Report, sha: Option<String>| o.accept(&sha.unwrap_or(digest(r).unwrap()), r).unwrap_err().to_string();
    assert_eq!(refused(&good, Some("0".repeat(64))), "damaged report");
    let mut bad = good.clone();
    bad.session = ID.replace('0', "1");
    assert!(refused(&bad, None).contains("unknown session"));
    bad.session = "../x".into();
    assert!(refused(&bad, None).contains("session number"));
    let changed = Site::Part(Part { sent_bytes: 16, ..mine });
    bad = Report { workers: vec![changed, Site::NoAnswer], ..good.clone() };
    assert!(refused(&bad, None).contains("changes this worker's part"));
    bad = Report { version: 2, ..good.clone() };
    assert!(refused(&bad, None).contains("invalid report"));

    let file = o.accept(&digest(&good).unwrap(), &good).unwrap().unwrap();
    // Parts sent again bring it again.
    assert!(o.accept(&digest(&good).unwrap(), &good).unwrap().is_none());
    assert!(o.waiting().is_empty());
    assert_eq!(digest(&state::load::<Report>(&file).unwrap()).unwrap(), digest(&good).unwrap());
    // A session with a report doesn't get a new part.
    assert!(o.end(&second, Reason::Failed).is_none() && o.waiting().is_empty());
    assert!(!show(&f.0).unwrap().contains("Incomplete"));
    // A fixed plan stays here, and old parts make room.
    for _ in 0..PARTS + 3 {
        let r = o.begin(None, (0, 0), "", Tested::UNKNOWN).unwrap();
        assert!(o.end(&r, Reason::Done).is_none());
    }
    assert!(o.waiting().is_empty());
    assert_eq!(files(&folder(&f.0).unwrap(), "part-").len(), PARTS);
}

#[test]
fn a_session_shows_which_kernels_were_tested() {
    let matrix = "native_policy,auto,gfx1201,matrix";
    for (tested, line, kernels, warning) in [
        (PASSED, matrix, Some(Kernels::Matrix), false),
        (PASSED, "native_policy,auto,gfx1201,direct", Some(Kernels::Direct), true),
        (PASSED, "native_policy,auto,gfx1201,other", None, true),
        (PASSED, "another line", None, true),
        (Tested { kernels: None, ..PASSED }, matrix, Some(Kernels::Matrix), true),
        (Tested::SKIPPED, matrix, Some(Kernels::Matrix), true),
        (Tested::UNKNOWN, matrix, Some(Kernels::Matrix), false),
    ] {
        let mut p = part((3, 4), "Card", tested);
        p.line(line);
        assert_eq!((p.kernels, p.to_string().contains("WARNING")), (kernels, warning), "{tested:?} {line}");
        let mut o = own("Card", tested, 4096, vec![]);
        o.line(line);
        assert_eq!(o.kernels, kernels);
    }
    assert_eq!(Kernels::named(&json!({"path": "direct"})), Some(Kernels::Direct));
    assert_eq!(Kernels::named(&json!({"path": "auto"})), None);
}

#[test]
fn several_cards_give_one_verdict() {
    let direct = Tested { kernels: Some(Kernels::Direct), ..PASSED };
    assert_eq!(PASSED.and(PASSED), PASSED);
    assert_eq!(PASSED.and(direct), Tested { kernels: None, ..PASSED });
    for (a, b) in [(PASSED, Tested::SKIPPED), (Tested::UNKNOWN, PASSED)] {
        assert_eq!(a.and(b).verdict, Verdict::Unknown);
    }
}
