use infer_core::*;
use infer_testkit::{Fault, Simulator};

fn limits(wait: usize) -> Limits {
    Limits {
        pages: 64,
        active: 8,
        page_size: 4,
        prefix_pages: 32,
        prefix_wait_steps: wait,
        chunk: 4,
        work_tokens: 32,
        ..Limits::default()
    }
}
fn request(id: Id, len: usize) -> Request {
    let mut prompt = vec![11; len];
    prompt[len - 1] = id as u32;
    Request {
        id,
        prompt,
        max_new_tokens: 3,
        eos: None,
        deadline: None,
    }
}
fn run(e: &mut Engine<Simulator>, start: Tick, n: usize) -> Vec<Sequence> {
    let mut result = Vec::new();
    for t in start..start + 1000 {
        e.step(t);
        if !e.inflight()
            && (0..n as Id)
                .all(|id| matches!(e.sequence(id).unwrap().state, RequestState::Terminal(_)))
        {
            for id in 0..n as Id {
                result.push(e.take_terminal(id).unwrap())
            }
            e.clear_prefix();
            assert_eq!(e.kv().leases(), 0);
            assert_eq!(e.kv().free(), e.limits().pages);
            return result;
        }
    }
    panic!("did not drain")
}

#[test]
fn eight_cold_readers_compute_shared_pages_once() {
    let mut base = Engine::with_limits(Simulator::default(), limits(0));
    let mut shared = Engine::with_limits(Simulator::default(), limits(8));
    for id in 0..8 {
        base.enqueue(request(id, 17), 0).unwrap();
        shared.enqueue(request(id, 17), 0).unwrap();
    }
    let expected = run(&mut base, 0, 8);
    let actual = run(&mut shared, 0, 8);
    for (i, (a, b)) in expected.iter().zip(&actual).enumerate() {
        assert_eq!(a.state, RequestState::Terminal(FinishReason::Length));
        assert_eq!(a.state, b.state);
        assert_eq!(a.output, b.output);
        assert_eq!(a.progress.reused, 0);
        assert_eq!(b.prefix_waits, if i == 0 { 0 } else { 4 });
        assert_eq!(b.progress.reused, if i == 0 { 0 } else { 16 });
    }
    assert_eq!(base.metrics.work, 8 * 19);
    assert_eq!(shared.metrics.work, 16 + 3 * 8);
    assert_eq!(shared.metrics.prefix_waits, 7 * 4);
}

#[test]
fn waiting_is_bounded_and_leaves_an_uncached_tail() {
    for (limit, len, hit) in [(0, 17, 0), (1, 17, 4), (9, 16, 12), (9, 4, 0), (9, 5, 4)] {
        let mut e = Engine::with_limits(Simulator::default(), limits(limit));
        e.enqueue(request(0, len), 0).unwrap();
        e.enqueue(request(1, len), 0).unwrap();
        let r = run(&mut e, 0, 2);
        assert_eq!(r[1].progress.reused, hit);
        assert!(r[1].prefix_waits <= limit);
        assert_eq!(r[1].output.len(), 3);
    }
}

#[test]
fn a_matching_next_page_with_a_different_parent_never_waits() {
    let mut e = Engine::with_limits(Simulator::default(), limits(8));
    let mut right = request(1, 13);
    right.prompt[1] = 93;
    for r in [request(0, 13), right, request(2, 13)] {
        e.enqueue(r, 0).unwrap();
    }
    e.step(0);
    assert_eq!(e.sequence(1).unwrap().state, RequestState::Active);
    assert_eq!(e.sequence(2).unwrap().state, RequestState::Waiting);
    let mut later = request(3, 13);
    later.prompt[1] = 93;
    e.enqueue(later, 1).unwrap();
    let r = run(&mut e, 1, 4);
    assert_eq!(r[1].prefix_waits, 0);
    assert_eq!(r[2].progress.reused, 12);
    assert_eq!(r[3].progress.reused, 12);
    assert_ne!(r[2].output, r[3].output);
}

#[test]
fn cancelled_writer_does_not_publish_uncommitted_pages() {
    let mut sim = Simulator::default();
    sim.latency = 3;
    let mut e = Engine::with_limits(sim, limits(4));
    e.enqueue(request(0, 13), 0).unwrap();
    e.enqueue(request(1, 13), 0).unwrap();
    e.step(0);
    e.cancel(0, 1);
    assert!(e.take_terminal(0).is_none());
    e.step(2);
    assert_eq!(e.sequence(1).unwrap().state, RequestState::Waiting);
    assert_eq!(e.cached_tokens(&[11; 13]), 0);
    let out = run(&mut e, 3, 2);
    assert_eq!(out[1].progress.reused, 0);
    assert_eq!(out[1].state, RequestState::Terminal(FinishReason::Length));
}

#[test]
fn failed_writers_do_not_poison_followers_or_drop_unrelated_work() {
    for fault in [Fault::Reject, Fault::PartialWrite, Fault::BadShape] {
        let mut sim = Simulator::default();
        sim.faults.insert(1, fault);
        let mut e = Engine::with_limits(sim, limits(2));
        for id in 0..3 {
            e.enqueue(request(id, 13), 0).unwrap();
        }
        let r = run(&mut e, 0, 3);
        assert_ne!(r[0].state, RequestState::Terminal(FinishReason::Length));
        assert_eq!(r[1].progress.reused, 0);
        for s in &r[1..] {
            assert_eq!(s.state, RequestState::Terminal(FinishReason::Length));
        }
    }
}

#[test]
fn a_reader_can_expire_while_an_unrelated_prefix_is_admitted() {
    let mut e = Engine::with_limits(Simulator::default(), limits(8));
    e.enqueue(request(0, 17), 0).unwrap();
    let mut waiting = request(1, 17);
    waiting.deadline = Some(1);
    e.enqueue(waiting, 0).unwrap();
    let mut other = request(2, 17);
    other.prompt[2] = 71;
    e.enqueue(other, 0).unwrap();
    e.step(0);
    assert_eq!(e.sequence(2).unwrap().state, RequestState::Active);
    let r = run(&mut e, 1, 3);
    assert_eq!(r[1].state, RequestState::Terminal(FinishReason::Timeout));
    assert_eq!(r[1].progress.computed, 0);
    assert_eq!(r[2].progress.reused, 0);
}

#[test]
fn page_boundaries_and_evictions_preserve_output_and_drain() {
    for size in 1..=5 {
        for chunk in [1, 3, 5, 16] {
            for cap in [0, 1, 3, 8, 12] {
                let l = Limits {
                    page_size: size,
                    chunk,
                    prefix_pages: cap,
                    pages: 7usize.max(28usize.div_ceil(size) * 2),
                    work_tokens: 7,
                    ..limits(12)
                };
                let mut e = Engine::with_limits(Simulator::default(), l.clone());
                let mut b = Engine::with_limits(
                    Simulator::default(),
                    Limits {
                        prefix_pages: 0,
                        ..l
                    },
                );
                for id in 0..12 {
                    let mut r = request(id, 11 + id as usize % 5);
                    r.prompt[4] = (id % 3) as u32;
                    b.enqueue(r.clone(), 0).unwrap();
                    e.enqueue(r, 0).unwrap();
                }
                for (x, y) in run(&mut e, 0, 12).iter().zip(run(&mut b, 0, 12)) {
                    assert_eq!(x.state, RequestState::Terminal(FinishReason::Length));
                    assert_eq!(x.output, y.output);
                    assert!(x.prefix_waits <= 12);
                    if cap == 0 {
                        assert_eq!(x.prefix_waits, 0);
                    }
                }
            }
        }
    }
}

#[test]
fn same_tokens_under_a_different_cached_parent_do_not_defer() {
    let mut e = Engine::with_limits(Simulator::default(), limits(4));
    let mut seed = request(20, 5);
    seed.prompt[0] = 17;
    seed.max_new_tokens = 1;
    e.enqueue(seed, 0).unwrap();
    e.step(0);
    e.step(1);
    e.step(2);
    e.take_terminal(20).unwrap();
    e.enqueue(request(0, 17), 3).unwrap();
    e.step(3);
    let mut other = request(1, 17);
    other.prompt[0] = 17;
    e.enqueue(other, 4).unwrap();
    e.step(4);
    assert_eq!(e.sequence(1).unwrap().state, RequestState::Active);
    assert_eq!(e.sequence(1).unwrap().prefix_waits, 0);
    assert_eq!(e.sequence(1).unwrap().progress.reused, 4);
    run(&mut e, 5, 2);
}

#[test]
fn a_waiting_reader_keeps_the_next_admission_slot() {
    let mut e = Engine::with_limits(
        Simulator::default(),
        Limits {
            active: 2,
            ..limits(1)
        },
    );
    e.enqueue(request(0, 17), 0).unwrap();
    e.enqueue(request(1, 17), 0).unwrap();
    let mut other = request(2, 13);
    other.prompt[0] = 91;
    e.enqueue(other, 0).unwrap();
    e.step(0);
    assert_eq!(e.sequence(2).unwrap().state, RequestState::Waiting);
    e.step(1);
    assert_eq!(e.sequence(1).unwrap().state, RequestState::Active);
    assert_eq!(e.sequence(2).unwrap().state, RequestState::Waiting);
    let r = run(&mut e, 2, 3);
    assert_eq!(r[1].prefix_waits, 1);
}

#[test]
fn admission_uses_aggregate_duplicate_tokens_not_global_queue_length() {
    for (matching, len, floor, expected) in [
        (2, 5, 8, false),
        (2, 9, 8, true),
        (3, 5, 8, true),
        (3, 5, 9, false),
        (5, 5, 16, true),
        (5, 5, 17, false),
        (5, 5, usize::MAX, false),
    ] {
        let l = Limits {
            prefix_min_saved: floor,
            chunk: 16,
            work_tokens: 128,
            ..limits(4)
        };
        let mut e = Engine::with_limits(Simulator::default(), l);
        for id in 0..8 {
            let mut req = request(id, len);
            if id >= matching {
                req.prompt[0] = 100 + id as u32;
            }
            e.enqueue(req, 0).unwrap();
        }
        let out = run(&mut e, 0, 8);
        for (i, s) in out.iter().enumerate() {
            let hit = expected && i > 0 && i < matching as usize;
            assert_eq!(
                s.progress.reused,
                if hit { len - 1 } else { 0 },
                "group {matching} floor {floor} #{i}"
            );
            assert_eq!(s.prefix_waits, usize::from(hit));
        }
    }
}

#[test]
fn savings_ignore_resident_tokens_and_preserve_independent_families() {
    let l = Limits {
        prefix_min_saved: 8,
        chunk: 16,
        work_tokens: 128,
        ..limits(3)
    };
    let mut e = Engine::with_limits(Simulator::default(), l);
    e.enqueue(request(9, 9), 0).unwrap();
    for t in 0..8 {
        e.step(t);
    }
    assert_eq!(e.take_terminal(9).unwrap().progress.generated, 3);
    for id in 0..6 {
        let mut r = request(id, 13);
        if id >= 2 {
            r.prompt[0] = 42;
            r.prompt[4] = (id % 2) as u32;
        }
        e.enqueue(r, 8).unwrap();
    }
    let result = run(&mut e, 8, 6);
    // First two only save one *new* page, so should not wait. Four
    // remaining requests share a new page, then branch into pairs.
    assert_eq!(result[1].progress.reused, 8);
    assert_eq!(result[1].prefix_waits, 0);
    assert_eq!(result[2].prefix_waits, 0);
    assert_eq!(result[3].progress.reused, 4);
    assert_eq!(result[4].progress.reused, 12);
    assert_eq!(result[5].progress.reused, 12);
}

#[test]
fn aggregate_credit_cannot_override_page_boundaries_or_wait_deadlines() {
    for (min, chunk, steps) in [(8, 7, 4), (8, 8, 1), (12, 12, 2), (1, 4, 3)] {
        let l = Limits {
            prefix_min_saved: min,
            chunk,
            ..limits(steps)
        };
        let mut e = Engine::with_limits(Simulator::default(), l);
        let mut reference = Engine::with_limits(Simulator::default(), limits(0));
        for id in 0..2 {
            e.enqueue(request(id, 25), 0).unwrap();
            reference.enqueue(request(id, 25), 0).unwrap();
        }
        let results = run(&mut e, 0, 2);
        let control = run(&mut reference, 0, 2);
        assert_eq!(results[1].prefix_waits, if chunk < min { 0 } else { steps });
        assert_eq!(results[1].output, control[1].output);
    }
}
