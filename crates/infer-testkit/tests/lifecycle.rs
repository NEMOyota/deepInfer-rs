use infer_core::*;
use infer_testkit::Simulator;
pub fn req(id: Id, n: usize) -> Request {
    Request {
        id,
        prompt: vec![2, 3],
        max_new_tokens: n,
        eos: None,
        deadline: None,
    }
}
#[test]
fn cancelled_job_keeps_pages_until_ack() {
    let mut sim = Simulator::default();
    sim.latency = 4;
    let mut e = Engine::new(sim);
    e.enqueue(req(1, 2), 0).unwrap();
    e.step(0);
    e.cancel(1, 1);
    assert_eq!(e.kv().leases(), 1);
    e.close(2);
    e.step(3);
    assert!(e.inflight());
    e.step(4);
    assert_eq!(e.kv().capacity(), e.kv().free());
    assert!(e.drain_output(1).is_empty());
}
#[test]
fn fifo_admission_and_bounded_work() {
    let mut e = Engine::with_limits(
        Simulator::default(),
        Limits {
            pages: 2,
            page_size: 4,
            work_tokens: 2,
            ..Limits::default()
        },
    );
    for id in 1..=3 {
        e.enqueue(req(id, 2), 0).unwrap()
    }
    assert!(e.enqueue(req(4, 10), 0).is_err());
    e.step(0);
    assert_eq!(e.sequence(3).unwrap().state, RequestState::Waiting);
    for t in 1..12 {
        e.step(t);
        let work: usize = e
            .drain_events()
            .iter()
            .filter_map(|v| match v.kind {
                EventKind::Submitted(_, n) if v.tick == t => Some(n),
                _ => None,
            })
            .sum();
        assert!(work <= 2)
    }
    assert_eq!(e.sequence(3).unwrap().progress.generated, 2);
}
#[test]
fn old_request_rotates_and_separate_phases_finish() {
    let mut sim = Simulator::default();
    sim.separate_phases = true;
    let mut e = Engine::with_limits(
        sim,
        Limits {
            work_tokens: 1,
            chunk: 1,
            ..Limits::default()
        },
    );
    let mut long = req(1, 2);
    long.prompt = vec![1; 10];
    e.enqueue(long, 0).unwrap();
    e.step(0);
    e.enqueue(req(2, 2), 1).unwrap();
    for t in 1..8 {
        e.step(t)
    }
    assert_eq!(e.sequence(2).unwrap().progress.generated, 2);
    for t in 8..20 {
        e.step(t)
    }
    assert_eq!(e.sequence(1).unwrap().progress.computed, 11);
}
#[test]
fn exact_hit_recomputes_last_page_and_reclaims() {
    let mut e = Engine::with_limits(
        Simulator::default(),
        Limits {
            page_size: 2,
            prefix_pages: 4,
            chunk: 1,
            ..Limits::default()
        },
    );
    for id in 1..=2 {
        let mut r = req(id, 2);
        r.prompt = vec![5, 6, 7, 8];
        e.enqueue(r, id * 10).unwrap();
        for t in id * 10..id * 10 + 8 {
            e.step(t)
        }
    }
    assert_eq!(e.sequence(2).unwrap().progress.reused, 2);
    assert_eq!(e.drain_output(1), e.drain_output(2));
    e.clear_prefix();
    assert_eq!(e.kv().free(), e.kv().capacity());
}
#[test]
fn cost_target_shrinks_chunks_with_context_and_keeps_progress() {
    let mut e = Engine::with_limits(
        Simulator::default(),
        Limits {
            cost: Some(CostModel {
                profile: "cpu/sim/tokens/paged/v1".into(),
                launch: 0,
                token: 0,
                attention: 1,
                target: 6,
            }),
            ..Limits::default()
        },
    );
    let mut r = req(1, 1);
    r.prompt = vec![1; 9];
    e.enqueue(r, 0).unwrap();
    for t in 0..12 {
        e.step(t)
    }
    let events = e.drain_events();
    let n: Vec<_> = events
        .iter()
        .filter_map(|v| {
            if let EventKind::Submitted(_, n) = v.kind {
                Some(n)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(n[0], 3);
    assert_eq!(*n.last().unwrap(), 1);
    assert!(events.iter().any(|v| matches!(
        v.kind,
        EventKind::Timing {
            over_target: true,
            ..
        }
    )));
}
