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
