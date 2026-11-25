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
