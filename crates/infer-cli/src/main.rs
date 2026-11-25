use infer_core::*;
use infer_testkit::Simulator;
fn main() {
    let mut e = Engine::new(Simulator::default());
    e.enqueue(
        Request {
            id: 1,
            prompt: vec![2, 3],
            max_new_tokens: 3,
            eos: None,
            deadline: None,
        },
        0,
    )
    .unwrap();
    for t in 0..10 {
        e.step(t)
    }
    for ev in e.drain_events() {
        println!("{ev:?}")
    }
}
