use candle_core::Device;
use infer_candle::{Attention, CandleBackend};
use infer_core::*;
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct Case {
    prompt: Vec<Token>,
    steps: Vec<Step>,
}
#[derive(Deserialize)]
struct Step {
    token: Token,
}
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}
#[test]
fn single_prefill_eos_and_cancelled_slot_reuse() {
    let dir = fixture();
    let cases: Vec<Case> =
        serde_json::from_slice(&std::fs::read(dir.join("oracle.json")).unwrap()).unwrap();
    let backend = CandleBackend::load(&dir, Device::Cpu, Attention::Candle, 4, 2).unwrap();
    let mut engine = Engine::with_limits(
        backend,
        Limits {
            pages: 4,
            page_size: 2,
            ..Limits::default()
        },
    );
    for (id, case) in cases.iter().enumerate() {
        engine
            .enqueue(
                Request {
                    id: id as u64,
                    prompt: case.prompt.clone(),
                    max_new_tokens: 1,
                    eos: Some(case.steps[0].token),
                    deadline: None,
                },
                id as u64,
            )
            .unwrap();
        engine.step(id as u64);
        if id == 0 {
            engine.cancel(0, 0);
            assert!(engine.take_terminal(0).is_none())
        }
    }
    engine.step(2);
    let a = engine.take_terminal(0).unwrap();
    let b = engine.take_terminal(1).unwrap();
    assert_eq!(a.state, RequestState::Terminal(FinishReason::Cancelled));
    assert!(a.output.is_empty());
    assert_eq!(b.state, RequestState::Terminal(FinishReason::Eos));
    assert_eq!(b.progress.generated, 1);
    assert!(b.output.is_empty());
    assert_eq!(engine.kv().free(), 4);
}
