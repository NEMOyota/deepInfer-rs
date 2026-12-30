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
    indices: Vec<usize>,
    logits: Vec<f32>,
}
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny")
}
fn check(dir: PathBuf, device: Device, attention: Attention, tolerance: f32) {
    let oracle = if dir.join("oracle.json").is_file() {
        dir.join("oracle.json")
    } else {
        PathBuf::from(
            std::env::var_os("QWEN_ORACLE").expect("set QWEN_ORACLE for read-only checkpoints"),
        )
    };
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
    let backend = CandleBackend::load(&dir, device, attention, 16, 2).unwrap();
    let mut e = Engine::with_limits(
        backend,
        Limits {
            pages: 16,
            page_size: 2,
            chunk: 2,
            work_tokens: 4,
            prefix_pages: 8,
            ..Limits::default()
        },
    );
    // Second request enters while the first is active, third reuses the first one's completed prefix pages.
    let mut generated = [0; 3];
    let mut reused = 0;
    let mut worst = 0.0_f32;
    for tick in 0..32 {
        for (id, at) in [0, 2, 15].into_iter().enumerate() {
            if tick == at {
                e.enqueue(
                    Request {
                        id: id as Id,
                        prompt: cases[id % 2].prompt.clone(),
                        max_new_tokens: 3,
                        eos: None,
                        deadline: None,
                    },
                    tick,
                )
                .unwrap()
            }
        }
        e.step(tick);
        let events = e.drain_events();
        let submitted: Vec<_> = events
            .iter()
            .filter_map(|e| match e.kind {
                EventKind::Submitted(_, _) => Some(e.id as usize),
                _ => None,
            })
            .collect();
        let sampling: Vec<_> = submitted
            .into_iter()
            .filter(|id| {
                let s = e.sequence(*id as Id).unwrap();
                s.progress.scheduled + s.progress.reused >= s.request.prompt.len()
            })
            .collect();
        if !sampling.is_empty() {
            let rows = e.backend().last_logits().unwrap().to_vec2::<f32>().unwrap();
            assert_eq!(rows.len(), sampling.len());
            for (id, row) in sampling.into_iter().zip(rows) {
                let reference = &cases[id % 2].steps[generated[id]];
                assert!(row.iter().all(|v| v.is_finite()));
                let error = reference
                    .indices
                    .iter()
                    .zip(&reference.logits)
                    .map(|(i, r)| (row[*i] - r).abs())
                    .fold(0f32, f32::max);
                assert!(
                    error < tolerance,
                    "id {id}, step {}, max error {error}",
                    generated[id]
                );
                generated[id] += 1;
                worst = worst.max(error);
            }
        }
    }
    for id in 0..3 {
        let s = e.take_terminal(id).unwrap();
        assert_eq!(s.state, RequestState::Terminal(FinishReason::Length));
        assert_eq!(
            s.output.into_iter().collect::<Vec<_>>(),
            cases[id as usize % 2]
                .steps
                .iter()
                .map(|s| s.token)
                .collect::<Vec<_>>()
        );
        reused += s.progress.reused
    }
    eprintln!("Maximum checked absolute logit error {worst:.8}");
    assert_eq!(generated, [3, 3, 3]);
    assert!(reused >= 4);
    e.clear_prefix();
    assert_eq!(e.kv().capacity(), e.kv().free());
}
#[test]
fn sharded_qwen3_per_head_norm_and_distinct_q_width() {
    check(
        fixture().with_file_name("tiny3"),
        Device::Cpu,
        Attention::Candle,
        0.0001,
    )
}

#[test]
fn cpu_qwen_logits_and_prefix() {
    check(fixture(), Device::Cpu, Attention::Candle, 0.0001)
}
#[test]
#[ignore = "requires QWEN_DIR containing pinned weights and oracle.json"]
fn public_checkpoint() {
    check(
        std::env::var_os("QWEN_DIR").unwrap().into(),
        Device::Cpu,
        Attention::Candle,
        0.003,
    )
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an NVIDIA GPU"]
fn cuda_logits() {
    check(
        fixture(),
        Device::new_cuda(0).unwrap(),
        Attention::Candle,
        0.005,
    )
}
#[cfg(feature = "flashinfer")]
#[test]
#[ignore = "requires an SM80+ NVIDIA GPU and a supported checkpoint"]
fn flashinfer_logits() {
    check(
        std::env::var_os("QWEN_DIR").map_or_else(fixture, PathBuf::from),
        Device::new_cuda(0).unwrap(),
        Attention::FlashInfer,
        0.08,
    )
}

#[test]
fn single_prefill_eos_and_cancelled_slot_reuse() {
    let dir = fixture();
    let oracle = if dir.join("oracle.json").is_file() {
        dir.join("oracle.json")
    } else {
        PathBuf::from(
            std::env::var_os("QWEN_ORACLE").expect("set QWEN_ORACLE for read-only checkpoints"),
        )
    };
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(oracle).unwrap()).unwrap();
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

#[test]
fn invalid_slot_generation_is_rejected_before_writing() {
    let mut backend =
        CandleBackend::load(&fixture(), Device::Cpu, Attention::Candle, 2, 2).unwrap();
    let mut plan = BatchPlan {
        job: 1,
        page_size: 2,
        items: vec![BatchItem {
            id: 1,
            phase: Phase::Prefill,
            start: 0,
            tokens: vec![1, 7],
            sample: false,
            generated: 0,
            pages: vec![PageHandle {
                slot: 0,
                generation: 2,
            }],
        }],
    };
    assert!(matches!(backend.submit(&plan, 0), SubmitOutcome::Accepted));
    assert!(backend.poll(0)[0].result.is_ok());
    plan.job = 2;
    plan.items[0].pages[0].generation = 1;
    assert!(matches!(
        backend.submit(&plan, 1),
        SubmitOutcome::Rejected(_)
    ));
    plan.items[0].pages[0].generation = 3;
    assert!(matches!(backend.submit(&plan, 2), SubmitOutcome::Accepted));
    assert!(backend.poll(2)[0].result.is_ok());
}
