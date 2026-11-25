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
#[test]
fn lost_ack_pins_archive_and_records_event_loss() {
    let mut s = Simulator::default();
    s.faults.insert(1, infer_testkit::Fault::LostAck);
    let mut e = Engine::with_limits(
        s,
        Limits {
            events: 1,
            records: 1,
            ..Limits::default()
        },
    );
    e.enqueue(req(1, 1), 0).unwrap();
    e.step(0);
    e.close(1);
    e.step(10);
    assert!(e.inflight());
    assert!(e.take_terminal(1).is_none());
    assert!(e.kv().leases() > 0);
    assert_eq!(e.metrics.events_dropped, 2);
    assert_eq!(e.metrics.finished, 1);
}
#[test]
fn failed_partial_page_never_hits_cache() {
    let mut s = Simulator::default();
    s.faults.insert(1, infer_testkit::Fault::PartialWrite);
    let mut e = Engine::with_limits(
        s,
        Limits {
            page_size: 1,
            prefix_pages: 4,
            ..Limits::default()
        },
    );
    for id in 1..=2 {
        e.enqueue(req(id, 1), id * 3).unwrap();
        e.step(id * 3);
        e.step(id * 3 + 1)
    }
    assert_eq!(
        e.sequence(1).unwrap().state,
        RequestState::Terminal(FinishReason::Failed("injected partial KV write".into()))
    );
    assert_eq!(e.sequence(2).unwrap().progress.reused, 0);
}
#[test]
fn replay_matches_independent_token_history_with_shared_pages_and_slow_consumer() {
    let mut engine = Engine::with_limits(
        Simulator::default(),
        Limits {
            page_size: 2,
            chunk: 3,
            work_tokens: 4,
            prefix_pages: 12,
            output: 1,
            ..Limits::default()
        },
    );
    for tick in 0..100 {
        if tick % 3 == 0 && tick < 18 {
            let id = tick / 3;
            let mut r = req(id, 4);
            r.prompt = vec![1, 2, 3, 4, id as Token, 7];
            engine.enqueue(r, tick).unwrap()
        }
        engine.step(tick);
        for id in 0..6 {
            if tick % 5 == id % 5 {
                engine.drain_output(id);
            }
        }
    }
    let events = engine.drain_events();
    for id in 0..6 {
        let mut history = vec![1, 2, 3, 4, id as Token, 7];
        for _ in 0..4 {
            let token = history.iter().fold(0u32, |sum, &t| {
                sum.rotate_left(5).wrapping_add(t).wrapping_mul(17)
            });
            history.push(token)
        }
        let published: Vec<_> = events
            .iter()
            .filter_map(|v| match v.kind {
                EventKind::Output(t) if v.id == id => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(published, history[6..]);
    }
    engine.clear_prefix();
    assert_eq!(engine.kv().free(), engine.kv().capacity());
}
#[test]
fn invalid_completion_and_zero_length() {
    let mut sim = Simulator::default();
    sim.faults.insert(1, infer_testkit::Fault::BadShape);
    let mut e = Engine::new(sim);
    e.enqueue(req(1, 0), 0).unwrap();
    assert_eq!(e.take_terminal(1).unwrap().progress.scheduled, 0);
    e.enqueue(req(1, 1), 1).unwrap();
    e.step(1);
    e.step(2);
    assert!(matches!(
        e.take_terminal(1).unwrap().state,
        RequestState::Terminal(FinishReason::Protocol(_))
    ));
}
#[test]
fn hybrid_cancel_waits_for_entire_job() {
    use infer_hybrid::{Config, Mode};
    let backend = infer_testkit::HybridSimulator::new(
        Simulator::default(),
        Config {
            mode: Mode::Hybrid,
            ..Config::default()
        },
        1 << 18,
    )
    .unwrap();
    let mut e = Engine::new(backend);
    e.enqueue(req(1, 1), 0).unwrap();
    e.step(0);
    e.cancel(1, 1);
    for t in 1..5 {
        e.step(t);
        assert!(e.take_terminal(1).is_none());
        assert!(e.kv().leases() > 0);
    }
    for t in 5..30 {
        e.step(t)
    }
    assert_eq!(e.take_terminal(1).unwrap().progress.output, 0);
    assert_eq!(e.kv().free(), e.kv().capacity());
}
#[test]
fn backend_contract_observes_inflight_limit_and_private_writes() {
    let mut backend = Simulator::default();
    let mut plan = BatchPlan {
        job: 1,
        page_size: 2,
        items: vec![BatchItem {
            id: 1,
            phase: Phase::Prefill,
            start: 0,
            tokens: vec![42],
            sample: true,
            generated: 0,
            pages: vec![PageHandle {
                slot: 0,
                generation: 1,
            }],
        }],
    };
    assert!(matches!(backend.submit(&plan, 0), SubmitOutcome::Accepted));
    plan.job = 2;
    assert!(matches!(
        backend.submit(&plan, 0),
        SubmitOutcome::Rejected(_)
    ));
    assert!(backend.poll(1)[0].result.is_ok());
    assert!(matches!(backend.submit(&plan, 1), SubmitOutcome::Accepted));
    assert_eq!(
        backend.poll(2)[0].result.as_ref().unwrap_err(),
        "KV overwrite"
    );
    plan.items[0].pages[0].generation += 1;
    plan.items[0].start = 1;
    plan.job = 3;
    backend.submit(&plan, 2);
    assert_eq!(
        backend.poll(3)[0].result.as_ref().unwrap_err(),
        "unwritten KV read"
    );
}
