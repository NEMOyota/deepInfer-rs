//! Linux integration checks target only child PIDs owned by this test.
use super::*;
use infer_core::{Engine, FinishReason, Limits, Request, RequestState};
use std::time::Duration;

fn group(timeout: Duration) -> GroupBackend {
    GroupBackend::load(GroupConfig {
        worker: std::env::var_os("INFER_WORKER")
            .expect("build infer-worker and set INFER_WORKER")
            .into(),
        checkpoint: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny3"),
        devices: vec![0, 1],
        pages: 8,
        page_size: 4,
        kernels: Kernels::Rotary,
        graphs: vec![1, 2],
        collect_logits: false,
        timeout,
    })
    .unwrap()
}

fn engine(backend: GroupBackend) -> Engine<GroupBackend> {
    Engine::with_limits(
        backend,
        Limits {
            pages: 8,
            page_size: 4,
            chunk: 16,
            work_tokens: 32,
            active: 2,
            ..Limits::default()
        },
    )
}

fn request(id: u64) -> Request {
    Request {
        id,
        prompt: vec![1, 5, 7, 2, 6, 9, 3, 14],
        max_new_tokens: 8,
        eos: None,
        deadline: None,
    }
}

fn drain(e: &mut Engine<GroupBackend>, base: u64) {
    let start = Instant::now();
    while e.inflight() {
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "failed to fence group"
        );
        e.step(base + 10 + start.elapsed().as_micros() as u64);
        std::thread::yield_now();
    }
    assert_eq!(e.kv().leases(), 0);
    assert_eq!(e.kv().free(), e.kv().capacity());
}

#[test]
#[ignore = "real TP2 cancellation with one shared KV head"]
fn cancellation_waits_for_both_ranks_then_recycles_pages() {
    let mut e = engine(group(Duration::from_secs(10)));
    e.enqueue(request(1), 0).unwrap();
    e.enqueue(request(2), 0).unwrap();
    e.step(0);
    assert!(e.inflight() && e.kv().leases() > 0);
    e.cancel(1, 1);
    assert!(e.take_terminal(1).is_none());
    assert!(e.kv().leases() > 0);
    drain(&mut e, 0);
    let c = e.take_terminal(1).unwrap();
    assert_eq!(c.state, RequestState::Terminal(FinishReason::Cancelled));
    assert!(c.output.is_empty());
    let expected = e.take_terminal(2).unwrap().output;
    assert_eq!(expected.len(), 8);
    assert!(e.backend().replay_stats().launches > 0);
    // All 8 slots are required again. Reuse the external ID as well.
    e.enqueue(request(1), 2_000_000).unwrap();
    e.enqueue(request(3), 2_000_000).unwrap();
    e.step(2_000_000);
    drain(&mut e, 2_000_000);
    assert_eq!(e.take_terminal(1).unwrap().output, expected);
    assert_eq!(e.take_terminal(3).unwrap().output, expected);
}

fn rank_loss(timeout: bool) {
    let mut e = engine(group(Duration::from_millis(if timeout {
        500
    } else {
        5000
    })));
    let children = e.backend().worker_ids();
    let peer = children[1] as libc::pid_t;
    // SAFETY: this live child has not been waited on and cannot have a recycled PID.
    assert_eq!(unsafe { libc::kill(peer, libc::SIGSTOP) }, 0);
    e.enqueue(request(7), 0).unwrap();
    e.step(0);
    assert!(e.inflight() && e.kv().leases() > 0);
    let started = Instant::now();
    if !timeout {
        // SAFETY: same child. Prevent any acknowledgement on the non-output rank.
        assert_eq!(unsafe { libc::kill(peer, libc::SIGKILL) }, 0);
    }
    drain(&mut e, 0);
    let reason = e.backend().failure().unwrap();
    eprintln!(
        "rank failure {reason:?}, fence duration {:?}",
        started.elapsed()
    );
    if timeout {
        assert!(reason.contains("timeout"));
    } else {
        assert!(reason.contains("rank 1"));
    }
    assert!(matches!(
        e.take_terminal(7).unwrap().state,
        RequestState::Terminal(FinishReason::Failed(_))
    ));
    assert!(
        children
            .into_iter()
            .all(|pid| !Path::new(&format!("/proc/{pid}")).exists())
    );
    // A fresh job must never touch a surviving subset of the TP group.
    e.enqueue(request(8), 1_000_000).unwrap();
    e.step(1_000_000);
    assert!(matches!(
        e.take_terminal(8).unwrap().state,
        RequestState::Terminal(FinishReason::Rejected(_))
    ));
    assert_eq!(e.kv().free(), e.kv().capacity());
}

#[test]
#[ignore = "real TP2 non-output worker exit"]
fn fence_group_on_non_output_worker_loss() {
    rank_loss(false)
}

#[test]
#[ignore = "real TP2 stalled worker"]
fn fence_group_on_deadline() {
    rank_loss(true)
}
