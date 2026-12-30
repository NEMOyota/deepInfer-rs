//! Linux integration checks target only child PIDs owned by this test.
use super::*;
use infer_core::{Engine, FinishReason, Limits, Request, RequestState};
use std::time::Duration;

fn config(timeout: Duration) -> GroupConfig {
    GroupConfig {
        worker: std::env::var_os("INFER_WORKER")
            .expect("build infer-worker and set INFER_WORKER")
            .into(),
        checkpoint: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny3"),
        devices: vec![0, 1],
        pages: 8,
        page_size: 4,
        kernels: Kernels::Rotary,
        projection: Default::default(),
        reduction: Default::default(),
        graphs: vec![1, 2],
        collect_logits: false,
        timeout,
    }
}

fn group(timeout: Duration) -> GroupBackend {
    GroupBackend::load(config(timeout)).unwrap()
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

#[test]
fn reject_overlapping_and_partial_groups_before_launch() {
    let cfg = GroupConfig {
        worker: PathBuf::new(),
        checkpoint: PathBuf::new(),
        devices: vec![0, 1, 0, 2],
        pages: 2,
        page_size: 2,
        kernels: Kernels::Rotary,
        projection: Default::default(),
        reduction: Default::default(),
        graphs: vec![],
        collect_logits: false,
        timeout: Duration::from_secs(1),
    };
    for tp in [0, 2, 3, 8] {
        let e = GroupBackend::load_replicas(cfg.clone(), tp).err().unwrap();
        assert!(e.to_string().contains("distinct devices"));
    }
}

#[test]
#[ignore = "four CUDA devices, two independent communicators"]
fn failed_tp_group_is_quarantined_while_its_neighbor_serves() {
    use infer_core::{ReplicaSet, Routing};
    let mut cfg = config(Duration::from_secs(10));
    cfg.devices = vec![0, 1, 2, 3];
    let groups = GroupBackend::load_replicas(cfg, 2).unwrap();
    let pids = groups[0].worker_ids();
    let victim = pids[1] as libc::pid_t;
    let mut pool = ReplicaSet::new(
        groups,
        Limits {
            pages: 8,
            page_size: 4,
            chunk: 16,
            work_tokens: 32,
            active: 2,
            ..Limits::default()
        },
        Routing::RoundRobin,
    )
    .unwrap();
    // SAFETY: target only the un-reaped child in the first group.
    assert_eq!(unsafe { libc::kill(victim, libc::SIGSTOP) }, 0);
    assert_eq!(pool.enqueue(request(1), 0).unwrap().replica, 0);
    assert_eq!(pool.enqueue(request(2), 0).unwrap().replica, 1);
    pool.step(0);
    assert!(
        pool.engines()
            .iter()
            .all(|e| e.inflight() && e.kv().leases() > 0)
    );
    let start = Instant::now();
    // SAFETY: the same stopped worker is still owned by the test.
    assert_eq!(unsafe { libc::kill(victim, libc::SIGKILL) }, 0);
    let mut progress_during_fence = 0;
    while pool.inflight() {
        assert!(start.elapsed() < Duration::from_secs(15));
        pool.step(start.elapsed().as_micros() as u64);
        let e = &pool.engines()[0];
        if e.backend().reaping.is_some() {
            assert!(!e.backend().healthy() && e.inflight() && e.kv().leases() > 0);
            assert!(pool.take_terminal(1).is_none());
            progress_during_fence = pool.engines()[1].metrics.output;
        }
        std::thread::yield_now();
    }
    eprintln!(
        "healthy replica generated {progress_during_fence} tokens before failed group retirement"
    );
    let first = pool.take_terminal(1).unwrap();
    assert!(matches!(
        first.state,
        RequestState::Terminal(FinishReason::Failed(_))
    ));
    let survivor = pool.take_terminal(2).unwrap();
    assert_eq!(survivor.state, RequestState::Terminal(FinishReason::Length));
    assert!(
        pids.iter()
            .all(|pid| !Path::new(&format!("/proc/{pid}")).exists())
    );
    assert_eq!(pool.enqueue(request(1), 20_000_000).unwrap().replica, 1);
    let restart = Instant::now();
    loop {
        assert!(restart.elapsed() < Duration::from_secs(10));
        pool.step(20_000_000 + restart.elapsed().as_micros() as u64);
        if let Some(seq) = pool.take_terminal(1) {
            assert_eq!(seq.state, RequestState::Terminal(FinishReason::Length));
            assert_eq!(seq.output, survivor.output);
            break;
        }
        std::thread::yield_now();
    }
    assert!(
        pool.engines()
            .iter()
            .all(|e| e.kv().leases() == 0 && e.kv().free() == 8)
    );
    eprintln!(
        "TP2 x DP2: rank lost, sibling and successor each completed {} tokens, full KV recovered",
        survivor.output.len()
    );
}

#[test]
#[ignore = "requires two GPUs and the matching infer-worker binary"]
fn idle_rank_exit_wakes_owner_before_next_admission() {
    let mut g = group(Duration::from_secs(15));
    g.wake_on_receipt().unwrap();
    assert!(g.wake_on_receipt().is_err());
    let victim = g.worker_ids()[1] as libc::pid_t;
    let since = Instant::now();
    // SAFETY: victim is an unreaped child owned by this live test group.
    assert_eq!(unsafe { libc::kill(victim, libc::SIGKILL) }, 0);
    let deadline = Duration::from_secs(5);
    while g.healthy() && since.elapsed() < deadline {
        thread::park_timeout(deadline.saturating_sub(since.elapsed()));
        assert!(g.poll(0).is_empty());
    }
    assert!(!g.healthy() && g.fence_error().is_none());
    assert!(since.elapsed() < deadline, "no rank exit notification");
    eprintln!(
        "idle rank loss fenced in {:?}: {:?}",
        since.elapsed(),
        g.failure()
    );
}
