use infer_core::{FinishReason, Limits, ReplicaSet, Routing};
use infer_serve::lane::{Broker, Error, Generation, Options, Supervisor};
use infer_testkit::{Fault, Simulator};
use std::time::Duration;
use tokio::time::{sleep, timeout};

fn launch(latency: u64, dp: usize, opts: Options) -> (Broker, Supervisor) {
    let engines = (0..dp)
        .map(|_| {
            let mut sim = Simulator::default();
            sim.latency = latency;
            sim.scripts.insert(1, vec![11, 12, 13, 14]);
            sim
        })
        .collect();
    let pool = ReplicaSet::new(
        engines,
        Limits {
            output: 2,
            active: 8,
            prefix_pages: 32,
            ..Default::default()
        },
        Routing::Adaptive,
    )
    .unwrap();
    Broker::start(pool, opts).unwrap()
}

async fn drain(mut g: Generation) -> (Vec<u32>, FinishReason) {
    timeout(Duration::from_secs(2), async move {
        let mut tokens = vec![];
        while let Some(chunk) = g.recv().await {
            tokens.extend(chunk.ids);
            if let Some(end) = chunk.end {
                return (tokens, end.reason);
            }
        }
        panic!("missing end of generation")
    })
    .await
    .unwrap()
}
#[tokio::test]
async fn eos_is_terminal_and_does_not_leak_into_text() {
    let (handle, thread) = launch(0, 1, Options::default());
    let g = handle.submit(vec![7, 9, 3], 6, Some(13)).await.unwrap();
    assert_eq!(drain(g).await, (vec![11, 12], FinishReason::Eos));
    thread.shutdown().unwrap();
    let m = handle.stats();
    assert_eq!(
        (m.completed, m.replicas[0].free, m.replicas[0].leased),
        (1, 128, 0)
    );
    assert!(!handle.available());
    assert!(matches!(
        handle.submit(vec![1], 3, None).await,
        Err(Error::Closed)
    ));
}
#[tokio::test]
async fn backpressure_is_per_stream() {
    let (handle, thread) = launch(
        0,
        1,
        Options {
            channel: 1,
            ..Default::default()
        },
    );
    let s = handle.submit(vec![7, 8], 32, None).await.unwrap();
    let fresh = handle.submit(vec![9], 8, None).await.unwrap();
    assert_eq!(drain(fresh).await.0.len(), 8);
    assert_eq!(handle.stats().streams, 1);
    let (all, end) = drain(s).await;
    assert_eq!(all.len(), 32);
    assert_eq!(&all[..4], &[11, 12, 13, 14]);
    assert_eq!(end, FinishReason::Length);
    thread.shutdown().unwrap();
    assert_eq!(handle.stats().completed, 2);
}
#[tokio::test]
async fn disconnect_during_prefill_only_aborts_one_owner() {
    let (handle, thread) = launch(10_000, 2, Options::default());
    let old = handle.submit(vec![7; 120], 128, None).await.unwrap();
    let new = handle.submit(vec![3; 4], 2, None).await.unwrap();
    assert_ne!(old.replica, new.replica);
    drop(old);
    assert_eq!(drain(new).await.0.len(), 2);
    thread.shutdown().unwrap();
    let m = handle.stats();
    assert_eq!((m.aborted, m.completed), (1, 1));
    assert!(
        m.replicas
            .iter()
            .all(|e| e.free == e.pages && e.leased == 0 && !e.busy)
    );
}
#[tokio::test]
async fn retire_a_timed_out_job_before_release() {
    let (handle, thread) = launch(
        20_000,
        1,
        Options {
            deadline: Duration::from_millis(5),
            ..Default::default()
        },
    );
    let old = handle.submit(vec![7], 5, None).await.unwrap();
    assert_eq!(drain(old).await, (vec![], FinishReason::Timeout));
    thread.shutdown().unwrap();
    let m = handle.stats();
    assert_eq!(m.expired, 1);
    assert_eq!((m.replicas[0].free, m.replicas[0].leased), (128, 0));
}
#[tokio::test]
async fn reject_above_context_and_never_retry_a_lost_ack() {
    let mut sim = Simulator::default();
    sim.faults.insert(2, Fault::LostAck);
    let pool = ReplicaSet::new(vec![sim], Limits::default(), Routing::RoundRobin).unwrap();
    let (handle, thread) = Broker::start(
        pool,
        Options {
            watchdog: Duration::from_millis(50),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(matches!(
        handle.submit(vec![3; 513], 1, None).await,
        Err(Error::Invalid)
    ));
    let mut g = handle.submit(vec![3; 2], 3, None).await.unwrap();
    assert_eq!(g.id, 2);
    // The first job was acknowledged. Losing the second must not
    // reissue a partially visible request or release its pages.
    assert_eq!(g.recv().await.unwrap().ids.len(), 1);
    assert!(
        timeout(Duration::from_secs(1), g.recv())
            .await
            .unwrap()
            .is_none()
    );
    assert!(!handle.available());
    assert!(thread.shutdown().unwrap_err().contains("stalled"));
    assert!(handle.stats().replicas[0].leased > 0);
    assert_eq!(handle.stats().replicas[0].jobs, 1);
}
#[tokio::test]
async fn unconsumed_response_cannot_hold_terminal_forever() {
    let (handle, thread) = launch(
        0,
        1,
        Options {
            deadline: Duration::from_millis(30),
            channel: 1,
            ..Default::default()
        },
    );
    let mut abandoned = handle.submit(vec![7], 2, None).await.unwrap();
    timeout(Duration::from_secs(1), async {
        while handle.stats().expired == 0 {
            sleep(Duration::from_millis(5)).await
        }
    })
    .await
    .unwrap();
    let mut chunks = vec![];
    while let Some(c) = abandoned.recv().await {
        chunks.push(c)
    }
    assert_eq!(chunks.len(), 1);
    assert!(chunks[0].end.is_none());
    thread.shutdown().unwrap();
    assert_eq!(handle.stats().streams, 0);
}

/// A notification can arrive even before the submitting thread parks.
struct Ready(Simulator);

impl infer_core::Backend for Ready {
    fn capabilities(&self) -> infer_core::Capabilities {
        self.0.capabilities()
    }
    fn submit(&mut self, plan: &infer_core::BatchPlan, now: u64) -> infer_core::SubmitOutcome {
        let result = self.0.submit(plan, now);
        std::thread::current().unpark();
        result
    }
    fn poll(&mut self, _: u64) -> Vec<infer_core::Completion> {
        self.0.poll(u64::MAX)
    }
}

#[tokio::test]
async fn resume_only_after_a_full_channel_becomes_writable() {
    use infer_serve::lane::Monitor;
    for output in [1, 4] {
        let limits = Limits {
            output,
            ..Default::default()
        };
        let pool = ReplicaSet::new(
            vec![Ready(Simulator::default())],
            limits,
            Routing::RoundRobin,
        )
        .unwrap();
        let monitor = Monitor {
            attach: Some(|_| Ok(())),
            counters: |_| Default::default(),
        };
        let opts = Options {
            channel: 3,
            ..Default::default()
        };
        let (handle, thread) = Broker::start_monitored(pool, opts, monitor).unwrap();
        let mut s = handle.submit(vec![17, 7], 48, None).await.unwrap();
        // The fourth token cannot be pushed to the client until we read.
        timeout(Duration::from_secs(1), async {
            while handle.stats().replicas[0].output < 3 + output as u64 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(handle.stats().replicas[0].output, 3 + output as u64);
        let first = s.recv().await.unwrap();
        assert_eq!(first.ids.len(), 1);
        let (rest, end) = drain(s).await;
        assert_eq!(end, FinishReason::Length);
        assert_eq!(rest.len(), 47);
        let stalled = handle.submit(vec![7], 32, None).await.unwrap();
        drop(stalled);
        let next = handle.submit(vec![7], 8, None).await.unwrap();
        assert_eq!(drain(next).await.0.len(), 8);
        thread.shutdown().unwrap();
        assert_eq!(handle.stats().replicas[0].leased, 0);
    }
}

#[tokio::test]
async fn opt_in_trace_is_per_replica_and_does_not_overwrite_logs() {
    let path = std::env::temp_dir().join(format!(
        "infer-trace-{}-{}.csv",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let opts = Options {
        step_trace: Some(path.clone()),
        ..Default::default()
    };
    let (handle, thread) = launch(0, 2, opts.clone());
    let s = handle.submit(vec![77777777; 4], 3, None).await.unwrap();
    let t = handle.submit(vec![11111; 4], 3, None).await.unwrap();
    assert_eq!(drain(s).await.0.len(), 3);
    assert_eq!(drain(t).await.0.len(), 3);
    thread.shutdown().unwrap();
    let log = std::fs::read_to_string(&path).unwrap();
    for (kind, expected) in [
        ("enqueue", 2),
        ("submit", 6),
        ("receipt", 6),
        ("emit", 6),
        ("finish", 2),
    ] {
        assert_eq!(
            log.lines()
                .filter(|l| l.split(',').nth(3) == Some(kind))
                .count(),
            expected
        );
    }
    assert!(!log.contains("77777777"));
    let engines = ReplicaSet::new(
        vec![Simulator::default()],
        Limits::default(),
        Routing::RoundRobin,
    )
    .unwrap();
    assert!(Broker::start(engines, opts).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), log);
    std::fs::remove_file(path).unwrap();
}

#[tokio::test]
async fn terminal_reply_cannot_overtake_retirement_metrics() {
    use infer_core::{Backend, BatchPlan, Capabilities, Completion, SubmitOutcome};
    use infer_serve::lane::Monitor;
    use std::{
        cell::Cell,
        sync::mpsc,
        task::{Context, Waker},
    };

    // Pause the owner at a precise point between page release and publication.
    // No sleeps or timing assumptions about which thread runs first.
    struct Gated {
        sim: Ready,
        ready: Cell<bool>,
        entered: mpsc::Sender<()>,
        resume: mpsc::Receiver<()>,
    }
    impl Backend for Gated {
        fn capabilities(&self) -> Capabilities {
            self.sim.capabilities()
        }
        fn submit(&mut self, plan: &BatchPlan, now: u64) -> SubmitOutcome {
            self.sim.submit(plan, now)
        }
        fn poll(&mut self, now: u64) -> Vec<Completion> {
            let done = self.sim.poll(now);
            self.ready.set(!done.is_empty());
            done
        }
    }
    let (entered, signal) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let backend = Gated {
        sim: Ready(Simulator::default()),
        ready: Cell::new(false),
        entered,
        resume,
    };
    let pool = ReplicaSet::new(vec![backend], Limits::default(), Routing::RoundRobin).unwrap();
    let monitor = Monitor {
        attach: Some(|_: &Gated| Ok(())),
        counters: |b| {
            if b.ready.replace(false) {
                b.entered.send(()).unwrap();
                b.resume.recv_timeout(Duration::from_secs(3)).unwrap();
            }
            Default::default()
        },
    };
    let (broker, owner) = Broker::start_monitored(pool, Options::default(), monitor).unwrap();
    let mut response = broker.submit(vec![17], 1, None).await.unwrap();
    signal.recv_timeout(Duration::from_secs(3)).unwrap();
    let pending = std::pin::pin!(response.recv())
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
        .is_pending();
    release.send(()).unwrap();
    assert!(
        pending,
        "client received terminal output before the counters"
    );
    let final_chunk = response.recv().await.unwrap();
    assert!(final_chunk.end.is_some());
    let stats = broker.stats();
    assert_eq!(
        (stats.completed, stats.streams, stats.replicas[0].leased),
        (1, 0, 0)
    );
    owner.shutdown().unwrap();
}
