//! Real private sockets and child lifetimes with a CPU stand-in for CUDA.
use super::wire::{Command as Frame, Response};
use super::*;
use infer_core::{BatchItem, FinishReason, PageHandle, Phase, Request, RequestState};
use std::{
    io,
    os::{fd::AsFd, unix::net::UnixStream},
    process::Stdio,
    thread,
    time::Instant,
};

fn start() -> Start {
    Start {
        shards: vec!["a".into(), "b".into()],
        devices: vec![0, 1],
        layers: vec![21, 19],
        slots: 2,
        chunk: 128,
        graphs: true,
        seed: 0,
        setup_rows: None,
    }
}
#[test]
fn worker_stub() {
    let Ok(mode) = std::env::var("DEEPINFER_TEST_PIPELINE_STUB") else {
        return;
    };
    let mut sock = UnixStream::from(io::stdin().as_fd().try_clone_to_owned().unwrap());
    let Frame::Start(s) = wire::recv(&mut sock).unwrap() else {
        panic!()
    };
    if mode == "early" {
        return;
    }
    let graphs = if mode == "bad-init" {
        0
    } else {
        s.slots * s.devices.len()
    };
    wire::send(&mut sock, &Response::Online { graphs }).unwrap();
    if mode == "idle" {
        return;
    }
    loop {
        match wire::recv(&mut sock).unwrap() {
            Frame::Finish => {
                wire::send(&mut sock, &Response::Drained).unwrap();
                return;
            }
            Frame::Step(job) => {
                if mode == "lost" {
                    return;
                }
                if mode == "stuck" {
                    loop {
                        thread::park();
                    }
                }
                let delta = u64::from(mode == "stale");
                wire::send(
                    &mut sock,
                    &Response::Done {
                        slot: job.slot,
                        job: job.job,
                        id: job.id,
                        generation: job.generation + delta,
                        token: job.sample.then_some(9),
                        graph_launches: 2,
                        eager: 0,
                    },
                )
                .unwrap();
            }
            _ => panic!(),
        }
    }
}
fn spawn(mode: &str) -> Result<Vec<Lane>> {
    let mut cmd = Command::new(std::env::current_exe()?);
    cmd.args(["--exact", "qwen4::tests::worker_stub"])
        .env("DEEPINFER_TEST_PIPELINE_STUB", mode)
        .stdout(Stdio::null());
    let timeout = Duration::from_millis(if mode == "stuck" { 150 } else { 3000 });
    Peer::launch(cmd, &start(), timeout, None)
}
fn job() -> BatchPlan {
    BatchPlan {
        job: 5,
        page_size: MAX_CONTEXT,
        items: vec![BatchItem {
            id: 3,
            phase: Phase::Prefill,
            start: 0,
            tokens: vec![42],
            generated: 0,
            sample: true,
            pages: vec![PageHandle {
                slot: 0,
                generation: 27,
            }],
        }],
    }
}
fn wait(l: &mut Lane) -> Result<Completion> {
    let until = Instant::now() + Duration::from_secs(5);
    while Instant::now() < until {
        if let Some(ack) = l.poll(0).pop() {
            return Ok(ack);
        }
        thread::park_timeout(Duration::from_millis(25));
    }
    Err("missing worker response".into())
}

#[test]
fn check_shape_slot_fence_and_stale_generation() -> Result<()> {
    assert!(spawn("bad-init").is_err());
    let mut group = spawn("stale")?;
    let [l, _] = group.as_mut_slice() else {
        panic!()
    };
    l.attach().unwrap();
    let mut bad = job();
    bad.items[0].pages[0].slot = 1;
    assert!(matches!(l.submit(&bad, 0), SubmitOutcome::Rejected(_)));
    assert!(matches!(l.submit(&job(), 0), SubmitOutcome::Accepted));
    assert!(matches!(l.submit(&job(), 0), SubmitOutcome::Rejected(_)));
    let reply = wait(l)?;
    assert!(reply.result.is_err() && l.peer.drained());
    assert!(group.iter().all(|l| !l.healthy()));
    Ok(())
}

#[test]
fn cancellation_drains_before_page_reuse_and_sibling_reply() -> Result<()> {
    let slots = spawn("ok")?;
    let limits = Limits {
        pages: 1,
        page_size: MAX_CONTEXT,
        active: 1,
        ..Default::default()
    };
    let mut pool = ReplicaSet::new(slots, limits, Routing::LeastRequests)?;
    for e in pool.engines() {
        e.backend().attach()?;
    }
    let request = |id| Request {
        id,
        prompt: vec![1, 2, 3],
        max_new_tokens: 2,
        eos: None,
        deadline: None,
    };
    assert_eq!(pool.enqueue(request(1), 0)?.replica, 0);
    assert_eq!(pool.enqueue(request(2), 0)?.replica, 1);
    pool.step(1);
    pool.cancel(1, 2);
    assert!(pool.inflight() && pool.take_terminal(1).is_none());
    assert_eq!(pool.enqueue(request(3), 2)?.replica, 0);
    let mut ended = vec![];
    let until = Instant::now() + Duration::from_secs(5);
    for t in 3.. {
        assert!(Instant::now() < until);
        pool.step(t);
        for id in 1..=3 {
            if let Some(s) = pool.take_terminal(id) {
                if id == 1 {
                    assert!(s.output.is_empty());
                    assert_eq!(s.state, RequestState::Terminal(FinishReason::Cancelled));
                } else {
                    assert_eq!(s.output, vec![9, 9]);
                    assert_eq!(s.state, RequestState::Terminal(FinishReason::Length));
                }
                ended.push(id)
            }
        }
        if ended.len() == 3 {
            break;
        }
        thread::park_timeout(Duration::from_millis(5));
    }
    for e in pool.engines() {
        assert!(e.backend().healthy());
        assert_eq!(e.kv().leases(), 0);
        assert_eq!(e.backend().stats.launches, e.metrics.jobs * 2);
    }
    Ok(())
}

#[test]
fn lost_or_hung_worker_cannot_recycle_a_live_page() -> Result<()> {
    let mut survivor = spawn("ok")?;
    survivor[1].attach()?;
    for mode in ["stuck", "lost"] {
        let mut slots = spawn(mode)?;
        let pid = slots[0].peer.pid;
        for l in &mut slots {
            l.attach()?;
            assert!(matches!(l.submit(&job(), 0), SubmitOutcome::Accepted));
        }
        for l in &mut slots {
            let c = wait(l)?;
            assert!(l.peer.drained() && !l.healthy());
            assert!(c.result.is_err());
            assert_eq!(c.job, 5);
            assert!(l.poll(1).is_empty());
            #[cfg(target_os = "linux")]
            assert!(!std::path::Path::new(&format!("/proc/{pid}")).exists());
        }
        assert!(matches!(
            survivor[1].submit(&job(), 0),
            SubmitOutcome::Accepted
        ));
        assert!(wait(&mut survivor[1])?.result.is_ok());
    }
    Ok(())
}

#[test]
fn reject_oversize_frames_and_duplicate_devices() {
    let mut bytes = &u32::MAX.to_le_bytes()[..];
    assert!(wire::recv::<Frame>(&mut bytes).is_err());
    let mut settings:Settings=serde_json::from_str(r#"{"model":"qwen4","shards":["p","q"],"devices":[0,1,2,3],"layers":[22,18],"chunk":128,"slots_per_replica":4,"graphs":true}"#).unwrap();
    settings.validate().unwrap();
    let parts: Vec<_> = settings.workers(1).map(|s| s.devices).collect();
    assert_eq!(parts, vec![vec![0, 1], vec![2, 3]]);
    settings.devices[3] = 1;
    assert!(settings.validate().is_err());
}

#[test]
fn worker_exit_before_and_after_handshake_is_observable() -> Result<()> {
    let end = Instant::now() + Duration::from_secs(5);
    assert!(spawn("early").is_err());
    let mut group = spawn("idle")?;
    group[0].attach()?;
    while !group[0].peer.drained() {
        assert!(Instant::now() < end);
        thread::park_timeout(Duration::from_millis(10));
    }
    for lane in &mut group {
        assert!(!lane.healthy());
        assert!(matches!(lane.submit(&job(), 0), SubmitOutcome::Rejected(_)));
        assert!(lane.poll(1).is_empty());
    }
    Ok(())
}
