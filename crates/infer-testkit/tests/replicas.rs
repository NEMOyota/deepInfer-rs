use infer_core::*;
use infer_testkit::Simulator;

fn make(id: Id, len: usize) -> Request {
    Request {
        id,
        prompt: vec![11; len],
        max_new_tokens: 2,
        eos: None,
        deadline: None,
    }
}

fn pool(policy: Routing) -> ReplicaSet<Simulator> {
    ReplicaSet::new(
        vec![Simulator::default(), Simulator::default()],
        Limits {
            pages: 32,
            page_size: 4,
            chunk: 8,
            work_tokens: 16,
            prefix_pages: 12,
            ..Limits::default()
        },
        policy,
    )
    .unwrap()
}

#[test]
fn load_is_outstanding_work_and_completed_pages_never_migrate() {
    let mut p = pool(Routing::LeastWork);
    for (id, len, want) in [(0, 25, 0), (1, 2, 1), (2, 3, 1), (3, 30, 1), (4, 6, 0)] {
        assert_eq!(p.enqueue(make(id, len), 0).unwrap().replica, want);
    }
    for t in 0..100 {
        p.step(t);
    }
    for i in 0..5 {
        assert_eq!(
            p.take_terminal(i).unwrap().state,
            RequestState::Terminal(FinishReason::Length)
        );
    }
    p.clear_prefix();
    assert!(p.engines().iter().all(|e| e.kv().free() == 32));
}

#[test]
fn matching_cached_prefix_spills_when_the_owner_is_busy() {
    let mut p = pool(Routing::Prefix { max_skew: 1 });
    assert_eq!(p.enqueue(make(0, 33), 0).unwrap().replica, 0);
    for t in 0..12 {
        p.step(t);
    }
    assert!(p.take_terminal(0).is_some());
    assert_eq!(p.engines()[1].cached_tokens(&[11; 33]), 0);
    for i in 1..=3 {
        let a = p.enqueue(make(i, 33), 20).unwrap();
        assert_eq!(
            (a.replica, a.cached_tokens),
            if i <= 2 { (0, 32) } else { (1, 0) }
        );
    }
    for t in 20..34 {
        p.step(t);
    }
    for i in 1..=3 {
        assert_eq!(
            p.take_terminal(i).unwrap().progress.reused,
            if i <= 2 { 32 } else { 0 }
        );
    }
}

#[test]
fn a_stale_router_hint_cannot_authorize_invalid_pages() {
    let mut p = pool(Routing::Prefix { max_skew: 1 });
    p.enqueue(make(1, 21), 0).unwrap();
    for t in 0..16 {
        p.step(t);
    }
    let expected = p.take_terminal(1).unwrap().output;
    assert_eq!(p.enqueue(make(1, 21), 20).unwrap().cached_tokens, 20);
    p.clear_prefix();
    for t in 20..42 {
        p.step(t);
    }
    let seq = p.take_terminal(1).unwrap();
    assert_eq!(seq.progress.reused, 0);
    assert_eq!(seq.output, expected);
}

#[test]
fn unfinished_ids_cannot_be_reused_across_replica_boundaries() {
    let mut slow = Simulator::default();
    slow.latency = 8;
    let mut p = ReplicaSet::new(
        vec![slow, Simulator::default()],
        Limits::default(),
        Routing::RoundRobin,
    )
    .unwrap();
    p.enqueue(make(7, 5), 0).unwrap();
    p.enqueue(make(9, 5), 0).unwrap();
    p.step(0);
    p.cancel(7, 1);
    for t in 1..6 {
        p.step(t);
    }
    assert_eq!(
        p.take_terminal(9).unwrap().state,
        RequestState::Terminal(FinishReason::Length)
    );
    assert!(p.take_terminal(7).is_none());
    assert!(p.enqueue(make(7, 5), 7).is_err());
    p.step(8);
    assert_eq!(
        p.take_terminal(7).unwrap().state,
        RequestState::Terminal(FinishReason::Cancelled)
    );
    assert!(p.enqueue(make(7, 5), 9).is_ok());
    p.close(10);
    assert!(p.enqueue(make(29, 5), 10).is_err());
    assert!(
        p.engines()
            .iter()
            .all(|e| e.kv().free() == e.kv().capacity())
    );
}

#[test]
fn full_queue_and_deadline_do_not_mask_an_idle_peer() {
    let mut p = ReplicaSet::new(
        vec![Simulator::default(), Simulator::default()],
        Limits {
            queue: 1,
            ..Limits::default()
        },
        Routing::LeastRequests,
    )
    .unwrap();
    p.enqueue(make(1, 3), 0).unwrap();
    p.enqueue(
        Request {
            deadline: Some(2),
            ..make(2, 65)
        },
        0,
    )
    .unwrap();
    assert!(p.enqueue(make(3, 4), 0).is_err());
    p.step(0);
    p.step(2);
    assert_eq!(
        p.take_terminal(2).unwrap().state,
        RequestState::Terminal(FinishReason::Timeout)
    );
    assert_eq!(p.enqueue(make(3, 4), 2).unwrap().replica, 1);
}

#[test]
fn cold_load_and_cancellation_reprice_the_next_route() {
    let mut smart = pool(Routing::Adaptive);
    let mut work = pool(Routing::LeastWork);
    for (id, n) in [30, 2, 2, 2, 2, 12, 4].into_iter().enumerate() {
        let r = make(id as u64, n);
        assert_eq!(
            smart.enqueue(r.clone(), 0).unwrap(),
            work.enqueue(r, 0).unwrap()
        );
    }
    smart.cancel(0, 0);
    let assignment = smart.enqueue(make(7, 8), 0).unwrap();
    assert_eq!(assignment.replica, 0);
    assert_eq!(assignment.live_requests, 0);
    assert_eq!(assignment.pending_tokens, 0);
    assert!(smart.set_routing(Routing::RoundRobin).is_err());
}

#[test]
fn cache_credit_gets_smaller_for_long_decodes() {
    let test = |length| {
        let mut p = ReplicaSet::new(
            vec![Simulator::default(), Simulator::default()],
            Limits {
                pages: 256,
                active: 32,
                page_size: 4,
                chunk: 8,
                work_tokens: 16,
                prefix_pages: 12,
                ..Limits::default()
            },
            Routing::Adaptive,
        )
        .unwrap();
        p.enqueue(make(0, 33), 0).unwrap();
        for t in 0..12 {
            p.step(t);
        }
        p.take_terminal(0).unwrap();
        let first_elsewhere = (1..=18)
            .find(|&id| {
                let a = p
                    .enqueue(
                        Request {
                            max_new_tokens: length,
                            ..make(id, 33)
                        },
                        20,
                    )
                    .unwrap();
                a.replica == 1
            })
            .unwrap();
        p.close(22);
        first_elsewhere
    };
    assert_eq!((test(1), test(8)), (17, 5));
}

#[test]
fn idle_replica_wins_over_a_queued_prefix_match() {
    let mut p = ReplicaSet::new(
        vec![Simulator::default(), Simulator::default()],
        Limits {
            pages: 128,
            active: 1,
            page_size: 4,
            prefix_pages: 12,
            ..Limits::default()
        },
        Routing::Adaptive,
    )
    .unwrap();
    p.enqueue(make(1, 33), 0).unwrap();
    for i in 0..=4 {
        p.step(i);
    }
    assert!(p.take_terminal(1).is_some());
    let a = p.enqueue(make(2, 33), 10).unwrap();
    assert_eq!((a.replica, a.cached_tokens), (0, 32));
    assert_eq!(p.enqueue(make(3, 33), 10).unwrap().replica, 1);
}
