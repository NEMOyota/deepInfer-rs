use infer_core::*;
use infer_testkit::Simulator;

fn request(id: Id, n: usize) -> Request {
    Request {
        id,
        prompt: (0..n).map(|i| (i as u32 + id as u32) % 197).collect(),
        max_new_tokens: 8,
        eos: None,
        deadline: None,
    }
}

fn submit(e: &mut Engine<Simulator>, t: Tick) -> Vec<(Id, usize)> {
    e.step(t);
    e.drain_events()
        .into_iter()
        .filter_map(|ev| match ev.kind {
            EventKind::Submitted(_, n) => Some((ev.id, n)),
            _ => None,
        })
        .collect()
}

#[test]
fn reservations_shrink_prompts_in_place_and_release_as_decodes_pass() {
    for (cap, reserve, want) in [
        (0, false, vec![(1, 10)]),
        (0, true, vec![(1, 8), (2, 1), (3, 1)]),
        (6, false, vec![(1, 6)]),
        (6, true, vec![(1, 4), (2, 1), (3, 1)]),
    ] {
        let mut e = Engine::with_limits(
            Simulator::default(),
            Limits {
                work_tokens: 10,
                mixed_budget: cap,
                reserve_decode: reserve,
                ..Default::default()
            },
        );
        for id in [2, 3] {
            e.enqueue(request(id, 4), 0).unwrap();
        }
        assert_eq!(submit(&mut e, 0), [(2, 4), (3, 4)]);
        e.enqueue(request(1, 32), 1).unwrap();
        assert_eq!(submit(&mut e, 1), want);
    }
}

#[test]
fn blocked_or_retired_decodes_do_not_throttle_prefill() {
    for cancel in [false, true] {
        let mut e = Engine::with_limits(
            Simulator::default(),
            Limits {
                mixed_budget: 2,
                reserve_decode: true,
                output: 1,
                ..Default::default()
            },
        );
        e.enqueue(request(9, 1), 0).unwrap();
        submit(&mut e, 0);
        if cancel {
            e.cancel(9, 1);
        }
        e.enqueue(request(1, 32), 1).unwrap();
        assert_eq!(submit(&mut e, 1), [(1, 16)]);
        e.drain_output(9);
        let next = submit(&mut e, 2);
        if cancel {
            assert_eq!(next, [(1, 16)]);
        } else {
            assert_eq!(next, [(9, 1), (1, 1)]);
        }
    }
}

#[test]
fn homogeneous_steps_and_split_backends_keep_full_budget() {
    for separate in [false, true] {
        let mut sim = Simulator::default();
        sim.separate_phases = separate;
        let mut e = Engine::with_limits(
            sim,
            Limits {
                mixed_budget: 1,
                reserve_decode: true,
                ..Default::default()
            },
        );
        for id in 2..=7 {
            e.enqueue(request(id, 6), 0).unwrap();
        }
        assert_eq!(submit(&mut e, 0).len(), 6);
        assert_eq!(submit(&mut e, 1).len(), 6);
        e.enqueue(request(1, 32), 2).unwrap();
        let rows = submit(&mut e, 2);
        assert_eq!(rows, [(1, if separate { 16 } else { 1 })]);
    }
}

// Include more decode requests than slots, prompt requests before and after
// decode in age order, narrow cost targets, cache hits and output stalls.
fn replay(cap: usize, reserve: bool, cost: Option<CostModel>) -> Vec<Vec<Token>> {
    let mut e = Engine::with_limits(
        Simulator::default(),
        Limits {
            pages: 256,
            chunk: 11,
            active: 12,
            work_tokens: 13,
            output: 2,
            prefix_pages: 12,
            mixed_budget: cap,
            reserve_decode: reserve,
            cost,
            ..Default::default()
        },
    );
    let mut outputs = vec![Vec::new(); 24];
    let mut last = [0; 24];
    for t in 0..1500 {
        if t < 8 {
            for j in 0..3 {
                let id = 1 + ((3 * t + j) * 17) % 24;
                let mut r = request(id, [1, 2, 7, 25, 49][id as usize % 5]);
                if r.prompt.len() >= 8 {
                    r.prompt[..8].fill(21);
                }
                e.enqueue(r, t).unwrap();
            }
        }
        let rows = submit(&mut e, t);
        assert!(rows.iter().map(|r| r.1).sum::<usize>() <= 13);
        for (id, n) in rows {
            assert!((1..=11).contains(&n));
            let i = id as usize - 1;
            assert!(last[i] == 0 || t - last[i] <= 24);
            last[i] = t;
        }
        for (i, out) in outputs.iter_mut().enumerate() {
            if (t + i as u64).is_multiple_of(4) {
                out.extend(e.drain_output(i as u64 + 1));
            }
        }
        if outputs.iter().all(|o| o.len() == 8) {
            break;
        }
    }
    assert!(outputs.iter().all(|o| o.len() == 8));
    e.clear_prefix();
    assert_eq!(e.kv().free(), e.kv().capacity());
    outputs
}

#[test]
fn tiny_budgets_preserve_progress_and_token_history() {
    let reference = replay(0, false, None);
    for cap in [0, 1, 2, 4, 7, 12, 13, usize::MAX] {
        for cost in [
            None,
            Some(CostModel {
                profile: "cpu".into(),
                launch: 4,
                token: 2,
                attention: 1,
                target: 23,
            }),
        ] {
            assert_eq!(replay(cap, true, cost), reference);
        }
    }
}
