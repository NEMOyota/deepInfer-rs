use infer_core::*;
use infer_testkit::Simulator;

fn engine(limit: usize, chunk: usize) -> Engine<Simulator> {
    Engine::with_limits(
        Simulator::default(),
        Limits {
            pages: 20,
            page_size: 2,
            chunk,
            work_tokens: 7,
            prefix_pages: limit,
            ..Limits::default()
        },
    )
}

fn request(id: u64, prompt: &[Token]) -> Request {
    Request {
        id,
        prompt: prompt.to_vec(),
        max_new_tokens: 1,
        eos: None,
        deadline: None,
    }
}

fn finish(e: &mut Engine<Simulator>, id: u64, prompt: &[Token]) -> usize {
    let predicted = e.cached_tokens(prompt);
    e.enqueue(request(id, prompt), id * 50).unwrap();
    for j in 0..48 {
        e.step(id * 50 + j);
        if let Some(s) = e.take_terminal(id) {
            assert_eq!(s.state, RequestState::Terminal(FinishReason::Length));
            assert_eq!(s.progress.reused, predicted);
            let oracle = prompt.iter().fold(0u32, |sum, &t| {
                sum.rotate_left(5).wrapping_add(t).wrapping_mul(17)
            });
            assert_eq!(s.output, [oracle]);
            return predicted;
        }
    }
    panic!("request did not terminate")
}

#[test]
fn directory_queries_do_not_touch_lru_or_cross_engine_boundaries() {
    let mut e = engine(3, 4);
    let a = [1, 2, 3, 4, 0];
    let b = [1, 2, 5, 6, 0];
    let c = [1, 2, 7, 8, 0];
    assert_eq!(finish(&mut e, 1, &a), 0);
    assert_eq!(finish(&mut e, 2, &b), 2);
    assert_eq!(finish(&mut e, 3, &a), 4);
    assert_eq!(e.cached_tokens(&b), 4);
    assert_eq!(finish(&mut e, 4, &c), 2);
    assert_eq!(e.cached_tokens(&b), 2);
    assert_eq!(e.cached_tokens(&a), 4);
    assert_eq!(e.cached_tokens(&[9, 9, 3, 4, 0]), 0);
    assert_eq!(e.cached_tokens(&a[..4]), 2);
    assert_eq!(e.cached_tokens(&[]), 0);
    assert_eq!(engine(3, 4).cached_tokens(&a), 0);
    e.clear_prefix();
    assert_eq!(e.kv().free(), 20);
}

#[test]
fn tiny_cache_never_evicts_its_only_parent_to_publish_an_orphan() {
    let mut e = engine(1, 3);
    let a = [2, 3, 1, 0, 8, 9, 1];
    for i in 0..100 {
        assert_eq!(finish(&mut e, i, &a), if i > 0 { 2 } else { 0 });
        assert_eq!(e.kv().free(), 19);
    }
    e.clear_prefix();
    assert_eq!(e.kv().free(), 20);
}

#[test]
fn clearing_between_chunks_does_not_publish_a_suffix_as_a_new_root() {
    let mut e = engine(6, 2);
    let prompt = [1, 2, 7, 8, 9];
    e.enqueue(request(1, &prompt), 0).unwrap();
    e.step(0);
    e.step(1);
    assert_eq!(e.cached_tokens(&prompt), 2);
    e.clear_prefix();
    e.step(2);
    e.step(3);
    assert!(e.take_terminal(1).is_some());
    assert_eq!(e.cached_tokens(&prompt[2..]), 0);
    assert_eq!(e.kv().free(), 20);
    assert_eq!(finish(&mut e, 2, &prompt), 0);
    assert_eq!(finish(&mut e, 3, &prompt), 4);
}

#[test]
fn duplicate_publish_and_cancel_hold_one_cache_reference_per_edge() {
    let mut e = engine(5, 2);
    for id in 0..3 {
        e.enqueue(request(id, &[3, 3, 5, 5, id as u32]), 0).unwrap();
    }
    e.step(0);
    e.step(1);
    e.cancel(1, 1);
    for t in 2..10 {
        e.step(t);
    }
    for id in 0..3 {
        assert_eq!(
            e.take_terminal(id).unwrap().state,
            RequestState::Terminal(if id == 1 {
                FinishReason::Cancelled
            } else {
                FinishReason::Length
            })
        );
    }
    assert_eq!(e.cached_tokens(&[3, 3, 5, 5, 9]), 4);
    assert_eq!(e.kv().free(), 18);
    e.clear_prefix();
    assert_eq!(e.kv().free(), 20);
}

#[test]
fn churn_reuses_slots_only_for_identical_ancestors() {
    for limit in [0, 1, 2, 5, 12, 20] {
        let mut e = engine(limit, 3);
        let mut seed = 87569u32;
        for i in 0..400 {
            let prompt: Vec<_> = (0..(i % 19 + 1))
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed >> 31
                })
                .collect();
            let hit = finish(&mut e, i, &prompt);
            assert!(hit < prompt.len() && hit.is_multiple_of(2));
            assert!(e.kv().free() >= 20 - limit);
        }
        e.clear_prefix();
        assert_eq!(e.kv().free(), 20);
    }
}
