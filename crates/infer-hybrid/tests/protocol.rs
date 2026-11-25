use infer_core::Phase;
use infer_hybrid::*;

fn work(expert: u64, phase: Phase) -> Work {
    Work {
        expert,
        phase,
        weight_bytes: 4,
        activation_bytes: 3,
        result_bytes: 2,
    }
}
fn coordinator(mode: Mode, depth: usize) -> Coordinator {
    Coordinator::new(Config {
        mode,
        resident_bytes: 8,
        staging_bytes: 4,
        chunk_bytes: 3,
        prefetch_depth: depth,
        copy_lanes: 2,
        ..Config::default()
    })
    .unwrap()
}
fn execute(c: &mut Coordinator, job: u64, groups: Vec<Work>) -> Vec<Dispatch> {
    c.start(job, groups).unwrap();
    let mut trace = vec![];
    for _ in 0..100 {
        let ops = c.dispatch();
        assert!(
            ops.iter()
                .filter(|op| op.kind.copy())
                .map(|op| op.bytes)
                .sum::<usize>()
                <= 4
        );
        for op in ops.into_iter().rev() {
            c.acknowledge(op.op, Ok(()));
            trace.push(op)
        }
        if let Some(result) = c.take_result() {
            assert_eq!(result, (job, Ok(())));
            assert!(c.take_result().is_none());
            return trace;
        }
    }
    panic!("stalled job")
}
#[test]
fn hybrid_decode_miss_transfers_only_activations_and_result() {
    let mut c = coordinator(Mode::Hybrid, 1);
    execute(&mut c, 1, vec![work(7, Phase::Prefill)]);
    let trace = execute(
        &mut c,
        2,
        vec![work(7, Phase::Decode), work(8, Phase::Decode)],
    );
    assert_eq!(c.stats.weight_h2d, 4);
    assert_eq!(c.stats.activation_d2h, 3);
    assert_eq!(c.stats.result_h2d, 2);
    assert!(trace.iter().all(|o| o.kind != Operation::WeightH2D));
    assert_eq!((c.stats.cpu, c.stats.gpu, c.stats.hits), (1, 2, 1));
}
#[test]
fn load_failure_drains_every_outstanding_operation_and_invalidates_partial_copies() {
    let mut c = coordinator(Mode::Gpu, 1);
    c.start(1, vec![work(1, Phase::Prefill), work(2, Phase::Prefill)])
        .unwrap();
    let ops = c.dispatch();
    assert_eq!(ops.len(), 2);
    assert!(c.dispatch().is_empty());
    c.acknowledge(ops[0].op, Err("DMA failed".into()));
    c.acknowledge(ops[0].op, Ok(()));
    assert!(c.take_result().is_none());
    assert!(c.dispatch().is_empty());
    assert_eq!(c.pinned_slots(), 2);
    c.acknowledge(ops[1].op, Ok(()));
    assert_eq!(c.take_result(), Some((1, Err("DMA failed".into()))));
    assert_eq!(c.pinned_slots(), 0);
    let trace = execute(&mut c, 2, vec![work(1, Phase::Decode)]);
    assert_ne!(trace[0].weight, ops[0].weight);
}
#[test]
fn zero_depth_disables_speculation_but_loads_all_demanded_weights() {
    for depth in [0, 1] {
        let mut c = coordinator(Mode::Gpu, depth);
        execute(
            &mut c,
            1,
            (1..=3).map(|i| work(i, Phase::Prefill)).collect(),
        );
        assert_eq!(c.stats.gpu, 3);
        assert_eq!(c.stats.weight_h2d, 12);
        assert!(c.stats.evictions > 0);
        assert_eq!(c.stats.prefetched > 0, depth > 0);
    }
}
#[test]
fn gpu_rejects_oversize_and_hybrid_prefill_handles_it_on_host() {
    let mut large = work(1, Phase::Prefill);
    large.weight_bytes = 9;
    assert!(coordinator(Mode::Gpu, 0).start(1, vec![large]).is_err());
    let mut c = coordinator(Mode::Hybrid, 1);
    execute(&mut c, 1, vec![large]);
    assert_eq!(c.stats.cpu, 1);
    assert_eq!(c.stats.weight_h2d, 0);
}
