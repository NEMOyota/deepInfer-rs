//! Teacher forcing isolates cache and kernel errors from autoregressive drift.
use super::*;
use std::path::PathBuf;

fn part(id: Id, start: usize, n: usize, slots: &[usize], sample: bool) -> BatchItem {
    BatchItem {
        id,
        start,
        phase: if start > 0 && n == 1 {
            Phase::Decode
        } else {
            Phase::Prefill
        },
        tokens: (start..start + n)
            .map(|p| ((p * 13 + id as usize * 7) % 90 + 1) as Token)
            .collect(),
        pages: slots
            .iter()
            .map(|&slot| PageHandle {
                slot,
                generation: 1,
            })
            .collect(),
        sample,
        generated: 0,
    }
}

fn run(b: &mut CandleBackend, p: &BatchPlan) -> Vec<Option<Token>> {
    let status = b.submit(p, 0);
    assert!(
        matches!(status, SubmitOutcome::Accepted),
        "{status:?} {:?}",
        b.fence_error()
    );
    let c = b.poll(1).pop().unwrap();
    assert_eq!(c.job, p.job);
    c.result.unwrap().into_iter().map(|x| x.token).collect()
}

fn delta(a: &[f32], b: &[f32]) -> f32 {
    assert!(!a.is_empty());
    a.iter()
        .zip(b)
        .map(|(&l, &r)| {
            assert!(l.is_finite() && r.is_finite());
            (l - r).abs()
        })
        .fold(0., f32::max)
}

fn compare(kernels: Kernels, kv_limit: f32, logit_limit: f32) {
    check(kernels, kv_limit, logit_limit, false);
}
fn check(kernels: Kernels, kv_limit: f32, logit_limit: f32, graph: bool) {
    let device = Device::new_cuda(0).unwrap();
    let path = std::env::var_os("QWEN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tiny"));
    let load = |k| {
        CandleBackend::load_with_kernels(&path, device.clone(), Attention::FlashInfer, 16, 4, k)
            .unwrap()
    };
    let mut stock = load(Kernels::Reference);
    let mut test = if graph {
        load(kernels).with_decode_graphs(&[2]).unwrap()
    } else {
        load(kernels)
    };
    let mut reused = part(4, 0, 3, &[3], true);
    reused.pages[0].generation = 2;
    // Shared read of slot 13, divergent non-contiguous writes, one partial chunk,
    // permuted decode, block crossings, then reuse with a new generation.
    let batches = [
        vec![part(1, 0, 4, &[13], true)],
        vec![
            part(1, 4, 1, &[13, 3], true),
            part(2, 4, 6, &[13, 7, 10], false),
            part(3, 0, 9, &[8, 2, 15], true),
        ],
        vec![
            part(3, 9, 1, &[8, 2, 15], true),
            part(2, 10, 3, &[13, 7, 10, 1], true),
            part(1, 5, 1, &[13, 3], true),
        ],
        vec![
            part(1, 6, 1, &[13, 3], true),
            part(3, 10, 1, &[8, 2, 15], true),
        ],
        vec![
            part(1, 7, 1, &[13, 3], true),
            part(3, 11, 1, &[8, 2, 15], true),
        ],
        vec![
            part(3, 12, 1, &[8, 2, 15, 14], true),
            part(1, 8, 1, &[13, 3, 12], true),
        ],
        vec![reused],
    ];
    let mut worst = (0f32, 0f32);
    for (i, items) in batches.into_iter().enumerate() {
        let p = BatchPlan {
            items,
            job: i as u64,
            page_size: 4,
        };
        assert_eq!(run(&mut stock, &p), run(&mut test, &p));
        assert_eq!(stock.slots, test.slots);
        let logits = |b: &CandleBackend| {
            b.last_logits()
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let (a, b) = (logits(&stock), logits(&test));
        assert_eq!(a.len(), b.len());
        let logit = delta(&a, &b);
        let (a, b) = (
            stock.model.snapshot().unwrap(),
            test.model.snapshot().unwrap(),
        );
        assert_eq!(a.len(), b.len());
        let kv = delta(&a, &b);
        eprintln!("{kernels:?} batch {i}: kv_max={kv} logits_max={logit}");
        worst = (worst.0.max(kv), worst.1.max(logit));
    }
    assert!(worst.0 <= kv_limit && worst.1 <= logit_limit, "{worst:?}");
    let stale = BatchPlan {
        items: vec![part(4, 3, 1, &[3], true)],
        page_size: 4,
        job: 10,
    };
    assert!(matches!(test.submit(&stale, 0), SubmitOutcome::Rejected(_)));
    assert!(!test.sync_pending);
    if graph {
        let stats = test.replay_stats();
        assert_eq!(
            (stats.primed, stats.captures, stats.launches, stats.eager),
            (1, 1, 2, 4)
        );
    }
}

#[test]
#[ignore = "SM80+, set QWEN_DIR for the public checkpoint"]
fn scatter_matches_paged_reference() {
    compare(Kernels::Scatter, 0., 0.)
}

#[test]
#[ignore = "SM80+, set QWEN_DIR for the public checkpoint"]
fn rotary_matches_paged_reference() {
    compare(Kernels::Rotary, 0., 0.)
}

#[test]
#[ignore = "requires an SM80+ CUDA device"]
fn replay_refreshes_offsets_and_swapped_rows() {
    check(Kernels::Rotary, 0., 0., true)
}
