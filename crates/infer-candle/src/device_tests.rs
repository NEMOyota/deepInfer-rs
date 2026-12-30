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

/// Non-contiguous logical pages, GQA, growing prefixes and mixed decode rows.
/// The reference gathers the physical rows and applies a dense FP32 causal mask.
#[test]
#[ignore = "requires an SM80+ CUDA device"]
fn prefill_tiles_match_dense_attention() -> Result<()> {
    use super::attention::{AttentionPlan, Cache};
    let dev = Device::new_cuda(0)?;
    let inputs = |rows: usize, heads: usize, d: usize, seed: u32| -> Result<Tensor> {
        let mut state = seed;
        let values: Vec<f32> = (0..rows * heads * d)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                ((state >> 21) as f32 - 1024.) / 1024.
            })
            .collect();
        Tensor::from_vec(values, (rows, heads, d), &Device::Cpu)
    };
    let upload = |t: &Tensor| t.to_dtype(DType::F16)?.to_device(&dev);
    let mut worst = 0f32;
    for (d, heads, kv_heads) in [(64, 14, 2), (128, 8, 2)] {
        let reference = Cache {
            pool: None,
            k: inputs(256, kv_heads, d, 408)?,
            v: inputs(256, kv_heads, d, 619)?,
        };
        let cache = Cache {
            pool: None,
            k: upload(&reference.k)?,
            v: upload(&reference.v)?,
        };
        let cases = [
            vec![part(1, 16, 1, &[2, 9], true), part(2, 31, 1, &[1, 4], true)],
            vec![part(1, 15, 9, &[2, 9], true), part(2, 31, 1, &[1, 4], true)],
            vec![
                part(1, 21, 119, &[2, 9, 5, 7, 6, 3, 10, 11, 0], true),
                part(2, 31, 1, &[1, 4], true),
                part(3, 0, 33, &[12, 8, 13], true),
            ],
        ];
        for items in cases {
            let n = items.iter().map(|x| x.tokens.len()).sum();
            let plan = BatchPlan {
                items,
                page_size: 16,
                job: 9,
            };
            let q = inputs(n, heads, d, 833)?;
            let expected = reference
                .attend(&AttentionPlan::Candle(&plan), &q)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let q = upload(&q)?;
            for mode in [
                Kernels::Rotary,
                Kernels::Tiled(TileLimit::Rows64),
                Kernels::Tiled(TileLimit::Rows128),
            ] {
                let plan = super::flash::FlashPlan::new(&plan, heads, kv_heads, &dev, mode, None)?;
                let out = plan
                    .run(&cache, &q)?
                    .flatten_all()?
                    .to_dtype(DType::F32)?
                    .to_vec1::<f32>()?;
                assert_eq!(out.len(), expected.len());
                let max = delta(&out, &expected);
                eprintln!("paged {mode:?} dim={d}, tokens={n}, max={max}");
                worst = worst.max(max);
                let pairs = out
                    .iter()
                    .zip(&expected)
                    .enumerate()
                    .map(|(i, (&v, &e))| (i, (v - e).abs()));
                let (i, _) = pairs.clone().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                let mut rows = std::collections::BTreeMap::new();
                for (j, _) in pairs.filter(|(_, d)| *d >= 0.002) {
                    *rows.entry(j / (heads * d)).or_insert(0) += 1;
                }
                if max >= 0.002 {
                    eprintln!(
                        "worst @ row {} head {} lane {}, out={} ref={} rows={rows:?}",
                        i / (heads * d),
                        i / d % heads,
                        i % d,
                        out[i],
                        expected[i]
                    );
                }
            }
        }
    }
    assert!(worst < 0.002, "incorrect tiled attention");
    Ok(())
}

#[test]
#[ignore = "requires an SM80+ CUDA device"]
fn no_head_loses_the_diagonal_at_a_fractional_gqa_tile_boundary() -> Result<()> {
    use crate::attention::Cache;
    let dev = Device::new_cuda(0)?;
    // Q=K=0 gives equal attention. Only the key at position 128 carries
    // a nonzero value. Every head of that query must therefore see 1/129.
    let mut failures = 0;
    for (tile, mode, start) in [
        (16, Kernels::Rotary, 21),
        (64, Kernels::Tiled(TileLimit::Rows64), 119),
        (128, Kernels::Tiled(TileLimit::Rows128), 110),
    ] {
        let n = 132 - start;
        assert_eq!(tile, mode.query_tile(n, 1, 7));
        let plan = BatchPlan {
            job: 1,
            page_size: 16,
            items: vec![part(1, start, n, &[0, 1, 2, 3, 4, 5, 6, 7, 8], true)],
        };
        let f = crate::flash::FlashPlan::new(&plan, 7, 1, &dev, mode, None)?;
        for d in [64, 128] {
            let q = Tensor::zeros((n, 7, d), DType::F16, &dev)?;
            let mut v = vec![0f32; 144 * d];
            v[128 * d..129 * d].fill(1.);
            let cache = Cache {
                pool: None,
                k: Tensor::zeros((144, 1, d), DType::F16, &dev)?,
                v: Tensor::from_vec(v, (144, 1, d), &dev)?.to_dtype(DType::F16)?,
            };
            let out = f.run(&cache, &q)?.to_dtype(DType::F32)?.to_vec3::<f32>()?;
            let diag: Vec<_> = out[128 - start].iter().map(|head| head[0]).collect();
            eprintln!("tile={tile} dim={d} row=128 values={diag:?}");
            for (i, row) in out.iter().enumerate() {
                let expected = if start + i < 128 {
                    0.
                } else {
                    1. / (start + i + 1) as f32
                };
                for head in row {
                    if !head.iter().all(|x| (x - expected).abs() < 0.00001) {
                        failures += 1;
                    }
                }
            }
        }
    }
    assert_eq!(failures, 0);
    Ok(())
}
