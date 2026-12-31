#![cfg(feature = "cuda")]
use candle_core::{
    Device, Result, Tensor,
    quantized::{
        GgmlDType, QTensor,
        gguf_file::{Value, write},
    },
};
use half::f16;
use infer_moe::{
    checkpoint::Checkpoint,
    cuda::{Dispatch, Experts, Rank, Reduction},
};
use tempfile::NamedTempFile;
const H: usize = 256;
const E: usize = 4;
const K: usize = 2;
fn fixture() -> Result<(NamedTempFile, Vec<Vec<f32>>)> {
    let mut file = NamedTempFile::new()?;
    let mut state = 17_u32;
    let mut q = vec![];
    let mut reference = vec![];
    for _ in 0..3 {
        let data: Vec<_> = (0..H * H * E)
            .map(|i| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state as i32 as f32 / 2147483648.) * ((i / 16) % 13 + 1) as f32 / 120.
            })
            .collect();
        let matrix = Tensor::from_vec(data, (E, H, H), &Device::Cpu)?;
        let w = QTensor::quantize(&matrix, GgmlDType::Q6K)?;
        reference.push(
            w.dequantize(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        );
        q.push(w);
    }
    write(
        file.as_file_mut(),
        &[
            ("general.architecture", &Value::String("fixture".into())),
            ("fixture.expert_count", &Value::U32(E as _)),
            ("fixture.expert_used_count", &Value::U32(K as _)),
            ("fixture.embedding_length", &Value::U32(H as _)),
            ("fixture.expert_feed_forward_length", &Value::U32(H as _)),
            ("fixture.block_count", &Value::U32(1)),
        ],
        &[
            ("blk.0.ffn_gate_exps.weight", &q[0]),
            ("blk.0.ffn_up_exps.weight", &q[1]),
            ("blk.0.ffn_down_exps.weight", &q[2]),
        ],
    )?;
    Ok((file, reference))
}
fn check(w: &[Vec<f32>], x: &[f16], ids: &[i32], prob: &[f32], out: &[f32]) {
    for row in [0, 1, x.len() / H - 1] {
        let v: Vec<_> = x[H * row..H * (row + 1)]
            .iter()
            .map(|a| a.to_f32())
            .collect();
        let mut expected = [0.; H];
        for slot in row * K..(row + 1) * K {
            let e = ids[slot] as usize;
            let dot = |op: usize, i: usize, b: &[f32]| -> f32 {
                let start = (e * H + i) * H;
                w[op][start..start + H]
                    .iter()
                    .zip(b)
                    .map(|(w, z)| w * z)
                    .sum()
            };
            let mid: Vec<_> = (0..H)
                .map(|j| {
                    let g = dot(0, j, &v);
                    g / (1. + (-g).exp()) * dot(1, j, &v)
                })
                .collect();
            for (j, h) in expected.iter_mut().enumerate() {
                *h += prob[slot] * dot(2, j, &mid);
            }
        }
        let mut norm = 0.;
        let mut err = 0.;
        for (i, y) in expected.iter().enumerate() {
            norm += y * y;
            err += (out[row * H + i] - y).powi(2);
        }
        assert!((err / norm).sqrt() < 0.002);
    }
}
#[test]
#[ignore = "SM80 or newer"]
fn route_regroup_capture_and_refresh() -> Result<()> {
    let (file, weights) = fixture()?;
    let db = Checkpoint::open(&[file.path()])?;
    let gpu = Rank::new(0, db.shape()?.partition(1, 1, 0)?, None)?;
    let experts = Experts::load(&gpu, &db, 0)?;
    assert!(experts.frame(0, Dispatch::Auto).is_err());
    assert!(
        experts
            .frame_with_reduction(1, Dispatch::Auto, Reduction::ScaledF16)
            .is_err()
    );
    assert!(experts.frame(4096 / K + 1, Dispatch::Auto).is_err());
    for m in [2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 129, 2048] {
        let x: Vec<_> = (0..m * H)
            .map(|i| f16::from_f32((i % 41) as f32 / 20. - 1.))
            .collect();
        let p = [0.375, 0.625].repeat(m);
        let ids: Vec<_> = (0..m * K).map(|i| ((i + i / 5) % E) as i32).collect();
        let mut a = experts.frame(m, Dispatch::Direct)?;
        let mut b = experts.frame(m, Dispatch::Grouped)?;
        assert!(b.run().is_err());
        assert!(b.download().is_err());
        assert!(b.capture().is_err());
        for (i, order) in [&ids, &[2, 3].repeat(m), &ids].iter().enumerate() {
            a.upload(&x, order, &p)?;
            b.upload(&x, order, &p)?;
            assert!(b.download().is_err());
            a.run()?;
            b.run()?;
            let out = b.download()?;
            assert_eq!(a.download()?, out);
            if i == 0 {
                check(&weights, &x, order, &p, &out);
                b.capture()?;
                assert!(b.download().is_err());
            }
        }
        let mut bad = ids.clone();
        bad[0] = -1;
        assert!(b.upload(&x, &bad, &p).is_err());
        assert!(b.run().is_err());
        bad[0] = E as i32;
        assert!(b.upload(&x, &bad, &p).is_err());
        assert!(b.upload(&x, &ids, &p[..1]).is_err());
        let mut inf = p;
        inf[0] = f32::NAN;
        assert!(b.upload(&x, &ids, &inf).is_err());
    }
    Ok(())
}

#[test]
#[ignore = "two SM80+ GPUs and NCCL"]
fn scaled_sum_preserves_expert_and_channel_partitions() -> Result<()> {
    let (file, weights) = fixture()?;
    let m = 33;
    let db = &Checkpoint::open(&[file.path()])?;
    let x: Vec<_> = (0..m * H)
        .map(|i| f16::from_f32((i % 29) as f32 / 15. - 1.))
        .collect();
    let p = [0.375, 0.625].repeat(m);
    let ids: Vec<_> = (0..m * K).map(|i| ((i + i / 5) % E) as i32).collect();
    let run = |gpu: &Rank| -> Result<Vec<f32>> {
        let layer = Experts::load(gpu, db, 0)?;
        let mut frame = layer.frame_with_reduction(m, Dispatch::Auto, Reduction::ScaledF16)?;
        assert!(frame.upload(&x, &ids, &vec![1.; m * K]).is_err());
        assert!(frame.run().is_err());
        frame.upload(&x, &ids, &p)?;
        frame.run()?;
        let eager = frame.download()?;
        frame.capture()?;
        frame.run()?;
        assert_eq!(frame.download()?, eager);
        Ok(eager)
    };
    for (ep, tp) in [(1, 2), (2, 1)] {
        let id = Rank::id()?;
        let results = std::thread::scope(|s| {
            let jobs = [0, 1].map(|r| {
                let work = &run;
                s.spawn(move || work(&Rank::new(r, db.shape()?.partition(ep, tp, r)?, Some(id))?))
            });
            jobs.map(|j| j.join().unwrap())
        });
        let [a, b] = results;
        let out = a?;
        assert_eq!(out, b?);
        check(&weights, &x, &ids, &p, &out);
    }
    Ok(())
}
